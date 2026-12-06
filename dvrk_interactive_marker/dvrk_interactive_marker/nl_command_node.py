"""NODE: termeszetes nyelvu vezerles egy helyi LLM-mel (Ollama).

  feliratkozik:  /nl_command                  (std_msgs/String)  a felhasznalo szovege
                 /dvrk_marker_server/status   (std_msgs/String)  az allapot JSON-ban
  publikal:      /nl_command/reply            (std_msgs/String)  az LLM valasza
  service-t hiv: /dvrk_marker_server/{pick_place, cancel, release, reset, set_grasp_mode}
  topicra ir:    /dvrk_marker_server/set_place_position (geometry_msgs/Point)

A gondolkodas (LLM) es az ellenorzes a ROS nelkuli llm_tools.py-ban van, ez a
node csak osszekoti a ROS-szal. Az LLM-hivas masodpercekig tart, ezert minden
utasitas kulon szalon fut, igy kozben a node tovabb kapja az uzeneteket
(pl. egy "allj meg" parancsot).
"""

import json
import threading
import time

import rclpy
from geometry_msgs.msg import Point
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger

from dvrk_interactive_marker.llm_tools import (CommandAgent, OllamaClient,
                                               find_ollama_url)


class NlCommandNode(Node):

    def __init__(self):
        super().__init__('nl_command_node')
        p = self.declare_parameter
        p('model', 'qwen3.5:9b')
        p('ollama_url', '')               # ures: automatikus kereses (localhost, Windows gep)
        p('request_timeout', 120.0)       # s, egy LLM-valaszra
        p('motion_timeout', 120.0)        # s, egy pick & place-re
        p('marker_ns', '/dvrk_marker_server')
        p('workspace_mm', [-100.0, 80.0, -25.0, 155.0])   # x_min, x_max, y_min, y_max

        g = lambda n: self.get_parameter(n).value  # noqa: E731
        ns = g('marker_ns').rstrip('/')
        ws = g('workspace_mm')
        self.limits = {'x_min': ws[0], 'x_max': ws[1], 'y_min': ws[2], 'y_max': ws[3]}
        self.motion_timeout = g('motion_timeout')

        url = g('ollama_url') or find_ollama_url()
        if url is None:
            self.get_logger().error(
                'Nem talalom az Ollamat (localhost:11434 es a Windows gep sem valaszol). '
                'Fut az Ollama? Ha Windowson fut: OLLAMA_HOST=0.0.0.0, vagy add meg az '
                'ollama_url parametert.')
            url = 'http://localhost:11434'
        self.client = OllamaClient(url, g('model'), timeout=g('request_timeout'))

        cg = ReentrantCallbackGroup()
        self._status = '{}'
        self.create_subscription(String, ns + '/status', self._on_status, 10, callback_group=cg)
        self.create_subscription(String, '/nl_command', self._on_command, 10, callback_group=cg)
        self.reply_pub = self.create_publisher(String, '/nl_command/reply', 10)
        self.place_pub = self.create_publisher(Point, ns + '/set_place_position', 10)

        self.srv = {name: self.create_client(Trigger, f'{ns}/{name}', callback_group=cg)
                    for name in ('pick_place', 'cancel', 'release', 'reset')}
        self.srv['set_grasp_mode'] = self.create_client(SetBool, ns + '/set_grasp_mode',
                                                        callback_group=cg)
        self.srv['rl_run'] = self.create_client(Trigger, '/rl_pilot/run', callback_group=cg)
        self.get_logger().info(f'NL vezerles kesz. LLM: {g("model")} @ {url}. '
                               'Irj a /nl_command topicra, vagy: ros2 run '
                               'dvrk_interactive_marker nl_chat')

    # ----------------------------------------------------------- bemenet
    def _on_status(self, msg):
        self._status = msg.data

    def _on_command(self, msg):
        text = msg.data.strip()
        if text:
            threading.Thread(target=self._handle, args=(text,), daemon=True).start()

    def _handle(self, text):
        self.get_logger().info(f'Utasitas: "{text}"')
        agent = CommandAgent(self.client, self._execute, lambda: self._status, self.limits)
        t0 = time.monotonic()
        try:
            reply, log = agent.run(text)
        except Exception as exc:  # noqa: BLE001 - halozati hiba, timeout stb.
            reply, log = f'Hiba az LLM elerese kozben: {exc}', []
        for name, args, result in log:
            self.get_logger().info(f'  eszkoz: {name}({args}) -> {result}')
        self.get_logger().info(f'Valasz ({time.monotonic() - t0:.1f} s): {reply}')
        self.reply_pub.publish(String(data=reply))

    # --------------------------------------------- az eszkozok vegrehajtasa
    def _execute(self, name, args):
        """Az ellenorzott eszkozhivas vegrehajtasa ROS-on. Visszater: eredmeny szoveg."""
        if name == 'move_target':
            self.place_pub.publish(Point(x=args['x_mm'] / 1000.0, y=args['y_mm'] / 1000.0))
            return f'A lerakasi cel athelyezve: ({args["x_mm"]:.0f}, {args["y_mm"]:.0f}) mm.'
        if name == 'set_grasp_mode':
            req = SetBool.Request(data=args['mode'] == 'learned')
            return self._call('set_grasp_mode', req)
        if name == 'pick_and_place':
            started = self._call('pick_place', Trigger.Request())
            if not started.startswith('OK'):
                return started
            return self._wait_motion_done()
        if name == 'rl_pick_and_place':          # a service maga varja meg a veget
            return self._call('rl_run', Trigger.Request(), timeout=self.motion_timeout)
        if name == 'reset_object':
            return self._call('reset', Trigger.Request())
        return self._call(name, Trigger.Request())          # release, cancel

    def _call(self, srv_name, request, timeout=5.0):
        client = self.srv[srv_name]
        if not client.wait_for_service(timeout_sec=timeout):
            return f'HIBA: a {srv_name} service nem erheto el (fut a marker_server?).'
        done = threading.Event()
        future = client.call_async(request)
        future.add_done_callback(lambda _f: done.set())
        if not done.wait(timeout):
            return f'HIBA: a {srv_name} service nem valaszolt.'
        resp = future.result()
        return ('OK: ' if resp.success else 'NEM SIKERULT: ') + resp.message

    def _wait_motion_done(self):
        """Var, amig a pick & place befejezodik (a status JSON 'busy' mezoje)."""
        t0 = time.monotonic()
        time.sleep(0.5)                       # a status frissuljon
        while time.monotonic() - t0 < self.motion_timeout:
            try:
                st = json.loads(self._status)
            except json.JSONDecodeError:
                st = {}
            if not st.get('busy', True):
                return (f'Pick & place vege: {st.get("last_result", "?")}. '
                        f'A targy allapota: {st.get("object_state")}, '
                        f'helye: {st.get("object_position_mm")} mm.')
            time.sleep(0.2)
        return 'HIBA: a pick & place nem fejezodott be idoben.'


def main(args=None):
    rclpy.init(args=args)
    node = NlCommandNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
