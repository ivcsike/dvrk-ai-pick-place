"""NODE: a betanitott RL pilota a ROS-os rendszerben.

  service:       ~/run (std_srvs/Trigger)  -> egy teljes pick & place a policy-vel
  feliratkozik:  /PSM1/measured_cp, /PSM1/jaw/measured_js     (PsmInterface)
                 /dvrk_marker_server/object_pose, object_state, status
  publikal:      /PSM1/servo_cp, /PSM1/jaw/servo_jp           (PsmInterface)

Itt NINCS kezzel irt fazislista (mint a pick_place_plan.py-ban): 20 Hz-cel
osszerakjuk ugyanazt a megfigyelest, mint a tanitasnal (rl_env.make_observation),
a halo kiszamolja a cselekvest, es azt kuldjuk a robotnak.
"""

import json
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger

from dvrk_interactive_marker.grasp_logic import FREE, GRASPED
from dvrk_interactive_marker.psm_interface import PsmInterface
from dvrk_interactive_marker.rl_env import (TaskConfig, action_to_command,
                                            make_observation)
from dvrk_interactive_marker.rl_policy import RlPolicy, default_policy_path


class RlPilot(Node):

    def __init__(self):
        super().__init__('rl_pilot')
        p = self.declare_parameter
        p('psm_ns', '/PSM1')
        p('cp_msg_type', 'auto')
        p('tcp_offset', [0.0, 0.0, 0.0])
        p('marker_ns', '/dvrk_marker_server')
        p('policy_path', '')            # ures: share/<csomag>/models/rl_policy.npz
        p('max_time', 30.0)             # s, ennyi utan feladja

        g = lambda n: self.get_parameter(n).value  # noqa: E731
        cg = ReentrantCallbackGroup()
        self.cfg = TaskConfig
        self.psm = PsmInterface(self, g('psm_ns'), g('cp_msg_type'),
                                callback_group=cg, tcp_offset=g('tcp_offset'))
        ns = g('marker_ns').rstrip('/')
        self.obj_pos = None
        self.obj_state = None
        self.status = {}
        self.create_subscription(PoseStamped, ns + '/object_pose', self._on_pose, 10,
                                 callback_group=cg)
        self.create_subscription(String, ns + '/object_state', self._on_state, 10,
                                 callback_group=cg)
        self.create_subscription(String, ns + '/status', self._on_status, 10,
                                 callback_group=cg)

        self.policy = None
        path = g('policy_path') or default_policy_path()
        try:
            self.policy = RlPolicy.load(path)
            self.get_logger().info(f'RL policy betoltve: {path}')
        except OSError:
            self.get_logger().warn(f'Nincs betanitott RL policy ({path}). '
                                   'Tanitas: python3 -m dvrk_interactive_marker.train_rl')
        self._lock = threading.Lock()
        self.create_service(Trigger, '~/run', self.run_cb, callback_group=cg)
        self.get_logger().info('RL pilota kesz: ~/run service')

    def _on_pose(self, msg):
        p = msg.pose.position
        self.obj_pos = np.array([p.x, p.y, p.z])

    def _on_state(self, msg):
        self.obj_state = msg.data

    def _on_status(self, msg):
        try:
            self.status = json.loads(msg.data)
        except json.JSONDecodeError:
            pass

    # --------------------------------------------------------------- futtatas
    def run_cb(self, _req, resp):
        problem = self._check_ready()
        if problem:
            resp.success, resp.message = False, problem
            return resp
        if not self._lock.acquire(blocking=False):
            resp.success, resp.message = False, 'Az RL pilota mar fut.'
            return resp
        try:
            resp.success, resp.message = self._episode()
        finally:
            self._lock.release()
        self.get_logger().info(f'RL pilota: {resp.message}')
        return resp

    def _check_ready(self):
        if self.policy is None:
            return 'Nincs betanitott RL policy (train_rl).'
        if not self.psm.is_ready():
            return f'A PSM meg nem elerheto: {self.psm.wait_info()}'
        if self.obj_pos is None or not self.status:
            return 'Nincs adat a marker_servertol (fut?).'
        if self.status.get('busy'):
            return 'Eppen fut egy masik pick & place.'
        if self.obj_state == GRASPED:
            return 'A targy mar meg van fogva, elobb engedd el.'
        return None

    def _episode(self):
        c = self.cfg
        goal = np.array(self.status['place_position_mm'], float) / 1000.0
        quat = self.psm.orientation.copy()          # az orientaciot megtartjuk
        cmd_pos = self.psm.position.copy()
        self.get_logger().info(f'RL pilota indul: targy {np.round(self.obj_pos, 3)} '
                               f'-> cel {np.round(goal, 3)}')
        t0 = time.monotonic()
        steps = 0
        while time.monotonic() - t0 < self.get_parameter('max_time').value:
            tick = time.monotonic()
            grasped = self.obj_state == GRASPED
            obs = make_observation(self.psm.position, self.psm.jaw, self.obj_pos,
                                   goal, grasped, c)
            action = self.policy.act(obs)
            cmd_pos, jaw_cmd = action_to_command(action, cmd_pos, c)
            self.psm.servo_cp(cmd_pos, quat)
            self.psm.servo_jaw(jaw_cmd)
            steps += 1

            d = self.obj_pos - goal
            if (self.obj_state == FREE and np.linalg.norm(d[:2]) <= c.success_tol
                    and abs(d[2]) <= 0.001):
                return True, f'Siker {steps} lepesben ({steps * c.dt:.1f} s).'
            time.sleep(max(0.0, c.dt - (time.monotonic() - tick)))
        return False, f'Nem sikerult {steps} lepes alatt (idotullepes).'


def main(args=None):
    rclpy.init(args=args)
    node = RlPilot()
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
