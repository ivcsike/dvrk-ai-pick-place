import json
import math

import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseStamped, Quaternion, TransformStamped
from interactive_markers import InteractiveMarkerServer, MenuHandler
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import ColorRGBA, String
from std_srvs.srv import SetBool, Trigger
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import (InteractiveMarker,
                                    InteractiveMarkerControl,
                                    InteractiveMarkerFeedback, Marker,
                                    MarkerArray)

from dvrk_interactive_marker.grasp_logic import (FALLING, FREE, GRASPED,
                                                 GraspableObject)
from dvrk_interactive_marker.learned_grasp import (GraspClassifier,
                                                   default_model_path)
from dvrk_interactive_marker.psm_interface import PsmInterface
from dvrk_marker_interfaces.action import PickPlace

OBJECT = 'graspable_object'
TARGET = 'place_target'

STATE_COLORS = {
    FREE: (0.1, 0.85, 0.2, 1.0),      # zold
    GRASPED: (1.0, 0.55, 0.0, 1.0),   # narancs
    FALLING: (1.0, 0.9, 0.1, 1.0),    # sarga
}
STATE_TEXT = {FREE: 'szabad', GRASPED: 'megfogva', FALLING: 'esik'}


def _axis_quat(w, x, y, z):
    """Normalizalt kvaternio az interaktiv kontrollok tengelyeihez."""
    n = math.sqrt(w * w + x * x + y * y + z * z)
    return Quaternion(w=w / n, x=x / n, y=y / n, z=z / n)


AXES = {  # a kontroll x-tengelye mutat a megadott iranyba
    'x': _axis_quat(1, 1, 0, 0),
    'y': _axis_quat(1, 0, 0, 1),
    'z': _axis_quat(1, 0, 1, 0),
}


class MarkerServer(Node):

    def __init__(self):
        super().__init__('dvrk_marker_server')
        p = self.declare_parameter
        p('psm_ns', '/PSM1')
        p('cp_msg_type', 'auto')
        p('frame_id', 'PSM1_base_link')
        p('object_position', [-0.05, 0.08, -0.14])   # a gyakorlatok dummy targetje
        p('place_position', [0.03, 0.05, -0.14])
        p('object_radius', 0.004)                    # m (8 mm-es gomb)
        p('grasp_radius', 0.008)                     # m
        p('jaw_closed_threshold', 0.3)               # rad
        p('jaw_open_threshold', 0.5)                 # rad
        p('floor_z', -0.14)                          # a targy kozeppontjanak legalso z-je
        p('gravity', 9.81)
        p('rate', 50.0)                              # Hz
        p('tcp_offset', [0.0, 0.0, 0.0])             # m, measured_cp -> csipesz hegye
        p('marker_update_rate', 50.0)                # Hz, a megfogott gomb RViz-frissitese
        p('grasp_mode', 'rule')                      # 'rule' (kezzel irt) | 'learned' (MLP)
        p('grasp_model_path', '')                    # ures: share/<csomag>/models/grasp_model.npz

        g = self.get_parameter
        self.frame = g('frame_id').value
        self.radius = g('object_radius').value
        self.initial_pos = np.array(g('object_position').value, float)
        self.place_pos = np.array(g('place_position').value, float)
        self.dt = 1.0 / g('rate').value
        # az RViz-nek csak minden N. tikkben kuldjuk a gomb uj helyet (lasd tick)
        self._push_every = max(1, round(g('rate').value / g('marker_update_rate').value))
        self._tick_count = 0

        self.obj = GraspableObject(
            self.initial_pos, grasp_radius=g('grasp_radius').value,
            jaw_closed=g('jaw_closed_threshold').value,
            jaw_open=g('jaw_open_threshold').value,
            floor_z=g('floor_z').value, gravity=g('gravity').value)
        self._last_state = None

        # tanult megfogas-felismero (ha nincs modell fajl, csak a szabaly mukodik)
        self.classifier = None
        model_path = g('grasp_model_path').value or default_model_path()
        try:
            self.classifier = GraspClassifier.load(model_path)
            self.get_logger().info(f'Megfogas modell betoltve: {model_path}')
        except OSError:
            self.get_logger().warn(f'Nincs megfogas modell ({model_path}), csak a szabaly megy. '
                                   'Tanitas: python3 -m dvrk_interactive_marker.train_grasp_model')
        self.set_grasp_mode(g('grasp_mode').value)

        # a marker szerver csak OLVASSA a PSM-et, nem vezerli
        self.psm = PsmInterface(self, g('psm_ns').value, g('cp_msg_type').value,
                                read_only=True, tcp_offset=g('tcp_offset').value)

        self.pose_pub = self.create_publisher(PoseStamped, '~/object_pose', 10)
        self.state_pub = self.create_publisher(String, '~/object_state', 10)
        self.scene_pub = self.create_publisher(MarkerArray, '~/scene', 10)
        self.tf_pub = TransformBroadcaster(self)

        self.action = ActionClient(self, PickPlace, 'pick_place')
        self._goal_handle = None
        self._busy = False              # fut-e eppen egy pick & place
        self._last_result = ''          # az utolso pick & place eredmenye (szoveg)

        self.server = InteractiveMarkerServer(self, 'dvrk_marker')
        self.menu = MenuHandler()
        self.menu.insert('Felvesz es lerak a celra', callback=self.on_menu_pick_place)
        self.menu.insert('AI pilota: felvesz es lerak (RL)', callback=self.on_menu_rl)
        self.menu.insert('Megszakitas', callback=self.on_menu_cancel)
        self.menu.insert('Elengedes', callback=self.on_menu_drop)
        self.menu.insert('Visszaallitas', callback=self.on_menu_reset)
        self.menu.insert('Megfogas mod valtasa (szabaly / tanult)',
                         callback=self.on_menu_toggle_mode)

        self._insert_object_marker()
        self._insert_target_marker()
        self.server.applyChanges()

        # ---- programbol hivhato vezerles (pl. az nl_command_node / LLM szamara)
        # Ugyanazt csinaljak, mint a menupontok, csak service-kent.
        self.status_pub = self.create_publisher(String, '~/status', 10)
        self.create_service(Trigger, '~/pick_place', self.srv_pick_place)
        self.rl_client = self.create_client(Trigger, '/rl_pilot/run')
        self.create_service(Trigger, '~/cancel', self.srv_cancel)
        self.create_service(Trigger, '~/release', self.srv_release)
        self.create_service(Trigger, '~/reset', self.srv_reset)
        self.create_service(SetBool, '~/set_grasp_mode', self.srv_set_grasp_mode)
        self.create_subscription(Point, '~/set_place_position', self.on_set_place_position, 10)
        self.create_timer(0.2, self._publish_status)      # 5 Hz eleg

        self.create_timer(self.dt, self.tick)
        self.get_logger().info(
            'Marker szerver fut. RViz: InteractiveMarkers display, nevter /dvrk_marker. '
            'Jobb klikk a zold gombon -> menu.')

    # ======================================================== interaktiv markerek
    def _insert_object_marker(self):
        im = InteractiveMarker()
        im.header.frame_id = self.frame
        im.name = OBJECT
        mode = 'tanult' if self.obj.classifier is not None else 'szabaly'
        im.description = f'Targy ({STATE_TEXT[self.obj.state]}, megfogas: {mode})'
        im.scale = 0.03
        im.pose.position = Point(x=float(self.obj.position[0]),
                                 y=float(self.obj.position[1]),
                                 z=float(self.obj.position[2]))
        im.pose.orientation.w = 1.0

        sphere = Marker()
        sphere.type = Marker.SPHERE
        sphere.scale.x = sphere.scale.y = sphere.scale.z = 2 * self.radius
        r, g, b, a = STATE_COLORS[self.obj.state]
        sphere.color = ColorRGBA(r=r, g=g, b=b, a=a)   # ROS 2 uzenet: csak kulcsszavas argumentum

        # huzas a gombon: szabad 3D mozgatas a kamera sikjaban
        body = InteractiveMarkerControl()
        body.name = 'move_3d'
        body.always_visible = True
        body.interaction_mode = InteractiveMarkerControl.MOVE_3D
        body.markers.append(sphere)
        im.controls.append(body)

        # nyilak: mozgatas egy-egy tengely menten
        for axis, quat in AXES.items():
            c = InteractiveMarkerControl()
            c.name = 'move_' + axis
            c.orientation = quat
            c.interaction_mode = InteractiveMarkerControl.MOVE_AXIS
            im.controls.append(c)

        self.server.insert(im, feedback_callback=self.on_object_feedback)
        self.menu.apply(self.server, OBJECT)

    def _insert_target_marker(self):
        im = InteractiveMarker()
        im.header.frame_id = self.frame
        im.name = TARGET
        im.description = 'Lerakasi cel'
        im.scale = 0.03
        im.pose.position = Point(x=float(self.place_pos[0]),
                                 y=float(self.place_pos[1]),
                                 z=float(self.place_pos[2]))
        im.pose.orientation.w = 1.0

        disc = Marker()
        disc.type = Marker.CYLINDER
        disc.scale.x = disc.scale.y = 0.016
        disc.scale.z = 0.001
        disc.pose.position.z = -self.radius        # a talca szintjen latszodjon
        disc.pose.orientation.w = 1.0
        disc.color = ColorRGBA(r=0.2, g=0.4, b=1.0, a=0.6)

        plane = InteractiveMarkerControl()
        plane.name = 'move_xy'
        plane.always_visible = True
        plane.orientation = AXES['z']          # siknormalis = z -> x-y sikban mozog
        plane.interaction_mode = InteractiveMarkerControl.MOVE_PLANE
        plane.markers.append(disc)
        im.controls.append(plane)

        z = InteractiveMarkerControl()
        z.name = 'move_z'
        z.orientation = AXES['z']
        z.interaction_mode = InteractiveMarkerControl.MOVE_AXIS
        im.controls.append(z)

        self.server.insert(im, feedback_callback=self.on_target_feedback)

    # ============================================================= feedback
    def on_object_feedback(self, fb):
        if fb.event_type != InteractiveMarkerFeedback.POSE_UPDATE:
            return
        p = fb.pose.position
        if not self.obj.set_position([p.x, p.y, p.z]):
            # megfogott targyat nem lehet elhuzni: visszarakjuk a TCP-hez
            self._push_object_pose()

    def on_target_feedback(self, fb):
        if fb.event_type == InteractiveMarkerFeedback.POSE_UPDATE:
            p = fb.pose.position
            self.place_pos = np.array([p.x, p.y, p.z])

    # ================================================================= menu
    def on_menu_pick_place(self, _fb):
        self.start_pick_place()

    def start_pick_place(self):
        """Elinditja a pick & place-t. Visszater: (sikerult-e elinditani, uzenet)."""
        if self._busy:
            msg = 'Mar fut egy pick & place.'
            self.get_logger().warn(msg)
            return False, msg
        if self.obj.state == GRASPED:
            msg = 'A targy mar meg van fogva, elobb engedd el.'
            self.get_logger().warn(msg)
            return False, msg
        if not self.action.server_is_ready():
            msg = 'A /pick_place action szerver nem fut (psm_pick_place node).'
            self.get_logger().error(msg)
            return False, msg
        goal = PickPlace.Goal()
        goal.pick_position = Point(x=float(self.obj.position[0]),
                                   y=float(self.obj.position[1]),
                                   z=float(self.obj.position[2]))
        goal.place_position = Point(x=float(self.place_pos[0]),
                                    y=float(self.place_pos[1]),
                                    z=float(self.place_pos[2]))
        self.get_logger().info(
            f'Pick & place: {np.round(self.obj.position, 3)} -> {np.round(self.place_pos, 3)}')
        self._busy = True
        self._last_result = ''
        future = self.action.send_goal_async(goal, feedback_callback=self.on_action_feedback)
        future.add_done_callback(self.on_goal_response)
        return True, 'Pick & place elinditva.'

    def on_menu_rl(self, _fb):
        """A betanitott RL pilota inditasa (rl_pilot node, /rl_pilot/run service)."""
        if not self.rl_client.service_is_ready():
            self.get_logger().error('Az rl_pilot node nem fut.')
            return
        self.get_logger().info('RL pilota inditasa...')
        self.rl_client.call_async(Trigger.Request()).add_done_callback(
            lambda f: self.get_logger().info(f'RL pilota eredmeny: {f.result().message}'))

    def on_goal_response(self, future):
        handle = future.result()
        if not handle.accepted:
            self.get_logger().warn('A goal-t elutasitottak (foglalt vagy nem kesz a PSM).')
            self._busy = False
            self._last_result = 'elutasitva (foglalt vagy nem kesz a PSM)'
            return
        self._goal_handle = handle
        handle.get_result_async().add_done_callback(self.on_action_result)

    def on_action_feedback(self, msg):
        fb = msg.feedback
        self.get_logger().info(
            f'  {fb.phase_index + 1}/{fb.phase_count} {fb.phase:15s} {fb.progress * 100:5.1f}%',
            throttle_duration_sec=0.5)

    def on_action_result(self, future):
        res = future.result().result
        self._goal_handle = None
        self._busy = False
        self._last_result = res.message
        msg = f'Pick & place eredmeny: {res.message}'
        if res.success:
            self.get_logger().info(msg)
        else:
            self.get_logger().warn(msg)

    def on_menu_cancel(self, _fb):
        if self._goal_handle is not None:
            self._goal_handle.cancel_goal_async()
            self.get_logger().info('Megszakitas kerve.')

    def on_menu_drop(self, _fb):
        self.obj.drop()

    def set_grasp_mode(self, mode):
        if mode == 'learned' and self.classifier is None:
            self.get_logger().error('Tanult mod kerve, de nincs betoltott modell -> szabaly.')
            mode = 'rule'
        if mode not in ('rule', 'learned'):
            raise ValueError(f"grasp_mode: 'rule' vagy 'learned' lehet, nem '{mode}'")
        self.grasp_mode = mode
        self.obj.classifier = self.classifier if mode == 'learned' else None
        self.get_logger().info('Megfogas mod: ' +
                               ('TANULT MODELL (MLP)' if mode == 'learned' else 'kezzel irt szabaly'))

    def on_menu_toggle_mode(self, _fb):
        self.set_grasp_mode('rule' if self.grasp_mode == 'learned' else 'learned')
        self._insert_object_marker()      # a felirat mutatja a modot
        self.server.applyChanges()

    def on_menu_reset(self, _fb):
        self.obj.drop()
        self.obj.set_position(self.initial_pos)
        self._push_object_pose()

    # ============================================= service-ek (programbol)
    def srv_pick_place(self, _req, resp):
        resp.success, resp.message = self.start_pick_place()
        return resp

    def srv_cancel(self, _req, resp):
        if self._goal_handle is None:
            resp.success, resp.message = False, 'Nincs futo pick & place.'
        else:
            self.on_menu_cancel(None)
            resp.success, resp.message = True, 'Megszakitas kerve.'
        return resp

    def srv_release(self, _req, resp):
        was_grasped = self.obj.state == GRASPED
        self.obj.drop()
        resp.success = True
        resp.message = 'Elengedve.' if was_grasped else 'Nem volt megfogva semmi.'
        return resp

    def srv_reset(self, _req, resp):
        if self._busy:
            resp.success, resp.message = False, 'Fut egy pick & place, elobb szakitsd meg.'
            return resp
        self.on_menu_reset(None)
        resp.success, resp.message = True, 'A targy visszakerult a kezdohelyere.'
        return resp

    def srv_set_grasp_mode(self, req, resp):
        self.set_grasp_mode('learned' if req.data else 'rule')
        self._insert_object_marker()
        self.server.applyChanges()
        resp.success = (self.grasp_mode == 'learned') == req.data
        resp.message = f'Megfogas mod: {self.grasp_mode}'
        return resp

    def on_set_place_position(self, p):
        """A lerakasi cel athelyezese (x, y; a z marad a talca szintjen)."""
        self.place_pos = np.array([p.x, p.y, self.place_pos[2]], float)
        self.server.setPose(TARGET, self._pose_at(self.place_pos))
        self.server.applyChanges()
        self.get_logger().info(f'Uj lerakasi cel: {np.round(self.place_pos, 3)}')

    def _pose_at(self, pos):
        pose = PoseStamped().pose
        pose.position = Point(x=float(pos[0]), y=float(pos[1]), z=float(pos[2]))
        pose.orientation.w = 1.0
        return pose

    def _publish_status(self):
        """Az egesz allapot egy JSON szovegben (az LLM ezt kapja meg)."""
        status = {
            'object_state': self.obj.state,
            'object_position_mm': [round(float(v) * 1000, 1) for v in self.obj.position],
            'place_position_mm': [round(float(v) * 1000, 1) for v in self.place_pos],
            'grasp_mode': self.grasp_mode,
            'busy': self._busy,
            'last_result': self._last_result,
        }
        self.status_pub.publish(String(data=json.dumps(status)))

    # ============================================================ fo ciklus
    def tick(self):
        state, event = self.obj.update(self.psm.position, self.psm.jaw, self.dt)    #megkapjuk hogy milyen allapotban van az obj
        if event:
            self.get_logger().info(f'Esemeny: {event}')

        if state != self._last_state:           #ha allapot valtozas van ujra rajzoljuk a gombot
            self._insert_object_marker()
            self.server.applyChanges()
            self._last_state = state
        elif state in (GRASPED, FALLING):       #ha esik vagy mozgatjuk
            self._tick_count += 1
            if self._tick_count % self._push_every == 0:    #10/sec
                self._push_object_pose()        #elmenti a gomb pose adatait

        self._publish_outputs(state)            #topicra publikalas fv meghivasa

    def _push_object_pose(self):            #a gomb poziciojanak csak a pos adataid menti el
        pose = self._object_pose_msg().pose
        self.server.setPose(OBJECT, pose)
        self.server.applyChanges()

    def _object_pose_msg(self):     #visszaadja a gomb poziciojat uzenetben
        msg = PoseStamped()
        msg.header.frame_id = self.frame
        msg.header.stamp = self.get_clock().now().to_msg()
        x, y, z = (float(v) for v in self.obj.position)
        msg.pose.position = Point(x=x, y=y, z=z)
        msg.pose.orientation.w = 1.0
        return msg

    def _publish_outputs(self, state):      #gomb adatainak 4 topicra publikalasa
        pose = self._object_pose_msg()
        self.pose_pub.publish(pose)         #pose_pub topic - pose
        self.state_pub.publish(String(data=state))      #state_pub topic - state

        t = TransformStamped()
        t.header = pose.header
        t.child_frame_id = OBJECT
        t.transform.translation.x = pose.pose.position.x
        t.transform.translation.y = pose.pose.position.y
        t.transform.translation.z = pose.pose.position.z
        t.transform.rotation.w = 1.0
        self.tf_pub.sendTransform(t)

        self.scene_pub.publish(self._scene_markers(pose, state))

    def _scene_markers(self, pose, state):      #jelenet egy uzenetben osszeallitva
        arr = MarkerArray()
        stamp = pose.header.stamp

        def base(mid, mtype):   #belso fv minden rajzolando elem adatainek feltoltesehez
            m = Marker()
            m.header.frame_id = self.frame
            m.header.stamp = stamp
            m.ns = 'dvrk_scene'
            m.id = mid
            m.type = mtype
            m.action = Marker.ADD
            m.pose.orientation.w = 1.0
            return m

        # talca a targy alatt
        floor = base(0, Marker.CUBE)
        center = (self.initial_pos + self.place_pos) / 2
        floor.pose.position = Point(x=float(center[0]), y=float(center[1]),
                                    z=float(self.obj.floor_z - self.radius - 0.0005))
        floor.scale.x = floor.scale.y = 0.18
        floor.scale.z = 0.001
        floor.color = ColorRGBA(r=0.75, g=0.72, b=0.68, a=0.8)
        arr.markers.append(floor)

        # allapotfelirat a targy folott
        text = base(1, Marker.TEXT_VIEW_FACING)
        text.pose.position = Point(x=pose.pose.position.x, y=pose.pose.position.y,
                                   z=pose.pose.position.z + 0.012)
        text.scale.z = 0.005
        text.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        text.text = STATE_TEXT[state]
        arr.markers.append(text)

        # TCP gomb + vonal a targyig (segit latni, mennyire van kozel)
        if self.psm.position is not None:
            tcp = base(2, Marker.SPHERE)
            tp = self.psm.position
            tcp.pose.position = Point(x=float(tp[0]), y=float(tp[1]), z=float(tp[2]))
            tcp.scale.x = tcp.scale.y = tcp.scale.z = 0.003
            tcp.color = ColorRGBA(r=1.0, g=0.1, b=0.1, a=0.9)
            arr.markers.append(tcp)

            line = base(3, Marker.LINE_LIST)
            line.scale.x = 0.0005
            close = self.obj.in_grasp_zone(tp)      # szabaly vagy tanult modell
            line.color = ColorRGBA(r=0.1, g=1.0, b=0.1, a=0.9) if close \
                else ColorRGBA(r=0.6, g=0.6, b=0.6, a=0.5)
            line.points = [tcp.pose.position, pose.pose.position]
            arr.markers.append(line)
        return arr


def main(args=None):
    rclpy.init(args=args)
    node = MarkerServer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()