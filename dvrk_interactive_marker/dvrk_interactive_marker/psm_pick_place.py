
import threading
import time

import numpy as np
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_srvs.srv import Trigger

from dvrk_interactive_marker.pick_place_plan import plan_pick_place
from dvrk_interactive_marker.psm_interface import PsmInterface
from dvrk_interactive_marker.trajectory import (linear_trajectory,
                                                scalar_trajectory)
from dvrk_marker_interfaces.action import PickPlace


class _Canceled(Exception):
    """Belso jelzes: a kliens megszakitotta a goal-t."""


class PsmPickPlace(Node):

    def __init__(self):
        super().__init__('psm_pick_place')
        p = self.declare_parameter
        p('psm_ns', '/PSM1')
        p('cp_msg_type', 'auto')
        p('speed', 0.02)               # m/s, TCP sebesseg
        p('jaw_speed', 1.0)            # rad/s
        p('dt', 0.01)                  # s, mintaveteli ido
        p('approach_height', 0.02)     # m, ennyivel a targy fole megy eloszor
        p('jaw_open_angle', 0.8)       # rad
        p('jaw_closed_angle', 0.0)     # rad
        p('settle_time', 0.3)          # s, varakozas csipesz-mozgas utan
        p('home_position', [0.0, 0.0, -0.12])
        p('tcp_offset', [0.0, 0.0, 0.0])   # m, measured_cp -> csipesz hegye
        p('pick_offset', [0.0, 0.0, 0.0])  # m, szandekos hiba a megfogasi pontban (kiserlethez)

        self.cg = ReentrantCallbackGroup()
        self.psm = PsmInterface(self, self.get_parameter('psm_ns').value,
                                self.get_parameter('cp_msg_type').value,
                                callback_group=self.cg,
                                tcp_offset=self.get_parameter('tcp_offset').value)
        self._busy = threading.Lock()
        self._cmd_pos = None   # utoljara kikuldott TCP pozicio
        self._cmd_jaw = None
        self._quat = None      # a mozgas alatt tartott orientacio

        self._action = ActionServer(
            self, PickPlace, 'pick_place',
            execute_callback=self.execute_cb,
            goal_callback=self.goal_cb,
            cancel_callback=lambda _: CancelResponse.ACCEPT,
            callback_group=self.cg)
        self.create_service(Trigger, '~/go_home', self.go_home_cb,
                            callback_group=self.cg)
        self.get_logger().info('PickPlace action szerver kesz: /pick_place')

    def par(self, name):
        return self.get_parameter(name).value

    # -------------------------------------------------------------- action
    def goal_cb(self, goal):
        if self._busy.locked():
            self.get_logger().warn('Mar fut egy mozgas, az uj goal-t elutasitom.')
            return GoalResponse.REJECT
        if not self.psm.is_ready():
            self.get_logger().warn(f'A PSM meg nem elerheto, hianyzik: {self.psm.wait_info()}')
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def execute_cb(self, goal_handle):
        result = PickPlace.Result()
        if not self._busy.acquire(blocking=False):
            goal_handle.abort()
            result.message = 'foglalt'
            return result
        try:
            g = goal_handle.request
            pick = np.array([g.pick_position.x, g.pick_position.y, g.pick_position.z])
            pick = pick + np.array(self.par('pick_offset'), float)   # pl. kalibracios hiba
            place = np.array([g.place_position.x, g.place_position.y, g.place_position.z])
            phases = plan_pick_place(
                pick, place, self.par('approach_height'),
                self.par('jaw_open_angle'), self.par('jaw_closed_angle'))
            self._start_motion()
            n = len(phases)
            for i, (name, kind, target) in enumerate(phases):
                self.get_logger().info(f'[{i + 1}/{n}] {name}')

                def on_step(frac, i=i, name=name):
                    if goal_handle.is_cancel_requested:
                        raise _Canceled()
                    fb = PickPlace.Feedback()
                    fb.phase, fb.phase_index, fb.phase_count = name, i, n
                    fb.progress = float((i + frac) / n)
                    goal_handle.publish_feedback(fb)

                if kind == 'tcp':
                    self.move_tcp_to(target, on_step)
                else:
                    self.move_jaw_to(target, on_step)

            goal_handle.succeed()
            result.success, result.message = True, 'Pick & place kesz'
        except _Canceled:
            goal_handle.canceled()
            result.message = 'Megszakitva'
            self.get_logger().warn('A goal-t megszakitottak, a kar megall.')
        except Exception as exc:  # noqa: BLE001 - mindent jelentunk a kliensnek
            goal_handle.abort()
            result.message = f'Hiba: {exc}'
            self.get_logger().error(result.message)
        finally:
            self._busy.release()
        return result

    # ------------------------------------------------------------- service
    def go_home_cb(self, _req, resp):
        if not self.psm.is_ready():
            resp.success, resp.message = False, f'Hianyzik: {self.psm.wait_info()}'
            return resp
        if not self._busy.acquire(blocking=False):
            resp.success, resp.message = False, 'Foglalt (fut egy mozgas)'
            return resp
        try:
            self._start_motion()
            self.move_tcp_to(np.array(self.par('home_position'), float))
            self.move_jaw_to(self.par('jaw_closed_angle'))
            resp.success, resp.message = True, 'Kezdopozicioban'
        finally:
            self._busy.release()
        return resp

    # ---------------------------------------------------- mozgas primitivek
    def _start_motion(self):
        """A mert allapotbol indulunk, es megtartjuk az aktualis orientaciot."""
        self._cmd_pos = self.psm.position.copy()
        self._cmd_jaw = self.psm.jaw
        self._quat = self.psm.orientation.copy()

    def move_tcp_to(self, target, on_step=None):
        """TCP mozgatasa egyenes vonalon ``speed`` sebesseggel (orientacio valtozatlan)."""
        dt = self.par('dt')
        traj = linear_trajectory(self._cmd_pos, target, self.par('speed'), dt)
        for k, point in enumerate(traj):
            self.psm.servo_cp(point, self._quat)
            self._cmd_pos = point
            if on_step and k % 5 == 0:
                on_step(k / len(traj))
            time.sleep(dt)
        if on_step:
            on_step(1.0)

    def move_jaw_to(self, target, on_step=None):
        """Csipesz nyitasa/zarasa linearis trajektoriaval, utana rovid varakozas."""
        dt = self.par('dt')
        traj = scalar_trajectory(self._cmd_jaw, target, self.par('jaw_speed'), dt)
        for k, angle in enumerate(traj):
            self.psm.servo_jaw(angle)
            self._cmd_jaw = float(angle)
            if on_step and k % 5 == 0:
                on_step(k / len(traj))
            time.sleep(dt)
        # hagyunk idot, hogy a mert ertek is utolerje (a marker_server ebbol dont)
        t_end = time.time() + self.par('settle_time')
        while time.time() < t_end:
            if on_step:
                on_step(1.0)
            time.sleep(dt)


def main(args=None):
    rclpy.init(args=args)
    node = PsmPickPlace()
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