"""Fake PSM: egy nagyon egyszerű "kinematikai szimulátor" a dVRK helyett.

Arra jó, hogy a teljes dVRK (cisst/SAW) build nélkül is ki lehessen próbálni
a projektet, pl. egy laptopon vagy WSL-ben. Ugyanazokat a topicokat adja,
mint a valódi dVRK szimulátor:

  publikál:      /PSM1/measured_cp, /PSM1/jaw/measured_js, TF
  feliratkozik:  /PSM1/servo_cp,    /PSM1/jaw/servo_jp

A kapott parancsot sebességkorláttal követi (mintha egy szabályozó lenne),
robotmodellt viszont nem jelenít meg: a TCP-t a marker_server mutatja egy
piros gömbbel.
"""

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from dvrk_interactive_marker.psm_interface import (CP_TYPE_BY_PARAM,
                                                   arrays_to_cp_msg,
                                                   cp_msg_to_arrays)


class FakePsm(Node):

    def __init__(self):
        super().__init__('fake_psm')
        self.declare_parameter('psm_ns', '/PSM1')
        self.declare_parameter('frame_id', 'PSM1_base_link')
        self.declare_parameter('cp_msg_type', 'transform')   # 'pose' | 'transform'
        self.declare_parameter('rate', 100.0)
        self.declare_parameter('max_speed', 0.2)        # m/s
        self.declare_parameter('max_jaw_speed', 4.0)    # rad/s
        self.declare_parameter('initial_position', [0.0, 0.0, -0.12])
        self.declare_parameter('initial_jaw', 0.0)

        ns = '/' + self.get_parameter('psm_ns').value.strip('/')
        self.frame_id = self.get_parameter('frame_id').value
        self.cls = CP_TYPE_BY_PARAM[self.get_parameter('cp_msg_type').value]
        rate = self.get_parameter('rate').value
        self.dt = 1.0 / rate
        self.max_step = self.get_parameter('max_speed').value * self.dt
        self.max_jaw_step = self.get_parameter('max_jaw_speed').value * self.dt

        self.pos = np.array(self.get_parameter('initial_position').value, float)
        # a csipesz "lefelé" néz: 180° forgatás x körül
        self.quat = np.array([1.0, 0.0, 0.0, 0.0])
        self.jaw = float(self.get_parameter('initial_jaw').value)
        self.pos_cmd = self.pos.copy()
        self.jaw_cmd = self.jaw

        self.cp_pub = self.create_publisher(self.cls, ns + '/measured_cp', 10)
        self.jaw_pub = self.create_publisher(JointState, ns + '/jaw/measured_js', 10)
        self.create_subscription(self.cls, ns + '/servo_cp', self.servo_cp_cb, 10)
        self.create_subscription(JointState, ns + '/jaw/servo_jp', self.servo_jaw_cb, 10)

        self.tf_pub = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        self._publish_static_world()

        self.create_timer(self.dt, self.step)
        self.get_logger().info(
            f'Fake PSM elindult ({ns}, {self.cls.__name__}, frame: {self.frame_id})')

    def _publish_static_world(self):
        """world -> PSM1_base_link, hogy az RViz-nek legyen mihez viszonyítania."""
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = 'world'
        t.child_frame_id = self.frame_id
        t.transform.rotation.w = 1.0
        self.static_tf.sendTransform(t)

    def servo_cp_cb(self, msg):
        self.pos_cmd, quat = cp_msg_to_arrays(msg)
        if np.linalg.norm(quat) > 0.5:
            self.quat = quat / np.linalg.norm(quat)

    def servo_jaw_cb(self, msg):
        if msg.position:
            self.jaw_cmd = float(msg.position[0])

    def step(self):
        # pozíció követése sebességkorláttal
        err = self.pos_cmd - self.pos
        dist = np.linalg.norm(err)
        self.pos = self.pos_cmd.copy() if dist <= self.max_step \
            else self.pos + err / dist * self.max_step
        # pofaszög követése
        jerr = self.jaw_cmd - self.jaw
        self.jaw = self.jaw_cmd if abs(jerr) <= self.max_jaw_step \
            else self.jaw + np.sign(jerr) * self.max_jaw_step

        now = self.get_clock().now().to_msg()
        self.cp_pub.publish(arrays_to_cp_msg(self.cls, self.pos, self.quat,
                                             self.frame_id, now))
        js = JointState()
        js.header.stamp = now
        js.name = ['jaw']
        js.position = [self.jaw]
        self.jaw_pub.publish(js)

        t = arrays_to_cp_msg(TransformStamped, self.pos, self.quat, self.frame_id, now)
        t.child_frame_id = 'fake_tcp'
        self.tf_pub.sendTransform(t)


def main(args=None):
    rclpy.init(args=args)
    node = FakePsm()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
