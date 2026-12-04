
import numpy as np
from geometry_msgs.msg import PoseStamped, TransformStamped
from sensor_msgs.msg import JointState

CP_TYPES = {
    'geometry_msgs/msg/PoseStamped': PoseStamped,
    'geometry_msgs/msg/TransformStamped': TransformStamped,
}
CP_TYPE_BY_PARAM = {'pose': PoseStamped, 'transform': TransformStamped}


def cp_msg_to_arrays(msg):
    """PoseStamped vagy TransformStamped -> (pozicio[3], kvaternio[x,y,z,w])."""
    if isinstance(msg, PoseStamped):
        p, q = msg.pose.position, msg.pose.orientation
    else:
        p, q = msg.transform.translation, msg.transform.rotation
    return np.array([p.x, p.y, p.z]), np.array([q.x, q.y, q.z, q.w])


def arrays_to_cp_msg(cls, position, quat, frame_id, stamp):
    """(pozicio, kvaternio) -> a kert tipusu (PoseStamped/TransformStamped) uzenet."""
    msg = cls()
    msg.header.frame_id = frame_id
    msg.header.stamp = stamp
    if cls is PoseStamped:
        p, q = msg.pose.position, msg.pose.orientation
    else:
        p, q = msg.transform.translation, msg.transform.rotation
    p.x, p.y, p.z = (float(v) for v in position)
    q.x, q.y, q.z, q.w = (float(v) for v in quat)
    return msg


class PsmInterface:

    def __init__(self, node, ns='/PSM1', cp_msg_type='auto', read_only=False,
                 callback_group=None, tcp_offset=(0.0, 0.0, 0.0)):
        self._node = node
        # A dVRK measured_cp pontja nem pontosan a csipesz hegye: a hegy ennyivel
        # van arrebb (a bazis frame-ben merve). Kivulrol mindenki a HEGY
        # helyzetet latja (position), es a hegy celpontjat adja meg (servo_cp).
        self._tcp_offset = np.asarray(tcp_offset, dtype=float).reshape(3)
        self._ns = '/' + ns.strip('/')
        self._read_only = read_only
        self._cg = callback_group

        self.position = None      # np.array [x, y, z]
        self.orientation = None   # np.array [x, y, z, w]
        self.jaw = None           # float, rad
        self.frame_id = ''

        self._cp_cls = None
        self._cp_sub = None
        self._cp_pub = None

        self._jaw_sub = node.create_subscription(
            JointState, self._ns + '/jaw/measured_js', self._jaw_cb, 10,
            callback_group=callback_group)
        self._jaw_pub = None if read_only else node.create_publisher(
            JointState, self._ns + '/jaw/servo_jp', 10)

        if cp_msg_type in CP_TYPE_BY_PARAM:
            self._setup_cp(CP_TYPE_BY_PARAM[cp_msg_type])
            self._detect_timer = None
        elif cp_msg_type == 'auto':
            self._detect_timer = node.create_timer(
                0.5, self._detect_cp_type, callback_group=callback_group)
        else:
            raise ValueError("cp_msg_type erteke 'auto', 'pose' vagy 'transform' lehet")

    # --------------------------------------------------------------- allapot
    def is_ready(self):
        return (self._cp_cls is not None and self.position is not None
                and self.jaw is not None)

    def wait_info(self):
        """Ember altal olvashato magyarazat arra, mire varunk meg."""
        missing = []
        if self._cp_cls is None:
            missing.append(f'{self._ns}/measured_cp tipusa (fut a dVRK / fake_psm?)')
        elif self.position is None:
            missing.append(f'{self._ns}/measured_cp uzenet')
        if self.jaw is None:
            missing.append(f'{self._ns}/jaw/measured_js uzenet')
        return ', '.join(missing) if missing else 'semmire'

    # ------------------------------------------------------------ parancsok
    def servo_cp(self, position, quat):
        """A csipesz HEGYET viszi a megadott pontba (az eltolast levonja)."""
        if self._read_only or self._cp_pub is None:
            return
        cp = np.asarray(position, dtype=float) - self._tcp_offset
        msg = arrays_to_cp_msg(self._cp_cls, cp, quat, self.frame_id,
                               self._node.get_clock().now().to_msg())
        self._cp_pub.publish(msg)

    def servo_jaw(self, angle):
        if self._read_only:
            return
        msg = JointState()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.position = [float(angle)]
        self._jaw_pub.publish(msg)

    # ----------------------------------------------------------------- belso
    def _detect_cp_type(self):
        topics = dict(self._node.get_topic_names_and_types())
        candidates = (topics.get(self._ns + '/measured_cp', [])
                      + topics.get(self._ns + '/servo_cp', []))
        for type_name in candidates:
            if type_name in CP_TYPES:
                self._setup_cp(CP_TYPES[type_name])
                self._node.get_logger().info(
                    f'{self._ns}/measured_cp tipusa: {type_name}')
                self._detect_timer.cancel()
                return
        self._node.get_logger().info(
            f'Varakozas a {self._ns}/measured_cp topicra...',
            throttle_duration_sec=5.0)

    def _setup_cp(self, cls):
        self._cp_cls = cls
        self._cp_sub = self._node.create_subscription(
            cls, self._ns + '/measured_cp', self._cp_cb, 10,
            callback_group=self._cg)
        if not self._read_only:
            self._cp_pub = self._node.create_publisher(
                cls, self._ns + '/servo_cp', 10)

    def _cp_cb(self, msg):
        cp, self.orientation = cp_msg_to_arrays(msg)
        self.position = cp + self._tcp_offset      # a csipesz hegye
        self.frame_id = msg.header.frame_id

    def _jaw_cb(self, msg):
        if msg.position:
            self.jaw = float(msg.position[0])