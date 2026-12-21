#!/usr/bin/env python3
"""AS2 Web HMI 后端：ROS2 订阅 + aiohttp/WebSocket + 静态页面。"""
import asyncio, json, math, threading, time, os, uuid
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rclpy.executors import MultiThreadedExecutor
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import PointCloud2, PointField
from geometry_msgs.msg import Twist, PoseStamped, PoseWithCovarianceStamped, PoseArray, Pose
from std_msgs.msg import Bool, Float32, String
from std_srvs.srv import Trigger
from diagnostic_msgs.msg import DiagnosticArray
from aiohttp import web, WSMsgType
import tf2_ros

from ament_index_python.packages import get_package_share_directory, PackageNotFoundError

try:
    WEB_DIR = os.path.join(get_package_share_directory('as2_hmi'), 'static')
except PackageNotFoundError:
    WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')
DATA_DIR = '/home/unitree/ros2_ws/as2_nav/data'
DEFAULT_POINTS = os.path.join(DATA_DIR, 'points.json')
DEFAULT_MAP_IMAGE = os.path.join(DATA_DIR, 'map.png')
DEFAULT_MAP_META = os.path.join(DATA_DIR, 'map_meta.json')
DEFAULT_SPEED = 0.5
DEFAULT_LEASE_PATH = '/tmp/as2_motion_lease.json'
NAV_LEASE_TTL_S = 3.0
_LEASE_LOCK = threading.Lock()
_LEASE_SEQ = 0
_LAST_NAV_RENEW_T = 0.0


def get_motion_lease_path():
    return os.environ.get('AS2_MOTION_LEASE_PATH', DEFAULT_LEASE_PATH)


def _read_motion_lease_raw(path):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _write_motion_lease_atomic(path, data):
    parent = os.path.dirname(path) or '/tmp'
    os.makedirs(parent, exist_ok=True)
    tmp = '%s.%d.%d.%s.tmp' % (path, os.getpid(), threading.get_ident(), uuid.uuid4().hex[:6])
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=True)
        f.flush()
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o666)
    except OSError:
        pass


def _safe_lease_seq(cur):
    """Parse lease 'seq' defensively: a corrupt lease must never crash NAV lease acquire/release."""
    if not isinstance(cur, dict):
        return 0
    try:
        return int(cur.get('seq', 0) or 0)
    except (TypeError, ValueError):
        return 0


def acquire_nav_lease(reason='as2_nav', ttl_s=NAV_LEASE_TTL_S, now=None):
    global _LEASE_SEQ, _LAST_NAV_RENEW_T
    path = get_motion_lease_path()
    t = time.time() if now is None else float(now)
    with _LEASE_LOCK:
        cur = _read_motion_lease_raw(path)
        prev_seq = _safe_lease_seq(cur)
        _LEASE_SEQ = max(_LEASE_SEQ + 1, prev_seq + 1)
        payload = {
            'owner': 'NAV',
            'updated_at': t,
            'expires_at': t + float(ttl_s),
            'pid': os.getpid(),
            'reason': str(reason),
            'seq': _LEASE_SEQ,
        }
        _write_motion_lease_atomic(path, payload)
        _LAST_NAV_RENEW_T = t
    return payload


def release_nav_lease(reason='as2_nav_idle', now=None):
    global _LEASE_SEQ, _LAST_NAV_RENEW_T
    path = get_motion_lease_path()
    t = time.time() if now is None else float(now)
    with _LEASE_LOCK:
        cur = _read_motion_lease_raw(path)
        cur_owner = str(cur.get('owner', '') or '').strip()
        if cur_owner and cur_owner != 'NAV':
            return False
        prev_seq = _safe_lease_seq(cur)
        _LEASE_SEQ = max(_LEASE_SEQ + 1, prev_seq + 1)
        payload = {
            'owner': 'IDLE',
            'updated_at': t,
            'expires_at': 0.0,
            'pid': os.getpid(),
            'reason': str(reason),
            'seq': _LEASE_SEQ,
        }
        _write_motion_lease_atomic(path, payload)
        _LAST_NAV_RENEW_T = 0.0
    return True


def sync_nav_lease_for_state(state, node, now=None):
    """Renew NAV lease while started or aligning (and not estopped); release when stopped/idle."""
    global _LAST_NAV_RENEW_T
    t = time.time() if now is None else float(now)
    with state['lock']:
        managed = bool(state.get('nav_lease_active', False))
        active = bool(state.get('started', False) or state.get('aligning', False))
    if not managed:
        return
    if active and not bool(getattr(node, 'estop', False)):
        if (t - _LAST_NAV_RENEW_T) >= 0.5:
            acquire_nav_lease(reason='as2_nav_active', now=t)
    else:
        with state['lock']:
            state['nav_lease_active'] = False
        path = get_motion_lease_path()
        cur = _read_motion_lease_raw(path)
        if str(cur.get('owner', '') or '').strip() == 'NAV':
            release_nav_lease(reason='as2_nav_estop' if getattr(node, 'estop', False) else 'as2_nav_idle', now=t)

def load_points(path):
    try:
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, list):
            return [p for p in data if isinstance(p, dict) and 'name' in p and 'x' in p and 'y' in p]
    except Exception:
        pass
    return []

def save_points(points, path):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(points, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)



def quat_to_matrix(x, y, z, w):
    xx, yy, zz = x*x, y*y, z*z
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z
    return np.array([
        [1-2*(yy+zz), 2*(xy-wz), 2*(xz+wy)],
        [2*(xy+wz), 1-2*(xx+zz), 2*(yz-wx)],
        [2*(xz-wy), 2*(yz+wx), 1-2*(xx+yy)],
    ])


def make_cloud_msg(header, pts):
    out = PointCloud2()
    out.header = header
    out.height = 1
    out.width = len(pts)
    out.fields = [PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
                  PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
                  PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1)]
    out.point_step = 12
    out.row_step = 12 * len(pts)
    out.is_bigendian = False
    out.is_dense = True
    out.data = np.asarray(pts, dtype='<f4').tobytes()
    return out


def tf_transformations_quaternion_from_yaw(yaw):
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


def rpy_of(q):
    sinr_cosp = 2.0 * (q.w * q.x + q.y * q.z)
    cosr_cosp = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (q.w * q.y - q.z * q.x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
    yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    return roll, pitch, yaw


def yaw_of(q):
    return math.atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))

class RosNode(Node):
    def __init__(self, state):
        super().__init__('as2_hmi_backend')
        self.state = state
        self.estop = False
        self.speed = DEFAULT_SPEED
        self.points_file = self.declare_parameter('points_file', DEFAULT_POINTS).value
        self.map_image = self.declare_parameter('map_image', DEFAULT_MAP_IMAGE).value
        self.map_meta = self.declare_parameter('map_meta', DEFAULT_MAP_META).value
        self.http_port = int(self.declare_parameter('http_port', 8080).value)
        # 旧栈接口：位姿 / 世界点云 / 路径（桥负责发布）
        self.create_subscription(Odometry, '/body_pose', self.on_pose, qos_profile_sensor_data)
        self.create_subscription(PointCloud2, '/lio/cloud_world', self.on_cloud,
                                 qos_profile_sensor_data)
        self.create_subscription(Path, '/pct_path', self.on_path, 10)
        self.create_subscription(Twist, '/cmd_vel', self.on_cmd_vel, qos_profile_sensor_data)
        self.last_motion_t = 0.0
        self.last_recover_t = 0.0
        self.recover_count = 0
        self.create_subscription(PointCloud2, '/filtered_cloud',
                                 self.on_filtered_cloud, qos_profile_sensor_data)
        self.cloud_stamp = None
        self.filtered_wall_t = 0.0
        self.pub_init = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)
        self.pct_start_topic = self.declare_parameter('pct_start_topic', '/initialpose').value
        self.pub_pct_start = (
            self.pub_init if self.pct_start_topic == '/initialpose'
            else self.create_publisher(PoseWithCovarianceStamped, self.pct_start_topic, 10)
        )
        self.pub_goal = self.create_publisher(PoseStamped, '/goal_pose', 10)
        self.pub_estop = self.create_publisher(Bool, '/estop', 10)
        self.pub_speed = self.create_publisher(Float32, '/speed_limit', 10)
        self.pub_align_enable = self.create_publisher(Bool, '/align_enable', 10)
        self.pub_align_cmd = self.create_publisher(Twist, '/align_cmd_vel', 10)
        self.relocalize_service = self.declare_parameter(
            'relocalize_service', '/global_localization_node/query').value
        self.candidates_topic = self.declare_parameter(
            'candidates_topic', '/global_localization_node/candidates').value
        self.map_switch_topic = self.declare_parameter('map_switch_topic', '/map_switch').value
        self.auto_relocalize = bool(self.declare_parameter('auto_relocalize', True).value)
        self.relocalize_retry_sec = float(
            self.declare_parameter('relocalize_retry_sec', 30.0).value)

        self.reloc_client = self.create_client(Trigger, self.relocalize_service)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(PoseArray, self.candidates_topic, self.on_candidates, latched)
        self.create_subscription(DiagnosticArray, '/alignment_status',
                                 self.on_alignment_status, latched)
        self.create_subscription(Bool, '/reinitialization_requested',
                                 self.on_reinit_requested, latched)
        self.create_subscription(Bool, '/elevator_fsm/in_transit',
                                 self.on_in_transit, latched)
        self.create_subscription(String, '/elevator_fsm/state',
                                 self.on_fsm_state, latched)
        self.create_subscription(String, '/elevator_fsm/floor_switch',
                                 self.on_floor_switch, latched)
        self.create_subscription(String, '/elevator_fsm/request_relocalize',
                                 self.on_request_relocalize, 10)
        self.pub_map_switch = self.create_publisher(String, self.map_switch_topic, 10)
        self.pub_manual_floor = self.create_publisher(String, '/elevator_fsm/manual_floor', 10)

        self.candidates = []
        self.reloc_busy = False
        self.in_transit = False
        self.last_reloc_attempt = 0.0
        self.cloud_msg = None
        self.last_cloud_t = 0.0
        self.cloud_wall_t = 0.0
        self.align_fitness = None
        self.align_rejected = 0
        self.align_level = 0
        self.align_wall_t = 0.0
        self.bad_align_streak = 0
        self.reinit_requested = False
        self.get_logger().info(
            'HMI backend ROS node ready (relocalize service: %s)' % self.relocalize_service)

    def on_pose(self, m):
        p = m.pose.pose.position
        roll, pitch, yaw = rpy_of(m.pose.pose.orientation)
        with self.state['lock']:
            self.state['pose'] = {'x': p.x, 'y': p.y, 'z': p.z,
                                  'roll': roll, 'pitch': pitch, 'yaw': yaw,
                                  't': time.time()}

    def on_alignment_status(self, m):
        if not m.status:
            return
        st = m.status[0]
        lvl = st.level
        if isinstance(lvl, (bytes, bytearray)):
            level = int.from_bytes(lvl, 'little')
        elif isinstance(lvl, str):
            level = ord(lvl) if len(lvl) == 1 else int(lvl)
        else:
            level = int(lvl)
        vals = {kv.key: kv.value for kv in st.values}
        fitness = None
        if 'fitness_score' in vals:
            try:
                fitness = float(vals['fitness_score'])
            except (TypeError, ValueError):
                fitness = None
        rejected = 0
        if 'consecutive_rejected_updates' in vals:
            try:
                rejected = int(float(vals['consecutive_rejected_updates']))
            except (TypeError, ValueError):
                rejected = 0
        self.align_level = level
        self.align_fitness = fitness
        self.align_rejected = rejected
        self.align_wall_t = time.time()
        bad_fit = fitness is not None and (not math.isfinite(fitness) or fitness > 1.0)
        if level >= 2 or rejected >= 5 or bad_fit:
            self.bad_align_streak += 1
        elif level == 0 and fitness is not None and math.isfinite(fitness) and fitness < 0.05:
            self.bad_align_streak = 0

    def on_reinit_requested(self, m):
        self.reinit_requested = bool(m.data)

    def on_in_transit(self, m):
        self.in_transit = bool(m.data)
        with self.state['lock']:
            self.state['in_transit'] = self.in_transit

    def on_fsm_state(self, m):
        try:
            data = json.loads(m.data)
        except Exception:
            return
        with self.state['lock']:
            self.state['fsm_enabled'] = bool(data.get('enabled', False))
            if 'auto_entry_enabled' in data:
                self.state['auto_entry_enabled'] = bool(data.get('auto_entry_enabled', False))
            self.state['fsm_state'] = str(data.get('state', ''))
            self.state['fsm_msg'] = str(data.get('message', ''))
            if 'in_transit' in data:
                self.in_transit = bool(data.get('in_transit', False))
                self.state['in_transit'] = self.in_transit
            else:
                self.state['in_transit'] = bool(data.get('in_transit', False))
            if data.get('floors'):
                self.state['floors'] = list(data.get('floors'))
            if data.get('current_floor') and not self.state.get('floor_id'):
                self.state['floor_id'] = str(data.get('current_floor'))
            if data.get('last_dz_m') is not None:
                self.state['last_dz_m'] = data.get('last_dz_m')
            if data.get('last_dyaw_deg') is not None:
                self.state['last_dyaw_deg'] = data.get('last_dyaw_deg')
            if isinstance(data.get('zupt'), dict):
                self.state['fsm_zupt'] = dict(data['zupt'])
            if isinstance(data.get('cabin'), dict):
                self.state['fsm_cabin'] = dict(data['cabin'])

    def on_floor_switch(self, m):
        try:
            data = json.loads(m.data)
        except Exception as e:
            self.get_logger().warn('invalid floor_switch json: %s' % e)
            return
        floor_id = str(data.get('floor_id', '')).strip()
        map_img = str(data.get('map_image', '') or '').strip()
        map_meta = str(data.get('map_meta', '') or '').strip()
        pts_file = str(data.get('points_file', '') or '').strip()
        map_pcd = str(data.get('map_pcd', '') or '').strip()
        if map_img and os.path.isfile(map_img):
            self.map_image = map_img
        if map_meta and os.path.isfile(map_meta):
            self.map_meta = map_meta
        new_pts = None
        if pts_file:
            self.points_file = pts_file
            new_pts = load_points(pts_file)
        with self.state['lock']:
            if floor_id:
                self.state['floor_id'] = floor_id
            if map_pcd:
                self.state['map_path'] = map_pcd
            if new_pts is not None:
                self.state['points'] = new_pts
            self.state['goal'] = None
            self.state['started'] = False
            self.state['path'] = []
            self.state['aligning'] = False
            self.state['aligned_goal'] = False
            self.state['align_hold'] = 0
            self.state['floor_version'] = int(self.state.get('floor_version', 1)) + 1
            self.state['reloc_msg'] = '已切换至楼层：%s' % (floor_id or map_pcd)
        self.bad_align_streak = 0
        self.reinit_requested = False
        self.publish_align(0.0, 0.0, 0.0)
        self.set_align_enable(True)
        release_nav_lease(reason='as2_nav_floor_switch')
        self.get_logger().info(
            'HMI switched floor -> %s (img=%s, meta=%s, pts=%s)'
            % (floor_id, self.map_image, self.map_meta, self.points_file))

    def set_manual_floor(self, floor_id, use_prior=True):
        m = String()
        m.data = json.dumps({'floor_id': str(floor_id), 'use_prior': bool(use_prior)})
        self.pub_manual_floor.publish(m)
        self.get_logger().info('manual floor requested: %s' % floor_id)

    def on_request_relocalize(self, m):
        floor_id = ''
        reason = ''
        try:
            data = json.loads(m.data) if m.data else {}
            floor_id = str(data.get('floor_id', '') or '')
            reason = str(data.get('reason', '') or '')
        except Exception:
            pass
        self.get_logger().info(
            'FSM requested stationary G2 relocalize (floor=%s, reason=%s)' % (floor_id, reason))

        def _wait_and_trigger():
            deadline = time.time() + 10.0
            while time.time() < deadline:
                try:
                    if self.reloc_client.wait_for_service(timeout_sec=0.5):
                        break
                except Exception:
                    time.sleep(0.2)
            self.trigger_relocalize()

        threading.Thread(target=_wait_and_trigger, daemon=True).start()

    def on_cloud(self, m):
        self.cloud_msg = m
        self.last_cloud_t = time.time()

    def on_cmd_vel(self, m):
        if abs(m.linear.x) + abs(m.linear.y) + abs(m.angular.z) > 0.02:
            self.last_motion_t = time.time()

    def republish_goal(self):
        with self.state['lock']:
            goal = self.state.get('goal')
        if goal is None:
            return
        g = PoseStamped()
        g.header.frame_id = 'world'
        g.header.stamp = self.get_clock().now().to_msg()
        g.pose.position.x = float(goal['x'])
        g.pose.position.y = float(goal['y'])
        yaw = goal.get('yaw')
        if yaw is not None:
            q = tf_transformations_quaternion_from_yaw(float(yaw))
            g.pose.orientation.x = q[0]; g.pose.orientation.y = q[1]
            g.pose.orientation.z = q[2]; g.pose.orientation.w = q[3]
        else:
            g.pose.orientation.w = 1.0
        self.pub_goal.publish(g)
        self.get_logger().info('republish goal (%.2f, %.2f)' % (goal['x'], goal['y']))

    def on_filtered_cloud(self, m):
        self.filtered_wall_t = time.time()
        self.cloud_stamp = m.header.stamp
        self.cloud_wall_t = time.time()

    def on_path(self, m):
        pts = [[round(p.pose.position.x, 3), round(p.pose.position.y, 3)] for p in m.poses]
        with self.state['lock']:
            self.state['path'] = pts
            self.state['path_t'] = time.time()

    def parse_cloud(self):
        m = self.cloud_msg
        if m is None or m.width * m.height == 0:
            return None
        names = {f.name: f for f in m.fields}
        if not all(k in names for k in ('x', 'y', 'z')):
            return None
        n, step = m.width * m.height, m.point_step
        raw = np.frombuffer(m.data, dtype=np.uint8)
        arr = np.lib.stride_tricks.as_strided(raw, shape=(n, step), strides=(step, 1))
        def get(name):
            off = names[name].offset
            return arr[:, off:off+4].copy().view('<f4').ravel()
        x, y, z = get('x'), get('y'), get('z')
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        x, y, z = x[ok], y[ok], z[ok]
        band = (z > -0.3) & (z < 1.5)
        x, y = x[band], y[band]
        if x.size == 0:
            return []
        vox = 0.10
        key = (np.floor(x / vox).astype(np.int64) << 32) ^ (np.floor(y / vox).astype(np.int64) & 0xffffffff)
        _, idx = np.unique(key, return_index=True)
        x, y = x[idx], y[idx]
        if x.size > 3000:
            step_i = max(1, x.size // 3000)
            x, y = x[::step_i], y[::step_i]
        return [[round(float(a), 2), round(float(b), 2)] for a, b in zip(x, y)]

    def publish_start(self):
        with self.state['lock']:
            pose = self.state.get('pose')
            goal = self.state.get('goal')
        if not pose or not goal:
            return False
        init = PoseWithCovarianceStamped()
        init.header.frame_id = 'world'
        init.header.stamp = self.get_clock().now().to_msg()
        init.pose.pose.position.x = pose['x']
        init.pose.pose.position.y = pose['y']
        init.pose.pose.position.z = pose['z']
        init.pose.pose.orientation.z = math.sin(pose['yaw']/2)
        init.pose.pose.orientation.w = math.cos(pose['yaw']/2)
        self.pub_pct_start.publish(init)
        time.sleep(0.15)
        g = PoseStamped()
        g.header.frame_id = 'world'
        g.header.stamp = self.get_clock().now().to_msg()
        g.pose.position.x = goal['x']
        g.pose.position.y = goal['y']
        g.pose.position.z = float(pose.get('z', -0.08))
        gyaw = goal['yaw'] if goal.get('yaw') is not None else 0.0
        g.pose.orientation.z = math.sin(gyaw/2)
        g.pose.orientation.w = math.cos(gyaw/2)
        self.pub_goal.publish(g)
        return True

    def set_estop(self, value):
        self.estop = value
        msg = Bool(); msg.data = value
        self.pub_estop.publish(msg)

    def set_align_enable(self, value):
        msg = Bool(); msg.data = value
        self.pub_align_enable.publish(msg)

    def publish_align(self, vx=0.0, vy=0.0, wz=0.0):
        msg = Twist()
        msg.linear.x = float(vx)
        msg.linear.y = float(vy)
        msg.angular.z = float(wz)
        self.pub_align_cmd.publish(msg)

    def set_speed(self, value):
        self.speed = max(0.1, min(0.5, float(value)))
        msg = Float32(); msg.data = self.speed
        self.pub_speed.publish(msg)

    def on_candidates(self, m):
        self.candidates = list(m.poses)

    def _publish_initial_pose(self, pose):
        if self.cloud_stamp is None:
            self.get_logger().warn(
                'skip _publish_initial_pose: cloud_stamp is None (refusing Unix clock)')
            return False
        init = PoseWithCovarianceStamped()
        init.header.frame_id = 'world'
        init.header.stamp = self.cloud_stamp
        init.pose.pose = pose
        self.pub_init.publish(init)
        return True

    def switch_map(self, path):
        msg = String()
        msg.data = path
        self.pub_map_switch.publish(msg)
        with self.state['lock']:
            self.state['map_path'] = path
        self.get_logger().info('map switch requested: %s' % path)

    def trigger_relocalize(self):
        if self.reloc_busy:
            return False
        self.reloc_busy = True
        self.last_reloc_attempt = time.time()
        with self.state['lock']:
            self.state['relocalizing'] = True
            self.state['reloc_msg'] = '请求全局重定位...'
        threading.Thread(target=self._do_relocalize, daemon=True).start()
        return True

    # ---------- 重定位：多查询一致性投票 ----------
    def _query_once(self, topn=5):
        self.candidates = []
        fut = self.reloc_client.call_async(Trigger.Request())
        t0 = time.time()
        while not fut.done() and time.time() - t0 < 90.0:
            time.sleep(0.05)
        if not fut.done():
            return [], 'query timeout'
        res = fut.result()
        if res is None or not res.success:
            return [], (res.message if res else 'no response')
        for _ in range(20):
            if self.candidates:
                break
            time.sleep(0.05)
        if self.candidates:
            return list(self.candidates[:topn]), ''
        cands = []
        try:
            data = json.loads(res.message)
            for c in (data.get('candidates') or [])[:topn]:
                p = Pose()
                p.position.x = float(c['x'])
                p.position.y = float(c['y'])
                p.position.z = float(c.get('z', 0.0))
                r = math.radians(float(c.get('roll_deg', 0.0)))
                pt = math.radians(float(c.get('pitch_deg', 0.0)))
                yw = math.radians(float(c.get('yaw_deg', 0.0)))
                cy, sy = math.cos(yw * 0.5), math.sin(yw * 0.5)
                cp, sp = math.cos(pt * 0.5), math.sin(pt * 0.5)
                cr, sr = math.cos(r * 0.5), math.sin(r * 0.5)
                p.orientation.x = sr * cp * cy - cr * sp * sy
                p.orientation.y = cr * sp * cy + sr * cp * sy
                p.orientation.z = cr * cp * sy - sr * sp * cy
                p.orientation.w = cr * cp * cy + sr * sp * sy
                cands.append(p)
        except Exception:
            pass
        return cands, ''

    @staticmethod
    def _yaw_deg(q):
        return math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    @staticmethod
    def _wrap_deg(a):
        return (a + 180.0) % 360.0 - 180.0

    def _cluster(self, queries):
        clusters = []
        for qi, cands in enumerate(queries):
            for rank, p in enumerate(cands):
                yaw = self._yaw_deg(p.orientation)
                placed = False
                for cl in clusters:
                    dx = p.position.x - cl['x']
                    dy = p.position.y - cl['y']
                    dyaw = self._wrap_deg(yaw - cl['yaw'])
                    if math.hypot(dx, dy) < 0.8 and abs(dyaw) < 20.0:
                        cl['members'].append((qi, rank, p, yaw))
                        xs = [m[2].position.x for m in cl['members']]
                        ys = [m[2].position.y for m in cl['members']]
                        zs = [m[2].position.z for m in cl['members']]
                        ws = [m[3] for m in cl['members']]
                        # yaw 平均（处理绕圈）
                        ref = ws[0]
                        ws2 = [ref + self._wrap_deg(w - ref) for w in ws]
                        cl['x'] = sum(xs) / len(xs)
                        cl['y'] = sum(ys) / len(ys)
                        cl['z'] = sum(zs) / len(zs)
                        cl['yaw'] = sum(ws2) / len(ws2)
                        placed = True
                        break
                if not placed:
                    clusters.append({'x': p.position.x, 'y': p.position.y,
                                     'z': p.position.z, 'yaw': yaw,
                                     'members': [(qi, rank, p, yaw)]})
        for cl in clusters:
            votes = len(set(m[0] for m in cl['members']))
            top_bonus = sum(1.0 for m in cl['members'] if m[1] == 0)
            cl['votes'] = votes
            cl['weight'] = votes + 0.5 * top_bonus
        clusters.sort(key=lambda c: -c['weight'])
        return clusters

    def _publish_xyz_yaw(self, x, y, z, yaw_deg):
        pose = Pose()
        pose.position.x = float(x)
        pose.position.y = float(y)
        pose.position.z = float(z)
        yaw = math.radians(yaw_deg)
        pose.orientation.z = math.sin(yaw / 2.0)
        pose.orientation.w = math.cos(yaw / 2.0)
        return self._publish_initial_pose(pose)

    def _pose_matches(self, x, y, yaw_deg, after_t=0.0):
        with self.state['lock']:
            pose = self.state.get('pose')
        if pose is None or pose['t'] <= after_t + 0.3:
            return False
        if abs(math.degrees(pose.get('roll', 0.0))) >= 25.0:
            return False
        if abs(math.degrees(pose.get('pitch', 0.0))) >= 25.0:
            return False
        dx = pose['x'] - x
        dy = pose['y'] - y
        dyaw = self._wrap_deg(math.degrees(pose['yaw']) - yaw_deg)
        if math.hypot(dx, dy) >= 0.8 or abs(dyaw) >= 25.0:
            return False
        if time.time() - self.align_wall_t < 2.0 and self.align_fitness is not None:
            if not math.isfinite(self.align_fitness) or self.align_fitness >= 0.05:
                return False
        return True

    def _do_relocalize(self):
        err = None
        try:
            if not self.reloc_client.wait_for_service(timeout_sec=5.0):
                raise RuntimeError('重定位服务不可用（G2 未启动？）')
            # 等过滤点云就绪（G2 的输入）
            t0 = time.time()
            while time.time() - t0 < 10.0:
                if time.time() - getattr(self, 'filtered_wall_t', 0.0) < 2.0:
                    break
                time.sleep(0.2)
            accepted = False
            for attempt in range(3):
                with self.state['lock']:
                    self.state['reloc_msg'] = '第 %d 轮：多查询一致性检查...' % (attempt + 1)
                queries = []
                for _ in range(3):
                    cands, qerr = self._query_once()
                    if cands:
                        queries.append(cands)
                    time.sleep(0.2)
                if not queries:
                    continue
                clusters = self._cluster(queries)
                if not clusters:
                    continue
                for idx, cl in enumerate(clusters[:3]):
                    with self.state['lock']:
                        self.state['reloc_msg'] = (
                            '候选 %d/%d（%d 票, 权重 %.1f），位置 (%.2f, %.2f, %.2f)'
                            % (idx + 1, min(3, len(clusters)), cl['votes'], cl['weight'],
                               cl['x'], cl['y'], cl['z']))
                    t_pub = time.time()
                    if not self._publish_xyz_yaw(cl['x'], cl['y'], cl['z'], cl['yaw']):
                        continue
                    time.sleep(2.5)
                    if self._pose_matches(cl['x'], cl['y'], cl['yaw'], after_t=t_pub):
                        accepted = True
                        self.bad_align_streak = 0
                        self.reinit_requested = False
                        fit_txt = (', fitness=%.3f' % self.align_fitness
                                   if (time.time() - self.align_wall_t < 2.0 and self.align_fitness is not None)
                                   else '')
                        with self.state['lock']:
                            self.state['reloc_msg'] = (
                                '重定位成功：%d 票 (%.2f, %.2f, %.0f°%s)'
                                % (cl['votes'], cl['x'], cl['y'], cl['yaw'], fit_txt))
                        break
                if accepted:
                    break
            if not accepted:
                raise RuntimeError('多轮查询未得到一致且可跟踪的位姿')
        except Exception as e:
            err = str(e)
            self.get_logger().warn('relocalize failed: %s' % err)
        finally:
            with self.state['lock']:
                self.state['relocalizing'] = False
                if err:
                    self.state['reloc_msg'] = '重定位失败: ' + err
            self.reloc_busy = False


def state_snapshot(state, node, cloud):
    with state['lock']:
        pose = state.get('pose')
        path = list(state.get('path', []))
        goal = state.get('goal')
        started = state.get('started', False)
        precision_mode = bool(state.get('precision_mode', False))
        aligning = state.get('aligning', False)
        points = list(state.get('points', []))
        relocalizing = bool(state.get('relocalizing', False))
        reloc_msg = state.get('reloc_msg', '')
        map_path = state.get('map_path', '')
        floor_id = state.get('floor_id', '')
        floor_version = int(state.get('floor_version', 1))
        floors = list(state.get('floors', []))
        fsm_enabled = bool(state.get('fsm_enabled', False))
        auto_entry_enabled = bool(state.get('auto_entry_enabled', False))
        fsm_state = state.get('fsm_state', '')
        fsm_msg = state.get('fsm_msg', '')
        in_transit = bool(state.get('in_transit', False) or getattr(node, 'in_transit', False))
        last_dz_m = state.get('last_dz_m')
        last_dyaw_deg = state.get('last_dyaw_deg')
        fsm_zupt = dict(state['fsm_zupt']) if isinstance(state.get('fsm_zupt'), dict) else None
        fsm_cabin = dict(state['fsm_cabin']) if isinstance(state.get('fsm_cabin'), dict) else None
        status = 'IDLE'
        dist = None
        if node.estop:
            status = 'ESTOP'
        elif in_transit:
            status = 'ELEVATOR'
        elif getattr(node, 'reloc_busy', False) or relocalizing:
            status = 'RELOCALIZING'
        elif pose is None:
            status = 'NO_POSE'
        elif goal and pose and started:
            dist = math.hypot(pose['x']-goal['x'], pose['y']-goal['y'])
            if aligning:
                status = 'ALIGNING'
            elif precision_mode and dist < 0.30:
                status = 'ARRIVED'
                if not state.get('aligned_goal'):
                    state['aligning'] = True
                    state['align_is_precision'] = True
                    state['align_deadline'] = time.time() + 20.0
                    state['align_hold'] = 0
                    state['aligned_goal'] = True
            elif not precision_mode and dist < 0.25:
                status = 'ARRIVED'
                if goal.get('yaw') is not None and not state.get('aligned_goal'):
                    state['aligning'] = True
                    state['align_is_precision'] = False
                    state['align_deadline'] = time.time() + 6.0
                    state['aligned_goal'] = True
            elif path:
                status = 'MOVING'
            else:
                status = 'PLANNING'
        elif goal:
            status = 'READY'
    return {
        'type': 'state',
        'pose': pose,
        'points': points,
        'path': path,
        'goal': goal,
        'status': status,
        'dist': dist,
        'speed': node.speed,
        'estop': node.estop,
        'precision_mode': precision_mode,
        'relocalizing': relocalizing,
        'reloc_msg': fsm_msg if (in_transit and fsm_msg) else reloc_msg,
        'map_path': map_path,
        'floor_id': floor_id,
        'floor_version': floor_version,
        'floors': floors,
        'fsm_enabled': fsm_enabled,
        'auto_entry_enabled': auto_entry_enabled,
        'fsm_state': fsm_state,
        'fsm_msg': fsm_msg,
        'in_transit': in_transit,
        'last_dz_m': last_dz_m,
        'last_dyaw_deg': last_dyaw_deg,
        'fsm_zupt': fsm_zupt,
        'fsm_cabin': fsm_cabin,
        'cloud': cloud,
    }

async def ws_handler(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    node = request.app['node']
    state = request.app['state']

    async def sender():
        while not ws.closed:
            cloud = node.parse_cloud()
            await ws.send_json(state_snapshot(state, node, cloud))
            await asyncio.sleep(0.1)

    sender_task = asyncio.create_task(sender())
    try:
        async for msg in ws:
            if msg.type != WSMsgType.TEXT:
                continue
            try:
                cmd = json.loads(msg.data)
            except Exception:
                continue
            t = cmd.get('type')
            if t == 'goal':
                with state['lock']:
                    yaw = cmd.get('yaw')
                    state['goal'] = {'x': float(cmd['x']), 'y': float(cmd['y']),
                                     'yaw': None if yaw is None else float(yaw)}
                    state['started'] = False
                    state['path'] = []
                    state['aligned_goal'] = False
                    state['aligning'] = False
                    state['align_hold'] = 0
                node.publish_align(0.0, 0.0, 0.0)
                node.set_align_enable(True)
            elif t == 'start':
                acquire_nav_lease(reason='as2_nav_start')
                node.recover_count = 0
                node.publish_align(0.0, 0.0, 0.0)
                node.set_align_enable(True)
                node.set_estop(False)
                direct_dock = False
                with state['lock']:
                    state['nav_lease_active'] = True
                    state['aligned_goal'] = False
                    state['aligning'] = False
                    state['align_hold'] = 0
                    pose = state.get('pose')
                    goal = state.get('goal')
                    if (bool(state.get('precision_mode', False))
                            and pose is not None and goal is not None
                            and math.hypot(pose['x'] - goal['x'], pose['y'] - goal['y']) < 0.30):
                        state['started'] = True
                        state['aligning'] = True
                        state['align_is_precision'] = True
                        state['align_deadline'] = time.time() + 20.0
                        state['align_hold'] = 0
                        state['aligned_goal'] = True
                        direct_dock = True
                if not direct_dock:
                    ok = await asyncio.get_event_loop().run_in_executor(None, node.publish_start)
                    if ok:
                        await asyncio.sleep(0.30)
                        release_align = False
                        with state['lock']:
                            if state.get('goal') is not None and not node.estop:
                                state['started'] = True
                                release_align = True
                        if release_align:
                            node.set_align_enable(False)
                            acquire_nav_lease(reason='as2_nav_started')
                    else:
                        with state['lock']:
                            state['nav_lease_active'] = False
                        release_nav_lease(reason='as2_nav_start_failed')
            elif t == 'precision_mode':
                enabled = bool(cmd.get('enabled', False))
                with state['lock']:
                    state['precision_mode'] = enabled
                node.get_logger().info('precision_mode = %s' % enabled)
            elif t == 'stop':
                node.set_estop(True)
                node.publish_align(0.0, 0.0, 0.0)
                node.set_align_enable(True)
                with state['lock']:
                    state['aligning'] = False
                    state['started'] = False
                    state['align_hold'] = 0
                    state['nav_lease_active'] = False
                release_nav_lease(reason='as2_nav_stop')
            elif t == 'resume':
                node.set_estop(False)
            elif t == 'clear':
                node.publish_align(0.0, 0.0, 0.0)
                node.set_align_enable(True)
                with state['lock']:
                    state['goal'] = None
                    state['started'] = False
                    state['path'] = []
                    state['aligning'] = False
                    state['aligned_goal'] = False
                    state['align_hold'] = 0
                    state['nav_lease_active'] = False
                release_nav_lease(reason='as2_nav_clear')
            elif t == 'speed':
                node.set_speed(cmd.get('value', DEFAULT_SPEED))
            elif t == 'relocalize':
                node.trigger_relocalize()
            elif t == 'switch_map':
                path = str(cmd.get('path', '')).strip()
                if path:
                    node.switch_map(path)
            elif t == 'set_floor':
                fid = str(cmd.get('floor_id', '')).strip()
                if fid:
                    node.set_manual_floor(fid, use_prior=bool(cmd.get('use_prior', True)))
            elif t == 'save_point':
                name = str(cmd.get('name', '')).strip()
                if name:
                    yaw = cmd.get('yaw')
                    pt = {'name': name, 'x': float(cmd['x']), 'y': float(cmd['y']),
                          'yaw': None if yaw is None else float(yaw)}
                    with state['lock']:
                        pts = [p for p in state.get('points', []) if p['name'] != name]
                        pts.append(pt)
                        state['points'] = pts
                        snapshot = list(pts)
                    save_points(snapshot, node.points_file)
            elif t == 'delete_point':
                name = str(cmd.get('name', '')).strip()
                with state['lock']:
                    pts = [p for p in state.get('points', []) if p['name'] != name]
                    state['points'] = pts
                    snapshot = list(pts)
                save_points(snapshot, node.points_file)
    finally:
        sender_task.cancel()
        try:
            await sender_task
        except (Exception, asyncio.CancelledError):
            pass
    return ws

def _finish_precision_align(node, state, msg):
    with state['lock']:
        was_managed = bool(state.get('nav_lease_active', False))
        state['aligning'] = False
        state['started'] = False
        state['align_hold'] = 0
        state['nav_lease_active'] = False
        state['reloc_msg'] = msg
    node.set_align_enable(True)
    node.publish_align(0.0, 0.0, 0.0)
    if was_managed:
        release_nav_lease(reason='as2_nav_align_done')


async def align_loop(app):
    node = app['node']; state = app['state']
    def wrap(a):
        while a > math.pi: a -= 2*math.pi
        while a < -math.pi: a += 2*math.pi
        return a
    while True:
        await asyncio.sleep(0.05)
        sync_nav_lease_for_state(state, node)
        with state['lock']:
            if not state.get('aligning'):
                continue
            pose = state.get('pose')
            goal = state.get('goal')
            deadline = state.get('align_deadline', 0)
            is_prec = bool(state.get('align_is_precision', False))
            align_hold = int(state.get('align_hold', 0))
        if node.estop or not pose or not goal:
            node.publish_align(0.0, 0.0, 0.0)
            node.set_align_enable(True)
            with state['lock']:
                state['aligning'] = False
                if node.estop:
                    state['started'] = False
                state['align_hold'] = 0
            sync_nav_lease_for_state(state, node)
            continue
        if not is_prec:
            if goal.get('yaw') is None:
                node.publish_align(0.0, 0.0, 0.0)
                node.set_align_enable(True)
                with state['lock']:
                    state['aligning'] = False
                    state['started'] = False
                release_nav_lease(reason='as2_nav_arrived')
                continue
            err = wrap(goal['yaw'] - pose['yaw'])
            if abs(err) < math.radians(3.0) or time.time() > deadline:
                node.publish_align(0.0, 0.0, 0.0)
                node.set_align_enable(True)
                with state['lock']:
                    state['aligning'] = False
                    state['started'] = False
                release_nav_lease(reason='as2_nav_yaw_align_done')
                continue
            node.set_align_enable(True)
            node.publish_align(0.0, 0.0, max(-0.6, min(0.6, 1.2 * err)))
            continue

        dx = goal['x'] - pose['x']
        dy = goal['y'] - pose['y']
        dist = math.hypot(dx, dy)
        if time.time() - pose['t'] > 1.0 or dist > 0.80:
            _finish_precision_align(node, state, '精调中止：位姿异常或偏离过大')
            continue
        cy = math.cos(pose['yaw']); sy = math.sin(pose['yaw'])
        ex_b = cy * dx + sy * dy
        ey_b = -sy * dx + cy * dy
        yaw_err = wrap(goal['yaw'] - pose['yaw']) if goal.get('yaw') is not None else 0.0
        pos_ok = dist < 0.10
        yaw_ok = (goal.get('yaw') is None) or (abs(yaw_err) < math.radians(2.0))
        if pos_ok and yaw_ok:
            align_hold += 1
            node.publish_align(0.0, 0.0, 0.0)
            if align_hold >= 8:
                _finish_precision_align(
                    node, state,
                    '精确到点完成：误差 %.1f cm, %.1f°'
                    % (dist * 100.0, abs(math.degrees(yaw_err))))
            else:
                node.set_align_enable(True)
                with state['lock']:
                    state['align_hold'] = align_hold
                    state['reloc_msg'] = (
                        '精调稳定确认中：%.1f cm, %.1f°'
                        % (dist * 100.0, abs(math.degrees(yaw_err))))
            continue
        with state['lock']:
            state['align_hold'] = 0
        if time.time() > deadline:
            _finish_precision_align(
                node, state,
                '精调超时停止：剩余 %.1f cm, %.1f°'
                % (dist * 100.0, abs(math.degrees(yaw_err))))
            continue

        if dist <= 0.08:
            vx = 0.0; vy = 0.0
        else:
            max_xy = 0.10 if abs(yaw_err) > math.radians(25.0) else 0.18
            max_y = min(0.15, max_xy)
            vx = max(-max_xy, min(max_xy, 0.8 * ex_b))
            vy = max(-max_y, min(max_y, 0.8 * ey_b))
            vmag = math.hypot(vx, vy)
            if 0.0 < vmag < 0.07:
                scale = 0.07 / vmag
                vx *= scale
                vy *= scale

        if goal.get('yaw') is None or abs(yaw_err) <= math.radians(2.0):
            wz = 0.0
        else:
            wz = max(-0.50, min(0.50, 1.4 * yaw_err))
            if abs(wz) < 0.14:
                wz = math.copysign(0.14, yaw_err)

        with state['lock']:
            state['reloc_msg'] = (
                '精调中：位置 %.1f cm，朝向 %.1f°'
                % (dist * 100.0, abs(math.degrees(yaw_err))))
        node.set_align_enable(True)
        node.publish_align(vx, vy, wz)

async def index(request):
    return web.FileResponse(WEB_DIR + '/index.html')



async def auto_relocalize_loop(app):
    node = app['node']; state = app['state']
    while True:
        await asyncio.sleep(5.0)
        if not node.auto_relocalize:
            continue
        with state['lock']:
            pose = state.get('pose')
            reloc = state.get('relocalizing')
            in_transit_state = bool(state.get('in_transit', False))
            fsm_state = state.get('fsm_state', '')
            fsm_enabled = bool(state.get('fsm_enabled', False))
            floor_version = int(state.get('floor_version', 1))
        if reloc or getattr(node, 'reloc_busy', False):
            continue
        if getattr(node, 'in_transit', False) or in_transit_state:
            continue  # 乘梯隔离期间禁止自动触发 G2 全局搜索
        if fsm_state == 'S_RECOVERY':
            continue  # 恢复态禁止自动触发 G2
        if time.time() - node.last_reloc_attempt < node.relocalize_retry_sec:
            continue
        if getattr(node, 'cloud_wall_t', 0.0) <= 0 or time.time() - node.cloud_wall_t > 2.0:
            continue  # 等点云数据就绪（仅 B 模式有 /filtered_cloud）
        need_reloc = (
            pose is None
            or (time.time() - pose['t'] > 5.0)
            or abs(math.degrees(pose.get('roll', 0.0))) > 35.0
            or abs(math.degrees(pose.get('pitch', 0.0))) > 35.0
            or node.reinit_requested
            or node.bad_align_streak >= 15
        )
        if need_reloc:
            node.trigger_relocalize()


async def stuck_recovery_loop(app):
    """看门狗：目标是 MOVING 但长时间没有速度指令 → 判定卡住，重发目标。"""
    import asyncio as _asyncio
    node = app['node']
    state = app['state']
    while True:
        await _asyncio.sleep(0.5)
        sync_nav_lease_for_state(state, node)
        with state['lock']:
            goal = state.get('goal')
            started = state.get('started')
            pose = state.get('pose')
            aligning = state.get('aligning', False)
            in_transit_state = bool(state.get('in_transit', False))
            fsm_state = state.get('fsm_state', '')
        if (
            getattr(node, 'in_transit', False)
            or in_transit_state
            or fsm_state == 'S_RECOVERY'
            or getattr(node, 'fsm_state', '') == 'S_RECOVERY'
        ):
            node.recover_count = 0
            continue
        if node.estop or not started or aligning or goal is None or pose is None:
            node.recover_count = 0
            continue
        if getattr(node, 'reloc_busy', False):
            continue
        dist = math.hypot(pose['x'] - goal['x'], pose['y'] - goal['y'])
        if dist < 0.6:
            node.recover_count = 0
            continue
        now = time.time()
        if node.last_motion_t and (now - node.last_motion_t) < 4.0:
            node.recover_count = 0
            continue
        if (now - node.last_recover_t) < 8.0:
            continue
        node.last_recover_t = now
        if node.recover_count < 5:
            node.recover_count += 1
            node.republish_goal()
            with state['lock']:
                state['reloc_msg'] = '卡住恢复：已重发目标（第 %d 次）' % node.recover_count
            node.get_logger().warn('stuck (dist=%.2f m); republish goal #%d' % (dist, node.recover_count))
        else:
            with state['lock']:
                state['reloc_msg'] = '多次卡住，停止自动恢复（请检查障碍/重新设点）'
            node.get_logger().warn('stuck too many times; stop auto recovery')


def _serve_no_store_file(path):
    if not path or not os.path.isfile(path):
        return web.Response(status=404, text='Not Found', headers={'Cache-Control': 'no-store'})
    return web.FileResponse(path, headers={'Cache-Control': 'no-store'})


def main():
    rclpy.init()
    state = {'lock': threading.Lock(), 'points': [], 'precision_mode': False,
             'align_is_precision': False, 'align_hold': 0, 'floor_version': 1,
             'floor_id': '', 'floors': [], 'fsm_enabled': False,
             'auto_entry_enabled': False, 'fsm_state': '',
             'fsm_msg': '', 'in_transit': False, 'last_dz_m': None,
             'last_dyaw_deg': None, 'fsm_zupt': None, 'fsm_cabin': None}
    node = RosNode(state)
    state['points'] = load_points(node.points_file)
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    t = threading.Thread(target=executor.spin, daemon=True)
    t.start()

    app = web.Application()
    app['node'] = node
    app['state'] = state
    app.router.add_get('/', index)
    app.router.add_get('/ws', ws_handler)
    app.router.add_static('/static/', WEB_DIR)
    app.router.add_get('/map.png', lambda r: _serve_no_store_file(node.map_image))
    app.router.add_get('/map_meta.json', lambda r: _serve_no_store_file(node.map_meta))
    async def on_startup(a):
        a['align_task'] = asyncio.create_task(align_loop(a))
        a['reloc_task'] = asyncio.create_task(auto_relocalize_loop(a))
        a['stuck_task'] = asyncio.create_task(stuck_recovery_loop(a))
    app.on_startup.append(on_startup)
    web.run_app(app, host='0.0.0.0', port=node.http_port)

if __name__ == '__main__':
    main()
