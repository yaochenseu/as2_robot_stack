"""Black-box unit and acceptance tests for SCAN-Planner bridge, UDP 9995/9998 routing, D455 config, and HostObstacleGrid."""

from __future__ import annotations

import importlib.util
import json
import math
import pathlib
import socket
import struct
import sys
import tempfile
import types
import unittest
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

import numpy as np

FOLLOW_ANT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(FOLLOW_ANT_ROOT) not in sys.path:
    sys.path.insert(0, str(FOLLOW_ANT_ROOT))

from as2_follow_host.host_runtime import (  # noqa: E402
    FollowHostRuntime,
    HostObstacleGrid,
    HostRuntimeConfig,
    MotionLeaseArbiter,
    NullVelocitySink,
)
from as2_follow_host.scan_adapter.follow_scan_bridge import (  # noqa: E402
    SPORT_PACK,
    compute_output_cmd,
    is_odom_warmed_up,
    parse_host_packet,
    should_publish_goal,
    smooth_goal_xy,
)
from mv_follow.types import MVConfig, RobotState  # noqa: E402


def _occ_index_for_local_xy(
    bx: float,
    by: float,
    grid_min_m: float = -6.0,
    res_m: float = 0.10,
    grid_n: int = 120,
) -> int:
    ix = int(math.floor((bx - grid_min_m) / res_m))
    iy = int(math.floor((by - grid_min_m) / res_m))
    return iy * grid_n + ix


def _drain_udp_json(sock: socket.socket) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    while True:
        try:
            raw, _ = sock.recvfrom(65535)
        except BlockingIOError:
            break
        out.append(json.loads(raw.decode("utf-8")))
    return out


def _make_ros2_stub_modules() -> Dict[str, types.ModuleType]:
    """Build lightweight ROS 2 module stubs so FollowScanBridge can be tested without live DDS/rclpy."""

    class _FakeStamp:
        sec = 0
        nanosec = 0

    class _FakeHeader:
        def __init__(self) -> None:
            self.stamp = _FakeStamp()
            self.frame_id = ""

    class _FakePoint:
        def __init__(self) -> None:
            self.x = 0.0
            self.y = 0.0
            self.z = 0.0

    class _FakeQuat:
        def __init__(self) -> None:
            self.x = 0.0
            self.y = 0.0
            self.z = 0.0
            self.w = 1.0

    class _FakePose:
        def __init__(self) -> None:
            self.position = _FakePoint()
            self.orientation = _FakeQuat()

    class _FakePoseWithCov:
        def __init__(self) -> None:
            self.pose = _FakePose()

    class _FakeVector3:
        def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> None:
            self.x = x
            self.y = y
            self.z = z

    class _FakeTwist:
        def __init__(self) -> None:
            self.linear = _FakeVector3()
            self.angular = _FakeVector3()

    class _FakeTwistWithCov:
        def __init__(self) -> None:
            self.twist = _FakeTwist()

    class _FakeOdometry:
        def __init__(self) -> None:
            self.header = _FakeHeader()
            self.child_frame_id = ""
            self.pose = _FakePoseWithCov()
            self.twist = _FakeTwistWithCov()

    class _FakePoseStamped:
        def __init__(self) -> None:
            self.header = _FakeHeader()
            self.pose = _FakePose()

    class _FakePointField:
        FLOAT32 = 7

        def __init__(self, name: str = "", offset: int = 0, datatype: int = 7, count: int = 1) -> None:
            self.name = name
            self.offset = offset
            self.datatype = datatype
            self.count = count

    class _FakePointCloud2:
        def __init__(self) -> None:
            self.header = _FakeHeader()
            self.height = 1
            self.width = 0
            self.fields: List[_FakePointField] = []
            self.is_bigendian = False
            self.point_step = 0
            self.row_step = 0
            self.is_dense = True
            self.data = b""

    class _FakePublisher:
        def __init__(self, msg_type: Any, topic: str) -> None:
            self.msg_type = msg_type
            self.topic = topic
            self.published: List[Any] = []
            self.subscription_count = 0

        def publish(self, msg: Any) -> None:
            self.published.append(msg)

        def get_subscription_count(self) -> int:
            return self.subscription_count

    class _FakeClockTime:
        @staticmethod
        def to_msg() -> _FakeStamp:
            return _FakeStamp()

    class _FakeClock:
        @staticmethod
        def now() -> _FakeClockTime:
            return _FakeClockTime()

    class _FakeLogger:
        @staticmethod
        def info(_msg: str) -> None:
            return None

    class _FakeNode:
        def __init__(self, name: str) -> None:
            self.node_name = name
            self.publishers: Dict[str, _FakePublisher] = {}
            self.subscriptions: List[Tuple[Any, str, Any]] = []
            self.timers: List[Tuple[float, Any]] = []

        def create_publisher(self, msg_type: Any, topic: str, _qos: Any) -> _FakePublisher:
            pub = _FakePublisher(msg_type, topic)
            self.publishers[topic] = pub
            return pub

        def create_subscription(self, msg_type: Any, topic: str, cb: Any, _qos: Any) -> None:
            self.subscriptions.append((msg_type, topic, cb))

        def create_timer(self, period: float, cb: Any) -> None:
            self.timers.append((period, cb))

        def get_clock(self) -> _FakeClock:
            return _FakeClock()

        def get_logger(self) -> _FakeLogger:
            return _FakeLogger()

        def destroy_node(self) -> None:
            return None

    rclpy_mod = types.ModuleType("rclpy")
    rclpy_mod.init = lambda: None
    rclpy_mod.spin = lambda _node: None
    rclpy_mod.ok = lambda: False
    rclpy_mod.shutdown = lambda: None

    rclpy_node_mod = types.ModuleType("rclpy.node")
    rclpy_node_mod.Node = _FakeNode

    rclpy_qos_mod = types.ModuleType("rclpy.qos")
    rclpy_qos_mod.qos_profile_sensor_data = object()

    geom_mod = types.ModuleType("geometry_msgs")
    geom_msg_mod = types.ModuleType("geometry_msgs.msg")
    geom_msg_mod.PoseStamped = _FakePoseStamped
    geom_msg_mod.Twist = _FakeTwist
    geom_mod.msg = geom_msg_mod

    nav_mod = types.ModuleType("nav_msgs")
    nav_msg_mod = types.ModuleType("nav_msgs.msg")
    nav_msg_mod.Odometry = _FakeOdometry
    nav_mod.msg = nav_msg_mod

    sensor_mod = types.ModuleType("sensor_msgs")
    sensor_msg_mod = types.ModuleType("sensor_msgs.msg")
    sensor_msg_mod.PointCloud2 = _FakePointCloud2
    sensor_msg_mod.PointField = _FakePointField
    sensor_mod.msg = sensor_msg_mod

    return {
        "rclpy": rclpy_mod,
        "rclpy.node": rclpy_node_mod,
        "rclpy.qos": rclpy_qos_mod,
        "geometry_msgs": geom_mod,
        "geometry_msgs.msg": geom_msg_mod,
        "nav_msgs": nav_mod,
        "nav_msgs.msg": nav_msg_mod,
        "sensor_msgs": sensor_mod,
        "sensor_msgs.msg": sensor_msg_mod,
    }


class _FakeGoalSocket:
    def __init__(self) -> None:
        self.queue: List[bytes] = []
        self.closed = False

    def setsockopt(self, *_args: Any) -> None:
        return None

    def bind(self, _addr: Tuple[str, int]) -> None:
        return None

    def setblocking(self, _flag: bool) -> None:
        return None

    def push_json(self, payload: Dict[str, Any]) -> None:
        self.queue.append(json.dumps(payload).encode("utf-8"))

    def recvfrom(self, _bufsize: int) -> Tuple[bytes, Tuple[str, int]]:
        if not self.queue:
            raise BlockingIOError()
        return self.queue.pop(0), ("127.0.0.1", 50000)

    def close(self) -> None:
        self.closed = True


class _FakeSportSocket:
    def __init__(self) -> None:
        self.sent: List[Tuple[bytes, Tuple[str, int]]] = []
        self.closed = False

    def sendto(self, data: bytes, addr: Tuple[str, int]) -> int:
        self.sent.append((data, addr))
        return len(data)

    def last_unpacked(self) -> Tuple[float, float, float, bool]:
        raw, _ = self.sent[-1]
        vx, vy, wz, estop = SPORT_PACK.unpack(raw)
        return float(vx), float(vy), float(wz), bool(estop)

    def close(self) -> None:
        self.closed = True


def _load_mocked_bridge_module() -> Any:
    bridge_path = FOLLOW_ANT_ROOT / "as2_follow_host" / "scan_adapter" / "follow_scan_bridge.py"
    stubs = _make_ros2_stub_modules()
    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("_test_follow_scan_bridge_stubbed", str(bridge_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


class TestHostObstacleGridClearCircles(unittest.TestCase):
    def test_clear_world_circles_restores_los_and_corridor_preserving_static_walls(self) -> None:
        robot = RobotState(x=1.0, y=2.0, yaw=0.0)
        occ_idx: List[int] = []
        # Dynamic pedestrian footprint around local (1.6, 0.0) -> world (2.6, 2.0)
        for dx in (-0.1, 0.0, 0.1):
            for dy in (-0.1, 0.0, 0.1):
                occ_idx.append(_occ_index_for_local_xy(1.6 + dx, 0.0 + dy))
        # Static corridor walls outside the pedestrian cutout: world (2.6, 3.0) and (2.6, 1.0), plus (3.8, 2.2)
        occ_idx.append(_occ_index_for_local_xy(1.6, 1.0))
        occ_idx.append(_occ_index_for_local_xy(1.6, -1.0))
        occ_idx.append(_occ_index_for_local_xy(2.8, 0.2))

        grid_raw = HostObstacleGrid.from_local_occ_indices(
            robot, grid_min_m=-6.0, res_m=0.10, grid_n=120, occ_idx=occ_idx
        )
        self.assertTrue(grid_raw.is_occupied(2.6, 2.0))
        self.assertFalse(grid_raw.line_of_sight(1.0, 2.0, 3.5, 2.0))
        self.assertEqual(grid_raw.corridor_widths(2.6, 2.0, 0.0), (0.0, 0.0))

        grid_cleared = HostObstacleGrid.from_local_occ_indices(
            robot,
            grid_min_m=-6.0,
            res_m=0.10,
            grid_n=120,
            occ_idx=occ_idx,
            clear_world_circles=[(2.6, 2.0, 0.48)],
        )
        # Occupied cells inside circle cleared
        self.assertFalse(grid_cleared.is_occupied(2.6, 2.0))
        self.assertFalse(grid_cleared.is_occupied(2.7, 2.1))
        # Static obstacle cells outside circle remain intact
        self.assertTrue(grid_cleared.is_occupied(2.6, 3.0))
        self.assertTrue(grid_cleared.is_occupied(2.6, 1.0))
        self.assertTrue(grid_cleared.is_occupied(3.8, 2.2))
        # LOS & corridor widths restored
        self.assertTrue(grid_cleared.line_of_sight(1.0, 2.0, 3.5, 2.0))
        wl, wr = grid_cleared.corridor_widths(2.6, 2.0, 0.0)
        self.assertGreater(wl, 0.70)
        self.assertLess(wl, 1.20)
        self.assertGreater(wr, 0.70)
        self.assertLess(wr, 1.20)

    def test_clear_world_circles_with_rotated_robot_yaw(self) -> None:
        robot = RobotState(x=2.0, y=-1.0, yaw=0.5 * math.pi)
        # Local (1.5, 0.0) -> world (2.0, 0.5); local (1.5, 1.0) -> world (0.95, 0.55)
        occ_idx: List[int] = []
        for dx in (-0.1, 0.0, 0.1):
            for dy in (-0.1, 0.0, 0.1):
                occ_idx.append(_occ_index_for_local_xy(1.5 + dx, 0.0 + dy))
        occ_idx.append(_occ_index_for_local_xy(1.5, 1.0))

        grid_raw = HostObstacleGrid.from_local_occ_indices(
            robot, grid_min_m=-6.0, res_m=0.10, grid_n=120, occ_idx=occ_idx
        )
        self.assertFalse(grid_raw.line_of_sight(2.0, -1.0, 2.0, 1.5))

        grid_cleared = HostObstacleGrid.from_local_occ_indices(
            robot,
            grid_min_m=-6.0,
            res_m=0.10,
            grid_n=120,
            occ_idx=occ_idx,
            clear_world_circles=[(2.0, 0.5, 0.48)],
        )
        self.assertFalse(grid_cleared.is_occupied(2.0, 0.5))
        self.assertTrue(grid_cleared.is_occupied(0.95, 0.55))
        self.assertTrue(grid_cleared.line_of_sight(2.0, -1.0, 2.0, 1.5))

    def test_clear_world_circles_ignores_negative_radius(self) -> None:
        robot = RobotState(x=0.0, y=0.0, yaw=0.0)
        idx = _occ_index_for_local_xy(1.0, 0.0)
        grid_base = HostObstacleGrid.from_local_occ_indices(
            robot, grid_min_m=-6.0, res_m=0.10, grid_n=120, occ_idx=[idx]
        )
        iy_occ, ix_occ = np.where(grid_base.occ)
        self.assertEqual(len(iy_occ), 1)
        cell_cx = grid_base.x_min + (int(ix_occ[0]) + 0.5) * grid_base.resolution
        cell_cy = grid_base.y_min + (int(iy_occ[0]) + 0.5) * grid_base.resolution

        # Negative radius (-res_m < rad < 0) must not clear the occupied cell
        grid_neg = HostObstacleGrid.from_local_occ_indices(
            robot,
            grid_min_m=-6.0,
            res_m=0.10,
            grid_n=120,
            occ_idx=[idx],
            clear_world_circles=[(cell_cx, cell_cy, -0.05)],
        )
        self.assertTrue(grid_neg.is_occupied(cell_cx, cell_cy))

    def test_project_to_clearance_pushes_wall_hugging_goal_into_free_space(self) -> None:
        robot = RobotState(x=0.0, y=0.0, yaw=0.0)
        # Vertical wall along x = 2.0 m
        occ_idx = [_occ_index_for_local_xy(2.0, -2.0 + 0.1 * k) for k in range(41)]
        grid = HostObstacleGrid.from_local_occ_indices(
            robot, grid_min_m=-6.0, res_m=0.10, grid_n=120, occ_idx=occ_idx
        )
        # Goal at (1.85, 0.0) is only ~0.15 m from wall -> must project to clearance >= 0.45 m
        self.assertLess(grid.clearance(1.85, 0.0), 0.30)
        px, py = grid.project_to_clearance(1.85, 0.0, min_clearance_m=0.45)
        self.assertGreaterEqual(grid.clearance(px, py), 0.45)
        self.assertLess(px, 1.70)
        self.assertAlmostEqual(py, 0.0, delta=0.20)


class TestHostRuntimeScanPlannerRouting(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.lease_path = str(pathlib.Path(self._tmp.name) / "lease.json")
        self.arbiter = MotionLeaseArbiter(self.lease_path, default_ttl_s=10.0)
        self.mv_cfg = MVConfig(
            max_vx=0.40,
            max_vy=0.20,
            max_vyaw=0.60,
            uwb_angle_weight=0.20,
            uwb_corr_weight=0.65,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    @staticmethod
    def _sample_packet(t: float, mode: int = 3, buttons: int = 0) -> Dict[str, Any]:
        return {
            "t_lidar": t,
            "seq": int(round(t * 10)) + 1,
            "robot": {"mode": mode, "gait": 1, "x": 0.0, "y": 0.0, "yaw": 0.0, "vx": 0.0, "vy": 0.0, "wz": 0.0},
            "uwb": {
                "valid": True,
                "joy_mode": 2,
                "dist": 2.40,
                "raw_yaw": 0.5 * math.pi,
                "is_new": True,
                "buttons": buttons,
            },
            "clusters": [{"x": 2.40, "y": 0.0, "w": 0.45, "h": 1.65, "n": 45}],
            "grid": {"min": -6.0, "res": 0.10, "n": 120, "occ_idx": []},
        }

    def test_config_defaults_and_follow_host_json_d455_contract(self) -> None:
        default_cfg = HostRuntimeConfig()
        self.assertFalse(default_cfg.use_scan_planner)
        self.assertEqual(default_cfg.scan_goal_udp_port, 9995)
        self.assertEqual(default_cfg.camera_model, "d455")
        self.assertEqual(default_cfg.camera_serial, "263122303545")

        minimal_json = pathlib.Path(self._tmp.name) / "minimal.json"
        minimal_json.write_text("{}", encoding="utf-8")
        min_rt_cfg, _ = HostRuntimeConfig.from_json(minimal_json)
        self.assertTrue(min_rt_cfg.use_scan_planner)

        cfg_path = FOLLOW_ANT_ROOT / "as2_follow_host" / "config" / "follow_host.json"
        rt_cfg, mv_cfg = HostRuntimeConfig.from_json(cfg_path)
        self.assertTrue(rt_cfg.use_scan_planner)
        self.assertEqual(rt_cfg.scan_goal_udp_port, 9995)
        self.assertTrue(rt_cfg.dry_run)
        self.assertEqual(rt_cfg.camera_model, "d455")
        self.assertEqual(rt_cfg.camera_serial, "263122303545")
        self.assertAlmostEqual(mv_cfg.cam_rgb_hfov_half_deg, 43.0, places=3)
        self.assertAlmostEqual(mv_cfg.cam_depth_hfov_half_deg, 43.5, places=3)
        self.assertAlmostEqual(mv_cfg.max_vx, 0.80, places=3)
        self.assertAlmostEqual(mv_cfg.max_vy, 0.30, places=3)
        self.assertAlmostEqual(mv_cfg.max_vyaw, 1.00, places=3)
        self.assertAlmostEqual(mv_cfg.lead_tau_0_s, 1.80, places=3)
        self.assertAlmostEqual(mv_cfg.min_front_exclude_deg, 32.0, places=3)
        self.assertAlmostEqual(mv_cfg.breathing_theta_front_deg, 38.0, places=3)
        self.assertAlmostEqual(mv_cfg.breathing_theta_obs_deg, 72.0, places=3)
        self.assertAlmostEqual(mv_cfg.tangent_cruise_theta_min_deg, 45.0, places=3)
        self.assertAlmostEqual(mv_cfg.tangent_cruise_theta_max_deg, 78.0, places=3)
        self.assertAlmostEqual(mv_cfg.narrow_corridor_width_m, 1.15, places=3)
        self.assertAlmostEqual(mv_cfg.narrow_exit_width_m, 1.50, places=3)
        self.assertAlmostEqual(mv_cfg.obstacle_clearance_m, 0.42, places=3)
        self.assertAlmostEqual(mv_cfg.human_corridor_clearance_m, 0.55, places=3)
        self.assertAlmostEqual(mv_cfg.human_min_dist_m, 0.70, places=3)
        self.assertEqual(mv_cfg.candidate_radii_m, (1.05, 1.35, 1.65, 1.95))

    def test_udp_9995_routing_and_zero_sink_calls_across_all_branches(self) -> None:
        rx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        rx_sock.bind(("127.0.0.1", 0))
        rx_sock.setblocking(False)
        rx_port = rx_sock.getsockname()[1]

        sink = NullVelocitySink()
        rt_cfg = HostRuntimeConfig(
            lease_file=self.lease_path,
            dry_run=True,
            require_stand_mode=True,
            use_scan_planner=True,
            scan_goal_udp_host="127.0.0.1",
            scan_goal_udp_port=rx_port,
        )
        rt = FollowHostRuntime(rt_cfg, self.mv_cfg, sink=sink, lease_arbiter=self.arbiter)
        try:
            # 1. start() emits UDP 9995
            ok, _ = rt.start(dry_run=True)
            self.assertTrue(ok)
            pkts = _drain_udp_json(rx_sock)
            self.assertEqual(len(pkts), 1)
            self.assertTrue(pkts[0]["active"])
            self.assertTrue(pkts[0]["dry_run"])

            # 2. dry_run=True & active=True with robot_mode != 3 STILL emits "goal"
            # Feed 3 packets so AsymmetricPerception locks owner and populates owner_xy
            for k in range(3):
                st = rt.process_packet(self._sample_packet(0.1 * (k + 1), mode=1), wall_now=100.1 + 0.1 * k)
            self.assertEqual(st["sent_vel"], [0.0, 0.0, 0.0])
            pkts = _drain_udp_json(rx_sock)
            self.assertEqual(len(pkts), 3)
            p_dry_nonstand = pkts[-1]
            self.assertTrue(p_dry_nonstand["active"])
            self.assertTrue(p_dry_nonstand["dry_run"])
            self.assertFalse(p_dry_nonstand["estop"])
            self.assertFalse(p_dry_nonstand["motion_blocked"])
            self.assertIsNotNone(p_dry_nonstand["goal"])
            self.assertIn("x", p_dry_nonstand["goal"])
            self.assertIn("y", p_dry_nonstand["goal"])
            self.assertIn("yaw", p_dry_nonstand["goal"])
            self.assertIn(p_dry_nonstand["goal"]["yaw_mode"], {"TANGENT", "IN_PLACE_YAW", "HOLONOMIC"})
            self.assertEqual(p_dry_nonstand["goal"]["yaw_mode"], p_dry_nonstand["goal"]["yaw_mode"].upper())
            self.assertTrue(isinstance(p_dry_nonstand["goal"]["fsm_state"], str) and p_dry_nonstand["goal"]["fsm_state"])
            self.assertEqual(set(p_dry_nonstand["robot"].keys()), {"x", "y", "yaw", "vx", "vy", "wz"})
            self.assertIsNotNone(p_dry_nonstand["owner_xy"])
            self.assertEqual(set(p_dry_nonstand["limits"].keys()), {"max_vx", "max_vy", "max_vyaw"})

            # 3. dry_run=False & robot_mode != 3 -> motion_blocked=True and goal=None
            rt.update_config({"dry_run": False})
            rt.process_packet(self._sample_packet(0.4, mode=1), wall_now=100.4)
            pkts = _drain_udp_json(rx_sock)
            self.assertEqual(len(pkts), 1)
            self.assertFalse(pkts[0]["dry_run"])
            self.assertTrue(pkts[0]["motion_blocked"])
            self.assertIsNone(pkts[0]["goal"])

            # 4. dry_run=False & robot_mode == 3 -> active goal emitted, sink still unused
            rt.process_packet(self._sample_packet(0.5, mode=3), wall_now=100.5)
            pkts = _drain_udp_json(rx_sock)
            self.assertEqual(len(pkts), 1)
            self.assertFalse(pkts[0]["motion_blocked"])
            self.assertIsNotNone(pkts[0]["goal"])

            # 5. check_watchdog() timeout -> emits motion_blocked=True, goal=None
            rt.check_watchdog(wall_now=101.5)
            pkts = _drain_udp_json(rx_sock)
            self.assertEqual(len(pkts), 1)
            self.assertTrue(pkts[0]["motion_blocked"])
            self.assertIsNone(pkts[0]["goal"])
            self.assertEqual(pkts[0]["blocked_reason"], "sensor_timeout")

            # 6. UWB hardware button estop (buttons & 0x05) -> estop=True, active=False, goal=None
            rt.process_packet(self._sample_packet(0.6, mode=3, buttons=1), wall_now=101.6)
            pkts = _drain_udp_json(rx_sock)
            self.assertEqual(len(pkts), 1)
            self.assertTrue(pkts[0]["estop"])
            self.assertFalse(pkts[0]["active"])
            self.assertIsNone(pkts[0]["goal"])

            # 7. Inactive/estopped process_packet() branch -> emits UDP 9995 with goal=None
            rt.process_packet(self._sample_packet(0.7, mode=3, buttons=0), wall_now=101.7)
            pkts = _drain_udp_json(rx_sock)
            self.assertEqual(len(pkts), 1)
            self.assertTrue(pkts[0]["estop"])
            self.assertFalse(pkts[0]["active"])
            self.assertIsNone(pkts[0]["goal"])

            # 8. clear_estop() + inactive process_packet() -> active=False, estop=False, goal=None
            rt.clear_estop()
            pkts = _drain_udp_json(rx_sock)
            self.assertEqual(len(pkts), 1)
            self.assertFalse(pkts[0]["estop"])

            rt.process_packet(self._sample_packet(0.8, mode=3, buttons=0), wall_now=101.8)
            pkts = _drain_udp_json(rx_sock)
            self.assertEqual(len(pkts), 1)
            self.assertFalse(pkts[0]["active"])
            self.assertIsNone(pkts[0]["goal"])

            # 9. Lease-blocked process_packet() branch -> active=False, goal=None
            ok2, _ = rt.start(dry_run=True)
            self.assertTrue(ok2)
            _drain_udp_json(rx_sock)
            ok_nav, _ = self.arbiter.acquire("NAV", now=101.9, force=True)
            self.assertTrue(ok_nav)
            rt.process_packet(self._sample_packet(0.9, mode=3), wall_now=101.9)
            pkts = _drain_udp_json(rx_sock)
            self.assertEqual(len(pkts), 1)
            self.assertFalse(pkts[0]["active"])
            self.assertIsNone(pkts[0]["goal"])
            self.assertTrue(pkts[0]["blocked_reason"].startswith("lease_preempted:"))

            # 10. stop() and estop() emit UDP 9995 packets
            rt.stop()
            rt.estop()
            pkts = _drain_udp_json(rx_sock)
            self.assertEqual(len(pkts), 2)
            self.assertFalse(pkts[0]["active"])
            self.assertTrue(pkts[1]["estop"])

            # Verify status fields & zero UDP 9998 sink calls across all branches
            status = rt.status()
            self.assertTrue(status["use_scan_planner"])
            self.assertEqual(status["scan_goal_udp_port"], rx_port)
            self.assertGreaterEqual(status["scan_goal_packet_count"], 12)
            self.assertEqual(sink.history, [])
            self.assertEqual(sink.estop_history, [])
        finally:
            if rt._scan_goal_sock is not None:
                rt._scan_goal_sock.close()
            rx_sock.close()


class TestFollowScanBridgeContract(unittest.TestCase):
    def test_parse_host_packet_normalizes_yaw_mode_and_motion_blocked(self) -> None:
        pkt_lower = {
            "active": True,
            "dry_run": False,
            "estop": False,
            "motion_blocked": True,
            "robot": {"x": 1.0, "y": 2.0, "yaw": 0.5},
            "owner_xy": [2.5, 2.0],
            "goal": {"x": 1.5, "y": 2.1, "yaw": 0.2, "yaw_mode": "in_place_yaw"},
            "limits": {"max_vx": 0.45, "max_vy": 0.22, "max_vyaw": 0.70},
        }
        parsed = parse_host_packet(pkt_lower)
        self.assertTrue(parsed["motion_blocked"])
        self.assertEqual(parsed["goal"][3], "IN_PLACE_YAW")
        self.assertEqual(parsed["limits"], (0.45, 0.22, 0.70))

        pkt_upper = dict(pkt_lower, goal={"x": 1.5, "y": 2.1, "yaw": 0.2, "yaw_mode": "IN_PLACE_YAW"})
        self.assertEqual(parse_host_packet(pkt_upper)["goal"][3], "IN_PLACE_YAW")

    def test_compute_output_cmd_yaw_mode_case_insensitive_and_gating(self) -> None:
        cmd_lower = compute_output_cmd(
            active=True,
            dry_run=False,
            estop=False,
            motion_blocked=False,
            host_stale=False,
            goal=(0.1, 0.0, 1.0, "in_place_yaw"),
            robot_xy_yaw=(0.0, 0.0, 0.0),
            scan_cmd=(0.0, 0.0, 0.0),
            scan_fresh=True,
            limits=(0.40, 0.20, 0.60),
        )
        cmd_upper = compute_output_cmd(
            active=True,
            dry_run=False,
            estop=False,
            motion_blocked=False,
            host_stale=False,
            goal=(0.1, 0.0, 1.0, "IN_PLACE_YAW"),
            robot_xy_yaw=(0.0, 0.0, 0.0),
            scan_cmd=(0.0, 0.0, 0.0),
            scan_fresh=True,
            limits=(0.40, 0.20, 0.60),
        )
        self.assertEqual(cmd_lower, cmd_upper)
        self.assertEqual(cmd_lower[0], 0.0)
        self.assertEqual(cmd_lower[1], 0.0)
        self.assertGreater(cmd_lower[2], 0.3)
        self.assertFalse(cmd_lower[3])

        for kw in (
            {"motion_blocked": True},
            {"dry_run": True},
            {"active": False},
            {"host_stale": True},
            {"estop": True},
        ):
            kwargs: Dict[str, Any] = {
                "active": True,
                "dry_run": False,
                "estop": False,
                "motion_blocked": False,
                "host_stale": False,
                "goal": (2.0, 0.0, 0.0, "TANGENT"),
                "robot_xy_yaw": (0.0, 0.0, 0.0),
                "scan_cmd": (0.35, 0.10, 0.25),
                "scan_fresh": True,
                "limits": (0.40, 0.20, 0.60),
            }
            kwargs.update(kw)
            self.assertEqual(compute_output_cmd(**kwargs), (0.0, 0.0, 0.0, bool(kwargs["estop"])))

    def test_odom_warmup_and_goal_gating_helpers(self) -> None:
        self.assertFalse(is_odom_warmed_up(0, 0))
        self.assertFalse(is_odom_warmed_up(0, 1))
        self.assertFalse(is_odom_warmed_up(4, 0))
        self.assertTrue(is_odom_warmed_up(5, 0))
        self.assertTrue(is_odom_warmed_up(1, 1))

        self.assertFalse(
            should_publish_goal(
                active=True,
                estop=False,
                motion_blocked=False,
                goal=(2.0, 0.0, 0.0, "TANGENT"),
                robot_xy=(0.0, 0.0),
                last_pub_goal=None,
                last_pub_goal_t=0.0,
                now=1.0,
                odom_warmed=False,
            )
        )
        self.assertTrue(
            should_publish_goal(
                active=True,
                estop=False,
                motion_blocked=False,
                goal=(2.0, 0.0, 0.0, "TANGENT"),
                robot_xy=(0.0, 0.0),
                last_pub_goal=None,
                last_pub_goal_t=0.0,
                now=1.0,
                odom_warmed=True,
            )
        )

    def test_mocked_bridge_warmup_gating_last_pub_goal_clear_and_yaw_mode(self) -> None:
        mod = _load_mocked_bridge_module()
        socks: List[Any] = []

        def _fake_socket(*_args: Any, **_kwargs: Any) -> Any:
            sock = _FakeGoalSocket() if len(socks) % 2 == 0 else _FakeSportSocket()
            socks.append(sock)
            return sock

        fake_clock = [100.0]

        with mock.patch.object(mod.socket, "socket", side_effect=_fake_socket), mock.patch.object(
            mod.time, "monotonic", side_effect=lambda: fake_clock[0]
        ):
            bridge = mod.FollowScanBridge()
            goal_sock: _FakeGoalSocket = socks[0]
            sport_sock: _FakeSportSocket = socks[1]

            def _pkt(
                *,
                active: bool = True,
                dry_run: bool = False,
                estop: bool = False,
                motion_blocked: bool = False,
                goal_x: float = 2.0,
                yaw_goal: float = 0.0,
                yaw_mode: str = "TANGENT",
            ) -> Dict[str, Any]:
                return {
                    "active": active,
                    "dry_run": dry_run,
                    "estop": estop,
                    "motion_blocked": motion_blocked,
                    "robot": {"x": 0.0, "y": 0.0, "yaw": 0.0, "vx": 0.0, "vy": 0.0, "wz": 0.0},
                    "owner_xy": [2.5, 0.0],
                    "goal": {"x": goal_x, "y": 0.0, "yaw": yaw_goal, "yaw_mode": yaw_mode},
                    "limits": {"max_vx": 0.40, "max_vy": 0.20, "max_vyaw": 0.60},
                }

            # 1. Warm-up gating with 0 subscribers: first 4 ticks publish /body_pose only, NOT /move_base_simple/goal
            for i in range(4):
                fake_clock[0] += 0.05
                goal_sock.push_json(_pkt())
                bridge.on_tick()
                self.assertEqual(len(bridge.odom_pub.published), i + 1)
                self.assertEqual(len(bridge.goal_pub.published), 0)
                self.assertIsNone(bridge.last_pub_goal)

            # 5th tick reaches warm-up threshold -> publishes /move_base_simple/goal
            fake_clock[0] += 0.05
            goal_sock.push_json(_pkt())
            bridge.on_tick()
            self.assertEqual(len(bridge.odom_pub.published), 5)
            self.assertEqual(len(bridge.goal_pub.published), 1)
            self.assertEqual(bridge.goal_pub.published[0].header.frame_id, "world")
            self.assertEqual(bridge.goal_pub.published[0].pose.position.z, 0.0)
            self.assertIsNotNone(bridge.last_pub_goal)

            # 2. Healthy active cmd_vel passes through to UDP 9998
            twist = mod.Twist()
            twist.linear.x = 0.30
            twist.linear.y = 0.05
            twist.angular.z = -0.15
            bridge.on_cmd_vel(twist)
            fake_clock[0] += 0.05
            goal_sock.push_json(_pkt())
            bridge.on_tick()
            vx, vy, wz, est = sport_sock.last_unpacked()
            self.assertAlmostEqual(vx, 0.30, places=4)
            self.assertAlmostEqual(vy, 0.05, places=4)
            self.assertAlmostEqual(wz, -0.15, places=4)
            self.assertFalse(est)

            # 3. motion_blocked forces (0, 0, 0, False) AND clears last_pub_goal
            fake_clock[0] += 0.05
            goal_sock.push_json(_pkt(motion_blocked=True))
            bridge.on_tick()
            self.assertEqual(sport_sock.last_unpacked(), (0.0, 0.0, 0.0, False))
            self.assertIsNone(bridge.last_pub_goal)

            # Unblocking immediately re-publishes the same goal because last_pub_goal was cleared
            fake_clock[0] += 0.05
            goal_sock.push_json(_pkt(motion_blocked=False))
            bridge.on_tick()
            self.assertEqual(len(bridge.goal_pub.published), 2)
            self.assertIsNotNone(bridge.last_pub_goal)

            # 4. dry_run forces (0, 0, 0, False)
            fake_clock[0] += 0.05
            goal_sock.push_json(_pkt(dry_run=True))
            bridge.on_tick()
            self.assertEqual(sport_sock.last_unpacked(), (0.0, 0.0, 0.0, False))

            # 5. estop forces (0, 0, 0, True) and clears last_pub_goal
            fake_clock[0] += 0.05
            goal_sock.push_json(_pkt(estop=True))
            bridge.on_tick()
            self.assertEqual(sport_sock.last_unpacked(), (0.0, 0.0, 0.0, True))
            self.assertIsNone(bridge.last_pub_goal)

            # 6. active=False clears last_pub_goal and forces (0, 0, 0, False)
            fake_clock[0] += 0.05
            goal_sock.push_json(_pkt(active=True))
            bridge.on_tick()
            self.assertIsNotNone(bridge.last_pub_goal)
            fake_clock[0] += 0.05
            goal_sock.push_json(_pkt(active=False))
            bridge.on_tick()
            self.assertEqual(sport_sock.last_unpacked(), (0.0, 0.0, 0.0, False))
            self.assertIsNone(bridge.last_pub_goal)

            # 7. host_stale (> 0.6 s) forces (0, 0, 0, False) and clears last_pub_goal
            fake_clock[0] += 0.05
            goal_sock.push_json(_pkt(active=True))
            bridge.on_tick()
            self.assertIsNotNone(bridge.last_pub_goal)
            fake_clock[0] += 0.70  # advance without UDP packet
            bridge.on_tick()
            self.assertEqual(sport_sock.last_unpacked(), (0.0, 0.0, 0.0, False))
            self.assertIsNone(bridge.last_pub_goal)

            # 8. Case-insensitive yaw_mode ("in_place_yaw" and "IN_PLACE_YAW") through on_tick()
            zero_twist = mod.Twist()
            bridge.on_cmd_vel(zero_twist)
            fake_clock[0] += 0.05
            goal_sock.push_json(_pkt(goal_x=0.10, yaw_goal=1.0, yaw_mode="in_place_yaw"))
            bridge.on_tick()
            cmd_a = sport_sock.last_unpacked()

            fake_clock[0] += 0.05
            goal_sock.push_json(_pkt(goal_x=0.10, yaw_goal=1.0, yaw_mode="IN_PLACE_YAW"))
            bridge.on_tick()
            cmd_b = sport_sock.last_unpacked()

            self.assertEqual(cmd_a, cmd_b)
            self.assertEqual(cmd_a[0], 0.0)
            self.assertEqual(cmd_a[1], 0.0)
            self.assertGreater(cmd_a[2], 0.3)
            self.assertFalse(cmd_a[3])

        # Also verify subscription_count > 0 warms up after 1 /body_pose publish
        with mock.patch.object(mod.socket, "socket", side_effect=_fake_socket), mock.patch.object(
            mod.time, "monotonic", side_effect=lambda: fake_clock[0]
        ):
            bridge2 = mod.FollowScanBridge()
            bridge2.odom_pub.subscription_count = 1
            goal_sock2: _FakeGoalSocket = socks[2]
            goal_sock2.push_json(_pkt())
            bridge2.on_tick()
            self.assertEqual(len(bridge2.odom_pub.published), 1)
            self.assertEqual(len(bridge2.goal_pub.published), 1)

    def test_malformed_udp_and_unaligned_cloud_do_not_drop_estop_or_crash(self) -> None:
        mod = _load_mocked_bridge_module()
        socks: List[Any] = []

        def _fake_socket(*_args: Any, **_kwargs: Any) -> Any:
            sock = _FakeGoalSocket() if len(socks) % 2 == 0 else _FakeSportSocket()
            socks.append(sock)
            return sock

        fake_clock = [100.0]
        with mock.patch.object(mod.socket, "socket", side_effect=_fake_socket), mock.patch.object(
            mod.time, "monotonic", side_effect=lambda: fake_clock[0]
        ):
            bridge = mod.FollowScanBridge()
            goal_sock: _FakeGoalSocket = socks[0]
            sport_sock: _FakeSportSocket = socks[1]

            # 1. Malformed/truncated JSON packet before a valid estop=True packet must NOT stop draining
            goal_sock.queue.append(b'{"active": true, "truncated')
            goal_sock.queue.append(
                json.dumps(
                    {
                        "active": False,
                        "dry_run": False,
                        "estop": True,
                        "motion_blocked": False,
                        "robot": {"x": 0.0, "y": 0.0, "yaw": 0.0},
                        "goal": None,
                    }
                ).encode("utf-8")
            )
            bridge.on_tick()
            self.assertTrue(bridge.estop)
            self.assertEqual(sport_sock.last_unpacked(), (0.0, 0.0, 0.0, True))

            # 2. Non-dict / bad-typed JSON packets must be ignored safely without crashing on_tick()
            for bad_raw in (
                b"null",
                b"[]",
                b"123",
                b'{"robot": "bad"}',
                b'{"goal": {"x": "bad", "y": 0, "yaw": 0}}',
            ):
                fake_clock[0] += 0.05
                goal_sock.queue.append(bad_raw)
                bridge.on_tick()

            # 3. PointCloud2 with trailing unaligned bytes must not crash on_cloud()
            cloud = mod.PointCloud2()
            cloud.point_step = 16
            cloud.data = struct.pack("<fff4x", 1.5, 0.2, 0.3) + b"\x00"
            bridge.host_rx_t = fake_clock[0]
            bridge.on_cloud(cloud)

            # 4. Floor points (bz < 0.15 m) MUST be filtered out while real obstacles (0.15..1.40 m) map to [0.10, 0.35] m
            bridge.active = True
            bridge.estop = False
            R_inv = mod.R_LIDAR_TO_BASE.T
            base_pts = np.array(
                [
                    [2.0, 0.0, -0.15],  # floor -> drop
                    [2.0, 0.2, 0.05],   # pitched floor -> drop
                    [2.0, -0.2, 0.30],  # real wall -> keep (wz=0.25)
                    [2.5, 0.1, 0.95],   # overhanging desk -> keep (wz=0.35)
                ],
                dtype=np.float32,
            )
            lidar_pts = (base_pts - mod.T_LIDAR) @ R_inv.T
            c2 = mod.PointCloud2()
            c2.point_step = 12
            c2.data = lidar_pts.astype(np.float32).tobytes()
            prev_pub = len(bridge.cloud_pub.published)
            bridge.on_cloud(c2)
            self.assertEqual(len(bridge.cloud_pub.published), prev_pub + 1)
            pub_msg = bridge.cloud_pub.published[-1]
            self.assertEqual(pub_msg.width, 2)
            out_pts = np.frombuffer(pub_msg.data, dtype=np.float32).reshape((-1, 3))
            self.assertTrue(np.all(out_pts[:, 2] >= 0.099))
            self.assertTrue(np.all(out_pts[:, 2] <= 0.351))

    def test_goal_smoothing_stale_decoupling_and_d455_uwb_visual_boost(self) -> None:
        # 1. smooth_goal_xy clamps 3.3 m ghost spike to <= 0.85 m step * 0.40 EMA = 0.34 m
        sx, sy = smooth_goal_xy((1.0, 0.0), (4.3, 0.0), alpha=0.40, max_step_m=0.85)
        self.assertAlmostEqual(sx, 1.34, places=3)
        self.assertAlmostEqual(sy, 0.0, places=3)

        # 2. Stale SCAN-Planner scan_cmd=(0, 0, +0.60) MUST NOT leak when dist_to_goal < 0.30 m
        # 2a. Stationary hold (TANGENT) -> pure (0, 0, 0)
        cmd_hold = compute_output_cmd(
            active=True,
            dry_run=False,
            estop=False,
            motion_blocked=False,
            host_stale=False,
            goal=(0.05, 0.0, 0.0, "TANGENT"),
            robot_xy_yaw=(0.0, 0.0, 0.0),
            scan_cmd=(0.0, 0.0, 0.60),
            scan_fresh=True,
            limits=(0.40, 0.20, 0.60),
        )
        self.assertEqual(cmd_hold, (0.0, 0.0, 0.0, False))

        # 2b. IN_PLACE_YAW within +/-10 deg deadband -> pure (0, 0, 0), ignoring stale wz=+0.60
        cmd_deadband = compute_output_cmd(
            active=True,
            dry_run=False,
            estop=False,
            motion_blocked=False,
            host_stale=False,
            goal=(0.0, 0.0, math.radians(6.0), "IN_PLACE_YAW"),
            robot_xy_yaw=(0.0, 0.0, 0.0),
            scan_cmd=(0.0, 0.0, 0.60),
            scan_fresh=True,
            limits=(0.40, 0.20, 0.60),
        )
        self.assertEqual(cmd_deadband, (0.0, 0.0, 0.0, False))

        # 3. UWB-assisted D455 lock boost keeps owner_in_camera=True even when raw HSV drifts to ~0.45
        with tempfile.TemporaryDirectory() as tmpdir:
            lease_path = str(pathlib.Path(tmpdir) / "lease.json")
            arbiter = MotionLeaseArbiter(lease_path, default_ttl_s=10.0)
            rt_cfg = HostRuntimeConfig(
                dry_run=True,
                use_scan_planner=False,
                camera_enabled=True,
                lease_file=lease_path,
            )
            rt = FollowHostRuntime(rt_cfg, MVConfig(), sink=NullVelocitySink(), lease_arbiter=arbiter)
            rt.start(dry_run=True)

            sig_init = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] + [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            sig_drifted = [0.45, 0.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] + [0.45, 0.55, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            # Lock template over 2 matching frames (cam=1.05 m vs uwb=0.80 m -> 0.80+0.25=1.05 m)
            for k in range(2):
                rt.ingest_camera_packet({"dets": [{"x": 1.05, "y": 0.05, "sig": sig_init}]}, wall_now=10.0 + 0.1 * k)
                rt.process_packet(
                    {
                        "t_lidar": 0.1 * k,
                        "robot": {"mode": 3, "x": 0.0, "y": 0.0, "yaw": 0.0},
                        "uwb": {"valid": True, "joy_mode": 2, "dist": 0.80, "raw_yaw": 0.5 * math.pi, "buttons": 0},
                        "clusters": [{"x": 1.05, "y": 0.05}],
                        "grid": {"min": -6.0, "res": 0.1, "n": 120, "occ_idx": []},
                    },
                    wall_now=10.0 + 0.1 * k,
                )
            self.assertIsNotNone(rt._owner_color_sig)

            # Next frame: HSV drifts to ~0.45 raw similarity, but range matches UWB -> boosted >= 0.78 & stays in camera!
            rt.ingest_camera_packet({"dets": [{"x": 1.25, "y": 0.0, "sig": sig_drifted}]}, wall_now=10.3)
            st = rt.process_packet(
                {
                    "t_lidar": 0.3,
                    "robot": {"mode": 3, "x": 0.0, "y": 0.0, "yaw": 0.0},
                    "uwb": {"valid": True, "joy_mode": 2, "dist": 1.00, "raw_yaw": 0.5 * math.pi, "buttons": 0},
                    "clusters": [{"x": 1.25, "y": 0.0}],
                    "grid": {"min": -6.0, "res": 0.1, "n": 120, "occ_idx": []},
                },
                wall_now=10.3,
            )
            self.assertTrue(st["owner_locked"])
            self.assertTrue(st["owner_in_camera"])
            self.assertGreaterEqual(st["cam_dets"][0][2], 0.78)

    def test_uwb_off_single_person_d455_visual_lock_boost(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            lease_path = str(pathlib.Path(tmpdir) / "lease.json")
            arbiter = MotionLeaseArbiter(lease_path, default_ttl_s=10.0)
            rt_cfg = HostRuntimeConfig(
                dry_run=True,
                use_scan_planner=False,
                camera_enabled=True,
                lease_file=lease_path,
            )
            rt = FollowHostRuntime(rt_cfg, MVConfig(), sink=NullVelocitySink(), lease_arbiter=arbiter)
            rt.start(dry_run=True)

            sig = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] + [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            # UWB off, 1 real person in D455 at (1.8, 0.2) + 1 static furniture LiDAR cluster at (1.2, -1.0)
            st: Dict[str, Any] = {}
            for k in range(3):
                rt.ingest_camera_packet({"dets": [{"x": 1.80, "y": 0.20, "sig": sig}]}, wall_now=20.0 + 0.1 * k)
                st = rt.process_packet(
                    {
                        "t_lidar": 0.1 * k,
                        "robot": {"mode": 3, "x": 0.0, "y": 0.0, "yaw": 0.0},
                        "uwb": {"valid": False, "joy_mode": 0, "dist": 0.0, "raw_yaw": 0.0, "buttons": 0},
                        "clusters": [{"x": 1.20, "y": -1.00}, {"x": 1.80, "y": 0.20}],
                        "grid": {"min": -6.0, "res": 0.1, "n": 120, "occ_idx": []},
                    },
                    wall_now=20.0 + 0.1 * k,
                )
            self.assertTrue(st["owner_locked"])
            self.assertTrue(st["owner_in_camera"])
            self.assertGreaterEqual(st["cam_dets"][0][2], 0.80)
            self.assertIsNotNone(st["owner_xy"])
            self.assertAlmostEqual(st["owner_xy"][0], 1.80, delta=0.25)
            self.assertAlmostEqual(st["owner_xy"][1], 0.20, delta=0.25)

    def test_no_blind_reverse_and_fast_visual_handoff_from_blind_track(self) -> None:
        # 1. Negative scan_cmd vx (-0.25 m/s) MUST be clamped to 0.0 (no blind reverse)
        cmd_rev = compute_output_cmd(
            active=True,
            dry_run=False,
            estop=False,
            motion_blocked=False,
            host_stale=False,
            goal=(2.0, 0.0, 0.0, "TANGENT"),
            robot_xy_yaw=(0.0, 0.0, 0.0),
            scan_cmd=(-0.25, -0.05, 0.15),
            scan_fresh=True,
            limits=(0.80, 0.30, 0.80),
        )
        self.assertEqual(cmd_rev[0], 0.0)
        self.assertAlmostEqual(cmd_rev[1], -0.05, places=4)
        self.assertAlmostEqual(cmd_rev[2], 0.15, places=4)
        self.assertFalse(cmd_rev[3])

        # 1b. Rear goal with reverse scan_cmd=(-0.21, -0.03, 0.0) MUST actively turn in place instead of stalling!
        cmd_rear = compute_output_cmd(
            active=True,
            dry_run=False,
            estop=False,
            motion_blocked=False,
            host_stale=False,
            goal=(-2.0, 0.5, 0.0, "TANGENT"),
            robot_xy_yaw=(0.0, 0.0, 0.0),
            scan_cmd=(-0.21, -0.03, 0.0),
            scan_fresh=True,
            limits=(1.00, 0.30, 1.00),
        )
        self.assertEqual(cmd_rear[0], 0.0)
        self.assertEqual(cmd_rear[1], 0.0)
        self.assertGreater(cmd_rear[2], 0.8)
        self.assertFalse(cmd_rear[3])

        # 1c. Stalled SCAN-Planner wakeup publishes goal after 0.80 s even if goal did not move
        self.assertTrue(
            should_publish_goal(
                active=True,
                estop=False,
                motion_blocked=False,
                goal=(1.5, 0.0, 0.0, "TANGENT"),
                robot_xy=(0.0, 0.0),
                last_pub_goal=(1.5, 0.0, 0.0),
                last_pub_goal_t=10.0,
                now=10.85,
                odom_warmed=True,
                scan_stalled=True,
            )
        )

        # 2. Fast visual handoff: if owner_trk is locked on a LiDAR-only track that goes blind,
        # a high-confidence D455 detection right in front immediately takes over without waiting for watchdog.
        with tempfile.TemporaryDirectory() as tmpdir:
            lease_path = str(pathlib.Path(tmpdir) / "lease.json")
            arbiter = MotionLeaseArbiter(lease_path, default_ttl_s=10.0)
            rt_cfg = HostRuntimeConfig(
                dry_run=True,
                use_scan_planner=False,
                camera_enabled=True,
                lease_file=lease_path,
            )
            rt = FollowHostRuntime(rt_cfg, MVConfig(), sink=NullVelocitySink(), lease_arbiter=arbiter)
            rt.start(dry_run=True)

            # First 4 frames: UWB locks onto a pure-LiDAR cluster at (2.5, 1.5) (distance ~2.92 m)
            for k in range(4):
                rt.process_packet(
                    {
                        "t_lidar": 0.1 * k,
                        "robot": {"mode": 3, "x": 0.0, "y": 0.0, "yaw": 0.0},
                        "uwb": {"valid": True, "joy_mode": 2, "dist": 2.90, "raw_yaw": 0.5 * math.pi + 0.54, "is_new": True, "buttons": 0},
                        "clusters": [{"x": 2.50, "y": 1.50}],
                        "grid": {"min": -6.0, "res": 0.1, "n": 120, "occ_idx": []},
                    },
                    wall_now=30.0 + 0.1 * k,
                )
            # Next frame: old track vanishes (blind/static furniture) and real human appears in D455 at (1.70, 0.0) matching UWB 1.45+0.25=1.70
            sig = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] + [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            rt.ingest_camera_packet({"dets": [{"x": 1.70, "y": 0.0, "sig": sig}]}, wall_now=30.5)
            st = rt.process_packet(
                {
                    "t_lidar": 0.5,
                    "robot": {"mode": 3, "x": 0.0, "y": 0.0, "yaw": 0.0},
                    "uwb": {"valid": True, "joy_mode": 2, "dist": 1.45, "raw_yaw": 0.5 * math.pi, "is_new": True, "buttons": 0},
                    "clusters": [{"x": 2.50, "y": 1.50}],
                    "grid": {"min": -6.0, "res": 0.1, "n": 120, "occ_idx": []},
                },
                wall_now=30.5,
            )
            self.assertTrue(st["owner_locked"])
            self.assertTrue(st["owner_in_camera"])
            self.assertAlmostEqual(st["owner_xy"][0], 1.70, delta=0.20)
            self.assertAlmostEqual(st["owner_xy"][1], 0.0, delta=0.20)


if __name__ == "__main__":
    unittest.main()
