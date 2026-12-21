"""Black-box unit, protocol mutual-exclusion, and closed-loop acceptance tests for 20 Hz reactive mode."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import pathlib
import socket
import sys
import tempfile
import threading
import types
import unittest
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple
from unittest import mock

import numpy as np

FOLLOW_ANT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(FOLLOW_ANT_ROOT) not in sys.path:
    sys.path.insert(0, str(FOLLOW_ANT_ROOT))

import as2_follow_host.host_runtime as host_runtime_mod  # noqa: E402
from as2_follow_host.calibrate_camera_extrinsic import (  # noqa: E402
    compose_extrinsic_transforms,
    estimate_extrinsic_offsets,
)
from as2_follow_host.follow_service import create_http_server  # noqa: E402
from as2_follow_host.host_runtime import (  # noqa: E402
    FollowHostRuntime,
    HostObstacleGrid,
    HostRuntimeConfig,
    MotionLeaseArbiter,
    NullVelocitySink,
)
from as2_follow_host.reactive_controller import (  # noqa: E402
    NetDisplacementHeadingEstimator,
    ReactiveConfig,
    ReactiveController,
    SpaceAdaptiveAnchor,
    query_clearance,
)
from as2_follow_host.scan_adapter.follow_scan_bridge import SPORT_PACK  # noqa: E402
from mv_follow.types import (  # noqa: E402
    MVConfig,
    RobotState,
    TrackedPerson,
    TrackedWorld,
    wrap_angle,
)


# ---------------------------------------------------------------------------
# Shared Helpers & Stubs
# ---------------------------------------------------------------------------


def _http_req(
    url: str,
    method: str = "GET",
    payload: Optional[Dict[str, Any]] = None,
) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _occ_index_for_local_xy(
    bx: float,
    by: float,
    grid_min_m: float = -6.0,
    res_m: float = 0.10,
    grid_n: int = 120,
) -> Optional[int]:
    ix = int(math.floor((bx - grid_min_m) / res_m))
    iy = int(math.floor((by - grid_min_m) / res_m))
    if 0 <= ix < grid_n and 0 <= iy < grid_n:
        return iy * grid_n + ix
    return None


def _world_points_to_local_occ(
    robot: RobotState,
    world_pts: Sequence[Tuple[float, float]],
    grid_min_m: float = -6.0,
    res_m: float = 0.10,
    grid_n: int = 120,
) -> List[int]:
    if not world_pts:
        return []
    c_r, s_r = math.cos(robot.yaw), math.sin(robot.yaw)
    seen = set()
    out: List[int] = []
    for wx, wy in world_pts:
        dx = wx - robot.x
        dy = wy - robot.y
        bx = c_r * dx + s_r * dy
        by = -s_r * dx + c_r * dy
        idx = _occ_index_for_local_xy(bx, by, grid_min_m, res_m, grid_n)
        if idx is not None and idx not in seen:
            seen.add(idx)
            out.append(idx)
    return out


def _rect_outline_pts(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    step: float = 0.08,
) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    nx = max(1, int(math.ceil((x1 - x0) / step)))
    ny = max(1, int(math.ceil((y1 - y0) / step)))
    for i in range(nx + 1):
        px = x0 + (x1 - x0) * (i / nx)
        for j in range(ny + 1):
            py = y0 + (y1 - y0) * (j / ny)
            pts.append((px, py))
    return pts


def _circle_pts(cx: float, cy: float, r: float, step: float = 0.08) -> List[Tuple[float, float]]:
    pts: List[Tuple[float, float]] = []
    n = max(1, int(math.ceil(2.0 * r / step)))
    for i in range(n + 1):
        px = cx - r + (2.0 * r) * (i / n)
        for j in range(n + 1):
            py = cy - r + (2.0 * r) * (j / n)
            if math.hypot(px - cx, py - cy) <= r:
                pts.append((px, py))
    return pts


def _segment_los_clear(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    wall_rects: Sequence[Tuple[float, float, float, float]],
    step: float = 0.05,
) -> bool:
    dist = math.hypot(x1 - x0, y1 - y0)
    n = max(2, int(math.ceil(dist / step)) + 1)
    for k in range(n):
        t = k / (n - 1)
        px = x0 + t * (x1 - x0)
        py = y0 + t * (y1 - y0)
        for rx0, ry0, rx1, ry1 in wall_rects:
            if rx0 <= px <= rx1 and ry0 <= py <= ry1:
                return False
    return True


def _make_ros2_stub_modules() -> Dict[str, types.ModuleType]:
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
            self.subscription_count = 1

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

    def recvfrom(self, _bufsize: int) -> Tuple[bytes, Tuple[str, int]]:
        if not self.queue:
            raise BlockingIOError()
        return self.queue.pop(0), ("127.0.0.1", 50000)

    def close(self) -> None:
        self.closed = True


class _CoupledGoalSenderSocket:
    """In-memory UDP 9995 pipe forwarding host JSON packets directly into bridge goal_sock."""

    def __init__(self, target_sock: _FakeGoalSocket) -> None:
        self.target = target_sock
        self.sent_packets: List[Dict[str, Any]] = []
        self.closed = False

    def sendto(self, data: bytes, _addr: Tuple[str, int]) -> int:
        self.target.queue.append(data)
        self.sent_packets.append(json.loads(data.decode("utf-8")))
        return len(data)

    def close(self) -> None:
        self.closed = True


class _RecordingUdp9998Bus:
    """Captures all UDP 9998 writes from both FollowHostRuntime and FollowScanBridge."""

    def __init__(self) -> None:
        self.step_writers: List[str] = []
        self.all_events: List[Tuple[str, float, float, float, bool]] = []
        self.rt: Optional[FollowHostRuntime] = None
        self.bridge: Optional[Any] = None
        self.testcase: Optional[unittest.TestCase] = None

    def bind_endpoints(self, rt: FollowHostRuntime, bridge: Any, testcase: unittest.TestCase) -> None:
        self.rt = rt
        self.bridge = bridge
        self.testcase = testcase

    def begin_step(self) -> None:
        self.step_writers = []

    def record(self, source: str, vx: float, vy: float, wz: float, estop: bool) -> None:
        self.step_writers.append(source)
        self.all_events.append((source, float(vx), float(vy), float(wz), bool(estop)))
        if self.rt is not None and self.bridge is not None and self.testcase is not None:
            if source == "host":
                self.testcase.assertNotEqual(
                    self.bridge.control_owner,
                    "scan_planner",
                    "Host wrote UDP 9998 while bridge held scan_planner ownership",
                )
                self.testcase.assertTrue(
                    self.rt._udp_9998_owner == "HOST_REACTIVE" or estop,
                    f"Host wrote non-estop UDP 9998 in state {self.rt._udp_9998_owner}",
                )
            elif source == "bridge":
                self.testcase.assertEqual(
                    self.rt._udp_9998_owner,
                    "SCAN_PLANNER",
                    f"Bridge wrote UDP 9998 while host owner was {self.rt._udp_9998_owner}",
                )
                self.testcase.assertEqual(
                    self.bridge.control_owner,
                    "scan_planner",
                    f"Bridge wrote UDP 9998 in bridge control_owner={self.bridge.control_owner}",
                )

    def assert_at_most_one_writer_this_step(self, testcase: unittest.TestCase) -> set:
        writers = set(self.step_writers)
        testcase.assertLessEqual(
            len(writers),
            1,
            f"UDP 9998 dual-writer overlap detected in single step: {self.step_writers}",
        )
        return writers


class _RecordingHostSink:
    def __init__(self, bus: _RecordingUdp9998Bus) -> None:
        self.bus = bus
        self.history: List[Tuple[float, float, float]] = []
        self.estop_history: List[bool] = []

    def send(self, vx: float, vy: float, wz: float, estop: bool = False) -> None:
        self.history.append((float(vx), float(vy), float(wz)))
        self.estop_history.append(bool(estop))
        self.bus.record("host", vx, vy, wz, estop)


class _CoupledBridgeSportSocket:
    def __init__(self, bus: _RecordingUdp9998Bus) -> None:
        self.bus = bus
        self.sent: List[Tuple[float, float, float, bool]] = []
        self.closed = False

    def sendto(self, data: bytes, _addr: Tuple[str, int]) -> int:
        vx, vy, wz, estop = SPORT_PACK.unpack(data)
        self.sent.append((float(vx), float(vy), float(wz), bool(estop)))
        self.bus.record("bridge", vx, vy, wz, estop)
        return len(data)

    def close(self) -> None:
        self.closed = True


def _load_mocked_bridge_module() -> Any:
    bridge_path = FOLLOW_ANT_ROOT / "as2_follow_host" / "scan_adapter" / "follow_scan_bridge.py"
    stubs = _make_ros2_stub_modules()
    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("_test_reactive_bridge_stubbed", str(bridge_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


def _make_sensor_packet(
    t: float,
    robot: RobotState,
    owner_world_xy: Optional[Tuple[float, float]],
    world_obs_pts: Sequence[Tuple[float, float]] = (),
    *,
    mode: int = 3,
    buttons: int = 0,
    uwb_valid: bool = True,
    uwb_flip_180: bool = False,
    extra_clusters_world: Sequence[Tuple[float, float]] = (),
    mv_cfg: Optional[MVConfig] = None,
) -> Dict[str, Any]:
    cfg = mv_cfg if mv_cfg is not None else MVConfig()
    c_r, s_r = math.cos(robot.yaw), math.sin(robot.yaw)
    clusters: List[Dict[str, Any]] = []

    if owner_world_xy is not None:
        dx = owner_world_xy[0] - robot.x
        dy = owner_world_xy[1] - robot.y
        bx = c_r * dx + s_r * dy
        by = -s_r * dx + c_r * dy
        clusters.append({"x": bx, "y": by, "w": 0.45, "h": 1.65, "n": 40})
        bear = math.atan2(by, bx)
        if uwb_flip_180:
            bear = wrap_angle(bear + math.pi)
        raw_yaw = wrap_angle((bear - cfg.uwb_yaw_offset_rad) * cfg.uwb_yaw_sign)
        uwb_dist = math.hypot(bx, by)
    else:
        raw_yaw = 0.5 * math.pi
        uwb_dist = 2.0

    for ex, ey in extra_clusters_world:
        dx = ex - robot.x
        dy = ey - robot.y
        bx = c_r * dx + s_r * dy
        by = -s_r * dx + c_r * dy
        clusters.append({"x": bx, "y": by, "w": 0.45, "h": 1.65, "n": 30})

    occ_idx = _world_points_to_local_occ(robot, world_obs_pts)
    return {
        "t_lidar": float(t),
        "seq": int(round(t * 20)) + 1,
        "robot": {
            "mode": int(mode),
            "gait": 1,
            "x": float(robot.x),
            "y": float(robot.y),
            "yaw": float(robot.yaw),
            "vx": float(robot.vx),
            "vy": float(robot.vy),
            "wz": float(robot.omega),
        },
        "uwb": {
            "valid": bool(uwb_valid),
            "joy_mode": 2 if uwb_valid else 0,
            "dist": float(uwb_dist),
            "raw_yaw": float(raw_yaw),
            "is_new": True,
            "buttons": int(buttons),
        },
        "clusters": clusters,
        "grid": {"min": -6.0, "res": 0.10, "n": 120, "occ_idx": occ_idx},
    }


def _advance_robot(robot: RobotState, vx: float, vy: float, wz: float, dt: float) -> RobotState:
    yaw_mid = robot.yaw + 0.5 * wz * dt
    c_m, s_m = math.cos(yaw_mid), math.sin(yaw_mid)
    nx = robot.x + (c_m * vx - s_m * vy) * dt
    ny = robot.y + (s_m * vx + c_m * vy) * dt
    nyaw = wrap_angle(robot.yaw + wz * dt)
    return RobotState(x=nx, y=ny, yaw=nyaw, vx=vx, vy=vy, omega=wz)


# ---------------------------------------------------------------------------
# §8.1 Regression, Compatibility & Python 3.8 AST / Import Audit
# ---------------------------------------------------------------------------


class TestRegressionAndCompatibility(unittest.TestCase):
    def test_follow_host_json_defaults_and_mv_config_preserved(self) -> None:
        cfg_path = FOLLOW_ANT_ROOT / "as2_follow_host" / "config" / "follow_host.json"
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertTrue(raw["dry_run"])
        self.assertIn(raw["control_mode"], ("leash_lead", "reactive"))
        self.assertTrue(raw["use_scan_planner"])
        self.assertEqual(set(raw["camera_extrinsic"].keys()), {"tx", "ty", "yaw_deg"})
        for k in ("tx", "ty", "yaw_deg"):
            self.assertIsInstance(raw["camera_extrinsic"][k], (int, float))
        self.assertIn("reactive_config", raw)

        rt_cfg, mv_cfg = HostRuntimeConfig.from_json(cfg_path)
        self.assertTrue(rt_cfg.dry_run)
        self.assertEqual(rt_cfg.control_mode, raw["control_mode"])
        self.assertTrue(rt_cfg.use_scan_planner)
        self.assertAlmostEqual(rt_cfg.control_hz, 20.0, places=4)
        self.assertAlmostEqual(rt_cfg.camera_extrinsic_tx, raw["camera_extrinsic"]["tx"], places=6)
        self.assertAlmostEqual(rt_cfg.camera_extrinsic_ty, raw["camera_extrinsic"]["ty"], places=6)
        self.assertAlmostEqual(rt_cfg.camera_extrinsic_yaw_deg, raw["camera_extrinsic"]["yaw_deg"], places=6)

        # Verify mv_config matches follow_host.json
        self.assertAlmostEqual(mv_cfg.max_vx, raw["mv_config"]["max_vx"], places=4)
        self.assertAlmostEqual(mv_cfg.max_vy, raw["mv_config"]["max_vy"], places=4)
        self.assertAlmostEqual(mv_cfg.max_vyaw, raw["mv_config"]["max_vyaw"], places=4)
        self.assertAlmostEqual(mv_cfg.desired_dist_m, 1.65, places=4)
        self.assertEqual(mv_cfg.preferred_side, 1)
        self.assertAlmostEqual(mv_cfg.uwb_yaw_offset_rad, -0.5 * math.pi, places=6)
        self.assertAlmostEqual(mv_cfg.uwb_yaw_sign, 1.0, places=6)
        self.assertEqual(mv_cfg.candidate_radii_m, (1.05, 1.35, 1.65, 1.95))

    def test_minimal_empty_json_resolves_to_scan_planner(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            p = pathlib.Path(tmpdir) / "empty.json"
            p.write_text("{}", encoding="utf-8")
            rt_cfg, _ = HostRuntimeConfig.from_json(p)
            self.assertEqual(rt_cfg.control_mode, "scan_planner")
            self.assertTrue(rt_cfg.use_scan_planner)

        self.assertEqual(HostRuntimeConfig(use_scan_planner=False).control_mode, "reactive")
        self.assertEqual(HostRuntimeConfig(control_mode="auto", use_scan_planner=True).control_mode, "scan_planner")
        with self.assertRaises(ValueError):
            HostRuntimeConfig(control_mode="unknown_mode")

    def test_scan_planner_mode_routes_identically_with_zero_sink_send(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            empty_json = pathlib.Path(tmpdir) / "empty.json"
            empty_json.write_text("{}", encoding="utf-8")
            legacy_cfg, legacy_mv = HostRuntimeConfig.from_json(empty_json)
            legacy_cfg.dry_run = False
            legacy_cfg.lease_file = str(pathlib.Path(tmpdir) / "lease_legacy.json")

            explicit_cfg = HostRuntimeConfig(
                control_mode="scan_planner",
                use_scan_planner=True,
                dry_run=False,
                lease_file=str(pathlib.Path(tmpdir) / "lease_explicit.json"),
            )

            sock_leg = _FakeGoalSocket()
            sock_exp = _FakeGoalSocket()
            tx_leg = _CoupledGoalSenderSocket(sock_leg)
            tx_exp = _CoupledGoalSenderSocket(sock_exp)
            sink_leg = NullVelocitySink()
            sink_exp = NullVelocitySink()

            rt_leg = FollowHostRuntime(legacy_cfg, legacy_mv, sink=sink_leg)
            rt_exp = FollowHostRuntime(explicit_cfg, MVConfig(), sink=sink_exp)
            if rt_leg._scan_goal_sock is not None:
                rt_leg._scan_goal_sock.close()
            if rt_exp._scan_goal_sock is not None:
                rt_exp._scan_goal_sock.close()
            rt_leg._scan_goal_sock = tx_leg  # type: ignore[assignment]
            rt_exp._scan_goal_sock = tx_exp  # type: ignore[assignment]

            rt_leg.start(dry_run=False)
            rt_exp.start(dry_run=False)

            robot = RobotState(x=0.0, y=0.0, yaw=0.0)
            for k in range(10):
                t = 100.0 + 0.1 * k
                owner_xy = (2.2 + 0.04 * k, 0.15)
                pkt = _make_sensor_packet(t, robot, owner_xy, mv_cfg=legacy_mv)
                st_l = rt_leg.process_packet(pkt, wall_now=t)
                st_e = rt_exp.process_packet(pkt, wall_now=t)
                self.assertEqual(st_l["control_mode"], "scan_planner")
                self.assertEqual(st_e["control_mode"], "scan_planner")
                self.assertEqual(st_l["control_owner"], "scan_planner")
                self.assertEqual(st_e["control_owner"], "scan_planner")
                self.assertEqual(st_l["reactive_state"], "SCAN_PLANNER")
                self.assertEqual(st_l["fsm_state"], st_e["fsm_state"])
                self.assertEqual(st_l["goal_pose"], st_e["goal_pose"])
                self.assertEqual(st_l["intended_vel"], st_e["intended_vel"])

            self.assertEqual(sink_leg.history, [])
            self.assertEqual(sink_exp.history, [])
            self.assertEqual(len(tx_leg.sent_packets), len(tx_exp.sent_packets))
            self.assertEqual(tx_leg.sent_packets[-1]["goal"], tx_exp.sent_packets[-1]["goal"])
            self.assertEqual(tx_leg.sent_packets[-1]["control_owner"], "scan_planner")

    def test_python38_ast_and_import_dependency_audit(self) -> None:
        stdlib_names = set(getattr(sys, "stdlib_module_names", set()))
        self.assertTrue(stdlib_names, "Python 3.10+ sys.stdlib_module_names expected in test env")
        internal_roots = {"mv_follow", "as2_follow_host"}
        mv_local_mods = {
            p.stem for p in (FOLLOW_ANT_ROOT / "mv_follow").glob("*.py") if p.stem != "__init__"
        }
        ros_optional = {"rclpy", "geometry_msgs", "nav_msgs", "sensor_msgs"}
        vision_optional = {"cv2", "torch", "tensorrt"}

        audited_files = []
        for sub in ("mv_follow", "as2_follow_host"):
            for py_path in sorted((FOLLOW_ANT_ROOT / sub).rglob("*.py")):
                audited_files.append(py_path)
                src = py_path.read_text(encoding="utf-8")
                # 1. Python 3.8 syntax check
                tree = ast.parse(src, filename=str(py_path), feature_version=(3, 8))

                # 2. Import audit
                rel = py_path.relative_to(FOLLOW_ANT_ROOT).as_posix()
                allowed = stdlib_names | {"numpy", "scipy"} | internal_roots
                if rel.startswith("mv_follow/"):
                    allowed = allowed | mv_local_mods
                elif rel == "as2_follow_host/scan_adapter/follow_scan_bridge.py":
                    allowed = allowed | ros_optional
                elif rel == "as2_follow_host/vision_person_node.py":
                    allowed = allowed | vision_optional

                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            top = alias.name.split(".")[0]
                            self.assertIn(top, allowed, f"Disallowed import {top!r} in {rel}")
                    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                        top = node.module.split(".")[0]
                        self.assertIn(top, allowed, f"Disallowed import {top!r} in {rel}")

                # Specifically ensure follow_scan_bridge ROS imports live inside try/except ImportError
                if rel == "as2_follow_host/scan_adapter/follow_scan_bridge.py":
                    top_level_ros = []
                    for stmt in tree.body:
                        if isinstance(stmt, ast.Import):
                            for a in stmt.names:
                                if a.name.split(".")[0] in ros_optional:
                                    top_level_ros.append(a.name)
                        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                            if stmt.module.split(".")[0] in ros_optional:
                                top_level_ros.append(stmt.module)
                    self.assertEqual(top_level_ros, [], "ROS2 imports in follow_scan_bridge must be inside try/except")

        self.assertGreaterEqual(len(audited_files), 15)


# ---------------------------------------------------------------------------
# §8.2 Protocol-Level UDP 127.0.0.1:9998 Mutual Exclusion
# ---------------------------------------------------------------------------


class TestUdp9998MutualExclusion(unittest.TestCase):
    def _build_coupled_pair(
        self,
        tmpdir: str,
        fake_clock: List[float],
        *,
        control_mode: str = "reactive",
        use_scan_planner: bool = True,
        dry_run: bool = False,
    ) -> Tuple[FollowHostRuntime, Any, _RecordingUdp9998Bus, _RecordingHostSink, _CoupledGoalSenderSocket]:
        mod = _load_mocked_bridge_module()
        bus = _RecordingUdp9998Bus()
        goal_sock = _FakeGoalSocket()
        sport_sock = _CoupledBridgeSportSocket(bus)

        sock_idx = [0]

        def _fake_socket(*_args: Any, **_kwargs: Any) -> Any:
            idx = sock_idx[0]
            sock_idx[0] += 1
            return goal_sock if idx == 0 else sport_sock

        with mock.patch.object(mod.socket, "socket", side_effect=_fake_socket), mock.patch.object(
            mod.time, "monotonic", side_effect=lambda: fake_clock[0]
        ):
            bridge = mod.FollowScanBridge()
        bridge._mod = mod

        mv_cfg = MVConfig(max_vx=0.50, max_vy=0.25, max_vyaw=0.80)
        rt_cfg = HostRuntimeConfig(
            lease_file=str(pathlib.Path(tmpdir) / "lease.json"),
            dry_run=dry_run,
            use_scan_planner=use_scan_planner,
            control_mode=control_mode,
            camera_enabled=False,
        )
        sink = _RecordingHostSink(bus)
        tx_sock = _CoupledGoalSenderSocket(goal_sock)
        rt = FollowHostRuntime(rt_cfg, mv_cfg, sink=sink)  # type: ignore[arg-type]
        if rt._scan_goal_sock is not None:
            rt._scan_goal_sock.close()
        rt._scan_goal_sock = tx_sock  # type: ignore[assignment]
        bus.bind_endpoints(rt, bridge, self)
        return rt, bridge, bus, sink, tx_sock

    def test_startup_reclaim_guard_mode_switch_dry_run_zeroing_and_estop(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_clock = [1000.0]
            rt, bridge, bus, sink, tx_sock = self._build_coupled_pair(tmpdir, fake_clock)
            mod = bridge._mod

            with mock.patch.object(host_runtime_mod.time, "time", side_effect=lambda: fake_clock[0]), mock.patch.object(
                mod.time, "monotonic", side_effect=lambda: fake_clock[0]
            ):
                # 1. Startup in reactive + use_scan_planner=True -> RECLAIM_GUARD, _guard_until_t=None
                self.assertEqual(rt._udp_9998_owner, "RECLAIM_GUARD")
                self.assertIsNone(rt._guard_until_t)

                bus.begin_step()
                ok, _ = rt.start(dry_run=False)
                self.assertTrue(ok)
                # First "host_reactive" UDP 9995 packet anchored _guard_until_t
                self.assertIsNotNone(rt._guard_until_t)
                self.assertAlmostEqual(rt._guard_until_t, 1000.15, places=6)
                self.assertEqual(tx_sock.sent_packets[-1]["control_owner"], "host_reactive")
                bridge.on_tick()
                bus.assert_at_most_one_writer_this_step(self)
                self.assertEqual(bus.step_writers, [])

                robot = RobotState(x=0.0, y=0.0, yaw=0.0)
                owner_xy = (2.8, 0.0)

                # Step through guard window (< 0.15 s): ZERO writes to UDP 9998 from EITHER side
                for _ in range(2):
                    fake_clock[0] += 0.05
                    bus.begin_step()
                    rt.process_packet(_make_sensor_packet(fake_clock[0], robot, owner_xy), wall_now=fake_clock[0])
                    bridge.on_tick()
                    writers = bus.assert_at_most_one_writer_this_step(self)
                    self.assertEqual(writers, set())
                    self.assertEqual(rt.status()["control_owner"], "reclaim_guard")

                # Past 0.15 s guard -> HOST_REACTIVE takes ownership; bridge never writes
                fake_clock[0] += 0.06
                bus.begin_step()
                rt.process_packet(_make_sensor_packet(fake_clock[0], robot, owner_xy), wall_now=fake_clock[0])
                bridge.on_tick()
                self.assertEqual(bus.assert_at_most_one_writer_this_step(self), {"host"})
                self.assertEqual(rt.status()["control_owner"], "host_reactive")

                for _ in range(5):
                    fake_clock[0] += 0.05
                    bus.begin_step()
                    rt.process_packet(_make_sensor_packet(fake_clock[0], robot, owner_xy), wall_now=fake_clock[0])
                    bridge.on_tick()
                    writers = bus.assert_at_most_one_writer_this_step(self)
                    self.assertEqual(writers, {"host"})
                    self.assertEqual(rt.status()["control_owner"], "host_reactive")

                # 2. Switch reactive -> scan_planner -> reactive
                bus.begin_step()
                st_sp = rt.update_config({"control_mode": "scan_planner"})
                self.assertEqual(st_sp["control_owner"], "scan_planner")
                self.assertEqual(tx_sock.sent_packets[-1]["control_owner"], "scan_planner")
                # Host emitted final (0,0,0) before switching to SCAN_PLANNER
                self.assertEqual(sink.history[-1], (0.0, 0.0, 0.0))
                bus.assert_at_most_one_writer_this_step(self)

                # Bridge receives SCAN_PLANNER and /cmd_vel -> only bridge writes to UDP 9998
                bus.begin_step()
                twist = mod.Twist()
                twist.linear.x = 0.25
                bridge.on_cmd_vel(twist)
                bridge.on_tick()
                bus.assert_at_most_one_writer_this_step(self)

                for _ in range(5):
                    fake_clock[0] += 0.05
                    bus.begin_step()
                    rt.process_packet(_make_sensor_packet(fake_clock[0], robot, owner_xy), wall_now=fake_clock[0])
                    bridge.on_cmd_vel(twist)
                    bridge.on_tick()
                    writers = bus.assert_at_most_one_writer_this_step(self)
                    self.assertEqual(writers, {"bridge"})

                # Switch scan_planner -> reactive: enters RECLAIM_GUARD, bridge immediately stops
                bus.begin_step()
                st_rx = rt.update_config({"control_mode": "reactive"})
                self.assertEqual(st_rx["control_owner"], "reclaim_guard")
                self.assertEqual(tx_sock.sent_packets[-1]["control_owner"], "host_reactive")
                bridge.on_tick()
                writers = bus.assert_at_most_one_writer_this_step(self)
                self.assertEqual(writers, set())

                # Guard ticks: zero writes
                for _ in range(2):
                    fake_clock[0] += 0.05
                    bus.begin_step()
                    rt.control_tick(wall_now=fake_clock[0])
                    bridge.on_tick()
                    self.assertEqual(bus.assert_at_most_one_writer_this_step(self), set())

                # Guard expires -> HOST_REACTIVE resumes
                fake_clock[0] += 0.06
                bus.begin_step()
                rt.control_tick(wall_now=fake_clock[0])
                bridge.on_tick()
                self.assertEqual(bus.assert_at_most_one_writer_this_step(self), {"host"})

                # 3. Live dry_run=False -> True immediately zeroes hardware velocity BEFORE flipping flag
                prev_len = len(sink.history)
                rt.update_config({"dry_run": True})
                self.assertEqual(len(sink.history), prev_len + 1)
                self.assertEqual(sink.history[-1], (0.0, 0.0, 0.0))
                self.assertTrue(rt.status()["dry_run"])
                # Subsequent ticks send nothing
                fake_clock[0] += 0.05
                rt.control_tick(wall_now=fake_clock[0])
                self.assertEqual(len(sink.history), prev_len + 1)

                # 4. Immediate estop() during RECLAIM_GUARD emits (0,0,0,estop=True) right away
                rt.stop()
                rt.update_config({"dry_run": False, "control_mode": "scan_planner"})
                rt.start(dry_run=False)
                rt.update_config({"control_mode": "reactive"})
                self.assertEqual(rt._udp_9998_owner, "RECLAIM_GUARD")
                prev_estop_len = len(sink.estop_history)
                rt.estop("guard_test_estop")
                self.assertEqual(len(sink.estop_history), prev_estop_len + 1)
                self.assertTrue(sink.estop_history[-1])
                self.assertEqual(sink.history[-1], (0.0, 0.0, 0.0))
                self.assertTrue(tx_sock.sent_packets[-1]["estop"])

                # 5. Immediate UWB buttons & 0x05 estop during RECLAIM_GUARD
                rt.clear_estop()
                rt.update_config({"control_mode": "scan_planner"})
                rt.start(dry_run=False)
                rt.update_config({"control_mode": "reactive"})
                self.assertEqual(rt._udp_9998_owner, "RECLAIM_GUARD")
                prev_estop_len = len(sink.estop_history)
                fake_clock[0] += 0.05
                st_btn = rt.process_packet(
                    _make_sensor_packet(fake_clock[0], robot, owner_xy, buttons=4),
                    wall_now=fake_clock[0],
                )
                self.assertTrue(st_btn["estopped"])
                self.assertEqual(len(sink.estop_history), prev_estop_len + 1)
                self.assertTrue(sink.estop_history[-1])
                self.assertEqual(sink.history[-1], (0.0, 0.0, 0.0))

    def test_corner_handoff_to_scan_planner_and_reclaim_via_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_clock = [2000.0]
            rt, bridge, bus, sink, tx_sock = self._build_coupled_pair(tmpdir, fake_clock)
            mod = bridge._mod

            # Solid wall at x in [2.5, 2.8], y in [-1.5, 1.5]
            wall_pts = _rect_outline_pts(2.5, -1.5, 2.8, 1.5, step=0.10)
            robot = RobotState(x=0.5, y=0.0, yaw=0.0)

            with mock.patch.object(host_runtime_mod.time, "time", side_effect=lambda: fake_clock[0]), mock.patch.object(
                mod.time, "monotonic", side_effect=lambda: fake_clock[0]
            ):
                rt.start(dry_run=False)
                # Lock owner walking toward corner (2.0 -> 2.7, -0.3) in clear view first
                for k in range(10):
                    fake_clock[0] += 0.05
                    bus.begin_step()
                    ox_k = 2.0 + 0.06 * k
                    oy_k = -0.02 * k
                    rt.process_packet(_make_sensor_packet(fake_clock[0], robot, (ox_k, oy_k), wall_pts), wall_now=fake_clock[0])
                    bus.assert_at_most_one_writer_this_step(self)
                    bus.begin_step()
                    bridge.on_tick()
                    bus.assert_at_most_one_writer_this_step(self)
                self.assertEqual(rt.status()["control_owner"], "host_reactive")

                # Owner walks behind the wall (occluded from LiDAR/camera; UWB coasting then blocked)
                entered_fallback = False
                for _ in range(85):
                    fake_clock[0] += 0.05
                    bus.begin_step()
                    pkt = _make_sensor_packet(
                        fake_clock[0], robot, None, wall_pts, uwb_valid=False
                    )
                    st = rt.process_packet(pkt, wall_now=fake_clock[0])
                    bus.assert_at_most_one_writer_this_step(self)
                    bus.begin_step()
                    twist = mod.Twist()
                    twist.linear.x = 0.20
                    bridge.on_cmd_vel(twist)
                    bridge.on_tick()
                    writers = bus.assert_at_most_one_writer_this_step(self)
                    if st["control_owner"] == "scan_planner":
                        entered_fallback = True
                        self.assertEqual(st["reactive_state"], "SCAN_FALLBACK")
                        self.assertEqual(writers, {"bridge"})
                        break

                self.assertTrue(entered_fallback)
                self.assertEqual(tx_sock.sent_packets[-1]["control_owner"], "scan_planner")
                self.assertIsNotNone(tx_sock.sent_packets[-1]["goal"])

                # Keep running in SCAN_FALLBACK for >= 0.60 s while bridge owns UDP 9998
                for _ in range(12):
                    fake_clock[0] += 0.05
                    bus.begin_step()
                    rt.process_packet(
                        _make_sensor_packet(fake_clock[0], robot, None, wall_pts, uwb_valid=False),
                        wall_now=fake_clock[0],
                    )
                    bus.assert_at_most_one_writer_this_step(self)
                    bus.begin_step()
                    twist = mod.Twist()
                    twist.linear.x = 0.20
                    bridge.on_cmd_vel(twist)
                    bridge.on_tick()
                    writers = bus.assert_at_most_one_writer_this_step(self)
                    self.assertEqual(writers, {"bridge"})

                # Robot rounds corner to (2.4, -1.8) and reacquires owner at (3.2, -1.6) in clear LOS
                robot = RobotState(x=2.4, y=-1.8, yaw=0.0)
                reclaimed_to_guard = False
                reclaimed_to_host = False
                for _ in range(25):
                    fake_clock[0] += 0.05
                    bus.begin_step()
                    st = rt.process_packet(
                        _make_sensor_packet(fake_clock[0], robot, (3.2, -1.6), wall_pts),
                        wall_now=fake_clock[0],
                    )
                    bus.assert_at_most_one_writer_this_step(self)
                    bus.begin_step()
                    bridge.on_tick()
                    writers = bus.assert_at_most_one_writer_this_step(self)
                    if st["control_owner"] == "reclaim_guard":
                        reclaimed_to_guard = True
                        self.assertEqual(writers, set())
                    elif st["control_owner"] == "host_reactive" and reclaimed_to_guard:
                        reclaimed_to_host = True
                        break

                self.assertTrue(reclaimed_to_guard)
                self.assertTrue(reclaimed_to_host)


# ---------------------------------------------------------------------------
# §8.2 Safety, Limits, Interlocks & Performance
# ---------------------------------------------------------------------------


class TestSafetyLimitsAndPerformance(unittest.TestCase):
    def _world(
        self,
        owner_xy: Tuple[float, float],
        ovx: float = 0.0,
        ovy: float = 0.0,
        heading: float = 0.0,
        crowd: Sequence[TrackedPerson] = (),
    ) -> TrackedWorld:
        owner = TrackedPerson(
            track_id=1,
            x=owner_xy[0],
            y=owner_xy[1],
            vx=ovx,
            vy=ovy,
            heading=heading,
            omega=0.0,
            in_lidar=True,
            in_camera=True,
            age_since_seen=0.0,
            visual_conf=0.95,
        )
        return TrackedWorld(
            t=0.0,
            robot=RobotState(0.0, 0.0, 0.0),
            owner=owner,
            owner_locked=True,
            owner_in_lidar=True,
            owner_in_camera=True,
            time_since_owner_seen=0.0,
            time_since_visual_refresh=0.0,
            uwb_residual_m=0.0,
            uwb_watchdog_alert=False,
            uwb_coarse_bearing_rad=0.0,
            uwb_coarse_range_m=math.hypot(owner_xy[0], owner_xy[1]),
            crowd=list(crowd),
            uwb_bearing_reliable=True,
        )

    def test_zero_blind_reverse_when_owner_directly_behind(self) -> None:
        cfg = ReactiveConfig.from_mv_and_dict(MVConfig())
        ctrl = ReactiveController(cfg)
        robot = RobotState(x=0.0, y=0.0, yaw=0.0)
        world = self._world(owner_xy=(-2.2, 0.05), ovx=-0.35, ovy=0.0, heading=math.pi)
        grid = HostObstacleGrid(-6.0, -6.0, 0.10, np.zeros((120, 120), dtype=bool))

        turned = False
        for k in range(30):
            t = 0.05 * (k + 1)
            res = ctrl.step(t, robot, world, grid)
            self.assertGreaterEqual(res.vx, 0.0)
            self.assertLessEqual(res.vx, cfg.max_vx + 1e-9)
            self.assertLessEqual(abs(res.vy), cfg.max_vy + 1e-9)
            self.assertLessEqual(abs(res.wz), cfg.max_vyaw + 1e-9)
            if abs(res.wz) > 0.25:
                turned = True
            robot = _advance_robot(robot, res.vx, res.vy, res.wz, 0.05)

        self.assertTrue(turned)
        # Robot yaw moved toward pi (facing rear owner/anchor)
        self.assertGreater(abs(robot.yaw), math.radians(40.0))

    def test_velocity_and_slew_limits_including_back_to_back_and_braking(self) -> None:
        cfg = ReactiveConfig.from_mv_and_dict(MVConfig())
        ctrl = ReactiveController(cfg)
        robot = RobotState(x=0.0, y=0.0, yaw=0.0)
        grid_clear = HostObstacleGrid(-6.0, -6.0, 0.10, np.zeros((120, 120), dtype=bool))

        # 1. Ramp up during open walk + <25ms back-to-back steps (0.015s)
        dt_seq = [0.05] * 25 + [0.015, 0.035, 0.012, 0.038, 0.05, 0.05]
        t = 0.0
        pvx, pvy, pwz = 0.0, 0.0, 0.0
        for idx, dt in enumerate(dt_seq):
            t += dt
            world = self._world((2.5 + 0.4 * t, 0.3), ovx=0.4, ovy=0.0, heading=0.0)
            res = ctrl.step(t, robot, world, grid_clear)
            dt_slew = cfg.dt_ctrl if idx == 0 else max(0.005, min(0.15, dt))
            self.assertGreaterEqual(res.vx, 0.0)
            self.assertLessEqual(res.vx, cfg.max_vx + 1e-9)
            self.assertLessEqual(abs(res.vy), cfg.max_vy + 1e-9)
            self.assertLessEqual(abs(res.wz), cfg.max_vyaw + 1e-9)
            self.assertLessEqual(res.vx - pvx, cfg.max_ax_mps2 * dt_slew + 1e-9)
            self.assertLessEqual(pvx - res.vx, cfg.max_ax_decel_mps2 * dt_slew + 1e-9)
            self.assertLessEqual(abs(res.vy - pvy), cfg.max_ay_mps2 * dt_slew + 1e-9)
            self.assertLessEqual(abs(res.wz - pwz), cfg.max_awz_radps2 * dt_slew + 1e-9)
            pvx, pvy, pwz = res.vx, res.vy, res.wz
            robot = _advance_robot(robot, res.vx, res.vy, res.wz, dt)

        # 2. Sudden wall pop-in right ahead -> emergency braking still respects slew-rate limits
        occ = np.zeros((120, 120), dtype=bool)
        for dy_c in range(-20, 21):
            ix = int(math.floor((robot.x + 0.50 - (-6.0)) / 0.10))
            iy = int(math.floor((robot.y + dy_c * 0.05 - (-6.0)) / 0.10))
            if 0 <= ix < 120 and 0 <= iy < 120:
                occ[iy, ix] = True
        grid_wall = HostObstacleGrid(-6.0, -6.0, 0.10, occ)
        for _ in range(10):
            t += 0.05
            world = self._world((robot.x + 2.0, robot.y), ovx=0.0, ovy=0.0, heading=0.0)
            res = ctrl.step(t, robot, world, grid_wall)
            self.assertGreaterEqual(res.vx, 0.0)
            self.assertLessEqual(pvx - res.vx, cfg.max_ax_decel_mps2 * 0.05 + 1e-9)
            self.assertLessEqual(abs(res.vy - pvy), cfg.max_ay_mps2 * 0.05 + 1e-9)
            self.assertLessEqual(abs(res.wz - pwz), cfg.max_awz_radps2 * 0.05 + 1e-9)
            pvx, pvy, pwz = res.vx, res.vy, res.wz

    def test_runtime_interlocks_and_http_400_on_invalid_control_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            lease_path = str(pathlib.Path(tmpdir) / "lease.json")
            arbiter = MotionLeaseArbiter(lease_path, default_ttl_s=10.0)
            rt_cfg = HostRuntimeConfig(
                lease_file=lease_path,
                dry_run=False,
                use_scan_planner=False,
                control_mode="reactive",
                require_stand_mode=True,
                sensor_timeout_s=0.30,
            )
            sink = NullVelocitySink()
            rt = FollowHostRuntime(rt_cfg, MVConfig(), sink=sink, lease_arbiter=arbiter)
            rt.start(dry_run=False)
            robot = RobotState(x=0.0, y=0.0, yaw=0.0)

            # Warmup 3 packets at mode=3 to lock owner in AsymmetricPerception
            for k in range(3):
                rt.process_packet(
                    _make_sensor_packet(10.0 + 0.05 * k, robot, (2.4, 0.0), mode=3),
                    wall_now=10.0 + 0.05 * k,
                )

            # 1. robot_mode != 3 blocks motion
            st_mode = rt.process_packet(_make_sensor_packet(10.2, robot, (2.4, 0.0), mode=1), wall_now=10.2)
            self.assertEqual(st_mode["sent_vel"], [0.0, 0.0, 0.0])
            self.assertEqual(st_mode["blocked_reason"], "robot_mode_1_not_stand")

            # 2. mode == 3 sends non-zero reactive velocity
            st_ok = rt.process_packet(_make_sensor_packet(10.3, robot, (2.4, 0.0), mode=3), wall_now=10.3)
            self.assertEqual(st_ok["blocked_reason"], "")
            self.assertGreater(st_ok["sent_vel"][0], 0.0)

            # 3. Watchdog timeout zeros velocity
            st_wd = rt.control_tick(wall_now=10.8)
            assert st_wd is not None
            self.assertEqual(st_wd["blocked_reason"], "sensor_timeout")
            self.assertEqual(st_wd["sent_vel"], [0.0, 0.0, 0.0])

            # 4. Lease preemption deactivates runtime
            rt.process_packet(_make_sensor_packet(10.9, robot, (2.4, 0.0), mode=3), wall_now=10.9)
            arbiter.acquire("NAV", now=10.95, force=True)
            st_lease = rt.control_tick(wall_now=11.0)
            assert st_lease is not None
            self.assertFalse(st_lease["active"])
            self.assertTrue(st_lease["blocked_reason"].startswith("lease_preempted:"))

            # 5. UWB button estop (bit 0 = 1)
            arbiter.release("NAV")
            rt.start(dry_run=False)
            st_estop = rt.process_packet(_make_sensor_packet(11.1, robot, (2.4, 0.0), buttons=1), wall_now=11.1)
            self.assertTrue(st_estop["estopped"])
            self.assertEqual(st_estop["blocked_reason"], "uwb_button_estop")
            self.assertTrue(sink.estop_history[-1])

            # 6. HTTP POST /follow/config returns 400 on invalid control_mode
            server = create_http_server(rt, host="127.0.0.1", port=0)
            port = server.server_address[1]
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()
            try:
                code, body = _http_req(
                    f"http://127.0.0.1:{port}/follow/config",
                    "POST",
                    {"control_mode": "invalid_xyz"},
                )
                self.assertEqual(code, 400)
                self.assertIn("error", body)
            finally:
                server.shutdown()
                server.server_close()
                th.join(timeout=1.0)

    def test_zero_velocity_jump_on_interlock_recovery(self) -> None:
        """Interlock recoveries (dry_run->live, watchdog->ok, mode!=3->3) must ramp smoothly from 0.0."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lease_path = str(pathlib.Path(tmpdir) / "lease.json")
            rt_cfg = HostRuntimeConfig(
                lease_file=lease_path,
                dry_run=True,
                use_scan_planner=False,
                control_mode="reactive",
                require_stand_mode=True,
                sensor_timeout_s=0.30,
            )
            sink = NullVelocitySink()
            rt = FollowHostRuntime(rt_cfg, MVConfig(), sink=sink)
            rt.start(dry_run=True)

            robot = RobotState(x=0.0, y=0.0, yaw=0.0)
            # Ramp intended_vel up to cruise speed (~0.50 m/s) while dry_run=True
            for k in range(15):
                t = 10.0 + 0.05 * k
                st_dry = rt.process_packet(_make_sensor_packet(t, robot, (2.6, 0.0), mode=3), wall_now=t)
            self.assertGreater(st_dry["intended_vel"][0], 0.35)
            self.assertEqual(st_dry["sent_vel"], [0.0, 0.0, 0.0])

            # 1. dry_run=True -> False with sudden obstacle 0.40 m ahead:
            #    first live tick must start smoothly from 0.0 (<= max_ax * dt), NEVER jump to ~0.34 m/s!
            rt.update_config({"dry_run": False})
            obs_wall = _rect_outline_pts(0.40, -1.0, 0.50, 1.0, step=0.08)
            st_live = rt.process_packet(
                _make_sensor_packet(10.80, robot, (2.6, 0.0), obs_wall, mode=3),
                wall_now=10.80,
            )
            max_dvx = rt._reactive_cfg.max_ax_mps2 * rt._reactive_cfg.dt_ctrl + 1e-6
            max_dvy = rt._reactive_cfg.max_ay_mps2 * rt._reactive_cfg.dt_ctrl + 1e-6
            max_dwz = rt._reactive_cfg.max_awz_radps2 * rt._reactive_cfg.dt_ctrl + 1e-6
            self.assertLessEqual(st_live["sent_vel"][0], max_dvx)
            self.assertLessEqual(abs(st_live["sent_vel"][1]), max_dvy)
            self.assertLessEqual(abs(st_live["sent_vel"][2]), max_dwz)

            # 2. Ramp up in clear space, trigger sensor_timeout watchdog -> recovery starts smoothly from 0.0
            for k in range(15):
                t = 10.85 + 0.05 * k
                st_run = rt.process_packet(_make_sensor_packet(t, robot, (2.6, 0.0), mode=3), wall_now=t)
            self.assertGreater(st_run["sent_vel"][0], 0.35)

            st_wd = rt.control_tick(wall_now=12.10)
            assert st_wd is not None
            self.assertEqual(st_wd["blocked_reason"], "sensor_timeout")
            self.assertEqual(st_wd["sent_vel"], [0.0, 0.0, 0.0])

            st_rec_wd = rt.process_packet(_make_sensor_packet(12.15, robot, (2.6, 0.0), mode=3), wall_now=12.15)
            self.assertEqual(st_rec_wd["blocked_reason"], "")
            self.assertLessEqual(st_rec_wd["sent_vel"][0], max_dvx)
            self.assertLessEqual(abs(st_rec_wd["sent_vel"][1]), max_dvy)
            self.assertLessEqual(abs(st_rec_wd["sent_vel"][2]), max_dwz)

            # 3. Ramp up again, block with robot_mode != 3 -> recovery to mode == 3 starts smoothly from 0.0
            for k in range(15):
                t = 12.20 + 0.05 * k
                st_run2 = rt.process_packet(_make_sensor_packet(t, robot, (2.6, 0.0), mode=3), wall_now=t)
            self.assertGreater(st_run2["sent_vel"][0], 0.35)

            st_blk = rt.process_packet(_make_sensor_packet(13.00, robot, (2.6, 0.0), mode=1), wall_now=13.00)
            self.assertEqual(st_blk["blocked_reason"], "robot_mode_1_not_stand")
            self.assertEqual(st_blk["sent_vel"], [0.0, 0.0, 0.0])

            st_rec_mode = rt.process_packet(_make_sensor_packet(13.05, robot, (2.6, 0.0), mode=3), wall_now=13.05)
            self.assertEqual(st_rec_mode["blocked_reason"], "")
            self.assertLessEqual(st_rec_mode["sent_vel"][0], max_dvx)
            self.assertLessEqual(abs(st_rec_mode["sent_vel"][1]), max_dvy)
            self.assertLessEqual(abs(st_rec_mode["sent_vel"][2]), max_dwz)

    def test_reactive_tick_performance_under_5ms(self) -> None:
        cfg = ReactiveConfig.from_mv_and_dict(MVConfig())
        ctrl = ReactiveController(cfg)
        occ = np.zeros((120, 120), dtype=bool)
        occ[20, :] = True
        occ[100, :] = True
        occ[55:65, 75:80] = True
        grid = HostObstacleGrid(-6.0, -6.0, 0.10, occ)
        robot = RobotState(x=0.0, y=0.0, yaw=0.0)
        crowd = [
            TrackedPerson(2, 2.5, 1.2, -0.2, 0.0, math.pi, 0.0, True, False, 0.0),
            TrackedPerson(3, 3.2, -1.3, 0.1, 0.1, 0.78, 0.0, True, False, 0.0),
            TrackedPerson(4, 4.0, 0.6, 0.0, -0.2, -1.57, 0.0, True, False, 0.0),
        ]
        world = self._world((2.2, 0.1), ovx=0.45, ovy=0.0, heading=0.0, crowd=crowd)

        # Warmup
        ctrl.step(0.05, robot, world, grid)
        tick_ms_list: List[float] = []
        for k in range(1, 201):
            res = ctrl.step(0.05 * (k + 1), robot, world, grid)
            tick_ms_list.append(res.tick_ms)
        mean_ms = sum(tick_ms_list) / len(tick_ms_list)
        self.assertLess(mean_ms, 5.0, f"Reactive tick mean {mean_ms:.3f} ms exceeded 5.0 ms")


# ---------------------------------------------------------------------------
# §8.2 Heading, Space-Adaptive Anchor & Extrinsic Calibration
# ---------------------------------------------------------------------------


class TestHeadingAnchorAndExtrinsic(unittest.TestCase):
    def test_net_displacement_heading_estimator_contract(self) -> None:
        est = NetDisplacementHeadingEstimator(chord_min_m=0.45)
        robot = RobotState(x=0.0, y=0.0, yaw=0.42)

        # First lock uses finite owner.heading; fallback to robot.yaw if NaN
        p_nan = TrackedPerson(1, 2.0, 0.0, 0.0, 0.0, float("nan"), 0.0, True, True, 0.0)
        h0, _, _ = est.update(0.0, p_nan, robot, trusted=True)
        self.assertAlmostEqual(h0, 0.42, places=6)

        est.reset(robot)
        p0 = TrackedPerson(1, 2.0, 0.0, 0.4, 0.0, 0.15, 0.0, True, True, 0.0)
        h_init, _, _ = est.update(0.0, p0, robot, trusted=True)
        self.assertAlmostEqual(h_init, 0.15, places=6)

        # Jitter < 0.45 m holds heading unchanged
        for k, (jx, jy) in enumerate([(2.15, 0.25), (1.85, -0.22), (2.20, 0.10)], start=1):
            pj = TrackedPerson(1, jx, jy, 0.3, 0.0, 1.2, 0.0, True, True, 0.0)
            hk, _, _ = est.update(0.1 * k, pj, robot, trusted=True)
            self.assertAlmostEqual(hk, 0.15, places=6)

        # Net travel >= 0.45 m (northward +y) updates heading toward pi/2
        p_north = TrackedPerson(1, 2.0, 0.60, 0.0, 0.5, 0.5 * math.pi, 0.0, True, True, 0.0)
        h_upd, _, _ = est.update(0.5, p_north, robot, trusted=True)
        self.assertGreater(h_upd, 0.90)

        # Jump >= 1.2 m does NOT flip heading and re-anchors
        p_jump = TrackedPerson(1, 2.0, -1.50, 0.0, 0.0, 0.0, 0.0, True, True, 0.0)
        h_after_jump, _, _ = est.update(0.6, p_jump, robot, trusted=True)
        self.assertAlmostEqual(h_after_jump, h_upd, places=6)
        self.assertEqual(est.anchor_xy, (2.0, -1.50))

        # Speed-scaled lead in [0.60, 1.00] m
        cfg = ReactiveConfig.from_mv_and_dict(MVConfig())
        ctrl = ReactiveController(cfg)
        grid = HostObstacleGrid(-6.0, -6.0, 0.10, np.zeros((120, 120), dtype=bool))
        lead_slow = ctrl._compute_p_lead(grid, 0.0, 0.0, 0.0, speed_ema=0.20, is_stationary=False)
        lead_fast = ctrl._compute_p_lead(grid, 0.0, 0.0, 0.0, speed_ema=0.95, is_stationary=False)
        lead_stat = ctrl._compute_p_lead(grid, 0.0, 0.0, 0.0, speed_ema=0.10, is_stationary=True)
        self.assertAlmostEqual(lead_slow[0], 0.60, places=4)
        self.assertAlmostEqual(lead_fast[0], 1.00, places=4)
        self.assertEqual(lead_stat, (0.0, 0.0))

    def test_space_adaptive_anchor_continuous_transition_and_doorway_rescue(self) -> None:
        cfg = ReactiveConfig.from_mv_and_dict(MVConfig())
        anchor = SpaceAdaptiveAnchor(cfg)

        widths = [3.5 - 0.1 * i for i in range(26)]  # 3.5 -> 1.0 m
        pairs = [anchor.map_r_theta(w, is_stationary=False) for w in widths]
        r0, th0 = pairs[0]
        self.assertAlmostEqual(r0, 1.58, places=4)
        self.assertAlmostEqual(th0, 55.0, places=4)
        r_mid, th_mid = anchor.map_r_theta(1.85, is_stationary=False)
        self.assertAlmostEqual(th_mid, 85.0, places=4)
        r_last, th_last = pairs[-1]
        self.assertAlmostEqual(r_last, 1.05, places=4)
        self.assertAlmostEqual(th_last, 135.0, places=4)

        # Monotonic & smooth without discrete jumps
        for i in range(1, len(pairs)):
            self.assertLessEqual(pairs[i][0], pairs[i - 1][0] + 1e-9)
            self.assertGreaterEqual(pairs[i][1], pairs[i - 1][1] - 1e-9)
            self.assertLess(abs(pairs[i][1] - pairs[i - 1][1]), 12.0)

        # 1.0 m narrow doorway (walls at y = +0.50 and y = -0.50) -> 180-deg rescue, zero deadlock
        occ = np.zeros((120, 120), dtype=bool)
        for xw in np.arange(-4.0, 5.0, 0.10):
            for yw in (-0.50, 0.50):
                ix = int(math.floor((xw - (-6.0)) / 0.10))
                iy = int(math.floor((yw - (-6.0)) / 0.10))
                if 0 <= ix < 120 and 0 <= iy < 120:
                    occ[iy, ix] = True
        door_grid = HostObstacleGrid(-6.0, -6.0, 0.10, occ)
        robot = RobotState(x=-0.5, y=0.0, yaw=0.0)
        a_xy, cw, r_des, th_des = anchor.compute_anchor(
            door_grid, robot, ox=1.5, oy=0.0, heading_rad=0.0, lead_xy=(2.1, 0.0), is_stationary=False
        )
        self.assertLess(cw, 1.30)
        self.assertGreaterEqual(query_clearance(door_grid, a_xy[0], a_xy[1]), cfg.hard_obs_clearance_m)
        self.assertTrue(door_grid.line_of_sight(a_xy[0], a_xy[1], 1.5, 0.0, pad_m=0.02))
        # Trailing centerline rescue places anchor behind owner inside corridor
        self.assertLess(a_xy[0], 1.5)
        self.assertLess(abs(a_xy[1]), 0.30)

    def test_stationary_settle_facing_deadband_hysteresis(self) -> None:
        cfg = ReactiveConfig.from_mv_and_dict(MVConfig())
        ctrl = ReactiveController(cfg)
        grid = HostObstacleGrid(-6.0, -6.0, 0.10, np.zeros((120, 120), dtype=bool))
        owner = TrackedPerson(1, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, True, 0.0, visual_conf=0.95)
        world = TrackedWorld(
            t=0.0,
            robot=RobotState(2.0, 1.5, -math.pi / 2),
            owner=owner,
            owner_locked=True,
            owner_in_lidar=True,
            owner_in_camera=True,
            time_since_owner_seen=0.0,
            time_since_visual_refresh=0.0,
            uwb_residual_m=0.0,
            uwb_watchdog_alert=False,
            uwb_coarse_bearing_rad=0.0,
            uwb_coarse_range_m=1.5,
        )

        # First determine exact stationary anchor & put robot right on it facing within 5 deg
        r_probe = RobotState(x=2.0, y=1.5, yaw=-math.pi / 2)
        res0 = ctrl.step(0.05, r_probe, world, grid)
        ax, ay = res0.anchor_xy
        yaw_to_own = math.atan2(0.0 - ay, 2.0 - ax)

        # Inside 7 deg deadband -> locks facing, wz == 0
        r_in = RobotState(x=ax, y=ay, yaw=wrap_angle(yaw_to_own - math.radians(4.0)))
        res_in = ctrl.step(0.10, r_in, world, grid)
        self.assertEqual(res_in.reactive_state, "STATIONARY_SETTLE")
        self.assertAlmostEqual(res_in.vx, 0.0, places=6)
        self.assertAlmostEqual(res_in.vy, 0.0, places=6)
        self.assertAlmostEqual(res_in.wz, 0.0, places=6)

        # Drift to 10 deg (< 12 deg exit hysteresis) -> still locked, wz == 0
        r_mid = RobotState(x=ax, y=ay, yaw=wrap_angle(yaw_to_own - math.radians(10.0)))
        res_mid = ctrl.step(0.15, r_mid, world, grid)
        self.assertAlmostEqual(res_mid.wz, 0.0, places=6)

        # Exceed 12 deg -> unlocks facing, wz != 0
        r_out = RobotState(x=ax, y=ay, yaw=wrap_angle(yaw_to_own - math.radians(14.0)))
        res_out = ctrl.step(0.20, r_out, world, grid)
        self.assertGreater(abs(res_out.wz), 0.05)

    def test_camera_extrinsic_projection_alignment_and_calibration(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            lease_path = str(pathlib.Path(tmpdir) / "lease.json")
            rt_cfg = HostRuntimeConfig(
                lease_file=lease_path,
                dry_run=True,
                camera_enabled=True,
                camera_extrinsic_tx=0.20,
                camera_extrinsic_ty=-0.10,
                camera_extrinsic_yaw_deg=10.0,
            )
            rt = FollowHostRuntime(rt_cfg, MVConfig(), sink=NullVelocitySink())
            rt.start(dry_run=True)

            raw_det = {"x": 2.0, "y": 0.1, "app": 0.90}
            rt.ingest_camera_packet({"dets": [raw_det]}, wall_now=50.0)
            # Expected transformed coordinates
            yaw_r = math.radians(10.0)
            exp_x = 0.20 + math.cos(yaw_r) * 2.0 - math.sin(yaw_r) * 0.1
            exp_y = -0.10 + math.sin(yaw_r) * 2.0 + math.cos(yaw_r) * 0.1

            # Matched LiDAR cluster within 1.5 m
            robot = RobotState(x=0.0, y=0.0, yaw=0.0)
            st_match = rt.process_packet(
                {
                    "t_lidar": 50.0,
                    "robot": {"mode": 3, "x": 0.0, "y": 0.0, "yaw": 0.0},
                    "uwb": {"valid": False, "joy_mode": 0, "dist": 0.0, "raw_yaw": 0.0, "buttons": 0},
                    "clusters": [{"x": exp_x + 0.05, "y": exp_y - 0.03}],
                    "grid": {"min": -6.0, "res": 0.10, "n": 120, "occ_idx": []},
                },
                wall_now=50.05,
            )
            # Verify raw _last_cam_dets was NOT mutated
            self.assertEqual(rt._last_cam_dets[0]["x"], 2.0)
            self.assertEqual(rt._last_cam_dets[0]["y"], 0.1)

            align = st_match["camera_lidar_alignment"]
            self.assertIsNotNone(align)
            self.assertTrue(align["matched"])
            self.assertAlmostEqual(align["cam_xy"][0], exp_x, places=3)
            self.assertAlmostEqual(align["cam_xy"][1], exp_y, places=3)
            self.assertAlmostEqual(align["dx_m"], 0.05, places=3)
            self.assertAlmostEqual(align["dy_m"], -0.03, places=3)
            self.assertIn("bearing_diff_deg", align)

            # Live update_config changes projection without double-transforming
            rt.update_config({"camera_extrinsic": {"tx": 0.0, "ty": 0.0, "yaw_deg": 0.0}})
            st_unmatch = rt.process_packet(
                {
                    "t_lidar": 50.1,
                    "robot": {"mode": 3, "x": 0.0, "y": 0.0, "yaw": 0.0},
                    "uwb": {"valid": False, "joy_mode": 0, "dist": 0.0, "raw_yaw": 0.0, "buttons": 0},
                    "clusters": [{"x": 4.5, "y": 2.0}],  # > 1.5 m away
                    "grid": {"min": -6.0, "res": 0.10, "n": 120, "occ_idx": []},
                },
                wall_now=50.1,
            )
            align_u = st_unmatch["camera_lidar_alignment"]
            self.assertIsNotNone(align_u)
            self.assertFalse(align_u["matched"])
            self.assertAlmostEqual(align_u["cam_xy"][0], 2.0, places=3)
            self.assertAlmostEqual(align_u["cam_xy"][1], 0.1, places=3)
            self.assertIsNone(align_u["lidar_xy"])
            self.assertIsNone(align_u["dx_m"])

            # Stale camera -> camera_lidar_alignment is None
            st_stale = rt.process_packet(
                _make_sensor_packet(51.0, robot, (2.0, 0.0)),
                wall_now=51.0,
            )
            self.assertIsNone(st_stale["camera_lidar_alignment"])

        # Calibration helper: rigid 2D fit + proper rotation det==+1 + composition
        true_tx, true_ty, true_yaw_deg = 0.18, -0.12, 14.5
        rad = math.radians(true_yaw_deg)
        rot_true = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
        cam_pts = np.array([[1.2, -0.5], [1.8, 0.4], [2.4, -0.3], [3.0, 0.7], [2.1, 0.9]])
        lidar_pts = (cam_pts @ rot_true.T) + np.array([true_tx, true_ty])
        fit = estimate_extrinsic_offsets(cam_pts, lidar_pts)
        self.assertEqual(fit["mode"], "rigid_2d")
        self.assertAlmostEqual(fit["tx"], true_tx, places=5)
        self.assertAlmostEqual(fit["ty"], true_ty, places=5)
        self.assertAlmostEqual(fit["yaw_deg"], true_yaw_deg, places=4)
        self.assertLess(fit["residual_rms_m"], 1e-6)

        # Reflection-prone collinear/mirrored input must still yield proper rotation (det == +1)
        mirrored_lidar = np.column_stack([cam_pts[:, 0] + 0.1, -cam_pts[:, 1] + 0.05])
        fit_refl = estimate_extrinsic_offsets(cam_pts, mirrored_lidar)
        r_fit = math.radians(fit_refl["yaw_deg"])
        rot_mat = np.array([[math.cos(r_fit), -math.sin(r_fit)], [math.sin(r_fit), math.cos(r_fit)]])
        self.assertAlmostEqual(float(np.linalg.det(rot_mat)), 1.0, places=6)

        # Stationary spread < 0.40 m -> median translation, yaw_deg == 0.0
        stat_cam = np.array([[2.0, 0.0], [2.01, 0.01], [1.99, -0.01], [2.0, 0.02], [2.02, -0.01]])
        stat_lid = stat_cam + np.array([0.15, -0.08])
        stat_lid[0] += np.array([0.20, 0.15])  # 1 outlier, spread still < 0.40 m
        fit_stat = estimate_extrinsic_offsets(stat_cam, stat_lid)
        self.assertEqual(fit_stat["mode"], "median_translation")
        self.assertEqual(fit_stat["yaw_deg"], 0.0)
        self.assertAlmostEqual(fit_stat["tx"], 0.15, places=2)
        self.assertAlmostEqual(fit_stat["ty"], -0.08, places=2)

        # Composition of incremental delta on top of existing T_cur
        t_cur = {"tx": 0.10, "ty": -0.05, "yaw_deg": 6.0}
        c_r = math.radians(t_cur["yaw_deg"])
        r_cur = np.array([[math.cos(c_r), -math.sin(c_r)], [math.sin(c_r), math.cos(c_r)]])
        cam_cur = (cam_pts @ r_cur.T) + np.array([t_cur["tx"], t_cur["ty"]])
        delta_fit = estimate_extrinsic_offsets(cam_cur, lidar_pts)
        composed = compose_extrinsic_transforms(t_cur, delta_fit)
        self.assertAlmostEqual(composed["tx"], true_tx, places=4)
        self.assertAlmostEqual(composed["ty"], true_ty, places=4)
        self.assertAlmostEqual(composed["yaw_deg"], true_yaw_deg, places=3)


# ---------------------------------------------------------------------------
# §8.3 Closed-Loop Simulated Acceptance Scenarios
# ---------------------------------------------------------------------------


class TestClosedLoopAcceptance(unittest.TestCase):
    def _run_episode(
        self,
        *,
        robot_init: RobotState,
        owner_traj_fn: Any,
        duration_s: float,
        world_obs_pts: Sequence[Tuple[float, float]] = (),
        wall_rects: Sequence[Tuple[float, float, float, float]] = (),
        uwb_flip_steps: Sequence[int] = (),
        mv_cfg: Optional[MVConfig] = None,
        use_scan_planner: bool = True,
    ) -> Dict[str, Any]:
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_clock = [100.0]
            cfg = mv_cfg if mv_cfg is not None else MVConfig(max_vx=0.50, max_vy=0.25, max_vyaw=0.80)
            rt_cfg = HostRuntimeConfig(
                lease_file=str(pathlib.Path(tmpdir) / "lease.json"),
                dry_run=False,
                use_scan_planner=use_scan_planner,
                control_mode="reactive",
                camera_enabled=False,
            )
            sink = NullVelocitySink()
            goal_sock = _FakeGoalSocket()
            tx_sock = _CoupledGoalSenderSocket(goal_sock)

            with mock.patch.object(host_runtime_mod.time, "time", side_effect=lambda: fake_clock[0]):
                rt = FollowHostRuntime(rt_cfg, cfg, sink=sink)
                if rt._scan_goal_sock is not None:
                    rt._scan_goal_sock.close()
                rt._scan_goal_sock = tx_sock  # type: ignore[assignment]
                rt.start(dry_run=False)

                robot = robot_init
                # Advance past initial 0.15 s RECLAIM_GUARD while robot & owner stand at start
                ox0, oy0, _ = owner_traj_fn(0.0)
                for _ in range(4):
                    fake_clock[0] += 0.05
                    pkt0 = _make_sensor_packet(fake_clock[0], robot, (ox0, oy0), world_obs_pts, mv_cfg=cfg)
                    rt.process_packet(pkt0, wall_now=fake_clock[0])

                dt = 0.05
                n_steps = int(round(duration_s / dt))
                logs: List[Dict[str, Any]] = []
                min_obs_clr = float("inf")
                min_owner_dist = float("inf")
                flip_set = set(uwb_flip_steps)

                for step in range(n_steps):
                    t_rel = step * dt
                    fake_clock[0] += dt
                    ox, oy, oh = owner_traj_fn(t_rel)
                    los_ok = _segment_los_clear(robot.x, robot.y, ox, oy, wall_rects) if wall_rects else True
                    seen_xy = (ox, oy) if los_ok else None
                    if step % 2 == 0:
                        pkt = _make_sensor_packet(
                            fake_clock[0],
                            robot,
                            seen_xy,
                            world_obs_pts,
                            uwb_valid=True,
                            uwb_flip_180=(step in flip_set),
                            mv_cfg=cfg,
                        )
                        st = rt.process_packet(pkt, wall_now=fake_clock[0])
                    else:
                        st = rt.control_tick(wall_now=fake_clock[0]) or rt.status()

                    vx, vy, wz = st["sent_vel"]
                    self.assertGreaterEqual(vx, 0.0, f"Blind reverse detected at step {step}: vx={vx}")
                    robot = _advance_robot(robot, vx, vy, wz, dt)

                    if rt._latest_local_map is not None:
                        off = 0.18
                        c_y, s_y = math.cos(robot.yaw), math.sin(robot.yaw)
                        d_obs = min(
                            query_clearance(rt._latest_local_map, robot.x + off * c_y, robot.y + off * s_y),
                            query_clearance(rt._latest_local_map, robot.x - off * c_y, robot.y - off * s_y),
                        )
                        min_obs_clr = min(min_obs_clr, d_obs)
                    d_own = math.hypot(robot.x - ox, robot.y - oy)
                    min_owner_dist = min(min_owner_dist, d_own)
                    logs.append(
                        {
                            "t": t_rel,
                            "robot": robot,
                            "owner": (ox, oy, oh),
                            "status": dict(st),
                            "d_own": d_own,
                        }
                    )
                return {
                    "logs": logs,
                    "min_obs_clr": min_obs_clr,
                    "min_owner_dist": min_owner_dist,
                }

    def test_wide_outdoor_straight_walk_front_side_accompaniment(self) -> None:
        def _owner(t: float) -> Tuple[float, float, float]:
            return (1.6 + 0.28 * t, 0.0, 0.0)

        ep = self._run_episode(
            robot_init=RobotState(x=0.5, y=0.6, yaw=0.0),
            owner_traj_fn=_owner,
            duration_s=14.0,
        )
        tail = ep["logs"][-40:]
        mean_r = sum(entry["d_own"] for entry in tail) / len(tail)
        thetas = [
            abs(math.degrees(wrap_angle(math.atan2(e["robot"].y - e["owner"][1], e["robot"].x - e["owner"][0]) - e["owner"][2])))
            for e in tail
        ]
        mean_theta = sum(thetas) / len(thetas)
        self.assertGreaterEqual(mean_r, 1.25)
        self.assertLessEqual(mean_r, 1.85)
        self.assertGreaterEqual(mean_theta, 35.0)
        self.assertLessEqual(mean_theta, 78.0)
        self.assertGreaterEqual(ep["min_owner_dist"], 0.60)

    def test_outdoor_to_indoor_narrow_doorway_transition(self) -> None:
        # Funnel + 1.15 m doorway (x in [4.5, 6.8], y = +/- 0.575 m) + indoor corridor
        obs_pts: List[Tuple[float, float]] = []
        obs_pts.extend(_rect_outline_pts(4.5, 0.58, 8.5, 0.78, step=0.10))
        obs_pts.extend(_rect_outline_pts(4.5, -0.78, 8.5, -0.58, step=0.10))
        # Wide-to-narrow funnel walls
        for k in range(16):
            frac = k / 15.0
            wx = 3.0 + 1.5 * frac
            wy = 1.7 - (1.7 - 0.58) * frac
            obs_pts.append((wx, wy))
            obs_pts.append((wx, -wy))

        def _owner(t: float) -> Tuple[float, float, float]:
            return (1.6 + 0.40 * t, 0.0, 0.0)

        ep = self._run_episode(
            robot_init=RobotState(x=0.3, y=0.8, yaw=0.0),
            owner_traj_fn=_owner,
            duration_s=16.0,
            world_obs_pts=obs_pts,
        )
        logs = ep["logs"]
        early_theta = logs[20]["status"]["theta_des_deg"]
        door_thetas = [e["status"]["theta_des_deg"] for e in logs if 4.5 <= e["owner"][0] <= 7.0]
        door_r_des = [e["status"]["r_des_m"] for e in logs if 4.5 <= e["owner"][0] <= 7.0]
        self.assertLess(early_theta, 65.0)
        self.assertTrue(door_thetas)
        self.assertGreater(max(door_thetas), 110.0)
        self.assertLess(min(door_r_des), 1.20)
        self.assertGreater(logs[-1]["robot"].x, 6.2)
        self.assertGreaterEqual(ep["min_obs_clr"], 0.25)

    def test_wall_and_pillar_obstacle_avoidance_zero_collisions(self) -> None:
        obs_pts: List[Tuple[float, float]] = []
        obs_pts.extend(_circle_pts(3.0, 1.15, 0.30, step=0.08))
        obs_pts.extend(_circle_pts(5.0, 1.00, 0.30, step=0.08))
        obs_pts.extend(_rect_outline_pts(1.5, -1.8, 7.5, -1.6, step=0.10))

        def _owner(t: float) -> Tuple[float, float, float]:
            return (1.6 + 0.38 * t, 0.0, 0.0)

        ep = self._run_episode(
            robot_init=RobotState(x=0.2, y=0.9, yaw=0.0),
            owner_traj_fn=_owner,
            duration_s=14.0,
            world_obs_pts=obs_pts,
        )
        self.assertGreaterEqual(ep["min_obs_clr"], 0.25)
        self.assertGreater(ep["logs"][-1]["robot"].x, 4.8)
        self.assertLess(ep["logs"][-1]["d_own"], 2.8)

    def test_stationary_settle_without_jitter(self) -> None:
        def _owner(t: float) -> Tuple[float, float, float]:
            if t < 4.0:
                return (1.6 + 0.40 * t, 0.0, 0.0)
            return (3.2, 0.0, 0.0)

        ep = self._run_episode(
            robot_init=RobotState(x=0.2, y=0.8, yaw=0.0),
            owner_traj_fn=_owner,
            duration_s=11.0,
        )
        tail = ep["logs"][-30:]
        self.assertEqual(tail[-1]["status"]["reactive_state"], "STATIONARY_SETTLE")
        for entry in tail[-15:]:
            self.assertEqual(entry["status"]["sent_vel"], [0.0, 0.0, 0.0])

    def test_uwb_180_flip_defense_closed_loop(self) -> None:
        def _owner(t: float) -> Tuple[float, float, float]:
            return (1.6 + 0.40 * t, 0.0, 0.0)

        flip_steps = [40, 42, 44, 46, 48, 50]
        ep = self._run_episode(
            robot_init=RobotState(x=0.2, y=0.8, yaw=0.0),
            owner_traj_fn=_owner,
            duration_s=8.0,
            uwb_flip_steps=flip_steps,
        )
        for entry in ep["logs"][40:]:
            self.assertLess(abs(entry["status"]["owner_heading_deg"]), 30.0)
            self.assertGreaterEqual(entry["status"]["sent_vel"][0], 0.0)
        self.assertGreater(ep["logs"][-1]["robot"].x, 2.0)

    def test_wall_corner_handoff_and_runtime_mode_switching_closed_loop(self) -> None:
        # Closed-loop L-wall corner handoff + runtime mode switching with coupled FollowScanBridge
        wall_rects = [(2.6, -1.6, 2.9, 1.8)]
        wall_pts = _rect_outline_pts(2.6, -1.6, 2.9, 1.8, step=0.10)

        with tempfile.TemporaryDirectory() as tmpdir:
            fake_clock = [3000.0]
            mod = _load_mocked_bridge_module()
            bus = _RecordingUdp9998Bus()
            goal_sock = _FakeGoalSocket()
            sport_sock = _CoupledBridgeSportSocket(bus)
            sock_idx = [0]

            def _fake_socket(*_args: Any, **_kwargs: Any) -> Any:
                idx = sock_idx[0]
                sock_idx[0] += 1
                return goal_sock if idx == 0 else sport_sock

            with mock.patch.object(mod.socket, "socket", side_effect=_fake_socket), mock.patch.object(
                mod.time, "monotonic", side_effect=lambda: fake_clock[0]
            ):
                bridge = mod.FollowScanBridge()

            with mock.patch.object(
                mod.time, "monotonic", side_effect=lambda: fake_clock[0]
            ), mock.patch.object(host_runtime_mod.time, "time", side_effect=lambda: fake_clock[0]):
                mv_cfg = MVConfig(max_vx=0.50, max_vy=0.25, max_vyaw=0.80)
                rt_cfg = HostRuntimeConfig(
                    lease_file=str(pathlib.Path(tmpdir) / "lease.json"),
                    dry_run=False,
                    use_scan_planner=True,
                    control_mode="reactive",
                    camera_enabled=False,
                )
                sink = _RecordingHostSink(bus)
                tx_sock = _CoupledGoalSenderSocket(goal_sock)
                rt = FollowHostRuntime(rt_cfg, mv_cfg, sink=sink)  # type: ignore[arg-type]
                if rt._scan_goal_sock is not None:
                    rt._scan_goal_sock.close()
                rt._scan_goal_sock = tx_sock  # type: ignore[assignment]
                bus.bind_endpoints(rt, bridge, self)
                rt.start(dry_run=False)

                robot = RobotState(x=0.4, y=0.0, yaw=0.0)
                # Warm up past RECLAIM_GUARD
                for _ in range(4):
                    fake_clock[0] += 0.05
                    bus.begin_step()
                    rt.process_packet(_make_sensor_packet(fake_clock[0], robot, (2.0, 0.0), wall_pts), wall_now=fake_clock[0])
                    bridge.on_tick()
                    bus.assert_at_most_one_writer_this_step(self)

                # Phase A: Owner walks toward corner (0.4 m/s), then turns behind L-wall breaking LOS
                saw_scan_fallback = False
                fallback_steps = 0
                for step in range(110):
                    fake_clock[0] += 0.05
                    bus.begin_step()
                    if step < 16:
                        owner_xy: Optional[Tuple[float, float]] = (2.0 + 0.02 * step, -0.02 * step)
                        uwb_ok = True
                    else:
                        # Behind wall -> occluded from LiDAR and UWB lost
                        owner_xy = None
                        uwb_ok = False
                    if step % 2 == 0:
                        st = rt.process_packet(
                            _make_sensor_packet(fake_clock[0], robot, owner_xy, wall_pts, uwb_valid=uwb_ok),
                            wall_now=fake_clock[0],
                        )
                    else:
                        st = rt.control_tick(wall_now=fake_clock[0]) or rt.status()
                    bus.assert_at_most_one_writer_this_step(self)

                    bus.begin_step()
                    if st["control_owner"] == "scan_planner":
                        saw_scan_fallback = True
                        fallback_steps += 1
                        twist = mod.Twist()
                        twist.linear.x = 0.25
                        twist.angular.z = -0.35
                        bridge.on_cmd_vel(twist)
                    bridge.on_tick()
                    bus.assert_at_most_one_writer_this_step(self)
                    if st["control_owner"] == "host_reactive":
                        vx, vy, wz = st["sent_vel"]
                        robot = _advance_robot(robot, vx, vy, wz, 0.05)
                    if fallback_steps >= 14:
                        break

                self.assertTrue(saw_scan_fallback)

                # Phase B: Simulated SCAN-Planner moves robot around corner into clear LOS of owner
                robot = RobotState(x=2.4, y=-1.9, yaw=0.2)
                owner_clear = (3.2, -1.75)
                self.assertTrue(_segment_los_clear(robot.x, robot.y, owner_clear[0], owner_clear[1], wall_rects))
                reclaimed = False
                for _ in range(25):
                    fake_clock[0] += 0.05
                    bus.begin_step()
                    st = rt.process_packet(
                        _make_sensor_packet(fake_clock[0], robot, owner_clear, wall_pts),
                        wall_now=fake_clock[0],
                    )
                    bus.assert_at_most_one_writer_this_step(self)
                    bus.begin_step()
                    bridge.on_tick()
                    writers = bus.assert_at_most_one_writer_this_step(self)
                    if st["control_owner"] == "host_reactive":
                        reclaimed = True
                        break
                self.assertTrue(reclaimed)

                # Phase C: Live runtime mode switching via HTTP POST /follow/config
                server = create_http_server(rt, host="127.0.0.1", port=0)
                port = server.server_address[1]
                th = threading.Thread(target=server.serve_forever, daemon=True)
                th.start()
                try:
                    base = f"http://127.0.0.1:{port}"
                    bus.begin_step()
                    code, res = _http_req(f"{base}/follow/config", "POST", {"control_mode": "scan_planner"})
                    self.assertEqual(code, 200)
                    self.assertEqual(res["status"]["control_mode"], "scan_planner")
                    self.assertEqual(res["status"]["control_owner"], "scan_planner")
                    bus.assert_at_most_one_writer_this_step(self)
                    bus.begin_step()
                    bridge.on_tick()
                    bus.assert_at_most_one_writer_this_step(self)

                    fake_clock[0] += 0.05
                    bus.begin_step()
                    rt.process_packet(_make_sensor_packet(fake_clock[0], robot, owner_clear, wall_pts), wall_now=fake_clock[0])
                    twist = mod.Twist()
                    twist.linear.x = 0.20
                    bridge.on_cmd_vel(twist)
                    bridge.on_tick()
                    self.assertEqual(bus.assert_at_most_one_writer_this_step(self), {"bridge"})

                    bus.begin_step()
                    code, res = _http_req(f"{base}/follow/config", "POST", {"control_mode": "reactive"})
                    self.assertEqual(code, 200)
                    self.assertEqual(res["status"]["control_mode"], "reactive")
                    self.assertEqual(res["status"]["control_owner"], "reclaim_guard")
                    bridge.on_tick()
                    self.assertEqual(bus.assert_at_most_one_writer_this_step(self), set())

                    # Advance past 0.15 s guard
                    for _ in range(4):
                        fake_clock[0] += 0.05
                        bus.begin_step()
                        st = rt.control_tick(wall_now=fake_clock[0]) or rt.status()
                        bridge.on_tick()
                        bus.assert_at_most_one_writer_this_step(self)
                    self.assertEqual(rt.status()["control_owner"], "host_reactive")
                finally:
                    server.shutdown()
                    server.server_close()
                    th.join(timeout=1.0)


if __name__ == "__main__":
    unittest.main()
