#!/usr/bin/env python3
"""Black-box unit tests for as2_nav_tools elevator detectors, ZUPT, floor ranking, and FSM."""
import json
import math
import os
import struct
import sys
import time
import types
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

PKG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from as2_nav_tools.elevator_detectors import (
    CabinDoorDetector,
    DEFAULT_R_BL,
    DEFAULT_T_BL,
    ElevatorZuptEstimator,
    rank_candidate_floors,
)


# ---------------------------------------------------------------------------
# Lightweight ROS 2 fallback stubs when running outside ROS environment
# ---------------------------------------------------------------------------

def _ensure_ros_stubs():
    try:
        import rclpy  # noqa: F401
        from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue  # noqa: F401
        from geometry_msgs.msg import PoseWithCovarianceStamped, Twist  # noqa: F401
        from nav_msgs.msg import Odometry  # noqa: F401
        from sensor_msgs.msg import Imu, PointCloud2, PointField  # noqa: F401
        from std_msgs.msg import Bool, String  # noqa: F401
        import tf2_ros  # noqa: F401
        return
    except (ModuleNotFoundError, ImportError):
        pass

    class _StubTimeMsg:
        def __init__(self, sec=0, nanosec=0):
            self.sec = sec
            self.nanosec = nanosec

    class _StubHeader:
        def __init__(self):
            self.stamp = _StubTimeMsg()
            self.frame_id = ""

    class _StubVec3:
        def __init__(self, x=0.0, y=0.0, z=0.0):
            self.x = x
            self.y = y
            self.z = z

    class _StubQuat:
        def __init__(self, x=0.0, y=0.0, z=0.0, w=1.0):
            self.x = x
            self.y = y
            self.z = z
            self.w = w

    class _StubPose:
        def __init__(self):
            self.position = _StubVec3()
            self.orientation = _StubQuat()

    class _StubPoseWithCov:
        def __init__(self):
            self.pose = _StubPose()

    class _StubPoseWithCovarianceStamped:
        def __init__(self):
            self.header = _StubHeader()
            self.pose = _StubPoseWithCov()

    class _StubOdometry:
        def __init__(self):
            self.header = _StubHeader()
            self.pose = _StubPoseWithCov()

    class _StubPointField:
        FLOAT32 = 7

        def __init__(self, name="", offset=0, datatype=7, count=1):
            self.name = name
            self.offset = offset
            self.datatype = datatype
            self.count = count

    class _StubPointCloud2:
        def __init__(self):
            self.header = _StubHeader()
            self.height = 0
            self.width = 0
            self.fields = []
            self.point_step = 0
            self.row_step = 0
            self.is_bigendian = False
            self.is_dense = True
            self.data = b""

    class _StubImu:
        def __init__(self):
            self.header = _StubHeader()
            self.linear_acceleration = _StubVec3()
            self.angular_velocity = _StubVec3()

    class _StubBool:
        def __init__(self, data=False):
            self.data = data

    class _StubString:
        def __init__(self, data=""):
            self.data = data

    class _StubKeyValue:
        def __init__(self, key="", value=""):
            self.key = key
            self.value = value

    class _StubDiagnosticStatus:
        OK = b"\x00"
        WARN = b"\x01"
        ERROR = b"\x02"

        def __init__(self, level=b"\x00", values=None):
            self.level = level
            self.values = values if values is not None else []

    class _StubDiagnosticArray:
        def __init__(self):
            self.header = _StubHeader()
            self.status = []

    class _StubNode:
        def __init__(self, *args, **kwargs):
            pass

    class _StubQoSProfile:
        def __init__(self, **kwargs):
            pass

    class _StubReliabilityPolicy:
        RELIABLE = 1

    class _StubDurabilityPolicy:
        TRANSIENT_LOCAL = 1

    class _StubRclpyTime:
        def __init__(self, seconds=0.0):
            self._sec = seconds

    rclpy_mod = types.ModuleType("rclpy")
    rclpy_mod.__path__ = []
    rclpy_mod.init = lambda *a, **k: None
    rclpy_mod.spin = lambda *a, **k: None
    rclpy_mod.shutdown = lambda *a, **k: None

    rclpy_node_mod = types.ModuleType("rclpy.node")
    rclpy_node_mod.Node = _StubNode
    rclpy_mod.node = rclpy_node_mod

    rclpy_qos_mod = types.ModuleType("rclpy.qos")
    rclpy_qos_mod.QoSProfile = _StubQoSProfile
    rclpy_qos_mod.ReliabilityPolicy = _StubReliabilityPolicy
    rclpy_qos_mod.DurabilityPolicy = _StubDurabilityPolicy
    rclpy_qos_mod.qos_profile_sensor_data = object()
    rclpy_mod.qos = rclpy_qos_mod

    rclpy_time_mod = types.ModuleType("rclpy.time")
    rclpy_time_mod.Time = _StubRclpyTime
    rclpy_mod.time = rclpy_time_mod

    diag_mod = types.ModuleType("diagnostic_msgs")
    diag_mod.__path__ = []
    diag_msg_mod = types.ModuleType("diagnostic_msgs.msg")
    diag_msg_mod.DiagnosticArray = _StubDiagnosticArray
    diag_msg_mod.DiagnosticStatus = _StubDiagnosticStatus
    diag_msg_mod.KeyValue = _StubKeyValue
    diag_mod.msg = diag_msg_mod

    class _StubTwist:
        def __init__(self):
            self.linear = _StubVec3()
            self.angular = _StubVec3()

    geom_mod = types.ModuleType("geometry_msgs")
    geom_mod.__path__ = []
    geom_msg_mod = types.ModuleType("geometry_msgs.msg")
    geom_msg_mod.PoseWithCovarianceStamped = _StubPoseWithCovarianceStamped
    geom_msg_mod.Twist = _StubTwist
    geom_mod.msg = geom_msg_mod

    nav_mod = types.ModuleType("nav_msgs")
    nav_mod.__path__ = []
    nav_msg_mod = types.ModuleType("nav_msgs.msg")
    nav_msg_mod.Odometry = _StubOdometry
    nav_mod.msg = nav_msg_mod

    sensor_mod = types.ModuleType("sensor_msgs")
    sensor_mod.__path__ = []
    sensor_msg_mod = types.ModuleType("sensor_msgs.msg")
    sensor_msg_mod.Imu = _StubImu
    sensor_msg_mod.PointCloud2 = _StubPointCloud2
    sensor_msg_mod.PointField = _StubPointField
    sensor_mod.msg = sensor_msg_mod

    std_mod = types.ModuleType("std_msgs")
    std_mod.__path__ = []
    std_msg_mod = types.ModuleType("std_msgs.msg")
    std_msg_mod.Bool = _StubBool
    std_msg_mod.String = _StubString
    std_mod.msg = std_msg_mod

    tf2_mod = types.ModuleType("tf2_ros")
    tf2_mod.Buffer = lambda *a, **k: SimpleNamespace(
        lookup_transform=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no tf"))
    )
    tf2_mod.TransformListener = lambda *a, **k: None

    new_modules = {
        "rclpy": rclpy_mod,
        "rclpy.node": rclpy_node_mod,
        "rclpy.qos": rclpy_qos_mod,
        "rclpy.time": rclpy_time_mod,
        "diagnostic_msgs": diag_mod,
        "diagnostic_msgs.msg": diag_msg_mod,
        "geometry_msgs": geom_mod,
        "geometry_msgs.msg": geom_msg_mod,
        "nav_msgs": nav_mod,
        "nav_msgs.msg": nav_msg_mod,
        "sensor_msgs": sensor_mod,
        "sensor_msgs.msg": sensor_msg_mod,
        "std_msgs": std_mod,
        "std_msgs.msg": std_msg_mod,
        "tf2_ros": tf2_mod,
    }
    # Sibling test modules (e.g. as2_hmi tests) may have installed their own
    # partial ROS stubs first; keep their extra symbols (Path, PoseStamped,
    # Trigger, ...) instead of shadowing them with this narrower stub set.
    for _name, _mod in new_modules.items():
        _prev = sys.modules.get(_name)
        if _prev is not None and _prev is not _mod:
            for _attr in dir(_prev):
                if _attr.startswith("__") or hasattr(_mod, _attr):
                    continue
                try:
                    setattr(_mod, _attr, getattr(_prev, _attr))
                except Exception:
                    pass
    sys.modules.update(new_modules)


_ensure_ros_stubs()

import rclpy.node  # noqa: E402
import tf2_ros  # noqa: E402
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from sensor_msgs.msg import Imu, PointCloud2, PointField  # noqa: E402
from std_msgs.msg import String  # noqa: E402

import as2_nav_tools.elevator_fsm as fsm_mod  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers for synthetic point clouds, IMU rides, and ROS messages
# ---------------------------------------------------------------------------

def _make_ring_points(n_pts: int, radius: float, z_val: float = 0.5, forward_only: bool = False) -> np.ndarray:
    if forward_only:
        angles = np.linspace(-math.pi / 4.0, math.pi / 4.0, n_pts, endpoint=False)
    else:
        angles = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    x = radius * np.cos(angles)
    y = radius * np.sin(angles)
    z = np.full(n_pts, z_val, dtype=np.float32)
    return np.column_stack([x, y, z]).astype(np.float32)


def _base_to_lidar_pts(pts_base: np.ndarray) -> np.ndarray:
    """Inverse of pb = pts_lidar @ DEFAULT_R_BL.T + DEFAULT_T_BL."""
    return ((pts_base - DEFAULT_T_BL) @ DEFAULT_R_BL).astype(np.float32)


def _simulate_elevator_imu(
    zupt: ElevatorZuptEstimator,
    *,
    t0: float = 100.0,
    rate_hz: float = 200.0,
    pre_static_s: float = 3.0,
    accel_s: float = 2.0,
    cruise_s: float = 4.0,
    decel_s: float = 2.0,
    post_static_s: float = 3.0,
    accel_mps2: float = 0.8,
    yaw_rate_rad_s: float = 0.0,
    g_body: np.ndarray = None,
    gyro_bias: np.ndarray = None,
    start_before_motion: bool = True,
    static_jitter: float = 0.0,
    include_pre_sec: float = 2.0,
):
    """Feed synthetic 200 Hz IMU samples into ElevatorZuptEstimator and return expected (dz_m, dyaw_deg)."""
    if g_body is None:
        g_body = np.array([-0.83, 9.63, -1.07], dtype=np.float64)  # +Y dominant gravity
    if gyro_bias is None:
        gyro_bias = np.array([0.002, -0.001, 0.001], dtype=np.float64)

    g_mag = float(np.linalg.norm(g_body))
    u0 = g_body / g_mag
    dt = 1.0 / rate_hz

    segments = [
        (pre_static_s, 0.0, 0.0, "pre"),
        (accel_s, accel_mps2, yaw_rate_rad_s, "accel"),
        (cruise_s, 0.0, yaw_rate_rad_s, "cruise"),
        (decel_s, -accel_mps2 * (accel_s / decel_s) if decel_s > 0 else 0.0, yaw_rate_rad_s, "decel"),
        (post_static_s, 0.0, 0.0, "post"),
    ]

    t = t0
    started = False
    v_true = 0.0
    dz_true = 0.0
    dyaw_rad_true = 0.0

    for dur, a_up, wz, phase in segments:
        steps = int(round(dur * rate_hz))
        for k in range(steps):
            if phase in ("accel", "decel") and steps > 0:
                # Smooth raised-cosine elevator accel/decel pulse (mean = a_up, non-zero std)
                a_inst = a_up * (1.0 - math.cos(2.0 * math.pi * (k + 0.5) / steps))
            else:
                a_inst = a_up
            jitter = static_jitter * math.sin(2.0 * math.pi * 6.0 * (k * dt)) if phase in ("pre", "post") else 0.0
            acc = (g_mag + a_inst + jitter) * u0
            gyro = wz * u0 + gyro_bias
            zupt.add_imu(t, acc, gyro)
            v_true += a_inst * dt
            dz_true += v_true * dt
            dyaw_rad_true += wz * dt
            t += dt
        if phase == "pre" and start_before_motion and not started:
            zupt.start_transit(include_pre_sec=include_pre_sec)
            started = True

    return dz_true, math.degrees(dyaw_rad_true), t


def _make_pc2_msg(pts: np.ndarray, t_sec: float, frame_id: str = "hesai_lidar") -> PointCloud2:
    msg = PointCloud2()
    sec = int(math.floor(t_sec))
    nsec = int(round((t_sec - sec) * 1e9))
    if nsec >= 1_000_000_000:
        sec += 1
        nsec -= 1_000_000_000
    msg.header.stamp.sec = sec
    msg.header.stamp.nanosec = nsec
    msg.header.frame_id = frame_id
    n = len(pts)
    msg.height = 1
    msg.width = n
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.point_step = 12
    msg.row_step = 12 * n
    msg.is_bigendian = False
    msg.is_dense = True
    msg.data = np.asarray(pts, dtype="<f4").tobytes() if n > 0 else b""
    return msg


def _make_imu_msg(t_sec: float, acc, gyro) -> Imu:
    msg = Imu()
    sec = int(math.floor(t_sec))
    nsec = int(round((t_sec - sec) * 1e9))
    msg.header.stamp.sec = sec
    msg.header.stamp.nanosec = nsec
    msg.header.frame_id = "hesai_lidar"
    msg.linear_acceleration.x = float(acc[0])
    msg.linear_acceleration.y = float(acc[1])
    msg.linear_acceleration.z = float(acc[2])
    msg.angular_velocity.x = float(gyro[0])
    msg.angular_velocity.y = float(gyro[1])
    msg.angular_velocity.z = float(gyro[2])
    return msg


def _make_odom_msg(x: float, y: float, z: float = 0.0, yaw: float = 0.0, roll: float = 0.0, pitch: float = 0.0) -> Odometry:
    msg = Odometry()
    msg.pose.pose.position.x = float(x)
    msg.pose.pose.position.y = float(y)
    msg.pose.pose.position.z = float(z)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    msg.pose.pose.orientation.x = sr * cp * cy - cr * sp * sy
    msg.pose.pose.orientation.y = cr * sp * cy + sr * cp * sy
    msg.pose.pose.orientation.z = cr * cp * sy - sr * sp * cy
    msg.pose.pose.orientation.w = cr * cp * cy + sr * sp * sy
    return msg


def _make_diag_msg(level_int: int, fitness: float, rejected: int = 0) -> DiagnosticArray:
    msg = DiagnosticArray()
    st = DiagnosticStatus()
    st.level = bytes([level_int])
    st.values = [
        KeyValue(key="fitness_score", value=str(fitness)),
        KeyValue(key="consecutive_rejected_updates", value=str(rejected)),
    ]
    msg.status = [st]
    return msg


# ===========================================================================
# 1. CabinDoorDetector tests
# ===========================================================================

class TestCabinDoorDetector:
    def test_closed_cabin_detection_and_confirmation(self):
        det = CabinDoorDetector(cabin_confirm_sec=1.5)
        cabin_pts = _base_to_lidar_pts(_make_ring_points(200, radius=1.2, z_val=0.6))

        obs = None
        for i in range(17):  # 16 * 0.1s + initial 0.1s = 1.7s >= 1.5s
            obs = det.update(10.0 + i * 0.1, cabin_pts)
            assert obs.is_cabin_frame is True
            assert obs.is_open_frame is False
            assert obs.r_p95 < 2.30
            assert obs.far_ratio == pytest.approx(0.0)

        assert obs is not None
        assert obs.in_cabin_confirmed is True
        assert obs.door_open_confirmed is False
        assert obs.cabin_closed_sec >= 1.5

    def test_glitch_tolerance_one_miss_ok_two_resets(self):
        det = CabinDoorDetector(cabin_confirm_sec=1.5)
        cabin_pts = _base_to_lidar_pts(_make_ring_points(200, radius=1.2, z_val=0.6))
        open_pts = _base_to_lidar_pts(_make_ring_points(200, radius=5.0, z_val=0.6))

        # Accumulate 1.0s of closed cabin
        for i in range(10):
            obs = det.update(1.0 + i * 0.1, cabin_pts)
        assert obs.cabin_closed_sec == pytest.approx(1.0, abs=1e-6)

        # Single glitch frame: timer should NOT reset
        obs = det.update(2.0, open_pts)
        assert obs.is_cabin_frame is False
        assert obs.cabin_closed_sec == pytest.approx(1.0, abs=1e-6)

        # Back to cabin frames -> continues accumulating
        obs = det.update(2.1, cabin_pts)
        assert obs.is_cabin_frame is True
        assert obs.cabin_closed_sec == pytest.approx(1.1, abs=1e-6)

        # Two consecutive non-cabin frames -> resets cabin_closed_sec to 0.0
        obs = det.update(2.2, open_pts)
        assert obs.cabin_closed_sec == pytest.approx(1.1, abs=1e-6)
        obs = det.update(2.3, open_pts)
        assert obs.cabin_closed_sec == 0.0
        assert obs.in_cabin_confirmed is False

    def test_door_open_transition_and_reset_open_timer(self):
        det = CabinDoorDetector(door_open_confirm_sec=0.5)
        open_pts = _base_to_lidar_pts(_make_ring_points(200, radius=4.8, z_val=0.6, forward_only=True))

        obs = None
        for i in range(6):
            obs = det.update(50.0 + i * 0.1, open_pts)
            assert obs.is_open_frame is True

        assert obs is not None
        assert obs.door_open_confirmed is True
        assert obs.door_open_sec >= 0.5

        det.reset_open_timer()
        cabin_pts = _base_to_lidar_pts(_make_ring_points(200, radius=1.2, z_val=0.6))
        obs_after = det.update(50.6, cabin_pts)
        assert obs_after.door_open_sec == 0.0
        assert obs_after.door_open_confirmed is False

    def test_duplicate_timestamp_does_not_advance_timers(self):
        det = CabinDoorDetector(cabin_confirm_sec=1.5, door_open_confirm_sec=0.5)
        cabin_pts = _base_to_lidar_pts(_make_ring_points(200, radius=1.2, z_val=0.6))

        obs1 = det.update(20.0, cabin_pts)
        t_first = obs1.cabin_closed_sec

        # Duplicate and out-of-order timestamps -> dt must be 0.0, timers must NOT advance
        for bad_t in (20.0, 20.0, 19.9):
            obs_dup = det.update(bad_t, cabin_pts)
            assert obs_dup.cabin_closed_sec == pytest.approx(t_first, abs=1e-9)

        # Even repeating 100 times with same timestamp must not confirm cabin
        for _ in range(30):
            obs_dup = det.update(20.0, cabin_pts)
        assert obs_dup.in_cabin_confirmed is False
        assert obs_dup.cabin_closed_sec == pytest.approx(t_first, abs=1e-9)

    def test_under_50_points_and_empty_guard(self):
        det = CabinDoorDetector()
        # Empty cloud
        obs_empty = det.update(1.0, np.empty((0, 3), dtype=np.float32))
        assert obs_empty.valid_points == 0
        assert obs_empty.is_cabin_frame is False
        assert obs_empty.is_open_frame is False

        # Points inside blind zone (< 0.45m) + only 30 valid points (< 50)
        near_pts = _make_ring_points(100, radius=0.2, z_val=0.0)
        valid_30 = _make_ring_points(30, radius=1.2, z_val=0.5)
        obs_small = det.update(1.1, np.vstack([near_pts, valid_30]))
        assert obs_small.valid_points == 30
        assert obs_small.is_cabin_frame is False
        assert obs_small.is_open_frame is False
        assert obs_small.cabin_closed_sec == 0.0

    def test_z_base_band_filtering(self):
        det = CabinDoorDetector(z_base_min=-0.10, z_base_max=1.80)
        # 150 cabin points inside z_base band [0.0, 1.5], plus 100 far ceiling/floor points outside band
        in_band = _make_ring_points(150, radius=1.2, z_val=0.8)
        above_band = _make_ring_points(50, radius=8.0, z_val=2.6)
        below_band = _make_ring_points(50, radius=8.0, z_val=-0.8)
        pts_base = np.vstack([in_band, above_band, below_band])
        pts_lidar = _base_to_lidar_pts(pts_base)

        obs = det.update(5.0, pts_lidar)
        assert obs.valid_points == 150
        assert obs.is_cabin_frame is True
        assert obs.is_open_frame is False
        assert obs.far_ratio == pytest.approx(0.0)

    def test_reset_clears_all_timers_and_state(self):
        det = CabinDoorDetector(cabin_confirm_sec=0.5, door_open_confirm_sec=0.5)
        cabin_pts = _base_to_lidar_pts(_make_ring_points(200, radius=1.2, z_val=0.6))
        for i in range(6):
            obs = det.update(1.0 + i * 0.1, cabin_pts)
        assert obs.in_cabin_confirmed is True

        det.reset()
        assert det._last_t is None
        assert det._cabin_sec == 0.0
        assert det._open_sec == 0.0
        # Next single frame should not immediately confirm
        obs2 = det.update(10.0, cabin_pts)
        assert obs2.in_cabin_confirmed is False
        assert obs2.cabin_closed_sec == pytest.approx(0.1, abs=1e-6)


# ===========================================================================
# 2. ElevatorZuptEstimator tests
# ===========================================================================

class TestElevatorZuptEstimator:
    def test_plus_y_gravity_baseline_static(self):
        zupt = ElevatorZuptEstimator()
        g_body = np.array([-0.83, 9.63, -1.07], dtype=np.float64)
        dz_true, dyaw_true, _ = _simulate_elevator_imu(
            zupt,
            pre_static_s=2.5,
            accel_s=0.0,
            cruise_s=4.0,
            decel_s=0.0,
            post_static_s=2.5,
            accel_mps2=0.0,
            g_body=g_body,
        )
        assert dz_true == pytest.approx(0.0, abs=1e-6)
        res = zupt.finalize_transit()
        assert res.valid is True
        assert res.saw_motion is False
        assert abs(res.dz_m) < 0.05
        assert res.g_start_mps2 == pytest.approx(float(np.linalg.norm(g_body)), abs=0.05)
        assert res.tilt_drift_deg < 0.5

    def test_synthetic_up_and_down_motion_dz_accuracy(self):
        # Going UP ~ +15.6m (1F -> 5F): 2s accel @ 0.8 m/s^2 -> v=1.6 m/s, 7.75s cruise, 2s decel
        zupt_up = ElevatorZuptEstimator()
        dz_true_up, _, _ = _simulate_elevator_imu(
            zupt_up,
            pre_static_s=3.0,
            accel_s=2.0,
            cruise_s=7.765,
            decel_s=2.0,
            post_static_s=3.0,
            accel_mps2=0.8,
        )
        res_up = zupt_up.finalize_transit()
        assert res_up.valid is True
        assert res_up.saw_motion is True
        assert res_up.peak_v_mps > 1.0
        assert res_up.dz_m == pytest.approx(dz_true_up, abs=0.5)

        # Going DOWN ~ -15.6m (5F -> 1F)
        zupt_dn = ElevatorZuptEstimator()
        dz_true_dn, _, _ = _simulate_elevator_imu(
            zupt_dn,
            pre_static_s=3.0,
            accel_s=2.0,
            cruise_s=7.765,
            decel_s=2.0,
            post_static_s=3.0,
            accel_mps2=-0.8,
        )
        res_dn = zupt_dn.finalize_transit()
        assert res_dn.valid is True
        assert res_dn.saw_motion is True
        assert res_dn.peak_v_mps < -1.0
        assert res_dn.dz_m == pytest.approx(dz_true_dn, abs=0.5)

    def test_long_ride_cruise_phase_does_not_collapse_zupt(self):
        """Regression test: 25-40s ride with quiet constant-velocity cruise must NOT slice quiet windows into cruise."""
        zupt = ElevatorZuptEstimator(pre_buffer_sec=4.0)
        # Total transit ~33.5s: 3.0s pre (in samples), 2.5s accel, 22s cruise, 2.5s decel, 3.5s post.
        # Cruise (5.5s..27.5s) is strictly outside [0..4.5s] and [last 4.0s] quiet-window bounds,
        # whereas legacy 0.35*n / 0.65*n bounds (~11.7s..21.7s) would slice into cruise and collapse dz_m -> 0.
        dz_true, _, _ = _simulate_elevator_imu(
            zupt,
            pre_static_s=3.5,
            accel_s=2.5,
            cruise_s=22.0,
            decel_s=2.5,
            post_static_s=3.5,
            accel_mps2=0.5,
            static_jitter=0.02,
            include_pre_sec=3.0,
        )
        assert dz_true > 25.0
        res = zupt.finalize_transit()
        assert res.valid is True
        assert res.saw_motion is True
        assert res.dz_m == pytest.approx(dz_true, abs=1.0)

    def test_is_elevator_stopped_during_accel_vs_settled(self):
        zupt = ElevatorZuptEstimator(static_acc_thresh_mps2=0.18)
        g_body = np.array([0.0, 9.81, 0.0], dtype=np.float64)
        u0 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        dt = 0.005
        t = 10.0

        # 2s static pre-buffer
        for _ in range(400):
            zupt.add_imu(t, 9.81 * u0, np.zeros(3))
            t += dt
        zupt.start_transit(include_pre_sec=2.0)
        assert zupt.is_elevator_stopped() is True

        # 0.5s strong upward acceleration (+1.0 m/s^2)
        for _ in range(100):
            zupt.add_imu(t, (9.81 + 1.0) * u0, np.zeros(3))
            t += dt
        assert zupt.is_elevator_stopped() is False

        # Settle for 0.6s at zero acceleration
        for _ in range(120):
            zupt.add_imu(t, 9.81 * u0, np.zeros(3))
            t += dt
        assert zupt.is_elevator_stopped() is True

    def test_dyaw_deg_tracking(self):
        zupt = ElevatorZuptEstimator()
        # Rotate +90 deg total over 2s accel + 2s cruise + 2s decel (= 6s @ pi/12 rad/s = pi/2 rad)
        dz_true, dyaw_true, _ = _simulate_elevator_imu(
            zupt,
            pre_static_s=2.5,
            accel_s=2.0,
            cruise_s=2.0,
            decel_s=2.0,
            post_static_s=2.5,
            accel_mps2=0.5,
            yaw_rate_rad_s=math.pi / 12.0,
        )
        res = zupt.finalize_transit()
        assert res.valid is True
        assert res.dyaw_deg == pytest.approx(dyaw_true, abs=2.0)
        assert res.dz_m == pytest.approx(dz_true, abs=0.5)

    def test_small_n_guard(self):
        # < 60 samples -> invalid
        zupt_tiny = ElevatorZuptEstimator()
        zupt_tiny.start_transit()
        for i in range(40):
            zupt_tiny.add_imu(1.0 + i * 0.01, np.array([0.0, 9.81, 0.0]), np.zeros(3))
        res_tiny = zupt_tiny.finalize_transit()
        assert res_tiny.valid is False
        assert res_tiny.note == "insufficient_imu_samples"

        # 60 <= n < 200 samples, duration >= 0.5s -> should NOT crash and must return valid result
        zupt_small = ElevatorZuptEstimator()
        zupt_small.start_transit()
        for i in range(100):
            zupt_small.add_imu(1.0 + i * 0.01, np.array([0.0, 9.81, 0.0]), np.zeros(3))
        res_small = zupt_small.finalize_transit()
        assert res_small.valid is True
        assert abs(res_small.dz_m) < 0.1


# ===========================================================================
# 3. rank_candidate_floors tests
# ===========================================================================

class TestRankCandidateFloors:
    FLOORS = {
        "floor1": {"elevation_m": 0.0},
        "floor2": {"elevation_m": 3.906},
        "floor3": {"elevation_m": 7.812},
        "floor5": {"elevation_m": 15.625},
    }

    def test_exact_dz_match_up_and_down(self):
        cands_up = rank_candidate_floors("floor1", dz_m=15.5, saw_motion=True, floors=self.FLOORS)
        assert cands_up[0][0] == "floor5"
        assert cands_up[0][1] < 0.2
        # current_floor kept at tail as safety fallback
        assert cands_up[-1][0] == "floor1"

        cands_dn = rank_candidate_floors("floor5", dz_m=-11.7, saw_motion=True, floors=self.FLOORS)
        assert cands_dn[0][0] == "floor2"

    def test_no_motion_stays_on_current_floor(self):
        cands = rank_candidate_floors("floor3", dz_m=0.4, saw_motion=False, floors=self.FLOORS)
        assert cands[0][0] == "floor3"

    def test_fallback_when_all_outside_max_err(self):
        cands = rank_candidate_floors("floor1", dz_m=50.0, saw_motion=True, floors=self.FLOORS, max_err_m=2.5)
        # Closest 2 floors (floor5, floor3) + current_floor fallback at end
        floor_ids = [c[0] for c in cands]
        assert floor_ids[0] == "floor5"
        assert floor_ids[1] == "floor3"
        assert "floor1" in floor_ids

    def test_unknown_current_floor_returns_all(self):
        cands = rank_candidate_floors("unknown", dz_m=3.9, saw_motion=True, floors=self.FLOORS)
        assert [c[0] for c in cands] == list(self.FLOORS.keys())


# ===========================================================================
# 4. ElevatorFsmNode tests (mocked ROS Node plumbing, real FSM logic)
# ===========================================================================

class _FakePublisher:
    def __init__(self, topic: str):
        self.topic = topic
        self.messages = []

    def publish(self, msg):
        self.messages.append(msg)


@pytest.fixture
def make_fsm_node(tmp_path, monkeypatch):
    def _factory(
        enabled: bool = True,
        auto_entry_enabled=False,
        allow_direct_cabin_entry=False,
        create_pcds: bool = True,
        transit_timeout_sec: float = 90.0,
        verify_consecutive_frames: int = 3,
        exit_clear_distance_m: float = 2.0,
        exit_params: dict = None,
        ros_params: dict = None,
    ):
        pcd1 = tmp_path / "floor1_sor.pcd"
        pcd5 = tmp_path / "floor5_sor.pcd"
        if create_pcds:
            pcd1.write_text("PCD1")
            pcd5.write_text("PCD5")

        building_cfg = {
            "zupt_max_floor_err_m": 2.5,
        }
        if auto_entry_enabled is not None:
            building_cfg["auto_entry_enabled"] = auto_entry_enabled
        if allow_direct_cabin_entry is not None:
            building_cfg["allow_direct_cabin_entry"] = allow_direct_cabin_entry

        cfg = {
            "enabled": enabled,
            "default_floor": "floor1",
            "building": building_cfg,
            "detector_params": {
                "cabin_confirm_sec": 1.5,
                "door_open_confirm_sec": 0.5,
            },
            "reloc_params": {
                "max_fitness_score": 0.05,
                "max_roll_pitch_deg": 20.0,
                "max_pos_err_m": 0.80,
                "max_yaw_err_deg": 25.0,
                "map_switch_settle_sec": 0.02,
                "candidate_eval_sec": 0.25,
                "yaw_search_offsets_deg": [0.0],
                "verify_consecutive_frames": verify_consecutive_frames,
                "exit_clear_distance_m": exit_clear_distance_m,
                "transit_timeout_sec": transit_timeout_sec,
            },
            "exit_params": exit_params if exit_params is not None else {},
            "floors": {
                "floor1": {
                    "floor_index": 1,
                    "elevation_m": 0.0,
                    "map_pcd": str(pcd1),
                    "tomogram": str(tmp_path / "floor1_tomo.pickle"),
                    "occupancy_yaml": str(tmp_path / "floor1_occ.yaml"),
                    "elevators": {
                        "elev_A": {
                            "fence_radius_m": 3.5,
                            "wait_pose_xyyaw": [2.2, -16.8, -1.57],
                            "cabin_exit_prior_xyzyaw": [2.24, -18.76, 0.35, 1.57],
                        }
                    },
                },
                "floor5": {
                    "floor_index": 5,
                    "elevation_m": 15.625,
                    "map_pcd": str(pcd5),
                    "tomogram": str(tmp_path / "floor5_tomo.pickle"),
                    "occupancy_yaml": str(tmp_path / "floor5_occ.yaml"),
                    "elevators": {
                        "elev_A": {
                            "fence_radius_m": 3.5,
                            "wait_pose_xyyaw": [2.0, 0.0, 3.14],
                            "cabin_exit_prior_xyzyaw": [0.0, 0.0, 0.35, 0.0],
                        }
                    },
                },
            },
        }
        cfg_path = tmp_path / "floors_registry.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

        params = {"floors_config": str(cfg_path)}
        if ros_params:
            params.update(ros_params)
        pubs = {}
        subs = {}
        timers = []

        monkeypatch.setattr(rclpy.node.Node, "__init__", lambda self, *a, **k: None)
        monkeypatch.setattr(
            rclpy.node.Node,
            "declare_parameter",
            lambda self, name, default: SimpleNamespace(value=params.get(name, default)),
            raising=False,
        )

        def _create_pub(self, msg_type, topic, qos):
            pub = _FakePublisher(topic)
            pubs[topic] = pub
            return pub

        def _create_sub(self, msg_type, topic, cb, qos):
            subs[topic] = cb
            return cb

        def _create_timer(self, period, cb):
            timers.append((period, cb))
            return cb

        monkeypatch.setattr(rclpy.node.Node, "create_publisher", _create_pub, raising=False)
        monkeypatch.setattr(rclpy.node.Node, "create_subscription", _create_sub, raising=False)
        monkeypatch.setattr(rclpy.node.Node, "create_timer", _create_timer, raising=False)
        monkeypatch.setattr(
            rclpy.node.Node,
            "get_logger",
            lambda self: SimpleNamespace(info=lambda *a: None, warn=lambda *a: None, error=lambda *a: None),
            raising=False,
        )
        monkeypatch.setattr(
            rclpy.node.Node,
            "get_clock",
            lambda self: SimpleNamespace(
                now=lambda: SimpleNamespace(to_msg=lambda: SimpleNamespace(sec=1_790_000_000, nanosec=0))
            ),
            raising=False,
        )
        monkeypatch.setattr(
            tf2_ros,
            "Buffer",
            lambda *a, **k: SimpleNamespace(
                lookup_transform=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no tf"))
            ),
        )
        monkeypatch.setattr(tf2_ros, "TransformListener", lambda *a, **k: None)

        node = fsm_mod.ElevatorFsmNode()
        node._test_pubs = pubs
        node._test_subs = subs
        return node

    return _factory


class TestElevatorFsmNode:
    def test_full_cycle_s0_to_s1_s2_s3_s4_s5_s0(self, make_fsm_node):
        node = make_fsm_node(
            enabled=True,
            auto_entry_enabled=True,
            verify_consecutive_frames=3,
            exit_clear_distance_m=2.0,
        )
        assert node.fsm_state == fsm_mod.S0_NORMAL_NAV
        assert node.in_transit is False

        # S0 -> S1 (enter wait fence around [2.2, -16.8])
        node.on_pose(_make_odom_msg(2.2, -16.5))
        assert node.fsm_state == fsm_mod.S1_APPROACHING_ELEVATOR
        assert node.in_transit is False

        # S1 -> S2 (enter cabin prior around [2.24, -18.76])
        node.on_pose(_make_odom_msg(2.24, -18.76))
        assert node.fsm_state == fsm_mod.S2_ENTERING_CABIN
        assert node.in_transit is True
        assert node._test_pubs["/elevator_fsm/in_transit"].messages[-1].data is True

        # Feed pre-motion static IMU (3s) + closed cabin frames (>= 1.5s) -> S2 -> S3
        g_body = np.array([-0.83, 9.63, -1.07], dtype=np.float64)
        u0 = g_body / np.linalg.norm(g_body)
        g_mag = float(np.linalg.norm(g_body))
        t_imu = 100.0
        for _ in range(600):
            node.on_imu(_make_imu_msg(t_imu, g_mag * u0, [0.0, 0.0, 0.0]))
            t_imu += 0.005

        cabin_pts = _base_to_lidar_pts(_make_ring_points(120, radius=1.2, z_val=0.6))
        t_cloud = 103.0
        for i in range(17):
            node.on_cloud(_make_pc2_msg(cabin_pts, t_cloud + i * 0.1))
        assert node.fsm_state == fsm_mod.S3_IN_ELEVATOR_TRANSIT
        assert node.zupt.is_active is True

        # Simulate elevator riding UP ~ +15.6m (floor1 -> floor5)
        for seg_dur, a_up in [(2.0, 0.8), (7.765, 0.0), (2.0, -0.8), (2.5, 0.0)]:
            for _ in range(int(round(seg_dur * 200))):
                node.on_imu(_make_imu_msg(t_imu, (g_mag + a_up) * u0, [0.0, 0.0, 0.0]))
                t_imu += 0.005
        assert node.zupt.is_elevator_stopped() is True

        # Feed door-open frames (>= 0.5s) -> triggers S3 -> S4
        open_pts = _base_to_lidar_pts(_make_ring_points(120, radius=4.8, z_val=0.6, forward_only=True))
        t_open = 120.0
        for i in range(7):
            node.on_cloud(_make_pc2_msg(open_pts, t_open + i * 0.1))
        assert node.fsm_state == fsm_mod.S4_DOOR_OPEN_RELOCALIZING

        # While S4 worker tests floor5 candidate, inject healthy pose at floor5 prior [0,0,0.35,0] & diagnostics
        deadline = time.time() + 2.0
        while time.time() < deadline:
            if node.fsm_state == fsm_mod.S5_EXITING_AND_VERIFY:
                break
            node.on_pose(_make_odom_msg(0.05, 0.02, 0.35, yaw=0.02))
            node.on_alignment_status(_make_diag_msg(0, fitness=0.01, rejected=0))
            time.sleep(0.02)

        assert node.fsm_state == fsm_mod.S5_EXITING_AND_VERIFY
        assert node.current_floor == "floor5"
        assert len(node._test_pubs["/map_switch"].messages) >= 1
        assert node._test_pubs["/map_switch"].messages[-1].data.endswith("floor5_sor.pcd")
        assert len(node._test_pubs["/initialpose"].messages) >= 1
        init_stamp = node._test_pubs["/initialpose"].messages[-1].header.stamp
        assert init_stamp.sec == node.latest_cloud_stamp.sec
        assert init_stamp.nanosec == node.latest_cloud_stamp.nanosec

        fsw_payload = json.loads(node._test_pubs["/elevator_fsm/floor_switch"].messages[-1].data)
        assert fsw_payload["floor_id"] == "floor5"

        # S5 -> S0: robot exits >= 2.0m from floor5 cabin prior + healthy alignment streak
        node.on_pose(_make_odom_msg(2.5, 0.0, 0.35, yaw=0.0))
        for _ in range(3):
            node.on_alignment_status(_make_diag_msg(0, fitness=0.01, rejected=0))
        node.on_tick()

        assert node.fsm_state == fsm_mod.S0_NORMAL_NAV
        assert node.in_transit is False
        assert node.detector._cabin_sec == 0.0
        assert node.detector._open_sec == 0.0
        assert node._test_pubs["/elevator_fsm/in_transit"].messages[-1].data is False

        # Immediate single closed-cabin frame after S5 -> S0 must not immediately bounce back to S3
        node.on_cloud(_make_pc2_msg(cabin_pts, t_open + 1.0))
        assert node.fsm_state == fsm_mod.S0_NORMAL_NAV

    def test_s0_direct_cabin_entry_to_s3(self, make_fsm_node):
        node = make_fsm_node(enabled=True, auto_entry_enabled=True, allow_direct_cabin_entry=True)
        cabin_pts = _base_to_lidar_pts(_make_ring_points(120, radius=1.2, z_val=0.6))
        # Direct entry requires >= max(2.0, 1.5 + 0.5) = 2.0s
        for i in range(22):
            node.on_cloud(_make_pc2_msg(cabin_pts, 10.0 + i * 0.1))
        assert node.fsm_state == fsm_mod.S3_IN_ELEVATOR_TRANSIT
        assert node.in_transit is True

    def test_s4_door_reclose_returns_to_s3(self, make_fsm_node):
        node = make_fsm_node(enabled=True)
        # Enter S4 directly with slow worker prevented from finishing immediately
        node.candidate_eval_sec = 2.0
        node._set_state(fsm_mod.S4_DOOR_OPEN_RELOCALIZING, "test s4")
        node.detector.reset()

        cabin_pts = _base_to_lidar_pts(_make_ring_points(120, radius=1.2, z_val=0.6))
        for i in range(17):
            node.on_cloud(_make_pc2_msg(cabin_pts, 50.0 + i * 0.1))

        assert node._abort_reloc is True
        assert node.fsm_state == fsm_mod.S3_IN_ELEVATOR_TRANSIT
        assert node.zupt.is_active is True

    def test_s3_timeout_transitions_to_s_recovery(self, make_fsm_node):
        node = make_fsm_node(enabled=True, transit_timeout_sec=5.0)
        node._enter_transit("test transit")
        assert node.fsm_state == fsm_mod.S3_IN_ELEVATOR_TRANSIT

        with node._lock:
            node.state_enter_wall = time.time() - 6.0
        node.on_tick()

        assert node.fsm_state == fsm_mod.S_RECOVERY
        assert node.in_transit is False
        assert node.zupt.is_active is False

    def test_s_recovery_auto_recovery_syncs_map_and_resets_detector(self, make_fsm_node):
        node = make_fsm_node(enabled=True, verify_consecutive_frames=3)
        # Simulate S4 having left loaded_map_pcd on floor5 while current_floor is still floor1
        floor1_pcd = node._floor_asset_path("floor1", "map_pcd")
        floor5_pcd = node._floor_asset_path("floor5", "map_pcd")
        node.current_floor = "floor1"
        node.loaded_map_pcd = floor5_pcd
        node.detector._cabin_sec = 1.2
        node.detector._open_sec = 0.4
        node._set_state(fsm_mod.S_RECOVERY, "stuck in recovery")

        # Provide fresh healthy pose and consecutive healthy alignment diagnostics
        node.on_pose(_make_odom_msg(2.0, -16.0, 0.0, yaw=0.0))
        for _ in range(3):
            node.on_alignment_status(_make_diag_msg(0, fitness=0.01, rejected=0))
        node.on_tick()

        assert node.fsm_state == fsm_mod.S0_NORMAL_NAV
        assert node.in_transit is False
        # Map must be synced with current_floor (either committed matched floor5 or switched back to floor1)
        assert node.loaded_map_pcd == node._floor_asset_path(node.current_floor, "map_pcd")
        assert node.current_floor in ("floor1", "floor5")
        # Detector must be reset
        assert node.detector._cabin_sec == 0.0
        assert node.detector._open_sec == 0.0

    def test_s_recovery_manual_floor_recovery(self, make_fsm_node):
        node = make_fsm_node(enabled=True, verify_consecutive_frames=3)
        node.detector._cabin_sec = 1.0
        node._set_state(fsm_mod.S_RECOVERY, "stuck in recovery")
        cloud_msg = _make_pc2_msg(_make_ring_points(60, 1.2), t_sec=200.0)
        node.on_cloud(cloud_msg)

        node.on_manual_floor(String(data=json.dumps({"floor_id": "floor5", "use_prior": True})))
        deadline = time.time() + 2.0
        while time.time() < deadline and node.fsm_state == fsm_mod.S_RECOVERY:
            time.sleep(0.02)

        assert node.current_floor == "floor5"
        assert node.fsm_state == fsm_mod.S5_EXITING_AND_VERIFY
        assert node.detector._cabin_sec == 0.0

    def test_enabled_false_ignores_manual_floor(self, make_fsm_node):
        node = make_fsm_node(enabled=False, create_pcds=False)
        assert node.enabled is False
        orig_floor = node.current_floor
        pubs_before_fsw = len(node._test_pubs["/elevator_fsm/floor_switch"].messages)
        pubs_before_map = len(node._test_pubs["/map_switch"].messages)
        pubs_before_init = len(node._test_pubs["/initialpose"].messages)

        node.on_manual_floor(String(data=json.dumps({"floor_id": "floor5", "use_prior": True})))
        time.sleep(0.05)

        assert node.current_floor == orig_floor
        assert node.fsm_state == fsm_mod.S0_NORMAL_NAV
        assert len(node._test_pubs["/elevator_fsm/floor_switch"].messages) == pubs_before_fsw
        assert len(node._test_pubs["/map_switch"].messages) == pubs_before_map
        assert len(node._test_pubs["/initialpose"].messages) == pubs_before_init

    def test_latest_cloud_stamp_none_guards_against_unix_clock(self, make_fsm_node):
        node = make_fsm_node(enabled=True)
        node.latest_cloud_stamp = None

        ret = node._publish_initial_pose(1.0, 2.0, 0.35, 1.57)
        assert ret is False
        assert len(node._test_pubs["/initialpose"].messages) == 0

        # Once a robot-uptime cloud stamp arrives, publishing succeeds using that stamp
        cloud_msg = _make_pc2_msg(_make_ring_points(60, 1.2), t_sec=193.25)
        node.on_cloud(cloud_msg)
        ret_ok = node._publish_initial_pose(1.0, 2.0, 0.35, 1.57)
        assert ret_ok is not False
        assert len(node._test_pubs["/initialpose"].messages) == 1
        sent = node._test_pubs["/initialpose"].messages[0]
        assert sent.header.stamp.sec == 193
        assert sent.header.stamp.nanosec == 250_000_000

    def test_pose_is_healthy_rejects_stale_alignment_before_after_wall(self, make_fsm_node):
        node = make_fsm_node(enabled=True)
        prior = [0.0, 0.0, 0.35, 0.0]

        after_wall = time.time()
        # Fresh pose strictly after after_wall + 0.25
        with node._lock:
            node.latest_pose = {
                "x": 0.02, "y": 0.01, "z": 0.35,
                "roll": 0.0, "pitch": 0.0, "yaw": 0.01,
                "t": after_wall + 0.4,
            }
            node.align_level = 0
            node.align_fitness = 0.01
            node.align_rejected = 0
            # Stale alignment from BEFORE after_wall (even though within 2.5s of wall time!)
            node.align_wall_t = after_wall - 0.1

        ok_stale, _ = node._pose_is_healthy(prior, after_wall=after_wall)
        assert ok_stale is False

        # Update alignment timestamp to strictly after after_wall -> healthy
        with node._lock:
            node.align_wall_t = after_wall + 0.05
        ok_fresh, fit = node._pose_is_healthy(prior, after_wall=after_wall)
        assert ok_fresh is True
        assert fit == pytest.approx(0.01)


def _create_fsm_node_for_cfg(cfg_path: str, monkeypatch, ros_params: dict = None):
    params = {"floors_config": str(cfg_path)}
    if ros_params:
        params.update(ros_params)
    pubs = {}
    subs = {}
    timers = []

    monkeypatch.setattr(rclpy.node.Node, "__init__", lambda self, *a, **k: None)
    monkeypatch.setattr(
        rclpy.node.Node,
        "declare_parameter",
        lambda self, name, default: SimpleNamespace(value=params.get(name, default)),
        raising=False,
    )

    def _create_pub(self, msg_type, topic, qos):
        pub = _FakePublisher(topic)
        pubs[topic] = pub
        return pub

    def _create_sub(self, msg_type, topic, cb, qos):
        subs[topic] = cb
        return cb

    def _create_timer(self, period, cb):
        timers.append((period, cb))
        return cb

    monkeypatch.setattr(rclpy.node.Node, "create_publisher", _create_pub, raising=False)
    monkeypatch.setattr(rclpy.node.Node, "create_subscription", _create_sub, raising=False)
    monkeypatch.setattr(rclpy.node.Node, "create_timer", _create_timer, raising=False)
    monkeypatch.setattr(
        rclpy.node.Node,
        "get_logger",
        lambda self: SimpleNamespace(info=lambda *a: None, warn=lambda *a: None, error=lambda *a: None),
        raising=False,
    )
    monkeypatch.setattr(
        rclpy.node.Node,
        "get_clock",
        lambda self: SimpleNamespace(
            now=lambda: SimpleNamespace(to_msg=lambda: SimpleNamespace(sec=1_790_000_000, nanosec=0))
        ),
        raising=False,
    )
    monkeypatch.setattr(
        tf2_ros,
        "Buffer",
        lambda *a, **k: SimpleNamespace(
            lookup_transform=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no tf"))
        ),
    )
    monkeypatch.setattr(tf2_ros, "TransformListener", lambda *a, **k: None)

    node = fsm_mod.ElevatorFsmNode()
    node._test_pubs = pubs
    node._test_subs = subs
    return node


REPO_ROOT = os.path.abspath(os.path.join(PKG_ROOT, "..", ".."))
REAL_FLOORS_CFG = os.path.join(REPO_ROOT, "as2_nav", "data", "maps", "floors_registry.yaml")


class TestAutoEntryDefaultDisabled:
    def test_real_floors_registry_yaml_contract(self):
        with open(REAL_FLOORS_CFG, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

        assert cfg.get("enabled") is True
        building = cfg.get("building") or {}
        assert building.get("auto_entry_enabled") is False
        assert building.get("allow_direct_cabin_entry") is False
        floors = cfg.get("floors") or {}
        assert "floor1" in floors
        assert "floor5" in floors

    @pytest.mark.parametrize("use_real_cfg", [False, True])
    def test_default_disabled_small_room_cloud_guard(self, make_fsm_node, monkeypatch, use_real_cfg):
        if use_real_cfg:
            node = _create_fsm_node_for_cfg(REAL_FLOORS_CFG, monkeypatch)
        else:
            # Omitted YAML keys must default to auto_entry_enabled=False, allow_direct_cabin_entry=False
            node = make_fsm_node(enabled=True, auto_entry_enabled=None, allow_direct_cabin_entry=None)

        assert node.enabled is True
        assert node.auto_entry_enabled is False
        assert node.allow_direct_cabin_entry is False
        assert node.fsm_state == fsm_mod.S0_NORMAL_NAV
        assert node.in_transit is False

        state_payload = json.loads(node._test_pubs["/elevator_fsm/state"].messages[-1].data)
        assert state_payload.get("auto_entry_enabled") is False

        small_room_pts = _base_to_lidar_pts(_make_ring_points(120, radius=1.2, z_val=0.6))
        for i in range(55):  # 5.5s > 2.0s direct-entry threshold
            node.on_cloud(_make_pc2_msg(small_room_pts, 100.0 + i * 0.1))

        assert node.fsm_state == fsm_mod.S0_NORMAL_NAV
        assert node.in_transit is False
        assert node.zupt.is_active is False
        assert node.detector._cabin_sec == 0.0
        assert node.latest_cloud_stamp is not None
        assert not any(m.data is True for m in node._test_pubs["/elevator_fsm/in_transit"].messages)

    def test_default_disabled_fence_and_cabin_prior_pose_guard(self, make_fsm_node):
        node = make_fsm_node(enabled=True)
        assert node.auto_entry_enabled is False
        assert node.allow_direct_cabin_entry is False

        # Enter wait_pose_xyyaw fence (< 3.5m) and directly onto cabin_exit_prior_xyzyaw (< 1.1m)
        node.on_pose(_make_odom_msg(2.2, -16.5))
        assert node.fsm_state == fsm_mod.S0_NORMAL_NAV
        node.on_pose(_make_odom_msg(2.24, -18.76))
        assert node.fsm_state == fsm_mod.S0_NORMAL_NAV
        assert node.latest_pose is not None
        assert node.in_transit is False

        cabin_pts = _base_to_lidar_pts(_make_ring_points(120, radius=1.2, z_val=0.6))
        for i in range(30):
            node.on_cloud(_make_pc2_msg(cabin_pts, 200.0 + i * 0.1))

        assert node.fsm_state == fsm_mod.S0_NORMAL_NAV
        assert node.in_transit is False
        assert node.zupt.is_active is False
        assert not any(m.data is True for m in node._test_pubs["/elevator_fsm/in_transit"].messages)

    def test_partial_yaml_allow_direct_without_auto_entry_stays_disabled(self, make_fsm_node):
        node = make_fsm_node(enabled=True, auto_entry_enabled=None, allow_direct_cabin_entry=True)
        assert node.auto_entry_enabled is False
        assert node.allow_direct_cabin_entry is False

        cabin_pts = _base_to_lidar_pts(_make_ring_points(120, radius=1.2, z_val=0.6))
        for i in range(30):
            node.on_cloud(_make_pc2_msg(cabin_pts, 300.0 + i * 0.1))

        assert node.fsm_state == fsm_mod.S0_NORMAL_NAV
        assert node.in_transit is False
        assert node.zupt.is_active is False

    def test_ros_parameter_override_opt_in_enables_fence_entry(self, make_fsm_node):
        node = make_fsm_node(
            enabled=True,
            auto_entry_enabled=False,
            allow_direct_cabin_entry=False,
            ros_params={"auto_entry_enabled": True},
        )
        assert node.auto_entry_enabled is True
        assert node.allow_direct_cabin_entry is False

        # Outside fence: direct cabin clouds alone still do not trigger S3 when allow_direct_cabin_entry=False
        cabin_pts = _base_to_lidar_pts(_make_ring_points(120, radius=1.2, z_val=0.6))
        for i in range(25):
            node.on_cloud(_make_pc2_msg(cabin_pts, 400.0 + i * 0.1))
        assert node.fsm_state == fsm_mod.S0_NORMAL_NAV

        # Inside wait fence: S0 -> S1 now activates via ROS parameter opt-in
        node.on_pose(_make_odom_msg(2.2, -16.5))
        assert node.fsm_state == fsm_mod.S1_APPROACHING_ELEVATOR

    @pytest.mark.parametrize("use_prior", [True, False])
    def test_manual_floor_switching_preserved_while_auto_entry_disabled(self, make_fsm_node, use_prior):
        node = make_fsm_node(
            enabled=True,
            auto_entry_enabled=False,
            allow_direct_cabin_entry=False,
            verify_consecutive_frames=3,
            exit_clear_distance_m=2.0,
        )
        assert node.auto_entry_enabled is False

        small_room_pts = _base_to_lidar_pts(_make_ring_points(120, radius=1.2, z_val=0.6))
        for i in range(25):
            node.on_cloud(_make_pc2_msg(small_room_pts, 500.0 + i * 0.1))
        assert node.fsm_state == fsm_mod.S0_NORMAL_NAV
        assert node.latest_cloud_stamp is not None
        expected_stamp = node.latest_cloud_stamp

        node.on_manual_floor(String(data=json.dumps({"floor_id": "floor5", "use_prior": use_prior})))
        deadline = time.time() + 2.0
        while time.time() < deadline and node.fsm_state != fsm_mod.S5_EXITING_AND_VERIFY:
            time.sleep(0.01)

        assert node.fsm_state == fsm_mod.S5_EXITING_AND_VERIFY
        assert node.current_floor == "floor5"
        assert len(node._test_pubs["/map_switch"].messages) == 1
        assert node._test_pubs["/map_switch"].messages[-1].data.endswith("floor5_sor.pcd")
        assert len(node._test_pubs["/elevator_fsm/floor_switch"].messages) == 1
        fsw = json.loads(node._test_pubs["/elevator_fsm/floor_switch"].messages[-1].data)
        assert fsw["floor_id"] == "floor5"

        if use_prior:
            assert len(node._test_pubs["/initialpose"].messages) == 1
            init_stamp = node._test_pubs["/initialpose"].messages[-1].header.stamp
            assert init_stamp.sec == expected_stamp.sec
            assert init_stamp.nanosec == expected_stamp.nanosec
        else:
            assert len(node._test_pubs["/initialpose"].messages) == 0

        # Complete S5 -> S0 verification
        node.on_pose(_make_odom_msg(2.5, 0.0, 0.35, yaw=0.0))
        for _ in range(3):
            node.on_alignment_status(_make_diag_msg(0, fitness=0.01, rejected=0))
        node.on_tick()

        assert node.fsm_state == fsm_mod.S0_NORMAL_NAV
        assert node.current_floor == "floor5"
        assert node.in_transit is False

        # Subsequent small-room clouds on floor5 must NOT trigger S3
        for i in range(30):
            node.on_cloud(_make_pc2_msg(small_room_pts, 510.0 + i * 0.1))
        assert node.fsm_state == fsm_mod.S0_NORMAL_NAV
        assert node.in_transit is False
        assert node.zupt.is_active is False
