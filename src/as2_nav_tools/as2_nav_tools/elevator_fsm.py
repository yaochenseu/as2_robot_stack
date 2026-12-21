#!/usr/bin/env python3
"""AS2 跨楼层电梯重定位状态机节点（as2_elevator_fsm）。

无气压计、无联网条件下，基于 Hesai JT128 + 内置 200 Hz IMU 与 B 模式定位栈
（lidar_localization_ros2 + as2_hmi + pct_floor_reloader）实现跨楼层自动切图与重定位。
"""
import json
import math
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, PointCloud2
from std_msgs.msg import Bool, String
import tf2_ros
import yaml

from as2_nav_tools.elevator_detectors import (
    CabinDoorDetector,
    DEFAULT_R_BL,
    DEFAULT_T_BL,
    ElevatorExitNavigator,
    ElevatorZuptEstimator,
    quat_to_matrix,
    rank_candidate_floors,
)


S0_NORMAL_NAV = "S0_NORMAL_NAV"
S1_APPROACHING_ELEVATOR = "S1_APPROACHING_ELEVATOR"
S2_ENTERING_CABIN = "S2_ENTERING_CABIN"
S3_IN_ELEVATOR_TRANSIT = "S3_IN_ELEVATOR_TRANSIT"
S4_DOOR_OPEN_RELOCALIZING = "S4_DOOR_OPEN_RELOCALIZING"
S5_EXITING_AND_VERIFY = "S5_EXITING_AND_VERIFY"
S5_AUTO_EXITING = "S5_AUTO_EXITING"
S5_STATIONARY_RELOC = "S5_STATIONARY_RELOC"
S_RECOVERY = "S_RECOVERY"


def rpy_of(q) -> Tuple[float, float, float]:
    sinr_cosp = 2.0 * (q.w * q.x + q.y * q.z)
    cosr_cosp = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (q.w * q.y - q.z * q.x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
    yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    return roll, pitch, yaw


def wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _as_bool(val: Any, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes", "on")
    return bool(val)


def stamp_to_sec(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def extract_xyz_from_pc2(msg: PointCloud2) -> np.ndarray:
    n = msg.width * msg.height
    if n == 0:
        return np.empty((0, 3), dtype=np.float32)
    names = {f.name: f for f in msg.fields}
    if not all(k in names for k in ("x", "y", "z")):
        return np.empty((0, 3), dtype=np.float32)
    step = msg.point_step
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    if len(raw) < n * step:
        return np.empty((0, 3), dtype=np.float32)
    arr = np.lib.stride_tricks.as_strided(raw, shape=(n, step), strides=(step, 1))
    xyz = np.empty((n, 3), dtype=np.float32)
    for i, name in enumerate(("x", "y", "z")):
        off = names[name].offset
        xyz[:, i] = arr[:, off:off + 4].copy().view("<f4").ravel()
    return xyz


class ElevatorFsmNode(Node):
    def __init__(self):
        super().__init__("as2_elevator_fsm")

        default_cfg = "/home/unitree/ros2_ws/as2_nav/data/maps/floors_registry.yaml"
        self.cfg_path = str(self.declare_parameter("floors_config", default_cfg).value)
        self.initial_floor_param = str(self.declare_parameter("initial_floor", "").value)
        self.cloud_topic = str(
            self.declare_parameter("cloud_topic", "/utlidar/cloud_livox_mid360").value
        )
        self.imu_topic = str(
            self.declare_parameter("imu_topic", "/utlidar/imu_livox_mid360").value
        )
        self.pose_topic = str(self.declare_parameter("pose_topic", "/body_pose").value)
        self.base_frame = str(self.declare_parameter("base_frame", "base_link").value)
        self.global_frame = str(self.declare_parameter("global_frame", "world").value)

        self.cfg: Dict[str, Any] = {}
        self.floors: Dict[str, Dict[str, Any]] = {}
        self.enabled: bool = False
        self.current_floor: str = ""
        self.active_elevator: str = ""
        self.loaded_map_pcd: str = ""
        self._load_config()

        det_cfg = self.cfg.get("detector_params", {})
        self.detector = CabinDoorDetector(
            blind_min_m=det_cfg.get("blind_min_m", 0.45),
            z_base_min=det_cfg.get("z_base_min", -0.10),
            z_base_max=det_cfg.get("z_base_max", 1.80),
            far_range_m=det_cfg.get("far_range_m", 3.50),
            cabin_p95_max_m=det_cfg.get("cabin_p95_max_m", 2.30),
            cabin_rmax_max_m=det_cfg.get("cabin_rmax_max_m", 3.50),
            cabin_far_ratio_max=det_cfg.get("cabin_far_ratio_max", 0.01),
            cabin_confirm_sec=det_cfg.get("cabin_confirm_sec", 1.50),
            door_open_p95_min_m=det_cfg.get("door_open_p95_min_m", 3.80),
            door_open_far_ratio_min=det_cfg.get("door_open_far_ratio_min", 0.08),
            door_open_confirm_sec=det_cfg.get("door_open_confirm_sec", 0.50),
        )
        self.zupt = ElevatorZuptEstimator(
            pre_buffer_sec=det_cfg.get("zupt_pre_buffer_sec", 4.0),
            static_acc_thresh_mps2=det_cfg.get("elevator_static_acc_thresh_mps2", 0.18),
            motion_acc_thresh_mps2=det_cfg.get("motion_acc_thresh_mps2", 0.30),
        )

        rel_cfg = self.cfg.get("reloc_params", {})
        self.max_fitness = float(rel_cfg.get("max_fitness_score", 0.05))
        self.max_roll_pitch_deg = float(rel_cfg.get("max_roll_pitch_deg", 20.0))
        self.max_pos_err_m = float(rel_cfg.get("max_pos_err_m", 0.80))
        self.max_yaw_err_deg = float(rel_cfg.get("max_yaw_err_deg", 25.0))
        self.map_switch_settle_sec = float(rel_cfg.get("map_switch_settle_sec", 1.2))
        self.candidate_eval_sec = float(rel_cfg.get("candidate_eval_sec", 2.0))
        self.yaw_search_offsets = [
            float(x) for x in rel_cfg.get("yaw_search_offsets_deg", [0.0, 20.0, -20.0])
        ]
        self.verify_consecutive_frames = int(rel_cfg.get("verify_consecutive_frames", 5))
        self.exit_clear_distance_m = float(rel_cfg.get("exit_clear_distance_m", 2.0))
        self.transit_timeout_sec = float(rel_cfg.get("transit_timeout_sec", 90.0))
        self.post_exit_cooldown_sec = float(rel_cfg.get("post_exit_cooldown_sec", 5.0))
        building_cfg = self.cfg.get("building") or {}
        self.zupt_max_floor_err_m = float(
            building_cfg.get("zupt_max_floor_err_m", 2.5)
        )
        yaml_auto_entry = _as_bool(building_cfg.get("auto_entry_enabled"), False)
        yaml_direct_entry = _as_bool(building_cfg.get("allow_direct_cabin_entry"), False)
        self.auto_entry_enabled = self.enabled and _as_bool(
            self.declare_parameter("auto_entry_enabled", yaml_auto_entry).value,
            False,
        )
        self.allow_direct_cabin_entry = self.auto_entry_enabled and _as_bool(
            self.declare_parameter("allow_direct_cabin_entry", yaml_direct_entry).value,
            False,
        )

        exit_cfg = self.cfg.get("exit_params", {})
        self.auto_exit_enabled = bool(exit_cfg.get("auto_exit_enabled", False))
        self.exit_mode = str(exit_cfg.get("mode", "prior_then_exit_g2") or "prior_then_exit_g2").strip().lower()
        self.min_floor_change_dz_m = float(exit_cfg.get("min_floor_change_dz_m", 1.80))
        self.stationary_settle_sec = float(exit_cfg.get("stationary_settle_sec", 1.0))
        self.g2_reloc_timeout_sec = float(exit_cfg.get("g2_reloc_timeout_sec", 45.0))
        self.exit_nav = ElevatorExitNavigator(
            target_exit_dist_m=float(exit_cfg.get("target_exit_dist_m", 2.00)),
            min_exit_dist_m=float(exit_cfg.get("min_exit_dist_m", 1.50)),
            cruise_vx_mps=float(exit_cfg.get("cruise_vx_mps", 0.28)),
            min_vx_mps=float(exit_cfg.get("min_vx_mps", 0.10)),
            max_vy_mps=float(exit_cfg.get("max_vy_mps", 0.12)),
            max_wz_radps=float(exit_cfg.get("max_wz_radps", 0.35)),
            emergency_stop_dist_m=float(exit_cfg.get("emergency_stop_dist_m", 0.72)),
            front_slow_dist_m=float(exit_cfg.get("front_slow_dist_m", 1.35)),
            front_wall_done_dist_m=float(exit_cfg.get("front_wall_done_dist_m", 0.95)),
            side_safe_dist_m=float(exit_cfg.get("side_safe_dist_m", 0.55)),
            exit_timeout_sec=float(exit_cfg.get("exit_timeout_sec", 22.0)),
            door_reclose_abort_dist_m=float(exit_cfg.get("door_reclose_abort_dist_m", 0.80)),
        )

        # 状态机运行态
        self._lock = threading.RLock()
        self._worker_lock = threading.Lock()
        self._worker_gen: int = 0
        self._reloc_worker_gen: int = 0
        self._manual_override_gen: Optional[int] = None
        self.fsm_state: str = S0_NORMAL_NAV
        self.state_enter_wall: float = time.time()
        self.in_transit: bool = False
        self.last_msg: str = (
            "就绪（自动进梯已关闭，仅手动切层）"
            if (self.enabled and not self.auto_entry_enabled)
            else "就绪"
        )
        self.last_dz_m: Optional[float] = None
        self.last_dyaw_deg: Optional[float] = None
        self.last_obs_summary: Dict[str, Any] = {}
        self.last_exit_summary: Dict[str, Any] = {}
        self._reloc_thread_busy: bool = False
        self._abort_reloc: bool = False
        self._verify_ok_streak: int = 0
        self._verify_bad_streak: int = 0
        self._active_cabin_prior_xy: Optional[Tuple[float, float]] = None
        self._exit_cooldown_until_wall: float = 0.0
        self._exit_needs_g2: bool = False
        self._g2_req_sent: bool = False
        self.estop: bool = False

        # 传感器最新缓存
        self.latest_cloud_stamp = None
        self.latest_cloud_wall: float = 0.0
        self.latest_pose: Optional[Dict[str, float]] = None
        self.align_fitness: Optional[float] = None
        self.align_rejected: int = 0
        self.align_level: int = 0
        self.align_wall_t: float = 0.0

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        latched = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        # 发布端
        self.pub_state = self.create_publisher(String, "/elevator_fsm/state", latched)
        self.pub_in_transit = self.create_publisher(Bool, "/elevator_fsm/in_transit", latched)
        self.pub_floor_switch = self.create_publisher(String, "/elevator_fsm/floor_switch", latched)
        self.pub_request_relocalize = self.create_publisher(String, "/elevator_fsm/request_relocalize", 10)
        self.pub_map_switch = self.create_publisher(String, "/map_switch", 10)
        self.pub_initialpose = self.create_publisher(PoseWithCovarianceStamped, "/initialpose", 10)
        self.pub_align_enable = self.create_publisher(Bool, "/align_enable", 10)
        self.pub_align_cmd = self.create_publisher(Twist, "/align_cmd_vel", 10)

        # 订阅端
        self.create_subscription(PointCloud2, self.cloud_topic, self.on_cloud, qos_profile_sensor_data)
        self.create_subscription(Imu, self.imu_topic, self.on_imu, qos_profile_sensor_data)
        self.create_subscription(Odometry, self.pose_topic, self.on_pose, qos_profile_sensor_data)
        self.create_subscription(DiagnosticArray, "/alignment_status", self.on_alignment_status, latched)
        self.create_subscription(String, "/elevator_fsm/manual_floor", self.on_manual_floor, 10)
        self.create_subscription(Bool, "/estop", self.on_estop, 10)

        # 周期状态广播与超时监控（5 Hz）
        self.create_timer(0.2, self.on_tick)

        self._publish_in_transit(False)
        self._publish_state()
        self.get_logger().info(
            "as2_elevator_fsm started: enabled=%s auto_entry_enabled=%s allow_direct_cabin_entry=%s current_floor=%s floors=%s cfg=%s"
            % (
                self.enabled,
                self.auto_entry_enabled,
                self.allow_direct_cabin_entry,
                self.current_floor,
                list(self.floors.keys()),
                self.cfg_path,
            )
        )

    def _load_config(self) -> None:
        if not self.cfg_path or not os.path.isfile(self.cfg_path):
            self.get_logger().warn(
                "floors_config not found (%s); FSM running in passive single-map mode" % self.cfg_path
            )
            self.enabled = False
            return
        try:
            with open(self.cfg_path, "r", encoding="utf-8") as f:
                self.cfg = yaml.safe_load(f) or {}
        except Exception as e:
            self.get_logger().error("failed to parse %s: %s" % (self.cfg_path, e))
            self.enabled = False
            return

        self.floors = self.cfg.get("floors") or {}
        self.enabled = bool(self.cfg.get("enabled", True)) and len(self.floors) > 0
        if not self.floors:
            return

        if self.initial_floor_param and self.initial_floor_param in self.floors:
            self.current_floor = self.initial_floor_param
        else:
            default_fl = str(self.cfg.get("default_floor", ""))
            self.current_floor = default_fl if default_fl in self.floors else next(iter(self.floors))

        self.loaded_map_pcd = self._floor_asset_path(self.current_floor, "map_pcd")
        elevs = self.floors[self.current_floor].get("elevators") or {}
        if elevs:
            self.active_elevator = next(iter(elevs))

    def _floor_asset_path(self, floor_id: str, key: str, default_name: str = "") -> str:
        fcfg = self.floors.get(floor_id, {})
        val = str(fcfg.get(key, default_name) or "").strip()
        if not val:
            return ""
        if os.path.isabs(val):
            return val
        fdir = str(fcfg.get("dir", "")).strip()
        return os.path.join(fdir, val) if fdir else val

    def _get_elevator_cfg(self, floor_id: str) -> Tuple[str, Dict[str, Any]]:
        elevs = (self.floors.get(floor_id) or {}).get("elevators") or {}
        if not elevs:
            return "", {}
        if self.active_elevator and self.active_elevator in elevs:
            return self.active_elevator, elevs[self.active_elevator]
        eid = next(iter(elevs))
        return eid, elevs[eid]

    def _set_state(self, new_state: str, msg: str = "", expected_gen: Optional[int] = None) -> bool:
        with self._lock:
            if expected_gen is not None and self._worker_gen != expected_gen:
                return False
            old = self.fsm_state
            self.fsm_state = new_state
            self.state_enter_wall = time.time()
            if msg:
                self.last_msg = msg
            if old != new_state and new_state in (S5_EXITING_AND_VERIFY, S5_STATIONARY_RELOC, S_RECOVERY):
                self._verify_ok_streak = 0
                self._verify_bad_streak = 0
            transit = new_state in (
                S2_ENTERING_CABIN,
                S3_IN_ELEVATOR_TRANSIT,
                S4_DOOR_OPEN_RELOCALIZING,
                S5_EXITING_AND_VERIFY,
                S5_AUTO_EXITING,
                S5_STATIONARY_RELOC,
            )
            transit_changed = transit != self.in_transit
            self.in_transit = transit
        if old != new_state:
            self.get_logger().info("[FSM] %s -> %s (%s)" % (old, new_state, msg))
        if transit_changed:
            self._publish_in_transit(transit)
        self._publish_state()
        return True

    def _publish_in_transit(self, val: bool) -> None:
        m = Bool()
        m.data = bool(val)
        self.pub_in_transit.publish(m)

    def _publish_state(self) -> None:
        with self._lock:
            payload = {
                "enabled": self.enabled,
                "auto_entry_enabled": self.auto_entry_enabled,
                "state": self.fsm_state,
                "current_floor": self.current_floor,
                "floors": list(self.floors.keys()),
                "in_transit": self.in_transit,
                "message": self.last_msg,
                "last_dz_m": None if self.last_dz_m is None else round(self.last_dz_m, 3),
                "last_dyaw_deg": None if self.last_dyaw_deg is None else round(self.last_dyaw_deg, 1),
                "zupt": self.zupt.live_summary(),
                "cabin": self.last_obs_summary,
                "exit": self.last_exit_summary,
                "t": round(time.time(), 3),
            }
        m = String()
        m.data = json.dumps(payload, ensure_ascii=False)
        self.pub_state.publish(m)

    def _publish_exit_cmd(self, vx: float, vy: float, wz: float, align_enable: bool = True) -> None:
        en = Bool()
        en.data = bool(align_enable)
        self.pub_align_enable.publish(en)
        tw = Twist()
        tw.linear.x = float(vx)
        tw.linear.y = float(vy)
        tw.angular.z = float(wz)
        self.pub_align_cmd.publish(tw)

    def _publish_request_relocalize(self, floor_id: str, reason: str) -> None:
        m = String()
        m.data = json.dumps({"floor_id": str(floor_id), "reason": str(reason), "t": round(time.time(), 3)}, ensure_ascii=False)
        self.pub_request_relocalize.publish(m)
        self.get_logger().info("[FSM] published request_relocalize -> floor=%s (%s)" % (floor_id, reason))

    def on_estop(self, msg: Bool) -> None:
        estop = bool(msg.data)
        with self._lock:
            self.estop = estop
            st = self.fsm_state
        if estop and st in (S5_AUTO_EXITING, S5_STATIONARY_RELOC):
            self._publish_exit_cmd(0.0, 0.0, 0.0, align_enable=True)
            self._set_state(S_RECOVERY, "收到急停信号，中止自动出梯并安全停车")

    def _publish_floor_switch(self, floor_id: str, dz_m: Optional[float] = None) -> None:
        fcfg = self.floors.get(floor_id, {})
        _, ecfg = self._get_elevator_cfg(floor_id)
        payload = {
            "floor_id": floor_id,
            "floor_index": fcfg.get("floor_index"),
            "elevation_m": fcfg.get("elevation_m", 0.0),
            "map_pcd": self._floor_asset_path(floor_id, "map_pcd"),
            "tomogram": self._floor_asset_path(floor_id, "tomogram"),
            "occupancy_yaml": self._floor_asset_path(floor_id, "occupancy_yaml"),
            "map_image": self._floor_asset_path(floor_id, "map_image", "map.png"),
            "map_meta": self._floor_asset_path(floor_id, "map_meta", "map_meta.json"),
            "points_file": self._floor_asset_path(floor_id, "points_file", "points.json"),
            "cabin_exit_prior_xyzyaw": ecfg.get("cabin_exit_prior_xyzyaw"),
            "dz_m": None if dz_m is None else round(dz_m, 3),
            "t": round(time.time(), 3),
        }
        m = String()
        m.data = json.dumps(payload, ensure_ascii=False)
        self.pub_floor_switch.publish(m)
        self.get_logger().info("[FSM] published floor_switch -> %s" % floor_id)

    def _publish_initial_pose(self, x: float, y: float, z: float, yaw_rad: float) -> bool:
        with self._lock:
            stamp = self.latest_cloud_stamp
        if stamp is None:
            self.get_logger().warn(
                "[FSM] refusing to publish /initialpose: latest_cloud_stamp is None "
                "(Unix clock would trigger kPredatesInitialPose)"
            )
            return False
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = self.global_frame
        # 严格复用最新点云的开机相对时间戳，防止 lidar_localization_node 丢帧！
        msg.header.stamp = stamp
        msg.pose.pose.position.x = float(x)
        msg.pose.pose.position.y = float(y)
        msg.pose.pose.position.z = float(z)
        msg.pose.pose.orientation.x = 0.0
        msg.pose.pose.orientation.y = 0.0
        msg.pose.pose.orientation.z = math.sin(yaw_rad * 0.5)
        msg.pose.pose.orientation.w = math.cos(yaw_rad * 0.5)
        self.pub_initialpose.publish(msg)
        return True

    def _lookup_base_to_lidar(self, frame_id: str, stamp) -> Tuple[np.ndarray, np.ndarray]:
        for when in (stamp, rclpy.time.Time()):
            try:
                tf = self.tf_buffer.lookup_transform(self.base_frame, frame_id, when)
                q = tf.transform.rotation
                t = tf.transform.translation
                return quat_to_matrix(q.x, q.y, q.z, q.w), np.array([t.x, t.y, t.z], dtype=np.float64)
            except Exception:
                continue
        return DEFAULT_R_BL, DEFAULT_T_BL

    # ---------------- ROS 回调 ----------------

    def on_imu(self, msg: Imu) -> None:
        t_sec = stamp_to_sec(msg.header.stamp)
        acc = np.array([
            msg.linear_acceleration.x,
            msg.linear_acceleration.y,
            msg.linear_acceleration.z,
        ], dtype=np.float64)
        gyro = np.array([
            msg.angular_velocity.x,
            msg.angular_velocity.y,
            msg.angular_velocity.z,
        ], dtype=np.float64)
        self.zupt.add_imu(t_sec, acc, gyro)

    def on_pose(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        roll, pitch, yaw = rpy_of(msg.pose.pose.orientation)
        pose = {
            "x": float(p.x),
            "y": float(p.y),
            "z": float(p.z),
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
            "t": time.time(),
        }
        with self._lock:
            self.latest_pose = pose
            st = self.fsm_state
            fl = self.current_floor
            manual_active = self._manual_override_gen is not None

        if not self.enabled or manual_active:
            return

        # S0 <-> S1 电子围栏检测（仅 auto_entry_enabled=True 时允许自动进梯）
        if st in (S0_NORMAL_NAV, S1_APPROACHING_ELEVATOR) and fl in self.floors:
            eid, ecfg = self._get_elevator_cfg(fl)
            wait = ecfg.get("wait_pose_xyyaw")
            cabin = ecfg.get("cabin_exit_prior_xyzyaw")
            fence_r = float(ecfg.get("fence_radius_m", 3.5))
            if wait and len(wait) >= 2:
                d_wait = math.hypot(pose["x"] - float(wait[0]), pose["y"] - float(wait[1]))
                if self.auto_entry_enabled and st == S0_NORMAL_NAV and d_wait < fence_r:
                    self.active_elevator = eid
                    self._set_state(S1_APPROACHING_ELEVATOR, "进入 %s 电梯口围栏 (%.2f m)" % (fl, d_wait))
                elif st == S1_APPROACHING_ELEVATOR and d_wait > fence_r + 1.0:
                    self._set_state(S0_NORMAL_NAV, "离开电梯口围栏，恢复正常导航")
            if self.auto_entry_enabled and st == S1_APPROACHING_ELEVATOR and cabin and len(cabin) >= 2:
                d_cab = math.hypot(pose["x"] - float(cabin[0]), pose["y"] - float(cabin[1]))
                if d_cab < 1.1:
                    self._set_state(S2_ENTERING_CABIN, "进入 %s 电梯轿厢区域" % fl)

        elif st == S2_ENTERING_CABIN and fl in self.floors:
            _, ecfg = self._get_elevator_cfg(fl)
            cabin = ecfg.get("cabin_exit_prior_xyzyaw")
            if cabin and len(cabin) >= 2:
                d_cab = math.hypot(pose["x"] - float(cabin[0]), pose["y"] - float(cabin[1]))
                if d_cab > 2.2:
                    self._set_state(S0_NORMAL_NAV, "未关门退出轿厢，回到正常导航")

    def on_alignment_status(self, msg: DiagnosticArray) -> None:
        if not msg.status:
            return
        st = msg.status[0]
        lvl = st.level
        if isinstance(lvl, (bytes, bytearray)):
            level = int.from_bytes(lvl, "little")
        elif isinstance(lvl, str):
            level = ord(lvl) if len(lvl) == 1 else int(lvl)
        else:
            level = int(lvl)
        vals = {kv.key: kv.value for kv in st.values}
        fitness = None
        if "fitness_score" in vals:
            try:
                fitness = float(vals["fitness_score"])
            except (TypeError, ValueError):
                fitness = None
        rejected = 0
        if "consecutive_rejected_updates" in vals:
            try:
                rejected = int(float(vals["consecutive_rejected_updates"]))
            except (TypeError, ValueError):
                rejected = 0

        now_wall = time.time()
        with self._lock:
            self.align_level = level
            self.align_fitness = fitness
            self.align_rejected = rejected
            self.align_wall_t = now_wall
            cur_state = self.fsm_state
            pose = self.latest_pose
            align_ok = (
                level == 0
                and rejected == 0
                and fitness is not None
                and math.isfinite(fitness)
                and fitness < self.max_fitness
            )
            if cur_state == S5_EXITING_AND_VERIFY:
                if align_ok:
                    self._verify_ok_streak += 1
                    self._verify_bad_streak = 0
                else:
                    self._verify_ok_streak = 0
                    self._verify_bad_streak += 1
            elif cur_state in (S5_STATIONARY_RELOC, S_RECOVERY):
                pose_ok = (
                    pose is not None
                    and (now_wall - pose["t"]) <= 2.5
                    and abs(math.degrees(pose["roll"])) < self.max_roll_pitch_deg
                    and abs(math.degrees(pose["pitch"])) < self.max_roll_pitch_deg
                )
                if align_ok and pose_ok:
                    self._verify_ok_streak += 1
                    self._verify_bad_streak = 0
                else:
                    self._verify_ok_streak = 0
                    self._verify_bad_streak += 1

    def on_cloud(self, msg: PointCloud2) -> None:
        now_wall = time.time()
        with self._lock:
            self.latest_cloud_stamp = msg.header.stamp
            self.latest_cloud_wall = now_wall
        if not self.enabled:
            return

        t_sec = stamp_to_sec(msg.header.stamp)
        xyz = extract_xyz_from_pc2(msg)
        frame = msg.header.frame_id or "hesai_lidar"
        R_bl, t_bl = self._lookup_base_to_lidar(frame, msg.header.stamp)
        obs = self.detector.update(t_sec, xyz, R_bl=R_bl, t_bl=t_bl)

        with self._lock:
            self.last_obs_summary = {
                "r_p95": round(obs.r_p95, 2),
                "r_max": round(obs.r_max, 2),
                "far_ratio": round(obs.far_ratio, 3),
                "cabin_sec": round(obs.cabin_closed_sec, 2),
                "open_sec": round(obs.door_open_sec, 2),
            }
            st = self.fsm_state
            in_cooldown = now_wall < self._exit_cooldown_until_wall
            manual_active = self._manual_override_gen is not None

        if manual_active:
            return

        # 关门进入 S3（仅 auto_entry_enabled=True 时允许自动进梯）
        if st in (S1_APPROACHING_ELEVATOR, S2_ENTERING_CABIN) and obs.in_cabin_confirmed:
            if self.auto_entry_enabled:
                self._enter_transit("检测到连续封闭轿厢 (p95=%.2fm)，进入乘梯隔离态" % obs.r_p95)
        elif st == S0_NORMAL_NAV:
            if (not self.auto_entry_enabled) or (self.allow_direct_cabin_entry and in_cooldown):
                # 自动进梯关闭或刚退出 S5/S_RECOVERY 的冷却期内不立即回弹 S3，清零封闭计时防误触发
                self.detector.reset_cabin_timer()
            elif (
                self.auto_entry_enabled
                and self.allow_direct_cabin_entry
                and obs.cabin_closed_sec >= max(2.0, self.detector.cabin_confirm_sec + 0.5)
            ):
                self._enter_transit("直接检测到连续封闭轿厢 (p95=%.2fm)，进入乘梯隔离态" % obs.r_p95)

        # 乘梯期间检测到停稳开门 -> S4
        elif st == S3_IN_ELEVATOR_TRANSIT:
            if obs.door_open_confirmed and self.zupt.is_elevator_stopped():
                self._trigger_door_open_reloc(obs)

        # S4 期间若电梯中途门又关上 -> 回到 S3
        elif st == S4_DOOR_OPEN_RELOCALIZING:
            if obs.in_cabin_confirmed:
                with self._lock:
                    if self.fsm_state != S4_DOOR_OPEN_RELOCALIZING or self._manual_override_gen is not None:
                        return
                    self._abort_reloc = True
                    self._worker_gen += 1
                self._enter_transit("开门裁决期间轿厢门重新关闭，返回乘梯态")

        # S5_AUTO_EXITING：局部 3D-LiDAR 反应式避障自主出梯
        elif st == S5_AUTO_EXITING:
            if self.estop:
                self._publish_exit_cmd(0.0, 0.0, 0.0, align_enable=True)
                self._set_state(S_RECOVERY, "急停中止自动出梯，已安全停车")
                return
            cmd = self.exit_nav.step(
                t_sec, xyz, is_cabin_frame=obs.is_cabin_frame, R_bl=R_bl, t_bl=t_bl
            )
            with self._lock:
                self.last_exit_summary = {
                    "status": cmd.status,
                    "traveled_m": round(cmd.traveled_m, 2),
                    "front_clear_m": round(cmd.front_clear_m, 2),
                    "left_clear_m": round(cmd.left_clear_m, 2),
                    "right_clear_m": round(cmd.right_clear_m, 2),
                    "vx": round(cmd.vx, 2),
                    "vy": round(cmd.vy, 2),
                    "wz": round(cmd.wz, 2),
                }
                needs_g2 = self._exit_needs_g2
                align_ok = (
                    self.align_level == 0
                    and self.align_rejected == 0
                    and self.align_fitness is not None
                    and math.isfinite(self.align_fitness)
                    and self.align_fitness < self.max_fitness
                    and (now_wall - self.align_wall_t) <= 2.5
                )
                pose = self.latest_pose
                pose_ok = (
                    pose is not None
                    and (now_wall - pose["t"]) <= 2.5
                    and abs(math.degrees(pose["roll"])) < self.max_roll_pitch_deg
                    and abs(math.degrees(pose["pitch"])) < self.max_roll_pitch_deg
                )
            self._publish_exit_cmd(cmd.vx, cmd.vy, cmd.wz, align_enable=True)
            if cmd.status == "DOOR_RECLOSED":
                self._publish_exit_cmd(0.0, 0.0, 0.0, align_enable=True)
                self._enter_transit("出梯期间检测到门重新关闭，急停返回乘梯态")
            elif cmd.status == "TIMEOUT":
                self._publish_exit_cmd(0.0, 0.0, 0.0, align_enable=True)
                self._set_state(S_RECOVERY, "自动出梯避障超时（%.2fm），已安全停车" % cmd.traveled_m)
            elif cmd.status == "EXIT_DONE":
                self._publish_exit_cmd(0.0, 0.0, 0.0, align_enable=True)
                if (not needs_g2) and align_ok and pose_ok:
                    self._set_state(
                        S5_EXITING_AND_VERIFY,
                        "已避障出梯（%.2fm，%s），定位持续健康，验证后恢复导航" % (cmd.traveled_m, cmd.reason),
                    )
                else:
                    with self._lock:
                        self._g2_req_sent = False
                    self._set_state(
                        S5_STATIONARY_RELOC,
                        "已避障出梯（%.2fm，%s），原地停稳触发静止 G2 重定位" % (cmd.traveled_m, cmd.reason),
                    )

    def on_manual_floor(self, msg: String) -> None:
        raw = (msg.data or "").strip()
        if not raw:
            return
        if not self.enabled:
            self.get_logger().warn("manual_floor ignored: FSM is disabled (enabled=false)")
            return
        floor_id = raw
        use_prior = True
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                floor_id = str(obj.get("floor_id", "")).strip()
                use_prior = bool(obj.get("use_prior", True))
        except Exception:
            pass

        if floor_id not in self.floors:
            self.get_logger().warn("manual_floor ignored: unknown floor '%s'" % floor_id)
            return

        with self._lock:
            was_exiting = self.fsm_state in (S5_AUTO_EXITING, S5_STATIONARY_RELOC)
            self._abort_reloc = True
            self._worker_gen += 1
            gen = self._worker_gen
            self._manual_override_gen = gen
        if was_exiting:
            self._publish_exit_cmd(0.0, 0.0, 0.0, align_enable=True)
        self.zupt.abort_transit()
        self.detector.reset()
        self._set_state(S_RECOVERY, "人工切层至 %s，正在切换地图..." % floor_id, expected_gen=gen)
        self.get_logger().info("[FSM] manual floor switch -> %s (use_prior=%s)" % (floor_id, use_prior))
        threading.Thread(
            target=self._apply_floor_worker,
            args=(floor_id, use_prior, "人工切层至 %s" % floor_id, gen, True),
            daemon=True,
        ).start()

    # ---------------- 核心迁移逻辑 ----------------

    def _is_worker_stale(self, gen: int) -> bool:
        with self._lock:
            return gen != self._worker_gen

    def _sleep_interruptible(self, sec: float, gen: Optional[int], check_abort: bool = False) -> bool:
        if sec <= 0.0:
            return True
        deadline = time.time() + sec
        while time.time() < deadline:
            if gen is not None and (self._is_worker_stale(gen) or (check_abort and self._abort_reloc)):
                return False
            time.sleep(min(0.05, max(0.0, deadline - time.time())))
        return True

    def _enter_transit(self, reason: str) -> None:
        with self._lock:
            if self._manual_override_gen is not None:
                return
        self.detector.reset_open_timer()
        self.zupt.start_transit(include_pre_sec=2.0)
        self._set_state(S3_IN_ELEVATOR_TRANSIT, reason)

    def _trigger_door_open_reloc(self, obs) -> None:
        with self._lock:
            if self.fsm_state != S3_IN_ELEVATOR_TRANSIT or self._manual_override_gen is not None:
                return
            if self._reloc_thread_busy:
                return
            self._worker_gen += 1
            gen = self._worker_gen
            self._reloc_worker_gen = gen
            self._reloc_thread_busy = True
            self._abort_reloc = False
        res = self.zupt.finalize_transit()
        with self._lock:
            self.last_dz_m = res.dz_m
            self.last_dyaw_deg = res.dyaw_deg

        if not self._set_state(
            S4_DOOR_OPEN_RELOCALIZING,
            "检测到开门 (p95=%.2fm)，ZUPT 估算 ΔZ=%+.2fm，开始多楼层先验裁决" % (obs.r_p95, res.dz_m),
            expected_gen=gen,
        ):
            with self._lock:
                if self._reloc_worker_gen == gen:
                    self._reloc_thread_busy = False
            return
        threading.Thread(target=self._reloc_candidates_worker, args=(res, gen), daemon=True).start()

    def _pose_is_healthy(
        self,
        prior_xyzyaw: Optional[List[float]],
        after_wall: float,
    ) -> Tuple[bool, float]:
        with self._lock:
            pose = self.latest_pose
            fit = self.align_fitness
            rej = self.align_rejected
            lvl = self.align_level
            at = self.align_wall_t

        if pose is None or pose["t"] <= after_wall + 0.25:
            return False, float("inf")
        if abs(math.degrees(pose["roll"])) >= self.max_roll_pitch_deg:
            return False, float("inf")
        if abs(math.degrees(pose["pitch"])) >= self.max_roll_pitch_deg:
            return False, float("inf")
        if prior_xyzyaw and len(prior_xyzyaw) >= 4:
            dist = math.hypot(pose["x"] - float(prior_xyzyaw[0]), pose["y"] - float(prior_xyzyaw[1]))
            dyaw = abs(wrap_deg(math.degrees(pose["yaw"]) - math.degrees(float(prior_xyzyaw[3]))))
            if dist >= self.max_pos_err_m or dyaw >= self.max_yaw_err_deg:
                return False, float("inf")
        if at <= after_wall or time.time() - at > 2.5 or fit is None or not math.isfinite(fit):
            return False, float("inf")
        if lvl >= 2 or rej >= 3 or fit >= self.max_fitness:
            return False, fit
        return True, fit

    def _switch_localizer_pcd(self, pcd_path: str, gen: Optional[int] = None, check_abort: bool = False) -> bool:
        if not pcd_path or not os.path.isfile(pcd_path):
            self.get_logger().warn("candidate map_pcd missing: %s" % pcd_path)
            return False
        if gen is not None and (self._is_worker_stale(gen) or (check_abort and self._abort_reloc)):
            return False
        with self._lock:
            changed = pcd_path != self.loaded_map_pcd
            if changed:
                self.loaded_map_pcd = pcd_path
        if changed:
            m = String()
            m.data = pcd_path
            self.pub_map_switch.publish(m)
            if not self._sleep_interruptible(self.map_switch_settle_sec, gen, check_abort=check_abort):
                return False
        return True

    def _reloc_candidates_worker(self, res, gen: int = 0) -> None:
        try:
            with self._worker_lock:
                if self._is_worker_stale(gen) or self._abort_reloc:
                    return
                with self._lock:
                    cur_floor = self.current_floor
                candidates = rank_candidate_floors(
                    current_floor_id=cur_floor,
                    dz_m=res.dz_m,
                    saw_motion=res.saw_motion,
                    floors=self.floors,
                    max_err_m=self.zupt_max_floor_err_m,
                )
                self.get_logger().info(
                    "[S4] ZUPT dz=%+.2fm dyaw=%+.1fdeg saw_motion=%s -> candidates=%s"
                    % (res.dz_m, res.dyaw_deg, res.saw_motion, candidates)
                )

                best_floor = candidates[0][0] if candidates else None
                is_cross_floor = (
                    best_floor is not None
                    and best_floor != cur_floor
                    and abs(res.dz_m) >= self.min_floor_change_dz_m
                )

                # 直接出梯 + 厅内静止 G2 模式（跳过轿厢先验）
                if self.auto_exit_enabled and is_cross_floor and self.exit_mode == "exit_then_g2":
                    pcd_path = self._floor_asset_path(best_floor, "map_pcd")
                    if pcd_path and os.path.isfile(pcd_path):
                        if not self._switch_localizer_pcd(pcd_path, gen=gen, check_abort=True):
                            return
                    if self._is_worker_stale(gen) or self._abort_reloc:
                        return
                    self.exit_nav.reset()
                    with self._lock:
                        self._exit_needs_g2 = True
                        self._g2_req_sent = False
                    self._commit_floor_transition(
                        best_floor,
                        dz_m=res.dz_m,
                        msg="切层 %s（ΔZ=%+.2fm），开始避障自动出梯并静止 G2 重定位" % (best_floor, res.dz_m),
                        expected_gen=gen,
                        next_state=S5_AUTO_EXITING,
                    )
                    return

                winner_floor = None
                winner_fit = float("inf")
                missing_cloud_stamp = False

                for fid, elev_err in candidates:
                    if self._is_worker_stale(gen) or self._abort_reloc:
                        return
                    pcd_path = self._floor_asset_path(fid, "map_pcd")
                    if not self._switch_localizer_pcd(pcd_path, gen=gen, check_abort=True):
                        if self._is_worker_stale(gen) or self._abort_reloc:
                            return
                        continue
                    _, ecfg = self._get_elevator_cfg(fid)
                    prior = ecfg.get("cabin_exit_prior_xyzyaw")
                    if not prior or len(prior) < 4:
                        self.get_logger().warn("floor %s missing cabin_exit_prior_xyzyaw" % fid)
                        continue

                    for yaw_off_deg in self.yaw_search_offsets:
                        if self._is_worker_stale(gen) or self._abort_reloc:
                            return
                        test_yaw = float(prior[3]) + math.radians(yaw_off_deg)
                        t_pub = time.time()
                        if not self._publish_initial_pose(
                            float(prior[0]), float(prior[1]), float(prior[2]), test_yaw
                        ):
                            missing_cloud_stamp = True
                            break

                        deadline = t_pub + self.candidate_eval_sec
                        ok, fit = False, float("inf")
                        while time.time() < deadline:
                            if self._is_worker_stale(gen) or self._abort_reloc:
                                return
                            time.sleep(0.1)
                            ok, fit = self._pose_is_healthy(
                                [prior[0], prior[1], prior[2], test_yaw], after_wall=t_pub
                            )
                            if ok:
                                break
                        if ok:
                            winner_floor = fid
                            winner_fit = fit
                            self.get_logger().info(
                                "[S4] candidate %s converged! fitness=%.5f elev_err=%.2fm"
                                % (fid, fit, elev_err)
                            )
                            break

                    if winner_floor is not None or missing_cloud_stamp:
                        break

                if self._is_worker_stale(gen) or self._abort_reloc:
                    return

                if winner_floor is not None:
                    if self.auto_exit_enabled and is_cross_floor:
                        self.exit_nav.reset()
                        with self._lock:
                            self._exit_needs_g2 = False
                            self._g2_req_sent = False
                        self._commit_floor_transition(
                            winner_floor,
                            dz_m=res.dz_m,
                            msg="先验收敛 %s（ΔZ=%+.2fm, fitness=%.4f），开始避障自动出梯"
                            % (winner_floor, res.dz_m, winner_fit),
                            expected_gen=gen,
                            next_state=S5_AUTO_EXITING,
                        )
                    else:
                        self._commit_floor_transition(
                            winner_floor,
                            dz_m=res.dz_m,
                            msg="切层成功：%s（ΔZ=%+.2fm, fitness=%.4f），等待出梯验证"
                            % (winner_floor, res.dz_m, winner_fit),
                            expected_gen=gen,
                        )
                elif missing_cloud_stamp:
                    self._set_state(
                        S_RECOVERY,
                        "未收到点云时间戳，无法发布重定位先验，进入安全恢复态",
                        expected_gen=gen if gen != 0 else None,
                    )
                elif self.auto_exit_enabled and is_cross_floor:
                    # 兜底稳路径：轿厢先验未收敛（人遮挡/停偏/未标定），切目标层后直接避障出梯 + 厅内静止 G2
                    pcd_path = self._floor_asset_path(best_floor, "map_pcd")
                    if pcd_path and os.path.isfile(pcd_path):
                        if not self._switch_localizer_pcd(pcd_path, gen=gen, check_abort=True):
                            return
                    if self._is_worker_stale(gen) or self._abort_reloc:
                        return
                    self.exit_nav.reset()
                    with self._lock:
                        self._exit_needs_g2 = True
                        self._g2_req_sent = False
                    self._commit_floor_transition(
                        best_floor,
                        dz_m=res.dz_m,
                        msg="先验未收敛，切层 %s（ΔZ=%+.2fm），开始避障自动出梯并静止 G2 重定位"
                        % (best_floor, res.dz_m),
                        expected_gen=gen,
                        next_state=S5_AUTO_EXITING,
                    )
                else:
                    self._set_state(
                        S_RECOVERY,
                        "开门重定位未收敛（ΔZ=%+.2fm，候选 %s），请人工选层或低速微移"
                        % (res.dz_m, [c[0] for c in candidates]),
                        expected_gen=gen if gen != 0 else None,
                    )
        finally:
            with self._lock:
                if self._reloc_worker_gen == gen or gen == 0:
                    self._reloc_thread_busy = False

    def _apply_floor_worker(
        self, floor_id: str, use_prior: bool, reason: str, gen: int = 0, is_manual: bool = False
    ) -> None:
        try:
            with self._worker_lock:
                if gen != 0 and self._is_worker_stale(gen):
                    return
                pcd_path = self._floor_asset_path(floor_id, "map_pcd")
                if pcd_path and os.path.isfile(pcd_path):
                    if not self._switch_localizer_pcd(pcd_path, gen=gen if gen != 0 else None, check_abort=False):
                        if gen != 0 and self._is_worker_stale(gen):
                            return
                if gen != 0 and self._is_worker_stale(gen):
                    return
                if use_prior:
                    _, ecfg = self._get_elevator_cfg(floor_id)
                    prior = ecfg.get("cabin_exit_prior_xyzyaw")
                    if prior and len(prior) >= 4:
                        self._publish_initial_pose(float(prior[0]), float(prior[1]), float(prior[2]), float(prior[3]))
                if gen != 0 and self._is_worker_stale(gen):
                    return
                self.detector.reset()
                self._commit_floor_transition(
                    floor_id,
                    dz_m=None,
                    msg=reason,
                    expected_gen=gen if gen != 0 else None,
                )
        finally:
            if is_manual:
                with self._lock:
                    if self._manual_override_gen == gen:
                        self._manual_override_gen = None

    def _commit_floor_transition(
        self,
        floor_id: str,
        dz_m: Optional[float],
        msg: str,
        expected_gen: Optional[int] = None,
        next_state: str = S5_EXITING_AND_VERIFY,
    ) -> bool:
        with self._lock:
            if expected_gen is not None and self._worker_gen != expected_gen:
                return False
            self.current_floor = floor_id
            self._verify_ok_streak = 0
            self._verify_bad_streak = 0
            _, ecfg = self._get_elevator_cfg(floor_id)
            prior = ecfg.get("cabin_exit_prior_xyzyaw")
            self._active_cabin_prior_xy = (
                (float(prior[0]), float(prior[1])) if prior and len(prior) >= 2 else None
            )
        self._publish_floor_switch(floor_id, dz_m=dz_m)
        self._set_state(next_state, msg)
        return True

    def _find_floor_by_map_pcd(self, pcd_path: str) -> Optional[str]:
        if not pcd_path:
            return None
        for fid in self.floors:
            if self._floor_asset_path(fid, "map_pcd") == pcd_path:
                return fid
        return None

    def on_tick(self) -> None:
        with self._lock:
            st = self.fsm_state
            elapsed = time.time() - self.state_enter_wall
            pose = self.latest_pose
            ok_streak = self._verify_ok_streak
            bad_streak = self._verify_bad_streak
            prior_xy = self._active_cabin_prior_xy
            cur_floor = self.current_floor
            loaded_pcd = self.loaded_map_pcd
            manual_active = self._manual_override_gen is not None

        if self.enabled:
            if st == S3_IN_ELEVATOR_TRANSIT and elapsed > self.transit_timeout_sec:
                self.zupt.abort_transit()
                self._set_state(S_RECOVERY, "乘梯超时 (>%.0fs)，进入安全恢复态" % self.transit_timeout_sec)

            elif st == S5_AUTO_EXITING:
                if self.estop:
                    self._publish_exit_cmd(0.0, 0.0, 0.0, align_enable=True)
                    self._set_state(S_RECOVERY, "收到急停，中止自动出梯")
                elif self.latest_cloud_wall > 0.0 and (time.time() - self.latest_cloud_wall) > 1.0:
                    self._publish_exit_cmd(0.0, 0.0, 0.0, align_enable=True)

            elif st == S5_STATIONARY_RELOC:
                self._publish_exit_cmd(0.0, 0.0, 0.0, align_enable=True)
                if self.estop:
                    self._set_state(S_RECOVERY, "静止重定位期间收到急停，进入安全恢复态")
                elif ok_streak >= self.verify_consecutive_frames:
                    self.detector.reset()
                    with self._lock:
                        self._exit_cooldown_until_wall = time.time() + self.post_exit_cooldown_sec
                    self._set_state(S0_NORMAL_NAV, "出梯静止 G2 重定位成功，%s 恢复正常导航" % cur_floor)
                elif elapsed > self.g2_reloc_timeout_sec:
                    self._set_state(
                        S_RECOVERY,
                        "出梯静止 G2 重定位超时 (>%.0fs)，进入安全恢复态" % self.g2_reloc_timeout_sec,
                    )
                elif elapsed >= self.stationary_settle_sec:
                    send_req = False
                    with self._lock:
                        if not self._g2_req_sent:
                            self._g2_req_sent = True
                            send_req = True
                    if send_req:
                        self._publish_request_relocalize(cur_floor, "post_exit_stationary_g2")

            elif st == S5_EXITING_AND_VERIFY:
                cleared = False
                if pose is not None and prior_xy is not None:
                    d_clear = math.hypot(pose["x"] - prior_xy[0], pose["y"] - prior_xy[1])
                    cleared = d_clear >= self.exit_clear_distance_m
                if bad_streak >= 10:
                    self._set_state(S_RECOVERY, "出梯验证期间定位连续异常，进入安全恢复态")
                elif ok_streak >= self.verify_consecutive_frames and (cleared or elapsed >= 4.0):
                    self.detector.reset()
                    with self._lock:
                        self._exit_cooldown_until_wall = time.time() + self.post_exit_cooldown_sec
                    self._set_state(S0_NORMAL_NAV, "出梯验证通过，%s 恢复正常导航" % cur_floor)

            elif st == S_RECOVERY and not manual_active:
                if ok_streak >= self.verify_consecutive_frames:
                    expected_pcd = self._floor_asset_path(cur_floor, "map_pcd")
                    if (not expected_pcd) or (loaded_pcd == expected_pcd):
                        self.detector.reset()
                        with self._lock:
                            self._worker_gen += 1
                            self._exit_cooldown_until_wall = time.time() + self.post_exit_cooldown_sec
                        self._set_state(S0_NORMAL_NAV, "定位恢复健康，%s 自动退出恢复态" % cur_floor)
                    else:
                        matched_fid = self._find_floor_by_map_pcd(loaded_pcd)
                        if matched_fid is not None:
                            self.detector.reset()
                            with self._lock:
                                self._worker_gen += 1
                            self._commit_floor_transition(
                                matched_fid,
                                dz_m=self.last_dz_m,
                                msg="恢复态匹配已加载地图 %s，同步切层" % matched_fid,
                            )
                            with self._lock:
                                self._exit_cooldown_until_wall = time.time() + self.post_exit_cooldown_sec
                            self._set_state(
                                S0_NORMAL_NAV,
                                "恢复态自动确认楼层 %s，恢复正常导航" % matched_fid,
                            )
                        elif os.path.isfile(expected_pcd):
                            with self._lock:
                                self._verify_ok_streak = 0
                                self._verify_bad_streak = 0
                                self._worker_gen += 1
                                gen = self._worker_gen
                            threading.Thread(
                                target=self._apply_floor_worker,
                                args=(cur_floor, False, "恢复态切回 %s 地图等待验证" % cur_floor, gen),
                                daemon=True,
                            ).start()
                        else:
                            self.detector.reset()
                            with self._lock:
                                self._worker_gen += 1
                                self._exit_cooldown_until_wall = time.time() + self.post_exit_cooldown_sec
                            self._set_state(S0_NORMAL_NAV, "定位恢复健康，%s 自动退出恢复态" % cur_floor)

        self._publish_state()


def main():
    rclpy.init()
    node = ElevatorFsmNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
