#!/usr/bin/env python3
"""ROS 2 Humble adapter inside as2_slam container bridging host accompaniment -> real SCAN-Planner.

Zero modifications to original PCT-SCAN-ROS2 or as2_nav source code:
- Runs isolated under ROS 2 namespace /follow_scan (--ros-args -r __ns:=/follow_scan) with relative topics.
- Receives GoalPoseCmd + robot_pose + owner_xy + active/dry_run/estop from host follow_service (UDP 9995).
- Subscribes optionally to global /body_pose (nav_msgs/msg/Odometry from lidar_localization_ros2):
  * When fresh (<= 0.50 s), aligns T_map_odom = T_map_base @ inv(T_odom_base), publishes /follow_scan/body_pose
    in global map frame, and transforms incoming UDP 9995 goals & LiDAR cloud into map frame.
  * When absent/stale (> 0.50 s), falls back automatically to sportmodestate local odometry.
- When active=false or /tmp/as2_motion_lease.json is held by NAV, stops publishing cloud_world & goals (0% idle overhead)
  and NEVER sends (0, 0, 0) over UDP 9998.
"""

from __future__ import annotations

import json
import math
import os
import signal
import socket
import struct
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import rclpy
    from geometry_msgs.msg import PoseStamped, Twist
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import PointCloud2, PointField

    _HAS_ROS2 = True
except ImportError:  # pragma: no cover - allows importing pure helpers on non-ROS hosts
    rclpy = None  # type: ignore[assignment]
    PoseStamped = Any  # type: ignore[misc,assignment]
    Twist = Any  # type: ignore[misc,assignment]
    Odometry = Any  # type: ignore[misc,assignment]
    PointCloud2 = Any  # type: ignore[misc,assignment]
    PointField = Any  # type: ignore[misc,assignment]
    qos_profile_sensor_data = None
    _HAS_ROS2 = False

    class Node:  # type: ignore[no-redef]
        pass

# Measured static extrinsic: base_link <- hesai_lidar
T_LIDAR = np.array([0.283, 0.0, 0.078], dtype=np.float32)
Q_LIDAR_XYZW = np.array([0.508508, 0.555133, 0.444604, 0.485360], dtype=np.float64)
DEFAULT_LEASE_PATH = "/tmp/as2_motion_lease.json"
GLOBAL_BODY_POSE_TIMEOUT_S = 0.50


def _quat_to_rot(q):
    q = q / np.linalg.norm(q)
    qx, qy, qz, qw = q
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float32,
    )


R_LIDAR_TO_BASE = _quat_to_rot(Q_LIDAR_XYZW)
SPORT_PACK = struct.Struct("<fff?3x")


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _yaw_from_quat_xyzw(qx: float, qy: float, qz: float, qw: float) -> float:
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def read_active_lease_owner(lease_path: Optional[str] = None, now_wall: Optional[float] = None) -> Optional[str]:
    """Read active motion lease owner (read-only); returns None if missing/idle/expired."""
    path = lease_path or os.environ.get("AS2_MOTION_LEASE_PATH", DEFAULT_LEASE_PATH)
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return None
        owner = str(data.get("owner", "") or "").strip()
        exp = float(data.get("expires_at", 0.0))
    except Exception:
        return None
    t = time.time() if now_wall is None else float(now_wall)
    if owner and owner != "IDLE" and exp > t:
        return owner
    return None


def compute_se2_map_odom(
    map_base: Tuple[float, float, float, float],
    odom_base: Tuple[float, float, float],
) -> Tuple[float, float, float, float]:
    """Compute T_map_odom = T_map_base @ inv(T_odom_base) as (tx, ty, dyaw, map_z)."""
    mx, my, mz, myaw = map_base
    ox, oy, oyaw = odom_base
    dyaw = _wrap(float(myaw) - float(oyaw))
    c, s = math.cos(dyaw), math.sin(dyaw)
    tx = float(mx) - (c * float(ox) - s * float(oy))
    ty = float(my) - (s * float(ox) + c * float(oy))
    return (tx, ty, dyaw, float(mz))


def apply_se2_point(
    t_map_odom: Tuple[float, float, float, float],
    x: float,
    y: float,
    yaw: Optional[float] = None,
) -> Tuple[float, float, float]:
    """Transform (x, y, yaw) from odom frame into map frame via T_map_odom."""
    tx, ty, dyaw, _ = t_map_odom
    c, s = math.cos(dyaw), math.sin(dyaw)
    mx = tx + c * float(x) - s * float(y)
    my = ty + s * float(x) + c * float(y)
    myaw = _wrap(float(yaw) + dyaw) if yaw is not None else 0.0
    return (mx, my, myaw)


def parse_host_packet(
    latest: Any,
    default_limits: Tuple[float, float, float] = (0.40, 0.20, 0.60),
) -> Dict[str, Any]:
    """Parse and normalize one UDP 9995 JSON packet from host follow_service."""
    if not isinstance(latest, dict):
        raise ValueError("host packet must be a JSON object")

    r_raw = latest.get("robot")
    if r_raw is None:
        r: Dict[str, Any] = {}
    elif isinstance(r_raw, dict):
        r = r_raw
    else:
        raise ValueError("robot field must be a JSON object")
    robot = (
        float(r.get("x", 0.0)),
        float(r.get("y", 0.0)),
        float(r.get("yaw", 0.0)),
        float(r.get("vx", 0.0)),
        float(r.get("vy", 0.0)),
        float(r.get("wz", 0.0)),
    )

    oxy = latest.get("owner_xy")
    if oxy is None:
        owner_xy: Optional[Tuple[float, float]] = None
    elif isinstance(oxy, (list, tuple)) and len(oxy) >= 2:
        owner_xy = (float(oxy[0]), float(oxy[1]))
    else:
        raise ValueError("owner_xy must be a 2-element list or null")

    g = latest.get("goal")
    goal: Optional[Tuple[float, float, float, str]]
    if g is None:
        goal = None
    elif isinstance(g, dict):
        goal = (
            float(g["x"]),
            float(g["y"]),
            float(g["yaw"]),
            str(g.get("yaw_mode") or "TANGENT").upper(),
        )
    else:
        raise ValueError("goal field must be a JSON object or null")

    lim_raw = latest.get("limits")
    if lim_raw is None:
        lim: Dict[str, Any] = {}
    elif isinstance(lim_raw, dict):
        lim = lim_raw
    else:
        raise ValueError("limits field must be a JSON object")
    limits = (
        float(lim.get("max_vx", default_limits[0])),
        float(lim.get("max_vy", default_limits[1])),
        float(lim.get("max_vyaw", default_limits[2])),
    )
    raw_owner = latest.get("control_owner")
    control_owner = str(raw_owner).strip().lower() if raw_owner is not None else "scan_planner"
    if not control_owner:
        control_owner = "scan_planner"
    raw_epoch = latest.get("control_epoch", 0)
    control_epoch = int(raw_epoch) if raw_epoch is not None else 0
    return {
        "active": bool(latest.get("active", False)),
        "dry_run": bool(latest.get("dry_run", True)),
        "estop": bool(latest.get("estop", False)),
        "motion_blocked": bool(latest.get("motion_blocked", False)),
        "control_owner": control_owner,
        "control_epoch": control_epoch,
        "robot": robot,
        "owner_xy": owner_xy,
        "goal": goal,
        "limits": limits,
    }


def smooth_goal_xy(
    prev_xy: Optional[Tuple[float, float]],
    raw_xy: Tuple[float, float],
    alpha: float = 0.70,
    max_step_m: float = 1.20,
) -> Tuple[float, float]:
    """Low-pass filter + jump clamp goal (x, y) to shield SCAN-Planner from 1-frame ghost spikes."""
    rx, ry = float(raw_xy[0]), float(raw_xy[1])
    if prev_xy is None:
        return (rx, ry)
    px, py = float(prev_xy[0]), float(prev_xy[1])
    dx, dy = rx - px, ry - py
    dist = math.hypot(dx, dy)
    if dist > max_step_m and dist > 1e-6:
        scale = max_step_m / dist
        rx = px + dx * scale
        ry = py + dy * scale
    return (px + alpha * (rx - px), py + alpha * (ry - py))


def is_odom_warmed_up(pose_pub_count: int, odom_sub_count: int = 0) -> bool:
    """Gate initial goal publication until /follow_scan/body_pose has warmed up for scan_replan_fsm."""
    return pose_pub_count >= 5 or (pose_pub_count >= 1 and odom_sub_count > 0)


def should_publish_goal(
    *,
    active: bool,
    estop: bool,
    motion_blocked: bool,
    goal: Optional[Tuple[float, float, float, str]],
    robot_xy: Tuple[float, float],
    last_pub_goal: Optional[Tuple[float, float, float]],
    last_pub_goal_t: float,
    now: float,
    odom_warmed: bool,
    scan_stalled: bool = False,
) -> bool:
    """Decide whether to publish move_base_simple/goal responsively without replan thrashing."""
    if (not active) or estop or motion_blocked or (goal is None) or (not odom_warmed):
        return False
    gx, gy, _, _ = goal
    rx, ry = robot_xy
    dist_to_goal = math.hypot(gx - rx, gy - ry)
    if dist_to_goal < 0.30:
        return False
    if last_pub_goal is None:
        return True
    dg = math.hypot(gx - last_pub_goal[0], gy - last_pub_goal[1])
    if dg >= 0.20 and (now - last_pub_goal_t) >= 0.35:
        return True
    if scan_stalled and dist_to_goal >= 0.40 and (now - last_pub_goal_t) >= 0.80:
        return True
    if dist_to_goal >= 0.40 and (now - last_pub_goal_t) >= 1.20:
        return True
    return False


def compute_output_cmd(
    *,
    active: bool,
    dry_run: bool,
    estop: bool,
    motion_blocked: bool,
    host_stale: bool,
    goal: Optional[Tuple[float, float, float, str]],
    robot_xy_yaw: Tuple[float, float, float],
    scan_cmd: Tuple[float, float, float],
    scan_fresh: bool,
    limits: Tuple[float, float, float],
) -> Tuple[float, float, float, bool]:
    """Compute final (vx, vy, wz, estop) command for UDP 9998 with safety & stale-trajectory decoupling."""
    if host_stale or dry_run or (not active) or estop or motion_blocked:
        return (0.0, 0.0, 0.0, bool(estop))

    svx, svy, swz = scan_cmd if scan_fresh else (0.0, 0.0, 0.0)
    if goal is None:
        return (0.0, 0.0, 0.0, False)

    max_vx, max_vy, max_vyaw = limits
    gx, gy, gyaw, ymode_raw = goal
    ymode = str(ymode_raw).upper()
    rx, ry, ryaw = robot_xy_yaw
    dist_to_goal = math.hypot(gx - rx, gy - ry)

    if dist_to_goal < 0.30:
        if ymode == "IN_PLACE_YAW":
            yaw_err = _wrap(gyaw - ryaw)
            if abs(yaw_err) > math.radians(10.0):
                wz = max(-max_vyaw, min(max_vyaw, 1.0 * yaw_err))
            else:
                wz = 0.0
            return (0.0, 0.0, wz, False)
        return (0.0, 0.0, 0.0, False)

    heading_err = _wrap(math.atan2(gy - ry, gx - rx) - ryaw)
    if abs(heading_err) > math.radians(75.0) or (svx < -0.05 and abs(heading_err) > math.radians(15.0)):
        wz = max(-max_vyaw, min(max_vyaw, 1.5 * heading_err))
        return (0.0, 0.0, wz, False)

    vx = max(0.0, min(max_vx, svx))
    vy = max(-max_vy, min(max_vy, svy))
    wz = max(-max_vyaw, min(max_vyaw, swz))
    return (vx, vy, wz, False)


class FollowScanBridge(Node):
    def __init__(self) -> None:
        if not _HAS_ROS2:
            raise RuntimeError("ROS 2 (rclpy) is required to instantiate FollowScanBridge")
        super().__init__("follow_scan_bridge")
        self.goal_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.goal_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.goal_sock.bind(("127.0.0.1", 9995))
        self.goal_sock.setblocking(False)

        self.sport_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sport_addr = ("127.0.0.1", 9998)
        self.lease_path = os.environ.get("AS2_MOTION_LEASE_PATH", DEFAULT_LEASE_PATH)

        # Strictly relative topic names (isolated inside __ns:=/follow_scan)
        self.odom_pub = self.create_publisher(Odometry, "body_pose", qos_profile_sensor_data)
        self.cloud_pub = self.create_publisher(PointCloud2, "cloud_world", qos_profile_sensor_data)
        self.goal_pub = self.create_publisher(PoseStamped, "move_base_simple/goal", 10)

        # Global hardware LiDAR + optional global /body_pose from lidar_localization_ros2
        self.create_subscription(PointCloud2, "/utlidar/cloud_livox_mid360", self.on_cloud, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/body_pose", self.on_global_body_pose, qos_profile_sensor_data)
        self.create_subscription(Twist, "cmd_vel", self.on_cmd_vel, qos_profile_sensor_data)

        # Latest state from host follow_service
        self.host_rx_t = 0.0
        self.control_owner = "none"
        self.control_epoch = 0
        self.active = False
        self.dry_run = True
        self.estop = False
        self.motion_blocked = False
        self.robot = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)  # x, y, yaw, vx, vy, wz (sportmodestate odom)
        self.owner_xy = None
        self.goal = None  # (x, y, yaw, yaw_mode) in odom frame
        self.max_vx = 0.40
        self.max_vy = 0.20
        self.max_vyaw = 0.60

        # Global /body_pose (nav_msgs/msg/Odometry) alignment state
        self.global_pose: Optional[Tuple[float, float, float, float]] = None  # x, y, z, yaw
        self.global_pose_t: float = 0.0
        self.using_global_pose: bool = False
        self.t_map_odom: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

        self.pose_pub_count = 0
        self.last_pub_goal = None
        self.last_pub_goal_t = 0.0
        self.smoothed_goal_xy: Optional[Tuple[float, float]] = None

        self.scan_cmd = (0.0, 0.0, 0.0)
        self.scan_cmd_t = 0.0
        self.scan_zero_since_t: Optional[float] = None
        self.cloud_cnt = 0
        self.cmd_cnt = 0
        self.last_log_t = 0.0

        self.create_timer(0.05, self.on_tick)  # 20 Hz control & UDP poll
        self.get_logger().info("follow_scan_bridge ready (/follow_scan namespace, UDP 9995 -> UDP 9998)")

    def _is_nav_lease_active(self) -> bool:
        return read_active_lease_owner(self.lease_path) == "NAV"

    def _send_sport(self, vx: float, vy: float, wz: float, estop: bool) -> None:
        if (not bool(estop)) and self._is_nav_lease_active():
            return
        try:
            self.sport_sock.sendto(SPORT_PACK.pack(float(vx), float(vy), float(wz), bool(estop)), self.sport_addr)
        except OSError:
            pass

    def close_sockets(self) -> None:
        for sock in (self.goal_sock, self.sport_sock):
            try:
                sock.close()
            except OSError:
                pass

    def on_global_body_pose(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = _yaw_from_quat_xyzw(float(q.x), float(q.y), float(q.z), float(q.w))
        self.global_pose = (float(p.x), float(p.y), float(p.z), float(yaw))
        self.global_pose_t = time.monotonic()

    def _resolve_active_frame(self, now: float) -> Tuple[Tuple[float, float, float, float], Tuple[float, float, float, float], bool]:
        """Return ((rx, ry, rz, ryaw), t_map_odom, using_global_pose)."""
        odom_x, odom_y, odom_yaw, _, _, _ = self.robot
        if self.global_pose is not None and (now - self.global_pose_t) <= GLOBAL_BODY_POSE_TIMEOUT_S:
            t_mo = compute_se2_map_odom(self.global_pose, (odom_x, odom_y, odom_yaw))
            self.t_map_odom = t_mo
            self.using_global_pose = True
            return self.global_pose, t_mo, True
        self.t_map_odom = (0.0, 0.0, 0.0, 0.0)
        self.using_global_pose = False
        return (odom_x, odom_y, 0.0, odom_yaw), self.t_map_odom, False

    def _poll_host_udp(self) -> None:
        parsed: Optional[Dict[str, Any]] = None
        while True:
            try:
                raw, _ = self.goal_sock.recvfrom(65535)
            except (BlockingIOError, OSError):
                break
            try:
                decoded = json.loads(raw.decode("utf-8"))
                parsed = parse_host_packet(decoded, default_limits=(self.max_vx, self.max_vy, self.max_vyaw))
            except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
        if parsed is None:
            return
        self.host_rx_t = time.monotonic()
        self.control_owner = parsed["control_owner"]
        self.control_epoch = parsed["control_epoch"]
        self.active = parsed["active"]
        self.dry_run = parsed["dry_run"]
        self.estop = parsed["estop"]
        self.motion_blocked = parsed["motion_blocked"]
        self.robot = parsed["robot"]
        self.owner_xy = parsed["owner_xy"]
        self.goal = parsed["goal"]
        self.max_vx, self.max_vy, self.max_vyaw = parsed["limits"]

    def on_cmd_vel(self, msg: Twist) -> None:
        self.scan_cmd = (float(msg.linear.x), float(msg.linear.y), float(msg.angular.z))
        self.scan_cmd_t = time.monotonic()
        self.cmd_cnt += 1

    def on_cloud(self, msg: PointCloud2) -> None:
        # 0% idle overhead when inactive, estopped, or yielded to NAV
        if self.host_rx_t == 0.0 or (not self.active) or self.estop or self._is_nav_lease_active():
            return
        step = msg.point_step
        if step < 12 or not msg.data:
            return
        n_pts = len(msg.data) // step
        if n_pts == 0:
            return
        buf = np.frombuffer(msg.data, dtype=np.uint8, count=n_pts * step).reshape((n_pts, step))
        xyz = buf[:, :12].copy().view(np.float32).reshape((n_pts, 3))
        finite = np.all(np.isfinite(xyz), axis=1)
        xyz = xyz[finite]
        if xyz.shape[0] == 0:
            return

        pts_b = xyz @ R_LIDAR_TO_BASE.T + T_LIDAR
        r_b = np.hypot(pts_b[:, 0], pts_b[:, 1])
        keep = (r_b >= 0.50) & (r_b <= 6.0) & (pts_b[:, 2] >= 0.15) & (pts_b[:, 2] <= 1.40)
        pts_b = pts_b[keep]
        if pts_b.shape[0] == 0:
            return

        now = time.monotonic()
        (rx, ry, _rz, ryaw), t_mo, using_global = self._resolve_active_frame(now)
        c_y, s_y = math.cos(ryaw), math.sin(ryaw)
        wx = rx + c_y * pts_b[:, 0] - s_y * pts_b[:, 1]
        wy = ry + s_y * pts_b[:, 0] + c_y * pts_b[:, 1]
        wz = np.clip(pts_b[:, 2] - 0.05, 0.10, 0.35)

        if self.owner_xy is not None:
            ox, oy = self.owner_xy
            if using_global:
                ox, oy, _ = apply_se2_point(t_mo, ox, oy)
            d_own = np.hypot(wx - ox, wy - oy)
            keep_o = d_own >= 0.62
            wx, wy, wz = wx[keep_o], wy[keep_o], wz[keep_o]

        if wx.shape[0] > 6000:
            stride = max(2, wx.shape[0] // 5000)
            wx, wy, wz = wx[::stride], wy[::stride], wz[::stride]

        out_xyz = np.stack([wx, wy, wz], axis=1).astype(np.float32)
        out = PointCloud2()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = "world"
        out.height = 1
        out.width = int(out_xyz.shape[0])
        out.fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        out.is_bigendian = False
        out.point_step = 12
        out.row_step = 12 * out.width
        out.is_dense = True
        out.data = out_xyz.tobytes()
        self.cloud_pub.publish(out)
        self.cloud_cnt += 1

    def on_tick(self) -> None:
        self._poll_host_udp()
        now = time.monotonic()

        # If NAV holds the motion lease, yield silently (zero UDP 9998 packets, zero cloud/goal publishing)
        if self._is_nav_lease_active():
            self.last_pub_goal = None
            self.smoothed_goal_xy = None
            self.scan_zero_since_t = None
            return

        host_stale = (self.host_rx_t == 0.0) or ((now - self.host_rx_t) > 0.6)
        if host_stale:
            self.last_pub_goal = None
            self.smoothed_goal_xy = None
            self.scan_zero_since_t = None
            if self.control_owner == "scan_planner":
                self._send_sport(0.0, 0.0, 0.0, self.estop)
            return

        _, _, _, rvx, rvy, rwz = self.robot
        (rx, ry, rz, ryaw), t_mo, using_global = self._resolve_active_frame(now)

        # 1. Publish relative body_pose (/follow_scan/body_pose) for SCAN-Planner & closed_loop_controller
        odom = Odometry()
        odom.header.stamp = self.get_clock().now().to_msg()
        odom.header.frame_id = "world"
        odom.child_frame_id = "base_link"
        odom.pose.pose.position.x = rx
        odom.pose.pose.position.y = ry
        odom.pose.pose.position.z = rz if using_global else 0.0
        odom.pose.pose.orientation.z = math.sin(0.5 * ryaw)
        odom.pose.pose.orientation.w = math.cos(0.5 * ryaw)
        odom.twist.twist.linear.x = rvx
        odom.twist.twist.linear.y = rvy
        odom.twist.twist.angular.z = rwz
        self.odom_pub.publish(odom)
        self.pose_pub_count += 1

        # When host reactive mode owns UDP 9998, keep /follow_scan/body_pose warm and never write UDP 9998
        if self.control_owner != "scan_planner":
            self.last_pub_goal = None
            self.smoothed_goal_xy = None
            self.scan_zero_since_t = None
            if (now - self.last_log_t) >= 1.0:
                self.last_log_t = now
                self.get_logger().info(
                    f"owner={self.control_owner} epoch={self.control_epoch} "
                    f"active={self.active} dry={self.dry_run} global_pose={using_global} "
                    f"clouds={self.cloud_cnt} (UDP 9998 yielded)"
                )
            return

        # Transform goal from sportmodestate odom -> map frame when global /body_pose is active
        active_goal = self.goal
        if active_goal is not None and using_global:
            gx_o, gy_o, gyaw_o, ymode_o = active_goal
            gx_m, gy_m, gyaw_m = apply_se2_point(t_mo, gx_o, gy_o, gyaw_o)
            active_goal = (gx_m, gy_m, gyaw_m, ymode_o)

        # 2. Publish smoothed move_base_simple/goal responsively (only when active)
        scan_fresh = (now - self.scan_cmd_t) <= 0.5
        svx, svy, swz = self.scan_cmd if scan_fresh else (0.0, 0.0, 0.0)
        if (not self.active) or self.estop or self.motion_blocked:
            self.last_pub_goal = None
            self.smoothed_goal_xy = None
            self.scan_zero_since_t = None
        else:
            pub_goal = active_goal
            goal_far = False
            if active_goal is not None:
                raw_gx, raw_gy, raw_gyaw, raw_ymode = active_goal
                if math.hypot(raw_gx - rx, raw_gy - ry) >= 0.30:
                    goal_far = True
                    sx, sy = smooth_goal_xy(self.smoothed_goal_xy, (raw_gx, raw_gy))
                    self.smoothed_goal_xy = (sx, sy)
                    pub_goal = (sx, sy, raw_gyaw, raw_ymode)
                else:
                    self.smoothed_goal_xy = None
            if goal_far and math.hypot(svx, svy) < 0.03:
                if self.scan_zero_since_t is None:
                    self.scan_zero_since_t = now
            else:
                self.scan_zero_since_t = None
            scan_stalled = (self.scan_zero_since_t is not None) and ((now - self.scan_zero_since_t) >= 0.80)
            odom_sub_count = (
                self.odom_pub.get_subscription_count()
                if hasattr(self.odom_pub, "get_subscription_count")
                else 0
            )
            odom_warmed = is_odom_warmed_up(self.pose_pub_count, odom_sub_count)
            if should_publish_goal(
                active=self.active,
                estop=self.estop,
                motion_blocked=self.motion_blocked,
                goal=pub_goal,
                robot_xy=(rx, ry),
                last_pub_goal=self.last_pub_goal,
                last_pub_goal_t=self.last_pub_goal_t,
                now=now,
                odom_warmed=odom_warmed,
                scan_stalled=scan_stalled,
            ):
                gx, gy, gyaw, _ = pub_goal  # type: ignore[misc]
                ps = PoseStamped()
                ps.header.stamp = odom.header.stamp
                ps.header.frame_id = "world"
                ps.pose.position.x = gx
                ps.pose.position.y = gy
                ps.pose.position.z = 0.0
                ps.pose.orientation.z = math.sin(0.5 * gyaw)
                ps.pose.orientation.w = math.cos(0.5 * gyaw)
                self.goal_pub.publish(ps)
                self.last_pub_goal = (gx, gy, gyaw)
                self.last_pub_goal_t = now
                if scan_stalled:
                    self.scan_zero_since_t = now

        # 3. Compute final velocity from SCAN-Planner closed_loop_controller (or crisp in-place yaw)
        vx, vy, wz, out_estop = compute_output_cmd(
            active=self.active,
            dry_run=self.dry_run,
            estop=self.estop,
            motion_blocked=self.motion_blocked,
            host_stale=False,
            goal=active_goal,
            robot_xy_yaw=(rx, ry, ryaw),
            scan_cmd=self.scan_cmd,
            scan_fresh=scan_fresh,
            limits=(self.max_vx, self.max_vy, self.max_vyaw),
        )
        self._send_sport(vx, vy, wz, out_estop)

        if (now - self.last_log_t) >= 1.0:
            self.last_log_t = now
            self.get_logger().info(
                f"active={self.active} dry={self.dry_run} blocked={self.motion_blocked} "
                f"global_pose={using_global} clouds={self.cloud_cnt} scan_cmds={self.cmd_cnt} "
                f"scan_vel=({svx:+.2f},{svy:+.2f},{swz:+.2f}) "
                f"out=({vx:+.2f},{vy:+.2f},{wz:+.2f})"
            )


def main() -> None:
    if not _HAS_ROS2:
        raise RuntimeError("ROS 2 (rclpy) is required to run follow_scan_bridge")
    rclpy.init()
    node = FollowScanBridge()
    shutting_down = False

    def _on_signal(signum: int, _frame: Any) -> None:
        if shutting_down:
            return
        raise KeyboardInterrupt()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        shutting_down = True
        if node.control_owner == "scan_planner" and (not node._is_nav_lease_active()):
            node._send_sport(0.0, 0.0, 0.0, True)
        node.close_sockets()
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
