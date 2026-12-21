"""Host-side runtime, local occupancy grid, motion lease arbiter, and UDP loop for Unitree As2.

Compatible with Jetson Orin NX Ubuntu 20.04 Python 3.8.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import socket
import struct
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt

from as2_follow_host.leash_lead_controller import (
    LeashConfig,
    LeashLeadController,
    LeashStepResult,
)
from as2_follow_host.reactive_controller import (
    ReactiveConfig,
    ReactiveController,
    ReactiveStepResult,
)
from mv_follow.executor import ScanPlannerExecutor
from mv_follow.planner import MutualVisibilityPlanner
from mv_follow.sensors import AsymmetricPerception
from mv_follow.types import (
    GoalPoseCmd,
    HumanGroundTruth,
    MVConfig,
    PedestrianObs,
    RobotState,
    SensorFrame,
    TrackedWorld,
    UwbReading,
    wrap_angle,
)


class HostObstacleGrid:
    """Fast robot-centric or world-aligned 2D occupancy bitmap compatible with planner & executor.

    Intentionally omits `.rects` / `.circles` geometry attributes so ScanPlannerExecutor falls
    back cleanly to `signed_distance()` against the precomputed Euclidean distance transform.
    """

    def __init__(
        self,
        x_min: float,
        y_min: float,
        resolution: float,
        occ: np.ndarray,
    ) -> None:
        self.x_min = float(x_min)
        self.y_min = float(y_min)
        self.resolution = float(resolution)
        self.occ = np.asarray(occ, dtype=bool)
        self.height, self.width = self.occ.shape
        self.x_max = self.x_min + self.width * self.resolution
        self.y_max = self.y_min + self.height * self.resolution
        if np.any(self.occ):
            self.dist_field = distance_transform_edt(~self.occ) * self.resolution
        else:
            self.dist_field = np.full(
                (self.height, self.width),
                math.hypot(self.x_max - self.x_min, self.y_max - self.y_min),
                dtype=np.float64,
            )

    @classmethod
    def from_local_occ_indices(
        cls,
        robot: RobotState,
        grid_min_m: float,
        res_m: float,
        grid_n: int,
        occ_idx: Sequence[int],
        clear_world_circles: Optional[Sequence[Tuple[float, float, float]]] = None,
    ) -> "HostObstacleGrid":
        """Project robot-frame flat occupancy indices into an axis-aligned world grid.

        `clear_world_circles` removes dynamic pedestrian/owner footprints `(wx, wy, radius_m)`
        so moving people are not treated as static walls during corridor-width and LOS checks.
        """
        half_span = 0.5 * grid_n * res_m + 0.5
        wx_min = robot.x - half_span
        wy_min = robot.y - half_span
        out_n = max(1, int(math.ceil((2.0 * half_span) / res_m)))
        occ = np.zeros((out_n, out_n), dtype=bool)

        if occ_idx:
            idx_arr = np.asarray(occ_idx, dtype=np.int64)
            iy_loc = idx_arr // grid_n
            ix_loc = idx_arr % grid_n
            bx = grid_min_m + (ix_loc.astype(np.float64) + 0.5) * res_m
            by = grid_min_m + (iy_loc.astype(np.float64) + 0.5) * res_m
            c_r, s_r = math.cos(robot.yaw), math.sin(robot.yaw)
            wx = robot.x + c_r * bx - s_r * by
            wy = robot.y + s_r * bx + c_r * by
            gix = np.floor((wx - wx_min) / res_m).astype(np.int64)
            giy = np.floor((wy - wy_min) / res_m).astype(np.int64)
            valid = (gix >= 0) & (gix < out_n) & (giy >= 0) & (giy < out_n)
            occ[giy[valid], gix[valid]] = True

        if clear_world_circles:
            for cx, cy, rad in clear_world_circles:
                if not (rad > 0.0):
                    continue
                r_cells = int(math.ceil(rad / res_m))
                cix = int(math.floor((cx - wx_min) / res_m))
                ciy = int(math.floor((cy - wy_min) / res_m))
                x0 = max(0, cix - r_cells)
                x1 = min(out_n - 1, cix + r_cells)
                y0 = max(0, ciy - r_cells)
                y1 = min(out_n - 1, ciy + r_cells)
                if x0 > x1 or y0 > y1:
                    continue
                yy, xx = np.ogrid[y0 : y1 + 1, x0 : x1 + 1]
                cell_wx = wx_min + (xx + 0.5) * res_m
                cell_wy = wy_min + (yy + 0.5) * res_m
                mask = ((cell_wx - cx) ** 2 + (cell_wy - cy) ** 2) <= (rad * rad)
                occ[y0 : y1 + 1, x0 : x1 + 1][mask] = False

        return cls(wx_min, wy_min, res_m, occ)

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        ix = int(math.floor((x - self.x_min) / self.resolution))
        iy = int(math.floor((y - self.y_min) / self.resolution))
        return ix, iy

    def clearance(self, x: float, y: float) -> float:
        ix, iy = self.world_to_grid(x, y)
        if not (0 <= ix < self.width and 0 <= iy < self.height):
            return 0.0
        return float(self.dist_field[iy, ix])

    def signed_distance(self, x: float, y: float) -> float:
        return self.clearance(x, y)

    def project_to_clearance(
        self,
        gx: float,
        gy: float,
        min_clearance_m: float = 0.45,
        max_search_m: float = 1.20,
    ) -> Tuple[float, float]:
        """Project (gx, gy) to the nearest free cell with clearance >= min_clearance_m.

        Prevents goals near walls from falling inside SCAN-Planner's obstacle inflation zone.
        """
        if not np.any(self.occ) or self.clearance(gx, gy) >= min_clearance_m:
            return (float(gx), float(gy))
        ix, iy = self.world_to_grid(gx, gy)
        if not (0 <= ix < self.width and 0 <= iy < self.height):
            return (float(gx), float(gy))
        r_cells = max(1, int(math.ceil(max_search_m / self.resolution)))
        x0 = max(0, ix - r_cells)
        x1 = min(self.width - 1, ix + r_cells)
        y0 = max(0, iy - r_cells)
        y1 = min(self.height - 1, iy + r_cells)
        sub = self.dist_field[y0 : y1 + 1, x0 : x1 + 1]
        ok_y, ok_x = np.where(sub >= min_clearance_m)
        if ok_y.size == 0:
            flat_idx = int(np.argmax(sub))
            best_dy, best_dx = divmod(flat_idx, sub.shape[1])
            return (
                float(self.x_min + (x0 + best_dx + 0.5) * self.resolution),
                float(self.y_min + (y0 + best_dy + 0.5) * self.resolution),
            )
        gy_idx = y0 + ok_y
        gx_idx = x0 + ok_x
        d2 = (gx_idx - ix) ** 2 + (gy_idx - iy) ** 2
        best = int(np.argmin(d2))
        return (
            float(self.x_min + (int(gx_idx[best]) + 0.5) * self.resolution),
            float(self.y_min + (int(gy_idx[best]) + 0.5) * self.resolution),
        )

    def is_occupied(self, x: float, y: float, margin: float = 0.0) -> bool:
        ix, iy = self.world_to_grid(x, y)
        if not (0 <= ix < self.width and 0 <= iy < self.height):
            return False  # Outside scanned local horizon -> treated as unknown/clear rather than hard wall
        if self.occ[iy, ix]:
            return True
        if margin > 0.0:
            return float(self.dist_field[iy, ix]) < margin
        return False

    def line_of_sight(self, x0: float, y0: float, x1: float, y1: float, pad_m: float = 0.0) -> bool:
        dist = math.hypot(x1 - x0, y1 - y0)
        if dist < 1e-9:
            return not self.is_occupied(x0, y0, margin=pad_m)
        step = 0.5 * self.resolution
        n_steps = max(2, int(math.ceil(dist / step)) + 1)
        ts = np.linspace(0.0, 1.0, n_steps)
        xs = x0 + ts * (x1 - x0)
        ys = y0 + ts * (y1 - y0)
        for px, py in zip(xs, ys):
            if self.is_occupied(float(px), float(py), margin=pad_m):
                return False
        return True

    def _ray_clearance(self, x: float, y: float, dx: float, dy: float, max_probe: float) -> float:
        step = 0.5 * self.resolution
        n_steps = int(math.floor(max_probe / step))
        for i in range(0, n_steps + 1):
            d = i * step
            if self.is_occupied(x + d * dx, y + d * dy, margin=0.0):
                return float(d)
        return float(max_probe)

    def corridor_widths(self, x: float, y: float, heading: float, max_probe: float = 4.0) -> Tuple[float, float]:
        lx, ly = -math.sin(heading), math.cos(heading)
        rx, ry = math.sin(heading), -math.cos(heading)
        return (
            self._ray_clearance(x, y, lx, ly, max_probe),
            self._ray_clearance(x, y, rx, ry, max_probe),
        )

    def min_corridor_width_ahead(
        self,
        points: List[Tuple[float, float, float]],
        max_probe: float = 4.0,
    ) -> Tuple[float, float, float]:
        if not points:
            return 2.0 * max_probe, max_probe, max_probe
        min_total = float("inf")
        min_left = float("inf")
        min_right = float("inf")
        for px, py, ph in points:
            wl, wr = self.corridor_widths(px, py, ph, max_probe=max_probe)
            min_total = min(min_total, wl + wr)
            min_left = min(min_left, wl)
            min_right = min(min_right, wr)
        return float(min_total), float(min_left), float(min_right)

    def twin_cylinder_collision(
        self,
        x: float,
        y: float,
        yaw: float,
        cyl_radius: float = 0.25,
        cyl_offset: float = 0.18,
    ) -> bool:
        c, s = math.cos(yaw), math.sin(yaw)
        fx, fy = x + cyl_offset * c, y + cyl_offset * s
        rx, ry = x - cyl_offset * c, y - cyl_offset * s
        return self.is_occupied(fx, fy, margin=cyl_radius) or self.is_occupied(rx, ry, margin=cyl_radius)


class MotionLeaseArbiter:
    """Single-owner chassis velocity lease file shared across Agent skills."""

    def __init__(self, lease_path: str = "/tmp/as2_motion_lease.json", default_ttl_s: float = 15.0) -> None:
        env_path = os.environ.get("AS2_MOTION_LEASE_PATH", "").strip()
        resolved = env_path if (lease_path == "/tmp/as2_motion_lease.json" and env_path) else lease_path
        self.lease_path = pathlib.Path(resolved)
        self.default_ttl_s = float(default_ttl_s)
        self._lock = threading.Lock()
        self._seq = 0

    def _read_raw(self) -> Dict[str, Any]:
        if not self.lease_path.exists():
            return {}
        try:
            data = json.loads(self.lease_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _write_raw(self, data: Dict[str, Any]) -> None:
        self.lease_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = (
            self.lease_path.parent
            / f".{self.lease_path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}.tmp"
        )
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(data, ensure_ascii=True))
            f.flush()
        os.replace(str(tmp), str(self.lease_path))
        try:
            os.chmod(str(self.lease_path), 0o666)
        except OSError:
            pass

    def current_owner(self, now: Optional[float] = None) -> Optional[str]:
        t = time.time() if now is None else float(now)
        with self._lock:
            data = self._read_raw()
            owner = str(data.get("owner", "") or "").strip()
            try:
                exp = float(data.get("expires_at", 0.0))
            except (TypeError, ValueError):
                return None
            if owner and owner != "IDLE" and t <= exp:
                return owner
            return None

    @staticmethod
    def _safe_seq(data: Any) -> int:
        """Parse 'seq' defensively: a corrupt lease must never crash acquire/release."""
        if not isinstance(data, dict):
            return 0
        try:
            return int(data.get("seq", 0) or 0)
        except (TypeError, ValueError):
            return 0

    def acquire(
        self,
        owner: str,
        ttl_s: Optional[float] = None,
        now: Optional[float] = None,
        force: bool = False,
        reason: str = "as2_follow",
    ) -> Tuple[bool, Optional[str]]:
        t = time.time() if now is None else float(now)
        ttl = self.default_ttl_s if ttl_s is None else float(ttl_s)
        with self._lock:
            data = self._read_raw()
            cur = str(data.get("owner", "") or "").strip() or None
            if cur == "IDLE":
                cur = None
            try:
                exp = float(data.get("expires_at", 0.0))
            except (TypeError, ValueError):
                exp = 0.0
            if (not force) and cur and cur != owner and t <= exp:
                return False, str(cur)
            prev_seq = self._safe_seq(data)
            self._seq = max(self._seq + 1, prev_seq + 1)
            self._write_raw(
                {
                    "owner": str(owner),
                    "updated_at": t,
                    "expires_at": t + ttl,
                    "pid": os.getpid(),
                    "reason": str(reason),
                    "seq": self._seq,
                }
            )
            return True, str(owner)

    def release(self, owner: str, reason: str = "released") -> bool:
        t = time.time()
        with self._lock:
            data = self._read_raw()
            cur = str(data.get("owner", "") or "").strip() or None
            if cur is None or cur == "IDLE" or cur == owner:
                if self.lease_path.exists():
                    prev_seq = self._safe_seq(data)
                    self._seq = max(self._seq + 1, prev_seq + 1)
                    self._write_raw(
                        {
                            "owner": "IDLE",
                            "updated_at": t,
                            "expires_at": 0.0,
                            "pid": os.getpid(),
                            "reason": str(reason),
                            "seq": self._seq,
                        }
                    )
                return True
            return False


class VelocitySink(Protocol):
    def send(self, vx: float, vy: float, wz: float, estop: bool = False) -> None:
        ...


class NullVelocitySink:
    """Dry-run / test sink capturing outgoing chassis commands."""

    def __init__(self) -> None:
        self.history: List[Tuple[float, float, float]] = []
        self.estop_history: List[bool] = []

    def send(self, vx: float, vy: float, wz: float, estop: bool = False) -> None:
        self.history.append((float(vx), float(vy), float(wz)))
        self.estop_history.append(bool(estop))


class UdpSportVelocitySink:
    """Sends chassis velocity to As2 host sport_raw_bridge over localhost UDP.

    Wire format verified against /home/unitree/ros2_ws/as2_nav/host_tools/sport_raw_bridge.cpp:
        struct { float vx, vy, wz; bool estop; } cmd;  // 16 bytes little-endian on ARM64
    """

    _PACKER = struct.Struct("<fff?3x")

    def __init__(self, host: str = "127.0.0.1", port: int = 9998) -> None:
        self.host = str(host)
        self.port = int(port)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, vx: float, vy: float, wz: float, estop: bool = False) -> None:
        pkt = self._PACKER.pack(float(vx), float(vy), float(wz), bool(estop))
        self._sock.sendto(pkt, (self.host, self.port))

    def close(self) -> None:
        self._sock.close()


@dataclass
class HostRuntimeConfig:
    sensor_udp_host: str = "127.0.0.1"
    sensor_udp_port: int = 9996
    camera_udp_port: int = 9997
    sport_udp_host: str = "127.0.0.1"
    sport_udp_port: int = 9998
    use_scan_planner: bool = False
    scan_goal_udp_host: str = "127.0.0.1"
    scan_goal_udp_port: int = 9995
    lease_file: str = "/tmp/as2_motion_lease.json"
    dry_run: bool = True
    sensor_timeout_s: float = 0.45
    camera_timeout_s: float = 0.45
    require_stand_mode: bool = True
    camera_enabled: bool = False
    camera_model: str = "d455"
    camera_serial: str = "263122303545"
    control_mode: Optional[str] = None
    control_hz: float = 20.0
    camera_extrinsic_tx: float = 0.0
    camera_extrinsic_ty: float = 0.0
    camera_extrinsic_yaw_deg: float = 0.0
    scan_max_vx: float = 0.85
    reactive_config: Dict[str, Any] = field(default_factory=dict)
    leash_config: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.control_mode is None:
            resolved = "scan_planner" if self.use_scan_planner else "reactive"
        else:
            if not isinstance(self.control_mode, str):
                raise ValueError(f"invalid control_mode: {self.control_mode!r}")
            resolved = self.control_mode.strip().lower()
            if resolved == "auto":
                resolved = "scan_planner" if self.use_scan_planner else "reactive"
            if resolved not in ("leash_lead", "reactive", "scan_planner"):
                raise ValueError(f"invalid control_mode: {self.control_mode!r}")
        self.control_mode = resolved
        if self.control_mode == "scan_planner":
            self.use_scan_planner = True
        self.control_hz = max(1.0, float(self.control_hz))
        self.camera_extrinsic_tx = float(self.camera_extrinsic_tx)
        self.camera_extrinsic_ty = float(self.camera_extrinsic_ty)
        self.camera_extrinsic_yaw_deg = float(self.camera_extrinsic_yaw_deg)
        self.scan_max_vx = max(0.15, float(self.scan_max_vx))
        self.reactive_config = dict(self.reactive_config) if self.reactive_config is not None else {}
        self.leash_config = dict(self.leash_config) if self.leash_config is not None else {}

    @classmethod
    def from_json(cls, path: pathlib.Path, mv_overrides: Optional[Dict[str, Any]] = None) -> Tuple["HostRuntimeConfig", MVConfig]:
        data = json.loads(path.read_text(encoding="utf-8"))
        use_scan_planner = bool(data.get("use_scan_planner", True))
        raw_mode = data.get("control_mode", None)
        if raw_mode is None:
            resolved_mode: Optional[str] = "scan_planner" if use_scan_planner else "reactive"
        else:
            resolved_mode = str(raw_mode)

        cam_ext = data.get("camera_extrinsic")
        if cam_ext is None:
            cam_ext = {}
        elif not isinstance(cam_ext, dict):
            raise ValueError("camera_extrinsic must be a JSON object")
        ext_tx = float(cam_ext.get("tx", data.get("camera_extrinsic_tx", 0.0)))
        ext_ty = float(cam_ext.get("ty", data.get("camera_extrinsic_ty", 0.0)))
        ext_yaw = float(cam_ext.get("yaw_deg", data.get("camera_extrinsic_yaw_deg", 0.0)))

        raw_reactive = data.get("reactive_config")
        if raw_reactive is None:
            raw_reactive = {}
        elif not isinstance(raw_reactive, dict):
            raise ValueError("reactive_config must be a JSON object")

        raw_leash = data.get("leash_config")
        if raw_leash is None:
            raw_leash = {}
        elif not isinstance(raw_leash, dict):
            raise ValueError("leash_config must be a JSON object")

        rt_cfg = cls(
            sensor_udp_host=str(data.get("sensor_udp_host", "127.0.0.1")),
            sensor_udp_port=int(data.get("sensor_udp_port", 9996)),
            camera_udp_port=int(data.get("camera_udp_port", 9997)),
            sport_udp_host=str(data.get("sport_udp_host", "127.0.0.1")),
            sport_udp_port=int(data.get("sport_udp_port", 9998)),
            use_scan_planner=use_scan_planner,
            scan_goal_udp_host=str(data.get("scan_goal_udp_host", "127.0.0.1")),
            scan_goal_udp_port=int(data.get("scan_goal_udp_port", 9995)),
            lease_file=str(data.get("lease_file", "/tmp/as2_motion_lease.json")),
            dry_run=bool(data.get("dry_run", True)),
            sensor_timeout_s=float(data.get("sensor_timeout_s", 0.45)),
            camera_timeout_s=float(data.get("camera_timeout_s", 0.45)),
            require_stand_mode=bool(data.get("require_stand_mode", True)),
            camera_enabled=bool(data.get("camera_enabled", False)),
            camera_model=str(data.get("camera_model", "d455")),
            camera_serial=str(data.get("camera_serial", "263122303545")),
            control_mode=resolved_mode,
            control_hz=float(data.get("control_hz", 20.0)),
            camera_extrinsic_tx=ext_tx,
            camera_extrinsic_ty=ext_ty,
            camera_extrinsic_yaw_deg=ext_yaw,
            scan_max_vx=float(data.get("scan_max_vx", 0.85)),
            reactive_config=dict(raw_reactive),
            leash_config=dict(raw_leash),
        )
        mv_dict = dict(data.get("mv_config", {}))
        if mv_overrides:
            mv_dict.update(mv_overrides)
        if "camera_rgb_hfov_half_deg" in data:
            mv_dict.setdefault("cam_rgb_hfov_half_deg", float(data["camera_rgb_hfov_half_deg"]))
        if "camera_depth_hfov_half_deg" in data:
            mv_dict.setdefault("cam_depth_hfov_half_deg", float(data["camera_depth_hfov_half_deg"]))
        if "candidate_radii_m" in mv_dict and isinstance(mv_dict["candidate_radii_m"], list):
            mv_dict["candidate_radii_m"] = tuple(float(v) for v in mv_dict["candidate_radii_m"])
        mv_cfg = MVConfig(**mv_dict)
        return rt_cfg, mv_cfg


class FollowHostRuntime:
    """Strict-safety host execution loop bridging sensor_bridge UDP -> mv_follow -> VelocitySink."""

    LEASE_OWNER = "FOLLOW"

    def __init__(
        self,
        rt_cfg: HostRuntimeConfig,
        mv_cfg: MVConfig,
        sink: Optional[VelocitySink] = None,
        lease_arbiter: Optional[MotionLeaseArbiter] = None,
    ) -> None:
        self.rt_cfg = rt_cfg
        self.mv_cfg = mv_cfg
        self.sink: VelocitySink = sink if sink is not None else NullVelocitySink()
        self.lease = lease_arbiter if lease_arbiter is not None else MotionLeaseArbiter(rt_cfg.lease_file)

        self._perception = AsymmetricPerception(self.mv_cfg)
        self._planner = MutualVisibilityPlanner(self.mv_cfg)
        self._executor = ScanPlannerExecutor(self.mv_cfg)
        self._reactive_cfg = ReactiveConfig.from_mv_and_dict(self.mv_cfg, self.rt_cfg.reactive_config)
        self._reactive = ReactiveController(self._reactive_cfg)
        self._leash_cfg = LeashConfig.from_mv_and_dict(self.mv_cfg, self.rt_cfg.leash_config)
        self._leash = LeashLeadController(self._leash_cfg)
        self._latest_uwb_dist_m: Optional[float] = None
        self._latest_rua_meta: Dict[str, Any] = {
            "needs_decision": False,
            "decision_reason": "inactive",
            "leash_dist_m": None,
            "leash_rate_mps": 0.0,
            "leash_zone": "unknown",
            "front_free_m": 0.0,
            "w_left_m": 0.0,
            "w_right_m": 0.0,
            "doorway_ahead": False,
            "junction_ahead": False,
            "active_intent_action": None,
            "scan_max_vx": float(self._leash_cfg.lead_cruise_vx),
        }
        self._lock = threading.RLock()

        self._active: bool = False
        self._estopped: bool = False
        self._last_rx_wall_t: Optional[float] = None
        self._last_lidar_t: Optional[float] = None
        self._last_pose_prop_t: Optional[float] = None
        self._odom_robot = RobotState(x=0.0, y=0.0, yaw=0.0)
        self._last_uwb_sig: Optional[Tuple[bool, float, float, int]] = None
        self._last_uwb_sample_t: float = 0.0
        self._control_epoch: int = 0
        self._guard_until_t: Optional[float] = None
        if rt_cfg.control_mode == "scan_planner":
            self._udp_9998_owner: str = "SCAN_PLANNER"
        elif not rt_cfg.use_scan_planner:
            self._udp_9998_owner = "HOST_REACTIVE"
        else:
            self._udp_9998_owner = "RECLAIM_GUARD"
        self._in_scan_fallback: bool = False
        self._scan_fallback_goal: Optional[GoalPoseCmd] = None
        self._latest_local_map: Any = None
        self._latest_world: Optional[TrackedWorld] = None
        self._latest_robot_mode: int = 0
        self._latest_status: Dict[str, Any] = {
            "active": False,
            "dry_run": bool(rt_cfg.dry_run),
            "estopped": False,
            "lease_owner": None,
            "robot_mode": 0,
            "fsm_state": "IDLE",
            "owner_locked": False,
            "uwb_bearing_reliable": True,
            "intended_vel": [0.0, 0.0, 0.0],
            "sent_vel": [0.0, 0.0, 0.0],
            "packet_count": 0,
            "blocked_reason": "inactive",
            "use_scan_planner": bool(rt_cfg.use_scan_planner),
            "scan_goal_udp_port": int(rt_cfg.scan_goal_udp_port),
            "scan_goal_packet_count": 0,
            "control_mode": str(rt_cfg.control_mode),
            "control_owner": self._udp_9998_owner.lower(),
            "control_epoch": int(self._control_epoch),
            "reactive_state": "IDLE",
            "r_des_m": float(self._reactive_cfg.wide_r_des_m),
            "theta_des_deg": float(self._reactive_cfg.wide_theta_deg),
            "owner_heading_deg": 0.0,
            "tick_ms": 0.0,
            "camera_extrinsic": {
                "tx": float(rt_cfg.camera_extrinsic_tx),
                "ty": float(rt_cfg.camera_extrinsic_ty),
                "yaw_deg": float(rt_cfg.camera_extrinsic_yaw_deg),
            },
            "camera_lidar_alignment": None,
            "yielded_to_nav": False,
        }
        self._packet_count: int = 0
        self._scan_goal_packet_count: int = 0
        self._thread: Optional[threading.Thread] = None
        self._ctrl_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._udp_sock: Optional[socket.socket] = None
        self._cam_sock: Optional[socket.socket] = None
        self._scan_goal_sock: Optional[socket.socket] = (
            socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if rt_cfg.use_scan_planner else None
        )
        self._last_cam_wall_t: Optional[float] = None
        self._last_cam_dets: List[Dict[str, Any]] = []
        self._cam_packet_count: int = 0
        self._owner_color_sig: Optional[List[float]] = None
        self._sig_match_streak: int = 0
        self._last_owner_xy: Optional[Tuple[float, float]] = None
        self._yielded_to_nav: bool = False
        self._confirmed_owner_track_id: Optional[int] = None
        self._rejected_track_ids: Dict[int, float] = {}
        self._track_cam_features: Dict[int, Dict[str, Any]] = {}
        self._telemetry_path: Optional[pathlib.Path] = (
            pathlib.Path("/home/unitree/as2_follow/logs/telemetry.jsonl")
            if pathlib.Path("/home/unitree/as2_follow/logs").exists()
            else None
        )

    def start(self, dry_run: Optional[bool] = None, max_vx: Optional[float] = None, preferred_side: Optional[int] = None) -> Tuple[bool, str]:
        with self._lock:
            if self._estopped:
                return False, "estop_latched"
            ok, holder = self.lease.acquire(self.LEASE_OWNER)
            if not ok:
                return False, f"lease_held_by:{holder}"
            if dry_run is not None:
                self.rt_cfg.dry_run = bool(dry_run)
            if max_vx is not None or preferred_side is not None:
                self._apply_mv_updates_locked(
                    {
                        k: v
                        for k, v in (("max_vx", max_vx), ("preferred_side", preferred_side))
                        if v is not None
                    }
                )
            self._perception.reset()
            self._planner.reset()
            self._executor.reset(self._odom_robot)
            self._reactive.reset(self._odom_robot)
            self._leash.reset()
            self._in_scan_fallback = False
            self._scan_fallback_goal = None
            if self.rt_cfg.control_mode == "scan_planner":
                self._udp_9998_owner = "SCAN_PLANNER"
                self._guard_until_t = None
            elif not self.rt_cfg.use_scan_planner:
                self._udp_9998_owner = "HOST_REACTIVE"
                self._guard_until_t = None
            else:
                self._udp_9998_owner = "RECLAIM_GUARD"
                self._guard_until_t = None
            self._owner_color_sig = None
            self._sig_match_streak = 0
            self._last_owner_xy = None
            self._yielded_to_nav = False
            self._confirmed_owner_track_id = None
            self._rejected_track_ids.clear()
            self._track_cam_features.clear()
            self._active = True
            self._latest_status["active"] = True
            self._latest_status["yielded_to_nav"] = False
            self._latest_status["dry_run"] = bool(self.rt_cfg.dry_run)
            self._latest_status["lease_owner"] = self.LEASE_OWNER
            self._latest_status["blocked_reason"] = ""
            self._latest_status["control_mode"] = str(self.rt_cfg.control_mode)
            self._latest_status["control_owner"] = self._udp_9998_owner.lower()
            self._latest_status["control_epoch"] = int(self._control_epoch)
            self._latest_status["reactive_state"] = (
                "SCAN_PLANNER"
                if self.rt_cfg.control_mode == "scan_planner"
                else ("CHECK_IN" if self.rt_cfg.control_mode == "leash_lead" else "FOLLOW_REACTIVE")
            )
            self._emit_scan_goal_locked(
                wall_t=time.time(),
                t_lidar=self._last_lidar_t,
                seq=None,
                goal_cmd=None,
                owner_xy=None,
                motion_blocked=False,
                blocked_reason="",
            )
            return True, "started"

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            self._active = False
            self._send_sink_locked(0.0, 0.0, 0.0)
            self._in_scan_fallback = False
            self._scan_fallback_goal = None
            self._reactive.reset(self._odom_robot)
            self._leash.reset()
            self.lease.release(self.LEASE_OWNER)
            self._latest_status["active"] = False
            self._latest_status["lease_owner"] = self.lease.current_owner()
            self._latest_status["sent_vel"] = [0.0, 0.0, 0.0]
            self._latest_status["intended_vel"] = [0.0, 0.0, 0.0]
            self._latest_status["blocked_reason"] = "stopped"
            self._latest_status["reactive_state"] = "IDLE"
            self._latest_status["control_owner"] = self._udp_9998_owner.lower()
            self._latest_status["control_epoch"] = int(self._control_epoch)
            self._emit_scan_goal_locked(
                wall_t=time.time(),
                t_lidar=self._last_lidar_t,
                seq=None,
                goal_cmd=None,
                owner_xy=None,
                motion_blocked=False,
                blocked_reason="stopped",
            )
            return dict(self._latest_status)

    def estop(self, reason: str = "manual_estop") -> Dict[str, Any]:
        with self._lock:
            self._estopped = True
            self._active = False
            self._send_sink_locked(0.0, 0.0, 0.0, estop=True)
            self._in_scan_fallback = False
            self._scan_fallback_goal = None
            self._reactive.reset_slew()
            self._leash.reset_slew()
            self.lease.release(self.LEASE_OWNER)
            self._latest_status["active"] = False
            self._latest_status["estopped"] = True
            self._latest_status["sent_vel"] = [0.0, 0.0, 0.0]
            self._latest_status["intended_vel"] = [0.0, 0.0, 0.0]
            self._latest_status["blocked_reason"] = reason
            self._latest_status["reactive_state"] = "IDLE"
            self._latest_status["control_owner"] = self._udp_9998_owner.lower()
            self._latest_status["control_epoch"] = int(self._control_epoch)
            self._emit_scan_goal_locked(
                wall_t=time.time(),
                t_lidar=self._last_lidar_t,
                seq=None,
                goal_cmd=None,
                owner_xy=None,
                motion_blocked=False,
                blocked_reason=reason,
            )
            return dict(self._latest_status)

    def clear_estop(self) -> Dict[str, Any]:
        with self._lock:
            self._estopped = False
            self._reactive.reset_slew()
            self._leash.reset_slew()
            self._latest_status["estopped"] = False
            if self._latest_status["blocked_reason"] in ("manual_estop", "uwb_button_estop"):
                self._latest_status["blocked_reason"] = "stopped"
            self._emit_scan_goal_locked(
                wall_t=time.time(),
                t_lidar=self._last_lidar_t,
                seq=None,
                goal_cmd=None,
                owner_xy=None,
                motion_blocked=False,
                blocked_reason=str(self._latest_status["blocked_reason"]),
            )
            return dict(self._latest_status)

    def update_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(updates, dict):
            raise TypeError("config updates must be a dict")
        allowed_float = {
            "max_vx",
            "max_vy",
            "max_vyaw",
            "desired_dist_m",
            "narrow_corridor_width_m",
            "narrow_exit_width_m",
            "uwb_yaw_offset_rad",
            "uwb_yaw_sign",
            "uwb_bearing_gate_deg",
        }
        allowed_int = {"preferred_side"}
        filtered: Dict[str, Any] = {}
        for k, v in updates.items():
            if k in allowed_float:
                filtered[k] = float(v)
            elif k in allowed_int:
                filtered[k] = int(v)

        new_mode: Optional[str] = None
        if "control_mode" in updates:
            raw_mode = updates["control_mode"]
            if not isinstance(raw_mode, str):
                raise ValueError(f"invalid control_mode: {raw_mode!r}")
            mode = raw_mode.strip().lower()
            if mode not in ("leash_lead", "reactive", "scan_planner"):
                raise ValueError(f"invalid control_mode: {raw_mode!r}")
            new_mode = mode

        new_ext_tx: Optional[float] = None
        new_ext_ty: Optional[float] = None
        new_ext_yaw: Optional[float] = None
        if "camera_extrinsic" in updates:
            cam_ext = updates["camera_extrinsic"]
            if not isinstance(cam_ext, dict):
                raise TypeError("camera_extrinsic must be a dict")
            if "tx" in cam_ext:
                new_ext_tx = float(cam_ext["tx"])
            if "ty" in cam_ext:
                new_ext_ty = float(cam_ext["ty"])
            if "yaw_deg" in cam_ext:
                new_ext_yaw = float(cam_ext["yaw_deg"])
        if "camera_extrinsic_tx" in updates:
            new_ext_tx = float(updates["camera_extrinsic_tx"])
        if "camera_extrinsic_ty" in updates:
            new_ext_ty = float(updates["camera_extrinsic_ty"])
        if "camera_extrinsic_yaw_deg" in updates:
            new_ext_yaw = float(updates["camera_extrinsic_yaw_deg"])

        with self._lock:
            self._apply_mv_updates_locked(filtered)
            if new_ext_tx is not None:
                self.rt_cfg.camera_extrinsic_tx = new_ext_tx
            if new_ext_ty is not None:
                self.rt_cfg.camera_extrinsic_ty = new_ext_ty
            if new_ext_yaw is not None:
                self.rt_cfg.camera_extrinsic_yaw_deg = new_ext_yaw
            self._latest_status["camera_extrinsic"] = {
                "tx": float(self.rt_cfg.camera_extrinsic_tx),
                "ty": float(self.rt_cfg.camera_extrinsic_ty),
                "yaw_deg": float(self.rt_cfg.camera_extrinsic_yaw_deg),
            }

            if "dry_run" in updates:
                prev_dry_run = bool(self.rt_cfg.dry_run)
                new_dry_run = bool(updates["dry_run"])
                if new_dry_run and (not prev_dry_run) and self._udp_9998_owner == "HOST_REACTIVE":
                    # Immediately zero hardware velocity BEFORE flipping dry_run=True
                    self._send_sink_locked(0.0, 0.0, 0.0)
                self.rt_cfg.dry_run = new_dry_run
                if new_dry_run != prev_dry_run:
                    self._reactive.reset_slew()
                    self._leash.reset_slew()
                self._latest_status["dry_run"] = self.rt_cfg.dry_run
                if new_dry_run:
                    self._latest_status["sent_vel"] = [0.0, 0.0, 0.0]
                    if self._active and not self._estopped:
                        self._latest_status["blocked_reason"] = "dry_run"

            if new_mode is not None:
                prev_mode = self.rt_cfg.control_mode
                now_wall = time.time()
                if new_mode == "scan_planner":
                    self.rt_cfg.control_mode = "scan_planner"
                    self.rt_cfg.use_scan_planner = True
                    if self._scan_goal_sock is None:
                        try:
                            self._scan_goal_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                        except OSError:
                            pass
                    if self._udp_9998_owner == "HOST_REACTIVE":
                        self._send_sink_locked(0.0, 0.0, 0.0)
                    if self._udp_9998_owner != "SCAN_PLANNER" or prev_mode != "scan_planner":
                        self._control_epoch += 1
                    self._udp_9998_owner = "SCAN_PLANNER"
                    self._guard_until_t = None
                    self._in_scan_fallback = False
                    self._scan_fallback_goal = None
                    self._executor.reset(self._odom_robot)
                    self._latest_status["sent_vel"] = [0.0, 0.0, 0.0]
                    self._latest_status["reactive_state"] = "SCAN_PLANNER" if self._active else "IDLE"
                    self._emit_scan_goal_locked(
                        wall_t=now_wall,
                        t_lidar=self._last_lidar_t,
                        seq=None,
                        goal_cmd=None,
                        owner_xy=None,
                        motion_blocked=False,
                        blocked_reason=str(self._latest_status.get("blocked_reason", "")),
                    )
                else:
                    self.rt_cfg.control_mode = new_mode
                    self._in_scan_fallback = False
                    self._scan_fallback_goal = None
                    if self._udp_9998_owner == "SCAN_PLANNER" or prev_mode != new_mode:
                        self._control_epoch += 1
                        if self.rt_cfg.use_scan_planner:
                            self._udp_9998_owner = "RECLAIM_GUARD"
                            self._guard_until_t = None
                        else:
                            self._udp_9998_owner = "HOST_REACTIVE"
                            self._guard_until_t = None
                        self._reactive.on_reclaim_from_scan(self._odom_robot)
                        self._leash.on_reclaim_from_scan(self._odom_robot)
                        self._emit_scan_goal_locked(
                            wall_t=now_wall,
                            t_lidar=self._last_lidar_t,
                            seq=None,
                            goal_cmd=None,
                            owner_xy=None,
                            motion_blocked=False,
                            blocked_reason=str(self._latest_status.get("blocked_reason", "")),
                        )
                    self._latest_status["reactive_state"] = (
                        ("CHECK_IN" if new_mode == "leash_lead" else "FOLLOW_REACTIVE")
                        if self._active
                        else "IDLE"
                    )

            self._latest_status["control_mode"] = str(self.rt_cfg.control_mode)
            self._latest_status["control_owner"] = self._udp_9998_owner.lower()
            self._latest_status["control_epoch"] = int(self._control_epoch)
            self._latest_status["use_scan_planner"] = bool(self.rt_cfg.use_scan_planner)
            return self.status()

    def _apply_mv_updates_locked(self, updates: Dict[str, Any]) -> None:
        if not updates:
            return
        self.mv_cfg = replace(self.mv_cfg, **updates)
        self._perception.cfg = self.mv_cfg
        self._planner.cfg = self.mv_cfg
        self._executor.cfg = self.mv_cfg
        self._reactive.sync_mv_config(self.mv_cfg)
        self._leash.sync_mv_config(self.mv_cfg)

    def status(self) -> Dict[str, Any]:
        with self._lock:
            st = dict(self._latest_status)
            st["lease_owner"] = self.lease.current_owner()
            st["use_scan_planner"] = bool(self.rt_cfg.use_scan_planner)
            st["scan_goal_udp_port"] = int(self.rt_cfg.scan_goal_udp_port)
            st["scan_goal_packet_count"] = int(self._scan_goal_packet_count)
            st["control_mode"] = str(self.rt_cfg.control_mode)
            st["control_owner"] = self._udp_9998_owner.lower()
            st["control_epoch"] = int(self._control_epoch)
            st["camera_extrinsic"] = {
                "tx": float(self.rt_cfg.camera_extrinsic_tx),
                "ty": float(self.rt_cfg.camera_extrinsic_ty),
                "yaw_deg": float(self.rt_cfg.camera_extrinsic_yaw_deg),
            }
            st["mv_config"] = {
                "max_vx": float(self.mv_cfg.max_vx),
                "max_vy": float(self.mv_cfg.max_vy),
                "max_vyaw": float(self.mv_cfg.max_vyaw),
                "desired_dist_m": float(self.mv_cfg.desired_dist_m),
                "narrow_corridor_width_m": float(self.mv_cfg.narrow_corridor_width_m),
                "narrow_exit_width_m": float(self.mv_cfg.narrow_exit_width_m),
                "preferred_side": int(self.mv_cfg.preferred_side),
                "uwb_yaw_offset_rad": float(self.mv_cfg.uwb_yaw_offset_rad),
                "uwb_yaw_sign": float(self.mv_cfg.uwb_yaw_sign),
                "camera_enabled": bool(self.rt_cfg.camera_enabled),
                "camera_model": self.rt_cfg.camera_model,
            }
            return st

    def _is_nav_lease_active_locked(self, now: Optional[float] = None) -> bool:
        return self.lease.current_owner(now=now) == "NAV"

    def _build_candidates_locked(self, now: float) -> List[Dict[str, Any]]:
        r = self._odom_robot
        c_r, s_r = math.cos(r.yaw), math.sin(r.yaw)
        candidates: List[Dict[str, Any]] = []

        def _make_entry(person: Any, is_owner: bool) -> Dict[str, Any]:
            tid = int(person.track_id)
            dx = float(person.x) - float(r.x)
            dy = float(person.y) - float(r.y)
            bx = c_r * dx + s_r * dy
            by = -s_r * dx + c_r * dy
            feat = self._track_cam_features.get(tid, {})
            hsv_sim = float(feat.get("hsv_sim", person.visual_conf))
            reid_score = float(feat.get("reid_score", person.visual_conf))
            vel_raw = feat.get("vel_xy")
            if isinstance(vel_raw, (list, tuple)) and len(vel_raw) >= 2:
                vel_xy = [round(float(vel_raw[0]), 3), round(float(vel_raw[1]), 3)]
            else:
                vel_xy = [round(float(person.vx), 3), round(float(person.vy), 3)]
            posture_hint = str(feat.get("posture_hint") or (
                "walking" if math.hypot(vel_xy[0], vel_xy[1]) >= 0.22 else "standing_still"
            ))
            return {
                "track_id": tid,
                "bbox_xyxy": feat.get("bbox_xyxy"),
                "conf": round(float(feat.get("conf", 1.0 if person.in_camera else 0.0)), 3),
                "x_base": round(bx, 3),
                "y_base": round(by, 3),
                "x_world": round(float(person.x), 3),
                "y_world": round(float(person.y), 3),
                "dist_m": round(math.hypot(bx, by), 3),
                "bearing_deg": round(math.degrees(math.atan2(by, bx)), 1),
                "is_owner": bool(is_owner),
                "in_camera": bool(person.in_camera),
                "in_lidar": bool(person.in_lidar),
                "reid_score": round(reid_score, 3),
                "hsv_sim": round(hsv_sim, 3),
                "torso_yaw_base_deg": feat.get("torso_yaw_base_deg"),
                "pointing_active": bool(feat.get("pointing_active", False)),
                "pointing_yaw_base_deg": feat.get("pointing_yaw_base_deg"),
                "vel_xy": vel_xy,
                "posture_hint": posture_hint,
            }

        if self._latest_world is not None:
            if self._latest_world.owner is not None:
                candidates.append(_make_entry(self._latest_world.owner, True))
            for c in self._latest_world.crowd:
                candidates.append(_make_entry(c, False))
        elif self._last_cam_dets and self._last_cam_wall_t is not None and (now - self._last_cam_wall_t) <= self.rt_cfg.camera_timeout_s:
            for idx, cd in enumerate(self._last_cam_dets):
                cx_b, cy_b = self._project_cam_xy_locked(cd)
                wx_c = float(r.x) + c_r * cx_b - s_r * cy_b
                wy_c = float(r.y) + s_r * cx_b + c_r * cy_b
                vel_raw = cd.get("vel_xy") or [0.0, 0.0]
                tid = int(cd.get("cam_track_id", -(idx + 1)))
                app = float(cd.get("app", 0.0))
                candidates.append(
                    {
                        "track_id": tid,
                        "bbox_xyxy": cd.get("bbox_xyxy"),
                        "conf": round(float(cd.get("conf", 0.0)), 3),
                        "x_base": round(cx_b, 3),
                        "y_base": round(cy_b, 3),
                        "x_world": round(wx_c, 3),
                        "y_world": round(wy_c, 3),
                        "dist_m": round(math.hypot(cx_b, cy_b), 3),
                        "bearing_deg": round(math.degrees(math.atan2(cy_b, cx_b)), 1),
                        "is_owner": False,
                        "in_camera": True,
                        "in_lidar": False,
                        "reid_score": round(app, 3),
                        "hsv_sim": round(app, 3),
                        "torso_yaw_base_deg": cd.get("torso_yaw_base_deg"),
                        "pointing_active": bool(cd.get("pointing_active", False)),
                        "pointing_yaw_base_deg": cd.get("pointing_yaw_base_deg"),
                        "vel_xy": [round(float(vel_raw[0]), 3), round(float(vel_raw[1]), 3)],
                        "posture_hint": str(cd.get("posture_hint") or "standing_still"),
                    }
                )
        return candidates

    def get_rua_state(self, *, mark_rua_poll: bool = True, wall_now: Optional[float] = None) -> Dict[str, Any]:
        """Structured state snapshot tailored for an external RUA scene/intent agent."""
        now = time.time() if wall_now is None else float(wall_now)
        with self._lock:
            if mark_rua_poll and self._active:
                self._leash.mark_rua_alive(now)
            r = self._odom_robot
            owner = self._latest_world.owner if self._latest_world is not None else None
            owner_in_base: Optional[Dict[str, float]] = None
            if owner is not None:
                dx = float(owner.x) - float(r.x)
                dy = float(owner.y) - float(r.y)
                c_r, s_r = math.cos(r.yaw), math.sin(r.yaw)
                bx = c_r * dx + s_r * dy
                by = -s_r * dx + c_r * dy
                owner_in_base = {
                    "x": round(bx, 3),
                    "y": round(by, 3),
                    "dist_m": round(math.hypot(bx, by), 3),
                    "bearing_deg": round(math.degrees(math.atan2(by, bx)), 1),
                }
            meta = dict(self._latest_rua_meta)
            return {
                "ts": round(now, 3),
                "active": bool(self._active),
                "dry_run": bool(self.rt_cfg.dry_run),
                "estopped": bool(self._estopped),
                "yielded_to_nav": bool(self._yielded_to_nav),
                "control_mode": str(self.rt_cfg.control_mode),
                "state": str(self._latest_status.get("reactive_state", "IDLE")),
                "executor_owner": self._udp_9998_owner.lower(),
                "needs_decision": bool(meta.get("needs_decision", False)) if self._active else False,
                "decision_reason": str(meta.get("decision_reason", "inactive")) if self._active else "inactive",
                "active_intent_action": meta.get("active_intent_action"),
                "check_in": self._leash.check_in_status(now),
                "robot_pose": {
                    "x": round(float(r.x), 3),
                    "y": round(float(r.y), 3),
                    "yaw_deg": round(math.degrees(float(r.yaw)), 1),
                    "vx": round(float(r.vx), 3),
                    "vy": round(float(r.vy), 3),
                    "wz": round(float(r.omega), 3),
                    "mode": int(self._latest_robot_mode),
                },
                "leash": {
                    "dist_m": meta.get("leash_dist_m"),
                    "rate_mps": meta.get("leash_rate_mps", 0.0),
                    "zone": meta.get("leash_zone", "unknown"),
                    "scan_max_vx": meta.get("scan_max_vx", float(self._leash_cfg.lead_cruise_vx)),
                    "uwb_valid": self._latest_uwb_dist_m is not None,
                },
                "owner": {
                    "locked": bool(self._latest_world.owner_locked) if self._latest_world is not None else False,
                    "in_camera": bool(self._latest_world.owner_in_camera) if self._latest_world is not None else False,
                    "in_lidar": bool(self._latest_world.owner_in_lidar) if self._latest_world is not None else False,
                    "in_base": owner_in_base,
                },
                "candidates": self._build_candidates_locked(now),
                "corridor": {
                    "front_free_m": meta.get("front_free_m", 0.0),
                    "w_left_m": meta.get("w_left_m", 0.0),
                    "w_right_m": meta.get("w_right_m", 0.0),
                    "doorway_ahead": bool(meta.get("doorway_ahead", False)),
                    "junction_ahead": bool(meta.get("junction_ahead", False)),
                },
                "camera": {
                    "model": str(self.rt_cfg.camera_model),
                    "active": bool(self._latest_status.get("camera_active", False)),
                    "det_count": int(self._latest_status.get("camera_det_count", 0)),
                    "frame_url": "/follow/rua/frame.jpg",
                },
            }

    def submit_owner_feedback(self, payload: Dict[str, Any], wall_now: Optional[float] = None) -> Dict[str, Any]:
        """Accept RUA confirm/reject feedback on a tracked candidate track_id."""
        if not isinstance(payload, dict):
            raise ValueError("owner_feedback payload must be a JSON object")
        if "track_id" not in payload:
            raise ValueError("owner_feedback requires 'track_id'")
        tid = int(payload["track_id"])
        action = str(payload.get("action", "")).strip().lower()
        if action not in ("confirm", "reject"):
            raise ValueError(f"invalid owner_feedback action {action!r}; expected 'confirm' or 'reject'")
        reason = str(payload.get("reason", ""))
        reject_ttl_s = max(1.0, min(60.0, float(payload.get("reject_ttl_s", 8.0))))
        appearance_hint = payload.get("appearance_hint")
        now = time.time() if wall_now is None else float(wall_now)

        with self._lock:
            self._leash.mark_rua_alive(now)
            if action == "confirm":
                self._rejected_track_ids.pop(tid, None)
                self._confirmed_owner_track_id = tid
                tracks = getattr(self._perception, "_tracks", {})
                if tid in tracks:
                    self._perception._owner_track_id = tid
                    tracks[tid].visual_conf = max(float(tracks[tid].visual_conf), 0.96)
                feat = self._track_cam_features.get(tid, {})
                hint_sig = appearance_hint.get("sig") if isinstance(appearance_hint, dict) else None
                cand_sig = feat.get("sig") or hint_sig
                if isinstance(cand_sig, list) and len(cand_sig) == 16:
                    self._owner_color_sig = [float(v) for v in cand_sig]
                    self._sig_match_streak = 2
                if self._latest_world is not None and tid in tracks:
                    all_p = (
                        ([self._latest_world.owner] if self._latest_world.owner is not None else [])
                        + list(self._latest_world.crowd)
                    )
                    new_owner = next((p for p in all_p if int(p.track_id) == tid), None)
                    if new_owner is not None:
                        new_crowd = [p for p in all_p if int(p.track_id) != tid]
                        self._latest_world = replace(
                            self._latest_world,
                            owner=new_owner,
                            owner_locked=True,
                            owner_in_lidar=bool(new_owner.in_lidar),
                            owner_in_camera=bool(new_owner.in_camera),
                            crowd=new_crowd,
                        )
                        self._last_owner_xy = (float(new_owner.x), float(new_owner.y))
            else:  # reject
                self._rejected_track_ids[tid] = now + reject_ttl_s
                if self._confirmed_owner_track_id == tid:
                    self._confirmed_owner_track_id = None
                tracks = getattr(self._perception, "_tracks", {})
                if tid in tracks:
                    tracks[tid].visual_conf = 0.0
                if getattr(self._perception, "_owner_track_id", None) == tid:
                    self._perception._owner_track_id = None
                if self._latest_world is not None and self._latest_world.owner is not None:
                    if int(self._latest_world.owner.track_id) == tid:
                        demoted = self._latest_world.owner
                        new_crowd = list(self._latest_world.crowd) + [demoted]
                        self._latest_world = replace(
                            self._latest_world,
                            owner=None,
                            owner_locked=False,
                            owner_in_lidar=False,
                            owner_in_camera=False,
                            crowd=new_crowd,
                        )
                        self._last_owner_xy = None

            return {
                "ok": True,
                "track_id": tid,
                "action": action,
                "reason": reason,
                "state": self.get_rua_state(mark_rua_poll=False, wall_now=now),
            }

    def submit_rua_intent(self, payload: Dict[str, Any], wall_now: Optional[float] = None) -> Dict[str, Any]:
        """Accept a high-level intent from external RUA and apply it to LeashLeadController."""
        now = time.time() if wall_now is None else float(wall_now)
        with self._lock:
            intent = self._leash.submit_intent(payload, self._odom_robot, self._latest_local_map, now)
            return {
                "ok": True,
                "accepted": {
                    "action": intent.action,
                    "intent_id": intent.intent_id,
                    "target_world_xy": (
                        [round(intent.target_world_xy[0], 3), round(intent.target_world_xy[1], 3)]
                        if intent.target_world_xy is not None
                        else None
                    ),
                    "heading_world_deg": (
                        round(math.degrees(intent.heading_world_rad), 1)
                        if intent.heading_world_rad is not None
                        else None
                    ),
                    "speed_mps": intent.speed_mps,
                    "expires_in_s": round(max(0.0, intent.expires_at - now), 2),
                },
                "state": self.get_rua_state(mark_rua_poll=False, wall_now=now),
            }

    def get_rua_frame_jpeg(
        self,
        shm_path: str = "/dev/shm/as2_head_rgbd.bin",
        jpeg_quality: int = 82,
        color_format: Optional[str] = None,
    ) -> Tuple[Optional[bytes], Dict[str, Any]]:
        """Read latest head D455 frame from SHM (48B/52B, RGB/BGR, seq tear guard) and encode JPEG."""
        p = pathlib.Path(shm_path)
        if not p.exists():
            return None, {"error": f"head camera shm not available: {shm_path}"}
        hdr_48 = struct.Struct("<IIQdIIffff")
        hdr_52 = struct.Struct("<IIQdIIfffff")
        fmt_cfg = (color_format if color_format is not None else os.environ.get("AS2_SHM_COLOR_FORMAT", "auto")).strip().lower()

        img_bgr: Optional[np.ndarray] = None
        meta_vals: Optional[Tuple[int, float, int, int, float, float, float, float, float]] = None
        last_err = "torn shm frame"

        for attempt in range(5):
            try:
                with open(p, "rb") as f:
                    total_len = os.fstat(f.fileno()).st_size
                    if total_len < hdr_48.size:
                        return None, {"error": "truncated shm header"}
                    h1 = f.read(hdr_48.size)
                    if len(h1) < hdr_48.size:
                        return None, {"error": "truncated shm header"}
                    magic, ver, seq1, wall_t, w, h, fx, fy, cx, cy = hdr_48.unpack_from(h1, 0)
                    if magic != 0x52474244 or ver != 1 or w == 0 or h == 0:
                        return None, {"error": "invalid shm magic/version"}
                    if seq1 == 0:
                        last_err = "shm frame seq==0 (writer in progress)"
                        if attempt < 4:
                            time.sleep(0.0015)
                        continue
                    color_bytes = int(w) * int(h) * 3
                    depth_bytes = int(w) * int(h) * 2
                    if total_len == hdr_48.size + color_bytes + depth_bytes:
                        hdr_size = hdr_48.size
                        depth_scale = 0.001
                    elif total_len >= hdr_52.size + color_bytes:
                        hdr_size = hdr_52.size
                        extra = f.read(4)
                        if len(extra) < 4:
                            return None, {"error": "truncated shm header"}
                        depth_scale = float(struct.unpack("<f", extra)[0])
                    else:
                        return None, {"error": "truncated color buffer"}

                    f.seek(hdr_size)
                    color_buf = f.read(color_bytes)
                    if len(color_buf) < color_bytes:
                        return None, {"error": "truncated color buffer"}

                    f.seek(0)
                    h2 = f.read(16)
                    if len(h2) < 16:
                        return None, {"error": "truncated shm header"}
                    magic2, ver2, seq2 = struct.unpack_from("<IIQ", h2, 0)
                    if magic2 != 0x52474244 or ver2 != 1 or seq2 == 0 or seq2 != seq1:
                        last_err = "shm frame torn (seq1 != seq2)"
                        if attempt < 4:
                            time.sleep(0.0015)
                        continue
            except OSError as exc:
                return None, {"error": f"failed reading shm: {exc}"}

            img = np.frombuffer(color_buf, dtype=np.uint8, count=color_bytes).reshape((h, w, 3)).copy()
            eff_fmt = ("rgb" if hdr_size == 48 else "bgr") if fmt_cfg not in ("rgb", "bgr") else fmt_cfg
            if eff_fmt == "rgb":
                img_bgr = img[:, :, ::-1]
            else:
                img_bgr = img
            meta_vals = (int(seq1), float(wall_t), int(w), int(h), float(fx), float(fy), float(cx), float(cy), float(depth_scale))
            break

        if img_bgr is None or meta_vals is None:
            return None, {"error": last_err}

        import importlib

        try:
            cv2_mod = importlib.import_module("cv2")
        except ImportError:
            return None, {"error": "opencv-python not installed"}
        ok, buf = cv2_mod.imencode(".jpg", img_bgr, [int(cv2_mod.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if not ok:
            return None, {"error": "jpeg encode failed"}
        seq_v, wall_v, w_v, h_v, fx_v, fy_v, cx_v, cy_v, ds_v = meta_vals
        meta = {
            "seq": seq_v,
            "ts": round(wall_v, 3),
            "width": w_v,
            "height": h_v,
            "fx": round(fx_v, 2),
            "fy": round(fy_v, 2),
            "cx": round(cx_v, 2),
            "cy": round(cy_v, 2),
            "depth_scale": ds_v,
        }
        return bytes(buf.tobytes()), meta

    def _send_sink_locked(self, vx: float, vy: float, wz: float, estop: bool = False) -> None:
        if self.rt_cfg.dry_run:
            return
        if (not estop) and self._is_nav_lease_active_locked():
            return
        if self._udp_9998_owner == "HOST_REACTIVE":
            pass
        elif estop and self._udp_9998_owner == "RECLAIM_GUARD":
            pass
        else:
            return
        if estop:
            self.sink.send(vx, vy, wz, estop=True)
        else:
            self.sink.send(vx, vy, wz)

    def _emit_scan_goal_locked(
        self,
        wall_t: float,
        t_lidar: Optional[float],
        seq: Optional[int],
        goal_cmd: Optional[GoalPoseCmd],
        owner_xy: Optional[List[float]],
        motion_blocked: bool,
        blocked_reason: str,
        max_vx_override: Optional[float] = None,
    ) -> None:
        if not self.rt_cfg.use_scan_planner:
            return
        wire_owner = "scan_planner" if self._udp_9998_owner == "SCAN_PLANNER" else "host_reactive"
        if (
            self._udp_9998_owner == "RECLAIM_GUARD"
            and wire_owner == "host_reactive"
            and self._guard_until_t is None
        ):
            self._guard_until_t = float(wall_t) + float(self._reactive_cfg.handoff_guard_s)
        if self._scan_goal_sock is None:
            try:
                self._scan_goal_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            except OSError:
                return
        self._scan_goal_packet_count += 1
        self._latest_status["scan_goal_packet_count"] = self._scan_goal_packet_count
        pkt_seq = self._scan_goal_packet_count if seq is None else int(seq)
        lidar_ts = float(wall_t) if t_lidar is None else float(t_lidar)
        goal_dict: Optional[Dict[str, Any]] = None
        if goal_cmd is not None:
            goal_dict = {
                "x": float(goal_cmd.x_goal),
                "y": float(goal_cmd.y_goal),
                "yaw": float(goal_cmd.yaw_goal),
                "yaw_mode": str(goal_cmd.yaw_mode.name),
                "fsm_state": str(goal_cmd.state.value),
            }
        payload = {
            "t": float(wall_t),
            "t_lidar": lidar_ts,
            "seq": pkt_seq,
            "active": bool(self._active),
            "dry_run": bool(self.rt_cfg.dry_run),
            "estop": bool(self._estopped),
            "motion_blocked": bool(motion_blocked),
            "blocked_reason": str(blocked_reason),
            "control_owner": wire_owner,
            "control_epoch": int(self._control_epoch),
            "robot": {
                "x": float(self._odom_robot.x),
                "y": float(self._odom_robot.y),
                "yaw": float(self._odom_robot.yaw),
                "vx": float(self._odom_robot.vx),
                "vy": float(self._odom_robot.vy),
                "wz": float(self._odom_robot.omega),
            },
            "owner_xy": owner_xy,
            "goal": goal_dict,
            "limits": {
                "max_vx": float(
                    min(min(self.mv_cfg.max_vx, self.rt_cfg.scan_max_vx), float(max_vx_override))
                    if max_vx_override is not None
                    else min(self.mv_cfg.max_vx, self.rt_cfg.scan_max_vx)
                ),
                "max_vy": float(self.mv_cfg.max_vy),
                "max_vyaw": float(self.mv_cfg.max_vyaw),
            },
        }
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        try:
            self._scan_goal_sock.sendto(
                raw,
                (self.rt_cfg.scan_goal_udp_host, int(self.rt_cfg.scan_goal_udp_port)),
            )
        except OSError:
            pass

    def _convert_uwb_bearing(self, raw_yaw: float) -> float:
        return wrap_angle(self.mv_cfg.uwb_yaw_sign * float(raw_yaw) + self.mv_cfg.uwb_yaw_offset_rad)

    def _project_cam_xy_locked(self, cd: Dict[str, Any]) -> Tuple[float, float]:
        yaw_e = math.radians(self.rt_cfg.camera_extrinsic_yaw_deg)
        c_e, s_e = math.cos(yaw_e), math.sin(yaw_e)
        raw_x, raw_y = float(cd["x"]), float(cd["y"])
        cx_b = self.rt_cfg.camera_extrinsic_tx + c_e * raw_x - s_e * raw_y
        cy_b = self.rt_cfg.camera_extrinsic_ty + s_e * raw_x + c_e * raw_y
        return cx_b, cy_b

    @staticmethod
    def _compute_cam_lidar_alignment_locked(
        primary_cam_xy: Optional[Tuple[float, float]],
        clusters: Sequence[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        if primary_cam_xy is None:
            return None
        cx_b, cy_b = float(primary_cam_xy[0]), float(primary_cam_xy[1])
        best_d = 1.5
        best_lidar: Optional[Tuple[float, float]] = None
        for cl in clusters:
            lx = float(cl["x"])
            ly = float(cl["y"])
            d = math.hypot(lx - cx_b, ly - cy_b)
            if d <= best_d:
                best_d = d
                best_lidar = (lx, ly)
        if best_lidar is None:
            return {
                "matched": False,
                "cam_xy": [round(cx_b, 4), round(cy_b, 4)],
                "lidar_xy": None,
                "dx_m": None,
                "dy_m": None,
                "dist_m": None,
                "bearing_diff_deg": None,
            }
        lx, ly = best_lidar
        bearing_diff_deg = math.degrees(
            wrap_angle(math.atan2(ly, lx) - math.atan2(cy_b, cx_b))
        )
        return {
            "matched": True,
            "cam_xy": [round(cx_b, 4), round(cy_b, 4)],
            "lidar_xy": [round(lx, 4), round(ly, 4)],
            "dx_m": round(lx - cx_b, 4),
            "dy_m": round(ly - cy_b, 4),
            "dist_m": round(best_d, 4),
            "bearing_diff_deg": round(bearing_diff_deg, 2),
        }

    def process_packet(
        self,
        pkt: Dict[str, Any],
        wall_now: Optional[float] = None,
        external_det_fn: Optional[Callable[[RobotState, TrackedWorld], List[PedestrianObs]]] = None,
    ) -> Dict[str, Any]:
        """Process one 10 Hz sensor_bridge JSON packet and return telemetry/velocity summary."""
        now = time.time() if wall_now is None else float(wall_now)
        with self._lock:
            self._packet_count += 1
            self._last_rx_wall_t = now
            self._last_pose_prop_t = now

            t_lidar = float(pkt.get("t_lidar", now))
            r_pkt = pkt.get("robot", {})
            robot_mode = int(r_pkt.get("mode", 0))
            self._latest_robot_mode = robot_mode
            vx_b = float(r_pkt.get("vx", 0.0))
            vy_b = float(r_pkt.get("vy", 0.0))
            wz_b = float(r_pkt.get("wz", 0.0))

            if "x" in r_pkt and "y" in r_pkt and "yaw" in r_pkt:
                self._odom_robot = RobotState(
                    x=float(r_pkt["x"]),
                    y=float(r_pkt["y"]),
                    yaw=wrap_angle(float(r_pkt["yaw"])),
                    vx=vx_b,
                    vy=vy_b,
                    omega=wz_b,
                )
            else:
                dt_o = 0.0 if self._last_lidar_t is None else float(np.clip(t_lidar - self._last_lidar_t, 0.0, 0.5))
                nyaw = wrap_angle(self._odom_robot.yaw + wz_b * dt_o)
                c_y, s_y = math.cos(nyaw), math.sin(nyaw)
                self._odom_robot = RobotState(
                    x=self._odom_robot.x + (c_y * vx_b - s_y * vy_b) * dt_o,
                    y=self._odom_robot.y + (s_y * vx_b + c_y * vy_b) * dt_o,
                    yaw=nyaw,
                    vx=vx_b,
                    vy=vy_b,
                    omega=wz_b,
                )
            self._last_lidar_t = t_lidar

            # Check UWB hardware button estop (L1=1, P=4) before any planning
            u_pkt = pkt.get("uwb", {})
            buttons = int(u_pkt.get("buttons", 0))
            if buttons & 0x05:
                self._estopped = True
                self._active = False
                self._send_sink_locked(0.0, 0.0, 0.0, estop=True)
                self._in_scan_fallback = False
                self._scan_fallback_goal = None
                self._reactive.reset_slew()
                self.lease.release(self.LEASE_OWNER)
                self._latest_status.update(
                    active=False,
                    estopped=True,
                    robot_mode=robot_mode,
                    sent_vel=[0.0, 0.0, 0.0],
                    intended_vel=[0.0, 0.0, 0.0],
                    packet_count=self._packet_count,
                    blocked_reason="uwb_button_estop",
                    reactive_state="IDLE",
                    control_mode=str(self.rt_cfg.control_mode),
                    control_owner=self._udp_9998_owner.lower(),
                    control_epoch=int(self._control_epoch),
                )
                self._emit_scan_goal_locked(
                    wall_t=now,
                    t_lidar=t_lidar,
                    seq=int(pkt.get("seq", self._packet_count)),
                    goal_cmd=None,
                    owner_xy=None,
                    motion_blocked=False,
                    blocked_reason="uwb_button_estop",
                )
                return dict(self._latest_status)

            # Build world-frame observations from robot-frame Hesai clusters
            c_r, s_r = math.cos(self._odom_robot.yaw), math.sin(self._odom_robot.yaw)
            clusters = pkt.get("clusters", [])
            dets: List[PedestrianObs] = []
            for idx, cl in enumerate(clusters):
                bx = float(cl["x"])
                by = float(cl["y"])
                wx = self._odom_robot.x + c_r * bx - s_r * by
                wy = self._odom_robot.y + s_r * bx + c_r * by
                dets.append(
                    PedestrianObs(
                        det_id=idx,
                        x=wx,
                        y=wy,
                        range_m=math.hypot(bx, by),
                        bearing_rad=math.atan2(by, bx),
                        in_lidar=True,
                        in_camera=False,
                        appearance_score=0.0,
                    )
                )

            uwb_valid = bool(u_pkt.get("valid", False)) and int(u_pkt.get("joy_mode", 0)) != 0
            uwb_dist = float(u_pkt.get("dist", 0.0))
            raw_yaw = float(u_pkt.get("raw_yaw", 0.0))
            bearing_r = self._convert_uwb_bearing(raw_yaw)
            if "is_new" in u_pkt:
                is_new = bool(u_pkt["is_new"])
            else:
                sig = (uwb_valid, round(uwb_dist, 4), round(raw_yaw, 4), buttons)
                is_new = sig != self._last_uwb_sig
                self._last_uwb_sig = sig
            if is_new:
                self._last_uwb_sample_t = t_lidar

            uwb = UwbReading(
                t_sample=self._last_uwb_sample_t if self._last_uwb_sample_t > 0.0 else t_lidar,
                valid=uwb_valid,
                distance_m=uwb_dist,
                bearing_rad=bearing_r,
                raw_yaw_est_rad=raw_yaw,
                is_new_sample=is_new,
            )

            # Prune expired rejected track IDs
            if self._rejected_track_ids:
                self._rejected_track_ids = {
                    tid: exp_t for tid, exp_t in self._rejected_track_ids.items() if exp_t > now
                }

            # Drain & fuse fresh head camera person detections (UDP 9997) with UWB-gated appearance lock
            self._drain_camera_udp_locked(now)
            cam_fresh = (
                self.rt_cfg.camera_enabled
                and self._last_cam_wall_t is not None
                and (now - self._last_cam_wall_t) <= self.rt_cfg.camera_timeout_s
            )
            cam_debug_summary: List[List[float]] = []
            primary_cam_xy: Optional[Tuple[float, float]] = None
            primary_cam_score: float = -1.0
            cam_world_records: List[Tuple[float, float, Dict[str, Any], float, Optional[float]]] = []
            existing_tracks = getattr(self._perception, "_tracks", {})
            if cam_fresh:
                # Handheld UWB tag sits ~0.25 m closer to robot than torso-center D455 depth + cam_tx(0.30 m)
                uwb_cam_expected = uwb_dist + 0.25
                # Initialize owner HSV color signature ONLY after 2 consecutive frames matching UWB range + bearing
                if self._owner_color_sig is None:
                    best_sig: Optional[List[float]] = None
                    best_err = 0.65
                    for cd in self._last_cam_dets:
                        csig = cd.get("sig")
                        if not csig or len(csig) != 16:
                            continue
                        cx_c, cy_c = self._project_cam_xy_locked(cd)
                        rng_c = math.hypot(cx_c, cy_c)
                        bear_c = math.atan2(cy_c, cx_c)
                        if uwb_valid:
                            d_err = abs(rng_c - uwb_cam_expected)
                            b_err = abs(wrap_angle(bear_c - bearing_r))
                            if d_err < best_err and b_err <= math.radians(35.0):
                                best_err = d_err
                                best_sig = list(csig)
                        elif len(self._last_cam_dets) == 1 and 0.6 <= rng_c <= 4.0:
                            best_sig = list(csig)
                    if best_sig is not None:
                        self._sig_match_streak += 1
                        if self._sig_match_streak >= 2:
                            self._owner_color_sig = best_sig
                    else:
                        self._sig_match_streak = 0

                next_det_id = len(dets)
                sole_cam_det = len(self._last_cam_dets) == 1
                for cd in self._last_cam_dets:
                    cx_b, cy_b = self._project_cam_xy_locked(cd)
                    wx_c = self._odom_robot.x + c_r * cx_b - s_r * cy_b
                    wy_c = self._odom_robot.y + s_r * cx_b + c_r * cy_b
                    rng_c = math.hypot(cx_b, cy_b)
                    csig = cd.get("sig")
                    raw_sim: Optional[float] = None
                    if csig and len(csig) == 16 and self._owner_color_sig is not None:
                        raw_sim = self._color_sig_sim(self._owner_color_sig, csig)
                        app_score = raw_sim
                    else:
                        app_score = float(cd.get("app", 0.0))

                    # Check if this camera detection corresponds to a RUA-rejected or RUA-confirmed track
                    matched_tid: Optional[int] = None
                    best_td = 0.85
                    for tid_k, trk_obj in existing_tracks.items():
                        d_t = math.hypot(float(trk_obj.state[0]) - wx_c, float(trk_obj.state[1]) - wy_c)
                        if d_t < best_td:
                            best_td = d_t
                            matched_tid = int(tid_k)
                    is_rejected_cam = (matched_tid is not None) and (matched_tid in self._rejected_track_ids)
                    is_confirmed_cam = (matched_tid is not None) and (matched_tid == self._confirmed_owner_track_id)

                    if is_rejected_cam:
                        app_score = 0.0
                    elif is_confirmed_cam:
                        app_score = max(app_score, 0.96)
                    elif uwb_valid:
                        d_err_uwb = abs(rng_c - uwb_cam_expected)
                        if d_err_uwb <= 0.65 and (sole_cam_det or (raw_sim is not None and raw_sim >= 0.35)):
                            app_score = max(app_score, 0.78)
                            if (
                                self._owner_color_sig is not None
                                and csig
                                and len(csig) == 16
                                and d_err_uwb <= 0.50
                                and (raw_sim is not None and raw_sim >= 0.40)
                            ):
                                blended = [
                                    0.90 * float(o) + 0.10 * float(n)
                                    for o, n in zip(self._owner_color_sig, csig)
                                ]
                                su = sum(blended[:8])
                                sl = sum(blended[8:16])
                                self._owner_color_sig = (
                                    [v / su for v in blended[:8]] if su > 1e-6 else blended[:8]
                                ) + (
                                    [v / sl for v in blended[8:16]] if sl > 1e-6 else blended[8:16]
                                )
                        elif d_err_uwb > 1.2:
                            app_score = min(app_score, 0.35)
                    elif sole_cam_det and 0.50 <= rng_c <= 4.0:
                        app_score = max(app_score, 0.80)
                        if (
                            self._owner_color_sig is not None
                            and csig
                            and len(csig) == 16
                            and (raw_sim is not None and raw_sim >= 0.40)
                        ):
                            blended = [
                                0.90 * float(o) + 0.10 * float(n)
                                for o, n in zip(self._owner_color_sig, csig)
                            ]
                            su = sum(blended[:8])
                            sl = sum(blended[8:16])
                            self._owner_color_sig = (
                                [v / su for v in blended[:8]] if su > 1e-6 else blended[:8]
                            ) + (
                                [v / sl for v in blended[8:16]] if sl > 1e-6 else blended[8:16]
                            )

                    cam_world_records.append((wx_c, wy_c, cd, app_score, raw_sim))
                    cam_debug_summary.append([round(cx_b, 2), round(cy_b, 2), round(app_score, 2)])
                    if app_score > primary_cam_score:
                        primary_cam_score = app_score
                        primary_cam_xy = (cx_b, cy_b)

                    # Associate with nearest Hesai cluster within 0.85 m (uncalibrated head cam margin)
                    best_i = -1
                    best_d = 0.85
                    for i, existing in enumerate(dets):
                        if existing.in_camera:
                            continue
                        dist_e = math.hypot(existing.x - wx_c, existing.y - wy_c)
                        if dist_e < best_d:
                            best_d = dist_e
                            best_i = i
                    torso_yaw_rad = (
                        wrap_angle(self._odom_robot.yaw + math.radians(float(cd["torso_yaw_base_deg"])))
                        if cd.get("torso_yaw_base_deg") is not None
                        else None
                    )
                    if best_i >= 0:
                        dets[best_i].in_camera = True
                        dets[best_i].appearance_score = max(dets[best_i].appearance_score, app_score)
                        if torso_yaw_rad is not None:
                            dets[best_i].torso_heading = torso_yaw_rad
                    else:
                        dets.append(
                            PedestrianObs(
                                det_id=next_det_id,
                                x=wx_c,
                                y=wy_c,
                                range_m=rng_c,
                                bearing_rad=math.atan2(cy_b, cx_b),
                                in_lidar=False,
                                in_camera=True,
                                appearance_score=app_score,
                                torso_heading=torso_yaw_rad,
                            )
                        )
                        next_det_id += 1

            cam_alignment = self._compute_cam_lidar_alignment_locked(primary_cam_xy, clusters)
            self._latest_status["camera_lidar_alignment"] = cam_alignment
            self._latest_status["camera_active"] = bool(cam_fresh)
            self._latest_status["camera_det_count"] = len(self._last_cam_dets) if cam_fresh else 0
            self._latest_status["camera_packet_count"] = self._cam_packet_count
            self._latest_status["cam_dets"] = cam_debug_summary[:3]

            g_pkt = pkt.get("grid", {})
            # Clear dynamic pedestrian footprints (camera + LiDAR clusters + previous owner) from static obstacle map
            # using a 0.62 m margin to cover uncalibrated D455-to-Hesai offset so owner body never collapses corridor_w to 0.
            clear_circles: List[Tuple[float, float, float]] = [
                (d.x, d.y, 0.62) for d in dets
            ]
            if self._last_owner_xy is not None:
                clear_circles.append((self._last_owner_xy[0], self._last_owner_xy[1], 0.62))
            local_map = HostObstacleGrid.from_local_occ_indices(
                self._odom_robot,
                grid_min_m=float(g_pkt.get("min", -6.0)),
                res_m=float(g_pkt.get("res", 0.10)),
                grid_n=int(g_pkt.get("n", 120)),
                occ_idx=g_pkt.get("occ_idx", []),
                clear_world_circles=clear_circles,
            )

            frame = SensorFrame(
                t=t_lidar,
                robot=self._odom_robot,
                detections=dets,
                uwb=uwb,
                local_map=local_map,
            )
            world = self._perception.update(frame)

            if external_det_fn is not None and self.rt_cfg.camera_enabled:
                extra_dets = external_det_fn(self._odom_robot, world)
                if extra_dets:
                    frame.detections.extend(extra_dets)
                    world = self._perception.update(frame)

            # Enforce RUA owner_feedback (confirm / reject) on TrackedWorld
            if world.owner is not None and int(world.owner.track_id) in self._rejected_track_ids:
                if getattr(self._perception, "_owner_track_id", None) == int(world.owner.track_id):
                    self._perception._owner_track_id = None
                new_crowd = list(world.crowd) + [world.owner]
                world = replace(
                    world,
                    owner=None,
                    owner_locked=False,
                    owner_in_lidar=False,
                    owner_in_camera=False,
                    crowd=new_crowd,
                )
            if self._confirmed_owner_track_id is not None:
                all_people = ([world.owner] if world.owner is not None else []) + list(world.crowd)
                conf_person = next(
                    (p for p in all_people if int(p.track_id) == self._confirmed_owner_track_id),
                    None,
                )
                if conf_person is not None and (world.owner is None or int(world.owner.track_id) != self._confirmed_owner_track_id):
                    self._perception._owner_track_id = self._confirmed_owner_track_id
                    world = replace(
                        world,
                        owner=conf_person,
                        owner_locked=True,
                        owner_in_lidar=bool(conf_person.in_lidar),
                        owner_in_camera=bool(conf_person.in_camera),
                        crowd=[p for p in all_people if int(p.track_id) != self._confirmed_owner_track_id],
                    )

            # Map camera pose/appearance features onto active TrackedPersons for /follow/rua/state candidates
            self._track_cam_features.clear()
            all_tracked = ([world.owner] if world.owner is not None else []) + list(world.crowd)
            for p_trk in all_tracked:
                best_rec = None
                best_rd = 0.95
                for wx_c, wy_c, cd, app_sc, raw_sim_v in cam_world_records:
                    d_rc = math.hypot(float(p_trk.x) - wx_c, float(p_trk.y) - wy_c)
                    if d_rc < best_rd:
                        best_rd = d_rc
                        best_rec = (cd, app_sc, raw_sim_v)
                if best_rec is not None:
                    cd_m, app_sc_m, raw_sim_m = best_rec
                    self._track_cam_features[int(p_trk.track_id)] = {
                        "bbox_xyxy": cd_m.get("bbox_xyxy"),
                        "conf": float(cd_m.get("conf", 1.0)),
                        "reid_score": float(app_sc_m),
                        "hsv_sim": float(raw_sim_m if raw_sim_m is not None else app_sc_m),
                        "torso_yaw_base_deg": cd_m.get("torso_yaw_base_deg"),
                        "pointing_active": bool(cd_m.get("pointing_active", False)),
                        "pointing_yaw_base_deg": cd_m.get("pointing_yaw_base_deg"),
                        "vel_xy": cd_m.get("vel_xy"),
                        "posture_hint": cd_m.get("posture_hint"),
                        "sig": cd_m.get("sig"),
                    }

            self._last_owner_xy = (float(world.owner.x), float(world.owner.y)) if world.owner is not None else None
            self._latest_local_map = local_map
            self._latest_world = world

            if not self._active or self._estopped:
                self._send_sink_locked(0.0, 0.0, 0.0)
                self._reactive.reset_slew()
                inactive_reason = "estop" if self._estopped else "inactive"
                owner_xy_inactive = [round(world.owner.x, 4), round(world.owner.y, 4)] if world.owner is not None else None
                self._latest_status.update(
                    active=False,
                    estopped=bool(self._estopped),
                    robot_mode=robot_mode,
                    owner_locked=bool(world.owner_locked),
                    uwb_bearing_reliable=bool(world.uwb_bearing_reliable),
                    intended_vel=[0.0, 0.0, 0.0],
                    sent_vel=[0.0, 0.0, 0.0],
                    packet_count=self._packet_count,
                    blocked_reason=inactive_reason,
                    reactive_state="IDLE",
                    control_mode=str(self.rt_cfg.control_mode),
                    control_owner=self._udp_9998_owner.lower(),
                    control_epoch=int(self._control_epoch),
                )
                self._emit_scan_goal_locked(
                    wall_t=now,
                    t_lidar=t_lidar,
                    seq=int(pkt.get("seq", self._packet_count)),
                    goal_cmd=None,
                    owner_xy=owner_xy_inactive,
                    motion_blocked=False,
                    blocked_reason=inactive_reason,
                )
                return dict(self._latest_status)

            # Renew lease & execute planner + local obstacle-avoidance velocity step
            ok_lease, holder = self.lease.acquire(self.LEASE_OWNER, now=now)
            if not ok_lease:
                self._active = False
                yielded_nav = (str(holder) == "NAV")
                if yielded_nav:
                    self._yielded_to_nav = True
                else:
                    self._send_sink_locked(0.0, 0.0, 0.0)
                self._in_scan_fallback = False
                self._scan_fallback_goal = None
                self._reactive.reset_slew()
                preempt_reason = f"lease_preempted:{holder}"
                owner_xy_preempt = [round(world.owner.x, 4), round(world.owner.y, 4)] if world.owner is not None else None
                self._latest_status.update(
                    active=False,
                    lease_owner=holder,
                    yielded_to_nav=bool(self._yielded_to_nav),
                    robot_mode=robot_mode,
                    sent_vel=[0.0, 0.0, 0.0],
                    intended_vel=[0.0, 0.0, 0.0],
                    packet_count=self._packet_count,
                    blocked_reason=preempt_reason,
                    reactive_state="IDLE",
                    control_mode=str(self.rt_cfg.control_mode),
                    control_owner=self._udp_9998_owner.lower(),
                    control_epoch=int(self._control_epoch),
                )
                self._emit_scan_goal_locked(
                    wall_t=now,
                    t_lidar=t_lidar,
                    seq=int(pkt.get("seq", self._packet_count)),
                    goal_cmd=None,
                    owner_xy=owner_xy_preempt,
                    motion_blocked=False,
                    blocked_reason=preempt_reason,
                )
                return dict(self._latest_status)

            self._latest_uwb_dist_m = float(uwb_dist) if uwb_valid else None
            self._latest_status.update(
                uwb_dist_m=round(uwb_dist, 2) if uwb_valid else None,
                uwb_bearing_deg=round(math.degrees(bearing_r), 1) if uwb_valid else None,
                owner_sig_locked=(self._owner_color_sig is not None),
            )

            if self.rt_cfg.control_mode in ("reactive", "leash_lead"):
                return self._run_reactive_step_locked(
                    now=now,
                    t_lidar=t_lidar,
                    seq=int(pkt.get("seq", self._packet_count)),
                    robot_mode=robot_mode,
                    world=world,
                    local_map=local_map,
                )

            cmd: GoalPoseCmd = self._planner.plan(world)
            self._executor.reset(self._odom_robot)
            actors: List[HumanGroundTruth] = []
            if world.owner is not None:
                actors.append(
                    HumanGroundTruth(
                        track_id=world.owner.track_id,
                        x=world.owner.x,
                        y=world.owner.y,
                        vx=world.owner.vx,
                        vy=world.owner.vy,
                        heading=world.owner.heading,
                        is_owner=True,
                    )
                )
            for c in world.crowd:
                actors.append(
                    HumanGroundTruth(
                        track_id=c.track_id,
                        x=c.x,
                        y=c.y,
                        vx=c.vx,
                        vy=c.vy,
                        heading=c.heading,
                        is_owner=False,
                    )
                )
            _, audit = self._executor.step(self._odom_robot, cmd, local_map, actors)

            vx_cmd = max(0.0, min(self.mv_cfg.max_vx, float(audit["cmd_vx"])))
            vy_cmd = max(-self.mv_cfg.max_vy, min(self.mv_cfg.max_vy, float(audit["cmd_vy"])))
            wz_cmd = max(-self.mv_cfg.max_vyaw, min(self.mv_cfg.max_vyaw, float(audit["cmd_vyaw"])))

            blocked = ""
            if self.rt_cfg.require_stand_mode and robot_mode != 3:
                blocked = f"robot_mode_{robot_mode}_not_stand"
                out_vx, out_vy, out_wz = 0.0, 0.0, 0.0
            elif self.rt_cfg.dry_run:
                blocked = "dry_run"
                out_vx, out_vy, out_wz = 0.0, 0.0, 0.0
            else:
                out_vx, out_vy, out_wz = vx_cmd, vy_cmd, wz_cmd

            self._send_sink_locked(out_vx, out_vy, out_wz)
            motion_blocked = (not self.rt_cfg.dry_run) and (blocked != "")
            scan_goal_cmd = None if motion_blocked else cmd
            if (
                scan_goal_cmd is not None
                and self.rt_cfg.use_scan_planner
                and math.hypot(
                    scan_goal_cmd.x_goal - self._odom_robot.x,
                    scan_goal_cmd.y_goal - self._odom_robot.y,
                )
                >= 0.30
            ):
                min_clr = max(0.45, float(self.mv_cfg.obstacle_clearance_m))
                px_g, py_g = local_map.project_to_clearance(
                    scan_goal_cmd.x_goal,
                    scan_goal_cmd.y_goal,
                    min_clearance_m=min_clr,
                )
                if px_g != scan_goal_cmd.x_goal or py_g != scan_goal_cmd.y_goal:
                    scan_goal_cmd = replace(scan_goal_cmd, x_goal=px_g, y_goal=py_g)
            owner_xy_active = [round(world.owner.x, 4), round(world.owner.y, 4)] if world.owner is not None else None
            self._emit_scan_goal_locked(
                wall_t=now,
                t_lidar=t_lidar,
                seq=int(pkt.get("seq", self._packet_count)),
                goal_cmd=scan_goal_cmd,
                owner_xy=owner_xy_active,
                motion_blocked=motion_blocked,
                blocked_reason=blocked,
            )
            sent_vel_list = (
                [0.0, 0.0, 0.0]
                if self.rt_cfg.use_scan_planner
                else [round(out_vx, 3), round(out_vy, 3), round(out_wz, 3)]
            )
            self._latest_status.update(
                active=True,
                dry_run=bool(self.rt_cfg.dry_run),
                estopped=False,
                lease_owner=self.LEASE_OWNER,
                robot_mode=robot_mode,
                fsm_state=cmd.state.value,
                owner_locked=bool(world.owner_locked),
                owner_in_lidar=bool(world.owner_in_lidar),
                owner_in_camera=bool(world.owner_in_camera),
                owner_xy=[round(world.owner.x, 2), round(world.owner.y, 2)] if world.owner is not None else None,
                robot_pose=[round(self._odom_robot.x, 2), round(self._odom_robot.y, 2), round(math.degrees(self._odom_robot.yaw), 1)],
                goal_pose=[round(cmd.x_goal, 2), round(cmd.y_goal, 2), round(math.degrees(cmd.yaw_goal), 1)],
                corridor_w=round(float(cmd.corridor_width_m), 2),
                uwb_bearing_reliable=bool(world.uwb_bearing_reliable),
                intended_vel=[round(vx_cmd, 3), round(vy_cmd, 3), round(wz_cmd, 3)],
                sent_vel=sent_vel_list,
                packet_count=self._packet_count,
                blocked_reason=blocked,
                control_mode=str(self.rt_cfg.control_mode),
                control_owner=self._udp_9998_owner.lower(),
                control_epoch=int(self._control_epoch),
                reactive_state="SCAN_PLANNER",
            )
            if self._telemetry_path is not None and (self._packet_count % 2 == 0):
                try:
                    with self._telemetry_path.open("a", encoding="utf-8") as tf:
                        tf.write(json.dumps(self._latest_status, separators=(",", ":")) + "\n")
                except OSError:
                    pass
            return dict(self._latest_status)

    def _run_reactive_step_locked(
        self,
        *,
        now: float,
        t_lidar: Optional[float],
        seq: Optional[int],
        robot_mode: int,
        world: TrackedWorld,
        local_map: Any,
    ) -> Dict[str, Any]:
        # Advance RECLAIM_GUARD -> HOST_REACTIVE once guard window expires
        if self._udp_9998_owner == "RECLAIM_GUARD" and self._guard_until_t is not None:
            guard_span = max(2.0, 4.0 * float(self._reactive_cfg.handoff_guard_s))
            if (self._guard_until_t - now) > guard_span:
                self._guard_until_t = float(now) + float(self._reactive_cfg.handoff_guard_s)
            if now >= self._guard_until_t:
                self._udp_9998_owner = "HOST_REACTIVE"
                self._guard_until_t = None

        scan_max_vx_override: Optional[float] = None
        if self.rt_cfg.control_mode == "leash_lead":
            leash_res: LeashStepResult = self._leash.step(
                now,
                self._odom_robot,
                world,
                local_map,
                uwb_dist_m=self._latest_uwb_dist_m,
                use_scan_planner=bool(self.rt_cfg.use_scan_planner),
                in_scan_fallback=bool(self._in_scan_fallback),
            )
            res: Any = leash_res
            scan_max_vx_override = float(leash_res.scan_max_vx)
            self._latest_rua_meta = {
                "needs_decision": bool(leash_res.needs_decision),
                "decision_reason": str(leash_res.decision_reason),
                "leash_dist_m": leash_res.leash_dist_m,
                "leash_rate_mps": float(leash_res.leash_rate_mps),
                "leash_zone": str(leash_res.leash_zone),
                "front_free_m": float(leash_res.front_free_m),
                "w_left_m": float(leash_res.w_left_m),
                "w_right_m": float(leash_res.w_right_m),
                "doorway_ahead": bool(leash_res.doorway_ahead),
                "junction_ahead": bool(leash_res.junction_ahead),
                "active_intent_action": leash_res.active_intent_action,
                "scan_max_vx": float(leash_res.scan_max_vx),
            }
        else:
            res = self._reactive.step(
                now,
                self._odom_robot,
                world,
                local_map,
                use_scan_planner=bool(self.rt_cfg.use_scan_planner),
                in_scan_fallback=bool(self._in_scan_fallback),
            )

        blocked = ""
        if self.rt_cfg.require_stand_mode and robot_mode != 3:
            blocked = f"robot_mode_{robot_mode}_not_stand"
        elif self.rt_cfg.dry_run:
            blocked = "dry_run"
        motion_blocked = (not self.rt_cfg.dry_run) and (blocked != "")

        scan_goal_cmd: Optional[GoalPoseCmd] = None
        out_vx, out_vy, out_wz = 0.0, 0.0, 0.0

        if self._in_scan_fallback and res.can_reclaim_from_scan:
            self._in_scan_fallback = False
            self._scan_fallback_goal = None
            self._reactive.on_reclaim_from_scan(self._odom_robot)
            self._leash.on_reclaim_from_scan(self._odom_robot)
            self._control_epoch += 1
            if self.rt_cfg.use_scan_planner:
                self._udp_9998_owner = "RECLAIM_GUARD"
                self._guard_until_t = None
            else:
                self._udp_9998_owner = "HOST_REACTIVE"
                self._guard_until_t = None
                if not blocked:
                    out_vx, out_vy, out_wz = float(res.vx), float(res.vy), float(res.wz)
                self._send_sink_locked(out_vx, out_vy, out_wz)
        elif self.rt_cfg.use_scan_planner and (
            self._in_scan_fallback or (res.request_scan_fallback and res.scan_fallback_goal is not None)
        ):
            if not self._in_scan_fallback:
                self._in_scan_fallback = True
                if self._udp_9998_owner == "HOST_REACTIVE":
                    self._send_sink_locked(0.0, 0.0, 0.0)
                if self._udp_9998_owner != "SCAN_PLANNER":
                    self._control_epoch += 1
                self._udp_9998_owner = "SCAN_PLANNER"
                self._guard_until_t = None
            if res.scan_fallback_goal is not None:
                self._scan_fallback_goal = res.scan_fallback_goal
            if (not motion_blocked) and (self._scan_fallback_goal is not None):
                scan_goal_cmd = self._scan_fallback_goal
                if (
                    math.hypot(
                        scan_goal_cmd.x_goal - self._odom_robot.x,
                        scan_goal_cmd.y_goal - self._odom_robot.y,
                    )
                    >= 0.30
                    and local_map is not None
                    and hasattr(local_map, "project_to_clearance")
                ):
                    min_clr = max(0.45, float(self.mv_cfg.obstacle_clearance_m))
                    px_g, py_g = local_map.project_to_clearance(
                        scan_goal_cmd.x_goal,
                        scan_goal_cmd.y_goal,
                        min_clearance_m=min_clr,
                    )
                    if px_g != scan_goal_cmd.x_goal or py_g != scan_goal_cmd.y_goal:
                        scan_goal_cmd = replace(scan_goal_cmd, x_goal=px_g, y_goal=py_g)
        else:
            if self._udp_9998_owner == "HOST_REACTIVE":
                if not blocked:
                    out_vx, out_vy, out_wz = float(res.vx), float(res.vy), float(res.wz)
                self._send_sink_locked(out_vx, out_vy, out_wz)

        if (not self.rt_cfg.dry_run) and (
            blocked != "" or self._udp_9998_owner != "HOST_REACTIVE"
        ):
            self._reactive.reset_slew()
            self._leash.reset_slew()

        owner_xy_active = [round(world.owner.x, 4), round(world.owner.y, 4)] if world.owner is not None else None
        self._emit_scan_goal_locked(
            wall_t=now,
            t_lidar=t_lidar,
            seq=seq,
            goal_cmd=scan_goal_cmd,
            owner_xy=owner_xy_active,
            motion_blocked=motion_blocked,
            blocked_reason=blocked,
            max_vx_override=scan_max_vx_override,
        )

        sent_vel_list = (
            [round(out_vx, 3), round(out_vy, 3), round(out_wz, 3)]
            if (self._udp_9998_owner == "HOST_REACTIVE" and not self.rt_cfg.dry_run)
            else [0.0, 0.0, 0.0]
        )
        self._latest_status.update(
            active=True,
            dry_run=bool(self.rt_cfg.dry_run),
            estopped=False,
            lease_owner=self.LEASE_OWNER,
            robot_mode=robot_mode,
            fsm_state=str(res.reactive_state),
            reactive_state=str(res.reactive_state),
            owner_locked=bool(world.owner_locked),
            owner_in_lidar=bool(world.owner_in_lidar),
            owner_in_camera=bool(world.owner_in_camera),
            owner_xy=[round(world.owner.x, 2), round(world.owner.y, 2)] if world.owner is not None else None,
            robot_pose=[
                round(self._odom_robot.x, 2),
                round(self._odom_robot.y, 2),
                round(math.degrees(self._odom_robot.yaw), 1),
            ],
            goal_pose=[
                round(float(res.anchor_xy[0]), 2),
                round(float(res.anchor_xy[1]), 2),
                round(math.degrees(float(res.goal_yaw)), 1),
            ],
            corridor_w=round(float(res.corridor_w), 2),
            r_des_m=round(float(res.r_des_m), 3),
            theta_des_deg=round(float(res.theta_des_deg), 2),
            owner_heading_deg=round(math.degrees(float(res.owner_heading_rad)), 1),
            tick_ms=round(float(res.tick_ms), 3),
            uwb_bearing_reliable=bool(world.uwb_bearing_reliable),
            intended_vel=[round(float(res.vx), 3), round(float(res.vy), 3), round(float(res.wz), 3)],
            sent_vel=sent_vel_list,
            packet_count=self._packet_count,
            blocked_reason=blocked,
            control_mode=str(self.rt_cfg.control_mode),
            control_owner=self._udp_9998_owner.lower(),
            control_epoch=int(self._control_epoch),
        )
        if self._telemetry_path is not None and (self._packet_count % 2 == 0):
            try:
                with self._telemetry_path.open("a", encoding="utf-8") as tf:
                    tf.write(json.dumps(self._latest_status, separators=(",", ":")) + "\n")
            except OSError:
                pass
        return dict(self._latest_status)

    def control_tick(self, wall_now: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """20 Hz reactive control tick executed between 10 Hz sensor_bridge packets."""
        now = time.time() if wall_now is None else float(wall_now)
        with self._lock:
            if (not self._active) or self._estopped or (self.rt_cfg.control_mode not in ("reactive", "leash_lead")):
                return None
            if self._check_watchdog_locked(now):
                return dict(self._latest_status)
            if self._latest_local_map is None or self._latest_world is None:
                self._send_sink_locked(0.0, 0.0, 0.0)
                self._reactive.reset_slew()
                self._leash.reset_slew()
                return dict(self._latest_status)

            dt_prop = (
                0.0
                if self._last_pose_prop_t is None
                else max(0.0, min(0.15, now - self._last_pose_prop_t))
            )
            self._last_pose_prop_t = now
            if dt_prop > 0.0:
                r = self._odom_robot
                nyaw = wrap_angle(r.yaw + r.omega * dt_prop)
                c_y, s_y = math.cos(nyaw), math.sin(nyaw)
                self._odom_robot = RobotState(
                    x=r.x + (c_y * r.vx - s_y * r.vy) * dt_prop,
                    y=r.y + (s_y * r.vx + c_y * r.vy) * dt_prop,
                    yaw=nyaw,
                    vx=r.vx,
                    vy=r.vy,
                    omega=r.omega,
                )

            self._drain_camera_udp_locked(now)
            cam_fresh = (
                self.rt_cfg.camera_enabled
                and self._last_cam_wall_t is not None
                and (now - self._last_cam_wall_t) <= self.rt_cfg.camera_timeout_s
            )
            self._latest_status["camera_active"] = bool(cam_fresh)
            self._latest_status["camera_det_count"] = len(self._last_cam_dets) if cam_fresh else 0
            self._latest_status["camera_packet_count"] = self._cam_packet_count

            ok_lease, holder = self.lease.acquire(self.LEASE_OWNER, now=now)
            if not ok_lease:
                self._active = False
                yielded_nav = (str(holder) == "NAV")
                if yielded_nav:
                    self._yielded_to_nav = True
                else:
                    self._send_sink_locked(0.0, 0.0, 0.0)
                self._in_scan_fallback = False
                self._scan_fallback_goal = None
                self._reactive.reset_slew()
                preempt_reason = f"lease_preempted:{holder}"
                owner_xy_preempt = (
                    [round(self._latest_world.owner.x, 4), round(self._latest_world.owner.y, 4)]
                    if self._latest_world.owner is not None
                    else None
                )
                self._latest_status.update(
                    active=False,
                    lease_owner=holder,
                    yielded_to_nav=bool(self._yielded_to_nav),
                    robot_mode=self._latest_robot_mode,
                    sent_vel=[0.0, 0.0, 0.0],
                    intended_vel=[0.0, 0.0, 0.0],
                    blocked_reason=preempt_reason,
                    reactive_state="IDLE",
                    control_mode=str(self.rt_cfg.control_mode),
                    control_owner=self._udp_9998_owner.lower(),
                    control_epoch=int(self._control_epoch),
                )
                self._emit_scan_goal_locked(
                    wall_t=now,
                    t_lidar=self._last_lidar_t,
                    seq=None,
                    goal_cmd=None,
                    owner_xy=owner_xy_preempt,
                    motion_blocked=False,
                    blocked_reason=preempt_reason,
                )
                return dict(self._latest_status)

            return self._run_reactive_step_locked(
                now=now,
                t_lidar=self._last_lidar_t,
                seq=None,
                robot_mode=self._latest_robot_mode,
                world=self._latest_world,
                local_map=self._latest_local_map,
            )

    def _check_watchdog_locked(self, now: float) -> bool:
        if not self._active:
            return False
        if self._is_nav_lease_active_locked(now=now):
            self._active = False
            self._yielded_to_nav = True
            self._in_scan_fallback = False
            self._scan_fallback_goal = None
            self._reactive.reset_slew()
            self._leash.reset_slew()
            self._latest_status.update(
                active=False,
                lease_owner="NAV",
                yielded_to_nav=True,
                sent_vel=[0.0, 0.0, 0.0],
                intended_vel=[0.0, 0.0, 0.0],
                blocked_reason="lease_preempted:NAV",
                reactive_state="IDLE",
            )
            self._emit_scan_goal_locked(
                wall_t=now,
                t_lidar=self._last_lidar_t,
                seq=None,
                goal_cmd=None,
                owner_xy=None,
                motion_blocked=False,
                blocked_reason="lease_preempted:NAV",
            )
            return True
        if self._last_rx_wall_t is not None and (now - self._last_rx_wall_t) > self.rt_cfg.sensor_timeout_s:
            self._send_sink_locked(0.0, 0.0, 0.0)
            self._reactive.reset_slew()
            self._leash.reset_slew()
            self._latest_status["sent_vel"] = [0.0, 0.0, 0.0]
            self._latest_status["blocked_reason"] = "sensor_timeout"
            self._emit_scan_goal_locked(
                wall_t=now,
                t_lidar=self._last_lidar_t,
                seq=None,
                goal_cmd=None,
                owner_xy=None,
                motion_blocked=True,
                blocked_reason="sensor_timeout",
            )
            return True
        return False

    def check_watchdog(self, wall_now: Optional[float] = None) -> None:
        """Zero chassis velocity if sensor_bridge UDP stream stalls past sensor_timeout_s."""
        now = time.time() if wall_now is None else float(wall_now)
        with self._lock:
            self._check_watchdog_locked(now)

    @staticmethod
    def _color_sig_sim(sig_a: Sequence[float], sig_b: Sequence[float]) -> float:
        a_u = np.asarray(sig_a[:8], dtype=np.float32)
        b_u = np.asarray(sig_b[:8], dtype=np.float32)
        a_l = np.asarray(sig_a[8:16], dtype=np.float32)
        b_l = np.asarray(sig_b[8:16], dtype=np.float32)
        bc_u = float(np.sum(np.sqrt(np.maximum(0.0, a_u * b_u))))
        bc_l = float(np.sum(np.sqrt(np.maximum(0.0, a_l * b_l))))
        d_u = math.sqrt(max(0.0, 1.0 - min(1.0, bc_u)))
        d_l = math.sqrt(max(0.0, 1.0 - min(1.0, bc_l)))
        return float(max(0.0, min(1.0, math.exp(-2.4 * (0.65 * d_u + 0.35 * d_l)))))

    def ingest_camera_packet(self, cam_pkt: Dict[str, Any], wall_now: Optional[float] = None) -> None:
        """Ingest one camera person-detection packet (from vision_person_node or unit tests)."""
        now_wall = time.time() if wall_now is None else float(wall_now)
        with self._lock:
            self._last_cam_wall_t = now_wall
            self._last_cam_dets = list(cam_pkt.get("dets", []))
            self._cam_packet_count += 1

    def _drain_camera_udp_locked(self, now_wall: float) -> None:
        if self._cam_sock is None:
            return
        latest: Optional[Dict[str, Any]] = None
        while True:
            try:
                raw, _ = self._cam_sock.recvfrom(65535)
            except BlockingIOError:
                break
            except OSError:
                break
            try:
                latest = json.loads(raw.decode("utf-8"))
                self._cam_packet_count += 1
            except Exception:
                continue
        if latest is not None:
            self._last_cam_wall_t = now_wall
            self._last_cam_dets = list(latest.get("dets", []))

    def start_udp_loop(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        if self.rt_cfg.use_scan_planner and self._scan_goal_sock is None:
            self._scan_goal_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.rt_cfg.sensor_udp_host, self.rt_cfg.sensor_udp_port))
        sock.settimeout(0.1)
        self._udp_sock = sock

        if self.rt_cfg.camera_enabled:
            csock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            csock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            csock.bind((self.rt_cfg.sensor_udp_host, self.rt_cfg.camera_udp_port))
            csock.setblocking(False)
            self._cam_sock = csock

        def _loop() -> None:
            while not self._stop_event.is_set():
                try:
                    raw, _ = sock.recvfrom(65535)
                except socket.timeout:
                    self.check_watchdog()
                    continue
                except OSError:
                    break
                try:
                    pkt = json.loads(raw.decode("utf-8"))
                    self.process_packet(pkt)
                except Exception:
                    continue

        self._thread = threading.Thread(target=_loop, name="follow_udp_loop", daemon=True)
        self._thread.start()

        def _ctrl_loop() -> None:
            period = 1.0 / max(1.0, float(self.rt_cfg.control_hz))
            next_t = time.monotonic() + period
            while not self._stop_event.wait(max(0.0, next_t - time.monotonic())):
                next_t += period
                now_m = time.monotonic()
                if next_t < now_m - period:
                    next_t = now_m + period
                try:
                    self.control_tick()
                except Exception:
                    continue

        self._ctrl_thread = threading.Thread(target=_ctrl_loop, name="follow_ctrl_20hz", daemon=True)
        self._ctrl_thread.start()

    def stop_udp_loop(self) -> None:
        self._stop_event.set()
        if self._cam_sock is not None:
            try:
                self._cam_sock.close()
            except OSError:
                pass
            self._cam_sock = None
        if self._udp_sock is not None:
            try:
                self._udp_sock.close()
            except OSError:
                pass
            self._udp_sock = None
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._ctrl_thread is not None:
            self._ctrl_thread.join(timeout=1.5)
            self._ctrl_thread = None
        self.stop()
        if self._scan_goal_sock is not None:
            try:
                self._scan_goal_sock.close()
            except OSError:
                pass
            self._scan_goal_sock = None
