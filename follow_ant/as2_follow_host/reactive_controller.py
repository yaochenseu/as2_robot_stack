"""Single-ESDF 20 Hz reactive accompaniment controller for Unitree As2.

ROS-free, Python 3.8.10 + numpy 1.17.4 compatible implementation containing:
- Unified bounds-aware ESDF clearance & map query helpers
- NetDisplacementHeadingEstimator (chord-based noise/flip-resistant heading)
- SpaceAdaptiveAnchor (continuous corridor_w -> (r_des, theta_des) + 180-deg rescue)
- Vectorized 20 Hz DWA / short-horizon braking-consistent rollout
- On-demand SCAN-Planner corner/stall fallback & reclaim triggers
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from mv_follow.types import (
    FSMState,
    GoalPoseCmd,
    MVConfig,
    RobotState,
    TrackedPerson,
    TrackedWorld,
    YawMode,
    wrap_angle,
)


def _clip_float(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _wrap_angle_np(angles: np.ndarray) -> np.ndarray:
    return (angles + math.pi) % (2.0 * math.pi) - math.pi


def _circular_blend(a: float, b: float, weight_b: float) -> float:
    wb = _clip_float(weight_b, 0.0, 1.0)
    wa = 1.0 - wb
    sx = wa * math.cos(a) + wb * math.cos(b)
    sy = wa * math.sin(a) + wb * math.sin(b)
    if sx * sx + sy * sy < 1e-12:
        return wrap_angle(a)
    return wrap_angle(math.atan2(sy, sx))


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    denom = edge1 - edge0
    if abs(denom) < 1e-9:
        return 1.0 if x >= edge1 else 0.0
    t = _clip_float((x - edge0) / denom, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# Unified Bounds-Aware ESDF Clearance & Map Helpers
# ---------------------------------------------------------------------------


def _grid_outside_clearance(local_map: Any) -> float:
    if hasattr(local_map, "rects") or hasattr(local_map, "circles"):
        return 0.0
    x_min = float(local_map.x_min)
    y_min = float(local_map.y_min)
    res = max(1e-6, float(getattr(local_map, "resolution", getattr(local_map, "res", 0.10))))
    df = local_map.dist_field
    h, w = df.shape
    x_max = float(getattr(local_map, "x_max", x_min + w * res))
    y_max = float(getattr(local_map, "y_max", y_min + h * res))
    return float(math.hypot(x_max - x_min, y_max - y_min))


def query_clearance(local_map: Any, x: float, y: float) -> float:
    """Unified bounds-aware static obstacle clearance at world point (x, y)."""
    if local_map is None:
        return 10.0
    if hasattr(local_map, "dist_field") and hasattr(local_map, "x_min"):
        x_min = float(local_map.x_min)
        y_min = float(local_map.y_min)
        res = max(1e-6, float(getattr(local_map, "resolution", getattr(local_map, "res", 0.10))))
        df = local_map.dist_field
        h, w = df.shape
        ix = int(math.floor((float(x) - x_min) / res))
        iy = int(math.floor((float(y) - y_min) / res))
        if 0 <= ix < w and 0 <= iy < h:
            return float(df[iy, ix])
        return _grid_outside_clearance(local_map)

    if hasattr(local_map, "in_bounds") and hasattr(local_map, "is_occupied"):
        if (not local_map.in_bounds(x, y)) and (not local_map.is_occupied(x, y)):
            return 10.0
    if hasattr(local_map, "clearance"):
        return float(local_map.clearance(x, y))
    if hasattr(local_map, "is_occupied"):
        return 0.0 if local_map.is_occupied(x, y) else 10.0
    return 10.0


def query_clearance_batch(local_map: Any, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Vectorized bounds-aware static obstacle clearance across arrays (xs, ys)."""
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    shape = x_arr.shape
    if local_map is None:
        return np.full(shape, 10.0, dtype=np.float64)

    if hasattr(local_map, "dist_field") and hasattr(local_map, "x_min"):
        x_min = float(local_map.x_min)
        y_min = float(local_map.y_min)
        res = max(1e-6, float(getattr(local_map, "resolution", getattr(local_map, "res", 0.10))))
        df = local_map.dist_field
        h, w = df.shape
        outside_val = _grid_outside_clearance(local_map)

        x_flat = x_arr.ravel()
        y_flat = y_arr.ravel()
        ix = np.floor((x_flat - x_min) / res).astype(np.int64)
        iy = np.floor((y_flat - y_min) / res).astype(np.int64)
        in_b = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        out = np.full(x_flat.shape, outside_val, dtype=np.float64)
        if np.any(in_b):
            out[in_b] = df[iy[in_b], ix[in_b]]
        return out.reshape(shape)

    x_flat = x_arr.ravel()
    y_flat = y_arr.ravel()
    vals = np.array(
        [query_clearance(local_map, float(px), float(py)) for px, py in zip(x_flat, y_flat)],
        dtype=np.float64,
    )
    return vals.reshape(shape)


def query_los(
    local_map: Any,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    pad_m: float = 0.05,
) -> bool:
    """Bounds-aware static line-of-sight check between (x0, y0) and (x1, y1)."""
    if local_map is None:
        return True
    if hasattr(local_map, "line_of_sight"):
        try:
            return bool(local_map.line_of_sight(float(x0), float(y0), float(x1), float(y1), pad_m=float(pad_m)))
        except TypeError:
            return bool(local_map.line_of_sight(float(x0), float(y0), float(x1), float(y1)))
    dist = math.hypot(x1 - x0, y1 - y0)
    n_steps = max(2, int(math.ceil(dist / 0.05)) + 1)
    ts = np.linspace(0.0, 1.0, n_steps)
    xs = x0 + ts * (x1 - x0)
    ys = y0 + ts * (y1 - y0)
    clrs = query_clearance_batch(local_map, xs, ys)
    return bool(np.all(clrs >= pad_m))


def query_los_batch(
    local_map: Any,
    x0: float,
    y0: float,
    x1_arr: np.ndarray,
    y1_arr: np.ndarray,
    pad_m: float = 0.05,
) -> np.ndarray:
    """Vectorized static line-of-sight check from (x0, y0) to each (x1, y1)."""
    x1 = np.asarray(x1_arr, dtype=np.float64)
    y1 = np.asarray(y1_arr, dtype=np.float64)
    n = x1.size
    if local_map is None or n == 0:
        return np.ones(x1.shape, dtype=bool)
    if hasattr(local_map, "dist_field") and hasattr(local_map, "x_min"):
        max_d = float(np.max(np.hypot(x1 - x0, y1 - y0)))
        n_steps = max(2, min(40, int(math.ceil(max_d / 0.10)) + 1))
        ts = np.linspace(0.0, 1.0, n_steps, dtype=np.float64)[None, :]
        xs = x0 + ts * (x1[:, None] - x0)
        ys = y0 + ts * (y1[:, None] - y0)
        clrs = query_clearance_batch(local_map, xs, ys)
        thresh = max(float(pad_m), 1e-9)
        return np.all(clrs >= thresh, axis=1)
    return np.array(
        [query_los(local_map, x0, y0, float(px), float(py), pad_m=pad_m) for px, py in zip(x1.ravel(), y1.ravel())],
        dtype=bool,
    ).reshape(x1.shape)


def query_corridor_widths(
    local_map: Any,
    x: float,
    y: float,
    heading: float,
    max_probe: float = 4.0,
) -> Tuple[float, float]:
    """Query (w_left, w_right) perpendicular to heading."""
    if local_map is None:
        return (float(max_probe), float(max_probe))
    if hasattr(local_map, "corridor_widths"):
        try:
            wl, wr = local_map.corridor_widths(float(x), float(y), float(heading), max_probe=float(max_probe))
        except TypeError:
            wl, wr = local_map.corridor_widths(float(x), float(y), float(heading))
        return (float(wl), float(wr))

    step = 0.05
    n_steps = int(math.floor(max_probe / step))
    ds = np.arange(0, n_steps + 1, dtype=np.float64) * step
    lx, ly = -math.sin(heading), math.cos(heading)
    rx, ry = math.sin(heading), -math.cos(heading)
    cl_l = query_clearance_batch(local_map, x + ds * lx, y + ds * ly)
    cl_r = query_clearance_batch(local_map, x + ds * rx, y + ds * ry)
    hit_l = np.where(cl_l <= 0.05)[0]
    hit_r = np.where(cl_r <= 0.05)[0]
    wl = float(ds[int(hit_l[0])]) if hit_l.size > 0 else float(max_probe)
    wr = float(ds[int(hit_r[0])]) if hit_r.size > 0 else float(max_probe)
    return (wl, wr)


def query_project_to_clearance(
    local_map: Any,
    gx: float,
    gy: float,
    min_clearance_m: float = 0.45,
    max_search_m: float = 1.20,
) -> Tuple[float, float]:
    """Project (gx, gy) to nearest cell/point with clearance >= min_clearance_m."""
    if local_map is None:
        return (float(gx), float(gy))
    if query_clearance(local_map, gx, gy) >= min_clearance_m:
        return (float(gx), float(gy))
    if hasattr(local_map, "project_to_clearance"):
        try:
            px, py = local_map.project_to_clearance(
                float(gx),
                float(gy),
                min_clearance_m=float(min_clearance_m),
                max_search_m=float(max_search_m),
            )
            return (float(px), float(py))
        except TypeError:
            px, py = local_map.project_to_clearance(float(gx), float(gy))
            return (float(px), float(py))

    if hasattr(local_map, "dist_field") and hasattr(local_map, "x_min"):
        x_min = float(local_map.x_min)
        y_min = float(local_map.y_min)
        res = max(1e-6, float(getattr(local_map, "resolution", getattr(local_map, "res", 0.10))))
        df = local_map.dist_field
        h, w = df.shape
        ix = int(math.floor((gx - x_min) / res))
        iy = int(math.floor((gy - y_min) / res))
        if not (0 <= ix < w and 0 <= iy < h):
            return (float(gx), float(gy))
        r_cells = max(1, int(math.ceil(max_search_m / res)))
        x0 = max(0, ix - r_cells)
        x1 = min(w - 1, ix + r_cells)
        y0 = max(0, iy - r_cells)
        y1 = min(h - 1, iy + r_cells)
        sub = df[y0 : y1 + 1, x0 : x1 + 1]
        ok_y, ok_x = np.where(sub >= min_clearance_m)
        if ok_y.size == 0:
            flat_idx = int(np.argmax(sub))
            best_dy, best_dx = divmod(flat_idx, sub.shape[1])
            return (
                float(x_min + (x0 + best_dx + 0.5) * res),
                float(y_min + (y0 + best_dy + 0.5) * res),
            )
        gy_idx = y0 + ok_y
        gx_idx = x0 + ok_x
        d2 = (gx_idx - ix) ** 2 + (gy_idx - iy) ** 2
        best = int(np.argmin(d2))
        return (
            float(x_min + (int(gx_idx[best]) + 0.5) * res),
            float(y_min + (int(gy_idx[best]) + 0.5) * res),
        )

    best_pt = (float(gx), float(gy))
    best_clr = query_clearance(local_map, gx, gy)
    for r in (0.25, 0.50, 0.75, 1.00, 1.20):
        for k in range(12):
            ang = 2.0 * math.pi * k / 12.0
            cx = gx + r * math.cos(ang)
            cy = gy + r * math.sin(ang)
            c = query_clearance(local_map, cx, cy)
            if c >= min_clearance_m:
                return (float(cx), float(cy))
            if c > best_clr:
                best_clr = c
                best_pt = (float(cx), float(cy))
    return best_pt


# ---------------------------------------------------------------------------
# Frozen §4.1 Configuration & Result Contracts
# ---------------------------------------------------------------------------


@dataclass
class ReactiveConfig:
    """Configuration for 20 Hz single-ESDF reactive accompaniment controller."""

    # Velocity limits (synced from MVConfig)
    max_vx: float = 0.50
    max_vy: float = 0.25
    max_vyaw: float = 0.80

    # Anchor / side preferences (synced from MVConfig)
    desired_dist_m: float = 1.58
    preferred_side: int = 1

    # Control timing
    dt_ctrl: float = 0.05
    horizon_s: float = 1.0
    n_substeps: int = 10

    # Slew-rate limits
    max_ax_mps2: float = 1.2
    max_ax_decel_mps2: float = 1.6
    max_ay_mps2: float = 0.8
    max_awz_radps2: float = 2.0

    # Twin-cylinder As2 geometry
    twin_cyl_radius: float = 0.25
    twin_cyl_offset: float = 0.18

    # Clearances, heading, anchor, and fallback parameters
    hard_obs_clearance_m: float = 0.28
    soft_obs_clearance_m: float = 0.55
    human_hard_clearance_m: float = 0.65
    human_soft_clearance_m: float = 0.85
    crowd_hard_clearance_m: float = 0.50
    chord_min_m: float = 0.45
    lead_min_m: float = 0.60
    lead_max_m: float = 1.00
    wide_corridor_m: float = 3.0
    narrow_corridor_m: float = 1.0
    wide_r_des_m: float = 1.58
    narrow_r_des_m: float = 1.05
    wide_theta_deg: float = 55.0
    mid_theta_deg: float = 85.0
    narrow_theta_deg: float = 135.0
    facing_deadband_deg: float = 8.0
    handoff_guard_s: float = 0.15
    stall_fallback_s: float = 1.5
    reclaim_dwell_s: float = 0.30
    occlusion_lost_timeout_s: float = 0.45
    reacquire_max_duration_s: float = 2.2
    min_fallback_duration_s: float = 0.60
    max_fallback_duration_s: float = 6.0
    enable_scan_fallback: bool = True
    stationary_comfort_min_m: float = 0.72
    stationary_comfort_max_m: float = 2.05

    @classmethod
    def from_mv_and_dict(
        cls,
        mv_cfg: MVConfig,
        raw: Optional[Dict[str, Any]] = None,
    ) -> "ReactiveConfig":
        """Build ReactiveConfig from MVConfig plus optional reactive_config dict."""
        kwargs: Dict[str, Any] = {
            "max_vx": float(mv_cfg.max_vx),
            "max_vy": float(mv_cfg.max_vy),
            "max_vyaw": float(mv_cfg.max_vyaw),
            "desired_dist_m": float(mv_cfg.desired_dist_m),
            "preferred_side": 1 if int(mv_cfg.preferred_side) >= 0 else -1,
            "twin_cyl_radius": float(mv_cfg.twin_cyl_radius),
            "twin_cyl_offset": float(mv_cfg.twin_cyl_offset),
            "occlusion_lost_timeout_s": float(mv_cfg.occlusion_lost_timeout_s),
            "reacquire_max_duration_s": float(mv_cfg.reacquire_max_duration_s),
        }
        if raw:
            valid_fields = {f.name: f for f in fields(cls)}
            mv_synced = {"max_vx", "max_vy", "max_vyaw", "desired_dist_m", "preferred_side"}
            for key, val in raw.items():
                if key not in valid_fields or key in mv_synced or val is None:
                    continue
                if key in ("n_substeps",):
                    kwargs[key] = max(1, int(val))
                elif key in ("enable_scan_fallback",):
                    kwargs[key] = bool(val)
                else:
                    kwargs[key] = float(val)
        return cls(**kwargs)


@dataclass
class ReactiveStepResult:
    """Single 20 Hz step output from ReactiveController."""

    vx: float
    vy: float
    wz: float
    reactive_state: str
    anchor_xy: Tuple[float, float]
    goal_yaw: float
    corridor_w: float
    r_des_m: float
    theta_des_deg: float
    owner_heading_rad: float
    lead_xy: Tuple[float, float]
    request_scan_fallback: bool
    scan_fallback_goal: Optional[GoalPoseCmd]
    can_reclaim_from_scan: bool
    tick_ms: float
    best_cost: float
    feasible_count: int


# ---------------------------------------------------------------------------
# Net-Displacement Chord Heading Estimator (§5.1)
# ---------------------------------------------------------------------------


class NetDisplacementHeadingEstimator:
    """Noise-robust net-displacement chord heading with 180-deg flip & jump guards."""

    def __init__(self, chord_min_m: float = 0.45) -> None:
        self.chord_min_m = float(chord_min_m)
        self.anchor_xy: Optional[Tuple[float, float]] = None
        self.prev_obs_xy: Optional[Tuple[float, float]] = None
        self.heading_rad: float = 0.0
        self.speed_ema_mps: float = 0.0
        self.is_stationary: bool = True
        self.initialized: bool = False
        self._low_speed_since_t: Optional[float] = None

    def reset(self, robot: Optional[RobotState] = None) -> None:
        self.anchor_xy = None
        self.prev_obs_xy = None
        self.heading_rad = wrap_angle(float(robot.yaw)) if robot is not None else 0.0
        self.speed_ema_mps = 0.0
        self.is_stationary = True
        self.initialized = False
        self._low_speed_since_t = None

    def update(
        self,
        now: float,
        owner: TrackedPerson,
        robot: RobotState,
        trusted: bool,
    ) -> Tuple[float, float, bool]:
        ox = float(owner.x)
        oy = float(owner.y)
        ovx = float(owner.vx)
        ovy = float(owner.vy)
        speed_inst = math.hypot(ovx, ovy)

        if (not self.initialized) or (self.anchor_xy is None) or (self.prev_obs_xy is None):
            self.anchor_xy = (ox, oy)
            self.prev_obs_xy = (ox, oy)
            init_h = float(owner.heading) if math.isfinite(owner.heading) else float(robot.yaw)
            self.heading_rad = wrap_angle(init_h)
            self.speed_ema_mps = speed_inst
            self.is_stationary = self.speed_ema_mps <= 0.14
            self._low_speed_since_t = float(now) if self.is_stationary else None
            self.initialized = True
            return (self.heading_rad, self.speed_ema_mps, self.is_stationary)

        self.speed_ema_mps = 0.70 * self.speed_ema_mps + 0.30 * speed_inst

        # Single-tick jump guard (>= 1.2 m): do NOT flip heading; re-anchor
        step_disp = math.hypot(ox - self.prev_obs_xy[0], oy - self.prev_obs_xy[1])
        self.prev_obs_xy = (ox, oy)
        if step_disp >= 1.2:
            self.anchor_xy = (ox, oy)

        ax, ay = self.anchor_xy
        dx = ox - ax
        dy = oy - ay
        chord = math.hypot(dx, dy)

        if chord >= self.chord_min_m and trusted:
            chord_h = math.atan2(dy, dx)
            diff_h = abs(wrap_angle(chord_h - self.heading_rad))
            ekf_aligns = (
                speed_inst >= 0.20
                and abs(wrap_angle(math.atan2(ovy, ovx) - chord_h)) <= math.radians(60.0)
            )
            # 180-deg flip defense
            if diff_h > math.radians(135.0) and chord < 0.70 and (not ekf_aligns):
                pass
            else:
                self.heading_rad = _circular_blend(self.heading_rad, chord_h, 0.70)
                self.anchor_xy = (ox, oy)

        # Stationary hysteresis
        if self.is_stationary:
            if (self.speed_ema_mps >= 0.24) or (
                trusted and chord >= self.chord_min_m and self.speed_ema_mps >= 0.18
            ):
                self.is_stationary = False
                self._low_speed_since_t = None
        else:
            if self.speed_ema_mps <= 0.14:
                if self._low_speed_since_t is None:
                    self._low_speed_since_t = float(now)
                elif (float(now) - self._low_speed_since_t) >= 0.30:
                    self.is_stationary = True
            else:
                self._low_speed_since_t = None

        return (self.heading_rad, self.speed_ema_mps, self.is_stationary)


# ---------------------------------------------------------------------------
# Continuous Space-Adaptive Anchor (§5.2)
# ---------------------------------------------------------------------------


class SpaceAdaptiveAnchor:
    """Continuous corridor-width -> (r_des, theta_des) with 180-deg narrow rescue."""

    def __init__(self, cfg: ReactiveConfig) -> None:
        self.cfg = cfg
        self.w_smooth: float = 4.0
        self._w_initialized: bool = False
        self.current_side: int = 1 if cfg.preferred_side >= 0 else -1
        self._last_pref_side: int = self.current_side

    def reset(self) -> None:
        self.w_smooth = 4.0
        self._w_initialized = False
        self.current_side = 1 if self.cfg.preferred_side >= 0 else -1
        self._last_pref_side = self.current_side

    def sync_preferred_side(self, preferred_side: int) -> None:
        side = 1 if int(preferred_side) >= 0 else -1
        if side != self._last_pref_side:
            self._last_pref_side = side
            self.current_side = side

    def measure_corridor_width(
        self,
        local_map: Any,
        ox: float,
        oy: float,
        heading_rad: float,
    ) -> float:
        c_h = math.cos(heading_rad)
        s_h = math.sin(heading_rad)
        wl0, wr0 = query_corridor_widths(local_map, ox, oy, heading_rad, max_probe=4.0)
        w_min = wl0 + wr0
        for dist_ahead in (0.75, 1.50):
            px = ox + dist_ahead * c_h
            py = oy + dist_ahead * s_h
            if query_los(local_map, ox, oy, px, py, pad_m=0.02):
                wl_p, wr_p = query_corridor_widths(local_map, px, py, heading_rad, max_probe=4.0)
                w_min = min(w_min, wl_p + wr_p)

        w_raw = _clip_float(w_min, 0.60, 8.0)
        if not self._w_initialized:
            self.w_smooth = w_raw
            self._w_initialized = True
        else:
            alpha = 0.45 if w_raw < self.w_smooth else 0.18
            self.w_smooth = (1.0 - alpha) * self.w_smooth + alpha * w_raw
        return self.w_smooth

    def map_r_theta(
        self,
        corridor_w: float,
        is_stationary: bool,
    ) -> Tuple[float, float]:
        cfg = self.cfg
        s_r = _clip_float(
            (cfg.wide_corridor_m - corridor_w) / max(1e-6, cfg.wide_corridor_m - cfg.narrow_corridor_m),
            0.0,
            1.0,
        )
        h_r = s_r * s_r * (3.0 - 2.0 * s_r)
        r_des = cfg.wide_r_des_m - h_r * (cfg.wide_r_des_m - cfg.narrow_r_des_m)

        if corridor_w >= cfg.wide_corridor_m:
            theta_des = cfg.wide_theta_deg
        elif corridor_w >= 1.85:
            t1 = _smoothstep(cfg.wide_corridor_m, 1.85, corridor_w)
            theta_des = cfg.wide_theta_deg + t1 * (cfg.mid_theta_deg - cfg.wide_theta_deg)
        elif corridor_w >= 1.05:
            t2 = _smoothstep(1.85, 1.05, corridor_w)
            theta_des = cfg.mid_theta_deg + t2 * (cfg.narrow_theta_deg - cfg.mid_theta_deg)
        else:
            theta_des = cfg.narrow_theta_deg

        if is_stationary and corridor_w >= 1.60:
            theta_des = _clip_float(theta_des, 50.0, 70.0)

        return (float(r_des), float(theta_des))

    @staticmethod
    def _effective_lead_xy(
        ox: float,
        oy: float,
        lead_xy: Tuple[float, float],
        theta_deg: float,
    ) -> Tuple[float, float]:
        """Taper forward lead smoothly to 0 as theta approaches 180 deg single-file."""
        ath = abs(theta_deg)
        if ath <= 95.0:
            return lead_xy
        alpha = _clip_float((180.0 - ath) / 85.0, 0.0, 1.0)
        return (
            ox + alpha * (lead_xy[0] - ox),
            oy + alpha * (lead_xy[1] - oy),
        )

    def compute_anchor(
        self,
        local_map: Any,
        robot: RobotState,
        ox: float,
        oy: float,
        heading_rad: float,
        lead_xy: Tuple[float, float],
        is_stationary: bool,
    ) -> Tuple[Tuple[float, float], float, float, float]:
        """Return (anchor_xy, corridor_w, r_des_m, theta_des_deg) guaranteed collision-free."""
        corridor_w = self.measure_corridor_width(local_map, ox, oy, heading_rad)
        r_des, theta_des = self.map_r_theta(corridor_w, is_stationary)

        # Evaluate nominal anchor a0 on preferred/current side
        ref_x, ref_y = self._effective_lead_xy(ox, oy, lead_xy, theta_des)
        ang0 = heading_rad + float(self.current_side) * math.radians(theta_des)
        a0x = ref_x + r_des * math.cos(ang0)
        a0y = ref_y + r_des * math.sin(ang0)
        d_own_0 = math.hypot(a0x - ox, a0y - oy)
        clr0 = query_clearance(local_map, a0x, a0y)
        if (
            clr0 >= 0.40
            and d_own_0 >= 0.72
            and query_los(local_map, a0x, a0y, ox, oy, pad_m=0.05)
            and query_los(local_map, robot.x, robot.y, a0x, a0y, pad_m=0.22)
        ):
            return ((float(a0x), float(a0y)), corridor_w, r_des, theta_des)

        # Fallback ring across r in [0.85, r_des] and theta up to 180 deg centerline
        r_vals: List[float] = [r_des]
        for rv in (0.5 * (r_des + 0.85), 1.10, 0.95, 0.85):
            rc = _clip_float(rv, 0.85, max(0.85, r_des))
            if all(abs(rc - ex) > 0.04 for ex in r_vals):
                r_vals.append(rc)

        th_start = max(45.0, min(theta_des, 135.0) - 20.0)
        th_vals: List[float] = [theta_des]
        cur_th = th_start
        while cur_th <= 180.0 + 1e-6:
            th_vals.append(min(180.0, cur_th))
            cur_th += 12.0
        for must_th in (90.0, 120.0, 135.0, 155.0, 170.0, 180.0):
            if all(abs(must_th - ex) > 1.0 for ex in th_vals):
                th_vals.append(must_th)

        cand_x_l: List[float] = []
        cand_y_l: List[float] = []
        cand_r_l: List[float] = []
        cand_th_l: List[float] = []
        cand_side_l: List[int] = []

        for side in (self.current_side, -self.current_side):
            for th in th_vals:
                if side != self.current_side and th >= 179.5:
                    continue
                rx_e, ry_e = self._effective_lead_xy(ox, oy, lead_xy, th)
                ang = heading_rad + float(side) * math.radians(th)
                ca, sa = math.cos(ang), math.sin(ang)
                for r in r_vals:
                    cand_x_l.append(rx_e + r * ca)
                    cand_y_l.append(ry_e + r * sa)
                    cand_r_l.append(r)
                    cand_th_l.append(th)
                    cand_side_l.append(side)

        cx_arr = np.array(cand_x_l, dtype=np.float64)
        cy_arr = np.array(cand_y_l, dtype=np.float64)
        r_arr = np.array(cand_r_l, dtype=np.float64)
        th_arr = np.array(cand_th_l, dtype=np.float64)
        side_arr = np.array(cand_side_l, dtype=np.int64)

        clrs = query_clearance_batch(local_map, cx_arr, cy_arr)
        d_owns = np.hypot(cx_arr - ox, cy_arr - oy)
        los_rob = query_los_batch(local_map, robot.x, robot.y, cx_arr, cy_arr, pad_m=0.22)
        side_pen = np.where(side_arr != self.current_side, 0.35, 0.0)
        rob_los_pen = np.where(los_rob, 0.0, 0.85)
        costs = (
            1.4 * np.abs(r_arr - r_des)
            + 0.025 * np.abs(th_arr - theta_des)
            + side_pen
            + rob_los_pen
            + 0.20 * np.maximum(0.0, 0.55 - clrs)
        )

        t1_mask = (clrs >= 0.40) & (d_owns >= 0.72)
        t1_idxs = np.where(t1_mask)[0]
        if t1_idxs.size > 0:
            los_own_t1 = query_los_batch(local_map, ox, oy, cx_arr[t1_idxs], cy_arr[t1_idxs], pad_m=0.05)
            t1_ok = t1_idxs[los_own_t1]
            if t1_ok.size > 0:
                best_t1 = int(t1_ok[int(np.argmin(costs[t1_ok]))])
                self.current_side = int(side_arr[best_t1])
                return ((float(cx_arr[best_t1]), float(cy_arr[best_t1])), corridor_w, r_des, theta_des)

        all_t2 = np.where((clrs >= self.cfg.hard_obs_clearance_m) & (d_owns >= 0.65))[0]
        if all_t2.size > 0:
            los_own_t2 = query_los_batch(local_map, ox, oy, cx_arr[all_t2], cy_arr[all_t2], pad_m=0.02)
            t2_ok = all_t2[los_own_t2]
            if t2_ok.size > 0:
                best_t2 = int(t2_ok[int(np.argmin(costs[t2_ok]))])
                self.current_side = int(side_arr[best_t2])
                return ((float(cx_arr[best_t2]), float(cy_arr[best_t2])), corridor_w, r_des, theta_des)

        # Tier 3 ultimate fallback: guaranteed non-empty rescue (never deadlocks)
        c_h, s_h = math.cos(heading_rad), math.sin(heading_rad)
        fb_x = ox - max(0.85, r_des) * c_h
        fb_y = oy - max(0.85, r_des) * s_h
        px, py = query_project_to_clearance(
            local_map,
            fb_x,
            fb_y,
            min_clearance_m=self.cfg.hard_obs_clearance_m,
            max_search_m=1.20,
        )
        if query_clearance(local_map, px, py) < self.cfg.hard_obs_clearance_m:
            # Project from owner or keep robot current pose
            px2, py2 = query_project_to_clearance(
                local_map,
                ox,
                oy,
                min_clearance_m=self.cfg.hard_obs_clearance_m,
                max_search_m=1.20,
            )
            if query_clearance(local_map, px2, py2) >= query_clearance(local_map, robot.x, robot.y):
                px, py = px2, py2
            else:
                px, py = float(robot.x), float(robot.y)
        return ((float(px), float(py)), corridor_w, r_des, theta_des)


# ---------------------------------------------------------------------------
# 20 Hz Reactive Controller (§4.1, §4.2, §4.3)
# ---------------------------------------------------------------------------


class ReactiveController:
    """Single-ESDF 20 Hz vectorized DWA controller with SCAN-Planner corner fallback."""

    def __init__(self, cfg: ReactiveConfig) -> None:
        self.cfg = cfg
        self._heading_est = NetDisplacementHeadingEstimator(chord_min_m=cfg.chord_min_m)
        self._anchor = SpaceAdaptiveAnchor(cfg)
        self._synced_desired_dist: float = float(cfg.desired_dist_m)
        self.reset(None)

    def reset(self, robot: Optional[RobotState] = None) -> None:
        self._heading_est.reset(robot)
        self._anchor.reset()
        self._pvx: float = 0.0
        self._pvy: float = 0.0
        self._pwz: float = 0.0
        self._last_step_t: Optional[float] = None
        self._settled: bool = False
        self._facing_locked: bool = False
        self._breadcrumbs: List[Tuple[float, float]] = []
        self._last_owner_pos: Optional[Tuple[float, float]] = None
        self._last_seen_edge_sign: float = 1.0
        self._stall_elapsed: float = 0.0
        self._reacquire_elapsed: float = 0.0
        self._fallback_elapsed: float = 0.0
        self._reclaim_clear_elapsed: float = 0.0

    def reset_slew(self) -> None:
        """Zero previous commanded velocities and step timestamp without clearing tracking state."""
        self._pvx = 0.0
        self._pvy = 0.0
        self._pwz = 0.0
        self._last_step_t = None

    def on_reclaim_from_scan(self, robot: Optional[RobotState] = None) -> None:
        """Reset slew velocity & fallback/stall timers while preserving heading & corridor_w."""
        self.reset_slew()
        self._settled = False
        self._facing_locked = False
        self._stall_elapsed = 0.0
        self._reacquire_elapsed = 0.0
        self._fallback_elapsed = 0.0
        self._reclaim_clear_elapsed = 0.0

    def sync_mv_config(self, mv_cfg: MVConfig) -> None:
        """Update MVConfig-derived limits in-place without resetting tracking state."""
        self.cfg.max_vx = float(mv_cfg.max_vx)
        self.cfg.max_vy = float(mv_cfg.max_vy)
        self.cfg.max_vyaw = float(mv_cfg.max_vyaw)
        self.cfg.preferred_side = 1 if int(mv_cfg.preferred_side) >= 0 else -1
        new_des = float(mv_cfg.desired_dist_m)
        if abs(new_des - self._synced_desired_dist) > 1e-6:
            self.cfg.wide_r_des_m = new_des
            self._synced_desired_dist = new_des
        self.cfg.desired_dist_m = new_des
        self._anchor.sync_preferred_side(self.cfg.preferred_side)

    def _compute_dt_slew(self, now: float) -> float:
        if self._last_step_t is None:
            dt_slew = float(self.cfg.dt_ctrl)
        else:
            dt_slew = max(0.005, min(0.15, float(now) - self._last_step_t))
        self._last_step_t = float(now)
        return dt_slew

    def _slew_bounds(self, dt_slew: float) -> Tuple[float, float, float, float, float, float]:
        cfg = self.cfg
        vx_min = max(0.0, self._pvx - cfg.max_ax_decel_mps2 * dt_slew)
        vx_max = min(cfg.max_vx, self._pvx + cfg.max_ax_mps2 * dt_slew)
        if vx_min > vx_max:
            vx_min = vx_max

        vy_min = max(-cfg.max_vy, self._pvy - cfg.max_ay_mps2 * dt_slew)
        vy_max = min(cfg.max_vy, self._pvy + cfg.max_ay_mps2 * dt_slew)
        if vy_min > vy_max:
            vy_min = vy_max

        wz_min = max(-cfg.max_vyaw, self._pwz - cfg.max_awz_radps2 * dt_slew)
        wz_max = min(cfg.max_vyaw, self._pwz + cfg.max_awz_radps2 * dt_slew)
        if wz_min > wz_max:
            wz_min = wz_max

        return (vx_min, vx_max, vy_min, vy_max, wz_min, wz_max)

    def _record_breadcrumb(self, x: float, y: float) -> None:
        if not self._breadcrumbs:
            self._breadcrumbs.append((float(x), float(y)))
            return
        lx, ly = self._breadcrumbs[-1]
        if math.hypot(x - lx, y - ly) >= 0.40:
            self._breadcrumbs.append((float(x), float(y)))
            if len(self._breadcrumbs) > 30:
                self._breadcrumbs.pop(0)

    def _prune_breadcrumbs(self, robot: RobotState) -> None:
        if len(self._breadcrumbs) <= 1:
            return
        last_reached = -1
        for idx in range(len(self._breadcrumbs) - 1):
            bx, by = self._breadcrumbs[idx]
            if math.hypot(bx - robot.x, by - robot.y) < 0.55:
                last_reached = idx
        if last_reached >= 0:
            self._breadcrumbs = self._breadcrumbs[last_reached + 1 :]

    def _select_breadcrumb_goal(
        self,
        robot: RobotState,
        local_map: Any,
        corridor_w: float,
    ) -> Optional[GoalPoseCmd]:
        self._prune_breadcrumbs(robot)
        target_bc: Optional[Tuple[float, float]] = None
        if self._breadcrumbs:
            for idx in range(len(self._breadcrumbs) - 1, -1, -1):
                bx, by = self._breadcrumbs[idx]
                if math.hypot(bx - robot.x, by - robot.y) < 0.40 and idx < len(self._breadcrumbs) - 1:
                    continue
                if query_los(local_map, robot.x, robot.y, bx, by, pad_m=0.05) and query_clearance(local_map, bx, by) >= 0.30:
                    target_bc = (bx, by)
                    break
            if target_bc is None:
                for bx, by in self._breadcrumbs:
                    if math.hypot(bx - robot.x, by - robot.y) >= 0.40:
                        target_bc = (bx, by)
                        break
                if target_bc is None:
                    target_bc = self._breadcrumbs[-1]
        elif self._last_owner_pos is not None:
            target_bc = self._last_owner_pos

        if target_bc is None:
            return None

        px, py = query_project_to_clearance(
            local_map,
            target_bc[0],
            target_bc[1],
            min_clearance_m=0.45,
            max_search_m=1.20,
        )
        yaw_g = wrap_angle(math.atan2(py - robot.y, px - robot.x))
        return GoalPoseCmd(
            x_goal=float(px),
            y_goal=float(py),
            yaw_goal=float(yaw_g),
            state=FSMState.CORNER_BREADCRUMB,
            yaw_mode=YawMode.TANGENT,
            preferred_side=self._anchor.current_side,
            corridor_width_m=float(corridor_w),
        )

    def _build_stall_goal(
        self,
        robot: RobotState,
        local_map: Any,
        anchor_xy: Tuple[float, float],
        owner: Optional[TrackedPerson],
        corridor_w: float,
    ) -> GoalPoseCmd:
        gx, gy = anchor_xy
        if owner is not None and query_clearance(local_map, gx, gy) < 0.35:
            gx, gy = float(owner.x), float(owner.y)
        px, py = query_project_to_clearance(
            local_map,
            gx,
            gy,
            min_clearance_m=0.45,
            max_search_m=1.20,
        )
        yaw_g = wrap_angle(math.atan2(py - robot.y, px - robot.x))
        return GoalPoseCmd(
            x_goal=float(px),
            y_goal=float(py),
            yaw_goal=float(yaw_g),
            state=FSMState.CORNER_BREADCRUMB,
            yaw_mode=YawMode.TANGENT,
            preferred_side=self._anchor.current_side,
            corridor_width_m=float(corridor_w),
        )

    def _compute_p_lead(
        self,
        local_map: Any,
        ox: float,
        oy: float,
        heading_rad: float,
        speed_ema: float,
        is_stationary: bool,
    ) -> Tuple[float, float]:
        if is_stationary:
            return (float(ox), float(oy))
        cfg = self.cfg
        frac = _clip_float((speed_ema - 0.20) / 0.70, 0.0, 1.0)
        lead_m = cfg.lead_min_m + (cfg.lead_max_m - cfg.lead_min_m) * frac
        c_h = math.cos(heading_rad)
        s_h = math.sin(heading_rad)
        lx = ox + lead_m * c_h
        ly = oy + lead_m * s_h
        if query_clearance(local_map, lx, ly) >= 0.35:
            return (float(lx), float(ly))

        # Clamp back along heading_rad until clearance >= 0.35 m
        for k in range(1, 16):
            s = max(0.0, lead_m * (1.0 - k / 15.0))
            tx = ox + s * c_h
            ty = oy + s * s_h
            if query_clearance(local_map, tx, ty) >= 0.35:
                return (float(tx), float(ty))
        return (float(ox), float(oy))

    def _solve_dwa(
        self,
        robot: RobotState,
        local_map: Any,
        anchor_xy: Tuple[float, float],
        goal_yaw: float,
        owner: Optional[TrackedPerson],
        crowd: List[TrackedPerson],
        is_stationary: bool,
        dw: Tuple[float, float, float, float, float, float],
    ) -> Tuple[float, float, float, float, int]:
        cfg = self.cfg
        vx_min, vx_max, vy_min, vy_max, wz_min, wz_max = dw
        vy_brake = _clip_float(0.0, vy_min, vy_max)
        wz_zero = _clip_float(0.0, wz_min, wz_max)

        ax, ay = anchor_xy
        dx_a = ax - robot.x
        dy_a = ay - robot.y
        dist_to_anchor = math.hypot(dx_a, dy_a)
        dir_to_anchor = math.atan2(dy_a, dx_a) if dist_to_anchor > 1e-4 else goal_yaw
        heading_err_now = abs(wrap_angle(dir_to_anchor - robot.yaw))

        # --- Candidate generation (~123 candidates strictly inside 1-tick dynamic window) ---
        wz_9 = np.linspace(wz_min, wz_max, 9, dtype=np.float64)
        wz_3 = np.array([wz_min, wz_zero, wz_max], dtype=np.float64)
        vx_5 = np.linspace(vx_min, vx_max, 5, dtype=np.float64)
        vy_5 = np.linspace(vy_min, vy_max, 5, dtype=np.float64)

        vx_parts: List[np.ndarray] = []
        vy_parts: List[np.ndarray] = []
        wz_parts: List[np.ndarray] = []
        brk_parts: List[np.ndarray] = []

        # 1. Active-braking profiles (strictly non-accelerating: vx0 <= pvx)
        vx_hold = _clip_float(self._pvx, vx_min, vx_max)
        vx_brk = np.array([vx_min, 0.5 * (vx_min + vx_hold)], dtype=np.float64)
        g_vx, g_wz = np.meshgrid(vx_brk, wz_9, indexing="ij")
        vx_parts.append(g_vx.ravel())
        vy_parts.append(np.full(g_vx.size, vy_brake, dtype=np.float64))
        wz_parts.append(g_wz.ravel())
        brk_parts.append(np.ones(g_vx.size, dtype=bool))

        # 2. Constant-velocity cruise/arc profiles (5 vx x 9 wz = 45)
        g_vx, g_wz = np.meshgrid(vx_5, wz_9, indexing="ij")
        vx_parts.append(g_vx.ravel())
        vy_parts.append(np.full(g_vx.size, vy_brake, dtype=np.float64))
        wz_parts.append(g_wz.ravel())
        brk_parts.append(np.zeros(g_vx.size, dtype=bool))

        # 3. Sidestep arcs (3 vx x 5 vy x 3 wz = 45)
        vx_low = np.array(
            [vx_min, vx_min + 0.35 * (vx_max - vx_min), vx_min + 0.70 * (vx_max - vx_min)],
            dtype=np.float64,
        )
        g_vx, g_vy, g_wz = np.meshgrid(vx_low, vy_5, wz_3, indexing="ij")
        vx_parts.append(g_vx.ravel())
        vy_parts.append(g_vy.ravel())
        wz_parts.append(g_wz.ravel())
        brk_parts.append(np.zeros(g_vx.size, dtype=bool))

        # 4. In-place / pure-decel turn candidates (9 wz + straight brake + anchor turn = 11)
        wz_turn_seed = _clip_float(1.8 * wrap_angle(dir_to_anchor - robot.yaw), wz_min, wz_max)
        wz_turn_arr = np.append(wz_9, [wz_zero, wz_turn_seed])
        vx_parts.append(np.full(wz_turn_arr.size, vx_min, dtype=np.float64))
        vy_parts.append(np.full(wz_turn_arr.size, vy_brake, dtype=np.float64))
        wz_parts.append(wz_turn_arr)
        brk_parts.append(np.ones(wz_turn_arr.size, dtype=bool))

        # 5. Analytical pursuit seeds (clamped to DW)
        c_r, s_r = math.cos(robot.yaw), math.sin(robot.yaw)
        dx_b = c_r * dx_a + s_r * dy_a
        dy_b = -s_r * dx_a + c_r * dy_a
        if dist_to_anchor > 0.30:
            if heading_err_now > math.radians(95.0):
                vx_a, vy_a = 0.0, 0.0
                wz_a = 1.8 * wrap_angle(dir_to_anchor - robot.yaw)
            else:
                vx_a = _clip_float(1.25 * max(0.0, dx_b), 0.0, cfg.max_vx)
                vy_a = _clip_float(0.85 * dy_b, -cfg.max_vy, cfg.max_vy)
                wz_a = 1.8 * wrap_angle(dir_to_anchor - robot.yaw)
        else:
            vx_a, vy_a = 0.0, 0.0
            wz_a = 1.6 * wrap_angle(goal_yaw - robot.yaw)

        vx_seed = _clip_float(vx_a, vx_min, vx_max)
        vy_seed = _clip_float(vy_a, vy_min, vy_max)
        wz_seed = _clip_float(wz_a, wz_min, wz_max)
        vx_parts.append(np.array([vx_seed, vx_min], dtype=np.float64))
        vy_parts.append(np.array([vy_seed, vy_brake], dtype=np.float64))
        wz_parts.append(np.array([wz_seed, wz_seed], dtype=np.float64))
        brk_parts.append(np.array([False, True], dtype=bool))

        vx0 = np.concatenate(vx_parts)
        vy0 = np.concatenate(vy_parts)
        wz0 = np.concatenate(wz_parts)
        is_braking = np.concatenate(brk_parts)

        # --- Vectorized Rollout (M, N_steps) ---
        n_steps = max(1, int(cfg.n_substeps))
        dt_sim = float(cfg.horizon_s) / float(n_steps)
        k_times = np.arange(1, n_steps + 1, dtype=np.float64)[None, :] * dt_sim

        brk_col = is_braking[:, None]
        vx_k = np.where(
            brk_col,
            np.maximum(0.0, vx0[:, None] - cfg.max_ax_decel_mps2 * k_times),
            vx0[:, None],
        )
        vy_k = np.where(
            brk_col,
            np.sign(vy0[:, None]) * np.maximum(0.0, np.abs(vy0[:, None]) - cfg.max_ay_mps2 * k_times),
            vy0[:, None],
        )

        yaw_traj = robot.yaw + wz0[:, None] * k_times
        yaw_mid = yaw_traj - 0.5 * wz0[:, None] * dt_sim
        c_mid = np.cos(yaw_mid)
        s_mid = np.sin(yaw_mid)
        dx_k = (vx_k * c_mid - vy_k * s_mid) * dt_sim
        dy_k = (vx_k * s_mid + vy_k * c_mid) * dt_sim
        x_traj = robot.x + np.cumsum(dx_k, axis=1)
        y_traj = robot.y + np.cumsum(dy_k, axis=1)

        # --- Vectorized Twin-Cylinder ESDF Query ---
        c_end = np.cos(yaw_traj)
        s_end = np.sin(yaw_traj)
        off = float(cfg.twin_cyl_offset)
        fx = x_traj + off * c_end
        fy = y_traj + off * s_end
        rx_t = x_traj - off * c_end
        ry_t = y_traj - off * s_end

        both_x = np.stack((fx, rx_t), axis=0)
        both_y = np.stack((fy, ry_t), axis=0)
        both_clr = query_clearance_batch(local_map, both_x, both_y)
        d_obs_traj = np.minimum(both_clr[0], both_clr[1])
        min_d_obs = np.min(d_obs_traj, axis=1)
        d_obs_end = d_obs_traj[:, -1]

        c0, s0 = math.cos(robot.yaw), math.sin(robot.yaw)
        d_obs_now = min(
            query_clearance(local_map, robot.x + off * c0, robot.y + off * s0),
            query_clearance(local_map, robot.x - off * c0, robot.y - off * s0),
        )

        obs_ok = min_d_obs >= cfg.hard_obs_clearance_m
        if d_obs_now < cfg.hard_obs_clearance_m:
            obs_ok = obs_ok | (
                (d_obs_end > d_obs_now + 0.02) & (min_d_obs >= d_obs_now - 0.01)
            )

        # --- Owner Personal-Space Filter ---
        if owner is not None:
            d_owner_now = math.hypot(robot.x - owner.x, robot.y - owner.y)
            if is_stationary:
                ox_t = float(owner.x)
                oy_t = float(owner.y)
            else:
                ov_spd = math.hypot(owner.vx, owner.vy)
                scale_v = 1.0 if ov_spd <= 1.1 else (1.1 / ov_spd)
                ox_t = float(owner.x) + (float(owner.vx) * scale_v) * k_times
                oy_t = float(owner.y) + (float(owner.vy) * scale_v) * k_times
            d_owner_traj = np.hypot(x_traj - ox_t, y_traj - oy_t)
            min_d_owner = np.min(d_owner_traj, axis=1)
            owner_ok = min_d_owner >= cfg.human_hard_clearance_m
            if d_owner_now < cfg.human_hard_clearance_m:
                d_owner_end_now = np.hypot(x_traj[:, -1] - owner.x, y_traj[:, -1] - owner.y)
                owner_ok = owner_ok | (d_owner_end_now > d_owner_now)
        else:
            min_d_owner = np.full(vx0.shape, 10.0, dtype=np.float64)
            owner_ok = np.ones(vx0.shape, dtype=bool)

        # --- Crowd Clearance Filter ---
        if crowd:
            cx_0 = np.array([c.x for c in crowd], dtype=np.float64)[:, None, None]
            cy_0 = np.array([c.y for c in crowd], dtype=np.float64)[:, None, None]
            cvx = np.array([c.vx for c in crowd], dtype=np.float64)[:, None, None]
            cvy = np.array([c.vy for c in crowd], dtype=np.float64)[:, None, None]
            k_3d = k_times[None, :, :]
            d_crowd_all = np.hypot(
                x_traj[None, :, :] - (cx_0 + cvx * k_3d),
                y_traj[None, :, :] - (cy_0 + cvy * k_3d),
            )
            min_d_crowd = np.min(d_crowd_all, axis=(0, 2))
            d_crowd_now = float(np.min(np.hypot(robot.x - cx_0[:, 0, 0], robot.y - cy_0[:, 0, 0])))
            crowd_ok = min_d_crowd >= cfg.crowd_hard_clearance_m
            if d_crowd_now < cfg.crowd_hard_clearance_m:
                d_crowd_end_now = np.min(
                    np.hypot(x_traj[None, :, -1] - cx_0[:, :, 0], y_traj[None, :, -1] - cy_0[:, :, 0]),
                    axis=0,
                )
                crowd_ok = crowd_ok | (d_crowd_end_now > d_crowd_now)
        else:
            crowd_ok = np.ones(vx0.shape, dtype=bool)

        feasible = obs_ok & owner_ok & crowd_ok
        feasible_count = int(np.sum(feasible))

        # --- Slew-Consistent Emergency Braking Fallback when all candidates fail ---
        if feasible_count == 0:
            brake_mask = (
                is_braking
                & (np.abs(vx0 - vx_min) <= 1e-9)
                & (np.abs(vy0 - vy_brake) <= 1e-9)
            )
            if np.any(brake_mask):
                idxs = np.where(brake_mask)[0]
            else:
                idxs = np.arange(vx0.size, dtype=np.int64)
            yaw_align = np.cos(_wrap_angle_np(yaw_traj[idxs, -1] - goal_yaw))
            score = d_obs_end[idxs] + 1e-4 * yaw_align - 1e-5 * np.abs(wz0[idxs] - self._pwz)
            best_i = int(idxs[int(np.argmax(score))])
            return (
                float(vx0[best_i]),
                float(vy0[best_i]),
                float(wz0[best_i]),
                float(-d_obs_end[best_i]),
                0,
            )

        # --- Multi-Objective Cost Function ---
        dist_end = np.hypot(x_traj[:, -1] - ax, y_traj[:, -1] - ay)
        dist_mean = np.mean(np.hypot(x_traj - ax, y_traj - ay), axis=1)
        cost_prog = 3.2 * dist_end + 1.2 * dist_mean

        if dist_to_anchor > 0.30:
            yaw_end_err = np.abs(_wrap_angle_np(yaw_traj[:, -1] - dir_to_anchor))
            los_to_anchor = query_los(local_map, robot.x, robot.y, ax, ay, pad_m=0.22)
            w_yaw = 0.85 if los_to_anchor else 0.25
            cost_yaw = w_yaw * yaw_end_err
            if heading_err_now > math.radians(95.0):
                cost_yaw = cost_yaw + 4.0 * vx0
            if heading_err_now > math.radians(105.0):
                cost_yaw = cost_yaw + 6.0 * np.abs(vy0)
        else:
            yaw_end_err = np.abs(_wrap_angle_np(yaw_traj[:, -1] - goal_yaw))
            cost_yaw = 1.2 * np.maximum(0.0, yaw_end_err - math.radians(cfg.facing_deadband_deg))

        cost_obs = 3.5 * np.sum(np.maximum(0.0, cfg.soft_obs_clearance_m - d_obs_traj) ** 2, axis=1)

        if owner is not None:
            cost_human = 3.0 * (np.maximum(0.0, cfg.human_soft_clearance_m - min_d_owner) ** 2)
            bearing_end = np.abs(
                _wrap_angle_np(np.arctan2(owner.y - y_traj[:, -1], owner.x - x_traj[:, -1]) - yaw_traj[:, -1])
            )
            cost_fov = (
                1.8 * (np.maximum(0.0, bearing_end - math.radians(85.0)) ** 2)
                + 0.35 * (np.maximum(0.0, bearing_end - math.radians(42.0)) ** 2)
            )
            # Prevent spinning in place away from the owner when linear motion is blocked
            slow_mask = vx0 < 0.08
            if np.any(slow_mask):
                w_slow_fov = 1.2 if dist_to_anchor > 0.60 else 2.2
                cost_fov = cost_fov + np.where(
                    slow_mask,
                    w_slow_fov * (np.maximum(0.0, bearing_end - math.radians(40.0)) ** 2),
                    0.0,
                )
        else:
            cost_human = np.zeros(vx0.shape, dtype=np.float64)
            cost_fov = np.zeros(vx0.shape, dtype=np.float64)

        cost_smooth = 0.35 * (
            (vx0 - self._pvx) ** 2 + (vy0 - self._pvy) ** 2 + 0.5 * (wz0 - self._pwz) ** 2
        )

        total_cost = cost_prog + cost_yaw + cost_obs + cost_human + cost_fov + cost_smooth
        total_cost = np.where(feasible, total_cost, np.inf)
        best_i = int(np.argmin(total_cost))
        return (
            float(vx0[best_i]),
            float(vy0[best_i]),
            float(wz0[best_i]),
            float(total_cost[best_i]),
            feasible_count,
        )

    def _finish_step(
        self,
        t_start_ns: int,
        vx: float,
        vy: float,
        wz: float,
        reactive_state: str,
        anchor_xy: Tuple[float, float],
        goal_yaw: float,
        corridor_w: float,
        r_des_m: float,
        theta_des_deg: float,
        owner_heading_rad: float,
        lead_xy: Tuple[float, float],
        request_scan_fallback: bool,
        scan_fallback_goal: Optional[GoalPoseCmd],
        can_reclaim_from_scan: bool,
        best_cost: float,
        feasible_count: int,
    ) -> ReactiveStepResult:
        cfg = self.cfg
        out_vx = _clip_float(float(vx), 0.0, cfg.max_vx)
        out_vy = _clip_float(float(vy), -cfg.max_vy, cfg.max_vy)
        out_wz = _clip_float(float(wz), -cfg.max_vyaw, cfg.max_vyaw)
        self._pvx = out_vx
        self._pvy = out_vy
        self._pwz = out_wz
        tick_ms = (time.perf_counter_ns() - t_start_ns) * 1e-6
        return ReactiveStepResult(
            vx=out_vx,
            vy=out_vy,
            wz=out_wz,
            reactive_state=reactive_state,
            anchor_xy=(float(anchor_xy[0]), float(anchor_xy[1])),
            goal_yaw=float(goal_yaw),
            corridor_w=float(corridor_w),
            r_des_m=float(r_des_m),
            theta_des_deg=float(theta_des_deg),
            owner_heading_rad=float(owner_heading_rad),
            lead_xy=(float(lead_xy[0]), float(lead_xy[1])),
            request_scan_fallback=bool(request_scan_fallback),
            scan_fallback_goal=scan_fallback_goal,
            can_reclaim_from_scan=bool(can_reclaim_from_scan),
            tick_ms=float(tick_ms),
            best_cost=float(best_cost),
            feasible_count=int(feasible_count),
        )

    def step(
        self,
        now: float,
        robot: RobotState,
        world: Optional[TrackedWorld],
        local_map: Any,
        *,
        use_scan_planner: bool = True,
        in_scan_fallback: bool = False,
    ) -> ReactiveStepResult:
        t_start_ns = time.perf_counter_ns()
        dt_slew = self._compute_dt_slew(now)
        dw = self._slew_bounds(dt_slew)
        vx_min, vx_max, vy_min, vy_max, wz_min, wz_max = dw

        if not in_scan_fallback:
            self._fallback_elapsed = 0.0
            self._reclaim_clear_elapsed = 0.0
        else:
            self._fallback_elapsed += dt_slew

        if world is not None:
            if world.last_seen_owner_pos is not None:
                self._last_owner_pos = (
                    float(world.last_seen_owner_pos[0]),
                    float(world.last_seen_owner_pos[1]),
                )
                if not self._breadcrumbs:
                    self._breadcrumbs.append(self._last_owner_pos)
            self._last_seen_edge_sign = 1.0 if world.last_seen_edge_sign >= 0.0 else -1.0

        owner = world.owner if world is not None else None
        owner_seen_now = (
            (world is not None)
            and (owner is not None)
            and bool(world.owner_locked)
            and bool(world.owner_in_lidar or world.owner_in_camera)
        )

        effective_scan = bool(use_scan_planner and self.cfg.enable_scan_fallback)

        # --- Handle active SCAN_FALLBACK mode ---
        if in_scan_fallback:
            heading_rad = (
                self._heading_est.heading_rad
                if self._heading_est.initialized
                else wrap_angle(float(robot.yaw))
            )
            corridor_w = self._anchor.w_smooth
            r_des, theta_des = self._anchor.map_r_theta(corridor_w, self._heading_est.is_stationary)

            if owner_seen_now and owner is not None:
                self._record_breadcrumb(owner.x, owner.y)
                self._last_owner_pos = (float(owner.x), float(owner.y))
                if query_los(local_map, robot.x, robot.y, owner.x, owner.y, pad_m=0.20):
                    self._reclaim_clear_elapsed += dt_slew
                else:
                    self._reclaim_clear_elapsed = 0.0
                fb_goal = self._build_stall_goal(
                    robot, local_map, (owner.x, owner.y), owner, corridor_w
                )
                anchor_pt = (fb_goal.x_goal, fb_goal.y_goal)
            else:
                self._reclaim_clear_elapsed = 0.0
                fb_goal = self._select_breadcrumb_goal(robot, local_map, corridor_w)
                if fb_goal is not None:
                    anchor_pt = (fb_goal.x_goal, fb_goal.y_goal)
                else:
                    anchor_pt = (float(robot.x), float(robot.y))

            can_reclaim = (
                (not effective_scan)
                or (
                    (self._fallback_elapsed >= self.cfg.min_fallback_duration_s)
                    and (self._reclaim_clear_elapsed >= self.cfg.reclaim_dwell_s)
                )
                or (self._fallback_elapsed >= self.cfg.max_fallback_duration_s)
            )
            goal_yaw = wrap_angle(math.atan2(anchor_pt[1] - robot.y, anchor_pt[0] - robot.x))
            return self._finish_step(
                t_start_ns=t_start_ns,
                vx=0.0,
                vy=0.0,
                wz=0.0,
                reactive_state="SCAN_FALLBACK",
                anchor_xy=anchor_pt,
                goal_yaw=goal_yaw,
                corridor_w=corridor_w,
                r_des_m=r_des,
                theta_des_deg=theta_des,
                owner_heading_rad=heading_rad,
                lead_xy=(float(owner.x), float(owner.y)) if owner is not None else anchor_pt,
                request_scan_fallback=bool(effective_scan and fb_goal is not None),
                scan_fallback_goal=fb_goal if effective_scan else None,
                can_reclaim_from_scan=can_reclaim,
                best_cost=0.0,
                feasible_count=0,
            )

        # --- Determine if owner is actively tracked or lost ---
        owner_actively_tracked = False
        has_los_to_owner = True
        if world is not None and owner is not None and world.owner_locked:
            if owner_seen_now:
                owner_actively_tracked = True
            else:
                has_los_to_owner = query_los(local_map, robot.x, robot.y, owner.x, owner.y, pad_m=0.04)
                loss_limit = self.cfg.occlusion_lost_timeout_s if not has_los_to_owner else 1.50
                owner_actively_tracked = world.time_since_owner_seen <= loss_limit

        # --- Lost Target Recovery (IN_PLACE_REACQUIRE / breadcrumb SCAN_FALLBACK) ---
        if not owner_actively_tracked:
            self._settled = False
            self._facing_locked = False
            self._stall_elapsed = 0.0
            self._reacquire_elapsed += dt_slew

            heading_rad = (
                self._heading_est.heading_rad
                if self._heading_est.initialized
                else wrap_angle(float(robot.yaw))
            )
            corridor_w = self._anchor.w_smooth
            r_des, theta_des = self._anchor.map_r_theta(corridor_w, True)

            uwb_bear = (
                world.uwb_coarse_bearing_rad
                if (
                    world is not None
                    and world.uwb_bearing_reliable
                    and world.uwb_coarse_bearing_rad is not None
                    and math.isfinite(world.uwb_coarse_bearing_rad)
                )
                else None
            )
            if uwb_bear is not None:
                yaw_tgt = wrap_angle(robot.yaw + uwb_bear)
            elif world is not None:
                yaw_tgt = wrap_angle(robot.yaw + self._last_seen_edge_sign * 0.85)
            else:
                yaw_tgt = robot.yaw

            wz_req = _clip_float(1.6 * wrap_angle(yaw_tgt - robot.yaw), -self.cfg.max_vyaw, self.cfg.max_vyaw)
            vx_out = _clip_float(0.0, vx_min, vx_max)
            vy_out = _clip_float(0.0, vy_min, vy_max)
            wz_out = _clip_float(wz_req, wz_min, wz_max)

            req_scan = False
            fb_goal: Optional[GoalPoseCmd] = None
            has_bc = bool(self._breadcrumbs or self._last_owner_pos is not None)
            occluded_lost = (
                (world is not None)
                and (not has_los_to_owner)
                and (world.time_since_owner_seen >= self.cfg.occlusion_lost_timeout_s)
            )
            if effective_scan and has_bc and (
                occluded_lost or self._reacquire_elapsed >= self.cfg.reacquire_max_duration_s
            ):
                fb_goal = self._select_breadcrumb_goal(robot, local_map, corridor_w)
                if fb_goal is not None:
                    req_scan = True

            r_state = "SCAN_FALLBACK" if req_scan else "IN_PLACE_REACQUIRE"
            anchor_pt = (
                (fb_goal.x_goal, fb_goal.y_goal)
                if fb_goal is not None
                else (self._last_owner_pos if self._last_owner_pos is not None else (float(robot.x), float(robot.y)))
            )
            return self._finish_step(
                t_start_ns=t_start_ns,
                vx=vx_out,
                vy=vy_out,
                wz=wz_out,
                reactive_state=r_state,
                anchor_xy=anchor_pt,
                goal_yaw=float(yaw_tgt),
                corridor_w=corridor_w,
                r_des_m=r_des,
                theta_des_deg=theta_des,
                owner_heading_rad=heading_rad,
                lead_xy=anchor_pt,
                request_scan_fallback=req_scan,
                scan_fallback_goal=fb_goal,
                can_reclaim_from_scan=False,
                best_cost=0.0,
                feasible_count=1,
            )

        # --- Active Tracking ---
        assert world is not None and owner is not None
        self._reacquire_elapsed = 0.0
        if owner_seen_now:
            self._record_breadcrumb(owner.x, owner.y)
            self._last_owner_pos = (float(owner.x), float(owner.y))

        trusted = bool(world.owner_in_lidar or world.owner_in_camera or world.uwb_bearing_reliable)
        heading_rad, speed_ema, is_stationary = self._heading_est.update(now, owner, robot, trusted)
        lead_xy = self._compute_p_lead(local_map, owner.x, owner.y, heading_rad, speed_ema, is_stationary)
        anchor_xy, corridor_w, r_des, theta_des = self._anchor.compute_anchor(
            local_map,
            robot,
            owner.x,
            owner.y,
            heading_rad,
            lead_xy,
            is_stationary,
        )

        # Target yaw when settled or near anchor: face owner
        yaw_to_owner = wrap_angle(math.atan2(owner.y - robot.y, owner.x - robot.x))
        dist_to_anchor = math.hypot(anchor_xy[0] - robot.x, anchor_xy[1] - robot.y)
        dist_to_owner = math.hypot(owner.x - robot.x, owner.y - robot.y)
        los_to_owner_now = query_los(local_map, robot.x, robot.y, owner.x, owner.y, pad_m=0.04)

        # Stationary settle hysteresis (also settle when owner is stationary within comfort ring)
        in_comfort_enter = (
            los_to_owner_now
            and (self.cfg.stationary_comfort_min_m <= dist_to_owner <= self.cfg.stationary_comfort_max_m)
        )
        in_comfort_hold = (
            los_to_owner_now
            and ((self.cfg.stationary_comfort_min_m - 0.08) <= dist_to_owner <= (self.cfg.stationary_comfort_max_m + 0.20))
        )
        if not is_stationary:
            self._settled = False
            self._facing_locked = False
        else:
            if not self._settled and (dist_to_anchor <= 0.25 or in_comfort_enter):
                self._settled = True
            elif self._settled and (dist_to_anchor >= 0.40 and not in_comfort_hold):
                self._settled = False
                self._facing_locked = False

        if self._settled:
            yaw_err = wrap_angle(yaw_to_owner - robot.yaw)
            if self._facing_locked:
                if abs(yaw_err) >= math.radians(12.0):
                    self._facing_locked = False
            else:
                if abs(yaw_err) <= math.radians(7.0):
                    self._facing_locked = True

            wz_face = 0.0 if self._facing_locked else _clip_float(1.6 * yaw_err, -self.cfg.max_vyaw, self.cfg.max_vyaw)
            vx_out = _clip_float(0.0, vx_min, vx_max)
            vy_out = _clip_float(0.0, vy_min, vy_max)
            wz_out = _clip_float(wz_face, wz_min, wz_max)
            self._stall_elapsed = 0.0
            return self._finish_step(
                t_start_ns=t_start_ns,
                vx=vx_out,
                vy=vy_out,
                wz=wz_out,
                reactive_state="STATIONARY_SETTLE",
                anchor_xy=anchor_xy,
                goal_yaw=float(yaw_to_owner),
                corridor_w=corridor_w,
                r_des_m=r_des,
                theta_des_deg=theta_des,
                owner_heading_rad=heading_rad,
                lead_xy=lead_xy,
                request_scan_fallback=False,
                scan_fallback_goal=None,
                can_reclaim_from_scan=False,
                best_cost=0.0,
                feasible_count=1,
            )

        # Active DWA rollout
        vx_out, vy_out, wz_out, best_cost, feasible_count = self._solve_dwa(
            robot=robot,
            local_map=local_map,
            anchor_xy=anchor_xy,
            goal_yaw=yaw_to_owner,
            owner=owner,
            crowd=world.crowd,
            is_stationary=is_stationary,
            dw=dw,
        )

        # Stalled-wall fallback check (gated by use_scan_planner)
        los_anchor = query_los(local_map, robot.x, robot.y, anchor_xy[0], anchor_xy[1], pad_m=0.04)
        los_owner = query_los(local_map, robot.x, robot.y, owner.x, owner.y, pad_m=0.04)
        wall_blocked = (not los_anchor) or (not los_owner)
        if wall_blocked and math.hypot(vx_out, vy_out) < 0.06 and dist_to_anchor > 0.80:
            self._stall_elapsed += dt_slew
        else:
            self._stall_elapsed = 0.0

        req_scan = False
        fb_goal = None
        r_state = "FOLLOW_REACTIVE"
        if effective_scan and self._stall_elapsed >= self.cfg.stall_fallback_s:
            req_scan = True
            r_state = "SCAN_FALLBACK"
            fb_goal = self._build_stall_goal(robot, local_map, anchor_xy, owner, corridor_w)

        return self._finish_step(
            t_start_ns=t_start_ns,
            vx=vx_out,
            vy=vy_out,
            wz=wz_out,
            reactive_state=r_state,
            anchor_xy=anchor_xy,
            goal_yaw=float(yaw_to_owner),
            corridor_w=corridor_w,
            r_des_m=r_des,
            theta_des_deg=theta_des,
            owner_heading_rad=heading_rad,
            lead_xy=lead_xy,
            request_scan_fallback=req_scan,
            scan_fallback_goal=fb_goal,
            can_reclaim_from_scan=False,
            best_cost=best_cost,
            feasible_count=feasible_count,
        )
