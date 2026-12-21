"""Invisible-Leash ("True Dog Stroll") accompaniment scheduler for Unitree As2.

Architecture (RUA-ready, standalone-capable, SCAN-Planner native):
- External RUA (optional): reads state + D455 frame and submits high-level semantic
  intents (`lead_to`, `lead_dir`, `yield_pass`, `check_in`, `turn_back_find`, `stop_wait`).
- Local Invisible-Leash Brain (2-5 Hz behavior logic, 20 Hz tick):
  * Uses ONLY UWB 1D distance `dist` + stretch rate `d_dot` as an invisible leash
    (completely ignores noisy / 180-deg-flipping UWB bearing).
  * Generates far, stable, clearance-projected waypoints for native map-free
    `SCAN-Planner` during `LEAD_AHEAD`, `YIELD_PASS`, and far `TURN_BACK_FIND`.
  * Dynamically modulates `SCAN-Planner`'s speed limit (`scan_max_vx`) by leash tension.
  * Reclaims control to the host for crisp, zero-jitter in-place `CHECK_IN` / scanning.
  * Gracefully falls back to local LiDAR open-channel leading when RUA is offline/expired.

Compatible with Jetson Orin NX Ubuntu 20.04 Python 3.8.10 + numpy 1.17.4.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from as2_follow_host.reactive_controller import (
    _clip_float,
    _wrap_angle_np,
    query_clearance,
    query_clearance_batch,
    query_corridor_widths,
    query_project_to_clearance,
)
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


@dataclass
class LeashConfig:
    """Configuration for the Invisible-Leash stroll scheduler & local safety executor."""

    # Velocity limits (synced from MVConfig)
    max_vx: float = 0.80
    max_vy: float = 0.30
    max_vyaw: float = 1.00
    preferred_side: int = 1

    # Local executor timing & slew-rate limits (used in CHECK_IN / scan-free fallback)
    dt_ctrl: float = 0.05
    horizon_s: float = 0.90
    n_substeps: int = 9
    max_ax_mps2: float = 1.2
    max_ax_decel_mps2: float = 1.8
    max_ay_mps2: float = 0.8
    max_awz_radps2: float = 2.4

    # Twin-cylinder As2 collision geometry
    twin_cyl_radius: float = 0.25
    twin_cyl_offset: float = 0.18
    hard_obs_clearance_m: float = 0.28
    soft_obs_clearance_m: float = 0.45
    human_hard_clearance_m: float = 0.60
    human_soft_clearance_m: float = 0.78
    crowd_hard_clearance_m: float = 0.50

    # Invisible-leash 1D distance bands (meters)
    leash_push_m: float = 1.05        # Owner walks close -> dog steps ahead
    leash_comfort_min_m: float = 1.20
    leash_comfort_max_m: float = 2.15
    leash_tight_m: float = 2.55       # Leash taut -> stop & check-in
    leash_pull_rate_mps: float = 0.25
    leash_pull_dwell_s: float = 0.65

    # Speed modulation during LEAD_AHEAD (fed to SCAN-Planner limits.max_vx or local DWA)
    lead_fast_vx: float = 0.78
    lead_cruise_vx: float = 0.56
    lead_slow_vx: float = 0.24
    yield_pass_vx: float = 0.44

    # Waypoint generation for SCAN-Planner ("Far, Stable, Safe, Clear-of-Door")
    waypoint_lookahead_m: float = 3.20
    waypoint_min_dist_m: float = 1.50
    waypoint_refresh_rem_m: float = 1.75
    waypoint_min_clearance_m: float = 0.45
    doorway_clear_beyond_m: float = 1.50

    # Behavior timing & geometry
    walk_intent_disp_m: float = 0.35
    check_in_facing_deadband_deg: float = 10.0
    check_in_min_dwell_s: float = 0.45
    lead_min_dwell_s: float = 0.80
    periodic_check_in_s: float = 8.0
    doorway_enter_w_m: float = 1.35
    doorway_exit_w_m: float = 1.65
    junction_branch_w_m: float = 1.35
    junction_cooldown_s: float = 8.0
    rejoin_stop_dist_m: float = 1.45
    search_yaw_rate: float = 0.85
    handoff_guard_s: float = 0.15
    default_rua_ttl_s: float = 8.0
    check_in_rua_hold_s: float = 4.0
    rua_liveness_ttl_s: float = 3.0

    @classmethod
    def from_mv_and_dict(
        cls,
        mv_cfg: MVConfig,
        raw: Optional[Dict[str, Any]] = None,
    ) -> "LeashConfig":
        kwargs: Dict[str, Any] = {
            "max_vx": float(mv_cfg.max_vx),
            "max_vy": float(mv_cfg.max_vy),
            "max_vyaw": float(mv_cfg.max_vyaw),
            "preferred_side": 1 if int(mv_cfg.preferred_side) >= 0 else -1,
            "twin_cyl_radius": float(mv_cfg.twin_cyl_radius),
            "twin_cyl_offset": float(mv_cfg.twin_cyl_offset),
        }
        if raw:
            valid = {f.name: f for f in fields(cls)}
            mv_synced = {"max_vx", "max_vy", "max_vyaw", "preferred_side"}
            for key, val in raw.items():
                if key not in valid or key in mv_synced or val is None:
                    continue
                if key in ("n_substeps",):
                    kwargs[key] = max(1, int(val))
                else:
                    kwargs[key] = float(val)
        return cls(**kwargs)


@dataclass
class RuaIntent:
    """Normalized high-level intent submitted by external RUA."""

    action: str                      # lead_to | lead_dir | yield_pass | check_in | turn_back_find | stop_wait
    created_at: float
    expires_at: float
    target_world_xy: Optional[Tuple[float, float]] = None
    heading_world_rad: Optional[float] = None
    speed_mps: Optional[float] = None
    side_hint: int = 1               # +1 left, -1 right
    intent_id: str = ""
    source: str = "rua"


@dataclass
class LeashStepResult:
    """Step output compatible with ReactiveStepResult plus SCAN-Planner & RUA metadata."""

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
    # Extra Invisible-Leash & RUA observability fields
    scan_max_vx: float = 0.52
    leash_dist_m: Optional[float] = None
    leash_rate_mps: float = 0.0
    leash_zone: str = "unknown"      # slack | comfort | slow | tight | unknown
    needs_decision: bool = False
    decision_reason: str = ""
    front_free_m: float = 3.5
    w_left_m: float = 2.0
    w_right_m: float = 2.0
    doorway_ahead: bool = False
    junction_ahead: bool = False
    active_intent_action: Optional[str] = None


def _ray_free_distance(
    local_map: Any,
    x: float,
    y: float,
    angle_rad: float,
    max_dist_m: float = 4.0,
    min_clearance_m: float = 0.34,
    step_m: float = 0.12,
) -> float:
    """Distance a robot can travel straight along `angle_rad` keeping clearance >= min_clearance_m."""
    if local_map is None:
        return float(max_dist_m)
    n = max(1, int(math.floor(max_dist_m / step_m)))
    ds = np.arange(1, n + 1, dtype=np.float64) * step_m
    xs = x + ds * math.cos(angle_rad)
    ys = y + ds * math.sin(angle_rad)
    clrs = query_clearance_batch(local_map, xs, ys)
    hits = np.where(clrs < min_clearance_m)[0]
    if hits.size == 0:
        return float(max_dist_m)
    idx = int(hits[0])
    return float(max(0.0, ds[idx] - step_m))


def probe_open_channel(
    local_map: Any,
    robot: RobotState,
    preferred_heading: float,
    max_dist_m: float = 4.0,
    min_clearance_m: float = 0.34,
) -> Tuple[float, float]:
    """Find cleanest forward channel direction within +-60 deg of preferred_heading."""
    offsets_deg = (-60.0, -50.0, -40.0, -30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0)
    best_score = -1e9
    best_ang = wrap_angle(preferred_heading)
    best_dist = 0.0
    for deg in offsets_deg:
        ang = wrap_angle(preferred_heading + math.radians(deg))
        free_d = _ray_free_distance(
            local_map,
            robot.x,
            robot.y,
            ang,
            max_dist_m=max_dist_m,
            min_clearance_m=min_clearance_m,
        )
        score = free_d - 0.015 * abs(deg)
        if score > best_score:
            best_score = score
            best_ang = ang
            best_dist = free_d
    return best_ang, best_dist


def detect_doorway_ahead(
    local_map: Any,
    robot: RobotState,
    heading: float,
    enter_w_m: float = 1.25,
) -> Tuple[bool, float, float]:
    """Check if a narrow doorway/chokepoint lies within 0.6..1.5 m ahead along `heading`.

    Returns `(doorway_detected, min_width_m, dist_to_narrow_m)`.
    """
    if local_map is None:
        return False, 8.0, 0.0
    min_w = 8.0
    narrow_d = 0.0
    for d in (0.4, 0.85, 1.25):
        px = robot.x + d * math.cos(heading)
        py = robot.y + d * math.sin(heading)
        wl, wr = query_corridor_widths(local_map, px, py, heading, max_probe=3.0)
        w = wl + wr
        if w < min_w:
            min_w = w
            narrow_d = d
    return (min_w < enter_w_m), float(min_w), float(narrow_d)


def detect_junction_ahead(
    local_map: Any,
    robot: RobotState,
    heading: float,
    branch_width_m: float = 1.35,
) -> bool:
    """Detect T-junction / crossroad 1.0..1.8 m ahead where dog should check in with owner."""
    if local_map is None:
        return False
    wl_now, wr_now = query_corridor_widths(local_map, robot.x, robot.y, heading, max_probe=3.0)
    w_now = wl_now + wr_now
    probe_x = robot.x + 1.35 * math.cos(heading)
    probe_y = robot.y + 1.35 * math.sin(heading)
    wl_ah, wr_ah = query_corridor_widths(local_map, probe_x, probe_y, heading, max_probe=3.0)
    front_free = _ray_free_distance(local_map, robot.x, robot.y, heading, max_dist_m=2.6, min_clearance_m=0.34)

    if front_free < 1.45 and (wl_ah >= branch_width_m or wr_ah >= branch_width_m):
        return True
    if w_now <= 3.0 and (wl_ah >= branch_width_m and wr_ah >= branch_width_m) and (
        (wl_ah + wr_ah) >= w_now + 1.5
    ):
        return True
    return False


class LeashMonitor:
    """1D invisible-leash tracker using UWB distance only (zero UWB bearing trust)."""

    def __init__(self, cfg: LeashConfig) -> None:
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.dist_m: Optional[float] = None
        self.rate_mps: float = 0.0
        self.pull_elapsed_s: float = 0.0
        self.zone: str = "unknown"

    def update(
        self,
        dt: float,
        robot: RobotState,
        owner: Optional[TrackedPerson],
        owner_seen: bool,
        uwb_dist_m: Optional[float],
    ) -> Optional[float]:
        meas: Optional[float] = None
        if uwb_dist_m is not None and math.isfinite(uwb_dist_m) and uwb_dist_m > 0.05:
            meas = float(uwb_dist_m)
        elif owner is not None and owner_seen:
            meas = math.hypot(owner.x - robot.x, owner.y - robot.y)
        elif owner is not None:
            meas = math.hypot(owner.x - robot.x, owner.y - robot.y)

        if meas is None:
            self.zone = "unknown"
            return self.dist_m

        if self.dist_m is None:
            self.dist_m = meas
            self.rate_mps = 0.0
        else:
            prev = self.dist_m
            alpha = _clip_float(dt / 0.35, 0.08, 0.45)
            self.dist_m = (1.0 - alpha) * prev + alpha * meas
            inst_rate = (self.dist_m - prev) / max(dt, 1e-3)
            self.rate_mps = 0.80 * self.rate_mps + 0.20 * _clip_float(inst_rate, -2.0, 2.0)

        cfg = self.cfg
        if self.dist_m >= cfg.leash_comfort_max_m and self.rate_mps >= cfg.leash_pull_rate_mps:
            self.pull_elapsed_s += dt
        else:
            self.pull_elapsed_s = max(0.0, self.pull_elapsed_s - 2.0 * dt)

        if self.dist_m >= cfg.leash_tight_m or self.pull_elapsed_s >= cfg.leash_pull_dwell_s:
            self.zone = "tight"
        elif self.dist_m >= cfg.leash_comfort_max_m:
            self.zone = "slow"
        elif self.dist_m >= cfg.leash_comfort_min_m:
            self.zone = "comfort"
        else:
            self.zone = "slack"
        return self.dist_m

    @property
    def is_tight(self) -> bool:
        return self.zone == "tight"

    def compute_lead_speed(self, speed_override: Optional[float] = None) -> float:
        cfg = self.cfg
        cap = min(cfg.max_vx, float(speed_override)) if speed_override is not None else cfg.max_vx
        if self.dist_m is None:
            return _clip_float(cfg.lead_cruise_vx, 0.0, cap)
        d = self.dist_m
        if d <= cfg.leash_comfort_min_m:
            v = cfg.lead_fast_vx
        elif d <= cfg.leash_comfort_max_m:
            t = (d - cfg.leash_comfort_min_m) / max(1e-3, cfg.leash_comfort_max_m - cfg.leash_comfort_min_m)
            v = cfg.lead_fast_vx * (1.0 - t) + cfg.lead_cruise_vx * t
        else:
            t = _clip_float(
                (d - cfg.leash_comfort_max_m) / max(1e-3, cfg.leash_tight_m - cfg.leash_comfort_max_m),
                0.0,
                1.0,
            )
            v = cfg.lead_cruise_vx * (1.0 - t) + cfg.lead_slow_vx * t
        return _clip_float(v, 0.0, cap)


class LeashLeadController:
    """Invisible-Leash behavior scheduler pairing native SCAN-Planner with calm local CHECK_IN."""

    VALID_RUA_ACTIONS = (
        "lead_to",
        "lead_dir",
        "yield_pass",
        "check_in",
        "turn_back_find",
        "stop_wait",
    )

    def __init__(self, cfg: Optional[LeashConfig] = None) -> None:
        self.cfg: LeashConfig = cfg if cfg is not None else LeashConfig()
        self._leash = LeashMonitor(self.cfg)
        self.reset()

    def reset(self) -> None:
        self._state: str = "CHECK_IN"
        self._state_enter_t: Optional[float] = None
        self._last_t: Optional[float] = None
        self._leash.reset()

        # Local executor slew memory
        self._pvx: float = 0.0
        self._pvy: float = 0.0
        self._pwz: float = 0.0

        # Stable waypoint & heading memory (prevents SCAN-Planner B-spline thrashing)
        self._lead_heading: float = 0.0
        self._heading_initialized: bool = False
        self._active_waypoint: Optional[Tuple[float, float]] = None
        self._active_goal_yaw: float = 0.0

        # Check-in & owner search memory
        self._checkin_owner_ref: Optional[Tuple[float, float]] = None
        self._facing_locked: bool = False
        self._last_owner_pos: Optional[Tuple[float, float]] = None
        self._last_search_sign: float = 1.0
        self._search_swept_rad: float = 0.0
        self._last_junction_t: float = -1e9
        self._doorway_clear_elapsed: float = 0.0
        self._doorway_entered_narrow: bool = False
        self._corridor_w_smooth: float = 4.0

        # External RUA intent state
        self._active_intent: Optional[RuaIntent] = None
        self._last_decision_reason: str = "startup_checkin"
        self._last_rua_alive_t: Optional[float] = None

    def mark_rua_alive(self, now: float) -> None:
        self._last_rua_alive_t = float(now)

    def is_rua_alive(self, now: float) -> bool:
        if self._last_rua_alive_t is None:
            return False
        return (float(now) - self._last_rua_alive_t) <= float(self.cfg.rua_liveness_ttl_s)

    def check_in_status(self, now: float) -> Dict[str, Any]:
        active = self._state == "CHECK_IN"
        started_t = float(self._state_enter_t) if (active and self._state_enter_t is not None) else 0.0
        rua_alive = self.is_rua_alive(now)
        hold_until_t = 0.0
        if active:
            if self._active_intent is not None and self._active_intent.action == "stop_wait":
                hold_until_t = float(self._active_intent.expires_at)
            elif rua_alive and self._state_enter_t is not None:
                hold_until_t = float(self._state_enter_t) + float(self.cfg.check_in_rua_hold_s)
        return {
            "active": bool(active),
            "started_t": round(started_t, 3),
            "hold_until_t": round(hold_until_t, 3),
            "rua_alive": bool(rua_alive),
            "reason": str(self._last_decision_reason) if active else "",
        }

    def reset_slew(self) -> None:
        self._pvx = 0.0
        self._pvy = 0.0
        self._pwz = 0.0

    def on_reclaim_from_scan(self, robot: Optional[RobotState] = None) -> None:
        self.reset_slew()
        self._active_waypoint = None
        self._facing_locked = False
        if robot is not None:
            self._lead_heading = wrap_angle(float(robot.yaw))

    def sync_mv_config(self, mv_cfg: MVConfig) -> None:
        self.cfg.max_vx = float(mv_cfg.max_vx)
        self.cfg.max_vy = float(mv_cfg.max_vy)
        self.cfg.max_vyaw = float(mv_cfg.max_vyaw)
        self.cfg.preferred_side = 1 if int(mv_cfg.preferred_side) >= 0 else -1
        self.cfg.twin_cyl_radius = float(mv_cfg.twin_cyl_radius)
        self.cfg.twin_cyl_offset = float(mv_cfg.twin_cyl_offset)

    # ------------------------------------------------------------------
    # External RUA Intent Submission
    # ------------------------------------------------------------------

    def submit_intent(
        self,
        payload: Dict[str, Any],
        robot: RobotState,
        local_map: Any,
        now: float,
    ) -> RuaIntent:
        """Validate, frame-transform, clearance-project, and latch a RUA intent."""
        if not isinstance(payload, dict):
            raise ValueError("intent payload must be a JSON object")
        raw_action = str(payload.get("action", "")).strip().lower()
        if raw_action not in self.VALID_RUA_ACTIONS:
            raise ValueError(
                f"invalid RUA action {raw_action!r}; expected one of {self.VALID_RUA_ACTIONS}"
            )

        ttl_s = float(payload.get("ttl_s", self.cfg.default_rua_ttl_s))
        ttl_s = _clip_float(ttl_s, 0.5, 30.0)
        frame = str(payload.get("frame", "base_link")).strip().lower()
        if frame not in ("base_link", "world"):
            raise ValueError(f"invalid frame {frame!r}; expected 'base_link' or 'world'")

        speed_mps = float(payload["speed"]) if payload.get("speed") is not None else None
        if speed_mps is not None:
            speed_mps = _clip_float(speed_mps, 0.15, self.cfg.max_vx)

        hint_raw = str(payload.get("hint_side", payload.get("pull_side", ""))).strip().lower()
        side_hint = -1 if hint_raw in ("right", "r", "-1") else 1

        target_world: Optional[Tuple[float, float]] = None
        heading_world: Optional[float] = None

        if raw_action in ("lead_to", "yield_pass"):
            if "x" not in payload or "y" not in payload:
                raise ValueError(f"action {raw_action!r} requires numeric 'x' and 'y'")
            px, py = float(payload["x"]), float(payload["y"])
            if frame == "base_link":
                c, s = math.cos(robot.yaw), math.sin(robot.yaw)
                wx = robot.x + c * px - s * py
                wy = robot.y + s * px + c * py
            else:
                wx, wy = px, py
            wx, wy = query_project_to_clearance(
                local_map,
                wx,
                wy,
                min_clearance_m=self.cfg.waypoint_min_clearance_m,
            )
            target_world = (float(wx), float(wy))
            heading_world = wrap_angle(math.atan2(wy - robot.y, wx - robot.x))
        elif raw_action == "lead_dir":
            yaw_deg = float(payload.get("yaw_deg", 0.0))
            dist_m = _clip_float(float(payload.get("dist_m", self.cfg.waypoint_lookahead_m)), 1.0, 5.0)
            if frame == "base_link":
                heading_world = wrap_angle(robot.yaw + math.radians(yaw_deg))
            else:
                heading_world = wrap_angle(math.radians(yaw_deg))
            wx = robot.x + dist_m * math.cos(heading_world)
            wy = robot.y + dist_m * math.sin(heading_world)
            wx, wy = query_project_to_clearance(
                local_map,
                wx,
                wy,
                min_clearance_m=self.cfg.waypoint_min_clearance_m,
            )
            target_world = (float(wx), float(wy))

        intent = RuaIntent(
            action=raw_action,
            created_at=float(now),
            expires_at=float(now) + ttl_s,
            target_world_xy=target_world,
            heading_world_rad=heading_world,
            speed_mps=speed_mps,
            side_hint=side_hint,
            intent_id=str(payload.get("intent_id", "")),
            source=str(payload.get("source", "rua")),
        )
        self._active_intent = intent
        self.mark_rua_alive(now)

        # Apply state transition immediately so the dog responds crisply to RUA
        if raw_action in ("lead_to", "lead_dir"):
            self._last_junction_t = float(now)
            if heading_world is not None:
                self._lead_heading = heading_world
                self._heading_initialized = True
            self._active_waypoint = target_world
            self._active_goal_yaw = heading_world if heading_world is not None else robot.yaw
            self._transition("LEAD_AHEAD", now)
        elif raw_action == "yield_pass":
            if heading_world is not None:
                self._lead_heading = heading_world
                self._heading_initialized = True
            self._active_waypoint = target_world
            self._active_goal_yaw = heading_world if heading_world is not None else robot.yaw
            self._transition("YIELD_PASS", now)
        elif raw_action in ("check_in", "stop_wait"):
            self._active_waypoint = None
            if raw_action == "check_in":
                self._last_decision_reason = str(payload.get("reason", "rua_check_in"))
            else:
                self._last_decision_reason = "rua_stop_wait"
            self._transition("CHECK_IN", now)
        elif raw_action == "turn_back_find":
            self._last_search_sign = float(side_hint)
            self._active_waypoint = None
            self._transition("TURN_BACK_FIND", now)
        return intent

    def _prune_expired_intent(self, now: float) -> Optional[RuaIntent]:
        if self._active_intent is not None and now >= self._active_intent.expires_at:
            self._active_intent = None
        return self._active_intent

    def _compute_dt(self, now: float) -> float:
        if self._last_t is None:
            self._last_t = float(now)
            return float(self.cfg.dt_ctrl)
        dt = float(now) - self._last_t
        self._last_t = float(now)
        return _clip_float(dt, 0.01, 0.25)

    def _slew_bounds(self, dt_slew: float) -> Tuple[float, float, float, float, float, float]:
        cfg = self.cfg
        vx_min = max(0.0, self._pvx - cfg.max_ax_decel_mps2 * dt_slew)
        vx_max = min(cfg.max_vx, self._pvx + cfg.max_ax_mps2 * dt_slew)
        vy_min = max(-cfg.max_vy, self._pvy - cfg.max_ay_mps2 * dt_slew)
        vy_max = min(cfg.max_vy, self._pvy + cfg.max_ay_mps2 * dt_slew)
        wz_min = max(-cfg.max_vyaw, self._pwz - cfg.max_awz_radps2 * dt_slew)
        wz_max = min(cfg.max_vyaw, self._pwz + cfg.max_awz_radps2 * dt_slew)
        if vx_min > vx_max:
            vx_min = vx_max = _clip_float(self._pvx, 0.0, cfg.max_vx)
        if vy_min > vy_max:
            vy_min = vy_max = _clip_float(self._pvy, -cfg.max_vy, cfg.max_vy)
        if wz_min > wz_max:
            wz_min = wz_max = _clip_float(self._pwz, -cfg.max_vyaw, cfg.max_vyaw)
        return vx_min, vx_max, vy_min, vy_max, wz_min, wz_max

    def _transition(
        self,
        new_state: str,
        now: float,
        owner: Optional[TrackedPerson] = None,
        reason: str = "",
    ) -> None:
        if new_state == self._state:
            return
        self._state = new_state
        self._state_enter_t = float(now)
        self._facing_locked = False
        self._leash.pull_elapsed_s = 0.0
        if reason:
            self._last_decision_reason = reason
        if new_state == "CHECK_IN":
            self._checkin_owner_ref = (float(owner.x), float(owner.y)) if owner is not None else None
            self._active_waypoint = None
        elif new_state == "TURN_BACK_FIND":
            self._search_swept_rad = 0.0
            self._active_waypoint = None
        elif new_state == "YIELD_PASS":
            self._doorway_clear_elapsed = 0.0
            self._doorway_entered_narrow = False

    def _select_stable_lead_waypoint(
        self,
        robot: RobotState,
        local_map: Any,
        intent: Optional[RuaIntent],
        front_free: float,
    ) -> Tuple[Tuple[float, float], float, bool]:
        """Generate a far, stable, clearance-projected waypoint for SCAN-Planner.

        Returns `(waypoint_xy, goal_yaw, arrived_at_rua_target)`.
        """
        cfg = self.cfg
        # 1. Explicit RUA target waypoint: hold steady until reached or blocked
        if intent is not None and intent.action in ("lead_to", "lead_dir") and intent.target_world_xy is not None:
            gx, gy = intent.target_world_xy
            dist_rem = math.hypot(gx - robot.x, gy - robot.y)
            if dist_rem <= 0.55:
                return (gx, gy), wrap_angle(math.atan2(gy - robot.y, gx - robot.x)), True
            if local_map is not None and query_clearance(local_map, gx, gy) < 0.30:
                gx, gy = query_project_to_clearance(
                    local_map, gx, gy, min_clearance_m=cfg.waypoint_min_clearance_m
                )
            gyaw = wrap_angle(math.atan2(gy - robot.y, gx - robot.x))
            self._active_waypoint = (gx, gy)
            self._active_goal_yaw = gyaw
            return (gx, gy), gyaw, False

        # 2. Local open-channel sliding waypoint (only advances when dog progresses >= ~1 m)
        need_new = self._active_waypoint is None
        if self._active_waypoint is not None:
            ax, ay = self._active_waypoint
            rem = math.hypot(ax - robot.x, ay - robot.y)
            clr = query_clearance(local_map, ax, ay) if local_map is not None else 10.0
            if rem < cfg.waypoint_refresh_rem_m or clr < 0.35:
                need_new = True
        if need_new:
            la = min(cfg.waypoint_lookahead_m, max(cfg.waypoint_min_dist_m, front_free - 0.50))
            la = min(la, max(0.85, front_free - 0.30))
            gx = robot.x + la * math.cos(self._lead_heading)
            gy = robot.y + la * math.sin(self._lead_heading)
            gx, gy = query_project_to_clearance(
                local_map, gx, gy, min_clearance_m=cfg.waypoint_min_clearance_m
            )
            self._active_waypoint = (float(gx), float(gy))
            self._active_goal_yaw = self._lead_heading
        assert self._active_waypoint is not None
        return self._active_waypoint, self._active_goal_yaw, False

    def _build_scan_goal(
        self,
        waypoint_xy: Tuple[float, float],
        goal_yaw: float,
        corridor_w: float,
        fsm_state: FSMState,
    ) -> GoalPoseCmd:
        return GoalPoseCmd(
            x_goal=float(waypoint_xy[0]),
            y_goal=float(waypoint_xy[1]),
            yaw_goal=float(goal_yaw),
            yaw_mode=YawMode.TANGENT,
            state=fsm_state,
            corridor_width_m=float(corridor_w),
        )

    def _solve_local_forward_dwa(
        self,
        robot: RobotState,
        local_map: Any,
        target_xy: Tuple[float, float],
        target_speed_vx: float,
        owner: Optional[TrackedPerson],
        crowd: List[TrackedPerson],
        dw: Tuple[float, float, float, float, float, float],
        *,
        respect_owner_personal_space: bool = True,
    ) -> Tuple[float, float, float, float, int]:
        """Local 20 Hz single-ESDF forward avoidance (used when SCAN-Planner is disabled/offline)."""
        cfg = self.cfg
        vx_min, vx_max, vy_min, vy_max, wz_min, wz_max = dw
        vy_zero = _clip_float(0.0, vy_min, vy_max)
        wz_zero = _clip_float(0.0, wz_min, wz_max)
        v_cap = min(vx_max, max(vx_min, float(target_speed_vx)))

        tx, ty = target_xy
        dx_t = tx - robot.x
        dy_t = ty - robot.y
        dist_t = math.hypot(dx_t, dy_t)
        dir_t = math.atan2(dy_t, dx_t) if dist_t > 1e-4 else robot.yaw
        heading_err = abs(wrap_angle(dir_t - robot.yaw))

        wz_9 = np.linspace(wz_min, wz_max, 9, dtype=np.float64)
        wz_3 = np.array([wz_min, wz_zero, wz_max], dtype=np.float64)
        vx_5 = np.linspace(vx_min, v_cap, 5, dtype=np.float64)
        vy_5 = np.linspace(vy_min, vy_max, 5, dtype=np.float64)

        vx_parts: List[np.ndarray] = []
        vy_parts: List[np.ndarray] = []
        wz_parts: List[np.ndarray] = []
        brk_parts: List[np.ndarray] = []

        vx_hold = _clip_float(self._pvx, vx_min, v_cap)
        vx_brk = np.array([vx_min, 0.5 * (vx_min + vx_hold)], dtype=np.float64)
        g_vx, g_wz = np.meshgrid(vx_brk, wz_9, indexing="ij")
        vx_parts.append(g_vx.ravel())
        vy_parts.append(np.full(g_vx.size, vy_zero, dtype=np.float64))
        wz_parts.append(g_wz.ravel())
        brk_parts.append(np.ones(g_vx.size, dtype=bool))

        g_vx, g_wz = np.meshgrid(vx_5, wz_9, indexing="ij")
        vx_parts.append(g_vx.ravel())
        vy_parts.append(np.full(g_vx.size, vy_zero, dtype=np.float64))
        wz_parts.append(g_wz.ravel())
        brk_parts.append(np.zeros(g_vx.size, dtype=bool))

        vx_side = np.array([vx_min, 0.5 * (vx_min + v_cap), v_cap], dtype=np.float64)
        g_vx, g_vy, g_wz = np.meshgrid(vx_side, vy_5, wz_3, indexing="ij")
        vx_parts.append(g_vx.ravel())
        vy_parts.append(g_vy.ravel())
        wz_parts.append(g_wz.ravel())
        brk_parts.append(np.zeros(g_vx.size, dtype=bool))

        wz_seed = _clip_float(1.8 * wrap_angle(dir_t - robot.yaw), wz_min, wz_max)
        vx_seed = _clip_float(0.0 if heading_err > math.radians(85.0) else v_cap, vx_min, vx_max)
        vx_parts.append(np.array([vx_seed, vx_min], dtype=np.float64))
        vy_parts.append(np.array([vy_zero, vy_zero], dtype=np.float64))
        wz_parts.append(np.array([wz_seed, wz_seed], dtype=np.float64))
        brk_parts.append(np.array([False, True], dtype=bool))

        vx0 = np.concatenate(vx_parts)
        vy0 = np.concatenate(vy_parts)
        wz0 = np.concatenate(wz_parts)
        is_braking = np.concatenate(brk_parts)

        n_steps = max(1, int(cfg.n_substeps))
        dt_sim = float(cfg.horizon_s) / float(n_steps)
        k_times = np.arange(1, n_steps + 1, dtype=np.float64)[None, :] * dt_sim

        brk_col = is_braking[:, None]
        vx_k = np.where(brk_col, np.maximum(0.0, vx0[:, None] - cfg.max_ax_decel_mps2 * k_times), vx0[:, None])
        vy_k = np.where(
            brk_col,
            np.sign(vy0[:, None]) * np.maximum(0.0, np.abs(vy0[:, None]) - cfg.max_ay_mps2 * k_times),
            vy0[:, None],
        )

        yaw_traj = robot.yaw + wz0[:, None] * k_times
        yaw_mid = yaw_traj - 0.5 * wz0[:, None] * dt_sim
        x_traj = robot.x + np.cumsum((vx_k * np.cos(yaw_mid) - vy_k * np.sin(yaw_mid)) * dt_sim, axis=1)
        y_traj = robot.y + np.cumsum((vx_k * np.sin(yaw_mid) + vy_k * np.cos(yaw_mid)) * dt_sim, axis=1)

        c_end, s_end = np.cos(yaw_traj), np.sin(yaw_traj)
        off = float(cfg.twin_cyl_offset)
        both_x = np.stack((x_traj + off * c_end, x_traj - off * c_end), axis=0)
        both_y = np.stack((y_traj + off * s_end, y_traj - off * s_end), axis=0)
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
            obs_ok = obs_ok | ((d_obs_end > d_obs_now + 0.02) & (min_d_obs >= d_obs_now - 0.01))

        if respect_owner_personal_space and owner is not None:
            d_owner_now = math.hypot(robot.x - owner.x, robot.y - owner.y)
            d_owner_traj = np.hypot(x_traj - float(owner.x), y_traj - float(owner.y))
            min_d_owner = np.min(d_owner_traj, axis=1)
            owner_ok = min_d_owner >= cfg.human_hard_clearance_m
            if d_owner_now < cfg.human_hard_clearance_m:
                owner_ok = owner_ok | (d_owner_traj[:, -1] > d_owner_now)
        else:
            min_d_owner = np.full(vx0.shape, 10.0, dtype=np.float64)
            owner_ok = np.ones(vx0.shape, dtype=bool)

        if crowd:
            cx_0 = np.array([c.x for c in crowd], dtype=np.float64)[:, None, None]
            cy_0 = np.array([c.y for c in crowd], dtype=np.float64)[:, None, None]
            cvx = np.array([c.vx for c in crowd], dtype=np.float64)[:, None, None]
            cvy = np.array([c.vy for c in crowd], dtype=np.float64)[:, None, None]
            k_3d = k_times[None, :, :]
            d_crowd_all = np.hypot(x_traj[None, :, :] - (cx_0 + cvx * k_3d), y_traj[None, :, :] - (cy_0 + cvy * k_3d))
            min_d_crowd = np.min(d_crowd_all, axis=(0, 2))
            d_crowd_now = float(np.min(np.hypot(robot.x - cx_0[:, 0, 0], robot.y - cy_0[:, 0, 0])))
            crowd_ok = min_d_crowd >= cfg.crowd_hard_clearance_m
            if d_crowd_now < cfg.crowd_hard_clearance_m:
                d_crowd_end = np.min(
                    np.hypot(x_traj[None, :, -1] - cx_0[:, :, 0], y_traj[None, :, -1] - cy_0[:, :, 0]),
                    axis=0,
                )
                crowd_ok = crowd_ok | (d_crowd_end > d_crowd_now)
        else:
            crowd_ok = np.ones(vx0.shape, dtype=bool)

        feasible = obs_ok & owner_ok & crowd_ok
        feasible_count = int(np.sum(feasible))
        if feasible_count == 0:
            brake_mask = is_braking & (np.abs(vx0 - vx_min) <= 1e-9) & (np.abs(vy0 - vy_zero) <= 1e-9)
            idxs = np.where(brake_mask)[0] if np.any(brake_mask) else np.arange(vx0.size, dtype=np.int64)
            yaw_align = np.cos(_wrap_angle_np(yaw_traj[idxs, -1] - dir_t))
            score = d_obs_end[idxs] + 1e-3 * yaw_align - 1e-4 * np.abs(wz0[idxs] - self._pwz)
            best_i = int(idxs[int(np.argmax(score))])
            return float(vx0[best_i]), float(vy0[best_i]), float(wz0[best_i]), float(-d_obs_end[best_i]), 0

        dist_end = np.hypot(x_traj[:, -1] - tx, y_traj[:, -1] - ty)
        cost_prog = 3.2 * dist_end
        yaw_end_err = np.abs(_wrap_angle_np(yaw_traj[:, -1] - dir_t))
        cost_yaw = 1.0 * yaw_end_err
        if heading_err > math.radians(85.0):
            cost_yaw = cost_yaw + 4.0 * vx0 + 4.0 * np.abs(vy0)
        cost_speed = 0.8 * ((vx0 - target_speed_vx) ** 2)
        cost_obs = 4.0 * np.sum(np.maximum(0.0, cfg.soft_obs_clearance_m - d_obs_traj) ** 2, axis=1)
        cost_human = 2.5 * (np.maximum(0.0, cfg.human_soft_clearance_m - min_d_owner) ** 2)
        cost_side = 0.5 * (vy0 ** 2)
        cost_smooth = 0.35 * ((vx0 - self._pvx) ** 2 + (vy0 - self._pvy) ** 2 + 0.4 * (wz0 - self._pwz) ** 2)

        total = np.where(feasible, cost_prog + cost_yaw + cost_speed + cost_obs + cost_human + cost_side + cost_smooth, np.inf)
        best_i = int(np.argmin(total))
        return float(vx0[best_i]), float(vy0[best_i]), float(wz0[best_i]), float(total[best_i]), feasible_count

    def _finish_step(
        self,
        t_start_ns: int,
        vx: float,
        vy: float,
        wz: float,
        state_name: str,
        anchor_xy: Tuple[float, float],
        goal_yaw: float,
        corridor_w: float,
        *,
        request_scan: bool,
        scan_goal: Optional[GoalPoseCmd],
        can_reclaim: bool,
        scan_max_vx: float,
        needs_decision: bool,
        decision_reason: str,
        front_free: float,
        w_left: float,
        w_right: float,
        doorway_ahead: bool,
        junction_ahead: bool,
        best_cost: float,
        feasible_count: int,
    ) -> LeashStepResult:
        cfg = self.cfg
        out_vx = _clip_float(float(vx), 0.0, cfg.max_vx)
        out_vy = _clip_float(float(vy), -cfg.max_vy, cfg.max_vy)
        out_wz = _clip_float(float(wz), -cfg.max_vyaw, cfg.max_vyaw)
        self._pvx = out_vx
        self._pvy = out_vy
        self._pwz = out_wz
        tick_ms = (time.perf_counter_ns() - t_start_ns) * 1e-6
        leash_d = self._leash.dist_m
        return LeashStepResult(
            vx=out_vx,
            vy=out_vy,
            wz=out_wz,
            reactive_state=state_name,
            anchor_xy=(float(anchor_xy[0]), float(anchor_xy[1])),
            goal_yaw=float(goal_yaw),
            corridor_w=float(corridor_w),
            r_des_m=float(leash_d) if leash_d is not None else 0.0,
            theta_des_deg=0.0,
            owner_heading_rad=float(self._lead_heading),
            lead_xy=(float(anchor_xy[0]), float(anchor_xy[1])),
            request_scan_fallback=bool(request_scan),
            scan_fallback_goal=scan_goal,
            can_reclaim_from_scan=bool(can_reclaim),
            tick_ms=float(tick_ms),
            best_cost=float(best_cost),
            feasible_count=int(feasible_count),
            scan_max_vx=float(_clip_float(scan_max_vx, 0.15, cfg.max_vx)),
            leash_dist_m=round(float(leash_d), 3) if leash_d is not None else None,
            leash_rate_mps=round(float(self._leash.rate_mps), 3),
            leash_zone=str(self._leash.zone),
            needs_decision=bool(needs_decision),
            decision_reason=str(decision_reason),
            front_free_m=round(float(front_free), 2),
            w_left_m=round(float(w_left), 2),
            w_right_m=round(float(w_right), 2),
            doorway_ahead=bool(doorway_ahead),
            junction_ahead=bool(junction_ahead),
            active_intent_action=self._active_intent.action if self._active_intent is not None else None,
        )

    def step(
        self,
        now: float,
        robot: RobotState,
        world: Optional[TrackedWorld],
        local_map: Any,
        *,
        uwb_dist_m: Optional[float] = None,
        use_scan_planner: bool = True,
        in_scan_fallback: bool = False,
    ) -> LeashStepResult:
        del in_scan_fallback
        t_start_ns = time.perf_counter_ns()
        dt = self._compute_dt(now)
        dw = self._slew_bounds(dt)
        vx_min, vx_max, vy_min, vy_max, wz_min, wz_max = dw
        cfg = self.cfg

        if self._state_enter_t is None:
            self._state_enter_t = float(now)
        if not self._heading_initialized:
            self._lead_heading = wrap_angle(float(robot.yaw))
            self._heading_initialized = True

        intent = self._prune_expired_intent(now)
        owner = world.owner if world is not None else None
        owner_seen = (
            (world is not None)
            and (owner is not None)
            and bool(world.owner_locked)
            and bool(world.owner_in_camera or world.owner_in_lidar)
        )
        crowd = list(world.crowd) if world is not None else []

        if owner_seen and owner is not None:
            self._last_owner_pos = (float(owner.x), float(owner.y))
            rel_yaw = wrap_angle(math.atan2(owner.y - robot.y, owner.x - robot.x) - robot.yaw)
            self._last_search_sign = 1.0 if rel_yaw >= 0.0 else -1.0
        elif world is not None and world.last_seen_owner_pos is not None:
            self._last_owner_pos = (
                float(world.last_seen_owner_pos[0]),
                float(world.last_seen_owner_pos[1]),
            )

        leash_d = self._leash.update(dt, robot, owner, owner_seen, uwb_dist_m)
        wl, wr = query_corridor_widths(local_map, robot.x, robot.y, self._lead_heading, max_probe=4.0)
        w_raw = wl + wr
        self._corridor_w_smooth = 0.70 * self._corridor_w_smooth + 0.30 * w_raw
        corridor_w = self._corridor_w_smooth

        ch_dir, front_free = probe_open_channel(local_map, robot, self._lead_heading, max_dist_m=4.0)
        doorway_ah, door_min_w, door_d = detect_doorway_ahead(
            local_map, robot, self._lead_heading, cfg.doorway_enter_w_m
        )
        junction_ah = detect_junction_ahead(local_map, robot, self._lead_heading, cfg.junction_branch_w_m)
        state_age = float(now) - self._state_enter_t

        # ===================================================================
        # STATE 1: CHECK_IN (host-owned calm stop & face owner; awaits RUA or local walk trigger)
        # ===================================================================
        if self._state == "CHECK_IN":
            # If RUA explicitly asked for stop_wait, stay calmly in CHECK_IN until TTL expires.
            # When RUA is actively heartbeating, hold local walk triggers up to check_in_rua_hold_s
            # so VLM adjudication is not preempted by the 0.45s local trigger; if RUA disconnects
            # or hold expires, local LEAD_AHEAD fallback resumes automatically.
            rua_holding = intent is not None and intent.action == "stop_wait"
            rua_anti_preempt = bool(self.is_rua_alive(now) and state_age < cfg.check_in_rua_hold_s)
            suppress_local = bool(rua_holding or rua_anti_preempt)

            if owner_seen and owner is not None:
                if self._checkin_owner_ref is None:
                    self._checkin_owner_ref = (float(owner.x), float(owner.y))

                ref_x, ref_y = self._checkin_owner_ref
                disp_x = owner.x - ref_x
                disp_y = owner.y - ref_y
                owner_disp = math.hypot(disp_x, disp_y)
                owner_speed = math.hypot(owner.vx, owner.vy)
                dist_to_owner = math.hypot(owner.x - robot.x, owner.y - robot.y)

                if (not suppress_local) and dist_to_owner > 2.35 and state_age >= 0.35:
                    self._transition("TURN_BACK_FIND", now, owner, reason="owner_far_rejoin")
                elif (not suppress_local) and state_age >= cfg.check_in_min_dwell_s:
                    # Local fallback walk triggers (when RUA has not overridden)
                    if owner_disp >= cfg.walk_intent_disp_m and owner_speed >= 0.15:
                        walk_dir = math.atan2(disp_y, disp_x)
                        cand_dir, cand_free = probe_open_channel(local_map, robot, walk_dir, max_dist_m=4.0)
                        if cand_free >= 0.90:
                            self._lead_heading = cand_dir
                            self._active_waypoint = None
                            self._transition("LEAD_AHEAD", now, owner, reason="owner_stepped_forward")
                    elif (
                        leash_d is not None
                        and leash_d <= cfg.leash_push_m
                        and self._leash.rate_mps <= -0.05
                    ):
                        away_dir = wrap_angle(math.atan2(robot.y - owner.y, robot.x - owner.x))
                        cand_dir, cand_free = probe_open_channel(local_map, robot, away_dir, max_dist_m=4.0)
                        if cand_free >= 1.10:
                            self._lead_heading = cand_dir
                            self._active_waypoint = None
                            self._transition("LEAD_AHEAD", now, owner, reason="leash_pushed_slack")

                if self._state == "CHECK_IN":
                    yaw_to_owner = wrap_angle(math.atan2(owner.y - robot.y, owner.x - robot.x))
                    yaw_err = wrap_angle(yaw_to_owner - robot.yaw)
                    if self._facing_locked:
                        if abs(yaw_err) >= math.radians(cfg.check_in_facing_deadband_deg + 5.0):
                            self._facing_locked = False
                    else:
                        if abs(yaw_err) <= math.radians(cfg.check_in_facing_deadband_deg):
                            self._facing_locked = True
                    wz_cmd = 0.0 if self._facing_locked else _clip_float(1.6 * yaw_err, -cfg.max_vyaw, cfg.max_vyaw)
                    return self._finish_step(
                        t_start_ns=t_start_ns,
                        vx=_clip_float(0.0, vx_min, vx_max),
                        vy=_clip_float(0.0, vy_min, vy_max),
                        wz=_clip_float(wz_cmd, wz_min, wz_max),
                        state_name="CHECK_IN",
                        anchor_xy=(float(robot.x), float(robot.y)),
                        goal_yaw=yaw_to_owner,
                        corridor_w=corridor_w,
                        request_scan=False,
                        scan_goal=None,
                        can_reclaim=True,
                        scan_max_vx=cfg.lead_slow_vx,
                        needs_decision=bool(self._facing_locked and not rua_holding),
                        decision_reason=self._last_decision_reason if self._facing_locked else "turning_to_owner",
                        front_free=front_free,
                        w_left=wl,
                        w_right=wr,
                        doorway_ahead=doorway_ah,
                        junction_ahead=junction_ah,
                        best_cost=0.0,
                        feasible_count=1,
                    )
            else:
                # Owner not in view during CHECK_IN -> briskly turn around to face them
                if state_age >= 0.30 and not rua_holding:
                    self._transition("TURN_BACK_FIND", now, owner, reason="owner_behind_checkin")
                else:
                    return self._finish_step(
                        t_start_ns=t_start_ns,
                        vx=_clip_float(0.0, vx_min, vx_max),
                        vy=_clip_float(0.0, vy_min, vy_max),
                        wz=_clip_float(0.0, wz_min, wz_max),
                        state_name="CHECK_IN",
                        anchor_xy=(float(robot.x), float(robot.y)),
                        goal_yaw=float(robot.yaw),
                        corridor_w=corridor_w,
                        request_scan=False,
                        scan_goal=None,
                        can_reclaim=True,
                        scan_max_vx=cfg.lead_slow_vx,
                        needs_decision=False,
                        decision_reason="settling_before_turn_back",
                        front_free=front_free,
                        w_left=wl,
                        w_right=wr,
                        doorway_ahead=doorway_ah,
                        junction_ahead=junction_ah,
                        best_cost=0.0,
                        feasible_count=1,
                    )

        # ===================================================================
        # STATE 2: LEAD_AHEAD (delegate far stable waypoint to SCAN-Planner; leash scales speed)
        # ===================================================================
        if self._state == "LEAD_AHEAD":
            # Gently keep local channel heading aligned when no explicit RUA waypoint is active
            if intent is None or intent.action not in ("lead_to", "lead_dir"):
                self._lead_heading = wrap_angle(self._lead_heading + 0.25 * wrap_angle(ch_dir - self._lead_heading))

            wp_xy, wp_yaw, arrived_rua = self._select_stable_lead_waypoint(robot, local_map, intent, front_free)

            leash_is_tight = self._leash.is_tight
            dead_end = front_free < 0.70 and (intent is None or intent.action != "lead_to")
            at_junction = (
                state_age >= 1.4
                and (float(now) - self._last_junction_t) >= cfg.junction_cooldown_s
                and junction_ah
            )
            periodic_check = (intent is None) and (state_age >= cfg.periodic_check_in_s)

            if (
                doorway_ah
                and front_free >= 0.80
                and not leash_is_tight
                and abs(wrap_angle(self._lead_heading - robot.yaw)) <= math.radians(40.0)
                and (not junction_ah)
            ):
                # Commit cleanly through doorway to a safe point 1.5 m beyond the frame
                pass_d = max(1.8, door_d + cfg.doorway_clear_beyond_m)
                gx = robot.x + pass_d * math.cos(self._lead_heading)
                gy = robot.y + pass_d * math.sin(self._lead_heading)
                gx, gy = query_project_to_clearance(
                    local_map, gx, gy, min_clearance_m=cfg.waypoint_min_clearance_m
                )
                self._active_waypoint = (float(gx), float(gy))
                self._active_goal_yaw = self._lead_heading
                self._transition("YIELD_PASS", now, owner, reason="doorway_ahead")
            elif arrived_rua or (state_age >= cfg.lead_min_dwell_s and (leash_is_tight or dead_end or at_junction or periodic_check)):
                reason = (
                    "arrived_rua_waypoint"
                    if arrived_rua
                    else (
                        "leash_tight"
                        if leash_is_tight
                        else ("junction_ahead" if at_junction else ("dead_end" if dead_end else "periodic_checkin"))
                    )
                )
                if at_junction:
                    self._last_junction_t = float(now)
                if arrived_rua:
                    self._active_intent = None
                self._transition("CHECK_IN", now, owner, reason=reason)
                return self._finish_step(
                    t_start_ns=t_start_ns,
                    vx=_clip_float(0.0, vx_min, vx_max),
                    vy=_clip_float(0.0, vy_min, vy_max),
                    wz=_clip_float(0.0, wz_min, wz_max),
                    state_name="CHECK_IN",
                    anchor_xy=(float(robot.x), float(robot.y)),
                    goal_yaw=float(robot.yaw),
                    corridor_w=corridor_w,
                    request_scan=False,
                    scan_goal=None,
                    can_reclaim=True,
                    scan_max_vx=cfg.lead_slow_vx,
                    needs_decision=True,
                    decision_reason=reason,
                    front_free=front_free,
                    w_left=wl,
                    w_right=wr,
                    doorway_ahead=doorway_ah,
                    junction_ahead=junction_ah,
                    best_cost=0.0,
                    feasible_count=1,
                )

            if self._state == "LEAD_AHEAD":
                v_tgt = self._leash.compute_lead_speed(intent.speed_mps if intent is not None else None)
                scan_goal = self._build_scan_goal(wp_xy, wp_yaw, corridor_w, FSMState.COUPLED_FOLLOW)
                if use_scan_planner:
                    return self._finish_step(
                        t_start_ns=t_start_ns,
                        vx=0.0,
                        vy=0.0,
                        wz=0.0,
                        state_name="LEAD_AHEAD",
                        anchor_xy=wp_xy,
                        goal_yaw=wp_yaw,
                        corridor_w=corridor_w,
                        request_scan=True,
                        scan_goal=scan_goal,
                        can_reclaim=False,
                        scan_max_vx=v_tgt,
                        needs_decision=False,
                        decision_reason="",
                        front_free=front_free,
                        w_left=wl,
                        w_right=wr,
                        doorway_ahead=doorway_ah,
                        junction_ahead=junction_ah,
                        best_cost=0.0,
                        feasible_count=1,
                    )
                vx_o, vy_o, wz_o, b_cost, feas = self._solve_local_forward_dwa(
                    robot=robot,
                    local_map=local_map,
                    target_xy=wp_xy,
                    target_speed_vx=v_tgt,
                    owner=owner,
                    crowd=crowd,
                    dw=dw,
                    respect_owner_personal_space=True,
                )
                return self._finish_step(
                    t_start_ns=t_start_ns,
                    vx=vx_o,
                    vy=vy_o,
                    wz=wz_o,
                    state_name="LEAD_AHEAD",
                    anchor_xy=wp_xy,
                    goal_yaw=wp_yaw,
                    corridor_w=corridor_w,
                    request_scan=False,
                    scan_goal=scan_goal,
                    can_reclaim=True,
                    scan_max_vx=v_tgt,
                    needs_decision=False,
                    decision_reason="",
                    front_free=front_free,
                    w_left=wl,
                    w_right=wr,
                    doorway_ahead=doorway_ah,
                    junction_ahead=junction_ah,
                    best_cost=b_cost,
                    feasible_count=feas,
                )

        # ===================================================================
        # STATE 3: YIELD_PASS (commit cleanly through narrow doorway, then CHECK_IN beyond it)
        # ===================================================================
        if self._state == "YIELD_PASS":
            if w_raw < cfg.doorway_enter_w_m:
                self._doorway_entered_narrow = True
            if self._doorway_entered_narrow and w_raw >= cfg.doorway_exit_w_m and not doorway_ah:
                self._doorway_clear_elapsed += dt
            elif not self._doorway_entered_narrow and state_age >= 1.5 and w_raw >= cfg.doorway_exit_w_m and not doorway_ah:
                self._doorway_clear_elapsed += dt
            else:
                self._doorway_clear_elapsed = 0.0

            if self._active_waypoint is None:
                pass_d = max(1.8, door_d + cfg.doorway_clear_beyond_m)
                gx = robot.x + pass_d * math.cos(self._lead_heading)
                gy = robot.y + pass_d * math.sin(self._lead_heading)
                gx, gy = query_project_to_clearance(
                    local_map, gx, gy, min_clearance_m=cfg.waypoint_min_clearance_m
                )
                self._active_waypoint = (float(gx), float(gy))
                self._active_goal_yaw = self._lead_heading

            wp_xy = self._active_waypoint
            dist_wp = math.hypot(wp_xy[0] - robot.x, wp_xy[1] - robot.y)

            if (
                self._doorway_clear_elapsed >= 0.45
                or (dist_wp <= 0.45 and w_raw >= cfg.doorway_exit_w_m)
                or front_free < 0.60
                or (leash_d is not None and leash_d >= cfg.leash_tight_m + 0.70)
                or state_age >= 9.0
            ):
                if intent is not None and intent.action == "yield_pass":
                    self._active_intent = None
                self._transition("CHECK_IN", now, owner, reason="cleared_doorway")
                return self._finish_step(
                    t_start_ns=t_start_ns,
                    vx=_clip_float(0.0, vx_min, vx_max),
                    vy=_clip_float(0.0, vy_min, vy_max),
                    wz=_clip_float(0.0, wz_min, wz_max),
                    state_name="CHECK_IN",
                    anchor_xy=(float(robot.x), float(robot.y)),
                    goal_yaw=float(robot.yaw),
                    corridor_w=corridor_w,
                    request_scan=False,
                    scan_goal=None,
                    can_reclaim=True,
                    scan_max_vx=cfg.lead_slow_vx,
                    needs_decision=True,
                    decision_reason="cleared_doorway",
                    front_free=front_free,
                    w_left=wl,
                    w_right=wr,
                    doorway_ahead=doorway_ah,
                    junction_ahead=junction_ah,
                    best_cost=0.0,
                    feasible_count=1,
                )

            v_pass = min(cfg.max_vx, intent.speed_mps if (intent and intent.speed_mps) else cfg.yield_pass_vx)
            scan_goal = self._build_scan_goal(wp_xy, self._active_goal_yaw, corridor_w, FSMState.NARROW_SINGLE_FILE)
            if use_scan_planner:
                return self._finish_step(
                    t_start_ns=t_start_ns,
                    vx=0.0,
                    vy=0.0,
                    wz=0.0,
                    state_name="YIELD_PASS",
                    anchor_xy=wp_xy,
                    goal_yaw=self._active_goal_yaw,
                    corridor_w=corridor_w,
                    request_scan=True,
                    scan_goal=scan_goal,
                    can_reclaim=False,
                    scan_max_vx=v_pass,
                    needs_decision=False,
                    decision_reason="",
                    front_free=front_free,
                    w_left=wl,
                    w_right=wr,
                    doorway_ahead=doorway_ah,
                    junction_ahead=junction_ah,
                    best_cost=0.0,
                    feasible_count=1,
                )
            vx_o, vy_o, wz_o, b_cost, feas = self._solve_local_forward_dwa(
                robot=robot,
                local_map=local_map,
                target_xy=wp_xy,
                target_speed_vx=v_pass,
                owner=owner,
                crowd=crowd,
                dw=dw,
                respect_owner_personal_space=True,
            )
            return self._finish_step(
                t_start_ns=t_start_ns,
                vx=vx_o,
                vy=vy_o,
                wz=wz_o,
                state_name="YIELD_PASS",
                anchor_xy=wp_xy,
                goal_yaw=self._active_goal_yaw,
                corridor_w=corridor_w,
                request_scan=False,
                scan_goal=scan_goal,
                can_reclaim=True,
                scan_max_vx=v_pass,
                needs_decision=False,
                decision_reason="",
                front_free=front_free,
                w_left=wl,
                w_right=wr,
                doorway_ahead=doorway_ah,
                junction_ahead=junction_ah,
                best_cost=b_cost,
                feasible_count=feas,
            )

        # ===================================================================
        # STATE 4: TURN_BACK_FIND (turn in place locally to reacquire; jog back if far)
        # ===================================================================
        if owner_seen and owner is not None:
            dist_to_owner = math.hypot(owner.x - robot.x, owner.y - robot.y)
            yaw_to_owner = wrap_angle(math.atan2(owner.y - robot.y, owner.x - robot.x))
            if dist_to_owner <= cfg.rejoin_stop_dist_m + 0.15:
                if intent is not None and intent.action == "turn_back_find":
                    self._active_intent = None
                self._transition("CHECK_IN", now, owner, reason="rejoined_owner")
                return self._finish_step(
                    t_start_ns=t_start_ns,
                    vx=_clip_float(0.0, vx_min, vx_max),
                    vy=_clip_float(0.0, vy_min, vy_max),
                    wz=_clip_float(1.6 * wrap_angle(yaw_to_owner - robot.yaw), wz_min, wz_max),
                    state_name="CHECK_IN",
                    anchor_xy=(float(robot.x), float(robot.y)),
                    goal_yaw=yaw_to_owner,
                    corridor_w=corridor_w,
                    request_scan=False,
                    scan_goal=None,
                    can_reclaim=True,
                    scan_max_vx=cfg.lead_slow_vx,
                    needs_decision=True,
                    decision_reason="rejoined_owner",
                    front_free=front_free,
                    w_left=wl,
                    w_right=wr,
                    doorway_ahead=doorway_ah,
                    junction_ahead=junction_ah,
                    best_cost=0.0,
                    feasible_count=1,
                )

            ux = (robot.x - owner.x) / max(1e-4, dist_to_owner)
            uy = (robot.y - owner.y) / max(1e-4, dist_to_owner)
            rx_t = owner.x + cfg.rejoin_stop_dist_m * ux
            ry_t = owner.y + cfg.rejoin_stop_dist_m * uy
            rx_t, ry_t = query_project_to_clearance(
                local_map, rx_t, ry_t, min_clearance_m=cfg.waypoint_min_clearance_m
            )
            rejoin_xy = (float(rx_t), float(ry_t))
            v_rejoin = min(cfg.max_vx, cfg.lead_fast_vx)
            scan_goal = self._build_scan_goal(rejoin_xy, yaw_to_owner, corridor_w, FSMState.CORNER_BREADCRUMB)
            if use_scan_planner:
                return self._finish_step(
                    t_start_ns=t_start_ns,
                    vx=0.0,
                    vy=0.0,
                    wz=0.0,
                    state_name="TURN_BACK_FIND",
                    anchor_xy=rejoin_xy,
                    goal_yaw=yaw_to_owner,
                    corridor_w=corridor_w,
                    request_scan=True,
                    scan_goal=scan_goal,
                    can_reclaim=False,
                    scan_max_vx=v_rejoin,
                    needs_decision=False,
                    decision_reason="",
                    front_free=front_free,
                    w_left=wl,
                    w_right=wr,
                    doorway_ahead=doorway_ah,
                    junction_ahead=junction_ah,
                    best_cost=0.0,
                    feasible_count=1,
                )
            vx_o, vy_o, wz_o, b_cost, feas = self._solve_local_forward_dwa(
                robot=robot,
                local_map=local_map,
                target_xy=rejoin_xy,
                target_speed_vx=v_rejoin,
                owner=owner,
                crowd=crowd,
                dw=dw,
                respect_owner_personal_space=True,
            )
            return self._finish_step(
                t_start_ns=t_start_ns,
                vx=vx_o,
                vy=vy_o,
                wz=wz_o,
                state_name="TURN_BACK_FIND",
                anchor_xy=rejoin_xy,
                goal_yaw=yaw_to_owner,
                corridor_w=corridor_w,
                request_scan=False,
                scan_goal=scan_goal,
                can_reclaim=True,
                scan_max_vx=v_rejoin,
                needs_decision=False,
                decision_reason="",
                front_free=front_free,
                w_left=wl,
                w_right=wr,
                doorway_ahead=doorway_ah,
                junction_ahead=junction_ah,
                best_cost=b_cost,
                feasible_count=feas,
            )

        # Owner not seen yet: crisp local in-place 360-deg scan; after full turn, jog toward last seen spot
        self._search_swept_rad += abs(self._pwz) * dt
        if self._search_swept_rad >= 2.0 * math.pi and self._last_owner_pos is not None:
            lx, ly = self._last_owner_pos
            if math.hypot(lx - robot.x, ly - robot.y) > 0.80:
                lx, ly = query_project_to_clearance(
                    local_map, lx, ly, min_clearance_m=cfg.waypoint_min_clearance_m
                )
                lyaw = wrap_angle(math.atan2(ly - robot.y, lx - robot.x))
                scan_goal = self._build_scan_goal((lx, ly), lyaw, corridor_w, FSMState.CORNER_BREADCRUMB)
                if use_scan_planner:
                    return self._finish_step(
                        t_start_ns=t_start_ns,
                        vx=0.0,
                        vy=0.0,
                        wz=0.0,
                        state_name="TURN_BACK_FIND",
                        anchor_xy=(lx, ly),
                        goal_yaw=lyaw,
                        corridor_w=corridor_w,
                        request_scan=True,
                        scan_goal=scan_goal,
                        can_reclaim=False,
                        scan_max_vx=min(cfg.max_vx, 0.45),
                        needs_decision=True,
                        decision_reason="owner_lost_heading_to_last_seen",
                        front_free=front_free,
                        w_left=wl,
                        w_right=wr,
                        doorway_ahead=doorway_ah,
                        junction_ahead=junction_ah,
                        best_cost=0.0,
                        feasible_count=1,
                    )
                vx_o, vy_o, wz_o, b_cost, feas = self._solve_local_forward_dwa(
                    robot=robot,
                    local_map=local_map,
                    target_xy=(lx, ly),
                    target_speed_vx=min(cfg.max_vx, 0.45),
                    owner=None,
                    crowd=crowd,
                    dw=dw,
                    respect_owner_personal_space=False,
                )
                return self._finish_step(
                    t_start_ns=t_start_ns,
                    vx=vx_o,
                    vy=vy_o,
                    wz=wz_o,
                    state_name="TURN_BACK_FIND",
                    anchor_xy=(lx, ly),
                    goal_yaw=lyaw,
                    corridor_w=corridor_w,
                    request_scan=False,
                    scan_goal=scan_goal,
                    can_reclaim=True,
                    scan_max_vx=min(cfg.max_vx, 0.45),
                    needs_decision=True,
                    decision_reason="owner_lost_heading_to_last_seen",
                    front_free=front_free,
                    w_left=wl,
                    w_right=wr,
                    doorway_ahead=doorway_ah,
                    junction_ahead=junction_ah,
                    best_cost=b_cost,
                    feasible_count=feas,
                )

        wz_scan = _clip_float(self._last_search_sign * cfg.search_yaw_rate, wz_min, wz_max)
        return self._finish_step(
            t_start_ns=t_start_ns,
            vx=_clip_float(0.0, vx_min, vx_max),
            vy=_clip_float(0.0, vy_min, vy_max),
            wz=wz_scan,
            state_name="TURN_BACK_FIND",
            anchor_xy=(float(robot.x), float(robot.y)),
            goal_yaw=wrap_angle(robot.yaw + self._last_search_sign * 0.8),
            corridor_w=corridor_w,
            request_scan=False,
            scan_goal=None,
            can_reclaim=True,
            scan_max_vx=cfg.lead_slow_vx,
            needs_decision=False,
            decision_reason="scanning_for_owner",
            front_free=front_free,
            w_left=wl,
            w_right=wr,
            doorway_ahead=doorway_ah,
            junction_ahead=junction_ah,
            best_cost=0.0,
            feasible_count=1,
        )
