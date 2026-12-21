"""Three-FOV active accompaniment planner, Active Glance, and 4-state safety FSM.

Implements the upper-layer pose planner for Unitree As2 with:
- Forward-hemisphere Hesai 128-line LiDAR (safe ±85 deg, edge ±95 deg, blind rear)
- Head-mounted RealSense D455 RGB-D camera (±43.0 deg RGB, ±43.5 deg Depth)
- Low-rate noisy UWB watchdog & coarse reacquisition guidance
- SCAN-Planner `(x_goal, y_goal, yaw_goal)` interface (tangent primary + holonomic ablation)

All planning logic is pure-Python/NumPy, ROS-free, and strictly causal.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .types import (
    AlertEvent,
    CandidateDebug,
    FSMState,
    GoalPoseCmd,
    MVConfig,
    RobotState,
    TrackedPerson,
    TrackedWorld,
    UncertaintyOutput,
    YawMode,
    wrap_angle,
)
from .uncertainty import ConformalReachableUncertainty, breathing_smoothstep


@dataclass
class _EvaluatedCandidate:
    """Internal representation of a feasible candidate pose and its cost breakdown."""

    x: float
    y: float
    yaw: float
    yaw_mode: YawMode
    r: float
    theta_rad: float
    theta_deg: float
    side: int
    cost: float
    human_fov_err_deg: float


class _LocalMapAdapter:
    """Duck-typed safe wrapper around `ObstacleGrid` (or None in unit tests)."""

    def __init__(self, local_map: Any) -> None:
        self.grid = local_map
        self._twin_nargs: Optional[int] = None
        self._los_accepts_pad: Optional[bool] = None
        self._min_corr_takes_points: Optional[bool] = None
        if local_map is not None:
            twin_fn = getattr(local_map, "twin_cylinder_collision", None)
            if twin_fn is not None:
                try:
                    sig = inspect.signature(twin_fn)
                    self._twin_nargs = len(sig.parameters)
                except (TypeError, ValueError):
                    self._twin_nargs = 3
            los_fn = getattr(local_map, "line_of_sight", None)
            if los_fn is not None:
                try:
                    sig = inspect.signature(los_fn)
                    self._los_accepts_pad = "pad_m" in sig.parameters or len(sig.parameters) >= 5
                except (TypeError, ValueError):
                    self._los_accepts_pad = True
            mc_fn = getattr(local_map, "min_corridor_width_ahead", None)
            if mc_fn is not None:
                try:
                    sig = inspect.signature(mc_fn)
                    params = list(sig.parameters.keys())
                    self._min_corr_takes_points = bool(params and params[0] == "points")
                except (TypeError, ValueError):
                    self._min_corr_takes_points = False

    def clearance(self, x: float, y: float) -> float:
        if self.grid is None:
            return 10.0
        return float(self.grid.clearance(x, y))

    def is_occupied(self, x: float, y: float) -> bool:
        if self.grid is None:
            return False
        return bool(self.grid.is_occupied(x, y))

    def line_of_sight(self, x0: float, y0: float, x1: float, y1: float, pad_m: float = 0.05) -> bool:
        if self.grid is None:
            return True
        if self._los_accepts_pad:
            return bool(self.grid.line_of_sight(x0, y0, x1, y1, pad_m=pad_m))
        return bool(self.grid.line_of_sight(x0, y0, x1, y1))

    def twin_cylinder_collision(self, x: float, y: float, yaw: float, radius: float, offset: float) -> bool:
        if self.grid is None:
            return False
        if self._twin_nargs is not None and self._twin_nargs >= 5:
            return bool(self.grid.twin_cylinder_collision(x, y, yaw, radius, offset))
        return bool(self.grid.twin_cylinder_collision(x, y, yaw))

    def corridor_widths(self, x: float, y: float, heading: float) -> Tuple[float, float]:
        if self.grid is None:
            return (5.0, 5.0)
        wl, wr = self.grid.corridor_widths(x, y, heading)
        return float(wl), float(wr)

    def min_corridor_width_ahead(
        self,
        x: float,
        y: float,
        heading: float,
        probe_points: Optional[List[Tuple[float, float, float]]] = None,
    ) -> float:
        if self.grid is None:
            return 10.0
        if self._min_corr_takes_points:
            pts = probe_points if probe_points else [(x, y, heading)]
            res = self.grid.min_corridor_width_ahead(pts)
        else:
            res = self.grid.min_corridor_width_ahead(x, y, heading)
        if isinstance(res, (tuple, list)):
            return float(res[0])
        return float(res)


def _point_to_segment_dist_sq(
    px: np.ndarray,
    py: np.ndarray,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> np.ndarray:
    """Vectorized squared Euclidean distance from arrays of points `(px, py)` to segment `a -> b`."""
    dx = bx - ax
    dy = by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq < 1e-10:
        return (px - ax) ** 2 + (py - ay) ** 2
    t = ((px - ax) * dx + (py - ay) * dy) / seg_len_sq
    t = np.clip(t, 0.0, 1.0)
    proj_x = ax + t * dx
    proj_y = ay + t * dy
    return (px - proj_x) ** 2 + (py - proj_y) ** 2


def _segment_to_polyline_min_dist(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    poly_x: np.ndarray,
    poly_y: np.ndarray,
) -> float:
    """Minimum distance between segment `(a -> b)` and sampled polyline `(poly_x, poly_y)`."""
    d2 = _point_to_segment_dist_sq(poly_x, poly_y, ax, ay, bx, by)
    return float(math.sqrt(float(np.min(d2))))


def _blend_angles(a: float, b: float, weight_b: float) -> float:
    """Circular linear interpolation between angles `a` and `b`."""
    wb = max(0.0, min(1.0, weight_b))
    wa = 1.0 - wb
    sx = wa * math.cos(a) + wb * math.cos(b)
    sy = wa * math.sin(a) + wb * math.sin(b)
    if sx * sx + sy * sy < 1e-12:
        return wrap_angle(a)
    return wrap_angle(math.atan2(sy, sx))


class MutualVisibilityPlanner:
    """Upper-layer active accompaniment planner under forward-hemisphere FOV constraints."""

    def __init__(self, cfg: MVConfig) -> None:
        self.cfg = cfg
        self._uq = ConformalReachableUncertainty(self.cfg)
        self.reset()

    def reset(self) -> None:
        """Reset all internal FSM, prediction, hysteresis, breadcrumb, and glance state."""
        self._uq.reset()
        self._state: FSMState = FSMState.COUPLED_FOLLOW
        self._prev_t: Optional[float] = None

        # Breadcrumb trail & last seen target state
        self._breadcrumbs: List[Tuple[float, float]] = []
        self._last_owner_pos: Optional[Tuple[float, float]] = None
        self._last_owner_heading: float = 0.0
        self._last_seen_edge_sign: float = 1.0

        # Narrow corridor & Side-Arc Re-entry state
        self._narrow_exit_timer: float = 0.0
        self._reentry_stage: int = 0
        self._reentry_side: int = int(self.cfg.preferred_side or 1)

        # Lost target recovery timers
        self._reacquire_elapsed: float = 0.0
        self._breadcrumb_scan_elapsed: float = 0.0
        self._breadcrumb_arrived: bool = False

        # Stationary monitoring
        self._stationary_elapsed: float = 0.0

        # Active Glance state
        self._glance_active: bool = False
        self._glance_elapsed: float = 0.0
        self._glance_cooldown_until: float = -1e9
        self._glance_reason: str = ""

        # Hysteresis & side-switch anti-jitter
        self._prev_goal_xy: Optional[Tuple[float, float]] = None
        self._prev_goal_yaw: Optional[float] = None
        self._current_side: int = 1 if self.cfg.preferred_side >= 0 else -1
        self._last_cfg_preferred_side: int = self.cfg.preferred_side
        self._side_dwell_elapsed: float = self.cfg.side_dwell_s
        self._pending_side: Optional[int] = None
        self._pending_side_count: int = 0

    def plan(self, world: TrackedWorld) -> GoalPoseCmd:
        """Compute next `(x_goal, y_goal, yaw_goal)`, FSM state, yaw mode, and alerts."""
        dt = self._compute_dt(world.t)
        robot = world.robot
        lmap = _LocalMapAdapter(world.local_map)

        # Respect dynamic external preferred_side updates (e.g. curbside preference)
        cfg_side = 1 if self.cfg.preferred_side >= 0 else -1
        if self.cfg.preferred_side != self._last_cfg_preferred_side:
            self._last_cfg_preferred_side = self.cfg.preferred_side
            self._current_side = cfg_side
            self._side_dwell_elapsed = 0.0
            self._pending_side = None
            self._pending_side_count = 0

        self._side_dwell_elapsed += dt

        alerts: List[AlertEvent] = []
        debug: Dict[str, Any] = {
            "pred_owner_traj": [],
            "pred_lead_pos": None,
            "reentry_stage": self._reentry_stage,
            "glance_reason": "",
            "corridor_WL": 5.0,
            "corridor_WR": 5.0,
            "uq_u": 0.0,
            "uq_r_unc_m": 0.0,
            "uq_q_k": float(self._uq.q_k),
            "uq_rho_branch": 0.0,
            "uq_e_tether_m": 0.0,
            "uq_r_eff_m": float(self.cfg.uq_r_budget_m),
            "theta_des_deg": float(self.cfg.breathing_theta_front_deg),
        }

        # Sync last seen hints from perception
        if world.last_seen_owner_pos is not None:
            self._last_owner_pos = (float(world.last_seen_owner_pos[0]), float(world.last_seen_owner_pos[1]))
            if not self._breadcrumbs:
                self._breadcrumbs.append(self._last_owner_pos)
        self._last_seen_edge_sign = 1.0 if world.last_seen_edge_sign >= 0.0 else -1.0

        # Check robot proximity to static obstacles for OBSTACLE_CLOSE alert
        robot_clr = lmap.clearance(robot.x, robot.y)
        if robot_clr < self.cfg.obstacle_clearance_m + 0.12:
            alerts.append(
                AlertEvent(
                    code="OBSTACLE_CLOSE",
                    severity="warn",
                    message=f"Static obstacle within {robot_clr:.2f} m of robot",
                    t=world.t,
                )
            )

        # Determine whether owner is actively tracked or lost
        owner = world.owner
        if not self.cfg.use_speed_breathing:
            owner_actively_tracked = (
                owner is not None
                and world.owner_locked
                and world.time_since_owner_seen <= self.cfg.loss_reacquire_timeout_s
            )
        else:
            if owner is not None and world.owner_locked:
                if world.owner_in_lidar or world.owner_in_camera:
                    owner_actively_tracked = True
                else:
                    has_los = lmap.line_of_sight(robot.x, robot.y, owner.x, owner.y, pad_m=0.04)
                    loss_limit = (
                        self.cfg.occlusion_lost_timeout_s
                        if not has_los
                        else self.cfg.breathing_lost_timeout_s
                    )
                    owner_actively_tracked = world.time_since_owner_seen <= loss_limit
            else:
                owner_actively_tracked = False

        if owner_actively_tracked and owner is not None:
            self._record_breadcrumb(owner.x, owner.y)
            self._last_owner_pos = (owner.x, owner.y)
            self._last_owner_heading = owner.heading
            self._reacquire_elapsed = 0.0
            self._breadcrumb_scan_elapsed = 0.0
            self._breadcrumb_arrived = False
        else:
            # Handle lost target recovery (IN_PLACE_REACQUIRE / CORNER_BREADCRUMB)
            return self._plan_lost_recovery(world, dt, lmap, alerts, debug)

        # --- Owner is tracked ---
        assert owner is not None
        v_h = math.hypot(owner.vx, owner.vy)
        is_stationary = v_h <= self.cfg.stationary_speed_mps

        if is_stationary:
            self._stationary_elapsed += dt
        else:
            self._stationary_elapsed = 0.0

        if self._stationary_elapsed >= self.cfg.long_stop_alert_s:
            alerts.append(
                AlertEvent(
                    code="LONG_STOP",
                    severity="warn",
                    message=f"Owner stationary for {self._stationary_elapsed:.1f} s",
                    t=world.t,
                )
            )

        # 1. Causal 3-hypothesis CTRV prediction + UQ envelope + uncertainty-modulated lead + CV crowd prediction
        pred_t, pred_x, pred_y, pred_phi = self._predict_owner_ctrv(owner)
        wl, wr = lmap.corridor_widths(owner.x, owner.y, owner.heading)
        L_b = self.cfg.uq_branch_lookahead_m
        if is_stationary:
            wl_ahead, wr_ahead = wl, wr
        else:
            tau_b = min(self.cfg.pred_horizon_s, L_b / max(0.6, v_h))
            px_b, py_b, phi_b = self._sample_pred_at_time(pred_t, pred_x, pred_y, pred_phi, tau_b)
            if lmap.line_of_sight(owner.x, owner.y, px_b, py_b, pad_m=0.02):
                wl_ahead, wr_ahead = lmap.corridor_widths(px_b, py_b, phi_b)
            else:
                wl_ahead, wr_ahead = wl, wr

        uq_out = self._uq.step(world, wl, wr, wl_ahead, wr_ahead)
        g_u = breathing_smoothstep(uq_out.u, self.cfg.breathing_u_low)
        theta_des_breathing = self.cfg.breathing_theta_front_deg + g_u * (
            self.cfg.breathing_theta_obs_deg - self.cfg.breathing_theta_front_deg
        )
        debug["uq_u"] = float(uq_out.u)
        debug["uq_r_unc_m"] = float(uq_out.r_unc_m)
        debug["uq_q_k"] = float(uq_out.q_k)
        debug["uq_rho_branch"] = float(uq_out.rho_branch)
        debug["uq_e_tether_m"] = float(uq_out.e_tether_filtered_m)
        debug["uq_r_eff_m"] = float(uq_out.r_eff_m)
        debug["theta_des_deg"] = float(theta_des_breathing)

        tau_lead = self._compute_lead_time(v_h)
        if self.cfg.use_speed_breathing and (not self.cfg.holonomic_yaw) and (not is_stationary):
            tau_lead = tau_lead * (1.0 - 0.70 * g_u)
        px_lead, py_lead, phi_lead = self._sample_pred_at_time(pred_t, pred_x, pred_y, pred_phi, tau_lead)
        crowd_trajs = self._predict_crowd_cv(world.crowd, pred_t)

        debug["pred_owner_traj"] = [(float(pred_x[i]), float(pred_y[i])) for i in range(len(pred_t))]
        debug["pred_lead_pos"] = (float(px_lead), float(py_lead))

        # Human 0.8 s future corridor polyline
        corr_mask = pred_t <= self.cfg.human_corridor_horizon_s + 1e-6
        corr_x = pred_x[corr_mask]
        corr_y = pred_y[corr_mask]
        if len(corr_x) == 0:
            corr_x = np.array([owner.x], dtype=np.float64)
            corr_y = np.array([owner.y], dtype=np.float64)

        # 2. Corridor width analysis ahead of human + alerts
        probe_points: List[Tuple[float, float, float]] = [
            (float(pred_x[i]), float(pred_y[i]), float(pred_phi[i]))
            for i in range(0, len(pred_t), 3)
        ]
        if is_stationary:
            c_h, s_h = math.cos(owner.heading), math.sin(owner.heading)
            probe_points.extend(
                [
                    (owner.x + 0.75 * c_h, owner.y + 0.75 * s_h, owner.heading),
                    (owner.x + 1.50 * c_h, owner.y + 1.50 * s_h, owner.heading),
                ]
            )
        min_w_ahead = lmap.min_corridor_width_ahead(owner.x, owner.y, owner.heading, probe_points=probe_points)
        corridor_width_m = min(min_w_ahead, wl + wr)
        debug["corridor_WL"] = float(wl)
        debug["corridor_WR"] = float(wr)

        if corridor_width_m < self.cfg.narrow_corridor_width_m:
            alerts.append(
                AlertEvent(
                    code="NARROW_AHEAD",
                    severity="warn",
                    message=f"Narrow corridor ahead ({corridor_width_m:.2f} m)",
                    t=world.t,
                )
            )

        # Check owner clearance for OBSTACLE_CLOSE
        owner_clr = lmap.clearance(owner.x, owner.y)
        if owner_clr < 0.52 and not any(a.code == "OBSTACLE_CLOSE" for a in alerts):
            alerts.append(
                AlertEvent(
                    code="OBSTACLE_CLOSE",
                    severity="info",
                    message=f"Obstacle near owner ({owner_clr:.2f} m)",
                    t=world.t,
                )
            )

        # Check crowd crossing alert
        if self._detect_crowd_crossing(world.crowd, crowd_trajs, owner, robot, px_lead, py_lead):
            alerts.append(
                AlertEvent(
                    code="CROWD_CROSSING",
                    severity="warn",
                    message="Pedestrian crossing near owner/robot LOS",
                    t=world.t,
                )
            )

        # 3. FSM transition between COUPLED_FOLLOW and NARROW_SINGLE_FILE + Side-Arc Re-entry
        theta_robot_now_deg = abs(math.degrees(wrap_angle(math.atan2(robot.y - owner.y, robot.x - owner.x) - owner.heading)))
        self._update_tracked_fsm(dt, corridor_width_m, wl, wr, theta_robot_now_deg)

        # Unreacquired-Breathing Lookback Sweep when straight slowdown did not re-capture owner
        if (
            self.cfg.use_speed_breathing
            and (not self.cfg.holonomic_yaw)
            and self._state == FSMState.COUPLED_FOLLOW
            and (not is_stationary)
            and (not (world.owner_in_lidar or world.owner_in_camera))
            and uq_out.u >= 0.99
            and world.time_since_owner_seen >= 1.55
        ):
            uwb_bear_look = (
                world.uwb_coarse_bearing_rad
                if (world.uwb_bearing_reliable and world.uwb_coarse_bearing_rad is not None and math.isfinite(world.uwb_coarse_bearing_rad))
                else None
            )
            yaw_look = (
                wrap_angle(robot.yaw + uwb_bear_look)
                if uwb_bear_look is not None
                else wrap_angle(math.atan2(owner.y - robot.y, owner.x - robot.x))
            )
            return GoalPoseCmd(
                x_goal=float(robot.x),
                y_goal=float(robot.y),
                yaw_goal=float(yaw_look),
                state=self._state,
                yaw_mode=YawMode.IN_PLACE_YAW,
                is_glance=False,
                preferred_side=self._current_side,
                lead_time_s=float(tau_lead),
                corridor_width_m=float(corridor_width_m),
                alert_events=alerts,
                debug=debug,
            )

        # 4. Active Glance update (COUPLED_FOLLOW only)
        self._update_active_glance(world, owner, dt)
        debug["glance_reason"] = self._glance_reason if self._glance_active else ""
        debug["reentry_stage"] = self._reentry_stage

        # In Tangent Mode, Active Glance executes brief in-place turn toward owner
        if self._glance_active and not self.cfg.holonomic_yaw:
            alpha_human_now = wrap_angle(math.atan2(owner.y - robot.y, owner.x - robot.x))
            return GoalPoseCmd(
                x_goal=float(robot.x),
                y_goal=float(robot.y),
                yaw_goal=float(alpha_human_now),
                state=self._state,
                yaw_mode=YawMode.IN_PLACE_YAW,
                is_glance=True,
                preferred_side=self._current_side,
                lead_time_s=float(tau_lead),
                corridor_width_m=float(corridor_width_m),
                alert_events=alerts,
                debug=debug,
            )

        # 5. Three-FOV candidate sampling & evaluation
        # Check if robot's current bearing to owner is near Hesai edge (> lidar_edge_warn_deg)
        bearing_owner_now_deg = abs(math.degrees(wrap_angle(math.atan2(owner.y - robot.y, owner.x - robot.x) - robot.yaw)))
        edge_warn_active = bearing_owner_now_deg > self.cfg.lidar_edge_warn_deg

        # If in COUPLED_FOLLOW and narrow relaxation enabled, check if front/side has candidates;
        # if none and narrow-relaxation enabled, drop into NARROW_SINGLE_FILE.
        cands = self._sample_and_evaluate_candidates(
            world=world,
            owner=owner,
            px_lead=px_lead,
            py_lead=py_lead,
            phi_lead=phi_lead,
            is_stationary=is_stationary,
            corr_x=corr_x,
            corr_y=corr_y,
            crowd_trajs=crowd_trajs,
            lmap=lmap,
            edge_warn_active=edge_warn_active,
            uq_out=uq_out,
            g_u=g_u,
            theta_des_breathing=theta_des_breathing,
        )

        if (
            not cands
            and self._state == FSMState.COUPLED_FOLLOW
            and self.cfg.use_narrow_relaxation_and_reentry
            and not is_stationary
            and corridor_width_m < self.cfg.narrow_exit_width_m + 0.45
        ):
            # Front/side blocked -> automatically relax to NARROW_SINGLE_FILE
            self._state = FSMState.NARROW_SINGLE_FILE
            self._narrow_exit_timer = 0.0
            self._reentry_stage = 0
            debug["reentry_stage"] = 0
            cands = self._sample_and_evaluate_candidates(
                world=world,
                owner=owner,
                px_lead=px_lead,
                py_lead=py_lead,
                phi_lead=phi_lead,
                is_stationary=is_stationary,
                corr_x=corr_x,
                corr_y=corr_y,
                crowd_trajs=crowd_trajs,
                lmap=lmap,
                edge_warn_active=edge_warn_active,
                uq_out=uq_out,
                g_u=g_u,
                theta_des_breathing=theta_des_breathing,
            )

        # Fallback if Stage 1 re-entry has no feasible candidates
        if not cands and self._reentry_stage == 1:
            self._reentry_stage = 2
            debug["reentry_stage"] = 2
            cands = self._sample_and_evaluate_candidates(
                world=world,
                owner=owner,
                px_lead=px_lead,
                py_lead=py_lead,
                phi_lead=phi_lead,
                is_stationary=is_stationary,
                corr_x=corr_x,
                corr_y=corr_y,
                crowd_trajs=crowd_trajs,
                lmap=lmap,
                edge_warn_active=edge_warn_active,
                uq_out=uq_out,
                g_u=g_u,
                theta_des_breathing=theta_des_breathing,
            )

        # Relaxed fallback if still empty (never blind reverse)
        if not cands:
            cands = self._sample_relaxed_fallback(
                world=world,
                owner=owner,
                px_lead=px_lead,
                py_lead=py_lead,
                phi_lead=phi_lead,
                is_stationary=is_stationary,
                lmap=lmap,
                uq_u=uq_out.u,
            )

        # ultimate / narrow-paused fallback: zero translation, in-place turn toward owner position
        # (unified across NARROW_SINGLE_FILE and COUPLED_FOLLOW to prevent 180-deg yaw flips from noisy phi_lead)
        if not cands:
            alpha_human_now = wrap_angle(math.atan2(owner.y - robot.y, owner.x - robot.x))
            return GoalPoseCmd(
                x_goal=float(robot.x),
                y_goal=float(robot.y),
                yaw_goal=float(alpha_human_now),
                state=self._state,
                yaw_mode=YawMode.IN_PLACE_YAW,
                is_glance=self._glance_active,
                preferred_side=self._current_side,
                lead_time_s=float(tau_lead),
                corridor_width_m=float(corridor_width_m),
                alert_events=alerts,
                debug=debug,
            )

        chosen = self._select_with_hysteresis(cands)
        self._prev_goal_xy = (chosen.x, chosen.y)
        self._prev_goal_yaw = chosen.yaw

        # Stationary close-range D455 lock-on: emit IN_PLACE_YAW toward owner (unless directly in front < 42 deg)
        dist_to_goal = math.hypot(chosen.x - robot.x, chosen.y - robot.y)
        dist_owner_rob = math.hypot(robot.x - owner.x, robot.y - owner.y)
        out_yaw_mode = chosen.yaw_mode
        out_yaw_goal = chosen.yaw
        if is_stationary and (
            (dist_to_goal <= 0.30 and theta_robot_now_deg >= 42.0)
            or (not world.owner_in_camera and dist_owner_rob <= 1.85 and theta_robot_now_deg >= 45.0)
        ):
            out_yaw_mode = YawMode.IN_PLACE_YAW
            out_yaw_goal = wrap_angle(math.atan2(owner.y - robot.y, owner.x - robot.x))

        # Update Side-Arc Re-entry stage progression
        self._advance_reentry_stage(robot, owner, chosen, dist_to_goal, theta_robot_now_deg)
        debug["reentry_stage"] = self._reentry_stage

        return GoalPoseCmd(
            x_goal=float(chosen.x),
            y_goal=float(chosen.y),
            yaw_goal=float(out_yaw_goal),
            state=self._state,
            yaw_mode=out_yaw_mode,
            is_glance=self._glance_active,
            preferred_side=self._current_side,
            lead_time_s=float(tau_lead),
            corridor_width_m=float(corridor_width_m),
            alert_events=alerts,
            debug=debug,
        )

    # ------------------------------------------------------------------
    # Prediction & Lead Time
    # ------------------------------------------------------------------

    def _compute_dt(self, t_now: float) -> float:
        if self._prev_t is None:
            dt = self.cfg.dt
        else:
            dt = max(1e-3, min(5.0, float(t_now - self._prev_t)))
        self._prev_t = float(t_now)
        return dt

    def _compute_lead_time(self, v_h: float) -> float:
        if v_h <= self.cfg.stationary_speed_mps:
            return 0.0
        raw = self.cfg.lead_tau_0_s * (v_h / max(1e-6, self.cfg.lead_v_nom_mps))
        return float(max(0.0, min(self.cfg.lead_tau_max_s, raw)))

    def _predict_owner_ctrv(
        self,
        owner: TrackedPerson,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Causal 3-hypothesis CTRV prediction over [0, cfg.pred_horizon_s]."""
        step_dt = 0.1
        n_steps = max(1, int(round(self.cfg.pred_horizon_s / step_dt)))
        taus = np.linspace(0.0, self.cfg.pred_horizon_s, n_steps + 1, dtype=np.float64)

        v = math.hypot(owner.vx, owner.vy)
        phi0 = float(owner.heading)
        w_max = self.cfg.pred_omega_max
        w0 = max(-w_max, min(w_max, float(owner.omega)))
        dw = self.cfg.pred_omega_delta
        omegas = np.clip(np.array([w0 - dw, w0, w0 + dw], dtype=np.float64), -w_max, w_max)

        sig2 = max(1e-6, self.cfg.pred_omega_sigma ** 2)
        weights = np.exp(-0.5 * ((omegas - w0) ** 2) / sig2)
        weights /= np.sum(weights)

        xs = np.empty((3, len(taus)), dtype=np.float64)
        ys = np.empty((3, len(taus)), dtype=np.float64)
        phis = np.empty((3, len(taus)), dtype=np.float64)

        for m in range(3):
            wm = float(omegas[m])
            if abs(wm) < 1e-4:
                xs[m] = owner.x + v * taus * math.cos(phi0)
                ys[m] = owner.y + v * taus * math.sin(phi0)
                phis[m] = phi0
            else:
                phi_t = phi0 + wm * taus
                xs[m] = owner.x + (v / wm) * (np.sin(phi_t) - math.sin(phi0))
                ys[m] = owner.y + (v / wm) * (-np.cos(phi_t) + math.cos(phi0))
                phis[m] = phi_t

        mean_x = weights @ xs
        mean_y = weights @ ys
        sin_phi = weights @ np.sin(phis)
        cos_phi = weights @ np.cos(phis)
        mean_phi = np.arctan2(sin_phi, cos_phi)
        return taus, mean_x, mean_y, mean_phi

    @staticmethod
    def _sample_pred_at_time(
        taus: np.ndarray,
        xs: np.ndarray,
        ys: np.ndarray,
        phis: np.ndarray,
        tau: float,
    ) -> Tuple[float, float, float]:
        if tau <= float(taus[0]):
            return float(xs[0]), float(ys[0]), wrap_angle(float(phis[0]))
        if tau >= float(taus[-1]):
            return float(xs[-1]), float(ys[-1]), wrap_angle(float(phis[-1]))
        idx = int(np.searchsorted(taus, tau, side="right")) - 1
        idx = max(0, min(len(taus) - 2, idx))
        t0, t1 = float(taus[idx]), float(taus[idx + 1])
        alpha = (tau - t0) / max(1e-9, t1 - t0)
        px = float((1.0 - alpha) * xs[idx] + alpha * xs[idx + 1])
        py = float((1.0 - alpha) * ys[idx] + alpha * ys[idx + 1])
        pphi = _blend_angles(float(phis[idx]), float(phis[idx + 1]), alpha)
        return px, py, pphi

    @staticmethod
    def _predict_crowd_cv(
        crowd: List[TrackedPerson],
        taus: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Constant-velocity trajectory prediction for crowd pedestrians.

        Returns `(cx, cy)` of shape `(N_crowd, T)` or `None` if crowd is empty.
        """
        if not crowd:
            return None
        x0 = np.array([p.x for p in crowd], dtype=np.float64)[:, None]
        y0 = np.array([p.y for p in crowd], dtype=np.float64)[:, None]
        vx = np.array([p.vx for p in crowd], dtype=np.float64)[:, None]
        vy = np.array([p.vy for p in crowd], dtype=np.float64)[:, None]
        t_row = taus[None, :]
        return x0 + vx * t_row, y0 + vy * t_row

    # ------------------------------------------------------------------
    # Derived Alerts & FSM
    # ------------------------------------------------------------------

    def _detect_crowd_crossing(
        self,
        crowd: List[TrackedPerson],
        crowd_trajs: Optional[Tuple[np.ndarray, np.ndarray]],
        owner: TrackedPerson,
        robot: RobotState,
        px_lead: float,
        py_lead: float,
    ) -> bool:
        if not crowd or crowd_trajs is None:
            return False
        cx_arr, cy_arr = crowd_trajs
        # Check current proximity to owner or predicted intrusion into robot-owner LOS
        for j in range(len(crowd)):
            if math.hypot(crowd[j].x - owner.x, crowd[j].y - owner.y) <= self.cfg.crowd_ambiguity_dist_m:
                return True
            d_los = _segment_to_polyline_min_dist(robot.x, robot.y, px_lead, py_lead, cx_arr[j], cy_arr[j])
            if d_los < 0.65:
                return True
        return False

    def _record_breadcrumb(self, x: float, y: float) -> None:
        if not self._breadcrumbs:
            self._breadcrumbs.append((float(x), float(y)))
            return
        lx, ly = self._breadcrumbs[-1]
        if math.hypot(x - lx, y - ly) >= 0.40:
            self._breadcrumbs.append((float(x), float(y)))
            if len(self._breadcrumbs) > 30:
                self._breadcrumbs.pop(0)

    def _update_tracked_fsm(
        self,
        dt: float,
        corridor_width_m: float,
        wl: float,
        wr: float,
        theta_robot_now_deg: float,
    ) -> None:
        if not self.cfg.use_narrow_relaxation_and_reentry:
            self._state = FSMState.COUPLED_FOLLOW
            self._narrow_exit_timer = 0.0
            self._reentry_stage = 0
            return

        if self._state in (FSMState.IN_PLACE_REACQUIRE, FSMState.CORNER_BREADCRUMB):
            if corridor_width_m < self.cfg.narrow_corridor_width_m:
                self._state = FSMState.NARROW_SINGLE_FILE
            else:
                self._state = FSMState.COUPLED_FOLLOW
            self._narrow_exit_timer = 0.0
            self._reentry_stage = 0
            return

        if self._state == FSMState.COUPLED_FOLLOW:
            if corridor_width_m < self.cfg.narrow_corridor_width_m:
                self._state = FSMState.NARROW_SINGLE_FILE
                self._narrow_exit_timer = 0.0
                self._reentry_stage = 0
        elif self._state == FSMState.NARROW_SINGLE_FILE:
            if corridor_width_m >= self.cfg.narrow_exit_width_m and (wl + wr) >= self.cfg.narrow_exit_width_m:
                self._narrow_exit_timer += dt
                if self._narrow_exit_timer >= self.cfg.narrow_exit_dwell_s:
                    self._state = FSMState.COUPLED_FOLLOW
                    self._narrow_exit_timer = 0.0
                    # Trigger two-stage Side-Arc Re-entry if currently behind human
                    if theta_robot_now_deg > 115.0:
                        self._reentry_stage = 1
                        self._reentry_side = 1 if wl >= wr else -1
                        self._current_side = self._reentry_side
                        self._side_dwell_elapsed = 0.0
                    else:
                        self._reentry_stage = 0
            else:
                self._narrow_exit_timer = 0.0

    def _advance_reentry_stage(
        self,
        robot: RobotState,
        owner: TrackedPerson,
        chosen: _EvaluatedCandidate,
        dist_to_goal: float,
        theta_robot_now_deg: float,
    ) -> None:
        if self._state != FSMState.COUPLED_FOLLOW or self._reentry_stage == 0:
            return
        if self._reentry_stage == 1:
            if (
                theta_robot_now_deg <= self.cfg.reentry_stage1_theta_deg + 8.0
                and dist_to_goal <= 0.60
            ) or theta_robot_now_deg <= self.cfg.reentry_stage1_theta_deg - 2.0:
                self._reentry_stage = 2
        elif self._reentry_stage == 2:
            cruise_max = (
                self.cfg.holonomic_cruise_theta_max_deg
                if self.cfg.holonomic_yaw
                else self.cfg.tangent_cruise_theta_max_deg
            )
            done_thresh = (
                self.cfg.breathing_theta_obs_deg + 5.0
                if (self.cfg.use_speed_breathing and not self.cfg.holonomic_yaw)
                else cruise_max + 4.0
            )
            if theta_robot_now_deg <= done_thresh:
                self._reentry_stage = 0

    def _update_active_glance(self, world: TrackedWorld, owner: TrackedPerson, dt: float) -> None:
        if self._glance_active:
            self._glance_elapsed += dt
            should_exit = (
                self._state != FSMState.COUPLED_FOLLOW
                or not self.cfg.enable_active_glance
                or not self.cfg.use_closed_form_yaw
                or world.owner_in_camera
                or self._glance_elapsed >= self.cfg.glance_duration_s
            )
            if should_exit:
                self._glance_active = False
                self._glance_elapsed = 0.0
                self._glance_reason = ""
                self._glance_cooldown_until = float(world.t) + self.cfg.glance_cooldown_s
            return

        if (
            self._state == FSMState.COUPLED_FOLLOW
            and self.cfg.enable_active_glance
            and self.cfg.use_closed_form_yaw
            and float(world.t) >= self._glance_cooldown_until - 1e-6
            and not world.owner_in_camera
        ):
            reason = ""
            if self.cfg.use_speed_breathing and not self.cfg.holonomic_yaw:
                if world.owner_in_lidar:
                    crowd_near = any(
                        math.hypot(c.x - owner.x, c.y - owner.y) <= self.cfg.crowd_ambiguity_dist_m
                        for c in world.crowd
                    )
                    if world.uwb_watchdog_alert:
                        reason = "uwb_watchdog"
                    elif crowd_near and world.uwb_residual_m > 0.45:
                        reason = "crowd_ambiguity"
            else:
                if world.time_since_visual_refresh >= self.cfg.visual_refresh_timeout_s:
                    reason = "visual_refresh_timeout"
                elif any(
                    math.hypot(c.x - owner.x, c.y - owner.y) <= self.cfg.crowd_ambiguity_dist_m
                    for c in world.crowd
                ):
                    reason = "crowd_ambiguity"
                elif world.uwb_watchdog_alert:
                    reason = "uwb_watchdog"

            if reason:
                self._glance_active = True
                self._glance_elapsed = 0.0
                self._glance_reason = reason

    # ------------------------------------------------------------------
    # Lost-Target Recovery (IN_PLACE_REACQUIRE / CORNER_BREADCRUMB)
    # ------------------------------------------------------------------

    def _plan_lost_recovery(
        self,
        world: TrackedWorld,
        dt: float,
        lmap: _LocalMapAdapter,
        alerts: List[AlertEvent],
        debug: Dict[str, Any],
    ) -> GoalPoseCmd:
        robot = world.robot
        self._glance_active = False
        self._glance_reason = ""
        self._reentry_stage = 0
        self._narrow_exit_timer = 0.0
        debug["reentry_stage"] = 0

        uwb_dist = world.uwb_coarse_range_m
        alerts.append(
            AlertEvent(
                code="TARGET_LOST",
                severity="alert",
                message="Owner outside visual/LiDAR tracking; executing safe recovery",
                t=world.t,
            )
        )

        # Transition logic between COUPLED/NARROW -> IN_PLACE_REACQUIRE -> CORNER_BREADCRUMB
        if self._state not in (FSMState.IN_PLACE_REACQUIRE, FSMState.CORNER_BREADCRUMB):
            if (
                self.cfg.use_breadcrumb_recovery
                and uwb_dist is not None
                and uwb_dist > self.cfg.reacquire_uwb_max_dist_m
                and (self._breadcrumbs or self._last_owner_pos is not None)
            ):
                self._state = FSMState.CORNER_BREADCRUMB
                self._breadcrumb_scan_elapsed = 0.0
                self._breadcrumb_arrived = False
            else:
                self._state = FSMState.IN_PLACE_REACQUIRE
                self._reacquire_elapsed = 0.0

        if self._state == FSMState.IN_PLACE_REACQUIRE:
            self._reacquire_elapsed += dt
            if (
                self.cfg.use_breadcrumb_recovery
                and (self._breadcrumbs or self._last_owner_pos is not None)
                and (
                    self._reacquire_elapsed >= self.cfg.reacquire_max_duration_s
                    or (uwb_dist is not None and uwb_dist > self.cfg.reacquire_uwb_max_dist_m)
                )
            ):
                self._state = FSMState.CORNER_BREADCRUMB
                self._breadcrumb_scan_elapsed = 0.0
                self._breadcrumb_arrived = False

        if self._state == FSMState.IN_PLACE_REACQUIRE:
            uwb_bear_reacq = world.uwb_coarse_bearing_rad if world.uwb_bearing_reliable else None
            yaw_goal = self._compute_uwb_scan_yaw(robot, uwb_bear_reacq, self._reacquire_elapsed)
            return GoalPoseCmd(
                x_goal=float(robot.x),
                y_goal=float(robot.y),
                yaw_goal=float(yaw_goal),
                state=FSMState.IN_PLACE_REACQUIRE,
                yaw_mode=YawMode.IN_PLACE_YAW,
                is_glance=False,
                preferred_side=self._current_side,
                lead_time_s=0.0,
                corridor_width_m=10.0,
                alert_events=alerts,
                debug=debug,
            )

        # FSMState.CORNER_BREADCRUMB
        # Prune any breadcrumbs up through the latest one already reached (< 0.55 m),
        # so an older unreached breadcrumb never pins us on a 0.20 m stub in front of a wall.
        if len(self._breadcrumbs) > 1:
            last_reached_idx = -1
            for idx in range(len(self._breadcrumbs) - 1):
                bx, by = self._breadcrumbs[idx]
                if math.hypot(bx - robot.x, by - robot.y) < 0.55:
                    last_reached_idx = idx
            if last_reached_idx >= 0:
                self._breadcrumbs = self._breadcrumbs[last_reached_idx + 1 :]

        target_bc: Optional[Tuple[float, float]] = None
        if self._breadcrumbs:
            # Pick farthest breadcrumb with LOS & clearance, skipping near stubs (< 0.40 m) when farther ones exist
            for idx in range(len(self._breadcrumbs) - 1, -1, -1):
                bx, by = self._breadcrumbs[idx]
                if math.hypot(bx - robot.x, by - robot.y) < 0.40 and idx < len(self._breadcrumbs) - 1:
                    continue
                if lmap.line_of_sight(robot.x, robot.y, bx, by, pad_m=0.05) and lmap.clearance(bx, by) >= 0.30:
                    target_bc = (bx, by)
                    break
            if target_bc is None:
                # No straight-line LOS (around wall/corner): hand next unreached breadcrumb >= 0.40 m to SCAN-Planner
                for bx, by in self._breadcrumbs:
                    if math.hypot(bx - robot.x, by - robot.y) >= 0.40:
                        target_bc = (bx, by)
                        break
                if target_bc is None:
                    target_bc = self._breadcrumbs[-1]
        elif self._last_owner_pos is not None:
            target_bc = self._last_owner_pos

        if target_bc is not None and not self._breadcrumb_arrived:
            dist_bc = math.hypot(target_bc[0] - robot.x, target_bc[1] - robot.y)
            last_bc = self._breadcrumbs[-1] if self._breadcrumbs else target_bc
            dist_last = math.hypot(last_bc[0] - robot.x, last_bc[1] - robot.y)
            if dist_last <= 0.55:
                self._breadcrumb_arrived = True
            else:
                ang_to_bc = wrap_angle(math.atan2(target_bc[1] - robot.y, target_bc[0] - robot.x))
                err_bc = abs(wrap_angle(ang_to_bc - robot.yaw))
                if err_bc > math.radians(self.cfg.move_blind_limit_deg):
                    # Turn forward toward breadcrumb first; zero blind reverse
                    return GoalPoseCmd(
                        x_goal=float(robot.x),
                        y_goal=float(robot.y),
                        yaw_goal=float(ang_to_bc),
                        state=FSMState.CORNER_BREADCRUMB,
                        yaw_mode=YawMode.IN_PLACE_YAW,
                        is_glance=False,
                        preferred_side=self._current_side,
                        lead_time_s=0.0,
                        corridor_width_m=10.0,
                        alert_events=alerts,
                        debug=debug,
                    )
                ymode = YawMode.HOLONOMIC if self.cfg.holonomic_yaw else YawMode.TANGENT
                return GoalPoseCmd(
                    x_goal=float(target_bc[0]),
                    y_goal=float(target_bc[1]),
                    yaw_goal=float(ang_to_bc),
                    state=FSMState.CORNER_BREADCRUMB,
                    yaw_mode=ymode,
                    is_glance=False,
                    preferred_side=self._current_side,
                    lead_time_s=0.0,
                    corridor_width_m=10.0,
                    alert_events=alerts,
                    debug=debug,
                )

        # Arrived at final breadcrumb (or no breadcrumb): UWB-guided in-place corner scan
        self._breadcrumb_scan_elapsed += dt
        if self._breadcrumb_scan_elapsed >= self.cfg.breadcrumb_scan_timeout_s:
            # Safe stop after scan timeout
            yaw_goal = robot.yaw
        else:
            uwb_bear_scan = world.uwb_coarse_bearing_rad if world.uwb_bearing_reliable else None
            yaw_goal = self._compute_uwb_scan_yaw(
                robot, uwb_bear_scan, self._breadcrumb_scan_elapsed
            )

        return GoalPoseCmd(
            x_goal=float(robot.x),
            y_goal=float(robot.y),
            yaw_goal=float(yaw_goal),
            state=FSMState.CORNER_BREADCRUMB,
            yaw_mode=YawMode.IN_PLACE_YAW,
            is_glance=False,
            preferred_side=self._current_side,
            lead_time_s=0.0,
            corridor_width_m=10.0,
            alert_events=alerts,
            debug=debug,
        )

    def _compute_uwb_scan_yaw(
        self,
        robot: RobotState,
        uwb_bearing: Optional[float],
        elapsed_s: float,
    ) -> float:
        if uwb_bearing is not None and math.isfinite(uwb_bearing):
            base_yaw = wrap_angle(robot.yaw + uwb_bearing)
            if elapsed_s > 0.6 and abs(uwb_bearing) < 0.35:
                sweep = 0.40 * math.sin(2.4 * (elapsed_s - 0.6))
                return wrap_angle(base_yaw + sweep)
            return base_yaw
        # Fallback: rotate toward last seen edge
        return wrap_angle(robot.yaw + self._last_seen_edge_sign * 0.85)

    # ------------------------------------------------------------------
    # Three-FOV Candidate Sampling, P1/P2 Hard Filters, P3 Soft Cost
    # ------------------------------------------------------------------

    def _build_angle_grid_deg(
        self,
        is_stationary: bool,
        breathing_active: bool = False,
        theta_des_breathing: Optional[float] = None,
    ) -> np.ndarray:
        step = max(2.0, float(self.cfg.candidate_theta_step_deg))
        if self._state == FSMState.NARROW_SINGLE_FILE:
            pos_angles = np.arange(130.0, 180.01, step, dtype=np.float64)
            if 180.0 not in pos_angles:
                pos_angles = np.append(pos_angles, 180.0)
        elif self._reentry_stage == 1:
            c_ang = self.cfg.reentry_stage1_theta_deg
            pos_angles = np.array([c_ang - 5.0, c_ang, c_ang + 5.0, c_ang + 10.0, c_ang + 15.0], dtype=np.float64)
            pos_angles = np.clip(pos_angles, 60.0, 175.0)
        else:
            min_ang = 50.0 if is_stationary else float(self.cfg.min_front_exclude_deg)
            base = np.arange(min_ang, 180.01, step, dtype=np.float64)
            extras = [
                self.cfg.tangent_cruise_theta_min_deg,
                0.5 * (self.cfg.tangent_cruise_theta_min_deg + self.cfg.tangent_cruise_theta_max_deg),
                self.cfg.tangent_cruise_theta_max_deg,
                self.cfg.stationary_theta_max_deg if is_stationary else self.cfg.holonomic_cruise_theta_max_deg,
                180.0,
            ]
            if breathing_active:
                extras.extend([55.0, 60.0, 65.0, 70.0, 75.0, 80.0, 85.0, 90.0, 95.0, 100.0, 102.0, 105.0])
                if theta_des_breathing is not None:
                    extras.append(float(theta_des_breathing))
            pos_angles = np.unique(np.round(np.concatenate([base, np.array(extras, dtype=np.float64)]), 3))
            pos_angles = pos_angles[pos_angles >= min_ang - 1e-6]

        if self._reentry_stage == 1:
            return pos_angles * float(self._reentry_side)

        # Both left (+) and right (-), avoiding duplicate 180
        angles = []
        for a in pos_angles:
            angles.append(float(a))
            if a < 179.9:
                angles.append(-float(a))
        return np.array(angles, dtype=np.float64)

    def _sample_and_evaluate_candidates(
        self,
        world: TrackedWorld,
        owner: TrackedPerson,
        px_lead: float,
        py_lead: float,
        phi_lead: float,
        is_stationary: bool,
        corr_x: np.ndarray,
        corr_y: np.ndarray,
        crowd_trajs: Optional[Tuple[np.ndarray, np.ndarray]],
        lmap: _LocalMapAdapter,
        edge_warn_active: bool,
        uq_out: Optional[UncertaintyOutput] = None,
        g_u: float = 1.0,
        theta_des_breathing: Optional[float] = None,
    ) -> List[_EvaluatedCandidate]:
        robot = world.robot
        if uq_out is None:
            uq_out = UncertaintyOutput()
        breathing_active = (
            self.cfg.use_speed_breathing
            and (not self.cfg.holonomic_yaw)
            and self._state == FSMState.COUPLED_FOLLOW
            and (not is_stationary)
            and self._reentry_stage != 1
        )
        if theta_des_breathing is None:
            theta_des_breathing = self.cfg.breathing_theta_obs_deg

        angles_deg = self._build_angle_grid_deg(
            is_stationary,
            breathing_active=breathing_active,
            theta_des_breathing=theta_des_breathing if breathing_active else None,
        )
        if self._reentry_stage == 1:
            r1 = self.cfg.reentry_stage1_radius_m
            radii = np.unique(np.array([max(1.2, r1 - 0.15), r1, min(2.1, r1 + 0.15)], dtype=np.float64))
        else:
            radii = np.array(self.cfg.candidate_radii_m, dtype=np.float64)

        # Meshgrid of (radii, angles)
        rr, tt_deg = np.meshgrid(radii, angles_deg, indexing="ij")
        r_flat = rr.ravel()
        theta_deg_flat = tt_deg.ravel()
        theta_rad_flat = np.radians(theta_deg_flat)
        world_ang = phi_lead + theta_rad_flat

        # Check robot start proximity to human corridor before P2 FOV filter
        dyn_clear = min(
            self.cfg.corridor_unc_max_m,
            self.cfg.human_corridor_clearance_m + (uq_out.r_unc_m if self.cfg.use_speed_breathing else 0.0),
        )
        d_robot_corridor = float(np.min(np.hypot(corr_x - robot.x, corr_y - robot.y)))
        corridor_req = min(dyn_clear, max(0.45, d_robot_corridor - 0.05))
        d_robot_crowd_future = float("inf")
        if crowd_trajs is not None and crowd_trajs[0].shape[1] > 0:
            k_cr = min(11, crowd_trajs[0].shape[1])  # 0.0..1.0 s
            d_robot_crowd_future = float(
                np.min(np.hypot(crowd_trajs[0][:, :k_cr] - robot.x, crowd_trajs[1][:, :k_cr] - robot.y))
            )
        close_escape_mode = (not is_stationary) and (not self.cfg.holonomic_yaw) and (d_robot_corridor < 0.95)

        cx_arr = px_lead + r_flat * np.cos(world_ang)
        cy_arr = py_lead + r_flat * np.sin(world_ang)
        is_glide = np.zeros(cx_arr.shape[0], dtype=bool)
        is_escape = np.zeros(cx_arr.shape[0], dtype=bool)

        if breathing_active:
            u_hx, u_hy = math.cos(phi_lead), math.sin(phi_lead)
            n_hx, n_hy = -u_hy, u_hx
            s_rob = (robot.x - owner.x) * u_hx + (robot.y - owner.y) * u_hy
            s_lead = (px_lead - owner.x) * u_hx + (py_lead - owner.y) * u_hy
            r_glide = self.cfg.desired_dist_m + self.cfg.breathing_dist_eta * uq_out.r_unc_m
            glide_cx, glide_cy, glide_r, glide_th_rad, glide_th_deg = [], [], [], [], []
            for side_s in (1.0, -1.0):
                for ds_step in (0.22, 0.38, 0.58):
                    s_target = min(s_rob + ds_step, s_lead)
                    gx = owner.x + s_target * u_hx + (side_s * r_glide) * n_hx
                    gy = owner.y + s_target * u_hy + (side_s * r_glide) * n_hy
                    dx_l = gx - px_lead
                    dy_l = gy - py_lead
                    r_eq = math.hypot(dx_l, dy_l)
                    th_rad_eq = wrap_angle(math.atan2(gy - owner.y, gx - owner.x) - phi_lead)
                    glide_cx.append(gx)
                    glide_cy.append(gy)
                    glide_r.append(r_eq)
                    glide_th_rad.append(th_rad_eq)
                    glide_th_deg.append(math.degrees(th_rad_eq))
            cx_arr = np.concatenate([cx_arr, np.array(glide_cx, dtype=np.float64)])
            cy_arr = np.concatenate([cy_arr, np.array(glide_cy, dtype=np.float64)])
            r_flat = np.concatenate([r_flat, np.array(glide_r, dtype=np.float64)])
            theta_rad_flat = np.concatenate([theta_rad_flat, np.array(glide_th_rad, dtype=np.float64)])
            theta_deg_flat = np.concatenate([theta_deg_flat, np.array(glide_th_deg, dtype=np.float64)])
            is_glide = np.concatenate([is_glide, np.ones(len(glide_cx), dtype=bool)])
            is_escape = np.concatenate([is_escape, np.zeros(len(glide_cx), dtype=bool)])

        if close_escape_mode:
            esc_cx, esc_cy, esc_r, esc_th_rad, esc_th_deg = [], [], [], [], []
            d_esc = 1.25
            for da_deg in (-25.0, 0.0, 25.0):
                esc_ang = robot.yaw + math.radians(da_deg)
                gx = robot.x + d_esc * math.cos(esc_ang)
                gy = robot.y + d_esc * math.sin(esc_ang)
                dx_l = gx - px_lead
                dy_l = gy - py_lead
                r_eq = math.hypot(dx_l, dy_l)
                th_rad_eq = wrap_angle(math.atan2(dy_l, dx_l) - phi_lead)
                esc_cx.append(gx)
                esc_cy.append(gy)
                esc_r.append(r_eq)
                esc_th_rad.append(th_rad_eq)
                esc_th_deg.append(math.degrees(th_rad_eq))
            cx_arr = np.concatenate([cx_arr, np.array(esc_cx, dtype=np.float64)])
            cy_arr = np.concatenate([cy_arr, np.array(esc_cy, dtype=np.float64)])
            r_flat = np.concatenate([r_flat, np.array(esc_r, dtype=np.float64)])
            theta_rad_flat = np.concatenate([theta_rad_flat, np.array(esc_th_rad, dtype=np.float64)])
            theta_deg_flat = np.concatenate([theta_deg_flat, np.array(esc_th_deg, dtype=np.float64)])
            is_glide = np.concatenate([is_glide, np.zeros(len(esc_cx), dtype=bool)])
            is_escape = np.concatenate([is_escape, np.ones(len(esc_cx), dtype=bool)])

        # P1 fast vectorized check: distance to current owner >= human_min_dist_m
        dist_owner_now = np.hypot(cx_arr - owner.x, cy_arr - owner.y)
        mask = dist_owner_now >= self.cfg.human_min_dist_m - 1e-6

        # Vectors robot -> candidate and candidate -> p_lead
        dx_rc = cx_arr - robot.x
        dy_rc = cy_arr - robot.y
        d_move = np.hypot(dx_rc, dy_rc)
        alpha_move = np.arctan2(dy_rc, dx_rc)
        alpha_human = np.arctan2(py_lead - cy_arr, px_lead - cx_arr)

        # P1 fast vectorized check: no blind rear movement from current robot.yaw
        blind_lim_rad = math.radians(self.cfg.move_blind_limit_deg)
        move_err_now = np.abs((alpha_move - robot.yaw + math.pi) % (2.0 * math.pi) - math.pi)
        mask &= (d_move <= 0.15) | (move_err_now <= blind_lim_rad)

        # Compute yaw_eval and yaw_mode per candidate according to mode & state
        safe_fov_rad = math.radians(self.cfg.lidar_safe_fov_half_deg)
        lidar_edge_rad = math.radians(self.cfg.lidar_fov_half_deg)

        if is_stationary:
            # Stationary owner: allow front-side [50, 85]; drive to c then IN_PLACE_YAW within 0.30 m
            if self.cfg.holonomic_yaw:
                beta_max = math.radians(self.cfg.glance_oblique_deg)
                base_dir = np.where(d_move > 0.15, alpha_move, phi_lead)
                diff = (alpha_human - base_dir + math.pi) % (2.0 * math.pi) - math.pi
                psi_eval = (base_dir + np.clip(diff, -beta_max, beta_max) + math.pi) % (2.0 * math.pi) - math.pi
                yaw_mode = YawMode.HOLONOMIC
                fov_lim = safe_fov_rad
            else:
                psi_eval = alpha_human
                yaw_mode = YawMode.TANGENT
                # Stationary owner: allow brief side-step to front-side [50, 85] before IN_PLACE_YAW
                transit_dir = np.where(d_move > 0.15, alpha_move, alpha_human)
                stat_fov_err = np.abs((alpha_human - transit_dir + math.pi) % (2.0 * math.pi) - math.pi)
                stat_lim = math.radians(105.0)
                mask &= (d_move <= 0.30) | (stat_fov_err <= stat_lim)
                fov_lim = stat_lim
        elif not self.cfg.holonomic_yaw or self._state == FSMState.NARROW_SINGLE_FILE:
            # Walking under Tangent Tracking (PRIMARY MODE) or Narrow Single-File (always align twin-cylinder!)
            w_move = np.clip(d_move / 3.0, 0.25, 0.55)
            sin_blend = (1.0 - w_move) * math.sin(phi_lead) + w_move * np.sin(alpha_move)
            cos_blend = (1.0 - w_move) * math.cos(phi_lead) + w_move * np.cos(alpha_move)
            psi_eval = np.arctan2(sin_blend, cos_blend)
            if np.any(is_escape):
                psi_eval = np.where(is_escape, alpha_move, psi_eval)
            yaw_mode = YawMode.TANGENT
            fov_lim = safe_fov_rad
        else:
            # Walking under holonomic_yaw == True
            base_dir = np.where(d_move > 0.15, alpha_move, phi_lead)
            if self.cfg.use_closed_form_yaw:
                beta_deg = self.cfg.glance_oblique_deg if self._glance_active else self.cfg.comfort_oblique_deg
                beta_max = math.radians(beta_deg)
                diff = (alpha_human - base_dir + math.pi) % (2.0 * math.pi) - math.pi
                psi_eval = (base_dir + np.clip(diff, -beta_max, beta_max) + math.pi) % (2.0 * math.pi) - math.pi
            else:
                psi_eval = base_dir
            yaw_mode = YawMode.HOLONOMIC
            fov_lim = safe_fov_rad

        # Hesai snout-aware bearing (lidar_pos_body[0] = +0.283 m forward along psi_eval)
        lx_arr = cx_arr + self.cfg.lidar_pos_body[0] * np.cos(psi_eval)
        ly_arr = cy_arr + self.cfg.lidar_pos_body[0] * np.sin(psi_eval)
        alpha_human_lidar = np.arctan2(py_lead - ly_arr, px_lead - lx_arr)
        robot_fov_err_lidar = np.abs((alpha_human_lidar - psi_eval + math.pi) % (2.0 * math.pi) - math.pi)

        # P1 check: move direction vs target yaw within blind limit
        move_err_goal = np.abs((alpha_move - psi_eval + math.pi) % (2.0 * math.pi) - math.pi)
        if not (is_stationary and not self.cfg.holonomic_yaw):
            mask &= (d_move <= 0.15) | (move_err_goal <= blind_lim_rad)

        # P2 FOV check (human stays inside Hesai safe FOV)
        if not (is_stationary and not self.cfg.holonomic_yaw):
            robot_fov_err = np.abs((alpha_human - psi_eval + math.pi) % (2.0 * math.pi) - math.pi)
            pre_fov_mask = (mask & (~is_glide)) if breathing_active else mask.copy()
            if breathing_active:
                base_non_glide = pre_fov_mask
                if uq_out.u >= 0.98:
                    reobs_lim = math.radians(
                        min(self.cfg.lidar_fov_half_deg - 3.0, self.cfg.lidar_safe_fov_half_deg + 4.0)
                    )
                    fov_mask = base_non_glide & (robot_fov_err_lidar <= reobs_lim)
                    if np.any(fov_mask):
                        mask = fov_mask
                    else:
                        glide_mask = mask & is_glide
                        mask = glide_mask if np.any(glide_mask) else base_non_glide
                else:
                    mask = base_non_glide
            else:
                mask &= robot_fov_err <= fov_lim

            if close_escape_mode:
                end_d_sq_all = np.min(
                    (corr_x[None, :] - cx_arr[:, None]) ** 2 + (corr_y[None, :] - cy_arr[:, None]) ** 2,
                    axis=1,
                )
                esc_thresh_sq = max(dyn_clear, d_robot_corridor + 0.12) ** 2
                non_freeze_all = (d_move <= 0.15) | (
                    move_err_now <= self.cfg.heading_error_threshold_rad - 0.06
                )
                if not np.any(mask & non_freeze_all & (end_d_sq_all >= esc_thresh_sq)):
                    mask = pre_fov_mask
        else:
            # For stationary front-side approach, robot leans up to glance_oblique_deg toward owner
            beta_stat = math.radians(self.cfg.glance_oblique_deg)
            base_dir_s = np.where(d_move > 0.15, alpha_move, alpha_human)
            diff_s = (alpha_human - base_dir_s + math.pi) % (2.0 * math.pi) - math.pi
            psi_lean = base_dir_s + np.clip(diff_s, -beta_stat, beta_stat)
            robot_fov_err = np.abs((alpha_human - psi_lean + math.pi) % (2.0 * math.pi) - math.pi)

        surviving_idx = np.nonzero(mask)[0]
        if len(surviving_idx) == 0:
            return []

        # Vectorized P1: Segment p_r -> c clears human's 0.8 s future corridor
        s_cx = cx_arr[surviving_idx]
        s_cy = cy_arr[surviving_idx]
        seg_dx = s_cx[:, None] - robot.x
        seg_dy = s_cy[:, None] - robot.y
        seg_len_sq = seg_dx * seg_dx + seg_dy * seg_dy
        corr_px = corr_x[None, :] - robot.x
        corr_py = corr_y[None, :] - robot.y
        t_corr = np.where(
            seg_len_sq >= 1e-10,
            np.clip((corr_px * seg_dx + corr_py * seg_dy) / np.maximum(1e-10, seg_len_sq), 0.0, 1.0),
            0.0,
        )
        proj_cx = robot.x + t_corr * seg_dx
        proj_cy = robot.y + t_corr * seg_dy
        seg_corr_d_sq = np.min((corr_x[None, :] - proj_cx) ** 2 + (corr_y[None, :] - proj_cy) ** 2, axis=1)
        corr_ok = seg_corr_d_sq >= corridor_req * corridor_req
        if d_robot_corridor < dyn_clear:
            end_corr_d_sq = np.min((corr_x[None, :] - s_cx[:, None]) ** 2 + (corr_y[None, :] - s_cy[:, None]) ** 2, axis=1)
            corr_ok |= end_corr_d_sq >= dyn_clear * dyn_clear
        surviving_idx = surviving_idx[corr_ok]
        if len(surviving_idx) == 0:
            return []

        # P1 close-range non-freezing escape priority (prevents freeze-in-front during sudden U-turn)
        if close_escape_mode and len(surviving_idx) > 0:
            non_freeze_s = (d_move[surviving_idx] <= 0.15) | (
                move_err_now[surviving_idx] <= self.cfg.heading_error_threshold_rad - 0.06
            )
            end_d_sq_s = np.min(
                (corr_x[None, :] - cx_arr[surviving_idx, None]) ** 2
                + (corr_y[None, :] - cy_arr[surviving_idx, None]) ** 2,
                axis=1,
            )
            esc_s = non_freeze_s & (end_d_sq_s >= max(dyn_clear, d_robot_corridor + 0.15) ** 2)
            if np.any(esc_s):
                surviving_idx = surviving_idx[esc_s]
            elif np.any(non_freeze_s):
                surviving_idx = surviving_idx[non_freeze_s]

        # P1: Vectorized space-time crowd separation over tau = 0.1..1.4 s (skipping tau=0)
        st_crowd_min_d: Optional[np.ndarray] = None
        if crowd_trajs is not None and len(surviving_idx) > 0 and crowd_trajs[0].shape[1] > 1:
            k_end = min(15, crowd_trajs[0].shape[1])
            t_st = np.arange(1, k_end, dtype=np.float64) * 0.1
            c_xs_st = crowd_trajs[0][:, 1:k_end]
            c_ys_st = crowd_trajs[1][:, 1:k_end]
            scx_c = cx_arr[surviving_idx]
            scy_c = cy_arr[surviving_idx]
            d_move_c = np.maximum(1e-6, d_move[surviving_idx])
            dx_c = scx_c - robot.x
            dy_c = scy_c - robot.y

            frac_fast = np.minimum(1.0, (0.85 * t_st[None, :]) / d_move_c[:, None])
            rx_fast = robot.x + frac_fast * dx_c[:, None]
            ry_fast = robot.y + frac_fast * dy_c[:, None]
            d2_fast = (c_xs_st[None, :, :] - rx_fast[:, None, :]) ** 2 + (
                c_ys_st[None, :, :] - ry_fast[:, None, :]
            ) ** 2

            frac_slow = np.minimum(1.0, (0.45 * t_st[None, :]) / d_move_c[:, None])
            rx_slow = robot.x + frac_slow * dx_c[:, None]
            ry_slow = robot.y + frac_slow * dy_c[:, None]
            d2_slow = (c_xs_st[None, :, :] - rx_slow[:, None, :]) ** 2 + (
                c_ys_st[None, :, :] - ry_slow[:, None, :]
            ) ** 2

            min_st_d = np.sqrt(np.min(np.minimum(d2_fast, d2_slow), axis=(1, 2)))
            if np.any(min_st_d >= 0.78):
                keep_st = min_st_d >= 0.78
            elif np.any(min_st_d >= 0.62):
                keep_st = min_st_d >= 0.62
            elif np.any(min_st_d >= 0.52):
                keep_st = min_st_d >= 0.52
            else:
                keep_st = min_st_d >= float(np.max(min_st_d)) - 0.08
            surviving_idx = surviving_idx[keep_st]
            st_crowd_min_d = min_st_d[keep_st]

        # Vectorized P3 J_crowd over all surviving candidates
        j_crowd_arr: Optional[np.ndarray] = None
        if crowd_trajs is not None:
            c_xs, c_ys = crowd_trajs
            scx = cx_arr[surviving_idx]
            scy = cy_arr[surviving_idx]
            diff_x = c_xs[None, :, :] - scx[:, None, None]
            diff_y = c_ys[None, :, :] - scy[:, None, None]
            d_cj = np.sqrt(np.min(diff_x * diff_x + diff_y * diff_y, axis=2))

            ldx = px_lead - scx
            ldy = py_lead - scy
            llen_sq = ldx * ldx + ldy * ldy
            t_los = np.where(
                llen_sq[:, None, None] >= 1e-10,
                np.clip(
                    (diff_x * ldx[:, None, None] + diff_y * ldy[:, None, None])
                    / np.maximum(1e-10, llen_sq[:, None, None]),
                    0.0,
                    1.0,
                ),
                0.0,
            )
            rx = scx[:, None, None] + t_los * ldx[:, None, None]
            ry = scy[:, None, None] + t_los * ldy[:, None, None]
            d_los = np.sqrt(np.min((c_xs[None, :, :] - rx) ** 2 + (c_ys[None, :, :] - ry) ** 2, axis=2))
            prox_pen = np.where(d_cj < 1.20, ((1.20 - d_cj) / 0.50) ** 2, 0.0)
            los_pen = np.where(d_los < 0.65, 1.5 * ((0.65 - d_los) / 0.65) ** 2, 0.0)
            st_pen = (
                np.where(st_crowd_min_d < 1.05, 4.0 * ((1.05 - st_crowd_min_d) / 0.40) ** 2, 0.0)
                if st_crowd_min_d is not None
                else 0.0
            )
            j_crowd_arr = np.sum(prox_pen + los_pen, axis=1) + st_pen

        # Target human FOV range for P3
        theta_min, theta_max = self._get_target_theta_bounds(is_stationary)
        theta_mid = 0.5 * (theta_min + theta_max)
        theta_half = max(5.0, 0.5 * (theta_max - theta_min))
        if self._reentry_stage == 1:
            target_dist = self.cfg.reentry_stage1_radius_m
        elif breathing_active:
            target_dist = self.cfg.desired_dist_m + self.cfg.breathing_dist_eta * uq_out.r_unc_m
        else:
            target_dist = self.cfg.desired_dist_m
        if breathing_active:
            w_rf_eff = self.cfg.w_robot_fov * g_u
        else:
            w_rf_eff = self.cfg.w_robot_fov * (1.6 if edge_warn_active else 1.0)
        target_side = self._reentry_side if self._reentry_stage == 1 else self._current_side
        freeze_lim = self.cfg.heading_error_threshold_rad - 0.08
        w_freeze = (
            (25.0 if d_robot_corridor < 1.10 else (8.0 if d_robot_crowd_future < 0.90 else 0.0))
            if (not is_stationary and not self.cfg.holonomic_yaw)
            else 0.0
        )

        evaluated: List[_EvaluatedCandidate] = []
        for s_pos, idx in enumerate(surviving_idx):
            cx = float(cx_arr[idx])
            cy = float(cy_arr[idx])
            psi = float(psi_eval[idx])

            # P1: Static clearance & twin-cylinder collision
            if lmap.clearance(cx, cy) < self.cfg.obstacle_clearance_m:
                continue
            if lmap.twin_cylinder_collision(cx, cy, psi, self.cfg.twin_cyl_radius, self.cfg.twin_cyl_offset):
                continue

            # P2: Static LOS to predicted lead human position
            if not lmap.line_of_sight(cx, cy, px_lead, py_lead, pad_m=0.05):
                continue

            # --- P3 Soft UX Cost ---
            theta_deg = float(theta_deg_flat[idx])
            abs_theta = abs(theta_deg)
            cand_side = 1 if theta_deg >= 0.0 else -1

            # 1) J_human_fov
            if breathing_active:
                j_hfov = ((abs_theta - theta_des_breathing) / 11.0) ** 2
                if abs_theta < 165.0 and cand_side != target_side:
                    j_hfov += 0.45
            else:
                if theta_min <= abs_theta <= theta_max:
                    j_hfov = 0.12 * ((abs_theta - theta_mid) / theta_half) ** 2
                else:
                    dist_out = (theta_min - abs_theta) if abs_theta < theta_min else (abs_theta - theta_max)
                    scale_out = 12.0 if is_stationary else 14.0
                    j_hfov = 0.12 + (dist_out / scale_out) ** 2
                if self._state != FSMState.NARROW_SINGLE_FILE and abs_theta < 165.0 and cand_side != target_side:
                    j_hfov += 0.45

            # 2) J_robot_fov (flat-bottom deadzone inside Hesai safe core; sharp barrier near outer edge)
            err_deg = math.degrees(float(robot_fov_err_lidar[idx] if breathing_active else robot_fov_err[idx]))
            warn_deg = max(1.0, self.cfg.lidar_edge_warn_deg)
            if err_deg <= warn_deg:
                j_rfov = 0.08 * (err_deg / warn_deg) ** 2
                if err_deg <= self.cfg.cam_rgb_safe_hfov_half_deg:
                    j_rfov -= 0.04
            else:
                edge_span = max(1.0, self.cfg.lidar_safe_fov_half_deg - warn_deg)
                j_rfov = 0.08 + 1.8 * ((err_deg - warn_deg) / edge_span) ** 2

            # 3) J_dist
            r_val = float(r_flat[idx])
            j_dist = ((r_val - target_dist) / 0.45) ** 2

            # 4) J_crowd (proximity + occlusion-cone penalty along c <-> p_lead)
            j_crowd = float(j_crowd_arr[s_pos]) if j_crowd_arr is not None else 0.0

            # 5) J_travel
            j_travel = float(d_move[idx]) / 1.5

            # 6) J_cont
            j_cont = 0.0
            if self._prev_goal_xy is not None:
                j_cont = math.hypot(cx - self._prev_goal_xy[0], cy - self._prev_goal_xy[1]) / 1.0

            # 7) Optional J_wayfinding
            j_way = 0.0
            if self.cfg.w_wayfinding > 0.0 and self.cfg.wayfinding_dir_rad is not None:
                ang_from_h = math.atan2(cy - py_lead, cx - px_lead)
                j_way = 0.5 * (1.0 - math.cos(ang_from_h - self.cfg.wayfinding_dir_rad))

            # 8) SCAN-Planner tangent freeze-avoidance cost
            j_freeze = 0.0
            if w_freeze > 0.0 and float(d_move[idx]) > 0.20:
                m_err = float(move_err_now[idx])
                if m_err > freeze_lim:
                    j_freeze = ((m_err - freeze_lim) / 0.35) ** 2

            total_cost = (
                self.cfg.w_human_fov * j_hfov
                + w_rf_eff * j_rfov
                + self.cfg.w_dist * j_dist
                + self.cfg.w_crowd * j_crowd
                + self.cfg.w_travel * j_travel
                + self.cfg.w_cont * j_cont
                + self.cfg.w_wayfinding * j_way
                + w_freeze * j_freeze
            )

            evaluated.append(
                _EvaluatedCandidate(
                    x=cx,
                    y=cy,
                    yaw=psi,
                    yaw_mode=yaw_mode,
                    r=r_val,
                    theta_rad=float(theta_rad_flat[idx]),
                    theta_deg=theta_deg,
                    side=cand_side,
                    cost=float(total_cost),
                    human_fov_err_deg=abs_theta,
                )
            )

        return evaluated

    def _sample_relaxed_fallback(
        self,
        world: TrackedWorld,
        owner: TrackedPerson,
        px_lead: float,
        py_lead: float,
        phi_lead: float,
        is_stationary: bool,
        lmap: _LocalMapAdapter,
        uq_u: float = 1.0,
    ) -> List[_EvaluatedCandidate]:
        """Safety-first fallback when all nominal candidates fail (still forbids blind reverse)."""
        robot = world.robot
        breathing_active = (
            self.cfg.use_speed_breathing
            and (not self.cfg.holonomic_yaw)
            and self._state == FSMState.COUPLED_FOLLOW
            and (not is_stationary)
            and self._reentry_stage != 1
        )
        if self._state == FSMState.NARROW_SINGLE_FILE:
            angles = np.array([180.0, 155.0, -155.0, 135.0, -135.0], dtype=np.float64)
        else:
            angles = np.array([180.0, 150.0, -150.0, 120.0, -120.0, 95.0, -95.0, 70.0, -70.0], dtype=np.float64)
        radii = np.array([1.20, 1.50, 1.80], dtype=np.float64)
        blind_lim = math.radians(self.cfg.move_blind_limit_deg)
        lidar_edge_lim = math.radians(self.cfg.lidar_fov_half_deg)
        out: List[_EvaluatedCandidate] = []
        out_nolim: List[_EvaluatedCandidate] = []
        enforce_lidar = not (breathing_active and uq_u < 0.98)

        for r in radii:
            for th_deg in angles:
                th_rad = math.radians(float(th_deg))
                w_ang = phi_lead + th_rad
                cx = px_lead + float(r) * math.cos(w_ang)
                cy = py_lead + float(r) * math.sin(w_ang)
                dist_own = math.hypot(cx - owner.x, cy - owner.y)
                if dist_own < 0.70:
                    continue
                d_move = math.hypot(cx - robot.x, cy - robot.y)
                a_move = math.atan2(cy - robot.y, cx - robot.x)
                if d_move > 0.15 and abs(wrap_angle(a_move - robot.yaw)) > blind_lim:
                    continue
                a_hum = math.atan2(py_lead - cy, px_lead - cx)
                psi = a_hum if (self.cfg.holonomic_yaw or is_stationary) else _blend_angles(phi_lead, a_move, 0.5)
                passes_lidar = (not enforce_lidar) or (abs(wrap_angle(a_hum - psi)) <= lidar_edge_lim)
                passes_nolim = (
                    breathing_active
                    and uq_u >= 0.98
                    and abs(float(th_deg)) >= 65.0
                    and dist_own >= self.cfg.human_min_dist_m
                )
                if not passes_lidar and not passes_nolim:
                    continue
                if lmap.clearance(cx, cy) < 0.30:
                    continue
                if lmap.twin_cylinder_collision(cx, cy, psi, self.cfg.twin_cyl_radius, self.cfg.twin_cyl_offset):
                    continue
                if not lmap.line_of_sight(cx, cy, px_lead, py_lead, pad_m=0.05):
                    continue
                ymode = YawMode.HOLONOMIC if (self.cfg.holonomic_yaw and not is_stationary) else YawMode.TANGENT
                cost = d_move + 0.5 * abs(float(r) - self.cfg.desired_dist_m)
                cand = _EvaluatedCandidate(
                    x=cx,
                    y=cy,
                    yaw=psi,
                    yaw_mode=ymode,
                    r=float(r),
                    theta_rad=th_rad,
                    theta_deg=float(th_deg),
                    side=1 if th_deg >= 0.0 else -1,
                    cost=cost,
                    human_fov_err_deg=abs(float(th_deg)),
                )
                if passes_lidar:
                    out.append(cand)
                elif passes_nolim:
                    out_nolim.append(cand)
        return out if out else out_nolim

    def _get_target_theta_bounds(self, is_stationary: bool) -> Tuple[float, float]:
        if self._state == FSMState.NARROW_SINGLE_FILE:
            return (140.0, 180.0)
        if self._reentry_stage == 1:
            t1 = self.cfg.reentry_stage1_theta_deg
            return (t1 - 5.0, t1 + 5.0)
        if is_stationary:
            return (50.0, self.cfg.stationary_theta_max_deg)
        if not self.cfg.holonomic_yaw:
            return (self.cfg.tangent_cruise_theta_min_deg, self.cfg.tangent_cruise_theta_max_deg)
        return (self.cfg.holonomic_cruise_theta_min_deg, self.cfg.holonomic_cruise_theta_max_deg)

    def _select_with_hysteresis(self, cands: List[_EvaluatedCandidate]) -> _EvaluatedCandidate:
        best = min(cands, key=lambda c: c.cost)

        # Side-switch anti-jitter in COUPLED_FOLLOW (outside rear single-file)
        if (
            self._state == FSMState.COUPLED_FOLLOW
            and self._reentry_stage == 0
            and abs(best.theta_deg) < 165.0
            and best.side != self._current_side
        ):
            same_side = [c for c in cands if c.side == self._current_side or abs(c.theta_deg) >= 165.0]
            if not same_side:
                # Current side has no feasible candidate -> switch immediately
                self._current_side = best.side
                self._side_dwell_elapsed = 0.0
                self._pending_side = None
                self._pending_side_count = 0
            else:
                best_same = min(same_side, key=lambda c: c.cost)
                advantage = best_same.cost - best.cost
                if (
                    self._side_dwell_elapsed >= self.cfg.side_dwell_s
                    and advantage >= self.cfg.hysteresis_side_delta
                ):
                    if self._pending_side == best.side:
                        self._pending_side_count += 1
                    else:
                        self._pending_side = best.side
                        self._pending_side_count = 1
                    if self._pending_side_count >= self.cfg.side_switch_confirm_frames:
                        self._current_side = best.side
                        self._side_dwell_elapsed = 0.0
                        self._pending_side = None
                        self._pending_side_count = 0
                    else:
                        best = best_same
                else:
                    self._pending_side = None
                    self._pending_side_count = 0
                    best = best_same
        elif best.side == self._current_side:
            self._pending_side = None
            self._pending_side_count = 0

        # Goal hysteresis against jitter relative to previous goal
        if self._prev_goal_xy is not None:
            px, py = self._prev_goal_xy
            near_prev = [
                c for c in cands
                if (c.side == self._current_side or self._state == FSMState.NARROW_SINGLE_FILE or abs(c.theta_deg) >= 165.0)
                and math.hypot(c.x - px, c.y - py) <= 0.35
            ]
            if near_prev:
                keep_cand = min(near_prev, key=lambda c: c.cost)
                if keep_cand.cost <= best.cost + self.cfg.hysteresis_keep_delta:
                    return keep_cand

        return best
