"""Unit tests for `mv_follow.planner.MutualVisibilityPlanner`."""

from __future__ import annotations

import math
import pathlib
import sys
import time
import unittest
from typing import List, Tuple

import numpy as np

FOLLOW_ANT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(FOLLOW_ANT_ROOT) not in sys.path:
    sys.path.insert(0, str(FOLLOW_ANT_ROOT))

from mv_follow.planner import MutualVisibilityPlanner
from mv_follow.types import (
    FSMState,
    MVConfig,
    RobotState,
    TrackedPerson,
    TrackedWorld,
    YawMode,
    wrap_angle,
)


class MockObstacleGrid:
    """Duck-typed ObstacleGrid for planner unit tests (open space, walls, pillars, narrow corridors)."""

    def __init__(
        self,
        rects: List[Tuple[float, float, float, float]] | None = None,
        circles: List[Tuple[float, float, float]] | None = None,
        wl: float = 4.0,
        wr: float = 4.0,
        min_ahead_w: float | None = None,
    ) -> None:
        # rects: list of (cx, cy, hx, hy)
        self.rects = rects or []
        # circles: list of (cx, cy, radius)
        self.circles = circles or []
        self.wl = wl
        self.wr = wr
        self.min_ahead_w = min_ahead_w if min_ahead_w is not None else (wl + wr)

    def clearance(self, x: float, y: float) -> float:
        best = 10.0
        for cx, cy, hx, hy in self.rects:
            dx = max(0.0, abs(x - cx) - hx)
            dy = max(0.0, abs(y - cy) - hy)
            if dx == 0.0 and dy == 0.0:
                d = -min(hx - abs(x - cx), hy - abs(y - cy))
            else:
                d = math.hypot(dx, dy)
            if d < best:
                best = d
        for cx, cy, r in self.circles:
            d = math.hypot(x - cx, y - cy) - r
            if d < best:
                best = d
        return best

    def is_occupied(self, x: float, y: float) -> bool:
        return self.clearance(x, y) <= 0.0

    def line_of_sight(self, x0: float, y0: float, x1: float, y1: float, pad_m: float = 0.05) -> bool:
        dist = math.hypot(x1 - x0, y1 - y0)
        steps = max(2, int(math.ceil(dist / 0.08)))
        for i in range(1, steps):
            t = i / steps
            px = x0 + t * (x1 - x0)
            py = y0 + t * (y1 - y0)
            if self.clearance(px, py) < pad_m:
                return False
        return True

    def twin_cylinder_collision(
        self,
        x: float,
        y: float,
        yaw: float,
        radius: float = 0.25,
        offset: float = 0.18,
    ) -> bool:
        c, s = math.cos(yaw), math.sin(yaw)
        for sign in (-1.0, 1.0):
            cx = x + sign * offset * c
            cy = y + sign * offset * s
            if self.clearance(cx, cy) < radius:
                return True
        return False

    def corridor_widths(self, x: float, y: float, heading: float) -> Tuple[float, float]:
        return (self.wl, self.wr)

    def min_corridor_width_ahead(self, x: float, y: float, heading: float) -> float:
        return float(self.min_ahead_w)


def _make_owner(
    x: float = 0.0,
    y: float = 0.0,
    vx: float = 1.0,
    vy: float = 0.0,
    heading: float = 0.0,
    omega: float = 0.0,
    in_lidar: bool = True,
    in_camera: bool = False,
) -> TrackedPerson:
    return TrackedPerson(
        track_id=1,
        x=x,
        y=y,
        vx=vx,
        vy=vy,
        heading=heading,
        omega=omega,
        in_lidar=in_lidar,
        in_camera=in_camera,
        age_since_seen=0.0,
        uwb_score=0.2,
        visual_conf=0.9 if in_camera else 0.5,
    )


def _make_world(
    t: float = 0.0,
    robot: RobotState | None = None,
    owner: TrackedPerson | None = None,
    owner_locked: bool = True,
    owner_in_lidar: bool = True,
    owner_in_camera: bool = False,
    time_since_owner_seen: float = 0.0,
    time_since_visual_refresh: float = 0.5,
    uwb_residual_m: float = 0.2,
    uwb_watchdog_alert: bool = False,
    uwb_coarse_bearing_rad: float | None = None,
    uwb_coarse_range_m: float | None = 1.5,
    crowd: List[TrackedPerson] | None = None,
    local_map: MockObstacleGrid | None = None,
    last_seen_owner_pos: Tuple[float, float] | None = None,
    last_seen_edge_sign: float = 1.0,
    uwb_tether_excess_m: float = 0.0,
    uwb_prev_tether_excess_m: float = 0.0,
    reobs_innovation_m: float | None = None,
    reobs_prev_blind_s: float = 0.0,
) -> TrackedWorld:
    if robot is None:
        robot = RobotState(x=-0.35, y=1.45, yaw=0.0, vx=1.0, vy=0.0)
    if owner is None and owner_locked:
        owner = _make_owner(in_lidar=owner_in_lidar, in_camera=owner_in_camera)
    return TrackedWorld(
        t=t,
        robot=robot,
        owner=owner,
        owner_locked=owner_locked,
        owner_in_lidar=owner_in_lidar,
        owner_in_camera=owner_in_camera,
        time_since_owner_seen=time_since_owner_seen,
        time_since_visual_refresh=time_since_visual_refresh,
        uwb_residual_m=uwb_residual_m,
        uwb_watchdog_alert=uwb_watchdog_alert,
        uwb_coarse_bearing_rad=uwb_coarse_bearing_rad,
        uwb_coarse_range_m=uwb_coarse_range_m,
        crowd=crowd or [],
        local_map=local_map or MockObstacleGrid(),
        last_seen_owner_pos=last_seen_owner_pos,
        last_seen_edge_sign=last_seen_edge_sign,
        uwb_tether_excess_m=uwb_tether_excess_m,
        uwb_prev_tether_excess_m=uwb_prev_tether_excess_m,
        reobs_innovation_m=reobs_innovation_m,
        reobs_prev_blind_s=reobs_prev_blind_s,
    )


class TestMutualVisibilityPlanner(unittest.TestCase):
    def test_ctrv_prediction_and_speed_adaptive_lead(self) -> None:
        cfg = MVConfig(holonomic_yaw=False)
        planner = MutualVisibilityPlanner(cfg)

        # Walking at v = 1.0 m/s -> tau_lead = lead_tau_0_s * (1.0 / 1.0)
        owner_walk = _make_owner(x=0.0, y=0.0, vx=1.0, vy=0.0, heading=0.0, omega=0.0)
        cmd_walk = planner.plan(_make_world(t=0.0, owner=owner_walk))
        self.assertAlmostEqual(cmd_walk.lead_time_s, cfg.lead_tau_0_s, places=4)
        self.assertIn("pred_owner_traj", cmd_walk.debug)
        self.assertIn("pred_lead_pos", cmd_walk.debug)
        traj = cmd_walk.debug["pred_owner_traj"]
        self.assertGreaterEqual(len(traj), 10)
        # 3-hypothesis CTRV mean x is slightly < v*T because turning branches curve laterally
        self.assertGreater(traj[-1][0], cfg.pred_horizon_s * 0.90)
        self.assertLessEqual(traj[-1][0], cfg.pred_horizon_s * 1.0 + 1e-6)
        self.assertAlmostEqual(traj[-1][1], 0.0, places=5)
        self.assertAlmostEqual(cmd_walk.debug["pred_lead_pos"][0], cfg.lead_tau_0_s * 0.96, delta=0.08)

        # Fast walk clipped at lead_tau_max_s (1.15 s)
        owner_fast = _make_owner(x=0.0, y=0.0, vx=2.0, vy=0.0, heading=0.0, omega=0.0)
        cmd_fast = planner.plan(_make_world(t=0.1, owner=owner_fast))
        self.assertAlmostEqual(cmd_fast.lead_time_s, cfg.lead_tau_max_s, places=4)

        # Turning CTRV -> curved trajectory along +y for positive omega
        owner_turn = _make_owner(x=0.0, y=0.0, vx=1.0, vy=0.0, heading=0.0, omega=0.6)
        cmd_turn = planner.plan(_make_world(t=0.2, owner=owner_turn))
        self.assertGreater(cmd_turn.debug["pred_owner_traj"][-1][1], 0.2)

        # Stationary -> tau_lead == 0.0
        owner_stat = _make_owner(x=0.0, y=0.0, vx=0.05, vy=0.0, heading=0.0)
        cmd_stat = planner.plan(_make_world(t=0.3, owner=owner_stat))
        self.assertEqual(cmd_stat.lead_time_s, 0.0)

    def test_tangent_tracking_primary_mode(self) -> None:
        # 1) v2 default (use_speed_breathing=True): human-visibility-first front-side [42, 62] at tau=0
        cfg_v2 = MVConfig(holonomic_yaw=False, preferred_side=1, use_speed_breathing=True)
        planner_v2 = MutualVisibilityPlanner(cfg_v2)
        owner = _make_owner(x=0.0, y=0.0, vx=1.0, vy=0.0, heading=0.0)
        robot = RobotState(x=0.35, y=1.45, yaw=0.0)
        cmd = planner_v2.plan(_make_world(t=0.0, robot=robot, owner=owner, owner_in_lidar=True, time_since_owner_seen=0.0))

        self.assertEqual(cmd.state, FSMState.COUPLED_FOLLOW)
        self.assertEqual(cmd.yaw_mode, YawMode.TANGENT)
        self.assertFalse(cmd.is_glance)

        px_lead, py_lead = cmd.debug["pred_lead_pos"]
        theta_deg = math.degrees(wrap_angle(math.atan2(cmd.y_goal - py_lead, cmd.x_goal - px_lead) - 0.0))
        self.assertGreaterEqual(theta_deg, 42.0)
        self.assertLessEqual(theta_deg, 62.0)

        for k in (
            "pred_owner_traj",
            "pred_lead_pos",
            "reentry_stage",
            "glance_reason",
            "corridor_WL",
            "corridor_WR",
            "uq_u",
            "uq_r_unc_m",
            "uq_q_k",
            "uq_rho_branch",
            "uq_e_tether_m",
            "uq_r_eff_m",
            "theta_des_deg",
        ):
            self.assertIn(k, cmd.debug)

        # When uncertainty rises (blind coasting / 2-frame UWB excess), robot smoothly shifts to [90, 108] in Hesai snout FOV
        robot_reobs = RobotState(x=-0.35, y=1.45, yaw=0.0)
        cmd_reobs_14 = planner_v2.plan(
            _make_world(
                t=0.1,
                robot=robot_reobs,
                owner=owner,
                owner_in_lidar=False,
                owner_in_camera=False,
                time_since_owner_seen=4.0,
            )
        )
        self.assertGreaterEqual(cmd_reobs_14.debug["uq_u"], 0.85)
        self.assertEqual(cmd_reobs_14.yaw_mode, YawMode.TANGENT)
        px_lead_14, py_lead_14 = cmd_reobs_14.debug["pred_lead_pos"]
        theta_14 = math.degrees(wrap_angle(math.atan2(cmd_reobs_14.y_goal - py_lead_14, cmd_reobs_14.x_goal - px_lead_14)))
        self.assertGreaterEqual(theta_14, 88.0)
        self.assertLessEqual(theta_14, 108.0)

        cmd_reobs = planner_v2.plan(
            _make_world(
                t=0.2,
                robot=robot_reobs,
                owner=owner,
                owner_in_lidar=False,
                owner_in_camera=False,
                time_since_owner_seen=1.4,
                uwb_tether_excess_m=1.35,
                uwb_prev_tether_excess_m=1.35,
            )
        )
        self.assertGreaterEqual(cmd_reobs.debug["uq_u"], 0.98)
        self.assertEqual(cmd_reobs.yaw_mode, YawMode.TANGENT)
        px_lead_r, py_lead_r = cmd_reobs.debug["pred_lead_pos"]
        theta_reobs = math.degrees(wrap_angle(math.atan2(cmd_reobs.y_goal - py_lead_r, cmd_reobs.x_goal - px_lead_r)))
        self.assertGreaterEqual(theta_reobs, 92.0)
        self.assertLessEqual(theta_reobs, 108.0)
        lx = cmd_reobs.x_goal + cfg_v2.lidar_pos_body[0] * math.cos(cmd_reobs.yaw_goal)
        ly = cmd_reobs.y_goal + cfg_v2.lidar_pos_body[0] * math.sin(cmd_reobs.yaw_goal)
        alpha_lidar = math.atan2(py_lead_r - ly, px_lead_r - lx)
        err_lidar_deg = abs(math.degrees(wrap_angle(alpha_lidar - cmd_reobs.yaw_goal)))
        reobs_lim_deg = min(cfg_v2.lidar_fov_half_deg - 3.0, cfg_v2.lidar_safe_fov_half_deg + 4.0)
        self.assertLessEqual(err_lidar_deg, reobs_lim_deg + 1e-3)

        # When still unseen long enough for u >= 0.99 (and >= 1.55 s), triggers IN_PLACE_YAW lookback sweep
        cmd_sweep = planner_v2.plan(
            _make_world(
                t=0.3,
                robot=robot_reobs,
                owner=owner,
                owner_in_lidar=False,
                owner_in_camera=False,
                time_since_owner_seen=4.5,
            )
        )
        self.assertGreaterEqual(cmd_sweep.debug["uq_u"], 0.99)
        self.assertEqual(cmd_sweep.yaw_mode, YawMode.IN_PLACE_YAW)

        # 2) v1 strict ablation (use_speed_breathing=False): stays in [90, 115] inside Hesai safe FOV
        cfg_v1 = MVConfig(holonomic_yaw=False, preferred_side=1, use_speed_breathing=False)
        planner_v1 = MutualVisibilityPlanner(cfg_v1)
        cmd_v1 = planner_v1.plan(_make_world(t=0.0, robot=robot, owner=owner))
        self.assertEqual(cmd_v1.state, FSMState.COUPLED_FOLLOW)
        self.assertEqual(cmd_v1.yaw_mode, YawMode.TANGENT)
        px_lead_v1, py_lead_v1 = cmd_v1.debug["pred_lead_pos"]
        theta_v1 = math.degrees(wrap_angle(math.atan2(cmd_v1.y_goal - py_lead_v1, cmd_v1.x_goal - px_lead_v1)))
        self.assertGreaterEqual(theta_v1, 90.0)
        self.assertLessEqual(theta_v1, 115.0)
        alpha_human_v1 = math.atan2(py_lead_v1 - cmd_v1.y_goal, px_lead_v1 - cmd_v1.x_goal)
        err_v1_deg = abs(math.degrees(wrap_angle(alpha_human_v1 - cmd_v1.yaw_goal)))
        self.assertLessEqual(err_v1_deg, cfg_v1.lidar_safe_fov_half_deg + 1e-3)

    def test_holonomic_mode_closed_form_and_ablation(self) -> None:
        # Full closed-form yaw
        cfg = MVConfig(holonomic_yaw=True, use_closed_form_yaw=True, preferred_side=1)
        planner = MutualVisibilityPlanner(cfg)
        owner = _make_owner(x=0.0, y=0.0, vx=1.0, vy=0.0, heading=0.0)
        robot = RobotState(x=0.8, y=1.45, yaw=0.0)
        cmd = planner.plan(_make_world(t=0.0, robot=robot, owner=owner))

        self.assertEqual(cmd.yaw_mode, YawMode.HOLONOMIC)
        px_lead, py_lead = cmd.debug["pred_lead_pos"]
        alpha_move = math.atan2(cmd.y_goal - robot.y, cmd.x_goal - robot.x)
        alpha_human = math.atan2(py_lead - cmd.y_goal, px_lead - cmd.x_goal)
        oblique_deg = abs(math.degrees(wrap_angle(cmd.yaw_goal - alpha_move)))
        self.assertLessEqual(oblique_deg, cfg.comfort_oblique_deg + 1.0)
        self.assertLessEqual(abs(math.degrees(wrap_angle(alpha_human - cmd.yaw_goal))), cfg.lidar_safe_fov_half_deg + 1e-3)

        # Ablation: use_closed_form_yaw=False -> yaw aligned with alpha_move
        cfg_abl = MVConfig(holonomic_yaw=True, use_closed_form_yaw=False, preferred_side=1)
        planner_abl = MutualVisibilityPlanner(cfg_abl)
        cmd_abl = planner_abl.plan(_make_world(t=0.0, robot=robot, owner=owner))
        alpha_move_abl = math.atan2(cmd_abl.y_goal - robot.y, cmd_abl.x_goal - robot.x)
        self.assertAlmostEqual(abs(wrap_angle(cmd_abl.yaw_goal - alpha_move_abl)), 0.0, places=3)

    def test_stationary_owner_front_side_and_in_place_yaw(self) -> None:
        cfg = MVConfig(holonomic_yaw=False, preferred_side=1)
        planner = MutualVisibilityPlanner(cfg)
        owner = _make_owner(x=0.0, y=0.0, vx=0.0, vy=0.0, heading=0.0)

        # Far from stationary front-side target: moves to [50, 85] deg
        robot_far = RobotState(x=-0.2, y=1.48, yaw=0.0)
        cmd_move = planner.plan(_make_world(t=0.0, robot=robot_far, owner=owner))
        theta_deg = abs(math.degrees(wrap_angle(math.atan2(cmd_move.y_goal, cmd_move.x_goal))))
        self.assertGreaterEqual(theta_deg, 49.0)
        self.assertLessEqual(theta_deg, 86.0)

        # Once within 0.30 m of chosen goal -> emits IN_PLACE_YAW directly toward owner
        robot_close = RobotState(x=cmd_move.x_goal - 0.10, y=cmd_move.y_goal, yaw=0.0)
        cmd_lock = planner.plan(_make_world(t=0.1, robot=robot_close, owner=owner))
        self.assertEqual(cmd_lock.yaw_mode, YawMode.IN_PLACE_YAW)
        alpha_human_now = math.atan2(owner.y - robot_close.y, owner.x - robot_close.x)
        self.assertAlmostEqual(wrap_angle(cmd_lock.yaw_goal - alpha_human_now), 0.0, places=4)

        # Stationary close-range D435i lock-on when owner_in_camera=False and theta >= 45 deg
        robot_side_cam_miss = RobotState(x=0.35, y=1.45, yaw=0.0)
        cmd_cam_lock = planner.plan(
            _make_world(t=0.2, robot=robot_side_cam_miss, owner=owner, owner_in_camera=False)
        )
        self.assertEqual(cmd_cam_lock.yaw_mode, YawMode.IN_PLACE_YAW)

        # Standing directly in front of owner's chest (< 42 deg): must NOT lock in place
        robot_chest = RobotState(x=0.80, y=0.55, yaw=math.radians(90.0))
        cmd_step_out = planner.plan(
            _make_world(t=0.3, robot=robot_chest, owner=owner, owner_in_camera=False)
        )
        self.assertNotEqual(cmd_step_out.yaw_mode, YawMode.IN_PLACE_YAW)

    def test_p1_safety_zero_blind_reverse_and_corridor_clearance(self) -> None:
        cfg = MVConfig(holonomic_yaw=False, preferred_side=-1)
        planner = MutualVisibilityPlanner(cfg)
        owner = _make_owner(x=0.0, y=0.0, vx=1.0, vy=0.0, heading=0.0)

        # Robot starts on LEFT side (+y) facing forward; preferred_side is RIGHT (-1).
        # Crossing directly to right side passes through owner's 0.8 s future corridor!
        # Planner MUST NOT cross through human's corridor.
        robot_left = RobotState(x=0.2, y=1.45, yaw=0.0)
        cmd = planner.plan(_make_world(t=0.0, robot=robot_left, owner=owner))
        self.assertGreater(cmd.y_goal, 0.0)

        # Robot facing completely backwards (yaw = pi) -> zero blind reverse, must rotate in place
        planner.reset()
        robot_back = RobotState(x=-1.5, y=0.0, yaw=math.pi)
        cmd_back = planner.plan(_make_world(t=0.0, robot=robot_back, owner=owner))
        if cmd_back.yaw_mode != YawMode.IN_PLACE_YAW:
            move_ang = math.atan2(cmd_back.y_goal - robot_back.y, cmd_back.x_goal - robot_back.x)
            self.assertLessEqual(abs(math.degrees(wrap_angle(move_ang - robot_back.yaw))), cfg.move_blind_limit_deg)
        else:
            self.assertAlmostEqual(cmd_back.x_goal, robot_back.x, places=5)
            self.assertAlmostEqual(cmd_back.y_goal, robot_back.y, places=5)

    def test_p2_static_los_and_obstacle_rejection(self) -> None:
        cfg = MVConfig(holonomic_yaw=False, preferred_side=1)
        planner = MutualVisibilityPlanner(cfg)
        owner = _make_owner(x=0.0, y=0.0, vx=1.0, vy=0.0, heading=0.0)
        # Put a wall blocking left side LOS between y=0.6 and y=1.35 near x=0.45
        grid = MockObstacleGrid(rects=[(0.45, 1.0, 0.4, 0.35)], wl=1.0, wr=4.0, min_ahead_w=3.5)
        robot = RobotState(x=-0.6, y=1.4, yaw=0.0)
        cmd = planner.plan(_make_world(t=0.0, robot=robot, owner=owner, local_map=grid))

        px_lead, py_lead = cmd.debug["pred_lead_pos"]
        self.assertTrue(grid.line_of_sight(cmd.x_goal, cmd.y_goal, px_lead, py_lead, pad_m=0.05))
        self.assertGreaterEqual(grid.clearance(cmd.x_goal, cmd.y_goal), cfg.obstacle_clearance_m - 1e-3)
        self.assertFalse(grid.twin_cylinder_collision(cmd.x_goal, cmd.y_goal, cmd.yaw_goal, cfg.twin_cyl_radius, cfg.twin_cyl_offset))

    def test_narrow_corridor_and_two_stage_side_arc_reentry(self) -> None:
        cfg = MVConfig(holonomic_yaw=False, preferred_side=1)
        planner = MutualVisibilityPlanner(cfg)
        owner = _make_owner(x=0.0, y=0.0, vx=1.0, vy=0.0, heading=0.0)

        # 1. Start in open space
        robot = RobotState(x=0.35, y=1.45, yaw=0.0)
        cmd0 = planner.plan(_make_world(t=0.0, robot=robot, owner=owner))
        self.assertEqual(cmd0.state, FSMState.COUPLED_FOLLOW)

        # 2. Narrow corridor ahead (< 1.65 m) -> NARROW_SINGLE_FILE + NARROW_AHEAD alert
        # As owner steps ahead past robot.x, robot drops cleanly into rear single-file >= 130 deg
        narrow_grid = MockObstacleGrid(wl=0.70, wr=0.75, min_ahead_w=1.45)
        owner_adv = _make_owner(x=1.2, y=0.0, vx=1.0, vy=0.0, heading=0.0)
        cmd_narrow = planner.plan(_make_world(t=0.1, robot=robot, owner=owner_adv, local_map=narrow_grid))
        self.assertEqual(cmd_narrow.state, FSMState.NARROW_SINGLE_FILE)
        self.assertTrue(any(a.code == "NARROW_AHEAD" for a in cmd_narrow.alert_events))
        px_lead, py_lead = cmd_narrow.debug["pred_lead_pos"]
        theta_narrow = abs(math.degrees(wrap_angle(math.atan2(cmd_narrow.y_goal - py_lead, cmd_narrow.x_goal - px_lead))))
        self.assertGreaterEqual(theta_narrow, 128.0)

        # 3. Exit narrow corridor: must dwell for narrow_exit_dwell_s (0.9 s) before exiting
        robot_behind = RobotState(x=-1.45, y=0.05, yaw=0.0)
        wide_grid = MockObstacleGrid(wl=3.5, wr=2.0, min_ahead_w=5.5)  # Left wider -> reentry_side = +1
        for k in range(8):  # 0.8 s < 0.9 s dwell
            cmd_wait = planner.plan(_make_world(t=0.2 + 0.1 * k, robot=robot_behind, owner=owner, local_map=wide_grid))
            self.assertEqual(cmd_wait.state, FSMState.NARROW_SINGLE_FILE)

        # At 0.9 s+ dwell elapsed -> COUPLED_FOLLOW with Side-Arc Re-entry Stage 1
        cmd_re1 = planner.plan(_make_world(t=1.1, robot=robot_behind, owner=owner, local_map=wide_grid))
        self.assertEqual(cmd_re1.state, FSMState.COUPLED_FOLLOW)
        self.assertEqual(cmd_re1.debug["reentry_stage"], 1)
        self.assertGreater(cmd_re1.y_goal, 0.0)  # Wider left side chosen

        # 4. Robot moves out to side-wing near Stage 1 -> transitions to Stage 2 -> cruise
        robot_wing = RobotState(x=cmd_re1.x_goal, y=cmd_re1.y_goal, yaw=0.0)
        cmd_re2 = planner.plan(_make_world(t=1.2, robot=robot_wing, owner=owner, local_map=wide_grid))
        self.assertEqual(cmd_re2.debug["reentry_stage"], 2)

        robot_cruise = RobotState(x=0.45, y=1.48, yaw=0.0)
        cmd_done = planner.plan(_make_world(t=1.3, robot=robot_cruise, owner=owner, local_map=wide_grid))
        self.assertEqual(cmd_done.debug["reentry_stage"], 0)

    def test_active_glance_tangent_and_holonomic(self) -> None:
        # 1) v1 periodic glance (use_speed_breathing=False): triggers on visual_refresh_timeout, exits on camera
        cfg = MVConfig(
            holonomic_yaw=False,
            use_speed_breathing=False,
            visual_refresh_timeout_s=4.5,
            glance_duration_s=0.55,
            glance_cooldown_s=3.0,
        )
        planner = MutualVisibilityPlanner(cfg)
        owner = _make_owner(x=0.0, y=0.0, vx=1.0, vy=0.0, heading=0.0)
        robot = RobotState(x=0.35, y=1.45, yaw=0.0)

        cmd_g = planner.plan(
            _make_world(t=0.0, robot=robot, owner=owner, owner_in_camera=False, time_since_visual_refresh=4.6)
        )
        self.assertTrue(cmd_g.is_glance)
        self.assertEqual(cmd_g.yaw_mode, YawMode.IN_PLACE_YAW)
        self.assertEqual(cmd_g.debug["glance_reason"], "visual_refresh_timeout")

        # Immediate exit when owner_in_camera becomes True
        cmd_exit = planner.plan(
            _make_world(t=0.1, robot=robot, owner=owner, owner_in_camera=True, time_since_visual_refresh=0.0)
        )
        self.assertFalse(cmd_exit.is_glance)
        self.assertEqual(cmd_exit.yaw_mode, YawMode.TANGENT)

        # Cooldown prevents immediate re-trigger on crowd ambiguity
        crowd_near = [_make_owner(x=0.3, y=0.3, vx=0.5, vy=0.0)]
        cmd_cd = planner.plan(
            _make_world(t=0.5, robot=robot, owner=owner, owner_in_camera=False, crowd=crowd_near)
        )
        self.assertFalse(cmd_cd.is_glance)

        # After cooldown elapsed, UWB watchdog triggers glance
        cmd_uwb = planner.plan(
            _make_world(t=cfg.glance_cooldown_s + 1.0, robot=robot, owner=owner, owner_in_camera=False, uwb_watchdog_alert=True)
        )
        self.assertTrue(cmd_uwb.is_glance)
        self.assertEqual(cmd_uwb.debug["glance_reason"], "uwb_watchdog")

        # 2) v2 on-demand glance (use_speed_breathing=True): no periodic pause on visual_refresh_timeout
        cfg_v2 = MVConfig(
            holonomic_yaw=False,
            use_speed_breathing=True,
            visual_refresh_timeout_s=4.5,
            glance_duration_s=0.40,
            glance_cooldown_s=3.0,
        )
        planner_v2 = MutualVisibilityPlanner(cfg_v2)
        cmd_v2_no_timeout = planner_v2.plan(
            _make_world(
                t=0.0,
                robot=robot,
                owner=owner,
                owner_in_lidar=True,
                owner_in_camera=False,
                time_since_visual_refresh=12.0,
            )
        )
        self.assertFalse(cmd_v2_no_timeout.is_glance)

        # Does not trigger if owner is not currently in LiDAR
        cmd_v2_not_lidar = planner_v2.plan(
            _make_world(
                t=0.1,
                robot=robot,
                owner=owner,
                owner_in_lidar=False,
                owner_in_camera=False,
                uwb_watchdog_alert=True,
            )
        )
        self.assertFalse(cmd_v2_not_lidar.is_glance)

        # Crowd alone with low UWB residual (<= 0.45 m) does not pause walking
        cmd_v2_low_res = planner_v2.plan(
            _make_world(
                t=0.2,
                robot=robot,
                owner=owner,
                owner_in_lidar=True,
                owner_in_camera=False,
                crowd=crowd_near,
                uwb_residual_m=0.25,
            )
        )
        self.assertFalse(cmd_v2_low_res.is_glance)

        # Crowd + high UWB residual (> 0.45 m) with owner_in_lidar triggers crowd_ambiguity glance
        cmd_v2_crowd = planner_v2.plan(
            _make_world(
                t=0.3,
                robot=robot,
                owner=owner,
                owner_in_lidar=True,
                owner_in_camera=False,
                crowd=crowd_near,
                uwb_residual_m=0.65,
            )
        )
        self.assertTrue(cmd_v2_crowd.is_glance)
        self.assertEqual(cmd_v2_crowd.debug["glance_reason"], "crowd_ambiguity")

        # Exit on camera, then after cooldown UWB watchdog triggers when owner_in_lidar=True
        planner_v2.plan(_make_world(t=0.4, robot=robot, owner=owner, owner_in_lidar=True, owner_in_camera=True))
        cmd_v2_uwb = planner_v2.plan(
            _make_world(
                t=cfg_v2.glance_cooldown_s + 1.0,
                robot=robot,
                owner=owner,
                owner_in_lidar=True,
                owner_in_camera=False,
                uwb_watchdog_alert=True,
            )
        )
        self.assertTrue(cmd_v2_uwb.is_glance)
        self.assertEqual(cmd_v2_uwb.debug["glance_reason"], "uwb_watchdog")

        # 3) Holonomic mode: widens oblique cap to glance_oblique_deg (75 deg)
        cfg_holo = MVConfig(holonomic_yaw=True, glance_oblique_deg=75.0, comfort_oblique_deg=50.0)
        planner_holo = MutualVisibilityPlanner(cfg_holo)
        cmd_hg = planner_holo.plan(
            _make_world(
                t=0.0,
                robot=robot,
                owner=owner,
                owner_in_camera=False,
                time_since_visual_refresh=cfg_holo.visual_refresh_timeout_s + 0.5,
            )
        )
        self.assertTrue(cmd_hg.is_glance)
        self.assertEqual(cmd_hg.yaw_mode, YawMode.HOLONOMIC)
        alpha_move = math.atan2(cmd_hg.y_goal - robot.y, cmd_hg.x_goal - robot.x)
        self.assertLessEqual(abs(math.degrees(wrap_angle(cmd_hg.yaw_goal - alpha_move))), cfg_holo.glance_oblique_deg + 1.0)

    def test_lost_target_reacquire_and_corner_breadcrumb(self) -> None:
        cfg = MVConfig(holonomic_yaw=False, loss_reacquire_timeout_s=0.4, reacquire_uwb_max_dist_m=3.2, reacquire_max_duration_s=2.2)
        planner = MutualVisibilityPlanner(cfg)

        # Walk and record breadcrumbs spaced >= 0.4 m
        for i in range(6):
            ox = 0.5 * i
            oy = 0.0 if i < 4 else 0.6 * (i - 3)
            owner = _make_owner(x=ox, y=oy, vx=1.0, vy=0.0, heading=0.0)
            robot = RobotState(x=ox - 0.3, y=1.4, yaw=0.0)
            planner.plan(_make_world(t=0.1 * i, robot=robot, owner=owner))

        # Brief loss with UWB range 2.4 m <= 3.2 m -> IN_PLACE_REACQUIRE (zero translation)
        robot_lost = RobotState(x=2.2, y=1.4, yaw=0.0)
        cmd_reacq = planner.plan(
            _make_world(
                t=1.0,
                robot=robot_lost,
                owner=None,
                owner_locked=False,
                owner_in_lidar=False,
                time_since_owner_seen=0.6,
                uwb_coarse_bearing_rad=-1.2,
                uwb_coarse_range_m=2.4,
            )
        )
        self.assertEqual(cmd_reacq.state, FSMState.IN_PLACE_REACQUIRE)
        self.assertEqual(cmd_reacq.yaw_mode, YawMode.IN_PLACE_YAW)
        self.assertAlmostEqual(cmd_reacq.x_goal, robot_lost.x, places=5)
        self.assertAlmostEqual(cmd_reacq.y_goal, robot_lost.y, places=5)
        self.assertAlmostEqual(wrap_angle(cmd_reacq.yaw_goal - (robot_lost.yaw - 1.2)), 0.0, places=3)
        self.assertTrue(any(a.code == "TARGET_LOST" for a in cmd_reacq.alert_events))

        # After reacquire_max_duration_s (2.2 s) -> transitions to CORNER_BREADCRUMB
        t_cur = 1.0
        for _ in range(12):
            t_cur += 0.2
            cmd_bc = planner.plan(
                _make_world(
                    t=t_cur,
                    robot=robot_lost,
                    owner=None,
                    owner_locked=False,
                    owner_in_lidar=False,
                    time_since_owner_seen=t_cur - 0.4,
                    uwb_coarse_bearing_rad=-1.2,
                    uwb_coarse_range_m=2.8,
                )
            )
        self.assertEqual(cmd_bc.state, FSMState.CORNER_BREADCRUMB)

        # Re-acquiring owner immediately restores COUPLED_FOLLOW
        owner_back = _make_owner(x=2.5, y=1.2, vx=1.0, vy=0.0, heading=0.0)
        cmd_ok = planner.plan(_make_world(t=t_cur + 0.1, robot=robot_lost, owner=owner_back))
        self.assertEqual(cmd_ok.state, FSMState.COUPLED_FOLLOW)

        # v2 LOS-aware coasting vs static-wall fast occlusion loss
        planner.reset()
        owner_coast = _make_owner(x=1.0, y=0.0, vx=1.0, vy=0.0, heading=0.0)
        robot_coast = RobotState(x=0.3, y=1.4, yaw=0.0)
        # Clear LOS: time_since_owner_seen=1.5 <= breathing_lost_timeout_s (3.8) stays COUPLED_FOLLOW
        cmd_coast = planner.plan(
            _make_world(
                t=0.0,
                robot=robot_coast,
                owner=owner_coast,
                owner_locked=True,
                owner_in_lidar=False,
                owner_in_camera=False,
                time_since_owner_seen=1.5,
            )
        )
        self.assertEqual(cmd_coast.state, FSMState.COUPLED_FOLLOW)

        # Clear LOS exceeded (> breathing_lost_timeout_s) -> IN_PLACE_REACQUIRE
        cmd_open_lost = planner.plan(
            _make_world(
                t=0.1,
                robot=robot_coast,
                owner=owner_coast,
                owner_locked=True,
                owner_in_lidar=False,
                owner_in_camera=False,
                time_since_owner_seen=cfg.breathing_lost_timeout_s + 0.2,
            )
        )
        self.assertEqual(cmd_open_lost.state, FSMState.IN_PLACE_REACQUIRE)

        # Static wall blocking LOS between robot and owner -> fast occlusion_lost_timeout_s (0.45 s)
        planner.reset()
        wall_grid = MockObstacleGrid(rects=[(0.65, 0.7, 0.6, 0.25)])
        cmd_occ_lost = planner.plan(
            _make_world(
                t=0.0,
                robot=robot_coast,
                owner=owner_coast,
                owner_locked=True,
                owner_in_lidar=False,
                owner_in_camera=False,
                time_since_owner_seen=0.6,
                local_map=wall_grid,
            )
        )
        self.assertEqual(cmd_occ_lost.state, FSMState.IN_PLACE_REACQUIRE)

        # Ablation: use_breadcrumb_recovery=False stays in IN_PLACE_REACQUIRE
        cfg_no_bc = MVConfig(use_breadcrumb_recovery=False, reacquire_max_duration_s=1.0)
        pl_no_bc = MutualVisibilityPlanner(cfg_no_bc)
        pl_no_bc.plan(_make_world(t=0.0, robot=robot_lost, owner=owner_back))
        for k in range(1, 15):
            cmd_stay = pl_no_bc.plan(
                _make_world(
                    t=0.2 * k,
                    robot=robot_lost,
                    owner=None,
                    owner_locked=False,
                    owner_in_lidar=False,
                    time_since_owner_seen=0.5 + 0.2 * k,
                    uwb_coarse_range_m=4.5,
                )
            )
            self.assertEqual(cmd_stay.state, FSMState.IN_PLACE_REACQUIRE)

    def test_side_switch_anti_jitter_and_alerts(self) -> None:
        cfg = MVConfig(
            holonomic_yaw=False,
            preferred_side=1,
            side_dwell_s=1.0,
            side_switch_confirm_frames=3,
            long_stop_alert_s=6.0,
        )
        planner = MutualVisibilityPlanner(cfg)
        owner_stat = _make_owner(x=0.0, y=0.0, vx=0.0, vy=0.0, heading=0.0)
        robot = RobotState(x=0.3, y=1.45, yaw=0.0)

        # Accumulate stationary time to trigger LONG_STOP alert
        cmd = None
        for k in range(15):
            cmd = planner.plan(_make_world(t=0.5 * k, robot=robot, owner=owner_stat))
        assert cmd is not None
        self.assertTrue(any(a.code == "LONG_STOP" for a in cmd.alert_events))

        # Crowd crossing alert
        crowd = [_make_owner(x=0.1, y=0.8, vx=0.0, vy=-0.8)]
        cmd_c = planner.plan(_make_world(t=7.5, robot=robot, owner=owner_stat, crowd=crowd))
        self.assertTrue(any(a.code == "CROWD_CROSSING" for a in cmd_c.alert_events))

        # Obstacle close alert
        tight_grid = MockObstacleGrid(circles=[(robot.x, robot.y + 0.4, 0.05)])
        cmd_o = planner.plan(_make_world(t=7.6, robot=robot, owner=owner_stat, local_map=tight_grid))
        self.assertTrue(any(a.code == "OBSTACLE_CLOSE" for a in cmd_o.alert_events))

    def test_runtime_under_5ms_per_step(self) -> None:
        cfg = MVConfig(holonomic_yaw=False)
        planner = MutualVisibilityPlanner(cfg)
        grid = MockObstacleGrid(
            rects=[(3.0, 2.5, 0.5, 0.5), (6.0, -2.5, 0.8, 0.4)],
            circles=[(4.0, -1.8, 0.4), (7.5, 2.2, 0.5)],
        )
        crowd = [
            _make_owner(x=2.0, y=-1.5, vx=-0.6, vy=0.4),
            _make_owner(x=4.5, y=1.8, vx=-0.5, vy=-0.3),
            _make_owner(x=6.0, y=0.5, vx=0.2, vy=-0.7),
        ]

        # Warmup
        owner = _make_owner(x=0.0, y=0.0, vx=1.0, vy=0.0, heading=0.0)
        robot = RobotState(x=0.3, y=1.45, yaw=0.0)
        planner.plan(_make_world(t=0.0, robot=robot, owner=owner, crowd=crowd, local_map=grid))

        times_ms: List[float] = []
        for k in range(1, 101):
            t = 0.1 * k
            owner = _make_owner(x=1.0 * t, y=0.0, vx=1.0, vy=0.0, heading=0.0)
            robot = RobotState(x=1.0 * t - 0.35, y=1.45, yaw=0.0)
            world = _make_world(t=t, robot=robot, owner=owner, crowd=crowd, local_map=grid)
            t0 = time.perf_counter()
            planner.plan(world)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        mean_ms = float(np.mean(times_ms))
        p95_ms = float(np.percentile(times_ms, 95))
        self.assertLess(mean_ms, 5.0, f"Mean plan time {mean_ms:.3f} ms >= 5.0 ms")
        self.assertLess(p95_ms, 5.0, f"P95 plan time {p95_ms:.3f} ms >= 5.0 ms")

    def test_real_obstacle_grid_integration(self) -> None:
        from mv_follow.local_map import ObstacleGrid
        from mv_follow.types import ObstacleRect

        # Narrow passage walls from x in [2.0, 5.0] with gap width 1.4 m (y in [-0.7, +0.7])
        grid = ObstacleGrid(
            x_min=-5.0,
            x_max=10.0,
            y_min=-5.0,
            y_max=5.0,
            resolution=0.10,
            rects=[
                ObstacleRect(name="north_wall", cx=3.5, cy=1.7, hx=1.5, hy=1.0),
                ObstacleRect(name="south_wall", cx=3.5, cy=-1.7, hx=1.5, hy=1.0),
            ],
        )
        cfg = MVConfig(holonomic_yaw=False)
        planner = MutualVisibilityPlanner(cfg)

        # Open space before narrow corridor
        owner_open = _make_owner(x=-1.0, y=0.0, vx=1.0, vy=0.0, heading=0.0)
        robot_open = RobotState(x=-1.35, y=1.45, yaw=0.0)
        cmd_open = planner.plan(_make_world(t=0.0, robot=robot_open, owner=owner_open, local_map=grid))
        self.assertEqual(cmd_open.state, FSMState.COUPLED_FOLLOW)

        # Approaching narrow corridor (pred_x reaches x=2.3 inside walls) -> NARROW_SINGLE_FILE
        owner_enter = _make_owner(x=1.2, y=0.0, vx=1.0, vy=0.0, heading=0.0)
        robot_enter = RobotState(x=-0.3, y=0.1, yaw=0.0)
        cmd_narrow = planner.plan(_make_world(t=0.1, robot=robot_enter, owner=owner_enter, local_map=grid))
        self.assertEqual(cmd_narrow.state, FSMState.NARROW_SINGLE_FILE)
        self.assertLess(cmd_narrow.corridor_width_m, cfg.narrow_corridor_width_m)
        self.assertTrue(any(a.code == "NARROW_AHEAD" for a in cmd_narrow.alert_events))

    def test_speed_breathing_junction_uwb_and_crowd(self) -> None:
        class _TJunctionGrid(MockObstacleGrid):
            def corridor_widths(self, x: float, y: float, heading: float) -> Tuple[float, float]:
                if x >= 1.5:
                    return (4.5, 4.5)
                return (1.2, 1.2)

        cfg = MVConfig(holonomic_yaw=False, preferred_side=1, use_speed_breathing=True)
        planner = MutualVisibilityPlanner(cfg)
        junc_grid = _TJunctionGrid(wl=1.2, wr=1.2, min_ahead_w=2.4)

        # 1) Straight corridor before junction -> human-visibility-first front-side [42, 62]
        owner_straight = _make_owner(x=-3.0, y=0.0, vx=1.0, vy=0.0, heading=0.0)
        robot_straight = RobotState(x=-2.5, y=1.4, yaw=0.0)
        cmd_str = planner.plan(_make_world(t=0.0, robot=robot_straight, owner=owner_straight, local_map=junc_grid))
        px_s, py_s = cmd_str.debug["pred_lead_pos"]
        theta_str = math.degrees(wrap_angle(math.atan2(cmd_str.y_goal - py_s, cmd_str.x_goal - px_s)))
        self.assertLess(cmd_str.debug["uq_rho_branch"], 0.1)
        self.assertGreaterEqual(theta_str, 42.0)
        self.assertLessEqual(theta_str, 62.0)

        # Approaching T-junction (lookahead reaches x >= 1.5) -> rho_branch > 0.8 & u rises;
        # under tight-safety budget, immediately retreats to ~100 deg
        cfg_tight = MVConfig(
            holonomic_yaw=False,
            preferred_side=1,
            use_speed_breathing=True,
            uq_r_budget_m=0.35,
            uq_da_branch_mps2=1.20,
            breathing_u_low=0.35,
        )
        planner_tight = MutualVisibilityPlanner(cfg_tight)
        owner_junc = _make_owner(x=0.5, y=0.0, vx=1.0, vy=0.0, heading=0.0)
        robot_junc = RobotState(x=0.45, y=1.45, yaw=0.0)
        cmd_junc = planner_tight.plan(_make_world(t=0.1, robot=robot_junc, owner=owner_junc, local_map=junc_grid))
        px_j, py_j = cmd_junc.debug["pred_lead_pos"]
        theta_junc = math.degrees(wrap_angle(math.atan2(cmd_junc.y_goal - py_j, cmd_junc.x_goal - px_j)))
        self.assertGreater(cmd_junc.debug["uq_rho_branch"], 0.8)
        self.assertGreaterEqual(cmd_junc.debug["uq_u"], 0.75)
        self.assertGreaterEqual(theta_junc, 92.0)
        self.assertLessEqual(theta_junc, 108.0)

        # 2) UWB 2-frame sudden-stop retreat vs single-frame spike rejection
        planner.reset()
        owner = _make_owner(x=0.0, y=0.0, vx=1.0, vy=0.0, heading=0.0)
        robot = RobotState(x=0.35, y=1.45, yaw=0.0)
        # Single-frame spike at tau=0.5 s -> e_tether_filtered == 0 -> stays front-side
        cmd_spike = planner.plan(
            _make_world(
                t=0.0,
                robot=robot,
                owner=owner,
                owner_in_lidar=False,
                owner_in_camera=False,
                time_since_owner_seen=0.5,
                uwb_tether_excess_m=0.60,
                uwb_prev_tether_excess_m=0.0,
            )
        )
        self.assertAlmostEqual(cmd_spike.debug["uq_e_tether_m"], 0.0, places=5)
        px_sp, py_sp = cmd_spike.debug["pred_lead_pos"]
        theta_spike = math.degrees(wrap_angle(math.atan2(cmd_spike.y_goal - py_sp, cmd_spike.x_goal - px_sp)))
        self.assertLess(theta_spike, 80.0)

        # 2-frame consistent excess -> e_tether_filtered > 1.0 -> u >= 0.98 -> retreats to ~98 deg
        planner.reset()
        robot_obs = RobotState(x=-0.35, y=1.45, yaw=0.0)
        cmd_2f = planner.plan(
            _make_world(
                t=0.1,
                robot=robot_obs,
                owner=owner,
                owner_in_lidar=False,
                owner_in_camera=False,
                time_since_owner_seen=1.2,
                uwb_tether_excess_m=1.50,
                uwb_prev_tether_excess_m=1.50,
            )
        )
        self.assertGreater(cmd_2f.debug["uq_e_tether_m"], 1.0)
        self.assertGreaterEqual(cmd_2f.debug["uq_u"], 0.98)
        px_2f, py_2f = cmd_2f.debug["pred_lead_pos"]
        theta_2f = math.degrees(wrap_angle(math.atan2(cmd_2f.y_goal - py_2f, cmd_2f.x_goal - px_2f)))
        self.assertGreaterEqual(theta_2f, 92.0)
        self.assertLessEqual(theta_2f, 108.0)

        # 3) Crowd shoulder-passing retreat (d_ped = 0.80 m shrinks r_eff_m -> u -> 1 -> ~98 deg)
        planner.reset()
        crowd_pass = [_make_owner(x=0.0, y=-0.80, vx=-0.5, vy=0.0)]
        cmd_crowd = planner.plan(
            _make_world(
                t=0.0,
                robot=robot_obs,
                owner=owner,
                owner_in_lidar=True,
                crowd=crowd_pass,
            )
        )
        self.assertLessEqual(cmd_crowd.debug["uq_r_eff_m"], 0.12)
        self.assertGreaterEqual(cmd_crowd.debug["uq_u"], 0.98)
        px_c, py_c = cmd_crowd.debug["pred_lead_pos"]
        theta_crowd = math.degrees(wrap_angle(math.atan2(cmd_crowd.y_goal - py_c, cmd_crowd.x_goal - px_c)))
        self.assertGreaterEqual(theta_crowd, 92.0)
        self.assertLessEqual(theta_crowd, 108.0)

        # 4) Leading ahead in wide-open plaza when u >= 0.98:
        # Must stay in COUPLED_FOLLOW (never false NARROW_SINGLE_FILE) and pick forward-glide candidate
        planner.reset()
        open_plaza = MockObstacleGrid(wl=10.0, wr=10.0, min_ahead_w=20.0)
        robot_ahead = RobotState(x=0.30, y=1.40, yaw=0.0, vx=0.8, vy=0.0)
        cmd_glide = planner.plan(
            _make_world(
                t=0.0,
                robot=robot_ahead,
                owner=owner,
                owner_in_lidar=False,
                owner_in_camera=False,
                time_since_owner_seen=1.25,
                uwb_tether_excess_m=1.50,
                uwb_prev_tether_excess_m=1.50,
                local_map=open_plaza,
            )
        )
        self.assertEqual(cmd_glide.state, FSMState.COUPLED_FOLLOW)
        self.assertEqual(cmd_glide.yaw_mode, YawMode.TANGENT)
        self.assertGreater(cmd_glide.x_goal, robot_ahead.x)
        self.assertLess(cmd_glide.x_goal - robot_ahead.x, 0.7)

        # Also when far ahead of s_lead in wide-open plaza with u >= 0.99 & tau >= 1.55 s, lookback in-place
        planner.reset()
        robot_far_ahead = RobotState(x=1.80, y=1.35, yaw=0.0, vx=0.8, vy=0.0)
        cmd_far = planner.plan(
            _make_world(
                t=0.0,
                robot=robot_far_ahead,
                owner=owner,
                owner_in_lidar=False,
                owner_in_camera=False,
                time_since_owner_seen=1.75,
                uwb_tether_excess_m=1.60,
                uwb_prev_tether_excess_m=1.60,
                local_map=open_plaza,
            )
        )
        self.assertEqual(cmd_far.state, FSMState.COUPLED_FOLLOW)
        self.assertEqual(cmd_far.yaw_mode, YawMode.IN_PLACE_YAW)

        # 5) P1 immediate crowd segment clearance check over first 0.6 s
        # Place a pedestrian directly on the robot's left-side segment to front-side goal;
        # planner must choose a path/side clearing the 0.6 s crowd trajectory.
        planner.reset()
        robot_c = RobotState(x=0.30, y=1.35, yaw=0.0)
        crowd_block = [_make_owner(x=0.95, y=1.35, vx=0.0, vy=0.0)]
        cmd_cblk = planner.plan(
            _make_world(
                t=0.0,
                robot=robot_c,
                owner=owner,
                owner_in_lidar=True,
                crowd=crowd_block,
            )
        )
        # Verify segment robot_c -> (x_goal, y_goal) clears crowd_block by >= 0.45 m
        dx_s = cmd_cblk.x_goal - robot_c.x
        dy_s = cmd_cblk.y_goal - robot_c.y
        l2 = dx_s * dx_s + dy_s * dy_s
        t_proj = max(0.0, min(1.0, ((0.95 - robot_c.x) * dx_s + (1.35 - robot_c.y) * dy_s) / max(1e-9, l2)))
        d_seg_c = math.hypot(robot_c.x + t_proj * dx_s - 0.95, robot_c.y + t_proj * dy_s - 1.35)
        self.assertGreaterEqual(d_seg_c, 0.45)

    def test_tangent_freeze_avoidance_near_corridor(self) -> None:
        cfg = MVConfig(holonomic_yaw=False, preferred_side=-1, use_speed_breathing=True)
        planner = MutualVisibilityPlanner(cfg)
        owner = _make_owner(x=0.0, y=0.0, vx=1.0, vy=0.0, heading=0.0)
        # Robot is near owner's 0.8 s future corridor (d_robot_corridor = 0.87 < 1.0 m) facing -90 deg.
        # Optimal j_hfov (-65 deg at r=1.5) has move_err_now = 0.984 > 0.85 rad (would trigger SCAN-Planner freeze),
        # so planner must select a non-freezing goal (move_err_now <= 0.75 rad) to keep moving out of owner's path.
        robot = RobotState(x=1.0, y=-0.85, yaw=-math.radians(90.0), vx=0.5, vy=0.0)
        cmd = planner.plan(_make_world(t=0.0, robot=robot, owner=owner, owner_in_lidar=True))

        self.assertEqual(cmd.yaw_mode, YawMode.TANGENT)
        move_ang = math.atan2(cmd.y_goal - robot.y, cmd.x_goal - robot.x)
        move_err_now = abs(wrap_angle(move_ang - robot.yaw))
        self.assertLessEqual(move_err_now, 0.75)

    def test_space_time_crowd_evasion_does_not_park_in_ped_lane(self) -> None:
        cfg = MVConfig(holonomic_yaw=False, preferred_side=1, use_speed_breathing=True)
        planner = MutualVisibilityPlanner(cfg)
        owner = _make_owner(x=0.0, y=0.0, vx=1.0, vy=0.0, heading=0.0)
        robot = RobotState(x=0.40, y=1.40, yaw=0.0, vx=0.8, vy=0.0)
        # Pedestrian crossing straight south into the robot's path at (1.40, 1.40) (~1.4 s TTC)
        ped_incoming = _make_owner(x=1.40, y=2.65, vx=0.0, vy=-0.85, heading=-math.pi / 2.0)
        cmd = planner.plan(
            _make_world(
                t=0.0,
                robot=robot,
                owner=owner,
                owner_in_lidar=True,
                crowd=[ped_incoming],
            )
        )
        self.assertEqual(cmd.yaw_mode, YawMode.TANGENT)
        # Verify space-time clearance along robot -> goal (0.85 m/s and 0.45 m/s) over 0.1..1.4 s
        d_move = max(1e-6, math.hypot(cmd.x_goal - robot.x, cmd.y_goal - robot.y))
        min_st = float("inf")
        for k in range(1, 15):
            tau = 0.1 * k
            px_ped = ped_incoming.x + ped_incoming.vx * tau
            py_ped = ped_incoming.y + ped_incoming.vy * tau
            for v_test in (0.85, 0.45):
                frac = min(1.0, (v_test * tau) / d_move)
                rx = robot.x + frac * (cmd.x_goal - robot.x)
                ry = robot.y + frac * (cmd.y_goal - robot.y)
                min_st = min(min_st, math.hypot(px_ped - rx, py_ped - ry))
        self.assertGreaterEqual(min_st, 0.75)

    def test_u_turn_close_corridor_prefers_non_freezing_escape(self) -> None:
        cfg = MVConfig(holonomic_yaw=False, preferred_side=1, use_speed_breathing=True)
        planner = MutualVisibilityPlanner(cfg)
        # Owner executed a 180-deg U-turn and is now heading directly toward robot
        owner = _make_owner(x=2.0, y=0.0, vx=-1.0, vy=0.0, heading=math.pi)
        robot = RobotState(x=1.40, y=0.25, yaw=0.0, vx=0.5, vy=0.0)
        cmd = planner.plan(
            _make_world(
                t=0.0,
                robot=robot,
                owner=owner,
                owner_in_lidar=False,
                owner_in_camera=False,
                time_since_owner_seen=0.5,
            )
        )
        self.assertEqual(cmd.yaw_mode, YawMode.TANGENT)
        alpha_move = math.atan2(cmd.y_goal - robot.y, cmd.x_goal - robot.x)
        self.assertLessEqual(abs(wrap_angle(alpha_move - robot.yaw)), cfg.heading_error_threshold_rad)
        # Endpoint clears the owner's 0.8 s future corridor (x in [1.2, 2.0], y=0.0) further than start (0.25 m)
        d_end_corr = min(
            math.hypot(cmd.x_goal - (owner.x - 0.1 * k), cmd.y_goal - owner.y)
            for k in range(9)
        )
        self.assertGreater(d_end_corr, 0.40)


if __name__ == "__main__":
    unittest.main()
