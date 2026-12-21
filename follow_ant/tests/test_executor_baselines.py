"""Unit tests for ScanPlannerExecutor, baselines, and ablation configurations."""

from __future__ import annotations

import math
import pathlib
import sys
import time
import unittest
from dataclasses import dataclass, field
from typing import List

FOLLOW_ANT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(FOLLOW_ANT_ROOT) not in sys.path:
    sys.path.insert(0, str(FOLLOW_ANT_ROOT))

from mv_follow.baselines import (
    FixedSideSetpointBaseline,
    FollowAheadBaseline,
    FollowBehindBaseline,
    make_ablation_configs,
)
from mv_follow.executor import ScanPlannerExecutor
from mv_follow.types import (
    FSMState,
    GoalPoseCmd,
    HumanGroundTruth,
    MVConfig,
    ObstacleCircle,
    ObstacleRect,
    RobotState,
    TrackedPerson,
    TrackedWorld,
    YawMode,
    wrap_angle,
)


@dataclass
class _MockGrid:
    rects: List[ObstacleRect] = field(default_factory=list)
    circles: List[ObstacleCircle] = field(default_factory=list)
    x_min: float = -10.0
    x_max: float = 15.0
    y_min: float = -10.0
    y_max: float = 10.0


def _make_world(
    robot: RobotState,
    owner: TrackedPerson | None,
    uwb_bearing: float | None = None,
    last_seen: tuple[float, float] | None = None,
) -> TrackedWorld:
    return TrackedWorld(
        t=0.0,
        robot=robot,
        owner=owner,
        owner_locked=owner is not None,
        owner_in_lidar=owner is not None,
        owner_in_camera=owner is not None,
        time_since_owner_seen=0.0 if owner is not None else 1.0,
        time_since_visual_refresh=0.0,
        uwb_residual_m=0.1,
        uwb_watchdog_alert=False,
        uwb_coarse_bearing_rad=uwb_bearing,
        uwb_coarse_range_m=1.5 if uwb_bearing is not None else None,
        last_seen_owner_pos=last_seen,
    )


class TestScanPlannerExecutor(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = MVConfig()
        self.executor = ScanPlannerExecutor(self.cfg)

    def test_in_place_yaw_pure_rotation(self) -> None:
        robot = RobotState(x=1.0, y=2.0, yaw=0.0)
        self.executor.reset(robot)
        grid = _MockGrid()
        cmd = GoalPoseCmd(
            x_goal=5.0,
            y_goal=5.0,
            yaw_goal=math.pi / 2.0,
            state=FSMState.IN_PLACE_REACQUIRE,
            yaw_mode=YawMode.IN_PLACE_YAW,
        )
        next_r, audit = self.executor.step(robot, cmd, grid, [])
        self.assertAlmostEqual(next_r.x, 1.0, places=6)
        self.assertAlmostEqual(next_r.y, 2.0, places=6)
        self.assertEqual(audit["cmd_vx"], 0.0)
        self.assertEqual(audit["cmd_vy"], 0.0)
        expected_vyaw = min(self.cfg.max_vyaw, self.cfg.kp_yaw * (math.pi / 2.0))
        self.assertAlmostEqual(audit["cmd_vyaw"], expected_vyaw, places=6)
        self.assertAlmostEqual(next_r.yaw, expected_vyaw * self.cfg.dt, places=6)
        self.assertFalse(audit["blind_zone_violation"])

    def test_tangent_freeze_and_turn_when_heading_error_large(self) -> None:
        robot = RobotState(x=0.0, y=0.0, yaw=0.0, vx=0.5, vy=0.0)
        self.executor.reset(robot)
        grid = _MockGrid()
        # Goal directly behind robot -> heading error ~ pi > 0.80 rad
        cmd = GoalPoseCmd(
            x_goal=-3.0,
            y_goal=0.0,
            yaw_goal=math.pi,
            state=FSMState.COUPLED_FOLLOW,
            yaw_mode=YawMode.TANGENT,
        )
        next_r, audit = self.executor.step(robot, cmd, grid, [])
        self.assertTrue(audit["frozen"])
        self.assertEqual(audit["cmd_vx"], 0.0)
        self.assertEqual(audit["cmd_vy"], 0.0)
        self.assertAlmostEqual(next_r.x, 0.0, places=6)
        self.assertAlmostEqual(next_r.y, 0.0, places=6)
        self.assertGreater(abs(audit["cmd_vyaw"]), 0.5)
        self.assertFalse(audit["blind_zone_violation"])

    def test_tangent_never_blind_reverses(self) -> None:
        robot = RobotState(x=0.0, y=0.0, yaw=0.0)
        self.executor.reset(robot)
        grid = _MockGrid()
        # Goal 35 deg to the left: < 0.80 rad so not frozen, moves forward & turns
        cmd = GoalPoseCmd(
            x_goal=2.0,
            y_goal=1.4,
            yaw_goal=0.0,
            state=FSMState.COUPLED_FOLLOW,
            yaw_mode=YawMode.TANGENT,
        )
        for _ in range(35):
            robot, audit = self.executor.step(robot, cmd, grid, [])
            self.assertGreaterEqual(audit["cmd_vx"], 0.0)
            self.assertLessEqual(audit["cmd_vx"], self.cfg.max_vx + 1e-6)
            self.assertLessEqual(abs(audit["cmd_vy"]), self.cfg.max_vy + 1e-6)
            self.assertLessEqual(abs(audit["cmd_vyaw"]), self.cfg.max_vyaw + 1e-6)
            self.assertFalse(audit["blind_zone_violation"])

        self.assertLess(math.hypot(robot.x - 2.0, robot.y - 1.4), 0.25)

    def test_holonomic_detects_blind_zone_reverse(self) -> None:
        # Robot facing +X while goal is directly behind (-X) with yaw_goal=0
        robot = RobotState(x=0.0, y=0.0, yaw=0.0)
        self.executor.reset(robot)
        grid = _MockGrid()
        cmd = GoalPoseCmd(
            x_goal=-3.0,
            y_goal=0.0,
            yaw_goal=0.0,
            state=FSMState.COUPLED_FOLLOW,
            yaw_mode=YawMode.HOLONOMIC,
        )
        saw_blind = False
        for _ in range(15):
            robot, audit = self.executor.step(robot, cmd, grid, [])
            if audit["blind_zone_violation"]:
                saw_blind = True
        self.assertTrue(saw_blind)
        self.assertLess(robot.x, -0.5)

    def test_static_obstacle_and_crowd_avoidance(self) -> None:
        # Place wall and crowd actor directly between robot and goal
        grid = _MockGrid(
            rects=[ObstacleRect(name="pillar_wall", cx=2.5, cy=0.0, hx=0.4, hy=1.1)],
            circles=[ObstacleCircle(name="tree", cx=4.2, cy=1.4, radius=0.4)],
        )
        actors = [
            HumanGroundTruth(track_id=0, x=5.5, y=-1.5, vx=0.0, vy=0.0, heading=0.0, is_owner=True),
            HumanGroundTruth(track_id=1, x=2.5, y=1.8, vx=0.0, vy=0.0, heading=0.0, is_owner=False),
        ]
        robot = RobotState(x=0.0, y=0.0, yaw=0.0)
        self.executor.reset(robot)
        cmd = GoalPoseCmd(
            x_goal=5.0,
            y_goal=0.0,
            yaw_goal=0.0,
            state=FSMState.COUPLED_FOLLOW,
            yaw_mode=YawMode.TANGENT,
        )
        for _ in range(90):
            robot, audit = self.executor.step(robot, cmd, grid, actors)
            self.assertFalse(audit["static_collision"], "Unexpected static collision")
            self.assertFalse(audit["owner_collision"], "Unexpected owner collision")
            self.assertFalse(audit["crowd_collision"], "Unexpected crowd collision")
            self.assertFalse(audit["blind_zone_violation"])
            self.assertGreaterEqual(len(audit["planned_path"]), 2)

        self.assertLess(math.hypot(robot.x - 5.0, robot.y - 0.0), 0.30)

    def test_tight_goal_projects_to_nearest_free_cell(self) -> None:
        grid = _MockGrid(
            circles=[ObstacleCircle(name="post", cx=2.0, cy=0.0, radius=0.40)],
        )
        robot = RobotState(x=0.0, y=0.0, yaw=0.0)
        self.executor.reset(robot)
        # Goal inside the post obstacle
        cmd = GoalPoseCmd(
            x_goal=2.0,
            y_goal=0.0,
            yaw_goal=0.0,
            state=FSMState.COUPLED_FOLLOW,
            yaw_mode=YawMode.TANGENT,
        )
        for _ in range(30):
            robot, audit = self.executor.step(robot, cmd, grid, [])
            self.assertFalse(audit["static_collision"])
            self.assertTrue(audit["goal_projected"])

    def test_step_runtime_under_2ms(self) -> None:
        grid = _MockGrid(
            rects=[
                ObstacleRect(name="w1", cx=2.0, cy=0.3, hx=0.35, hy=1.2),
                ObstacleRect(name="w2", cx=4.0, cy=-0.5, hx=0.35, hy=1.0),
            ],
            circles=[ObstacleCircle(name="c1", cx=3.0, cy=1.6, radius=0.35)],
        )
        actors = [
            HumanGroundTruth(track_id=0, x=5.5, y=0.0, vx=0.0, vy=0.0, heading=0.0, is_owner=True),
            HumanGroundTruth(track_id=1, x=1.2, y=-0.9, vx=0.0, vy=0.0, heading=0.0, is_owner=False),
            HumanGroundTruth(track_id=2, x=3.2, y=-0.8, vx=0.0, vy=0.0, heading=0.0, is_owner=False),
        ]
        robot = RobotState(x=0.0, y=0.0, yaw=0.0)
        self.executor.reset(robot)
        cmd = GoalPoseCmd(
            x_goal=5.0,
            y_goal=0.2,
            yaw_goal=0.0,
            state=FSMState.COUPLED_FOLLOW,
            yaw_mode=YawMode.TANGENT,
        )
        # Warm up map cache
        robot, _ = self.executor.step(robot, cmd, grid, actors)
        t0 = time.perf_counter()
        n_steps = 80
        for _ in range(n_steps):
            robot, _ = self.executor.step(robot, cmd, grid, actors)
        mean_ms = (time.perf_counter() - t0) * 1000.0 / n_steps
        self.assertLess(mean_ms, 2.0, f"Mean step took {mean_ms:.3f} ms (>= 2.0 ms)")


class TestBaselinesAndAblations(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = MVConfig(desired_dist_m=1.50, preferred_side=1)
        self.owner = TrackedPerson(
            track_id=1,
            x=3.0,
            y=2.0,
            vx=1.0,
            vy=0.0,
            heading=0.0,
            omega=0.0,
            in_lidar=True,
            in_camera=True,
            age_since_seen=0.0,
        )
        self.robot = RobotState(x=1.5, y=2.0, yaw=0.0)

    def test_follow_behind_baseline(self) -> None:
        b = FollowBehindBaseline(self.cfg)
        b.reset()
        cmd = b.plan(_make_world(self.robot, self.owner))
        self.assertAlmostEqual(cmd.x_goal, 1.5, places=5)
        self.assertAlmostEqual(cmd.y_goal, 2.0, places=5)
        self.assertAlmostEqual(cmd.yaw_goal, 0.0, places=5)
        self.assertEqual(cmd.yaw_mode, YawMode.TANGENT)

    def test_follow_ahead_baseline(self) -> None:
        b = FollowAheadBaseline(self.cfg)
        b.reset()
        cmd = b.plan(_make_world(self.robot, self.owner))
        self.assertAlmostEqual(cmd.x_goal, 4.5, places=5)
        self.assertAlmostEqual(cmd.y_goal, 2.0, places=5)
        self.assertAlmostEqual(abs(wrap_angle(cmd.yaw_goal - math.pi)), 0.0, places=5)

    def test_fixed_side_setpoint_baseline(self) -> None:
        b = FixedSideSetpointBaseline(self.cfg)
        b.reset()
        cmd = b.plan(_make_world(self.robot, self.owner))
        self.assertAlmostEqual(cmd.x_goal, 3.0, places=5)
        self.assertAlmostEqual(cmd.y_goal, 3.5, places=5)
        self.assertAlmostEqual(cmd.yaw_goal, -math.pi / 2.0, places=5)

    def test_baselines_owner_lost_fallback(self) -> None:
        b = FixedSideSetpointBaseline(self.cfg)
        b.reset()
        cmd = b.plan(_make_world(self.robot, None, uwb_bearing=0.7, last_seen=None))
        self.assertEqual(cmd.yaw_mode, YawMode.IN_PLACE_YAW)
        self.assertAlmostEqual(cmd.yaw_goal, 0.7, places=5)

    def test_make_ablation_configs(self) -> None:
        base = MVConfig(desired_dist_m=1.65, w_crowd=3.1)
        cfgs = make_ablation_configs(base)
        expected_keys = {
            "full_tangent",
            "full_holonomic",
            "ablation_no_yaw_glance",
            "ablation_single_frame_uwb",
            "ablation_no_narrow_reentry",
            "ablation_no_breadcrumb",
            "legacy_strict_tangent",
            "ablation_no_uwb_tether",
            "ablation_no_conformal_uq",
            "ablation_no_env_risk",
        }
        self.assertEqual(set(cfgs.keys()), expected_keys)
        for c in cfgs.values():
            self.assertAlmostEqual(c.desired_dist_m, 1.65)
            self.assertAlmostEqual(c.w_crowd, 3.1)

        self.assertFalse(cfgs["full_tangent"].holonomic_yaw)
        self.assertTrue(cfgs["full_tangent"].use_speed_breathing)
        self.assertTrue(cfgs["full_tangent"].use_uwb_tether_boost)
        self.assertTrue(cfgs["full_tangent"].use_conformal_uq)
        self.assertTrue(cfgs["full_tangent"].use_env_risk_modulation)
        self.assertTrue(cfgs["full_holonomic"].holonomic_yaw)
        self.assertFalse(cfgs["ablation_no_yaw_glance"].enable_active_glance)
        self.assertFalse(cfgs["ablation_no_yaw_glance"].use_closed_form_yaw)
        self.assertFalse(cfgs["ablation_single_frame_uwb"].use_sliding_window_uwb)
        self.assertFalse(cfgs["ablation_no_narrow_reentry"].use_narrow_relaxation_and_reentry)
        self.assertFalse(cfgs["ablation_no_breadcrumb"].use_breadcrumb_recovery)
        self.assertFalse(cfgs["legacy_strict_tangent"].use_speed_breathing)
        self.assertFalse(cfgs["ablation_no_uwb_tether"].use_uwb_tether_boost)
        self.assertFalse(cfgs["ablation_no_conformal_uq"].use_conformal_uq)
        self.assertFalse(cfgs["ablation_no_env_risk"].use_env_risk_modulation)
        # Ensure original base is not mutated
        self.assertTrue(base.enable_active_glance)
        self.assertFalse(base.holonomic_yaw)
        self.assertTrue(base.use_speed_breathing)


if __name__ == "__main__":
    unittest.main()
