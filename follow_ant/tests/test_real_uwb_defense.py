"""Offline replay tests against real As2 2 Hz UWB walk logs and 180-deg PDOA mirror flips."""

from __future__ import annotations

import csv
import math
import pathlib
import sys
import unittest
from typing import List, Tuple

FOLLOW_ANT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(FOLLOW_ANT_ROOT) not in sys.path:
    sys.path.insert(0, str(FOLLOW_ANT_ROOT))

from mv_follow.local_map import ObstacleGrid
from mv_follow.planner import MutualVisibilityPlanner
from mv_follow.sensors import AsymmetricPerception
from mv_follow.types import (
    FSMState,
    MVConfig,
    PedestrianObs,
    RobotState,
    SensorFrame,
    TrackedPerson,
    TrackedWorld,
    UwbReading,
    YawMode,
    wrap_angle,
)


def _load_real_uwb_csv() -> List[Tuple[float, float, float]]:
    csv_path = FOLLOW_ANT_ROOT / "tests" / "data" / "real_uwb_walk_20261208.csv"
    rows: List[Tuple[float, float, float]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append((float(row["t"]), float(row["dist"]), math.radians(float(row["yaw_deg"]))))
    return rows


class TestRealUwbMirrorDefense(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = MVConfig(use_speed_breathing=True, uwb_angle_weight=0.20)
        self.grid = ObstacleGrid(-10.0, 10.0, -10.0, 10.0, resolution=0.10)

    def test_real_79_frame_walk_flags_large_angle_flips_unreliable(self) -> None:
        rows = _load_real_uwb_csv()
        self.assertEqual(len(rows), 79)

        perc = AsymmetricPerception(self.cfg)
        robot = RobotState(x=0.0, y=0.0, yaw=0.0)
        flagged_indices: List[int] = []
        raw_jumps_gt_60: List[int] = []
        prev_b = None

        for idx, (t, dist_m, raw_yaw) in enumerate(rows):
            bearing_r = wrap_angle(self.cfg.uwb_yaw_sign * raw_yaw + self.cfg.uwb_yaw_offset_rad)
            if prev_b is not None and abs(math.degrees(wrap_angle(bearing_r - prev_b))) > 60.0:
                raw_jumps_gt_60.append(idx)
            prev_b = bearing_r

            uwb = UwbReading(
                t_sample=t,
                valid=True,
                distance_m=dist_m,
                bearing_rad=bearing_r,
                raw_yaw_est_rad=raw_yaw,
                is_new_sample=True,
            )
            world = perc.update(SensorFrame(t=t, robot=robot, detections=[], uwb=uwb, local_map=self.grid))
            if not world.uwb_bearing_reliable:
                flagged_indices.append(idx)

        # Every >60 deg PDOA jump in the 79-frame walk must be flagged unreliable
        for jump_idx in raw_jumps_gt_60:
            self.assertIn(jump_idx, flagged_indices, f"Jump at CSV index {jump_idx} was not flagged unreliable")

        # Frames #28-#30 (0-based 27, 28, 29) hold a consecutive 3-frame ~180 deg flip (-68 deg vs +140 deg);
        # index 27 transitions into the flip and index 30 transitions back out.
        self.assertIn(27, flagged_indices)
        self.assertIn(30, flagged_indices)

    def test_blind_coasting_survives_consecutive_180_mirror_flips_via_range_only_ekf(self) -> None:
        perc = AsymmetricPerception(self.cfg)
        robot = RobotState(x=0.0, y=0.0, yaw=0.0)
        true_ang = math.radians(52.0)  # +140 deg raw -> ~+50 deg robot-forward side
        dist0 = 1.35

        # 1. Initialize & converge owner velocity along +x at (x, y) around +52 deg in D455
        for k in range(15):
            t = k * 0.1
            ox = dist0 * math.cos(true_ang) + 0.55 * t
            oy = dist0 * math.sin(true_ang)
            b_true = wrap_angle(math.atan2(oy, ox))
            d_true = math.hypot(ox, oy)
            det = PedestrianObs(
                det_id=0,
                x=ox,
                y=oy,
                range_m=d_true,
                bearing_rad=b_true,
                in_lidar=True,
                in_camera=True,
                appearance_score=0.92,
                torso_heading=0.0,
                gt_track_id=0,
            )
            uwb = UwbReading(
                t_sample=t,
                valid=True,
                distance_m=d_true,
                bearing_rad=b_true,
                is_new_sample=(k % 5 == 0),
            )
            w = perc.update(SensorFrame(t=t, robot=robot, detections=[det], uwb=uwb, local_map=self.grid))
        self.assertTrue(w.owner_locked)

        # 2. Blind coasting for 2.0 s with consecutive 180-deg mirror-flipped UWB bearings every 0.5 s
        for k in range(15, 35):
            t = k * 0.1
            ox_true = dist0 * math.cos(true_ang) + 0.55 * t
            oy_true = dist0 * math.sin(true_ang)
            b_true = wrap_angle(math.atan2(oy_true, ox_true))
            d_true = math.hypot(ox_true, oy_true)
            # Mirror flip bearing onto opposite side (-b_true - ~pi/2 like #28-#30 in real log)
            b_flipped = wrap_angle(b_true + math.pi)
            uwb = UwbReading(
                t_sample=t,
                valid=True,
                distance_m=d_true,
                bearing_rad=b_flipped,
                is_new_sample=(k % 5 == 0),
            )
            w = perc.update(SensorFrame(t=t, robot=robot, detections=[], uwb=uwb, local_map=self.grid))
            if k % 5 == 0:
                self.assertFalse(w.uwb_bearing_reliable)

        self.assertIsNotNone(w.owner)
        pos_err = math.hypot(w.owner.x - ox_true, w.owner.y - oy_true)
        # Must remain near the true walking trajectory (< 0.45 m), NOT dragged into opposite hemisphere (> 2.5 m)
        self.assertLess(pos_err, 0.45)
        self.assertGreater(w.owner.y, 0.5)
        # False angular flip must NOT explode weak-tether excess when range matches
        self.assertLess(w.uwb_tether_excess_m, 0.25)

    def test_planner_ignores_unreliable_mirror_flipped_uwb_during_reacquire(self) -> None:
        planner = MutualVisibilityPlanner(self.cfg)
        # Set _last_seen_edge_sign = +1 (left), then lose owner
        robot = RobotState(x=0.0, y=0.0, yaw=0.0)
        owner = TrackedPerson(1, 0.2, 1.5, 0.5, 0.0, 0.0, 0.0, True, False, 0.0)
        planner.plan(
            TrackedWorld(
                t=0.0,
                robot=robot,
                owner=owner,
                owner_locked=True,
                owner_in_lidar=True,
                owner_in_camera=False,
                time_since_owner_seen=0.0,
                time_since_visual_refresh=1.0,
                uwb_residual_m=0.1,
                uwb_watchdog_alert=False,
                uwb_coarse_bearing_rad=1.4,
                uwb_coarse_range_m=1.5,
                last_seen_owner_pos=(0.2, 1.5),
                last_seen_edge_sign=1.0,
                uwb_bearing_reliable=True,
            )
        )

        # Lost owner + mirror-flipped UWB pointing to the RIGHT (-2.2 rad) flagged unreliable
        cmd = planner.plan(
            TrackedWorld(
                t=0.5,
                robot=robot,
                owner=None,
                owner_locked=False,
                owner_in_lidar=False,
                owner_in_camera=False,
                time_since_owner_seen=8.0,
                time_since_visual_refresh=8.0,
                uwb_residual_m=0.0,
                uwb_watchdog_alert=False,
                uwb_coarse_bearing_rad=-2.2,
                uwb_coarse_range_m=1.6,
                last_seen_owner_pos=(0.2, 1.5),
                last_seen_edge_sign=1.0,
                uwb_bearing_reliable=False,
            )
        )
        self.assertEqual(cmd.state, FSMState.IN_PLACE_REACQUIRE)
        self.assertEqual(cmd.yaw_mode, YawMode.IN_PLACE_YAW)
        # Should turn LEFT (+0.85 rad toward last_seen_edge_sign=+1), NOT right toward -2.2 rad
        self.assertGreater(cmd.yaw_goal, 0.0)


if __name__ == "__main__":
    unittest.main()
