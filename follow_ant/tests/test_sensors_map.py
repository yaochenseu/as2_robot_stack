"""Unit tests for mv_follow.local_map and mv_follow.sensors."""

from __future__ import annotations

import copy
import math
import pathlib
import sys
import unittest

import numpy as np

FOLLOW_ANT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(FOLLOW_ANT_ROOT) not in sys.path:
    sys.path.insert(0, str(FOLLOW_ANT_ROOT))

from mv_follow.local_map import (
    ObstacleGrid,
    OutdoorScenario,
    _causal_headings_and_velocities,
    build_outdoor_scenarios,
    load_sit_outdoor_scenarios,
)
from mv_follow.sensors import AsymmetricPerception, SensorSimulator
from mv_follow.types import (
    HumanGroundTruth,
    MVConfig,
    ObstacleCircle,
    ObstacleRect,
    PedestrianObs,
    RobotState,
    SensorFrame,
    UwbReading,
    wrap_angle,
)


class TestObstacleGrid(unittest.TestCase):
    def test_rect_yaw_circle_and_queries(self) -> None:
        rect = ObstacleRect("angled_wall", cx=2.0, cy=2.0, hx=1.0, hy=0.2, yaw=math.radians(45.0))
        circ = ObstacleCircle("tree", cx=-2.0, cy=-1.0, radius=0.5)
        grid = ObstacleGrid(-5.0, 5.0, -5.0, 5.0, resolution=0.10, rects=[rect], circles=[circ])

        self.assertEqual(grid.occ.shape, (grid.height, grid.width))
        self.assertTrue(grid.in_bounds(0.0, 0.0))
        self.assertFalse(grid.in_bounds(10.0, 0.0))
        self.assertEqual(grid.clearance(10.0, 0.0), 0.0)

        # Center of rotated rect & point along rotated +X axis (at 45 deg, d=0.7m) must be occupied
        self.assertTrue(grid.is_occupied(2.0, 2.0))
        px = 2.0 + 0.7 * math.cos(math.radians(45.0))
        py = 2.0 + 0.7 * math.sin(math.radians(45.0))
        self.assertTrue(grid.is_occupied(px, py))
        # Point perpendicular to rotated rect at 0.6 m away should be free
        qx = 2.0 - 0.6 * math.sin(math.radians(45.0))
        qy = 2.0 + 0.6 * math.cos(math.radians(45.0))
        self.assertFalse(grid.is_occupied(qx, qy))
        self.assertGreater(grid.clearance(qx, qy), 0.25)

        # Circle check
        self.assertTrue(grid.is_occupied(-2.0, -1.0))
        self.assertTrue(grid.is_occupied(-1.3, -1.0, margin=0.35))
        self.assertFalse(grid.is_occupied(-1.0, -1.0, margin=0.35))

        # LOS check across rotated wall vs clear space
        self.assertFalse(grid.line_of_sight(1.0, 3.0, 3.0, 1.0))
        self.assertTrue(grid.line_of_sight(-4.0, 3.0, 0.0, 3.0))

    def test_corridor_widths_and_twin_cylinder(self) -> None:
        rects = [
            ObstacleRect("w_top", cx=5.0, cy=1.125, hx=3.0, hy=0.40),
            ObstacleRect("w_bot", cx=5.0, cy=-1.125, hx=3.0, hy=0.40),
        ]
        grid = ObstacleGrid(0.0, 10.0, -5.0, 5.0, resolution=0.10, rects=rects)

        wl, wr = grid.corridor_widths(5.0, 0.0, heading=0.0, max_probe=4.0)
        self.assertAlmostEqual(wl, 0.75, delta=0.12)
        self.assertAlmostEqual(wr, 0.75, delta=0.12)
        self.assertLess(wl + wr, 1.65)

        w_tot, min_l, min_r = grid.min_corridor_width_ahead(
            [(1.0, 0.0, 0.0), (5.0, 0.0, 0.0), (9.0, 0.0, 0.0)], max_probe=4.0
        )
        self.assertLess(w_tot, 1.65)
        self.assertAlmostEqual(min_l, wl, delta=0.05)
        self.assertAlmostEqual(min_r, wr, delta=0.05)

        # Twin cylinder aligned with X fits in 1.45 m corridor at y=0; rotated 90 deg near wall collides
        self.assertFalse(grid.twin_cylinder_collision(5.0, 0.0, yaw=0.0))
        self.assertTrue(grid.twin_cylinder_collision(5.0, 0.35, yaw=math.pi / 2.0))


class TestOutdoorScenariosAndSiT(unittest.TestCase):
    def test_ten_outdoor_scenarios_validity(self) -> None:
        scens = build_outdoor_scenarios(dt=0.1)
        expected = {
            "open_plaza_turns",
            "narrow_corridor_reentry",
            "corner_occlusion",
            "crowd_crossing",
            "comprehensive_outdoor",
            "junction_sudden_stop",
            "u_turn_reversal",
            "slalom_park_trees",
            "crossroad_crowd_plaza",
            "curbside_bottleneck_zigzag",
        }
        self.assertEqual(set(scens.keys()), expected)

        cfg = MVConfig()
        sim = SensorSimulator(cfg, seed=7)

        for name, sc in scens.items():
            self.assertIsInstance(sc, OutdoorScenario)
            self.assertGreater(len(sc.frames), 200)
            self.assertFalse(sc.grid.twin_cylinder_collision(sc.init_robot.x, sc.init_robot.y, sc.init_robot.yaw))

            # Check actors have zero static collisions and reasonable speeds
            for fi, actors in enumerate(sc.frames):
                for a in actors:
                    self.assertFalse(
                        sc.grid.is_occupied(a.x, a.y, margin=0.25),
                        f"{name} frame {fi} actor {a.track_id} collides with static obstacle",
                    )
                    spd = math.hypot(a.vx, a.vy)
                    self.assertLessEqual(spd, 1.05)

            # Frame 0 visual initialization must succeed
            sim.reset(seed=7)
            f0 = sim.sense(0.0, sc.init_robot, sc.frames[0], sc.grid)
            owner_dets = [d for d in f0.detections if d.gt_track_id == 0]
            self.assertEqual(len(owner_dets), 1, f"{name}: owner not detected at frame 0")
            self.assertTrue(owner_dets[0].in_camera, f"{name}: owner not in D455 at frame 0")

        # Verify narrow corridor width < 1.65 m
        nc = scens["narrow_corridor_reentry"]
        wl, wr = nc.grid.corridor_widths(10.5, 0.0, 0.0)
        self.assertLess(wl + wr, 1.65)
        wl_open, wr_open = nc.grid.corridor_widths(2.0, 0.0, 0.0)
        self.assertGreater(wl_open + wr_open, 4.0)

        # Verify crowd_crossing has 5 distractors and a <= 0.90m shoulder pass
        cc = scens["crowd_crossing"]
        self.assertEqual(len(cc.frames[0]), 6)
        min_dist = min(
            math.hypot(a.x - f[0].x, a.y - f[0].y)
            for f in cc.frames
            for a in f[1:]
        )
        self.assertLessEqual(min_dist, 0.90)
        self.assertGreaterEqual(min_dist, 0.56)

        # Verify corner_occlusion breaks static LOS after the corner turn
        co = scens["corner_occlusion"]
        last_ow = co.frames[-1][0]
        self.assertFalse(co.grid.line_of_sight(8.5, 0.35, last_ow.x, last_ow.y))

        # Verify junction_sudden_stop geometry, clearance >= 0.45 m, T-junction expansion, stop & +90 deg turn
        js = scens["junction_sudden_stop"]
        for fi, actors in enumerate(js.frames):
            for a in actors:
                self.assertGreaterEqual(
                    js.grid.clearance(a.x, a.y),
                    0.45,
                    f"junction_sudden_stop frame {fi} clearance < 0.45 m",
                )
        wl_app, wr_app = js.grid.corridor_widths(5.0, 0.0, 0.0)
        self.assertGreaterEqual(wl_app + wr_app, 3.0)
        self.assertLessEqual(wl_app + wr_app, 3.8)
        wl_curr, _ = js.grid.corridor_widths(9.5, 0.0, 0.0)
        wl_ahead, _ = js.grid.corridor_widths(12.0, 0.0, 0.0)
        self.assertGreaterEqual(wl_ahead - wl_curr, 1.5)

        speeds = [math.hypot(f[0].vx, f[0].vy) for f in js.frames]
        # Mid-trajectory 0.0 m/s stop segment (frames 65..94) followed by resumed walking
        self.assertTrue(all(s == 0.0 for s in speeds[65:95]))
        self.assertGreater(speeds[30], 0.7)
        self.assertGreater(speeds[120], 0.7)
        # +90 deg turn into north branch (+Y)
        self.assertAlmostEqual(js.frames[220][0].heading, math.pi / 2.0, delta=0.15)

        # Verify scenarios 7-10 clearance >= 0.45 m and scenario-specific geometric/kinematic properties
        for name7_10 in (
            "u_turn_reversal",
            "slalom_park_trees",
            "crossroad_crowd_plaza",
            "curbside_bottleneck_zigzag",
        ):
            sc_n = scens[name7_10]
            for fi, actors in enumerate(sc_n.frames):
                for a in actors:
                    self.assertGreaterEqual(
                        sc_n.grid.clearance(a.x, a.y),
                        0.45,
                        f"{name7_10} frame {fi} actor {a.track_id} clearance < 0.45 m",
                    )

        # 7. u_turn_reversal: 180-deg reversal from +X (0 rad) to -X (pi rad)
        ut = scens["u_turn_reversal"]
        self.assertAlmostEqual(ut.frames[30][0].heading, 0.0, delta=0.05)
        self.assertLess(abs(wrap_angle(ut.frames[150][0].heading - math.pi)), 0.15)

        # 8. slalom_park_trees: variable walking speeds (<= 0.65 and >= 0.95 m/s) & S-curve excursion
        sl = scens["slalom_park_trees"]
        sl_speeds = [math.hypot(f[0].vx, f[0].vy) for f in sl.frames]
        self.assertLessEqual(min(sl_speeds), 0.65)
        self.assertGreaterEqual(max(sl_speeds), 0.95)
        self.assertGreater(max(f[0].y for f in sl.frames), 3.5)

        # 9. crossroad_crowd_plaza: 6 distractors (7 actors total) & 4-way corridor expansion
        xp = scens["crossroad_crowd_plaza"]
        self.assertEqual(len(xp.frames[0]), 7)
        wl_xp_app, wr_xp_app = xp.grid.corridor_widths(4.0, 0.0, 0.0)
        self.assertGreaterEqual(wl_xp_app + wr_xp_app, 4.2)
        self.assertLessEqual(wl_xp_app + wr_xp_app, 5.0)
        wl_xp_junc, wr_xp_junc = xp.grid.corridor_widths(11.0, 0.0, 0.0)
        self.assertGreaterEqual(wl_xp_junc - wl_xp_app, 1.5)
        self.assertGreaterEqual(wr_xp_junc - wr_xp_app, 1.5)

        # 10. curbside_bottleneck_zigzag: two narrow bottlenecks < 1.65 m separated by wide pocket > 3.5 m
        cb = scens["curbside_bottleneck_zigzag"]
        wl_b1, wr_b1 = cb.grid.corridor_widths(9.0, 0.30, 0.0)
        wl_mid, wr_mid = cb.grid.corridor_widths(14.5, 0.30, 0.0)
        wl_b2, wr_b2 = cb.grid.corridor_widths(19.75, 0.30, 0.0)
        self.assertLess(wl_b1 + wr_b1, 1.65)
        self.assertGreater(wl_mid + wr_mid, 3.5)
        self.assertLess(wl_b2 + wr_b2, 1.65)

    def test_sit_loader_causal(self) -> None:
        sit_scens = load_sit_outdoor_scenarios(max_tracks=3)
        self.assertGreaterEqual(len(sit_scens), 1)
        for sc in sit_scens:
            self.assertGreaterEqual(len(sc.frames), 40)
            for f in sc.frames:
                self.assertTrue(f[0].is_owner)
                self.assertTrue(math.isfinite(f[0].heading))

        # Strict causality test: altering future positions cannot alter past causal headings
        arr = np.array([[i, 0.1 * i, 0.0, 0.0] for i in range(10)], dtype=float)
        arr_mod = arr.copy()
        arr_mod[7:, 2] += 5.0
        h1, v1 = _causal_headings_and_velocities(arr, dt=0.1)
        h2, v2 = _causal_headings_and_velocities(arr_mod, dt=0.1)
        np.testing.assert_allclose(h1[:7], h2[:7], equal_nan=True)
        np.testing.assert_allclose(v1[:7], v2[:7])


class TestSensorAndPerception(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = MVConfig()
        self.grid = ObstacleGrid(-10.0, 10.0, -10.0, 10.0, resolution=0.10)

    def test_sensor_fovs_occlusion_and_uwb_timing(self) -> None:
        sim = SensorSimulator(self.cfg, seed=123)
        robot = RobotState(x=0.0, y=0.0, yaw=0.0)
        actors = [
            HumanGroundTruth(track_id=0, x=2.0, y=0.0, vx=0.0, vy=0.0, heading=math.pi, is_owner=True, torso_heading=1.2),
            # Inside Hesai (+65 deg) but outside D455 (±43.0 deg)
            HumanGroundTruth(track_id=1, x=0.283 + 2.0 * math.cos(math.radians(65.0)), y=2.0 * math.sin(math.radians(65.0)), vx=0.0, vy=0.0, heading=0.0),
            # Directly behind owner (occluded by owner cylinder radius 0.25)
            HumanGroundTruth(track_id=2, x=4.0, y=0.0, vx=0.0, vy=0.0, heading=0.0),
            # Behind robot (outside ±95 deg)
            HumanGroundTruth(track_id=3, x=-2.0, y=0.0, vx=0.0, vy=0.0, heading=0.0),
        ]

        f0 = sim.sense(0.0, robot, actors, self.grid)
        by_gt = {d.gt_track_id: d for d in f0.detections}
        self.assertIn(0, by_gt)
        self.assertIn(1, by_gt)
        self.assertNotIn(2, by_gt)  # crowd cylinder occluded
        self.assertNotIn(3, by_gt)  # rear blind zone

        self.assertTrue(by_gt[0].in_lidar)
        self.assertTrue(by_gt[0].in_camera)
        self.assertGreaterEqual(by_gt[0].appearance_score, 0.55)
        self.assertIsNotNone(by_gt[0].torso_heading)

        self.assertTrue(by_gt[1].in_lidar)
        self.assertFalse(by_gt[1].in_camera)
        self.assertEqual(by_gt[1].appearance_score, 0.0)
        self.assertIsNone(by_gt[1].torso_heading)

        # det_ids must be 0..N-1
        self.assertEqual(sorted(d.det_id for d in f0.detections), list(range(len(f0.detections))))

        # UWB 2 Hz sample-and-hold check + raw_yaw_est convention
        self.assertTrue(f0.uwb.is_new_sample)
        self.assertAlmostEqual(
            f0.uwb.raw_yaw_est_rad,
            wrap_angle(f0.uwb.bearing_rad + 0.5 * math.pi),
            places=6,
        )
        f1 = sim.sense(0.1, robot, actors, self.grid)
        self.assertFalse(f1.uwb.is_new_sample)
        self.assertEqual(f1.uwb.t_sample, 0.0)
        f5 = sim.sense(0.5, robot, actors, self.grid)
        self.assertTrue(f5.uwb.is_new_sample)
        self.assertAlmostEqual(f5.uwb.t_sample, 0.5, places=6)

        # Test 2-arg and 3-arg external_los_fn
        f_ext2 = sim.sense(0.6, robot, actors, self.grid, external_los_fn=lambda o, p: p[0] < 1.5)
        self.assertNotIn(0, {d.gt_track_id for d in f_ext2.detections})
        f_ext3 = sim.sense(0.7, robot, actors, self.grid, external_los_fn=lambda o, p, is_ow: not is_ow)
        self.assertNotIn(0, {d.gt_track_id for d in f_ext3.detections})
        self.assertIn(1, {d.gt_track_id for d in f_ext3.detections})

    def test_perception_visual_init_lidar_handoff_and_no_gt_leakage(self) -> None:
        sim_a = SensorSimulator(self.cfg, seed=11)
        sim_b = SensorSimulator(self.cfg, seed=11)
        perc_a = AsymmetricPerception(self.cfg)
        perc_b = AsymmetricPerception(self.cfg)

        robot = RobotState(x=0.0, y=0.0, yaw=0.0)
        # Owner starts in front (camera) then moves smoothly along arc to 65 deg side (LiDAR-only)
        for step in range(30):
            t = step * 0.1
            if step < 6:
                ang = 0.0
            elif step < 16:
                ang = math.radians(65.0) * ((step - 5) / 10.0)
            else:
                ang = math.radians(65.0)
            ow = HumanGroundTruth(
                track_id=42,
                x=0.283 + 1.8 * math.cos(ang),
                y=1.8 * math.sin(ang),
                vx=0.0,
                vy=0.0,
                heading=0.5,
                is_owner=True,
                torso_heading=0.5,
            )
            dist_actor = HumanGroundTruth(
                track_id=99,
                x=3.5,
                y=-0.6,
                vx=0.0,
                vy=0.5,
                heading=math.pi / 2,
                is_owner=False,
            )
            fa = sim_a.sense(t, robot, [ow, dist_actor], self.grid)
            fb = copy.deepcopy(sim_b.sense(t, robot, [ow, dist_actor], self.grid))
            for d in fb.detections:
                d.gt_track_id = -1  # wipe GT ID completely

            wa = perc_a.update(fa)
            wb = perc_b.update(fb)

            self.assertTrue(wa.owner_locked)
            self.assertEqual(wa.owner.track_id, wb.owner.track_id)
            self.assertAlmostEqual(wa.owner.x, wb.owner.x, places=6)
            self.assertAlmostEqual(wa.owner.y, wb.owner.y, places=6)
            self.assertEqual(wa.owner.gt_track_id, 42)
            self.assertEqual(wb.owner.gt_track_id, -1)

            if step >= 16:
                self.assertTrue(wa.owner_in_lidar)
                self.assertFalse(wa.owner_in_camera)

    def test_uwb_sliding_window_and_watchdog(self) -> None:
        perc = AsymmetricPerception(self.cfg)
        robot = RobotState(x=0.0, y=0.0, yaw=0.0)
        sim = SensorSimulator(self.cfg, seed=5)

        # Step 1: Initialize owner cleanly via camera at (1.8, 0.0)
        ow = HumanGroundTruth(0, 1.8, 0.0, 0.0, 0.0, 0.0, is_owner=True, torso_heading=0.0)
        f0 = sim.sense(0.0, robot, [ow], self.grid)
        w0 = perc.update(f0)
        self.assertTrue(w0.owner_locked)

        # Feed 1 single outlier UWB spike at t=0.5..0.9, then normal UWB at t=1.0..1.9: watchdog MUST stay False
        for k in range(1, 20):
            t = k * 0.1
            is_new = (k % 5 == 0)
            t_s = (k // 5) * 0.5
            uwb_d = 4.5 if (5 <= k < 10) else 1.8
            frame = SensorFrame(
                t=t,
                robot=robot,
                detections=sim.sense(t, robot, [ow], self.grid).detections,
                uwb=UwbReading(t_sample=t_s, valid=True, distance_m=uwb_d, bearing_rad=0.0, is_new_sample=is_new),
                local_map=self.grid,
            )
            w = perc.update(frame)
            self.assertFalse(w.uwb_watchdog_alert)

        # Now feed continuously diverging UWB (> 0.85 m error) starting at t=2.0 for >= 2.5 s -> watchdog MUST fire
        triggered = False
        for k in range(20, 52):
            t = k * 0.1
            is_new = (k % 5 == 0)
            t_s = (k // 5) * 0.5
            frame = SensorFrame(
                t=t,
                robot=robot,
                detections=sim.sense(t, robot, [ow], self.grid).detections,
                uwb=UwbReading(t_sample=t_s, valid=True, distance_m=4.0, bearing_rad=0.0, is_new_sample=is_new),
                local_map=self.grid,
            )
            w = perc.update(frame)
            if w.uwb_watchdog_alert:
                triggered = True
                # Verify it did not trigger before 2.5 s of continuous exceedance
                self.assertGreaterEqual(t - 2.0, self.cfg.uwb_watchdog_duration_s - 1e-6)
        self.assertTrue(triggered)

    def test_uwb_sliding_window_disambiguates_lidar_only_tracks(self) -> None:
        cfg_sw = MVConfig(use_sliding_window_uwb=True)
        cfg_sf = MVConfig(use_sliding_window_uwb=False)
        perc_sw = AsymmetricPerception(cfg_sw)
        perc_sf = AsymmetricPerception(cfg_sf)
        sim_sw = SensorSimulator(cfg_sw, seed=31)
        sim_sf = SensorSimulator(cfg_sf, seed=31)
        robot = RobotState(x=0.0, y=0.0, yaw=0.0)

        # Two pedestrians in Hesai LiDAR-only (±60 deg left/right), outside D455 camera
        for k in range(25):
            t = k * 0.1
            ow = HumanGroundTruth(10, 0.283 + (1.5 + 0.05 * k) * math.cos(math.radians(60.0)), (1.5 + 0.05 * k) * math.sin(math.radians(60.0)), 0.25, 0.43, math.radians(60.0), is_owner=True)
            dist_p = HumanGroundTruth(20, 0.283 + (3.2 - 0.04 * k) * math.cos(math.radians(-60.0)), (3.2 - 0.04 * k) * math.sin(math.radians(-60.0)), -0.2, 0.35, math.radians(-60.0), is_owner=False)
            f_sw = sim_sw.sense(t, robot, [ow, dist_p], self.grid)
            f_sf = sim_sf.sense(t, robot, [ow, dist_p], self.grid)
            # Inject a single multipath UWB spike pointing at distractor at t=2.0s
            if k == 20:
                dx_d, dy_d = dist_p.x - robot.x, dist_p.y - robot.y
                bad_uwb = UwbReading(t_sample=2.0, valid=True, distance_m=math.hypot(dx_d, dy_d), bearing_rad=wrap_angle(math.atan2(dy_d, dx_d) - robot.yaw), is_new_sample=True, is_outlier=True)
                f_sw.uwb = bad_uwb
                f_sf.uwb = bad_uwb
            w_sw = perc_sw.update(f_sw)
            w_sf = perc_sf.update(f_sf)

        self.assertTrue(w_sw.owner_locked)
        self.assertEqual(w_sw.owner.gt_track_id, 10)
        # Single-frame mode jumped to distractor on the t=2.0s outlier
        self.assertTrue(w_sf.owner_locked)
        self.assertEqual(w_sf.owner.gt_track_id, 20)

    def test_stationary_torso_heading_fusion(self) -> None:
        perc = AsymmetricPerception(self.cfg)
        sim = SensorSimulator(self.cfg, seed=21)
        robot = RobotState(x=0.0, y=0.0, yaw=0.0)
        target_torso = math.radians(70.0)
        for k in range(12):
            ow = HumanGroundTruth(0, 1.8, 0.0, 0.0, 0.0, target_torso, is_owner=True, torso_heading=target_torso)
            frame = sim.sense(k * 0.1, robot, [ow], self.grid)
            w = perc.update(frame)
        self.assertTrue(w.owner_locked)
        self.assertLess(abs(wrap_angle(w.owner.heading - target_torso)), math.radians(15.0))

    def test_inertial_owner_coasting_and_reobs_innovation(self) -> None:
        cfg_v2 = MVConfig(use_speed_breathing=True)
        perc_v2 = AsymmetricPerception(cfg_v2)
        cfg_v1 = MVConfig(use_speed_breathing=False)
        perc_v1 = AsymmetricPerception(cfg_v1)

        robot = RobotState(x=0.0, y=0.0, yaw=0.0)
        vx_true = 1.0

        # 1. Establish steady owner velocity (1.0 m/s along +x) in camera for 15 frames (t=0.0..1.4s)
        for k in range(15):
            t = k * 0.1
            ow_x = 1.5 + vx_true * t
            det = PedestrianObs(
                det_id=0,
                x=ow_x,
                y=0.0,
                range_m=ow_x,
                bearing_rad=0.0,
                in_lidar=True,
                in_camera=True,
                appearance_score=0.90,
                torso_heading=0.0,
                gt_track_id=1,
            )
            uwb = UwbReading(
                t_sample=t,
                valid=True,
                distance_m=ow_x,
                bearing_rad=0.0,
                is_new_sample=(k % 5 == 0),
            )
            frame = SensorFrame(t=t, robot=robot, detections=[det], uwb=uwb, local_map=self.grid)
            w2 = perc_v2.update(frame)
            w1 = perc_v1.update(frame)

        self.assertTrue(w2.owner_locked)
        self.assertIsNone(w2.reobs_innovation_m)
        init_track_id = w2.owner.track_id
        self.assertGreater(w2.owner.vx, 0.85)

        # 2. Blind window for 2.2 s (22 frames, t=1.5..3.6s): v2 keeps owner locked & ~constant vx, v1 prunes after 1.5s
        for k in range(15, 37):
            t = k * 0.1
            ow_x = 1.5 + vx_true * t
            uwb = UwbReading(
                t_sample=t,
                valid=True,
                distance_m=ow_x,
                bearing_rad=0.0,
                is_new_sample=(k % 5 == 0),
            )
            frame = SensorFrame(t=t, robot=robot, detections=[], uwb=uwb, local_map=self.grid)
            w2 = perc_v2.update(frame)
            w1 = perc_v1.update(frame)
            self.assertTrue(w2.owner_locked)
            self.assertEqual(w2.owner.track_id, init_track_id)

        self.assertFalse(w1.owner_locked)
        self.assertAlmostEqual(w2.time_since_owner_seen, 2.2, places=5)
        self.assertGreater(w2.owner.vx, 0.80)

        # 3. Re-observation at t=3.7s with a 0.65 m lateral turn offset: clean re-association + accurate innovation
        t_reobs = 3.7
        pred_x = w2.owner.x + w2.owner.vx * 0.1
        pred_y = w2.owner.y + w2.owner.vy * 0.1
        lateral_shift = 0.65
        det_reobs = PedestrianObs(
            det_id=0,
            x=pred_x,
            y=pred_y + lateral_shift,
            range_m=math.hypot(pred_x, pred_y + lateral_shift),
            bearing_rad=math.atan2(pred_y + lateral_shift, pred_x),
            in_lidar=True,
            in_camera=False,
            appearance_score=0.0,
            gt_track_id=1,
        )
        frame_reobs = SensorFrame(
            t=t_reobs,
            robot=robot,
            detections=[det_reobs],
            uwb=UwbReading(t_sample=3.5, valid=True, distance_m=pred_x, bearing_rad=0.0, is_new_sample=False),
            local_map=self.grid,
        )
        w_reobs = perc_v2.update(frame_reobs)
        self.assertTrue(w_reobs.owner_locked)
        self.assertEqual(w_reobs.owner.track_id, init_track_id)
        self.assertIsNotNone(w_reobs.reobs_innovation_m)
        self.assertAlmostEqual(w_reobs.reobs_innovation_m, lateral_shift, places=4)
        self.assertAlmostEqual(w_reobs.reobs_prev_blind_s, 2.3, places=4)

    def test_uwb_tether_excess_and_two_frame_history(self) -> None:
        cfg = MVConfig(use_speed_breathing=True)
        perc = AsymmetricPerception(cfg)
        robot = RobotState(x=0.0, y=0.0, yaw=0.0)

        # Initialize owner at (2.0, 0.0) while visible -> tether excess must remain 0.0
        for k in range(5):
            t = k * 0.1
            det = PedestrianObs(0, 2.0, 0.0, 2.0, 0.0, True, True, 0.90, 0.0, gt_track_id=1)
            uwb = UwbReading(t_sample=0.0, valid=True, distance_m=2.0, bearing_rad=0.0, is_new_sample=(k == 0))
            w = perc.update(SensorFrame(t=t, robot=robot, detections=[det], uwb=uwb, local_map=self.grid))
            self.assertEqual(w.uwb_tether_excess_m, 0.0)
            self.assertEqual(w.uwb_prev_tether_excess_m, 0.0)

        # Blind window starts at t=0.5s with a single 2 Hz multipath outlier (distance=4.5m -> excess > 0)
        w_out = perc.update(
            SensorFrame(
                t=0.5,
                robot=robot,
                detections=[],
                uwb=UwbReading(t_sample=0.5, valid=True, distance_m=4.5, bearing_rad=0.0, is_new_sample=True),
                local_map=self.grid,
            )
        )
        self.assertGreater(w_out.uwb_tether_excess_m, 1.5)
        self.assertEqual(w_out.uwb_prev_tether_excess_m, 0.0)

        # Hold ticks (is_new_sample=False) must NOT shift prev/curr
        w_hold = perc.update(
            SensorFrame(
                t=0.6,
                robot=robot,
                detections=[],
                uwb=UwbReading(t_sample=0.5, valid=True, distance_m=4.5, bearing_rad=0.0, is_new_sample=False),
                local_map=self.grid,
            )
        )
        self.assertEqual(w_hold.uwb_tether_excess_m, w_out.uwb_tether_excess_m)
        self.assertEqual(w_hold.uwb_prev_tether_excess_m, 0.0)

        # Next 2 Hz sample at t=1.0s returns to nominal (2.0 m) -> curr=0.0, prev=outlier_excess
        w_norm = perc.update(
            SensorFrame(
                t=1.0,
                robot=robot,
                detections=[],
                uwb=UwbReading(t_sample=1.0, valid=True, distance_m=2.0, bearing_rad=0.0, is_new_sample=True),
                local_map=self.grid,
            )
        )
        self.assertEqual(w_norm.uwb_tether_excess_m, 0.0)
        self.assertGreater(w_norm.uwb_prev_tether_excess_m, 1.5)

        # Two consecutive 2 Hz samples with real stop/deviation at t=1.5s and t=2.0s -> both curr & prev > 0
        perc.update(
            SensorFrame(
                t=1.5,
                robot=robot,
                detections=[],
                uwb=UwbReading(t_sample=1.5, valid=True, distance_m=4.0, bearing_rad=0.0, is_new_sample=True),
                local_map=self.grid,
            )
        )
        w_two = perc.update(
            SensorFrame(
                t=2.0,
                robot=robot,
                detections=[],
                uwb=UwbReading(t_sample=2.0, valid=True, distance_m=4.0, bearing_rad=0.0, is_new_sample=True),
                local_map=self.grid,
            )
        )
        self.assertGreater(w_two.uwb_tether_excess_m, 1.0)
        self.assertGreater(w_two.uwb_prev_tether_excess_m, 1.0)

        # Returning to direct observation resets both tether excess values to 0.0
        det_back = PedestrianObs(0, 2.0, 0.0, 2.0, 0.0, True, False, 0.0, None, gt_track_id=1)
        w_back = perc.update(
            SensorFrame(
                t=2.1,
                robot=robot,
                detections=[det_back],
                uwb=UwbReading(t_sample=2.0, valid=True, distance_m=4.0, bearing_rad=0.0, is_new_sample=False),
                local_map=self.grid,
            )
        )
        self.assertEqual(w_back.uwb_tether_excess_m, 0.0)
        self.assertEqual(w_back.uwb_prev_tether_excess_m, 0.0)

    def test_d455_wider_fov_and_huber_uwb_ekf_coasting(self) -> None:
        # (a) D455 (±43.0 deg RGB) detects +39 deg (wider than old D435i ±34.3 deg) and rejects +60 deg
        sim = SensorSimulator(self.cfg, seed=17)
        robot = RobotState(x=0.0, y=0.0, yaw=0.0)
        cam_ox = self.cfg.cam_pos_body[0]
        actors = [
            HumanGroundTruth(
                track_id=0,
                x=cam_ox + 2.0 * math.cos(math.radians(39.0)),
                y=2.0 * math.sin(math.radians(39.0)),
                vx=0.0,
                vy=0.0,
                heading=0.0,
                is_owner=True,
                torso_heading=0.0,
            ),
            HumanGroundTruth(
                track_id=1,
                x=cam_ox + 2.0 * math.cos(math.radians(60.0)),
                y=2.0 * math.sin(math.radians(60.0)),
                vx=0.0,
                vy=0.0,
                heading=0.0,
                is_owner=False,
            ),
        ]
        f0 = sim.sense(0.0, robot, actors, self.grid)
        by_gt = {d.gt_track_id: d for d in f0.detections}
        self.assertTrue(by_gt[0].in_camera)
        self.assertTrue(by_gt[1].in_lidar)
        self.assertFalse(by_gt[1].in_camera)

        # (b) Huber-gated 2 Hz UWB EKF coasting pulls unseen turning owner toward UWB while rejecting 3.5 m spike
        perc = AsymmetricPerception(MVConfig(use_speed_breathing=True))
        perc_no_uwb = AsymmetricPerception(MVConfig(use_speed_breathing=True))
        for k in range(10):
            t = k * 0.1
            ow_x = 1.4 + 1.0 * t
            det = PedestrianObs(0, ow_x, 0.0, ow_x, 0.0, True, True, 0.92, 0.0, gt_track_id=1)
            uwb = UwbReading(t_sample=t, valid=True, distance_m=ow_x, bearing_rad=0.0, is_new_sample=(k % 5 == 0))
            w = perc.update(SensorFrame(t=t, robot=robot, detections=[det], uwb=uwb, local_map=self.grid))
            perc_no_uwb.update(SensorFrame(t=t, robot=robot, detections=[det], uwb=UwbReading(t_sample=t, valid=False, distance_m=0.0, bearing_rad=0.0), local_map=self.grid))
        self.assertTrue(w.owner_locked)

        # Unseen owner turns left (+y); 2 Hz UWB samples pull coasting track toward +y vs pure inertial coasting
        for k in range(10, 36):
            t = k * 0.1
            true_x = 2.4 + 0.4 * (t - 1.0)
            true_y = 0.85 * (t - 1.0)
            uwb = UwbReading(
                t_sample=t,
                valid=True,
                distance_m=math.hypot(true_x, true_y),
                bearing_rad=math.atan2(true_y, true_x),
                is_new_sample=(k % 5 == 0),
            )
            w = perc.update(SensorFrame(t=t, robot=robot, detections=[], uwb=uwb, local_map=self.grid))
            w_no_uwb = perc_no_uwb.update(
                SensorFrame(
                    t=t,
                    robot=robot,
                    detections=[],
                    uwb=UwbReading(t_sample=t, valid=False, distance_m=0.0, bearing_rad=0.0),
                    local_map=self.grid,
                )
            )

        self.assertTrue(w.owner_locked)
        self.assertGreater(w.owner.y, 0.20)
        self.assertGreater(w.owner.y - w_no_uwb.owner.y, 0.20)
        self.assertGreater(w.owner.vy, 0.05)

        # Inject a 3.5 m multipath spike at t=4.0s -> outlier gate rejects it (matches pure inertial step)
        for k in range(36, 40):
            t = k * 0.1
            w = perc.update(
                SensorFrame(
                    t=t,
                    robot=robot,
                    detections=[],
                    uwb=UwbReading(t_sample=3.5, valid=True, distance_m=3.2, bearing_rad=0.4, is_new_sample=False),
                    local_map=self.grid,
                )
            )
        pred_x = w.owner.x + w.owner.vx * 0.1
        pred_y = w.owner.y + w.owner.vy * 0.1
        d_pred = math.hypot(pred_x, pred_y)
        ux, uy = pred_x / d_pred, pred_y / d_pred
        sx, sy = pred_x - 3.5 * ux, pred_y - 3.5 * uy
        spike_uwb = UwbReading(
            t_sample=4.0,
            valid=True,
            distance_m=math.hypot(sx, sy),
            bearing_rad=math.atan2(sy, sx),
            is_new_sample=True,
            is_outlier=True,
        )
        self.assertGreater(3.5, max(2.2, 0.75 * spike_uwb.distance_m + 1.0))
        w_spike = perc.update(SensorFrame(t=4.0, robot=robot, detections=[], uwb=spike_uwb, local_map=self.grid))
        self.assertAlmostEqual(w_spike.owner.x, pred_x, places=5)
        self.assertAlmostEqual(w_spike.owner.y, pred_y, places=5)


if __name__ == "__main__":
    unittest.main()
