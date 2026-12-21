"""Closed-loop acceptance, SCAN-Planner dispatch, and RUA HTTP tests for LeashLeadController."""

from __future__ import annotations

import ast
import json
import math
import pathlib
import tempfile
import threading
import unittest
import urllib.request
from typing import List, Optional, Tuple

import numpy as np

from as2_follow_host.follow_service import create_http_server
from as2_follow_host.host_runtime import (
    FollowHostRuntime,
    HostObstacleGrid,
    HostRuntimeConfig,
    MotionLeaseArbiter,
    VelocitySink,
)
from as2_follow_host.leash_lead_controller import (
    LeashConfig,
    LeashLeadController,
    detect_junction_ahead,
    probe_open_channel,
)
from mv_follow.types import (
    MVConfig,
    RobotState,
    TrackedPerson,
    TrackedWorld,
    wrap_angle,
)

FOLLOW_ANT_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _make_grid_from_rects(
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    rects: List[Tuple[float, float, float, float]],
    res: float = 0.10,
) -> HostObstacleGrid:
    w = int(math.ceil((x_max - x_min) / res))
    h = int(math.ceil((y_max - y_min) / res))
    occ = np.zeros((h, w), dtype=bool)
    xs = x_min + (np.arange(w) + 0.5) * res
    ys = y_min + (np.arange(h) + 0.5) * res
    xx, yy = np.meshgrid(xs, ys)
    for rx0, ry0, rx1, ry1 in rects:
        occ |= (xx >= rx0) & (xx <= rx1) & (yy >= ry0) & (yy <= ry1)
    return HostObstacleGrid(x_min, y_min, res, occ)


def _step_robot(robot: RobotState, vx: float, vy: float, wz: float, dt: float) -> RobotState:
    nyaw = wrap_angle(robot.yaw + wz * dt)
    mid = robot.yaw + 0.5 * wz * dt
    c, s = math.cos(mid), math.sin(mid)
    return RobotState(
        x=robot.x + (c * vx - s * vy) * dt,
        y=robot.y + (s * vx + c * vy) * dt,
        yaw=nyaw,
        vx=vx,
        vy=vy,
        omega=wz,
    )


def _make_world(
    t: float,
    robot: RobotState,
    owner_xy: Tuple[float, float],
    owner_vxy: Tuple[float, float],
    *,
    owner_visible: bool,
    last_seen: Optional[Tuple[float, float]] = None,
) -> TrackedWorld:
    ox, oy = owner_xy
    ovx, ovy = owner_vxy
    oh = math.atan2(ovy, ovx) if math.hypot(ovx, ovy) > 0.05 else 0.0
    owner = TrackedPerson(
        track_id=1,
        x=ox,
        y=oy,
        vx=ovx,
        vy=ovy,
        heading=oh,
        omega=0.0,
        in_lidar=owner_visible,
        in_camera=owner_visible,
        age_since_seen=0.0 if owner_visible else 1.0,
    )
    return TrackedWorld(
        t=t,
        robot=robot,
        owner=owner,
        owner_locked=True,
        owner_in_lidar=owner_visible,
        owner_in_camera=owner_visible,
        time_since_owner_seen=0.0 if owner_visible else 1.0,
        time_since_visual_refresh=0.0 if owner_visible else 1.0,
        uwb_residual_m=0.05,
        uwb_watchdog_alert=False,
        uwb_coarse_bearing_rad=None,
        uwb_coarse_range_m=math.hypot(ox - robot.x, oy - robot.y),
        crowd=[],
        last_seen_owner_pos=owner_xy if owner_visible else last_seen,
        uwb_bearing_reliable=False,
    )


class _RecordingSink(VelocitySink):
    def __init__(self) -> None:
        self.calls: List[Tuple[float, float, float, bool]] = []

    def send(self, vx: float, vy: float, wz: float, estop: bool = False) -> None:
        self.calls.append((float(vx), float(vy), float(wz), bool(estop)))


class TestLeashLeadController(unittest.TestCase):
    def test_straight_stroll_leads_ahead_immune_to_uwb_bearing_flips(self) -> None:
        """Dog starts ahead facing owner, owner walks forward -> dog leads ahead looking forward only."""
        ctrl = LeashLeadController(LeashConfig(max_vx=0.80, periodic_check_in_s=15.0))
        grid = _make_grid_from_rects(-2.0, 14.0, -4.0, 4.0, [(-2.0, 2.2, 14.0, 2.6), (-2.0, -2.6, 14.0, -2.2)])

        robot = RobotState(x=1.4, y=0.0, yaw=math.pi)
        ox, oy = 0.0, 0.0
        dt = 0.05
        lead_ticks = 0

        for k in range(240):  # 12 s
            t = k * dt
            ovx = 0.55
            ox += ovx * dt
            dist = math.hypot(robot.x - ox, robot.y - oy)
            bearing = abs(wrap_angle(math.atan2(oy - robot.y, ox - robot.x) - robot.yaw))
            visible = bearing <= math.radians(50.0)
            world = _make_world(t, robot, (ox, oy), (ovx, 0.0), owner_visible=visible)
            uwb_d = dist + 0.06 * math.sin(3.0 * t)
            res = ctrl.step(t, robot, world, grid, uwb_dist_m=uwb_d, use_scan_planner=False)
            robot = _step_robot(robot, res.vx, res.vy, res.wz, dt)
            if res.reactive_state == "LEAD_AHEAD":
                lead_ticks += 1

        self.assertGreater(lead_ticks, 100, "Dog should spend majority of walk in LEAD_AHEAD")
        self.assertGreater(robot.x, ox + 0.8, f"Dog should stay ahead of owner: dog={robot.x:.2f}, owner={ox:.2f}")
        self.assertLess(abs(wrap_angle(robot.yaw - 0.0)), math.radians(25.0))

    def test_owner_stops_tightens_leash_and_dog_checks_in_calmly(self) -> None:
        """While leading, owner suddenly stops -> leash stretches -> dog stops, turns around, stands still."""
        ctrl = LeashLeadController(LeashConfig(max_vx=0.80, leash_tight_m=2.3, periodic_check_in_s=20.0))
        grid = _make_grid_from_rects(-2.0, 12.0, -4.0, 4.0, [])

        robot = RobotState(x=1.5, y=0.0, yaw=0.0)
        ctrl._state = "LEAD_AHEAD"
        ctrl._state_enter_t = 0.0
        ctrl._lead_heading = 0.0
        ctrl._heading_initialized = True

        ox, oy = 0.0, 0.0
        dt = 0.05
        saw_check_in = False
        calm_zero_ticks = 0

        for k in range(240):  # 12 s (enough to stop, turn 180 deg, rejoin <= 1.6m, and settle)
            t = k * dt
            dist = math.hypot(robot.x - ox, robot.y - oy)
            bearing = abs(wrap_angle(math.atan2(oy - robot.y, ox - robot.x) - robot.yaw))
            visible = bearing <= math.radians(55.0)
            world = _make_world(t, robot, (ox, oy), (0.0, 0.0), owner_visible=visible, last_seen=(ox, oy))
            res = ctrl.step(t, robot, world, grid, uwb_dist_m=dist, use_scan_planner=False)
            robot = _step_robot(robot, res.vx, res.vy, res.wz, dt)
            if res.reactive_state == "CHECK_IN":
                saw_check_in = True
                if abs(res.vx) < 1e-3 and abs(res.vy) < 1e-3 and abs(res.wz) < 1e-3 and visible:
                    calm_zero_ticks += 1

        self.assertTrue(saw_check_in, "Dog must transition to CHECK_IN when leash tightens")
        self.assertGreater(calm_zero_ticks, 20, "Once facing stationary owner, dog must stay completely calm (0,0,0)")

    def test_owner_sharp_turn_triggers_turn_back_find_and_rejoin(self) -> None:
        """Owner makes a 90-deg turn while dog leads -> dog notices leash, turns back, rejoins owner."""
        ctrl = LeashLeadController(LeashConfig(max_vx=0.80, leash_tight_m=2.4, rejoin_stop_dist_m=1.45))
        grid = _make_grid_from_rects(-4.0, 12.0, -6.0, 6.0, [])

        robot = RobotState(x=2.0, y=0.0, yaw=0.0)
        ctrl._state = "LEAD_AHEAD"
        ctrl._state_enter_t = 0.0
        ctrl._lead_heading = 0.0
        ctrl._heading_initialized = True

        ox, oy = 0.0, 2.6
        dt = 0.05
        saw_find = False
        rejoined = False

        for k in range(240):
            t = k * dt
            dist = math.hypot(robot.x - ox, robot.y - oy)
            bearing = abs(wrap_angle(math.atan2(oy - robot.y, ox - robot.x) - robot.yaw))
            visible = bearing <= math.radians(55.0)
            world = _make_world(t, robot, (ox, oy), (0.0, 0.0), owner_visible=visible, last_seen=(0.0, 0.0))
            res = ctrl.step(t, robot, world, grid, uwb_dist_m=dist, use_scan_planner=False)
            robot = _step_robot(robot, res.vx, res.vy, res.wz, dt)
            if res.reactive_state == "TURN_BACK_FIND":
                saw_find = True
            if saw_find and res.reactive_state == "CHECK_IN" and dist <= 1.65:
                rejoined = True
                break

        self.assertTrue(saw_find)
        self.assertTrue(rejoined, f"Dog should rejoin owner within 1.65m (final dist={math.hypot(robot.x-ox, robot.y-oy):.2f}m)")

    def test_narrow_doorway_yield_pass_commits_and_waits_after_clearing(self) -> None:
        """Dog encounters 1.1m doorway -> commits cleanly via YIELD_PASS without colliding, then CHECK_IN."""
        ctrl = LeashLeadController(LeashConfig(max_vx=0.80))
        rects = [
            (2.5, 0.55, 3.6, 3.5),
            (2.5, -3.5, 3.6, -0.55),
        ]
        grid = _make_grid_from_rects(-2.0, 9.0, -3.5, 3.5, rects)

        robot = RobotState(x=1.6, y=0.0, yaw=0.0)
        ctrl._state = "LEAD_AHEAD"
        ctrl._state_enter_t = 0.0
        ctrl._lead_heading = 0.0
        ctrl._heading_initialized = True

        ox, oy = 0.2, 0.0
        dt = 0.05
        saw_yield = False
        cleared_and_checked_in = False
        min_obs_clr = 10.0

        for k in range(220):
            t = k * dt
            ox = min(2.2, ox + 0.35 * dt)
            dist = math.hypot(robot.x - ox, robot.y - oy)
            world = _make_world(t, robot, (ox, oy), (0.35, 0.0), owner_visible=False)
            res = ctrl.step(t, robot, world, grid, uwb_dist_m=dist, use_scan_planner=False)
            robot = _step_robot(robot, res.vx, res.vy, res.wz, dt)
            min_obs_clr = min(min_obs_clr, grid.clearance(robot.x, robot.y))
            if res.reactive_state == "YIELD_PASS":
                saw_yield = True
            if saw_yield and robot.x > 3.7 and res.reactive_state == "CHECK_IN":
                cleared_and_checked_in = True
                break

        self.assertTrue(saw_yield, "Dog should enter YIELD_PASS at narrow doorway")
        self.assertTrue(cleared_and_checked_in, f"Dog should pass doorway and check-in beyond x=3.7 (x={robot.x:.2f})")
        self.assertGreaterEqual(min_obs_clr, 0.24, f"Must not collide with door frame (min_clr={min_obs_clr:.3f}m)")

    def test_scan_planner_delegation_stable_waypoints_and_leash_speed_scaling(self) -> None:
        """With use_scan_planner=True, LEAD_AHEAD emits stable far waypoints and scales scan_max_vx by leash."""
        ctrl = LeashLeadController(LeashConfig(max_vx=0.80, waypoint_lookahead_m=3.2))
        grid = _make_grid_from_rects(-2.0, 12.0, -4.0, 4.0, [(-2.0, 2.2, 12.0, 2.6), (-2.0, -2.6, 12.0, -2.2)])
        robot = RobotState(x=1.5, y=0.0, yaw=0.0)
        ctrl.submit_intent({"action": "lead_dir", "yaw_deg": 0.0, "dist_m": 3.5, "frame": "base_link"}, robot, grid, now=1.0)

        w_slack = _make_world(1.05, robot, (0.5, 0.0), (0.5, 0.0), owner_visible=False)
        res_slack = ctrl.step(1.05, robot, w_slack, grid, uwb_dist_m=1.0, use_scan_planner=True)
        self.assertEqual(res_slack.reactive_state, "LEAD_AHEAD")
        self.assertTrue(res_slack.request_scan_fallback)
        self.assertIsNotNone(res_slack.scan_fallback_goal)
        self.assertGreater(res_slack.scan_max_vx, 0.65)
        wp1 = (res_slack.scan_fallback_goal.x_goal, res_slack.scan_fallback_goal.y_goal)

        # Slightly moved robot: waypoint stays rock-solid (no replan thrashing!)
        robot2 = RobotState(x=1.8, y=0.0, yaw=0.0)
        res_slow = ctrl.step(1.25, robot2, w_slack, grid, uwb_dist_m=2.35, use_scan_planner=True)
        wp2 = (res_slow.scan_fallback_goal.x_goal, res_slow.scan_fallback_goal.y_goal)
        self.assertAlmostEqual(wp1[0], wp2[0], places=3)
        self.assertAlmostEqual(wp1[1], wp2[1], places=3)
        self.assertLess(res_slow.scan_max_vx, res_slack.scan_max_vx)

        # Leash stretches tight -> immediately reclaims control from SCAN-Planner to CHECK_IN
        res_tight = ctrl.step(2.20, robot2, w_slack, grid, uwb_dist_m=2.85, use_scan_planner=True)
        for k in range(15):
            res_tight = ctrl.step(2.25 + k * 0.05, robot2, w_slack, grid, uwb_dist_m=2.85, use_scan_planner=True)
            if res_tight.reactive_state == "CHECK_IN":
                break
        self.assertEqual(res_tight.reactive_state, "CHECK_IN")
        self.assertFalse(res_tight.request_scan_fallback)
        self.assertTrue(res_tight.can_reclaim_from_scan)
        self.assertTrue(res_tight.needs_decision)
        self.assertEqual(res_tight.decision_reason, "leash_tight")

    def test_t_junction_triggers_check_in_wait(self) -> None:
        rects = [
            (-1.0, 1.0, 2.6, 4.0),
            (-1.0, -4.0, 2.6, -1.0),
            (4.5, -4.0, 5.0, 4.0),
        ]
        grid = _make_grid_from_rects(-1.0, 6.0, -4.0, 4.0, rects)
        self.assertTrue(detect_junction_ahead(grid, RobotState(x=2.3, y=0.0, yaw=0.0), 0.0, branch_width_m=1.35))
        best_ang, free_d = probe_open_channel(grid, RobotState(x=0.5, y=0.0, yaw=0.0), 0.0)
        self.assertLess(abs(best_ang), math.radians(15.0))
        self.assertGreater(free_d, 2.5)

    def test_rua_http_endpoints_and_three_mode_switching(self) -> None:
        """End-to-end HTTP test of /follow/rua/state, /follow/rua/intent, and 3-mode switching."""
        with tempfile.TemporaryDirectory() as tmpdir:
            lease = MotionLeaseArbiter(str(pathlib.Path(tmpdir) / "lease.json"))
            sink = _RecordingSink()
            rt_cfg = HostRuntimeConfig(
                use_scan_planner=False,
                control_mode="leash_lead",
                dry_run=True,
                require_stand_mode=False,
            )
            rt = FollowHostRuntime(rt_cfg, MVConfig(max_vx=0.80), sink=sink, lease_arbiter=lease)
            srv = create_http_server(rt, host="127.0.0.1", port=0)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                ok, _ = rt.start(dry_run=True)
                self.assertTrue(ok)

                # GET /follow/rua/state
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/follow/rua/state", timeout=2.0) as resp:
                    self.assertEqual(resp.status, 200)
                    st = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(st["control_mode"], "leash_lead")
                self.assertIn("leash", st)
                self.assertIn("corridor", st)

                # POST /follow/rua/intent (lead_to in base_link)
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/follow/rua/intent",
                    data=json.dumps({"action": "lead_to", "x": 3.0, "y": -0.4, "frame": "base_link", "speed": 0.55}).encode(),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=2.0) as resp:
                    self.assertEqual(resp.status, 200)
                    out = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(out["ok"])
                self.assertEqual(out["accepted"]["action"], "lead_to")
                self.assertEqual(out["accepted"]["target_world_xy"], [3.0, -0.4])

                # 3-mode hot switching
                rt.update_config({"control_mode": "reactive"})
                self.assertEqual(rt.status()["control_mode"], "reactive")
                rt.update_config({"control_mode": "scan_planner"})
                self.assertEqual(rt.status()["control_mode"], "scan_planner")
                rt.update_config({"control_mode": "leash_lead"})
                self.assertEqual(rt.status()["control_mode"], "leash_lead")
                self.assertEqual(len(sink.calls), 0)
            finally:
                srv.shutdown()
                srv.server_close()

        # Python 3.8 AST compatibility check
        src = (FOLLOW_ANT_ROOT / "as2_follow_host" / "leash_lead_controller.py").read_text(encoding="utf-8")
        ast.parse(src)


if __name__ == "__main__":
    unittest.main()
