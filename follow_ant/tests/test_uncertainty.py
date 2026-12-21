"""Unit tests for mv_follow.uncertainty (3-equation Conformal Reachable Error Envelope)."""

from __future__ import annotations

import math
import pathlib
import sys
import unittest

FOLLOW_ANT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(FOLLOW_ANT_ROOT) not in sys.path:
    sys.path.insert(0, str(FOLLOW_ANT_ROOT))

from mv_follow import (
    ConformalReachableUncertainty,
    MVConfig,
    RobotState,
    TrackedPerson,
    TrackedWorld,
    UncertaintyOutput,
    breathing_smoothstep,
)


def _make_world(
    *,
    t: float = 0.0,
    owner_vx: float = 1.0,
    owner_vy: float = 0.0,
    owner_omega: float = 0.0,
    owner_x: float = 2.0,
    owner_y: float = 0.0,
    in_lidar: bool = True,
    in_camera: bool = False,
    tau: float = 0.0,
    uwb_curr: float = 0.0,
    uwb_prev: float = 0.0,
    reobs_innov: float | None = None,
    reobs_prev_blind_s: float = 0.0,
    crowd: list[TrackedPerson] | None = None,
) -> TrackedWorld:
    owner = TrackedPerson(
        track_id=1,
        x=owner_x,
        y=owner_y,
        vx=owner_vx,
        vy=owner_vy,
        heading=0.0,
        omega=owner_omega,
        in_lidar=in_lidar,
        in_camera=in_camera,
        age_since_seen=tau,
    )
    return TrackedWorld(
        t=t,
        robot=RobotState(x=0.0, y=0.0, yaw=0.0),
        owner=owner,
        owner_locked=True,
        owner_in_lidar=in_lidar,
        owner_in_camera=in_camera,
        time_since_owner_seen=tau,
        time_since_visual_refresh=tau,
        uwb_residual_m=0.0,
        uwb_watchdog_alert=False,
        uwb_coarse_bearing_rad=0.0,
        uwb_coarse_range_m=2.0,
        crowd=crowd or [],
        uwb_tether_excess_m=uwb_curr,
        uwb_prev_tether_excess_m=uwb_prev,
        reobs_innovation_m=reobs_innov,
        reobs_prev_blind_s=reobs_prev_blind_s,
    )


class TestUncertainty(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = MVConfig()
        self.uq = ConformalReachableUncertainty(self.cfg)

    def test_breathing_smoothstep(self) -> None:
        self.assertEqual(breathing_smoothstep(-0.2, 0.35), 0.0)
        self.assertEqual(breathing_smoothstep(0.35, 0.35), 0.0)
        self.assertAlmostEqual(breathing_smoothstep(0.675, 0.35), 0.5, places=6)
        self.assertEqual(breathing_smoothstep(1.0, 0.35), 1.0)
        self.assertEqual(breathing_smoothstep(1.5, 0.35), 1.0)
        vals = [breathing_smoothstep(u, 0.35) for u in (0.35, 0.5, 0.7, 0.9, 1.0)]
        self.assertEqual(vals, sorted(vals))

    def test_corridor_plaza_and_t_junction_branch_expansion(self) -> None:
        # Straight corridor or uniform open plaza (no lateral widening ahead): rho_branch == 0, g(u) == 0 at tau == 0
        w_vis = _make_world(owner_vx=1.0, owner_vy=0.0, in_lidar=True, tau=0.0)
        out_corr = self.uq.step(w_vis, wl_curr=0.9, wr_curr=0.9, wl_ahead=0.9, wr_ahead=0.9)
        self.assertIsInstance(out_corr, UncertaintyOutput)
        self.assertEqual(out_corr.rho_branch, 0.0)
        self.assertEqual(out_corr.r_unc_m, 0.0)
        self.assertEqual(breathing_smoothstep(out_corr.u, self.cfg.breathing_u_low), 0.0)

        out_plaza = self.uq.step(w_vis, wl_curr=5.0, wr_curr=5.0, wl_ahead=5.0, wr_ahead=5.0)
        self.assertEqual(out_plaza.rho_branch, 0.0)
        self.assertEqual(breathing_smoothstep(out_plaza.u, self.cfg.breathing_u_low), 0.0)

        # Single-sided T-junction expansion ahead (>= dw0 + dw_scale = 2.40 m): rho_branch == 1, raises u above corridor
        out_tjunc = self.uq.step(w_vis, wl_curr=0.8, wr_curr=0.8, wl_ahead=3.5, wr_ahead=0.8)
        self.assertAlmostEqual(out_tjunc.rho_branch, 1.0, places=6)
        self.assertGreater(out_tjunc.u, out_corr.u)
        self.assertGreater(out_tjunc.r_eval_m, out_corr.r_eval_m)

        # With an explicit tight budget, branch expansion saturates u == 1.0
        uq_tight = ConformalReachableUncertainty(MVConfig(uq_r_budget_m=0.15, uq_da_branch_mps2=1.20))
        out_tight = uq_tight.step(w_vis, wl_curr=0.8, wr_curr=0.8, wl_ahead=3.5, wr_ahead=0.8)
        self.assertAlmostEqual(out_tight.u, 1.0, places=6)
        self.assertAlmostEqual(breathing_smoothstep(out_tight.u, uq_tight.cfg.breathing_u_low), 1.0, places=6)

        # Stationary owner directly observed suppresses branch expansion
        w_stat = _make_world(owner_vx=0.05, owner_vy=0.0, in_lidar=True, tau=0.0)
        out_stat = self.uq.step(w_stat, wl_curr=0.8, wr_curr=0.8, wl_ahead=3.5, wr_ahead=0.8)
        self.assertEqual(out_stat.rho_branch, 0.0)
        self.assertEqual(breathing_smoothstep(out_stat.u, self.cfg.breathing_u_low), 0.0)

        # Active turning (omega = 0.5 rad/s while walking at 1.0 m/s) raises u faster than straight walking
        w_turn = _make_world(owner_vx=1.0, owner_vy=0.0, owner_omega=0.5, in_lidar=True, tau=0.0)
        out_turn = self.uq.step(w_turn, wl_curr=5.0, wr_curr=5.0, wl_ahead=5.0, wr_ahead=5.0)
        self.assertGreater(out_turn.u, out_plaza.u)
        self.assertGreater(out_turn.r_eval_m, out_plaza.r_eval_m)

    def test_uwb_three_way_min_filter(self) -> None:
        # 1. Single-frame 3.0 m multipath outlier (curr=3.0, prev=0.0) -> filtered excess == 0.0
        self.uq.reset()
        w_outlier = _make_world(in_lidar=False, in_camera=False, tau=0.5, uwb_curr=3.0, uwb_prev=0.0)
        out_outlier = self.uq.step(w_outlier, 5.0, 5.0, 5.0, 5.0)
        self.assertEqual(out_outlier.e_tether_filtered_m, 0.0)
        self.assertLess(out_outlier.u, 1.0)

        # 2. 2-frame real stop (curr=1.2, prev=1.2 at tau=1.0) -> exceeds breathing_u_low; larger stop saturates u == 1.0
        self.uq.reset()
        w_stop = _make_world(in_lidar=False, in_camera=False, tau=1.0, uwb_curr=1.2, uwb_prev=1.2)
        out_stop = self.uq.step(w_stop, 5.0, 5.0, 5.0, 5.0)
        self.assertGreater(out_stop.e_tether_filtered_m, 0.3)
        self.assertGreater(out_stop.u, self.cfg.breathing_u_low)

        self.uq.reset()
        w_stop_sat = _make_world(in_lidar=False, in_camera=False, tau=1.2, uwb_curr=1.5, uwb_prev=1.5)
        out_stop_sat = self.uq.step(w_stop_sat, 5.0, 5.0, 5.0, 5.0)
        self.assertAlmostEqual(out_stop_sat.u, 1.0, places=6)

        # 3. Extreme stop clamps safely to 0.5 * a_max * tau^2 + eps0 (never drops to 0!)
        self.uq.reset()
        tau = 0.2
        expected_cap = 0.5 * self.cfg.uq_a_max_mps2 * (tau ** 2) + self.cfg.uq_eps0_m
        w_ext = _make_world(in_lidar=False, in_camera=False, tau=tau, uwb_curr=5.0, uwb_prev=5.0)
        out_ext = self.uq.step(w_ext, 5.0, 5.0, 5.0, 5.0)
        self.assertGreater(out_ext.e_tether_filtered_m, 0.0)
        self.assertAlmostEqual(out_ext.e_tether_filtered_m, expected_cap, places=6)

    def test_conformal_pid_quantile_tracking(self) -> None:
        self.uq.reset()
        self.assertAlmostEqual(self.uq.q_k, 1.0, places=6)

        # Build up blind envelope over 1.0 s
        for k in range(1, 11):
            w_blind = _make_world(in_lidar=False, in_camera=False, tau=0.1 * k)
            out_b = self.uq.step(w_blind, 5.0, 5.0, 5.0, 5.0)
        r_blind_last = out_b.r_unc_m
        self.assertGreater(r_blind_last, 0.1)

        # Re-observation with miscoverage (innovation > r_blind_last) after >= 0.5 s blind -> q_k increases
        w_miscov = _make_world(
            in_lidar=True,
            tau=0.0,
            reobs_innov=r_blind_last + 0.25,
            reobs_prev_blind_s=1.0,
        )
        out_reobs = self.uq.step(w_miscov, 5.0, 5.0, 5.0, 5.0)
        expected_q1 = 1.0 + self.cfg.uq_gamma * (1.0 - self.cfg.uq_alpha)
        self.assertAlmostEqual(self.uq.q_k, expected_q1, places=6)
        self.assertAlmostEqual(out_reobs.q_k, expected_q1, places=6)
        self.assertEqual(out_reobs.r_unc_m, 0.0)

        # Another blind window >= 0.5 s followed by covered re-observation -> q_k decreases gently
        for k in range(1, 7):
            w_blind2 = _make_world(in_lidar=False, in_camera=False, tau=0.1 * k)
            out_b2 = self.uq.step(w_blind2, 5.0, 5.0, 5.0, 5.0)
        w_cov = _make_world(
            in_lidar=True,
            tau=0.0,
            reobs_innov=0.5 * out_b2.r_unc_m,
            reobs_prev_blind_s=0.6,
        )
        self.uq.step(w_cov, 5.0, 5.0, 5.0, 5.0)
        expected_q2 = expected_q1 + self.cfg.uq_gamma * (0.0 - self.cfg.uq_alpha)
        self.assertAlmostEqual(self.uq.q_k, expected_q2, places=6)

        # Short flicker < 0.5 s must be ignored (q_k unchanged)
        w_flicker_blind = _make_world(in_lidar=False, in_camera=False, tau=0.2)
        self.uq.step(w_flicker_blind, 5.0, 5.0, 5.0, 5.0)
        w_flicker_reobs = _make_world(
            in_lidar=True,
            tau=0.0,
            reobs_innov=2.0,
            reobs_prev_blind_s=0.2,
        )
        self.uq.step(w_flicker_reobs, 5.0, 5.0, 5.0, 5.0)
        self.assertAlmostEqual(self.uq.q_k, expected_q2, places=6)

    def test_dual_body_crowd_budget(self) -> None:
        # Close distractor at d_ped = 0.80 m -> r_eff_m = 0.11 m, u == 1.0
        close_ped = TrackedPerson(
            track_id=2,
            x=2.80,
            y=0.0,
            vx=0.0,
            vy=0.0,
            heading=math.pi,
            omega=0.0,
            in_lidar=True,
            in_camera=False,
            age_since_seen=0.0,
        )
        w_close = _make_world(owner_x=2.0, owner_y=0.0, in_lidar=True, tau=0.0, crowd=[close_ped])
        out_close = self.uq.step(w_close, 5.0, 5.0, 5.0, 5.0)
        self.assertAlmostEqual(out_close.r_eff_m, self.cfg.uq_r_min_m, places=6)
        self.assertAlmostEqual(out_close.u, 1.0, places=6)

        # Distractor at d_ped = 4.0 m -> r_eff_m saturates at uq_r_budget_m = 1.50 m
        far_ped = TrackedPerson(
            track_id=2,
            x=6.00,
            y=0.0,
            vx=0.0,
            vy=0.0,
            heading=math.pi,
            omega=0.0,
            in_lidar=True,
            in_camera=False,
            age_since_seen=0.0,
        )
        w_far = _make_world(owner_x=2.0, owner_y=0.0, in_lidar=True, tau=0.0, crowd=[far_ped])
        out_far = self.uq.step(w_far, 5.0, 5.0, 5.0, 5.0)
        self.assertAlmostEqual(out_far.r_eff_m, self.cfg.uq_r_budget_m, places=6)
        self.assertLess(out_far.u, self.cfg.breathing_u_low)

    def test_ablation_switches_disable_terms(self) -> None:
        cfg_off = MVConfig(
            use_uwb_tether_boost=False,
            use_conformal_uq=False,
            use_env_risk_modulation=False,
        )
        uq_off = ConformalReachableUncertainty(cfg_off)
        close_ped = TrackedPerson(2, 2.75, 0.0, 0.0, 0.0, 0.0, 0.0, True, False, 0.0)
        w = _make_world(
            in_lidar=False,
            tau=1.0,
            uwb_curr=2.0,
            uwb_prev=2.0,
            reobs_innov=5.0,
            reobs_prev_blind_s=1.0,
            crowd=[close_ped],
        )
        out = uq_off.step(w, wl_curr=0.8, wr_curr=0.8, wl_ahead=4.0, wr_ahead=4.0)
        self.assertEqual(out.q_k, 1.0)
        self.assertEqual(out.rho_branch, 0.0)
        self.assertEqual(out.e_tether_filtered_m, 0.0)
        self.assertAlmostEqual(out.r_eff_m, cfg_off.uq_r_budget_m, places=6)


if __name__ == "__main__":
    unittest.main()
