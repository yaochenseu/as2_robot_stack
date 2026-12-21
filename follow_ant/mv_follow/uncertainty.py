"""3-Equation Conformal Reachable Error Envelope U(t) for speed breathing."""

from __future__ import annotations

import math

import numpy as np

from .types import MVConfig, TrackedWorld, UncertaintyOutput


def breathing_smoothstep(u: float, u_low: float = 0.35) -> float:
    """C1-smooth Hermite ramp g(u) in [0, 1] mapping u <= u_low to 0 and u >= 1 to 1."""
    x = float(np.clip((u - u_low) / max(1e-6, 1.0 - u_low), 0.0, 1.0))
    return float(x * x * (3.0 - 2.0 * x))


class ConformalReachableUncertainty:
    """Computes normalized uncertainty u(t) and collision-inflation radius r_unc(t)."""

    def __init__(self, cfg: MVConfig) -> None:
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        """Reset online conformal quantile scale, last blind envelope, and junction traversal hold."""
        self._q_k: float = 1.0
        self._last_blind_r_unc_m: float = 0.0
        self._branch_hold_until_t: float = -1e9
        self._branch_hold_val: float = 0.0

    @property
    def q_k(self) -> float:
        """Current online Conformal PID quantile scale factor."""
        return self._q_k

    def step(
        self,
        world: TrackedWorld,
        wl_curr: float,
        wr_curr: float,
        wl_ahead: float,
        wr_ahead: float,
    ) -> UncertaintyOutput:
        """Advance conformal quantile state and evaluate Equations (1)-(3)."""
        direct_obs = bool(world.owner_in_lidar or world.owner_in_camera)
        tau = 0.0 if direct_obs else max(0.0, float(world.time_since_owner_seen))

        # Online Conformal PID Quantile Tracking (Angelopoulos, Candes & Tibshirani, NeurIPS 2023)
        if world.reobs_innovation_m is not None:
            if (
                self.cfg.use_conformal_uq
                and world.reobs_prev_blind_s >= self.cfg.uq_tau_min_cal_s
                and self._last_blind_r_unc_m > 0.0
            ):
                miscover = 1.0 if float(world.reobs_innovation_m) > self._last_blind_r_unc_m else 0.0
                self._q_k = float(
                    np.clip(
                        self._q_k + self.cfg.uq_gamma * (miscover - self.cfg.uq_alpha),
                        self.cfg.uq_q_min,
                        self.cfg.uq_q_max,
                    )
                )
        if direct_obs:
            self._last_blind_r_unc_m = 0.0

        q_eff = self._q_k if self.cfg.use_conformal_uq else 1.0

        # Equation (1a): Single-sided forward lateral expansion rho_branch & kinematic dispersion
        is_stat = (
            world.owner is not None
            and math.hypot(world.owner.vx, world.owner.vy) <= self.cfg.stationary_speed_mps
        )
        if self.cfg.use_env_risk_modulation and not (is_stat and direct_obs):
            dw_open = max(float(wl_ahead) - float(wl_curr), float(wr_ahead) - float(wr_curr))
            raw_rho = float(
                np.clip(
                    (dw_open - self.cfg.uq_branch_dw0_m) / max(1e-6, self.cfg.uq_branch_dw_scale_m),
                    0.0,
                    1.0,
                )
            )
            # Hold detected T-junction opening across the ~3.8 s intersection traversal window
            if raw_rho >= 0.50 and max(float(wl_ahead), float(wr_ahead)) >= 3.2:
                self._branch_hold_until_t = float(world.t) + 3.8
                self._branch_hold_val = max(self._branch_hold_val, raw_rho)
            if float(world.t) <= self._branch_hold_until_t:
                rho_branch = max(raw_rho, self._branch_hold_val)
            else:
                self._branch_hold_val = 0.0
                rho_branch = raw_rho
        else:
            rho_branch = 0.0

        if self.cfg.use_env_risk_modulation and world.owner is not None:
            omega_term = (
                self.cfg.uq_omega_gain
                * math.hypot(world.owner.vx, world.owner.vy)
                * abs(world.owner.omega)
            )
        else:
            omega_term = 0.0

        a_perp = self.cfg.uq_a_perp_0_mps2 + self.cfg.uq_da_branch_mps2 * rho_branch + omega_term

        def _r_kin(t_s: float) -> float:
            return math.hypot(self.cfg.uq_sigma_v_mps * t_s, 0.5 * a_perp * (t_s ** 2))

        # Equation (1b): 3-way min UWB weak-tether excess
        if self.cfg.use_uwb_tether_boost and tau > 0.0:
            phys_cap = 0.5 * self.cfg.uq_a_max_mps2 * (tau ** 2) + self.cfg.uq_eps0_m
            e_tilde = float(
                min(
                    max(0.0, world.uwb_tether_excess_m),
                    max(0.0, world.uwb_prev_tether_excess_m),
                    phys_cap,
                )
            )
        else:
            e_tilde = 0.0

        # Equation (2): Spatial collision-inflation radius r_unc_m
        r_kin_now = _r_kin(tau)
        if tau <= 0.0:
            r_unc_m = 0.0
            self._last_blind_r_unc_m = 0.0
        else:
            raw_r_unc = q_eff * r_kin_now + self.cfg.uq_r0_m + e_tilde
            r_unc_m = max(self._last_blind_r_unc_m, raw_r_unc)
            self._last_blind_r_unc_m = r_unc_m

        # Equation (3): Committed lookahead tau_eval & dual-body crowd budget r_eff_m
        tau_eval = max(tau, self.cfg.uq_tau_look_s)
        r_eval_m = q_eff * _r_kin(tau_eval) + self.cfg.uq_r0_m + e_tilde

        if self.cfg.use_env_risk_modulation and world.owner is not None and world.crowd:
            d_ped = min(math.hypot(c.x - world.owner.x, c.y - world.owner.y) for c in world.crowd)
        else:
            d_ped = float("inf")

        r_eff_m = float(
            max(
                self.cfg.uq_r_min_m,
                min(self.cfg.uq_r_budget_m, 0.5 * (d_ped - 2.0 * self.cfg.uq_r_body_m)),
            )
        )
        u = float(
            min(
                1.0,
                max(
                    r_eval_m / max(1e-6, r_eff_m),
                    (tau / max(1e-6, self.cfg.uq_t_max_s)) ** 2,
                ),
            )
        )

        return UncertaintyOutput(
            u=u,
            r_unc_m=r_unc_m,
            r_eval_m=r_eval_m,
            r_eff_m=r_eff_m,
            r_kin_m=r_kin_now,
            e_tether_filtered_m=e_tilde,
            rho_branch=rho_branch,
            q_k=q_eff,
            tau_unobs_s=tau,
        )
