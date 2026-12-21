"""Comparison baselines and ablation configuration builders."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Dict

from .types import FSMState, GoalPoseCmd, MVConfig, TrackedWorld, YawMode, wrap_angle


class _RelativeSectorBaseline:
    """Shared base for fixed-angle relative-to-owner following baselines."""

    def __init__(self, cfg: MVConfig, rel_angle_rad: float, name: str) -> None:
        self.cfg = cfg
        self.rel_angle_rad = float(rel_angle_rad)
        self.name = name

    def reset(self) -> None:
        """Reset per-episode baseline state."""

    def plan(self, world: TrackedWorld) -> GoalPoseCmd:
        cfg = self.cfg
        robot = world.robot
        transit_yaw_mode = YawMode.HOLONOMIC if cfg.holonomic_yaw else YawMode.TANGENT

        if world.owner is not None:
            owner = world.owner
            d = cfg.desired_dist_m
            ang = owner.heading + self.rel_angle_rad
            x_goal = owner.x + d * math.cos(ang)
            y_goal = owner.y + d * math.sin(ang)
            yaw_goal = wrap_angle(math.atan2(owner.y - y_goal, owner.x - x_goal))

            owner_speed = math.hypot(owner.vx, owner.vy)
            dist_to_goal = math.hypot(x_goal - robot.x, y_goal - robot.y)
            if owner_speed < cfg.stationary_speed_mps and dist_to_goal < 0.25:
                yaw_mode = YawMode.IN_PLACE_YAW
                yaw_goal = wrap_angle(math.atan2(owner.y - robot.y, owner.x - robot.x))
            else:
                yaw_mode = transit_yaw_mode

            return GoalPoseCmd(
                x_goal=float(x_goal),
                y_goal=float(y_goal),
                yaw_goal=float(yaw_goal),
                state=FSMState.COUPLED_FOLLOW,
                yaw_mode=yaw_mode,
                preferred_side=1 if cfg.preferred_side >= 0 else -1,
                debug={"baseline": self.name},
            )

        # Owner currently lost: move to last seen position or turn toward coarse UWB
        if world.last_seen_owner_pos is not None:
            lx, ly = world.last_seen_owner_pos
            if math.hypot(lx - robot.x, ly - robot.y) > 0.35:
                yaw_goal = wrap_angle(math.atan2(ly - robot.y, lx - robot.x))
                return GoalPoseCmd(
                    x_goal=float(lx),
                    y_goal=float(ly),
                    yaw_goal=float(yaw_goal),
                    state=FSMState.COUPLED_FOLLOW,
                    yaw_mode=transit_yaw_mode,
                    preferred_side=1 if cfg.preferred_side >= 0 else -1,
                    debug={"baseline": self.name, "owner_lost": True},
                )

        if world.uwb_coarse_bearing_rad is not None:
            yaw_goal = wrap_angle(robot.yaw + world.uwb_coarse_bearing_rad)
        else:
            yaw_goal = robot.yaw

        return GoalPoseCmd(
            x_goal=float(robot.x),
            y_goal=float(robot.y),
            yaw_goal=float(yaw_goal),
            state=FSMState.IN_PLACE_REACQUIRE,
            yaw_mode=YawMode.IN_PLACE_YAW,
            preferred_side=1 if cfg.preferred_side >= 0 else -1,
            debug={"baseline": self.name, "owner_lost": True},
        )


class FollowBehindBaseline(_RelativeSectorBaseline):
    """Classic follow-behind baseline (180 deg behind owner heading)."""

    def __init__(self, cfg: MVConfig) -> None:
        super().__init__(cfg, rel_angle_rad=math.pi, name="FollowBehind")


class FollowAheadBaseline(_RelativeSectorBaseline):
    """Classic follow-ahead baseline (0 deg directly ahead of owner heading)."""

    def __init__(self, cfg: MVConfig) -> None:
        super().__init__(cfg, rel_angle_rad=0.0, name="FollowAhead")


class FixedSideSetpointBaseline(_RelativeSectorBaseline):
    """Fixed lateral side-by-side baseline (+/-90 deg relative to owner heading)."""

    def __init__(self, cfg: MVConfig) -> None:
        side = 1.0 if cfg.preferred_side >= 0 else -1.0
        super().__init__(cfg, rel_angle_rad=side * 0.5 * math.pi, name="FixedSideSetpoint")


def make_ablation_configs(base: MVConfig) -> Dict[str, MVConfig]:
    """Construct full-method and single-component ablation configurations."""
    full_tangent = replace(
        base,
        holonomic_yaw=False,
        enable_active_glance=True,
        use_closed_form_yaw=True,
        use_sliding_window_uwb=True,
        use_narrow_relaxation_and_reentry=True,
        use_breadcrumb_recovery=True,
        use_speed_breathing=True,
        use_uwb_tether_boost=True,
        use_conformal_uq=True,
        use_env_risk_modulation=True,
    )
    full_holonomic = replace(
        full_tangent,
        holonomic_yaw=True,
    )
    ablation_no_yaw_glance = replace(
        full_tangent,
        enable_active_glance=False,
        use_closed_form_yaw=False,
    )
    ablation_single_frame_uwb = replace(
        full_tangent,
        use_sliding_window_uwb=False,
    )
    ablation_no_narrow_reentry = replace(
        full_tangent,
        use_narrow_relaxation_and_reentry=False,
    )
    ablation_no_breadcrumb = replace(
        full_tangent,
        use_breadcrumb_recovery=False,
    )
    legacy_strict_tangent = replace(
        full_tangent,
        use_speed_breathing=False,
    )
    ablation_no_uwb_tether = replace(
        full_tangent,
        use_uwb_tether_boost=False,
    )
    ablation_no_conformal_uq = replace(
        full_tangent,
        use_conformal_uq=False,
    )
    ablation_no_env_risk = replace(
        full_tangent,
        use_env_risk_modulation=False,
    )
    return {
        "full_tangent": full_tangent,
        "full_holonomic": full_holonomic,
        "ablation_no_yaw_glance": ablation_no_yaw_glance,
        "ablation_single_frame_uwb": ablation_single_frame_uwb,
        "ablation_no_narrow_reentry": ablation_no_narrow_reentry,
        "ablation_no_breadcrumb": ablation_no_breadcrumb,
        "legacy_strict_tangent": legacy_strict_tangent,
        "ablation_no_uwb_tether": ablation_no_uwb_tether,
        "ablation_no_conformal_uq": ablation_no_conformal_uq,
        "ablation_no_env_risk": ablation_no_env_risk,
    }
