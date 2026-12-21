"""Thin ROS1 SCAN-Planner & Unitree As2 rt/uwbstate adapter bridge (zero-logic wrapper).

Translates real-robot observations into `mv_follow` dataclasses and converts
`GoalPoseCmd` into:
  - SCAN-Planner `/move_base_simple/goal` (geometry_msgs/PoseStamped) for `YawMode.TANGENT`
  - Pure in-place angular velocity `/cmd_vel` (angular.z) for `YawMode.IN_PLACE_YAW`
    (stationary facing, Active Glance pause, or lost-target reacquisition)

Note: Keep `mv_follow/planner.py` and `mv_follow/sensors.py` completely ROS-free!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from .types import GoalPoseCmd, MVConfig, RobotState, UwbReading, YawMode, wrap_angle


@dataclass
class ScanPlannerBridgeMsg:
    """Transport-agnostic message bundle ready to publish to ROS1 / Unitree DDS."""

    use_scan_planner_goal: bool
    goal_pose_xyyaw: Optional[Tuple[float, float, float]]  # -> /move_base_simple/goal
    in_place_vyaw_rad_s: float                              # -> /cmd_vel angular.z (vx=vy=0)
    state_name: str
    is_glance: bool


def parse_unitree_uwbstate(
    t_now: float,
    joy_mode: int,
    distance_est: float,
    yaw_est: float,
    prev_sample_t: float = -1.0,
    min_period_s: float = 0.45,
) -> UwbReading:
    """Convert official Unitree As2 `rt/uwbstate` (`UwbState_`) to `UwbReading`.

    Official Unitree convention (verified in As2 UWB SDK doc):
      - `joy_mode == 0`: invalid / disconnected (must discard!)
      - `joy_mode in (1, 2)`: valid (`1` follow mode, `2` manual mode)
      - `yaw_est`: tag bearing relative to robot with front ≈ +pi/2, left ≈ pi
        -> standard body frame (+X front = 0, +Y left = +pi/2):
           `bearing_body = wrap_angle(yaw_est - pi/2)`
    """
    valid = int(joy_mode) != 0 and math.isfinite(distance_est) and distance_est > 0.05
    bearing_body = wrap_angle(float(yaw_est) - 0.5 * math.pi)
    is_new = valid and (t_now - prev_sample_t >= min_period_s)
    return UwbReading(
        t_sample=t_now if is_new else prev_sample_t,
        valid=valid,
        distance_m=float(distance_est) if valid else 0.0,
        bearing_rad=bearing_body if valid else 0.0,
        raw_yaw_est_rad=float(yaw_est),
        is_new_sample=is_new,
    )


def goal_cmd_to_scan_planner_bridge(
    robot: RobotState,
    cmd: GoalPoseCmd,
    cfg: MVConfig,
) -> ScanPlannerBridgeMsg:
    """Map `GoalPoseCmd` to SCAN-Planner `/move_base_simple/goal` or pure in-place turn."""
    if cmd.yaw_mode == YawMode.IN_PLACE_YAW:
        yaw_err = wrap_angle(cmd.yaw_goal - robot.yaw)
        vyaw = max(-cfg.max_vyaw, min(cfg.max_vyaw, cfg.kp_yaw * yaw_err))
        return ScanPlannerBridgeMsg(
            use_scan_planner_goal=False,
            goal_pose_xyyaw=None,
            in_place_vyaw_rad_s=float(vyaw),
            state_name=cmd.state.value,
            is_glance=cmd.is_glance,
        )

    return ScanPlannerBridgeMsg(
        use_scan_planner_goal=True,
        goal_pose_xyyaw=(float(cmd.x_goal), float(cmd.y_goal), float(cmd.yaw_goal)),
        in_place_vyaw_rad_s=0.0,
        state_name=cmd.state.value,
        is_glance=cmd.is_glance,
    )
