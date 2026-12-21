"""Mutual-Visibility Active Accompaniment (双向可见主动伴随) for Unitree As2.

Real-hardware calibrated package for:
- Unitree As2 quadruped (twin-cylinder footprint)
- Forward-hemisphere Hesai 128-line LiDAR (10 Hz, safe ±85 deg, edge ±95 deg)
- Head-mounted RealSense D455 (RGB ±43.0 deg, Depth ±43.5 deg)
- Low-rate noisy UWB (2 Hz, ±20% range perturbation, ±10% angle perturbation)
- SCAN-Planner local obstacle avoidance (default tangent tracking)
"""

from .types import (
    FSMState,
    YawMode,
    AlertEvent,
    RobotState,
    HumanGroundTruth,
    PedestrianObs,
    UwbReading,
    SensorFrame,
    TrackedPerson,
    TrackedWorld,
    UncertaintyOutput,
    GoalPoseCmd,
    CandidateDebug,
    ObstacleRect,
    ObstacleCircle,
    MVConfig,
    wrap_angle,
)
from .uncertainty import ConformalReachableUncertainty, breathing_smoothstep

__all__ = [
    "FSMState",
    "YawMode",
    "AlertEvent",
    "RobotState",
    "HumanGroundTruth",
    "PedestrianObs",
    "UwbReading",
    "SensorFrame",
    "TrackedPerson",
    "TrackedWorld",
    "UncertaintyOutput",
    "GoalPoseCmd",
    "CandidateDebug",
    "ObstacleRect",
    "ObstacleCircle",
    "MVConfig",
    "wrap_angle",
    "ConformalReachableUncertainty",
    "breathing_smoothstep",
]
