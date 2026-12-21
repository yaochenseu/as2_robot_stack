"""Frozen shared data contracts and Unitree As2 hardware parameters.

All units are strictly SI:
- Positions / lengths: meters (m)
- Angles: radians (rad) unless field name explicitly ends with `_deg`
- Velocities: m/s and rad/s
- Time: seconds (s)
- Default control loop step: dt = 0.1 s (10 Hz)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def wrap_angle(angle: float) -> float:
    """Wrap angle in radians to (-pi, pi]."""
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


class FSMState(str, Enum):
    """Four-state safety and recovery FSM."""

    COUPLED_FOLLOW = "COUPLED_FOLLOW"
    NARROW_SINGLE_FILE = "NARROW_SINGLE_FILE"
    IN_PLACE_REACQUIRE = "IN_PLACE_REACQUIRE"
    CORNER_BREADCRUMB = "CORNER_BREADCRUMB"


class YawMode(str, Enum):
    """Low-level yaw execution mode sent to the obstacle-avoidance executor."""

    TANGENT = "tangent"            # SCAN-Planner stock tangent tracking
    IN_PLACE_YAW = "in_place_yaw"  # Zero translation, pure in-place rotation
    HOLONOMIC = "holonomic"        # Decoupled yaw during transit (ablation/comparison)


@dataclass
class AlertEvent:
    """Derived outdoor safety/guidance event emitted without extra algorithms."""

    code: str            # e.g. "NARROW_AHEAD", "OBSTACLE_CLOSE", "CROWD_CROSSING", "LONG_STOP", "TARGET_LOST"
    severity: str        # "info" | "warn" | "alert"
    message: str
    t: float = 0.0


@dataclass
class RobotState:
    """2D planar robot pose and body/world velocity state."""

    x: float
    y: float
    yaw: float
    vx: float = 0.0      # body-frame forward velocity (m/s)
    vy: float = 0.0      # body-frame left velocity (m/s)
    omega: float = 0.0   # yaw angular velocity (rad/s)

    @property
    def pos(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=np.float64)

    @property
    def world_vel(self) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([c * self.vx - s * self.vy, s * self.vx + c * self.vy], dtype=np.float64)


@dataclass
class HumanGroundTruth:
    """Ground-truth actor state used only by simulators/evaluators (never by planner)."""

    track_id: int
    x: float
    y: float
    vx: float
    vy: float
    heading: float             # causal motion heading or torso orientation (rad)
    is_owner: bool = False
    radius: float = 0.28       # pedestrian body radius (m)
    torso_heading: Optional[float] = None  # true torso facing when stationary


@dataclass
class PedestrianObs:
    """Single-frame sensor observation of a person in world and robot frames."""

    det_id: int                # anonymous per-frame detection index (no GT ID leakage)
    x: float                   # estimated world x (m)
    y: float                   # estimated world y (m)
    range_m: float             # distance from sensor (m)
    bearing_rad: float         # bearing in robot body frame (-pi, pi]
    in_lidar: bool             # detected by Hesai 128-line forward hemisphere
    in_camera: bool            # detected by D455 RGB-D camera
    appearance_score: float = 0.0  # visual owner match score in [0, 1] when in_camera else 0
    torso_heading: Optional[float] = None  # observed torso heading when in_camera
    gt_track_id: int = -1      # evaluator-only audit field; perception MUST NOT read this


@dataclass
class UwbReading:
    """Unitree As2 rt/uwbstate-aligned UWB measurement (2 Hz default)."""

    t_sample: float            # timestamp when UWB actually sampled (s)
    valid: bool                # mirrors joy_mode != 0
    distance_m: float          # measured range (m) with +/-20% perturbation
    bearing_rad: float         # tag bearing in robot body frame (rad) with +/-10% perturbation
    raw_yaw_est_rad: float = 0.0  # official Unitree convention: wrap(bearing + pi/2)
    is_new_sample: bool = False
    is_outlier: bool = False   # evaluator debug flag only


@dataclass
class ObstacleRect:
    """Axis-aligned or oriented 2D rectangular static obstacle (walls, hedges, fences, pillars)."""

    name: str
    cx: float
    cy: float
    hx: float                  # half-size along local x (m)
    hy: float                  # half-size along local y (m)
    height: float = 1.6        # 3D height for MuJoCo & LOS occlusion (m)
    yaw: float = 0.0           # orientation (rad)
    rgba: Tuple[float, float, float, float] = (0.55, 0.58, 0.62, 1.0)


@dataclass
class ObstacleCircle:
    """Cylindrical/circular static obstacle (trees, bollards, posts)."""

    name: str
    cx: float
    cy: float
    radius: float
    height: float = 1.8
    rgba: Tuple[float, float, float, float] = (0.35, 0.55, 0.38, 1.0)


@dataclass
class SensorFrame:
    """Single-tick sensory package delivered to the perception layer."""

    t: float
    robot: RobotState
    detections: List[PedestrianObs]
    uwb: UwbReading
    local_map: Any             # ObstacleGrid instance (from local_map.py)


@dataclass
class TrackedPerson:
    """EKF-tracked pedestrian state output by perception."""

    track_id: int
    x: float
    y: float
    vx: float
    vy: float
    heading: float
    omega: float
    in_lidar: bool
    in_camera: bool
    age_since_seen: float
    uwb_score: float = 999.0
    visual_conf: float = 0.0
    gt_track_id: int = -1      # propagated strictly for offline ID-accuracy evaluation


@dataclass
class TrackedWorld:
    """Structured perception output consumed by the upper-layer planner."""

    t: float
    robot: RobotState
    owner: Optional[TrackedPerson]
    owner_locked: bool
    owner_in_lidar: bool
    owner_in_camera: bool
    time_since_owner_seen: float
    time_since_visual_refresh: float
    uwb_residual_m: float
    uwb_watchdog_alert: bool
    uwb_coarse_bearing_rad: Optional[float]  # robot body frame bearing from UWB when valid
    uwb_coarse_range_m: Optional[float]
    crowd: List[TrackedPerson] = field(default_factory=list)
    local_map: Any = None
    last_seen_owner_pos: Optional[Tuple[float, float]] = None
    last_seen_edge_sign: float = 1.0  # +1 left, -1 right
    # v2 UWB weak-tether & online conformal re-observation feedback (strictly causal)
    uwb_tether_excess_m: float = 0.0
    uwb_prev_tether_excess_m: float = 0.0
    reobs_innovation_m: Optional[float] = None
    reobs_prev_blind_s: float = 0.0
    uwb_bearing_reliable: bool = True


@dataclass
class UncertaintyOutput:
    """Outputs of the 3-equation Conformal Reachable Error Envelope U(t)."""

    u: float = 0.0                    # Normalized speed-breathing control signal in [0, 1]
    r_unc_m: float = 0.0              # Spatial collision-inflation radius (m); strictly 0 when tau == 0
    r_eval_m: float = 0.0             # Committed lookahead evaluation radius (m)
    r_eff_m: float = 0.35             # Effective anti-ID-switch error budget (m)
    r_kin_m: float = 0.0              # Kinematic dispersion radius at current tau (m)
    e_tether_filtered_m: float = 0.0  # 3-way min filtered UWB tether excess (m)
    rho_branch: float = 0.0           # Forward single-sided lateral expansion ratio in [0, 1]
    q_k: float = 1.0                  # Online Conformal PID quantile tracking scale factor
    tau_unobs_s: float = 0.0          # Unobserved duration tau (s)


@dataclass
class CandidateDebug:
    """Diagnostic record for a sampled candidate pose."""

    x: float
    y: float
    yaw: float
    r: float
    theta_deg: float
    feasible: bool
    reject_reason: str = ""
    cost: float = float("inf")


@dataclass
class GoalPoseCmd:
    """Upper-layer pose command sent to SCAN-Planner / local obstacle avoidance."""

    x_goal: float
    y_goal: float
    yaw_goal: float
    state: FSMState
    yaw_mode: YawMode = YawMode.TANGENT
    is_glance: bool = False
    preferred_side: int = 1    # +1 left, -1 right
    lead_time_s: float = 0.0
    corridor_width_m: float = 10.0
    alert_events: List[AlertEvent] = field(default_factory=list)
    debug: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MVConfig:
    """Master configuration calibrated to Unitree As2 + Hesai 128 + D455 + 2Hz UWB + SCAN-Planner."""

    # Simulation & control timing
    dt: float = 0.1  # 10 Hz control/LiDAR loop

    # Unitree As2 + SCAN-Planner geometry & kinematics
    robot_radius: float = 0.36
    twin_cyl_radius: float = 0.25       # SCAN-Planner advanced_param.xml
    twin_cyl_offset: float = 0.18       # SCAN-Planner advanced_param.xml
    holonomic_yaw: bool = False         # Default: tangent tracking (confirmed by user)
    max_vx: float = 1.50                # Outdoor As2 cruise speed (m/s); calibrated for catching margin & twin-cylinder safety
    max_vy: float = 0.35                # SCAN-Planner closed_loop_controller.cpp
    max_vyaw: float = 1.0               # SCAN-Planner kMaxVYawLimit = 1.0 rad/s
    max_acc: float = 1.2                # m/s^2
    heading_error_threshold_rad: float = 0.80  # SCAN-Planner freeze-and-turn threshold (~45.8 deg)
    time_forward_s: float = 0.80        # SCAN-Planner B-spline tangent lookahead
    kp_pos: float = 1.1
    kp_yaw: float = 1.8
    finish_dist_m: float = 0.15

    # Hesai 128-line forward-hemisphere LiDAR (measured from as2_viz_remote rosbag)
    lidar_pos_body: Tuple[float, float, float] = (0.283, 0.0, 0.078)
    lidar_pitch_down_deg: float = 7.7
    lidar_fov_half_deg: float = 95.0        # Solid physical coverage in human slice (±95 deg; tail to ±105 deg)
    lidar_safe_fov_half_deg: float = 88.0   # Safe tracking margin inside Hesai ±95° (tail ±105°) dome
    lidar_edge_warn_deg: float = 78.0       # Trigger proactive margin boost only near outer edge
    lidar_max_range_m: float = 20.0
    lidar_pos_noise_std_m: float = 0.03

    # RealSense D455 head camera (86x57 deg RGB, 87x58 deg Depth)
    cam_pos_body: Tuple[float, float, float] = (0.315, 0.0, 0.152)
    cam_rgb_hfov_half_deg: float = 43.0     # 86.0 deg horizontal RGB FOV
    cam_rgb_safe_hfov_half_deg: float = 38.0
    cam_depth_hfov_half_deg: float = 43.5   # 87.0 deg horizontal Depth FOV
    cam_max_range_m: float = 8.0
    cam_pos_noise_std_m: float = 0.04

    # Unitree As2 UWB (rt/uwbstate): 2 Hz, +/-20% range perturbation, +/-10% angle perturbation
    uwb_hz: float = 2.0
    uwb_range_rel_noise: float = 0.20       # +/-20% relative distance perturbation
    uwb_angle_rel_noise: float = 0.10       # +/-10% of pi (+/-18.0 deg) angle perturbation
    uwb_outlier_prob: float = 0.05          # 5% multipath spike probability
    uwb_outlier_range_m: float = 0.90
    uwb_window_s: float = 3.5               # 7 samples at 2 Hz for robust Huber median
    uwb_huber_delta_m: float = 0.45
    uwb_angle_weight: float = 0.80
    uwb_corr_weight: float = 0.35
    uwb_lock_threshold: float = 0.65
    uwb_lock_margin: float = 0.15
    uwb_watchdog_thresh_m: float = 0.85
    uwb_watchdog_duration_s: float = 2.5
    uwb_bearing_gate_deg: float = 60.0      # Reject consecutive bearing jumps (>60 deg) as 180 deg PDOA mirror flips
    uwb_range_only_std_m: float = 0.18      # Radial std for 1D range-only EKF update when UWB bearing is mirror-flipped
    uwb_yaw_offset_rad: float = -0.5 * math.pi  # Raw Unitree UWB (0=right, +pi/2=front) -> robot forward frame offset
    uwb_yaw_sign: float = 1.0               # +1 CCW, -1 CW for wrap(uwb_yaw_sign * raw_yaw_est + uwb_yaw_offset_rad)

    # Human prediction & adaptive lead (calibrated to cancel SCAN-Planner ~1/kp_pos steady-state lag)
    pred_horizon_s: float = 1.6
    pred_omega_delta: float = 0.35
    pred_omega_sigma: float = 0.35
    pred_omega_max: float = 1.2
    lead_tau_0_s: float = 1.50
    lead_v_nom_mps: float = 1.0
    lead_tau_max_s: float = 1.85
    stationary_speed_mps: float = 0.15

    # Three-FOV candidate sampling & safety constraints
    desired_dist_m: float = 1.65
    candidate_radii_m: Tuple[float, ...] = (1.20, 1.50, 1.80, 2.05)
    candidate_theta_step_deg: float = 10.0
    min_front_exclude_deg: float = 42.0     # Avoid pure 0 deg follow-ahead while walking
    obstacle_clearance_m: float = 0.42
    human_corridor_horizon_s: float = 0.8
    human_corridor_clearance_m: float = 0.72
    human_min_dist_m: float = 0.85
    move_blind_limit_deg: float = 80.0      # Hard prohibition against blind rear movement
    comfort_oblique_deg: float = 50.0       # Normal oblique cap (holonomic mode)
    glance_oblique_deg: float = 75.0        # Relaxed oblique cap during Active Glance

    # Preferred accompaniment sectors (auto-adapted to tangent vs holonomic mode)
    tangent_cruise_theta_min_deg: float = 90.0   # Side-by-side around p_lead -> human at ~70-85° inside Hesai ±95°!
    tangent_cruise_theta_max_deg: float = 104.0  # Firmly inside human peripheral awareness (±110°)
    holonomic_cruise_theta_min_deg: float = 60.0
    holonomic_cruise_theta_max_deg: float = 88.0
    stationary_theta_min_deg: float = 55.0
    stationary_theta_max_deg: float = 85.0
    narrow_corridor_width_m: float = 1.65
    narrow_exit_width_m: float = 2.05
    narrow_exit_dwell_s: float = 0.9
    reentry_stage1_theta_deg: float = 112.0
    reentry_stage1_radius_m: float = 1.60

    # Cost weights & hysteresis
    w_human_fov: float = 4.2
    w_robot_fov: float = 2.4
    w_dist: float = 1.8
    w_crowd: float = 2.5
    w_travel: float = 0.45
    w_cont: float = 0.45
    w_wayfinding: float = 0.0               # Optional derived wayfinding heading bias
    preferred_side: int = 1                 # +1 left of human, -1 right of human
    wayfinding_dir_rad: Optional[float] = None
    hysteresis_keep_delta: float = 0.35
    hysteresis_side_delta: float = 0.90
    side_switch_confirm_frames: int = 3
    side_dwell_s: float = 1.0

    # Active Glance & 4-state recovery thresholds
    enable_active_glance: bool = True
    visual_refresh_timeout_s: float = 6.5
    glance_duration_s: float = 0.40
    glance_cooldown_s: float = 4.5
    crowd_ambiguity_dist_m: float = 1.35
    loss_reacquire_timeout_s: float = 0.4
    reacquire_uwb_max_dist_m: float = 3.2
    reacquire_max_duration_s: float = 2.2
    breadcrumb_scan_timeout_s: float = 4.0
    long_stop_alert_s: float = 6.0

    # Ablation switches (all True for full method)
    use_closed_form_yaw: bool = True
    use_sliding_window_uwb: bool = True
    use_narrow_relaxation_and_reentry: bool = True
    use_breadcrumb_recovery: bool = True

    # v2 Intermittent Observation, Speed Breathing & Conformal Reachable Error Envelope
    use_speed_breathing: bool = True        # True: v2 speed breathing; False: v1 strict frame-by-frame Hesai
    use_uwb_tether_boost: bool = True       # Enable 2 Hz UWB weak-tether excess term
    use_conformal_uq: bool = True           # Enable online Conformal PID quantile tracking q_k
    use_env_risk_modulation: bool = True    # Enable branch expansion rho_branch & dual-body crowd budget r_eff

    owner_coast_max_s: float = 8.5          # Keep unseen owner EKF track coasting with inertia during blind window
    breathing_lost_timeout_s: float = 7.5   # Max blind time in clear LOS before declaring TARGET_LOST
    occlusion_lost_timeout_s: float = 0.45  # Fast lost transition when static obstacle blocks owner LOS

    # UWB weak-tether tolerance margins (Section 4.1.2)
    uwb_tether_eps0_m: float = 0.08
    uwb_tether_eps_beta0_rad: float = 0.05

    # 3-Equation Conformal Reachable Error Envelope parameters (Section 4.2)
    uq_sigma_v_mps: float = 0.09
    uq_a_perp_0_mps2: float = 0.16
    uq_da_branch_mps2: float = 0.35
    uq_omega_gain: float = 0.70
    uq_branch_dw0_m: float = 0.60
    uq_branch_dw_scale_m: float = 1.80
    uq_branch_lookahead_m: float = 2.20
    uq_a_max_mps2: float = 2.50
    uq_eps0_m: float = 0.05
    uq_r0_m: float = 0.04
    uq_tau_min_cal_s: float = 0.50
    uq_alpha: float = 0.10
    uq_gamma: float = 0.15
    uq_q_min: float = 0.70
    uq_q_max: float = 1.80
    uq_tau_look_s: float = 0.70
    uq_t_max_s: float = 6.5
    uq_r_budget_m: float = 1.50
    uq_r_min_m: float = 0.11
    uq_r_body_m: float = 0.30

    # Speed-Breathing continuous angle & distance modulation (Section 4.3.2)
    breathing_theta_front_deg: float = 48.0
    breathing_theta_obs_deg: float = 98.0
    breathing_u_low: float = 0.65
    breathing_dist_eta: float = 0.80
    corridor_unc_max_m: float = 1.25
