"""MuJoCo 3D closed-loop simulation runner & multi-panel visualizer for Unitree As2.

Runs any planner (`MutualVisibilityPlanner` or baseline) inside a real MuJoCo 3D
outdoor scene with:
- Unitree As2 MJCF (`as2.xml`) + kinematic trot gait
- Real 3D Hesai 128-line `mj_ray` LOS occlusion & horizontal slice scan
- Real offscreen `d455_color` RGB & `d455_depth` rendering from As2's head
- 2 Hz UWB with +/-20% range & +/-10% angle perturbation
- SCAN-Planner twin-cylinder tangent/holonomic executor
- Full episode metrics + optional 4-panel MP4 demo video recording
"""

from __future__ import annotations

import math
import os
import pathlib
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

from mv_follow.types import (
    FSMState,
    GoalPoseCmd,
    HumanGroundTruth,
    MVConfig,
    RobotState,
    SensorFrame,
    TrackedWorld,
    wrap_angle,
)
from mujoco_sim.scene_builder import (
    Hesai128Raycaster,
    build_as2_outdoor_xml,
    set_as2_kinematic_pose,
    set_mocap_pose,
)


@dataclass
class EpisodeMetrics:
    """Comprehensive quantitative metrics for a single outdoor accompaniment rollout."""

    scenario_name: str
    method_name: str
    steps: int
    duration_s: float
    # Mutual visibility & perception
    mvr_front90: float              # Robot in human ±90° AND human in Hesai ±95° AND LOS clear
    mvr_peripheral110: float        # Robot in human ±110° (natural glance-free side) AND human in Hesai ±85° AND LOS clear
    lidar_owner_vis_rate: float     # Owner visible in Hesai 128-line dome
    camera_owner_vis_rate: float    # Owner visible in RealSense D455 RGB (±43.0°)
    active_glance_count: int
    uwb_id_accuracy: float          # Fraction of locked steps where tracked owner == true owner
    # Safety & blind-zone compliance
    static_collisions: int
    owner_collisions: int
    crowd_collisions: int
    collision_free: bool
    blind_zone_violations: int
    blind_zone_violation_rate: float
    # Tracking comfort & responsiveness
    dist_rmse_m: float
    mean_dist_m: float
    too_close_rate: float           # Fraction of steps with dist < 0.80 m
    side_switches: int
    narrow_mvr_recovery_s: float    # Mean recovery time after exiting narrow corridor / occlusion
    corner_reacquired: bool
    mean_plan_ms: float
    max_plan_ms: float
    fsm_counts: Dict[str, int] = field(default_factory=dict)
    # v2 intermittent-observation & speed-breathing metrics (legacy aliases retained)
    hvr_front90: float = 0.0        # Human front +/-90 deg visibility rate (theta_h <= 90 & los_ok)
    hvr_periph110: float = 0.0      # Human peripheral +/-110 deg visibility rate (theta_h <= 110 & los_ok)
    btr_35cm: float = 0.0           # Bounded-error tracking rate (locked, right ID, err <= 0.35m)
    owner_pos_rmse_m: float = 0.0   # RMSE (m) of causal owner pos estimate (1.0m penalty if unlocked)
    star_rate: float = 0.0          # Spatio-Temporal Accompaniment Rate (HVR90 & BTR35 & step_safe)
    mean_uq_u: float = 0.0          # Mean normalized uncertainty u(t)
    breathing_cycles: int = 0       # Blind->observed Hesai refresh transitions during COUPLED_FOLLOW
    # Authoritative published HRI, Proxemics, RPF & Conformal UQ metrics
    mean_rel_angle_deg: float = 0.0  # LBGP / Leisiazar / Repiso: mean |theta_h| (deg, [0, 180])
    std_rel_angle_deg: float = 0.0   # Std of |theta_h| (deg)
    sisbot_vis_cost: float = 0.0     # Sisbot et al. (IEEE T-RO 2007): mean (theta_h/180)^2 if los_ok else 1.0
    nasa_hfov95_rate: float = 0.0    # NASA-STD-3001 Vol.2: theta_h <= 95 deg & los_ok
    nasa_hfov60_rate: float = 0.0    # NASA-STD-3001 Vol.2: theta_h <= 60 deg & los_ok (binocular)
    tin_tperson: float = 0.0         # Follow-Bench / Hall (1966): owner surface dist in [0.45, 1.20] m
    tin_private: float = 0.0         # Follow-Bench / Hall (1966): any crowd surface dist < 0.45 m
    mean_jerk_mps3: float = 0.0      # Follow-Bench: mean ||d^2 v_world / dt^2|| (m/s^3)
    owner_pos_p95_m: float = 0.0     # 95th percentile of causal owner localization error (m)
    conformal_coverage: float = 1.0  # Angelopoulos et al. (NeurIPS 2023): empirical blind reobs coverage
    conformal_cal_events: int = 0    # Number of valid blind re-observation calibration events

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scenario": self.scenario_name,
            "method": self.method_name,
            "steps": self.steps,
            "duration_s": round(self.duration_s, 2),
            "mean_rel_angle_deg": round(self.mean_rel_angle_deg, 2),
            "std_rel_angle_deg": round(self.std_rel_angle_deg, 2),
            "sisbot_vis_cost": round(self.sisbot_vis_cost, 4),
            "nasa_hfov95_rate": round(self.nasa_hfov95_rate, 4),
            "nasa_hfov60_rate": round(self.nasa_hfov60_rate, 4),
            "tin_tperson": round(self.tin_tperson, 4),
            "tin_private": round(self.tin_private, 4),
            "mean_jerk_mps3": round(self.mean_jerk_mps3, 3),
            "owner_pos_p95_m": round(self.owner_pos_p95_m, 3),
            "conformal_coverage": round(self.conformal_coverage, 4),
            "conformal_cal_events": self.conformal_cal_events,
            "hvr_front90": round(self.hvr_front90, 4),
            "hvr_periph110": round(self.hvr_periph110, 4),
            "btr_35cm": round(self.btr_35cm, 4),
            "owner_pos_rmse_m": round(self.owner_pos_rmse_m, 3),
            "star_rate": round(self.star_rate, 4),
            "mean_uq_u": round(self.mean_uq_u, 4),
            "breathing_cycles": self.breathing_cycles,
            "mvr_front90": round(self.mvr_front90, 4),
            "mvr_peripheral110": round(self.mvr_peripheral110, 4),
            "lidar_vis": round(self.lidar_owner_vis_rate, 4),
            "cam_vis": round(self.camera_owner_vis_rate, 4),
            "glances": self.active_glance_count,
            "uwb_id_acc": round(self.uwb_id_accuracy, 4),
            "static_col": self.static_collisions,
            "owner_col": self.owner_collisions,
            "crowd_col": self.crowd_collisions,
            "collision_free": self.collision_free,
            "blind_viol": self.blind_zone_violations,
            "blind_viol_rate": round(self.blind_zone_violation_rate, 4),
            "dist_rmse_m": round(self.dist_rmse_m, 3),
            "mean_dist_m": round(self.mean_dist_m, 3),
            "too_close_rate": round(self.too_close_rate, 4),
            "side_switches": self.side_switches,
            "recovery_s": round(self.narrow_mvr_recovery_s, 2),
            "corner_reacquired": self.corner_reacquired,
            "mean_plan_ms": round(self.mean_plan_ms, 2),
            "max_plan_ms": round(self.max_plan_ms, 2),
            "fsm_counts": self.fsm_counts,
        }


def _draw_tactical_topdown(
    canvas_w: int,
    canvas_h: int,
    scenario_grid: Any,
    robot: RobotState,
    actors: List[HumanGroundTruth],
    world: TrackedWorld,
    cmd: GoalPoseCmd,
    frame: SensorFrame,
    ray_hits: np.ndarray,
    robot_trail: List[Tuple[float, float]],
    owner_trail: List[Tuple[float, float]],
    cfg: MVConfig,
) -> np.ndarray:
    """Render a crisp 2D tactical bird's-eye overlay with Hesai dome, D455 cone, UWB, and FSM."""
    img = np.full((canvas_h, canvas_w, 3), 24, dtype=np.uint8)

    # Center camera around midpoint of robot and owner (or robot if lost)
    owner_gt = next((a for a in actors if a.is_owner), None)
    cx_w = 0.5 * (robot.x + owner_gt.x) if owner_gt else robot.x
    cy_w = 0.5 * (robot.y + owner_gt.y) if owner_gt else robot.y
    span_m = 13.0
    scale = min(canvas_w, canvas_h) / span_m

    def w2p(x: float, y: float) -> Tuple[int, int]:
        px = int(round(canvas_w * 0.5 + (x - cx_w) * scale))
        py = int(round(canvas_h * 0.5 - (y - cy_w) * scale))
        return px, py

    # Subtle 1m metric grid
    gx0 = int(math.floor(cx_w - span_m))
    gx1 = int(math.ceil(cx_w + span_m))
    gy0 = int(math.floor(cy_w - span_m))
    gy1 = int(math.ceil(cy_w + span_m))
    for gx in range(gx0, gx1 + 1):
        cv2.line(img, w2p(gx, gy0), w2p(gx, gy1), (38, 42, 48), 1)
    for gy in range(gy0, gy1 + 1):
        cv2.line(img, w2p(gx0, gy), w2p(gx1, gy), (38, 42, 48), 1)

    # Static obstacles
    for r in getattr(scenario_grid, "rects", []):
        corners_local = np.array(
            [[-r.hx, -r.hy], [r.hx, -r.hy], [r.hx, r.hy], [-r.hx, r.hy]], dtype=np.float64
        )
        c, s = math.cos(r.yaw), math.sin(r.yaw)
        rot = np.array([[c, -s], [s, c]])
        pts = np.array([w2p(p[0] + r.cx, p[1] + r.cy) for p in corners_local @ rot.T], dtype=np.int32)
        cv2.fillPoly(img, [pts], (95, 102, 112))
        cv2.polylines(img, [pts], True, (150, 158, 168), 1)
    for c_obs in getattr(scenario_grid, "circles", []):
        cv2.circle(img, w2p(c_obs.cx, c_obs.cy), max(2, int(round(c_obs.radius * scale))), (70, 115, 78), -1)
        cv2.circle(img, w2p(c_obs.cx, c_obs.cy), max(2, int(round(c_obs.radius * scale))), (120, 175, 130), 1)

    # Hesai 128-line ±95 deg forward hemisphere & D455 ±43.0 deg camera cone
    overlay = img.copy()
    rp = w2p(robot.x, robot.y)
    # Hesai ±95 deg wedge (radius 4.5 m visual)
    lidar_r_px = int(round(4.5 * scale))
    # OpenCV ellipse angles are clockwise from +X (screen right), while math yaw is CCW -> negate degrees!
    yaw_deg_cv = -math.degrees(robot.yaw)
    cv2.ellipse(
        overlay,
        rp,
        (lidar_r_px, lidar_r_px),
        yaw_deg_cv,
        -cfg.lidar_fov_half_deg,
        cfg.lidar_fov_half_deg,
        (90, 75, 30),
        -1,
    )
    # D455 ±43.0 deg RGB wedge (radius 4.0 m visual)
    cam_r_px = int(round(4.0 * scale))
    cv2.ellipse(
        overlay,
        rp,
        (cam_r_px, cam_r_px),
        yaw_deg_cv,
        -cfg.cam_rgb_hfov_half_deg,
        cfg.cam_rgb_hfov_half_deg,
        (140, 110, 35),
        -1,
    )
    cv2.addWeighted(overlay, 0.35, img, 0.65, 0.0, img)

    # Hesai 3D ray hits
    for hp in ray_hits:
        cv2.circle(img, w2p(float(hp[0]), float(hp[1])), 2, (210, 220, 90), -1)

    # Trails
    if len(owner_trail) >= 2:
        pts = np.array([w2p(x, y) for x, y in owner_trail[-120:]], dtype=np.int32)
        cv2.polylines(img, [pts], False, (60, 120, 235), 2)
    if len(robot_trail) >= 2:
        pts = np.array([w2p(x, y) for x, y in robot_trail[-120:]], dtype=np.int32)
        cv2.polylines(img, [pts], False, (80, 220, 130), 2)

    # Predicted owner trajectory
    pred_traj = cmd.debug.get("pred_owner_traj", [])
    if len(pred_traj) >= 2:
        pts = np.array([w2p(p[0], p[1]) for p in pred_traj], dtype=np.int32)
        cv2.polylines(img, [pts], False, (0, 185, 255), 2)

    # Noisy 2 Hz UWB point in world coordinates
    if frame.uwb.valid:
        u_ang = robot.yaw + frame.uwb.bearing_rad
        ux = robot.x + frame.uwb.distance_m * math.cos(u_ang)
        uy = robot.y + frame.uwb.distance_m * math.sin(u_ang)
        u_col = (0, 80, 255) if frame.uwb.is_outlier else (0, 220, 255)
        cv2.drawMarker(img, w2p(ux, uy), u_col, cv2.MARKER_DIAMOND, 10, 2)

    # Goal pose
    gp = w2p(cmd.x_goal, cmd.y_goal)
    cv2.circle(img, gp, 6, (60, 240, 110), 2)
    g_end = w2p(cmd.x_goal + 0.55 * math.cos(cmd.yaw_goal), cmd.y_goal + 0.55 * math.sin(cmd.yaw_goal))
    cv2.arrowedLine(img, gp, g_end, (60, 240, 110), 2, tipLength=0.35)

    # Ground-truth actors
    for a in actors:
        ap = w2p(a.x, a.y)
        r_px = max(4, int(round(a.radius * scale)))
        col = (40, 100, 240) if a.is_owner else (180, 140, 80)
        cv2.circle(img, ap, r_px, col, -1)
        h_end = w2p(a.x + 0.65 * math.cos(a.heading), a.y + 0.65 * math.sin(a.heading))
        cv2.arrowedLine(img, ap, h_end, (255, 255, 255), 2, tipLength=0.35)

    # Causal estimated owner pose + Conformal Uncertainty Envelope Circle
    if world.owner is not None:
        ep = w2p(world.owner.x, world.owner.y)
        cv2.drawMarker(img, ep, (255, 235, 60), cv2.MARKER_CROSS, 12, 2)
        cv2.circle(img, ep, 6, (255, 235, 60), 1)
        r_unc = float(cmd.debug.get("uq_r_unc_m", 0.0))
        if r_unc > 0.01:
            r_unc_px = max(4, int(round(r_unc * scale)))
            cv2.circle(img, ep, r_unc_px, (0, 215, 255), 2)

    # Robot twin-cylinder footprint + heading arrow
    for sign in (-1.0, 1.0):
        cx_c = robot.x + sign * cfg.twin_cyl_offset * math.cos(robot.yaw)
        cy_c = robot.y + sign * cfg.twin_cyl_offset * math.sin(robot.yaw)
        cv2.circle(img, w2p(cx_c, cy_c), max(4, int(round(cfg.twin_cyl_radius * scale))), (230, 210, 60), 2)
    r_end = w2p(robot.x + 0.75 * math.cos(robot.yaw), robot.y + 0.75 * math.sin(robot.yaw))
    cv2.arrowedLine(img, rp, r_end, (255, 255, 255), 2, tipLength=0.35)

    # Header HUD
    cv2.putText(img, "Tactical Top-Down (Hesai +-95 / D455 +-43.0 / 2Hz UWB)", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 245), 1, cv2.LINE_AA)
    state_txt = f"FSM: {cmd.state.value} | YawMode: {cmd.yaw_mode.value}"
    if cmd.is_glance:
        state_txt += " [GLANCE]"
    cv2.putText(img, state_txt, (10, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (90, 245, 160), 1, cv2.LINE_AA)
    uq_u = float(cmd.debug.get("uq_u", 0.0))
    r_unc = float(cmd.debug.get("uq_r_unc_m", 0.0))
    q_k = float(cmd.debug.get("uq_q_k", 1.0))
    theta_des = float(cmd.debug.get("theta_des_deg", 0.0))
    cv2.putText(
        img,
        f"u={uq_u:.2f} | r_unc={r_unc:.2f}m | q_k={q_k:.2f} | theta_des={theta_des:.0f}deg",
        (10, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (0, 215, 255),
        1,
        cv2.LINE_AA,
    )
    if cmd.alert_events:
        alert_str = " | ".join(e.code for e in cmd.alert_events[:3])
        cv2.putText(img, f"ALERTS: {alert_str}", (10, canvas_h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (60, 210, 255), 1, cv2.LINE_AA)
    return img


def run_mujoco_episode(
    scenario: Any,
    planner: Any,
    cfg: MVConfig,
    method_name: str = "MV_Tangent",
    seed: int = 42,
    use_mujoco: bool = True,
    record_video_path: Optional[pathlib.Path] = None,
    video_fps: int = 10,
    max_steps: Optional[int] = None,
) -> EpisodeMetrics:
    """Run a full closed-loop episode (optionally inside real 3D MuJoCo with video capture)."""
    from mv_follow.executor import ScanPlannerExecutor
    from mv_follow.sensors import AsymmetricPerception, SensorSimulator

    os.environ.setdefault("MUJOCO_GL", "egl")

    sim_sensor = SensorSimulator(cfg, seed=seed)
    perception = AsymmetricPerception(cfg)
    executor = ScanPlannerExecutor(cfg)

    sim_sensor.reset(seed=seed)
    perception.reset()
    planner.reset()
    robot = RobotState(
        x=scenario.init_robot.x,
        y=scenario.init_robot.y,
        yaw=scenario.init_robot.yaw,
        vx=0.0,
        vy=0.0,
        omega=0.0,
    )
    executor.reset(robot)

    # Optional MuJoCo 3D model, Hesai raycaster, and offscreen renderers
    mj_model = None
    mj_data = None
    raycaster = None
    r_3p = None
    r_rgb = None
    r_dep = None
    cam_3p = None
    writer = None
    panel_w, panel_h = 560, 320
    xml_path = None

    if use_mujoco:
        gen_dir = pathlib.Path("/media/yzc/F/DOGcode/my/follow/follow_ant/mujoco_sim/generated_scenes")
        xml_path = gen_dir / f"{scenario.name}.xml"
        max_crowd = max((len(f) - 1 for f in scenario.frames), default=4)
        cx_s = 0.5 * (scenario.grid.x_min + scenario.grid.x_max)
        cy_s = 0.5 * (scenario.grid.y_min + scenario.grid.y_max)
        build_as2_outdoor_xml(
            xml_path,
            rects=scenario.grid.rects,
            circles=scenario.grid.circles,
            max_crowd=max(4, max_crowd),
            scene_center=(cx_s, cy_s),
        )
        mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
        mj_data = mujoco.MjData(mj_model)
        raycaster = Hesai128Raycaster(mj_model, max_range_m=cfg.lidar_max_range_m)

        if record_video_path is not None:
            record_video_path.parent.mkdir(parents=True, exist_ok=True)
            r_3p = mujoco.Renderer(mj_model, height=panel_h, width=panel_w)
            r_rgb = mujoco.Renderer(mj_model, height=panel_h, width=panel_w)
            r_dep = mujoco.Renderer(mj_model, height=panel_h, width=panel_w)
            r_dep.enable_depth_rendering()
            cam_3p = mujoco.MjvCamera()
            cam_3p.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam_3p.distance = 6.8
            cam_3p.elevation = -34.0
            cam_3p.azimuth = -128.0
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(record_video_path), fourcc, float(video_fps), (panel_w * 2, panel_h * 2))

    # Metric accumulators
    n_frames = len(scenario.frames)
    if max_steps is not None:
        n_frames = min(n_frames, max_steps)

    mvr_front90_cnt = 0
    mvr_periph110_cnt = 0
    hvr_front90_cnt = 0
    hvr_periph110_cnt = 0
    btr_35cm_cnt = 0
    star_cnt = 0
    owner_sq_errs: List[float] = []
    owner_errs: List[float] = []
    uq_u_vals: List[float] = []
    breathing_cycles = 0
    prev_in_lidar: Optional[bool] = None
    prev_r_unc_m: float = 0.0
    conformal_events = 0
    conformal_covered = 0
    theta_h_vals: List[float] = []
    sisbot_costs: List[float] = []
    nasa95_cnt = 0
    nasa60_cnt = 0
    tin_tperson_cnt = 0
    tin_private_cnt = 0
    world_vels: List[np.ndarray] = []
    lidar_vis_cnt = 0
    cam_vis_cnt = 0
    glance_cnt = 0
    prev_glance = False
    uwb_locked_steps = 0
    uwb_correct_id_steps = 0

    static_col = 0
    owner_col = 0
    crowd_col = 0
    blind_viol = 0

    dists: List[float] = []
    too_close_cnt = 0
    side_switches = 0
    prev_side_sign = 0
    plan_times_ms: List[float] = []
    fsm_counts: Dict[str, int] = {}

    # Recovery tracking (after narrow/corner loss)
    in_degraded = False
    degraded_exit_t: Optional[float] = None
    recovery_durations: List[float] = []
    saw_corner_loss = False
    corner_reacquired = True

    robot_trail: List[Tuple[float, float]] = []
    owner_trail: List[Tuple[float, float]] = []

    try:
        for step_idx in range(n_frames):
            t = step_idx * cfg.dt
            actors = scenario.frames[step_idx]
            owner_gt = next((a for a in actors if a.is_owner), actors[0])
            crowd_gt = [a for a in actors if not a.is_owner]

            # Update 3D MuJoCo scene poses BEFORE sensing so mj_ray & D455 are 100% synced
            external_los_fn = None
            ray_hits = np.zeros((0, 2), dtype=np.float64)
            if use_mujoco and mj_model is not None and mj_data is not None and raycaster is not None:
                set_as2_kinematic_pose(mj_data, robot, t)
                set_mocap_pose(mj_model, mj_data, "human_owner", owner_gt.x, owner_gt.y, 0.0, owner_gt.heading)
                for ci in range(max(4, len(crowd_gt))):
                    if ci < len(crowd_gt):
                        ca = crowd_gt[ci]
                        set_mocap_pose(mj_model, mj_data, f"human_crowd_{ci}", ca.x, ca.y, 0.0, ca.heading)
                    else:
                        set_mocap_pose(mj_model, mj_data, f"human_crowd_{ci}", -45.0 - 2.0 * ci, -45.0, 0.0, 0.0)
                mujoco.mj_forward(mj_model, mj_data)

                owner_bid = raycaster.owner_body_id

                def _mj_los(origin_xy: Tuple[float, float], target_xy: Tuple[float, float], is_owner_hint: bool = False) -> bool:
                    bid = owner_bid if is_owner_hint else -1
                    return raycaster.check_los_3d(mj_data, target_xy, target_body_id=bid)

                external_los_fn = _mj_los
                if record_video_path is not None:
                    ray_hits, _ = raycaster.scan_2d_slice(mj_data, robot.yaw, num_rays=65, fov_half_deg=cfg.lidar_fov_half_deg)

            # 1. Sense
            frame = sim_sensor.sense(t, robot, actors, scenario.grid, external_los_fn=external_los_fn)

            # 2. Perceive
            world = perception.update(frame)

            # 3. Plan (timed)
            t0 = time.perf_counter()
            cmd = planner.plan(world)
            plan_ms = (time.perf_counter() - t0) * 1000.0
            plan_times_ms.append(plan_ms)

            # Update 3D tactical markers for video
            if use_mujoco and mj_model is not None and mj_data is not None and record_video_path is not None:
                set_mocap_pose(mj_model, mj_data, "goal_marker", cmd.x_goal, cmd.y_goal, 0.02, cmd.yaw_goal)
                if frame.uwb.valid:
                    u_ang = robot.yaw + frame.uwb.bearing_rad
                    ux = robot.x + frame.uwb.distance_m * math.cos(u_ang)
                    uy = robot.y + frame.uwb.distance_m * math.sin(u_ang)
                    set_mocap_pose(mj_model, mj_data, "uwb_marker", ux, uy, 0.08, 0.0)
                mujoco.mj_forward(mj_model, mj_data)

            # 4. Ground-truth evaluation metrics at current step
            dx_rh = robot.x - owner_gt.x
            dy_rh = robot.y - owner_gt.y
            dist_rh = math.hypot(dx_rh, dy_rh)
            dists.append(dist_rh)
            if dist_rh < 0.80:
                too_close_cnt += 1

            theta_h = abs(math.degrees(wrap_angle(math.atan2(dy_rh, dx_rh) - owner_gt.heading)))
            side_sign = 1 if wrap_angle(math.atan2(dy_rh, dx_rh) - owner_gt.heading) >= 0 else -1
            if prev_side_sign != 0 and side_sign != prev_side_sign and theta_h < 155.0:
                side_switches += 1
            if theta_h < 155.0:
                prev_side_sign = side_sign

            # Bearing of owner in robot frame from actual Hesai & D455 snout positions
            c_r, s_r = math.cos(robot.yaw), math.sin(robot.yaw)
            lidar_ox = robot.x + c_r * cfg.lidar_pos_body[0] - s_r * cfg.lidar_pos_body[1]
            lidar_oy = robot.y + s_r * cfg.lidar_pos_body[0] + c_r * cfg.lidar_pos_body[1]
            cam_ox = robot.x + c_r * cfg.cam_pos_body[0] - s_r * cfg.cam_pos_body[1]
            cam_oy = robot.y + s_r * cfg.cam_pos_body[0] + c_r * cfg.cam_pos_body[1]

            dlx, dly = owner_gt.x - lidar_ox, owner_gt.y - lidar_oy
            dist_lidar = math.hypot(dlx, dly)
            bearing_owner = abs(math.degrees(wrap_angle(math.atan2(dly, dlx) - robot.yaw)))
            los_lidar = scenario.grid.line_of_sight(lidar_ox, lidar_oy, owner_gt.x, owner_gt.y, pad_m=0.02)
            if external_los_fn is not None:
                los_lidar = los_lidar and external_los_fn((lidar_ox, lidar_oy), (owner_gt.x, owner_gt.y), True)

            dcx, dcy = owner_gt.x - cam_ox, owner_gt.y - cam_oy
            dist_cam = math.hypot(dcx, dcy)
            bearing_cam = abs(math.degrees(wrap_angle(math.atan2(dcy, dcx) - robot.yaw)))
            los_cam = scenario.grid.line_of_sight(cam_ox, cam_oy, owner_gt.x, owner_gt.y, pad_m=0.02)
            if external_los_fn is not None:
                los_cam = los_cam and external_los_fn((cam_ox, cam_oy), (owner_gt.x, owner_gt.y), True)

            los_ok = scenario.grid.line_of_sight(robot.x, robot.y, owner_gt.x, owner_gt.y, pad_m=0.02)
            if external_los_fn is not None:
                los_ok = los_ok and external_los_fn((robot.x, robot.y), (owner_gt.x, owner_gt.y), True)

            in_hesai_edge = los_lidar and dist_lidar <= cfg.lidar_max_range_m and bearing_owner <= cfg.lidar_fov_half_deg
            in_hesai_safe = los_lidar and dist_lidar <= cfg.lidar_max_range_m and bearing_owner <= cfg.lidar_safe_fov_half_deg
            in_d455 = los_cam and dist_cam <= cfg.cam_max_range_m and bearing_cam <= cfg.cam_rgb_hfov_half_deg

            if in_hesai_edge:
                lidar_vis_cnt += 1
            if in_d455:
                cam_vis_cnt += 1
            if theta_h <= 90.0 and in_hesai_edge:
                mvr_front90_cnt += 1
            if theta_h <= 112.0 and in_hesai_safe:
                mvr_periph110_cnt += 1

            # v2 & authoritative literature metrics: |theta_h|, Sisbot C_V, NASA HFOV, Proxemics, BTR, Conformal Cov
            theta_h_vals.append(theta_h)
            step_sisbot_cv = ((theta_h / 180.0) ** 2) if los_ok else 1.0
            sisbot_costs.append(step_sisbot_cv)
            if los_ok and theta_h <= 95.0:
                nasa95_cnt += 1
            if los_ok and theta_h <= 60.0:
                nasa60_cnt += 1

            d_surf_owner = dist_rh - owner_gt.radius - cfg.robot_radius
            if 0.45 <= d_surf_owner <= 1.20:
                tin_tperson_cnt += 1
            if crowd_gt:
                min_crowd_surf = min(
                    math.hypot(robot.x - ca.x, robot.y - ca.y) - ca.radius - cfg.robot_radius
                    for ca in crowd_gt
                )
                if min_crowd_surf < 0.45:
                    tin_private_cnt += 1

            hvr90_ok = theta_h <= 90.0 and los_ok
            hvr110_ok = theta_h <= 110.0 and los_ok
            if hvr90_ok:
                hvr_front90_cnt += 1
            if hvr110_ok:
                hvr_periph110_cnt += 1

            owner_err: Optional[float] = None
            btr_ok = False
            if world.owner is not None:
                owner_err = math.hypot(world.owner.x - owner_gt.x, world.owner.y - owner_gt.y)
                if world.owner_locked:
                    owner_errs.append(owner_err)
                    owner_sq_errs.append(owner_err * owner_err)
                    if world.owner.gt_track_id == owner_gt.track_id and owner_err <= 0.35:
                        btr_ok = True
                        btr_35cm_cnt += 1
                else:
                    owner_errs.append(1.0)
                    owner_sq_errs.append(1.0)
            else:
                owner_errs.append(1.0)
                owner_sq_errs.append(1.0)

            if (
                world.reobs_innovation_m is not None
                and world.reobs_prev_blind_s >= cfg.uq_tau_min_cal_s
                and prev_r_unc_m > 0.0
            ):
                conformal_events += 1
                if float(world.reobs_innovation_m) <= prev_r_unc_m + 1e-6:
                    conformal_covered += 1

            uq_u = float(cmd.debug.get("uq_u", 0.0))
            uq_r_unc = float(cmd.debug.get("uq_r_unc_m", 0.0))
            uq_q_k = float(cmd.debug.get("uq_q_k", 1.0))
            theta_des = float(cmd.debug.get("theta_des_deg", 0.0))
            uq_u_vals.append(uq_u)
            prev_r_unc_m = uq_r_unc

            if cmd.state == FSMState.COUPLED_FOLLOW and prev_in_lidar is False and in_hesai_edge:
                breathing_cycles += 1
            prev_in_lidar = in_hesai_edge

            if cmd.is_glance and not prev_glance:
                glance_cnt += 1
            prev_glance = cmd.is_glance

            if world.owner_locked and world.owner is not None:
                uwb_locked_steps += 1
                if world.owner.gt_track_id == owner_gt.track_id:
                    uwb_correct_id_steps += 1

            st_key = cmd.state.value
            fsm_counts[st_key] = fsm_counts.get(st_key, 0) + 1

            # Track narrow/corner recovery latency
            if cmd.state in (FSMState.NARROW_SINGLE_FILE, FSMState.IN_PLACE_REACQUIRE, FSMState.CORNER_BREADCRUMB):
                in_degraded = True
                if cmd.state == FSMState.CORNER_BREADCRUMB:
                    saw_corner_loss = True
                    corner_reacquired = False
                degraded_exit_t = None
            else:
                if in_degraded:
                    in_degraded = False
                    degraded_exit_t = t
                    if saw_corner_loss and in_hesai_edge:
                        corner_reacquired = True
                if degraded_exit_t is not None and theta_h <= 112.0 and in_hesai_safe:
                    recovery_durations.append(t - degraded_exit_t)
                    degraded_exit_t = None
                if saw_corner_loss and not corner_reacquired and in_hesai_edge:
                    corner_reacquired = True

            robot_trail.append((robot.x, robot.y))
            owner_trail.append((owner_gt.x, owner_gt.y))

            # Render 4-panel video frame
            if writer is not None and r_3p is not None and r_rgb is not None and r_dep is not None and cam_3p is not None:
                # 1. Top-left: 3rd-person MuJoCo 3D view
                cam_3p.lookat[:] = [0.5 * (robot.x + owner_gt.x), 0.5 * (robot.y + owner_gt.y), 0.65]
                r_3p.update_scene(mj_data, camera=cam_3p)
                img_3p = cv2.cvtColor(r_3p.render(), cv2.COLOR_RGB2BGR)
                cv2.putText(img_3p, f"MuJoCo 3D | {scenario.name} | {method_name} | t={t:.1f}s", (10, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (20, 20, 20), 2, cv2.LINE_AA)
                cv2.putText(img_3p, f"MuJoCo 3D | {scenario.name} | {method_name} | t={t:.1f}s", (10, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

                # 2. Top-right: Tactical top-down overlay
                img_tac = _draw_tactical_topdown(
                    panel_w, panel_h, scenario.grid, robot, actors, world, cmd, frame,
                    ray_hits, robot_trail, owner_trail, cfg,
                )

                # 3. Bottom-left: Real As2 D455 RGB camera view
                r_rgb.update_scene(mj_data, camera="d455_color")
                img_rgb = cv2.cvtColor(r_rgb.render(), cv2.COLOR_RGB2BGR)
                cv2.putText(img_rgb, f"As2 Head D455 RGB (86x57 deg) | InCam={in_d455}", (10, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.putText(img_rgb, f"As2 Head D455 RGB (86x57 deg) | InCam={in_d455}", (10, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (90, 255, 160) if in_d455 else (180, 200, 255), 1, cv2.LINE_AA)

                # 4. Bottom-right: Real As2 D455 Depth + Telemetry HUD
                r_dep.update_scene(mj_data, camera="d455_depth")
                dep = np.array(r_dep.render(), dtype=np.float32)
                d_norm = np.clip((dep - 0.15) / (6.0 - 0.15), 0.0, 1.0)
                d_u8 = (255.0 * (1.0 - d_norm)).astype(np.uint8)
                img_dep = cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO)
                # Dark translucent telemetry footer
                cv2.rectangle(img_dep, (0, panel_h - 86), (panel_w, panel_h), (18, 22, 28), -1)
                cv2.putText(img_dep, "As2 Head D455 Depth (87x58 deg)", (10, 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
                dist_txt = f"Dist: {dist_rh:.2f}m | "
                theta_txt = f"Theta_h: {theta_h:.0f}deg"
                err_str = f"{owner_err:.2f}m" if owner_err is not None else "LOST"
                est_txt = f" | C_V: {step_sisbot_cv:.2f} | EstErr: {err_str}"
                x_cur = 10
                y_line1 = panel_h - 60
                cv2.putText(img_dep, dist_txt, (x_cur, y_line1), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 240, 245), 1, cv2.LINE_AA)
                x_cur += cv2.getTextSize(dist_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)[0][0]
                theta_col = (90, 255, 140) if theta_h <= 95.0 else (120, 210, 255)
                cv2.putText(img_dep, theta_txt, (x_cur, y_line1), cv2.FONT_HERSHEY_SIMPLEX, 0.43, theta_col, 1, cv2.LINE_AA)
                x_cur += cv2.getTextSize(theta_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)[0][0]
                cv2.putText(img_dep, est_txt, (x_cur, y_line1), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 240, 245), 1, cv2.LINE_AA)
                cv2.putText(
                    img_dep,
                    f"u(t): {uq_u:.2f} | r_unc: {uq_r_unc:.2f}m | q_k: {uq_q_k:.2f} | Theta_des: {theta_des:.0f}deg",
                    (10, panel_h - 36), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (100, 235, 255), 1, cv2.LINE_AA,
                )
                cv2.putText(
                    img_dep,
                    f"Hesai: {'OK' if in_hesai_safe else 'EDGE/LOST'} | Cols(S/O/C): {static_col}/{owner_col}/{crowd_col} | Blind: {blind_viol} | {plan_ms:.1f}ms",
                    (10, panel_h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (120, 255, 160), 1, cv2.LINE_AA,
                )

                top_row = np.hstack([img_3p, img_tac])
                bot_row = np.hstack([img_rgb, img_dep])
                writer.write(np.vstack([top_row, bot_row]))

            # 5. Execute via SCAN-Planner executor & audit safety
            robot, audit = executor.step(robot, cmd, scenario.grid, actors)
            world_vels.append(robot.world_vel.copy())
            s_col = bool(audit.get("static_collision", False))
            o_col = bool(audit.get("owner_collision", False))
            c_col = bool(audit.get("crowd_collision", False))
            b_viol = bool(audit.get("blind_zone_violation", False))
            if s_col:
                static_col += 1
            if o_col:
                owner_col += 1
            if c_col:
                crowd_col += 1
            if b_viol:
                blind_viol += 1
            step_safe = not (s_col or o_col or c_col or b_viol)
            if hvr90_ok and btr_ok and step_safe:
                star_cnt += 1
    finally:
        if writer is not None:
            writer.release()
        for r_obj in (r_3p, r_rgb, r_dep):
            if r_obj is not None:
                r_obj.close()

    steps = max(1, n_frames)
    dist_arr = np.array(dists, dtype=np.float64)
    dist_rmse = float(np.sqrt(np.mean((dist_arr - cfg.desired_dist_m) ** 2))) if len(dist_arr) else 0.0
    mean_dist = float(np.mean(dist_arr)) if len(dist_arr) else 0.0
    mean_rec = float(np.mean(recovery_durations)) if recovery_durations else 0.0
    uwb_acc = float(uwb_correct_id_steps / uwb_locked_steps) if uwb_locked_steps > 0 else 0.0
    owner_pos_rmse = float(math.sqrt(float(np.mean(owner_sq_errs)))) if owner_sq_errs else 0.0
    owner_pos_p95 = float(np.percentile(owner_errs, 95)) if owner_errs else 0.0
    mean_uq_u = float(np.mean(uq_u_vals)) if uq_u_vals else 0.0
    mean_rel_angle = float(np.mean(theta_h_vals)) if theta_h_vals else 0.0
    std_rel_angle = float(np.std(theta_h_vals)) if theta_h_vals else 0.0
    sisbot_cv = float(np.mean(sisbot_costs)) if sisbot_costs else 0.0
    if len(world_vels) >= 3:
        v_arr = np.asarray(world_vels, dtype=np.float64)
        a_arr = np.diff(v_arr, axis=0) / cfg.dt
        j_arr = np.diff(a_arr, axis=0) / cfg.dt
        mean_jerk = float(np.mean(np.linalg.norm(j_arr, axis=1)))
    else:
        mean_jerk = 0.0
    conf_cov = float(conformal_covered / conformal_events) if conformal_events > 0 else 1.0

    return EpisodeMetrics(
        scenario_name=scenario.name,
        method_name=method_name,
        steps=n_frames,
        duration_s=n_frames * cfg.dt,
        mvr_front90=mvr_front90_cnt / steps,
        mvr_peripheral110=mvr_periph110_cnt / steps,
        lidar_owner_vis_rate=lidar_vis_cnt / steps,
        camera_owner_vis_rate=cam_vis_cnt / steps,
        active_glance_count=glance_cnt,
        uwb_id_accuracy=uwb_acc,
        static_collisions=static_col,
        owner_collisions=owner_col,
        crowd_collisions=crowd_col,
        collision_free=(static_col + owner_col + crowd_col == 0),
        blind_zone_violations=blind_viol,
        blind_zone_violation_rate=blind_viol / steps,
        dist_rmse_m=dist_rmse,
        mean_dist_m=mean_dist,
        too_close_rate=too_close_cnt / steps,
        side_switches=side_switches,
        narrow_mvr_recovery_s=mean_rec,
        corner_reacquired=corner_reacquired,
        mean_plan_ms=float(np.mean(plan_times_ms)) if plan_times_ms else 0.0,
        max_plan_ms=float(np.max(plan_times_ms)) if plan_times_ms else 0.0,
        fsm_counts=fsm_counts,
        hvr_front90=hvr_front90_cnt / steps,
        hvr_periph110=hvr_periph110_cnt / steps,
        btr_35cm=btr_35cm_cnt / steps,
        owner_pos_rmse_m=owner_pos_rmse,
        star_rate=star_cnt / steps,
        mean_uq_u=mean_uq_u,
        breathing_cycles=breathing_cycles,
        mean_rel_angle_deg=mean_rel_angle,
        std_rel_angle_deg=std_rel_angle,
        sisbot_vis_cost=sisbot_cv,
        nasa_hfov95_rate=nasa95_cnt / steps,
        nasa_hfov60_rate=nasa60_cnt / steps,
        tin_tperson=tin_tperson_cnt / steps,
        tin_private=tin_private_cnt / steps,
        mean_jerk_mps3=mean_jerk,
        owner_pos_p95_m=owner_pos_p95,
        conformal_coverage=conf_cov,
        conformal_cal_events=conformal_events,
    )
