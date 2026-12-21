"""Asymmetric multi-FOV sensor simulator and strictly causal perception layer."""

from __future__ import annotations

import inspect
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .types import (
    HumanGroundTruth,
    MVConfig,
    PedestrianObs,
    RobotState,
    SensorFrame,
    TrackedPerson,
    TrackedWorld,
    UwbReading,
    wrap_angle,
)


def _call_external_los(
    fn: Callable[..., bool],
    origin_xy: Tuple[float, float],
    target_xy: Tuple[float, float],
    is_owner: bool,
    arg_count: int,
) -> bool:
    """Invoke external LOS callback supporting both 2-arg and 3-arg signatures."""
    if arg_count >= 3:
        return bool(fn(origin_xy, target_xy, is_owner))
    return bool(fn(origin_xy, target_xy))


def _is_occluded_by_crowd(
    origin_xy: Tuple[float, float],
    target: HumanGroundTruth,
    actors: List[HumanGroundTruth],
    occ_radius: float = 0.25,
) -> bool:
    """Return True if another pedestrian cylinder blocks LOS from origin to target."""
    ox, oy = origin_xy
    vx = target.x - ox
    vy = target.y - oy
    dist = math.hypot(vx, vy)
    if dist < 1e-6:
        return False
    ux, uy = vx / dist, vy / dist
    for other in actors:
        if other.track_id == target.track_id:
            continue
        wx = other.x - ox
        wy = other.y - oy
        proj = wx * ux + wy * uy
        if 0.0 < proj < dist - occ_radius:
            perp = abs(wx * uy - wy * ux)
            if perp < occ_radius:
                return True
    return False


class SensorSimulator:
    """Simulates Unitree As2 Hesai 128-line LiDAR, D455 RGB camera, and 2 Hz noisy UWB."""

    def __init__(self, cfg: MVConfig, seed: int = 42) -> None:
        self.cfg = cfg
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self._last_uwb_t: float = -1e9
        self._held_uwb: Optional[UwbReading] = None

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self._last_uwb_t = -1e9
        self._held_uwb = None

    def sense(
        self,
        t: float,
        robot: RobotState,
        actors: List[HumanGroundTruth],
        local_map: Any,
        external_los_fn: Optional[Callable[..., bool]] = None,
    ) -> SensorFrame:
        """Produce single-tick anonymous detections and 2 Hz sample-and-hold UWB reading."""
        c_r, s_r = math.cos(robot.yaw), math.sin(robot.yaw)
        lidar_ox = robot.x + c_r * self.cfg.lidar_pos_body[0] - s_r * self.cfg.lidar_pos_body[1]
        lidar_oy = robot.y + s_r * self.cfg.lidar_pos_body[0] + c_r * self.cfg.lidar_pos_body[1]
        cam_ox = robot.x + c_r * self.cfg.cam_pos_body[0] - s_r * self.cfg.cam_pos_body[1]
        cam_oy = robot.y + s_r * self.cfg.cam_pos_body[0] + c_r * self.cfg.cam_pos_body[1]

        lidar_half_rad = math.radians(self.cfg.lidar_fov_half_deg)
        cam_half_rad = math.radians(self.cfg.cam_rgb_hfov_half_deg)

        ext_argc = 2
        if external_los_fn is not None:
            try:
                sig = inspect.signature(external_los_fn)
                params = sig.parameters.values()
                if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
                    ext_argc = 3
                else:
                    ext_argc = len(
                        [
                            p
                            for p in params
                            if p.kind
                            in (
                                inspect.Parameter.POSITIONAL_ONLY,
                                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                            )
                        ]
                    )
            except (TypeError, ValueError):
                ext_argc = 3

        raw_dets: List[PedestrianObs] = []
        for actor in actors:
            # Hesai 128-line forward hemisphere check
            dlx, dly = actor.x - lidar_ox, actor.y - lidar_oy
            r_lidar = math.hypot(dlx, dly)
            b_lidar = wrap_angle(math.atan2(dly, dlx) - robot.yaw)
            in_lidar = (
                r_lidar <= self.cfg.lidar_max_range_m
                and abs(b_lidar) <= lidar_half_rad
                and local_map.line_of_sight(lidar_ox, lidar_oy, actor.x, actor.y)
                and not _is_occluded_by_crowd((lidar_ox, lidar_oy), actor, actors, occ_radius=0.25)
            )
            if in_lidar and external_los_fn is not None:
                in_lidar = _call_external_los(
                    external_los_fn,
                    (lidar_ox, lidar_oy),
                    (actor.x, actor.y),
                    actor.is_owner,
                    ext_argc,
                )

            # RealSense D455 RGB camera check
            dcx, dcy = actor.x - cam_ox, actor.y - cam_oy
            r_cam = math.hypot(dcx, dcy)
            b_cam = wrap_angle(math.atan2(dcy, dcx) - robot.yaw)
            in_camera = (
                r_cam <= self.cfg.cam_max_range_m
                and abs(b_cam) <= cam_half_rad
                and local_map.line_of_sight(cam_ox, cam_oy, actor.x, actor.y)
                and not _is_occluded_by_crowd((cam_ox, cam_oy), actor, actors, occ_radius=0.25)
            )
            if in_camera and external_los_fn is not None:
                in_camera = _call_external_los(
                    external_los_fn,
                    (cam_ox, cam_oy),
                    (actor.x, actor.y),
                    actor.is_owner,
                    ext_argc,
                )

            if not (in_lidar or in_camera):
                continue

            noise_std = self.cfg.lidar_pos_noise_std_m if in_lidar else self.cfg.cam_pos_noise_std_m
            x_meas = float(actor.x + self._rng.normal(0.0, noise_std))
            y_meas = float(actor.y + self._rng.normal(0.0, noise_std))
            ref_ox, ref_oy = (lidar_ox, lidar_oy) if in_lidar else (cam_ox, cam_oy)
            range_m = math.hypot(x_meas - ref_ox, y_meas - ref_oy)
            bearing_rad = wrap_angle(math.atan2(y_meas - ref_oy, x_meas - ref_ox) - robot.yaw)

            if in_camera:
                if actor.is_owner:
                    app = float(np.clip(self._rng.normal(0.86, 0.06), 0.55, 1.0))
                else:
                    app = float(np.clip(self._rng.normal(0.22, 0.10), 0.0, 0.55))
                true_torso = actor.torso_heading if actor.torso_heading is not None else actor.heading
                torso_obs: Optional[float] = wrap_angle(
                    true_torso + float(self._rng.normal(0.0, 0.08))
                )
            else:
                app = 0.0
                torso_obs = None

            raw_dets.append(
                PedestrianObs(
                    det_id=0,
                    x=x_meas,
                    y=y_meas,
                    range_m=float(range_m),
                    bearing_rad=float(bearing_rad),
                    in_lidar=bool(in_lidar),
                    in_camera=bool(in_camera),
                    appearance_score=app,
                    torso_heading=torso_obs,
                    gt_track_id=int(actor.track_id),
                )
            )

        # Shuffle detection order every frame with anonymous det_id
        perm = self._rng.permutation(len(raw_dets))
        detections: List[PedestrianObs] = []
        for anon_id, idx in enumerate(perm):
            d = raw_dets[int(idx)]
            d.det_id = anon_id
            detections.append(d)

        uwb = self._sense_uwb(t, robot, actors)
        return SensorFrame(
            t=float(t),
            robot=robot,
            detections=detections,
            uwb=uwb,
            local_map=local_map,
        )

    def _sense_uwb(self, t: float, robot: RobotState, actors: List[HumanGroundTruth]) -> UwbReading:
        period = 1.0 / max(self.cfg.uwb_hz, 1e-3)
        if self._held_uwb is None or (t - self._last_uwb_t) >= (period - 1e-6):
            owner = next((a for a in actors if a.is_owner), None)
            if owner is None:
                reading = UwbReading(
                    t_sample=float(t),
                    valid=False,
                    distance_m=0.0,
                    bearing_rad=0.0,
                    raw_yaw_est_rad=0.0,
                    is_new_sample=True,
                    is_outlier=False,
                )
            else:
                dx = owner.x - robot.x
                dy = owner.y - robot.y
                d_true = math.hypot(dx, dy)
                b_true = wrap_angle(math.atan2(dy, dx) - robot.yaw)

                d_meas = d_true * (
                    1.0
                    + float(
                        self._rng.uniform(
                            -self.cfg.uwb_range_rel_noise,
                            self.cfg.uwb_range_rel_noise,
                        )
                    )
                )
                ang_span = self.cfg.uwb_angle_rel_noise * math.pi
                b_meas = wrap_angle(b_true + float(self._rng.uniform(-ang_span, ang_span)))

                is_outlier = bool(self._rng.random() < self.cfg.uwb_outlier_prob)
                if is_outlier:
                    sign = 1.0 if self._rng.random() < 0.5 else -1.0
                    d_meas = max(0.15, d_meas + sign * self.cfg.uwb_outlier_range_m)
                    b_meas = wrap_angle(b_meas + float(self._rng.uniform(-0.85, 0.85)))

                d_meas = max(0.10, float(d_meas))
                raw_yaw = wrap_angle(b_meas + 0.5 * math.pi)
                reading = UwbReading(
                    t_sample=float(t),
                    valid=True,
                    distance_m=d_meas,
                    bearing_rad=float(b_meas),
                    raw_yaw_est_rad=float(raw_yaw),
                    is_new_sample=True,
                    is_outlier=is_outlier,
                )
            self._last_uwb_t = float(t)
            self._held_uwb = reading
            return reading

        return UwbReading(
            t_sample=self._held_uwb.t_sample,
            valid=self._held_uwb.valid,
            distance_m=self._held_uwb.distance_m,
            bearing_rad=self._held_uwb.bearing_rad,
            raw_yaw_est_rad=self._held_uwb.raw_yaw_est_rad,
            is_new_sample=False,
            is_outlier=self._held_uwb.is_outlier,
        )


def _huber_loss(r: np.ndarray, delta: float) -> np.ndarray:
    """Linear-scaled Huber loss (units of meters)."""
    abs_r = np.abs(r)
    return np.where(abs_r <= delta, 0.5 * (abs_r ** 2) / delta, abs_r - 0.5 * delta)


def _circular_blend(a0: float, a1: float, alpha: float) -> float:
    """Blend angle from a0 toward a1 by factor alpha in [0, 1]."""
    return wrap_angle(a0 + alpha * wrap_angle(a1 - a0))


@dataclass
class _EKFTrack:
    track_id: int
    state: np.ndarray          # [x, y, vx, vy]
    cov: np.ndarray            # 4x4
    heading: float
    omega: float = 0.0
    in_lidar: bool = False
    in_camera: bool = False
    age_since_seen: float = 0.0
    visual_conf: float = 0.0
    uwb_score: float = 999.0
    last_gt_track_id: int = -1
    history: Deque[Tuple[float, float, float]] = field(default_factory=deque)  # (t, dist_to_robot, bearing)


class UwbAngleKF:
    """2-state circular Kalman filter [angle, omega] for 2 Hz UWB bearing.

    Evolved from on-dog /home/unitree/uwb_read.py AngleKF:
    - Keeps circular wrap-aware innovation gating against 60-180 deg PDOA mirror flips.
    - On gated-out flips, skips measurement update (damps omega) rather than pulling
      state into the mirrored hemisphere during consecutive 2-3 frame flips.
    - Supports direct anchoring from LiDAR/camera observations when owner is visible.
    """

    def __init__(self, meas_std_deg: float = 8.0, accel_noise: float = 0.15) -> None:
        self._r = math.radians(meas_std_deg) ** 2
        self._q = float(accel_noise)
        self.reset()

    def reset(self) -> None:
        self._x: Optional[np.ndarray] = None
        self._P: Optional[np.ndarray] = None
        self._last_t: Optional[float] = None
        self._reject_streak: int = 0

    def anchor(self, bearing_rad: float, t: float) -> None:
        """Anchor angle state to a trusted LiDAR/camera bearing observation."""
        b = wrap_angle(bearing_rad)
        if self._x is None or self._last_t is None or (t - self._last_t) > 1.5:
            self._x = np.array([b, 0.0], dtype=np.float64)
            self._P = np.diag([self._r * 0.25, 0.3])
        else:
            dt = max(1e-3, min(t - self._last_t, 0.5))
            omega = wrap_angle(b - float(self._x[0])) / dt
            self._x[0] = b
            self._x[1] = 0.65 * float(self._x[1]) + 0.35 * float(np.clip(omega, -2.5, 2.5))
            self._P = np.diag([self._r * 0.25, 0.25])
        self._last_t = float(t)
        self._reject_streak = 0

    def update(self, z_rad: float, t: float, gate_rad: float) -> Tuple[float, bool]:
        """Update with a new 2 Hz UWB bearing; returns (filtered_angle, is_inlier)."""
        z = wrap_angle(z_rad)
        if self._x is None or self._last_t is None:
            self._x = np.array([z, 0.0], dtype=np.float64)
            self._P = np.diag([self._r, 0.5])
            self._last_t = float(t)
            self._reject_streak = 0
            return z, True

        dt = float(t - self._last_t)
        if dt <= 0.0:
            return wrap_angle(float(self._x[0])), True
        if dt > 2.5:
            self._x = np.array([z, 0.0], dtype=np.float64)
            self._P = np.diag([self._r, 0.5])
            self._last_t = float(t)
            self._reject_streak = 0
            return z, True

        F = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        Q = self._q * np.array([[dt ** 3 / 3.0, dt ** 2 / 2.0], [dt ** 2 / 2.0, dt]], dtype=np.float64)
        x_pred = F @ self._x
        x_pred[0] = wrap_angle(float(x_pred[0]))
        P_pred = F @ self._P @ F.T + Q

        innov = wrap_angle(z - float(x_pred[0]))
        if abs(innov) > gate_rad:
            self._reject_streak += 1
            # Pure coasting with damped angular rate; do not let 180-deg flip pull angle
            self._x = np.array([float(x_pred[0]), 0.80 * float(x_pred[1])], dtype=np.float64)
            self._P = np.minimum(P_pred, np.diag([math.pi * math.pi, 4.0]))
            self._last_t = float(t)
            return wrap_angle(float(self._x[0])), False

        self._reject_streak = 0
        H = np.array([[1.0, 0.0]], dtype=np.float64)
        S = float((H @ P_pred @ H.T)[0, 0]) + self._r
        K = (P_pred @ H.T) / S
        self._x = x_pred + K[:, 0] * innov
        self._x[0] = wrap_angle(float(self._x[0]))
        self._x[1] = float(np.clip(self._x[1], -2.5, 2.5))
        self._P = (np.eye(2) - K @ H) @ P_pred
        self._last_t = float(t)
        return float(self._x[0]), True

    @property
    def angle(self) -> Optional[float]:
        return None if self._x is None else wrap_angle(float(self._x[0]))


class AsymmetricPerception:
    """Causal multi-target 2D EKF + visual init + sliding-window UWB identity gate."""

    def __init__(self, cfg: MVConfig) -> None:
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self._tracks: Dict[int, _EKFTrack] = {}
        self._next_track_id: int = 1
        self._owner_track_id: Optional[int] = None
        self._last_t: Optional[float] = None
        self._uwb_history: Deque[Tuple[float, float, float]] = deque()
        self._watchdog_exceed_start_t: Optional[float] = None
        self._uwb_watchdog_alert: bool = False
        self._last_owner_seen_t: Optional[float] = None
        self._last_visual_refresh_t: Optional[float] = None
        self._last_seen_owner_pos: Optional[Tuple[float, float]] = None
        self._last_seen_edge_sign: float = 1.0
        self._uwb_tether_curr: float = 0.0
        self._uwb_tether_prev: float = 0.0
        self._last_uwb_bearing_rad: Optional[float] = None
        self._uwb_bearing_reliable: bool = True
        self._uwb_angle_kf = UwbAngleKF()

    def update(self, frame: SensorFrame) -> TrackedWorld:
        """Update EKF tracks, heading fusion, sliding-window UWB gate, and watchdog."""
        t = frame.t
        dt = self.cfg.dt if self._last_t is None else float(np.clip(t - self._last_t, 1e-3, 0.5))
        self._last_t = t

        # 1. Predict all active EKF tracks
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        sigma_a = 0.50
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        q_var = sigma_a * sigma_a
        Q = q_var * np.array(
            [
                [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
                [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
                [0.5 * dt3, 0.0, dt2, 0.0],
                [0.0, 0.5 * dt3, 0.0, dt2],
            ],
            dtype=np.float64,
        )
        for trk in self._tracks.values():
            trk.state = F @ trk.state
            trk.cov = F @ trk.cov @ F.T + Q
            trk.in_lidar = False
            trk.in_camera = False
            trk.age_since_seen += dt

        # 2. Associate detections to tracks (strictly causal: never reads det.gt_track_id)
        track_ids = list(self._tracks.keys())
        dets = frame.detections
        matched_tracks: Dict[int, PedestrianObs] = {}
        matched_det_indices: set[int] = set()

        if track_ids and dets:
            cost = np.full((len(track_ids), len(dets)), 1e6, dtype=np.float64)
            for ti, tid in enumerate(track_ids):
                trk = self._tracks[tid]
                if self.cfg.use_speed_breathing and tid == self._owner_track_id:
                    gate = min(1.85, 0.70 + 0.65 * trk.age_since_seen)
                else:
                    gate = min(1.35, 0.70 + 1.2 * trk.age_since_seen)
                for di, det in enumerate(dets):
                    d = math.hypot(det.x - trk.state[0], det.y - trk.state[1])
                    if d <= gate:
                        cost[ti, di] = d
            row_ind, col_ind = linear_sum_assignment(cost)
            for ti, di in zip(row_ind, col_ind):
                if cost[ti, di] < 1e5:
                    tid = track_ids[int(ti)]
                    matched_tracks[tid] = dets[int(di)]
                    matched_det_indices.add(int(di))

        # 3. EKF measurement update for matched tracks & causal heading fusion
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        eye4 = np.eye(4, dtype=np.float64)
        reobs_innovation_m: Optional[float] = None
        reobs_prev_blind_s: float = 0.0
        for tid, det in matched_tracks.items():
            trk = self._tracks[tid]
            if tid == self._owner_track_id and trk.age_since_seen > 1.5 * dt:
                reobs_prev_blind_s = float(trk.age_since_seen)
                reobs_innovation_m = float(
                    math.hypot(det.x - float(trk.state[0]), det.y - float(trk.state[1]))
                )
            r_std = max(0.06, self.cfg.lidar_pos_noise_std_m if det.in_lidar else self.cfg.cam_pos_noise_std_m)
            R = np.diag([r_std * r_std, r_std * r_std])
            z = np.array([det.x, det.y], dtype=np.float64)
            y_res = z - H @ trk.state
            S = H @ trk.cov @ H.T + R
            K = trk.cov @ H.T @ np.linalg.inv(S)
            trk.state = trk.state + K @ y_res
            trk.cov = (eye4 - K @ H) @ trk.cov
            self._clamp_track_speed(trk, max_speed=1.85)
            trk.in_lidar = det.in_lidar
            trk.in_camera = det.in_camera
            trk.age_since_seen = 0.0
            trk.last_gt_track_id = det.gt_track_id  # passive audit propagation only

            if det.in_camera:
                trk.visual_conf = 0.7 * det.appearance_score + 0.3 * trk.visual_conf if trk.visual_conf > 0.0 else det.appearance_score
            else:
                trk.visual_conf *= 0.995

            prev_h = trk.heading
            speed = math.hypot(float(trk.state[2]), float(trk.state[3]))
            if speed > self.cfg.stationary_speed_mps:
                motion_h = math.atan2(float(trk.state[3]), float(trk.state[2]))
                trk.heading = _circular_blend(prev_h, motion_h, 0.55)
                trk.omega = float(np.clip(wrap_angle(trk.heading - prev_h) / dt, -3.0, 3.0))
            elif det.in_camera and det.torso_heading is not None:
                trk.heading = _circular_blend(prev_h, det.torso_heading, 0.65)
                trk.omega = float(np.clip(wrap_angle(trk.heading - prev_h) / dt, -3.0, 3.0))
            else:
                trk.omega *= 0.5

        # Coasting tracks: damp velocity when unseen (inertial coasting for owner in speed-breathing mode)
        for tid, trk in list(self._tracks.items()):
            if tid not in matched_tracks:
                if (
                    self.cfg.use_speed_breathing
                    and tid == self._owner_track_id
                    and trk.age_since_seen <= self.cfg.owner_coast_max_s
                ):
                    trk.state[2] *= 0.995
                    trk.state[3] *= 0.995
                    trk.omega *= 0.80
                else:
                    trk.state[2] *= 0.85
                    trk.state[3] *= 0.85
                    trk.omega = 0.0

        # 4. Spawn new tracks for unmatched detections
        for di, det in enumerate(dets):
            if di in matched_det_indices:
                continue
            init_h = (
                det.torso_heading
                if (det.in_camera and det.torso_heading is not None)
                else wrap_angle(frame.robot.yaw + det.bearing_rad)
            )
            tid = self._next_track_id
            self._next_track_id += 1
            self._tracks[tid] = _EKFTrack(
                track_id=tid,
                state=np.array([det.x, det.y, 0.0, 0.0], dtype=np.float64),
                cov=np.diag([0.05, 0.05, 0.25, 0.25]),
                heading=init_h,
                omega=0.0,
                in_lidar=det.in_lidar,
                in_camera=det.in_camera,
                age_since_seen=0.0,
                visual_conf=det.appearance_score if det.in_camera else 0.0,
                last_gt_track_id=det.gt_track_id,  # passive audit propagation only
            )

        # 5. Record timestamped (t, dist_to_robot, bearing_in_robot) history per track
        hist_keep_s = max(self.cfg.uwb_window_s + 1.0, 4.5)
        for trk in self._tracks.values():
            dx = float(trk.state[0]) - frame.robot.x
            dy = float(trk.state[1]) - frame.robot.y
            dist_r = math.hypot(dx, dy)
            bear_r = wrap_angle(math.atan2(dy, dx) - frame.robot.yaw)
            trk.history.append((t, dist_r, bear_r))
            while trk.history and (t - trk.history[0][0]) > hist_keep_s:
                trk.history.popleft()

        # Prune stale unseen tracks (> owner_coast_max_s for owner in speed-breathing mode, else > 1.5 s)
        for tid in list(self._tracks.keys()):
            max_age = (
                self.cfg.owner_coast_max_s
                if (self.cfg.use_speed_breathing and tid == self._owner_track_id)
                else 1.5
            )
            if self._tracks[tid].age_since_seen > max_age:
                del self._tracks[tid]
                if self._owner_track_id == tid:
                    self._owner_track_id = None

        # 6. Record new UWB sample & score all tracks via time-aligned sliding window
        uwb = frame.uwb
        if uwb.valid and uwb.is_new_sample:
            self._uwb_history.append((uwb.t_sample, uwb.distance_m, uwb.bearing_rad))
        while self._uwb_history and (t - self._uwb_history[0][0]) > self.cfg.uwb_window_s:
            self._uwb_history.popleft()

        for trk in self._tracks.values():
            trk.uwb_score = self._score_track_uwb(trk, uwb)

        # 7. Owner locking, visual initialization/refresh, and UWB watchdog
        owner_trk = self._tracks.get(self._owner_track_id) if self._owner_track_id is not None else None
        uwb_res_m = self._compute_owner_uwb_residual(owner_trk, uwb) if owner_trk is not None else 0.0

        # Watchdog monitors continuous UWB residual exceedance
        if owner_trk is not None and uwb.valid:
            if uwb_res_m > self.cfg.uwb_watchdog_thresh_m:
                if self._watchdog_exceed_start_t is None:
                    self._watchdog_exceed_start_t = t
                elif (t - self._watchdog_exceed_start_t) >= self.cfg.uwb_watchdog_duration_s:
                    self._uwb_watchdog_alert = True
            else:
                self._watchdog_exceed_start_t = None
                self._uwb_watchdog_alert = False
        else:
            self._watchdog_exceed_start_t = None
            self._uwb_watchdog_alert = False

        # Visual initialization or re-lock (works on both newly spawned and matched tracks)
        vis_candidates = [
            trk
            for trk in self._tracks.values()
            if trk.in_camera and trk.visual_conf > 0.65
        ]
        if owner_trk is None:
            if vis_candidates:
                best_vis = max(vis_candidates, key=lambda c: c.visual_conf)
                self._owner_track_id = best_vis.track_id
                owner_trk = best_vis
            elif len(self._tracks) >= 1 and len(self._uwb_history) >= (3 if self.cfg.use_sliding_window_uwb else 1):
                sorted_uwb = sorted(self._tracks.values(), key=lambda c: c.uwb_score)
                best_u = sorted_uwb[0]
                second_score = sorted_uwb[1].uwb_score if len(sorted_uwb) > 1 else 999.0
                if best_u.uwb_score < 1.2 and (second_score - best_u.uwb_score) >= self.cfg.uwb_lock_margin:
                    self._owner_track_id = best_u.track_id
                    owner_trk = best_u
        else:
            # Handle identity verification / recovery on watchdog alert, fast visual handoff, or single-frame ablation
            if self._uwb_watchdog_alert:
                alt_vis = [c for c in vis_candidates if c.track_id != owner_trk.track_id]
                if alt_vis:
                    best_vis = max(alt_vis, key=lambda c: c.visual_conf)
                    self._owner_track_id = best_vis.track_id
                    owner_trk = best_vis
                    self._watchdog_exceed_start_t = None
                    self._uwb_watchdog_alert = False
                elif len(self._tracks) > 1:
                    sorted_uwb = sorted(self._tracks.values(), key=lambda c: c.uwb_score)
                    if (
                        sorted_uwb[0].track_id != owner_trk.track_id
                        and (owner_trk.uwb_score - sorted_uwb[0].uwb_score) >= self.cfg.uwb_lock_margin
                    ):
                        self._owner_track_id = sorted_uwb[0].track_id
                        owner_trk = sorted_uwb[0]
                        self._watchdog_exceed_start_t = None
                        self._uwb_watchdog_alert = False
                    elif uwb_res_m > 1.25 and not owner_trk.in_camera:
                        # Locked onto a static furniture/bystander cluster: unlock so re-lock can occur
                        self._owner_track_id = None
                        owner_trk = None
                        self._watchdog_exceed_start_t = None
                        self._uwb_watchdog_alert = False
            elif (not owner_trk.in_camera) and any(
                c.track_id != owner_trk.track_id and c.visual_conf >= 0.75
                for c in vis_candidates
            ):
                # Fast visual handoff: if current owner track is blind-coasting, pure-LiDAR unverified,
                # or has clearly worse UWB residual than a high-confidence D455 detection, switch immediately.
                alt_vis = [
                    c
                    for c in vis_candidates
                    if c.track_id != owner_trk.track_id and c.visual_conf >= 0.75
                ]
                best_vis = max(alt_vis, key=lambda c: c.visual_conf)
                vis_uwb_res = self._compute_owner_uwb_residual(best_vis, uwb)
                owner_is_blind = owner_trk.age_since_seen >= 0.40
                vis_beats_uwb = (
                    uwb.valid
                    and vis_uwb_res <= 0.75
                    and (uwb_res_m - vis_uwb_res) >= 0.35
                )
                owner_never_seen_in_cam = (
                    owner_trk.visual_conf < 0.30
                    and ((not uwb.valid) or vis_uwb_res <= 0.75)
                )
                if owner_is_blind or vis_beats_uwb or owner_never_seen_in_cam:
                    self._owner_track_id = best_vis.track_id
                    owner_trk = best_vis
                    self._watchdog_exceed_start_t = None
                    self._uwb_watchdog_alert = False
            elif (not self.cfg.use_sliding_window_uwb) and (not owner_trk.in_camera) and uwb.valid and uwb.is_new_sample:
                # Naive single-frame UWB mode can swap on noisy/multipath UWB samples
                sorted_uwb = sorted(self._tracks.values(), key=lambda c: c.uwb_score)
                if sorted_uwb and sorted_uwb[0].track_id != owner_trk.track_id:
                    if (owner_trk.uwb_score - sorted_uwb[0].uwb_score) > self.cfg.uwb_lock_margin:
                        self._owner_track_id = sorted_uwb[0].track_id
                        owner_trk = sorted_uwb[0]

        if owner_trk is not None:
            uwb_res_m = self._compute_owner_uwb_residual(owner_trk, uwb)
            if owner_trk.in_lidar or owner_trk.in_camera:
                self._last_owner_seen_t = t
                self._last_seen_owner_pos = (float(owner_trk.state[0]), float(owner_trk.state[1]))
                dx_o = float(owner_trk.state[0]) - frame.robot.x
                dy_o = float(owner_trk.state[1]) - frame.robot.y
                b_o = wrap_angle(math.atan2(dy_o, dx_o) - frame.robot.yaw)
                self._last_seen_edge_sign = 1.0 if b_o >= 0.0 else -1.0
                self._uwb_angle_kf.anchor(b_o, t)
            if owner_trk.in_camera:
                self._last_visual_refresh_t = t

        # Gate UWB bearing continuity + UwbAngleKF (evolved from dog's uwb_read.py) + EKF prediction
        if not uwb.valid:
            self._uwb_bearing_reliable = False
        elif uwb.is_new_sample:
            gate_rad = math.radians(self.cfg.uwb_bearing_gate_deg)
            step_ok = (
                True
                if self._last_uwb_bearing_rad is None
                else (abs(wrap_angle(uwb.bearing_rad - self._last_uwb_bearing_rad)) <= gate_rad)
            )
            _, kf_inlier = self._uwb_angle_kf.update(uwb.bearing_rad, t, gate_rad=gate_rad)
            if owner_trk is not None and owner_trk.age_since_seen <= 4.0:
                pred_b = wrap_angle(
                    math.atan2(
                        float(owner_trk.state[1]) - frame.robot.y,
                        float(owner_trk.state[0]) - frame.robot.x,
                    )
                    - frame.robot.yaw
                )
                pred_ok = abs(wrap_angle(uwb.bearing_rad - pred_b)) <= max(gate_rad, math.radians(75.0))
                self._uwb_bearing_reliable = bool(pred_ok)
            else:
                self._uwb_bearing_reliable = bool(step_ok and kf_inlier)
            self._last_uwb_bearing_rad = float(uwb.bearing_rad)

        # 2 Hz UWB Weak-Tether Euclidean Excess (Section 4.1.2)
        if owner_trk is None or owner_trk.in_lidar or owner_trk.in_camera:
            self._uwb_tether_curr = 0.0
            self._uwb_tether_prev = 0.0
        elif uwb.valid and uwb.is_new_sample:
            pair = self._lookup_track_at(owner_trk, uwb.t_sample, max_dt=0.6)
            if pair is not None:
                d_hat, beta_hat = pair
            else:
                dx_o = float(owner_trk.state[0]) - frame.robot.x
                dy_o = float(owner_trk.state[1]) - frame.robot.y
                d_hat = math.hypot(dx_o, dy_o)
                beta_hat = wrap_angle(math.atan2(dy_o, dx_o) - frame.robot.yaw)
            eps_d = self.cfg.uwb_range_rel_noise * d_hat + self.cfg.uwb_tether_eps0_m
            eps_b = self.cfg.uwb_angle_rel_noise * math.pi + self.cfg.uwb_tether_eps_beta0_rad
            dr_ex = max(0.0, abs(uwb.distance_m - d_hat) - eps_d)
            db_ex = (
                d_hat * max(0.0, abs(wrap_angle(uwb.bearing_rad - beta_hat)) - eps_b)
                if self._uwb_bearing_reliable
                else 0.0
            )
            e_now = float(math.hypot(dr_ex, db_ex))
            self._uwb_tether_prev = self._uwb_tether_curr
            self._uwb_tether_curr = e_now

        # Huber-gated 2 Hz UWB EKF measurement update for unseen coasting owner track
        if (
            self.cfg.use_speed_breathing
            and owner_trk is not None
            and not (owner_trk.in_lidar or owner_trk.in_camera)
            and owner_trk.age_since_seen >= 0.25
            and uwb.valid
            and uwb.is_new_sample
        ):
            if self._uwb_bearing_reliable:
                ang_w = wrap_angle(frame.robot.yaw + uwb.bearing_rad)
                ca, sa = math.cos(ang_w), math.sin(ang_w)
                z = np.array(
                    [frame.robot.x + uwb.distance_m * ca, frame.robot.y + uwb.distance_m * sa],
                    dtype=np.float64,
                )
                y_res = z - H @ owner_trk.state
                res_norm = float(math.hypot(y_res[0], y_res[1]))
                if res_norm <= max(2.2, 0.75 * uwb.distance_m + 1.0):
                    sig_r = max(0.28, 0.16 * uwb.distance_m)
                    sig_t = max(0.30, 0.20 * uwb.distance_m)
                    if res_norm > 0.75:
                        huber_scale = (res_norm / 0.75) ** 1.5
                        sig_r *= huber_scale
                        sig_t *= huber_scale
                    Rot = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
                    R_uwb = Rot @ np.diag([sig_r * sig_r, sig_t * sig_t]) @ Rot.T
                    S = H @ owner_trk.cov @ H.T + R_uwb
                    K = owner_trk.cov @ H.T @ np.linalg.inv(S)
                    owner_trk.state = owner_trk.state + K @ y_res
                    owner_trk.cov = (eye4 - K @ H) @ owner_trk.cov
                    self._clamp_track_speed(owner_trk, max_speed=1.85)
                    spd = math.hypot(float(owner_trk.state[2]), float(owner_trk.state[3]))
                    if spd > self.cfg.stationary_speed_mps:
                        prev_h = owner_trk.heading
                        mot_h = math.atan2(float(owner_trk.state[3]), float(owner_trk.state[2]))
                        owner_trk.heading = _circular_blend(prev_h, mot_h, 0.30)
                        owner_trk.omega = float(
                            np.clip(wrap_angle(owner_trk.heading - prev_h) / max(dt, 0.1), -2.5, 2.5)
                        )
            else:
                # Bearing flagged unreliable (e.g. indoor 60-180 deg PDOA mirror flip): 1D range-only EKF update
                dx_p = float(owner_trk.state[0]) - frame.robot.x
                dy_p = float(owner_trk.state[1]) - frame.robot.y
                d_pred = math.hypot(dx_p, dy_p)
                if d_pred >= 0.20:
                    y_r = float(uwb.distance_m) - d_pred
                    if abs(y_r) <= max(1.8, 0.65 * uwb.distance_m + 0.8):
                        H_r = np.array([[dx_p / d_pred, dy_p / d_pred, 0.0, 0.0]], dtype=np.float64)
                        sig_r = max(self.cfg.uwb_range_only_std_m, 0.12 * uwb.distance_m)
                        if abs(y_r) > 0.60:
                            sig_r *= (abs(y_r) / 0.60) ** 1.5
                        S_r = float((H_r @ owner_trk.cov @ H_r.T)[0, 0]) + sig_r * sig_r
                        K_r = (owner_trk.cov @ H_r.T) / S_r
                        owner_trk.state = owner_trk.state + K_r[:, 0] * y_r
                        owner_trk.cov = (eye4 - K_r @ H_r) @ owner_trk.cov
                        self._clamp_track_speed(owner_trk, max_speed=1.85)

        # Prevent blind-coasting EKF velocity runaway beyond the trusted UWB range ring
        if (
            owner_trk is not None
            and not (owner_trk.in_lidar or owner_trk.in_camera)
            and owner_trk.age_since_seen >= 0.50
            and uwb.valid
        ):
            d_est_now = math.hypot(float(owner_trk.state[0]) - frame.robot.x, float(owner_trk.state[1]) - frame.robot.y)
            if d_est_now > uwb.distance_m + 0.85:
                owner_trk.state[2] *= 0.72
                owner_trk.state[3] *= 0.72
                owner_trk.omega *= 0.72

        time_since_seen = (
            0.0
            if (owner_trk is not None and (owner_trk.in_lidar or owner_trk.in_camera))
            else (t - self._last_owner_seen_t if self._last_owner_seen_t is not None else t)
        )
        time_since_vis = (
            0.0
            if (owner_trk is not None and owner_trk.in_camera)
            else (t - self._last_visual_refresh_t if self._last_visual_refresh_t is not None else t)
        )

        owner_person = self._to_tracked_person(owner_trk) if owner_trk is not None else None
        crowd_list = [
            self._to_tracked_person(trk)
            for tid, trk in self._tracks.items()
            if tid != self._owner_track_id
        ]

        return TrackedWorld(
            t=t,
            robot=frame.robot,
            owner=owner_person,
            owner_locked=(owner_person is not None),
            owner_in_lidar=bool(owner_person.in_lidar) if owner_person is not None else False,
            owner_in_camera=bool(owner_person.in_camera) if owner_person is not None else False,
            time_since_owner_seen=float(time_since_seen),
            time_since_visual_refresh=float(time_since_vis),
            uwb_residual_m=float(uwb_res_m),
            uwb_watchdog_alert=bool(self._uwb_watchdog_alert),
            uwb_coarse_bearing_rad=float(uwb.bearing_rad) if uwb.valid else None,
            uwb_coarse_range_m=float(uwb.distance_m) if uwb.valid else None,
            crowd=crowd_list,
            local_map=frame.local_map,
            last_seen_owner_pos=self._last_seen_owner_pos,
            last_seen_edge_sign=self._last_seen_edge_sign,
            uwb_tether_excess_m=float(self._uwb_tether_curr),
            uwb_prev_tether_excess_m=float(self._uwb_tether_prev),
            reobs_innovation_m=reobs_innovation_m,
            reobs_prev_blind_s=float(reobs_prev_blind_s),
            uwb_bearing_reliable=bool(self._uwb_bearing_reliable),
        )

    @staticmethod
    def _clamp_track_speed(trk: _EKFTrack, max_speed: float = 1.85) -> None:
        spd = math.hypot(float(trk.state[2]), float(trk.state[3]))
        if spd > max_speed and spd > 1e-6:
            scale = max_speed / spd
            trk.state[2] *= scale
            trk.state[3] *= scale

    @staticmethod
    def _lookup_track_at(trk: _EKFTrack, t_query: float, max_dt: float = 0.25) -> Optional[Tuple[float, float]]:
        """Find track (dist_to_robot, bearing) closest in timestamp to `t_query`."""
        if not trk.history:
            return None
        best_dt = float("inf")
        best_val: Optional[Tuple[float, float]] = None
        for ts, dist_r, bear_r in trk.history:
            dt_diff = abs(ts - t_query)
            if dt_diff < best_dt:
                best_dt = dt_diff
                best_val = (dist_r, bear_r)
        if best_dt <= max_dt:
            return best_val
        return None

    def _score_track_uwb(self, trk: _EKFTrack, uwb: UwbReading) -> float:
        """Compute UWB consistency cost (sliding window when enabled, else single-frame)."""
        if not self.cfg.use_sliding_window_uwb:
            if not uwb.valid:
                return 999.0
            pair = self._lookup_track_at(trk, uwb.t_sample, max_dt=1.0)
            if pair is None:
                return 999.0
            d_k, b_k = pair
            return float(abs(d_k - uwb.distance_m) + self.cfg.uwb_angle_weight * abs(wrap_angle(b_k - uwb.bearing_rad)))

        if not self._uwb_history:
            return 999.0

        d_tracks: List[float] = []
        d_uwbs: List[float] = []
        b_diffs: List[float] = []
        for t_u, d_u, b_u in self._uwb_history:
            pair = self._lookup_track_at(trk, t_u)
            if pair is None:
                continue
            d_k, b_k = pair
            d_tracks.append(d_k)
            d_uwbs.append(d_u)
            b_diffs.append(abs(wrap_angle(b_k - b_u)))

        if not d_tracks:
            return 999.0

        dt_arr = np.asarray(d_tracks, dtype=np.float64)
        du_arr = np.asarray(d_uwbs, dtype=np.float64)
        bd_arr = np.asarray(b_diffs, dtype=np.float64)

        range_term = float(np.median(_huber_loss(dt_arr - du_arr, self.cfg.uwb_huber_delta_m)))
        ang_trunc = np.minimum(bd_arr, 0.80)
        angle_term = self.cfg.uwb_angle_weight * float(np.median(ang_trunc))

        corr_term = 0.0
        if len(dt_arr) >= 3 and np.std(dt_arr) > 0.05 and np.std(du_arr) > 0.05:
            corr = float(np.corrcoef(dt_arr, du_arr)[0, 1])
            if math.isfinite(corr):
                corr_term = self.cfg.uwb_corr_weight * (1.0 - max(-1.0, min(1.0, corr)))

        return float(range_term + angle_term + corr_term)

    def _compute_owner_uwb_residual(self, owner_trk: _EKFTrack, uwb: UwbReading) -> float:
        """Return range discrepancy (m) between owner track at `uwb.t_sample` and UWB."""
        if not uwb.valid:
            return 0.0
        pair = self._lookup_track_at(owner_trk, uwb.t_sample, max_dt=1.0)
        if pair is None:
            return 0.0
        return float(abs(pair[0] - uwb.distance_m))

    @staticmethod
    def _to_tracked_person(trk: _EKFTrack) -> TrackedPerson:
        return TrackedPerson(
            track_id=trk.track_id,
            x=float(trk.state[0]),
            y=float(trk.state[1]),
            vx=float(trk.state[2]),
            vy=float(trk.state[3]),
            heading=float(trk.heading),
            omega=float(trk.omega),
            in_lidar=bool(trk.in_lidar),
            in_camera=bool(trk.in_camera),
            age_since_seen=float(trk.age_since_seen),
            uwb_score=float(trk.uwb_score),
            visual_conf=float(trk.visual_conf),
            gt_track_id=int(trk.last_gt_track_id),
        )
