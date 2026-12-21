"""Pure Python 3.8 + NumPy 3D human pose geometry & temporal feature extractor.

Zero ROS 2 / PyTorch / OpenCV dependencies so offline unit tests and Jetson / sim
pipelines share the exact same geometric computations.

Coordinate conventions:
- Optical camera frame: +X right, +Y down, +Z forward.
- Robot base_link frame: +X forward, +Y left, +Z up.
- Angles in degrees: (-180, 180], +CCW from +X (+90 = +Y left, -90 = -Y right).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Optional, Sequence, Tuple

import numpy as np

# COCO 17-keypoint indices
KP_NOSE = 0
KP_L_EYE = 1
KP_R_EYE = 2
KP_L_EAR = 3
KP_R_EAR = 4
KP_L_SHOULDER = 5
KP_R_SHOULDER = 6
KP_L_ELBOW = 7
KP_R_ELBOW = 8
KP_L_WRIST = 9
KP_R_WRIST = 10
KP_L_HIP = 11
KP_R_HIP = 12
KP_L_KNEE = 13
KP_R_KNEE = 14
KP_L_ANKLE = 15
KP_R_ANKLE = 16

CANONICAL_POSTURE_HINTS = (
    "pointing_left",
    "pointing_right",
    "pointing_forward",
    "standing_still",
    "walking",
    "looking_down",
)


def wrap_deg(angle_deg: float) -> float:
    """Wrap angle in degrees to (-180, 180]."""
    wrapped = (float(angle_deg) + 180.0) % 360.0 - 180.0
    if wrapped <= -180.0:
        wrapped += 360.0
    return float(wrapped)


def optical_to_base_link(
    x_opt: float,
    y_opt: float,
    z_opt: float,
    cam_extrinsic: Sequence[float] = (0.2966, 0.0421, 0.3048, -1.25),
) -> np.ndarray:
    """Transform optical frame (X right, Y down, Z fwd) -> base_link (X fwd, Y left, Z up)."""
    tx = float(cam_extrinsic[0]) if len(cam_extrinsic) > 0 else 0.0
    ty = float(cam_extrinsic[1]) if len(cam_extrinsic) > 1 else 0.0
    tz = float(cam_extrinsic[2]) if len(cam_extrinsic) > 2 else 0.0
    yaw_deg = float(cam_extrinsic[3]) if len(cam_extrinsic) > 3 else 0.0
    pitch_deg = float(cam_extrinsic[4]) if len(cam_extrinsic) > 4 else 0.0

    # Optical -> camera-mounted base orientation (zero pitch/yaw)
    lx = float(z_opt)
    ly = -float(x_opt)
    lz = -float(y_opt)

    if abs(pitch_deg) > 1e-6:
        pr = math.radians(pitch_deg)
        cp, sp = math.cos(pr), math.sin(pr)
        lx, lz = cp * lx + sp * lz, -sp * lx + cp * lz

    yr = math.radians(yaw_deg)
    cy, sy = math.cos(yr), math.sin(yr)
    bx = tx + cy * lx - sy * ly
    by = ty + sy * lx + cy * ly
    bz = tz + lz
    return np.array([bx, by, bz], dtype=np.float64)


def base_link_to_optical_z(
    p_base: Sequence[float],
    cam_extrinsic: Sequence[float] = (0.2966, 0.0421, 0.3048, -1.25),
) -> float:
    """Recover approximate optical Z depth from a 3D point in base_link."""
    tx = float(cam_extrinsic[0]) if len(cam_extrinsic) > 0 else 0.0
    ty = float(cam_extrinsic[1]) if len(cam_extrinsic) > 1 else 0.0
    tz = float(cam_extrinsic[2]) if len(cam_extrinsic) > 2 else 0.0
    yaw_deg = float(cam_extrinsic[3]) if len(cam_extrinsic) > 3 else 0.0
    pitch_deg = float(cam_extrinsic[4]) if len(cam_extrinsic) > 4 else 0.0

    dx = float(p_base[0]) - tx
    dy = float(p_base[1]) - ty
    dz = float(p_base[2]) - tz if len(p_base) > 2 else 0.0
    yr = math.radians(yaw_deg)
    cy, sy = math.cos(yr), math.sin(yr)
    lx = cy * dx + sy * dy
    if abs(pitch_deg) > 1e-6:
        pr = math.radians(pitch_deg)
        cp, sp = math.cos(pr), math.sin(pr)
        lx = cp * lx - sp * dz
    return float(lx)


def sample_keypoint_depth_m(
    u_px: float,
    v_px: float,
    depth_u16: Optional[np.ndarray],
    depth_scale: float = 0.001,
    patch_radius: int = 2,
    min_depth_m: float = 0.25,
    max_depth_m: float = 8.0,
) -> Optional[float]:
    """Sample robust foreground-biased depth around (u_px, v_px)."""
    if depth_u16 is None or depth_u16.size == 0:
        return None
    u_f = float(u_px)
    v_f = float(v_px)
    if not (math.isfinite(u_f) and math.isfinite(v_f)):
        return None
    h, w = depth_u16.shape[:2]
    ui = int(round(u_f))
    vi = int(round(v_f))
    if ui < 0 or ui >= w or vi < 0 or vi >= h:
        return None
    x0 = max(0, ui - patch_radius)
    x1 = min(w, ui + patch_radius + 1)
    y0 = max(0, vi - patch_radius)
    y1 = min(h, vi + patch_radius + 1)
    patch = depth_u16[y0:y1, x0:x1].astype(np.float64) * float(depth_scale)
    valid = patch[(patch >= min_depth_m) & (patch <= max_depth_m) & np.isfinite(patch)]
    if valid.size == 0:
        return None
    return float(np.percentile(valid, 35.0))


def unproject_pixel_to_base(
    u_px: float,
    v_px: float,
    z_opt_m: float,
    intrinsics: Sequence[float],
    cam_extrinsic: Sequence[float],
) -> Optional[np.ndarray]:
    """Unproject image pixel (u, v) + optical depth z_opt_m into base_link 3D."""
    u_f = float(u_px)
    v_f = float(v_px)
    z_f = float(z_opt_m)
    if not (math.isfinite(u_f) and math.isfinite(v_f) and math.isfinite(z_f) and z_f > 0.0):
        return None
    fx = max(1.0, float(intrinsics[0]))
    fy = max(1.0, float(intrinsics[1]))
    cx = float(intrinsics[2])
    cy = float(intrinsics[3])
    if not (math.isfinite(fx) and math.isfinite(fy) and math.isfinite(cx) and math.isfinite(cy)):
        return None
    x_opt = (u_f - cx) * z_f / fx
    y_opt = (v_f - cy) * z_f / fy
    return optical_to_base_link(x_opt, y_opt, z_f, cam_extrinsic)


def estimate_torso_xyz_base(
    keypoints_xyc: Optional[np.ndarray],
    depth_u16: Optional[np.ndarray],
    intrinsics: Sequence[float],
    depth_scale: float = 0.001,
    cam_extrinsic: Sequence[float] = (0.2966, 0.0421, 0.3048, -1.25),
    bbox_xyxy: Optional[Sequence[float]] = None,
    min_depth_m: float = 0.25,
    max_depth_m: float = 8.0,
) -> Optional[np.ndarray]:
    """Compute torso 3D center in base_link from torso keypoints or bbox fallback."""
    pts: list = []
    if keypoints_xyc is not None and keypoints_xyc.shape[0] >= 13:
        for idx in (KP_L_SHOULDER, KP_R_SHOULDER, KP_L_HIP, KP_R_HIP):
            u, v, c = float(keypoints_xyc[idx, 0]), float(keypoints_xyc[idx, 1]), float(keypoints_xyc[idx, 2])
            if not (math.isfinite(u) and math.isfinite(v) and math.isfinite(c)) or c < 0.25:
                continue
            z_m = sample_keypoint_depth_m(
                u, v, depth_u16, depth_scale=depth_scale,
                min_depth_m=min_depth_m, max_depth_m=max_depth_m,
            )
            if z_m is not None:
                p3 = unproject_pixel_to_base(u, v, z_m, intrinsics, cam_extrinsic)
                if p3 is not None and np.all(np.isfinite(p3)):
                    pts.append(p3)
    if pts:
        return np.median(np.vstack(pts), axis=0)

    if bbox_xyxy is not None and depth_u16 is not None and depth_u16.size > 0:
        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy[:4]]
        if not (math.isfinite(x1) and math.isfinite(y1) and math.isfinite(x2) and math.isfinite(y2)):
            return None
        h, w = depth_u16.shape[:2]
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        rx1 = max(0, min(w - 1, int(round(x1 + 0.30 * bw))))
        rx2 = max(rx1 + 1, min(w, int(round(x1 + 0.70 * bw))))
        ry1 = max(0, min(h - 1, int(round(y1 + 0.22 * bh))))
        ry2 = max(ry1 + 1, min(h, int(round(y1 + 0.62 * bh))))
        patch = depth_u16[ry1:ry2, rx1:rx2].astype(np.float64) * float(depth_scale)
        valid = patch[(patch >= min_depth_m) & (patch <= max_depth_m) & np.isfinite(patch)]
        if valid.size >= 4:
            z_m = float(np.percentile(valid, 35.0))
            return unproject_pixel_to_base(0.5 * (x1 + x2), 0.42 * y1 + 0.58 * y2, z_m, intrinsics, cam_extrinsic)
    return None


@dataclass
class _TrackPoseMemory:
    pos_hist: Deque[Tuple[float, float, float]] = field(default_factory=deque)
    last_raw_pointing_t: Optional[float] = None
    held_pointing_yaw_deg: Optional[float] = None


class PoseHistoryTracker:
    """Maintains sliding-window 3D velocity & pointing temporal hold per track_id."""

    def __init__(
        self,
        vel_window_s: float = 0.40,
        pointing_hold_s: float = 0.35,
        max_tracks: int = 64,
    ) -> None:
        self.vel_window_s = float(vel_window_s)
        self.pointing_hold_s = float(pointing_hold_s)
        self.max_tracks = int(max_tracks)
        self._mem: Dict[int, _TrackPoseMemory] = {}

    def reset(self) -> None:
        self._mem.clear()

    def _get(self, track_id: int) -> _TrackPoseMemory:
        tid = int(track_id)
        if tid not in self._mem:
            if len(self._mem) >= self.max_tracks:
                oldest_tid = min(
                    self._mem.keys(),
                    key=lambda k: self._mem[k].pos_hist[-1][0] if self._mem[k].pos_hist else -1e9,
                )
                del self._mem[oldest_tid]
            self._mem[tid] = _TrackPoseMemory()
        return self._mem[tid]

    def update_velocity(
        self,
        track_id: int,
        t: float,
        xy: Optional[Tuple[float, float]],
    ) -> Tuple[float, float]:
        mem = self._get(track_id)
        now = float(t)
        if xy is not None and math.isfinite(xy[0]) and math.isfinite(xy[1]):
            mem.pos_hist.append((now, float(xy[0]), float(xy[1])))
        cutoff = now - self.vel_window_s
        while len(mem.pos_hist) > 1 and mem.pos_hist[0][0] < cutoff:
            mem.pos_hist.popleft()
        if len(mem.pos_hist) < 2:
            return (0.0, 0.0)
        t0, x0, y0 = mem.pos_hist[0]
        t1, x1, y1 = mem.pos_hist[-1]
        dt = t1 - t0
        if dt < 0.05:
            return (0.0, 0.0)
        if len(mem.pos_hist) >= 3:
            arr = np.asarray(mem.pos_hist, dtype=np.float64)
            ts = arr[:, 0] - float(np.mean(arr[:, 0]))
            denom = float(np.sum(ts * ts))
            if denom > 1e-6:
                vx = float(np.sum(ts * (arr[:, 1] - float(np.mean(arr[:, 1])))) / denom)
                vy = float(np.sum(ts * (arr[:, 2] - float(np.mean(arr[:, 2])))) / denom)
            else:
                vx = (x1 - x0) / dt
                vy = (y1 - y0) / dt
        else:
            vx = (x1 - x0) / dt
            vy = (y1 - y0) / dt
        spd = math.hypot(vx, vy)
        if spd > 3.5:
            scale = 3.5 / spd
            vx *= scale
            vy *= scale
        return (round(float(vx), 3), round(float(vy), 3))

    def update_pointing(
        self,
        track_id: int,
        t: float,
        raw_pointing: bool,
        raw_yaw_deg: Optional[float],
    ) -> Tuple[bool, Optional[float]]:
        mem = self._get(track_id)
        now = float(t)
        if raw_pointing and raw_yaw_deg is not None and math.isfinite(raw_yaw_deg):
            yaw_w = wrap_deg(raw_yaw_deg)
            if (
                mem.held_pointing_yaw_deg is not None
                and mem.last_raw_pointing_t is not None
                and (now - mem.last_raw_pointing_t) <= self.pointing_hold_s
            ):
                diff = wrap_deg(yaw_w - mem.held_pointing_yaw_deg)
                yaw_w = wrap_deg(mem.held_pointing_yaw_deg + 0.6 * diff)
            mem.last_raw_pointing_t = now
            mem.held_pointing_yaw_deg = yaw_w
            return True, round(float(yaw_w), 1)

        if (
            mem.last_raw_pointing_t is not None
            and mem.held_pointing_yaw_deg is not None
            and (now - mem.last_raw_pointing_t) <= self.pointing_hold_s
        ):
            return True, round(float(mem.held_pointing_yaw_deg), 1)

        mem.held_pointing_yaw_deg = None
        return False, None


def _get_kp_3d(
    keypoints_xyc: np.ndarray,
    idx: int,
    depth_u16: Optional[np.ndarray],
    intrinsics: Sequence[float],
    depth_scale: float,
    cam_extrinsic: Sequence[float],
    fallback_z_opt: Optional[float] = None,
    min_conf: float = 0.25,
    min_depth_m: float = 0.25,
    max_depth_m: float = 8.0,
) -> Tuple[Optional[np.ndarray], bool]:
    """Return (p_base_3d, used_depth_fallback)."""
    if keypoints_xyc is None or idx >= keypoints_xyc.shape[0]:
        return None, False
    u = float(keypoints_xyc[idx, 0])
    v = float(keypoints_xyc[idx, 1])
    c = float(keypoints_xyc[idx, 2])
    if not (math.isfinite(u) and math.isfinite(v) and math.isfinite(c)) or c < min_conf:
        return None, False
    z_m = sample_keypoint_depth_m(
        u, v, depth_u16, depth_scale=depth_scale,
        min_depth_m=min_depth_m, max_depth_m=max_depth_m,
    )
    if z_m is not None:
        p3 = unproject_pixel_to_base(u, v, z_m, intrinsics, cam_extrinsic)
        if p3 is not None and np.all(np.isfinite(p3)):
            return p3, False
    if fallback_z_opt is not None and math.isfinite(fallback_z_opt) and fallback_z_opt >= min_depth_m:
        p3 = unproject_pixel_to_base(u, v, fallback_z_opt, intrinsics, cam_extrinsic)
        if p3 is not None and np.all(np.isfinite(p3)):
            return p3, True
    return None, False


def _compute_torso_yaw_base_deg(
    keypoints_xyc: np.ndarray,
    depth_u16: Optional[np.ndarray],
    intrinsics: Sequence[float],
    depth_scale: float,
    cam_extrinsic: Sequence[float],
    z_torso_opt: Optional[float],
) -> Optional[float]:
    """Compute torso facing yaw in base_link XY plane (deg, 0=+X away, +-180=-X toward dog)."""
    p_ls, _ = _get_kp_3d(keypoints_xyc, KP_L_SHOULDER, depth_u16, intrinsics, depth_scale, cam_extrinsic, None, min_conf=0.25)
    p_rs, _ = _get_kp_3d(keypoints_xyc, KP_R_SHOULDER, depth_u16, intrinsics, depth_scale, cam_extrinsic, None, min_conf=0.25)

    # Fall back to torso depth if shoulder depth is slightly missing at boundary
    if p_ls is None and z_torso_opt is not None:
        p_ls, _ = _get_kp_3d(keypoints_xyc, KP_L_SHOULDER, depth_u16, intrinsics, depth_scale, cam_extrinsic, z_torso_opt, min_conf=0.30)
    if p_rs is None and z_torso_opt is not None:
        p_rs, _ = _get_kp_3d(keypoints_xyc, KP_R_SHOULDER, depth_u16, intrinsics, depth_scale, cam_extrinsic, z_torso_opt, min_conf=0.30)

    v_fwd: Optional[np.ndarray] = None
    mid_shoulder: Optional[np.ndarray] = None

    if p_ls is not None and p_rs is not None:
        v_rl = p_ls - p_rs
        if math.hypot(float(v_rl[0]), float(v_rl[1])) >= 0.10:
            # Cross product (L - R) x +Z points toward person's forward chest direction
            v_fwd = np.array([float(v_rl[1]), -float(v_rl[0])], dtype=np.float64)
            mid_shoulder = 0.5 * (p_ls + p_rs)

    if v_fwd is None:
        p_lh, _ = _get_kp_3d(keypoints_xyc, KP_L_HIP, depth_u16, intrinsics, depth_scale, cam_extrinsic, z_torso_opt, min_conf=0.25)
        p_rh, _ = _get_kp_3d(keypoints_xyc, KP_R_HIP, depth_u16, intrinsics, depth_scale, cam_extrinsic, z_torso_opt, min_conf=0.25)
        if p_lh is not None and p_rh is not None:
            v_rl_h = p_lh - p_rh
            if math.hypot(float(v_rl_h[0]), float(v_rl_h[1])) >= 0.08:
                v_fwd = np.array([float(v_rl_h[1]), -float(v_rl_h[0])], dtype=np.float64)
                mid_shoulder = 0.5 * (p_lh + p_rh)

    if v_fwd is None:
        return None

    # Disambiguate front vs back using nose 3D position relative to shoulder midpoint
    p_nose, nose_fb = _get_kp_3d(
        keypoints_xyc, KP_NOSE, depth_u16, intrinsics, depth_scale, cam_extrinsic, None, min_conf=0.35
    )
    if p_nose is not None and (not nose_fb) and mid_shoulder is not None:
        v_nose = np.array([float(p_nose[0] - mid_shoulder[0]), float(p_nose[1] - mid_shoulder[1])], dtype=np.float64)
        if math.hypot(float(v_nose[0]), float(v_nose[1])) >= 0.04:
            if float(np.dot(v_nose, v_fwd)) < -0.02:
                v_fwd = -v_fwd

    yaw_deg = math.degrees(math.atan2(float(v_fwd[1]), float(v_fwd[0])))
    return round(wrap_deg(yaw_deg), 1)


def _detect_raw_pointing(
    keypoints_xyc: np.ndarray,
    depth_u16: Optional[np.ndarray],
    intrinsics: Sequence[float],
    depth_scale: float,
    cam_extrinsic: Sequence[float],
    z_torso_opt: Optional[float],
) -> Tuple[bool, Optional[float]]:
    """Detect whether left or right arm is extended pointing, with missing-wrist-depth fallback."""
    best_reach = 0.0
    best_yaw: Optional[float] = None

    for s_idx, e_idx, w_idx in (
        (KP_L_SHOULDER, KP_L_ELBOW, KP_L_WRIST),
        (KP_R_SHOULDER, KP_R_ELBOW, KP_R_WRIST),
    ):
        if keypoints_xyc.shape[0] <= max(s_idx, e_idx, w_idx):
            continue
        s_conf = float(keypoints_xyc[s_idx, 2])
        w_conf = float(keypoints_xyc[w_idx, 2])
        if not (math.isfinite(s_conf) and math.isfinite(w_conf)) or s_conf < 0.30 or w_conf < 0.35:
            continue

        # Determine shoulder optical depth first as fallback reference for wrist
        s_depth_m = sample_keypoint_depth_m(
            float(keypoints_xyc[s_idx, 0]),
            float(keypoints_xyc[s_idx, 1]),
            depth_u16,
            depth_scale=depth_scale,
        )
        z_ref = s_depth_m if s_depth_m is not None else z_torso_opt
        p_s, _ = _get_kp_3d(
            keypoints_xyc, s_idx, depth_u16, intrinsics, depth_scale, cam_extrinsic, z_ref, min_conf=0.30
        )
        p_w, used_fb = _get_kp_3d(
            keypoints_xyc, w_idx, depth_u16, intrinsics, depth_scale, cam_extrinsic, z_ref, min_conf=0.35
        )
        if p_s is None or p_w is None:
            continue

        dvec = p_w - p_s
        reach_3d = float(np.linalg.norm(dvec))
        reach_xy = math.hypot(float(dvec[0]), float(dvec[1]))
        dz = float(dvec[2])

        # Must extend meaningfully outward (not resting straight down by side)
        if reach_3d < 0.28 or reach_xy < 0.24 or dz < -0.28:
            continue

        # Check elbow isn't sharply folded onto chest when elbow is reliable
        p_e, _ = _get_kp_3d(
            keypoints_xyc, e_idx, depth_u16, intrinsics, depth_scale, cam_extrinsic, z_ref, min_conf=0.25
        )
        if p_e is not None:
            v_es = p_s - p_e
            v_ew = p_w - p_e
            n_es = float(np.linalg.norm(v_es))
            n_ew = float(np.linalg.norm(v_ew))
            if n_es > 0.08 and n_ew > 0.08:
                cos_ang = float(np.clip(np.dot(v_es, v_ew) / (n_es * n_ew), -1.0, 1.0))
                elbow_deg = math.degrees(math.acos(cos_ang))
                # Folded arm (< 95 deg) unless clearly reaching far horizontally
                if elbow_deg < 95.0 and reach_xy < 0.34:
                    continue

        # Prefer true 3D wrist depth slightly over fallback if both arms tie, else larger XY reach
        score = reach_xy - (0.02 if used_fb else 0.0)
        if score > best_reach:
            best_reach = score
            best_yaw = wrap_deg(math.degrees(math.atan2(float(dvec[1]), float(dvec[0]))))

    if best_yaw is None:
        return False, None
    return True, float(best_yaw)


def _is_looking_down(
    keypoints_xyc: np.ndarray,
    depth_u16: Optional[np.ndarray],
    intrinsics: Sequence[float],
    depth_scale: float,
    cam_extrinsic: Sequence[float],
    z_torso_opt: Optional[float],
    speed_mps: float,
) -> bool:
    """Detect stationary person looking down (e.g. checking a phone)."""
    if speed_mps >= 0.25 or keypoints_xyc is None or keypoints_xyc.shape[0] < 7:
        return False
    nose_c = float(keypoints_xyc[KP_NOSE, 2])
    ls_c = float(keypoints_xyc[KP_L_SHOULDER, 2])
    rs_c = float(keypoints_xyc[KP_R_SHOULDER, 2])
    if (
        not math.isfinite(nose_c)
        or nose_c < 0.30
        or ((not math.isfinite(ls_c) or ls_c < 0.30) and (not math.isfinite(rs_c) or rs_c < 0.30))
    ):
        return False

    # 1. 3D check when nose & shoulders have valid depth
    p_nose, nose_fb = _get_kp_3d(
        keypoints_xyc, KP_NOSE, depth_u16, intrinsics, depth_scale, cam_extrinsic, None, min_conf=0.30
    )
    sh_zs: list = []
    for s_idx in (KP_L_SHOULDER, KP_R_SHOULDER):
        ps, ps_fb = _get_kp_3d(
            keypoints_xyc, s_idx, depth_u16, intrinsics, depth_scale, cam_extrinsic, z_torso_opt, min_conf=0.30
        )
        if ps is not None and not ps_fb:
            sh_zs.append(float(ps[2]))
    if p_nose is not None and (not nose_fb) and sh_zs:
        dz_head = float(p_nose[2]) - float(np.mean(sh_zs))
        if dz_head <= 0.12:
            return True

    # 2. 2D normalized pixel check (y increases downward in image)
    nose_x = float(keypoints_xyc[KP_NOSE, 0])
    nose_y = float(keypoints_xyc[KP_NOSE, 1])
    if not (math.isfinite(nose_x) and math.isfinite(nose_y)):
        return False
    sh_ys: list = []
    sh_xs: list = []
    for s_idx in (KP_L_SHOULDER, KP_R_SHOULDER):
        sx = float(keypoints_xyc[s_idx, 0])
        sy = float(keypoints_xyc[s_idx, 1])
        sc = float(keypoints_xyc[s_idx, 2])
        if math.isfinite(sc) and sc >= 0.30 and math.isfinite(sx) and math.isfinite(sy):
            sh_xs.append(sx)
            sh_ys.append(sy)
    if not sh_ys:
        return False
    sh_y = float(np.mean(sh_ys))

    scale_px = 0.0
    if len(sh_xs) == 2:
        scale_px = abs(sh_xs[0] - sh_xs[1])
    if scale_px < 12.0 and keypoints_xyc.shape[0] >= 13:
        hip_ys = [
            float(keypoints_xyc[h_idx, 1])
            for h_idx in (KP_L_HIP, KP_R_HIP)
            if math.isfinite(float(keypoints_xyc[h_idx, 2]))
            and float(keypoints_xyc[h_idx, 2]) >= 0.25
            and math.isfinite(float(keypoints_xyc[h_idx, 1]))
        ]
        if hip_ys:
            scale_px = max(scale_px, 0.55 * abs(float(np.mean(hip_ys)) - sh_y))
    if scale_px < 12.0:
        scale_px = 40.0

    # Upright person has (sh_y - nose_y) ~ 0.45..0.85 * shoulder_width; tilted down drops below 0.22 * scale
    if (sh_y - nose_y) <= 0.22 * scale_px:
        return True

    # Also check nose dropped substantially below eye line
    eye_ys = [
        float(keypoints_xyc[e_idx, 1])
        for e_idx in (KP_L_EYE, KP_R_EYE)
        if math.isfinite(float(keypoints_xyc[e_idx, 2]))
        and float(keypoints_xyc[e_idx, 2]) >= 0.30
        and math.isfinite(float(keypoints_xyc[e_idx, 1]))
    ]
    if eye_ys:
        eye_y = float(np.mean(eye_ys))
        if (nose_y - eye_y) >= 0.24 * scale_px and (sh_y - nose_y) <= 0.38 * scale_px:
            return True
    return False


def classify_posture_hint(
    *,
    pointing_active: bool,
    pointing_yaw_base_deg: Optional[float],
    vel_xy: Tuple[float, float],
    looking_down: bool,
) -> str:
    """Return one of the 6 canonical posture hints."""
    if pointing_active and pointing_yaw_base_deg is not None and math.isfinite(pointing_yaw_base_deg):
        yaw = wrap_deg(pointing_yaw_base_deg)
        if 30.0 <= yaw <= 150.0:
            return "pointing_left"
        if -150.0 <= yaw <= -30.0:
            return "pointing_right"
        return "pointing_forward"
    if looking_down:
        return "looking_down"
    speed = math.hypot(float(vel_xy[0]), float(vel_xy[1]))
    if speed >= 0.22:
        return "walking"
    return "standing_still"


def extract_person_pose_features(
    *,
    keypoints_xyc: Optional[np.ndarray],
    depth_u16: Optional[np.ndarray],
    intrinsics: Sequence[float],
    depth_scale: float = 0.001,
    cam_extrinsic: Sequence[float] = (0.2966, 0.0421, 0.3048, -1.25),
    torso_xyz_base: Optional[Sequence[float]] = None,
    bbox_xyxy: Optional[Sequence[float]] = None,
    history: Optional[PoseHistoryTracker] = None,
    track_id: int = 0,
    now: float = 0.0,
    world_xy: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    """Compute torso_yaw_base_deg, pointing_active/yaw, vel_xy, and posture_hint."""
    torso_arr: Optional[np.ndarray]
    if torso_xyz_base is not None:
        torso_arr = np.asarray(torso_xyz_base, dtype=np.float64)
    else:
        torso_arr = estimate_torso_xyz_base(
            keypoints_xyc, depth_u16, intrinsics, depth_scale=depth_scale,
            cam_extrinsic=cam_extrinsic, bbox_xyxy=bbox_xyxy,
        )

    z_torso_opt: Optional[float] = None
    if torso_arr is not None and torso_arr.size >= 3 and bool(np.all(np.isfinite(torso_arr[:3]))):
        z_torso_opt = base_link_to_optical_z(torso_arr, cam_extrinsic)
        if not math.isfinite(z_torso_opt) or z_torso_opt < 0.20:
            z_torso_opt = None

    torso_yaw_deg: Optional[float] = None
    raw_pointing = False
    raw_pointing_yaw: Optional[float] = None
    if keypoints_xyc is not None:
        kp = np.asarray(keypoints_xyc, dtype=np.float64)
        if kp.ndim == 2 and kp.shape[0] >= 13 and kp.shape[1] >= 3:
            torso_yaw_deg = _compute_torso_yaw_base_deg(
                kp, depth_u16, intrinsics, depth_scale, cam_extrinsic, z_torso_opt
            )
            raw_pointing, raw_pointing_yaw = _detect_raw_pointing(
                kp, depth_u16, intrinsics, depth_scale, cam_extrinsic, z_torso_opt
            )
    else:
        kp = np.zeros((0, 3), dtype=np.float64)

    pos_for_vel: Optional[Tuple[float, float]] = None
    if world_xy is not None:
        pos_for_vel = (float(world_xy[0]), float(world_xy[1]))
    elif torso_arr is not None and torso_arr.size >= 2:
        pos_for_vel = (float(torso_arr[0]), float(torso_arr[1]))

    if history is not None:
        vel_xy = history.update_velocity(track_id, now, pos_for_vel)
        pointing_active, pointing_yaw_deg = history.update_pointing(
            track_id, now, raw_pointing, raw_pointing_yaw
        )
    else:
        vel_xy = (0.0, 0.0)
        pointing_active = bool(raw_pointing)
        pointing_yaw_deg = round(wrap_deg(raw_pointing_yaw), 1) if raw_pointing_yaw is not None else None

    speed_mps = math.hypot(vel_xy[0], vel_xy[1])
    looking_down = (
        _is_looking_down(kp, depth_u16, intrinsics, depth_scale, cam_extrinsic, z_torso_opt, speed_mps)
        if kp.size > 0
        else False
    )
    posture_hint = classify_posture_hint(
        pointing_active=pointing_active,
        pointing_yaw_base_deg=pointing_yaw_deg,
        vel_xy=vel_xy,
        looking_down=looking_down,
    )

    return {
        "torso_xyz_base": (
            [round(float(torso_arr[0]), 3), round(float(torso_arr[1]), 3), round(float(torso_arr[2]), 3)]
            if torso_arr is not None and torso_arr.size >= 3 and bool(np.all(np.isfinite(torso_arr[:3])))
            else None
        ),
        "torso_yaw_base_deg": torso_yaw_deg,
        "pointing_active": bool(pointing_active),
        "pointing_yaw_base_deg": pointing_yaw_deg,
        "vel_xy": [float(vel_xy[0]), float(vel_xy[1])],
        "posture_hint": posture_hint,
    }
