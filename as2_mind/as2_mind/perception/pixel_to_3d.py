"""Exact 2D pixel -> 3D point unprojection and coordinate frame conversion.

Works identically in MuJoCo simulation (using live extrinsics from /arm/state)
and on the physical robot dog (using handeye.json / tip_cam.json / head mount TF).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from as2_mind.perception.shm_reader import RGBDFrame


@dataclass(frozen=True)
class Point3DResult:
    x: float
    y: float
    z: float
    frame: str
    camera: str
    u: int
    v: int
    depth_m: float
    depth_valid_ratio: float
    uncertainty_m: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "z": round(self.z, 4),
            "frame": self.frame,
            "camera": self.camera,
            "u": self.u,
            "v": self.v,
            "depth_m": round(self.depth_m, 4),
            "depth_valid_ratio": round(self.depth_valid_ratio, 3),
            "uncertainty_m": round(self.uncertainty_m, 4),
        }


def unproject_pixel(
    frame: RGBDFrame,
    u: int,
    v: int,
    cam_extrinsics: dict[str, Any],
    target_frame: str = "world",
    arm_base_pose: dict[str, Any] | None = None,
    robot_base_pose: dict[str, Any] | None = None,
    patch_px: int = 5,
    min_depth_m: float = 0.06,
    max_depth_m: float = 8.0,
) -> Point3DResult | None:
    """Unproject pixel (u, v) using median depth inside a patch_px x patch_px window.

    Supports normalized 0..1000 coordinates if caller converts beforehand, or raw pixel (0..W-1, 0..H-1).
    """
    if frame.fx <= 0 or frame.fy <= 0:
        raise ValueError("Invalid camera intrinsics: fx/fy must be > 0")
    if not (math.isfinite(u) and math.isfinite(v)):
        raise ValueError("Pixel coordinates (u, v) must be finite")
    if patch_px < 1:
        raise ValueError("patch_px must be >= 1")
    if target_frame not in ("camera", "world", "map", "arm_base", "base_link"):
        raise ValueError(f"Unsupported target_frame: {target_frame}")
    if target_frame == "arm_base" and arm_base_pose is None:
        raise ValueError("arm_base_pose is required when target_frame='arm_base'")
    if target_frame == "base_link" and robot_base_pose is None:
        raise ValueError("robot_base_pose is required when target_frame='base_link'")

    h, w = frame.depth_mm.shape
    u_i = int(np.clip(round(u), 0, w - 1))
    v_i = int(np.clip(round(v), 0, h - 1))
    half = max(0, patch_px // 2)
    y0, y1 = max(0, v_i - half), min(h, v_i + half + 1)
    x0, x1 = max(0, u_i - half), min(w, u_i + half + 1)
    patch_m = frame.depth_mm[y0:y1, x0:x1].astype(np.float64) / 1000.0
    valid = patch_m[(patch_m >= min_depth_m) & (patch_m <= max_depth_m)]
    total = max(1, patch_m.size)
    if valid.size == 0:
        return None
    z_c = float(np.median(valid))
    std_m = float(np.std(valid)) if valid.size > 1 else 0.005

    # OpenCV pinhole camera frame (+X right, +Y down, +Z forward)
    x_c = (u_i - frame.cx) * z_c / frame.fx
    y_c = (v_i - frame.cy) * z_c / frame.fy
    p_cam = np.array([x_c, y_c, z_c], dtype=np.float64)

    if target_frame == "camera":
        p_out = p_cam
    else:
        pos_w = np.array(cam_extrinsics["pos_world"], dtype=np.float64)
        rot_w_cv = np.array(cam_extrinsics["rot_world_from_cv"], dtype=np.float64).reshape(3, 3)
        p_world = pos_w + rot_w_cv @ p_cam
        if target_frame in ("world", "map"):
            p_out = p_world
        elif target_frame == "arm_base" and arm_base_pose is not None:
            ap = np.array(arm_base_pose["pos_world"], dtype=np.float64)
            ar = np.array(arm_base_pose["rot_world"], dtype=np.float64).reshape(3, 3)
            p_out = ar.T @ (p_world - ap)
        elif target_frame == "base_link" and robot_base_pose is not None:
            bp = np.array(robot_base_pose["pos_world"], dtype=np.float64)
            br = np.array(robot_base_pose["rot_world"], dtype=np.float64).reshape(3, 3)
            p_out = br.T @ (p_world - bp)
        else:
            p_out = p_world

    return Point3DResult(
        x=float(p_out[0]),
        y=float(p_out[1]),
        z=float(p_out[2]),
        frame=target_frame,
        camera=frame.camera,
        u=u_i,
        v=v_i,
        depth_m=z_c,
        depth_valid_ratio=float(valid.size / total),
        uncertainty_m=max(0.004, std_m),
    )


def project_world_to_pixel(
    p_world: np.ndarray,
    cam_extrinsics: dict[str, Any],
    clip_to_bounds: bool = True,
) -> tuple[int, int] | None:
    """Project a 3D world point into camera pixel (u, v); returns None if behind camera."""
    pw = np.asarray(p_world, dtype=np.float64)
    if not np.all(np.isfinite(pw)):
        return None
    pos_w = np.array(cam_extrinsics["pos_world"], dtype=np.float64)
    rot_w_cv = np.array(cam_extrinsics["rot_world_from_cv"], dtype=np.float64).reshape(3, 3)
    p_cam = rot_w_cv.T @ (pw - pos_w)
    if p_cam[2] <= 0.05:
        return None
    u = cam_extrinsics["fx"] * (p_cam[0] / p_cam[2]) + cam_extrinsics["cx"]
    v = cam_extrinsics["fy"] * (p_cam[1] / p_cam[2]) + cam_extrinsics["cy"]
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    w = int(cam_extrinsics.get("width", 640))
    h = int(cam_extrinsics.get("height", 480))
    if clip_to_bounds:
        if 0 <= u < w and 0 <= v < h:
            return int(round(u)), int(round(v))
        return None
    u_clamped = int(max(-4000, min(4000, round(u))))
    v_clamped = int(max(-4000, min(4000, round(v))))
    return u_clamped, v_clamped


def head_optical_to_arm_base_matrix(calibration: dict[str, Any]) -> np.ndarray | None:
    """Return 4x4 T_armbase_d455_optical from calibrated T_d455_optical_to_armbase (bypasses LiDAR error)."""
    block = calibration.get("T_d455_optical_to_armbase")
    if not isinstance(block, dict) or "matrix4x4" not in block:
        return None
    mat = np.array(block["matrix4x4"], dtype=np.float64)
    if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
        return None
    return np.linalg.inv(mat)


def unproject_head_to_arm_base_direct(
    frame: RGBDFrame,
    u: int,
    v: int,
    calibration: dict[str, Any],
    patch_px: int = 5,
) -> Point3DResult | None:
    """Direct D455 optical pixel -> arm_base 3D point via T_d455_optical_to_armbase."""
    t_arm_cam = head_optical_to_arm_base_matrix(calibration)
    if t_arm_cam is None:
        return None
    res_cam = unproject_pixel(
        frame=frame,
        u=u,
        v=v,
        cam_extrinsics={},
        target_frame="camera",
        patch_px=patch_px,
    )
    if res_cam is None:
        return None
    p_arm = (t_arm_cam @ np.array([res_cam.x, res_cam.y, res_cam.z, 1.0], dtype=np.float64))[:3]
    return Point3DResult(
        x=float(p_arm[0]),
        y=float(p_arm[1]),
        z=float(p_arm[2]),
        frame="arm_base",
        camera=frame.camera,
        u=res_cam.u,
        v=res_cam.v,
        depth_m=res_cam.depth_m,
        depth_valid_ratio=res_cam.depth_valid_ratio,
        uncertainty_m=res_cam.uncertainty_m,
    )
