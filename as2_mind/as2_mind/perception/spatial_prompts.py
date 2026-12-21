"""MobileRUA-inspired visual spatial prompts for System 1 & System 2.

1. Head D455 Reachability Mask Overlay + 0..1000 Normalized Coordinate Grid:
   Projects PiPER X reachable workspace (0.24 m <= r <= 0.68 m from arm_base at
   the detected tabletop/forward plane) onto the head RGB image so the fast VLM
   immediately sees whether an object is within arm reach or needs base docking.
2. Wrist D435i Close-Up Coordinate Grid + Center Crosshair.
3. SLAM BEV Memory Map Renderer:
   Draws robot pose arrow, saved waypoints, and VENOM object sightings (green =
   verified visual truth, orange = verbal assertion) onto floor map.png.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from as2_mind.perception.pixel_to_3d import project_world_to_pixel

DEFAULT_CALIBRATION_PATH = Path(__file__).resolve().parents[2] / "config" / "calibration.json"


def load_calibration(path: str | Path | None = None) -> dict[str, Any]:
    """Load shared camera/arm/basket calibration JSON safely, returning {} if absent."""
    p = Path(path) if path is not None else DEFAULT_CALIBRATION_PATH
    try:
        if not p.is_file():
            return {}
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def draw_norm_grid(bgr: np.ndarray, label: str = "") -> np.ndarray:
    """Draw a crisp 0..1000 normalized coordinate grid for VLM pixel picking."""
    out = bgr.copy()
    h, w = out.shape[:2]
    top_pad = 22 if label else 0
    if label:
        cv2.rectangle(out, (0, 0), (w, top_pad), (20, 24, 28), -1)
        cv2.putText(out, label, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 255, 190), 1, cv2.LINE_AA)
    # 5x5 grid lines at 200, 400, 600, 800
    for frac in (0.2, 0.4, 0.6, 0.8):
        x = int(round(frac * w))
        y = int(round(frac * h))
        cv2.line(out, (x, top_pad), (x, h - 1), (200, 220, 200), 1, cv2.LINE_AA)
        cv2.line(out, (0, y), (w - 1, y), (200, 220, 200), 1, cv2.LINE_AA)
        cv2.putText(out, str(int(frac * 1000)), (x + 3, top_pad + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 180), 1, cv2.LINE_AA)
        cv2.putText(out, str(int(frac * 1000)), (3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 180), 1, cv2.LINE_AA)
    return out


def annotate_head_with_reachability(
    rgb: np.ndarray,
    head_extrinsics: dict[str, Any] | None,
    arm_base_pose: dict[str, Any] | None,
    plane_z_world: float = 0.52,
    r_min_m: float = 0.24,
    r_max_m: float = 0.68,
) -> np.ndarray:
    """Overlay PiPER X reachable zone contour + 0..1000 grid on head RGB (returns BGR)."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if head_extrinsics is not None and arm_base_pose is not None:
        h_img, w_img = bgr.shape[:2]
        ap = np.array(arm_base_pose["pos_world"], dtype=np.float64)
        ar = np.array(arm_base_pose["rot_world"], dtype=np.float64).reshape(3, 3)
        outer_pts: list[tuple[int, int]] = []
        inner_pts: list[tuple[int, int]] = []
        for deg in range(-75, 76, 5):
            rad = math.radians(deg)
            for rad_m, bucket in ((r_max_m, outer_pts), (r_min_m, inner_pts)):
                p_local = np.array([rad_m * math.cos(rad), rad_m * math.sin(rad), 0.0])
                p_w = ap + ar @ p_local
                p_w[2] = plane_z_world
                px = project_world_to_pixel(p_w, head_extrinsics, clip_to_bounds=False)
                if px is not None:
                    bucket.append(px)
        overlay = bgr.copy()
        poly: list[tuple[int, int]] = []
        if len(outer_pts) >= 2:
            if len(inner_pts) >= 2:
                poly = outer_pts + list(reversed(inner_pts))
            else:
                y_bot = h_img + 200
                poly = outer_pts + [(outer_pts[-1][0], y_bot), (outer_pts[0][0], y_bot)]
        if len(poly) >= 4:
            pts_arr = np.array(poly, dtype=np.int32)
            cv2.fillPoly(overlay, [pts_arr], (40, 210, 70))
            bgr = cv2.addWeighted(overlay, 0.22, bgr, 0.78, 0.0)
            cv2.polylines(bgr, [pts_arr], True, (60, 255, 100), 2, cv2.LINE_AA)
    return draw_norm_grid(bgr, "HEAD D455 | Green Zone = PiPER X Reachable (0..1000 norm coords)")


def annotate_wrist_closeup(rgb: np.ndarray) -> np.ndarray:
    """Overlay 0..1000 grid + TCP center reticle on wrist D435i image (returns BGR)."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    cx, cy = w // 2, h // 2
    cv2.drawMarker(bgr, (cx, cy), (0, 255, 255), cv2.MARKER_CROSS, 18, 1, cv2.LINE_AA)
    return draw_norm_grid(bgr, "WRIST D435i | Eye-in-Hand Close-Up (0..1000 norm coords)")


def compose_dual_view(head_bgr: np.ndarray, wrist_bgr: np.ndarray) -> np.ndarray:
    """Side-by-side dual-camera composite for System 1 coarse-to-fine handover."""
    h1, w1 = head_bgr.shape[:2]
    w2_resized = cv2.resize(wrist_bgr, (w1, h1), interpolation=cv2.INTER_AREA)
    return np.hstack([head_bgr, w2_resized])


def render_bev_memory_map(
    map_png_path: Path,
    map_meta: dict[str, Any],
    robot_pose: tuple[float, float, float],
    waypoints: list[dict[str, Any]],
    objects: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    """Render SLAM BEV overview with robot pose, waypoints, and VENOM spatial object markers."""
    raw = cv2.imread(str(map_png_path), cv2.IMREAD_UNCHANGED)
    h, w = raw.shape[:2]
    canvas = np.full((h, w, 3), 245, dtype=np.uint8)
    if raw.ndim == 3 and raw.shape[2] == 4:
        canvas[raw[:, :, 3] > 60] = (180, 120, 60)
    else:
        canvas[raw[:, :, 0] < 220] = (180, 120, 60)

    x0, y0, res = map_meta["x0"], map_meta["y0"], map_meta["resolution"]

    def w2p(x: float, y: float) -> tuple[int, int]:
        return int(np.clip(round((x - x0) / res), 0, w - 1)), int(np.clip(round(h - 1 - (y - y0) / res), 0, h - 1))

    for wp in waypoints:
        px, py = w2p(float(wp["x"]), float(wp["y"]))
        cv2.circle(canvas, (px, py), 5, (200, 120, 0), -1)
        cv2.putText(canvas, str(wp["name"]), (px + 6, py), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 80, 0), 1)

    for obj in objects:
        if obj.get("visual_x") is not None and obj.get("visual_y") is not None:
            px, py = w2p(float(obj["visual_x"]), float(obj["visual_y"]))
            cv2.circle(canvas, (px, py), 6, (20, 180, 40), -1)
            cv2.putText(canvas, f"{obj['name']}(V)", (px + 7, py), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (10, 130, 20), 1)

    rx, ry, ryaw = robot_pose
    rpx, rpy = w2p(rx, ry)
    cv2.circle(canvas, (rpx, rpy), 7, (0, 0, 230), -1)
    ax, ay = w2p(rx + 1.0 * math.cos(ryaw), ry + 1.0 * math.sin(ryaw))
    cv2.arrowedLine(canvas, (rpx, rpy), (ax, ay), (0, 0, 230), 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path
