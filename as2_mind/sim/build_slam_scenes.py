#!/usr/bin/env python3
"""Build dual-floor MuJoCo 3D scenes directly from cleaned As2 SLAM PCD maps.

Upgraded with:
- Upgrade A: 1:1 hardware parity Unitree As2 + Hesai + CAD neck bridge + D455 + PiPER X + D435i + rear basket.
- Upgrade B: Ground-First local ~1 m tilt-compensated z_floor(x, y), relative-height dz slicing,
  observed-ground interior mask (unmapped exterior marked occ=1), and unified 3-in-1 generation
  (map.png, nav_occ.npy, floor{1,5}_scene.xml).

Outputs under /home/yzc/as2_mind/sim/:
  - slam_maps/floor1/{map.png, map_meta.json, points.json, nav_occ_walls.npy, nav_occ.npy}
  - slam_maps/floor5/{map.png, map_meta.json, points.json, nav_occ_walls.npy, nav_occ.npy}
  - scenes/robot_as2_piperx.xml
  - scenes/floor1_scene.xml
  - scenes/floor5_scene.xml
  - scenes/scene_manifest.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, "/home/yzc/as2_ros2_ws_backup/as2_nav/tools")
from make_map_generic import read_pcd_xyz

ROOT = Path("/home/yzc/as2_mind")
SIM_DIR = ROOT / "sim"
SLAM_DIR = SIM_DIR / "slam_maps"
SCENES_DIR = SIM_DIR / "scenes"
ASSETS_DIR = SIM_DIR / "assets"

PCD_SOURCES = {
    "floor1": Path("/media/yzc/E/BUILD2_20261206_150832_outputs/maps/map_lower.pcd"),
    "floor5": Path("/media/yzc/E/BUILD2_20261206_150832_outputs/maps/map_upper.pcd"),
}

# Tight clean indoor bounds from real BUILD2 point cloud inspection
FLOOR_BOUNDS = {
    "floor1": {"x0": -11.5, "x1": 9.5, "y0": -32.0, "y1": 8.0, "res": 0.05},
    "floor5": {"x0": -46.0, "x1": 13.0, "y0": -7.0, "y1": 46.0, "res": 0.05},
}


def estimate_local_ground_z(
    pts: np.ndarray,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    cell_res: float = 0.50,
) -> tuple[np.ndarray, int, int, float]:
    """Estimate local ~1 m tilt-compensated ground surface z_floor(x, y) via dense-lowest-mode."""
    cw = int(math.ceil((x1 - x0) / cell_res))
    ch = int(math.ceil((y1 - y0) / cell_res))
    cix = np.clip(((pts[:, 0] - x0) / cell_res).astype(np.int32), 0, cw - 1)
    ciy = np.clip(((pts[:, 1] - y0) / cell_res).astype(np.int32), 0, ch - 1)
    cflat = ciy * cw + cix
    order = np.argsort(cflat)
    s_idx = cflat[order]
    s_z = pts[order, 2]
    uniq, start, counts = np.unique(s_idx, return_index=True, return_counts=True)

    z_cell = np.full((ch, cw), np.nan, dtype=np.float32)
    z_bins = np.arange(-1.20, 1.40, 0.06)
    for u, s, c in zip(uniq, start, counts):
        if c < 4:
            continue
        zs = s_z[s : s + c]
        zs_low = zs[(zs >= -1.20) & (zs <= 1.35)]
        if len(zs_low) < 4:
            continue
        hist, edges = np.histogram(zs_low, bins=z_bins)
        thresh = max(3, int(0.20 * hist.max()))
        hits = np.where(hist >= thresh)[0]
        if len(hits):
            b0 = int(hits[0])
            lo, hi = float(edges[b0]) - 0.04, float(edges[b0]) + 0.10
            in_bin = zs_low[(zs_low >= lo) & (zs_low <= hi)]
            if len(in_bin):
                r, col = divmod(int(u), cw)
                z_cell[r, col] = float(np.median(in_bin))

    # Local ~1 m neighborhood (3x3 of 0.5 m = 1.5 m x 1.5 m -> ~0.75 m radius) median smoothing & gap fill
    pad = np.pad(z_cell, 1, constant_values=np.nan)
    patches = np.lib.stride_tricks.sliding_window_view(pad, (3, 3))
    vcnt = np.sum(~np.isnan(patches), axis=(2, 3))
    z_floor = np.full((ch, cw), np.nan, dtype=np.float32)
    ys, xs = np.where(vcnt >= 2)
    if len(ys):
        z_floor[ys, xs] = np.nanmedian(patches[ys, xs].reshape(-1, 9), axis=1)
    return z_floor, cw, ch, cell_res


def build_floor_maps_and_walls(
    floor_id: str,
    pcd_path: Path,
    bounds: dict[str, float],
    furniture_clear_boxes: list[tuple[float, float, float, float]],
    anchor_points: list[tuple[float, float]] | None = None,
) -> tuple[dict[str, Any], list[tuple[float, float, float, float]]]:
    """Ground-First 3-in-1 generator: map.png, nav_occ_walls.npy (walls + unmapped exterior=1), and 3D wall boxes."""
    xyz = read_pcd_xyz(str(pcd_path))
    x0, x1 = bounds["x0"], bounds["x1"]
    y0, y1 = bounds["y0"], bounds["y1"]
    res = bounds["res"]
    w = int(math.ceil((x1 - x0) / res))
    h = int(math.ceil((y1 - y0) / res))

    in_xy = (
        (xyz[:, 0] >= x0) & (xyz[:, 0] < x1)
        & (xyz[:, 1] >= y0) & (xyz[:, 1] < y1)
    )
    pts = xyz[in_xy]

    # 1. Local ~1 m tilt-compensated ground elevation z_floor(x, y) & relative height dz
    z_floor_c, cw, ch, c_res = estimate_local_ground_z(pts, x0, x1, y0, y1, cell_res=0.50)
    cix = np.clip(((pts[:, 0] - x0) / c_res).astype(np.int32), 0, cw - 1)
    ciy = np.clip(((pts[:, 1] - y0) / c_res).astype(np.int32), 0, ch - 1)
    zf_pts = z_floor_c[ciy, cix]
    ok_zf = np.isfinite(zf_pts)
    dz = np.where(ok_zf, pts[:, 2] - zf_pts, np.nan)

    # 2. Coarse 0.25 m grid for Ground-First observed-ground interior & relative-height wall boxes
    w_res = 0.25
    ww = int(math.ceil((x1 - x0) / w_res))
    wh = int(math.ceil((y1 - y0) / w_res))
    wix_all = np.clip(((pts[:, 0] - x0) / w_res).astype(np.int32), 0, ww - 1)
    wiy_all = np.clip(((pts[:, 1] - y0) / w_res).astype(np.int32), 0, wh - 1)

    # Observed-ground cells (dz in [-0.15, 0.25]) -> close tiny 1-cell shadows inside rooms
    m_gnd = ok_zf & (dz >= -0.15) & (dz <= 0.25)
    g_cnt = np.zeros((wh, ww), dtype=np.int32)
    np.add.at(g_cnt, (wiy_all[m_gnd], wix_all[m_gnd]), 1)
    obs_gnd = (g_cnt >= 1).astype(np.uint8)
    interior = cv2.morphologyEx(obs_gnd, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    # Relative-height wall slice (dz in [1.10, 1.95]): above tables/chairs, strictly below 2.2 m ceilings
    m_wall = ok_zf & (dz >= 1.10) & (dz <= 1.95)
    wgrid = np.zeros((wh, ww), dtype=np.int32)
    np.add.at(wgrid, (wiy_all[m_wall], wix_all[m_wall]), 1)

    wall_mask = (wgrid >= 10).astype(np.uint8)
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(wall_mask, connectivity=8)
    clean_mask = np.zeros_like(wall_mask)
    for lbl in range(1, num_lbl):
        if stats[lbl, cv2.CC_STAT_AREA] >= 3:
            clean_mask[labels == lbl] = 1

    # Clear explicit semantic zones (furniture placement / doorway / elevator lobby)
    for cx0, cy0, cx1, cy1 in furniture_clear_boxes:
        gx0 = max(0, int((cx0 - x0) / w_res))
        gx1 = min(ww, int(math.ceil((cx1 - x0) / w_res)))
        gy0 = max(0, int((cy0 - y0) / w_res))
        gy1 = min(wh, int(math.ceil((cy1 - y0) / w_res)))
        clean_mask[gy0:gy1, gx0:gx1] = 0

    # Fill tiny isolated non-wall scan-shadow holes inside walkable interior (<= 12 cells @ 0.25m)
    free_raw = (interior == 1) & (clean_mask == 0)
    inv_free = (~free_raw).astype(np.uint8)
    nl_h, lbl_h, st_h, _ = cv2.connectedComponentsWithStats(inv_free, connectivity=4)
    for l_idx in range(1, nl_h):
        if st_h[l_idx, cv2.CC_STAT_AREA] <= 12:
            m_hole = lbl_h == l_idx
            if not np.any(clean_mask[m_hole]):
                interior[m_hole] = 1

    # Keep only connected walkable interior components containing semantic anchor_points (or largest component)
    free_cand = ((interior == 1) & (clean_mask == 0)).astype(np.uint8)
    nl_w, lbl_w, st_w, _ = cv2.connectedComponentsWithStats(free_cand, connectivity=4)
    keep_lbls: set[int] = set()
    if anchor_points:
        for ax, ay in anchor_points:
            ac = int(np.clip((ax - x0) / w_res, 0, ww - 1))
            ar = int(np.clip((ay - y0) / w_res, 0, wh - 1))
            lbl_val = int(lbl_w[ar, ac])
            if lbl_val > 0:
                keep_lbls.add(lbl_val)
    if not keep_lbls and nl_w > 1:
        areas = [(int(st_w[i, cv2.CC_STAT_AREA]), i) for i in range(1, nl_w)]
        keep_lbls.add(max(areas)[1])
    walkable_mask = np.isin(lbl_w, list(keep_lbls)).astype(np.uint8)

    # 3. Unified 0.05 m HMI map.png from Ground-First dz in [0.30, 1.40] + 3D wall mask
    m_hmi = ok_zf & (dz > 0.30) & (dz < 1.40)
    pts_hmi = pts[m_hmi]
    ix = np.clip(((pts_hmi[:, 0] - x0) / res).astype(np.int32), 0, w - 1)
    iy = np.clip(((pts_hmi[:, 1] - y0) / res).astype(np.int32), 0, h - 1)
    grid = np.zeros((h, w), dtype=np.int32)
    np.add.at(grid, (iy, ix), 1)

    xs_05 = x0 + (np.arange(w) + 0.5) * res
    ys_05 = y0 + (np.arange(h) + 0.5) * res
    cg_05 = np.clip(((xs_05 - x0) / w_res).astype(np.int32), 0, ww - 1)
    rg_05 = np.clip(((ys_05 - y0) / w_res).astype(np.int32), 0, wh - 1)
    wall_05 = clean_mask[rg_05[:, None], cg_05[None, :]] > 0
    walk_05 = walkable_mask[rg_05[:, None], cg_05[None, :]] > 0
    occ_hmi = (grid >= 3) | wall_05

    out_dir = SLAM_DIR / floor_id
    out_dir.mkdir(parents=True, exist_ok=True)
    img = np.zeros((h, w, 4), dtype=np.uint8)
    # Unmapped exterior shaded softly (alpha=40 <= 60 so wall threshold >60 remains clean)
    img[~walk_05] = (32, 38, 48, 40)
    img[grid == 1] = (90, 140, 200, 45)
    img[grid == 2] = (90, 150, 215, 110)
    img[occ_hmi] = (90, 160, 230, 200)
    Image.fromarray(img[::-1], "RGBA").save(out_dir / "map.png")

    meta = {
        "resolution": res,
        "width": w,
        "height": h,
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "dzmin": 0.30,
        "dzmax": 1.40,
        "wall_dzmin": 1.10,
        "wall_dzmax": 1.95,
        "ground_first": True,
        "floor_id": floor_id,
    }
    (out_dir / "map_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # 4. Greedy maximal-rectangle decomposition for MuJoCo 3D wall boxes
    rem = clean_mask.copy()
    wall_boxes: list[tuple[float, float, float, float]] = []
    spans_by_row: dict[int, list[tuple[int, int]]] = {}
    for ry in range(wh):
        rx = 0
        row_spans = []
        while rx < ww:
            if rem[ry, rx]:
                start_x = rx
                while rx < ww and rem[ry, rx]:
                    rx += 1
                row_spans.append((start_x, rx))
            else:
                rx += 1
        spans_by_row[ry] = row_spans

    active: dict[tuple[int, int], int] = {}
    rects: list[tuple[int, int, int, int]] = []
    for ry in range(wh + 1):
        cur = set(spans_by_row.get(ry, []))
        for span in list(active.keys()):
            if span not in cur:
                sy = active.pop(span)
                rects.append((span[0], sy, span[1], ry))
        for span in cur:
            if span not in active:
                active[span] = ry

    for sx, sy, ex, ey in rects:
        bx0 = x0 + sx * w_res
        bx1 = x0 + ex * w_res
        by0 = y0 + sy * w_res
        by1 = y0 + ey * w_res
        cx = 0.5 * (bx0 + bx1)
        cy = 0.5 * (by0 + by1)
        hx = max(0.08, 0.5 * (bx1 - bx0))
        hy = max(0.08, 0.5 * (by1 - by0))
        wall_boxes.append((cx, cy, hx, hy))

    # 5. Unified 0.10 m navigation occupancy grid: unmapped exterior = 1, MuJoCo wall boxes = 1, interior walkable = 0
    nav_res = 0.10
    nw = int(math.ceil((x1 - x0) / nav_res))
    nh = int(math.ceil((y1 - y0) / nav_res))
    xs_n = x0 + (np.arange(nw) + 0.5) * nav_res
    ys_n = y0 + (np.arange(nh) + 0.5) * nav_res
    cg_n = np.clip(((xs_n - x0) / w_res).astype(np.int32), 0, ww - 1)
    rg_n = np.clip(((ys_n - y0) / w_res).astype(np.int32), 0, wh - 1)
    walk_nav = walkable_mask[rg_n[:, None], cg_n[None, :]]

    nav_occ = np.where(walk_nav == 1, 0, 1).astype(np.uint8)
    for cx, cy, hx, hy in wall_boxes:
        gx0 = max(0, int((cx - hx - x0) / nav_res))
        gx1 = min(nw, int(math.ceil((cx + hx - x0) / nav_res)))
        gy0 = max(0, int((cy - hy - y0) / nav_res))
        gy1 = min(nh, int(math.ceil((cy + hy - y0) / nav_res)))
        nav_occ[gy0:gy1, gx0:gx1] = 1
    np.save(out_dir / "nav_occ_walls.npy", nav_occ)

    print(
        f"[{floor_id}] Ground-First 3-in-1: map.png={w}x{h} occ={int(occ_hmi.sum())} "
        f"walkable_cells={int(walkable_mask.sum())} wall_cells={int(clean_mask.sum())} -> merged_boxes={len(wall_boxes)}"
    )
    return meta, wall_boxes


def write_robot_xml(path: Path) -> None:
    """Write self-contained Scheme A Unitree As2 + PiPER X + dual RGB-D + rear basket MJCF.

    Scheme A:
    - Base uses planar collision slide_x + slide_y + hinge_yaw (stable, zero tipping,
      real wall/furniture collision, fast simulation).
    - Four Unitree As2 legs fixed in natural standing posture (real STL meshes + visual fidelity).
    - PiPER X 6-DOF arm + coupled parallel gripper are 100% real rigid-body dynamics.
    - Head D455 (`head_rgbd`) + Wrist D435i (`wrist_rgbd`) + Rear Cargo Basket (`cargo_basket`).
    """
    xml = """<mujocoinclude>
  <!-- Scheme A: Planar collision Unitree As2 chassis + full dynamic PiPER X arm + dual RGB-D + basket -->
  <body name="robot_base" pos="0 0 0.43">
    <inertial pos="0.05 0 0.025" mass="16.5" diaginertia="0.22 0.40 0.42" />
    <joint name="base_x" type="slide" axis="1 0 0" damping="35" armature="0.5" />
    <joint name="base_y" type="slide" axis="0 1 0" damping="35" armature="0.5" />
    <joint name="base_yaw" type="hinge" axis="0 0 1" damping="12" armature="0.2" />

    <site name="base_imu" pos="0 0 0" size="0.01" group="4" rgba="0.1 0.8 1 0.4" />
    <site name="hesai_lidar" pos="0.283 0 0.078" quat="0.48536 0.508508 0.555133 0.444604" size="0.015" group="4" rgba="0.1 0.8 1 0.4" />
    <site name="head_lidar" pos="0.283 0 0.078" quat="0.48536 0.508508 0.555133 0.444604" size="0.015" group="4" rgba="0.1 0.8 1 0.4" />

    <!-- As2 Chassis Visual & Collision -->
    <geom name="as2_base_visual" type="mesh" mesh="as2_base_link" contype="0" conaffinity="0" group="2" density="0" rgba="0.79 0.82 0.92 1" />
    <geom name="as2_base_col" type="box" pos="0.02 0 0.02" size="0.30 0.19 0.09" group="3" contype="1" conaffinity="1" rgba="0.20 0.75 0.35 0.45" />
    <geom name="hesai_dome_visual" type="sphere" pos="0.283 0 0.078" size="0.044" contype="0" conaffinity="0" group="2" density="0" rgba="0.12 0.14 0.18 1" />

    <!-- Standing As2 Legs (visual meshes in canonical standing stance q=[-0.05, 0.82, -1.58]) -->
    <body name="fl_leg_group" pos="0.2119 0.06 0">
      <geom name="as2_fl_hip_vis" type="mesh" mesh="as2_FL_hip" contype="0" conaffinity="0" group="2" density="0" rgba="0.79 0.82 0.92 1" />
      <body name="fl_thigh_fixed" pos="0 0.1054 0" euler="0 0.80 0">
        <geom name="as2_fl_thigh_vis" type="mesh" mesh="as2_FL_thigh" contype="0" conaffinity="0" group="2" density="0" rgba="0.79 0.82 0.92 1" />
        <body name="fl_calf_fixed" pos="0 0 -0.212" euler="0 -1.55 0">
          <geom name="as2_fl_calf_vis" type="mesh" mesh="as2_FL_calf" contype="0" conaffinity="0" group="2" density="0" rgba="0.79 0.82 0.92 1" />
          <geom name="as2_fl_foot_vis" type="mesh" mesh="as2_FL_foot" pos="0 0 -0.21344" contype="0" conaffinity="0" group="2" density="0" rgba="0.22 0.24 0.28 1" />
        </body>
      </body>
    </body>
    <body name="fr_leg_group" pos="0.2119 -0.06 0">
      <geom name="as2_fr_hip_vis" type="mesh" mesh="as2_FR_hip" contype="0" conaffinity="0" group="2" density="0" rgba="0.79 0.82 0.92 1" />
      <body name="fr_thigh_fixed" pos="0 -0.1054 0" euler="0 0.80 0">
        <geom name="as2_fr_thigh_vis" type="mesh" mesh="as2_FR_thigh" contype="0" conaffinity="0" group="2" density="0" rgba="0.79 0.82 0.92 1" />
        <body name="fr_calf_fixed" pos="0 0 -0.212" euler="0 -1.55 0">
          <geom name="as2_fr_calf_vis" type="mesh" mesh="as2_FR_calf" contype="0" conaffinity="0" group="2" density="0" rgba="0.79 0.82 0.92 1" />
          <geom name="as2_fr_foot_vis" type="mesh" mesh="as2_FR_foot" pos="0 0 -0.21344" contype="0" conaffinity="0" group="2" density="0" rgba="0.22 0.24 0.28 1" />
        </body>
      </body>
    </body>
    <body name="rl_leg_group" pos="-0.2119 0.06 0">
      <geom name="as2_rl_hip_vis" type="mesh" mesh="as2_RL_hip" contype="0" conaffinity="0" group="2" density="0" rgba="0.79 0.82 0.92 1" />
      <body name="rl_thigh_fixed" pos="0 0.1054 0" euler="0 0.80 0">
        <geom name="as2_rl_thigh_vis" type="mesh" mesh="as2_RL_thigh" contype="0" conaffinity="0" group="2" density="0" rgba="0.79 0.82 0.92 1" />
        <body name="rl_calf_fixed" pos="0 0 -0.212" euler="0 -1.55 0">
          <geom name="as2_rl_calf_vis" type="mesh" mesh="as2_RL_calf" contype="0" conaffinity="0" group="2" density="0" rgba="0.79 0.82 0.92 1" />
          <geom name="as2_rl_foot_vis" type="mesh" mesh="as2_RL_foot" pos="0 0 -0.21344" contype="0" conaffinity="0" group="2" density="0" rgba="0.22 0.24 0.28 1" />
        </body>
      </body>
    </body>
    <body name="rr_leg_group" pos="-0.2119 -0.06 0">
      <geom name="as2_rr_hip_vis" type="mesh" mesh="as2_RR_hip" contype="0" conaffinity="0" group="2" density="0" rgba="0.79 0.82 0.92 1" />
      <body name="rr_thigh_fixed" pos="0 -0.1054 0" euler="0 0.80 0">
        <geom name="as2_rr_thigh_vis" type="mesh" mesh="as2_RR_thigh" contype="0" conaffinity="0" group="2" density="0" rgba="0.79 0.82 0.92 1" />
        <body name="rr_calf_fixed" pos="0 0 -0.212" euler="0 -1.55 0">
          <geom name="as2_rr_calf_vis" type="mesh" mesh="as2_RR_calf" contype="0" conaffinity="0" group="2" density="0" rgba="0.79 0.82 0.92 1" />
          <geom name="as2_rr_foot_vis" type="mesh" mesh="as2_RR_foot" pos="0 0 -0.21344" contype="0" conaffinity="0" group="2" density="0" rgba="0.22 0.24 0.28 1" />
        </body>
      </body>
    </body>

    <!-- CAD Neck Bridge Bracket (as2_neck_bridge_basket_d435_d455.scad) + Head RealSense D455 (263122303545) -->
    <geom name="neck_bridge_clamp_vis" type="box" pos="0.173 0 0.138" size="0.017 0.042 0.022" contype="0" conaffinity="0" group="2" density="0" rgba="0.93 0.94 0.95 1" />
    <geom name="neck_bridge_ear_l_vis" type="box" pos="0.248 0.059 0.135" size="0.010 0.009 0.010" contype="0" conaffinity="0" group="2" density="0" rgba="0.93 0.94 0.95 1" />
    <geom name="neck_bridge_ear_r_vis" type="box" pos="0.248 -0.059 0.135" size="0.010 0.009 0.010" contype="0" conaffinity="0" group="2" density="0" rgba="0.93 0.94 0.95 1" />
    <geom name="neck_bridge_mast_vis" type="box" pos="0.173 0 0.218" size="0.013 0.030 0.068" contype="0" conaffinity="0" group="2" density="0" rgba="0.93 0.94 0.95 1" />
    <geom name="neck_bridge_truss_l_vis" type="capsule" fromto="0.180 0.026 0.165 0.278 0.026 0.285" size="0.007" contype="0" conaffinity="0" group="2" density="0" rgba="0.93 0.94 0.95 1" />
    <geom name="neck_bridge_truss_r_vis" type="capsule" fromto="0.180 -0.026 0.165 0.278 -0.026 0.285" size="0.007" contype="0" conaffinity="0" group="2" density="0" rgba="0.93 0.94 0.95 1" />
    <geom name="neck_bridge_ear_strut_l_vis" type="capsule" fromto="0.248 0.058 0.140 0.275 0.042 0.285" size="0.007" contype="0" conaffinity="0" group="2" density="0" rgba="0.93 0.94 0.95 1" />
    <geom name="neck_bridge_ear_strut_r_vis" type="capsule" fromto="0.248 -0.058 0.140 0.275 -0.042 0.285" size="0.007" contype="0" conaffinity="0" group="2" density="0" rgba="0.93 0.94 0.95 1" />
    <geom name="neck_bridge_deck_vis" type="box" pos="0.2225 0 0.286" size="0.0625 0.058 0.004" contype="0" conaffinity="0" group="2" density="0" rgba="0.93 0.94 0.95 1" />
    <geom name="head_cam_housing_vis" type="box" pos="0.286 0.015 0.3048" size="0.014 0.062 0.0145" contype="0" conaffinity="0" group="2" density="0" rgba="0.15 0.17 0.20 1" />
    <camera name="head_rgbd" pos="0.2966 0.0421 0.3048" quat="-0.497880 -0.491152 0.505769 0.505057" fovy="58" />

    <!-- Chase 3rd-person camera mounted relative to robot for crisp live web dashboard -->
    <camera name="chase_cam" pos="-1.55 -0.85 1.35" xyaxes="0.48 -0.88 0 0.42 0.23 0.88" fovy="58" />

    <!-- Rear Cargo Basket (1:1 calibrated 0.288 x 0.218 x 0.115 m canvas-lined wire basket, ~8.9 cm behind arm_link00) -->
    <body name="cargo_basket" pos="-0.190 0.0 0.120">
      <geom name="basket_floor_vis" type="box" pos="0 0 0.003" size="0.144 0.109 0.003" contype="0" conaffinity="0" group="2" density="0" rgba="0.82 0.76 0.62 1" />
      <geom name="basket_floor_col" type="box" pos="0 0 0.003" size="0.144 0.109 0.003" group="3" mass="0.15" condim="4" friction="0.9 0.02 0.002" rgba="0.20 0.75 0.35 0.45" />
      <geom name="basket_front_vis" type="box" pos="0.141 0 0.0605" size="0.003 0.109 0.0545" contype="0" conaffinity="0" group="2" density="0" rgba="0.88 0.83 0.70 1" />
      <geom name="basket_front_col" type="box" pos="0.141 0 0.0605" size="0.003 0.109 0.0545" group="3" mass="0.06" condim="4" rgba="0.25 0.55 0.90 0.45" />
      <geom name="basket_rear_vis" type="box" pos="-0.141 0 0.0605" size="0.003 0.109 0.0545" contype="0" conaffinity="0" group="2" density="0" rgba="0.88 0.83 0.70 1" />
      <geom name="basket_rear_col" type="box" pos="-0.141 0 0.0605" size="0.003 0.109 0.0545" group="3" mass="0.06" condim="4" rgba="0.25 0.55 0.90 0.45" />
      <geom name="basket_left_vis" type="box" pos="0 0.106 0.0605" size="0.138 0.003 0.0545" contype="0" conaffinity="0" group="2" density="0" rgba="0.88 0.83 0.70 1" />
      <geom name="basket_left_col" type="box" pos="0 0.106 0.0605" size="0.138 0.003 0.0545" group="3" mass="0.06" condim="4" rgba="0.25 0.55 0.90 0.45" />
      <geom name="basket_right_vis" type="box" pos="0 -0.106 0.0605" size="0.138 0.003 0.0545" contype="0" conaffinity="0" group="2" density="0" rgba="0.88 0.83 0.70 1" />
      <geom name="basket_right_col" type="box" pos="0 -0.106 0.0605" size="0.138 0.003 0.0545" group="3" mass="0.06" condim="4" rgba="0.25 0.55 0.90 0.45" />
      <geom name="basket_wire_rim_f_vis" type="capsule" fromto="0.144 -0.109 0.114 0.144 0.109 0.114" size="0.0025" contype="0" conaffinity="0" group="2" density="0" rgba="0.14 0.15 0.18 1" />
      <geom name="basket_wire_rim_r_vis" type="capsule" fromto="-0.144 -0.109 0.114 -0.144 0.109 0.114" size="0.0025" contype="0" conaffinity="0" group="2" density="0" rgba="0.14 0.15 0.18 1" />
      <geom name="basket_wire_rim_l_vis" type="capsule" fromto="-0.144 0.109 0.114 0.144 0.109 0.114" size="0.0025" contype="0" conaffinity="0" group="2" density="0" rgba="0.14 0.15 0.18 1" />
      <geom name="basket_wire_rim_rt_vis" type="capsule" fromto="-0.144 -0.109 0.114 0.144 -0.109 0.114" size="0.0025" contype="0" conaffinity="0" group="2" density="0" rgba="0.14 0.15 0.18 1" />
      <site name="basket_center" pos="0 0 0.060" size="0.015" group="4" rgba="0.15 0.80 0.85 0.35" />
    </body>

    <!-- Arm Pedestal + AgileX PiPER X 6-DOF Arm (T_dog_armbase) + Parallel Gripper + Wrist D435i -->
    <body name="arm_pedestal" pos="0.0427 0.0442 0.148">
      <geom name="arm_pedestal_vis" type="box" size="0.050 0.050 0.071" contype="0" conaffinity="0" group="2" density="0" rgba="0.35 0.38 0.42 1" />
      <geom name="arm_pedestal_col" type="box" size="0.050 0.050 0.071" group="3" mass="0.4" rgba="0.20 0.75 0.35 0.45" />
    </body>
    <body name="arm_link00" pos="0.0427 0.0442 0.2192" quat="0.999569 -0.011924 0.026823 0.000550">
      <inertial pos="-0.004736 2.57e-05 0.04145" mass="1.02" fullinertia="0.002674 0.002826 0.000896 -7.3e-07 -0.000174 4e-07" />
      <geom name="piperx_base_vis" type="mesh" mesh="piperx_base_link" contype="0" conaffinity="0" group="2" density="0" rgba="0.86 0.87 0.90 1" />
      <geom name="piperx_base_col" type="mesh" mesh="piperx_base_link" group="3" contype="2" conaffinity="3" rgba="0.86 0.87 0.90 0.35" />
      <body name="arm_link01" pos="0 0 0.123" quat="2.6794896585e-08 0 0 1">
        <inertial pos="0.00053 -0.00039 -0.00315" mass="0.71" fullinertia="0.000500 0.000409 0.000458 7.8e-07 6.26e-06 4.62e-06" />
        <joint name="arm_joint1" type="hinge" axis="0 0 1" range="-2.6179938 2.6179938" limited="true" damping="3" armature="0.04" />
        <geom name="piperx_link1_vis" type="mesh" mesh="piperx_link1" contype="0" conaffinity="0" group="2" density="0" rgba="0.86 0.87 0.90 1" />
        <geom name="piperx_link1_col" type="mesh" mesh="piperx_link1" group="3" contype="2" conaffinity="3" rgba="0.86 0.87 0.90 0.35" />
        <body name="arm_link02" pos="0 0 0" quat="-0.705477690659 -0.705477712133 0.0479709386802 -0.047970977772">
          <inertial pos="0.21856 -0.00859 0.00227" mass="1.16" fullinertia="0.001119 0.067633 0.067559 0.001829 0.000192 7.67e-06" />
          <joint name="arm_joint2" type="hinge" axis="0 0 1" range="0 3.1415926" limited="true" damping="3" armature="0.04" />
          <geom name="piperx_link2_vis" type="mesh" mesh="piperx_link2" contype="0" conaffinity="0" group="2" density="0" rgba="0.86 0.87 0.90 1" />
          <geom name="piperx_link2_col" type="mesh" mesh="piperx_link2" group="3" contype="2" conaffinity="3" rgba="0.86 0.87 0.90 0.35" />
          <body name="arm_link03" pos="0.28503 0 0" quat="0.151174605085 0 0 0.988507075735">
            <inertial pos="0.2014 -0.00418 -0.00141" mass="0.67" fullinertia="0.000335 0.033604 0.033569 0.000269 0.000139 5.2e-07" />
            <joint name="arm_joint3" type="hinge" axis="0 0 1" range="-2.9670597 0" limited="true" damping="3" armature="0.04" />
            <geom name="piperx_link3_vis" type="mesh" mesh="piperx_link3" contype="0" conaffinity="0" group="2" density="0" rgba="0.86 0.87 0.90 1" />
            <geom name="piperx_link3_col" type="mesh" mesh="piperx_link3" group="3" contype="2" conaffinity="3" rgba="0.86 0.87 0.90 0.35" />
            <body name="arm_link04" pos="0.27364 0 0" quat="0.999187375807 0 0 0.0403061785246">
              <inertial pos="0.059 -0.05831 0.002" mass="0.39" fullinertia="0.001202 0.002093 0.003078 0.001382 1.19e-05 2.17e-06" />
              <joint name="arm_joint4" type="hinge" axis="0 0 1" range="-1.553343 1.553343" limited="true" damping="2" armature="0.03" />
              <geom name="piperx_link4_vis" type="mesh" mesh="piperx_link4" contype="0" conaffinity="0" group="2" density="0" rgba="0.86 0.87 0.90 1" />
              <geom name="piperx_link4_col" type="mesh" mesh="piperx_link4" group="3" contype="2" conaffinity="3" rgba="0.86 0.87 0.90 0.35" />
              <body name="arm_link05" pos="0.07466 0 0" quat="0.500000013397 -0.5 0.5 0.499999986603">
                <inertial pos="5e-05 -0.01282 -0.00429" mass="0.35" fullinertia="0.000227 0.000177 0.000194 1.9e-07 5e-08 8.5e-07" />
                <joint name="arm_joint5" type="hinge" axis="0 0 1" range="-1.553343 1.553343" limited="true" damping="2" armature="0.03" />
                <geom name="piperx_link5_vis" type="mesh" mesh="piperx_link5" contype="0" conaffinity="0" group="2" density="0" rgba="0.86 0.87 0.90 1" />
                <geom name="piperx_link5_col" type="mesh" mesh="piperx_link5" group="3" contype="2" conaffinity="3" rgba="0.86 0.87 0.90 0.35" />
                <body name="arm_link06" pos="0 -0.035 0" quat="0.70710679066 0.707106771713 0 0">
                  <inertial pos="0 0 -0.0035" mass="0.016" fullinertia="1.5e-06 1.5e-06 2.8e-06 0 0 0" />
                  <joint name="arm_joint6" type="hinge" axis="0 0 1" range="-2.9670597 2.9670597" limited="true" damping="1.5" armature="0.02" />
                  <geom name="piperx_link6_vis" type="mesh" mesh="piperx_link6" contype="0" conaffinity="0" group="2" density="0" rgba="0.86 0.87 0.90 1" />
                  <geom name="piperx_link6_col" type="mesh" mesh="piperx_link6" group="3" contype="2" conaffinity="3" rgba="0.86 0.87 0.90 0.35" />
                  <body name="piperx_flange_link" pos="0 0 0">
                    <inertial pos="0.001 0.0007 0.0048" mass="0.04" diaginertia="1e-05 1e-05 2e-05" />
                    <geom name="piperx_flange_vis" type="mesh" mesh="piperx_flange_link" contype="0" conaffinity="0" group="2" density="0" rgba="0.86 0.87 0.90 1" />
                    <body name="piperx_gripper_base" pos="0 0 0.0045" quat="0.70710679066 0 0 0.707106771713">
                      <inertial pos="0 0 0.032" mass="0.45" diaginertia="0.00046 0.00021 0.00044" />
                      <geom name="piperx_gbase_vis" type="mesh" mesh="piperx_gripper_base" contype="0" conaffinity="0" group="2" density="0" rgba="0.20 0.22 0.26 1" />
                      <geom name="piperx_gbase_col" type="mesh" mesh="piperx_gripper_base" group="3" contype="2" conaffinity="3" rgba="0.20 0.22 0.26 0.4" />
                      <!-- Wrist RealSense D435i Camera (262522071829, T_flange_d435i_optical) -->
                      <geom name="wrist_cam_vis" type="box" pos="-0.068 0.006 0.012" size="0.012 0.045 0.012" contype="0" conaffinity="0" group="2" density="0" rgba="0.14 0.16 0.20 1" />
                      <camera name="wrist_rgbd" pos="-0.076805 0.006062 0.015007" quat="0.120016 0.709228 -0.683069 -0.126524" fovy="65" />

                      <body name="arm_finger_a" pos="0 0 0.138" quat="0.70710679066 0.707106771713 0 0">
                        <inertial pos="0 -0.049 0.010" mass="0.025" diaginertia="1.1e-05 5.5e-06 1.4e-05" />
                        <joint name="arm_finger_a" type="slide" axis="0 0 1" range="0 0.05" limited="true" damping="2" armature="0.004" />
                        <geom name="piperx_f1_vis" type="mesh" mesh="piperx_gripper_link1" contype="0" conaffinity="0" group="2" density="0" rgba="0.16 0.18 0.22 1" />
                        <geom name="piperx_f1_col" type="mesh" mesh="piperx_gripper_link1" group="3" contype="2" conaffinity="3" condim="6" friction="1.4 0.02 0.002" solref="0.005 1" rgba="0.16 0.18 0.22 0.4" />
                        <geom name="piperx_f1_pad" type="box" pos="0 -0.012 -0.001" size="0.015 0.013 0.0035" group="3" mass="0.005" condim="6" friction="1.8 0.03 0.003" solref="0.005 1" rgba="0.1 0.1 0.1 0.5" />
                      </body>
                      <body name="arm_finger_b" pos="0 0 0.138" quat="1.89468533303e-08 1.89468528226e-08 -0.707106771713 -0.70710679066">
                        <inertial pos="0 -0.049 0.010" mass="0.025" diaginertia="1.1e-05 5.5e-06 1.4e-05" />
                        <joint name="arm_finger_b" type="slide" axis="0 0 1" range="0 0.05" limited="true" damping="2" armature="0.004" />
                        <geom name="piperx_f2_vis" type="mesh" mesh="piperx_gripper_link2" contype="0" conaffinity="0" group="2" density="0" rgba="0.16 0.18 0.22 1" />
                        <geom name="piperx_f2_col" type="mesh" mesh="piperx_gripper_link2" group="3" contype="2" conaffinity="3" condim="6" friction="1.4 0.02 0.002" solref="0.005 1" rgba="0.16 0.18 0.22 0.4" />
                        <geom name="piperx_f2_pad" type="box" pos="0 -0.012 -0.001" size="0.015 0.013 0.0035" group="3" mass="0.005" condim="6" friction="1.8 0.03 0.003" solref="0.005 1" rgba="0.1 0.1 0.1 0.5" />
                      </body>
                      <site name="ee_tcp" pos="0 0 0.125" quat="1 0 0 0" size="0.008" group="4" rgba="0.1 0.95 0.2 0.5" />
                      <site name="ee_tip" pos="-0.001501 0.005104 0.123366" quat="0.707107 0 0 -0.707107" size="0.006" group="4" rgba="0.95 0.25 0.25 0.4" />
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </body>
</mujocoinclude>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(xml, encoding="utf-8")


def _human_npc_xml(name: str, pos: tuple[float, float], shirt_rgba: str, is_owner: bool = False) -> str:
    belt = (
        f'<geom name="{name}_belt" type="cylinder" size="0.165 0.045" pos="0 0 0.88" '
        f'rgba="0.98 0.80 0.12 1" contype="0" conaffinity="0" group="2" density="0" />'
        if is_owner
        else ""
    )
    return f"""    <body name="{name}" mocap="true" pos="{pos[0]:.3f} {pos[1]:.3f} 0.000">
      <geom name="{name}_col" type="cylinder" size="0.22 0.85" pos="0 0 0.85" group="3" contype="1" conaffinity="1" rgba="0.9 0.4 0.1 0.3" />
      <geom name="{name}_leg_l" type="capsule" fromto="0 0.10 0.08 0 0.09 0.82" size="0.075" rgba="0.14 0.22 0.36 1" contype="0" conaffinity="0" group="2" density="0" />
      <geom name="{name}_leg_r" type="capsule" fromto="0 -0.10 0.08 0 -0.09 0.82" size="0.075" rgba="0.14 0.22 0.36 1" contype="0" conaffinity="0" group="2" density="0" />
      <geom name="{name}_torso" type="cylinder" size="0.16 0.28" pos="0 0 1.14" rgba="{shirt_rgba}" contype="0" conaffinity="0" group="2" density="0" />
      <geom name="{name}_arm_l" type="capsule" fromto="0 0.21 1.34 0 0.22 0.84" size="0.05" rgba="{shirt_rgba}" contype="0" conaffinity="0" group="2" density="0" />
      <geom name="{name}_arm_r" type="capsule" fromto="0 -0.21 1.34 0 -0.22 0.84" size="0.05" rgba="{shirt_rgba}" contype="0" conaffinity="0" group="2" density="0" />
      <geom name="{name}_head" type="sphere" size="0.115" pos="0 0 1.58" rgba="0.90 0.75 0.62 1" contype="0" conaffinity="0" group="2" density="0" />
      <geom name="{name}_visor" type="box" size="0.055 0.085 0.035" pos="0.11 0 1.60" rgba="0.14 0.14 0.18 1" contype="0" conaffinity="0" group="2" density="0" />
      {belt}
    </body>"""


def _table_xml(name: str, cx: float, cy: float, sx: float, sy: float, top_z: float, top_rgba: str = "0.66 0.49 0.30 1") -> str:
    th = 0.02
    leg_h = 0.5 * (top_z - th)
    lx = sx - 0.04
    ly = sy - 0.04
    return f"""    <body name="{name}" pos="{cx:.3f} {cy:.3f} 0">
      <geom name="{name}_top_vis" type="box" pos="0 0 {top_z - th/2:.3f}" size="{sx:.3f} {sy:.3f} {th/2:.3f}" contype="0" conaffinity="0" group="2" density="0" rgba="{top_rgba}" />
      <geom name="{name}_top_col" type="box" pos="0 0 {top_z - th/2:.3f}" size="{sx:.3f} {sy:.3f} {th/2:.3f}" group="3" contype="1" conaffinity="3" condim="4" friction="0.8 0.02 0.002" rgba="{top_rgba[:14]} 0.4" />
      <geom name="{name}_leg1" type="box" pos="{lx:.3f} {ly:.3f} {leg_h:.3f}" size="0.025 0.025 {leg_h:.3f}" contype="1" conaffinity="1" group="2" rgba="0.22 0.24 0.27 1" />
      <geom name="{name}_leg2" type="box" pos="{lx:.3f} {-ly:.3f} {leg_h:.3f}" size="0.025 0.025 {leg_h:.3f}" contype="1" conaffinity="1" group="2" rgba="0.22 0.24 0.27 1" />
      <geom name="{name}_leg3" type="box" pos="{-lx:.3f} {ly:.3f} {leg_h:.3f}" size="0.025 0.025 {leg_h:.3f}" contype="1" conaffinity="1" group="2" rgba="0.22 0.24 0.27 1" />
      <geom name="{name}_leg4" type="box" pos="{-lx:.3f} {-ly:.3f} {leg_h:.3f}" size="0.025 0.025 {leg_h:.3f}" contype="1" conaffinity="1" group="2" rgba="0.22 0.24 0.27 1" />
    </body>"""


def _elevator_panel_xml(name: str, cx: float, cy: float, yaw: float) -> str:
    return f"""    <body name="{name}" pos="{cx:.3f} {cy:.3f} 0" euler="0 0 {yaw:.4f}">
      <!-- Elevator metal door frame & doors -->
      <geom name="{name}_door_left" type="box" pos="-0.06 0.34 1.10" size="0.04 0.33 1.10" contype="1" conaffinity="1" group="2" rgba="0.58 0.62 0.68 1" />
      <geom name="{name}_door_right" type="box" pos="-0.06 -0.34 1.10" size="0.04 0.33 1.10" contype="1" conaffinity="1" group="2" rgba="0.58 0.62 0.68 1" />
      <geom name="{name}_frame_top" type="box" pos="-0.04 0 2.26" size="0.06 0.85 0.08" contype="0" conaffinity="0" group="2" density="0" rgba="0.30 0.33 0.38 1" />
      <!-- Call button panel on right side (reachable by PiPER X at z=0.88m) -->
      <geom name="{name}_panel_plate" type="box" pos="0.00 -0.82 0.88" size="0.02 0.07 0.14" contype="1" conaffinity="3" group="2" rgba="0.20 0.22 0.26 1" />
      <geom name="{name}_btn_up" type="box" pos="0.025 -0.82 0.93" size="0.012 0.024 0.024" contype="1" conaffinity="3" group="2" rgba="0.15 0.85 0.35 1" />
      <geom name="{name}_btn_down" type="box" pos="0.025 -0.82 0.83" size="0.012 0.024 0.024" contype="1" conaffinity="3" group="2" rgba="0.92 0.55 0.15 1" />
      <site name="{name}_btn_up_site" pos="0.038 -0.82 0.93" size="0.01" group="4" rgba="0.1 1 0.2 0.5" />
      <site name="{name}_btn_down_site" pos="0.038 -0.82 0.83" size="0.01" group="4" rgba="1 0.6 0.1 0.5" />
    </body>"""


def write_floor_scene_xml(
    floor_id: str,
    meta: dict[str, Any],
    wall_boxes: list[tuple[float, float, float, float]],
    robot_spawn: tuple[float, float, float],
    tables: list[dict[str, Any]],
    props: list[dict[str, Any]],
    elevator: dict[str, Any],
    npcs: list[dict[str, Any]],
    out_xml: Path,
) -> None:
    cx_floor = 0.5 * (meta["x0"] + meta["x1"])
    cy_floor = 0.5 * (meta["y0"] + meta["y1"])
    sx_floor = 0.5 * (meta["x1"] - meta["x0"]) + 4.0
    sy_floor = 0.5 * (meta["y1"] - meta["y0"]) + 4.0

    # Relative path from sim/scenes/*.xml to sim/assets/
    wall_lines = []
    for idx, (wx, wy, hx, hy) in enumerate(wall_boxes):
        wall_lines.append(
            f'    <geom name="slam_wall_{idx:03d}" type="box" pos="{wx:.3f} {wy:.3f} 1.25" '
            f'size="{hx:.3f} {hy:.3f} 1.25" contype="1" conaffinity="1" group="2" '
            f'material="wall_mat" />'
        )
    walls_xml = "\n".join(wall_lines)

    tables_xml = "\n".join(
        _table_xml(t["name"], t["x"], t["y"], t["sx"], t["sy"], t["top_z"], t.get("rgba", "0.66 0.49 0.30 1"))
        for t in tables
    )

    prop_lines = []
    for p in props:
        kind = p["kind"]
        name = p["name"]
        px, py, pz = p["pos"]
        if kind == "cup":
            r, hh = p["radius"], p["half_h"]
            rgba = p["rgba"]
            prop_lines.append(f"""    <body name="{name}" pos="{px:.3f} {py:.3f} {pz:.3f}">
      <freejoint name="{name}_free" />
      <geom name="{name}_vis" type="cylinder" size="{r:.3f} {hh:.3f}" contype="0" conaffinity="0" group="2" density="0" rgba="{rgba}" />
      <geom name="{name}_col" type="cylinder" size="{r:.3f} {hh:.3f}" group="3" mass="0.16" condim="6" friction="1.1 0.02 0.002" solref="0.005 1" rgba="{rgba[:14]} 0.45" />
    </body>""")
        elif kind == "bottle":
            r, hh = p["radius"], p["half_h"]
            rgba = p["rgba"]
            prop_lines.append(f"""    <body name="{name}" pos="{px:.3f} {py:.3f} {pz:.3f}">
      <freejoint name="{name}_free" />
      <geom name="{name}_body_vis" type="cylinder" size="{r:.3f} {hh:.3f}" contype="0" conaffinity="0" group="2" density="0" rgba="{rgba}" />
      <geom name="{name}_cap_vis" type="cylinder" pos="0 0 {hh + 0.012:.3f}" size="{r*0.52:.3f} 0.012" contype="0" conaffinity="0" group="2" density="0" rgba="0.95 0.95 0.96 1" />
      <geom name="{name}_col" type="cylinder" size="{r:.3f} {hh:.3f}" group="3" mass="0.22" condim="6" friction="0.9 0.02 0.002" solref="0.005 1" rgba="{rgba[:14]} 0.45" />
    </body>""")
        elif kind == "box":
            sx, sy, sz = p["size"]
            rgba = p["rgba"]
            prop_lines.append(f"""    <body name="{name}" pos="{px:.3f} {py:.3f} {pz:.3f}">
      <freejoint name="{name}_free" />
      <geom name="{name}_vis" type="box" size="{sx:.3f} {sy:.3f} {sz:.3f}" contype="0" conaffinity="0" group="2" density="0" rgba="{rgba}" />
      <geom name="{name}_col" type="box" size="{sx:.3f} {sy:.3f} {sz:.3f}" group="3" mass="0.14" condim="6" friction="1.0 0.02 0.002" solref="0.005 1" rgba="{rgba[:14]} 0.45" />
    </body>""")
        elif kind == "ycb_banana":
            # YCB banana collision is split into 6 convex hulls (00..05); all six must be
            # present, otherwise the visual banana tip has no collision and pick_at_3d closes
            # on empty air. Mass is split evenly (total ~0.072 kg).
            banana_col_geoms = "\n".join(
                f'      <geom name="{name}_col_{k}" type="mesh" mesh="banana_collision_{k:02d}" '
                f'group="3" mass="0.012" condim="6" friction="1.1 0.02 0.002" '
                f'solref="0.005 1" rgba="0.95 0.85 0.15 0.4" />'
                for k in range(6)
            )
            prop_lines.append(f"""    <body name="{name}" pos="{px:.3f} {py:.3f} {pz:.3f}">
      <freejoint name="{name}_free" />
      <geom name="{name}_vis" type="mesh" mesh="banana_visual" material="banana_mat" group="2" contype="0" conaffinity="0" density="0" />
{banana_col_geoms}
    </body>""")
        elif kind == "ycb_soup":
            prop_lines.append(f"""    <body name="{name}" pos="{px:.3f} {py:.3f} {pz:.3f}">
      <freejoint name="{name}_free" />
      <geom name="{name}_vis" type="mesh" mesh="tomato_soup_can_visual" material="tomato_soup_can_mat" group="2" contype="0" conaffinity="0" density="0" />
      <geom name="{name}_col" type="mesh" mesh="tomato_soup_can_collision_00" group="3" mass="0.28" condim="6" friction="1.0 0.02 0.002" solref="0.005 1" rgba="0.85 0.2 0.2 0.4" />
    </body>""")
    props_xml = "\n".join(prop_lines)

    elev_xml = _elevator_panel_xml(
        elevator["name"], elevator["x"], elevator["y"], elevator["yaw"]
    )
    npcs_xml = "\n".join(
        _human_npc_xml(n["name"], (n["x"], n["y"]), n["shirt_rgba"], n.get("is_owner", False))
        for n in npcs
    )

    sx0, sy0, syaw = robot_spawn
    prop_qpos_parts = [f"{p['pos'][0]:.3f} {p['pos'][1]:.3f} {p['pos'][2]:.3f} 1 0 0 0" for p in props]
    full_qpos = f"{sx0:.3f} {sy0:.3f} {syaw:.4f} 0.0 0.85 -1.30 0.45 0.0 0.0 0.038 0.038 " + " ".join(prop_qpos_parts)
    xml = f"""<mujoco model="as2_piperx_{floor_id}_slam">
  <compiler angle="radian" autolimits="true" />
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" iterations="60" />

  <statistic center="{sx0:.2f} {sy0:.2f} 0.8" extent="10.0" />
  <visual>
    <headlight diffuse="0.52 0.52 0.52" ambient="0.34 0.34 0.36" specular="0.15 0.15 0.15" />
    <global offwidth="1280" offheight="960" azimuth="-135" elevation="-28" />
    <map znear="0.002" zfar="12.0" />
    <quality shadowsize="2048" />
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.82 0.88 0.95" rgb2="0.94 0.95 0.97" width="256" height="256" />
    <texture name="floor_grid_tex" type="2d" builtin="checker" mark="edge"
             rgb1="0.82 0.81 0.78" rgb2="0.77 0.76 0.73" markrgb="0.68 0.68 0.66" width="512" height="512" />
    <material name="floor_mat" texture="floor_grid_tex" texuniform="true" texrepeat="1 1" reflectance="0.04" />
    <material name="wall_mat" rgba="0.89 0.89 0.86 1" specular="0.1" />

    <!-- Unitree As2 meshes -->
    <mesh name="as2_base_link" content_type="model/stl" file="../assets/robot-meshes/as2/base_link.STL" />
    <mesh name="as2_FL_hip" content_type="model/stl" file="../assets/robot-meshes/as2/FL_hip.STL" />
    <mesh name="as2_FL_thigh" content_type="model/stl" file="../assets/robot-meshes/as2/FL_thigh.STL" />
    <mesh name="as2_FL_calf" content_type="model/stl" file="../assets/robot-meshes/as2/FL_calf.STL" />
    <mesh name="as2_FL_foot" content_type="model/stl" file="../assets/robot-meshes/as2/FL_foot.STL" />
    <mesh name="as2_FR_hip" content_type="model/stl" file="../assets/robot-meshes/as2/FR_hip.STL" />
    <mesh name="as2_FR_thigh" content_type="model/stl" file="../assets/robot-meshes/as2/FR_thigh.STL" />
    <mesh name="as2_FR_calf" content_type="model/stl" file="../assets/robot-meshes/as2/FR_calf.STL" />
    <mesh name="as2_FR_foot" content_type="model/stl" file="../assets/robot-meshes/as2/FR_foot.STL" />
    <mesh name="as2_RL_hip" content_type="model/stl" file="../assets/robot-meshes/as2/RL_hip.STL" />
    <mesh name="as2_RL_thigh" content_type="model/stl" file="../assets/robot-meshes/as2/RL_thigh.STL" />
    <mesh name="as2_RL_calf" content_type="model/stl" file="../assets/robot-meshes/as2/RL_calf.STL" />
    <mesh name="as2_RL_foot" content_type="model/stl" file="../assets/robot-meshes/as2/RL_foot.STL" />
    <mesh name="as2_RR_hip" content_type="model/stl" file="../assets/robot-meshes/as2/RR_hip.STL" />
    <mesh name="as2_RR_thigh" content_type="model/stl" file="../assets/robot-meshes/as2/RR_thigh.STL" />
    <mesh name="as2_RR_calf" content_type="model/stl" file="../assets/robot-meshes/as2/RR_calf.STL" />
    <mesh name="as2_RR_foot" content_type="model/stl" file="../assets/robot-meshes/as2/RR_foot.STL" />

    <!-- AgileX PiPER X + AGX Gripper meshes -->
    <mesh name="piperx_base_link" file="../assets/robot-meshes/piper_x/base_link.stl" />
    <mesh name="piperx_link1" file="../assets/robot-meshes/piper_x/link1.stl" />
    <mesh name="piperx_link2" file="../assets/robot-meshes/piper_x/link2.stl" />
    <mesh name="piperx_link3" file="../assets/robot-meshes/piper_x/link3.stl" />
    <mesh name="piperx_link4" file="../assets/robot-meshes/piper_x/link4.stl" />
    <mesh name="piperx_link5" file="../assets/robot-meshes/piper_x/link5.stl" />
    <mesh name="piperx_link6" file="../assets/robot-meshes/piper_x/link6.stl" />
    <mesh name="piperx_flange_link" file="../assets/robot-meshes/piper_x/flange.stl" />
    <mesh name="piperx_gripper_base" file="../assets/robot-meshes/agx_gripper/gripper_base.stl" />
    <mesh name="piperx_gripper_link1" file="../assets/robot-meshes/agx_gripper/gripper_link1.stl" />
    <mesh name="piperx_gripper_link2" file="../assets/robot-meshes/agx_gripper/gripper_link2.stl" />

    <!-- YCB tabletop objects -->
    <texture name="banana_tex" type="2d" file="../assets/ycb/banana/texture.png" />
    <material name="banana_mat" texture="banana_tex" specular="0.15" shininess="0.2" />
    <mesh name="banana_visual" file="../assets/ycb/banana/visual.obj" />
    <mesh name="banana_collision_00" file="../assets/ycb/banana/collision_00.obj" />
    <mesh name="banana_collision_01" file="../assets/ycb/banana/collision_01.obj" />
    <mesh name="banana_collision_02" file="../assets/ycb/banana/collision_02.obj" />
    <mesh name="banana_collision_03" file="../assets/ycb/banana/collision_03.obj" />
    <mesh name="banana_collision_04" file="../assets/ycb/banana/collision_04.obj" />
    <mesh name="banana_collision_05" file="../assets/ycb/banana/collision_05.obj" />
    <texture name="tomato_soup_can_tex" type="2d" file="../assets/ycb/tomato_soup_can/texture.png" />
    <material name="tomato_soup_can_mat" texture="tomato_soup_can_tex" specular="0.3" shininess="0.4" />
    <mesh name="tomato_soup_can_visual" file="../assets/ycb/tomato_soup_can/visual.obj" />
    <mesh name="tomato_soup_can_collision_00" file="../assets/ycb/tomato_soup_can/collision_00.obj" />
  </asset>

  <worldbody>
    <light name="sun_key" pos="{cx_floor:.1f} {cy_floor:.1f} 12" dir="0.15 0.1 -1" diffuse="0.72 0.72 0.70" castshadow="true" />
    <light name="fill_light" pos="{sx0:.1f} {sy0:.1f} 6" dir="0 0 -1" diffuse="0.40 0.40 0.42" castshadow="false" />
    <geom name="ground_plane" type="box" pos="{cx_floor:.2f} {cy_floor:.2f} -0.05" size="{sx_floor:.2f} {sy_floor:.2f} 0.05"
          material="floor_mat" contype="7" conaffinity="7" condim="4" friction="0.9 0.02 0.002" group="0" />

    <!-- Bird's-eye overview camera centered on main operational zone -->
    <camera name="overview_cam" pos="{sx0:.2f} {sy0 - 6.5:.2f} 11.5" xyaxes="1 0 0 0 0.86 0.51" fovy="52" />

    <include file="robot_as2_piperx.xml" />

    <!-- Real SLAM-derived walls -->
{walls_xml}

    <!-- Semantic household & lab furniture -->
{tables_xml}

    <!-- Real dynamic manipulable objects -->
{props_xml}

    <!-- Elevator door & reachable button panel -->
{elev_xml}

    <!-- Walking family / crowd NPCs -->
{npcs_xml}
  </worldbody>

  <contact>
    <exclude body1="robot_base" body2="arm_pedestal" />
    <exclude body1="robot_base" body2="arm_link00" />
    <exclude body1="robot_base" body2="cargo_basket" />
    <exclude body1="arm_pedestal" body2="arm_link00" />
    <exclude body1="arm_link00" body2="arm_link01" />
    <exclude body1="arm_link01" body2="arm_link02" />
    <exclude body1="arm_link02" body2="arm_link03" />
    <exclude body1="arm_link03" body2="arm_link04" />
    <exclude body1="arm_link04" body2="arm_link05" />
    <exclude body1="arm_link05" body2="arm_link06" />
    <exclude body1="arm_link06" body2="piperx_flange_link" />
    <exclude body1="arm_link06" body2="piperx_gripper_base" />
    <exclude body1="piperx_flange_link" body2="piperx_gripper_base" />
    <exclude body1="piperx_gripper_base" body2="arm_finger_a" />
    <exclude body1="piperx_gripper_base" body2="arm_finger_b" />
    <exclude body1="arm_finger_a" body2="arm_finger_b" />
  </contact>

  <equality>
    <joint name="piperx_finger_coupling" joint1="arm_finger_a" joint2="arm_finger_b" polycoef="0 1 0 0 0" solref="0.005 1" />
  </equality>

  <actuator>
    <!-- Planar base velocity/position control via damped actuators -->
    <position name="act_base_x" joint="base_x" kp="500" kv="90" forcerange="-320 320" />
    <position name="act_base_y" joint="base_y" kp="500" kv="90" forcerange="-320 320" />
    <position name="act_base_yaw" joint="base_yaw" kp="180" kv="35" forcerange="-140 140" />

    <!-- PiPER X 6-DOF Arm + Parallel Gripper -->
    <position name="act_arm_joint1" joint="arm_joint1" kp="800" kv="35" ctrlrange="-2.6179938 2.6179938" forcerange="-100 100" />
    <position name="act_arm_joint2" joint="arm_joint2" kp="800" kv="35" ctrlrange="0 3.1415926" forcerange="-100 100" />
    <position name="act_arm_joint3" joint="arm_joint3" kp="700" kv="30" ctrlrange="-2.9670597 0" forcerange="-100 100" />
    <position name="act_arm_joint4" joint="arm_joint4" kp="500" kv="25" ctrlrange="-1.553343 1.553343" forcerange="-100 100" />
    <position name="act_arm_joint5" joint="arm_joint5" kp="450" kv="22" ctrlrange="-1.553343 1.553343" forcerange="-100 100" />
    <position name="act_arm_joint6" joint="arm_joint6" kp="350" kv="18" ctrlrange="-2.9670597 2.9670597" forcerange="-100 100" />
    <position name="act_arm_finger_a" joint="arm_finger_a" kp="1400" kv="16" ctrlrange="0 0.05" forcerange="-40 40" />
    <position name="act_arm_finger_b" joint="arm_finger_b" kp="1400" kv="16" ctrlrange="0 0.05" forcerange="-40 40" />
  </actuator>

  <keyframe>
    <key name="home" qpos="{full_qpos}" />
  </keyframe>
</mujoco>
"""
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    out_xml.write_text(xml, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Ground-First Unified 3-in-1 SLAM MuJoCo Scenes")
    ap.add_argument("--all", action="store_true", help="Build all floors (default behavior)")
    ap.add_argument("--floors", nargs="+", default=["floor1", "floor5"], choices=["floor1", "floor5"], help="Floors to build")
    args = ap.parse_args()
    build_floors = ["floor1", "floor5"] if args.all else list(args.floors)

    SCENES_DIR.mkdir(parents=True, exist_ok=True)
    write_robot_xml(SCENES_DIR / "robot_as2_piperx.xml")

    # ---- FLOOR 1 (map_lower.pcd): North Lab/Living Room + Main Corridor + Elevator Lobby + South Hall ----
    f1_clear = [
        # Only narrow walkable channels / anchor zones are cleared; real PCD walls & structures elsewhere are kept
        # so the built map / 3D scene stays faithful to the point cloud.
        (-5.4, 0.6, -1.0, 2.6),    # living room: coffee table / props / spawn area
        (-1.6, 0.6, 1.8, 1.9),     # living room doorway -> corridor passage (real doorway at ~x=0.3)
        (-2.2, -1.3, 3.2, -0.1),   # owner start / lead-in area -> corridor
        (1.6, -22.0, 3.2, 5.0),    # main corridor channel (~1.6 m wide)
        (0.6, -22.8, 4.6, -18.4),  # elevator lobby clearway (button / elevator / cabin approach)
        (-6.2, -24.8, -3.2, -22.4),# south hall side-table area
        (-6.2, -24.3, 2.8, -22.7), # corridor -> south hall connector
    ]
    f1_points = [
        {"name": "客厅茶几", "x": -2.15, "y": 1.55, "yaw": 180.0},
        {"name": "客厅门口", "x": 0.40, "y": 1.20, "yaw": 0.0},
        {"name": "一楼走廊中段", "x": 2.20, "y": -10.50, "yaw": -90.0},
        {"name": "一楼电梯口", "x": 2.20, "y": -21.40, "yaw": 95.7},
        {"name": "一楼电梯按钮", "x": 2.10, "y": -20.50, "yaw": 95.7},
        {"name": "南厅边桌", "x": -4.60, "y": -23.50, "yaw": 180.0},
    ]
    f1_tables = [
        {"name": "living_coffee_table", "x": -3.2, "y": 1.6, "sx": 0.42, "sy": 0.65, "top_z": 0.50, "rgba": "0.68 0.50 0.30 1"},
        {"name": "hall_side_table", "x": -5.6, "y": -23.5, "sx": 0.40, "sy": 0.55, "top_z": 0.52, "rgba": "0.52 0.42 0.34 1"},
    ]
    f1_props = [
        {"name": "blue_cup", "kind": "cup", "pos": (-3.06, 1.38, 0.555), "radius": 0.036, "half_h": 0.052, "rgba": "0.14 0.42 0.88 1"},
        {"name": "red_hot_cup", "kind": "cup", "pos": (-3.06, 1.57, 0.555), "radius": 0.036, "half_h": 0.052, "rgba": "0.88 0.14 0.12 1"},
        {"name": "green_bottle", "kind": "bottle", "pos": (-3.10, 1.16, 0.585), "radius": 0.030, "half_h": 0.082, "rgba": "0.14 0.72 0.34 1"},
        {"name": "yellow_banana", "kind": "ycb_banana", "pos": (-3.05, 1.76, 0.555)},
        {"name": "medicine_box", "kind": "box", "pos": (-5.45, -23.45, 0.555), "size": (0.045, 0.032, 0.025), "rgba": "0.95 0.95 0.97 1"},
        {"name": "soup_can", "kind": "ycb_soup", "pos": (-5.50, -23.70, 0.585)},
    ]
    f1_elev = {"name": "elevator_f1", "x": 2.10, "y": -19.55, "yaw": -math.pi / 2}
    f1_npcs = [
        {"name": "human_owner", "x": -1.5, "y": -0.6, "shirt_rgba": "0.90 0.34 0.14 1", "is_owner": True},
        {"name": "human_crowd_0", "x": 2.4, "y": -10.0, "shirt_rgba": "0.22 0.45 0.72 1", "is_owner": False},
    ]
    f1_spawn = (-2.15, 1.55, math.pi)

    # ---- FLOOR 5 (map_upper.pcd): Full loop corridor + SE Elevator Lobby + Lounge ----
    f5_clear = [
        (0.4, -0.9, 2.8, 1.2),     # elevator lobby
        (1.8, -4.4, 4.8, -0.5),    # lounge table area
        (-12.0, 0.2, 1.5, 3.0),    # west corridor
        (-9.8, 1.5, -7.2, 22.0),   # north long corridor
    ]
    f5_points = [
        {"name": "五楼电梯口", "x": 1.75, "y": -0.10, "yaw": 180.0},
        {"name": "五楼电梯按钮", "x": 1.30, "y": 0.05, "yaw": 180.0},
        {"name": "五楼休息桌", "x": 3.15, "y": -2.40, "yaw": 0.0},
        {"name": "五楼走廊西口", "x": -8.50, "y": 1.60, "yaw": 180.0},
        {"name": "五楼北长廊", "x": -8.20, "y": 18.00, "yaw": 90.0},
    ]
    f5_tables = [
        {"name": "f5_lounge_table", "x": 4.2, "y": -2.4, "sx": 0.42, "sy": 0.60, "top_z": 0.50, "rgba": "0.62 0.46 0.30 1"},
    ]
    f5_props = [
        {"name": "f5_medicine_bottle", "kind": "bottle", "pos": (4.05, -2.35, 0.585), "radius": 0.030, "half_h": 0.080, "rgba": "0.92 0.62 0.14 1"},
        {"name": "f5_glasses_box", "kind": "box", "pos": (4.10, -2.62, 0.545), "size": (0.055, 0.030, 0.022), "rgba": "0.22 0.25 0.32 1"},
        {"name": "f5_banana", "kind": "ycb_banana", "pos": (4.35, -2.20, 0.555)},
    ]
    f5_elev = {"name": "elevator_f5", "x": 0.35, "y": -0.05, "yaw": 0.0}
    f5_npcs = [
        {"name": "human_owner", "x": 3.0, "y": 1.6, "shirt_rgba": "0.90 0.34 0.14 1", "is_owner": True},
        {"name": "human_crowd_0", "x": -6.0, "y": 1.6, "shirt_rgba": "0.24 0.56 0.48 1", "is_owner": False},
    ]
    f5_spawn = (2.10, -0.10, math.pi)

    floor_defs = {
        "floor1": (f1_clear, f1_tables, f1_props, f1_elev, f1_npcs, f1_spawn, f1_points, {
            "human_owner": [[-1.5, -0.6], [1.8, -0.6], [2.2, -6.5], [1.8, -0.6]],
            "human_crowd_0": [[2.4, -8.0], [2.4, -15.5]],
        }),
        "floor5": (f5_clear, f5_tables, f5_props, f5_elev, f5_npcs, f5_spawn, f5_points, {
            "human_owner": [[3.0, 1.6], [-4.5, 1.6], [3.0, 1.6]],
            "human_crowd_0": [[-6.0, 1.6], [-8.5, 12.0]],
        }),
    }

    manifest_path = SCENES_DIR / "scene_manifest.json"
    manifest: dict[str, Any] = {"floors": {}}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {"floors": {}}
    manifest.setdefault("floors", {})

    for floor_id in build_floors:
        f_clear, f_tables, f_props, f_elev, f_npcs, f_spawn, f_points, f_patrol = floor_defs[floor_id]
        anchors = [(f_spawn[0], f_spawn[1])] + [(float(pt["x"]), float(pt["y"])) for pt in f_points]
        f_meta, f_walls = build_floor_maps_and_walls(
            floor_id, PCD_SOURCES[floor_id], FLOOR_BOUNDS[floor_id], f_clear, anchor_points=anchors
        )
        write_floor_scene_xml(
            floor_id, f_meta, f_walls, f_spawn, f_tables, f_props, f_elev, f_npcs,
            SCENES_DIR / f"{floor_id}_scene.xml",
        )
        (SLAM_DIR / floor_id / "points.json").write_text(
            json.dumps(f_points, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # Bake full furniture occupancy into nav_occ.npy (preserving exterior occ=1 + walls=1)
        occ = np.load(SLAM_DIR / floor_id / "nav_occ_walls.npy")
        x0, y0 = f_meta["x0"], f_meta["y0"]
        nav_res = 0.10
        nh, nw = occ.shape
        for t in f_tables:
            gx0 = max(0, int((t["x"] - t["sx"] - x0) / nav_res))
            gx1 = min(nw, int(math.ceil((t["x"] + t["sx"] - x0) / nav_res)))
            gy0 = max(0, int((t["y"] - t["sy"] - y0) / nav_res))
            gy1 = min(nh, int(math.ceil((t["y"] + t["sy"] - y0) / nav_res)))
            occ[gy0:gy1, gx0:gx1] = 1
        np.save(SLAM_DIR / floor_id / "nav_occ.npy", occ)

        manifest["floors"][floor_id] = {
            "scene_xml": str(SCENES_DIR / f"{floor_id}_scene.xml"),
            "spawn": list(f_spawn),
            "points": f_points,
            "tables": f_tables,
            "props": f_props,
            "elevator": f_elev,
            "npc_patrol": f_patrol,
        }

    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Scene generation complete:", manifest_path)


if __name__ == "__main__":
    main()
