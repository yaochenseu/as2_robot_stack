"""Articulated MuJoCo Virtual Owner, Distractor NPCs, and Stroll Scenario Builders.

Follows `mujoco_asset_standards.md`:
- SI units (m, kg, s), `+Z` up, `+X` front (forward), `-X` back, `+Y` left, `-Y` right.
- Visual geoms in `class="human_visual"` (`group="2"`, `contype="0" conaffinity="0" density="0" mass="0"`).
- Collision geoms in `class="human_collision"` (`group="3"`, semi-transparent `rgba`).
- 17 COCO-keypoint anatomical `<site>` markers in `group="4"` (`rgba` alpha=0.35),
  automatically moving with articulated head, shoulders, elbows, hips, knees, ankles.
- Distinct front (face, eyes, nose, shirt collar/placket) vs back (backpack + jacket back)
  plus articulated shoulders/elbows (pointing left/right/forward/waving) and head pitch + phone prop.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import mujoco
import numpy as np

SCENES_DIR = Path("/home/yzc/as2_mind/sim/scenes")

MJ_TO_CV_ROT = np.diag([1.0, -1.0, -1.0])

COCO17_SITE_SUFFIXES: tuple[str, ...] = (
    "kp_nose",
    "kp_l_eye",
    "kp_r_eye",
    "kp_l_ear",
    "kp_r_ear",
    "kp_l_shoulder",
    "kp_r_shoulder",
    "kp_l_elbow",
    "kp_r_elbow",
    "kp_l_wrist",
    "kp_r_wrist",
    "kp_l_hip",
    "kp_r_hip",
    "kp_l_knee",
    "kp_r_knee",
    "kp_l_ankle",
    "kp_r_ankle",
)

# Articulated joint target presets:
# (head_pitch, l_sh_pitch, l_sh_roll, l_elbow, r_sh_pitch, r_sh_roll, r_elbow, l_hip, r_hip)
HUMAN_GESTURE_PRESETS: dict[str, tuple[float, float, float, float, float, float, float, float, float]] = {
    "idle": (0.0, 0.0, 0.06, 0.10, 0.0, -0.06, 0.10, 0.0, 0.0),
    "pointing_left": (0.0, 0.05, 1.48, 0.05, 0.0, -0.06, 0.10, 0.0, 0.0),
    "pointing_right": (0.0, 0.0, 0.06, 0.10, 0.05, -1.48, 0.05, 0.0, 0.0),
    "pointing_forward": (0.0, 0.0, 0.06, 0.10, 1.48, -0.05, 0.05, 0.0, 0.0),
    "looking_down_phone": (1.15, 0.0, 0.06, 0.10, 0.05, -0.06, 0.12, 0.0, 0.0),
    "waving": (0.0, 0.35, 2.05, 0.90, 0.0, -0.06, 0.10, 0.0, 0.0),
}


def human_defaults_xml() -> str:
    return """    <default class="human_asset">
      <joint damping="4.5" armature="0.06" frictionloss="0.05"/>
      <default class="human_visual">
        <geom group="2" contype="0" conaffinity="0" density="0" mass="0"/>
      </default>
      <default class="human_collision">
        <geom group="3" contype="1" conaffinity="1" condim="4" friction="0.8 0.02 0.002"
              rgba="0.20 0.75 0.35 0.42"/>
      </default>
    </default>"""


def build_articulated_human_xml(
    prefix: str = "human_owner",
    *,
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    yaw_rad: float = 0.0,
    shirt_rgba: str = "0.90 0.34 0.14 1",
    pants_rgba: str = "0.14 0.22 0.38 1",
    has_backpack: bool = True,
    has_phone: bool = True,
) -> tuple[str, str, str, list[float]]:
    """Return (body_xml, contact_excludes_xml, actuators_xml, default_qpos) for a 1.72 m human."""
    px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])

    backpack_xml = ""
    if has_backpack:
        backpack_xml = f"""
      <!-- Rear backpack (-X) for unmistakable front-vs-back cue -->
      <geom name="{prefix}_backpack_vis" class="human_visual" type="box" pos="-0.155 0 1.18"
            size="0.075 0.135 0.185" rgba="0.22 0.24 0.22 1" />
      <geom name="{prefix}_backpack_pocket_vis" class="human_visual" type="box" pos="-0.232 0 1.12"
            size="0.015 0.095 0.095" rgba="0.16 0.18 0.17 1" />
      <geom name="{prefix}_strap_l_vis" class="human_visual" type="capsule"
            fromto="-0.10 0.09 1.38 0.08 0.09 1.32" size="0.018" rgba="0.14 0.15 0.16 1" />
      <geom name="{prefix}_strap_r_vis" class="human_visual" type="capsule"
            fromto="-0.10 -0.09 1.38 0.08 -0.09 1.32" size="0.018" rgba="0.14 0.15 0.16 1" />"""

    phone_xml = ""
    if has_phone:
        phone_xml = f"""
            <geom name="{prefix}_phone_body_vis" class="human_visual" type="box" pos="0.025 0.015 -0.27"
                  euler="0.35 0.25 0" size="0.006 0.038 0.072" rgba="0.10 0.12 0.16 1" />
            <geom name="{prefix}_phone_screen_vis" class="human_visual" type="box" pos="0.020 0.015 -0.27"
                  euler="0.35 0.25 0" size="0.002 0.034 0.066" rgba="0.45 0.72 0.96 1" />"""

    body_xml = f"""    <body name="{prefix}" childclass="human_asset" pos="0 0 {pz:.4f}">
      <inertial pos="0 0 1.05" mass="38.0" diaginertia="2.4 2.4 0.65" />
      <joint name="{prefix}_x" type="slide" axis="1 0 0" damping="180" armature="2.0" />
      <joint name="{prefix}_y" type="slide" axis="0 1 0" damping="180" armature="2.0" />
      <joint name="{prefix}_yaw" type="hinge" axis="0 0 1" damping="40" armature="0.5" />

      <!-- Torso collision & visual -->
      <geom name="{prefix}_torso_col" class="human_collision" type="cylinder" pos="0 0 1.15"
            size="0.16 0.28" mass="18.0" />
      <geom name="{prefix}_pelvis_vis" class="human_visual" type="cylinder" pos="0 0 0.90"
            size="0.145 0.09" rgba="{pants_rgba}" />
      <geom name="{prefix}_torso_vis" class="human_visual" type="box" pos="0 0 1.18"
            size="0.115 0.175 0.22" rgba="{shirt_rgba}" />
      <geom name="{prefix}_collar_vis" class="human_visual" type="box" pos="0.108 0 1.38"
            size="0.018 0.075 0.035" rgba="0.95 0.95 0.95 1" />
      <geom name="{prefix}_placket_vis" class="human_visual" type="box" pos="0.118 0 1.18"
            size="0.008 0.018 0.18" rgba="0.18 0.18 0.20 1" />
      <geom name="{prefix}_belt_vis" class="human_visual" type="cylinder" pos="0 0 0.95"
            size="0.148 0.025" rgba="0.16 0.14 0.12 1" />
      <geom name="{prefix}_buckle_vis" class="human_visual" type="box" pos="0.145 0 0.95"
            size="0.012 0.032 0.022" rgba="0.88 0.78 0.25 1" />
      <geom name="{prefix}_neck_vis" class="human_visual" type="cylinder" pos="0 0 1.44"
            size="0.052 0.055" rgba="0.92 0.76 0.64 1" />
      {backpack_xml}

      <!-- Torso COCO sites -->
      <site name="{prefix}_kp_l_shoulder" pos="0 0.20 1.36" size="0.018" group="4" rgba="0.95 0.25 0.25 0.35" />
      <site name="{prefix}_kp_r_shoulder" pos="0 -0.20 1.36" size="0.018" group="4" rgba="0.95 0.25 0.25 0.35" />
      <site name="{prefix}_kp_l_hip" pos="0 0.10 0.88" size="0.018" group="4" rgba="0.95 0.25 0.25 0.35" />
      <site name="{prefix}_kp_r_hip" pos="0 -0.10 0.88" size="0.018" group="4" rgba="0.95 0.25 0.25 0.35" />

      <!-- Articulated Head (pitch forward/down to look at phone) -->
      <body name="{prefix}_head" pos="0 0 1.49">
        <inertial pos="0 0 0.10" mass="4.5" diaginertia="0.03 0.03 0.025" />
        <joint name="{prefix}_head_pitch" type="hinge" axis="0 1 0" range="-0.40 1.45" limited="true" />
        <geom name="{prefix}_head_col" class="human_collision" type="sphere" pos="0 0 0.11" size="0.105" mass="4.5" />
        <geom name="{prefix}_head_vis" class="human_visual" type="sphere" pos="0 0 0.11"
              size="0.105" rgba="0.92 0.76 0.64 1" />
        <geom name="{prefix}_hair_top_vis" class="human_visual" type="sphere" pos="-0.022 0 0.135"
              size="0.102" rgba="0.14 0.12 0.11 1" />
        <geom name="{prefix}_eye_l_vis" class="human_visual" type="sphere" pos="0.095 0.036 0.125"
              size="0.014" rgba="0.10 0.10 0.12 1" />
        <geom name="{prefix}_eye_r_vis" class="human_visual" type="sphere" pos="0.095 -0.036 0.125"
              size="0.014" rgba="0.10 0.10 0.12 1" />
        <geom name="{prefix}_nose_vis" class="human_visual" type="box" pos="0.108 0 0.102"
              size="0.015 0.012 0.018" rgba="0.88 0.68 0.56 1" />
        <geom name="{prefix}_mouth_vis" class="human_visual" type="box" pos="0.098 0 0.068"
              size="0.010 0.024 0.006" rgba="0.65 0.35 0.32 1" />
        <site name="{prefix}_kp_nose" pos="0.112 0 0.102" size="0.016" group="4" rgba="0.95 0.25 0.25 0.35" />
        <site name="{prefix}_kp_l_eye" pos="0.098 0.036 0.125" size="0.014" group="4" rgba="0.95 0.25 0.25 0.35" />
        <site name="{prefix}_kp_r_eye" pos="0.098 -0.036 0.125" size="0.014" group="4" rgba="0.95 0.25 0.25 0.35" />
        <site name="{prefix}_kp_l_ear" pos="0.0 0.105 0.110" size="0.014" group="4" rgba="0.95 0.25 0.25 0.35" />
        <site name="{prefix}_kp_r_ear" pos="0.0 -0.105 0.110" size="0.014" group="4" rgba="0.95 0.25 0.25 0.35" />
      </body>

      <!-- Articulated Left Arm -->
      <body name="{prefix}_l_upper_arm" pos="0 0.215 1.36">
        <inertial pos="0 0 -0.14" mass="2.2" diaginertia="0.02 0.02 0.005" />
        <joint name="{prefix}_l_sh_pitch" type="hinge" axis="0 -1 0" range="-1.2 2.6" limited="true" />
        <joint name="{prefix}_l_sh_roll" type="hinge" axis="1 0 0" range="-0.25 2.5" limited="true" />
        <geom name="{prefix}_l_upper_col" class="human_collision" type="capsule" fromto="0 0 0 0 0 -0.27" size="0.048" mass="2.2" />
        <geom name="{prefix}_l_upper_vis" class="human_visual" type="capsule" fromto="0 0 0 0 0 -0.27"
              size="0.048" rgba="{shirt_rgba}" />
        <body name="{prefix}_l_forearm" pos="0 0 -0.27">
          <inertial pos="0 0 -0.12" mass="1.5" diaginertia="0.01 0.01 0.003" />
          <joint name="{prefix}_l_elbow" type="hinge" axis="0 -1 0" range="-0.15 2.35" limited="true" />
          <site name="{prefix}_kp_l_elbow" pos="0 0 0" size="0.016" group="4" rgba="0.95 0.25 0.25 0.35" />
          <geom name="{prefix}_l_fore_col" class="human_collision" type="capsule" fromto="0 0 0 0 0 -0.25" size="0.040" mass="1.5" />
          <geom name="{prefix}_l_fore_vis" class="human_visual" type="capsule" fromto="0 0 0 0 0 -0.24"
                size="0.040" rgba="{shirt_rgba}" />
          <geom name="{prefix}_l_hand_vis" class="human_visual" type="sphere" pos="0 0 -0.26"
                size="0.042" rgba="0.92 0.76 0.64 1" />
          <site name="{prefix}_kp_l_wrist" pos="0 0 -0.25" size="0.016" group="4" rgba="0.95 0.25 0.25 0.35" />
        </body>
      </body>

      <!-- Articulated Right Arm -->
      <body name="{prefix}_r_upper_arm" pos="0 -0.215 1.36">
        <inertial pos="0 0 -0.14" mass="2.2" diaginertia="0.02 0.02 0.005" />
        <joint name="{prefix}_r_sh_pitch" type="hinge" axis="0 -1 0" range="-1.2 2.6" limited="true" />
        <joint name="{prefix}_r_sh_roll" type="hinge" axis="1 0 0" range="-2.5 0.45" limited="true" />
        <geom name="{prefix}_r_upper_col" class="human_collision" type="capsule" fromto="0 0 0 0 0 -0.27" size="0.048" mass="2.2" />
        <geom name="{prefix}_r_upper_vis" class="human_visual" type="capsule" fromto="0 0 0 0 0 -0.27"
              size="0.048" rgba="{shirt_rgba}" />
        <body name="{prefix}_r_forearm" pos="0 0 -0.27">
          <inertial pos="0 0 -0.12" mass="1.5" diaginertia="0.01 0.01 0.003" />
          <joint name="{prefix}_r_elbow" type="hinge" axis="0 -1 0" range="-0.15 2.35" limited="true" />
          <site name="{prefix}_kp_r_elbow" pos="0 0 0" size="0.016" group="4" rgba="0.95 0.25 0.25 0.35" />
          <geom name="{prefix}_r_fore_col" class="human_collision" type="capsule" fromto="0 0 0 0 0 -0.25" size="0.040" mass="1.5" />
          <geom name="{prefix}_r_fore_vis" class="human_visual" type="capsule" fromto="0 0 0 0 0 -0.24"
                size="0.040" rgba="{shirt_rgba}" />
          <geom name="{prefix}_r_hand_vis" class="human_visual" type="sphere" pos="0 0 -0.26"
                size="0.042" rgba="0.92 0.76 0.64 1" />
          <site name="{prefix}_kp_r_wrist" pos="0 0 -0.25" size="0.016" group="4" rgba="0.95 0.25 0.25 0.35" />{phone_xml}
        </body>
      </body>

      <!-- Articulated Left & Right Legs (walking gait swing) -->
      <body name="{prefix}_l_leg" pos="0 0.105 0.88">
        <inertial pos="0 0 -0.42" mass="8.0" diaginertia="0.45 0.45 0.04" />
        <joint name="{prefix}_l_hip_pitch" type="hinge" axis="0 1 0" range="-0.65 0.65" limited="true" />
        <geom name="{prefix}_l_leg_col" class="human_collision" type="capsule" fromto="0 0 0 0 0 -0.80" size="0.072" mass="8.0" />
        <geom name="{prefix}_l_thigh_vis" class="human_visual" type="capsule" fromto="0 0 0 0 0 -0.40"
              size="0.076" rgba="{pants_rgba}" />
        <geom name="{prefix}_l_shin_vis" class="human_visual" type="capsule" fromto="0 0 -0.40 0 0 -0.80"
              size="0.062" rgba="{pants_rgba}" />
        <geom name="{prefix}_l_shoe_vis" class="human_visual" type="box" pos="0.035 0 -0.84"
              size="0.115 0.052 0.036" rgba="0.15 0.15 0.17 1" />
        <site name="{prefix}_kp_l_knee" pos="0 0 -0.40" size="0.018" group="4" rgba="0.95 0.25 0.25 0.35" />
        <site name="{prefix}_kp_l_ankle" pos="0 0 -0.80" size="0.018" group="4" rgba="0.95 0.25 0.25 0.35" />
      </body>

      <body name="{prefix}_r_leg" pos="0 -0.105 0.88">
        <inertial pos="0 0 -0.42" mass="8.0" diaginertia="0.45 0.45 0.04" />
        <joint name="{prefix}_r_hip_pitch" type="hinge" axis="0 1 0" range="-0.65 0.65" limited="true" />
        <geom name="{prefix}_r_leg_col" class="human_collision" type="capsule" fromto="0 0 0 0 0 -0.80" size="0.072" mass="8.0" />
        <geom name="{prefix}_r_thigh_vis" class="human_visual" type="capsule" fromto="0 0 0 0 0 -0.40"
              size="0.076" rgba="{pants_rgba}" />
        <geom name="{prefix}_r_shin_vis" class="human_visual" type="capsule" fromto="0 0 -0.40 0 0 -0.80"
              size="0.062" rgba="{pants_rgba}" />
        <geom name="{prefix}_r_shoe_vis" class="human_visual" type="box" pos="0.035 0 -0.84"
              size="0.115 0.052 0.036" rgba="0.15 0.15 0.17 1" />
        <site name="{prefix}_kp_r_knee" pos="0 0 -0.40" size="0.018" group="4" rgba="0.95 0.25 0.25 0.35" />
        <site name="{prefix}_kp_r_ankle" pos="0 0 -0.80" size="0.018" group="4" rgba="0.95 0.25 0.25 0.35" />
      </body>
    </body>"""

    excludes_xml = "\n".join(
        [
            f'    <exclude body1="{prefix}" body2="{prefix}_head" />',
            f'    <exclude body1="{prefix}" body2="{prefix}_l_upper_arm" />',
            f'    <exclude body1="{prefix}" body2="{prefix}_r_upper_arm" />',
            f'    <exclude body1="{prefix}" body2="{prefix}_l_leg" />',
            f'    <exclude body1="{prefix}" body2="{prefix}_r_leg" />',
            f'    <exclude body1="{prefix}_l_upper_arm" body2="{prefix}_l_forearm" />',
            f'    <exclude body1="{prefix}_r_upper_arm" body2="{prefix}_r_forearm" />',
            f'    <exclude body1="{prefix}_l_leg" body2="{prefix}_r_leg" />',
            f'    <exclude body1="{prefix}_l_forearm" body2="{prefix}_l_leg" />',
            f'    <exclude body1="{prefix}_r_forearm" body2="{prefix}_r_leg" />',
            f'    <exclude body1="{prefix}_l_forearm" body2="{prefix}_r_forearm" />',
        ]
    )

    actuators_xml = "\n".join(
        [
            f'    <position name="act_{prefix}_x" joint="{prefix}_x" kp="2200" kv="260" forcerange="-1500 1500" />',
            f'    <position name="act_{prefix}_y" joint="{prefix}_y" kp="2200" kv="260" forcerange="-1500 1500" />',
            f'    <position name="act_{prefix}_yaw" joint="{prefix}_yaw" kp="800" kv="90" forcerange="-400 400" />',
            f'    <position name="act_{prefix}_head_pitch" joint="{prefix}_head_pitch" kp="80" kv="8" ctrlrange="-0.40 1.45" forcerange="-40 40" />',
            f'    <position name="act_{prefix}_l_sh_pitch" joint="{prefix}_l_sh_pitch" kp="90" kv="10" ctrlrange="-1.2 2.6" forcerange="-50 50" />',
            f'    <position name="act_{prefix}_l_sh_roll" joint="{prefix}_l_sh_roll" kp="90" kv="10" ctrlrange="-0.25 2.5" forcerange="-50 50" />',
            f'    <position name="act_{prefix}_l_elbow" joint="{prefix}_l_elbow" kp="70" kv="8" ctrlrange="-0.15 2.35" forcerange="-40 40" />',
            f'    <position name="act_{prefix}_r_sh_pitch" joint="{prefix}_r_sh_pitch" kp="90" kv="10" ctrlrange="-1.2 2.6" forcerange="-50 50" />',
            f'    <position name="act_{prefix}_r_sh_roll" joint="{prefix}_r_sh_roll" kp="90" kv="10" ctrlrange="-2.5 0.45" forcerange="-50 50" />',
            f'    <position name="act_{prefix}_r_elbow" joint="{prefix}_r_elbow" kp="70" kv="8" ctrlrange="-0.15 2.35" forcerange="-40 40" />',
            f'    <position name="act_{prefix}_l_hip_pitch" joint="{prefix}_l_hip_pitch" kp="140" kv="14" ctrlrange="-0.65 0.65" forcerange="-80 80" />',
            f'    <position name="act_{prefix}_r_hip_pitch" joint="{prefix}_r_hip_pitch" kp="140" kv="14" ctrlrange="-0.65 0.65" forcerange="-80 80" />',
        ]
    )

    idle = HUMAN_GESTURE_PRESETS["idle"]
    default_qpos = [px, py, float(yaw_rad), *idle]
    return body_xml, excludes_xml, actuators_xml, default_qpos


def get_human_coco17_keypoints_uv(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    prefix: str = "human_owner",
    cam_name: str = "head_rgbd",
    width: int = 640,
    height: int = 480,
) -> tuple[np.ndarray, tuple[float, float, float, float]] | None:
    """Project 3D MuJoCo human anatomical sites into (17, 3) COCO keypoints & tight bbox."""
    cid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    if cid < 0:
        return None
    cam_pos = data.cam_xpos[cid].copy()
    cam_rot_cv = data.cam_xmat[cid].reshape(3, 3) @ MJ_TO_CV_ROT
    fovy = float(model.cam_fovy[cid])
    fy = 0.5 * height / math.tan(0.5 * math.radians(fovy))
    fx = fy
    cx = 0.5 * (width - 1)
    cy = 0.5 * (height - 1)

    kps = np.zeros((17, 3), dtype=np.float32)
    visible_pts: list[tuple[float, float]] = []
    in_front_count = 0

    for idx, suf in enumerate(COCO17_SITE_SUFFIXES):
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{prefix}_{suf}")
        if sid < 0:
            continue
        p_w = data.site_xpos[sid]
        p_cv = cam_rot_cv.T @ (p_w - cam_pos)
        z = float(p_cv[2])
        if z <= 0.25:
            continue
        u = cx + fx * (float(p_cv[0]) / z)
        v = cy + fy * (float(p_cv[1]) / z)
        in_frame = (0.0 <= u < width) and (0.0 <= v < height)
        if in_frame:
            in_front_count += 1
        visible_pts.append((u, v))
        conf = 0.95 if in_frame else 0.25
        kps[idx] = [float(np.clip(u, 0.0, width - 1)), float(np.clip(v, 0.0, height - 1)), conf]

    if in_front_count < 4 or not visible_pts:
        return None

    us = [p[0] for p in visible_pts]
    vs = [p[1] for p in visible_pts]
    pad_x = max(14.0, 0.14 * (max(us) - min(us)))
    pad_y_top = max(18.0, 0.08 * (max(vs) - min(vs)))
    pad_y_bot = max(12.0, 0.05 * (max(vs) - min(vs)))
    x1 = float(np.clip(min(us) - pad_x, 0.0, width - 1))
    y1 = float(np.clip(min(vs) - pad_y_top, 0.0, height - 1))
    x2 = float(np.clip(max(us) + pad_x, 0.0, width - 1))
    y2 = float(np.clip(max(vs) + pad_y_bot, 0.0, height - 1))
    if (x2 - x1) < 12.0 or (y2 - y1) < 20.0:
        return None
    return kps, (x1, y1, x2, y2)


def _robot_assets_xml() -> str:
    return """    <mesh name="as2_base_link" content_type="model/stl" file="../assets/robot-meshes/as2/base_link.STL" />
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
    <mesh name="piperx_gripper_link2" file="../assets/robot-meshes/agx_gripper/gripper_link2.stl" />"""


def _robot_excludes_xml() -> str:
    return """    <exclude body1="robot_base" body2="arm_pedestal" />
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
    <exclude body1="arm_finger_a" body2="arm_finger_b" />"""


def _robot_actuators_xml() -> str:
    return """    <position name="act_base_x" joint="base_x" kp="500" kv="90" forcerange="-320 320" />
    <position name="act_base_y" joint="base_y" kp="500" kv="90" forcerange="-320 320" />
    <position name="act_base_yaw" joint="base_yaw" kp="180" kv="35" forcerange="-140 140" />
    <position name="act_arm_joint1" joint="arm_joint1" kp="800" kv="35" ctrlrange="-2.6179938 2.6179938" forcerange="-100 100" />
    <position name="act_arm_joint2" joint="arm_joint2" kp="800" kv="35" ctrlrange="0 3.1415926" forcerange="-100 100" />
    <position name="act_arm_joint3" joint="arm_joint3" kp="700" kv="30" ctrlrange="-2.9670597 0" forcerange="-100 100" />
    <position name="act_arm_joint4" joint="arm_joint4" kp="500" kv="25" ctrlrange="-1.553343 1.553343" forcerange="-100 100" />
    <position name="act_arm_joint5" joint="arm_joint5" kp="450" kv="22" ctrlrange="-1.553343 1.553343" forcerange="-100 100" />
    <position name="act_arm_joint6" joint="arm_joint6" kp="350" kv="18" ctrlrange="-2.9670597 2.9670597" forcerange="-100 100" />
    <position name="act_arm_finger_a" joint="arm_finger_a" kp="1400" kv="16" ctrlrange="0 0.05" forcerange="-40 40" />
    <position name="act_arm_finger_b" joint="arm_finger_b" kp="1400" kv="16" ctrlrange="0 0.05" forcerange="-40 40" />"""


def _compose_stroll_scene_xml(
    *,
    model_name: str,
    robot_spawn: tuple[float, float, float],
    world_geoms_xml: str,
    humans: Sequence[dict[str, Any]],
    extra_assets_xml: str = "",
    extra_actuators_xml: str = "",
    extra_qpos: Sequence[float] = (),
) -> str:
    human_bodies: list[str] = []
    human_excludes: list[str] = []
    human_actuators: list[str] = []
    human_qpos: list[float] = []

    for h in humans:
        bxml, exml, axml, hq = build_articulated_human_xml(
            prefix=str(h["prefix"]),
            pos=tuple(h.get("pos", (0.0, 0.0, 0.0))),  # type: ignore[arg-type]
            yaw_rad=float(h.get("yaw_rad", 0.0)),
            shirt_rgba=str(h.get("shirt_rgba", "0.90 0.34 0.14 1")),
            pants_rgba=str(h.get("pants_rgba", "0.14 0.22 0.38 1")),
            has_backpack=bool(h.get("has_backpack", False)),
            has_phone=bool(h.get("has_phone", False)),
        )
        human_bodies.append(bxml)
        human_excludes.append(exml)
        human_actuators.append(axml)
        human_qpos.extend(hq)

    rx, ry, ryaw = robot_spawn
    arm_obs = [0.0, 0.85, -1.30, 0.45, 0.0, 0.0, 0.038, 0.038]
    full_qpos = [rx, ry, ryaw, *arm_obs, *extra_qpos, *human_qpos]
    qpos_str = " ".join(f"{v:.4f}" for v in full_qpos)

    return f"""<mujoco model="{model_name}">
  <compiler angle="radian" autolimits="true" />
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" iterations="60" />

  <statistic center="{rx:.2f} {ry:.2f} 0.8" extent="14.0" />
  <visual>
    <headlight diffuse="0.58 0.58 0.58" ambient="0.38 0.38 0.40" specular="0.15 0.15 0.15" />
    <global offwidth="1280" offheight="960" azimuth="-135" elevation="-28" />
    <map znear="0.002" zfar="25.0" />
    <quality shadowsize="2048" />
  </visual>

  <default>
{human_defaults_xml()}
  </default>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.84 0.90 0.96" rgb2="0.95 0.96 0.98" width="256" height="256" />
    <texture name="floor_grid_tex" type="2d" builtin="checker" mark="edge"
             rgb1="0.84 0.83 0.80" rgb2="0.79 0.78 0.75" markrgb="0.70 0.70 0.68" width="512" height="512" />
    <material name="floor_mat" texture="floor_grid_tex" texuniform="true" texrepeat="1 1" reflectance="0.04" />
    <material name="wall_mat" rgba="0.88 0.88 0.85 1" specular="0.1" />
    <material name="glass_door_mat" rgba="0.52 0.82 0.92 0.42" specular="0.85" shininess="0.9" reflectance="0.35" />
{_robot_assets_xml()}
{extra_assets_xml}
  </asset>

  <worldbody>
    <light name="sun_key" pos="2.0 -2.0 10.0" dir="-0.15 0.10 -1" diffuse="0.74 0.74 0.72" castshadow="true" />
    <light name="fill_light" pos="2.0 0.0 6.0" dir="0 0 -1" diffuse="0.45 0.45 0.48" castshadow="false" />
    <geom name="ground_plane" type="box" pos="4.0 0.0 -0.05" size="20.0 20.0 0.05"
          material="floor_mat" contype="7" conaffinity="7" condim="4" friction="0.9 0.02 0.002" group="0" />
    <camera name="overview_cam" pos="3.5 -8.0 11.5" xyaxes="1 0 0 0 0.82 0.57" fovy="52" />

    <include file="robot_as2_piperx.xml" />

{world_geoms_xml}

{chr(10).join(human_bodies)}
  </worldbody>

  <contact>
{_robot_excludes_xml()}
{chr(10).join(human_excludes)}
  </contact>

  <equality>
    <joint name="piperx_finger_coupling" joint1="arm_finger_a" joint2="arm_finger_b" polycoef="0 1 0 0 0" solref="0.005 1" />
  </equality>

  <actuator>
{_robot_actuators_xml()}
{extra_actuators_xml}
{chr(10).join(human_actuators)}
  </actuator>

  <keyframe>
    <key name="home" qpos="{qpos_str}" />
  </keyframe>
</mujoco>
"""


def generate_stroll_scenes(output_dir: Path = SCENES_DIR) -> dict[str, Path]:
    """Generate the 4 MuJoCo stroll scenario XMLs under `sim/scenes/`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Path] = {}

    owner_cfg = {
        "prefix": "human_owner",
        "pos": (2.9, 0.0, 0.0),
        "yaw_rad": math.pi,  # Facing robot at (0,0) initially
        "shirt_rgba": "0.90 0.34 0.14 1",
        "pants_rgba": "0.14 0.22 0.38 1",
        "has_backpack": True,
        "has_phone": True,
    }
    crowd0_cfg = {
        "prefix": "human_crowd_0",
        "pos": (5.5, 0.55, 0.0),
        "yaw_rad": -math.pi,
        "shirt_rgba": "0.18 0.44 0.78 1",
        "pants_rgba": "0.22 0.22 0.24 1",
        "has_backpack": False,
        "has_phone": False,
    }
    crowd1_cfg = {
        "prefix": "human_crowd_1",
        "pos": (7.5, -0.55, 0.0),
        "yaw_rad": 0.0,
        "shirt_rgba": "0.20 0.62 0.34 1",
        "pants_rgba": "0.42 0.36 0.28 1",
        "has_backpack": False,
        "has_phone": False,
    }

    # 1. Corridor + T-junction scene (Scenarios 1, 2, 3, 5)
    corridor_walls = """    <!-- Main corridor x=-3..10, y=+-1.10 (2.20m clear); T-junction at x=10..13.65 branching y=+-8.4 -->
    <geom name="wall_west" type="box" pos="-3.2 0.0 1.25" size="0.15 1.4 1.25" contype="1" conaffinity="1" group="2" material="wall_mat" />
    <geom name="wall_north_main" type="box" pos="3.4 1.25 1.25" size="6.6 0.15 1.25" contype="1" conaffinity="1" group="2" material="wall_mat" />
    <geom name="wall_south_main" type="box" pos="3.4 -1.25 1.25" size="6.6 0.15 1.25" contype="1" conaffinity="1" group="2" material="wall_mat" />
    <geom name="wall_east_t" type="box" pos="13.8 0.0 1.25" size="0.15 9.0 1.25" contype="1" conaffinity="1" group="2" material="wall_mat" />
    <geom name="wall_t_left_inner" type="box" pos="9.85 4.75 1.25" size="0.15 3.65 1.25" contype="1" conaffinity="1" group="2" material="wall_mat" />
    <geom name="wall_t_right_inner" type="box" pos="9.85 -4.75 1.25" size="0.15 3.65 1.25" contype="1" conaffinity="1" group="2" material="wall_mat" />
    <geom name="wall_t_north_cap" type="box" pos="11.825 8.55 1.25" size="1.98 0.15 1.25" contype="1" conaffinity="1" group="2" material="wall_mat" />
    <geom name="wall_t_south_cap" type="box" pos="11.825 -8.55 1.25" size="1.98 0.15 1.25" contype="1" conaffinity="1" group="2" material="wall_mat" />"""

    p_cor = output_dir / "stroll_corridor.xml"
    p_cor.write_text(
        _compose_stroll_scene_xml(
            model_name="as2_stroll_corridor",
            robot_spawn=(0.0, 0.0, 0.0),
            world_geoms_xml=corridor_walls,
            humans=[owner_cfg, crowd0_cfg, crowd1_cfg],
        ),
        encoding="utf-8",
    )
    generated["corridor"] = p_cor

    # 2. Narrow doorway scene (Scenario 4: YIELD_PASS)
    doorway_walls = """    <!-- Hall -> 1.10m narrow doorway at x=3.8 -> wide room beyond x=4.1..12.0 -->
    <geom name="wall_west" type="box" pos="-3.2 0.0 1.25" size="0.15 2.4 1.25" contype="1" conaffinity="1" group="2" material="wall_mat" />
    <geom name="wall_north_pre" type="box" pos="0.3 2.0 1.25" size="3.5 0.15 1.25" contype="1" conaffinity="1" group="2" material="wall_mat" />
    <geom name="wall_south_pre" type="box" pos="0.3 -2.0 1.25" size="3.5 0.15 1.25" contype="1" conaffinity="1" group="2" material="wall_mat" />
    <geom name="door_pillar_left" type="box" pos="3.8 1.32 1.25" size="0.18 0.77 1.25" contype="1" conaffinity="1" group="2" rgba="0.62 0.52 0.42 1" />
    <geom name="door_pillar_right" type="box" pos="3.8 -1.32 1.25" size="0.18 0.77 1.25" contype="1" conaffinity="1" group="2" rgba="0.62 0.52 0.42 1" />
    <geom name="door_lintel" type="box" pos="3.8 0.0 2.25" size="0.18 0.60 0.25" contype="0" conaffinity="0" group="2" rgba="0.48 0.40 0.34 1" />
    <geom name="wall_north_post" type="box" pos="8.0 2.4 1.25" size="4.2 0.15 1.25" contype="1" conaffinity="1" group="2" material="wall_mat" />
    <geom name="wall_south_post" type="box" pos="8.0 -2.4 1.25" size="4.2 0.15 1.25" contype="1" conaffinity="1" group="2" material="wall_mat" />
    <geom name="wall_east_post" type="box" pos="12.2 0.0 1.25" size="0.15 2.55 1.25" contype="1" conaffinity="1" group="2" material="wall_mat" />"""

    p_door = output_dir / "stroll_doorway.xml"
    p_door.write_text(
        _compose_stroll_scene_xml(
            model_name="as2_stroll_doorway",
            robot_spawn=(0.0, 0.0, 0.0),
            world_geoms_xml=doorway_walls,
            humans=[{**owner_cfg, "pos": (2.2, 0.0, 0.0), "yaw_rad": 0.0}, {**crowd0_cfg, "pos": (9.5, 1.5, 0.0)}],
        ),
        encoding="utf-8",
    )
    generated["doorway"] = p_door

    # 3. Closed glass door / access gate barrier scene (R3 2s LEAD_AHEAD lookahead)
    # Glass panes are placed in group="1" so LiDAR mj_multiRay (group 2/3) passes straight through,
    # while head_rgbd camera clearly renders the closed glass door & warning bar!
    glass_walls = """    <geom name="wall_west" type="box" pos="-3.2 0.0 1.25" size="0.15 2.0 1.25" contype="1" conaffinity="1" group="2" material="wall_mat" />
    <geom name="wall_north" type="box" pos="4.5 1.75 1.25" size="7.7 0.15 1.25" contype="1" conaffinity="1" group="2" material="wall_mat" />
    <geom name="wall_south" type="box" pos="4.5 -1.75 1.25" size="7.7 0.15 1.25" contype="1" conaffinity="1" group="2" material="wall_mat" />
    <geom name="wall_east" type="box" pos="12.2 0.0 1.25" size="0.15 1.9 1.25" contype="1" conaffinity="1" group="2" material="wall_mat" />

    <!-- Translucent closed glass door / gate barrier (slideable via glass_barrier_slide) -->
    <body name="glass_door_barrier" pos="5.2 0.0 0.0">
      <inertial pos="0.0 0.0 1.05" mass="18.0" diaginertia="2.0 2.0 2.0" />
      <joint name="glass_barrier_slide" type="slide" axis="0 1 0" range="-3.0 3.0" limited="true" damping="30" />
      <geom name="glass_pane_left" type="box" pos="0.0 0.80 1.05" size="0.012 0.78 1.05"
            contype="0" conaffinity="0" group="1" density="0" material="glass_door_mat" />
      <geom name="glass_pane_right" type="box" pos="0.0 -0.80 1.05" size="0.012 0.78 1.05"
            contype="0" conaffinity="0" group="1" density="0" material="glass_door_mat" />
      <geom name="glass_top_transom" type="box" pos="0.0 0.0 2.08" size="0.03 1.60 0.06"
            contype="0" conaffinity="0" group="1" density="0" rgba="0.22 0.24 0.28 1" />
      <geom name="glass_warn_bar" type="box" pos="-0.016 0.0 0.92" size="0.015 1.56 0.055"
            contype="0" conaffinity="0" group="1" density="0" rgba="0.88 0.18 0.16 0.92" />
      <geom name="glass_handle_l" type="cylinder" pos="-0.035 0.14 0.95" size="0.018 0.22"
            contype="0" conaffinity="0" group="1" density="0" rgba="0.78 0.80 0.84 1" />
      <geom name="glass_handle_r" type="cylinder" pos="-0.035 -0.14 0.95" size="0.018 0.22"
            contype="0" conaffinity="0" group="1" density="0" rgba="0.78 0.80 0.84 1" />
    </body>"""

    glass_act = '    <position name="act_glass_barrier" joint="glass_barrier_slide" kp="600" kv="50" ctrlrange="-3.0 3.0" forcerange="-200 200" />'
    p_glass = output_dir / "stroll_glass_barrier.xml"
    p_glass.write_text(
        _compose_stroll_scene_xml(
            model_name="as2_stroll_glass_barrier",
            robot_spawn=(0.0, 0.0, 0.0),
            world_geoms_xml=glass_walls,
            humans=[{**owner_cfg, "pos": (-1.3, 0.0, 0.0), "yaw_rad": 0.0}],
            extra_actuators_xml=glass_act,
            extra_qpos=(0.0,),
        ),
        encoding="utf-8",
    )
    generated["glass_barrier"] = p_glass

    # 4. Floor1 hybrid SLAM scene (Scenario 6: voice NAV handover using real floor1_scene.xml walls & props)
    f1_path = output_dir / "floor1_scene.xml"
    if f1_path.exists():
        f1_txt = f1_path.read_text(encoding="utf-8")
        # Inject human defaults + replace mocap NPCs with articulated humans cleanly
        f1_txt = f1_txt.replace("<asset>", f"<default>\n{human_defaults_xml()}\n  </default>\n\n  <asset>", 1)
        idx_npc = f1_txt.find("<!-- Walking family / crowd NPCs -->")
        idx_wb_end = f1_txt.find("</worldbody>")
        if idx_npc > 0 and idx_wb_end > idx_npc:
            b_own, e_own, a_own, q_own = build_articulated_human_xml(
                prefix="human_owner",
                pos=(-1.5, -0.6, 0.0),
                yaw_rad=0.0,
                shirt_rgba="0.90 0.34 0.14 1",
                pants_rgba="0.14 0.22 0.38 1",
                has_backpack=True,
                has_phone=True,
            )
            b_c0, e_c0, a_c0, q_c0 = build_articulated_human_xml(
                prefix="human_crowd_0",
                pos=(2.4, -10.0, 0.0),
                yaw_rad=-1.5708,
                shirt_rgba="0.18 0.44 0.78 1",
                pants_rgba="0.22 0.22 0.24 1",
                has_backpack=False,
                has_phone=False,
            )
            f1_txt = f1_txt[:idx_npc] + "<!-- Articulated Virtual Owner & Crowd -->\n" + b_own + "\n" + b_c0 + "\n  " + f1_txt[idx_wb_end:]
            f1_txt = f1_txt.replace("</contact>", f"{e_own}\n{e_c0}\n  </contact>", 1)
            f1_txt = f1_txt.replace("</actuator>", f"{a_own}\n{a_c0}\n  </actuator>", 1)
            # Append human default qpos to home keyframe
            k_marker = 'qpos="'
            k_idx = f1_txt.find(k_marker)
            if k_idx >= 0:
                k_end = f1_txt.find('"', k_idx + len(k_marker))
                orig_q = f1_txt[k_idx + len(k_marker) : k_end]
                extra_q = " ".join(f"{v:.4f}" for v in (q_own + q_c0))
                f1_txt = f1_txt[:k_end] + " " + extra_q + f1_txt[k_end:]
            p_f1 = output_dir / "stroll_floor1_hybrid.xml"
            p_f1.write_text(f1_txt, encoding="utf-8")
            generated["floor1_hybrid"] = p_f1

    return generated


if __name__ == "__main__":
    out = generate_stroll_scenes()
    for name, path in out.items():
        m = mujoco.MjModel.from_xml_path(str(path))
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        print(f"[ok] {name}: {path} (nq={m.nq}, nu={m.nu}, nbody={m.nbody})")
