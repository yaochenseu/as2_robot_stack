"""Build 3D MuJoCo outdoor scenes featuring Unitree As2 + RealSense D455 + Hesai 128-line LiDAR.

Uses the real Unitree As2 MJCF (`unitree/unitree_mujoco/unitree_robots/as2/as2.xml`)
and measured Hesai 128-line extrinsics (`as2_viz_remote/run_viz.sh`).
"""

from __future__ import annotations

import math
import pathlib
import re
from typing import Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

from mv_follow.types import HumanGroundTruth, ObstacleCircle, ObstacleRect, RobotState

FOLLOW_ROOT = pathlib.Path("/media/yzc/F/DOGcode/my/follow")
AS2_DIR = FOLLOW_ROOT / "unitree" / "unitree_mujoco" / "unitree_robots" / "as2"
AS2_MJCF_PATH = AS2_DIR / "as2.xml"
AS2_MESH_DIR = AS2_DIR / "meshes"

# Real measured base_link -> hesai_lidar TF from as2_viz_remote/run_viz.sh
HESAI_POS_BODY = np.array([0.283, 0.0, 0.078], dtype=np.float64)
HESAI_QUAT_XYZW = np.array([0.508508, 0.555133, 0.444604, 0.485360], dtype=np.float64)

# Nominal As2 standing joint angles (FL, FR, RL, RR each: hip, thigh, calf)
AS2_STAND_Q = np.array([0.0, 0.75, -1.45] * 4, dtype=np.float64)
AS2_STAND_Z = 0.32


def hesai_rot_base_from_lidar() -> np.ndarray:
    """Return 3x3 rotation matrix R(base_link <- hesai_lidar) from measured rosbag TF."""
    qx, qy, qz, qw = HESAI_QUAT_XYZW / np.linalg.norm(HESAI_QUAT_XYZW)
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def yaw_to_quat_wxyz(yaw: float) -> np.ndarray:
    """Convert planar yaw (rad) to MuJoCo [w, x, y, z] quaternion."""
    half = 0.5 * yaw
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def _human_mocap_xml(
    body_name: str,
    jacket_rgba: Tuple[float, float, float, float],
    pants_rgba: Tuple[float, float, float, float],
    init_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    is_owner: bool = False,
) -> str:
    """Create a realistic 1.72m articulated-silhouette human mocap body.

    Notice RealSense D455 on As2 is at z=0.472m level, so legs/trousers/lower torso are the
    primary visual cues in the robot's head camera! Distinct bright shoes/trouser stripe
    and jacket make owner immediately recognizable in RealSense D455 frames.
    """
    jr = " ".join(f"{v:.3f}" for v in jacket_rgba)
    pr = " ".join(f"{v:.3f}" for v in pants_rgba)
    px, py, pz = init_pos
    stripe_xml = ""
    if is_owner:
        # High-visibility ankle/knee & belt bands visible directly in low-mounted RealSense D455
        stripe_xml = (
            f'      <geom name="{body_name}_belt" type="cylinder" size="0.165 0.05" '
            f'pos="0 0 0.88" rgba="0.98 0.78 0.10 1" group="0"/>\n'
            f'      <geom name="{body_name}_visor" type="box" size="0.06 0.09 0.04" '
            f'pos="0.11 0 1.60" rgba="0.15 0.15 0.18 1" group="0"/>\n'
        )
    else:
        stripe_xml = (
            f'      <geom name="{body_name}_visor" type="box" size="0.05 0.08 0.035" '
            f'pos="0.10 0 1.58" rgba="0.12 0.12 0.14 1" group="0"/>\n'
        )

    return f"""    <body name="{body_name}" mocap="true" pos="{px:.3f} {py:.3f} {pz:.3f}">
      <!-- Left & right legs (z: 0.0..0.85m, directly inside RealSense D455 & Hesai slice) -->
      <geom name="{body_name}_leg_l" type="capsule" fromto="0 0.10 0.08 0 0.09 0.82" size="0.075" rgba="{pr}" group="0"/>
      <geom name="{body_name}_leg_r" type="capsule" fromto="0 -0.10 0.08 0 -0.09 0.82" size="0.075" rgba="{pr}" group="0"/>
      <!-- Torso (z: 0.85..1.42m) -->
      <geom name="{body_name}_torso" type="cylinder" size="0.16 0.28" pos="0 0 1.14" rgba="{jr}" group="0"/>
      <!-- Shoulders / arms -->
      <geom name="{body_name}_arm_l" type="capsule" fromto="0 0.21 1.34 0 0.22 0.84" size="0.05" rgba="{jr}" group="0"/>
      <geom name="{body_name}_arm_r" type="capsule" fromto="0 -0.21 1.34 0 -0.22 0.84" size="0.05" rgba="{jr}" group="0"/>
      <!-- Head (z: 1.58m) -->
      <geom name="{body_name}_head" type="sphere" size="0.115" pos="0 0 1.58" rgba="0.90 0.75 0.62 1" group="0"/>
{stripe_xml}    </body>"""


def build_as2_outdoor_xml(
    out_xml_path: pathlib.Path,
    rects: Sequence[ObstacleRect],
    circles: Sequence[ObstacleCircle],
    max_crowd: int = 8,
    scene_center: Tuple[float, float] = (8.0, 0.0),
) -> pathlib.Path:
    """Generate a self-contained MuJoCo XML embedding real As2 + outdoor obstacles + humans."""
    if not AS2_MJCF_PATH.exists():
        raise FileNotFoundError(f"Unitree As2 MJCF not found: {AS2_MJCF_PATH}")

    as2_txt = AS2_MJCF_PATH.read_text(encoding="utf-8")
    # Rewrite relative meshdir to absolute path so XML can live anywhere inside follow_ant/
    as2_txt = re.sub(
        r'meshdir="[^"]+"',
        f'meshdir="{AS2_MESH_DIR.as_posix()}/"',
        as2_txt,
        count=1,
    )

    # Replace head camera & housing from D435i to RealSense D455 in-memory (never modify source as2.xml)
    as2_txt = re.sub(
        r"<!--\s*RealSense D435i\s*上装\(平视\)[^\n]*?-->",
        "<!-- RealSense D455 上装(平视): 深度 87x58 @1280x720, 彩色 86x57 @1280x720 -->",
        as2_txt,
        count=1,
    )
    as2_txt = re.sub(
        r'<camera\s+name="d435i_depth"\s+[^>]*/>',
        '<camera name="d455_depth" pos="0.315 0 0.1520" xyaxes="0 -1 0 0 0 1" fovy="58" />',
        as2_txt,
        count=1,
    )
    as2_txt = re.sub(
        r'<camera\s+name="d435i_color"\s+[^>]*/>',
        '<camera name="d455_color" pos="0.315 0.0125 0.1520" xyaxes="0 -1 0 0 0 1" fovy="57" />',
        as2_txt,
        count=1,
    )
    as2_txt = re.sub(
        r"<!--\s*D435i\s*外壳可视化[^\n]*?-->",
        "<!-- D455 外壳可视化 29x124x26mm, 不参与碰撞(contype/conaffinity=0) -->",
        as2_txt,
        count=1,
    )
    as2_txt = re.sub(
        r'<geom\s+name="d435i_body"\s+[^>]*/>',
        '<geom name="d455_body" type="box" size="0.0145 0.062 0.013" pos="0.315 0 0.1520" rgba="0.18 0.18 0.19 1" contype="0" conaffinity="0" group="1"/>',
        as2_txt,
        count=1,
    )

    # Add Hesai 128-line visual dome cap on As2 nose + subtle top beacon for overhead visibility
    hesai_marker = (
        '      <!-- Hesai 128-line forward-hemisphere LiDAR housing (measured [0.283, 0, 0.078]) -->\n'
        '      <site name="hesai_lidar_site" pos="0.283 0 0.078" size="0.015" rgba="0.1 0.8 1.0 0.8"/>\n'
        '      <geom name="hesai_dome" type="sphere" size="0.044" pos="0.283 0 0.078" '
        'rgba="0.12 0.14 0.18 1" contype="0" conaffinity="0" group="1"/>\n'
        '      <geom name="as2_dir_arrow" type="box" size="0.11 0.025 0.008" pos="0.12 0 0.095" '
        'rgba="0.10 0.78 0.96 1" contype="0" conaffinity="0" group="1"/>\n'
    )
    as2_txt = as2_txt.replace(
        '<site name="imu" pos="-0.0 0 0.0" />',
        '<site name="imu" pos="-0.0 0 0.0" />\n' + hesai_marker,
        1,
    )

    # Outdoor skybox, crisp plaza pavement texture, and offscreen framebuffer settings
    extra_visual = """
  <statistic center="%.2f %.2f 0.8" extent="18.0" />
  <visual>
    <global offwidth="1920" offheight="1080" azimuth="-135" elevation="-28" />
    <headlight diffuse="0.72 0.72 0.70" ambient="0.38 0.38 0.40" specular="0.1 0.1 0.1" />
    <rgba haze="0.75 0.84 0.92 1" />
  </visual>
""" % (
        scene_center[0],
        scene_center[1],
    )

    extra_assets = """    <texture type="skybox" builtin="gradient" rgb1="0.58 0.76 0.95" rgb2="0.88 0.93 0.98" width="512" height="512" />
    <texture type="2d" name="plaza_paving" builtin="checker" mark="edge"
             rgb1="0.76 0.77 0.74" rgb2="0.70 0.71 0.68" markrgb="0.58 0.59 0.56" width="512" height="512" />
    <material name="plaza_mat" texture="plaza_paving" texuniform="true" texrepeat="1 1" reflectance="0.06" />
"""
    as2_txt = as2_txt.replace("<asset>", "<asset>\n" + extra_assets, 1)

    # World elements: sunlight, ground, static obstacles, mocap humans, visual markers
    world_items: List[str] = [
        '    <light pos="10 -8 18" dir="-0.35 0.25 -0.9" directional="true" diffuse="0.95 0.93 0.88" castshadow="true" />',
        '    <light pos="-6 12 14" dir="0.3 -0.4 -0.85" directional="true" diffuse="0.35 0.38 0.42" castshadow="false" />',
        '    <geom name="ground" type="plane" size="60 60 0.1" pos="0 0 0" material="plaza_mat" condim="3" group="0" />',
    ]

    for idx, r in enumerate(rects):
        q = yaw_to_quat_wxyz(r.yaw)
        q_str = " ".join(f"{v:.5f}" for v in q)
        rgba_str = " ".join(f"{v:.3f}" for v in r.rgba)
        hz = 0.5 * r.height
        safe_name = re.sub(r"[^a-zA-Z0-9_]", "_", r.name) or f"rect_{idx}"
        world_items.append(
            f'    <body name="obs_rect_{idx}_{safe_name}" pos="{r.cx:.3f} {r.cy:.3f} {hz:.3f}" quat="{q_str}">\n'
            f'      <geom name="obs_rect_geom_{idx}" type="box" size="{r.hx:.3f} {r.hy:.3f} {hz:.3f}" '
            f'rgba="{rgba_str}" group="0" />\n'
            f"    </body>"
        )

    for idx, c in enumerate(circles):
        rgba_str = " ".join(f"{v:.3f}" for v in c.rgba)
        hz = 0.5 * c.height
        safe_name = re.sub(r"[^a-zA-Z0-9_]", "_", c.name) or f"cyl_{idx}"
        # Render outdoor tree/pillar with trunk + subtle crown if height >= 1.7
        crown = ""
        if c.height >= 1.7 and c.rgba[1] > c.rgba[0]:
            crown = (
                f'      <geom name="obs_circ_crown_{idx}" type="sphere" '
                f'size="{max(c.radius * 1.8, 0.55):.3f}" pos="0 0 {c.height + 0.25:.3f}" '
                f'rgba="0.24 0.50 0.26 0.92" contype="0" conaffinity="0" group="0" />\n'
            )
        world_items.append(
            f'    <body name="obs_circ_{idx}_{safe_name}" pos="{c.cx:.3f} {c.cy:.3f} 0">\n'
            f'      <geom name="obs_circ_geom_{idx}" type="cylinder" size="{c.radius:.3f} {hz:.3f}" '
            f'pos="0 0 {hz:.3f}" rgba="{rgba_str}" group="0" />\n'
            f"{crown}    </body>"
        )

    # Owner mocap human (vibrant coral/orange jacket + dark navy pants + gold belt visible in RealSense D455)
    world_items.append(
        _human_mocap_xml(
            "human_owner",
            jacket_rgba=(0.90, 0.34, 0.14, 1.0),
            pants_rgba=(0.14, 0.22, 0.36, 1.0),
            init_pos=(2.0, 0.0, 0.0),
            is_owner=True,
        )
    )

    # Distractor crowd mocap humans (parked far off-stage until active)
    crowd_palette = [
        (0.20, 0.44, 0.68, 1.0),
        (0.24, 0.56, 0.48, 1.0),
        (0.48, 0.38, 0.62, 1.0),
        (0.45, 0.48, 0.52, 1.0),
        (0.30, 0.52, 0.62, 1.0),
        (0.55, 0.44, 0.34, 1.0),
    ]
    for i in range(max_crowd):
        col = crowd_palette[i % len(crowd_palette)]
        world_items.append(
            _human_mocap_xml(
                f"human_crowd_{i}",
                jacket_rgba=col,
                pants_rgba=(0.20, 0.22, 0.25, 1.0),
                init_pos=(-45.0 - 2.0 * i, -45.0, 0.0),
                is_owner=False,
            )
        )

    # Non-colliding tactical overlay markers in 3D scene
    world_items.append(
        """    <body name="goal_marker" mocap="true" pos="0 0 -5">
      <geom name="goal_disc" type="cylinder" size="0.22 0.012" pos="0 0 0.02"
            rgba="0.12 0.88 0.36 0.85" contype="0" conaffinity="0" group="2"/>
      <geom name="goal_arrow" type="box" size="0.20 0.035 0.015" pos="0.20 0 0.03"
            rgba="0.10 0.95 0.40 0.92" contype="0" conaffinity="0" group="2"/>
    </body>
    <body name="uwb_marker" mocap="true" pos="0 0 -5">
      <geom name="uwb_dot" type="sphere" size="0.12" pos="0 0 0.14"
            rgba="0.98 0.80 0.10 0.78" contype="0" conaffinity="0" group="2"/>
    </body>"""
    )

    as2_txt = as2_txt.replace("<worldbody>", "<worldbody>\n" + "\n".join(world_items) + "\n", 1)
    as2_txt = as2_txt.replace("</mujoco>", extra_visual + "</mujoco>", 1)

    out_xml_path.parent.mkdir(parents=True, exist_ok=True)
    out_xml_path.write_text(as2_txt, encoding="utf-8")
    return out_xml_path


def set_mocap_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_name: str,
    x: float,
    y: float,
    z: float,
    yaw: float = 0.0,
) -> None:
    """Update a mocap body's world position and planar yaw."""
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if bid < 0:
        return
    mid = int(model.body_mocapid[bid])
    if mid < 0:
        return
    data.mocap_pos[mid] = [x, y, z]
    data.mocap_quat[mid] = yaw_to_quat_wxyz(yaw)


def set_as2_kinematic_pose(
    data: mujoco.MjData,
    robot: RobotState,
    t: float,
) -> None:
    """Pose Unitree As2 freejoint + smooth kinematic trot gait matching (vx, vy, omega)."""
    speed = math.hypot(robot.vx, robot.vy) + 0.25 * abs(robot.omega)
    gait_amp = min(1.0, speed / 0.8)
    # Slight vertical bob during trot
    bob = 0.012 * gait_amp * abs(math.sin(2.0 * math.pi * 2.2 * t))
    data.qpos[0] = robot.x
    data.qpos[1] = robot.y
    data.qpos[2] = AS2_STAND_Z + bob
    data.qpos[3:7] = yaw_to_quat_wxyz(robot.yaw)

    # Diagonal trot phase: (FL, RR) in phase, (FR, RL) 180 deg out of phase
    phase = 2.0 * math.pi * 2.2 * t
    leg_phases = [phase, phase + math.pi, phase + math.pi, phase]  # FL, FR, RL, RR
    for leg_i, ph in enumerate(leg_phases):
        s = math.sin(ph)
        c = math.cos(ph)
        hip_swing = 0.04 * gait_amp * (robot.vy / max(0.35, abs(robot.vy) + 0.1)) * s
        thigh_swing = 0.22 * gait_amp * s
        calf_lift = -0.26 * gait_amp * max(0.0, c)
        base = 7 + leg_i * 3
        data.qpos[base + 0] = AS2_STAND_Q[leg_i * 3 + 0] + hip_swing
        data.qpos[base + 1] = AS2_STAND_Q[leg_i * 3 + 1] + thigh_swing
        data.qpos[base + 2] = AS2_STAND_Q[leg_i * 3 + 2] + calf_lift


class Hesai128Raycaster:
    """Real 3D MuJoCo mj_ray sensor using measured As2 Hesai 128-line mounting TF."""

    def __init__(self, model: mujoco.MjModel, max_range_m: float = 20.0):
        self.model = model
        self.max_range_m = max_range_m
        self.base_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.owner_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "human_owner")
        self.R_base_lidar = hesai_rot_base_from_lidar()
        # Only collide ray against group 0 (ground, static obstacles, humans), ignoring As2 visual group 1 & markers group 2
        self.geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)

    def lidar_world_origin(self, data: mujoco.MjData) -> np.ndarray:
        """World-frame 3D origin of Hesai 128-line LiDAR."""
        p_base = data.xpos[self.base_body_id]
        R_world_base = data.xmat[self.base_body_id].reshape(3, 3)
        return p_base + R_world_base @ HESAI_POS_BODY

    def check_los_3d(
        self,
        data: mujoco.MjData,
        target_xy: Tuple[float, float],
        target_body_id: int = -1,
        target_z: float = 0.95,
    ) -> bool:
        """Return True if 3D ray from As2 Hesai LiDAR reaches target torso without obstacle hit."""
        origin = self.lidar_world_origin(data)
        target = np.array([target_xy[0], target_xy[1], target_z], dtype=np.float64)
        vec = target - origin
        dist = float(np.linalg.norm(vec))
        if dist < 1e-4:
            return True
        direction = vec / dist
        geomid = np.array([-1], dtype=np.int32)
        hit_dist = mujoco.mj_ray(
            self.model,
            data,
            origin,
            direction,
            self.geomgroup,
            1,  # flg_static=1 (include static obstacles + mocap bodies)
            self.base_body_id,
            geomid,
        )
        if hit_dist < 0.0:
            return True
        if target_body_id >= 0 and geomid[0] >= 0:
            if int(self.model.geom_bodyid[geomid[0]]) == target_body_id:
                return True
        # Clear if hit is at or beyond target cylinder surface (0.28 m radius)
        return hit_dist >= max(0.0, dist - 0.30)

    def scan_2d_slice(
        self,
        data: mujoco.MjData,
        robot_yaw: float,
        num_rays: int = 77,
        fov_half_deg: float = 95.0,
        z_height_m: float = 0.70,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Cast horizontal fan inside As2 Hesai ±95 deg dome for 3D obstacle sensing/overlay.

        Returns (hit_points_xy [M, 2], ranges [num_rays]).
        """
        origin = self.lidar_world_origin(data)
        origin_slice = np.array([origin[0], origin[1], z_height_m], dtype=np.float64)
        angles = np.linspace(-math.radians(fov_half_deg), math.radians(fov_half_deg), num_rays)
        ranges = np.full(num_rays, self.max_range_m, dtype=np.float64)
        hits: List[Tuple[float, float]] = []
        geomid = np.array([-1], dtype=np.int32)
        for i, rel_ang in enumerate(angles):
            w_ang = robot_yaw + rel_ang
            dvec = np.array([math.cos(w_ang), math.sin(w_ang), 0.0], dtype=np.float64)
            dist = mujoco.mj_ray(
                self.model,
                data,
                origin_slice,
                dvec,
                self.geomgroup,
                1,
                self.base_body_id,
                geomid,
            )
            if 0.15 < dist < self.max_range_m:
                ranges[i] = dist
                hits.append((origin_slice[0] + dist * dvec[0], origin_slice[1] + dist * dvec[1]))
        hit_arr = np.array(hits, dtype=np.float64) if hits else np.zeros((0, 2), dtype=np.float64)
        return hit_arr, ranges
