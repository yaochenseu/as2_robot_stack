#!/usr/bin/env python3
"""Hardware-parity MuJoCo simulation daemon for Unitree As2 + PiPER X.

Exposes the EXACT same local interfaces as the physical robot dog so as2_mind
runs identically in simulation and on real hardware:
  - /dev/shm/as2_head_rgbd.bin   (15 Hz 640x480 RGB + aligned depth_mm + intrinsics)
  - /dev/shm/as2_wrist_rgbd.bin  (15 Hz 640x480 RGB + aligned depth_mm + intrinsics)
  - ws://127.0.0.1:8080/ws       (as2_hmi 10 Hz state_snapshot + goal/stop/set_floor/save_point)
  - http://127.0.0.1:8080/map.png, /map_meta.json, /state
  - http://127.0.0.1:8090/follow/{status,start,stop,estop,clear_estop,config}
  - http://127.0.0.1:8091/arm/{state,move_eef,move_joints,set_gripper,move_base_relative,
                               sport_action,return_obs,inspect_basket,place_in_basket,
                               retrieve_from_basket,pick_at_3d,press_elevator,estop}
  - http://127.0.0.1:8088/       (Live 4-panel web monitor: chase 3D, head D455, wrist D435i, SLAM map)
"""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
import heapq
import html
import json
import math
import os
import queue
import signal
import socket
import struct
import sys
import threading
import time
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np
import websockets
from websockets.datastructures import Headers
from websockets.http11 import Response as WSResponse

ROOT = Path("/home/yzc/as2_mind")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from as2_mind.core.arbiter import MotionLeaseFile
from as2_mind.perception.shm_reader import (
    DEFAULT_HEAD_SHM,
    DEFAULT_WRIST_SHM,
    ShmRGBDWriter,
)
from as2_mind.perception.spatial_prompts import (
    DEFAULT_CALIBRATION_PATH,
    load_calibration,
)
from sim.virtual_human_assets import (
    HUMAN_GESTURE_PRESETS,
    get_human_coco17_keypoints_uv,
)

UDP_CMD_STRUCT = struct.Struct("<fff?3x")

SLAM_DIR = ROOT / "sim" / "slam_maps"
SCENES_DIR = ROOT / "sim" / "scenes"

ARM_OBS_Q = np.array([0.0, 0.85, -1.30, 0.45, 0.0, 0.0], dtype=np.float64)
ARM_BASKET_INSPECT_Q = np.array([-2.615, 0.735, -0.912, 1.443, 0.261, 0.523], dtype=np.float64)
ARM_BASKET_PLACE_HIGH_Q = np.array([-2.618, 1.347, -1.023, 1.392, 0.134, 1.57], dtype=np.float64)
ARM_BASKET_PLACE_LOW_Q = np.array([-2.618, 1.606, -0.622, 0.733, 0.132, 1.57], dtype=np.float64)
# Conversion matrix from MuJoCo camera frame (+X right, +Y up, -Z forward) to OpenCV optical (+X right, +Y down, +Z forward)
MJ_TO_CV_ROT = np.diag([1.0, -1.0, -1.0])


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def camera_intrinsics_from_fovy(fovy_deg: float, width: int = 640, height: int = 480) -> tuple[float, float, float, float]:
    fy = 0.5 * height / math.tan(0.5 * math.radians(fovy_deg))
    fx = fy
    cx = 0.5 * (width - 1)
    cy = 0.5 * (height - 1)
    return float(fx), float(fy), float(cx), float(cy)


def astar_plan(
    occ: np.ndarray,
    x0: float,
    y0: float,
    res: float,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    inflate_m: float = 0.30,
) -> list[tuple[float, float]]:
    """8-connected A* on 0.10 m occupancy grid with safety inflation and line-of-sight pruning."""
    nh, nw = occ.shape
    rad_cells = max(1, int(round(inflate_m / res)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad_cells + 1, 2 * rad_cells + 1))
    inf = cv2.dilate(occ.astype(np.uint8), k)

    def w2g(x: float, y: float) -> tuple[int, int]:
        c = int(np.clip(round((x - x0) / res), 0, nw - 1))
        r = int(np.clip(round((y - y0) / res), 0, nh - 1))
        return r, c

    def g2w(r: int, c: int) -> tuple[float, float]:
        return x0 + c * res, y0 + r * res

    def nearest_free(r: int, c: int, max_r: int = 12) -> tuple[int, int]:
        if inf[r, c] == 0:
            return r, c
        for rad in range(1, max_r + 1):
            for dr in range(-rad, rad + 1):
                for dc in (-rad, rad):
                    for rr, cc in ((r + dr, c + dc), (r + dc, c + dr)):
                        if 0 <= rr < nh and 0 <= cc < nw and inf[rr, cc] == 0:
                            return rr, cc
        return r, c

    sr, sc = nearest_free(*w2g(*start_xy))
    gr, gc = nearest_free(*w2g(*goal_xy))
    if (sr, sc) == (gr, gc):
        return [goal_xy]

    pq: list[tuple[float, float, int, int]] = [(0.0, 0.0, sr, sc)]
    g_cost: dict[tuple[int, int], float] = {(sr, sc): 0.0}
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    nbrs = [
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414),
    ]
    found = False
    while pq:
        _, cur_g, r, c = heapq.heappop(pq)
        if (r, c) == (gr, gc):
            found = True
            break
        if cur_g > g_cost.get((r, c), 1e18):
            continue
        for dr, dc, step in nbrs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < nh and 0 <= nc < nw and inf[nr, nc] == 0:
                ng = cur_g + step
                if ng < g_cost.get((nr, nc), 1e18):
                    g_cost[(nr, nc)] = ng
                    parent[(nr, nc)] = (r, c)
                    h = math.hypot(gr - nr, gc - nc)
                    heapq.heappush(pq, (ng + h, ng, nr, nc))
    if not found:
        return []

    raw_cells = []
    cur = (gr, gc)
    while cur != (sr, sc):
        raw_cells.append(cur)
        cur = parent[cur]
    raw_cells.append((sr, sc))
    raw_cells.reverse()

    # Subsample every ~0.40 m and append exact goal
    pts = [g2w(r, c) for r, c in raw_cells[::4]]
    if not pts or math.hypot(pts[-1][0] - goal_xy[0], pts[-1][1] - goal_xy[1]) > 0.15:
        pts.append(goal_xy)
    return pts[1:] if len(pts) > 1 else pts


@dataclass
class SimCommand:
    kind: str
    payload: dict[str, Any] = field(default_factory=dict)
    event: threading.Event = field(default_factory=threading.Event)
    result: dict[str, Any] = field(default_factory=dict)
    timed_out: bool = False


class As2MuJoCoSimulator:
    """Thread-safe MuJoCo simulation engine + dual-SHM producer."""

    def __init__(
        self,
        initial_floor: str = "floor1",
        head_shm: str = DEFAULT_HEAD_SHM,
        wrist_shm: str = DEFAULT_WRIST_SHM,
        use_gui: bool = False,
        calibration_path: str | Path | None = None,
        scene_xml: str | Path | None = None,
        real_follow_bridge: bool = False,
        udp_host: str = "127.0.0.1",
        udp_sensor_port: int = 9996,
        udp_cmd_port: int = 9998,
        lease_path: str | Path | None = None,
        adversarial_uwb: bool = False,
    ) -> None:
        self.manifest = json.loads((SCENES_DIR / "scene_manifest.json").read_text(encoding="utf-8"))
        self.head_shm_path = head_shm
        self.wrist_shm_path = wrist_shm
        self.use_gui = use_gui
        self.scene_xml_override = Path(scene_xml) if scene_xml else None
        self.real_follow_bridge = bool(real_follow_bridge)
        self.udp_host = str(udp_host)
        self.udp_sensor_port = int(udp_sensor_port)
        self.udp_cmd_port = int(udp_cmd_port)
        self.lease_file = MotionLeaseFile(lease_path)
        self.adversarial_uwb = bool(adversarial_uwb)

        self.calibration = load_calibration(calibration_path)
        cams_cal = self.calibration.get("cameras") or {}
        head_cal = cams_cal.get("head") or {}
        wrist_cal = cams_cal.get("wrist") or {}
        self.head_w = int(head_cal.get("width", 640))
        self.head_h = int(head_cal.get("height", 480))
        self.wrist_w = int(wrist_cal.get("width", 640))
        self.wrist_h = int(wrist_cal.get("height", 480))

        arm_cal = self.calibration.get("arm") or {}
        self.arm_obs_q = self._vec6(arm_cal.get("obs_q_rad"), ARM_OBS_Q)
        self.max_reach_m = float(arm_cal.get("max_reach_m", 0.78))
        grip_rng = arm_cal.get("gripper_range_mm", [0.0, 100.0])
        self.gripper_min_mm = float(grip_rng[0]) if isinstance(grip_rng, (list, tuple)) and len(grip_rng) >= 2 else 0.0
        self.gripper_max_mm = float(grip_rng[1]) if isinstance(grip_rng, (list, tuple)) and len(grip_rng) >= 2 else 100.0
        self.joint_offsets_rad = self._vec6(arm_cal.get("kinematic_joint_offsets_rad"), np.zeros(6, dtype=np.float64))
        self.reachability_mask = dict(
            arm_cal.get("reachability_mask")
            or {"r_min_m": 0.24, "r_max_m": 0.68, "default_plane_z_world": 0.52}
        )

        basket_cal = self.calibration.get("basket") or {}
        self.basket_inspect_q = self._vec6(basket_cal.get("inspect_q_rad"), ARM_BASKET_INSPECT_Q)
        self.basket_place_high_q = self._vec6(basket_cal.get("place_high_q_rad"), ARM_BASKET_PLACE_HIGH_Q)
        self.basket_place_low_q = self._vec6(basket_cal.get("place_low_q_rad"), ARM_BASKET_PLACE_LOW_Q)
        self.basket_place_center_q = self._vec6(
            basket_cal.get("place_center_q_rad"),
            np.array([-2.618, 1.523, -0.674, 0.867, 0.133, 1.57], dtype=np.float64),
        )
        self.basket_retrieve_seed_q = self._vec6(
            basket_cal.get("retrieve_seed_q_rad"),
            np.array([-2.618, 1.523, -0.674, 0.867, 0.133, 1.57], dtype=np.float64),
        )
        self.basket_half_extents = np.array(
            basket_cal.get("half_extents_m") or [0.144, 0.109, 0.0575],
            dtype=np.float64,
        )

        self.head_writer = ShmRGBDWriter(head_shm, self.head_w, self.head_h)
        self.wrist_writer = ShmRGBDWriter(wrist_shm, self.wrist_w, self.wrist_h)

        self.floor_id = initial_floor
        self.floors = list(self.manifest["floors"].keys())
        self.points_by_floor: dict[str, list[dict[str, Any]]] = {}
        self.meta_by_floor: dict[str, dict[str, Any]] = {}
        self.occ_by_floor: dict[str, np.ndarray] = {}
        for fid in self.floors:
            self.points_by_floor[fid] = json.loads((SLAM_DIR / fid / "points.json").read_text(encoding="utf-8"))
            self.meta_by_floor[fid] = json.loads((SLAM_DIR / fid / "map_meta.json").read_text(encoding="utf-8"))
            occ = np.load(SLAM_DIR / fid / "nav_occ.npy").copy()
            meta = self.meta_by_floor[fid]
            floor_cfg = self.manifest["floors"][fid]
            self._rasterize_static_obstacles(occ, meta, floor_cfg)
            self.occ_by_floor[fid] = occ

        self.cmd_queue: queue.Queue[SimCommand] = queue.Queue()
        self.stop_event = threading.Event()
        self.state_lock = threading.RLock()

        # Runtime state exposed to HMI/Follow/Arm servers
        self.estop = False
        self.precision_mode = False
        self.nav_status = "IDLE"
        self.nav_goal: dict[str, Any] | None = None
        self.nav_path: list[tuple[float, float]] = []
        self.nav_speed = 0.65  # m/s
        self.rel_move_target: tuple[float, float, float, float] | None = None  # (tx, ty, tyaw, deadline)
        self.rel_move_cmd: SimCommand | None = None
        self.rel_move_progress: dict[str, Any] | None = None

        self.follow_active = False
        self.follow_cfg = {"max_vx": 0.65, "preferred_side": "right", "desired_dist_m": 1.35, "dry_run": False}
        self.npc_walk_enabled = True
        self.npc_state: dict[str, dict[str, Any]] = {}
        self.articulated_humans: dict[str, dict[str, Any]] = {}
        self.robot_body_ids: set[int] = set()

        # Real-follow UDP 9996 / 9998 bridge state
        self._udp_sensor_sock: socket.socket | None = None
        self._udp_cmd_sock: socket.socket | None = None
        self._sensor_seq: int = 0
        self._last_sensor_emit_t: float = 0.0
        self._last_uwb_emit_t: float = 0.0
        self._cached_uwb_dist: float = 2.0
        self._cached_uwb_raw_yaw: float = 0.0
        self._uwb_rng = np.random.default_rng(20261218)
        self._last_lidar_occ_pts_body: list[tuple[float, float]] = []
        self._udp_cmd_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._udp_cmd_last_t: float = 0.0
        self._udp_9998_rx_count: int = 0
        self._udp_9998_zero_count: int = 0
        self._udp_9998_nonzero_count: int = 0
        self._udp_9998_estop_count: int = 0
        self._udp_9998_nav_zero_count: int = 0
        self._udp_9998_recent: deque[dict[str, Any]] = deque(maxlen=300)

        # Arm trajectory state
        self.arm_traj: list[np.ndarray] = []
        self.arm_cmd_inflight: SimCommand | None = None
        self.gripper_target_half_m = 0.038
        self.gripper_cmd_inflight: tuple[SimCommand, float] | None = None
        self.macro_steps: list[tuple[str, Any]] = []
        self.macro_cmd_inflight: SimCommand | None = None
        self.macro_meta: dict[str, Any] = {}

        # Cached snapshots & JPEG frames for web monitor
        self.cached_hmi_state: dict[str, Any] = {}
        self.cached_follow_state: dict[str, Any] = {}
        self.cached_arm_state: dict[str, Any] = {}
        self.cached_jpegs: dict[str, bytes] = {}
        self.robot_trail: list[tuple[float, float]] = []

        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        self.renderer: mujoco.Renderer | None = None
        self.wrist_renderer: mujoco.Renderer | None = None
        self.chase_renderer: mujoco.Renderer | None = None
        self._thread: threading.Thread | None = None

    @staticmethod
    def _vec6(raw: Any, default: np.ndarray) -> np.ndarray:
        if isinstance(raw, (list, tuple)) and len(raw) == 6:
            return np.array([float(v) for v in raw], dtype=np.float64)
        return default.copy()

    @staticmethod
    def _rasterize_static_obstacles(occ: np.ndarray, meta: dict[str, Any], floor_cfg: dict[str, Any]) -> None:
        """Rasterize elevator and table footprints from scene_manifest into nav_occ."""
        nh, nw = occ.shape
        x0 = float(meta["x0"])
        y0 = float(meta["y0"])
        res_x = (float(meta["x1"]) - x0) / nw if "x1" in meta and nw > 0 else 0.10
        res_y = (float(meta["y1"]) - y0) / nh if "y1" in meta and nh > 0 else 0.10

        def mark_box(xmin: float, xmax: float, ymin: float, ymax: float) -> None:
            c0 = max(0, int(math.floor((xmin - x0) / res_x)))
            c1 = min(nw - 1, int(math.ceil((xmax - x0) / res_x)))
            r0 = max(0, int(math.floor((ymin - y0) / res_y)))
            r1 = min(nh - 1, int(math.ceil((ymax - y0) / res_y)))
            if c1 >= c0 and r1 >= r0:
                occ[r0 : r1 + 1, c0 : c1 + 1] = 1

        elev = floor_cfg.get("elevator")
        if isinstance(elev, dict) and "x" in elev and "y" in elev:
            ex = float(elev["x"])
            ey = float(elev["y"])
            eyaw = float(elev.get("yaw", 0.0))
            if abs(math.sin(eyaw)) > 0.7:
                mark_box(ex - 0.85, ex + 0.85, ey - 0.14, ey + 0.14)
            else:
                mark_box(ex - 0.14, ex + 0.14, ey - 0.85, ey + 0.85)

        for tbl in floor_cfg.get("tables") or []:
            tx = float(tbl["x"])
            ty = float(tbl["y"])
            sx = float(tbl["sx"])
            sy = float(tbl["sy"])
            mark_box(tx - sx, tx + sx, ty - sy, ty + sy)

    def _close_renderers(self) -> None:
        seen: set[int] = set()
        for r in (self.renderer, self.wrist_renderer, self.chase_renderer):
            if r is not None and id(r) not in seen:
                seen.add(id(r))
                r.close()
        self.renderer = None
        self.wrist_renderer = None
        self.chase_renderer = None

    def start(self) -> None:
        ready = threading.Event()
        self._thread = threading.Thread(target=self._run_loop, args=(ready,), daemon=True, name="mujoco-sim")
        self._thread.start()
        if not ready.wait(timeout=20.0):
            raise RuntimeError("MuJoCo simulator failed to initialize within 20s")

    def stop(self) -> None:
        self.stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        for sock in (self._udp_sensor_sock, self._udp_cmd_sock):
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
        self._udp_sensor_sock = None
        self._udp_cmd_sock = None
        self.head_writer.close()
        self.wrist_writer.close()

    def submit(self, kind: str, payload: dict[str, Any] | None = None, wait: bool = True, timeout: float = 25.0) -> dict[str, Any]:
        cmd = SimCommand(kind=kind, payload=payload or {})
        self.cmd_queue.put(cmd)
        if not wait:
            return {"accepted": True}
        if not cmd.event.wait(timeout=timeout):
            cmd.timed_out = True
            self.cmd_queue.put(SimCommand(kind="cancel_cmd", payload={"cmd": cmd}))
            return {"status": "timeout", "failure_code": "timeout", "detail": f"{kind} timed out after {timeout}s"}
        return cmd.result

    def _load_floor(self, floor_id: str) -> None:
        if floor_id not in self.manifest["floors"]:
            raise ValueError(f"Unknown floor: {floor_id}")

        # Cancel any pending in-flight commands before resetting MjData
        for c in (self.rel_move_cmd, self.arm_cmd_inflight, self.macro_cmd_inflight):
            if c is not None:
                c.result = {"status": "interrupted", "failure_code": "floor_changed"}
                c.event.set()
        if self.gripper_cmd_inflight is not None:
            self.gripper_cmd_inflight[0].result = {"status": "interrupted", "failure_code": "floor_changed"}
            self.gripper_cmd_inflight[0].event.set()
        self.rel_move_cmd = None
        self.rel_move_target = None
        self.rel_move_progress = None
        self.arm_cmd_inflight = None
        self.macro_cmd_inflight = None
        self.macro_meta = {}
        self.gripper_cmd_inflight = None

        self._close_renderers()
        if self.scene_xml_override is not None and self.scene_xml_override.is_file():
            xml_path = str(self.scene_xml_override)
        else:
            xml_path = self.manifest["floors"][floor_id]["scene_xml"]
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        else:
            mujoco.mj_resetData(self.model, self.data)
        # Initialize every position actuator to its joint's initial qpos
        for a_i in range(self.model.nu):
            j_id = int(self.model.actuator_trnid[a_i, 0])
            if 0 <= j_id < self.model.njnt:
                q_adr = int(self.model.jnt_qposadr[j_id])
                self.data.ctrl[a_i] = self.data.qpos[q_adr]
        mujoco.mj_forward(self.model, self.data)
        self.renderer = mujoco.Renderer(self.model, height=self.head_h, width=self.head_w)
        if (self.wrist_w, self.wrist_h) == (self.head_w, self.head_h):
            self.wrist_renderer = self.renderer
        else:
            self.wrist_renderer = mujoco.Renderer(self.model, height=self.wrist_h, width=self.wrist_w)
        if (640, 480) == (self.head_w, self.head_h):
            self.chase_renderer = self.renderer
        elif (640, 480) == (self.wrist_w, self.wrist_h):
            self.chase_renderer = self.wrist_renderer
        else:
            self.chase_renderer = mujoco.Renderer(self.model, height=480, width=640)
        self.floor_id = floor_id
        self.nav_status = "IDLE"
        self.nav_goal = None
        self.nav_path = []
        self.follow_active = False
        self.arm_traj = []
        self.macro_steps = []
        self.robot_trail = [(float(self.data.qpos[0]), float(self.data.qpos[1]))]
        self.gripper_target_half_m = float(self.data.qpos[9])

        # Collect robot body subtree IDs for clean LiDAR self-filtering
        self.robot_body_ids = set()
        bid_root = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "robot_base")
        if bid_root >= 0:
            for b in range(self.model.nbody):
                cur_b = b
                while cur_b > 0:
                    if cur_b == bid_root:
                        self.robot_body_ids.add(b)
                        break
                    cur_b = int(self.model.body_parentid[cur_b])

        # Detect articulated humans (human_owner, human_crowd_0, human_crowd_1, ...)
        self.articulated_humans = {}
        pose_joint_names = (
            "head_pitch",
            "l_sh_pitch",
            "l_sh_roll",
            "l_elbow",
            "r_sh_pitch",
            "r_sh_roll",
            "r_elbow",
            "l_hip_pitch",
            "r_hip_pitch",
        )
        for prefix in ("human_owner", "human_crowd_0", "human_crowd_1", "human_crowd_2"):
            jx = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}_x")
            jy = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}_y")
            jyaw = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}_yaw")
            if jx >= 0 and jy >= 0 and jyaw >= 0:
                ax = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{prefix}_x")
                ay = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{prefix}_y")
                ayaw = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{prefix}_yaw")
                pose_qadrs = []
                pose_act_ids = []
                for pj in pose_joint_names:
                    jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}_{pj}")
                    aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{prefix}_{pj}")
                    pose_qadrs.append(int(self.model.jnt_qposadr[jid]) if jid >= 0 else -1)
                    pose_act_ids.append(int(aid))
                qx_adr = int(self.model.jnt_qposadr[jx])
                qy_adr = int(self.model.jnt_qposadr[jy])
                qyaw_adr = int(self.model.jnt_qposadr[jyaw])
                patrols = self.manifest["floors"].get(floor_id, {}).get("npc_patrol", {})
                wps = (
                    [tuple(p) for p in patrols[prefix]]
                    if (self.scene_xml_override is None or self.scene_xml_override.name == "stroll_floor1_hybrid.xml")
                    and prefix in patrols
                    else []
                )
                self.articulated_humans[prefix] = {
                    "body_id": int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, prefix)),
                    "qadr_x": qx_adr,
                    "qadr_y": qy_adr,
                    "qadr_yaw": qyaw_adr,
                    "act_x": int(ax),
                    "act_y": int(ay),
                    "act_yaw": int(ayaw),
                    "pose_qadrs": pose_qadrs,
                    "pose_act_ids": pose_act_ids,
                    "target_xy": [float(self.data.qpos[qx_adr]), float(self.data.qpos[qy_adr])],
                    "waypoints": wps,
                    "idx": 0,
                    "speed": 0.48 if prefix == "human_owner" else 0.55,
                    "pause_until": 0.0,
                    "yaw": float(self.data.qpos[qyaw_adr]),
                    "gesture": "idle",
                    "gait_phase": 0.0,
                }

        # Init legacy mocap NPC patrol states (only when not articulated)
        self.npc_state = {}
        patrols = self.manifest["floors"].get(floor_id, {}).get("npc_patrol", {})
        for npc_name, wps in patrols.items():
            if npc_name in self.articulated_humans:
                continue
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, npc_name)
            if bid >= 0:
                mid = int(self.model.body_mocapid[bid])
                if mid >= 0:
                    self.npc_state[npc_name] = {
                        "mocap_id": mid,
                        "waypoints": [tuple(p) for p in wps],
                        "idx": 0,
                        "speed": 0.45 if npc_name == "human_owner" else 0.55,
                        "pause_until": 0.0,
                        "yaw": 0.0,
                    }

        # Let props settle 100 steps
        for _ in range(100):
            mujoco.mj_step(self.model, self.data)
        self._update_cached_states()
        self._render_and_publish_frames()

    def _run_loop(self, ready: threading.Event) -> None:
        self._load_floor(self.floor_id)
        if self.real_follow_bridge:
            self._udp_sensor_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            cmd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            cmd_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            cmd_sock.bind((self.udp_host, self.udp_cmd_port))
            cmd_sock.setblocking(False)
            self._udp_cmd_sock = cmd_sock
        ready.set()

        viewer_ctx = None
        if self.use_gui:
            try:
                import importlib
                mj_viewer = importlib.import_module("mujoco.viewer")
                viewer_ctx = mj_viewer.launch_passive(self.model, self.data)
            except Exception as e:
                print(f"[sim_daemon] GUI viewer unavailable ({e}), continuing headless with Web dashboard.")

        last_render_t = 0.0
        last_trail_t = 0.0
        dt_macro = 0.02  # 50 Hz macro tick = 10 MuJoCo steps @ 2ms
        try:
            while not self.stop_event.is_set():
                t0 = time.monotonic()
                self._drain_commands()
                if self.real_follow_bridge:
                    self._drain_udp_9998()
                self._step_npcs(dt_macro)
                self._step_base(dt_macro)
                self._step_arm(dt_macro)
                assert self.model is not None and self.data is not None
                for _ in range(10):
                    mujoco.mj_step(self.model, self.data)
                if viewer_ctx is not None and viewer_ctx.is_running():
                    viewer_ctx.sync()

                now = time.monotonic()
                if self.real_follow_bridge and (now - self._last_sensor_emit_t) >= 0.098:
                    self._emit_sensor_bridge_9996(now)
                    self._last_sensor_emit_t = now
                if now - last_trail_t > 0.25:
                    rx, ry = float(self.data.qpos[0]), float(self.data.qpos[1])
                    if not self.robot_trail or math.hypot(rx - self.robot_trail[-1][0], ry - self.robot_trail[-1][1]) > 0.08:
                        self.robot_trail.append((rx, ry))
                        if len(self.robot_trail) > 400:
                            self.robot_trail = self.robot_trail[-400:]
                    last_trail_t = now

                self._update_cached_states()
                if now - last_render_t >= 1.0 / 15.0:
                    self._render_and_publish_frames()
                    last_render_t = now

                elapsed = time.monotonic() - t0
                if elapsed < dt_macro:
                    time.sleep(dt_macro - elapsed)
        finally:
            if viewer_ctx is not None:
                viewer_ctx.close()
            self._close_renderers()

    def _cancel_all_motion(self, estop: bool = False) -> None:
        assert self.data is not None
        if estop:
            self.estop = True
            self.nav_status = "ESTOP"
        else:
            if self.nav_status in ("MOVING", "PLANNING", "ALIGNING"):
                self.nav_status = "IDLE"
        self.nav_path = []
        self.follow_active = False
        # Lock base ctrl to current qpos immediately
        self.data.ctrl[0:3] = self.data.qpos[0:3]
        self.data.qvel[0:3] = 0.0
        if self.rel_move_cmd is not None:
            self.rel_move_cmd.result = {"status": "interrupted", "failure_code": "safety_lock" if estop else "interrupted"}
            self.rel_move_cmd.event.set()
            self.rel_move_cmd = None
            self.rel_move_target = None
            self.rel_move_progress = None
        if estop:
            self.arm_traj = []
            self.macro_steps = []
            self.macro_meta = {}
            self.data.ctrl[3:9] = self.data.qpos[3:9]
            for c in (self.arm_cmd_inflight, self.macro_cmd_inflight):
                if c is not None:
                    c.result = {"status": "interrupted", "failure_code": "safety_lock"}
                    c.event.set()
            self.arm_cmd_inflight = None
            self.macro_cmd_inflight = None
            if self.gripper_cmd_inflight is not None:
                self.gripper_cmd_inflight[0].result = {"status": "interrupted", "failure_code": "safety_lock"}
                self.gripper_cmd_inflight[0].event.set()
                self.gripper_cmd_inflight = None

    def _is_base_xy_free(self, wx: float, wy: float, clearance_m: float = 0.34) -> bool:
        """Check whether robot_base center (wx, wy) clears tables and occupied SLAM cells."""
        floor_cfg = self.manifest["floors"].get(self.floor_id, {})
        for tbl in floor_cfg.get("tables") or []:
            tx = float(tbl["x"])
            ty = float(tbl["y"])
            sx = float(tbl["sx"]) + clearance_m
            sy = float(tbl["sy"]) + clearance_m
            if abs(wx - tx) < sx and abs(wy - ty) < sy:
                return False
        occ = self.occ_by_floor.get(self.floor_id)
        meta = self.meta_by_floor.get(self.floor_id)
        if occ is not None and meta is not None:
            nh, nw = occ.shape
            x0, y0 = float(meta["x0"]), float(meta["y0"])
            res_x = (float(meta["x1"]) - x0) / nw if "x1" in meta and nw > 0 else 0.10
            res_y = (float(meta["y1"]) - y0) / nh if "y1" in meta and nh > 0 else 0.10
            c = int(round((wx - x0) / res_x))
            r = int(round((wy - y0) / res_y))
            if r < 0 or r >= nh or c < 0 or c >= nw:
                return False
            rad_r = max(1, int(math.ceil(clearance_m / res_y)))
            rad_c = max(1, int(math.ceil(clearance_m / res_x)))
            r0, r1 = max(0, r - rad_r), min(nh - 1, r + rad_r)
            c0, c1 = max(0, c - rad_c), min(nw - 1, c + rad_c)
            occ_clearance = max(0.20, clearance_m - 0.08)
            if np.any(occ[r0 : r1 + 1, c0 : c1 + 1] > 0):
                ys, xs = np.where(occ[r0 : r1 + 1, c0 : c1 + 1] > 0)
                for dy_i, dx_i in zip(ys, xs):
                    ox = x0 + (c0 + int(dx_i)) * res_x
                    oy = y0 + (r0 + int(dy_i)) * res_y
                    if math.hypot(wx - ox, wy - oy) < occ_clearance:
                        return False
        return True

    def _compute_robot_delta_hint(self, target_world: np.ndarray, standoff: float = 0.56) -> dict[str, float]:
        assert self.model is not None and self.data is not None
        bid_base = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "robot_base")
        base_pos = self.data.xpos[bid_base]
        base_rot = self.data.xmat[bid_base].reshape(3, 3)
        rx, ry = float(base_pos[0]), float(base_pos[1])
        tx_w, ty_w = float(target_world[0]), float(target_world[1])

        clearance = 0.34 if standoff >= 0.50 else 0.20
        vx, vy = rx - tx_w, ry - ty_w
        horiz = math.hypot(vx, vy)
        base_angle = math.atan2(vy, vx) if horiz > 1e-6 else 0.0

        chosen_xy: tuple[float, float] | None = None
        best_cost = 1e9
        radii = [standoff, max(0.45, standoff - 0.05), standoff + 0.06, standoff + 0.12, standoff + 0.18]
        ang_offsets_deg = [0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75, 90, -90, 120, -120, 150, -150, 180]
        for r_try in radii:
            for deg_off in ang_offsets_deg:
                ang = base_angle + math.radians(deg_off)
                cx = tx_w + r_try * math.cos(ang)
                cy = ty_w + r_try * math.sin(ang)
                if not self._is_base_xy_free(cx, cy, clearance_m=clearance):
                    continue
                travel = math.hypot(cx - rx, cy - ry)
                cost = travel + 0.35 * abs(r_try - standoff)
                if cost < best_cost:
                    best_cost = cost
                    chosen_xy = (cx, cy)
            if chosen_xy is not None and best_cost < 0.85:
                break

        if chosen_xy is not None:
            cx, cy = chosen_xy
            delta_world = np.array([cx - rx, cy - ry, 0.0], dtype=np.float64)
            delta_local = base_rot.T @ delta_world
            dx_m = float(delta_local[0])
            dy_m = float(delta_local[1])
            face_local = base_rot.T @ np.array([tx_w - cx, ty_w - cy, 0.0], dtype=np.float64)
            dyaw_deg = math.degrees(math.atan2(float(face_local[1]), float(face_local[0])))
        else:
            pt_local = base_rot.T @ (target_world - base_pos)
            bx, by = float(pt_local[0]), float(pt_local[1])
            horiz_l = math.hypot(bx, by)
            dyaw_deg = math.degrees(math.atan2(by, bx))
            if horiz_l > standoff and horiz_l > 1e-6:
                step_m = horiz_l - standoff
                dx_m = (bx / horiz_l) * step_m
                dy_m = (by / horiz_l) * step_m
            else:
                dx_m = 0.0
                dy_m = 0.0

        if abs(dx_m) < 0.08 and abs(dy_m) < 0.08 and abs(dyaw_deg) < 5.0:
            pt_local = base_rot.T @ (target_world - base_pos)
            bx, by = float(pt_local[0]), float(pt_local[1])
            horiz_l = math.hypot(bx, by)
            if horiz_l > 1e-6:
                step_m = max(0.10, horiz_l - min(standoff, 0.35))
                cand_dx = (bx / horiz_l) * step_m
                cand_dy = (by / horiz_l) * step_m
                cand_w = base_pos + base_rot @ np.array([cand_dx, cand_dy, 0.0], dtype=np.float64)
                if self._is_base_xy_free(float(cand_w[0]), float(cand_w[1]), clearance_m=clearance):
                    dx_m, dy_m = cand_dx, cand_dy
        return {
            "dx_m": round(dx_m, 3),
            "dy_m": round(dy_m, 3),
            "dyaw_deg": round(dyaw_deg, 1),
        }

    def _find_prop_in_basket(self) -> tuple[str, np.ndarray] | None:
        assert self.model is not None and self.data is not None
        sid_bas = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "basket_center")
        if sid_bas < 0:
            return None
        bpos = self.data.site_xpos[sid_bas]
        brot = self.data.site_xmat[sid_bas].reshape(3, 3)
        hx = float(self.basket_half_extents[0]) + 0.012
        hy = float(self.basket_half_extents[1]) + 0.012
        best_name: str | None = None
        best_pos: np.ndarray | None = None
        best_d = 1e9
        for j in range(self.model.njnt):
            if self.model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
                continue
            bid = int(self.model.jnt_bodyid[j])
            bname = self.model.body(bid).name
            col_pts = [
                self.data.geom_xpos[g].copy()
                for g in range(self.model.ngeom)
                if int(self.model.geom_bodyid[g]) == bid and int(self.model.geom_contype[g]) != 0
            ]
            in_pts = [
                pt for pt in col_pts
                if (
                    abs(float((brot.T @ (pt - bpos))[0])) <= hx
                    and abs(float((brot.T @ (pt - bpos))[1])) <= hy
                    and -0.08 <= float((brot.T @ (pt - bpos))[2]) <= 0.16
                )
            ]
            if in_pts:
                pos = np.mean(in_pts, axis=0)
            elif col_pts:
                pos = min(col_pts, key=lambda pt: float(np.linalg.norm(pt - bpos)))
            else:
                pos = self.data.xpos[bid]
            rel = brot.T @ (pos - bpos)
            if abs(float(rel[0])) <= hx and abs(float(rel[1])) <= hy and -0.08 <= float(rel[2]) <= 0.16:
                d = float(np.linalg.norm(pos - bpos))
                if d < best_d:
                    best_d = d
                    best_name = bname
                    best_pos = pos.copy()
        if best_name is not None and best_pos is not None:
            return best_name, best_pos
        return None

    def _prop_world_aabb(self, body_id: int) -> tuple[np.ndarray, np.ndarray] | None:
        """World-space AABB covering a prop body's collision geoms."""
        assert self.model is not None and self.data is not None
        mins = np.full(3, np.inf, dtype=np.float64)
        maxs = np.full(3, -np.inf, dtype=np.float64)
        found = False
        for g in range(self.model.ngeom):
            if int(self.model.geom_bodyid[g]) != body_id:
                continue
            if int(self.model.geom_contype[g]) == 0 and int(self.model.geom_conaffinity[g]) == 0:
                continue
            ab = self.model.geom_aabb[g]
            c_local = np.asarray(ab[:3], dtype=np.float64)
            h_local = np.asarray(ab[3:], dtype=np.float64)
            rot = self.data.geom_xmat[g].reshape(3, 3)
            c_world = self.data.geom_xpos[g] + rot @ c_local
            h_world = np.abs(rot) @ h_local
            mins = np.minimum(mins, c_world - h_world)
            maxs = np.maximum(maxs, c_world + h_world)
            found = True
        if not found:
            return None
        return mins, maxs

    def _snap_pick_target_to_prop(self, target_world: np.ndarray) -> np.ndarray:
        """Snap a surface pick point to the nearest free prop's robust grasp center.

        Depth pixels land on a visible surface (often a tip/edge/rim); a parallel-jaw gripper
        should close around the object's body. When the requested point lies on or within 6 cm
        of a free prop's collision AABB, re-aim horizontally at the AABB center and vertically
        at the object's mid-height for flat objects (e.g. banana) or at the requested height
        clamped inside the object for tall objects (cup/bottle/can).
        """
        assert self.model is not None and self.data is not None
        best: tuple[float, int, np.ndarray, np.ndarray] | None = None
        for j in range(self.model.njnt):
            if self.model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
                continue
            bid = int(self.model.jnt_bodyid[j])
            aabb = self._prop_world_aabb(bid)
            if aabb is None:
                continue
            mins, maxs = aabb
            clamped = np.minimum(np.maximum(target_world, mins), maxs)
            d = float(np.linalg.norm(target_world - clamped))
            if d > 0.06:
                continue
            if best is None or d < best[0]:
                best = (d, bid, mins, maxs)
        if best is None:
            return target_world
        _, _bid, mins, maxs = best
        cx = 0.5 * (float(mins[0]) + float(maxs[0]))
        cy = 0.5 * (float(mins[1]) + float(maxs[1]))
        zmin, zmax = float(mins[2]), float(maxs[2])
        height = zmax - zmin
        if height <= 0.065:
            gz = 0.5 * (zmin + zmax)
        else:
            gz = min(max(float(target_world[2]), zmin + 0.025), zmax - 0.020)
        gz = max(gz, 0.520)
        return np.array([cx, cy, gz], dtype=np.float64)

    def _simulate_retrieve_grasp(self, body_name: str, prop_pos: np.ndarray, q6: float) -> bool:
        """Scratch-simulate the full basket-retrieve macro at wrist q6 without touching live state.

        Replays the same joint-space waypoint schedule (open 88 mm -> high pose -> pre-grasp ->
        grasp pose -> close 4 mm) on a scratch MjData copy, so gravity droop and basket-wall
        contacts during the descent are reproduced, then runs the same grasp detector. Returns
        True when the prop is actually grasped.
        """
        assert self.model is not None and self.data is not None
        m = self.model
        seed = self.basket_retrieve_seed_q.copy()
        seed[5] = q6
        high = self.basket_place_high_q.copy()
        high[5] = q6
        q_min = m.jnt_range[3:9, 0]
        q_max = m.jnt_range[3:9, 1]
        q_pre, pre_err = self._solve_arm_ik_world(prop_pos + np.array([0.0, 0.0, 0.14]), q_seed=high, j2_max=1.85)
        q_pick, ik_err = self._solve_arm_ik_world(prop_pos, q_seed=seed, j2_max=1.85)
        if pre_err > 0.05 or ik_err > 0.05:
            return False
        d = mujoco.MjData(m)
        d.qpos[:] = self.data.qpos[:]
        d.qvel[:] = 0.0
        for a in range(m.nu):
            jid = int(m.actuator_trnid[a, 0])
            if 0 <= jid < m.njnt:
                d.ctrl[a] = d.qpos[int(m.jnt_qposadr[jid])]

        def _tick() -> None:
            d.ctrl[0:3] = d.qpos[0:3]
            for _ in range(10):
                mujoco.mj_step(m, d)

        def _hold_gripper(width_mm: float, ticks: int) -> None:
            d.ctrl[9] = 0.5 * width_mm / 1000.0
            d.ctrl[10] = 0.5 * width_mm / 1000.0
            for _ in range(ticks):
                _tick()

        def _move_joint(q_tgt: np.ndarray, speed_scale: float) -> None:
            q_tgt = np.clip(q_tgt, q_min, q_max)
            q_cur = d.qpos[3:9].copy()
            max_delta = float(np.max(np.abs(q_tgt - q_cur)))
            max_rate = max(0.35, 2.2 * float(np.clip(speed_scale, 0.1, 1.0)))
            n_steps = max(8, int(math.ceil((max_delta / max_rate) / 0.02)))
            for i in range(1, n_steps + 1):
                d.ctrl[3:9] = q_cur + (i / n_steps) * (q_tgt - q_cur)
                _tick()
            d.ctrl[3:9] = q_tgt

        old_target = self.gripper_target_half_m
        self.gripper_target_half_m = 0.002
        try:
            _hold_gripper(88.0, 22)
            _move_joint(high, 0.45)
            _move_joint(q_pre, 0.30)
            _move_joint(q_pick, 0.22)
            _hold_gripper(4.0, 24)
            detected, _body, width_mm = self._detect_grasped_prop(data=d)
        finally:
            self.gripper_target_half_m = old_target
        return bool(detected) and width_mm > 10.0

    def _choose_retrieve_q6(self, body_name: str, prop_pos: np.ndarray, rel_bas: np.ndarray | None = None) -> float:
        """Choose the wrist q6 so the gripper's closing axis is perpendicular to an elongated
        object's long axis (e.g. a banana dropped crosswise in the cargo basket). Cylindrical or
        compact objects keep the legacy basket-relative heuristic."""
        assert self.model is not None and self.data is not None
        legacy = 2.15
        if rel_bas is not None and abs(float(rel_bas[0])) > 0.085 and abs(float(rel_bas[1])) < 0.045:
            legacy = 0.52
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0:
            return legacy
        pts: list[np.ndarray] = []
        for gid in range(self.model.ngeom):
            if int(self.model.geom_bodyid[gid]) != bid:
                continue
            if int(self.model.geom_contype[gid]) == 0 and int(self.model.geom_conaffinity[gid]) == 0:
                continue
            gtype = int(self.model.geom_type[gid])
            if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
                dg = int(self.model.geom_dataid[gid])
                adr = int(self.model.mesh_vertadr[dg])
                num = int(self.model.mesh_vertnum[dg])
                vs = np.asarray(self.model.mesh_vert[adr : adr + num], dtype=np.float64)
            else:
                ab = self.model.geom_aabb[gid]
                c = np.asarray(ab[:3], dtype=np.float64)
                h = np.asarray(ab[3:], dtype=np.float64)
                vs = np.array(
                    [[sx, sy, sz] for sx in (-h[0], h[0]) for sy in (-h[1], h[1]) for sz in (-h[2], h[2])],
                    dtype=np.float64,
                ) + c
            rot = self.data.geom_xmat[gid].reshape(3, 3)
            pts.append(self.data.geom_xpos[gid] + vs @ rot.T)
        if not pts:
            return legacy
        allp = np.vstack(pts)
        centred = allp - allp.mean(axis=0)
        cov = np.cov(centred.T)
        w, v = np.linalg.eigh(cov)
        if w[1] <= 1e-10 or float(w[2]) / max(float(w[1]), 1e-12) < 1.8:
            return legacy
        long2 = np.asarray(v[:, 2], dtype=np.float64)[:2]
        n2 = float(np.linalg.norm(long2))
        if n2 < 0.35:
            return legacy
        long2 = long2 / n2
        f1 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "piperx_f1_pad")
        f2 = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "piperx_f2_pad")
        if f1 < 0 or f2 < 0:
            return legacy
        # Prefer wrist-neutral retrievals first (upright jaws clear the basket rim), then fan
        # outward. Each candidate is validated by replaying the descent+close in a scratch state.
        for cand in (1.57, 1.45, 1.75, 1.3, 1.9, 2.0, 1.15, 1.0, 2.15, 0.52, 0.8, 0.0, 2.7, 3.14, 0.3, 2.4, 3.0):
            if self._simulate_retrieve_grasp(body_name, prop_pos, cand):
                return cand
        return legacy

    def _base_has_obstacle_contact(self) -> bool:
        assert self.model is not None and self.data is not None
        bid_base = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "robot_base")
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            b1 = int(self.model.geom_bodyid[con.geom1])
            b2 = int(self.model.geom_bodyid[con.geom2])
            if b1 == bid_base and b2 != bid_base:
                g2 = self.model.geom(con.geom2).name or ""
                if g2 != "ground_plane":
                    return True
            elif b2 == bid_base and b1 != bid_base:
                g1 = self.model.geom(con.geom1).name or ""
                if g1 != "ground_plane":
                    return True
        return False

    def _drain_commands(self) -> None:
        assert self.model is not None and self.data is not None
        while True:
            try:
                cmd = self.cmd_queue.get_nowait()
            except queue.Empty:
                break
            k = cmd.kind
            p = cmd.payload
            if cmd.timed_out and k != "cancel_cmd":
                cmd.result = {"status": "timeout", "failure_code": "timeout"}
                cmd.event.set()
                continue
            try:
                if k == "cancel_cmd":
                    target_cmd = p.get("cmd")
                    if target_cmd is not None:
                        if self.rel_move_cmd is target_cmd:
                            self.data.ctrl[0:3] = self.data.qpos[0:3]
                            self.rel_move_cmd = None
                            self.rel_move_target = None
                            self.rel_move_progress = None
                            if self.nav_status == "MOVING":
                                self.nav_status = "IDLE"
                        if self.arm_cmd_inflight is target_cmd:
                            self.arm_traj = []
                            self.arm_cmd_inflight = None
                            self.data.ctrl[3:9] = self.data.qpos[3:9]
                        if self.macro_cmd_inflight is target_cmd:
                            self.macro_steps = []
                            self.arm_traj = []
                            self.macro_cmd_inflight = None
                            self.macro_meta = {}
                            self.gripper_cmd_inflight = None
                            self.data.ctrl[3:9] = self.data.qpos[3:9]
                        if self.gripper_cmd_inflight is not None and self.gripper_cmd_inflight[0] is target_cmd:
                            self.gripper_cmd_inflight = None
                    cmd.result = {"status": "succeeded"}
                    cmd.event.set()
                elif k == "estop":
                    self._cancel_all_motion(estop=True)
                    cmd.result = {"status": "succeeded", "estop": True}
                    cmd.event.set()
                elif k == "clear_estop":
                    self.estop = False
                    if self.nav_status == "ESTOP":
                        self.nav_status = "IDLE"
                    cmd.result = {"status": "succeeded", "estop": False}
                    cmd.event.set()
                elif k == "nav_goal":
                    if self.estop:
                        cmd.result = {"status": "failed", "failure_code": "safety_lock", "detail": "estopped"}
                        cmd.event.set()
                        continue
                    self.follow_active = False
                    gx, gy, gyaw_deg, goal_err = self._resolve_goal(p)
                    if goal_err is not None:
                        cmd.result = goal_err
                        cmd.event.set()
                        continue
                    if gx is None or gy is None:
                        cmd.result = {"status": "failed", "failure_code": "not_found", "detail": f"unknown goal {p}"}
                        cmd.event.set()
                        continue
                    self.precision_mode = bool(p.get("precision_mode", self.precision_mode))
                    self.nav_goal = {"x": gx, "y": gy, "yaw": math.radians(gyaw_deg), "name": p.get("name", "")}
                    sx, sy = float(self.data.qpos[0]), float(self.data.qpos[1])
                    meta = self.meta_by_floor[self.floor_id]
                    path = astar_plan(self.occ_by_floor[self.floor_id], meta["x0"], meta["y0"], 0.10, (sx, sy), (gx, gy))
                    if not path:
                        self.nav_status = "BLOCKED"
                        cmd.result = {"status": "failed", "failure_code": "blocked", "detail": "A* no path"}
                        cmd.event.set()
                        continue
                    self.nav_path = path
                    self.nav_status = "MOVING"
                    cmd.result = {"status": "accepted", "goal": self.nav_goal, "waypoints": len(path)}
                    cmd.event.set()
                elif k == "nav_stop":
                    self._cancel_all_motion(estop=False)
                    cmd.result = {"status": "succeeded", "nav_status": self.nav_status}
                    cmd.event.set()
                elif k == "nav_clear":
                    self._cancel_all_motion(estop=False)
                    self.nav_goal = None
                    cmd.result = {"status": "succeeded"}
                    cmd.event.set()
                elif k == "set_floor":
                    target_floor = str(p.get("floor", p.get("floor_id", "")))
                    if target_floor not in self.floors:
                        cmd.result = {"status": "failed", "detail": f"invalid floor {target_floor}"}
                    else:
                        self._load_floor(target_floor)
                        cmd.result = {"status": "succeeded", "floor_id": self.floor_id}
                    cmd.event.set()
                elif k == "save_point":
                    name = str(p.get("name", "")).strip()
                    if not name:
                        cmd.result = {"status": "failed", "detail": "empty name"}
                    else:
                        pt = {
                            "name": name,
                            "x": round(float(self.data.qpos[0]), 3),
                            "y": round(float(self.data.qpos[1]), 3),
                            "yaw": round(math.degrees(wrap_angle(float(self.data.qpos[2]))), 1),
                        }
                        pts = [q for q in self.points_by_floor[self.floor_id] if q["name"] != name]
                        pts.append(pt)
                        self.points_by_floor[self.floor_id] = pts
                        cmd.result = {"status": "succeeded", "point": pt}
                    cmd.event.set()
                elif k == "delete_point":
                    name = str(p.get("name", ""))
                    self.points_by_floor[self.floor_id] = [q for q in self.points_by_floor[self.floor_id] if q["name"] != name]
                    cmd.result = {"status": "succeeded"}
                    cmd.event.set()
                elif k == "follow_start":
                    if self.estop:
                        cmd.result = {"status": "failed", "failure_code": "safety_lock"}
                    else:
                        self.nav_path = []
                        self.nav_status = "IDLE"
                        for fk in ("max_vx", "preferred_side", "desired_dist_m", "dry_run"):
                            if fk in p:
                                self.follow_cfg[fk] = p[fk]
                        self.follow_active = True
                        cmd.result = {"status": "succeeded", "active": True}
                    cmd.event.set()
                elif k == "follow_stop":
                    self.follow_active = False
                    self.data.ctrl[0:3] = self.data.qpos[0:3]
                    cmd.result = {"status": "succeeded", "active": False}
                    cmd.event.set()
                elif k == "follow_config":
                    for fk in ("max_vx", "preferred_side", "desired_dist_m", "dry_run"):
                        if fk in p:
                            self.follow_cfg[fk] = p[fk]
                    cmd.result = {"status": "succeeded", "config": dict(self.follow_cfg)}
                    cmd.event.set()
                elif k == "move_base_relative":
                    if self.estop:
                        cmd.result = {"status": "failed", "failure_code": "safety_lock"}
                        cmd.event.set()
                        continue
                    try:
                        dx = float(p.get("dx_m", 0.0))
                        dy = float(p.get("dy_m", 0.0))
                        dyaw_deg = float(p.get("dyaw_deg", 0.0))
                        timeout_s = float(p.get("timeout_s", 10.0))
                        if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dyaw_deg) and math.isfinite(timeout_s) and timeout_s > 0):
                            raise ValueError("dx_m, dy_m, dyaw_deg, timeout_s must be finite")
                    except (TypeError, ValueError) as exc:
                        cmd.result = {"status": "failed", "failure_code": "invalid_params", "detail": str(exc)}
                        cmd.event.set()
                        continue
                    self.nav_path = []
                    self.follow_active = False
                    dyaw = math.radians(dyaw_deg)
                    rx, ry, ryaw = float(self.data.qpos[0]), float(self.data.qpos[1]), float(self.data.qpos[2])
                    c_y, s_y = math.cos(ryaw), math.sin(ryaw)
                    tx = rx + c_y * dx - s_y * dy
                    ty = ry + s_y * dx + c_y * dy
                    tyaw = ryaw + dyaw
                    self.rel_move_target = (tx, ty, tyaw, time.monotonic() + timeout_s)
                    self.rel_move_cmd = cmd
                    self.rel_move_progress = {
                        "best_dist": math.hypot(tx - rx, ty - ry),
                        "best_dyaw": abs(wrap_angle(tyaw - ryaw)),
                        "last_progress_t": time.monotonic(),
                    }
                    self.nav_status = "MOVING"
                elif k == "sport_action":
                    act = str(p.get("action", "stop"))
                    if act == "stop":
                        self._cancel_all_motion(estop=False)
                    cmd.result = {"status": "succeeded", "action": act}
                    cmd.event.set()
                elif k == "move_arm_joints":
                    if self.estop:
                        cmd.result = {"status": "failed", "failure_code": "safety_lock"}
                        cmd.event.set()
                        continue
                    try:
                        if "joints_rad" in p:
                            q_tgt = np.array(p["joints_rad"], dtype=np.float64)
                        elif "joints_deg" in p:
                            q_tgt = np.radians(np.array(p["joints_deg"], dtype=np.float64))
                        else:
                            raise ValueError("joints_deg or joints_rad is required")
                        if q_tgt.shape != (6,) or not np.all(np.isfinite(q_tgt)):
                            raise ValueError("joints must be 6 finite numbers")
                        speed = float(p.get("speed_scale", 0.35))
                        if not math.isfinite(speed) or speed <= 0:
                            raise ValueError("speed_scale must be finite > 0")
                    except (TypeError, ValueError) as exc:
                        cmd.result = {"status": "failed", "failure_code": "invalid_params", "detail": str(exc)}
                        cmd.event.set()
                        continue
                    if np.any(self.joint_offsets_rad != 0.0):
                        q_tgt = q_tgt - self.joint_offsets_rad
                    self._start_arm_joint_traj(q_tgt, speed, cmd)
                elif k == "move_arm_eef":
                    if self.estop:
                        cmd.result = {"status": "failed", "failure_code": "safety_lock"}
                        cmd.event.set()
                        continue
                    self._handle_move_arm_eef(p, cmd)
                elif k == "set_gripper":
                    if self.estop:
                        cmd.result = {"status": "failed", "failure_code": "safety_lock"}
                        cmd.event.set()
                        continue
                    try:
                        raw_w = float(p.get("width_mm", 75.0))
                        if not math.isfinite(raw_w):
                            raise ValueError("width_mm must be finite")
                    except (TypeError, ValueError) as exc:
                        cmd.result = {"status": "failed", "failure_code": "invalid_params", "detail": str(exc)}
                        cmd.event.set()
                        continue
                    width_mm = float(np.clip(raw_w, self.gripper_min_mm, self.gripper_max_mm))
                    self.gripper_target_half_m = 0.5 * (width_mm / 1000.0)
                    self.data.ctrl[9] = self.gripper_target_half_m
                    self.data.ctrl[10] = self.gripper_target_half_m
                    self.gripper_cmd_inflight = (cmd, time.monotonic() + 0.45)
                elif k == "return_obs":
                    if self.estop:
                        cmd.result = {"status": "failed", "failure_code": "estopped", "detail": "estopped"}
                        cmd.event.set()
                        continue
                    self._start_arm_joint_traj(self.arm_obs_q, 0.45, cmd)
                elif k == "inspect_basket":
                    if self.estop:
                        cmd.result = {"status": "failed", "failure_code": "estopped", "detail": "estopped"}
                        cmd.event.set()
                        continue
                    self._start_arm_joint_traj(self.basket_inspect_q, 0.45, cmd)
                elif k == "place_in_basket":
                    if self.estop:
                        cmd.result = {"status": "failed", "failure_code": "estopped", "detail": "estopped"}
                        cmd.event.set()
                        continue
                    detected, held_body, width_mm = self._detect_grasped_prop()
                    if not detected:
                        cmd.result = {
                            "status": "failed",
                            "failure_code": "no_object_held",
                            "placed": False,
                            "released": False,
                            "object_detected": False,
                            "actual_width_mm": round(width_mm, 1),
                            "detail": "cannot place_in_basket: gripper is empty (no object held)",
                        }
                        cmd.event.set()
                        continue
                    basket_place_center_q = self.basket_place_center_q.copy()
                    self.macro_steps = [
                        ("arm_q", (self.basket_place_high_q, 0.30)),
                        ("arm_q", (basket_place_center_q, 0.25)),
                        ("grip", 96.0),
                        ("arm_q", (self.basket_place_high_q, 0.40)),
                        ("arm_q", (self.arm_obs_q, 0.45)),
                    ]
                    self.macro_meta = {"kind": "place_in_basket", "held_body": held_body}
                    self.macro_cmd_inflight = cmd
                elif k == "retrieve_from_basket":
                    if self.estop:
                        cmd.result = {"status": "failed", "failure_code": "estopped", "detail": "estopped"}
                        cmd.event.set()
                        continue
                    prop_info = self._find_prop_in_basket()
                    if prop_info is None:
                        cmd.result = {
                            "status": "failed",
                            "failure_code": "basket_empty",
                            "retrieved": False,
                            "object_detected": False,
                            "detail": "cannot retrieve_from_basket: no object detected inside rear cargo basket",
                        }
                        cmd.event.set()
                        continue
                    body_name, prop_pos = prop_info
                    sid_bas = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "basket_center")
                    rel_bas: np.ndarray | None = None
                    if sid_bas >= 0:
                        rel_bas = self.data.site_xmat[sid_bas].reshape(3, 3).T @ (prop_pos - self.data.site_xpos[sid_bas])
                    q6_align = self._choose_retrieve_q6(body_name, prop_pos, rel_bas=rel_bas)
                    basket_seed = self.basket_retrieve_seed_q.copy()
                    basket_seed[5] = q6_align
                    basket_high_157 = self.basket_place_high_q.copy()
                    basket_high_157[5] = q6_align
                    pre_pt = prop_pos + np.array([0.0, 0.0, 0.14], dtype=np.float64)
                    pick_pt = prop_pos.copy()
                    mid_lift_pt = prop_pos + np.array([0.0, 0.0, 0.12], dtype=np.float64)
                    lift_pt = prop_pos + np.array([0.0, 0.0, 0.22], dtype=np.float64)
                    self.macro_steps = [
                        ("grip", 88.0),
                        ("arm_q", (basket_high_157, 0.45)),
                        ("basket_eef_world", (pre_pt, 0.30, basket_high_157)),
                        ("basket_eef_world", (pick_pt, 0.22, basket_seed)),
                        ("grip", 4.0),
                        ("basket_eef_world", (mid_lift_pt, 0.22)),
                        ("basket_eef_world", (lift_pt, 0.25)),
                        ("arm_q", (self.arm_obs_q, 0.25)),
                    ]
                    self.macro_meta = {"kind": "retrieve_from_basket", "target_body": body_name}
                    self.macro_cmd_inflight = cmd
                elif k == "pick_at_3d":
                    if self.estop:
                        cmd.result = {"status": "failed", "failure_code": "estopped", "detail": "estopped"}
                        cmd.event.set()
                        continue
                    try:
                        tx, ty, tz = float(p["x"]), float(p["y"]), float(p["z"])
                        close_w = float(p.get("close_width_mm", 4.0))
                        if not (math.isfinite(tx) and math.isfinite(ty) and math.isfinite(tz) and math.isfinite(close_w)):
                            raise ValueError("pick_at_3d coordinates and close_width_mm must be finite")
                        if close_w <= 35.0:
                            close_w = min(close_w, 6.0)
                    except (KeyError, TypeError, ValueError) as exc:
                        cmd.result = {"status": "failed", "failure_code": "invalid_params", "detail": str(exc)}
                        cmd.event.set()
                        continue
                    frame = str(p.get("frame", "world"))
                    w_xyz = self._transform_point_to_world(np.array([tx, ty, tz]), frame)
                    # Re-aim a surface pick point at the object's robust grasp center.
                    w_xyz = self._snap_pick_target_to_prop(w_xyz)
                    pre = w_xyz + np.array([0.0, 0.0, 0.13])
                    grasp_dz = -0.010 if (0.515 <= float(w_xyz[2]) <= 0.555) else 0.005
                    grasp = w_xyz + np.array([0.0, 0.0, grasp_dz])
                    if 0.505 <= float(w_xyz[2]) <= 0.555:
                        grasp[2] = max(0.520, float(grasp[2]))
                    lift = w_xyz + np.array([0.0, 0.0, 0.18])
                    _, ik_err = self._solve_arm_ik_world(grasp)
                    if ik_err > 0.07:
                        hint = self._compute_robot_delta_hint(w_xyz, standoff=0.56)
                        cmd.result = {
                            "status": "failed",
                            "failure_code": "unreachable",
                            "ik_err_mm": round(ik_err * 1000.0, 1),
                            "target_world": [round(float(v), 4) for v in w_xyz],
                            "robot_delta_hint": hint,
                            "detail": (
                                f"pick target unreachable by PiPER X (residual {ik_err*1000:.1f}mm); "
                                f"move base closer/reposition: {hint}"
                            ),
                        }
                        cmd.event.set()
                        continue
                    self.macro_steps = [
                        ("grip", 86.0),
                        ("arm_eef_world", (pre, 0.40)),
                        ("arm_eef_world", (grasp, 0.25)),
                        ("grip", close_w),
                        ("arm_eef_world", (lift, 0.22)),
                    ]
                    self.macro_meta = {"kind": "pick_at_3d"}
                    self.macro_cmd_inflight = cmd
                elif k == "press_elevator":
                    if self.estop:
                        cmd.result = {"status": "failed", "failure_code": "estopped", "detail": "estopped"}
                        cmd.event.set()
                        continue
                    target = str(p.get("target", "up")).lower()
                    sname = f"elevator_{self.floor_id.replace('floor', 'f')}_btn_{'down' if target in ('down', '下') else 'up'}_site"
                    sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, sname)
                    if sid < 0:
                        cmd.result = {"status": "failed", "failure_code": "not_found", "detail": f"site {sname} not found"}
                        cmd.event.set()
                        continue
                    bpos = self.data.site_xpos[sid].copy()
                    arm_base = self.data.body("arm_link00").xpos
                    dist = float(np.linalg.norm(bpos - arm_base))
                    vec = bpos - arm_base
                    uvec = vec / (np.linalg.norm(vec) + 1e-9)
                    pre = bpos - 0.10 * uvec
                    press = bpos - 0.01 * uvec
                    _, ik_err_press = self._solve_arm_ik_world(press) if dist <= self.max_reach_m else (None, 1.0)
                    if dist > self.max_reach_m or ik_err_press > 0.07:
                        hint = self._compute_robot_delta_hint(bpos, standoff=0.40)
                        cmd.result = {
                            "status": "failed",
                            "failure_code": "unreachable",
                            "button_world": [round(float(v), 4) for v in bpos],
                            "robot_delta_hint": hint,
                            "detail": (
                                f"elevator button is {dist:.2f}m from arm base (max {self.max_reach_m:.2f}m); "
                                f"call move_base_relative(dx_m={hint['dx_m']:.2f}, dy_m={hint['dy_m']:.2f}, dyaw_deg={hint['dyaw_deg']:.1f}) to dock and face button"
                            ),
                        }
                        cmd.event.set()
                        continue
                    self.macro_steps = [
                        ("grip", 0.0),
                        ("arm_eef_world", (pre, 0.35)),
                        ("arm_eef_world", (press, 0.20)),
                        ("arm_eef_world", (pre, 0.35)),
                        ("arm_q", (self.arm_obs_q, 0.45)),
                    ]
                    self.macro_meta = {"kind": "press_elevator"}
                    self.macro_cmd_inflight = cmd
                elif k == "npc_control":
                    if "walk" in p:
                        self.npc_walk_enabled = bool(p["walk"])
                    cmd.result = {"status": "succeeded", "npc_walk_enabled": self.npc_walk_enabled}
                    cmd.event.set()
                elif k == "sim_npc_pose":
                    cmd.result = self._handle_sim_npc_pose(p)
                    cmd.event.set()
                elif k == "sim_robot_pose":
                    cmd.result = self._handle_sim_robot_pose(p)
                    cmd.event.set()
                elif k == "sim_barrier_state":
                    cmd.result = self._handle_sim_barrier_state(p)
                    cmd.event.set()
                else:
                    cmd.result = {"status": "failed", "detail": f"unknown command {k}"}
                    cmd.event.set()
            except Exception as e:
                cmd.result = {"status": "failed", "failure_code": "hardware_fault", "detail": repr(e)}
                cmd.event.set()

    def _resolve_goal(self, p: dict[str, Any]) -> tuple[float | None, float | None, float, dict[str, Any] | None]:
        if "name" in p and p["name"]:
            name = str(p["name"]).strip()
            pts = self.points_by_floor[self.floor_id]
            exact = [pt for pt in pts if pt["name"] == name]
            if exact:
                pt = exact[0]
                return float(pt["x"]), float(pt["y"]), float(pt.get("yaw", 0.0)), None
            matches = [pt for pt in pts if name in pt["name"]]
            if len(matches) > 1:
                cands = [str(m["name"]) for m in matches]
                return (
                    None,
                    None,
                    0.0,
                    {
                        "status": "failed",
                        "failure_code": "ambiguous_waypoint",
                        "candidates": cands,
                        "detail": f"Ambiguous waypoint '{name}'; please specify one of: {', '.join(cands)}",
                    },
                )
            if len(matches) == 1:
                pt = matches[0]
                return float(pt["x"]), float(pt["y"]), float(pt.get("yaw", 0.0)), None
        if "x" in p and "y" in p:
            try:
                gx = float(p["x"])
                gy = float(p["y"])
                gyaw = float(p.get("yaw", 0.0))
                if not (math.isfinite(gx) and math.isfinite(gy) and math.isfinite(gyaw)):
                    raise ValueError("x, y, yaw must be finite")
                return gx, gy, gyaw, None
            except (TypeError, ValueError) as exc:
                return None, None, 0.0, {"status": "failed", "failure_code": "invalid_params", "detail": str(exc)}
        return None, None, 0.0, None

    def _transform_point_to_world(self, pt: np.ndarray, frame: str) -> np.ndarray:
        assert self.data is not None
        if frame == "world" or frame == "map":
            return pt.astype(np.float64)
        body_name = "arm_link00" if frame == "arm_base" else "robot_base"
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        pos = self.data.xpos[bid]
        rot = self.data.xmat[bid].reshape(3, 3)
        return pos + rot @ pt

    def _solve_arm_ik_world(
        self,
        target_world: np.ndarray,
        max_iters: int = 120,
        q_seed: np.ndarray | None = None,
        j2_max: float | None = None,
    ) -> tuple[np.ndarray, float]:
        """Damped least-squares IK for PiPER X 6-DOF arm targeting ee_tcp position in world frame."""
        assert self.model is not None and self.data is not None
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_tcp")
        q_min = self.model.jnt_range[3:9, 0].copy()
        q_max = self.model.jnt_range[3:9, 1].copy()
        if j2_max is not None:
            q_max[1] = min(float(q_max[1]), float(j2_max))
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)

        def _run_seed(seed_q: np.ndarray) -> tuple[np.ndarray, float]:
            d_ik = mujoco.MjData(self.model)
            d_ik.qpos[:] = self.data.qpos[:]
            d_ik.qpos[3:9] = np.clip(seed_q, q_min, q_max)
            mujoco.mj_forward(self.model, d_ik)
            best_q = d_ik.qpos[3:9].copy()
            best_err = float(np.linalg.norm(target_world - d_ik.site_xpos[sid]))
            for _ in range(max_iters):
                err = target_world - d_ik.site_xpos[sid]
                dist = float(np.linalg.norm(err))
                if dist < best_err:
                    best_err = dist
                    best_q = d_ik.qpos[3:9].copy()
                if dist < 0.004:
                    break
                mujoco.mj_jacSite(self.model, d_ik, jacp, jacr, sid)
                J = jacp[:, 3:9]
                lam = 0.04
                dq = J.T @ np.linalg.solve(J @ J.T + (lam**2) * np.eye(3), err)
                step = np.clip(dq, -0.18, 0.18)
                d_ik.qpos[3:9] = np.clip(d_ik.qpos[3:9] + step, q_min, q_max)
                mujoco.mj_forward(self.model, d_ik)
            return best_q, best_err

        if q_seed is not None:
            return _run_seed(q_seed)

        best_q, best_err = _run_seed(self.data.qpos[3:9].copy())
        if best_err > 0.020:
            bid_arm = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "arm_link00")
            arm_pos = self.data.xpos[bid_arm]
            arm_rot = self.data.xmat[bid_arm].reshape(3, 3)
            local_t = arm_rot.T @ (target_world - arm_pos)
            j1_seed = float(np.clip(math.atan2(float(local_t[1]), float(local_t[0])), q_min[0], q_max[0]))
            q2, e2 = _run_seed(np.array([j1_seed, 1.35, -1.15, 0.0, 0.50, 0.0], dtype=np.float64))
            if e2 < best_err:
                return q2, e2
        return best_q, best_err

    def _start_arm_joint_traj(self, q_target: np.ndarray, speed_scale: float, cmd: SimCommand | None) -> None:
        assert self.model is not None and self.data is not None
        q_min = self.model.jnt_range[3:9, 0]
        q_max = self.model.jnt_range[3:9, 1]
        q_tgt = np.clip(q_target, q_min, q_max)
        q_cur = self.data.qpos[3:9].copy()
        max_delta = float(np.max(np.abs(q_tgt - q_cur)))
        max_rate = max(0.35, 2.2 * float(np.clip(speed_scale, 0.1, 1.0)))  # rad/s
        n_steps = max(8, int(math.ceil((max_delta / max_rate) / 0.02)))
        self.arm_traj = [
            q_cur + (i / n_steps) * (q_tgt - q_cur) for i in range(1, n_steps + 1)
        ]
        self.arm_cmd_inflight = cmd

    def _handle_move_arm_eef(self, p: dict[str, Any], cmd: SimCommand) -> None:
        assert self.data is not None
        frame = str(p.get("frame", "world"))
        relative = bool(p.get("relative", False))
        sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_tcp")
        try:
            if relative:
                delta_local = np.array([float(p.get("x", 0.0)), float(p.get("y", 0.0)), float(p.get("z", 0.0))], dtype=np.float64)
                if not np.all(np.isfinite(delta_local)):
                    raise ValueError("x, y, z must be finite")
                if frame in ("world", "map"):
                    target_world = self.data.site_xpos[sid] + delta_local
                else:
                    body_name = "arm_link00" if frame == "arm_base" else "robot_base"
                    bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
                    rot = self.data.xmat[bid].reshape(3, 3)
                    target_world = self.data.site_xpos[sid] + rot @ delta_local
            else:
                pt = np.array([float(p["x"]), float(p["y"]), float(p["z"])], dtype=np.float64)
                if not np.all(np.isfinite(pt)):
                    raise ValueError("x, y, z must be finite")
                target_world = self._transform_point_to_world(pt, frame)
            speed_scale = float(p.get("speed_scale", 0.30))
            if not math.isfinite(speed_scale) or speed_scale <= 0:
                raise ValueError("speed_scale must be finite > 0")
        except (KeyError, TypeError, ValueError) as exc:
            cmd.result = {"status": "failed", "failure_code": "invalid_params", "detail": str(exc)}
            cmd.event.set()
            return

        q_sol, ik_err = self._solve_arm_ik_world(target_world)
        if ik_err > 0.055:
            hint = self._compute_robot_delta_hint(target_world, standoff=0.56)
            cmd.result = {
                "status": "failed",
                "failure_code": "unreachable",
                "ik_err_mm": round(ik_err * 1000.0, 1),
                "target_world": [round(float(v), 4) for v in target_world],
                "robot_delta_hint": hint,
                "detail": f"target unreachable by PiPER X (residual {ik_err*1000:.1f}mm); reposition base: {hint}",
            }
            cmd.event.set()
            return
        cmd.payload["_target_world"] = target_world.tolist()
        self._start_arm_joint_traj(q_sol, speed_scale, cmd)

    def _handle_sim_npc_pose(self, p: dict[str, Any]) -> dict[str, Any]:
        assert self.model is not None and self.data is not None
        name = str(p.get("name", "human_owner")).strip()
        if name in self.articulated_humans:
            st = self.articulated_humans[name]
            teleport = bool(p.get("teleport", True))
            if "x" in p and "y" in p and p["x"] is not None and p["y"] is not None:
                nx, ny = float(p["x"]), float(p["y"])
                if teleport:
                    self.data.qpos[st["qadr_x"]] = nx
                    self.data.qpos[st["qadr_y"]] = ny
                    self.data.qvel[self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_x")]] = 0.0
                    self.data.qvel[self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_y")]] = 0.0
                    st["target_xy"] = [nx, ny]
                    self.data.ctrl[st["act_x"]] = nx
                    self.data.ctrl[st["act_y"]] = ny
                elif "waypoints" not in p:
                    st["target_xy"] = [float(self.data.qpos[st["qadr_x"]]), float(self.data.qpos[st["qadr_y"]])]
                    st["waypoints"] = [(nx, ny)]
                    st["idx"] = 0
                    st["pause_until"] = 0.0
            if "yaw_deg" in p and p["yaw_deg"] is not None:
                yr = math.radians(float(p["yaw_deg"]))
                st["yaw"] = yr
                if teleport:
                    self.data.qpos[st["qadr_yaw"]] = yr
                self.data.ctrl[st["act_yaw"]] = yr
            if "waypoints" in p and isinstance(p["waypoints"], list):
                st["waypoints"] = [(float(pt[0]), float(pt[1])) for pt in p["waypoints"] if len(pt) >= 2]
                st["idx"] = 0
                st["pause_until"] = 0.0
                st["target_xy"] = [float(self.data.qpos[st["qadr_x"]]), float(self.data.qpos[st["qadr_y"]])]
            if "speed" in p and p["speed"] is not None:
                st["speed"] = max(0.05, float(p["speed"]))
            if "gesture" in p and p["gesture"]:
                g = str(p["gesture"]).strip()
                if g not in HUMAN_GESTURE_PRESETS:
                    return {"status": "failed", "failure_code": "invalid_params", "detail": f"unknown gesture: {g}"}
                st["gesture"] = g
                preset = HUMAN_GESTURE_PRESETS[g]
                for idx_j, val in enumerate(preset):
                    qadr = st["pose_qadrs"][idx_j]
                    aid = st["pose_act_ids"][idx_j]
                    if aid >= 0:
                        self.data.ctrl[aid] = val
                    if teleport and qadr >= 0:
                        self.data.qpos[qadr] = val
            mujoco.mj_forward(self.model, self.data)
            return {
                "status": "succeeded",
                "name": name,
                "x": round(float(self.data.qpos[st["qadr_x"]]), 3),
                "y": round(float(self.data.qpos[st["qadr_y"]]), 3),
                "yaw_deg": round(math.degrees(float(self.data.qpos[st["qadr_yaw"]])), 1),
                "gesture": st["gesture"],
            }
        if name in self.npc_state:
            st_m = self.npc_state[name]
            mid = st_m["mocap_id"]
            if "x" in p and "y" in p:
                self.data.mocap_pos[mid][0] = float(p["x"])
                self.data.mocap_pos[mid][1] = float(p["y"])
            if "yaw_deg" in p:
                yr = math.radians(float(p["yaw_deg"]))
                st_m["yaw"] = yr
                self.data.mocap_quat[mid] = [math.cos(0.5 * yr), 0.0, 0.0, math.sin(0.5 * yr)]
            if "waypoints" in p and isinstance(p["waypoints"], list):
                st_m["waypoints"] = [(float(pt[0]), float(pt[1])) for pt in p["waypoints"] if len(pt) >= 2]
                st_m["idx"] = 0
            mujoco.mj_forward(self.model, self.data)
            return {"status": "succeeded", "name": name}
        return {"status": "failed", "failure_code": "not_found", "detail": f"human {name!r} not found"}

    def _handle_sim_robot_pose(self, p: dict[str, Any]) -> dict[str, Any]:
        assert self.model is not None and self.data is not None
        rx = float(p.get("x", self.data.qpos[0]))
        ry = float(p.get("y", self.data.qpos[1]))
        ryaw = math.radians(float(p["yaw_deg"])) if "yaw_deg" in p else float(self.data.qpos[2])
        self._cancel_all_motion(estop=False)
        self.data.qpos[0] = rx
        self.data.qpos[1] = ry
        self.data.qpos[2] = ryaw
        self.data.qvel[0:3] = 0.0
        self.data.ctrl[0] = rx
        self.data.ctrl[1] = ry
        self.data.ctrl[2] = ryaw
        mujoco.mj_forward(self.model, self.data)
        self.robot_trail = [(rx, ry)]
        return {"status": "succeeded", "x": rx, "y": ry, "yaw_deg": round(math.degrees(ryaw), 1)}

    def _handle_sim_barrier_state(self, p: dict[str, Any]) -> dict[str, Any]:
        assert self.model is not None and self.data is not None
        aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_glass_barrier")
        jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "glass_barrier_slide")
        if aid < 0 or jid < 0:
            return {"status": "failed", "failure_code": "not_found", "detail": "glass_door_barrier not in scene"}
        closed = bool(p.get("closed", True))
        slide_m = float(p.get("slide_m", 0.0 if closed else 2.2))
        qadr = int(self.model.jnt_qposadr[jid])
        if bool(p.get("teleport", True)):
            self.data.qpos[qadr] = slide_m
        self.data.ctrl[aid] = slide_m
        mujoco.mj_forward(self.model, self.data)
        return {"status": "succeeded", "closed": closed, "slide_m": slide_m}

    def get_udp9998_stats(self) -> dict[str, Any]:
        with self.state_lock:
            return {
                "real_follow_bridge": self.real_follow_bridge,
                "total_count": self._udp_9998_rx_count,
                "zero_count": self._udp_9998_zero_count,
                "nonzero_count": self._udp_9998_nonzero_count,
                "estop_count": self._udp_9998_estop_count,
                "nav_lease_zero_count": self._udp_9998_nav_zero_count,
                "last_cmd": list(self._udp_cmd_vel),
                "recent": list(self._udp_9998_recent)[-40:],
            }

    def get_visible_keypoints(self) -> dict[str, Any]:
        assert self.model is not None and self.data is not None
        with self.state_lock:
            out: dict[str, Any] = {}
            for prefix in self.articulated_humans:
                res = get_human_coco17_keypoints_uv(
                    self.model, self.data, prefix=prefix, cam_name="head_rgbd", width=self.head_w, height=self.head_h
                )
                if res is not None:
                    kps, bbox = res
                    out[prefix] = {
                        "bbox_xyxy": [round(float(v), 1) for v in bbox],
                        "keypoints_17x3": kps.tolist(),
                    }
            return {"humans": out}

    @staticmethod
    def _sanitize_udp_vel(val: float, limit: float) -> float:
        f = float(val)
        if not math.isfinite(f):
            return 0.0
        return max(-limit, min(limit, f))

    def _drain_udp_9998(self) -> None:
        if self._udp_cmd_sock is None:
            return
        now_m = time.monotonic()
        lease_owner = self.lease_file.current_owner()
        while True:
            try:
                raw, _ = self._udp_cmd_sock.recvfrom(1024)
            except BlockingIOError:
                break
            except OSError:
                break
            if len(raw) != UDP_CMD_STRUCT.size:
                continue
            raw_vx, raw_vy, raw_wz, estop = UDP_CMD_STRUCT.unpack(raw)
            vx = self._sanitize_udp_vel(raw_vx, 1.5)
            vy = self._sanitize_udp_vel(raw_vy, 1.2)
            wz = self._sanitize_udp_vel(raw_wz, 3.0)
            is_zero = (abs(vx) < 1e-4 and abs(vy) < 1e-4 and abs(wz) < 1e-4 and not estop)
            with self.state_lock:
                self._udp_9998_rx_count += 1
                if estop:
                    self._udp_9998_estop_count += 1
                elif is_zero:
                    self._udp_9998_zero_count += 1
                    if lease_owner == "NAV":
                        self._udp_9998_nav_zero_count += 1
                else:
                    self._udp_9998_nonzero_count += 1
                self._udp_cmd_vel = (vx, vy, wz)
                self._udp_cmd_last_t = now_m
                self._udp_9998_recent.append(
                    {
                        "t": round(time.time(), 3),
                        "vx": round(vx, 3),
                        "vy": round(vy, 3),
                        "wz": round(wz, 3),
                        "estop": bool(estop),
                        "lease_owner": lease_owner,
                    }
                )
            if estop:
                self._cancel_all_motion(estop=True)

    def _human_world_xy(self, name: str) -> tuple[float, float] | None:
        assert self.data is not None
        if name in self.articulated_humans:
            st = self.articulated_humans[name]
            return float(self.data.qpos[st["qadr_x"]]), float(self.data.qpos[st["qadr_y"]])
        if name in self.npc_state:
            mid = self.npc_state[name]["mocap_id"]
            return float(self.data.mocap_pos[mid][0]), float(self.data.mocap_pos[mid][1])
        return None

    def owner_pose(self) -> dict[str, Any] | None:
        """Current human_owner pose for the Web dashboard / WASD manual drive."""
        if self.data is None:
            return None
        st = self.articulated_humans.get("human_owner")
        if st is not None:
            return {
                "x": round(float(self.data.qpos[st["qadr_x"]]), 3),
                "y": round(float(self.data.qpos[st["qadr_y"]]), 3),
                "yaw_deg": round(math.degrees(float(self.data.qpos[st["qadr_yaw"]])), 1),
                "gesture": str(st.get("gesture", "idle")),
            }
        st_m = self.npc_state.get("human_owner")
        if st_m is not None:
            mid = st_m["mocap_id"]
            return {
                "x": round(float(self.data.mocap_pos[mid][0]), 3),
                "y": round(float(self.data.mocap_pos[mid][1]), 3),
                "yaw_deg": round(math.degrees(float(st_m.get("yaw", 0.0))), 1),
                "gesture": "idle",
            }
        return None

    def _all_human_names(self) -> list[str]:
        seen = list(self.articulated_humans.keys())
        for n in self.npc_state:
            if n not in seen:
                seen.append(n)
        return seen

    def _emit_sensor_bridge_9996(self, now_mono: float) -> None:
        assert self.model is not None and self.data is not None
        if self._udp_sensor_sock is None:
            return
        self._sensor_seq += 1
        rx, ry, ryaw = float(self.data.qpos[0]), float(self.data.qpos[1]), wrap_angle(float(self.data.qpos[2]))
        vx_w, vy_w, wz_b = float(self.data.qvel[0]), float(self.data.qvel[1]), float(self.data.qvel[2])
        c_r, s_r = math.cos(ryaw), math.sin(ryaw)
        vx_b = c_r * vx_w + s_r * vy_w
        vy_b = -s_r * vx_w + c_r * vy_w

        # 360-ray planar LiDAR scan -> 40x40 (res=0.2, min=-4.0) body-frame occupancy grid
        bid_base = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "robot_base")
        sid_lidar = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "hesai_lidar")
        if sid_lidar >= 0:
            lidar_xyz = self.data.site_xpos[sid_lidar].copy()
        else:
            lidar_xyz = np.array(
                [rx + 0.283 * c_r, ry + 0.283 * s_r, (float(self.data.xpos[bid_base][2]) + 0.08 if bid_base >= 0 else 0.51)],
                dtype=np.float64,
            )
        scan_z = float(lidar_xyz[2])
        pnt = lidar_xyz.reshape(3, 1)
        n_rays = 360
        angles = np.linspace(0.0, 2.0 * math.pi, n_rays, endpoint=False)
        vec = np.zeros((3 * n_rays, 1), dtype=np.float64)
        vec[0::3, 0] = np.cos(angles)
        vec[1::3, 0] = np.sin(angles)
        geomid = np.full((n_rays, 1), -1, dtype=np.int32)
        dist = np.full((n_rays, 1), -1.0, dtype=np.float64)
        # flg_static=True includes static walls/obstacles; geomgroup excludes group 0 (floor) and group 1 (glass barrier)
        gg = np.array([[0], [0], [1], [1], [0], [0]], dtype=np.uint8)
        gg_1d = np.array([0, 0, 1, 1, 0, 0], dtype=np.uint8)
        mujoco.mj_multiRay(self.model, self.data, pnt, vec, gg, True, bid_base, geomid, dist, None, n_rays, 5.65)

        grid_min = -4.0
        grid_res = 0.2
        grid_n = 40
        occ_set: set[int] = set()
        occ_pts_body: list[tuple[float, float]] = []
        for i in range(n_rays):
            d_hit = float(dist[i, 0])
            gid = int(geomid[i, 0])
            if d_hit <= 0.0 or gid < 0:
                continue
            dx_dir = float(vec[3 * i, 0])
            dy_dir = float(vec[3 * i + 1, 0])
            hit_body = int(self.model.geom_bodyid[gid])
            if hit_body in self.robot_body_ids:
                # Advance past robot's own arm/basket once for unobstructed 360-deg rear scan
                step_past = d_hit + 0.42
                if step_past >= 5.65:
                    continue
                pnt2 = np.array([lidar_xyz[0] + step_past * dx_dir, lidar_xyz[1] + step_past * dy_dir, scan_z], dtype=np.float64)
                gid2 = np.zeros(1, dtype=np.int32)
                d2 = float(
                    mujoco.mj_ray(
                        self.model, self.data, pnt2, np.array([dx_dir, dy_dir, 0.0], dtype=np.float64),
                        gg_1d, True, bid_base, gid2,
                    )
                )
                if d2 <= 0.0 or int(gid2[0]) < 0 or int(self.model.geom_bodyid[int(gid2[0])]) in self.robot_body_ids:
                    continue
                d_hit = step_past + d2
                if d_hit > 5.65:
                    continue
            if d_hit <= 0.22:
                continue
            wx = float(lidar_xyz[0]) + d_hit * dx_dir
            wy = float(lidar_xyz[1]) + d_hit * dy_dir
            bx = c_r * (wx - rx) + s_r * (wy - ry)
            by = -s_r * (wx - rx) + c_r * (wy - ry)
            ix = int(math.floor((bx - grid_min) / grid_res))
            iy = int(math.floor((by - grid_min) / grid_res))
            if 0 <= ix < grid_n and 0 <= iy < grid_n:
                occ_set.add(iy * grid_n + ix)
                occ_pts_body.append((bx, by))
        self._last_lidar_occ_pts_body = occ_pts_body

        # Human LiDAR clusters
        clusters: list[dict[str, Any]] = []
        los_origin = np.array([float(lidar_xyz[0]), float(lidar_xyz[1]), 1.05], dtype=np.float64)
        for hname in self._all_human_names():
            hxy = self._human_world_xy(hname)
            if hxy is None:
                continue
            dx, dy = hxy[0] - float(lidar_xyz[0]), hxy[1] - float(lidar_xyz[1])
            rng = math.hypot(dx, dy)
            if rng < 0.25 or rng > 7.5:
                continue
            # Line-of-sight wall check at z=1.05m (above robot arm pedestal & basket)
            dir_v = np.array([dx / rng, dy / rng, 0.0], dtype=np.float64)
            gid_arr = np.zeros(1, dtype=np.int32)
            d_los = float(
                mujoco.mj_ray(
                    self.model,
                    self.data,
                    los_origin,
                    dir_v,
                    gg_1d,
                    True,
                    bid_base,
                    gid_arr,
                )
            )
            if 0.0 < d_los < rng - 0.45 and int(self.model.geom_bodyid[int(gid_arr[0])]) not in self.robot_body_ids:
                continue
            dx_r, dy_r = hxy[0] - rx, hxy[1] - ry
            bx = c_r * dx_r + s_r * dy_r
            by = -s_r * dx_r + c_r * dy_r
            clusters.append({"x": round(bx, 3), "y": round(by, 3), "w": 0.45, "h": 1.72, "n": 40})

        # 2 Hz UWB (is_new=True every 0.50 s) with Gaussian noise & optional adversarial raw_yaw
        owner_xy = self._human_world_xy("human_owner")
        uwb_valid = owner_xy is not None
        is_new_uwb = False
        if uwb_valid and ((now_mono - self._last_uwb_emit_t) >= 0.48 or self._last_uwb_emit_t <= 0.0):
            self._last_uwb_emit_t = now_mono
            is_new_uwb = True
            true_d = math.hypot(owner_xy[0] - rx, owner_xy[1] - ry)
            true_bear = wrap_angle(math.atan2(owner_xy[1] - ry, owner_xy[0] - rx) - ryaw)
            self._cached_uwb_dist = max(0.25, true_d + float(self._uwb_rng.normal(0.0, 0.12)))
            if self.adversarial_uwb:
                # Adversarial 180-deg flip + erratic jumps so UWB angle is completely untrustworthy
                self._cached_uwb_raw_yaw = wrap_angle(
                    true_bear + math.pi + 1.35 * math.sin(self._sensor_seq * 0.65)
                )
            else:
                self._cached_uwb_raw_yaw = wrap_angle(true_bear + 0.5 * math.pi)

        pkt = {
            "t_lidar": round(time.time(), 4),
            "seq": self._sensor_seq,
            "robot": {
                "mode": 0 if self.estop else 3,
                "gait": 1,
                "x": round(rx, 4),
                "y": round(ry, 4),
                "yaw": round(ryaw, 4),
                "vx": round(vx_b, 3),
                "vy": round(vy_b, 3),
                "wz": round(wz_b, 3),
            },
            "uwb": {
                "valid": bool(uwb_valid),
                "joy_mode": 2 if uwb_valid else 0,
                "dist": round(self._cached_uwb_dist, 3),
                "raw_yaw": round(self._cached_uwb_raw_yaw, 4),
                "is_new": bool(is_new_uwb),
                "buttons": 1 if self.estop else 0,
            },
            "clusters": clusters,
            "grid": {
                "min": grid_min,
                "res": grid_res,
                "n": grid_n,
                "occ_idx": sorted(occ_set),
            },
        }
        try:
            self._udp_sensor_sock.sendto(
                json.dumps(pkt, separators=(",", ":"), ensure_ascii=True).encode("ascii"),
                (self.udp_host, self.udp_sensor_port),
            )
        except OSError:
            pass

    def _step_npcs(self, dt: float) -> None:
        assert self.data is not None
        now = time.monotonic()
        rx, ry = float(self.data.qpos[0]), float(self.data.qpos[1])

        # 1. Articulated humans
        for name, st in self.articulated_humans.items():
            cur_x = float(self.data.qpos[st["qadr_x"]])
            cur_y = float(self.data.qpos[st["qadr_y"]])
            if st.get("target_xy") is None:
                st["target_xy"] = [cur_x, cur_y]
            tx_k, ty_k = float(st["target_xy"][0]), float(st["target_xy"][1])
            moving = False

            wps = st.get("waypoints") or []
            if self.npc_walk_enabled and len(wps) >= 1 and now >= st["pause_until"]:
                idx = int(st.get("idx", 0)) % len(wps)
                tx, ty = wps[idx]
                dx, dy = tx - tx_k, ty - ty_k
                dist = math.hypot(dx, dy)
                if dist < 0.12:
                    if len(wps) >= 2:
                        st["idx"] = (idx + 1) % len(wps)
                        st["pause_until"] = now + 2.0
                    else:
                        st["target_xy"] = [tx, ty]
                        st["waypoints"] = []
                    self.data.ctrl[st["act_x"]] = float(st["target_xy"][0])
                    self.data.ctrl[st["act_y"]] = float(st["target_xy"][1])
                else:
                    step_d = min(dist, st["speed"] * dt)
                    vx_des = (dx / dist) * st["speed"]
                    vy_des = (dy / dist) * st["speed"]
                    nx_k = tx_k + (dx / dist) * step_d
                    ny_k = ty_k + (dy / dist) * step_d
                    # Avoid colliding directly into the robot (distractors only)
                    cur_d = math.hypot(cur_x - rx, cur_y - ry)
                    new_d = math.hypot(nx_k - rx, ny_k - ry)
                    if new_d < 0.65 and new_d <= cur_d and name != "human_owner":
                        if cur_d > 1e-4:
                            ux, uy = (cur_x - rx) / cur_d, (cur_y - ry) / cur_d
                            vx_des = (ux * 0.5 - uy * 0.85) * st["speed"]
                            vy_des = (uy * 0.5 + ux * 0.85) * st["speed"]
                            nx_k = tx_k + vx_des * dt
                            ny_k = ty_k + vy_des * dt
                    st["target_xy"] = [nx_k, ny_k]
                    # Feedforward compensates (damping=180 + kv=260) / kp=2200 = 0.20 s
                    self.data.ctrl[st["act_x"]] = nx_k + vx_des * 0.20
                    self.data.ctrl[st["act_y"]] = ny_k + vy_des * 0.20
                    yaw = math.atan2(dy, dx)
                    st["yaw"] = yaw
                    self.data.ctrl[st["act_yaw"]] = yaw
                    st["gait_phase"] += st["speed"] * dt * 5.2
                    moving = True
            else:
                self.data.ctrl[st["act_x"]] = tx_k
                self.data.ctrl[st["act_y"]] = ty_k

            preset = list(HUMAN_GESTURE_PRESETS.get(st["gesture"], HUMAN_GESTURE_PRESETS["idle"]))
            if moving:
                swing = 0.28 * math.sin(st["gait_phase"])
                preset[7] = swing
                preset[8] = -swing
                if st["gesture"] == "idle":
                    preset[1] = -0.22 * swing
                    preset[4] = 0.22 * swing
            for idx_j, val in enumerate(preset):
                aid = st["pose_act_ids"][idx_j]
                if aid >= 0:
                    self.data.ctrl[aid] = val

        # 2. Legacy mocap NPCs
        if not self.npc_walk_enabled:
            return
        for name, st in self.npc_state.items():
            wps = st["waypoints"]
            if len(wps) < 2 or now < st["pause_until"]:
                continue
            mid = st["mocap_id"]
            cur = self.data.mocap_pos[mid][:2]
            tx, ty = wps[st["idx"]]
            dx, dy = tx - float(cur[0]), ty - float(cur[1])
            dist = math.hypot(dx, dy)
            if dist < 0.12:
                st["idx"] = (st["idx"] + 1) % len(wps)
                st["pause_until"] = now + 2.5
                continue
            # Do not walk into the robot; yield aside if blocking within 0.65 m
            step_d = min(dist, st["speed"] * dt)
            nx = float(cur[0]) + (dx / dist) * step_d
            ny = float(cur[1]) + (dy / dist) * step_d
            cur_d = math.hypot(float(cur[0]) - rx, float(cur[1]) - ry)
            new_d = math.hypot(nx - rx, ny - ry)
            if new_d < 0.70 and new_d <= cur_d:
                if cur_d > 1e-4:
                    ux, uy = (float(cur[0]) - rx) / cur_d, (float(cur[1]) - ry) / cur_d
                    self.data.mocap_pos[mid][0] = float(cur[0]) + (ux * 0.6 - uy * 0.8) * st["speed"] * dt
                    self.data.mocap_pos[mid][1] = float(cur[1]) + (uy * 0.6 + ux * 0.8) * st["speed"] * dt
                continue
            self.data.mocap_pos[mid][0] = nx
            self.data.mocap_pos[mid][1] = ny
            yaw = math.atan2(dy, dx)
            st["yaw"] = yaw
            self.data.mocap_quat[mid] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]

    def _step_base(self, dt: float) -> None:
        assert self.data is not None
        if self.estop:
            return
        rx, ry, ryaw = float(self.data.qpos[0]), float(self.data.qpos[1]), float(self.data.qpos[2])

        # Priority 1: move_base_relative
        if self.rel_move_target is not None:
            tx, ty, tyaw, deadline = self.rel_move_target
            dx, dy = tx - rx, ty - ry
            dist = math.hypot(dx, dy)
            dyaw = wrap_angle(tyaw - ryaw)
            now_mono = time.monotonic()
            if self.rel_move_progress is not None:
                best_dist = float(self.rel_move_progress["best_dist"])
                best_dyaw = float(self.rel_move_progress["best_dyaw"])
                made_progress = False
                if dist > 0.05:
                    if dist <= best_dist - 0.015:
                        self.rel_move_progress["best_dist"] = dist
                        made_progress = True
                else:
                    if abs(dyaw) <= best_dyaw - 0.03:
                        self.rel_move_progress["best_dyaw"] = abs(dyaw)
                        made_progress = True
                if made_progress:
                    self.rel_move_progress["last_progress_t"] = now_mono
                else:
                    stall_s = now_mono - float(self.rel_move_progress["last_progress_t"])
                    has_contact = self._base_has_obstacle_contact()
                    stall_limit = 0.85 if has_contact else 1.40
                    if stall_s >= stall_limit and (dist > 0.05 or abs(dyaw) > 0.06):
                        self.data.ctrl[0:3] = self.data.qpos[0:3]
                        if self.rel_move_cmd:
                            self.rel_move_cmd.result = {
                                "status": "failed",
                                "failure_code": "blocked",
                                "blocked": True,
                                "actual_pose": [round(rx, 3), round(ry, 3), round(math.degrees(wrap_angle(ryaw)), 1)],
                                "detail": "move_base_relative blocked by obstacle/table; use move_arm_eef directly or strafe/back up",
                            }
                            self.rel_move_cmd.event.set()
                        self.rel_move_target = None
                        self.rel_move_cmd = None
                        self.rel_move_progress = None
                        self.nav_status = "IDLE"
                        return
            if now_mono > deadline:
                self.data.ctrl[0:3] = self.data.qpos[0:3]
                if self.rel_move_cmd:
                    self.rel_move_cmd.result = {
                        "status": "failed",
                        "failure_code": "timeout",
                        "actual_pose": [round(rx, 3), round(ry, 3), round(math.degrees(wrap_angle(ryaw)), 1)],
                    }
                    self.rel_move_cmd.event.set()
                self.rel_move_target = None
                self.rel_move_cmd = None
                self.rel_move_progress = None
                self.nav_status = "IDLE"
                return
            if dist < 0.025 and abs(dyaw) < 0.04:
                self.data.ctrl[0:3] = [tx, ty, ryaw + dyaw]
                if self.rel_move_cmd:
                    self.rel_move_cmd.result = {
                        "status": "succeeded",
                        "blocked": False,
                        "actual_pose": [round(rx, 3), round(ry, 3), round(math.degrees(wrap_angle(ryaw)), 1)],
                    }
                    self.rel_move_cmd.event.set()
                self.rel_move_target = None
                self.rel_move_cmd = None
                self.rel_move_progress = None
                self.nav_status = "IDLE"
                return
            v = 0.35
            w = 0.9
            lead_v = min(dist, v * dt + 0.25 * v)
            lead_w = min(abs(dyaw), w * dt + 0.26 * w)
            nx = rx + (dx / (dist + 1e-9)) * lead_v
            ny = ry + (dy / (dist + 1e-9)) * lead_v
            self.data.ctrl[0] = nx
            self.data.ctrl[1] = ny
            self.data.ctrl[2] = ryaw + math.copysign(lead_w, dyaw)
            return

        # Priority 2: A* Navigation
        if self.nav_path:
            wx, wy = self.nav_path[0]
            dx, dy = wx - rx, wy - ry
            dist = math.hypot(dx, dy)
            if dist < (0.18 if len(self.nav_path) > 1 else 0.08):
                self.nav_path.pop(0)
                if not self.nav_path:
                    # Final yaw align
                    if self.nav_goal is not None:
                        dyaw = wrap_angle(self.nav_goal["yaw"] - ryaw)
                        if abs(dyaw) > 0.08:
                            self.nav_status = "ALIGNING"
                            self.data.ctrl[0] = rx
                            self.data.ctrl[1] = ry
                            w_align = 1.2
                            lead_w = min(abs(dyaw), w_align * dt + 0.26 * w_align)
                            self.data.ctrl[2] = ryaw + math.copysign(lead_w, dyaw)
                            return
                    self.nav_status = "ARRIVED"
                    self.data.ctrl[0:3] = self.data.qpos[0:3]
                    return
                wx, wy = self.nav_path[0]
                dx, dy = wx - rx, wy - ry
                dist = math.hypot(dx, dy)
            desired_yaw = math.atan2(dy, dx)
            dyaw = wrap_angle(desired_yaw - ryaw)
            v = self.nav_speed if not self.precision_mode else 0.35
            if abs(dyaw) > 0.7:
                v *= 0.25
            w_nav = 1.4
            lead_v = min(dist, v * dt + 0.25 * v)
            lead_w = min(abs(dyaw), w_nav * dt + 0.26 * w_nav)
            self.data.ctrl[0] = rx + (dx / (dist + 1e-9)) * lead_v
            self.data.ctrl[1] = ry + (dy / (dist + 1e-9)) * lead_v
            self.data.ctrl[2] = ryaw + math.copysign(lead_w, dyaw)
            return
        elif self.nav_status == "ALIGNING" and self.nav_goal is not None:
            dyaw = wrap_angle(self.nav_goal["yaw"] - ryaw)
            if abs(dyaw) <= 0.08:
                self.nav_status = "ARRIVED"
                self.data.ctrl[0:3] = self.data.qpos[0:3]
            else:
                w_align = 1.2
                lead_w = min(abs(dyaw), w_align * dt + 0.26 * w_align)
                self.data.ctrl[2] = ryaw + math.copysign(lead_w, dyaw)
            return

        # Priority 3: Real-Follow UDP 9998 16-byte <fff?3x velocity drive (when not preempted by NAV lease)
        if self.real_follow_bridge:
            if (
                self._udp_cmd_last_t > 0.0
                and (time.monotonic() - self._udp_cmd_last_t) <= 0.35
                and self.lease_file.current_owner() != "NAV"
            ):
                raw_vx, raw_vy, raw_wz = self._udp_cmd_vel
                vx_b = self._sanitize_udp_vel(raw_vx, 1.5)
                vy_b = self._sanitize_udp_vel(raw_vy, 1.2)
                wz_b = self._sanitize_udp_vel(raw_wz, 3.0)
                c_y, s_y = math.cos(ryaw), math.sin(ryaw)
                vx_w = c_y * vx_b - s_y * vy_b
                vy_w = s_y * vx_b + c_y * vy_b
                nx = rx + vx_w * (dt + 0.25)
                ny = ry + vy_w * (dt + 0.25)
                nw = ryaw + wz_b * (dt + 0.261)
                if math.isfinite(nx) and math.isfinite(ny) and math.isfinite(nw):
                    self.data.ctrl[0] = nx
                    self.data.ctrl[1] = ny
                    self.data.ctrl[2] = nw
                else:
                    self.data.ctrl[0:3] = self.data.qpos[0:3]
            else:
                self.data.ctrl[0:3] = self.data.qpos[0:3]
            return

        # Priority 4: Legacy standalone UWB+Visual Follow mock
        owner_xy = self._human_world_xy("human_owner")
        if self.follow_active and owner_xy is not None:
            ox, oy = owner_xy
            dx, dy = ox - rx, oy - ry
            dist = math.hypot(dx, dy)
            desired = float(self.follow_cfg.get("desired_dist_m", 1.35))
            desired_yaw = math.atan2(dy, dx)
            dyaw = wrap_angle(desired_yaw - ryaw)
            w_fol = 1.3
            lead_w = min(abs(dyaw), w_fol * dt + 0.26 * w_fol)
            self.data.ctrl[2] = ryaw + math.copysign(lead_w, dyaw)
            if dist > desired + 0.15 and not self.follow_cfg.get("dry_run", False):
                vmax = float(self.follow_cfg.get("max_vx", 0.65))
                lead_v = min(dist - desired, vmax * dt + 0.25 * vmax)
                self.data.ctrl[0] = rx + (dx / (dist + 1e-9)) * lead_v
                self.data.ctrl[1] = ry + (dy / (dist + 1e-9)) * lead_v

    def _detect_grasped_prop(self, data: Any = None) -> tuple[bool, str | None, float]:
        assert self.model is not None and self.data is not None
        d = self.data if data is None else data
        actual_width_mm = float((d.qpos[9] + d.qpos[10]) * 1000.0)
        target_width_mm = float(self.gripper_target_half_m * 2000.0)
        finger_bodies = {
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "arm_finger_a"),
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "arm_finger_b"),
        }
        gbase_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "piperx_gripper_base")

        def _is_free_prop(body_id: int) -> bool:
            if body_id <= 0 or int(self.model.body_jntnum[body_id]) <= 0:
                return False
            jadr = int(self.model.body_jntadr[body_id])
            return int(self.model.jnt_type[jadr]) == int(mujoco.mjtJoint.mjJNT_FREE)

        touched: dict[str, set[int]] = {}
        palm_touched: set[str] = set()
        for i in range(d.ncon):
            con = d.contact[i]
            b1 = int(self.model.geom_bodyid[con.geom1])
            b2 = int(self.model.geom_bodyid[con.geom2])
            if b1 in finger_bodies and _is_free_prop(b2):
                touched.setdefault(self.model.body(b2).name, set()).add(b1)
            elif b2 in finger_bodies and _is_free_prop(b1):
                touched.setdefault(self.model.body(b1).name, set()).add(b2)
            elif b1 == gbase_id and _is_free_prop(b2):
                palm_touched.add(self.model.body(b2).name)
            elif b2 == gbase_id and _is_free_prop(b1):
                palm_touched.add(self.model.body(b1).name)

        for name, fingers in touched.items():
            if len(fingers) >= 2 or (len(fingers) >= 1 and actual_width_mm > 12.0 and target_width_mm < actual_width_mm - 5.0):
                return True, name, actual_width_mm
        if target_width_mm + 6.0 < actual_width_mm:
            if touched:
                return True, next(iter(touched.keys())), actual_width_mm
            if palm_touched:
                return True, next(iter(palm_touched)), actual_width_mm
            sid_tcp = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_tcp")
            tcp = d.site_xpos[sid_tcp]
            for j in range(self.model.njnt):
                if self.model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
                    continue
                bid = int(self.model.jnt_bodyid[j])
                if float(np.linalg.norm(d.xpos[bid] - tcp)) < 0.085:
                    return True, self.model.body(bid).name, actual_width_mm
        return False, None, actual_width_mm

    def _step_arm(self, dt: float) -> None:
        assert self.model is not None and self.data is not None
        if self.estop:
            return

        # 1. Step active arm joint trajectory
        if self.arm_traj:
            q_next = self.arm_traj.pop(0)
            self.data.ctrl[3:9] = q_next
            if not self.arm_traj and self.arm_cmd_inflight is not None:
                sid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_tcp")
                tcp = self.data.site_xpos[sid]
                err_mm = 0.0
                if "_target_world" in self.arm_cmd_inflight.payload:
                    tgt = np.array(self.arm_cmd_inflight.payload["_target_world"])
                    err_mm = float(np.linalg.norm(tcp - tgt) * 1000.0)
                q_read = self.data.qpos[3:9] + self.joint_offsets_rad
                self.arm_cmd_inflight.result = {
                    "status": "succeeded",
                    "actual_joints_deg": [round(math.degrees(float(v)), 2) for v in q_read],
                    "actual_eef_world": [round(float(v), 4) for v in tcp],
                    "err_mm": round(err_mm, 1),
                }
                self.arm_cmd_inflight.event.set()
                self.arm_cmd_inflight = None
            return

        # 2. Step gripper settling
        if self.gripper_cmd_inflight is not None:
            cmd, done_t = self.gripper_cmd_inflight
            if time.monotonic() >= done_t:
                detected, body_name, width_mm = self._detect_grasped_prop()
                cmd.result = {
                    "status": "succeeded",
                    "actual_width_mm": round(width_mm, 1),
                    "object_detected": detected,
                    "grasped_body": body_name,
                }
                cmd.event.set()
                self.gripper_cmd_inflight = None
            return

        # 3. Step multi-stage macro pipeline
        if self.macro_steps:
            step_type, arg = self.macro_steps.pop(0)
            if step_type == "arm_q":
                q_tgt, spd = arg
                self._start_arm_joint_traj(q_tgt, spd, None)
            elif step_type in ("arm_eef_world", "basket_eef_world"):
                if len(arg) == 3:
                    target_w, spd, q_seed = arg
                else:
                    target_w, spd = arg
                    q_seed = None
                j2_cap = 1.85 if step_type == "basket_eef_world" else None
                q_sol, ik_err = self._solve_arm_ik_world(target_w, q_seed=q_seed, j2_max=j2_cap)
                if ik_err > 0.07:
                    self.macro_steps = []
                    self.macro_meta = {}
                    if self.macro_cmd_inflight:
                        self.macro_cmd_inflight.result = {
                            "status": "failed",
                            "failure_code": "unreachable",
                            "ik_err_mm": round(ik_err * 1000.0, 1),
                        }
                        self.macro_cmd_inflight.event.set()
                        self.macro_cmd_inflight = None
                    return
                self._start_arm_joint_traj(q_sol, spd, None)
            elif step_type == "grip":
                self.gripper_target_half_m = 0.5 * (float(arg) / 1000.0)
                self.data.ctrl[9] = self.gripper_target_half_m
                self.data.ctrl[10] = self.gripper_target_half_m
                # Insert a short pause by using dummy event
                self.gripper_cmd_inflight = (SimCommand("noop"), time.monotonic() + 0.45)
        elif self.macro_cmd_inflight is not None:
            detected, body_name, width_mm = self._detect_grasped_prop()
            q_read = self.data.qpos[3:9] + self.joint_offsets_rad
            meta = dict(self.macro_meta)
            self.macro_meta = {}
            mkind = meta.get("kind", "")
            base_res: dict[str, Any] = {
                "status": "succeeded",
                "actual_width_mm": round(width_mm, 1),
                "object_detected": detected,
                "grasped_body": body_name,
                "actual_joints_deg": [round(math.degrees(float(v)), 2) for v in q_read],
            }
            if mkind == "pick_at_3d":
                if not detected:
                    base_res["status"] = "failed"
                    base_res["failure_code"] = "empty_grasp"
                    base_res["detail"] = "pick_at_3d completed but gripper closed empty (object_detected=False)"
            elif mkind == "place_in_basket":
                held_body = meta.get("held_body")
                in_basket = self._find_prop_in_basket()
                if detected:
                    base_res["status"] = "failed"
                    base_res["failure_code"] = "drop_failed"
                    base_res["placed"] = False
                    base_res["released"] = False
                    base_res["detail"] = "place_in_basket failed: object still held in gripper"
                elif in_basket is None and held_body:
                    base_res["status"] = "failed"
                    base_res["failure_code"] = "drop_failed"
                    base_res["placed"] = False
                    base_res["released"] = True
                    base_res["detail"] = f"place_in_basket released {held_body} but object did not land inside basket"
                else:
                    base_res["placed"] = True
                    base_res["released"] = True
                    base_res["placed_body"] = (in_basket[0] if in_basket else held_body)
            elif mkind == "retrieve_from_basket":
                if not detected and not bool(meta.get("retried", False)):
                    # Basket-specific top-down macro missed the prop (e.g. banana wedged near the
                    # rim/at an awkward yaw). Fall back once to a direct pick_at_3d-style macro
                    # aimed at the snapped prop centre, keeping the same pending command.
                    prop_info = self._find_prop_in_basket()
                    if prop_info is not None:
                        _bname, ppos = prop_info
                        w_xyz = self._snap_pick_target_to_prop(ppos)
                        f_pre = w_xyz + np.array([0.0, 0.0, 0.13])
                        f_grasp = w_xyz + np.array([0.0, 0.0, -0.010 if 0.515 <= float(w_xyz[2]) <= 0.555 else 0.005])
                        if 0.505 <= float(w_xyz[2]) <= 0.555:
                            f_grasp[2] = max(0.520, float(f_grasp[2]))
                        f_lift = w_xyz + np.array([0.0, 0.0, 0.18])
                        self.macro_steps = [
                            ("grip", 86.0),
                            ("arm_eef_world", (f_pre, 0.40)),
                            ("arm_eef_world", (f_grasp, 0.25)),
                            ("grip", 4.0),
                            ("arm_eef_world", (f_lift, 0.22)),
                        ]
                        self.macro_meta = {"kind": "retrieve_fallback", "retried": True}
                        return
                if not detected:
                    base_res["status"] = "failed"
                    base_res["failure_code"] = "empty_grasp"
                    base_res["retrieved"] = False
                    base_res["detail"] = "retrieve_from_basket failed: gripper did not grasp item from basket"
                else:
                    base_res["retrieved"] = True
            elif mkind == "retrieve_fallback":
                if not detected:
                    base_res["status"] = "failed"
                    base_res["failure_code"] = "empty_grasp"
                    base_res["retrieved"] = False
                    base_res["detail"] = "retrieve_from_basket fallback pick also closed empty"
                else:
                    base_res["retrieved"] = True
            self.macro_cmd_inflight.result = base_res
            self.macro_cmd_inflight.event.set()
            self.macro_cmd_inflight = None

    def _cam_extrinsics_cv(self, cam_name: str, width: int, height: int) -> dict[str, Any]:
        assert self.model is not None and self.data is not None
        cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        pos = self.data.cam_xpos[cid].copy()
        rot_mj = self.data.cam_xmat[cid].reshape(3, 3)
        rot_cv = rot_mj @ MJ_TO_CV_ROT
        fovy = float(self.model.cam_fovy[cid])
        fx, fy, cx, cy = camera_intrinsics_from_fovy(fovy, width, height)
        return {
            "pos_world": pos.tolist(),
            "rot_world_from_cv": rot_cv.tolist(),
            "fx": fx, "fy": fy, "cx": cx, "cy": cy, "width": width, "height": height,
        }

    def _update_cached_states(self) -> None:
        assert self.model is not None and self.data is not None
        now = time.time()
        rx, ry, ryaw = float(self.data.qpos[0]), float(self.data.qpos[1]), wrap_angle(float(self.data.qpos[2]))
        dist_goal = 0.0
        if self.nav_goal is not None:
            dist_goal = math.hypot(self.nav_goal["x"] - rx, self.nav_goal["y"] - ry)

        hmi_snap = {
            "type": "state_snapshot",
            "pose": {"x": round(rx, 4), "y": round(ry, 4), "yaw": round(ryaw, 4), "t": now},
            "floor_id": self.floor_id,
            "floors": self.floors,
            "points": self.points_by_floor[self.floor_id],
            "goal": self.nav_goal,
            "status": self.nav_status,
            "dist": round(dist_goal, 3),
            "estop": self.estop,
            "precision_mode": self.precision_mode,
            "reloc_msg": "sim_ready",
        }

        owner_xy = None
        uwb_dist = 0.0
        uwb_bearing_deg = 0.0
        own_xy = self._human_world_xy("human_owner")
        if own_xy is not None:
            ox, oy = own_xy
            owner_xy = [round(ox, 3), round(oy, 3)]
            uwb_dist = math.hypot(ox - rx, oy - ry)
            uwb_bearing_deg = math.degrees(wrap_angle(math.atan2(oy - ry, ox - rx) - ryaw))

        follow_snap = {
            "active": self.follow_active,
            "dry_run": bool(self.follow_cfg.get("dry_run", False)),
            "estopped": self.estop,
            "robot_mode": "FOLLOW" if self.follow_active else "IDLE",
            "fsm_state": "COUPLED_FOLLOW" if self.follow_active else "STANDBY",
            "owner_locked": owner_xy is not None,
            "owner_xy": owner_xy,
            "robot_pose": [round(rx, 3), round(ry, 3), round(ryaw, 3)],
            "uwb_dist_m": round(uwb_dist, 3),
            "uwb_bearing_deg": round(uwb_bearing_deg, 1),
            "camera_active": True,
            "mv_config": dict(self.follow_cfg),
        }

        sid_tcp = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_tcp")
        bid_arm = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "arm_link00")
        bid_base = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "robot_base")
        tcp_world = self.data.site_xpos[sid_tcp].copy()
        arm_pos = self.data.xpos[bid_arm].copy()
        arm_rot = self.data.xmat[bid_arm].reshape(3, 3)
        tcp_arm = arm_rot.T @ (tcp_world - arm_pos)
        detected, grasped_body, width_mm = self._detect_grasped_prop()

        q_read = self.data.qpos[3:9] + self.joint_offsets_rad
        arm_snap = {
            "floor_id": self.floor_id,
            "estop": self.estop,
            "joints_rad": [round(float(v), 4) for v in q_read],
            "joints_deg": [round(math.degrees(float(v)), 2) for v in q_read],
            "gripper_width_mm": round(width_mm, 1),
            "object_detected": detected,
            "grasped_body": grasped_body,
            "tcp_world": [round(float(v), 4) for v in tcp_world],
            "tcp_arm_base": [round(float(v), 4) for v in tcp_arm],
            "arm_base_pose": {"pos_world": arm_pos.tolist(), "rot_world": arm_rot.tolist()},
            "robot_base_pose": {
                "pos_world": self.data.xpos[bid_base].tolist(),
                "rot_world": self.data.xmat[bid_base].reshape(3, 3).tolist(),
            },
            "cameras": {
                "head": self._cam_extrinsics_cv("head_rgbd", self.head_w, self.head_h),
                "wrist": self._cam_extrinsics_cv("wrist_rgbd", self.wrist_w, self.wrist_h),
            },
            "reachability_mask": dict(self.reachability_mask),
            "calibration": {
                "reachability_mask": dict(self.reachability_mask),
                "max_reach_m": self.max_reach_m,
                "gripper_range_mm": [self.gripper_min_mm, self.gripper_max_mm],
            },
            "timestamp": now,
        }

        with self.state_lock:
            self.cached_hmi_state = hmi_snap
            self.cached_follow_state = follow_snap
            self.cached_arm_state = arm_snap

    def _render_and_publish_frames(self) -> None:
        assert self.model is not None and self.data is not None and self.renderer is not None
        assert self.wrist_renderer is not None and self.chase_renderer is not None
        now = time.time()

        def render_rgbd(cam_name: str, writer: ShmRGBDWriter, ren: mujoco.Renderer, width: int, height: int) -> np.ndarray:
            assert self.model is not None and self.data is not None
            ren.disable_depth_rendering()
            ren.update_scene(self.data, camera=cam_name)
            rgb = ren.render().copy()
            ren.enable_depth_rendering()
            ren.update_scene(self.data, camera=cam_name)
            depth_m = ren.render()
            ren.disable_depth_rendering()
            depth_mm = np.clip(depth_m * 1000.0, 0.0, 65535.0).astype(np.uint16)
            cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
            fx, fy, cx, cy = camera_intrinsics_from_fovy(float(self.model.cam_fovy[cid]), width, height)
            writer.write(rgb, depth_mm, fx, fy, cx, cy, wall_t=now)
            return rgb

        head_rgb = render_rgbd("head_rgbd", self.head_writer, self.renderer, self.head_w, self.head_h)
        wrist_rgb = render_rgbd("wrist_rgbd", self.wrist_writer, self.wrist_renderer, self.wrist_w, self.wrist_h)

        self.chase_renderer.disable_depth_rendering()
        self.chase_renderer.update_scene(self.data, camera="chase_cam")
        chase_rgb = self.chase_renderer.render().copy()

        # Owner first-person view (eye height ~1.62 m, looking slightly down along owner yaw)
        own = self.owner_pose()
        if own is not None:
            oyaw = math.radians(float(own["yaw_deg"]))
            ofx, ofy = math.cos(oyaw), math.sin(oyaw)
            # Place the lens ~0.30 m in front of the face so the head/eyes mesh does not occlude the view.
            cam_x, cam_y = float(own["x"]) + ofx * 0.30, float(own["y"]) + ofy * 0.30
            owner_cam = mujoco.MjvCamera()
            owner_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            owner_cam.lookat[:] = [cam_x + ofx * 2.0, cam_y + ofy * 2.0, 1.48]
            owner_cam.distance = 2.0
            owner_cam.azimuth = float(own["yaw_deg"])
            owner_cam.elevation = -4.0
            self.chase_renderer.update_scene(self.data, camera=owner_cam)
            owner_rgb = self.chase_renderer.render().copy()
        else:
            owner_rgb = np.zeros((480, 640, 3), dtype=np.uint8)

        # Render live 2D SLAM minimap with robot pose, trail, path, and NPCs
        minimap_bgr = self._render_minimap()

        _, j_chase = cv2.imencode(".jpg", cv2.cvtColor(chase_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        _, j_owner = cv2.imencode(".jpg", cv2.cvtColor(owner_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        _, j_head = cv2.imencode(".jpg", cv2.cvtColor(head_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        _, j_wrist = cv2.imencode(".jpg", cv2.cvtColor(wrist_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        _, j_map = cv2.imencode(".jpg", minimap_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        with self.state_lock:
            self.cached_jpegs = {
                "chase": j_chase.tobytes(),
                "owner": j_owner.tobytes(),
                "head": j_head.tobytes(),
                "wrist": j_wrist.tobytes(),
                "map": j_map.tobytes(),
            }

    def _render_minimap(self) -> np.ndarray:
        assert self.data is not None
        rx, ry, ryaw = float(self.data.qpos[0]), float(self.data.qpos[1]), float(self.data.qpos[2])
        use_slam = (
            self.scene_xml_override is None or self.scene_xml_override.name == "stroll_floor1_hybrid.xml"
        ) and (SLAM_DIR / self.floor_id / "map.png").is_file()

        if not use_slam:
            out = np.full((480, 640, 3), 24, dtype=np.uint8)
            cx_px, cy_px, ppm = 240, 240, 26.0

            def sw2p(x: float, y: float) -> tuple[int, int]:
                return (
                    int(np.clip(round(cx_px + x * ppm), 0, 639)),
                    int(np.clip(round(cy_px - y * ppm), 0, 479)),
                )

            c_r, s_r = math.cos(ryaw), math.sin(ryaw)
            for bx, by in self._last_lidar_occ_pts_body:
                wx = rx + c_r * bx - s_r * by
                wy = ry + s_r * bx + c_r * by
                px, py = sw2p(wx, wy)
                cv2.circle(out, (px, py), 2, (160, 175, 200), -1)

            if len(self.robot_trail) >= 2:
                tpts = np.array([sw2p(x, y) for x, y in self.robot_trail], dtype=np.int32)
                cv2.polylines(out, [tpts], False, (80, 220, 120), 2)

            for hname in self._all_human_names():
                hxy = self._human_world_xy(hname)
                if hxy is None:
                    continue
                px, py = sw2p(hxy[0], hxy[1])
                color = (40, 110, 250) if hname == "human_owner" else (210, 170, 70)
                cv2.circle(out, (px, py), 7, color, -1)

            rpx, rpy = sw2p(rx, ry)
            cv2.circle(out, (rpx, rpy), 8, (60, 255, 80), -1)
            ax, ay = sw2p(rx + 0.9 * math.cos(ryaw), ry + 0.9 * math.sin(ryaw))
            cv2.arrowedLine(out, (rpx, rpy), (ax, ay), (255, 255, 255), 2)
            cv2.putText(
                out,
                f"stroll_sim | pose=({rx:.2f}, {ry:.2f}) yaw={math.degrees(ryaw):.0f}d",
                (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (100, 255, 160),
                2,
            )
            return out

        meta = self.meta_by_floor[self.floor_id]
        raw = cv2.imread(str(SLAM_DIR / self.floor_id / "map.png"), cv2.IMREAD_UNCHANGED)
        h, w = raw.shape[:2]
        canvas = np.full((h, w, 3), 24, dtype=np.uint8)
        canvas[raw[:, :, 3] > 60] = (210, 150, 80)

        x0, y0, res = meta["x0"], meta["y0"], meta["resolution"]

        def w2p(x: float, y: float) -> tuple[int, int]:
            return int(np.clip(round((x - x0) / res), 0, w - 1)), int(np.clip(round(h - 1 - (y - y0) / res), 0, h - 1))

        for pt in self.points_by_floor[self.floor_id]:
            px, py = w2p(pt["x"], pt["y"])
            cv2.circle(canvas, (px, py), 4, (80, 220, 255), -1)

        if len(self.robot_trail) >= 2:
            tpts = np.array([w2p(x, y) for x, y in self.robot_trail], dtype=np.int32)
            cv2.polylines(canvas, [tpts], False, (80, 220, 120), 2)

        if self.nav_path:
            ppts = np.array([w2p(x, y) for x, y in self.nav_path], dtype=np.int32)
            cv2.polylines(canvas, [ppts], False, (0, 215, 255), 2)

        for name in self._all_human_names():
            hxy = self._human_world_xy(name)
            if hxy is None:
                continue
            px, py = w2p(hxy[0], hxy[1])
            color = (40, 110, 250) if name == "human_owner" else (180, 160, 80)
            cv2.circle(canvas, (px, py), 6, color, -1)

        rpx, rpy = w2p(rx, ry)
        cv2.circle(canvas, (rpx, rpy), 7, (60, 255, 80), -1)
        ax, ay = w2p(rx + 0.9 * math.cos(ryaw), ry + 0.9 * math.sin(ryaw))
        cv2.arrowedLine(canvas, (rpx, rpy), (ax, ay), (255, 255, 255), 2)

        # Fit cleanly to 640x480
        scale = min(640.0 / w, 480.0 / h)
        nw, nh = int(w * scale), int(h * scale)
        resized = cv2.resize(canvas, (nw, nh), interpolation=cv2.INTER_AREA)
        out = np.full((480, 640, 3), 18, dtype=np.uint8)
        ox, oy = (640 - nw) // 2, (480 - nh) // 2
        out[oy : oy + nh, ox : ox + nw] = resized
        cv2.putText(out, f"{self.floor_id} | {self.nav_status} | ({rx:.2f}, {ry:.2f})", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 160), 2)
        return out


# ---------------- HTTP Servers (Follow :8090, Arm :8091, Web Dashboard :8088) ----------------

def _json_reply(handler: BaseHTTPRequestHandler, data: dict[str, Any], code: int = 200) -> None:
    body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _reject_nan_constant(val: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {val}")


def _read_json_body(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    raw_len = handler.headers.get("Content-Length", "0")
    try:
        length = int(raw_len)
    except ValueError as exc:
        raise ValueError(f"Invalid Content-Length: {raw_len!r}") from exc
    if length <= 0:
        return {}
    raw = handler.rfile.read(length)
    if not raw:
        return {}
    parsed = json.loads(raw.decode("utf-8"), parse_constant=_reject_nan_constant)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")
    return parsed


def start_follow_http(sim: As2MuJoCoSimulator, host: str, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path.startswith("/follow/status"):
                with sim.state_lock:
                    _json_reply(self, dict(sim.cached_follow_state))
            else:
                _json_reply(self, {"error": "not_found"}, 404)

        def do_POST(self) -> None:
            try:
                body = _read_json_body(self)
            except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
                _json_reply(
                    self,
                    {"status": "failed", "failure_code": "invalid_params", "error": "invalid_json", "detail": str(exc)},
                    400,
                )
                return
            mapping = {
                "/follow/start": "follow_start",
                "/follow/stop": "follow_stop",
                "/follow/estop": "estop",
                "/follow/clear_estop": "clear_estop",
                "/follow/config": "follow_config",
            }
            kind = mapping.get(self.path.split("?")[0])
            if not kind:
                _json_reply(self, {"error": "not_found"}, 404)
                return
            _json_reply(self, sim.submit(kind, body))

    srv = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True, name="sim-follow-http").start()
    return srv


def start_arm_http(sim: As2MuJoCoSimulator, host: str, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            p = self.path.split("?")[0]
            if p == "/arm/state":
                with sim.state_lock:
                    _json_reply(self, dict(sim.cached_arm_state))
            elif p == "/sim/udp9998_stats":
                _json_reply(self, sim.get_udp9998_stats())
            elif p == "/sim/keypoints":
                _json_reply(self, sim.get_visible_keypoints())
            else:
                _json_reply(self, {"error": "not_found"}, 404)

        def do_POST(self) -> None:
            try:
                body = _read_json_body(self)
                raw_to = body.get("timeout_s", 25.0)
                if isinstance(raw_to, bool):
                    raise ValueError("timeout_s must be a positive finite number")
                timeout_s = float(raw_to)
                if not math.isfinite(timeout_s) or timeout_s <= 0.0:
                    raise ValueError("timeout_s must be a positive finite number")
            except (json.JSONDecodeError, UnicodeDecodeError, TypeError, ValueError) as exc:
                _json_reply(
                    self,
                    {"status": "failed", "failure_code": "invalid_params", "error": "invalid_json", "detail": str(exc)},
                    400,
                )
                return
            mapping = {
                "/arm/move_eef": "move_arm_eef",
                "/arm/move_joints": "move_arm_joints",
                "/arm/set_gripper": "set_gripper",
                "/arm/move_base_relative": "move_base_relative",
                "/arm/sport_action": "sport_action",
                "/arm/return_obs": "return_obs",
                "/arm/inspect_basket": "inspect_basket",
                "/arm/place_in_basket": "place_in_basket",
                "/arm/retrieve_from_basket": "retrieve_from_basket",
                "/arm/pick_at_3d": "pick_at_3d",
                "/arm/press_elevator": "press_elevator",
                "/arm/estop": "estop",
                "/arm/npc_control": "npc_control",
                "/sim/npc_pose": "sim_npc_pose",
                "/sim/robot_pose": "sim_robot_pose",
                "/sim/barrier_state": "sim_barrier_state",
            }
            kind = mapping.get(self.path.split("?")[0])
            if not kind:
                _json_reply(self, {"error": "not_found"}, 404)
                return
            _json_reply(self, sim.submit(kind, body, timeout=timeout_s))

    srv = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True, name="sim-arm-http").start()
    return srv


DASHBOARD_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>as2_mind MuJoCo Live Monitor</title>
<style>
body{margin:0;background:#111419;color:#e6edf3;font-family:system-ui,sans-serif;}
header{padding:10px 18px;background:#181d24;display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #2b323c;gap:16px;flex-wrap:wrap;}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;padding:10px;max-width:1360px;margin:auto;}
.card{background:#181d24;border:1px solid #2b323c;border-radius:8px;overflow:hidden;}
.card h3{margin:0;padding:8px 12px;font-size:13px;background:#1f2630;color:#9cc2ff;}
.card img{width:100%;display:block;background:#000;}
#status{font-family:monospace;font-size:13px;color:#7ee787;}
#hint{font-family:monospace;font-size:12px;color:#9aa7b8;padding:6px 18px 0;line-height:1.7;}
#hint b{color:#ffd166;}
</style></head>
<body>
<header><strong>Unitree As2 + PiPER X · MuJoCo SLAM Twin</strong><span id="status">connecting...</span></header>
<div id="hint">主人手动控制（点一下页面后按键）：<b>W</b> 前进 · <b>S</b> 后退(转身走) · <b>A</b> 左转 · <b>D</b> 右转 · <b>空格</b> 停 · <b>R</b> 回起始位 · <b>1</b> 指左 · <b>2</b> 指右 · <b>3</b> 看手机 · <b>4</b> 站立</div>
<div class="grid">
  <div class="card"><h3>3rd-Person Chase View</h3><img id="chase" src="/frame/chase.jpg"/></div>
  <div class="card"><h3>2D SLAM Map & Live Trajectory</h3><img id="map" src="/frame/map.jpg"/></div>
  <div class="card"><h3>Owner First-Person View (WASD 视角)</h3><img id="owner" src="/frame/owner.jpg"/></div>
  <div class="card"><h3>Head RealSense D455 (/dev/shm/as2_head_rgbd.bin)</h3><img id="head" src="/frame/head.jpg"/></div>
  <div class="card"><h3>Wrist RealSense D435i (/dev/shm/as2_wrist_rgbd.bin)</h3><img id="wrist" src="/frame/wrist.jpg"/></div>
</div>
<script>
let own = {x: 0, y: 0, yaw: 0};
let ownInit = null;
const held = new Set();
const gestureOf = {g1: 'pointing_left', g2: 'pointing_right', g3: 'looking_down_phone', g4: 'idle'};
const keyOf = (e) => {
  switch (e.code) {
    case 'KeyW': return 'w';
    case 'KeyA': return 'a';
    case 'KeyS': return 's';
    case 'KeyD': return 'd';
    case 'Space': return 'space';
    case 'KeyR': return 'r';
    case 'Digit1': return 'g1';
    case 'Digit2': return 'g2';
    case 'Digit3': return 'g3';
    case 'Digit4': return 'g4';
    default: return null;
  }
};
const post = (body) => fetch('/sim/npc_pose', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)}).then(r => r.json()).catch(() => null);
window.addEventListener('keydown', (e) => {
  const k = keyOf(e); if (!k) return; e.preventDefault();
  if (k === 'space') { held.clear(); post({name: 'human_owner', waypoints: [[own.x, own.y]]}); return; }
  if (k === 'r') { if (ownInit) post({name: 'human_owner', x: ownInit.x, y: ownInit.y, yaw_deg: ownInit.yaw_deg, gesture: 'idle', teleport: true}); held.clear(); return; }
  if (gestureOf[k]) { post({name: 'human_owner', gesture: gestureOf[k]}); return; }
  held.add(k);
});
window.addEventListener('keyup', (e) => { const k = keyOf(e); if (k) held.delete(k); });
window.addEventListener('blur', () => held.clear());
setInterval(() => {
  const t = Date.now();
  for (const k of ['chase', 'map', 'owner', 'head', 'wrist']) document.getElementById(k).src = '/frame/' + k + '.jpg?t=' + t;
  fetch('/status').then(r => r.json()).then(d => {
    if (d.owner) {
      own = {x: d.owner.x, y: d.owner.y, yaw: (d.owner.yaw_deg || 0) * Math.PI / 180};
      if (!ownInit) ownInit = {x: d.owner.x, y: d.owner.y, yaw_deg: d.owner.yaw_deg || 0};
    }
    const ow = d.owner ? ` | Owner: (${d.owner.x.toFixed(2)}, ${d.owner.y.toFixed(2)}) ${d.owner.yaw_deg.toFixed(0)}deg` : '';
    document.getElementById('status').textContent =
      `Floor: ${d.hmi.floor_id} | Nav: ${d.hmi.status} | Robot: (${d.hmi.pose.x.toFixed(2)}, ${d.hmi.pose.y.toFixed(2)})${ow} | Gripper: ${d.arm.gripper_width_mm}mm | Estop: ${d.hmi.estop}`;
  }).catch(() => {});
}, 250);
setInterval(() => {
  if (!ownInit || !held.size) return;
  const turn = 26 * Math.PI / 180;
  const yaw = own.yaw + (held.has('a') ? turn : 0) - (held.has('d') ? turn : 0);
  const fwd = (held.has('w') ? 1 : 0) - (held.has('s') ? 1 : 0);
  if (fwd !== 0) {
    const tx = own.x + Math.cos(yaw) * 0.5 * fwd;
    const ty = own.y + Math.sin(yaw) * 0.5 * fwd;
    post({name: 'human_owner', waypoints: [[tx, ty]], yaw_deg: yaw * 180 / Math.PI, speed: 0.66});
  } else {
    post({name: 'human_owner', yaw_deg: yaw * 180 / Math.PI});
  }
}, 140);
</script></body></html>"""


def start_web_dashboard(sim: As2MuJoCoSimulator, host: str, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            p = self.path.split("?")[0]
            if p == "/" or p == "/index.html":
                rendered_html = (
                    DASHBOARD_HTML
                    .replace(DEFAULT_HEAD_SHM, html.escape(sim.head_shm_path))
                    .replace(DEFAULT_WRIST_SHM, html.escape(sim.wrist_shm_path))
                )
                raw = rendered_html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif p == "/sim/udp9998_stats":
                _json_reply(self, sim.get_udp9998_stats())
            elif p == "/sim/keypoints":
                _json_reply(self, sim.get_visible_keypoints())
            elif p == "/status":
                with sim.state_lock:
                    _json_reply(
                        self,
                        {
                            "hmi": sim.cached_hmi_state,
                            "arm": sim.cached_arm_state,
                            "follow": sim.cached_follow_state,
                            "owner": sim.owner_pose(),
                            "shm": {"head": sim.head_shm_path, "wrist": sim.wrist_shm_path},
                        },
                    )
            elif p.startswith("/frame/") and p.endswith(".jpg"):
                key = p[len("/frame/"):-4]
                with sim.state_lock:
                    jpg = sim.cached_jpegs.get(key)
                if not jpg:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            try:
                body = _read_json_body(self)
            except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
                _json_reply(self, {"status": "failed", "error": str(exc)}, 400)
                return
            mapping = {
                "/sim/npc_pose": "sim_npc_pose",
                "/sim/robot_pose": "sim_robot_pose",
                "/sim/barrier_state": "sim_barrier_state",
            }
            kind = mapping.get(self.path.split("?")[0])
            if not kind:
                _json_reply(self, {"error": "not_found"}, 404)
                return
            _json_reply(self, sim.submit(kind, body))

    srv = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True, name="sim-web-dashboard").start()
    return srv


# ---------------- HMI Combined HTTP + WebSocket (:8080) ----------------

async def run_hmi_server(sim: As2MuJoCoSimulator, host: str, port: int, stop_async: asyncio.Event) -> None:
    async def process_http(connection: Any, request: Any) -> WSResponse | None:
        path = request.path.split("?")[0]
        if path == "/ws":
            return None  # Upgrade to WebSocket
        if path == "/map.png":
            data = (SLAM_DIR / sim.floor_id / "map.png").read_bytes()
            return WSResponse(HTTPStatus.OK, "OK", Headers([("Content-Type", "image/png")]), data)
        if path == "/map_meta.json":
            data = (SLAM_DIR / sim.floor_id / "map_meta.json").read_bytes()
            return WSResponse(HTTPStatus.OK, "OK", Headers([("Content-Type", "application/json")]), data)
        if path == "/state":
            with sim.state_lock:
                state = dict(sim.cached_hmi_state)
            state["shm"] = {"head": sim.head_shm_path, "wrist": sim.wrist_shm_path}
            body = json.dumps(state, ensure_ascii=False).encode("utf-8")
            return WSResponse(HTTPStatus.OK, "OK", Headers([("Content-Type", "application/json")]), body)
        return WSResponse(HTTPStatus.NOT_FOUND, "Not Found", Headers(), b"not found")

    async def ws_handler(websocket: Any) -> None:
        async def sender() -> None:
            while not stop_async.is_set():
                with sim.state_lock:
                    snap = dict(sim.cached_hmi_state)
                await websocket.send(json.dumps(snap, ensure_ascii=False))
                await asyncio.sleep(0.10)

        send_task = asyncio.create_task(sender())
        try:
            async for raw in websocket:
                try:
                    msg = json.loads(raw, parse_constant=_reject_nan_constant)
                    if not isinstance(msg, dict):
                        raise ValueError(f"Expected JSON object, got {type(msg).__name__}")
                except (json.JSONDecodeError, UnicodeDecodeError, TypeError, ValueError) as exc:
                    await websocket.send(
                        json.dumps(
                            {
                                "type": "cmd_ack",
                                "cmd": "",
                                "result": {"status": "failed", "failure_code": "invalid_params", "detail": str(exc)},
                            },
                            ensure_ascii=False,
                        )
                    )
                    continue
                action = msg.get("cmd") or msg.get("type") or msg.get("action") or ""
                if action in ("goal", "navigate"):
                    res = await asyncio.to_thread(sim.submit, "nav_goal", msg)
                elif action == "stop":
                    res = await asyncio.to_thread(sim.submit, "nav_stop", msg)
                elif action == "clear":
                    res = await asyncio.to_thread(sim.submit, "nav_clear", msg)
                elif action == "estop":
                    res = await asyncio.to_thread(sim.submit, "estop", msg)
                elif action == "clear_estop":
                    res = await asyncio.to_thread(sim.submit, "clear_estop", msg)
                elif action in ("set_floor", "switch_map"):
                    res = await asyncio.to_thread(sim.submit, "set_floor", msg)
                elif action == "save_point":
                    res = await asyncio.to_thread(sim.submit, "save_point", msg)
                elif action == "delete_point":
                    res = await asyncio.to_thread(sim.submit, "delete_point", msg)
                else:
                    res = {"status": "ignored", "cmd": action}
                await websocket.send(json.dumps({"type": "cmd_ack", "cmd": action, "result": res}, ensure_ascii=False))
        except websockets.ConnectionClosed:
            pass
        finally:
            send_task.cancel()

    async with websockets.serve(ws_handler, host, port, process_request=process_http):
        await stop_async.wait()


def main() -> None:
    ap = argparse.ArgumentParser(description="As2 + PiPER X Hardware-Parity MuJoCo Simulation Daemon")
    ap.add_argument("--floor", default="floor1", choices=["floor1", "floor5"])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port-hmi", type=int, default=8080)
    ap.add_argument("--port-follow", type=int, default=8090)
    ap.add_argument("--port-arm", type=int, default=8091)
    ap.add_argument("--port-web", type=int, default=8088)
    ap.add_argument("--gui", action="store_true", help="Launch interactive mujoco.viewer window")
    ap.add_argument(
        "--head-shm",
        default=DEFAULT_HEAD_SHM,
        help=f"Path to head RGB-D shared memory file (default: {DEFAULT_HEAD_SHM})",
    )
    ap.add_argument(
        "--wrist-shm",
        default=DEFAULT_WRIST_SHM,
        help=f"Path to wrist RGB-D shared memory file (default: {DEFAULT_WRIST_SHM})",
    )
    ap.add_argument(
        "--calibration",
        default=str(DEFAULT_CALIBRATION_PATH),
        help="Path to shared calibration.json",
    )
    ap.add_argument("--scene-xml", default=None, help="Optional MuJoCo stroll scenario XML override")
    ap.add_argument(
        "--real-follow-bridge",
        action="store_true",
        default=False,
        help="Enable 10 Hz UDP 9996 sensor_bridge + UDP 9998 <fff?3x receiver",
    )
    ap.add_argument("--udp-host", default="127.0.0.1")
    ap.add_argument("--udp-sensor-port", type=int, default=9996)
    ap.add_argument("--udp-cmd-port", type=int, default=9998)
    ap.add_argument("--lease-path", default=None, help="Override /tmp/as2_motion_lease.json")
    ap.add_argument("--adversarial-uwb", action="store_true", default=False, help="Inject 180-deg/jumping fake UWB raw_yaw")
    args = ap.parse_args()

    sim = As2MuJoCoSimulator(
        initial_floor=args.floor,
        head_shm=args.head_shm,
        wrist_shm=args.wrist_shm,
        use_gui=args.gui,
        calibration_path=args.calibration,
        scene_xml=args.scene_xml,
        real_follow_bridge=args.real_follow_bridge,
        udp_host=args.udp_host,
        udp_sensor_port=args.udp_sensor_port,
        udp_cmd_port=args.udp_cmd_port,
        lease_path=args.lease_path,
        adversarial_uwb=(args.adversarial_uwb or args.real_follow_bridge),
    )
    sim.start()
    srv_follow = start_follow_http(sim, args.host, args.port_follow) if args.port_follow > 0 else None
    srv_arm = start_arm_http(sim, args.host, args.port_arm)
    srv_web = start_web_dashboard(sim, args.host, args.port_web)

    print(
        f"[as2_sim_daemon] ONLINE floor={args.floor} real_follow_bridge={args.real_follow_bridge}\n"
        f"  Head SHM : {sim.head_shm_path}\n"
        f"  Wrist SHM: {sim.wrist_shm_path}\n"
        f"  HMI WS   : ws://{args.host}:{args.port_hmi}/ws\n"
        f"  Follow   : {'DISABLED (external follow_service)' if srv_follow is None else f'http://{args.host}:{args.port_follow}/follow/status'}\n"
        f"  Arm RPC  : http://{args.host}:{args.port_arm}/arm/state\n"
        f"  Web UI   : http://{args.host}:{args.port_web}/",
        flush=True,
    )

    async def runner() -> None:
        stop_ev = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, stop_ev.set)
            except NotImplementedError:
                pass
        await run_hmi_server(sim, args.host, args.port_hmi, stop_ev)

    try:
        asyncio.run(runner())
    finally:
        for srv in (srv_follow, srv_arm, srv_web):
            if srv is not None:
                srv.shutdown()
                srv.server_close()
        sim.stop()


if __name__ == "__main__":
    main()
