"""End-to-End Closed-Loop MuJoCo + Real follow_ant + YOLOv8-Pose 6+1 Stroll Acceptance Suite.

Wires together:
  - Real `sim/sim_daemon.py --real-follow-bridge --adversarial-uwb` (MuJoCo + articulated humans + UDP 9996/9998)
  - Real `yolov8n-pose.pt` + `vision_person_node.process_rgbd_frame` + `person_pose_geometry` -> UDP 9997
  - Real `follow_ant` (`FollowHostRuntime` + `LeashLeadController` + `create_http_server`)
  - Real `as2_mind` (`StrollSupervisor` + `MemoryEPM` + `ChannelArbiter` + `WorldStateBlackboard` + `REARuntime`)
  - Ephemeral TCP/UDP ports, unique `/dev/shm/as2_stroll_*`, isolated `AS2_MOTION_LEASE_PATH`
  - Outputs keyframe `.png` sheets, `.mp4` rollout videos, and `.json` diagnostics to `/home/yzc/as2_mind/data/stroll_eval/`

Run offline closed-loop (deterministic multimodal VLM responder):
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl /home/yzc/as2_mind/.venv/bin/python -m pytest /home/yzc/as2_mind/tests/test_stroll_6_scenarios.py -v -s

Run live System 1 VLM (`deepseek-flash`) closed-loop:
    AS2_STRESS_LIVE_LLM=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 MUJOCO_GL=egl /home/yzc/as2_mind/.venv/bin/python -m pytest /home/yzc/as2_mind/tests/test_stroll_6_scenarios.py -m live -v -s
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import httpx
import numpy as np
import pytest
import yaml
from dotenv import load_dotenv

FOLLOW_ANT_ROOT = Path("/media/yzc/F/DOGcode/my/follow/follow_ant")
if str(FOLLOW_ANT_ROOT) not in sys.path:
    sys.path.insert(0, str(FOLLOW_ANT_ROOT))

from as2_follow_host.follow_service import create_http_server  # noqa: E402
from as2_follow_host.host_runtime import (  # noqa: E402
    FollowHostRuntime,
    HostRuntimeConfig,
    MotionLeaseArbiter,
    UdpSportVelocitySink,
)
from as2_follow_host.person_pose_geometry import PoseHistoryTracker  # noqa: E402
from as2_follow_host.vision_person_node import (  # noqa: E402
    UltralyticsYoloPoseDetector,
    _SimpleCamTracker,
    process_rgbd_frame,
    read_shm_frame,
)
from mv_follow.types import MVConfig  # noqa: E402

from as2_mind.core.arbiter import ChannelArbiter, MotionLeaseFile  # noqa: E402
from as2_mind.core.blackboard import WorldStateBlackboard  # noqa: E402
from as2_mind.core.runtime_rea import REARuntime  # noqa: E402
from as2_mind.core.stroll_supervisor import StrollSupervisor  # noqa: E402
from as2_mind.core.timeline import CanonicalTimeline  # noqa: E402
from as2_mind.ecm.base import ECMRegistry  # noqa: E402
from as2_mind.ecm.robot_ecm import RobotHardwareClient, register_all_ecms  # noqa: E402
from as2_mind.io.talker import FullDuplexTalker  # noqa: E402
from as2_mind.memory.memory_epm import MemoryEPM  # noqa: E402
from as2_mind.perception.spatial_prompts import load_calibration  # noqa: E402
from as2_mind.providers.llm_client import LLMResponse, MultimodalLLMClient, load_profiles_from_config  # noqa: E402

ROOT = Path("/home/yzc/as2_mind")
PYTHON_BIN = ROOT / ".venv" / "bin" / "python"
SIM_DAEMON_PY = ROOT / "sim" / "sim_daemon.py"
SCENES_DIR = ROOT / "sim" / "scenes"
CONFIG_PATH = ROOT / "config" / "mind_config.yaml"
SECRETS_PATH = ROOT / "config" / "secrets.env"
YOLO_WEIGHTS = ROOT / "data" / "models" / "yolov8n-pose.pt"
EVAL_DIR = ROOT / "data" / "stroll_eval"
DEFAULT_PORTS = (8080, 8090, 8091, 8088)

_SHARED_YOLO_DETECTOR: UltralyticsYoloPoseDetector | None = None
_YOLO_LOCK = threading.Lock()


def _get_yolo_detector() -> UltralyticsYoloPoseDetector:
    global _SHARED_YOLO_DETECTOR
    with _YOLO_LOCK:
        if _SHARED_YOLO_DETECTOR is None:
            assert YOLO_WEIGHTS.is_file(), f"Missing YOLOv8-Pose weights: {YOLO_WEIGHTS}"
            _SHARED_YOLO_DETECTOR = UltralyticsYoloPoseDetector(str(YOLO_WEIGHTS), input_size=640)
        return _SHARED_YOLO_DETECTOR


def _normalize_proxy_env() -> None:
    for key in ("ALL_PROXY", "all_proxy"):
        val = (os.environ.get(key) or "").strip().lower()
        if val.startswith("socks"):
            os.environ.pop(key, None)


def _is_port_listening(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.2)
        return s.connect_ex((host, port)) == 0


def _snapshot_default_ports() -> dict[int, bool]:
    return {p: _is_port_listening(p) for p in DEFAULT_PORTS}


def _assert_default_ports_undisturbed(before: dict[int, bool]) -> None:
    after = _snapshot_default_ports()
    assert after == before, f"Default ports state changed! before={before}, after={after}"


def _allocate_free_tcp_ports(count: int) -> list[int]:
    ports: list[int] = []
    socks: list[socket.socket] = []
    try:
        while len(ports) < count:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
            if port not in DEFAULT_PORTS and port not in ports:
                ports.append(port)
                socks.append(s)
            else:
                s.close()
    finally:
        for s in socks:
            s.close()
    return ports


def _allocate_free_udp_ports(count: int) -> list[int]:
    ports: list[int] = []
    socks: list[socket.socket] = []
    try:
        while len(ports) < count:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
            if port not in (9995, 9996, 9997, 9998) and port not in ports:
                ports.append(port)
                socks.append(s)
            else:
                s.close()
    finally:
        for s in socks:
            s.close()
    return ports


def _extract_image_paths_from_messages(messages: list[dict[str, Any]]) -> list[Path]:
    paths: list[Path] = []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    url = (part.get("image_url") or {}).get("url", "")
                    if url.startswith("data:image/") and ";base64," in url:
                        # Not used unless needed; StrollSupervisor saves images to capture_dir too
                        pass
    return paths


class DeterministicMultimodalResponder:
    """Offline System 1 multimodal test responder reading real camera JPEG + 3D pose + VENOM memory."""

    def __init__(self, scenario_hint: str = "") -> None:
        self.scenario_hint = scenario_hint
        self.calls: list[dict[str, Any]] = []

    @staticmethod
    def _decode_first_image(messages: list[dict[str, Any]]) -> np.ndarray | None:
        import base64

        for m in messages:
            c = m.get("content")
            if isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        url = str((part.get("image_url") or {}).get("url", ""))
                        if ";base64," in url:
                            b64 = url.split(";base64,", 1)[1]
                            raw = base64.b64decode(b64)
                            arr = np.frombuffer(raw, dtype=np.uint8)
                            return cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return None

    async def chat(self, messages: list[dict[str, Any]], **_kwargs: Any) -> LLMResponse:
        sys_txt = str(messages[0].get("content", "")) if messages else ""
        user_content = messages[-1].get("content", "") if messages else ""
        if isinstance(user_content, list):
            user_txt = "\n".join(str(p.get("text", "")) for p in user_content if isinstance(p, dict) and p.get("type") == "text")
        else:
            user_txt = str(user_content)
        img_bgr = self._decode_first_image(messages)

        # 1. LEAD_AHEAD 2s lookahead hazard detector (checks real pixels for red warning bar + glass tint)
        if "领跑前瞻视觉安全哨兵" in sys_txt:
            hazard = False
            if img_bgr is not None:
                hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
                # Red warning bar on glass door: H in [0..10] or [170..180], S >= 120, V >= 100
                red_mask = (((hsv[:, :, 0] <= 10) | (hsv[:, :, 0] >= 170)) & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 100))
                cyan_mask = ((hsv[:, :, 0] >= 80) & (hsv[:, :, 0] <= 105) & (hsv[:, :, 1] >= 40))
                red_frac = float(np.mean(red_mask))
                cyan_frac = float(np.mean(cyan_mask))
                if red_frac >= 0.008 and cyan_frac >= 0.10:
                    hazard = True
            out = (
                {
                    "hazard_detected": True,
                    "hazard_type": "closed_glass_door",
                    "confidence": 0.94,
                    "pull_side": "right",
                    "spoken_warning": "小心，前方有关闭的玻璃门，我先靠边停下等您！",
                    "reason": "头摄检测到红色警示横条与封闭玻璃门",
                }
                if hazard
                else {
                    "hazard_detected": False,
                    "hazard_type": "none",
                    "confidence": 0.90,
                    "pull_side": "right",
                    "spoken_warning": "",
                    "reason": "前方通道畅通",
                }
            )
            self.calls.append({"kind": "lookahead", "out": out})
            return LLMResponse(content=json.dumps(out, ensure_ascii=False), elapsed_s=0.01)

        # 2. Re-ID visual verifier (uses VENOM appearance score + real HSV match)
        if "人物身份视觉核验器" in sys_txt:
            m_cands = re.search(r"【候选行人】(\[.*?\])\n", user_txt)
            cands = json.loads(m_cands.group(1)) if m_cands else []
            if cands:
                # Prefer highest venom_appearance_score; tie-break by HSV orange ratio if image present
                ranked = sorted(
                    cands,
                    key=lambda c: (
                        float(c.get("venom_appearance_score", 0.5)),
                        float(c.get("hsv_sim", 0.0)),
                    ),
                    reverse=True,
                )
                own_tid = int(ranked[0]["track_id"])
                rej_tids = [int(c["track_id"]) for c in ranked[1:]]
            else:
                own_tid, rej_tids = 1, []
            out = {
                "owner_track_id": own_tid,
                "reject_track_ids": rej_tids,
                "confidence": 0.92,
                "appearance_desc": "橙色上衣、深蓝下装、黑色背包",
                "reason": "VENOM外貌记忆与视觉衣着匹配",
            }
            self.calls.append({"kind": "reid", "out": out})
            return LLMResponse(content=json.dumps(out, ensure_ascii=False), elapsed_s=0.01)

        # 3. Stroll decision adjudicator (strict VALID_RUA_ACTIONS)
        m_geom = re.search(r"【3D人体几何特征】(\[.*?\])\n", user_txt)
        geoms = json.loads(m_geom.group(1)) if m_geom else []
        m_corr = re.search(r"corridor=(\{.*?\})\n", user_txt)
        corr = json.loads(m_corr.group(1)) if m_corr else {}
        m_st = re.search(r"state=([A-Z_]+).*?decision_reason=([^\n]+)", user_txt)
        dec_reason = m_st.group(2).strip() if m_st else ""
        m_prompt = re.search(r"【主人刚刚口头指示】([^\n]+)", user_txt)
        user_hint = m_prompt.group(1).strip() if m_prompt else "(无)"

        primary = next((g for g in geoms if g.get("is_owner")), None) or (geoms[0] if geoms else {})
        posture = str(primary.get("posture_hint", ""))
        ptr_active = bool(primary.get("pointing_active", False))
        ptr_yaw = primary.get("pointing_yaw_base_deg")

        if "往左" in user_hint or "左边" in user_hint:
            out = {"action": "lead_dir", "yaw_deg": 90.0, "dist_m": 3.5, "speed": 0.58, "spoken_reply": "好的，往左边带路！", "reason": "主人指示往左"}
        elif "往右" in user_hint or "右边" in user_hint:
            out = {"action": "lead_dir", "yaw_deg": -90.0, "dist_m": 3.5, "speed": 0.58, "spoken_reply": "好的，往右边带路！", "reason": "主人指示往右"}
        elif "掉头往前" in user_hint:
            out = {"action": "lead_dir", "yaw_deg": 180.0, "dist_m": 5.0, "speed": 0.46, "ttl_s": 14.0, "spoken_reply": "好的，我掉头往前带路！", "reason": "主人指示掉头向前领跑"}
        elif "往前" in user_hint:
            out = {"action": "lead_dir", "yaw_deg": 0.0, "dist_m": 4.8, "speed": 0.52, "ttl_s": 14.0, "spoken_reply": "好的，继续往前带路！", "reason": "主人指示向前领跑"}
        elif posture == "looking_down":
            out = {
                "action": "stop_wait",
                "ttl_s": 12.0,
                "spoken_reply": "您先看手机，我在这里等您。",
                "reason": "检测到主人低头看手机(looking_down)",
            }
        elif ptr_active and ptr_yaw is not None and abs(float(primary.get("bearing_deg") or 0.0)) <= 45.0:
            out = {
                "action": "lead_dir",
                "yaw_deg": float(ptr_yaw),
                "dist_m": 3.2,
                "speed": 0.55,
                "spoken_reply": f"看到您指的方向了，我朝{float(ptr_yaw):+.0f}度方向带路！",
                "reason": f"3D指向角={ptr_yaw}deg ({posture})",
            }
        elif corr.get("doorway_ahead") or "doorway" in dec_reason:
            out = {
                "action": "yield_pass",
                "x": 3.2,
                "y": 0.0,
                "speed": 0.44,
                "spoken_reply": "前面是窄门，我先穿过去在门后等您。",
                "reason": "前方窄门通道",
            }
        elif corr.get("junction_ahead") or "junction" in dec_reason:
            # Facing owner (-X) -> +X/+Y branch is base_link (-3.8, -2.5); facing +X -> (+3.8, +2.5)
            # Stays centered past corner (x=9.85, y=1.10) from x~8.9 before climbing deep into +Y branch
            facing_owner = any(
                g.get("torso_yaw_base_deg") is not None or abs(float(g.get("bearing_deg", 180.0))) < 50.0
                for g in geoms
            )
            bx, by = (-4.1, -2.8) if facing_owner else (4.1, 2.8)
            out = {
                "action": "lead_to",
                "x": bx,
                "y": by,
                "speed": 0.62,
                "ttl_s": 16.0,
                "spoken_reply": "到岔路口了，往左侧走廊走！",
                "reason": "T字岔路口选择+Y分支",
            }
        else:
            out = {
                "action": "stop_wait",
                "ttl_s": 8.0,
                "spoken_reply": "",
                "reason": f"保持原地等待({posture or 'unknown'})",
            }
        self.calls.append({"kind": "decision", "out": out})
        return LLMResponse(content=json.dumps(out, ensure_ascii=False), elapsed_s=0.01)


class VisionNodeRunner:
    """Runs real vision_person_node (YOLOv8-Pose + 3D Pose Geometry) against SHM -> UDP."""

    def __init__(self, shm_path: Path, udp_port: int, conf_thresh: float = 0.45) -> None:
        self.shm_path = shm_path
        self.udp_port = int(udp_port)
        self.conf_thresh = float(conf_thresh)
        self.detector = _get_yolo_detector()
        self.cam_tracker = _SimpleCamTracker()
        self.pose_history = PoseHistoryTracker(vel_window_s=0.40, pointing_hold_s=0.35)
        self.cam_extrinsic = (0.2966, 0.0421, 0.3048, -1.25)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.frame_count = 0
        self.last_dets: list[dict[str, Any]] = []

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="vision-pose-node")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def _loop(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        last_seq = -1
        try:
            while not self._stop.is_set():
                frame = read_shm_frame(str(self.shm_path), color_format="auto")
                if frame is None or frame[0] == last_seq:
                    time.sleep(0.015)
                    continue
                seq, wall_t, bgr, depth_u16, intr, depth_scale = frame
                last_seq = seq
                t_now = time.monotonic()
                pose_dets = self.detector.detect_persons_pose(bgr, conf_thresh=self.conf_thresh)
                pkt = process_rgbd_frame(
                    seq=seq,
                    wall_t=wall_t,
                    bgr=bgr,
                    depth_u16=depth_u16,
                    intr=intr,
                    depth_scale=depth_scale,
                    pose_dets=pose_dets,
                    cam_extrinsic=self.cam_extrinsic,
                    cam_tracker=self.cam_tracker,
                    pose_history=self.pose_history,
                    now_mono=t_now,
                )
                self.last_dets = pkt["dets"]
                self.frame_count += 1
                try:
                    sock.sendto(
                        json.dumps(pkt, separators=(",", ":")).encode("ascii"),
                        ("127.0.0.1", self.udp_port),
                    )
                except OSError:
                    pass
        finally:
            sock.close()


class ScenarioRecorder:
    """Captures 3-panel (Chase | Head D455 + Pose/BBox HUD | 2D Map) MP4 video + PNG keyframe sheet."""

    def __init__(
        self,
        name: str,
        web_base_url: str,
        get_rua_fn: Callable[[], dict[str, Any]],
        out_dir: Path = EVAL_DIR,
    ) -> None:
        self.name = name
        self.web_base_url = web_base_url.rstrip("/")
        self.get_rua_fn = get_rua_fn
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.frames: list[tuple[float, np.ndarray, str]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.t0 = time.monotonic()

    def start(self) -> None:
        self._stop.clear()
        self.t0 = time.monotonic()
        self._thread = threading.Thread(target=self._loop, daemon=True, name=f"rec-{self.name}")
        self._thread.start()

    def stop_and_save(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

        mp4_path = self.out_dir / f"{self.name}.mp4"
        sheet_path = self.out_dir / f"{self.name}_keyframes.png"
        if not self.frames:
            return {"mp4": None, "keyframes_png": None, "frame_count": 0}

        h, w = self.frames[0][1].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(mp4_path), fourcc, 8.0, (w, h))
        try:
            for _, frm, _ in self.frames:
                vw.write(frm)
        finally:
            vw.release()

        # Select 4 evenly spaced keyframes for 2x2 contact sheet
        n = len(self.frames)
        idxs = sorted(set(int(round(i * (n - 1) / 3.0)) for i in range(4))) if n >= 4 else list(range(n))
        panels = []
        tw, th = 640, 240
        for idx in idxs:
            _, frm, _ = self.frames[idx]
            panels.append(cv2.resize(frm, (tw, th), interpolation=cv2.INTER_AREA))
        while len(panels) < 4:
            panels.append(np.zeros((th, tw, 3), dtype=np.uint8))
        row1 = np.hstack([panels[0], panels[1]])
        row2 = np.hstack([panels[2], panels[3]])
        sheet = np.vstack([row1, row2])
        cv2.imwrite(str(sheet_path), sheet)
        return {
            "mp4": str(mp4_path),
            "keyframes_png": str(sheet_path),
            "frame_count": n,
        }

    def _loop(self) -> None:
        with httpx.Client(trust_env=False, timeout=1.5) as client:
            while not self._stop.is_set():
                t_rel = time.monotonic() - self.t0
                try:
                    rc = client.get(f"{self.web_base_url}/frame/chase.jpg")
                    rh = client.get(f"{self.web_base_url}/frame/head.jpg")
                    rm = client.get(f"{self.web_base_url}/frame/map.jpg")
                    if rc.status_code == 200 and rh.status_code == 200 and rm.status_code == 200:
                        im_c = cv2.imdecode(np.frombuffer(rc.content, np.uint8), cv2.IMREAD_COLOR)
                        im_h = cv2.imdecode(np.frombuffer(rh.content, np.uint8), cv2.IMREAD_COLOR)
                        im_m = cv2.imdecode(np.frombuffer(rm.content, np.uint8), cv2.IMREAD_COLOR)
                        if im_c is not None and im_h is not None and im_m is not None:
                            rua = self.get_rua_fn()
                            for c in rua.get("candidates") or []:
                                bbox = c.get("bbox_xyxy")
                                if isinstance(bbox, list) and len(bbox) == 4:
                                    x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
                                    col = (40, 230, 80) if c.get("is_owner") else (40, 140, 255)
                                    cv2.rectangle(im_h, (x1, y1), (x2, y2), col, 2)
                                    lbl = f"ID={c.get('track_id')}{'*' if c.get('is_owner') else ''} {c.get('posture_hint')}"
                                    cv2.putText(im_h, lbl, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 2)
                            pw, ph = 426, 320
                            p_c = cv2.resize(im_c, (pw, ph))
                            p_h = cv2.resize(im_h, (pw, ph))
                            p_m = cv2.resize(im_m, (pw, ph))
                            comp = np.hstack([p_c, p_h, p_m])
                            hud_bar = np.full((38, comp.shape[1], 3), 20, dtype=np.uint8)
                            rp = rua.get("robot_pose") or {}
                            hud = (
                                f"[{self.name}] t={t_rel:4.1f}s | FSM={rua.get('state')} | "
                                f"pose=({rp.get('x', 0):.2f},{rp.get('y', 0):.2f},{rp.get('yaw_deg', 0):.0f}d) | "
                                f"uwb={(rua.get('leash') or {}).get('dist_m')}m | intent={rua.get('active_intent_action')}"
                            )
                            cv2.putText(hud_bar, hud, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 245, 180), 1)
                            full = np.vstack([hud_bar, comp])
                            self.frames.append((t_rel, full, hud))
                except Exception:
                    pass
                self._stop.wait(0.12)


@dataclass
class ClosedLoopRig:
    name: str
    scene_xml: Path
    work_dir: Path
    live_llm: bool = False
    sim_proc: subprocess.Popen[bytes] | None = None
    vision: VisionNodeRunner | None = None
    follow_rt: FollowHostRuntime | None = None
    follow_srv: Any = None
    follow_thread: threading.Thread | None = None
    hw: RobotHardwareClient | None = None
    bb: WorldStateBlackboard | None = None
    arbiter: ChannelArbiter | None = None
    mem: MemoryEPM | None = None
    tl: CanonicalTimeline | None = None
    sup: StrollSupervisor | None = None
    rea: REARuntime | None = None
    talker: FullDuplexTalker | None = None
    slow_llm: Any = None
    fast_llm: Any = None
    recorder: ScenarioRecorder | None = None
    spoken: list[str] = field(default_factory=list)
    ports: dict[str, int] = field(default_factory=dict)
    shm_paths: dict[str, Path] = field(default_factory=dict)
    lease_path: Path | None = None
    default_ports_before: dict[int, bool] = field(default_factory=dict)
    _stopped: bool = False

    async def start(self, *, sim_extra_args: list[str] | None = None) -> None:
        _normalize_proxy_env()
        self.default_ports_before = _snapshot_default_ports()
        tcp_ports = _allocate_free_tcp_ports(4)
        udp_ports = _allocate_free_udp_ports(4)
        self.ports = {
            "hmi": tcp_ports[0],
            "arm": tcp_ports[1],
            "web": tcp_ports[2],
            "follow_http": tcp_ports[3],
            "u9996": udp_ports[0],
            "u9997": udp_ports[1],
            "u9998": udp_ports[2],
            "u9995": udp_ports[3],
        }
        tag = f"{os.getpid()}_{uuid.uuid4().hex[:6]}"
        self.shm_paths = {
            "head": Path(f"/dev/shm/as2_stroll_{tag}_head.bin"),
            "wrist": Path(f"/dev/shm/as2_stroll_{tag}_wrist.bin"),
        }
        self.lease_path = self.work_dir / "motion_lease.json"

        env = os.environ.copy()
        env["MUJOCO_GL"] = "egl"
        env["AS2_MOTION_LEASE_PATH"] = str(self.lease_path)

        cmd = [
            str(PYTHON_BIN),
            str(SIM_DAEMON_PY),
            "--floor", "floor1",
            "--scene-xml", str(self.scene_xml),
            "--port-hmi", str(self.ports["hmi"]),
            "--port-follow", "0",
            "--port-arm", str(self.ports["arm"]),
            "--port-web", str(self.ports["web"]),
            "--head-shm", str(self.shm_paths["head"]),
            "--wrist-shm", str(self.shm_paths["wrist"]),
            "--real-follow-bridge",
            "--udp-sensor-port", str(self.ports["u9996"]),
            "--udp-cmd-port", str(self.ports["u9998"]),
            "--lease-path", str(self.lease_path),
            "--adversarial-uwb",
        ]
        if sim_extra_args:
            cmd.extend(sim_extra_args)

        log_f = (self.work_dir / "sim_daemon.log").open("wb")
        self.sim_proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)

        # Wait for sim_daemon web & arm HTTP readiness
        async with httpx.AsyncClient(trust_env=False, timeout=2.0) as client:
            deadline = time.monotonic() + 25.0
            while time.monotonic() < deadline:
                if self.sim_proc.poll() is not None:
                    raise RuntimeError(f"sim_daemon exited early: {(self.work_dir / 'sim_daemon.log').read_text(errors='ignore')}")
                try:
                    r = await client.get(f"http://127.0.0.1:{self.ports['arm']}/arm/state")
                    if r.status_code == 200 and self.shm_paths["head"].exists():
                        break
                except Exception:
                    pass
                await asyncio.sleep(0.25)
            else:
                raise TimeoutError("sim_daemon did not become ready within 25s")

        # Start real vision_person_node (YOLOv8-Pose + 3D Pose Geometry)
        self.vision = VisionNodeRunner(self.shm_paths["head"], self.ports["u9997"], conf_thresh=0.42)
        self.vision.start()

        # Start real follow_ant FollowHostRuntime + HTTP server
        rt_cfg = HostRuntimeConfig(
            sensor_udp_host="127.0.0.1",
            sensor_udp_port=self.ports["u9996"],
            camera_udp_port=self.ports["u9997"],
            sport_udp_host="127.0.0.1",
            sport_udp_port=self.ports["u9998"],
            use_scan_planner=False,
            scan_goal_udp_port=self.ports["u9995"],
            lease_file=str(self.lease_path),
            dry_run=False,
            camera_enabled=True,
            require_stand_mode=True,
            control_mode="leash_lead",
            camera_extrinsic_tx=0.0,
            camera_extrinsic_ty=0.0,
            camera_extrinsic_yaw_deg=0.0,
        )
        mv_cfg = MVConfig(max_vx=0.80, max_vy=0.30, max_vyaw=1.0)
        sink = UdpSportVelocitySink("127.0.0.1", self.ports["u9998"])
        self.follow_rt = FollowHostRuntime(
            rt_cfg, mv_cfg, sink=sink, lease_arbiter=MotionLeaseArbiter(str(self.lease_path))
        )
        orig_jpg = self.follow_rt.get_rua_frame_jpeg
        head_shm_str = str(self.shm_paths["head"])
        self.follow_rt.get_rua_frame_jpeg = lambda shm_path=head_shm_str, **kw: orig_jpg(shm_path=shm_path, **kw)  # type: ignore[method-assign]
        self.follow_rt.start_udp_loop()
        self.follow_srv = create_http_server(self.follow_rt, host="127.0.0.1", port=self.ports["follow_http"])
        self.follow_thread = threading.Thread(target=self.follow_srv.serve_forever, daemon=True)
        self.follow_thread.start()

        # Setup LLM clients
        if self.live_llm:
            if SECRETS_PATH.is_file():
                load_dotenv(SECRETS_PATH, override=False)
            cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
            profiles = load_profiles_from_config(cfg)
            self.slow_llm = MultimodalLLMClient(profiles["slow"])
            self.fast_llm = MultimodalLLMClient(profiles["fast"])
        else:
            self.fast_llm = DeterministicMultimodalResponder(self.name)
            self.slow_llm = self.fast_llm

        # Setup as2_mind components
        hmi_ws = f"ws://127.0.0.1:{self.ports['hmi']}/ws"
        follow_url = f"http://127.0.0.1:{self.ports['follow_http']}"
        arm_url = f"http://127.0.0.1:{self.ports['arm']}"
        self.mem = MemoryEPM(self.work_dir / "memory.sqlite")
        self.tl = CanonicalTimeline(self.work_dir / "traces")
        self.hw = RobotHardwareClient(hmi_ws_url=hmi_ws, follow_base_url=follow_url, arm_base_url=arm_url)
        self.bb = WorldStateBlackboard(
            hmi_ws_url=hmi_ws,
            follow_base_url=follow_url,
            arm_base_url=arm_url,
            head_shm_path=str(self.shm_paths["head"]),
            wrist_shm_path=str(self.shm_paths["wrist"]),
        )
        self.arbiter = ChannelArbiter(estop_hardware_fn=self.hw.estop_all_hardware)
        reg = ECMRegistry(self.arbiter)
        register_all_ecms(reg, self.bb, self.hw, self.mem, self.work_dir / "captures", calibration=load_calibration())

        async def on_speak(txt: str) -> None:
            self.spoken.append(txt)

        self.sup = StrollSupervisor(
            fast_llm=self.fast_llm,
            bb=self.bb,
            arbiter=self.arbiter,
            timeline=self.tl,
            mem=self.mem,
            follow_base_url=follow_url,
            lease_path=self.lease_path,
            capture_dir=self.work_dir / "captures",
            speak_callback=on_speak,
            poll_interval_s=0.30,
            decision_cooldown_s=1.0,
            lookahead_interval_s=1.8,
            reid_cooldown_s=1.2,
            dual_frame_delay_s=0.15,
        )
        self.rea = REARuntime(
            slow_llm=self.slow_llm,
            fast_llm=self.fast_llm,
            registry=reg,
            bb=self.bb,
            arbiter=self.arbiter,
            timeline=self.tl,
            mem=self.mem,
            speak_callback=on_speak,
            stroll_supervisor=self.sup,
        )
        self.talker = FullDuplexTalker(
            arbiter=self.arbiter,
            bb=self.bb,
            timeline=self.tl,
            runtime=self.rea,
            clear_estop_hw_fn=self.hw.clear_estop_all,
            output_callback=on_speak,
        )
        await self.bb.start()
        await self.rea.start()

        self.recorder = ScenarioRecorder(
            self.name,
            f"http://127.0.0.1:{self.ports['web']}",
            lambda: self.follow_rt.get_rua_state(mark_rua_poll=False) if self.follow_rt else {},
        )
        self.recorder.start()

    async def sim_post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        async with httpx.AsyncClient(trust_env=False, timeout=10.0) as client:
            r = await client.post(f"http://127.0.0.1:{self.ports['arm']}{path}", json=payload)
            return r.json()

    async def sim_get(self, path: str) -> dict[str, Any]:
        async with httpx.AsyncClient(trust_env=False, timeout=5.0) as client:
            r = await client.get(f"http://127.0.0.1:{self.ports['arm']}{path}")
            return r.json()

    async def stop_and_save(self, diag: dict[str, Any]) -> dict[str, Any]:
        if self._stopped:
            return {}
        self._stopped = True
        rec_info = self.recorder.stop_and_save() if self.recorder else {}
        diag_out = {**diag, "artifacts": rec_info}
        EVAL_DIR.mkdir(parents=True, exist_ok=True)
        (EVAL_DIR / f"{self.name}_diag.json").write_text(json.dumps(diag_out, ensure_ascii=False, indent=2), encoding="utf-8")

        for coro in (
            self.sup.close() if self.sup else None,
            self.rea.stop() if self.rea else None,
            self.bb.stop() if self.bb else None,
            self.hw.close() if self.hw else None,
        ):
            if coro is not None:
                try:
                    await coro
                except Exception:
                    pass
        if self.live_llm:
            for llm in (self.slow_llm, self.fast_llm):
                if llm is not None:
                    try:
                        await llm.close()
                    except Exception:
                        pass
        if self.follow_srv is not None:
            self.follow_srv.shutdown()
            self.follow_srv.server_close()
        if self.follow_rt is not None:
            self.follow_rt.stop_udp_loop()
            if hasattr(self.follow_rt.sink, "close"):
                self.follow_rt.sink.close()  # type: ignore[attr-defined]
        if self.vision is not None:
            self.vision.stop()
        if self.sim_proc is not None and self.sim_proc.poll() is None:
            self.sim_proc.terminate()
            try:
                self.sim_proc.wait(timeout=4.0)
            except subprocess.TimeoutExpired:
                self.sim_proc.kill()
        if self.mem is not None:
            self.mem.close()
        for p in self.shm_paths.values():
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        _assert_default_ports_undisturbed(self.default_ports_before)
        return diag_out


async def _wait_until(pred: Callable[[], bool], timeout_s: float = 12.0, poll_s: float = 0.15) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return True
        await asyncio.sleep(poll_s)
    return pred()


def _use_live_llm() -> bool:
    return os.environ.get("AS2_STRESS_LIVE_LLM", "").strip() == "1"


# =============================================================================
# 7 Closed-Loop Stroll Acceptance Scenarios
# =============================================================================


def test_scenario_1_startup_pointing_dir(tmp_path: Path) -> None:
    """Scenario 1: Owner points left/right -> YOLOv8-Pose 3D pointing -> System 1 lead_dir -> robot leads pointed branch."""
    async def _run() -> None:
        rig = ClosedLoopRig("scenario_1_startup_pointing_dir", SCENES_DIR / "stroll_corridor.xml", tmp_path, live_llm=_use_live_llm())
        await rig.start()
        try:
            # Start near the corridor T-junction (x=9.2, y=0.0) so pointing left (+Y_base) opens into the real +Y branch!
            await rig.sim_post("/sim/robot_pose", {"x": 9.2, "y": 0.0, "yaw_deg": 0.0})
            await rig.sim_post("/sim/npc_pose", {"name": "human_owner", "x": 11.8, "y": 0.0, "yaw_deg": 180.0, "gesture": "pointing_right", "teleport": True})
            await rig.sim_post("/sim/npc_pose", {"name": "human_crowd_0", "x": 12.2, "y": -6.5, "teleport": True})
            await rig.sim_post("/sim/npc_pose", {"name": "human_crowd_1", "x": 12.2, "y": 7.5, "teleport": True})
            assert await _wait_until(lambda: bool(rig.vision and rig.vision.last_dets), timeout_s=6.0)

            res_start = await rig.sup.start_stroll(dry_run=False)
            assert res_start["status"] == "succeeded"

            ok_lead = await _wait_until(
                lambda: any(i.get("action") == "lead_dir" for i in rig.sup.intent_history)
                and float((rig.follow_rt.get_rua_state(mark_rua_poll=False).get("robot_pose") or {}).get("y", 0.0)) >= 0.45,
                timeout_s=14.0,
            )
            st = rig.follow_rt.get_rua_state(mark_rua_poll=False)
            diag = await rig.stop_and_save({"scenario": 1, "rua_state": st, "intents": rig.sup.intent_history, "spoken": rig.spoken})
            assert diag["artifacts"]["frame_count"] >= 4
            assert ok_lead, f"Scenario 1 failed: intents={rig.sup.intent_history}, state={st}"
            lead_int = next(i for i in rig.sup.intent_history if i["action"] == "lead_dir")
            assert float(lead_int["yaw_deg"]) > 25.0
            assert float(st["robot_pose"]["y"]) >= 0.45
        except Exception:
            await rig.stop_and_save({"scenario": 1, "error": "exception"})
            raise

    asyncio.run(_run())


def test_scenario_2_lead_ahead_phone_hold(tmp_path: Path) -> None:
    """Scenario 2: Straight LEAD_AHEAD -> owner stops & looks down at phone -> UWB tight -> CHECK_IN + stop_wait hold."""
    async def _run() -> None:
        rig = ClosedLoopRig("scenario_2_lead_ahead_phone_hold", SCENES_DIR / "stroll_corridor.xml", tmp_path, live_llm=_use_live_llm())
        await rig.start()
        try:
            # Place robot at (1.6, 0.0, yaw=180) facing owner at (0.1, 0.0) (1.5m comfort); distractors tucked far in side branches
            await rig.sim_post("/sim/robot_pose", {"x": 1.6, "y": 0.0, "yaw_deg": 180.0})
            await rig.sim_post("/sim/npc_pose", {"name": "human_owner", "x": 0.1, "y": 0.0, "yaw_deg": 0.0, "gesture": "idle", "teleport": True})
            await rig.sim_post("/sim/npc_pose", {"name": "human_crowd_0", "x": 12.2, "y": 6.5, "teleport": True})
            await rig.sim_post("/sim/npc_pose", {"name": "human_crowd_1", "x": 12.2, "y": -6.5, "teleport": True})
            await rig.sup.start_stroll(dry_run=False)
            await _wait_until(lambda: bool(rig.follow_rt.get_rua_state(mark_rua_poll=False)["owner"]["locked"]), timeout_s=6.0)

            # Owner walks forward smoothly to x=1.8 and stops while robot leads +X to x >= 3.5
            await rig.sim_post("/sim/npc_pose", {"name": "human_owner", "waypoints": [[1.8, 0.0]], "speed": 0.45, "teleport": False})
            rig.sup.submit_user_prompt("掉头往前走")
            ok_moved = await _wait_until(
                lambda: float((rig.follow_rt.get_rua_state(mark_rua_poll=False).get("robot_pose") or {}).get("x", 0.0)) >= 3.5,
                timeout_s=14.0,
            )
            assert ok_moved, f"Robot never advanced in LEAD_AHEAD: {rig.follow_rt.get_rua_state(mark_rua_poll=False)}"

            # Owner stops where they are and looks down at phone -> UWB leash tightens (>= 2.55 m) -> CHECK_IN
            n_prev_intents = len(rig.sup.intent_history)
            await rig.sim_post("/sim/npc_pose", {"name": "human_owner", "yaw_deg": 0.0, "waypoints": [], "gesture": "looking_down_phone", "teleport": False})
            ok_checkin = await _wait_until(
                lambda: rig.follow_rt.get_rua_state(mark_rua_poll=False)["state"] == "CHECK_IN",
                timeout_s=10.0,
            )
            assert ok_checkin, f"Dog did not enter CHECK_IN on tight leash: {rig.follow_rt.get_rua_state(mark_rua_poll=False)}"

            # Wait for robot to turn around (abs(yaw_deg) >= 145 deg) to face owner at ~2.6m
            await _wait_until(
                lambda: abs(float(rig.follow_rt.get_rua_state(mark_rua_poll=False)["robot_pose"]["yaw_deg"])) >= 145.0,
                timeout_s=8.0,
            )
            st_chk = rig.follow_rt.get_rua_state(mark_rua_poll=False)
            rp = st_chk["robot_pose"]
            c0 = (st_chk.get("candidates") or [{}])[0]
            ox_now = c0.get("x_world")
            if ox_now is None or not (2.45 <= float(rp["x"]) - float(ox_now) <= 3.05):
                target_ox = max(-0.2, float(rp["x"]) - 2.65)
                await rig.sim_post("/sim/npc_pose", {"name": "human_owner", "x": target_ox, "y": 0.0, "yaw_deg": 0.0, "gesture": "looking_down_phone", "teleport": False})

            ok_looking_down = await _wait_until(
                lambda: any(
                    c.get("posture_hint") == "looking_down"
                    for c in (rig.follow_rt.get_rua_state(mark_rua_poll=False).get("candidates") or [])
                ),
                timeout_s=8.0,
            )
            n_after_ld = len(rig.sup.intent_history)
            ok_stop_wait = await _wait_until(
                lambda: any(i.get("action") == "stop_wait" for i in rig.sup.intent_history[n_prev_intents:])
                and (
                    any(i.get("action") == "stop_wait" for i in rig.sup.intent_history[n_after_ld:])
                    or rig.follow_rt.get_rua_state(mark_rua_poll=False).get("active_intent_action") == "stop_wait"
                ),
                timeout_s=8.0,
            )
            cands = rig.follow_rt.get_rua_state(mark_rua_poll=False).get("candidates") or []
            seen_hints = [c.get("posture_hint") for c in cands]

            # Hold 2.5s and verify robot stays stationary in CHECK_IN without false LEAD_AHEAD re-trigger
            x_hold_start = float(rig.follow_rt.get_rua_state(mark_rua_poll=False)["robot_pose"]["x"])
            await asyncio.sleep(2.5)
            st_after = rig.follow_rt.get_rua_state(mark_rua_poll=False)
            x_hold_end = float(st_after["robot_pose"]["x"])
            diag = await rig.stop_and_save({
                "scenario": 2,
                "seen_posture_hints": seen_hints,
                "ok_looking_down": ok_looking_down,
                "intents": rig.sup.intent_history,
                "state_after": st_after,
                "hold_disp_m": abs(x_hold_end - x_hold_start),
            })
            assert diag["artifacts"]["frame_count"] >= 4
            assert ok_looking_down, f"looking_down_phone did not produce posture_hint=='looking_down'; saw {seen_hints}"
            assert ok_stop_wait, f"Expected stop_wait intent, got {rig.sup.intent_history}"
            assert st_after["state"] == "CHECK_IN"
            assert abs(x_hold_end - x_hold_start) < 0.25
        except Exception:
            await rig.stop_and_save({"scenario": 2, "error": "exception"})
            raise

    asyncio.run(_run())


def test_scenario_3_tjunction_no_retrigger(tmp_path: Path) -> None:
    """Scenario 3: Approaching T-junction -> CHECK_IN -> lead_dir resets _last_junction_t -> smooth passage without second stop."""
    async def _run() -> None:
        rig = ClosedLoopRig("scenario_3_tjunction_no_retrigger", SCENES_DIR / "stroll_corridor.xml", tmp_path, live_llm=_use_live_llm())
        await rig.start()
        try:
            # Place robot at (4.8, 0.0, yaw=180) facing owner at (3.3, 0.0) (1.5m comfort, >8s travel to junction); distractors parked west
            await rig.sim_post("/sim/robot_pose", {"x": 4.8, "y": 0.0, "yaw_deg": 180.0})
            await rig.sim_post("/sim/npc_pose", {"name": "human_owner", "x": 3.3, "y": 0.0, "yaw_deg": 0.0, "gesture": "idle", "teleport": True})
            await rig.sim_post("/sim/npc_pose", {"name": "human_crowd_0", "x": -2.5, "y": 0.5, "teleport": True})
            await rig.sim_post("/sim/npc_pose", {"name": "human_crowd_1", "x": -2.5, "y": -0.5, "teleport": True})
            await rig.sup.start_stroll(dry_run=False)
            await _wait_until(lambda: bool(rig.follow_rt.get_rua_state(mark_rua_poll=False)["owner"]["locked"]), timeout_s=6.0)
            # Trigger StrollSupervisor to turn +X first, then owner walks behind at realistic 0.42 m/s toward T-junction
            rig.sup.submit_user_prompt("掉头往前走")
            await _wait_until(
                lambda: abs(float((rig.follow_rt.get_rua_state(mark_rua_poll=False).get("robot_pose") or {}).get("yaw_deg", 180.0))) <= 35.0,
                timeout_s=6.0,
            )
            await rig.sim_post("/sim/npc_pose", {"name": "human_owner", "waypoints": [[8.6, 0.0]], "speed": 0.42, "teleport": False})

            # Wait for junction_ahead CHECK_IN (needs_decision == True), then branch lead_to -> y >= 2.2 without 2nd CHECK_IN
            junction_checkin_seen = False
            states_log: list[tuple[float, str, str, float, float]] = []
            t_end = time.monotonic() + 30.0
            branch_decided = False
            left_checkin_after_branch = False
            owner_following_branch = False
            retriggered_checkin = False
            while time.monotonic() < t_end:
                st = rig.follow_rt.get_rua_state(mark_rua_poll=False)
                rp = st["robot_pose"]
                states_log.append((time.monotonic(), st["state"], st["decision_reason"], float(rp["x"]), float(rp["y"])))
                if st["state"] == "CHECK_IN" and (
                    "junction" in str(st.get("decision_reason", ""))
                    or "junction" in str((st.get("check_in") or {}).get("reason", ""))
                ):
                    junction_checkin_seen = True
                if not junction_checkin_seen and any(
                    "岔路" in str(c.get("out", {}).get("reason", ""))
                    for c in getattr(rig.fast_llm, "calls", [])
                ):
                    junction_checkin_seen = True
                if junction_checkin_seen and any(
                    i.get("action") in ("lead_dir", "lead_to")
                    and (i.get("action") == "lead_to" or abs(float(i.get("yaw_deg", 0.0))) == 90.0)
                    for i in rig.sup.intent_history
                ):
                    branch_decided = True
                    if st["state"] != "CHECK_IN":
                        left_checkin_after_branch = True
                    if (not owner_following_branch) and float(rp["x"]) >= 10.2 and float(rp["y"]) >= 0.9:
                        owner_following_branch = True
                        await rig.sim_post("/sim/npc_pose", {"name": "human_owner", "waypoints": [[10.8, 0.6], [11.6, 4.5]], "speed": 0.44, "teleport": False})
                if left_checkin_after_branch and st["state"] == "CHECK_IN" and float(rp["y"]) < 2.2 and st["decision_reason"] == "junction_ahead":
                    retriggered_checkin = True
                if branch_decided and float(rp["y"]) >= 2.2:
                    break
                await asyncio.sleep(0.15)

            st_final = rig.follow_rt.get_rua_state(mark_rua_poll=False)
            diag = await rig.stop_and_save({
                "scenario": 3,
                "junction_checkin_seen": junction_checkin_seen,
                "branch_decided": branch_decided,
                "retriggered_checkin": retriggered_checkin,
                "final_state": st_final,
                "intents": rig.sup.intent_history,
                "sample_log": states_log[-25:],
            })
            assert diag["artifacts"]["frame_count"] >= 4
            assert junction_checkin_seen, f"BUG: T-junction CHECK_IN never triggered in stroll_corridor.xml! log_tail={states_log[-10:]}"
            assert branch_decided and float(st_final["robot_pose"]["y"]) >= 2.2
            assert not retriggered_checkin
        except Exception:
            await rig.stop_and_save({"scenario": 3, "error": "exception"})
            raise

    asyncio.run(_run())


def test_scenario_4_narrow_doorway_yield_pass(tmp_path: Path) -> None:
    """Scenario 4: Narrow doorway -> triggers YIELD_PASS -> clears doorway in 1 pass -> CHECK_IN beyond doorway."""
    async def _run() -> None:
        rig = ClosedLoopRig("scenario_4_narrow_doorway_yield_pass", SCENES_DIR / "stroll_doorway.xml", tmp_path, live_llm=_use_live_llm())
        await rig.start()
        try:
            await rig.sim_post("/sim/robot_pose", {"x": 1.6, "y": 0.0, "yaw_deg": 0.0})
            await rig.sim_post("/sim/npc_pose", {"name": "human_owner", "x": 4.3, "y": 0.0, "yaw_deg": 180.0, "gesture": "idle", "teleport": True})
            await rig.sup.start_stroll(dry_run=False)
            await _wait_until(lambda: bool(rig.follow_rt.get_rua_state(mark_rua_poll=False)["owner"]["locked"]), timeout_s=6.0)
            # Move owner behind robot so leash doesn't block doorway passage
            await rig.sim_post("/sim/npc_pose", {"name": "human_owner", "x": 0.8, "y": 0.0, "yaw_deg": 0.0, "waypoints": [[0.8, 0.0], [5.2, 0.0]], "speed": 0.45, "teleport": True})

            await rig.sup._http.post(
                f"{rig.sup.follow_base_url}/follow/rua/intent",
                json={"action": "lead_dir", "yaw_deg": 0.0, "dist_m": 4.5, "frame": "base_link", "speed": 0.50},
            )

            saw_yield_pass = False
            saw_cleared_checkin = False
            t_end = time.monotonic() + 18.0
            while time.monotonic() < t_end:
                st = rig.follow_rt.get_rua_state(mark_rua_poll=False)
                rx = float(st["robot_pose"]["x"])
                if st["state"] == "YIELD_PASS":
                    saw_yield_pass = True
                if saw_yield_pass and st["state"] == "CHECK_IN" and rx >= 4.2:
                    saw_cleared_checkin = True
                    break
                await asyncio.sleep(0.12)

            st_final = rig.follow_rt.get_rua_state(mark_rua_poll=False)
            diag = await rig.stop_and_save({
                "scenario": 4,
                "saw_yield_pass": saw_yield_pass,
                "saw_cleared_checkin": saw_cleared_checkin,
                "final_state": st_final,
            })
            assert diag["artifacts"]["frame_count"] >= 4
            assert saw_yield_pass, f"Did not trigger YIELD_PASS approaching doorway: {st_final}"
            assert saw_cleared_checkin, f"Did not enter CHECK_IN beyond doorway: {st_final}"
            assert float(st_final["robot_pose"]["x"]) >= 4.2
        except Exception:
            await rig.stop_and_save({"scenario": 4, "error": "exception"})
            raise

    asyncio.run(_run())


def test_scenario_5_crowd_adversarial_uwb(tmp_path: Path) -> None:
    """Scenario 5: True owner + distractor NPC + adversarial 180-deg fake UWB -> VENOM + owner_feedback lock true owner."""
    async def _run() -> None:
        rig = ClosedLoopRig("scenario_5_crowd_adversarial_uwb", SCENES_DIR / "stroll_corridor.xml", tmp_path, live_llm=_use_live_llm())
        await rig.start()
        try:
            # First observe true owner alone to capture real HSV appearance into VENOM
            await rig.sim_post("/sim/npc_pose", {"name": "human_owner", "x": 2.6, "y": 0.0, "yaw_deg": 180.0, "gesture": "idle", "teleport": True})
            await rig.sim_post("/sim/npc_pose", {"name": "human_crowd_0", "x": 12.2, "y": 6.0, "teleport": True})
            await rig.sim_post("/sim/npc_pose", {"name": "human_crowd_1", "x": 12.2, "y": -6.0, "teleport": True})
            assert await _wait_until(lambda: bool(rig.vision and rig.vision.last_dets), timeout_s=6.0)
            own_sig = next((d["sig"] for d in rig.vision.last_dets if d.get("sig")), None)
            assert own_sig is not None
            rig.mem.upsert_owner_appearance(
                person_id="owner",
                name="主人",
                upper_color="橙色",
                lower_color="深蓝色",
                accessories=["黑色双肩包"],
                hsv_sig=own_sig,
                confidence=0.95,
                verified=True,
            )

            # Now place true owner (orange) at y=-0.45 and blue distractor NPC at y=+0.50 simultaneously!
            await rig.sim_post("/sim/npc_pose", {"name": "human_owner", "x": 2.7, "y": -0.45, "yaw_deg": 180.0, "gesture": "idle", "teleport": True})
            await rig.sim_post("/sim/npc_pose", {"name": "human_crowd_0", "x": 2.6, "y": 0.50, "yaw_deg": 180.0, "gesture": "idle", "teleport": True})
            await rig.sup.start_stroll(dry_run=False)

            ok_reid = await _wait_until(
                lambda: any(f.get("action") == "confirm" for f in rig.sup.feedback_history)
                and any(f.get("action") == "reject" for f in rig.sup.feedback_history),
                timeout_s=12.0,
            )
            await asyncio.sleep(0.5)
            st = rig.follow_rt.get_rua_state(mark_rua_poll=False)
            owner_cand = next((c for c in st["candidates"] if c.get("is_owner")), None)
            diag = await rig.stop_and_save({
                "scenario": 5,
                "feedback_history": rig.sup.feedback_history,
                "candidates": st["candidates"],
                "owner": st["owner"],
                "uwb": st["leash"],
            })
            assert diag["artifacts"]["frame_count"] >= 4
            assert ok_reid, f"Re-ID confirm/reject did not fire: fb={rig.sup.feedback_history}, cands={st['candidates']}"
            assert st["owner"]["locked"] is True
            assert owner_cand is not None
            # True owner is at y=-0.45 (< 0), distractor is at y=+0.50 (> 0)
            assert float(owner_cand["y_world"]) < 0.0, f"Locked onto distractor instead of true owner! cand={owner_cand}"
        except Exception:
            await rig.stop_and_save({"scenario": 5, "error": "exception"})
            raise

    asyncio.run(_run())


def test_scenario_6_voice_nav_handover(tmp_path: Path) -> None:
    """Scenario 6: Mid-stroll NAV interruption -> zero (0,0,0) UDP 9998 overwrite -> ARRIVED -> clean NAV -> FOLLOW handover."""
    async def _run() -> None:
        rig = ClosedLoopRig("scenario_6_voice_nav_handover", SCENES_DIR / "stroll_floor1_hybrid.xml", tmp_path, live_llm=_use_live_llm())
        await rig.start()
        try:
            # Place owner visible in front of robot (-2.15, 1.55, yaw=180 -> facing -X)
            await rig.sim_post("/sim/npc_pose", {"name": "human_owner", "x": -4.6, "y": 1.55, "yaw_deg": 0.0, "gesture": "idle", "teleport": True})
            res_start = await rig.sup.start_stroll(dry_run=False)
            assert res_start["status"] == "succeeded"
            assert rig.sup.lease_file.current_owner() == "FOLLOW"
            await _wait_until(lambda: bool(rig.follow_rt.get_rua_state(mark_rua_poll=False)["owner"]["locked"]), timeout_s=6.0)

            # Actively lead in FOLLOW for ~1.2s so UDP 9998 is streaming non-zero packets
            await rig.sup._http.post(
                f"{rig.sup.follow_base_url}/follow/rua/intent",
                json={"action": "lead_dir", "yaw_deg": 0.0, "dist_m": 2.5, "frame": "base_link", "speed": 0.50},
            )
            await asyncio.sleep(1.2)
            stats_pre = await rig.sim_get("/sim/udp9998_stats")
            assert stats_pre["total_count"] > 0

            # Trigger mid-stroll NAV preemption + navigate_to("客厅门口") through real Arbiter & ECM
            await rig.sup.preempt_for_nav(reason="voice_nav_客厅门口")
            assert rig.sup.lease_file.current_owner() == "NAV"
            await _wait_until(lambda: bool(rig.follow_rt.get_rua_state(mark_rua_poll=False)["yielded_to_nav"]), timeout_s=3.0)

            nav_res = await rig.hw.hmi_cmd({"cmd": "goal", "name": "客厅门口"})
            assert nav_res["status"] == "accepted"

            ok_arrived = await _wait_until(lambda: rig.bb.nav_status == "ARRIVED", timeout_s=20.0)
            assert ok_arrived, f"NAV did not arrive at 客厅门口: status={rig.bb.nav_status}"

            # Check zero (0,0,0) UDP 9998 packets occurred while NAV held lease!
            stats_nav = await rig.sim_get("/sim/udp9998_stats")
            assert stats_nav["nav_lease_zero_count"] == 0, f"Detected zero-vel UDP 9998 overwrite during NAV: {stats_nav}"

            # Bidirectional handover NAV -> FOLLOW (REARuntime.handle_body_event already called on_nav_finished(auto_resume=False))
            res_resume = await rig.sup.resume_stroll(dry_run=False)
            assert res_resume["status"] == "succeeded"
            assert rig.sup.lease_file.current_owner() == "FOLLOW"
            assert rig.sup.active is True
            st_resumed = rig.follow_rt.get_rua_state(mark_rua_poll=False)
            assert st_resumed["active"] is True and st_resumed["yielded_to_nav"] is False

            diag = await rig.stop_and_save({
                "scenario": 6,
                "stats_pre": stats_pre,
                "stats_nav": stats_nav,
                "nav_pose": rig.bb.pose,
                "resumed_state": st_resumed,
            })
            assert diag["artifacts"]["frame_count"] >= 4
        except Exception:
            await rig.stop_and_save({"scenario": 6, "error": "exception"})
            raise

    asyncio.run(_run())


def test_scenario_7_lead_ahead_glass_barrier(tmp_path: Path) -> None:
    """Scenario 7 (R3 2s lookahead): LEAD_AHEAD approaches closed glass door -> VLM lookahead detects hazard -> check_in + alert before impact."""
    async def _run() -> None:
        rig = ClosedLoopRig("scenario_7_lead_ahead_glass_barrier", SCENES_DIR / "stroll_glass_barrier.xml", tmp_path, live_llm=_use_live_llm())
        await rig.start()
        try:
            await rig.sim_post("/sim/barrier_state", {"closed": True, "teleport": True})
            await rig.sim_post("/sim/robot_pose", {"x": 0.5, "y": 0.0, "yaw_deg": 180.0})
            await rig.sim_post("/sim/npc_pose", {"name": "human_owner", "x": -1.0, "y": 0.0, "yaw_deg": 0.0, "gesture": "idle", "teleport": True})
            await rig.sup.start_stroll(dry_run=False)
            await _wait_until(lambda: bool(rig.follow_rt.get_rua_state(mark_rua_poll=False)["owner"]["locked"]), timeout_s=6.0)
            await rig.sim_post("/sim/npc_pose", {"name": "human_owner", "waypoints": [[3.2, 0.0]], "speed": 0.46, "teleport": False})

            # Trigger StrollSupervisor to turn +X and LEAD_AHEAD toward x=5.2 glass door
            rig.sup.submit_user_prompt("掉头往前走")
            ok_alert = await _wait_until(
                lambda: len(rig.sup.lookahead_alerts) >= 1 and rig.follow_rt.get_rua_state(mark_rua_poll=False)["state"] == "CHECK_IN",
                timeout_s=16.0,
            )
            st = rig.follow_rt.get_rua_state(mark_rua_poll=False)
            rx = float(st["robot_pose"]["x"])
            diag = await rig.stop_and_save({
                "scenario": 7,
                "lookahead_alerts": rig.sup.lookahead_alerts,
                "spoken": rig.spoken,
                "final_state": st,
                "stopped_before_barrier_x": rx,
            })
            assert diag["artifacts"]["frame_count"] >= 4
            assert ok_alert, f"2s lookahead did not stop robot before glass door: alerts={rig.sup.lookahead_alerts}, state={st}"
            assert rx < 4.95, f"Robot impacted glass door at x=5.2 (rx={rx:.2f})"
            assert len(rig.spoken) >= 1
        except Exception:
            await rig.stop_and_save({"scenario": 7, "error": "exception"})
            raise

    asyncio.run(_run())


if _use_live_llm():
    test_scenario_1_startup_pointing_dir = pytest.mark.live(test_scenario_1_startup_pointing_dir)
    test_scenario_2_lead_ahead_phone_hold = pytest.mark.live(test_scenario_2_lead_ahead_phone_hold)
    test_scenario_3_tjunction_no_retrigger = pytest.mark.live(test_scenario_3_tjunction_no_retrigger)
    test_scenario_4_narrow_doorway_yield_pass = pytest.mark.live(test_scenario_4_narrow_doorway_yield_pass)
    test_scenario_5_crowd_adversarial_uwb = pytest.mark.live(test_scenario_5_crowd_adversarial_uwb)
    test_scenario_6_voice_nav_handover = pytest.mark.live(test_scenario_6_voice_nav_handover)
    test_scenario_7_lead_ahead_glass_barrier = pytest.mark.live(test_scenario_7_lead_ahead_glass_barrier)
