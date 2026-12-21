"""Offline unit & integration tests for M3 StrollSupervisor, VENOM person_memory, and FOLLOW <-> NAV lease handover.

100% offline-runnable (no cloud LLM calls, no MuJoCo daemon required, isolated ephemeral ports & temp lease file).
Run via:
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/yzc/as2_mind/.venv/bin/python -m pytest /home/yzc/as2_mind/tests/test_stroll_supervisor.py -v
"""

from __future__ import annotations

import asyncio
import json
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

FOLLOW_ANT_ROOT = Path("/media/yzc/F/DOGcode/my/follow/follow_ant")
if str(FOLLOW_ANT_ROOT) not in sys.path:
    sys.path.insert(0, str(FOLLOW_ANT_ROOT))

from as2_follow_host.follow_service import create_http_server  # noqa: E402
from as2_follow_host.host_runtime import (  # noqa: E402
    FollowHostRuntime,
    HostRuntimeConfig,
    MotionLeaseArbiter,
    NullVelocitySink,
)
from mv_follow.types import MVConfig  # noqa: E402

from as2_mind.core.arbiter import ChannelArbiter, MotionLeaseFile  # noqa: E402
from as2_mind.core.blackboard import WorldStateBlackboard  # noqa: E402
from as2_mind.core.runtime_rea import REARuntime  # noqa: E402
from as2_mind.core.stroll_supervisor import VALID_RUA_ACTIONS, StrollSupervisor  # noqa: E402
from as2_mind.core.timeline import CanonicalTimeline  # noqa: E402
from as2_mind.ecm.base import ECMRegistry  # noqa: E402
from as2_mind.io.talker import FullDuplexTalker  # noqa: E402
from as2_mind.memory.memory_epm import MemoryEPM  # noqa: E402
from as2_mind.perception.shm_reader import ShmRGBDWriter  # noqa: E402
from as2_mind.providers.llm_client import LLMResponse  # noqa: E402


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_sensor_pkt(
    *,
    seq: int,
    t_lidar: float,
    robot_xyyaw: tuple[float, float, float] = (0.0, 0.0, 0.0),
    clusters: list[dict[str, Any]] | None = None,
    uwb_dist: float = 2.0,
    uwb_yaw: float = 0.0,
    is_new: bool = True,
) -> dict[str, Any]:
    return {
        "t_lidar": float(t_lidar),
        "seq": int(seq),
        "robot": {
            "mode": 3,
            "gait": 1,
            "x": float(robot_xyyaw[0]),
            "y": float(robot_xyyaw[1]),
            "yaw": float(robot_xyyaw[2]),
            "vx": 0.0,
            "vy": 0.0,
            "wz": 0.0,
        },
        "uwb": {
            "valid": True,
            "joy_mode": 2,
            "dist": float(uwb_dist),
            "raw_yaw": float(uwb_yaw),
            "is_new": bool(is_new),
            "buttons": 0,
        },
        "clusters": clusters or [],
        "grid": {"min": -4.0, "res": 0.2, "n": 40, "occ_idx": []},
    }


def _make_cam_det(
    *,
    tid: int,
    x: float,
    y: float,
    sig: list[float],
    bbox: list[float] | None = None,
    pointing_active: bool = False,
    pointing_yaw_base_deg: float | None = None,
    torso_yaw_base_deg: float | None = 180.0,
    posture_hint: str = "standing_still",
) -> dict[str, Any]:
    return {
        "cam_track_id": int(tid),
        "x": float(x),
        "y": float(y),
        "z": 1.15,
        "range_m": float((x * x + y * y) ** 0.5),
        "bearing_rad": float(np.arctan2(y, x)),
        "conf": 0.92,
        "app": 0.85,
        "sig": list(sig),
        "bbox_xyxy": bbox or [240.0, 60.0, 400.0, 420.0],
        "torso_yaw_base_deg": torso_yaw_base_deg,
        "pointing_active": bool(pointing_active),
        "pointing_yaw_base_deg": pointing_yaw_base_deg,
        "vel_xy": [0.0, 0.0],
        "posture_hint": posture_hint,
    }


class _ScriptedFastLLM:
    """Offline MultimodalLLMClient stub returning scripted JSON strings."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[list[dict[str, Any]]] = []

    async def chat(self, messages: list[dict[str, Any]], **_kwargs: Any) -> LLMResponse:
        self.calls.append(messages)
        reply = self._handler(messages, len(self.calls))
        content = reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)
        return LLMResponse(content=content, finish_reason="stop", elapsed_s=0.01)


class _FollowHarness:
    """In-process real FollowHostRuntime + real HTTP server on an ephemeral port."""

    def __init__(self, tmp_path: Path, shm_path: Path) -> None:
        self.lease_path = tmp_path / "motion_lease.json"
        self.port = _free_tcp_port()
        self.sink = NullVelocitySink()
        self.rt_cfg = HostRuntimeConfig(
            use_scan_planner=False,
            control_mode="leash_lead",
            dry_run=False,
            camera_enabled=True,
            require_stand_mode=True,
            lease_file=str(self.lease_path),
            camera_extrinsic_tx=0.0,
            camera_extrinsic_ty=0.0,
            camera_extrinsic_yaw_deg=0.0,
        )
        self.mv_cfg = MVConfig(max_vx=0.80, max_vy=0.30, max_vyaw=1.0)
        self.runtime = FollowHostRuntime(
            self.rt_cfg,
            self.mv_cfg,
            sink=self.sink,
            lease_arbiter=MotionLeaseArbiter(str(self.lease_path)),
        )
        self.shm_path = shm_path
        # Point get_rua_frame_jpeg default shm_path if called via HTTP by monkeypatching method
        orig_get_frame = self.runtime.get_rua_frame_jpeg
        self.runtime.get_rua_frame_jpeg = lambda shm_path=str(shm_path), **kw: orig_get_frame(shm_path=shm_path, **kw)  # type: ignore[method-assign]
        self.server = create_http_server(self.runtime, host="127.0.0.1", port=self.port)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.runtime.stop()


# =============================================================================
# 1. VENOM MemoryEPM person_memory tests
# =============================================================================


class TestVenomPersonMemory:
    def test_confidence_first_and_owner_appearance_scoring(self, tmp_path: Path) -> None:
        mem = MemoryEPM(tmp_path / "venom.sqlite")
        try:
            owner_sig = [0.6, 0.2, 0.1, 0.05, 0.05, 0.0, 0.0, 0.0] + [0.0, 0.0, 0.1, 0.7, 0.2, 0.0, 0.0, 0.0]
            distractor_sig = [0.0, 0.0, 0.0, 0.05, 0.75, 0.2, 0.0, 0.0] + [0.7, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0]

            r1 = mem.upsert_owner_appearance(
                person_id="owner",
                name="主人",
                upper_color="橙色",
                lower_color="深蓝色",
                clothing_type="冲锋衣",
                accessories=["黑色双肩包", "手机"],
                hsv_sig=owner_sig,
                track_id=11,
                confidence=0.94,
                verified=True,
                floor_id="floor1",
                x=1.5,
                y=0.2,
                notes="verified_owner",
            )
            assert r1["status"] == "updated"

            # Unverified guess MUST NEVER overwrite verified identity, only spatial last_*
            r2 = mem.upsert_owner_appearance(
                person_id="owner",
                name="冒充路人",
                appearance="绿色外套",
                hsv_sig=distractor_sig,
                track_id=99,
                confidence=0.35,
                verified=False,
                floor_id="floor5",
                x=4.2,
                y=-1.0,
                notes="unverified_guess",
            )
            assert r2["status"] == "preserved_verified_identity"

            rec = mem.get_owner_appearance("owner")
            assert rec is not None
            assert rec["verified"] == 1
            assert rec["name"] == "主人"
            assert "橙色" in rec["appearance"] and "黑色双肩包" in rec["appearance"]
            assert rec["confidence"] == pytest.approx(0.94)
            assert rec["last_floor"] == "floor5"
            assert rec["last_x"] == pytest.approx(4.2)
            assert rec["last_y"] == pytest.approx(-1.0)
            assert rec["metadata"]["hsv_sig"] == [round(v, 5) for v in owner_sig]
            assert 11 in rec["metadata"]["track_id_history"]
            assert 99 not in rec["metadata"]["track_id_history"]

            # Candidate appearance scoring favors true owner sig + track history over distractor
            noisy_owner_sig = [0.50, 0.25, 0.12, 0.08, 0.05, 0.0, 0.0, 0.0] + [0.0, 0.0, 0.15, 0.65, 0.20, 0.0, 0.0, 0.0]
            s_owner = mem.score_candidate_appearance(noisy_owner_sig, track_id=11, person_id="owner")
            s_owner_new_tid = mem.score_candidate_appearance(noisy_owner_sig, track_id=22, person_id="owner")
            s_dist = mem.score_candidate_appearance(distractor_sig, track_id=99, person_id="owner")
            assert s_owner > s_owner_new_tid > 0.70
            assert s_dist < 0.25

            # Prompt summary injects verified person memory & appearance cues
            summary = mem.build_prompt_summary("floor1")
            assert "【人物记忆】" in summary
            assert "主人 (已确认)" in summary
            assert "橙色" in summary
            assert "track_ids=[11]" in summary
        finally:
            mem.close()


# =============================================================================
# 2. StrollSupervisor Event-Driven Triggers (Decision / Re-ID / 2s Lookahead)
# =============================================================================


class TestStrollSupervisorEvents:
    def test_pointing_and_checkin_decision_submits_valid_rua_intent(self, tmp_path: Path) -> None:
        async def _run() -> None:
            shm_path = tmp_path / "head.bin"
            writer = ShmRGBDWriter(str(shm_path), 320, 240)
            rgb = np.full((240, 320, 3), 120, dtype=np.uint8)
            rgb[40:140, 110:210] = (230, 90, 40)  # orange upper torso
            depth = np.full((240, 320), 2200, dtype=np.uint16)
            writer.write(rgb, depth, 300.0, 300.0, 160.0, 120.0, wall_t=time.time())

            fh = _FollowHarness(tmp_path, shm_path)
            mem = MemoryEPM(tmp_path / "mem.sqlite")
            tl = CanonicalTimeline(tmp_path / "traces")
            arbiter = ChannelArbiter()
            bb = WorldStateBlackboard(
                follow_base_url=fh.base_url,
                head_shm_path=str(shm_path),
                wrist_shm_path=str(shm_path),
            )
            spoken: list[str] = []

            async def on_speak(txt: str) -> None:
                spoken.append(txt)

            # First return invalid action to confirm strict VALID_RUA_ACTIONS filtering, then valid lead_dir
            calls_seen = 0

            def llm_fn(_msgs: list[dict[str, Any]], _idx: int) -> dict[str, Any]:
                nonlocal calls_seen
                calls_seen += 1
                if calls_seen == 1:
                    return {"action": "invented_bad_action", "reason": "invalid"}
                return {
                    "action": "lead_dir",
                    "yaw_deg": 82.0,
                    "dist_m": 3.0,
                    "spoken_reply": "好的，往左边走廊带路！",
                    "reason": "pointing_left_detected",
                }

            sup = StrollSupervisor(
                fast_llm=_ScriptedFastLLM(llm_fn),  # type: ignore[arg-type]
                bb=bb,
                arbiter=arbiter,
                timeline=tl,
                mem=mem,
                follow_base_url=fh.base_url,
                lease_path=fh.lease_path,
                capture_dir=tmp_path / "captures",
                speak_callback=on_speak,
                poll_interval_s=0.15,
                decision_cooldown_s=0.4,
                dual_frame_delay_s=0.0,
            )

            try:
                res_start = await sup.start_stroll(dry_run=False)
                assert res_start["status"] == "succeeded"
                # Cancel background monitor loop so deterministic step_once(now=...) drives exact edge timestamps
                if sup._task is not None and not sup._task.done():
                    sup._task.cancel()
                    await asyncio.gather(sup._task, return_exceptions=True)
                    sup._task = None

                sig_own = [0.7, 0.2, 0.1, 0, 0, 0, 0, 0] + [0, 0, 0, 0.8, 0.2, 0, 0, 0]
                t0 = time.time()
                # Feed 3 frames so owner locks + facing_locked -> needs_decision + persistent pointing_active
                for i in range(3):
                    fh.runtime.ingest_camera_packet(
                        {
                            "seq": i + 1,
                            "wall_t": t0 + 0.1 * i,
                            "dets": [
                                _make_cam_det(
                                    tid=1,
                                    x=2.2,
                                    y=0.0,
                                    sig=sig_own,
                                    pointing_active=True,
                                    pointing_yaw_base_deg=82.0,
                                    posture_hint="pointing_left",
                                )
                            ],
                        },
                        wall_now=t0 + 0.1 * i,
                    )
                    fh.runtime.process_packet(
                        _make_sensor_pkt(
                            seq=i + 1,
                            t_lidar=t0 + 0.1 * i,
                            clusters=[{"x": 2.2, "y": 0.0, "w": 0.45, "h": 1.72, "n": 40}],
                            uwb_dist=2.0,
                        ),
                        wall_now=t0 + 0.1 * i,
                    )

                base_m = time.monotonic() + 100.0
                # Step 1: invalid VLM action rejected (0 intents submitted)
                await sup.step_once(now=base_m)
                assert len(sup.intent_history) == 0

                # Step 2 (>0.30s pointing persistence & >0.4s cooldown): valid lead_dir submitted
                r2 = await sup.step_once(now=base_m + 1.1)
                assert any(e == "decision:lead_dir" for e in r2.get("events", []))
                assert len(sup.intent_history) == 1
                assert sup.intent_history[0]["action"] == "lead_dir"
                assert sup.intent_history[0]["action"] in VALID_RUA_ACTIONS
                assert sup.intent_history[0]["yaw_deg"] == pytest.approx(82.0)

                # Tick FollowHostRuntime once so _latest_status reflects the new LeashLeadController state
                fh.runtime.control_tick(wall_now=t0 + 0.3)
                rua_st = fh.runtime.get_rua_state()
                assert rua_st["state"] == "LEAD_AHEAD"
                assert rua_st["active_intent_action"] == "lead_dir"
                assert any("左边" in s for s in spoken)
            finally:
                await sup.close()
                await bb.stop()
                fh.close()
                writer.close()
                mem.close()

        asyncio.run(_run())

    def test_reid_ambiguous_posts_owner_feedback_and_updates_venom(self, tmp_path: Path) -> None:
        async def _run() -> None:
            shm_path = tmp_path / "head.bin"
            writer = ShmRGBDWriter(str(shm_path), 320, 240)
            rgb = np.full((240, 320, 3), 100, dtype=np.uint8)
            depth = np.full((240, 320), 2100, dtype=np.uint16)
            writer.write(rgb, depth, 300.0, 300.0, 160.0, 120.0, wall_t=time.time())

            fh = _FollowHarness(tmp_path, shm_path)
            mem = MemoryEPM(tmp_path / "mem.sqlite")
            tl = CanonicalTimeline(tmp_path / "traces")
            arbiter = ChannelArbiter()
            bb = WorldStateBlackboard(
                follow_base_url=fh.base_url,
                head_shm_path=str(shm_path),
                wrist_shm_path=str(shm_path),
            )

            sig_owner = [0.8, 0.1, 0.1, 0, 0, 0, 0, 0] + [0, 0, 0, 0.8, 0.2, 0, 0, 0]
            sig_dist = [0, 0, 0, 0, 0.85, 0.15, 0, 0] + [0.8, 0.2, 0, 0, 0, 0, 0, 0]
            mem.upsert_owner_appearance(
                person_id="owner",
                name="主人",
                appearance="橙色上衣、深蓝裤子",
                hsv_sig=sig_owner,
                confidence=0.90,
                verified=True,
            )

            # Seed 2 candidates in FollowHostRuntime
            t0 = time.time()
            for i in range(2):
                fh.runtime.ingest_camera_packet(
                    {
                        "seq": i + 1,
                        "wall_t": t0 + 0.1 * i,
                        "dets": [
                            _make_cam_det(tid=1, x=2.2, y=0.2, sig=sig_owner, bbox=[200, 50, 300, 400]),
                            _make_cam_det(tid=2, x=2.3, y=-0.7, sig=sig_dist, bbox=[360, 60, 460, 400]),
                        ],
                    },
                    wall_now=t0 + 0.1 * i,
                )
                fh.runtime.process_packet(
                    _make_sensor_pkt(
                        seq=i + 1,
                        t_lidar=t0 + 0.1 * i,
                        clusters=[
                            {"x": 2.2, "y": 0.2, "w": 0.45, "h": 1.72, "n": 40},
                            {"x": 2.3, "y": -0.7, "w": 0.45, "h": 1.72, "n": 40},
                        ],
                        uwb_dist=2.1,
                        uwb_yaw=3.14,  # adversarial 180-deg fake UWB angle
                    ),
                    wall_now=t0 + 0.1 * i,
                )

            cands = fh.runtime.get_rua_state()["candidates"]
            assert len(cands) == 2
            # Pick which track_id belongs to y > 0 (true owner) vs y < 0 (distractor)
            own_tid = next(c["track_id"] for c in cands if c["y_world"] > 0)
            dist_tid = next(c["track_id"] for c in cands if c["y_world"] < 0)

            def llm_fn(msgs: list[dict[str, Any]], _idx: int) -> dict[str, Any]:
                sys_msg = msgs[0]["content"]
                if "人物身份视觉核验器" in sys_msg:
                    return {
                        "owner_track_id": own_tid,
                        "reject_track_ids": [dist_tid],
                        "confidence": 0.93,
                        "appearance_desc": "橙色冲锋衣",
                        "reason": "VENOM外貌匹配",
                    }
                return {"action": "stop_wait", "ttl_s": 5.0, "reason": "confirmed_owner_hold"}

            sup = StrollSupervisor(
                fast_llm=_ScriptedFastLLM(llm_fn),  # type: ignore[arg-type]
                bb=bb,
                arbiter=arbiter,
                timeline=tl,
                mem=mem,
                follow_base_url=fh.base_url,
                lease_path=fh.lease_path,
                capture_dir=tmp_path / "captures",
                reid_cooldown_s=0.5,
                dual_frame_delay_s=0.0,
            )

            try:
                # Manually set follow runtime active & inject candidates without resetting tracker
                ok, _ = fh.runtime.start(dry_run=False)
                assert ok
                for i in range(2):
                    fh.runtime.ingest_camera_packet(
                        {
                            "seq": 10 + i,
                            "wall_t": t0 + 0.5 + 0.1 * i,
                            "dets": [
                                _make_cam_det(tid=1, x=2.2, y=0.2, sig=sig_owner, bbox=[200, 50, 300, 400]),
                                _make_cam_det(tid=2, x=2.3, y=-0.7, sig=sig_dist, bbox=[360, 60, 460, 400]),
                            ],
                        },
                        wall_now=t0 + 0.5 + 0.1 * i,
                    )
                    fh.runtime.process_packet(
                        _make_sensor_pkt(
                            seq=10 + i,
                            t_lidar=t0 + 0.5 + 0.1 * i,
                            clusters=[
                                {"x": 2.2, "y": 0.2, "w": 0.45, "h": 1.72, "n": 40},
                                {"x": 2.3, "y": -0.7, "w": 0.45, "h": 1.72, "n": 40},
                            ],
                            uwb_dist=2.1,
                            uwb_yaw=3.14,
                        ),
                        wall_now=t0 + 0.5 + 0.1 * i,
                    )

                cands_now = fh.runtime.get_rua_state()["candidates"]
                own_tid = next(c["track_id"] for c in cands_now if c["y_world"] > 0)
                dist_tid = next(c["track_id"] for c in cands_now if c["y_world"] < 0)

                sup._active = True
                res = await sup.step_once(now=20.0)
                assert "reid:confirmed" in res["events"]
                actions = [(f["action"], f["track_id"]) for f in sup.feedback_history]
                assert ("reject", dist_tid) in actions
                assert ("confirm", own_tid) in actions

                st_after = fh.runtime.get_rua_state()
                owner_cand = next(c for c in st_after["candidates"] if c["track_id"] == own_tid)
                assert owner_cand["is_owner"] is True
                venom_owner = mem.get_owner_appearance("owner")
                assert venom_owner is not None
                assert own_tid in (venom_owner["metadata"].get("track_id_history") or [])
            finally:
                await sup.close()
                await bb.stop()
                fh.close()
                writer.close()
                mem.close()

        asyncio.run(_run())

    def test_lead_ahead_2s_lookahead_detects_barrier_and_alerts(self, tmp_path: Path) -> None:
        async def _run() -> None:
            shm_path = tmp_path / "head.bin"
            writer = ShmRGBDWriter(str(shm_path), 320, 240)
            rgb = np.full((240, 320, 3), 160, dtype=np.uint8)
            cv2.rectangle(rgb, (40, 100), (280, 120), (220, 30, 30), -1)  # warning bar on glass door
            depth = np.full((240, 320), 3500, dtype=np.uint16)
            writer.write(rgb, depth, 300.0, 300.0, 160.0, 120.0, wall_t=time.time())

            fh = _FollowHarness(tmp_path, shm_path)
            mem = MemoryEPM(tmp_path / "mem.sqlite")
            tl = CanonicalTimeline(tmp_path / "traces")
            arbiter = ChannelArbiter()
            bb = WorldStateBlackboard(
                follow_base_url=fh.base_url,
                head_shm_path=str(shm_path),
                wrist_shm_path=str(shm_path),
            )
            spoken: list[str] = []

            async def on_speak(txt: str) -> None:
                spoken.append(txt)

            def llm_fn(msgs: list[dict[str, Any]], _idx: int) -> dict[str, Any]:
                if "领跑前瞻视觉安全哨兵" in msgs[0]["content"]:
                    return {
                        "hazard_detected": True,
                        "hazard_type": "closed_glass_door",
                        "confidence": 0.92,
                        "pull_side": "right",
                        "spoken_warning": "小心，前面有一扇关闭的玻璃门，我先靠边停下。",
                        "reason": "红色警示条与反光玻璃门封闭走廊",
                    }
                return {"action": "lead_dir", "yaw_deg": 0.0, "dist_m": 4.0}

            sup = StrollSupervisor(
                fast_llm=_ScriptedFastLLM(llm_fn),  # type: ignore[arg-type]
                bb=bb,
                arbiter=arbiter,
                timeline=tl,
                mem=mem,
                follow_base_url=fh.base_url,
                lease_path=fh.lease_path,
                capture_dir=tmp_path / "captures",
                speak_callback=on_speak,
                lookahead_interval_s=2.0,
                dual_frame_delay_s=0.0,
            )

            try:
                await sup.start_stroll(dry_run=False)
                if sup._task is not None and not sup._task.done():
                    sup._task.cancel()
                    await asyncio.gather(sup._task, return_exceptions=True)
                    sup._task = None
                t0 = time.time()
                sig_own = [0.8, 0.2, 0, 0, 0, 0, 0, 0] + [0, 0, 0, 0.8, 0.2, 0, 0, 0]
                fh.runtime.ingest_camera_packet(
                    {"seq": 1, "wall_t": t0, "dets": [_make_cam_det(tid=1, x=2.0, y=0.0, sig=sig_own)]},
                    wall_now=t0,
                )
                fh.runtime.process_packet(
                    _make_sensor_pkt(seq=1, t_lidar=t0, clusters=[{"x": 2.0, "y": 0.0, "w": 0.45, "h": 1.72, "n": 40}]),
                    wall_now=t0,
                )
                # Put FollowHostRuntime into LEAD_AHEAD
                fh.runtime.submit_rua_intent({"action": "lead_dir", "yaw_deg": 0.0, "dist_m": 4.0, "frame": "base_link"})
                fh.runtime.process_packet(
                    _make_sensor_pkt(seq=2, t_lidar=t0 + 0.1, clusters=[{"x": 2.0, "y": 0.0, "w": 0.45, "h": 1.72, "n": 40}]),
                    wall_now=t0 + 0.1,
                )
                assert fh.runtime.get_rua_state()["state"] == "LEAD_AHEAD"

                base_m = time.monotonic() + 100.0
                sup._last_lookahead_t = base_m
                # Before 2.0 s interval: lookahead does not fire
                r_early = await sup.step_once(now=base_m + 1.0)
                assert r_early["events"] == []

                # At >= 2.0 s interval: lookahead fires -> submits "check_in" + spoken alert
                r_due = await sup.step_once(now=base_m + 2.1)
                assert "lookahead:True" in r_due["events"]
                assert sup.intent_history[-1]["action"] == "check_in"
                fh.runtime.control_tick(wall_now=t0 + 0.2)
                assert fh.runtime.get_rua_state()["state"] == "CHECK_IN"
                assert len(sup.lookahead_alerts) == 1
                assert any("玻璃门" in s for s in spoken)
            finally:
                await sup.close()
                await bb.stop()
                fh.close()
                writer.close()
                mem.close()

        asyncio.run(_run())


# =============================================================================
# 3. Bidirectional FOLLOW <-> NAV Handover (Zero (0,0,0) UDP 9998 Overwrite)
# =============================================================================


class TestFollowNavBidirectionalHandover:
    def test_motion_lease_file_env_override_and_atomic_handover(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        lease_file = tmp_path / "env_lease.json"
        monkeypatch.setenv("AS2_MOTION_LEASE_PATH", str(lease_file))

        mf = MotionLeaseFile()
        assert mf.lease_path == lease_file
        assert mf.current_owner() is None

        ok, holder = mf.acquire("FOLLOW", ttl_s=10.0, reason="test_follow")
        assert ok and holder == "FOLLOW"
        assert mf.current_owner() == "FOLLOW"

        # Non-forced NAV acquire fails while FOLLOW is active
        ok_noforce, cur = mf.acquire("NAV", ttl_s=10.0, force=False)
        assert not ok_noforce and cur == "FOLLOW"

        # Forced NAV preemption succeeds atomically
        ok_force, cur2 = mf.acquire("NAV", ttl_s=10.0, force=True, reason="nav_preempt")
        assert ok_force and cur2 == "NAV"
        assert mf.current_owner() == "NAV"

        # Release NAV -> IDLE -> current_owner() is None
        assert mf.release("NAV", reason="done") is True
        assert mf.current_owner() is None

    def test_nav_preemption_emits_zero_udp9998_packets_and_clean_return_to_follow(self, tmp_path: Path) -> None:
        async def _run() -> None:
            shm_path = tmp_path / "head.bin"
            writer = ShmRGBDWriter(str(shm_path), 320, 240)
            writer.write(np.zeros((240, 320, 3), dtype=np.uint8), np.full((240, 320), 2000, dtype=np.uint16), 300, 300, 160, 120)

            fh = _FollowHarness(tmp_path, shm_path)
            mem = MemoryEPM(tmp_path / "mem.sqlite")
            tl = CanonicalTimeline(tmp_path / "traces")
            arbiter = ChannelArbiter()
            bb = WorldStateBlackboard(
                follow_base_url=fh.base_url,
                head_shm_path=str(shm_path),
                wrist_shm_path=str(shm_path),
            )

            sup = StrollSupervisor(
                fast_llm=_ScriptedFastLLM(lambda *_a: {"action": "stop_wait"}),  # type: ignore[arg-type]
                bb=bb,
                arbiter=arbiter,
                timeline=tl,
                mem=mem,
                follow_base_url=fh.base_url,
                lease_path=fh.lease_path,
                capture_dir=tmp_path / "captures",
            )

            try:
                res = await sup.start_stroll(dry_run=False)
                assert res["status"] == "succeeded"
                assert sup.lease_file.current_owner() == "FOLLOW"

                # Feed packets while FOLLOW is active
                t0 = time.time()
                fh.runtime.process_packet(_make_sensor_pkt(seq=1, t_lidar=t0), wall_now=t0)
                fh.runtime.control_tick(wall_now=t0 + 0.05)

                # Record sink count right before NAV preemption
                count_before_nav = len(fh.sink.history)

                # Simulate ChannelArbiter preemption when navigate_to acquires ["base"]
                nav_inv, err = await arbiter.acquire_channels(
                    ["base"], owner="navigate_to", expected_epoch=arbiter.epoch, preempt=True
                )
                assert err is None and nav_inv is not None
                assert sup.lease_file.current_owner() == "NAV"
                assert sup.paused_for_nav is True

                # FollowHostRuntime ticks during NAV lease MUST emit ZERO packets (no (0,0,0) overwrite!)
                fh.runtime.process_packet(_make_sensor_pkt(seq=2, t_lidar=t0 + 0.2), wall_now=t0 + 0.2)
                fh.runtime.control_tick(wall_now=t0 + 0.25)
                fh.runtime.check_watchdog(wall_now=t0 + 1.5)
                assert len(fh.sink.history) == count_before_nav, (
                    f"follow_ant sent UDP packets during NAV preemption: {fh.sink.history[count_before_nav:]}"
                )
                assert fh.runtime.get_rua_state()["yielded_to_nav"] is True

                # Even calling stop_stroll while NAV holds lease must NOT call /follow/stop or overwrite (0,0,0)
                await sup.stop_stroll(release_lease=True)
                assert len(fh.sink.history) == count_before_nav
                assert sup.lease_file.current_owner() == "NAV"

                # Release arbiter base channel & hand back NAV -> FOLLOW cleanly
                await arbiter.release_channels(["base"], nav_inv)
                res_back = await sup.resume_stroll(dry_run=False)
                assert res_back["status"] == "succeeded"
                assert sup.lease_file.current_owner() == "FOLLOW"
                assert sup.active is True
                assert sup.paused_for_nav is False
                assert fh.runtime.get_rua_state()["active"] is True
                assert fh.runtime.get_rua_state()["yielded_to_nav"] is False
            finally:
                await sup.close()
                await bb.stop()
                fh.close()
                writer.close()
                mem.close()

        asyncio.run(_run())


# =============================================================================
# 4. Gate 2 Adversarial Challenger Regressions
# =============================================================================


class TestChallengerRegressions:
    def test_motion_lease_file_multi_instance_same_pid_concurrent_writes(self, tmp_path: Path) -> None:
        lease_path = tmp_path / "shared_lease.json"
        writers = [
            MotionLeaseFile(lease_path),
            MotionLeaseFile(lease_path),
            MotionLeaseArbiter(str(lease_path)),
            MotionLeaseArbiter(str(lease_path)),
        ]
        errors: list[str] = []

        def _worker(obj: Any, owner: str) -> None:
            for i in range(100):
                try:
                    obj.acquire(owner, ttl_s=5.0, force=True, reason=f"stress_{i}")
                except Exception as exc:  # pragma: no cover - regression failure path
                    errors.append(f"{owner}:{exc!r}")

        threads = [threading.Thread(target=_worker, args=(w, f"W{idx}")) for idx, w in enumerate(writers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == [], f"Same-PID multi-instance lease write race: {errors[:5]}"
        assert MotionLeaseFile(lease_path).current_owner() is not None

    def test_stroll_supervisor_non_numeric_vlm_fields_do_not_crash(self, tmp_path: Path) -> None:
        async def _run() -> None:
            shm_path = tmp_path / "head.bin"
            writer = ShmRGBDWriter(str(shm_path), 320, 240)
            writer.write(
                np.full((240, 320, 3), 120, dtype=np.uint8),
                np.full((240, 320), 2000, dtype=np.uint16),
                300.0, 300.0, 160.0, 120.0,
            )
            fh = _FollowHarness(tmp_path, shm_path)
            mem = MemoryEPM(tmp_path / "mem.sqlite")
            tl = CanonicalTimeline(tmp_path / "traces")
            arbiter = ChannelArbiter()
            bb = WorldStateBlackboard(follow_base_url=fh.base_url, head_shm_path=str(shm_path), wrist_shm_path=str(shm_path))

            replies = iter([
                '{"action": "lead_dir", "yaw_deg": "left", "dist_m": "far"}',
                '{"action": "lead_to", "x": "ahead", "y": 0.0}',
                '{"hazard_detected": true, "confidence": "high", "hazard_type": "closed_glass_door"}',
            ])
            sup = StrollSupervisor(
                fast_llm=_ScriptedFastLLM(lambda *_a: next(replies, '{"action":"stop_wait"}')),  # type: ignore[arg-type]
                bb=bb, arbiter=arbiter, timeline=tl, mem=mem,
                follow_base_url=fh.base_url, lease_path=fh.lease_path,
                capture_dir=tmp_path / "captures",
                poll_interval_s=0.15, decision_cooldown_s=0.4, dual_frame_delay_s=0.0,
            )
            try:
                await sup.start_stroll(dry_run=True)
                if sup._task is not None and not sup._task.done():
                    sup._task.cancel()
                    await asyncio.gather(sup._task, return_exceptions=True)
                    sup._task = None

                t0 = time.time()
                sig = [0.8, 0.2] + [0.0] * 14
                fh.runtime.ingest_camera_packet(
                    {"seq": 1, "wall_t": t0, "dets": [_make_cam_det(tid=1, x=2.0, y=0.0, sig=sig)]},
                    wall_now=t0,
                )
                fh.runtime.process_packet(
                    _make_sensor_pkt(seq=1, t_lidar=t0, clusters=[{"x": 2.0, "y": 0.0, "w": 0.45, "h": 1.72, "n": 40}]),
                    wall_now=t0,
                )

                base_m = time.monotonic() + 10.0
                sup.submit_user_prompt("往左走")
                r1 = await sup.step_once(now=base_m)
                assert r1["status"] == "ok"

                sup.submit_user_prompt("去前面")
                r2 = await sup.step_once(now=base_m + 2.0)
                assert r2["status"] == "ok"

                # Force LEAD_AHEAD for lookahead check with non-numeric confidence
                fh.runtime.submit_rua_intent({"action": "lead_dir", "yaw_deg": 0.0, "dist_m": 4.0, "frame": "base_link"})
                fh.runtime.process_packet(
                    _make_sensor_pkt(seq=2, t_lidar=t0 + 0.1, clusters=[{"x": 2.0, "y": 0.0, "w": 0.45, "h": 1.72, "n": 40}]),
                    wall_now=t0 + 0.1,
                )
                sup._last_lookahead_t = base_m
                r3 = await sup.step_once(now=base_m + 4.5)
                assert r3["status"] == "ok"
            finally:
                await sup.close()
                await bb.stop()
                fh.close()
                writer.close()
                mem.close()

        asyncio.run(_run())

    def test_stroll_supervisor_epoch_bump_and_estop_mid_adjudication_suppress_stale_intent(self, tmp_path: Path) -> None:
        async def _run() -> None:
            shm_path = tmp_path / "head.bin"
            writer = ShmRGBDWriter(str(shm_path), 320, 240)
            writer.write(
                np.full((240, 320, 3), 120, dtype=np.uint8),
                np.full((240, 320), 2000, dtype=np.uint16),
                300.0, 300.0, 160.0, 120.0,
            )
            fh = _FollowHarness(tmp_path, shm_path)
            mem = MemoryEPM(tmp_path / "mem.sqlite")
            tl = CanonicalTimeline(tmp_path / "traces")
            arbiter = ChannelArbiter()
            bb = WorldStateBlackboard(follow_base_url=fh.base_url, head_shm_path=str(shm_path), wrist_shm_path=str(shm_path))

            entered_llm = asyncio.Event()
            release_llm = asyncio.Event()

            class _SlowLLM:
                async def chat(self, _msgs: list[dict[str, Any]], **_kw: Any) -> LLMResponse:
                    entered_llm.set()
                    await release_llm.wait()
                    return LLMResponse(
                        content='{"action": "lead_dir", "yaw_deg": 20.0, "dist_m": 3.0}',
                        finish_reason="stop",
                        elapsed_s=0.05,
                    )

            sup = StrollSupervisor(
                fast_llm=_SlowLLM(),  # type: ignore[arg-type]
                bb=bb, arbiter=arbiter, timeline=tl, mem=mem,
                follow_base_url=fh.base_url, lease_path=fh.lease_path,
                capture_dir=tmp_path / "captures",
                poll_interval_s=0.15, decision_cooldown_s=0.4, dual_frame_delay_s=0.0,
            )
            try:
                await sup.start_stroll(dry_run=True)
                if sup._task is not None and not sup._task.done():
                    sup._task.cancel()
                    await asyncio.gather(sup._task, return_exceptions=True)
                    sup._task = None

                t0 = time.time()
                sig = [0.8, 0.2] + [0.0] * 14
                fh.runtime.ingest_camera_packet(
                    {"seq": 1, "wall_t": t0, "dets": [_make_cam_det(tid=1, x=2.0, y=0.0, sig=sig)]},
                    wall_now=t0,
                )
                fh.runtime.process_packet(
                    _make_sensor_pkt(seq=1, t_lidar=t0, clusters=[{"x": 2.0, "y": 0.0, "w": 0.45, "h": 1.72, "n": 40}]),
                    wall_now=t0,
                )

                # 1. Epoch bump while fast_llm.chat is in flight -> stale intent MUST be dropped
                sup.submit_user_prompt("往前走")
                t_ep = asyncio.create_task(sup.step_once(now=time.monotonic() + 10.0))
                await entered_llm.wait()
                await arbiter.bump_epoch("user_interrupt")
                release_llm.set()
                await t_ep
                assert sup.intent_history == [], f"Stale intent fired after epoch bump: {sup.intent_history}"

                # 2. L0 E-Stop while fast_llm.chat is in flight -> stroll stops cleanly and fires zero stale intents
                entered_llm.clear()
                release_llm.clear()
                sup.submit_user_prompt("往左走")
                t_es = asyncio.create_task(sup.step_once(now=time.monotonic() + 20.0))
                await entered_llm.wait()
                await arbiter.estop_all("l0_estop")
                release_llm.set()
                await t_es
                assert sup.active is False
                assert sup.intent_history == [], f"Stale intent fired after L0 E-Stop: {sup.intent_history}"
            finally:
                await sup.close()
                await bb.stop()
                fh.close()
                writer.close()
                mem.close()

        asyncio.run(_run())

    def test_person_pose_geometry_nan_keypoints_do_not_crash(self) -> None:
        from as2_follow_host.person_pose_geometry import PoseHistoryTracker, extract_person_pose_features

        depth = np.full((240, 320), 2200, dtype=np.uint16)
        kp_bad = np.full((17, 3), np.nan, dtype=np.float32)
        kp_bad[0] = [np.inf, -np.inf, 0.9]
        kp_bad[5] = [140.0, 90.0, 0.9]
        kp_bad[6] = [180.0, 90.0, 0.9]
        res = extract_person_pose_features(
            keypoints_xyc=kp_bad,
            depth_u16=depth,
            intrinsics=(300.0, 300.0, 160.0, 120.0),
            depth_scale=0.001,
            cam_extrinsic=(0.30, 0.04, 0.30, 0.0),
            bbox_xyxy=(100.0, 40.0, 200.0, 220.0),
            history=PoseHistoryTracker(),
            track_id=1,
            now=1.0,
        )
        assert res["posture_hint"] in (
            "standing_still", "walking", "looking_down",
            "pointing_left", "pointing_right", "pointing_forward",
        )

    def test_l0_estop_stops_stroll_and_releases_lease_without_nav(self, tmp_path: Path) -> None:
        async def _run() -> None:
            shm_path = tmp_path / "head.bin"
            writer = ShmRGBDWriter(str(shm_path), 320, 240)
            writer.write(
                np.full((240, 320, 3), 120, dtype=np.uint8),
                np.full((240, 320), 2000, dtype=np.uint16),
                300.0, 300.0, 160.0, 120.0,
            )
            fh = _FollowHarness(tmp_path, shm_path)
            mem = MemoryEPM(tmp_path / "mem.sqlite")
            tl = CanonicalTimeline(tmp_path / "traces")
            arbiter = ChannelArbiter()
            bb = WorldStateBlackboard(follow_base_url=fh.base_url, head_shm_path=str(shm_path), wrist_shm_path=str(shm_path))
            fast_llm = _ScriptedFastLLM(lambda _m, _i: {"action": "stop_wait", "ttl_s": 4.0})
            sup = StrollSupervisor(
                fast_llm=fast_llm,  # type: ignore[arg-type]
                bb=bb, arbiter=arbiter, timeline=tl, mem=mem,
                follow_base_url=fh.base_url, lease_path=fh.lease_path,
                capture_dir=tmp_path / "captures",
                poll_interval_s=0.15, decision_cooldown_s=0.4, dual_frame_delay_s=0.0,
            )
            reg = ECMRegistry(arbiter)
            rea = REARuntime(
                slow_llm=fast_llm, fast_llm=fast_llm,  # type: ignore[arg-type]
                registry=reg, bb=bb, arbiter=arbiter, timeline=tl, mem=mem,
                stroll_supervisor=sup,
            )
            talker = FullDuplexTalker(arbiter=arbiter, bb=bb, timeline=tl, runtime=rea)
            try:
                await sup.start_stroll(dry_run=False)
                assert sup.active is True
                assert MotionLeaseFile(fh.lease_path).current_owner() == "FOLLOW"

                res = await talker.handle_utterance("停下")
                assert res["route"] == "l0_estop"
                assert sup.active is False
                assert sup.paused_for_nav is False
                assert arbiter.estopped is True
                owner = MotionLeaseFile(fh.lease_path).current_owner()
                assert owner is None and owner != "NAV"
            finally:
                await rea.stop()
                await sup.close()
                await bb.stop()
                fh.close()
                writer.close()
                mem.close()

        asyncio.run(_run())

    def test_talker_routes_stroll_hint_vs_system2_async_task(self, tmp_path: Path) -> None:
        async def _run() -> None:
            shm_path = tmp_path / "head.bin"
            writer = ShmRGBDWriter(str(shm_path), 320, 240)
            writer.write(
                np.full((240, 320, 3), 120, dtype=np.uint8),
                np.full((240, 320), 2000, dtype=np.uint16),
                300.0, 300.0, 160.0, 120.0,
            )
            fh = _FollowHarness(tmp_path, shm_path)
            mem = MemoryEPM(tmp_path / "mem.sqlite")
            tl = CanonicalTimeline(tmp_path / "traces")
            arbiter = ChannelArbiter()
            bb = WorldStateBlackboard(follow_base_url=fh.base_url, head_shm_path=str(shm_path), wrist_shm_path=str(shm_path))
            fast_llm = _ScriptedFastLLM(
                lambda _m, _i: {"action": "lead_dir", "yaw_deg": 90.0, "dist_m": 3.0, "reason": "user_left"}
            )
            slow_llm = _ScriptedFastLLM(lambda _m, _i: "好的，我去客厅茶几拿水。")
            sup = StrollSupervisor(
                fast_llm=fast_llm,  # type: ignore[arg-type]
                bb=bb, arbiter=arbiter, timeline=tl, mem=mem,
                follow_base_url=fh.base_url, lease_path=fh.lease_path,
                capture_dir=tmp_path / "captures",
                poll_interval_s=0.15, decision_cooldown_s=0.4, dual_frame_delay_s=0.0,
            )
            reg = ECMRegistry(arbiter)
            rea = REARuntime(
                slow_llm=slow_llm, fast_llm=fast_llm,  # type: ignore[arg-type]
                registry=reg, bb=bb, arbiter=arbiter, timeline=tl, mem=mem,
                stroll_supervisor=sup,
            )
            talker = FullDuplexTalker(arbiter=arbiter, bb=bb, timeline=tl, runtime=rea)
            task_to_await: asyncio.Task[Any] | None = None
            try:
                await sup.start_stroll(dry_run=False)
                if sup._task is not None and not sup._task.done():
                    sup._task.cancel()
                    await asyncio.gather(sup._task, return_exceptions=True)
                    sup._task = None

                t0 = time.time()
                sig = [0.8, 0.2] + [0.0] * 14
                fh.runtime.ingest_camera_packet(
                    {"seq": 1, "wall_t": t0, "dets": [_make_cam_det(tid=1, x=2.0, y=0.0, sig=sig)]},
                    wall_now=t0,
                )
                fh.runtime.process_packet(
                    _make_sensor_pkt(seq=1, t_lidar=t0, clusters=[{"x": 2.0, "y": 0.0, "w": 0.45, "h": 1.72, "n": 40}]),
                    wall_now=t0,
                )

                ep0 = arbiter.epoch
                res_hint = await talker.handle_utterance("往左边走一点")
                assert res_hint["route"] == "stroll_hint"
                assert arbiter.epoch == ep0
                assert sup._pending_user_prompt == "往左边走一点"
                assert MotionLeaseFile(fh.lease_path).current_owner() == "FOLLOW"

                await sup.step_once(now=time.monotonic() + 10.0)
                assert sup._pending_user_prompt == ""
                assert len(sup.intent_history) == 1 and sup.intent_history[0]["action"] == "lead_dir"
                assert MotionLeaseFile(fh.lease_path).current_owner() == "FOLLOW"

                res_task = await talker.handle_utterance("去客厅茶几拿水")
                assert res_task["route"] == "system2_async"
                assert arbiter.epoch > ep0
                task_to_await = res_task.get("task")  # type: ignore[assignment]
                if task_to_await is not None:
                    await asyncio.wait_for(task_to_await, timeout=5.0)
            finally:
                if task_to_await is not None and not task_to_await.done():
                    task_to_await.cancel()
                    await asyncio.gather(task_to_await, return_exceptions=True)
                await rea.stop()
                await sup.close()
                await bb.stop()
                fh.close()
                writer.close()
                mem.close()

        asyncio.run(_run())
