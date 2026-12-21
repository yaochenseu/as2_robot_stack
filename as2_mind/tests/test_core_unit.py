"""Comprehensive offline unit tests for as2_mind (Requirement R3 / SPEC §3.1).

100% offline: zero real network calls, zero live sim_daemon.py required.
Run via:
    /home/yzc/as2_mind/.venv/bin/python -m pytest /home/yzc/as2_mind/tests/test_core_unit.py -v
"""

from __future__ import annotations

import asyncio
import json
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from as2_mind.core.arbiter import ChannelArbiter
from as2_mind.core.blackboard import BodyEvent, WorldStateBlackboard
from as2_mind.core.runtime_rea import REARuntime
from as2_mind.core.timeline import CanonicalTimeline
from as2_mind.ecm.base import ECMRegistry, ECMTool
from as2_mind.ecm.robot_ecm import RobotHardwareClient
from as2_mind.io.talker import FullDuplexTalker
from as2_mind.memory.memory_epm import MemoryEPM
from as2_mind.perception.pixel_to_3d import project_world_to_pixel, unproject_pixel
from as2_mind.perception.shm_reader import (
    HEADER_FMT,
    HEADER_SIZE,
    SHM_MAGIC,
    SHM_VERSION,
    ShmRGBDReader,
    ShmRGBDWriter,
)
from as2_mind.perception.spatial_prompts import (
    annotate_head_with_reachability,
    annotate_wrist_closeup,
    compose_dual_view,
    load_calibration,
)
from as2_mind.providers.llm_client import ModelProfile, MultimodalLLMClient


# =============================================================================
# 1. CanonicalTimeline
# =============================================================================


class TestCanonicalTimeline:
    def test_window_image_cap_and_zero_ms_fold(self, tmp_path: Path) -> None:
        tl = CanonicalTimeline(trace_dir=tmp_path / "traces", max_trunk_entries=28)
        win = tl.open_event(intent="push_green_bottle", epoch=1, tier_used="T0_RUA", mission_id="ms_01")
        assert win.max_window_images == 2

        for i in range(4):
            win.record_step(
                action="move_arm_eef",
                params={"step": i, "x": 0.4 + 0.05 * i},
                result={"status": "failed" if i == 0 else "succeeded", "failure_code": "unreachable" if i == 0 else None},
                image_path=f"/tmp/fake_img_{i}.jpg",
            )

        assert len(win.steps) == 4
        assert win.recent_image_paths == ["/tmp/fake_img_2.jpg", "/tmp/fake_img_3.jpg"]
        assert len(win.tried_params) == 1

        t0 = time.perf_counter()
        card = tl.fold_active_event(
            status="succeeded",
            summary="将绿色瓶子向左推了15cm",
            location_hint="客厅茶几",
            cycle_id=42,
        )
        fold_ms = (time.perf_counter() - t0) * 1000.0

        assert fold_ms < 5.0, f"0 ms fold took {fold_ms:.3f} ms (>= 5 ms)"
        assert card is not None
        assert tl.active_window is None
        assert len(tl.entries) == 1
        assert tl.entries[0].kind == "folded_event"
        assert tl.entries[0].card is card

        trace_file = Path(card.raw_trace_path)
        assert trace_file.exists()
        assert trace_file.parent == tmp_path / "traces"
        lines = trace_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 5  # 1 header + 4 steps
        header = json.loads(lines[0])
        assert header["event_id"] == card.event_id
        assert header["status"] == "succeeded"

        kinds = {ptr.kind for ptr in card.key_evidence}
        assert kinds == {"dual_rgb", "step_trace_jsonl"}
        for ptr in card.key_evidence:
            assert ptr.pointer_id in tl.evidence_index

    def test_auto_fold_on_overlapping_open_event(self, tmp_path: Path) -> None:
        tl = CanonicalTimeline(trace_dir=tmp_path / "traces")
        first = tl.open_event(intent="pick_blue_cup", epoch=1)
        first.record_step("get_rgbd", {"camera": "both"}, {"status": "succeeded"})

        second = tl.open_event(intent="press_elevator", epoch=2)
        assert tl.active_window is second
        assert second.event_id != first.event_id
        assert len(tl.entries) == 1
        folded = tl.entries[0].card
        assert folded is not None
        assert folded.event_id == first.event_id
        assert folded.status == "interrupted"
        assert folded.failure_code == "interrupted"

    def test_shared_continuous_trunk_and_sliding_truncation(self, tmp_path: Path) -> None:
        tl = CanonicalTimeline(trace_dir=tmp_path / "traces", max_trunk_entries=5)
        taboo_text = "千万不要碰红色的热杯子！"
        tl.append("user_utterance", taboo_text, epoch=1, speaker="user")
        tl.append("assistant_reply", "好的，记住绝不碰红杯子。", epoch=1, speaker="robot")

        s2_msgs = tl.render_for_system2(
            system_prompt="SYS2",
            world_summary="floor1",
            memory_context="empty",
            mission_context="none",
        )
        s1_msgs = tl.render_for_system1_rua(
            system_prompt="SYS1",
            subgoal="推绿瓶子",
            world_summary="floor1",
            live_image_paths=[],
            step_idx=1,
            max_steps=7,
        )
        assert taboo_text in s2_msgs[1]["content"]
        assert taboo_text in s1_msgs[1]["content"]

        # Exceed max_trunk_entries=5 and verify sliding window truncation
        for idx in range(8):
            tl.append("system_note", f"note_{idx}", epoch=1, speaker="system")

        assert len(tl.entries) == 5
        kept_texts = [e.text for e in tl.entries]
        assert kept_texts == [f"note_{i}" for i in range(3, 8)]
        assert taboo_text not in tl.render_trunk_text(limit=20)


# =============================================================================
# 2. ChannelArbiter & ECMRegistry
# =============================================================================


class TestChannelArbiterAndECM:
    def test_base_and_arm_non_mutex_concurrency(self) -> None:
        async def _run() -> None:
            arbiter = ChannelArbiter()
            inv_base, err_base = await arbiter.acquire_channels(["base"], owner="navigate_to", expected_epoch=arbiter.epoch)
            inv_arm, err_arm = await arbiter.acquire_channels(["arm_can0"], owner="pick_at_3d", expected_epoch=arbiter.epoch)

            assert err_base is None and inv_base is not None
            assert err_arm is None and inv_arm is not None
            leases = arbiter.snapshot()["leases"]
            assert leases["base"]["owner"] == "navigate_to"
            assert leases["arm_can0"]["owner"] == "pick_at_3d"

        asyncio.run(_run())

    def test_same_channel_preemption_and_ghost_isolation(self) -> None:
        async def _run() -> None:
            arbiter = ChannelArbiter()
            stopped_old = False

            async def stop_old() -> None:
                nonlocal stopped_old
                stopped_old = True

            old_inv, err1 = await arbiter.acquire_channels(
                ["base"], owner="follow_uwb", expected_epoch=arbiter.epoch, stop_callback=stop_old
            )
            assert err1 is None and old_inv is not None

            new_inv, err2 = await arbiter.acquire_channels(
                ["base"], owner="navigate_to", expected_epoch=arbiter.epoch, preempt=True
            )
            assert err2 is None and new_inv is not None and new_inv != old_inv
            assert stopped_old is True
            assert arbiter.snapshot()["leases"]["base"]["owner"] == "navigate_to"
            assert arbiter.is_valid_epoch(arbiter.epoch, old_inv) is False

            ghost = arbiter.filter_receipt(old_inv, arbiter.epoch, {"status": "succeeded"})
            assert ghost.ghost_dropped is True
            assert ghost.status == "ghost_dropped"
            assert ghost.failure_code == "epoch_stale"

        asyncio.run(_run())

    def test_read_only_tools_bypass_busy_channels_and_estop(self) -> None:
        async def _run() -> None:
            arbiter = ChannelArbiter()
            reg = ECMRegistry(arbiter)

            async def ro_handler(args: dict[str, Any], _ep: int) -> dict[str, Any]:
                return {"status": "succeeded", "echo": args.get("q", "")}

            reg.register(
                ECMTool(
                    name="ro_probe",
                    description="read only",
                    parameters={"type": "object", "properties": {}},
                    tier="T0",
                    access_mode="READ_ONLY",
                    channels_required=[],
                    blocking_mode="INSTANT",
                    handler=ro_handler,
                )
            )

            # Both channels occupied
            await arbiter.acquire_channels(["base"], owner="nav", expected_epoch=arbiter.epoch)
            await arbiter.acquire_channels(["arm_can0"], owner="arm", expected_epoch=arbiter.epoch)
            r1 = await reg.execute("ro_probe", {"q": "busy"}, arbiter.epoch)
            assert r1.status == "succeeded"
            assert r1.data["echo"] == "busy"

            # Estopped
            await arbiter.estop_all("test_estop")
            assert arbiter.estopped is True
            r2 = await reg.execute("ro_probe", {"q": "estop"}, arbiter.epoch)
            assert r2.status == "succeeded"
            assert r2.data["echo"] == "estop"

        asyncio.run(_run())

    def test_bump_epoch_quarantines_and_filters_ghost_receipt(self) -> None:
        async def _run() -> None:
            arbiter = ChannelArbiter()
            ep1 = arbiter.epoch
            inv_id, err = await arbiter.acquire_channels(["arm_can0"], owner="move_arm_eef", expected_epoch=ep1)
            assert err is None and inv_id is not None

            ep2 = await arbiter.bump_epoch("user_redirect")
            assert ep2 == ep1 + 1
            assert arbiter.is_valid_epoch(ep1, inv_id) is False
            assert arbiter.is_valid_epoch(ep2, inv_id) is False

            rec = arbiter.filter_receipt(inv_id, ep1, {"status": "succeeded", "x": 1.0})
            assert rec.ghost_dropped is True
            assert rec.status == "ghost_dropped"
            assert rec.failure_code == "epoch_stale"
            assert rec.data == {}

        asyncio.run(_run())

    def test_estop_all_latency_callbacks_and_clear_recovery(self) -> None:
        async def _run() -> None:
            events: list[str] = []

            async def hw_estop() -> None:
                events.append("hw_estop")

            async def stop_base() -> None:
                events.append("stop_base")

            async def stop_arm() -> None:
                events.append("stop_arm")

            arbiter = ChannelArbiter(estop_hardware_fn=hw_estop)
            await arbiter.acquire_channels(["base"], owner="nav", expected_epoch=arbiter.epoch, stop_callback=stop_base)
            await arbiter.acquire_channels(["arm_can0"], owner="arm", expected_epoch=arbiter.epoch, stop_callback=stop_arm)

            t0 = time.perf_counter()
            new_ep = await arbiter.estop_all("voice_estop")
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            assert elapsed_ms < 100.0, f"estop_all took {elapsed_ms:.2f} ms (>= 100 ms)"
            assert new_ep == 2
            assert arbiter.estopped is True
            assert events[0] == "hw_estop"
            assert set(events) == {"hw_estop", "stop_base", "stop_arm"}
            assert arbiter.snapshot()["leases"] == {"base": None, "arm_can0": None}

            # Blocked while estopped
            rejected_inv, err = await arbiter.acquire_channels(["base"], owner="nav2", expected_epoch=new_ep)
            assert rejected_inv is None
            assert err == "safety_lock"

            # Recover cleanly
            await arbiter.clear_estop()
            assert arbiter.estopped is False
            ok_inv, ok_err = await arbiter.acquire_channels(["base"], owner="nav2", expected_epoch=arbiter.epoch)
            assert ok_err is None and ok_inv is not None

        asyncio.run(_run())

    @pytest.mark.parametrize("fail_status", ["failed", "blocked"])
    def test_background_async_releases_lease_on_sync_failure(self, fail_status: str) -> None:
        async def _run() -> None:
            arbiter = ChannelArbiter()
            reg = ECMRegistry(arbiter)

            async def failing_async_launch(_args: dict[str, Any], _ep: int) -> dict[str, Any]:
                return {"status": fail_status, "failure_code": "nav_rejected"}

            async def raising_async_launch(_args: dict[str, Any], _ep: int) -> dict[str, Any]:
                raise RuntimeError("ipc timeout")

            async def ok_async_launch(_args: dict[str, Any], _ep: int) -> dict[str, Any]:
                return {"status": "accepted", "background": True}

            reg.register(
                ECMTool(
                    name="bg_fail",
                    description="bg fail",
                    parameters={"type": "object", "properties": {}},
                    tier="T1",
                    access_mode="WRITE",
                    channels_required=["base"],
                    blocking_mode="BACKGROUND_ASYNC",
                    handler=failing_async_launch,
                )
            )
            reg.register(
                ECMTool(
                    name="bg_raise",
                    description="bg raise",
                    parameters={"type": "object", "properties": {}},
                    tier="T1",
                    access_mode="WRITE",
                    channels_required=["base"],
                    blocking_mode="BACKGROUND_ASYNC",
                    handler=raising_async_launch,
                )
            )
            reg.register(
                ECMTool(
                    name="bg_ok",
                    description="bg ok",
                    parameters={"type": "object", "properties": {}},
                    tier="T1",
                    access_mode="WRITE",
                    channels_required=["base"],
                    blocking_mode="BACKGROUND_ASYNC",
                    handler=ok_async_launch,
                )
            )

            r_fail = await reg.execute("bg_fail", {}, arbiter.epoch)
            assert r_fail.status == fail_status
            assert arbiter.snapshot()["leases"]["base"] is None

            r_raise = await reg.execute("bg_raise", {}, arbiter.epoch)
            assert r_raise.status == "failed"
            assert r_raise.failure_code == "hardware_fault"
            assert arbiter.snapshot()["leases"]["base"] is None

            r_ok = await reg.execute("bg_ok", {}, arbiter.epoch)
            assert r_ok.status == "accepted"
            assert arbiter.snapshot()["leases"]["base"]["owner"] == "bg_ok"

        asyncio.run(_run())


# =============================================================================
# 3. MemoryEPM
# =============================================================================


class TestMemoryEPM:
    def test_visual_vs_verbal_strict_separation(self, tmp_path: Path) -> None:
        mem = MemoryEPM(tmp_path / "mem.sqlite")
        try:
            r1 = mem.record_visual_object(
                name="blue_cup",
                floor_id="floor1",
                x=-3.05,
                y=1.45,
                z=0.555,
                room="客厅茶几",
                confidence=0.92,
                image_path="/tmp/cup_v.jpg",
                category="drinkware",
            )
            assert r1["status"] == "visual_created"
            before = mem.query_objects("blue_cup")[0]
            ts_visual = before["last_visual_ts"]
            assert ts_visual is not None

            r2 = mem.record_verbal_object_claim(
                name="blue_cup",
                note="被拿到客厅门口了",
                speaker="user",
                floor_hint="floor1",
                room_hint="客厅门口",
            )
            assert r2["status"] == "verbal_recorded_visual_preserved"

            after = mem.query_objects("blue_cup")[0]
            assert after["visual_floor"] == "floor1"
            assert after["visual_room"] == "客厅茶几"
            assert after["visual_x"] == pytest.approx(-3.05)
            assert after["visual_y"] == pytest.approx(1.45)
            assert after["visual_z"] == pytest.approx(0.555)
            assert after["visual_confidence"] == pytest.approx(0.92)
            assert after["last_visual_ts"] == ts_visual
            assert after["visual_image_path"] == "/tmp/cup_v.jpg"

            assert after["verbal_floor"] == "floor1"
            assert after["verbal_room"] == "客厅门口"
            assert after["verbal_note"] == "被拿到客厅门口了"
            assert after["verbal_speaker"] == "user"
            assert after["last_verbal_ts"] is not None
        finally:
            mem.close()

    def test_commit_before_replace_and_surprise_gating(self, tmp_path: Path) -> None:
        mem = MemoryEPM(tmp_path / "mem.sqlite")
        try:
            # Low confidence rejected without force
            rej = mem.record_visual_object(
                name="green_bottle", floor_id="floor1", x=-3.10, y=1.18, confidence=0.44, force=False
            )
            assert rej["status"] == "rejected_low_confidence"
            assert mem.query_objects("green_bottle") == []

            # Commit valid sighting
            ok = mem.record_visual_object(
                name="green_bottle", floor_id="floor1", x=-3.10, y=1.18, z=0.585, confidence=0.88, force=False
            )
            assert ok["status"] == "visual_created"

            # Low confidence rejected without overwriting existing visual truth
            rej2 = mem.record_visual_object(
                name="green_bottle", floor_id="floor5", x=1.0, y=1.0, confidence=0.30, force=False
            )
            assert rej2["status"] == "rejected_low_confidence"
            row = mem.query_objects("green_bottle")[0]
            assert row["visual_floor"] == "floor1"
            assert row["visual_x"] == pytest.approx(-3.10)

            # Unsurprising move (< 0.35 m, same floor, recent) is gated
            skip = mem.record_visual_object(
                name="green_bottle",
                floor_id="floor1",
                x=-3.20,
                y=1.22,
                z=0.585,
                confidence=0.95,
                surprise_dist_m=0.35,
                surprise_age_s=600.0,
                force=False,
            )
            assert skip["status"] == "skipped_unsurprising"
            row_after_skip = mem.query_objects("green_bottle")[0]
            assert row_after_skip["visual_x"] == pytest.approx(-3.10)

            # Surprising move (>= 0.35 m) commits
            upd = mem.record_visual_object(
                name="green_bottle", floor_id="floor1", x=-2.50, y=1.18, z=0.585, confidence=0.91, force=False
            )
            assert upd["status"] == "visual_committed"
            assert mem.query_objects("green_bottle")[0]["visual_x"] == pytest.approx(-2.50)
        finally:
            mem.close()

    def test_person_confidence_first_rule(self, tmp_path: Path) -> None:
        mem = MemoryEPM(tmp_path / "mem.sqlite")
        try:
            r1 = mem.upsert_person(
                person_id="p_alice",
                name="Alice",
                appearance="white jacket",
                confidence=0.95,
                verified=True,
                floor_id="floor1",
                x=0.5,
                y=1.5,
                notes="owner",
            )
            assert r1["status"] == "updated"

            # Unverified lower-confidence guess must NOT overwrite identity, only spatial last_*
            r2 = mem.upsert_person(
                person_id="p_alice",
                name="Unknown Guest",
                appearance="black coat",
                confidence=0.40,
                verified=False,
                floor_id="floor5",
                x=2.2,
                y=-0.8,
                notes="guess",
            )
            assert r2["status"] == "preserved_verified_identity"

            persons = mem.query_persons("Alice")
            assert len(persons) == 1
            p = persons[0]
            assert p["name"] == "Alice"
            assert p["appearance"] == "white jacket"
            assert p["confidence"] == pytest.approx(0.95)
            assert p["verified"] == 1
            assert p["notes"] == "owner"
            assert p["last_floor"] == "floor5"
            assert p["last_x"] == pytest.approx(2.2)
            assert p["last_y"] == pytest.approx(-0.8)
        finally:
            mem.close()

    def test_basket_single_writer_ledger(self, tmp_path: Path) -> None:
        mem = MemoryEPM(tmp_path / "mem.sqlite")
        try:
            mem.set_basket_item("blue_cup", 1, note="placed_by_executor", wrist_verified=False)
            b1 = mem.get_basket()
            assert len(b1) == 1
            assert b1[0]["item_name"] == "blue_cup"
            assert b1[0]["quantity"] == 1
            assert b1[0]["last_wrist_check_ts"] is None

            mem.set_basket_item("blue_cup", 2, note="wrist_seen", wrist_verified=True)
            b2 = mem.get_basket()
            assert len(b2) == 1
            assert b2[0]["quantity"] == 2
            assert b2[0]["note"] == "wrist_seen"
            assert b2[0]["last_wrist_check_ts"] is not None

            mem.set_basket_item("blue_cup", 0)
            assert mem.get_basket() == []
        finally:
            mem.close()

    def test_rea_route_memory_and_stage1_playbooks(self, tmp_path: Path) -> None:
        mem = MemoryEPM(tmp_path / "mem.sqlite")
        try:
            # Below min_runs=2
            mem.update_route_stats("pick_cup", "pick_at_3d", "T1", succeeded=True, elapsed_s=3.2)
            assert mem.best_route("pick_cup", min_runs=2, min_rate=0.80) is None

            # Now meets min_runs=2 and min_rate=0.80
            mem.update_route_stats("pick_cup", "pick_at_3d", "T1", succeeded=True, elapsed_s=2.8)
            # Lower-rate candidate (1/2 = 0.50 < 0.80)
            mem.update_route_stats("pick_cup", "rua_push", "T0_RUA", succeeded=True, elapsed_s=4.0)
            mem.update_route_stats("pick_cup", "rua_push", "T0_RUA", succeeded=False, elapsed_s=5.0)

            best = mem.best_route("pick_cup", min_runs=2, min_rate=0.80)
            assert best is not None
            assert best["skill_name"] == "pick_at_3d"
            assert best["success_rate"] == pytest.approx(1.0)
            assert best["avg_elapsed_s"] == pytest.approx(3.0)

            # Stage-1 playbooks: identical lesson increments support_count, ordered descending
            pid1 = mem.upsert_playbook(
                lesson="按一楼电梯按钮前先贴靠到(1.30, -20.15)再伸臂",
                scope_room="一楼电梯口",
                scope_object="elevator_btn_up",
                scope_skill="press_elevator",
                verified_params={"x": 1.30, "y": -20.15},
            )
            pid1_again = mem.upsert_playbook(
                lesson="按一楼电梯按钮前先贴靠到(1.30, -20.15)再伸臂",
                scope_room="一楼电梯口",
                scope_object="elevator_btn_up",
                scope_skill="press_elevator",
                verified_params={"x": 1.30, "y": -20.15},
            )
            assert pid1 == pid1_again

            pid2 = mem.upsert_playbook(
                lesson="推茶几瓶子前先避开红杯子",
                scope_room="客厅茶几",
                scope_object="green_bottle",
                scope_skill="rua",
            )
            assert pid2 != pid1

            recalled = mem.recall_playbooks(limit=5)
            assert len(recalled) == 2
            assert recalled[0]["playbook_id"] == pid1
            assert recalled[0]["support_count"] == 2
            assert recalled[1]["playbook_id"] == pid2
            assert recalled[1]["support_count"] == 1
        finally:
            mem.close()


# =============================================================================
# 4. ShmRGBDWriter / ShmRGBDReader + pixel_to_3d + spatial_prompts
# =============================================================================


class TestPerceptionSHMAndProjection:
    def test_shm_writer_reader_roundtrip_48b_and_52b(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(7)
        rgb = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
        depth_mm = rng.integers(200, 4000, size=(480, 640), dtype=np.uint16)

        shm_48 = tmp_path / "head_48.bin"
        writer = ShmRGBDWriter(str(shm_48), width=640, height=480)
        reader = ShmRGBDReader(str(shm_48), camera_name="head")
        try:
            seq = writer.write(rgb, depth_mm, fx=610.5, fy=611.25, cx=319.5, cy=239.5, wall_t=1700000000.125)
            frame = reader.read()
            assert frame is not None
            assert frame.camera == "head"
            assert frame.seq == seq == 1
            assert frame.wall_t == pytest.approx(1700000000.125)
            assert (frame.width, frame.height) == (640, 480)
            assert frame.fx == pytest.approx(610.5, rel=1e-6)
            assert frame.fy == pytest.approx(611.25, rel=1e-6)
            assert frame.cx == pytest.approx(319.5, rel=1e-6)
            assert frame.cy == pytest.approx(239.5, rel=1e-6)
            assert np.array_equal(frame.rgb, rgb)
            assert np.array_equal(frame.depth_mm, depth_mm)
        finally:
            reader.close()
            writer.close()

        # 52-byte padded header compatibility (48B header + 4B alignment pad)
        shm_52 = tmp_path / "wrist_52.bin"
        hdr = struct.pack(HEADER_FMT, SHM_MAGIC, SHM_VERSION, 9, 1700000001.5, 640, 480, 580.0, 580.0, 320.0, 240.0)
        assert len(hdr) == HEADER_SIZE == 48
        shm_52.write_bytes(hdr + b"\x00\x00\x00\x00" + rgb.tobytes() + depth_mm.tobytes())

        reader52 = ShmRGBDReader(str(shm_52), camera_name="wrist")
        try:
            f52 = reader52.read()
            assert f52 is not None
            assert f52.seq == 9
            assert np.array_equal(f52.rgb, rgb)
            assert np.array_equal(f52.depth_mm, depth_mm)
        finally:
            reader52.close()

    @pytest.mark.parametrize("target_frame", ["camera", "world", "arm_base", "base_link"])
    def test_unproject_project_roundtrip_under_2mm(self, tmp_path: Path, target_frame: str) -> None:
        w, h = 640, 480
        fx, fy, cx, cy = 600.0, 600.0, 320.0, 240.0
        u_px, v_px = 260, 195
        depth_val_mm = 1350  # 1.350 m exact

        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        depth_mm = np.full((h, w), depth_val_mm, dtype=np.uint16)
        shm_path = tmp_path / f"cam_{target_frame}.bin"
        writer = ShmRGBDWriter(str(shm_path), width=w, height=h)
        reader = ShmRGBDReader(str(shm_path), camera_name="head")
        try:
            writer.write(rgb, depth_mm, fx=fx, fy=fy, cx=cx, cy=cy, wall_t=10.0)
            frame = reader.read()
            assert frame is not None
        finally:
            reader.close()
            writer.close()

        # Non-trivial 3D camera, arm_base, and robot_base poses
        yaw = np.deg2rad(35.0)
        pitch = np.deg2rad(18.0)
        rz = np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
        ry = np.array([[np.cos(pitch), 0.0, np.sin(pitch)], [0.0, 1.0, 0.0], [-np.sin(pitch), 0.0, np.cos(pitch)]])
        rot_w_cv = rz @ ry
        pos_w = np.array([-2.1, 1.5, 0.45])

        cam_ext = {
            "pos_world": pos_w.tolist(),
            "rot_world_from_cv": rot_w_cv.tolist(),
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            "width": w,
            "height": h,
        }
        arm_base_pose = {"pos_world": [-2.05, 1.48, 0.35], "rot_world": rz.tolist()}
        robot_base_pose = {"pos_world": [-2.13, 1.48, 0.16], "rot_world": rz.tolist()}

        res = unproject_pixel(
            frame=frame,
            u=u_px,
            v=v_px,
            cam_extrinsics=cam_ext,
            target_frame=target_frame,
            arm_base_pose=arm_base_pose,
            robot_base_pose=robot_base_pose,
        )
        assert res is not None
        assert res.frame == target_frame
        p_out = np.array([res.x, res.y, res.z], dtype=np.float64)

        # Convert p_out back to world coordinates using each frame's transform
        if target_frame == "camera":
            p_world = pos_w + rot_w_cv @ p_out
        elif target_frame == "world":
            p_world = p_out
        elif target_frame == "arm_base":
            p_world = np.array(arm_base_pose["pos_world"]) + rz @ p_out
        else:  # base_link
            p_world = np.array(robot_base_pose["pos_world"]) + rz @ p_out

        # Ground-truth world point from pinhole geometry
        z_gt = depth_val_mm / 1000.0
        p_cam_gt = np.array([(u_px - cx) * z_gt / fx, (v_px - cy) * z_gt / fy, z_gt])
        p_world_gt = pos_w + rot_w_cv @ p_cam_gt

        err_m = float(np.linalg.norm(p_world - p_world_gt))
        assert err_m < 0.002, f"Frame {target_frame} round-trip error {err_m * 1000:.3f} mm >= 2 mm"

        # Project back to pixel
        proj = project_world_to_pixel(p_world, cam_ext)
        assert proj == (u_px, v_px)

    def test_median_patch_outlier_robustness_and_zero_depth_none(self, tmp_path: Path) -> None:
        w, h = 640, 480
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        depth_mm = np.full((h, w), 1200, dtype=np.uint16)
        # Single severe outlier at target pixel (300, 220)
        depth_mm[220, 300] = 5900
        # Zero-depth region around (50, 50)
        depth_mm[45:56, 45:56] = 0

        shm_path = tmp_path / "outlier.bin"
        writer = ShmRGBDWriter(str(shm_path), width=w, height=h)
        reader = ShmRGBDReader(str(shm_path), camera_name="head")
        try:
            writer.write(rgb, depth_mm, fx=600.0, fy=600.0, cx=320.0, cy=240.0)
            frame = reader.read()
            assert frame is not None
        finally:
            reader.close()
            writer.close()

        cam_ext = {
            "pos_world": [0.0, 0.0, 0.0],
            "rot_world_from_cv": np.eye(3).tolist(),
            "fx": 600.0,
            "fy": 600.0,
            "cx": 320.0,
            "cy": 240.0,
        }

        res_outlier = unproject_pixel(frame, 300, 220, cam_ext, target_frame="camera", patch_px=5)
        assert res_outlier is not None
        assert res_outlier.depth_m == pytest.approx(1.200, abs=0.001)

        res_zero = unproject_pixel(frame, 50, 50, cam_ext, target_frame="camera", patch_px=5)
        assert res_zero is None

    def test_load_calibration_and_spatial_prompt_shapes(self, tmp_path: Path) -> None:
        # Missing path falls back cleanly to {}
        missing_cal = load_calibration(tmp_path / "does_not_exist.json")
        assert missing_cal == {}

        # Valid calibration file loads cleanly
        cal_path = Path("/home/yzc/as2_mind/config/calibration.json")
        if cal_path.exists():
            cal = load_calibration(cal_path)
            assert "cameras" in cal and "arm" in cal and "basket" in cal

        head_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        wrist_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        cam_ext = {
            "pos_world": [0.0, 0.0, 0.45],
            "rot_world_from_cv": np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float).tolist(),
            "fx": 600.0,
            "fy": 600.0,
            "cx": 320.0,
            "cy": 240.0,
            "width": 640,
            "height": 480,
        }
        arm_pose = {"pos_world": [-0.25, 0.0, 0.35], "rot_world": np.eye(3).tolist()}

        head_bgr = annotate_head_with_reachability(head_rgb, cam_ext, arm_pose)
        wrist_bgr = annotate_wrist_closeup(wrist_rgb)
        dual_bgr = compose_dual_view(head_bgr, wrist_bgr)

        assert head_bgr.shape == (480, 640, 3)
        assert wrist_bgr.shape == (480, 640, 3)
        assert dual_bgr.shape == (480, 1280, 3)


# =============================================================================
# 5. FullDuplexTalker
# =============================================================================


class _FakeRuntime:
    """Offline stub replacing REARuntime for FullDuplexTalker tests."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.release_turn = asyncio.Event()

    async def process_turn(self, trigger_text: str, speaker: str = "user") -> str:
        self.calls.append((trigger_text, speaker))
        await self.release_turn.wait()
        return f"done:{trigger_text}"


class TestFullDuplexTalker:
    @pytest.mark.parametrize("keyword", ["停下", "停！"])
    def test_l0_estop_under_100ms(self, tmp_path: Path, keyword: str) -> None:
        async def _run() -> None:
            hw_stopped = False

            async def hw_estop() -> None:
                nonlocal hw_stopped
                hw_stopped = True

            arbiter = ChannelArbiter(estop_hardware_fn=hw_estop)
            bb = WorldStateBlackboard()
            tl = CanonicalTimeline(tmp_path / "traces")
            rt = _FakeRuntime()
            spoken: list[str] = []

            async def out_cb(msg: str) -> None:
                spoken.append(msg)

            talker = FullDuplexTalker(arbiter, bb, tl, rt, output_callback=out_cb)  # type: ignore[arg-type]
            try:
                # Start an active System 2 turn and open timeline window + channel lease
                await talker.handle_utterance("去客厅拿杯子")
                active_task = talker._active_turn_task
                assert active_task is not None
                await arbiter.acquire_channels(["base"], owner="navigate_to", expected_epoch=arbiter.epoch)
                tl.open_event(intent="navigate_to_table", epoch=arbiter.epoch)
                ep_before = arbiter.epoch

                t0 = time.perf_counter()
                res = await talker.handle_utterance(keyword)
                wall_ms = (time.perf_counter() - t0) * 1000.0

                assert res["route"] == "l0_estop"
                assert wall_ms < 100.0, f"L0 E-Stop took {wall_ms:.2f} ms (>= 100 ms)"
                assert float(res["latency_ms"]) < 100.0
                assert hw_stopped is True
                assert arbiter.estopped is True
                assert arbiter.epoch == ep_before + 1
                assert arbiter.snapshot()["leases"]["base"] is None
                assert tl.active_window is None
                assert any(e.kind == "folded_event" and e.card and e.card.status == "interrupted" for e in tl.entries)

                await asyncio.sleep(0)
                assert active_task.cancelled()
                assert len(spoken) == 1
            finally:
                rt.release_turn.set()
                if talker._active_turn_task and not talker._active_turn_task.done():
                    talker._active_turn_task.cancel()
                    await asyncio.gather(talker._active_turn_task, return_exceptions=True)
                await bb.stop()

        asyncio.run(_run())

    @pytest.mark.parametrize("query", ["你在哪", "你在哪？"])
    def test_l0_quick_status_non_blocking_under_50ms(self, tmp_path: Path, query: str) -> None:
        async def _run() -> None:
            arbiter = ChannelArbiter()
            bb = WorldStateBlackboard()
            bb.floor_id = "floor1"
            bb.pose = {"x": 1.2, "y": -5.4, "yaw": 0.0, "t": 1.0}
            bb.nav_status = "MOVING"
            bb.nav_goal = {"name": "一楼电梯口"}
            bb.nav_dist = 4.5

            tl = CanonicalTimeline(tmp_path / "traces")
            rt = _FakeRuntime()
            talker = FullDuplexTalker(arbiter, bb, tl, rt)  # type: ignore[arg-type]
            try:
                await arbiter.acquire_channels(["base"], owner="navigate_to", expected_epoch=arbiter.epoch)
                ep_before = arbiter.epoch

                t0 = time.perf_counter()
                res = await talker.handle_utterance(query)
                wall_ms = (time.perf_counter() - t0) * 1000.0

                assert res["route"] == "l0_status"
                assert wall_ms < 50.0, f"L0 status took {wall_ms:.2f} ms (>= 50 ms)"
                assert float(res["latency_ms"]) < 50.0
                reply = str(res["reply"])
                assert "floor1" in reply
                assert "一楼电梯口" in reply
                assert "1.2" in reply
                # Must NOT preempt base lease or bump epoch
                assert arbiter.epoch == ep_before
                assert arbiter.snapshot()["leases"]["base"]["owner"] == "navigate_to"
            finally:
                await bb.stop()

        asyncio.run(_run())

    def test_l0_clear_estop_and_mid_turn_redirect(self, tmp_path: Path) -> None:
        async def _run() -> None:
            cleared_hw = False

            async def clear_hw() -> None:
                nonlocal cleared_hw
                cleared_hw = True

            arbiter = ChannelArbiter()
            bb = WorldStateBlackboard()
            tl = CanonicalTimeline(tmp_path / "traces")
            rt = _FakeRuntime()
            talker = FullDuplexTalker(arbiter, bb, tl, rt, clear_estop_hw_fn=clear_hw)  # type: ignore[arg-type]
            try:
                # 1. Estop then clear estop
                await talker.handle_utterance("停下")
                assert arbiter.estopped is True

                clear_res = await talker.handle_utterance("解除急停")
                assert clear_res["route"] == "l0_clear_estop"
                assert arbiter.estopped is False
                assert cleared_hw is True

                # 2. Mid-turn redirect
                r1 = await talker.handle_utterance("去茶几看看")
                assert r1["route"] == "system2_async"
                task1 = talker._active_turn_task
                assert task1 is not None
                await asyncio.sleep(0)

                tl.open_event(intent="inspect_table", epoch=arbiter.epoch)
                ep_before_redirect = arbiter.epoch

                r2 = await talker.handle_utterance("算了，先去一楼电梯口")
                assert r2["route"] == "system2_async"
                assert arbiter.epoch == ep_before_redirect + 1
                assert tl.active_window is None
                folded = [e.card for e in tl.entries if e.kind == "folded_event" and e.card is not None]
                assert folded and folded[-1].status == "interrupted"

                await asyncio.sleep(0)
                assert task1.cancelled()
                assert talker._active_turn_task is not task1
            finally:
                rt.release_turn.set()
                if talker._active_turn_task and not talker._active_turn_task.done():
                    talker._active_turn_task.cancel()
                    await asyncio.gather(talker._active_turn_task, return_exceptions=True)
                await bb.stop()

        asyncio.run(_run())


# =============================================================================
# 6. Proxy & trust_env Contracts
# =============================================================================


class TestProxyAndTrustEnvContracts:
    @pytest.mark.parametrize("with_https_proxy", [True, False])
    def test_multimodal_llm_client_handles_socks_all_proxy(
        self, monkeypatch: pytest.MonkeyPatch, with_https_proxy: bool
    ) -> None:
        async def _run() -> None:
            monkeypatch.setenv("ALL_PROXY", "socks://127.0.0.1:7897/")
            monkeypatch.setenv("all_proxy", "socks://127.0.0.1:7897/")
            if with_https_proxy:
                monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:7897/")
                monkeypatch.setenv("https_proxy", "http://127.0.0.1:7897/")
            else:
                for k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
                    monkeypatch.delenv(k, raising=False)

            profile = ModelProfile(
                name="fast",
                model="deepseek-flash",
                api_base="https://api.deepseek.com/v1",
                api_key="sk-offline-dummy",
                thinking_mode="disabled",
            )
            client = MultimodalLLMClient(profile)
            try:
                assert client._client is not None
            finally:
                await client.close()

        asyncio.run(_run())

    def test_local_clients_enforce_trust_env_false(self) -> None:
        async def _run() -> None:
            bb = WorldStateBlackboard()
            hw = RobotHardwareClient()
            try:
                assert bb._http.trust_env is False
                assert hw._http.trust_env is False
            finally:
                await bb.stop()
                await hw.close()

        asyncio.run(_run())


# =============================================================================
# 7. §2.5 Behavioral Contracts (Blackboard / REA / Talker Edge Cases)
# =============================================================================


class TestBehavioralContracts:
    def test_blackboard_fast_idle_to_arrived_emits_once(self) -> None:
        async def _run() -> None:
            bb = WorldStateBlackboard()
            events: list[BodyEvent] = []

            async def on_ev(ev: BodyEvent) -> None:
                events.append(ev)

            bb.on_body_event(on_ev)
            try:
                goal = {"name": "客厅门口", "x": 0.4, "y": 1.2, "yaw": 0.0}
                await bb._ingest_hmi_snapshot({"status": "ARRIVED", "goal": goal, "pose": {"x": 0.4, "y": 1.2, "yaw": 0.0}})
                await bb._ingest_hmi_snapshot({"status": "ARRIVED", "goal": goal, "pose": {"x": 0.4, "y": 1.2, "yaw": 0.0}})
                arrived = [e for e in events if e.kind == "nav_arrived"]
                assert len(arrived) == 1
            finally:
                await bb.stop()

        asyncio.run(_run())

    def test_rea_releases_base_lease_on_nav_arrived(self, tmp_path: Path) -> None:
        async def _run() -> None:
            arbiter = ChannelArbiter()
            bb = WorldStateBlackboard()
            tl = CanonicalTimeline(tmp_path / "traces")
            mem = MemoryEPM(tmp_path / "mem.sqlite")
            reg = ECMRegistry(arbiter)
            profile = ModelProfile("p", "m", "https://api.deepseek.com/v1", "sk-dummy", "disabled")
            llm = MultimodalLLMClient(profile)
            rt = REARuntime(llm, llm, reg, bb, arbiter, tl, mem)
            try:
                await arbiter.acquire_channels(["base"], owner="navigate_to", expected_epoch=arbiter.epoch)
                assert arbiter.snapshot()["leases"]["base"]["owner"] == "navigate_to"
                await rt.handle_body_event(BodyEvent(kind="nav_arrived", summary="已到达一楼电梯口"))
                assert arbiter.snapshot()["leases"]["base"] is None
            finally:
                await rt.stop()
                await bb.stop()
                await llm.close()
                mem.close()

        asyncio.run(_run())

    def test_talker_follow_status_handles_none_uwb_dist(self, tmp_path: Path) -> None:
        async def _run() -> None:
            arbiter = ChannelArbiter()
            bb = WorldStateBlackboard()
            bb.follow_state = {"active": True, "uwb_dist_m": None}
            tl = CanonicalTimeline(tmp_path / "traces")
            talker = FullDuplexTalker(arbiter, bb, tl, _FakeRuntime())  # type: ignore[arg-type]
            try:
                res = await talker.handle_utterance("你在哪")
                assert res["route"] == "l0_status"
                assert "None" not in str(res["reply"])
            finally:
                await bb.stop()

        asyncio.run(_run())


# =============================================================================
# 8. M1: LLM 429 Backoff & Resilience Contracts
# =============================================================================


class TestLLMClientBackoffAndResilience:
    @staticmethod
    def _make_client() -> MultimodalLLMClient:
        profile = ModelProfile(
            name="fast",
            model="deepseek-flash",
            api_base="https://api.deepseek.com/v1",
            api_key="sk-offline-dummy",
            thinking_mode="disabled",
        )
        return MultimodalLLMClient(profile)

    @staticmethod
    def _ok_response(content: str = "ok") -> Any:
        import httpx

        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    def test_429_default_retries_5_and_exponential_backoff(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import httpx
        from as2_mind.providers import llm_client

        async def _run() -> None:
            sleeps: list[float] = []

            async def fake_sleep(sec: float) -> None:
                sleeps.append(sec)

            monkeypatch.setattr(llm_client, "_async_sleep", fake_sleep)
            client = self._make_client()
            calls = 0

            async def fake_post(_path: str, json: dict[str, Any] | None = None) -> httpx.Response:
                nonlocal calls
                calls += 1
                if calls <= 5:
                    return httpx.Response(429, text="rate limited")
                return self._ok_response("recovered_after_5")

            monkeypatch.setattr(client._client, "post", fake_post)
            try:
                resp = await client.chat([{"role": "user", "content": "hi"}])
                assert resp.content == "recovered_after_5"
                assert calls == 6
                assert len(sleeps) == 5
                expected_bases = [2.0, 4.0, 8.0, 16.0, 30.0]
                for idx, base in enumerate(expected_bases):
                    assert base <= sleeps[idx] <= base + 0.75 + 1e-9
            finally:
                await client.close()

        asyncio.run(_run())

    def test_explicit_retries_honored_and_exhaustion_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import httpx
        from as2_mind.providers import llm_client

        async def _run() -> None:
            sleeps: list[float] = []

            async def fake_sleep(sec: float) -> None:
                sleeps.append(sec)

            monkeypatch.setattr(llm_client, "_async_sleep", fake_sleep)
            client = self._make_client()
            calls = 0

            async def fake_post(_path: str, json: dict[str, Any] | None = None) -> httpx.Response:
                nonlocal calls
                calls += 1
                return httpx.Response(429, text="rate limited")

            monkeypatch.setattr(client._client, "post", fake_post)
            try:
                with pytest.raises(RuntimeError, match="failed after 2 attempts"):
                    await client.chat([{"role": "user", "content": "hi"}], retries=1)
                assert calls == 2
                assert len(sleeps) == 1
            finally:
                await client.close()

        asyncio.run(_run())

    def test_retry_after_numeric_and_http_date_and_fallback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from datetime import datetime, timedelta, timezone
        from email.utils import format_datetime
        import httpx
        from as2_mind.providers import llm_client

        async def _run() -> None:
            sleeps: list[float] = []

            async def fake_sleep(sec: float) -> None:
                sleeps.append(sec)

            monkeypatch.setattr(llm_client, "_async_sleep", fake_sleep)
            client = self._make_client()
            future_http_date = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=6), usegmt=True)
            past_http_date = format_datetime(datetime.now(timezone.utc) - timedelta(seconds=30), usegmt=True)
            responses = [
                httpx.Response(429, headers={"Retry-After": "3.5"}, text="rl"),
                httpx.Response(429, headers={"Retry-After": "0.1"}, text="rl"),
                httpx.Response(429, headers={"Retry-After": "120"}, text="rl"),
                httpx.Response(429, headers={"Retry-After": future_http_date}, text="rl"),
                httpx.Response(429, headers={"Retry-After": past_http_date}, text="rl"),
                httpx.Response(429, headers={"Retry-After": "not-a-date"}, text="rl"),
                self._ok_response("ok"),
            ]
            idx = 0

            async def fake_post(_path: str, json: dict[str, Any] | None = None) -> httpx.Response:
                nonlocal idx
                r = responses[idx]
                idx += 1
                return r

            monkeypatch.setattr(client._client, "post", fake_post)
            try:
                resp = await client.chat([{"role": "user", "content": "hi"}], retries=6)
                assert resp.content == "ok"
                assert len(sleeps) == 6
                assert sleeps[0] == pytest.approx(3.5)
                assert sleeps[1] == pytest.approx(0.5)
                assert sleeps[2] == pytest.approx(30.0)
                assert 2.0 <= sleeps[3] <= 7.0
                # Attempts 4 and 5 had expired/malformed Retry-After -> exponential 429 fallback
                assert 30.0 <= sleeps[4] <= 30.75 + 1e-9  # 2 * 2^4 = 32 -> clamped to 30.0 + jitter
                assert 30.0 <= sleeps[5] <= 30.75 + 1e-9
            finally:
                await client.close()

        asyncio.run(_run())

    def test_truncated_body_remote_protocol_error_timeout_and_5xx_retry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import httpx
        from as2_mind.providers import llm_client

        async def _run() -> None:
            sleeps: list[float] = []

            async def fake_sleep(sec: float) -> None:
                sleeps.append(sec)

            monkeypatch.setattr(llm_client, "_async_sleep", fake_sleep)
            client = self._make_client()
            step = 0

            async def fake_post(_path: str, json: dict[str, Any] | None = None) -> httpx.Response:
                nonlocal step
                step += 1
                if step == 1:
                    return httpx.Response(200, content=b'{"choices":[{"message":')
                if step == 2:
                    raise httpx.RemoteProtocolError("peer closed connection without sending complete message body")
                if step == 3:
                    raise httpx.ReadTimeout("timed out")
                if step == 4:
                    return httpx.Response(502, text="bad gateway")
                if step == 5:
                    return httpx.Response(408, text="request timeout")
                return self._ok_response("survived_all")

            monkeypatch.setattr(client._client, "post", fake_post)
            try:
                resp = await client.chat([{"role": "user", "content": "hi"}])
                assert resp.content == "survived_all"
                assert step == 6
                assert len(sleeps) == 5
                for attempt, delay in enumerate(sleeps):
                    base = min(15.0, 0.8 * (2**attempt))
                    assert base <= delay <= base + 0.35 + 1e-9
            finally:
                await client.close()

        asyncio.run(_run())

    @pytest.mark.parametrize("status_code", [400, 401, 403, 404, 422])
    def test_non_retryable_4xx_fails_immediately_without_sleep(
        self, monkeypatch: pytest.MonkeyPatch, status_code: int
    ) -> None:
        import httpx
        from as2_mind.providers import llm_client

        async def _run() -> None:
            sleeps: list[float] = []

            async def fake_sleep(sec: float) -> None:
                sleeps.append(sec)

            monkeypatch.setattr(llm_client, "_async_sleep", fake_sleep)
            client = self._make_client()
            calls = 0

            async def fake_post(_path: str, json: dict[str, Any] | None = None) -> httpx.Response:
                nonlocal calls
                calls += 1
                return httpx.Response(status_code, text="bad request")

            monkeypatch.setattr(client._client, "post", fake_post)
            try:
                with pytest.raises(RuntimeError, match=f"HTTP {status_code}"):
                    await client.chat([{"role": "user", "content": "hi"}])
                assert calls == 1
                assert sleeps == []
            finally:
                await client.close()

        asyncio.run(_run())

    @pytest.mark.parametrize("bad_json", [{}, {"choices": []}, ["not_a_dict"], {"choices": [None]}])
    def test_missing_choices_schema_fails_immediately_without_sleep(
        self, monkeypatch: pytest.MonkeyPatch, bad_json: Any
    ) -> None:
        import httpx
        from as2_mind.providers import llm_client

        async def _run() -> None:
            sleeps: list[float] = []

            async def fake_sleep(sec: float) -> None:
                sleeps.append(sec)

            monkeypatch.setattr(llm_client, "_async_sleep", fake_sleep)
            client = self._make_client()
            calls = 0

            async def fake_post(_path: str, json: dict[str, Any] | None = None) -> httpx.Response:
                nonlocal calls
                calls += 1
                return httpx.Response(200, json=bad_json)

            monkeypatch.setattr(client._client, "post", fake_post)
            try:
                with pytest.raises(RuntimeError, match="schema error"):
                    await client.chat([{"role": "user", "content": "hi"}])
                assert calls == 1
                assert sleeps == []
            finally:
                await client.close()

        asyncio.run(_run())

    def test_http_status_error_and_dsml_tool_arg_helpers_preserved(self) -> None:
        from as2_mind.providers.llm_client import _HTTPStatusError, _parse_tool_arguments, _strip_dsml_markup

        err = _HTTPStatusError(429, retry_after_s=2.5, body="slow down")
        assert isinstance(err, RuntimeError)
        assert err.status_code == 429
        assert err.retry_after_s == pytest.approx(2.5)
        assert err.body == "slow down"

        cleaned = _strip_dsml_markup('hello<｜DSML｜invoke name="x">foo</｜DSML｜invoke>')
        assert cleaned == "hello"
        assert _parse_tool_arguments('{"a": 1}') == {"a": 1}
        assert _parse_tool_arguments("bad json")["_parse_error"] == "invalid_json"


# =============================================================================
# 10. Upgrade A Hardware Parity & Upgrade B Ground-First SLAM Helpers
# =============================================================================


class TestHardwareParityAndGroundFirstSLAM:
    def test_calibration_and_mujoco_extrinsics_parity(self) -> None:
        import mujoco
        from scipy.spatial.transform import Rotation as R
        from sim.sim_daemon import (
            ARM_BASKET_INSPECT_Q,
            ARM_BASKET_PLACE_HIGH_Q,
            ARM_BASKET_PLACE_LOW_Q,
        )

        cal = load_calibration(Path("/home/yzc/as2_mind/config/calibration.json"))
        for key in (
            "T_dog_hesai_static",
            "T_dog_d455_optical",
            "T_dog_armbase",
            "T_d455_optical_to_armbase",
            "T_flange_d435i_optical",
            "T_flange_tcp",
            "T_flange_tip",
            "cargo_basket",
        ):
            assert key in cal, f"Missing {key} in calibration.json"

        m = mujoco.MjModel.from_xml_path("/home/yzc/as2_mind/sim/scenes/floor1_scene.xml")
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        mujoco.mj_forward(m, d)
        assert d.ncon == 0

        bid_base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot_base")
        p_base = d.xpos[bid_base].copy()
        r_base = d.xmat[bid_base].reshape(3, 3).copy()

        # Head D455 optical pose parity
        cid_h = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "head_rgbd")
        p_h = r_base.T @ (d.cam_xpos[cid_h] - p_base)
        r_h_cv = r_base.T @ d.cam_xmat[cid_h].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        t_d455 = np.array(cal["T_dog_d455_optical"]["matrix4x4"], dtype=np.float64)
        assert np.linalg.norm(p_h - t_d455[:3, 3]) < 0.001
        rot_err_h = np.degrees(np.linalg.norm(R.from_matrix(r_h_cv.T @ t_d455[:3, :3]).as_rotvec()))
        assert rot_err_h < 0.05

        # PiPER X arm_link00 pose parity
        bid_arm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "arm_link00")
        p_arm = r_base.T @ (d.xpos[bid_arm] - p_base)
        r_arm = r_base.T @ d.xmat[bid_arm].reshape(3, 3)
        t_arm = np.array(cal["T_dog_armbase"]["matrix4x4"], dtype=np.float64)
        assert np.linalg.norm(p_arm - t_arm[:3, 3]) < 0.001
        rot_err_arm = np.degrees(np.linalg.norm(R.from_matrix(r_arm.T @ t_arm[:3, :3]).as_rotvec()))
        assert rot_err_arm < 0.05

        # Wrist D435i pose parity relative to flange
        bid_fl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "piperx_flange_link")
        p_fl = d.xpos[bid_fl].copy()
        r_fl = d.xmat[bid_fl].reshape(3, 3).copy()
        cid_w = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_rgbd")
        p_w = r_fl.T @ (d.cam_xpos[cid_w] - p_fl)
        r_w_cv = r_fl.T @ d.cam_xmat[cid_w].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        t_435 = np.array(cal["T_flange_d435i_optical"]["matrix4x4"], dtype=np.float64)
        assert np.linalg.norm(p_w - t_435[:3, 3]) < 0.001
        rot_err_w = np.degrees(np.linalg.norm(R.from_matrix(r_w_cv.T @ t_435[:3, :3]).as_rotvec()))
        assert rot_err_w < 0.05

        # Basket presets self-collision free
        for q_preset in (ARM_BASKET_INSPECT_Q, ARM_BASKET_PLACE_HIGH_Q, ARM_BASKET_PLACE_LOW_Q):
            d.qpos[3:9] = q_preset
            mujoco.mj_forward(m, d)
            assert d.ncon == 0, f"Self-collision at preset {q_preset.tolist()}"

    def test_direct_d455_to_armbase_unprojection(self) -> None:
        from as2_mind.perception.pixel_to_3d import unproject_head_to_arm_base_direct
        from as2_mind.perception.shm_reader import RGBDFrame

        cal = load_calibration(Path("/home/yzc/as2_mind/config/calibration.json"))
        depth_mm = np.full((480, 640), 1000, dtype=np.uint16)
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        frame = RGBDFrame(camera="head", seq=1, wall_t=0.0, width=640, height=480, fx=600.0, fy=600.0, cx=320.0, cy=240.0, rgb=rgb, depth_mm=depth_mm)
        res = unproject_head_to_arm_base_direct(frame, 320, 240, cal)
        assert res is not None
        assert res.frame == "arm_base"
        t_d455_arm = np.array(cal["T_d455_optical_to_armbase"]["matrix4x4"], dtype=np.float64)
        p_gt = (np.linalg.inv(t_d455_arm) @ np.array([0.0, 0.0, 1.0, 1.0]))[:3]
        assert np.linalg.norm(np.array([res.x, res.y, res.z]) - p_gt) < 0.002

    def test_ground_first_local_tilt_compensation(self) -> None:
        from sim.build_slam_scenes import estimate_local_ground_z

        # Synthetic sloped floor: z_true(x, y) = 0.04 * x - 0.03 * y, plus stray downward multipath outliers & walls
        xs, ys = np.meshgrid(np.linspace(-4.0, 4.0, 81), np.linspace(-4.0, 4.0, 81))
        z_true = 0.04 * xs - 0.03 * ys
        floor_pts = np.stack([xs.ravel(), ys.ravel(), z_true.ravel()], axis=1).astype(np.float32)
        # Add wall at x in [3.5, 3.8], dz in [0.2, 2.0]
        wz = np.linspace(0.2, 2.0, 10)
        wy = np.linspace(-4.0, 4.0, 81)
        wyg, wzg = np.meshgrid(wy, wz)
        wall_pts = np.stack([
            np.full(wyg.size, 3.65),
            wyg.ravel(),
            (0.04 * 3.65 - 0.03 * wyg.ravel()) + wzg.ravel(),
        ], axis=1).astype(np.float32)
        # Add sparse downward multipath outliers (-0.40 m below floor)
        rng = np.random.default_rng(11)
        outliers = np.column_stack([
            rng.uniform(-3.5, 3.5, 80),
            rng.uniform(-3.5, 3.5, 80),
            np.full(80, -0.50),
        ]).astype(np.float32)

        pts = np.vstack([floor_pts, wall_pts, outliers])
        zf, cw, ch, c_res = estimate_local_ground_z(pts, -4.0, 4.0, -4.0, 4.0, cell_res=0.50)
        for px, py in [(-2.0, 1.0), (0.0, 0.0), (2.5, -2.5)]:
            c = int((px - (-4.0)) / c_res)
            r = int((py - (-4.0)) / c_res)
            expected = 0.04 * px - 0.03 * py
            assert abs(float(zf[r, c]) - expected) < 0.06, f"at ({px},{py}): got {zf[r,c]}, expected {expected}"
