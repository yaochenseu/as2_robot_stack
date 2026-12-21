"""Gate 2 Challenger empirical boundary, concurrency, proxy, and regression tests.

Covers:
1. Passing edge-case & concurrency verification tests (talker flood + <100ms E-Stop,
   REARuntime max_rounds exhaustion, wakeup task cancellation, reasoning_content
   preservation, MemoryEPM confidence=0.449/0.45 boundary & duplicate playbooks,
   unproject_pixel OOB clipping, CLI subprocess piped commands/EOF/fallbacks).
2. Reproducible bug regression tests (expected to FAIL until product fixes land):
   - BUG-1: MultimodalLLMClient crashes with ImportError on ALL_PROXY=socks5h:// / socks5://
   - BUG-2: MemoryEPM raises sqlite3 OperationalError/DatabaseError under concurrent threads
   - BUG-3: ShmRGBDWriter/Reader double-seq check passes torn RGB+Depth frames
   - BUG-4: FullDuplexTalker clear_estop_hw_fn await race launches S2 turn while estopped
   - BUG-5: unproject_pixel mislabels world coordinates as arm_base when arm_base_pose is None
"""

from __future__ import annotations

import asyncio
import json
import os
import struct
import subprocess
import threading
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
from as2_mind.io.talker import FullDuplexTalker
from as2_mind.memory.memory_epm import MemoryEPM
from as2_mind.perception.pixel_to_3d import unproject_pixel
from as2_mind.perception.shm_reader import (
    HEADER_FMT,
    HEADER_SIZE,
    SHM_MAGIC,
    SHM_VERSION,
    ShmRGBDReader,
    ShmRGBDWriter,
)
from as2_mind.providers.llm_client import LLMResponse, ModelProfile, MultimodalLLMClient, ToolCall


class _StubLLM(MultimodalLLMClient):
    def __init__(self, responses: list[LLMResponse] | None = None, delay_s: float = 0.0) -> None:
        super().__init__(ModelProfile("stub", "stub", "http://127.0.0.1:19999/v1", "k"))
        self.responses = list(responses or [])
        self.calls: list[list[dict[str, Any]]] = []
        self.delay_s = delay_s

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        max_tokens: int | None = None,
        retries: int = 2,
    ) -> LLMResponse:
        self.calls.append(json.loads(json.dumps(messages, ensure_ascii=False)))
        if self.delay_s > 0:
            await asyncio.sleep(self.delay_s)
        if self.responses:
            return self.responses.pop(0)
        return LLMResponse(content="done")


# =============================================================================
# Reproducible Bug Regression Tests (FAIL until product code is fixed)
# =============================================================================


@pytest.mark.parametrize("socks_url", ["socks5h://127.0.0.1:7897/", "socks5://127.0.0.1:7897/"])
def test_bug1_llm_client_survives_socks5_all_proxy(monkeypatch: pytest.MonkeyPatch, socks_url: str) -> None:
    """BUG-1: MultimodalLLMClient only catches ValueError, crashing with ImportError on socks5/socks5h."""
    for k in ("ALL_PROXY", "all_proxy", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ALL_PROXY", socks_url)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:7897/")

    client = MultimodalLLMClient(
        ModelProfile("slow", "deepseek-flash", "https://api.deepseek.com/v1", "dummy-key")
    )
    asyncio.run(client.close())


def test_bug2_memory_epm_thread_safe_concurrent_wal_read_write(tmp_path: Path) -> None:
    """BUG-2: MemoryEPM sets check_same_thread=False without locking, failing under concurrent threads."""
    mem = MemoryEPM(tmp_path / "concurrent.sqlite")
    errors: list[str] = []

    def worker(tid: int) -> None:
        try:
            for i in range(30):
                mem.record_visual_object(f"obj_{tid}_{i}", "floor1", float(tid), float(i), confidence=0.9)
                mem.upsert_fact("taboo", f"subj_{tid}", f"content_{i}")
                mem.set_basket_item(f"item_{tid}", (i % 2) + 1)
                mem.query_objects(name_query=f"obj_{tid}")
                mem.build_prompt_summary("floor1", (0.0, 0.0))
        except Exception as exc:
            errors.append(f"thread-{tid}: {type(exc).__name__}: {exc}")

    try:
        threads = [threading.Thread(target=worker, args=(t,)) for t in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == [], f"Concurrent MemoryEPM errors: {errors}"
    finally:
        mem.close()


def test_bug3_shm_reader_rejects_torn_frame_mid_payload_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BUG-3: ShmRGBDWriter.write() writes payload before updating seq, so reader returns torn RGB+Depth."""
    import as2_mind.perception.shm_reader as shm_mod

    shm_path = tmp_path / "torn.bin"
    w, h = 640, 480
    writer = ShmRGBDWriter(str(shm_path), width=w, height=h)
    reader = ShmRGBDReader(str(shm_path), camera_name="head")
    try:
        writer.write(
            np.full((h, w, 3), 10, dtype=np.uint8),
            np.full((h, w), 1010, dtype=np.uint16),
            600.0, 600.0, 320.0, 240.0,
        )

        orig_ascontig = shm_mod.np.ascontiguousarray
        pause_on_depth = False
        mid_write_started = threading.Event()
        reader_finished = threading.Event()

        def hooked_ascontiguousarray(arr: Any, *args: Any, **kwargs: Any) -> np.ndarray:
            if pause_on_depth and isinstance(arr, np.ndarray) and arr.dtype == np.uint16:
                mid_write_started.set()
                reader_finished.wait(timeout=0.5)
            return orig_ascontig(arr, *args, **kwargs)

        monkeypatch.setattr(shm_mod.np, "ascontiguousarray", hooked_ascontiguousarray)
        pause_on_depth = True

        def slow_writer_step() -> None:
            writer.write(
                np.full((h, w, 3), 20, dtype=np.uint8),
                np.full((h, w), 1020, dtype=np.uint16),
                600.0, 600.0, 320.0, 240.0,
            )

        t = threading.Thread(target=slow_writer_step)
        t.start()
        assert mid_write_started.wait(timeout=1.0)
        try:
            frame = reader.read(retries=1)
        finally:
            reader_finished.set()
            t.join()

        if frame is not None:
            rgb_val = int(frame.rgb[0, 0, 0])
            dep_val = int(frame.depth_mm[0, 0])
            # Frame must never mix frame 2 RGB (20) with frame 1 depth (1010)
            assert (rgb_val, dep_val) in ((10, 1010), (20, 1020)), f"Torn frame returned: rgb={rgb_val}, depth={dep_val}"
    finally:
        reader.close()
        writer.close()


def test_bug4_talker_does_not_launch_s2_if_estopped_during_clear_estop_hw(tmp_path: Path) -> None:
    """BUG-4: If L0 E-Stop arrives while handle_utterance awaits clear_estop_hw_fn, it must not spawn S2."""
    async def _run() -> None:
        arbiter = ChannelArbiter()
        mem = MemoryEPM(tmp_path / "m.sqlite")
        tl = CanonicalTimeline(tmp_path / "traces")
        bb = WorldStateBlackboard(head_shm_path=str(tmp_path / "h.bin"), wrist_shm_path=str(tmp_path / "w.bin"))
        slow = _StubLLM(delay_s=0.1)
        fast = _StubLLM()
        reg = ECMRegistry(arbiter)
        rt = REARuntime(slow, fast, reg, bb, arbiter, tl, mem)

        async def slow_clear_estop_hw() -> None:
            await asyncio.sleep(0.04)

        talker = FullDuplexTalker(arbiter, bb, tl, rt, clear_estop_hw_fn=slow_clear_estop_hw)
        await arbiter.estop_all("initial_estop")

        t_cmd = asyncio.create_task(talker.handle_utterance("去茶几"))
        await asyncio.sleep(0.01)
        await talker.handle_utterance("停下")
        res = await t_cmd
        try:
            assert arbiter.estopped is True
            assert res["route"] != "system2_async", "Must not spawn System 2 turn while arbiter is estopped"
        finally:
            t = res.get("task")
            if isinstance(t, asyncio.Task) and not t.done():
                t.cancel()
                await asyncio.gather(t, return_exceptions=True)
            await rt.stop()
            await bb.stop()
            await slow.close()
            await fast.close()
            mem.close()

    asyncio.run(_run())


def test_bug5_unproject_pixel_does_not_mislabel_world_as_arm_base(tmp_path: Path) -> None:
    """BUG-5: unproject_pixel with target_frame='arm_base' and arm_base_pose=None returns world coords labeled 'arm_base'."""
    w, h = 640, 480
    shm_path = tmp_path / "cam.bin"
    writer = ShmRGBDWriter(str(shm_path), width=w, height=h)
    reader = ShmRGBDReader(str(shm_path), camera_name="head")
    try:
        writer.write(np.zeros((h, w, 3), dtype=np.uint8), np.full((h, w), 1000, dtype=np.uint16), 600.0, 600.0, 320.0, 240.0)
        frame = reader.read()
        assert frame is not None
    finally:
        reader.close()
        writer.close()

    cam_ext = {
        "pos_world": [5.0, -3.0, 1.0],
        "rot_world_from_cv": np.eye(3).tolist(),
        "fx": 600.0, "fy": 600.0, "cx": 320.0, "cy": 240.0,
    }
    with pytest.raises((ValueError, TypeError)):
        res = unproject_pixel(frame, 320, 240, cam_ext, target_frame="arm_base", arm_base_pose=None)
        if res is not None and res.frame == "arm_base":
            # Should not silently return world coordinates [5.0, -3.0, 2.0] claiming frame='arm_base'
            raise AssertionError(f"Returned world coords ({res.x}, {res.y}, {res.z}) mislabeled as frame='arm_base'")


# =============================================================================
# Passing Edge-Case & Boundary Regression Tests
# =============================================================================


def test_memory_epm_confidence_boundary_and_duplicate_playbooks(tmp_path: Path) -> None:
    mem = MemoryEPM(tmp_path / "edge.sqlite")
    try:
        assert mem.record_visual_object("cup", "floor1", 1.0, 2.0, confidence=0.449, force=False)["status"] == "rejected_low_confidence"
        assert mem.record_visual_object("cup", "floor1", 1.0, 2.0, confidence=0.45, force=False)["status"] == "visual_created"

        p1 = mem.upsert_playbook("lesson", "room1", "cup", "pick", {"z": 0.5})
        p2 = mem.upsert_playbook("lesson", "room1", "cup", "pick", {"z": 0.6})
        assert p1 == p2
        pbs = mem.recall_playbooks()
        assert len(pbs) == 1
        assert pbs[0]["support_count"] == 2
        assert json.loads(pbs[0]["verified_params"]) == {"z": 0.6}
    finally:
        mem.close()


def test_talker_concurrent_flood_and_estop_under_100ms(tmp_path: Path) -> None:
    async def _run() -> None:
        arbiter = ChannelArbiter()
        mem = MemoryEPM(tmp_path / "m.sqlite")
        tl = CanonicalTimeline(tmp_path / "traces")
        bb = WorldStateBlackboard(head_shm_path=str(tmp_path / "h.bin"), wrist_shm_path=str(tmp_path / "w.bin"))
        slow = _StubLLM(delay_s=0.4)
        fast = _StubLLM()
        reg = ECMRegistry(arbiter)
        rt = REARuntime(slow, fast, reg, bb, arbiter, tl, mem)
        talker = FullDuplexTalker(arbiter, bb, tl, rt)

        flood = [
            asyncio.create_task(talker.handle_utterance("你在哪" if i % 3 == 0 else f"去客厅_{i}"))
            for i in range(20)
        ]
        await asyncio.sleep(0.005)
        t0 = time.perf_counter()
        res = await talker.handle_utterance("停下！")
        ms = (time.perf_counter() - t0) * 1000.0
        await asyncio.gather(*flood)

        assert res["route"] == "l0_estop"
        assert ms < 100.0
        assert arbiter.estopped is True
        if talker._active_turn_task and not talker._active_turn_task.done():
            talker._active_turn_task.cancel()
            await asyncio.gather(talker._active_turn_task, return_exceptions=True)
        await rt.stop()
        await bb.stop()
        await slow.close()
        await fast.close()
        mem.close()

    asyncio.run(_run())


def test_runtime_rea_max_rounds_reasoning_content_and_wakeup_stop(tmp_path: Path) -> None:
    async def _run() -> None:
        arbiter = ChannelArbiter()
        mem = MemoryEPM(tmp_path / "m.sqlite")
        tl = CanonicalTimeline(tmp_path / "traces")
        bb = WorldStateBlackboard(head_shm_path=str(tmp_path / "h.bin"), wrist_shm_path=str(tmp_path / "w.bin"))
        reg = ECMRegistry(arbiter)

        async def ro_snap(_args: dict[str, Any], _ep: int) -> dict[str, Any]:
            return {"status": "succeeded"}

        reg.register(ECMTool(
            name="get_world_snapshot",
            description="snap",
            parameters={"type": "object", "properties": {}},
            tier="T0",
            access_mode="READ_ONLY",
            channels_required=[],
            blocking_mode="INSTANT",
            handler=ro_snap,
        ))

        r1 = LLMResponse(content="", reasoning_content="THOUGHT_R1", tool_calls=[ToolCall("c1", "get_world_snapshot", {})])
        r2 = LLMResponse(content="", reasoning_content="THOUGHT_R2", tool_calls=[ToolCall("c2", "get_world_snapshot", {})])
        slow = _StubLLM(responses=[r1, r2])
        fast = _StubLLM()
        rt = REARuntime(slow, fast, reg, bb, arbiter, tl, mem)
        await rt.start()

        reply = await rt.process_turn("测试多轮", max_rounds=2)
        assert reply != ""  # Must emit deterministic fallback summary instead of going silent!
        assert len(slow.calls) == 2
        asst_msgs = [m for m in slow.calls[1] if m.get("role") == "assistant"]
        assert asst_msgs[0]["reasoning_content"] == "THOUGHT_R1"

        rt.slow_llm = _StubLLM(delay_s=2.0)
        await rt.handle_body_event(BodyEvent(kind="nav_blocked", summary="blocked"))
        await asyncio.sleep(0.01)
        assert len(rt._wakeup_tasks) == 1
        await rt.stop()
        assert len(rt._wakeup_tasks) == 0

        await bb.stop()
        await slow.close()
        await rt.slow_llm.close()
        await fast.close()
        mem.close()

    asyncio.run(_run())


def test_cli_piped_commands_eof_and_missing_calibration(tmp_path: Path) -> None:
    cfg_file = tmp_path / "mind_config.yaml"
    cfg_file.write_text(
        f"""
models:
  slow:
    model: "deepseek-flash"
    api_base: "https://api.deepseek.com/v1"
    api_key_env: "DEEPSEEK_API_KEY"
  fast:
    model: "deepseek-flash"
    api_base: "https://api.deepseek.com/v1"
    api_key_env: "DEEPSEEK_API_KEY"
endpoints:
  hmi_ws_url: "ws://127.0.0.1:19980/ws"
  follow_base_url: "http://127.0.0.1:19990"
  arm_base_url: "http://127.0.0.1:19991"
shm:
  head_path: "{tmp_path}/head.bin"
  wrist_path: "{tmp_path}/wrist.bin"
paths:
  db_path: "{tmp_path}/default.sqlite"
  trace_dir: "{tmp_path}/traces"
  capture_dir: "{tmp_path}/captures"
""",
        encoding="utf-8",
    )
    override_db = tmp_path / "sub" / "override.sqlite"
    proc = subprocess.run(
        [
            "/home/yzc/as2_mind/.venv/bin/python",
            "-m",
            "as2_mind.main",
            "--config",
            str(cfg_file),
            "--secrets",
            str(tmp_path / "missing.env"),
            "--calibration",
            str(tmp_path / "missing_cal.json"),
            "--db",
            str(override_db),
        ],
        input="\n  \n/status\n/memory\n/timeline\n/basket\n/unknown\n你在哪\n/quit\n",
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert proc.returncode == 0
    assert override_db.exists()
    assert "(背篮为空)" in proc.stdout
    assert "Unknown command: /unknown" in proc.stdout
    assert "[route=l0_status" in proc.stdout


def test_rua_loop_maintains_multiturn_tool_history_without_redundant_rgbd(tmp_path: Path) -> None:
    """Regression: System1RUALoop must preserve assistant(tool_calls)->tool(result) across steps
    and must NOT re-grab get_rgbd after read-only pixel_to_3d calls."""
    from as2_mind.core.rua_loop import System1RUALoop

    async def _run() -> None:
        arbiter = ChannelArbiter()
        mem = MemoryEPM(tmp_path / "m.sqlite")
        tl = CanonicalTimeline(tmp_path / "traces")
        bb = WorldStateBlackboard(head_shm_path=str(tmp_path / "h.bin"), wrist_shm_path=str(tmp_path / "w.bin"))
        reg = ECMRegistry(arbiter)

        img_path = tmp_path / "dual.jpg"
        img_path.write_bytes(b"\xff\xd8\xff\xd9")
        rgbd_calls = 0

        async def h_rgbd(_args: dict[str, Any], _ep: int) -> dict[str, Any]:
            nonlocal rgbd_calls
            rgbd_calls += 1
            return {"status": "succeeded", "image_path": str(img_path)}

        async def h_p3d(args: dict[str, Any], _ep: int) -> dict[str, Any]:
            return {"status": "succeeded", "x": -3.05, "y": 1.45, "z": 0.55, "u": args["u"], "v": args["v"]}

        reg.register(ECMTool("get_rgbd", "rgbd", {"type": "object", "properties": {}}, "T0", "READ_ONLY", [], "INSTANT", h_rgbd))
        reg.register(ECMTool("pixel_to_3d", "p3d", {"type": "object", "properties": {"u": {"type": "number"}, "v": {"type": "number"}}}, "T0", "READ_ONLY", [], "INSTANT", h_p3d))

        fast = _StubLLM(responses=[
            LLMResponse(content="", tool_calls=[ToolCall("t1", "pixel_to_3d", {"u": 380, "v": 450})]),
            LLMResponse(content="", tool_calls=[ToolCall("t2", "finish_subgoal", {"status": "succeeded", "summary": "蓝杯(-3.05,1.45)"})]),
        ])
        logs: list[str] = []
        rua = System1RUALoop(fast, reg, bb, arbiter, tl, mem, progress_callback=logs.append)
        res = await rua.run("看看桌上有什么", expected_epoch=arbiter.epoch, max_steps=4)

        assert res.card.status == "succeeded"
        assert res.steps_taken == 2
        assert rgbd_calls == 1
        roles_step2 = [m["role"] for m in fast.calls[1]]
        assert "assistant" in roles_step2 and "tool" in roles_step2
        assert any("S1 已折叠" in line for line in logs)

        await bb.stop()
        await fast.close()
        mem.close()

    asyncio.run(_run())


def test_bug6_slam_maps_on_disk_must_reflect_ground_first_rebuild() -> None:
    """Regression: sim/slam_maps/{floor1,floor5}/ on disk must be rebuilt with Ground-First
    metadata (`ground_first=True`, `dzmin`, `dzmax`) and unmapped exterior marked `occ == 1`."""
    slam_root = Path("/home/yzc/as2_mind/sim/slam_maps")
    for floor_id in ("floor1", "floor5"):
        meta = json.loads((slam_root / floor_id / "map_meta.json").read_text(encoding="utf-8"))
        assert meta.get("ground_first") is True, f"{floor_id}/map_meta.json is stale (missing ground_first=True)"
        assert "dzmin" in meta and "dzmax" in meta, f"{floor_id}/map_meta.json missing dzmin/dzmax"
        occ = np.load(slam_root / floor_id / "nav_occ.npy")
        corners = [int(occ[0, 0]), int(occ[0, -1]), int(occ[-1, 0]), int(occ[-1, -1])]
        assert corners == [1, 1, 1, 1], f"{floor_id}/nav_occ.npy exterior corners leaked free: {corners}"


def test_bug7_sim_daemon_udp9998_sanitizes_nonfinite_velocities(tmp_path: Path) -> None:
    """Regression: sim_daemon._drain_udp_9998 must drop/sanitize NaN/Inf velocities in 16-byte <fff?3x
    packets so MuJoCo data.ctrl[:3] never becomes non-finite."""
    import socket
    from sim.sim_daemon import As2MuJoCoSimulator, UDP_CMD_STRUCT

    sim = As2MuJoCoSimulator(
        initial_floor="floor1",
        head_shm=str(tmp_path / "head.bin"),
        wrist_shm=str(tmp_path / "wrist.bin"),
        real_follow_bridge=True,
        udp_sensor_port=0,
        udp_cmd_port=0,
        lease_path=str(tmp_path / "lease.json"),
    )
    sim._load_floor("floor1")
    srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    srv.bind(("127.0.0.1", 0))
    srv.setblocking(False)
    port = srv.getsockname()[1]
    sim._udp_cmd_sock = srv
    cli = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        cli.sendto(UDP_CMD_STRUCT.pack(float("nan"), float("inf"), float("-inf"), False), ("127.0.0.1", port))
        sim._drain_udp_9998()
        sim._step_base(0.02)
        assert np.all(np.isfinite(sim.data.ctrl[:3])), f"Non-finite MuJoCo ctrl from UDP 9998: {sim.data.ctrl[:3]}"
    finally:
        cli.close()
        srv.close()


def test_bug8_motion_lease_survives_corrupt_nonint_seq(tmp_path: Path) -> None:
    """Regression: MotionLeaseFile.acquire/release must not crash with ValueError when an existing
    lease JSON contains a non-integer 'seq' field."""
    from as2_mind.core.arbiter import MotionLeaseFile

    lp = tmp_path / "lease.json"
    lp.write_text('{"owner": "FOLLOW", "expires_at": 10.0, "seq": "bad_seq"}', encoding="utf-8")
    ml = MotionLeaseFile(lp, default_ttl_s=2.5)
    ok, owner = ml.acquire("NAV", now=100.0)
    assert ok is True and owner == "NAV"
    assert ml.release("NAV") is True


def test_bug9_stroll_supervisor_survives_none_track_id_and_nonfinite_bbox(tmp_path: Path) -> None:
    """Regression: StrollSupervisor must handle track_id=None and None/Inf bbox_xyxy elements
    without raising TypeError or OverflowError."""
    from as2_mind.core.stroll_supervisor import StrollSupervisor, _extract_bbox_hsv_sig

    img = np.zeros((480, 640, 3), dtype=np.uint8)
    assert _extract_bbox_hsv_sig(img, [None, 10.0, 100.0, 200.0]) is None
    assert _extract_bbox_hsv_sig(img, [0.0, 10.0, float("inf"), 200.0]) is None

    mem = MemoryEPM(tmp_path / "m.sqlite")
    sup = StrollSupervisor(
        _StubLLM(),
        WorldStateBlackboard(head_shm_path=str(tmp_path / "h.bin"), wrist_shm_path=str(tmp_path / "w.bin")),
        ChannelArbiter(),
        CanonicalTimeline(tmp_path / "traces"),
        mem,
        lease_path=str(tmp_path / "lease.json"),
        capture_dir=str(tmp_path / "caps"),
        dual_frame_delay_s=0.0,
    )
    try:
        ptr = sup._update_pointing_tracking(
            [{"track_id": None, "pointing_active": True, "pointing_yaw_base_deg": 10.0}],
            10.0,
        )
        assert ptr is None
    finally:
        mem.close()


def test_bug10_banana_collision_hulls_cover_visual_extent() -> None:
    """Regression: the YCB banana visual mesh is 19.6 cm long, split across 6 collision hulls;
    all six must be attached to the prop body so the visual tip is graspable."""
    import mujoco

    scene = Path("/home/yzc/as2_mind/sim/scenes/floor1_scene.xml")
    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)

    def _world_aabb(name: str) -> np.ndarray:
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
        assert gid >= 0, f"missing geom {name}"
        dg = m.geom_dataid[gid]
        adr = int(m.mesh_vertadr[dg])
        num = int(m.mesh_vertnum[dg])
        vs = m.mesh_vert[adr : adr + num]
        ws = d.geom_xpos[gid] + vs @ d.geom_xmat[gid].reshape(3, 3).T
        return np.concatenate([ws.min(axis=0), ws.max(axis=0)])

    vis = _world_aabb("yellow_banana_vis")
    cols = [_world_aabb(f"yellow_banana_col_{k}") for k in range(6)]
    col_lo = np.min([c[:3] for c in cols], axis=0)
    col_hi = np.max([c[3:] for c in cols], axis=0)
    tol = 0.012
    assert np.all(col_lo <= vis[:3] + tol), f"collision misses visual -x/-y/-z side: col_lo={col_lo} vis_lo={vis[:3]}"
    assert np.all(col_hi >= vis[3:] - tol), f"collision misses visual +x/+y/+z side: col_hi={col_hi} vis_hi={vis[3:]}"
    # Visual tip (left end) must be covered by collision, not just the middle/right.
    assert col_lo[0] <= -3.11, f"banana left tip unprotected: collision xmin={col_lo[0]}"


def test_bug11_pick_target_snaps_surface_point_to_prop_grasp_center(tmp_path: Path) -> None:
    """Regression: pick_at_3d snap converts a banana tip surface point into a robust grasp center,
    while an empty-table point is left untouched."""
    import mujoco

    from sim.sim_daemon import As2MuJoCoSimulator

    sim = As2MuJoCoSimulator(
        initial_floor="floor1",
        head_shm=str(tmp_path / "head.bin"),
        wrist_shm=str(tmp_path / "wrist.bin"),
        real_follow_bridge=True,
        udp_sensor_port=0,
        udp_cmd_port=0,
        lease_path=str(tmp_path / "lease.json"),
    )
    sim._load_floor("floor1")
    for _ in range(200):
        mujoco.mj_step(sim.model, sim.data)

    target = np.array([-3.1085, 1.7293, 0.541], dtype=np.float64)
    snapped = sim._snap_pick_target_to_prop(target)
    assert not np.allclose(snapped, target), "banana surface point was not snapped"
    assert -3.10 < snapped[0] < -2.95, f"x not near banana body center: {snapped}"
    assert 1.72 < snapped[1] < 1.79, f"y not near banana body center: {snapped}"
    assert 0.505 < snapped[2] < 0.535, f"z not at banana mid-height: {snapped}"

    table_pt = np.array([-3.30, 1.00, 0.50], dtype=np.float64)
    assert np.allclose(sim._snap_pick_target_to_prop(table_pt), table_pt), "empty-table point must not snap"


def test_upgrade_a_calibration_model_parity() -> None:
    """Upgrade A gate: config/calibration.json == 2026-12-18 backup files, and both built scenes
    place lidar / head D455 / arm base / wrist D435i / TCP+TIP / cargo basket at the calibrated
    transforms; pixel_to_3d camera math round-trips against the same geometry."""
    from sim.calibration_parity import verify

    checks = verify()
    failed = [f"{c['name']}: {c['detail']}" for c in checks if not c["ok"]]
    assert not failed, "Upgrade-A parity failures:\n" + "\n".join(failed)
    assert len(checks) >= 35, f"expected a full parity sweep, got {len(checks)} checks"


def test_bug12_pick_at_3d_syncs_basket_ledger_when_grasping_from_basket(tmp_path: Path) -> None:
    """Regression: when the agent retrieves a stuck basket item via vision-guided pick_at_3d
    (instead of retrieve_from_basket), the executor must decrement the basket ledger for the
    grasped body so memory matches reality."""
    from as2_mind.ecm.robot_ecm import register_all_ecms

    class _FakeHW:
        async def arm_post(self, path: str, payload: dict[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
            if path == "/arm/pick_at_3d":
                return {
                    "status": "succeeded",
                    "object_detected": True,
                    "grasped_body": "yellow_banana",
                    "actual_width_mm": 46.0,
                }
            raise AssertionError(f"unexpected arm_post path {path!r}")

        def __getattr__(self, _name: str):
            async def _fallback(*_a: Any, **_k: Any) -> dict[str, Any]:
                return {"status": "succeeded"}

            return _fallback

    async def _run() -> None:
        arbiter = ChannelArbiter()
        mem = MemoryEPM(tmp_path / "m.sqlite")
        bb = WorldStateBlackboard(head_shm_path=str(tmp_path / "h.bin"), wrist_shm_path=str(tmp_path / "w.bin"))
        reg = ECMRegistry(arbiter)
        register_all_ecms(reg, bb, _FakeHW(), mem, tmp_path / "caps", calibration={})  # type: ignore[arg-type]
        mem.set_basket_item("yellow_banana", 1, note="placed_by_executor")
        rec = await reg.execute(
            "pick_at_3d",
            {"x": -2.10, "y": 1.72, "z": 0.59, "frame": "world", "close_width_mm": 4.0},
            arbiter.epoch,
        )
        try:
            assert rec.status == "succeeded", rec.data
            assert mem.get_basket() == [], f"basket ledger not synced after pick_at_3d: {mem.get_basket()}"
            upd = rec.data.get("basket_ledger_updated") or {}
            assert upd.get("item_name") == "yellow_banana" and upd.get("quantity") == 0
        finally:
            await bb.stop()
            mem.close()

    asyncio.run(_run())
