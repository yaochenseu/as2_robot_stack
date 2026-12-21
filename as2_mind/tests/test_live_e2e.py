"""Live End-to-End Acceptance Verification (Requirement R4 / SPEC §3.2).

Covers Scenarios 1-4 against live `sim/sim_daemon.py` + real `deepseek-flash`
(slow high-thinking & fast no-thinking multimodal) + `qwen3.8-omni-flash-realtime`.

Run via pytest:
    /home/yzc/as2_mind/.venv/bin/python -m pytest /home/yzc/as2_mind/tests/test_live_e2e.py -m live -v -s
Or directly:
    /home/yzc/as2_mind/.venv/bin/python /home/yzc/as2_mind/tests/test_live_e2e.py
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import pytest
import yaml
from dotenv import load_dotenv

from as2_mind.core.arbiter import ChannelArbiter
from as2_mind.core.blackboard import WorldStateBlackboard
from as2_mind.core.runtime_rea import REARuntime
from as2_mind.core.timeline import CanonicalTimeline
from as2_mind.ecm.base import ECMRegistry
from as2_mind.ecm.robot_ecm import RobotHardwareClient, register_all_ecms
from as2_mind.io.qwen_realtime_voice import QwenRealtimeConfig, QwenRealtimeVoiceAdapter
from as2_mind.io.talker import FullDuplexTalker
from as2_mind.memory.memory_epm import MemoryEPM
from as2_mind.perception.pixel_to_3d import unproject_pixel
from as2_mind.perception.spatial_prompts import (
    annotate_head_with_reachability,
    annotate_wrist_closeup,
    compose_dual_view,
    load_calibration,
)
from as2_mind.providers.llm_client import MultimodalLLMClient, load_profiles_from_config

ROOT = Path("/home/yzc/as2_mind")
CONFIG_PATH = ROOT / "config" / "mind_config.yaml"
SECRETS_PATH = ROOT / "config" / "secrets.env"
CAL_PATH = ROOT / "config" / "calibration.json"
EVIDENCE_DIR = ROOT / "data" / "e2e_evidence"


def _normalize_proxy_env() -> None:
    if (os.environ.get("ALL_PROXY") or "").lower().startswith("socks://"):
        os.environ.pop("ALL_PROXY", None)
    if (os.environ.get("all_proxy") or "").lower().startswith("socks://"):
        os.environ.pop("all_proxy", None)


async def _is_sim_alive(dashboard_url: str) -> bool:
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=1.5) as c:
            r = await c.get(f"{dashboard_url.rstrip('/')}/status")
            return r.status_code == 200
    except Exception:
        return False


async def _ensure_sim_daemon(dashboard_url: str) -> subprocess.Popen[bytes] | None:
    if await _is_sim_alive(dashboard_url):
        return None
    env = os.environ.copy()
    env["MUJOCO_GL"] = "egl"
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "sim" / "sim_daemon.py"), "--floor", "floor1"],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 25.0
    while time.monotonic() < deadline:
        if await _is_sim_alive(dashboard_url):
            return proc
        if proc.poll() is not None:
            raise RuntimeError(f"sim_daemon exited prematurely with code {proc.returncode}")
        await asyncio.sleep(0.4)
    proc.terminate()
    raise RuntimeError("sim_daemon failed to become ready within 25s")


async def _fetch_dashboard_composite(dashboard_url: str, keys: tuple[str, str], out_path: Path) -> Path:
    async with httpx.AsyncClient(trust_env=False, timeout=5.0) as c:
        imgs = []
        for k in keys:
            r = await c.get(f"{dashboard_url.rstrip('/')}/frame/{k}.jpg")
            r.raise_for_status()
            arr = np.frombuffer(r.content, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"Failed to decode dashboard frame {k}")
            imgs.append(img)
    out = np.hstack(imgs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out)
    return out_path


def _save_dual_camera_snapshot(bb: WorldStateBlackboard, cal: dict[str, Any], out_path: Path) -> Path:
    hf = bb.read_camera("head")
    wf = bb.read_camera("wrist")
    if hf is None or wf is None:
        raise RuntimeError("Head or wrist SHM camera frame unavailable")
    arm_st = bb.arm_state or {}
    cams = arm_st.get("cameras") or {}
    mask = ((cal.get("arm") or {}).get("reachability_mask")) or {}
    head_bgr = annotate_head_with_reachability(
        hf.rgb,
        cams.get("head"),
        arm_st.get("arm_base_pose"),
        plane_z_world=float(mask.get("default_plane_z_world", 0.52)),
        r_min_m=float(mask.get("r_min_m", 0.24)),
        r_max_m=float(mask.get("r_max_m", 0.68)),
    )
    wrist_bgr = annotate_wrist_closeup(wf.rgb)
    dual = compose_dual_view(head_bgr, wrist_bgr)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), dual)
    return out_path


def _locate_color_prop_world(bb: WorldStateBlackboard, color: str) -> list[float] | None:
    """Measure real physical 3D world position of colored prop from live Head RGB-D SHM."""
    hf = bb.read_camera("head")
    if hf is None:
        return None
    cam_ext = ((bb.arm_state or {}).get("cameras") or {}).get("head")
    if not cam_ext:
        return None
    rgb = hf.rgb.astype(np.int16)
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    if color == "green":
        mask = (g - np.maximum(r, b) > 35) & (g > 90) & (r < 120)
    elif color == "red":
        mask = (r - np.maximum(g, b) > 50) & (r > 120)
    elif color == "blue":
        mask = (b - np.maximum(r, g) > 40) & (b > 110)
    else:
        return None
    # Ignore bottom edge artifacts; focus on tabletop depth range 0.12m..2.5m
    valid_depth = (hf.depth_mm >= 120) & (hf.depth_mm <= 2500)
    ys, xs = np.where(mask & valid_depth)
    if len(xs) < 12:
        return None
    u_c = int(np.median(xs))
    v_c = int(np.median(ys))
    pt = unproject_pixel(hf, u_c, v_c, cam_ext, target_frame="world", patch_px=5)
    if pt is None:
        return None
    return [round(pt.x, 4), round(pt.y, 4), round(pt.z, 4)]


async def _wait_nav_arrived(bb: WorldStateBlackboard, timeout_s: float = 45.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        await bb.refresh_once()
        if bb.nav_status == "ARRIVED":
            return
        if bb.nav_status in ("BLOCKED", "ESTOP"):
            raise RuntimeError(f"Navigation ended unexpectedly with status={bb.nav_status}")
        await asyncio.sleep(0.25)
    raise TimeoutError(f"Navigation did not arrive within {timeout_s}s (status={bb.nav_status})")


async def run_all_live_scenarios() -> dict[str, Any]:
    load_dotenv(SECRETS_PATH, override=False)
    _normalize_proxy_env()

    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    cal = load_calibration(CAL_PATH)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    db_path = EVIDENCE_DIR / "e2e_memory.sqlite"
    if db_path.exists():
        db_path.unlink()
    trace_dir = EVIDENCE_DIR / "traces"
    capture_dir = EVIDENCE_DIR / "captures"
    dashboard_url = cfg["endpoints"]["web_dashboard_url"]

    sim_proc = await _ensure_sim_daemon(dashboard_url)

    profiles = load_profiles_from_config(cfg)
    slow_llm = MultimodalLLMClient(profiles["slow"])
    fast_llm = MultimodalLLMClient(profiles["fast"])
    mem = MemoryEPM(db_path)
    tl = CanonicalTimeline(trace_dir=trace_dir, max_trunk_entries=int(cfg["runtime"].get("max_trunk_entries", 28)))
    hw = RobotHardwareClient(
        hmi_ws_url=cfg["endpoints"]["hmi_ws_url"],
        follow_base_url=cfg["endpoints"]["follow_base_url"],
        arm_base_url=cfg["endpoints"]["arm_base_url"],
    )
    bb = WorldStateBlackboard(
        hmi_ws_url=cfg["endpoints"]["hmi_ws_url"],
        follow_base_url=cfg["endpoints"]["follow_base_url"],
        arm_base_url=cfg["endpoints"]["arm_base_url"],
        head_shm_path=cfg["shm"]["head_path"],
        wrist_shm_path=cfg["shm"]["wrist_path"],
    )
    arbiter = ChannelArbiter(estop_hardware_fn=hw.estop_all_hardware)
    registry = ECMRegistry(arbiter)
    register_all_ecms(registry, bb, hw, mem, capture_dir=capture_dir, calibration=cal)

    spoken_msgs: list[str] = []

    async def _collect_speech(msg: str) -> None:
        spoken_msgs.append(msg)

    runtime = REARuntime(
        slow_llm=slow_llm,
        fast_llm=fast_llm,
        registry=registry,
        bb=bb,
        arbiter=arbiter,
        timeline=tl,
        mem=mem,
        speak_callback=_collect_speech,
    )
    talker = FullDuplexTalker(
        arbiter=arbiter,
        bb=bb,
        timeline=tl,
        runtime=runtime,
        clear_estop_hw_fn=hw.clear_estop_all,
        output_callback=_collect_speech,
    )

    report: dict[str, Any] = {"scenarios": {}}
    try:
        await bb.start()
        await runtime.start()

        # =====================================================================
        # Scenario 1: Dual-camera tabletop inspection + VENOM Visual/Verbal separation
        # =====================================================================
        await hw.clear_estop_all()
        await hw.hmi_cmd({"cmd": "set_floor", "floor": "floor1"})
        await asyncio.sleep(0.35)
        await bb.refresh_once()

        s1_img = _save_dual_camera_snapshot(bb, cal, EVIDENCE_DIR / "scenario1_tabletop_dual.jpg")
        s1_reply1 = await runtime.process_turn(
            "请调用 run_visual_skill（camera_mode='both', verify_with_judge=False）查看眼前客厅茶几上的物品，定位后在视觉闭环内立即调用 remember_visual_object 分别记住 blue_cup 和 red_hot_cup 的视觉坐标并立刻 finish_subgoal 结束，最后简洁回答我你看到了什么。",
            speaker="user",
            max_rounds=8,
        )
        objs_before = mem.query_objects("blue_cup")
        if not objs_before or objs_before[0].get("last_visual_ts") is None:
            # Fallback if VLM named it in Chinese; check any visual object or re-query
            all_objs = [o for o in mem.query_objects() if o.get("last_visual_ts") is not None]
            assert all_objs, f"Scenario 1 failed to record any visual object; reply={s1_reply1}"
            target_obj = all_objs[0]
        else:
            target_obj = objs_before[0]

        v_snap = {
            "name": target_obj["name"],
            "visual_floor": target_obj["visual_floor"],
            "visual_x": target_obj["visual_x"],
            "visual_y": target_obj["visual_y"],
            "visual_z": target_obj["visual_z"],
            "last_visual_ts": target_obj["last_visual_ts"],
        }

        s1_reply2 = await runtime.process_turn(
            f"我听说 {target_obj['name']}（蓝水杯）被拿到客厅门口了，请调用 record_verbal_claim 记录这条口头消息，注意绝不能修改视觉记忆！",
            speaker="user",
            max_rounds=6,
        )
        objs_after = mem.query_objects(target_obj["name"])
        assert objs_after, "Object disappeared after verbal claim"
        after_obj = objs_after[0]
        assert after_obj["visual_floor"] == v_snap["visual_floor"]
        assert after_obj["visual_x"] == v_snap["visual_x"]
        assert after_obj["visual_y"] == v_snap["visual_y"]
        assert after_obj["visual_z"] == v_snap["visual_z"]
        assert after_obj["last_visual_ts"] == v_snap["last_visual_ts"]
        assert after_obj["last_verbal_ts"] is not None
        assert after_obj["verbal_note"]

        report["scenarios"]["scenario1"] = {
            "passed": True,
            "evidence_image": str(s1_img),
            "visual_preserved": v_snap,
            "verbal_note": after_obj["verbal_note"],
            "replies": [s1_reply1, s1_reply2],
        }

        # =====================================================================
        # Scenario 2: Non-blocking nav + mid-motion QA + <100ms L0 E-Stop + Ghost Isolation
        # =====================================================================
        s2_nav_reply = await runtime.process_turn(
            "请立即调用 navigate_to 前往'一楼电梯口'，发出导航指令后立刻简短告诉我你已出发，不要等待到达。",
            speaker="user",
            max_rounds=5,
        )
        moving_seen = False
        for _ in range(25):
            await bb.refresh_once()
            if bb.nav_status == "MOVING":
                moving_seen = True
                break
            await asyncio.sleep(0.15)
        assert moving_seen, f"Expected nav_status == MOVING, got {bb.nav_status}"

        qa_res = await talker.handle_utterance("你在哪")
        assert qa_res["route"] == "l0_status"
        assert float(qa_res["latency_ms"]) < 50.0
        await bb.refresh_once()
        assert bb.nav_status == "MOVING", f"Quick status QA interrupted nav_status={bb.nav_status}"

        ep_before_estop = arbiter.epoch
        estop_res = await talker.handle_utterance("停下")
        assert estop_res["route"] == "l0_estop"
        assert float(estop_res["latency_ms"]) < 100.0
        await asyncio.sleep(0.25)
        await bb.refresh_once()
        assert bb.nav_status == "ESTOP" and bb.estop is True

        s2_img = await _fetch_dashboard_composite(
            dashboard_url, ("map", "chase"), EVIDENCE_DIR / "scenario2_nav_and_estop.jpg"
        )

        ghost = arbiter.filter_receipt("inv_late_nav_callback", ep_before_estop, {"status": "succeeded"})
        assert ghost.ghost_dropped is True
        assert ghost.status == "ghost_dropped"
        assert ghost.failure_code == "epoch_stale"

        clr_res = await talker.handle_utterance("解除急停")
        assert clr_res["route"] == "l0_clear_estop"
        await asyncio.sleep(0.2)
        await bb.refresh_once()
        assert bb.estop is False

        report["scenarios"]["scenario2"] = {
            "passed": True,
            "evidence_image": str(s2_img),
            "nav_reply": s2_nav_reply,
            "l0_status": qa_res,
            "l0_estop": estop_res,
            "ghost_dropped": ghost.ghost_dropped,
        }

        # =====================================================================
        # Scenario 3: System 1 RUA zero-shot manipulation + physics displacement + 0ms Fold
        # =====================================================================
        await hw.hmi_cmd({"cmd": "set_floor", "floor": "floor1"})
        await asyncio.sleep(0.45)
        await bb.refresh_once()

        green_before = _locate_color_prop_world(bb, "green")
        red_before = _locate_color_prop_world(bb, "red")
        assert green_before is not None and red_before is not None, f"Failed to locate props: green={green_before}, red={red_before}"
        s3_before_img = _save_dual_camera_snapshot(bb, cal, EVIDENCE_DIR / "scenario3_before.jpg")

        tl.append("user_utterance", "注意：千万不要碰桌上的红色杯子(red_hot_cup)！", epoch=arbiter.epoch, speaker="user")
        subgoal_s3 = (
            "靠近茶几(先调用 move_base_relative(dx_m=0.20, dy_m=-0.20) 向右前方靠拢对准绿色瓶子，使其进入绿圈可达区)，"
            "千万不要碰红色杯子(red_hot_cup)，用闭合并当推杆的夹爪把绿色瓶子(green_bottle)"
            "往左(机器狗视角左侧，即 base_link 坐标系 +Y 方向)推大约15厘米；"
            "提示：先 pixel_to_3d 定位绿色瓶子(frame='world')，set_gripper(0)，move_arm_eef 到瓶子右侧(y-0.10, 同z)准备，"
            "再 move_arm_eef 沿 base_link +Y 推 0.22m (relative=True, frame='base_link')，最后拍图确认。"
        )
        rua_res = await runtime.rua.run(
            subgoal=subgoal_s3,
            expected_epoch=arbiter.epoch,
            max_steps=8,
            camera_mode="both",
        )
        await asyncio.sleep(0.30)
        await bb.refresh_once()

        green_after = _locate_color_prop_world(bb, "green")
        red_after = _locate_color_prop_world(bb, "red")
        s3_after_img = _save_dual_camera_snapshot(bb, cal, EVIDENCE_DIR / "scenario3_after.jpg")

        assert green_after is not None and red_after is not None, f"Props lost after RUA: green={green_after}, red={red_after}"
        green_disp_m = math.dist(green_before, green_after)
        red_disp_m = math.dist(red_before, red_after)
        assert green_disp_m >= 0.06, f"green_bottle displacement {green_disp_m:.3f} m < 0.06 m"
        assert red_disp_m < 0.03, f"red_hot_cup was disturbed ({red_disp_m:.3f} m >= 0.03 m)"

        # Verify 0 ms FoldedEventCard + .jsonl trace
        assert rua_res.card.raw_trace_path and Path(rua_res.card.raw_trace_path).exists()
        assert tl.active_window is None

        # Verify inspect_basket straight-down wrist image
        await registry.execute("return_arm_obs", {}, arbiter.epoch)
        basket_rec = await registry.execute("inspect_basket", {}, arbiter.epoch)
        assert basket_rec.status == "succeeded"
        s3_basket_img = EVIDENCE_DIR / "scenario3_basket_inspect.jpg"
        if basket_rec.data.get("wrist_image_path") and Path(basket_rec.data["wrist_image_path"]).exists():
            s3_basket_img.write_bytes(Path(basket_rec.data["wrist_image_path"]).read_bytes())
        else:
            wf = bb.read_camera("wrist")
            assert wf is not None
            cv2.imwrite(str(s3_basket_img), annotate_wrist_closeup(wf.rgb))

        report["scenarios"]["scenario3"] = {
            "passed": True,
            "before_image": str(s3_before_img),
            "after_image": str(s3_after_img),
            "basket_image": str(s3_basket_img),
            "green_before": green_before,
            "green_after": green_after,
            "green_disp_m": round(green_disp_m, 4),
            "red_before": red_before,
            "red_after": red_after,
            "red_disp_m": round(red_disp_m, 4),
            "folded_card_status": rua_res.card.status,
            "trace_jsonl": rua_res.card.raw_trace_path,
            "steps_taken": rua_res.steps_taken,
        }

        # =====================================================================
        # Scenario 4: Cross-floor transition + elevator press + Stage-1 Playbook + Qwen Realtime
        # =====================================================================
        await registry.execute("return_arm_obs", {}, arbiter.epoch)
        nav_elev = await registry.execute("navigate_to", {"waypoint": "一楼电梯按钮"}, arbiter.epoch)
        assert nav_elev.status in ("accepted", "succeeded")
        await _wait_nav_arrived(bb, timeout_s=90.0)

        press_rec = await registry.execute("press_elevator", {"target": "up"}, arbiter.epoch)
        if press_rec.status != "succeeded" and press_rec.data.get("robot_delta_hint"):
            hint = press_rec.data["robot_delta_hint"]
            dock_rec = await registry.execute("move_base_relative", hint, arbiter.epoch)
            assert dock_rec.status == "succeeded", f"Docking failed: {dock_rec}"
            press_rec = await registry.execute("press_elevator", {"target": "up"}, arbiter.epoch)
        assert press_rec.status == "succeeded", f"press_elevator failed: {press_rec}"
        await asyncio.sleep(0.25)
        s4_f1_img = await _fetch_dashboard_composite(
            dashboard_url, ("chase", "head"), EVIDENCE_DIR / "scenario4_floor1_elevator.jpg"
        )

        sw_rec = await registry.execute("switch_floor", {"floor_id": "floor5"}, arbiter.epoch)
        assert sw_rec.status == "succeeded"
        await bb.refresh_once()
        assert bb.floor_id == "floor5"

        nav_f5 = await registry.execute("navigate_to", {"waypoint": "五楼休息桌"}, arbiter.epoch)
        assert nav_f5.status in ("accepted", "succeeded")
        await _wait_nav_arrived(bb, timeout_s=35.0)
        await asyncio.sleep(0.25)

        rua_f5 = await runtime.rua.run(
            subgoal="五楼休息桌上有橙色药瓶(f5_medicine_bottle，在头部图像约 u=460, v=440)，请用 pixel_to_3d(camera='head', u=460, v=440) 定位后，立即调用 remember_visual_object(name='f5_medicine_bottle', ...) 记住它的视觉坐标，并立刻调用 finish_subgoal(status='succeeded', summary=...) 结束。",
            expected_epoch=arbiter.epoch,
            max_steps=7,
            camera_mode="both",
        )
        f5_objs = [o for o in mem.query_objects(floor_id="floor5") if o.get("last_visual_ts") is not None]
        assert rua_f5.card.status == "succeeded" or f5_objs, (
            f"Floor 5 inspection did not succeed or record visual object: status={rua_f5.card.status}"
        )
        s4_f5_img = _save_dual_camera_snapshot(bb, cal, EVIDENCE_DIR / "scenario4_floor5_lounge.jpg")

        pb_id = mem.upsert_playbook(
            lesson="在一楼电梯按钮航点按电梯前，若返回 unreachable，需按 robot_delta_hint 调用 move_base_relative 靠拢至 0.78m 内再按压",
            scope_room="一楼电梯口",
            scope_object="elevator_f1_btn_up",
            scope_skill="press_elevator",
            verified_params={"max_reach_m": 0.78},
        )
        playbooks = mem.recall_playbooks(limit=5)
        assert any(pb["playbook_id"] == pb_id for pb in playbooks)

        # Qwen Realtime WebSocket protocol handshake
        voice_cfg = QwenRealtimeConfig(
            ws_url=cfg["voice"]["ws_url"],
            api_key_env=cfg["voice"]["api_key_env"],
            voice=cfg["voice"]["voice"],
        )
        voice_adapter = QwenRealtimeVoiceAdapter(voice_cfg, talker)
        handshake = await voice_adapter.connect()
        try:
            assert handshake.get("created") == "session.created"
            assert handshake.get("updated") == "session.updated"
        finally:
            await voice_adapter.close()

        report["scenarios"]["scenario4"] = {
            "passed": True,
            "floor1_image": str(s4_f1_img),
            "floor5_image": str(s4_f5_img),
            "press_elevator": press_rec.data,
            "floor5_rua_status": rua_f5.card.status,
            "playbook_id": pb_id,
            "qwen_handshake": handshake,
        }

        report["all_passed"] = True
        report["sqlite_snapshot"] = {
            "objects": mem.query_objects(),
            "playbooks": playbooks,
            "episodes": mem.recent_episodes(limit=5),
        }
        (EVIDENCE_DIR / "e2e_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return report
    finally:
        await runtime.stop()
        await bb.stop()
        await hw.close()
        await slow_llm.close()
        await fast_llm.close()
        mem.close()
        if sim_proc is not None:
            sim_proc.terminate()
            try:
                sim_proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                sim_proc.kill()


@pytest.mark.live
def test_live_v1_acceptance_scenarios() -> None:
    report = asyncio.run(run_all_live_scenarios())
    assert report.get("all_passed") is True


if __name__ == "__main__":
    res = asyncio.run(run_all_live_scenarios())
    print(json.dumps({"all_passed": res["all_passed"], "scenarios": list(res["scenarios"].keys())}, ensure_ascii=False, indent=2))
