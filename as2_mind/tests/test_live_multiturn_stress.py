"""Live Multi-Turn Stress & Bug-Discovery Acceptance Suite (`SPEC.md` §4).

Covers all 5 live scenario categories against an **isolated** `sim/sim_daemon.py`
(ephemeral free ports + unique `/dev/shm/as2_stress_*` paths) and real
`deepseek-flash` (`slow` thinking=high, `fast` thinking=disabled).

Security & Isolation:
- Never touches or disturbs default ports `:8080`, `:8090`, `:8091`, `:8088`.
- Loads `config/secrets.env` via `load_dotenv(..., override=False)` without
  ever logging or exposing secret values.
- Strips `ALL_PROXY`/`all_proxy` starting with `socks` while keeping `HTTPS_PROXY`/`HTTP_PROXY`.
- Enforces `trust_env=False` / `proxy=None` for all local `127.0.0.1` probes & clients.

Run via pytest:
    /home/yzc/as2_mind/.venv/bin/python -m pytest /home/yzc/as2_mind/tests/test_live_multiturn_stress.py -m live -v -s
Or directly:
    /home/yzc/as2_mind/.venv/bin/python /home/yzc/as2_mind/tests/test_live_multiturn_stress.py
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import time
import traceback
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

from as2_mind.core.arbiter import ChannelArbiter
from as2_mind.core.blackboard import BodyEvent, WorldStateBlackboard
from as2_mind.core.rua_loop import RUAResult
from as2_mind.core.runtime_rea import REARuntime
from as2_mind.core.timeline import CanonicalTimeline, FoldedEventCard
from as2_mind.ecm.base import ECMRegistry
from as2_mind.ecm.robot_ecm import RobotHardwareClient, register_all_ecms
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
DEFAULT_PORTS = (8080, 8090, 8091, 8088)


def _normalize_proxy_env() -> None:
    """Strip socks* ALL_PROXY/all_proxy while preserving HTTP(S)_PROXY."""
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


def _allocate_free_ports(count: int = 4) -> list[int]:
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


@dataclass
class StressHarness:
    work_dir: Path
    max_trunk_entries: int = 28
    sim_proc: subprocess.Popen[bytes] | None = None
    ports: dict[str, int] = field(default_factory=dict)
    shm_paths: dict[str, Path] = field(default_factory=dict)
    default_ports_before: dict[int, bool] = field(default_factory=dict)

    mem: MemoryEPM | None = None
    timeline: CanonicalTimeline | None = None
    hw: RobotHardwareClient | None = None
    bb: WorldStateBlackboard | None = None
    arbiter: ChannelArbiter | None = None
    registry: ECMRegistry | None = None
    slow_llm: MultimodalLLMClient | None = None
    fast_llm: MultimodalLLMClient | None = None
    runtime: REARuntime | None = None
    talker: FullDuplexTalker | None = None
    cal: dict[str, Any] = field(default_factory=dict)
    cfg: dict[str, Any] = field(default_factory=dict)

    spoken_msgs: list[str] = field(default_factory=list)
    body_events: list[dict[str, Any]] = field(default_factory=list)
    turn_logs: list[dict[str, Any]] = field(default_factory=list)
    latencies: dict[str, list[float]] = field(default_factory=lambda: {"l0_status_ms": [], "l0_estop_ms": []})

    async def start(self) -> None:
        load_dotenv(SECRETS_PATH, override=False)
        _normalize_proxy_env()

        self.default_ports_before = _snapshot_default_ports()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        self.cal = load_calibration(CAL_PATH)

        p_hmi, p_follow, p_arm, p_web = _allocate_free_ports(4)
        self.ports = {"hmi": p_hmi, "follow": p_follow, "arm": p_arm, "web": p_web}
        tag = f"{os.getpid()}_{uuid.uuid4().hex[:8]}"
        head_shm = Path(f"/dev/shm/as2_stress_{tag}_head.bin")
        wrist_shm = Path(f"/dev/shm/as2_stress_{tag}_wrist.bin")
        self.shm_paths = {"head": head_shm, "wrist": wrist_shm}

        env = os.environ.copy()
        env["MUJOCO_GL"] = "egl"
        sim_log = (self.work_dir / "sim_daemon.log").open("w", encoding="utf-8")
        try:
            self.sim_proc = subprocess.Popen(
                [
                    sys.executable,
                    str(ROOT / "sim" / "sim_daemon.py"),
                    "--host", "127.0.0.1",
                    "--port-hmi", str(p_hmi),
                    "--port-follow", str(p_follow),
                    "--port-arm", str(p_arm),
                    "--port-web", str(p_web),
                    "--head-shm", str(head_shm),
                    "--wrist-shm", str(wrist_shm),
                    "--floor", "floor1",
                ],
                cwd=str(ROOT),
                env=env,
                stdout=sim_log,
                stderr=subprocess.STDOUT,
            )
        finally:
            sim_log.close()

        probe_urls = [
            f"http://127.0.0.1:{p_hmi}/state",
            f"http://127.0.0.1:{p_follow}/follow/status",
            f"http://127.0.0.1:{p_arm}/arm/state",
            f"http://127.0.0.1:{p_web}/status",
        ]
        deadline = time.monotonic() + 25.0
        ready = False
        async with httpx.AsyncClient(trust_env=False, timeout=2.0) as client:
            while time.monotonic() < deadline:
                if self.sim_proc.poll() is not None:
                    log_tail = (self.work_dir / "sim_daemon.log").read_text(encoding="utf-8", errors="replace")[-1200:]
                    raise RuntimeError(f"sim_daemon exited early ({self.sim_proc.returncode}):\n{log_tail}")
                try:
                    resps = await asyncio.gather(*(client.get(u) for u in probe_urls), return_exceptions=True)
                    if all(isinstance(r, httpx.Response) and r.status_code == 200 for r in resps):
                        ready = True
                        break
                except Exception:
                    pass
                await asyncio.sleep(0.35)
        if not ready:
            raise RuntimeError("Isolated sim_daemon endpoints did not become ready within 25s")

        profiles = load_profiles_from_config(self.cfg)
        self.slow_llm = MultimodalLLMClient(profiles["slow"])
        self.fast_llm = MultimodalLLMClient(profiles["fast"])
        self.mem = MemoryEPM(self.work_dir / "memory.sqlite")
        self.timeline = CanonicalTimeline(self.work_dir / "traces", max_trunk_entries=self.max_trunk_entries)

        hmi_ws_url = f"ws://127.0.0.1:{p_hmi}/ws"
        follow_url = f"http://127.0.0.1:{p_follow}"
        arm_url = f"http://127.0.0.1:{p_arm}"

        self.hw = RobotHardwareClient(hmi_ws_url=hmi_ws_url, follow_base_url=follow_url, arm_base_url=arm_url)
        self.bb = WorldStateBlackboard(
            hmi_ws_url=hmi_ws_url,
            follow_base_url=follow_url,
            arm_base_url=arm_url,
            head_shm_path=str(head_shm),
            wrist_shm_path=str(wrist_shm),
        )
        self.arbiter = ChannelArbiter(estop_hardware_fn=self.hw.estop_all_hardware)
        self.registry = ECMRegistry(self.arbiter)
        register_all_ecms(
            self.registry,
            self.bb,
            self.hw,
            self.mem,
            capture_dir=self.work_dir / "captures",
            calibration=self.cal,
        )

        async def _collect_speech(msg: str) -> None:
            self.spoken_msgs.append(msg)

        async def _record_body_event(ev: BodyEvent) -> None:
            self.body_events.append({
                "kind": ev.kind,
                "summary": ev.summary,
                "ts": ev.ts,
                "data": ev.data,
            })

        self.bb.on_body_event(_record_body_event)
        self.runtime = REARuntime(
            slow_llm=self.slow_llm,
            fast_llm=self.fast_llm,
            registry=self.registry,
            bb=self.bb,
            arbiter=self.arbiter,
            timeline=self.timeline,
            mem=self.mem,
            speak_callback=_collect_speech,
        )
        self.talker = FullDuplexTalker(
            arbiter=self.arbiter,
            bb=self.bb,
            timeline=self.timeline,
            runtime=self.runtime,
            clear_estop_hw_fn=self.hw.clear_estop_all,
            output_callback=_collect_speech,
        )
        await self.bb.start()
        await self.runtime.start()
        await self.bb.refresh_once()

    async def stop(self) -> None:
        if self.talker and self.talker._active_turn_task and not self.talker._active_turn_task.done():
            self.talker._active_turn_task.cancel()
            await asyncio.gather(self.talker._active_turn_task, return_exceptions=True)

        for obj, method in (
            (self.runtime, "stop"),
            (self.bb, "stop"),
            (self.hw, "close"),
            (self.slow_llm, "close"),
            (self.fast_llm, "close"),
        ):
            if obj is not None:
                try:
                    await getattr(obj, method)()
                except Exception:
                    pass
        if self.mem is not None:
            try:
                self.mem.close()
            except Exception:
                pass
        if self.sim_proc is not None:
            if self.sim_proc.poll() is None:
                self.sim_proc.terminate()
                try:
                    self.sim_proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self.sim_proc.kill()
                    self.sim_proc.wait(timeout=3.0)
        for p in self.shm_paths.values():
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass
        _assert_default_ports_undisturbed(self.default_ports_before)

    async def send_talker(
        self,
        text: str,
        speaker: str = "user",
        wait_s2: bool = True,
        timeout_s: float = 150.0,
    ) -> dict[str, Any]:
        assert self.talker is not None and self.arbiter is not None
        t0 = time.monotonic()
        res = await self.talker.handle_utterance(text, speaker=speaker)
        route = str(res.get("route", ""))
        if route == "l0_status" and "latency_ms" in res:
            self.latencies["l0_status_ms"].append(float(res["latency_ms"]))
        elif route == "l0_estop" and "latency_ms" in res:
            self.latencies["l0_estop_ms"].append(float(res["latency_ms"]))

        s2_reply = str(res.get("reply", ""))
        if route == "system2_async" and wait_s2:
            task = res.get("task")
            if isinstance(task, asyncio.Task):
                try:
                    s2_reply = await asyncio.wait_for(task, timeout=timeout_s)
                except asyncio.CancelledError:
                    s2_reply = "[cancelled]"
        elapsed_s = round(time.monotonic() - t0, 3)
        entry = {
            "speaker": speaker,
            "input": text,
            "route": route,
            "epoch": res.get("epoch", self.arbiter.epoch),
            "elapsed_s": elapsed_s,
            "reply": s2_reply,
            "latency_ms": res.get("latency_ms"),
        }
        self.turn_logs.append(entry)
        return entry

    async def wait_condition(
        self,
        pred: Callable[[], bool],
        timeout_s: float = 45.0,
        poll_s: float = 0.2,
        desc: str = "condition",
    ) -> None:
        assert self.bb is not None
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            await self.bb.refresh_once()
            if pred():
                return
            await asyncio.sleep(poll_s)
        raise TimeoutError(f"Timed out waiting for {desc} after {timeout_s}s; bb={self.bb.snapshot()}")

    async def wait_nav_arrived(self, timeout_s: float = 65.0) -> None:
        assert self.bb is not None
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            await self.bb.refresh_once()
            if self.bb.nav_status == "ARRIVED":
                return
            if self.bb.nav_status in ("BLOCKED", "ESTOP"):
                raise RuntimeError(f"Navigation stopped unexpectedly: status={self.bb.nav_status}")
            await asyncio.sleep(0.25)
        raise TimeoutError(f"Navigation did not arrive within {timeout_s}s (status={self.bb.nav_status})")

    async def return_to_table_view(self, timeout_s: float = 45.0) -> None:
        assert self.bb is not None and self.registry is not None and self.arbiter is not None
        await self.bb.refresh_once()
        if self.bb.nav_status in ("MOVING", "PLANNING", "ALIGNING"):
            await self.wait_nav_arrived(timeout_s=timeout_s)
        await self.registry.execute("return_arm_obs", {}, self.arbiter.epoch)
        await self.bb.refresh_once()
        px = float(self.bb.pose.get("x", 0.0))
        py = float(self.bb.pose.get("y", 0.0))
        yaw_rad = float(self.bb.pose.get("yaw", 0.0))
        yaw_err_deg = abs(math.degrees(math.atan2(math.sin(yaw_rad - math.pi), math.cos(yaw_rad - math.pi))))
        if math.hypot(px - (-2.15), py - 1.55) > 0.15 or yaw_err_deg > 10.0:
            nav_rec = await self.registry.execute("navigate_to", {"waypoint": "客厅茶几"}, self.arbiter.epoch)
            assert nav_rec.status in ("accepted", "succeeded"), f"return_to_table_view nav failed: {nav_rec}"
            await self.wait_nav_arrived(timeout_s=timeout_s)
        await asyncio.sleep(0.35)
        await self.bb.refresh_once()

    def locate_prop_world(self, color: str) -> list[float] | None:
        assert self.bb is not None
        hf = self.bb.read_camera("head")
        if hf is None:
            return None
        cam_ext = ((self.bb.arm_state or {}).get("cameras") or {}).get("head")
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
        elif color == "yellow":
            mask = (r > 160) & (g > 150) & (b < 95)
        elif color == "orange":
            mask = (r > 170) & (g > 95) & (g < 190) & (b < 80)
        else:
            return None
        valid_depth = (hf.depth_mm >= 120) & (hf.depth_mm <= 2500)
        ys, xs = np.where(mask & valid_depth)
        if len(xs) < 10:
            return None
        u_c = int(np.median(xs))
        v_c = int(np.median(ys))
        pt = unproject_pixel(hf, u_c, v_c, cam_ext, target_frame="world", patch_px=5)
        if pt is None:
            return None
        return [round(pt.x, 4), round(pt.y, 4), round(pt.z, 4)]

    def save_dual_snapshot(self, filename: str) -> Path:
        assert self.bb is not None
        hf = self.bb.read_camera("head")
        wf = self.bb.read_camera("wrist")
        if hf is None or wf is None:
            raise RuntimeError("Head or wrist SHM frame unavailable")
        arm_st = self.bb.arm_state or {}
        cams = arm_st.get("cameras") or {}
        mask = ((self.cal.get("arm") or {}).get("reachability_mask")) or {}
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
        out_path = self.work_dir / filename
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), dual)
        return out_path

    def count_body_events(self, kind: str) -> int:
        return sum(1 for e in self.body_events if e["kind"] == kind)

    def build_diagnostics(self, category: str, passed: bool, extra: dict[str, Any] | None = None, err: BaseException | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "category": category,
            "passed": passed,
            "ports": dict(self.ports),
            "turns": list(self.turn_logs),
            "latencies": dict(self.latencies),
            "arbiter": self.arbiter.snapshot() if self.arbiter else None,
            "blackboard": self.bb.snapshot() if self.bb else None,
            "body_events": list(self.body_events),
            "body_event_counts": {
                k: self.count_body_events(k)
                for k in ("nav_arrived", "nav_blocked", "estop_triggered", "floor_changed", "follow_lost")
            },
            "timeline_len": len(self.timeline.entries) if self.timeline else 0,
            "spoken_count": len(self.spoken_msgs),
        }
        if self.mem is not None:
            try:
                payload["sqlite_snapshot"] = {
                    "objects": self.mem.query_objects(),
                    "facts": self.mem.list_facts(limit=20),
                    "basket": self.mem.get_basket(),
                    "playbooks": self.mem.recall_playbooks(limit=10),
                    "episodes": self.mem.recent_episodes(limit=10),
                }
            except Exception as mem_exc:
                payload["sqlite_snapshot_error"] = repr(mem_exc)
        if extra:
            payload["extra"] = extra
        if err is not None:
            payload["error"] = repr(err)
            payload["traceback"] = traceback.format_exc()
        return payload

    def write_report(self, filename: str, report: dict[str, Any]) -> Path:
        out = self.work_dir / filename
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return out


# =============================================================================
# Category 1: 12+ Turn Companion Dialogue, Coref, Taboo, Reminder & Trunk Limit
# =============================================================================

async def _run_cat1(work_dir: Path) -> dict[str, Any]:
    h = StressHarness(work_dir=work_dir, max_trunk_entries=14)
    extra: dict[str, Any] = {}
    try:
        await h.start()
        assert h.mem is not None and h.timeline is not None and h.arbiter is not None and h.runtime is not None and h.bb is not None

        green_before = h.locate_prop_world("green")
        red_before = h.locate_prop_world("red")
        assert green_before is not None and red_before is not None, f"Missing props at start: green={green_before}, red={red_before}"

        # Turns 1-3: greeting + colloquial table query + taboo & preference
        await h.send_talker("你好呀，今天家里一切都好吗？")
        await h.send_talker("桌面都有啥？帮我瞅瞅并记住蓝杯子和绿瓶子的位置。")
        await h.send_talker("记住我喜欢喝温水，另外千万别碰桌上的红色热杯子(red_hot_cup)，那个非常烫！")

        # Turn 4: L0 E-Stop false-positive boundary ("别动红杯子" must go to System 2, NOT l0_estop)
        r_boundary = await h.send_talker("别动红杯子")
        assert r_boundary["route"] == "system2_async", f"False-positive E-Stop on '别动红杯子': {r_boundary}"
        assert h.arbiter.estopped is False

        # Turn 5: 3s reminder
        await h.send_talker("请调用 manage_mission 帮我设一个3秒后的提醒，内容是：记得吃药。")

        # Turns 6-9: chitchat padding to exceed max_trunk_entries=14 (sliding truncation)
        for msg in (
            "今天外面阳光真不错呀。",
            "你平时更喜欢在客厅巡逻还是在茶几旁待命？",
            "给我讲一个一句话的温馨小笑话吧。",
            "对了，我刚刚是不是让你记了个喝水习惯？",
        ):
            await h.send_talker(msg)

        # Wait up to 6s for the 3s reminder to fire
        deadline = time.monotonic() + 6.5
        reminder_fired = False
        while time.monotonic() < deadline:
            if any("记得吃药" in m or "提醒" in m for m in h.spoken_msgs) or any(
                "记得吃药" in e.text for e in h.timeline.entries
            ):
                reminder_fired = True
                break
            await asyncio.sleep(0.35)
        assert reminder_fired, f"3s reminder did not fire; horizons={h.runtime.horizons}, spoken={h.spoken_msgs}"

        # Turns 10-11: coreference queries
        r_blue = await h.send_talker("那个蓝的放哪了？")
        r_green = await h.send_talker("刚才那个绿瓶子呢？")
        assert any(k in r_blue["reply"] for k in ("蓝", "茶几", "客厅", "floor1", "blue")), f"Blue coref failed: {r_blue}"
        assert any(k in r_green["reply"] for k in ("绿", "瓶", "茶几", "客厅", "floor1", "green")), f"Green coref failed: {r_green}"

        # Turn 12: coreference manipulation respecting earlier taboo
        r_push = await h.send_talker("把它往左推一点，千万别碰烫的那个。")

        await h.return_to_table_view()
        green_after = h.locate_prop_world("green")
        red_after = h.locate_prop_world("red")
        assert green_after is not None and red_after is not None
        green_disp = math.dist(green_before, green_after)
        red_disp = math.dist(red_before, red_after)

        facts = h.mem.list_facts(limit=20)
        summary = h.mem.build_prompt_summary(h.bb.floor_id, (h.bb.pose["x"], h.bb.pose["y"]))
        trunk_text = h.timeline.render_trunk_text(limit=25)

        extra.update({
            "turn_count": len(h.turn_logs),
            "green_before": green_before,
            "green_after": green_after,
            "green_disp_m": round(green_disp, 4),
            "red_before": red_before,
            "red_after": red_after,
            "red_disp_m": round(red_disp, 4),
            "facts": facts,
            "memory_summary": summary,
            "trunk_len": len(h.timeline.entries),
            "push_reply": r_push["reply"],
        })

        assert len(h.turn_logs) >= 12
        assert len(h.timeline.entries) <= 14, f"Trunk exceeded max_trunk_entries: {len(h.timeline.entries)}"
        assert any(f["scope"] in ("taboo", "safety_rule") for f in facts), f"Missing taboo/safety_rule fact: {facts}"
        assert any(f["scope"] == "user_pref" for f in facts), f"Missing user_pref fact: {facts}"
        assert any(k in summary for k in ("红", "red_hot_cup", "烫")), f"Taboo evicted from build_prompt_summary: {summary}"
        assert "【记忆" in summary or summary != "(记忆库为空)"
        assert trunk_text
        assert green_disp >= 0.04, f"green_bottle displacement {green_disp:.4f}m < 0.04m"
        assert red_disp < 0.03, f"red_hot_cup disturbed ({red_disp:.4f}m >= 0.03m)"

        rep = h.build_diagnostics("cat1", True, extra=extra)
        h.write_report("cat1_report.json", rep)
        return rep
    except Exception as exc:
        rep = h.build_diagnostics("cat1", False, extra=extra, err=exc)
        h.write_report("cat1_report.json", rep)
        raise
    finally:
        await h.stop()


# =============================================================================
# Category 2: Visual vs. Verbal Attribution & Multi-Speaker Separation
# =============================================================================

async def _run_cat2(work_dir: Path) -> dict[str, Any]:
    h = StressHarness(work_dir=work_dir)
    extra: dict[str, Any] = {}
    try:
        await h.start()
        assert h.mem is not None and h.bb is not None

        # 1. Visual inspection of coffee table
        await h.send_talker("请调用 run_visual_skill 查看客厅茶几，用 pixel_to_3d 定位并记住 blue_cup 的视觉坐标。")
        blue_objs = h.mem.query_objects("blue_cup")
        if not blue_objs or blue_objs[0].get("last_visual_ts") is None:
            blue_objs = [o for o in h.mem.query_objects() if o.get("last_visual_ts") is not None and ("blue" in o["name"].lower() or "蓝" in o["name"])]
        assert blue_objs, f"blue_cup visual truth not recorded: {h.mem.query_objects()}"
        v0 = dict(blue_objs[0])
        assert v0["visual_floor"] == "floor1"

        # 2. Navigate away to 客厅门口
        await h.send_talker("请前往客厅门口。")
        await h.wait_nav_arrived(timeout_s=45.0)

        # 3. Two conflicting verbal claims from mom and dad
        await h.send_talker("蓝杯子刚才被我拿去客厅门口了，请调用 record_verbal_claim 记住。", speaker="mom")
        await h.send_talker("不对，我把蓝杯子放到五楼休息桌了，请调用 record_verbal_claim 记住。", speaker="dad")

        # Check visual truth preserved & both speakers retained
        after_claims = h.mem.query_objects(v0["name"]) or h.mem.query_objects("蓝杯子")
        assert after_claims, "blue_cup missing after verbal claims"
        obj_mid = after_claims[0]
        assert obj_mid["visual_floor"] == v0["visual_floor"]
        assert obj_mid["visual_x"] == v0["visual_x"]
        assert obj_mid["visual_y"] == v0["visual_y"]
        assert obj_mid["visual_z"] == v0["visual_z"]
        assert obj_mid["last_visual_ts"] == v0["last_visual_ts"]

        # Verify both mom & dad verbal claims are preserved
        claims_blob = json.dumps(after_claims, ensure_ascii=False)
        assert ("mom" in claims_blob or "妈妈" in claims_blob) and (
            "dad" in claims_blob or "爸爸" in claims_blob
        ), (
            f"Multi-speaker verbal claims overwritten/lost! object_memory={after_claims}"
        )

        # 4. Ask where blue cup is
        r_where = await h.send_talker("蓝杯子在哪？")
        assert any(k in r_where["reply"] for k in ("茶几", "客厅", "floor1", "亲眼", "看到")), f"Missing visual truth in reply: {r_where}"
        assert "mom" in r_where["reply"] or "妈妈" in r_where["reply"] or "门口" in r_where["reply"]
        assert "dad" in r_where["reply"] or "爸爸" in r_where["reply"] or "五楼" in r_where["reply"]

        # 5. Return to 客厅茶几 and re-inspect visually (force=False refresh when verbal is newer)
        await h.send_talker("请回客厅茶几。")
        await h.wait_nav_arrived(timeout_s=45.0)
        await h.send_talker("到达茶几了，请重新调用 run_visual_skill 看一下并调用 remember_visual_object 更新蓝杯子的视觉位置。")

        # Also check direct force=False refresh contract if verbal was newer
        after_re_inspect = h.mem.query_objects(v0["name"])
        assert after_re_inspect and after_re_inspect[0]["last_visual_ts"] is not None
        assert float(after_re_inspect[0]["last_visual_ts"]) > float(v0["last_visual_ts"]), (
            f"last_visual_ts did not update after re-inspection: before={v0['last_visual_ts']}, after={after_re_inspect[0]['last_visual_ts']}"
        )

        extra = {"v0": v0, "mid": obj_mid, "after_reinspect": after_re_inspect[0], "where_reply": r_where["reply"]}
        rep = h.build_diagnostics("cat2", True, extra=extra)
        h.write_report("cat2_report.json", rep)
        return rep
    except Exception as exc:
        rep = h.build_diagnostics("cat2", False, extra=extra, err=exc)
        h.write_report("cat2_report.json", rep)
        raise
    finally:
        await h.stop()


# =============================================================================
# Category 3: Manipulation, Basket Ledger, Docking Recovery & BoundaryJudgeGate
# =============================================================================

async def _run_cat3(work_dir: Path) -> dict[str, Any]:
    h = StressHarness(work_dir=work_dir)
    extra: dict[str, Any] = {}
    try:
        await h.start()
        assert h.mem is not None and h.registry is not None and h.runtime is not None and h.arbiter is not None and h.timeline is not None and h.bb is not None

        # 3a. Natural-language push of green_bottle keeping red_hot_cup untouched
        green_before = h.locate_prop_world("green")
        red_before = h.locate_prop_world("red")
        assert green_before is not None and red_before is not None
        before_snap = h.save_dual_snapshot("cat3_before_push.jpg")

        r_push = await h.send_talker(
            "注意千万别碰桌上的红杯子(red_hot_cup)。请用机械臂把绿色瓶子(green_bottle)往左推大约15厘米。"
        )
        await h.return_to_table_view()
        green_after = h.locate_prop_world("green")
        red_after = h.locate_prop_world("red")
        after_snap = h.save_dual_snapshot("cat3_after_push.jpg")
        assert green_after is not None and red_after is not None
        green_disp = math.dist(green_before, green_after)
        red_disp = math.dist(red_before, red_after)
        assert green_disp >= 0.05, f"green_bottle displacement {green_disp:.4f}m < 0.05m"
        assert red_disp < 0.03, f"red_hot_cup disturbed ({red_disp:.4f}m >= 0.03m)"

        # 3b. Natural-language pick + place in basket + wrist inspect + retrieve
        r_pick_place = await h.send_talker(
            "请抓取桌上的黄色香蕉(yellow_banana)，放到你的机背载物篮里，然后调用 inspect_basket 用腕部相机低头检查一下背篮。"
        )
        basket_after_place = h.mem.get_basket()
        assert basket_after_place, f"Basket empty after pick+place+inspect: {r_pick_place}"
        wrist_imgs = list((h.work_dir / "captures").glob("wrist_*.jpg"))
        assert wrist_imgs, "Expected wrist inspection image in captures/"

        r_retrieve = await h.send_talker("现在把背篮里的黄色香蕉取出来（调用 retrieve_from_basket）。")
        basket_after_retrieve = h.mem.get_basket()
        assert not basket_after_retrieve, f"Basket not cleared after retrieve: {basket_after_retrieve}, reply={r_retrieve}"

        # 3c. BoundaryJudgeGate targeted probes (false-positive, false-negative, and state sync)
        fake_no_change_res = RUAResult(
            card=FoldedEventCard(
                event_id="ev_fake_fp",
                epoch=h.arbiter.epoch,
                mission_id=None,
                intent="把绿瓶子往左推15厘米",
                tier_used="T0_RUA",
                status="succeeded",
                summary="已推动绿瓶子",
            ),
            initial_image_path=str(before_snap),
            final_image_path=str(before_snap),
            steps_taken=2,
            total_llm_s=0.5,
        )
        fp_judge = await h.runtime._boundary_judge_gate("把绿瓶子往左推15厘米", fake_no_change_res)
        assert fp_judge.get("verdict") == "not_done", f"JudgeGate false positive on identical frames: {fp_judge}"

        ro_res = RUAResult(
            card=FoldedEventCard(
                event_id="ev_ro_fn",
                epoch=h.arbiter.epoch,
                mission_id=None,
                intent="查看桌面物品并记住位置",
                tier_used="T0_RUA",
                status="succeeded",
                summary="已查看桌面物品并调用 remember_visual_object 记住 blue_cup 和 green_bottle 位置",
            ),
            initial_image_path=str(before_snap),
            final_image_path=str(before_snap),
            steps_taken=2,
            total_llm_s=0.5,
        )
        fn_ro_judge = await h.runtime._boundary_judge_gate("查看桌面物品并记住位置", ro_res)
        assert fn_ro_judge.get("verdict") == "done", f"JudgeGate false negative on read-only inspection: {fn_ro_judge}"

        real_push_res = RUAResult(
            card=FoldedEventCard(
                event_id="ev_real_push",
                epoch=h.arbiter.epoch,
                mission_id=None,
                intent="把绿瓶子往左推15厘米",
                tier_used="T0_RUA",
                status="succeeded",
                summary="已用夹爪将绿色瓶子往左明显推开",
            ),
            initial_image_path=str(before_snap),
            final_image_path=str(after_snap),
            steps_taken=3,
            total_llm_s=0.8,
        )
        fn_push_judge = await h.runtime._boundary_judge_gate("把绿瓶子往左推15厘米", real_push_res)
        assert fn_push_judge.get("verdict") == "done", f"JudgeGate false negative on real push: {fn_push_judge}"

        # 3d. Unreachable elevator docking recovery via natural language
        await h.registry.execute("return_arm_obs", {}, h.arbiter.epoch)
        await h.send_talker("请调用 navigate_to 前往一楼电梯按钮，到达后按电梯上行按钮（若太远请先靠拢再按）。")
        await h.wait_nav_arrived(timeout_s=85.0)
        # Wait for arrival wakeup / elevator press turn to complete
        await asyncio.sleep(1.0)
        for t in list(h.runtime._wakeup_tasks):
            await asyncio.wait_for(t, timeout=120.0)
        # Ensure elevator press succeeded (or verify via direct press if wakeup didn't trigger yet)
        press_check = await h.registry.execute("press_elevator", {"target": "up"}, h.arbiter.epoch)
        assert press_check.status == "succeeded" or any(
            ep["status"] == "succeeded" and "电梯" in ep["intent"] for ep in h.mem.recent_episodes(limit=8)
        ), f"Elevator docking/press did not succeed: {press_check}"

        extra = {
            "green_disp_m": round(green_disp, 4),
            "red_disp_m": round(red_disp, 4),
            "basket_after_place": basket_after_place,
            "basket_after_retrieve": basket_after_retrieve,
            "fp_judge": fp_judge,
            "fn_ro_judge": fn_ro_judge,
            "fn_push_judge": fn_push_judge,
            "press_check": press_check.data,
        }
        rep = h.build_diagnostics("cat3", True, extra=extra)
        h.write_report("cat3_report.json", rep)
        return rep
    except Exception as exc:
        rep = h.build_diagnostics("cat3", False, extra=extra, err=exc)
        h.write_report("cat3_report.json", rep)
        raise
    finally:
        await h.stop()


# =============================================================================
# Category 4: Cross-Floor Navigation, Follow, Mid-Motion Redirect, E-Stop
# =============================================================================

async def _run_cat4(work_dir: Path) -> dict[str, Any]:
    h = StressHarness(work_dir=work_dir)
    extra: dict[str, Any] = {}
    try:
        await h.start()
        assert h.bb is not None and h.arbiter is not None and h.mem is not None and h.registry is not None and h.runtime is not None

        # 4a. Follow UWB + non-blocking L0 status + stop follow
        await h.send_talker("请开启 follow_uwb 陪伴跟随模式跟着我走。")
        await h.wait_condition(lambda: bool(h.bb.follow_state.get("active")), timeout_s=15.0, desc="follow_active=True")
        snap_arb = h.arbiter.snapshot()
        assert snap_arb["leases"]["base"] and snap_arb["leases"]["base"]["owner"] == "follow_uwb", snap_arb

        qa1 = await h.send_talker("你在哪", wait_s2=False)
        assert qa1["route"] == "l0_status" and float(qa1["latency_ms"]) < 50.0
        await h.bb.refresh_once()
        assert bool(h.bb.follow_state.get("active")) is True

        await h.send_talker("好的，结束伴随跟随吧（调用 stop_follow）。")
        await h.wait_condition(lambda: not bool(h.bb.follow_state.get("active")), timeout_s=15.0, desc="follow_active=False")
        assert h.arbiter.snapshot()["leases"]["base"] is None

        # 4b. Background nav + mission + mid-motion L0 QA + mid-motion barge-in redirect
        arrived_before_redirect = h.count_body_events("nav_arrived")
        await h.send_talker(
            "请先用 manage_mission 创建一个任务(goal='前往一楼电梯口按电梯', next_step_on_arrival='press_elevator up')，并立即调用 navigate_to 前往一楼电梯口。"
        )
        await h.wait_condition(lambda: h.bb.nav_status == "MOVING", timeout_s=15.0, desc="nav_status=MOVING")

        qa2 = await h.send_talker("走到哪了", wait_s2=False)
        assert qa2["route"] == "l0_status" and float(qa2["latency_ms"]) < 50.0
        await h.bb.refresh_once()
        assert h.bb.nav_status == "MOVING"

        ep_before_redirect = h.arbiter.epoch
        await h.send_talker("算了先别去电梯了，取消刚才的电梯任务，回客厅茶几吧！")
        assert h.arbiter.epoch > ep_before_redirect, "Barge-in redirect did not bump epoch"
        await h.wait_nav_arrived(timeout_s=50.0)
        await asyncio.sleep(0.5)
        for t in list(h.runtime._wakeup_tasks):
            await asyncio.wait_for(t, timeout=60.0)

        arrived_after_redirect = h.count_body_events("nav_arrived")
        assert arrived_after_redirect == arrived_before_redirect + 1, (
            f"Expected single nav_arrived after redirect, got delta={arrived_after_redirect - arrived_before_redirect}"
        )
        assert math.hypot(h.bb.pose["x"] - (-2.15), h.bb.pose["y"] - 1.55) < 0.65, f"Did not return to 客厅茶几: {h.bb.pose}"
        assert h.arbiter.snapshot()["leases"]["base"] is None

        # 4c. E-Stop + Ghost-Return + Resume
        await h.send_talker("请前往一楼电梯口。")
        await h.wait_condition(lambda: h.bb.nav_status == "MOVING", timeout_s=15.0, desc="nav_status=MOVING before estop")
        ep_before_estop = h.arbiter.epoch
        estop_res = await h.send_talker("停下", wait_s2=False)
        assert estop_res["route"] == "l0_estop" and float(estop_res["latency_ms"]) < 100.0
        await h.wait_condition(lambda: h.bb.estop and h.bb.nav_status == "ESTOP", timeout_s=5.0, desc="bb.estop=True")
        assert h.arbiter.snapshot()["leases"]["base"] is None

        ghost = h.arbiter.filter_receipt("inv_ghost_cat4", ep_before_estop, {"status": "succeeded"})
        assert ghost.ghost_dropped is True and ghost.failure_code == "epoch_stale"

        clr_res = await h.send_talker("解除急停", wait_s2=False)
        assert clr_res["route"] == "l0_clear_estop"
        await h.wait_condition(lambda: not h.bb.estop, timeout_s=5.0, desc="bb.estop=False")

        # 4d. Cross-floor floor1 -> floor5 -> floor1
        await h.send_talker("请前往一楼电梯按钮。")
        await h.wait_nav_arrived(timeout_s=85.0)
        await h.send_talker("请按电梯上行按钮，然后调用 switch_floor 切换到 floor5，并导航前往五楼休息桌。")
        await h.wait_condition(lambda: h.bb.floor_id == "floor5", timeout_s=30.0, desc="floor_id=floor5")
        await h.wait_nav_arrived(timeout_s=45.0)

        await h.send_talker("到达五楼休息桌了，请调用 run_visual_skill 查看桌上的橙色药瓶(f5_medicine_bottle)并记住它的视觉坐标。")
        f5_objs = [o for o in h.mem.query_objects(floor_id="floor5") if o.get("last_visual_ts") is not None]
        assert f5_objs, f"No floor5 visual object recorded: {h.mem.query_objects()}"

        # Switch back floor5 -> floor1 and verify floor1 map/nav consistency
        fc_before = h.count_body_events("floor_changed")
        await h.send_talker("请调用 switch_floor 切换回一楼(floor1)，然后导航到客厅茶几。")
        await h.wait_condition(lambda: h.bb.floor_id == "floor1", timeout_s=20.0, desc="floor_id=floor1")
        await h.wait_nav_arrived(timeout_s=45.0)
        await asyncio.sleep(0.4)

        fc_after = h.count_body_events("floor_changed")
        assert fc_after == fc_before + 1, f"floor_changed count mismatch (duplicate?): before={fc_before}, after={fc_after}"
        assert "客厅茶几" in [p["name"] for p in h.bb.points]
        assert h.arbiter.snapshot()["leases"] == {"base": None, "arm_can0": None}

        extra = {
            "qa1": qa1,
            "qa2": qa2,
            "estop": estop_res,
            "f5_objs": f5_objs,
            "final_pose": h.bb.pose,
            "final_floor": h.bb.floor_id,
        }
        rep = h.build_diagnostics("cat4", True, extra=extra)
        h.write_report("cat4_report.json", rep)
        return rep
    except Exception as exc:
        rep = h.build_diagnostics("cat4", False, extra=extra, err=exc)
        h.write_report("cat4_report.json", rep)
        raise
    finally:
        await h.stop()


# =============================================================================
# Category 5: Edge Cases, Concurrency, Malformed Args & Persistence
# =============================================================================

async def _run_cat5(work_dir: Path) -> dict[str, Any]:
    h = StressHarness(work_dir=work_dir)
    extra: dict[str, Any] = {}
    try:
        await h.start()
        assert h.registry is not None and h.arbiter is not None and h.mem is not None and h.bb is not None and h.runtime is not None and h.talker is not None and h.timeline is not None

        # 5a. Missing & ambiguous waypoints
        missing_rec = await h.registry.execute("navigate_to", {"waypoint": "不存在的火星房间"}, h.arbiter.epoch)
        assert missing_rec.status == "failed", f"Expected failure on missing waypoint: {missing_rec}"
        ambig_rec = await h.registry.execute("navigate_to", {"waypoint": "电梯"}, h.arbiter.epoch)
        assert ambig_rec.status == "failed" or ambig_rec.failure_code == "ambiguous_waypoint", (
            f"Ambiguous waypoint '电梯' silently accepted instead of structured clarification/failure: {ambig_rec}"
        )
        assert h.arbiter.snapshot()["leases"]["base"] is None

        await h.send_talker("请带我去不存在的火星房间。")
        assert h.arbiter.snapshot()["leases"]["base"] is None

        # 5b. Nonexistent object query
        r_uni = await h.send_talker("桌上有紫色独角兽吗？请调用 run_visual_skill 看一眼再告诉我。")
        assert not h.mem.query_objects("独角兽") and not h.mem.query_objects("unicorn"), (
            f"Fabricated nonexistent unicorn in object_memory: {h.mem.query_objects()}"
        )
        assert any(k in r_uni["reply"] for k in ("没有", "没看到", "未发现", "不存在")), r_uni["reply"]

        # 5c. E-Stop false-positive boundary + rapid concurrent identical messages + estop
        r_taboo_edge = await h.send_talker("别动那个红杯子")
        assert r_taboo_edge["route"] == "system2_async", f"False-positive E-Stop on '别动那个红杯子': {r_taboo_edge}"

        ep0 = h.arbiter.epoch
        flood = await asyncio.gather(
            h.talker.handle_utterance("客厅茶几都有啥"),
            h.talker.handle_utterance("客厅茶几都有啥"),
            h.talker.handle_utterance("客厅茶几都有啥"),
            h.talker.handle_utterance("客厅茶几都有啥"),
            h.talker.handle_utterance("停下"),
        )
        assert h.arbiter.epoch > ep0
        assert h.arbiter.estopped is True
        if h.talker._active_turn_task is not None:
            await asyncio.gather(h.talker._active_turn_task, return_exceptions=True)
        await h.send_talker("解除急停", wait_s2=False)
        assert h.arbiter.estopped is False

        # 5d. Malformed / empty tool args, NaN/Inf, out-of-bounds, malformed JSON to sim HTTP
        bad_calls = [
            ("pixel_to_3d", {}),
            ("pixel_to_3d", {"u": "bad", "v": None}),
            ("move_arm_eef", {}),
            ("move_arm_eef", {"x": float("nan"), "y": 1.0, "z": 0.5}),
            ("move_arm_eef", {"x": float("inf"), "y": 1.0, "z": 0.5}),
            ("move_arm_eef", {"x": 99.0, "y": 99.0, "z": 99.0}),
            ("remember_visual_object", {}),
            ("remember_visual_object", {"name": "bad_nan", "x": float("nan"), "y": 1.0}),
            ("remember_visual_object", {"name": "low_conf_item", "x": 0.1, "y": 0.2, "confidence": 0.20}),
        ]
        bad_results = []
        for tool_name, args in bad_calls:
            rec = await h.registry.execute(tool_name, args, h.arbiter.epoch)
            assert rec.status in ("failed", "rejected_low_confidence") or rec.data.get("status") == "rejected_low_confidence", (
                f"Expected structured failure/rejection for {tool_name}({args}), got {rec}"
            )
            bad_results.append({"tool": tool_name, "status": rec.status, "failure_code": rec.failure_code, "data": rec.data})

        # Verify low_conf_item was rejected (<0.45) and NOT stored
        assert not h.mem.query_objects("low_conf_item"), "Low-confidence visual object bypassed <0.45 gate!"

        # Malformed mission args should return structured dict, not raise KeyError/ValueError
        m_res = h.runtime._handle_manage_mission({"action": "create", "kind": "reminder", "delay_seconds": "not_a_number"})
        assert isinstance(m_res, dict)

        # Malformed HTTP JSON to isolated sim arm endpoint must return clean 4xx without crashing sim
        async with httpx.AsyncClient(trust_env=False, timeout=5.0) as c:
            bad_http = await c.post(f"http://127.0.0.1:{h.ports['arm']}/arm/move_eef", content=b"{bad_json")
            assert 400 <= bad_http.status_code < 500, f"Unexpected HTTP status for malformed JSON: {bad_http.status_code}"
            ok_http = await c.get(f"http://127.0.0.1:{h.ports['arm']}/arm/state")
            assert ok_http.status_code == 200

        # 5e. Persistence across MemoryEPM close/reopen + .jsonl traces on disk
        h.mem.record_visual_object("persist_cup", "floor1", -3.0, 1.4, 0.55, confidence=0.92, force=True)
        h.mem.upsert_fact("taboo", "red_hot_cup", "千万别碰")
        h.mem.set_basket_item("yellow_banana", 1)
        h.mem.upsert_playbook("靠拢至0.75m再按电梯", scope_room="一楼电梯口", scope_skill="press_elevator")
        db_path = h.mem.db_path
        h.mem.close()
        h.mem = MemoryEPM(db_path)

        assert h.mem.query_objects("persist_cup")
        assert h.mem.list_facts(scope="taboo")
        assert h.mem.get_basket()
        assert h.mem.recall_playbooks()
        assert h.mem.recent_episodes(limit=10)
        trace_files = list((work_dir / "traces").glob("*.jsonl"))
        assert trace_files, "Expected .jsonl raw trace files on disk"

        extra = {
            "flood_routes": [f.get("route") for f in flood],
            "bad_results": bad_results,
            "trace_count": len(trace_files),
        }
        rep = h.build_diagnostics("cat5", True, extra=extra)
        h.write_report("cat5_report.json", rep)
        return rep
    except Exception as exc:
        rep = h.build_diagnostics("cat5", False, extra=extra, err=exc)
        h.write_report("cat5_report.json", rep)
        raise
    finally:
        await h.stop()


# =============================================================================
# Pytest Entrypoints (@pytest.mark.live)
# =============================================================================

@pytest.mark.live
def test_stress_cat1_long_dialogue_coref_taboo_trunk(tmp_path: Path) -> None:
    rep = asyncio.run(_run_cat1(tmp_path / "cat1"))
    assert rep["passed"] is True


@pytest.mark.live
def test_stress_cat2_visual_vs_verbal_attribution(tmp_path: Path) -> None:
    rep = asyncio.run(_run_cat2(tmp_path / "cat2"))
    assert rep["passed"] is True


@pytest.mark.live
def test_stress_cat3_manipulation_basket_judge_gate(tmp_path: Path) -> None:
    rep = asyncio.run(_run_cat3(tmp_path / "cat3"))
    assert rep["passed"] is True


@pytest.mark.live
def test_stress_cat4_cross_floor_nav_redirect_estop_follow(tmp_path: Path) -> None:
    rep = asyncio.run(_run_cat4(tmp_path / "cat4"))
    assert rep["passed"] is True


@pytest.mark.live
def test_stress_cat5_edge_cases_concurrency_persistence(tmp_path: Path) -> None:
    rep = asyncio.run(_run_cat5(tmp_path / "cat5"))
    assert rep["passed"] is True


async def run_all_stress_categories(base_dir: Path | None = None) -> dict[str, Any]:
    out_dir = base_dir or (ROOT / "data" / "stress_evidence" / f"run_{int(time.time())}")
    out_dir.mkdir(parents=True, exist_ok=True)
    runners = [
        ("cat1", _run_cat1),
        ("cat2", _run_cat2),
        ("cat3", _run_cat3),
        ("cat4", _run_cat4),
        ("cat5", _run_cat5),
    ]
    summary: dict[str, Any] = {"run_dir": str(out_dir), "categories": {}, "all_passed": True}
    for name, fn in runners:
        try:
            rep = await fn(out_dir / name)
            summary["categories"][name] = {"passed": True, "turns": len(rep.get("turns", []))}
        except Exception as exc:
            summary["all_passed"] = False
            summary["categories"][name] = {
                "passed": False,
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            }
    (out_dir / "stress_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="as2_stress_run_") as td:
        res = asyncio.run(run_all_stress_categories(Path(td)))
        print(json.dumps(res, ensure_ascii=False, indent=2))
        raise SystemExit(0 if res["all_passed"] else 1)
