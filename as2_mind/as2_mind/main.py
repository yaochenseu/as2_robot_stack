"""Async full-duplex CLI entrypoint for `as2_mind` (Unitree As2 + PiPER X).

Usage:
    python -m as2_mind.main [--config PATH] [--secrets PATH] [--calibration PATH]
                           [--floor {floor1,floor5}] [--voice] [--db PATH]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import weakref
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from as2_mind.core.arbiter import ChannelArbiter
from as2_mind.core.blackboard import WorldStateBlackboard
from as2_mind.core.runtime_rea import REARuntime
from as2_mind.core.stroll_supervisor import StrollSupervisor
from as2_mind.core.timeline import CanonicalTimeline
from as2_mind.ecm.base import ECMRegistry
from as2_mind.ecm.robot_ecm import RobotHardwareClient, register_all_ecms
from as2_mind.io.qwen_realtime_voice import QwenRealtimeConfig, QwenRealtimeVoiceAdapter
from as2_mind.io.talker import FullDuplexTalker
from as2_mind.memory.memory_epm import MemoryEPM
from as2_mind.perception.spatial_prompts import load_calibration
from as2_mind.providers.llm_client import MultimodalLLMClient, load_profiles_from_config

DEFAULT_CONFIG_PATH = Path("/home/yzc/as2_mind/config/mind_config.yaml")
DEFAULT_SECRETS_PATH = Path("/home/yzc/as2_mind/config/secrets.env")
DEFAULT_CALIBRATION_PATH = Path("/home/yzc/as2_mind/config/calibration.json")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="as2_mind.main",
        description="Unitree As2 + PiPER X Dual-System Embodied Agent CLI",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to mind_config.yaml (default: {DEFAULT_CONFIG_PATH})",
    )
    parser.add_argument(
        "--secrets",
        type=Path,
        default=DEFAULT_SECRETS_PATH,
        help=f"Path to secrets.env (default: {DEFAULT_SECRETS_PATH})",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=DEFAULT_CALIBRATION_PATH,
        help=f"Path to calibration.json (default: {DEFAULT_CALIBRATION_PATH})",
    )
    parser.add_argument(
        "--floor",
        choices=["floor1", "floor5"],
        default=None,
        help="Override runtime.default_floor and switch floor on startup",
    )
    parser.add_argument(
        "--voice",
        action="store_true",
        default=False,
        help="Enable Qwen3.8-Omni-Flash-Realtime full-duplex voice adapter",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Optional override path for SQLite MemoryEPM database",
    )
    return parser


def _load_yaml_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _format_status(
    bb: WorldStateBlackboard,
    arbiter: ChannelArbiter,
    runtime: REARuntime,
) -> str:
    active_horizons = [
        {
            "item_id": h.item_id,
            "kind": h.kind,
            "goal": h.goal,
            "status": h.status,
            "next_step_on_arrival": h.next_step_on_arrival,
            "trigger_ts": h.trigger_ts,
        }
        for h in runtime.horizons.values()
        if h.status == "active"
    ]
    payload = {
        "blackboard": bb.snapshot(),
        "arbiter": arbiter.snapshot(),
        "active_horizons": active_horizons,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _format_timeline(timeline: CanonicalTimeline) -> str:
    trunk = timeline.render_trunk_text(limit=25)
    win = timeline.active_window
    if win is not None:
        win_info = (
            f"\n[active_window] id={win.event_id} tier={win.tier_used} "
            f"epoch={win.epoch} steps={len(win.steps)} intent={win.intent}"
        )
    else:
        win_info = "\n[active_window] (none)"
    return f"{trunk}{win_info}"


def _format_basket(mem: MemoryEPM) -> str:
    basket = mem.get_basket()
    if not basket:
        return "(背篮为空)"
    return json.dumps(basket, ensure_ascii=False, indent=2)


async def async_main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    # 1. Load environment secrets & YAML/JSON configuration
    if args.secrets.is_file():
        load_dotenv(args.secrets, override=False)
    else:
        print(f"[warn] secrets file not found: {args.secrets}", file=sys.stderr, flush=True)

    cfg = _load_yaml_config(args.config)
    cal = load_calibration(args.calibration)

    # 2. Build LLM clients
    profiles = load_profiles_from_config(cfg)
    if "slow" not in profiles or "fast" not in profiles:
        raise ValueError("mind_config.yaml must define both 'models.slow' and 'models.fast'")
    if not profiles["slow"].api_key:
        print("[warn] slow/fast LLM API key is empty; System 2/1 LLM calls will fail.", file=sys.stderr, flush=True)

    slow_llm = MultimodalLLMClient(profiles["slow"])
    fast_llm = MultimodalLLMClient(profiles["fast"])

    # 3. Resolve paths & runtime params
    paths_cfg = cfg.get("paths") or {}
    runtime_cfg = cfg.get("runtime") or {}
    ep_cfg = cfg.get("endpoints") or {}
    shm_cfg = cfg.get("shm") or {}

    db_path = Path(args.db) if args.db else Path(paths_cfg.get("db_path", "/home/yzc/as2_mind/data/memory.sqlite"))
    trace_dir = Path(paths_cfg.get("trace_dir", "/home/yzc/as2_mind/data/traces"))
    capture_dir = Path(paths_cfg.get("capture_dir", "/home/yzc/as2_mind/data/captures"))
    max_trunk_entries = int(runtime_cfg.get("max_trunk_entries", 28))

    # 4. Instantiate Memory, Timeline, Hardware, Blackboard, Arbiter, ECMs
    mem = MemoryEPM(db_path)
    timeline = CanonicalTimeline(trace_dir, max_trunk_entries=max_trunk_entries)
    hw = RobotHardwareClient(
        hmi_ws_url=str(ep_cfg.get("hmi_ws_url", "ws://127.0.0.1:8080/ws")),
        follow_base_url=str(ep_cfg.get("follow_base_url", "http://127.0.0.1:8090")),
        arm_base_url=str(ep_cfg.get("arm_base_url", "http://127.0.0.1:8091")),
    )
    bb = WorldStateBlackboard(
        hmi_ws_url=str(ep_cfg.get("hmi_ws_url", "ws://127.0.0.1:8080/ws")),
        follow_base_url=str(ep_cfg.get("follow_base_url", "http://127.0.0.1:8090")),
        arm_base_url=str(ep_cfg.get("arm_base_url", "http://127.0.0.1:8091")),
        head_shm_path=str(shm_cfg.get("head_path", "/dev/shm/as2_head_rgbd.bin")),
        wrist_shm_path=str(shm_cfg.get("wrist_path", "/dev/shm/as2_wrist_rgbd.bin")),
    )
    arbiter = ChannelArbiter(estop_hardware_fn=hw.estop_all_hardware)
    registry = ECMRegistry(arbiter)
    register_all_ecms(registry, bb, hw, mem, capture_dir, calibration=cal)

    voice_adapter: QwenRealtimeVoiceAdapter | None = None

    def on_progress(msg: str) -> None:
        print(f"\n{msg}", flush=True)

    async def on_runtime_speak(text: str) -> None:
        print(f"\n[robot] {text}\nas2> ", end="", flush=True)
        if voice_adapter is not None:
            try:
                await voice_adapter.speak_milestone(text)
            except Exception as exc:
                print(f"[warn] voice speak_milestone failed: {exc}", file=sys.stderr, flush=True)

    async def on_talker_output(text: str) -> None:
        # L0/quick replies print to CLI ONLY; do NOT forward to voice_adapter.speak_milestone
        # to avoid double-speech alongside QwenRealtimeVoiceAdapter tool function_call_output.
        print(f"\n[L0] {text}", flush=True)

    stroll_cfg = cfg.get("stroll") or {}
    stroll_supervisor: StrollSupervisor | None = None
    if bool(stroll_cfg.get("enabled", True)):
        stroll_supervisor = StrollSupervisor(
            fast_llm=fast_llm,
            bb=bb,
            arbiter=arbiter,
            timeline=timeline,
            mem=mem,
            follow_base_url=str(ep_cfg.get("follow_base_url", "http://127.0.0.1:8090")),
            lease_path=stroll_cfg.get("lease_path"),
            capture_dir=capture_dir,
            speak_callback=on_runtime_speak,
            progress_callback=on_progress,
            poll_interval_s=float(stroll_cfg.get("poll_interval_s", 0.45)),
            decision_cooldown_s=float(stroll_cfg.get("decision_cooldown_s", 1.6)),
            lookahead_interval_s=float(stroll_cfg.get("lookahead_interval_s", 2.0)),
            reid_cooldown_s=float(stroll_cfg.get("reid_cooldown_s", 2.0)),
            dual_frame_delay_s=float(stroll_cfg.get("dual_frame_delay_s", 0.4)),
        )

    runtime = REARuntime(
        slow_llm=slow_llm,
        fast_llm=fast_llm,
        registry=registry,
        bb=bb,
        arbiter=arbiter,
        timeline=timeline,
        mem=mem,
        speak_callback=on_runtime_speak,
        progress_callback=on_progress,
        stroll_supervisor=stroll_supervisor,
    )
    talker = FullDuplexTalker(
        arbiter=arbiter,
        bb=bb,
        timeline=timeline,
        runtime=runtime,
        clear_estop_hw_fn=hw.clear_estop_all,
        output_callback=on_talker_output,
    )

    # Track background System 2 tasks so unhandled exceptions are never silently swallowed
    watched_tasks: weakref.WeakSet[asyncio.Task[Any]] = weakref.WeakSet()

    def _on_turn_done(task: asyncio.Task[Any]) -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            print(f"\n[error] System 2 turn failed: {exc!r}", file=sys.stderr, flush=True)

    def _watch_active_turn() -> None:
        task = talker._active_turn_task
        if task is not None and task not in watched_tasks:
            watched_tasks.add(task)
            task.add_done_callback(_on_turn_done)

    orig_handle_utterance = talker.handle_utterance

    async def _tracked_handle_utterance(text: str, speaker: str = "user") -> dict[str, object]:
        res = await orig_handle_utterance(text, speaker=speaker)
        _watch_active_turn()
        return res

    talker.handle_utterance = _tracked_handle_utterance  # type: ignore[method-assign]

    try:
        # 5. Start Blackboard & Runtime
        await bb.start()
        await runtime.start()

        # 6. Optional startup floor switch (--floor overrides runtime.default_floor)
        target_floor = args.floor or str(runtime_cfg.get("default_floor", "floor1"))
        if bb.floor_id != target_floor:
            try:
                await hw.hmi_cmd({"cmd": "set_floor", "floor": target_floor})
                await bb.refresh_once()
                print(f"[startup] Switched floor to {bb.floor_id}", flush=True)
            except Exception as exc:
                print(
                    f"[warn] Could not switch floor to {target_floor} (simulator offline?): {exc}",
                    file=sys.stderr,
                    flush=True,
                )

        # 7. Optional Qwen Realtime voice adapter
        if args.voice:
            voice_cfg_raw = cfg.get("voice") or {}
            v_cfg = QwenRealtimeConfig(
                ws_url=str(voice_cfg_raw.get("ws_url", QwenRealtimeConfig.ws_url)),
                api_key=str(voice_cfg_raw.get("api_key") or ""),
                api_key_env=str(voice_cfg_raw.get("api_key_env", "QWEN_MAAS_API_KEY")),
                voice=str(voice_cfg_raw.get("voice", "Tina")),
            )

            async def on_voice_transcript(role: str, transcript: str) -> None:
                print(f"\n[voice:{role}] {transcript}", flush=True)

            adapter = QwenRealtimeVoiceAdapter(
                config=v_cfg,
                talker=talker,
                on_transcript=on_voice_transcript,
            )
            try:
                info = await adapter.connect()
                voice_adapter = adapter
                print(f"[voice] Qwen Realtime connected: {info}", flush=True)
            except Exception as exc:
                print(f"[warn] Voice adapter unavailable, continuing in text CLI mode: {exc}", file=sys.stderr, flush=True)
                try:
                    await adapter.close()
                except Exception:
                    pass

        print(
            f"[as2_mind] Ready | floor={bb.floor_id} | hmi_connected={bb.hmi_connected} "
            f"| commands: /status /memory /timeline /basket /quit",
            flush=True,
        )

        # 8. Async interactive CLI loop
        while True:
            try:
                raw_line = await asyncio.to_thread(input, "as2> ")
            except (EOFError, KeyboardInterrupt):
                print("", flush=True)
                break

            line = raw_line.strip()
            if not line:
                continue

            if line in ("/quit", "/exit"):
                break
            if line == "/status":
                print(_format_status(bb, arbiter, runtime), flush=True)
                continue
            if line == "/memory":
                rxy = (float(bb.pose.get("x", 0.0)), float(bb.pose.get("y", 0.0)))
                print(mem.build_prompt_summary(bb.floor_id, rxy), flush=True)
                continue
            if line == "/timeline":
                print(_format_timeline(timeline), flush=True)
                continue
            if line == "/basket":
                print(_format_basket(mem), flush=True)
                continue
            if line.startswith("/stroll"):
                parts = line.split()
                sub = parts[1].lower() if len(parts) > 1 else "status"
                if stroll_supervisor is None:
                    print("[stroll] disabled in config", flush=True)
                elif sub == "start":
                    print(json.dumps(await stroll_supervisor.start_stroll(), ensure_ascii=False), flush=True)
                elif sub == "stop":
                    print(json.dumps(await stroll_supervisor.stop_stroll(), ensure_ascii=False), flush=True)
                else:
                    print(
                        json.dumps(
                            {
                                "active": stroll_supervisor.active,
                                "paused_for_nav": stroll_supervisor.paused_for_nav,
                                "lease_owner": stroll_supervisor.lease_file.current_owner(),
                                "last_rua_state": stroll_supervisor.last_rua_state,
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                        flush=True,
                    )
                continue
            if line == "/help":
                print("Commands: /status, /memory, /timeline, /basket, /stroll [start|stop|status], /quit, /exit", flush=True)
                continue
            if line.startswith("/"):
                print(f"Unknown command: {line}. Available: /status /memory /timeline /basket /quit", flush=True)
                continue

            res = await talker.handle_utterance(line)
            route = res.get("route", "unknown")
            if route == "system2_async":
                print(f"[route={route} ep={res.get('epoch')}] dispatched", flush=True)
            else:
                lat = res.get("latency_ms")
                lat_txt = f" latency={lat}ms" if lat is not None else ""
                print(f"[route={route}{lat_txt}] {res.get('reply', '')}", flush=True)

    finally:
        # 9. Clean shutdown
        active_task = talker._active_turn_task
        if active_task is not None and not active_task.done():
            active_task.cancel()
            await asyncio.gather(active_task, return_exceptions=True)

        if voice_adapter is not None:
            try:
                await voice_adapter.close()
            except Exception:
                pass

        for closer in (
            *(
                (stroll_supervisor.close,)
                if stroll_supervisor is not None
                else ()
            ),
            runtime.stop,
            bb.stop,
            hw.close,
            slow_llm.close,
            fast_llm.close,
        ):
            try:
                await closer()
            except Exception:
                pass

        try:
            mem.close()
        except Exception:
            pass

    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        return asyncio.run(async_main(argv))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
