"""Native Full-Duplex Voice Frontend Adapter for Qwen3.8-Omni-Flash-Realtime.

Live-verified against:
  wss://maas.qianwenaiapi.com/api-ws/v1/realtime?model=qwen3.8-omni-flash-realtime

Architecture (Talker-Reasoner / Gander split):
- Audio/speech full-duplex (server_vad, interrupt_response=True, PCM audio in/out,
  qwen3-asr-flash-realtime streaming transcription) is handled natively by Qwen Realtime.
- Physical actions, channel arbitration, epoch isolation, visual RUA loops, and VENOM
  memory are handled by `as2_mind`'s `FullDuplexTalker` via native Realtime `tools`:
    - `emergency_stop`: <100 ms L0 stop
    - `query_robot_status`: 0 ms Blackboard readout
    - `dispatch_robot_intent`: non-blocking handoff to System 2 / System 1
- Milestones from `as2_mind` (e.g. "已到达客厅茶几") are injected back into the live
  Realtime session via `conversation.item.create` + `response.create` so Qwen speaks
  them naturally with consistent persona & barge-in support!
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

import websockets

from as2_mind.io.talker import FullDuplexTalker

REALTIME_TOOLS = [
    {
        "type": "function",
        "name": "emergency_stop",
        "description": "当用户说停、停下、别动、小心、急停时立刻调用，毫秒刹停机器狗与机械臂。",
        "parameters": {
            "type": "object",
            "properties": {"utterance": {"type": "string"}},
            "required": ["utterance"],
        },
    },
    {
        "type": "function",
        "name": "query_robot_status",
        "description": "当用户询问机器狗现在在哪、走到哪了、在干嘛时调用，零延迟返回位置与状态而不打断移动。",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "dispatch_robot_intent",
        "description": "将需要移动、跟随、寻物、看图、抓取、推物、按电梯、记住物品或设置提醒的指令异步派发给机器狗大脑。",
        "parameters": {
            "type": "object",
            "properties": {
                "intent": {"type": "string", "description": "用户完整原始意图描述（保留所有颜色、位置与禁忌细节）"},
            },
            "required": ["intent"],
        },
    },
]


@dataclass
class QwenRealtimeConfig:
    ws_url: str = "wss://maas.qianwenaiapi.com/api-ws/v1/realtime?model=qwen3.8-omni-flash-realtime"
    api_key: str = ""
    api_key_env: str = "QWEN_MAAS_API_KEY"
    voice: str = "Tina"
    instructions: str = (
        "你是一台陪伴在家人身边的智能四足机器狗（Unitree As2 + PiPER X机械臂）。"
        "说话温柔、简短、口语化（1-2句话）。日常闲聊直接自然回应；"
        "一旦涉及停下/移动/跟随/看图/寻物/抓放推按/记住物品/定提醒，立即调用对应工具并简短确认。"
    )


class QwenRealtimeVoiceAdapter:
    """Async bidirectional WebSocket bridge between Qwen3.8-Omni-Realtime and FullDuplexTalker."""

    def __init__(
        self,
        config: QwenRealtimeConfig,
        talker: FullDuplexTalker,
        on_audio_chunk: Callable[[bytes], Awaitable[None]] | None = None,
        on_transcript: Callable[[str, str], Awaitable[None]] | None = None,
    ) -> None:
        self.cfg = config
        self.talker = talker
        self.on_audio_chunk = on_audio_chunk
        self.on_transcript = on_transcript
        self._ws: Any = None
        self._stop = asyncio.Event()
        self._recv_task: asyncio.Task[Any] | None = None
        self._connected = asyncio.Event()

    def _resolve_key(self) -> str:
        return self.cfg.api_key or os.environ.get(self.cfg.api_key_env, "")

    async def connect(self) -> dict[str, Any]:
        key = self._resolve_key()
        if not key:
            raise ValueError("Missing Qwen Realtime API key")
        all_proxy = (os.environ.get("ALL_PROXY") or os.environ.get("all_proxy") or "").strip().lower()
        if all_proxy.startswith("socks"):
            ws_proxy: str | bool | None = (
                os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or None
            )
        else:
            ws_proxy = True
        self._ws = await websockets.connect(
            self.cfg.ws_url,
            additional_headers={"Authorization": f"Bearer {key}"},
            open_timeout=10,
            proxy=ws_proxy,
        )
        # Read session.created
        first = json.loads(await asyncio.wait_for(self._ws.recv(), timeout=8))
        # Configure full-duplex VAD + interrupt_response + tools
        await self._ws.send(json.dumps({
            "type": "session.update",
            "session": {
                "modalities": ["text", "audio"],
                "voice": self.cfg.voice,
                "instructions": self.cfg.instructions,
                "input_audio_format": "pcm",
                "output_audio_format": "pcm",
                "turn_detection": {
                    "type": "server_vad",
                    "threshold": 0.5,
                    "prefix_padding_ms": 300,
                    "silence_duration_ms": 500,
                    "create_response": True,
                    "interrupt_response": True,
                },
                "tools": REALTIME_TOOLS,
            },
        }, ensure_ascii=False))
        updated = json.loads(await asyncio.wait_for(self._ws.recv(), timeout=8))
        self._connected.set()
        self._stop.clear()
        self._recv_task = asyncio.create_task(self._recv_loop(), name="qwen-realtime-recv")
        return {"created": first.get("type"), "updated": updated.get("type"), "session_id": (updated.get("session") or {}).get("id")}

    async def close(self) -> None:
        self._stop.set()
        if self._recv_task:
            self._recv_task.cancel()
            await asyncio.gather(self._recv_task, return_exceptions=True)
        if self._ws:
            await self._ws.close()
            self._ws = None

    async def send_pcm_audio(self, pcm16_bytes: bytes) -> None:
        """Stream 16kHz/24kHz PCM16 microphone audio chunk into Realtime session."""
        if not self._ws:
            return
        await self._ws.send(json.dumps({
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(pcm16_bytes).decode("ascii"),
        }))

    async def speak_milestone(self, text: str) -> None:
        """Inject a robot milestone notification so Qwen speaks it naturally with barge-in support."""
        if not self._ws:
            return
        await self._ws.send(json.dumps({
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": f"[系统里程碑播报，请用一句自然口语转告家人] {text}"}],
            },
        }, ensure_ascii=False))
        await self._ws.send(json.dumps({"type": "response.create"}))

    async def _recv_loop(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                if self._stop.is_set():
                    break
                ev = json.loads(raw)
                etype = ev.get("type", "")
                if etype == "response.audio.delta" and self.on_audio_chunk:
                    b64 = ev.get("delta", "")
                    if b64:
                        await self.on_audio_chunk(base64.b64decode(b64))
                elif etype == "conversation.item.input_audio_transcription.completed":
                    transcript = (ev.get("transcript") or "").strip()
                    if transcript and self.on_transcript:
                        await self.on_transcript("user", transcript)
                elif etype == "response.audio_transcript.done":
                    transcript = (ev.get("transcript") or "").strip()
                    if transcript and self.on_transcript:
                        await self.on_transcript("robot", transcript)
                elif etype == "response.function_call_arguments.done":
                    await self._handle_tool_call(ev)
        except asyncio.CancelledError:
            pass
        except Exception:
            pass

    async def _handle_tool_call(self, ev: dict[str, Any]) -> None:
        assert self._ws is not None
        call_id = ev.get("call_id", "")
        name = ev.get("name", "")
        raw_args = ev.get("arguments", "{}")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        except json.JSONDecodeError:
            args = {}

        if name == "emergency_stop":
            res = await self.talker.handle_utterance(str(args.get("utterance", "停下")))
            out = {"status": "stopped", "latency_ms": res.get("latency_ms")}
        elif name == "query_robot_status":
            res = await self.talker.handle_utterance("你在哪")
            out = {"status": "ok", "summary": res.get("reply")}
        elif name == "dispatch_robot_intent":
            res = await self.talker.handle_utterance(str(args.get("intent", "")))
            out = {"status": "dispatched", "route": res.get("route"), "epoch": res.get("epoch")}
        else:
            out = {"status": "unknown_tool"}

        await self._ws.send(json.dumps({
            "type": "conversation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": call_id,
                "output": json.dumps(out, ensure_ascii=False),
            },
        }, ensure_ascii=False))
        await self._ws.send(json.dumps({"type": "response.create"}))
