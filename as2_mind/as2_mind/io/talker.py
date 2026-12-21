"""Full-Duplex Async Talker: L0 <100ms E-Stop, non-blocking status QA, barge-in routing.

Talker NEVER blocks on locomotion or slow System 2 thinking:
- L0 E-Stop keywords ("停", "停下", "别动", "急停", "小心") -> <100 ms arbiter.estop_all()
  + epoch++ + fold active window + immediate spoken ack.
- L0 Quick Status queries ("你在哪", "走到哪了", "在干嘛") -> 0 ms direct Blackboard answer
  WITHOUT interrupting ongoing navigation or following!
- Normal instructions / mid-task redirects -> cleanly bump epoch if redirecting, spawn
  System 2 turn asynchronously so the ear stays 100% open!
"""

from __future__ import annotations

import asyncio
import re
import time
from typing import Awaitable, Callable

from as2_mind.core.arbiter import ChannelArbiter
from as2_mind.core.blackboard import WorldStateBlackboard
from as2_mind.core.runtime_rea import REARuntime
from as2_mind.core.timeline import CanonicalTimeline

ESTOP_KEYWORDS = (
    "停",
    "停下",
    "停止",
    "别动",
    "别动了",
    "别动啊",
    "快停",
    "快停下",
    "急停",
    "紧急停止",
    "小心",
    "stop",
    "estop",
    "halt",
)
RESUME_KEYWORDS = ("解除急停", "继续吧", "恢复", "clear estop", "resume")
QUICK_STATUS_KEYWORDS = ("你在哪", "走到哪", "你在干嘛", "在干什么", "进度", "状态", "where are you")
STROLL_HINT_KEYWORDS = (
    "往左",
    "左边",
    "往右",
    "右边",
    "往前",
    "直走",
    "等我",
    "等一下",
    "慢点",
    "慢一点",
    "快点",
    "快一点",
    "跟紧",
    "继续走",
)
STROLL_HINT_EXCLUDE_KEYWORDS = (
    "去",
    "拿",
    "抓",
    "放",
    "回",
    "开关",
    "电梯",
    "茶几",
    "桌子",
    "取消",
    "结束",
    "停止",
)

_URGENT_STOP_RE = re.compile(
    r"^(?:请|快|先|都|千万|赶紧|马上|立刻|给我)?(?:停(?:下|下来|止|住)?|别动|急停)(?:了|啊|呀|啦|哦)?$"
)
_URGENT_EN_RE = re.compile(r"^(?:please\s+)?(?:stop(?:\s+now)?|estop|halt)(?:\s+now)?$")
_EN_WORD_ESTOP_RE = re.compile(r"\b(?:stop|estop|halt)\b")


class FullDuplexTalker:
    """Async conversational & L0-reflex router decoupled from speech backend."""

    def __init__(
        self,
        arbiter: ChannelArbiter,
        bb: WorldStateBlackboard,
        timeline: CanonicalTimeline,
        runtime: REARuntime,
        clear_estop_hw_fn: Callable[[], Awaitable[None]] | None = None,
        output_callback: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        self.arbiter = arbiter
        self.bb = bb
        self.timeline = timeline
        self.runtime = runtime
        self.clear_estop_hw_fn = clear_estop_hw_fn
        self.output_callback = output_callback
        self._active_turn_task: asyncio.Task[str] | None = None
        self._estop_seq: int = 0
        self._routing_lock = asyncio.Lock()

    async def emit_speech(self, text: str) -> None:
        if self.output_callback:
            await self.output_callback(text)

    @staticmethod
    def _normalize_text(text: str) -> str:
        return text.strip().rstrip("！!。.,，?？").strip().lower()

    def _is_estop(self, text: str) -> bool:
        t = self._normalize_text(text)
        if not t or self._is_clear_estop(text):
            return False
        if t in ESTOP_KEYWORDS:
            return True
        if _URGENT_STOP_RE.match(t) or _URGENT_EN_RE.match(t):
            return True
        # Object-targeted prohibitions like "别动红杯子", "别动那个红杯子", "别动桌子上的杯子"
        # must route to System 2, NOT trigger L0 E-Stop.
        if "别动" in t:
            return False
        if len(t) <= 8 and ("停下" in t or "急停" in t):
            return True
        if len(t) <= 8 and _EN_WORD_ESTOP_RE.search(t) and "follow" not in t and "nav" not in t:
            return True
        return False

    def _is_quick_status(self, text: str) -> bool:
        t = self._normalize_text(text)
        return len(t) <= 14 and any(k in t for k in QUICK_STATUS_KEYWORDS)

    def _is_clear_estop(self, text: str) -> bool:
        t = self._normalize_text(text)
        return len(t) <= 14 and any(k in t for k in RESUME_KEYWORDS)

    def _is_stroll_hint(self, text: str) -> bool:
        t = self._normalize_text(text)
        if not t or len(t) > 24:
            return False
        if self._is_estop(text) or self._is_clear_estop(text) or self._is_quick_status(text):
            return False
        if any(ex in t for ex in STROLL_HINT_EXCLUDE_KEYWORDS):
            return False
        return any(k in t for k in STROLL_HINT_KEYWORDS)

    async def _handle_l0_estop(self, clean: str, speaker: str, t0: float) -> dict[str, object]:
        self._estop_seq += 1
        if self._active_turn_task and not self._active_turn_task.done():
            self._active_turn_task.cancel()
        if hasattr(self.runtime, "cancel_wakeups"):
            self.runtime.cancel_wakeups()
        sup = getattr(self.runtime, "stroll_supervisor", None)
        if sup is not None:
            sup._stop.set()
            sup._active = False
            sup._paused_for_nav = False
        new_ep = await self.arbiter.estop_all(reason=f"l0_keyword:{clean}")
        if sup is not None:
            if getattr(sup, "active", False) or getattr(sup, "paused_for_nav", False) or getattr(sup, "_base_inv_id", None) is not None:
                await sup.stop_stroll(release_lease=True)
            cur_lease = sup.lease_file.current_owner()
            if cur_lease in ("FOLLOW", "NAV"):
                sup.lease_file.release(cur_lease, reason="l0_estop")
        if self._active_turn_task and not self._active_turn_task.done():
            self._active_turn_task.cancel()
        if hasattr(self.runtime, "cancel_wakeups"):
            self.runtime.cancel_wakeups()
        self.timeline.fold_active_event(
            status="interrupted",
            summary=f"收到急停词「{clean}」，全通道毫秒刹停",
            failure_code="safety_lock",
        )
        self.timeline.append("user_utterance", clean, epoch=new_ep, speaker=speaker)
        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        reply = f"好的，已立刻停下！（耗时 {latency_ms} ms）需要继续时告诉我「解除急停」。"
        self.timeline.append("assistant_reply", reply, epoch=new_ep, speaker="robot")
        await self.emit_speech(reply)
        return {"route": "l0_estop", "epoch": new_ep, "latency_ms": latency_ms, "reply": reply}

    async def handle_utterance(self, text: str, speaker: str = "user") -> dict[str, object]:
        """Process incoming user speech/text immediately without ever blocking on motion."""
        clean = text.strip()
        if not clean:
            return {"route": "empty"}

        t0 = time.monotonic()

        # L0 Reflex 1: Clear E-Stop (checked before E-Stop so "解除急停" never self-triggers estop)
        if self._is_clear_estop(clean) and self.arbiter.estopped:
            estop_seq_before = self._estop_seq
            if self.clear_estop_hw_fn:
                await self.clear_estop_hw_fn()
            async with self._routing_lock:
                if self._estop_seq != estop_seq_before:
                    return {"route": "l0_estop_preempted", "epoch": self.arbiter.epoch}
                await self.arbiter.clear_estop()
                if self._estop_seq != estop_seq_before or self.arbiter.estopped:
                    return {"route": "l0_estop_preempted", "epoch": self.arbiter.epoch}
                reply = "已解除急停，恢复待命，请吩咐。"
                self.timeline.append("user_utterance", clean, epoch=self.arbiter.epoch, speaker=speaker)
                self.timeline.append("assistant_reply", reply, epoch=self.arbiter.epoch, speaker="robot")
            await self.emit_speech(reply)
            return {"route": "l0_clear_estop", "reply": reply}

        # L0 Reflex 2: Immediate <100 ms E-Stop
        if self._is_estop(clean):
            return await self._handle_l0_estop(clean, speaker, t0)

        # L0 Reflex 3: Zero-latency status answer WITHOUT interrupting running locomotion!
        if self._is_quick_status(clean):
            snap = self.bb.snapshot()
            p = snap["pose"]
            if snap["nav_status"] in ("MOVING", "ALIGNING"):
                gname = (snap.get("nav_goal") or {}).get("name") or "目标点"
                reply = f"我正走在 {snap['floor_id']}，当前位置 ({p['x']:.1f}, {p['y']:.1f})，正前往{gname}，还有约 {snap['nav_dist_m']:.1f} 米。"
            elif snap["follow_active"]:
                uwb = snap.get("uwb_dist_m")
                uwb_txt = f"距离约 {float(uwb):.1f} 米" if isinstance(uwb, (int, float)) else "距离未知"
                reply = f"我正跟着主人呢，在 {snap['floor_id']} ({p['x']:.1f}, {p['y']:.1f})，{uwb_txt}。"
            else:
                reply = f"我目前在 {snap['floor_id']} ({p['x']:.1f}, {p['y']:.1f}) 待命，随时听你吩咐。"
            self.timeline.append("user_utterance", clean, epoch=self.arbiter.epoch, speaker=speaker)
            self.timeline.append("assistant_reply", reply, epoch=self.arbiter.epoch, speaker="robot")
            await self.emit_speech(reply)
            return {"route": "l0_status", "latency_ms": round((time.monotonic() - t0) * 1000.0, 1), "reply": reply}

        # L0.5 Stroll hint fast-path: feed directional/pace/wait hints to active StrollSupervisor
        # WITHOUT bumping epoch or interrupting the active FOLLOW lease.
        sup = getattr(self.runtime, "stroll_supervisor", None)
        if (
            sup is not None
            and getattr(sup, "active", False)
            and not getattr(sup, "paused_for_nav", False)
            and not self.arbiter.estopped
            and self._is_stroll_hint(clean)
        ):
            sup.submit_user_prompt(clean)
            reply = f"好的，{clean}。"
            self.timeline.append("user_utterance", clean, epoch=self.arbiter.epoch, speaker=speaker)
            self.timeline.append("assistant_reply", reply, epoch=self.arbiter.epoch, speaker="robot")
            await self.emit_speech(reply)
            return {"route": "stroll_hint", "epoch": self.arbiter.epoch, "reply": reply}

        # Normal instruction or mid-task / mid-motion barge-in redirect
        estop_seq_before = self._estop_seq
        if self.arbiter.estopped:
            if self.clear_estop_hw_fn:
                await self.clear_estop_hw_fn()
            if self._estop_seq != estop_seq_before:
                return {"route": "l0_estop_preempted", "epoch": self.arbiter.epoch}

        async with self._routing_lock:
            if self._estop_seq != estop_seq_before:
                return {"route": "l0_estop_preempted", "epoch": self.arbiter.epoch}
            if self.arbiter.estopped:
                await self.arbiter.clear_estop()
                if self._estop_seq != estop_seq_before or self.arbiter.estopped:
                    return {"route": "l0_estop_preempted", "epoch": self.arbiter.epoch}

            has_active_turn = bool(self._active_turn_task and not self._active_turn_task.done())
            leases = self.arbiter.snapshot().get("leases") or {}
            has_active_motion = (
                any(v is not None for v in leases.values())
                or self.bb.nav_status in ("MOVING", "PLANNING", "ALIGNING")
                or bool(self.bb.follow_state.get("active"))
            )
            if has_active_turn or has_active_motion:
                # Mid-turn or mid-motion redirect: bump epoch to quarantine stale actions & fold active window
                await self.arbiter.bump_epoch(reason=f"redirect:{clean[:24]}")
                if self._estop_seq != estop_seq_before or self.arbiter.estopped:
                    return {"route": "l0_estop_preempted", "epoch": self.arbiter.epoch}
                self.timeline.fold_active_event(
                    status="interrupted",
                    summary=f"被新指令「{clean[:32]}」打断并转向",
                    failure_code="interrupted",
                )
                if has_active_turn and self._active_turn_task is not None:
                    self._active_turn_task.cancel()
                if hasattr(self.runtime, "cancel_wakeups"):
                    self.runtime.cancel_wakeups()

            self._active_turn_task = asyncio.create_task(
                self.runtime.process_turn(clean, speaker=speaker),
                name=f"s2-turn-ep{self.arbiter.epoch}",
            )
            return {"route": "system2_async", "epoch": self.arbiter.epoch, "task": self._active_turn_task}
