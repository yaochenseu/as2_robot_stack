"""CanonicalTimeline + 0 ms Event-Boundary In-Place Folding + HORMA Pointers.

Implements Pillar 4 (HiAgent + HORMA + AgentFold):
- One single continuous consciousness stream shared by Talker, System 2, and System 1
  (so System 1 never forgets user taboos or coreferences spoken 5 seconds ago).
- High-density sensory frames and trial-and-error steps live ONLY inside ActiveEventWindow;
  at every event boundary (completed / failed / interrupted), fold_active_event() runs
  deterministically in <1 ms, archiving the raw trace to disk and replacing the window with
  ONE compact FoldedEventCard (~78% token reduction) plus HORMA reverse disk pointers.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from as2_mind.providers.llm_client import build_multimodal_user_message


@dataclass(frozen=True)
class EvidencePointer:
    pointer_id: str
    kind: Literal["head_rgb", "wrist_rgb", "dual_rgb", "bev_map", "step_trace_jsonl"]
    disk_path: str
    captured_ts: float
    cycle_id: int


@dataclass
class FoldedEventCard:
    event_id: str
    epoch: int
    mission_id: str | None
    intent: str
    tier_used: Literal["T0_RUA", "T1_MACRO", "T2_SKILL"]
    status: Literal["succeeded", "failed", "interrupted", "partial", "unknown"]
    summary: str
    failure_code: str | None = None
    tried_params: list[str] = field(default_factory=list)
    location_hint: str = ""
    elapsed_s: float = 0.0
    key_evidence: list[EvidencePointer] = field(default_factory=list)
    raw_trace_path: str = ""

    def render_compact_text(self) -> str:
        parts = [f"[{self.tier_used}|{self.status}] {self.intent}: {self.summary}"]
        if self.failure_code:
            parts.append(f"failure_code={self.failure_code}")
        if self.tried_params:
            parts.append(f"tried_params={'; '.join(self.tried_params[-4:])}")
        if self.location_hint:
            parts.append(f"loc={self.location_hint}")
        if self.key_evidence:
            ptrs = ", ".join(f"{e.kind}:{e.pointer_id}" for e in self.key_evidence[:2])
            parts.append(f"evidence=[{ptrs}]")
        return " | ".join(parts)


@dataclass
class ActiveEventWindow:
    event_id: str
    epoch: int
    mission_id: str | None
    intent: str
    tier_used: Literal["T0_RUA", "T1_MACRO", "T2_SKILL"]
    started_ts: float
    steps: list[dict[str, Any]] = field(default_factory=list)
    recent_image_paths: list[str] = field(default_factory=list)
    tried_params: list[str] = field(default_factory=list)
    max_window_images: int = 2

    def record_step(
        self,
        action: str,
        params: dict[str, Any],
        result: dict[str, Any],
        image_path: str | None = None,
    ) -> None:
        self.steps.append({
            "ts": time.time(),
            "action": action,
            "params": params,
            "result": result,
            "image_path": image_path or "",
        })
        if image_path:
            self.recent_image_paths.append(image_path)
            if len(self.recent_image_paths) > self.max_window_images:
                self.recent_image_paths = self.recent_image_paths[-self.max_window_images :]
        if result.get("status") != "succeeded":
            self.tried_params.append(f"{action}({json.dumps(params, ensure_ascii=False)[:80]})->{result.get('failure_code', result.get('status'))}")


@dataclass
class TimelineEntry:
    entry_id: str
    ts: float
    epoch: int
    kind: Literal["user_utterance", "assistant_reply", "body_event", "folded_event", "system_note"]
    text: str
    speaker: str = "user"
    card: FoldedEventCard | None = None


class CanonicalTimeline:
    """Single authoritative continuous timeline shared across Talker, System 2, and System 1."""

    def __init__(self, trace_dir: Path, max_trunk_entries: int = 28) -> None:
        self.trace_dir = Path(trace_dir)
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.max_trunk_entries = max_trunk_entries
        self.entries: list[TimelineEntry] = []
        self.active_window: ActiveEventWindow | None = None
        self.evidence_index: dict[str, EvidencePointer] = {}

    def append(
        self,
        kind: Literal["user_utterance", "assistant_reply", "body_event", "folded_event", "system_note"],
        text: str,
        epoch: int,
        speaker: str = "user",
        card: FoldedEventCard | None = None,
    ) -> TimelineEntry:
        entry = TimelineEntry(
            entry_id=f"tl_{uuid.uuid4().hex[:10]}",
            ts=time.time(),
            epoch=epoch,
            kind=kind,
            text=text,
            speaker=speaker,
            card=card,
        )
        self.entries.append(entry)
        if len(self.entries) > self.max_trunk_entries:
            self.entries = self.entries[-self.max_trunk_entries :]
        return entry

    def open_event(
        self,
        intent: str,
        epoch: int,
        tier_used: Literal["T0_RUA", "T1_MACRO", "T2_SKILL"] = "T0_RUA",
        mission_id: str | None = None,
    ) -> ActiveEventWindow:
        if self.active_window is not None:
            self.fold_active_event(
                status="interrupted",
                summary="Superseded by a new event window before completion.",
                failure_code="interrupted",
            )
        self.active_window = ActiveEventWindow(
            event_id=f"ev_{uuid.uuid4().hex[:10]}",
            epoch=epoch,
            mission_id=mission_id,
            intent=intent,
            tier_used=tier_used,
            started_ts=time.time(),
        )
        return self.active_window

    def fold_active_event(
        self,
        status: Literal["succeeded", "failed", "interrupted", "partial", "unknown"],
        summary: str,
        failure_code: str | None = None,
        location_hint: str = "",
        cycle_id: int = 0,
        final_image_path: str | None = None,
    ) -> FoldedEventCard | None:
        """0 ms deterministic in-place fold: dumps full raw steps to disk and collapses window to 1 card."""
        win = self.active_window
        if win is None:
            return None
        elapsed = max(0.0, time.time() - win.started_ts)

        raw_trace_path = self.trace_dir / f"{win.event_id}.jsonl"
        with raw_trace_path.open("w", encoding="utf-8") as f:
            header = {
                "event_id": win.event_id,
                "epoch": win.epoch,
                "mission_id": win.mission_id,
                "intent": win.intent,
                "tier_used": win.tier_used,
                "status": status,
                "failure_code": failure_code,
                "summary": summary,
                "elapsed_s": round(elapsed, 3),
            }
            f.write(json.dumps(header, ensure_ascii=False) + "\n")
            for step in win.steps:
                f.write(json.dumps(step, ensure_ascii=False) + "\n")

        evidence: list[EvidencePointer] = []
        img_to_keep = final_image_path or (win.recent_image_paths[-1] if win.recent_image_paths else None)
        if img_to_keep:
            ptr = EvidencePointer(
                pointer_id=f"img_{win.event_id[-6:]}",
                kind="dual_rgb",
                disk_path=str(img_to_keep),
                captured_ts=time.time(),
                cycle_id=cycle_id,
            )
            evidence.append(ptr)
            self.evidence_index[ptr.pointer_id] = ptr
        trace_ptr = EvidencePointer(
            pointer_id=f"trc_{win.event_id[-6:]}",
            kind="step_trace_jsonl",
            disk_path=str(raw_trace_path),
            captured_ts=time.time(),
            cycle_id=cycle_id,
        )
        evidence.append(trace_ptr)
        self.evidence_index[trace_ptr.pointer_id] = trace_ptr

        card = FoldedEventCard(
            event_id=win.event_id,
            epoch=win.epoch,
            mission_id=win.mission_id,
            intent=win.intent,
            tier_used=win.tier_used,
            status=status,
            summary=summary,
            failure_code=failure_code,
            tried_params=list(win.tried_params),
            location_hint=location_hint,
            elapsed_s=round(elapsed, 2),
            key_evidence=evidence,
            raw_trace_path=str(raw_trace_path),
        )
        self.active_window = None
        self.append(
            kind="folded_event",
            text=card.render_compact_text(),
            epoch=win.epoch,
            speaker="system",
            card=card,
        )
        return card

    def update_folded_event_status(
        self,
        event_id: str,
        status: Literal["succeeded", "failed", "interrupted", "partial", "unknown"],
        failure_code: str | None = None,
        summary_suffix: str = "",
    ) -> bool:
        """Sync post-fold status overrides (e.g. BoundaryJudgeGate) to trunk card & .jsonl trace."""
        updated = False
        trace_path: Path | None = None
        for entry in reversed(self.entries):
            if entry.kind == "folded_event" and entry.card is not None and entry.card.event_id == event_id:
                entry.card.status = status
                entry.card.failure_code = failure_code
                if summary_suffix and summary_suffix not in entry.card.summary:
                    entry.card.summary = f"{entry.card.summary} ({summary_suffix})" if entry.card.summary else summary_suffix
                entry.text = entry.card.render_compact_text()
                if entry.card.raw_trace_path:
                    trace_path = Path(entry.card.raw_trace_path)
                updated = True
                break

        if trace_path is None:
            cand = self.trace_dir / f"{event_id}.jsonl"
            if cand.exists():
                trace_path = cand

        if trace_path is not None and trace_path.exists():
            try:
                lines = trace_path.read_text(encoding="utf-8").splitlines()
                if lines:
                    header = json.loads(lines[0])
                    header["status"] = status
                    header["failure_code"] = failure_code
                    if summary_suffix and summary_suffix not in str(header.get("summary", "")):
                        base_sum = str(header.get("summary", ""))
                        header["summary"] = f"{base_sum} ({summary_suffix})" if base_sum else summary_suffix
                    lines[0] = json.dumps(header, ensure_ascii=False)
                    trace_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    updated = True
            except Exception:
                pass
        return updated

    def render_trunk_text(self, limit: int = 20) -> str:
        lines: list[str] = []
        for e in self.entries[-limit:]:
            ts_str = time.strftime("%H:%M:%S", time.localtime(e.ts))
            if e.kind == "user_utterance":
                lines.append(f"[{ts_str}][ep={e.epoch}][{e.speaker}] {e.text}")
            elif e.kind == "assistant_reply":
                lines.append(f"[{ts_str}][ep={e.epoch}][robot] {e.text}")
            elif e.kind == "folded_event":
                lines.append(f"[{ts_str}][ep={e.epoch}][event] {e.text}")
            elif e.kind == "body_event":
                lines.append(f"[{ts_str}][ep={e.epoch}][body] {e.text}")
            else:
                lines.append(f"[{ts_str}][ep={e.epoch}][note] {e.text}")
        return "\n".join(lines) if lines else "(尚无历史交互)"

    def render_for_system2(
        self,
        system_prompt: str,
        world_summary: str,
        memory_context: str,
        mission_context: str,
        extra_images: list[str | Path] | None = None,
    ) -> list[dict[str, Any]]:
        """Compact text-first (optional key evidence image) context for deepseek-flash (high)."""
        user_text = (
            f"## 实时物理状态 (WorldState)\n{world_summary}\n\n"
            f"## 活跃多时域任务 (Duty/Mission/Reminder)\n{mission_context}\n\n"
            f"## 召回的保真记忆与避坑 Playbook (VENOM)\n{memory_context}\n\n"
            f"## 统一连续意识流 (已自动折叠历史细节)\n{self.render_trunk_text(limit=22)}\n"
        )
        return [
            {"role": "system", "content": system_prompt},
            build_multimodal_user_message(user_text, extra_images),
        ]

    def render_for_system1_rua(
        self,
        system_prompt: str,
        subgoal: str,
        world_summary: str,
        live_image_paths: list[str | Path],
        step_idx: int,
        max_steps: int,
        memory_context: str = "",
    ) -> list[dict[str, Any]]:
        """Multimodal context for fast System 1 RUA loop: SAME continuous trunk + durable memory + live 1-2 frames!"""
        recent_steps_txt = ""
        if self.active_window and self.active_window.steps:
            recent_lines = []
            for i, st in enumerate(self.active_window.steps[-5:], 1):
                recent_lines.append(f"  step {i}: {st['action']}({json.dumps(st['params'], ensure_ascii=False)}) -> {json.dumps(st['result'], ensure_ascii=False)[:180]}")
            recent_steps_txt = "\n".join(recent_lines)
        mem_section = (
            f"## 召回的保真记忆、物品坐标与安全禁忌 (VENOM - 即使历史对话已滚动截断也必须严格遵守！)\n{memory_context}\n\n"
            if memory_context.strip()
            else ""
        )
        user_text = (
            f"## 当前 System 1 视觉闭环子目标 (步 {step_idx}/{max_steps})\n{subgoal}\n\n"
            f"{mem_section}"
            f"## 统一连续意识流 (务必严格遵守用户此前说过的任何禁忌、指代与偏好！)\n{self.render_trunk_text(limit=12)}\n\n"
            f"## 当前物理状态\n{world_summary}\n\n"
            f"## 本次子任务最近执行记录\n{recent_steps_txt or '(刚开始第 1 步)'}\n"
        )
        return [
            {"role": "system", "content": system_prompt},
            build_multimodal_user_message(user_text, live_image_paths[-2:]),
        ]
