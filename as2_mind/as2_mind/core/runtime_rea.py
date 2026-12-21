"""System 2 Slow Brain + REA Brain-Cerebellum Runtime + Multi-Horizon Mission Board.

Implements Pillars 1, 2 & 3 (AEROS + REA + VENOM):
- Golden rule: No running policy waits on the brain (navigate_to & follow_uwb run async).
- System 2 uses `deepseek-flash (reasoning_effort="high")` on the compact folded CanonicalTimeline.
- Delegates unfamiliar tabletop / visual-motor tasks to System 1 RUALoop via `run_visual_skill`.
- Runs REA BoundaryJudgeGate on (f_0, f_k) after visual manipulation to catch silent failures.
- Maintains VENOM Duty / Mission / Reminder / Task layers & Stage-1 Playbook learning.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Literal

from as2_mind.core.arbiter import ChannelArbiter
from as2_mind.core.blackboard import BodyEvent, WorldStateBlackboard
from as2_mind.core.rua_loop import RUAResult, System1RUALoop
from as2_mind.core.timeline import CanonicalTimeline
from as2_mind.ecm.base import ECMRegistry
from as2_mind.memory.memory_epm import MemoryEPM
from as2_mind.providers.llm_client import MultimodalLLMClient, _strip_dsml_markup, build_multimodal_user_message

if TYPE_CHECKING:
    from as2_mind.core.stroll_supervisor import StrollSupervisor

SYSTEM2_PROMPT = """你是 Unitree As2 四足机器狗 + PiPER X 六轴机械臂的家庭助手与陪伴大脑（as2_mind System 2）。
你的特点是：
1. 温暖自然、回复简明（适合直接语音播报），说话绝不啰嗦。
2. 铁律——绝不瞎猜与不串味：
   - 亲眼通过相机看到的物品位置用 `remember_visual_object` 记录（visual_* 视觉真值，优先使用英文标准 ID 如 `blue_cup`, `green_bottle`, `red_hot_cup`, `yellow_banana`, `f5_medicine_bottle`）；
   - 家人随口说“某某东西好像放哪了”或要求调用 `record_verbal_claim` 时，**直接调用 `record_verbal_claim` 记录（保留原有 visual_* 不变）并简明口头确认即可；除非对方明确要求你“去看看/当前画面确认”，否则不要在原地额外调用 `run_visual_skill` 环视巡逻！**
   - 回答物品在哪时，必须明确区分“我亲眼看到过（视觉真值）”与“谁口头提到过（口头断言）”；遇到指代提问（如“那个蓝的”“绿瓶子呢”），若记忆摘要不够完整可调 `query_memory(query="")` 获取全量记录，绝不编造！
   - 牢记家人说的任何禁忌与偏好（`remember_fact`）。
3. 铁律——后台移动非阻塞与伴随/导航租约切换：
   - `navigate_to` 和 `follow_uwb` 启动后立刻在后台运行，发出指令后只需简短告诉用户“好的，我正前往/开始跟着你”，不要傻等；到达后会由系统 BodyEvent 自动唤醒你继续后续步骤！
   - 若正在伴随散步（`follow_uwb` / `StrollSupervisor`）时收到明确导航指令（如“去门口”、“去茶几”），直接调用 `navigate_to` 即可自动完成 `FOLLOW -> NAV` 租约无冲突让渡。
4. 遇到需要看图识别、精细桌物操作（拿/抓/推/拨/放/探背篮/看桌上有什么），优先调用 `run_visual_skill(subgoal="...")` 交由 System 1 视觉闭环快速执行（它会共享你的完整上下文与全部禁忌！）。
   - 对于**纯看图问答**（如“桌面都有啥”“看看桌子上有什么”），调用 `run_visual_skill(subgoal=..., max_steps=4, verify_with_judge=False)` 即可，拿到结果后直接向用户汇报，**不要重复调用多次 `run_visual_skill`**。
   - 若执行桌面操作或按电梯按钮遇到 `unreachable`，提醒靠拢/微调站位（如 `move_base_relative` 小步调整偏航或侧移靠拢，避免贴桌后继续硬往前顶造成超时碰撞）；桌面操作未完成时**不要调用 `navigate_to` 离开或重置站位**，保持面向桌面如实汇报或继续微调。
   - **抓取夹爪宽度提示**：给 `run_visual_skill` 下达抓取子目标（尤其抓 `yellow_banana` 等细长物体）时，**不要在 `subgoal` 中要求 `close_width_mm >= 18`（如 `25mm`）**——应提示使用默认 `close_width_mm <= 6.0`（如 `4.0`，夹爪接触物体会自动停住防捏坏，设得过宽反而会夹空）。
   - **严禁虚报成功**：若最后一次 `run_visual_skill` 返回 `status='failed'` 或 `'partial'` 且未经过后续成功验证，严禁向用户声称已完成推/抓/放动作，必须如实说明失败原因和当前状态！
5. 若操作完成后发现了有价值的站位或避坑经验，可顺手调 `record_playbook` 沉淀，让自己越用越熟。
"""

RUN_VISUAL_SKILL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "run_visual_skill",
        "description": "切入System 1(RUA视觉-动作快闭环)，利用头部D455(带绿圈可达区)+腕部D435i看图并执行任意桌面感知、推、拨、抓、放、按按钮或腕部探查背篮。自动共享连续上下文并在结束后0ms原地折叠中间废帧。",
        "parameters": {
            "type": "object",
            "properties": {
                "subgoal": {"type": "string", "description": "清晰具体的视觉操作子目标，如'查看茶几上所有物品并定位记住'或'将绿色瓶子往左边推15厘米，不要碰红杯子'"},
                "max_steps": {"type": "integer", "default": 7, "minimum": 1, "maximum": 12},
                "camera_mode": {"type": "string", "enum": ["both", "head", "wrist"], "default": "both"},
                "verify_with_judge": {"type": "boolean", "default": True, "description": "结束后是否用BoundaryJudgeGate对比首尾帧防止静默失败"},
            },
            "required": ["subgoal"],
        },
    },
}

SET_MISSION_SCHEMA = {
    "type": "function",
    "function": {
        "name": "manage_mission",
        "description": "创建或更新VENOM多时域任务(duty长期值守 / mission跨房间长程目标 / reminder定时提醒)。当需要'先导航到某处，到达后再执行视觉操作'时，务必先记录mission及待办next_step，到达BodyEvent会自动唤醒你执行！",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["create", "complete", "cancel"]},
                "kind": {"type": "string", "enum": ["duty", "mission", "reminder"], "default": "mission"},
                "mission_id": {"type": "string", "default": ""},
                "goal": {"type": "string", "default": ""},
                "next_step_on_arrival": {"type": "string", "default": "", "description": "后台导航到达后自动继续执行的下一步描述"},
                "delay_seconds": {"type": "number", "default": 0.0, "description": "仅reminder使用：多少秒后提醒"},
            },
            "required": ["action"],
        },
    },
}


@dataclass
class HorizonItem:
    item_id: str
    kind: Literal["duty", "mission", "reminder"]
    goal: str
    status: Literal["active", "suspended", "completed", "cancelled"] = "active"
    next_step_on_arrival: str = ""
    trigger_ts: float | None = None
    created_ts: float = field(default_factory=time.time)


class REARuntime:
    """Unified Brain-Cerebellum runtime coordinating System 2, System 1 RUA, and Background Body."""

    def __init__(
        self,
        slow_llm: MultimodalLLMClient,
        fast_llm: MultimodalLLMClient,
        registry: ECMRegistry,
        bb: WorldStateBlackboard,
        arbiter: ChannelArbiter,
        timeline: CanonicalTimeline,
        mem: MemoryEPM,
        speak_callback: Callable[[str], Awaitable[None]] | None = None,
        progress_callback: Callable[[str], None] | None = None,
        stroll_supervisor: "StrollSupervisor | None" = None,
    ) -> None:
        self.slow_llm = slow_llm
        self.fast_llm = fast_llm
        self.registry = registry
        self.bb = bb
        self.arbiter = arbiter
        self.timeline = timeline
        self.mem = mem
        self.speak_callback = speak_callback
        self.progress_callback = progress_callback
        self.stroll_supervisor = stroll_supervisor

        self.rua = System1RUALoop(
            fast_llm, registry, bb, arbiter, timeline, mem, progress_callback=progress_callback
        )
        self.horizons: dict[str, HorizonItem] = {}
        self._think_lock = asyncio.Lock()
        self._reminder_task: asyncio.Task[Any] | None = None
        self._wakeup_tasks: set[asyncio.Task[Any]] = set()
        self._stop = asyncio.Event()

        # Subscribe to async BodyEvents from blackboard
        self.bb.on_body_event(self.handle_body_event)

    async def start(self) -> None:
        self._stop.clear()
        self._reminder_task = asyncio.create_task(self._reminder_loop(), name="rea-reminders")

    async def stop(self) -> None:
        self._stop.set()
        if self.stroll_supervisor is not None:
            try:
                await self.stroll_supervisor.stop_stroll(release_lease=True)
            except Exception:
                pass
        if self._reminder_task:
            self._reminder_task.cancel()
            await asyncio.gather(self._reminder_task, return_exceptions=True)
        if self._wakeup_tasks:
            tasks = list(self._wakeup_tasks)
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self._wakeup_tasks.clear()

    def cancel_wakeups(self) -> None:
        for t in list(self._wakeup_tasks):
            if not t.done():
                t.cancel()

    def _spawn_wakeup(self, coro: Awaitable[Any]) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)  # type: ignore[arg-type]
        self._wakeup_tasks.add(task)
        task.add_done_callback(self._wakeup_tasks.discard)
        return task

    def _progress(self, msg: str) -> None:
        if self.progress_callback:
            try:
                self.progress_callback(msg)
            except Exception:
                pass

    async def _say(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        self.timeline.append("assistant_reply", text, epoch=self.arbiter.epoch, speaker="robot")
        if self.speak_callback:
            await self.speak_callback(text)

    def _render_horizons(self) -> str:
        active = [h for h in self.horizons.values() if h.status == "active"]
        if not active:
            return "(当前无活跃长程任务或提醒)"
        lines = []
        for h in active:
            extra = f" | 到达后待办: {h.next_step_on_arrival}" if h.next_step_on_arrival else ""
            lines.append(f"- [{h.kind}|{h.item_id}] {h.goal}{extra}")
        return "\n".join(lines)

    async def _reminder_loop(self) -> None:
        while not self._stop.is_set():
            now = time.time()
            due = [
                h for h in self.horizons.values()
                if h.kind == "reminder" and h.status == "active" and h.trigger_ts is not None and now >= h.trigger_ts
            ]
            for h in due:
                h.status = "completed"
                self.timeline.append("system_note", f"定时提醒到期: {h.goal}", epoch=self.arbiter.epoch, speaker="system")
                await self._say(f"提醒一下：{h.goal}")
            await asyncio.sleep(1.0)

    async def handle_body_event(self, ev: BodyEvent) -> None:
        """Async callback when background locomotion arrives, blocks, or triggers estop."""
        ep = self.arbiter.epoch
        self.timeline.append("body_event", ev.summary, epoch=ep, speaker="body")
        if ev.kind == "estop_triggered":
            self.cancel_wakeups()
            if self.stroll_supervisor is not None and self.stroll_supervisor.active:
                self._spawn_wakeup(self.stroll_supervisor.stop_stroll(release_lease=True))
            return
        if ev.kind in ("nav_arrived", "nav_blocked"):
            lease = self.arbiter.snapshot().get("leases", {}).get("base")
            if lease and lease.get("owner") == "navigate_to":
                await self.arbiter.release_channels(["base"], str(lease["invocation_id"]))
            if self.stroll_supervisor is not None:
                await self.stroll_supervisor.on_nav_finished(auto_resume=False)
        if not self.arbiter.is_valid_epoch(ep):
            return
        if ev.kind == "nav_arrived":
            # Check if any active mission has a pending next_step_on_arrival
            pending_missions = [
                h for h in self.horizons.values()
                if h.status == "active" and h.next_step_on_arrival
            ]
            if pending_missions:
                m = pending_missions[0]
                step_desc = m.next_step_on_arrival
                m.next_step_on_arrival = ""
                self._spawn_wakeup(
                    self.process_turn(
                        trigger_text=f"[系统唤醒] {ev.summary}。请继续执行任务({m.goal})的下一步：{step_desc}",
                        is_system_wakeup=True,
                        expected_epoch=ep,
                    )
                )
            else:
                await self._say(f"{ev.summary}。")
        elif ev.kind == "nav_blocked":
            self._spawn_wakeup(
                self.process_turn(
                    trigger_text=f"[系统唤醒] {ev.summary}，请评估绕路或告知用户。",
                    is_system_wakeup=True,
                    expected_epoch=ep,
                )
            )

    async def _boundary_judge_gate(self, subgoal: str, rua_res: RUAResult) -> dict[str, Any]:
        """REA Boundary-Triggered Judge Gate comparing (f_0, f_k) to catch silent failures."""
        if not rua_res.final_image_path or rua_res.card.status == "interrupted":
            return {"verdict": rua_res.card.status, "reason": "skipped"}
        imgs = [p for p in (rua_res.initial_image_path, rua_res.final_image_path) if p]
        same_frame = bool(
            rua_res.initial_image_path
            and rua_res.final_image_path
            and rua_res.initial_image_path == rua_res.final_image_path
        )
        frame_hint = (
            "注意：图1与图2为同一张未变化画面（无像素位移/无新拍结束帧）。"
            if same_frame
            else "图1为操作前画面，图2为操作后实拍画面。"
        )
        prompt = (
            f"你是 REA 边界验收裁判（BoundaryJudgeGate）。\n"
            f"子目标：{subgoal}\n"
            f"执行器自报状态：{rua_res.card.status}，摘要：{rua_res.card.summary}\n"
            f"画面关系：{frame_hint}\n"
            f"请对比初始画面(图1)和结束画面(图2)，严格区分两类子目标判断：\n"
            f"1) 若子目标是**只读视觉查看/检查/识别/记忆类**（如查看、观察、看清、检查背篮、记住物体位置），不要求物体发生物理位移；只要画面清晰可见且执行摘要已给出有效识别或记忆结论，即使图1与图2相同也应判定为 done；\n"
            f"2) 若子目标是**物理操作类**（如推、拨、移、抓、拿、放、按按钮），必须看到物体位置或机械臂/夹爪状态的真实物理变化；若图1与图2完全相同没有任何位移/动作变化，必须严格判定为 not_done（静默失败）！\n"
            f'严格只输出 JSON：{{"verdict": "done"|"not_done"|"uncertain", "reason": "一句话物理或视觉证据"}}'
        )
        try:
            resp = await self.fast_llm.chat(
                [build_multimodal_user_message(prompt, imgs)],
                max_tokens=200,
            )
            txt = resp.content.strip()
            s, e = txt.find("{"), txt.rfind("}")
            if s >= 0 and e > s:
                return json.loads(txt[s : e + 1])
        except Exception as e:
            return {"verdict": "uncertain", "reason": f"judge_error:{e}"}
        return {"verdict": "uncertain", "reason": "unparsed"}

    async def process_turn(
        self,
        trigger_text: str,
        speaker: str = "user",
        is_system_wakeup: bool = False,
        max_rounds: int = 8,
        expected_epoch: int | None = None,
    ) -> str:
        """Main System 2 reasoning & orchestration turn with shared-budget escalation."""
        captured_epoch = self.arbiter.epoch if expected_epoch is None else expected_epoch
        async with self._think_lock:
            if self._stop.is_set() or not self.arbiter.is_valid_epoch(captured_epoch):
                return ""
            expected_epoch = captured_epoch
            if not is_system_wakeup:
                self.timeline.append("user_utterance", trigger_text, epoch=expected_epoch, speaker=speaker)
            else:
                self.timeline.append("system_note", trigger_text, epoch=expected_epoch, speaker="system")

            await self.bb.refresh_once()
            tools = (
                self.registry.openai_schemas(tiers={"T1", "MEM"})
                + self.registry.openai_schemas(names={"get_world_snapshot", "get_rgbd", "move_base_relative", "sport_action"})
                + [RUN_VISUAL_SKILL_SCHEMA, SET_MISSION_SCHEMA]
            )

            # Build initial System 2 conversation on the compact folded CanonicalTimeline
            rxy = (float(self.bb.pose.get("x", 0.0)), float(self.bb.pose.get("y", 0.0)))
            msgs = self.timeline.render_for_system2(
                system_prompt=SYSTEM2_PROMPT,
                world_summary=self.bb.render_prompt_summary(),
                memory_context=self.mem.build_prompt_summary(self.bb.floor_id, robot_xy=rxy),
                mission_context=self._render_horizons(),
            )

            final_reply = ""
            escalation_budget = 2
            last_tool_summary = ""

            for round_idx in range(max_rounds):
                if not self.arbiter.is_valid_epoch(expected_epoch):
                    return ""

                self._progress(f"[S2 思考中] 第 {round_idx + 1}/{max_rounds} 轮...")
                # On the final round (when max_rounds >= 3), keep tools schema with tool_choice="none"
                # so DeepSeek does not emit raw <｜DSML｜ calls> XML into content!
                is_final_summary_round = max_rounds >= 3 and round_idx == max_rounds - 1
                if is_final_summary_round:
                    msgs.append({
                        "role": "user",
                        "content": "已达最后一轮，请勿再调用任何工具。请直接用简明自然的中文向用户汇报已执行动作与真实结果。",
                    })
                    resp = await self.slow_llm.chat(msgs, tools=tools, tool_choice="none", max_tokens=1500)
                else:
                    resp = await self.slow_llm.chat(msgs, tools=tools, max_tokens=1500)
                if not self.arbiter.is_valid_epoch(expected_epoch):
                    return ""

                cleaned_content = _strip_dsml_markup(resp.content or "")
                if not resp.tool_calls or is_final_summary_round:
                    final_reply = cleaned_content.strip()
                    break

                tc_names = ", ".join(tc.name for tc in resp.tool_calls)
                self._progress(f"[S2 -> 工具] ({resp.elapsed_s:.1f}s) {tc_names}")

                # Append assistant tool-call turn to local working messages
                assistant_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": resp.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": json.dumps(tc.arguments, ensure_ascii=False)},
                        }
                        for tc in resp.tool_calls
                    ],
                }
                if resp.reasoning_content:
                    assistant_msg["reasoning_content"] = resp.reasoning_content
                msgs.append(assistant_msg)

                for tc in resp.tool_calls:
                    if not self.arbiter.is_valid_epoch(expected_epoch):
                        return ""
                    tc_args = tc.arguments if isinstance(tc.arguments, dict) else {}
                    tool_result: dict[str, Any]
                    if tc.name == "manage_mission":
                        tool_result = self._handle_manage_mission(tc_args)
                    elif tc.name == "run_visual_skill":
                        tool_result = await self._execute_visual_skill(
                            tc_args, expected_epoch, escalation_budget
                        )
                        if tool_result.pop("_used_escalation", False) and escalation_budget > 0:
                            escalation_budget -= 1
                        last_tool_summary = str(tool_result.get("summary") or tool_result.get("detail") or tool_result.get("status", ""))
                    else:
                        if tc_args.get("_parse_error"):
                            tool_result = {
                                "status": "failed",
                                "failure_code": "invalid_params",
                                "detail": f"malformed tool arguments for {tc.name}: {tc_args.get('_parse_error')}",
                            }
                        elif tc.name == "follow_uwb" and self.stroll_supervisor is not None:
                            tool_result = await self.stroll_supervisor.start_stroll(
                                dry_run=bool(tc_args.get("dry_run", False)),
                                max_vx=tc_args.get("max_vx"),
                                preferred_side=tc_args.get("preferred_side"),
                                expected_epoch=expected_epoch,
                            )
                        elif tc.name == "stop_follow" and self.stroll_supervisor is not None:
                            tool_result = await self.stroll_supervisor.stop_stroll(release_lease=True)
                        else:
                            if tc.name == "navigate_to" and self.stroll_supervisor is not None:
                                if self.stroll_supervisor.active or self.bb.follow_state.get("active"):
                                    await self.stroll_supervisor.preempt_for_nav(reason="system2_navigate_to")
                            rec = await self.registry.execute(tc.name, tc_args, expected_epoch)
                            if rec.ghost_dropped:
                                return ""
                            tool_result = dict(rec.data)
                            tool_result.setdefault("status", rec.status)
                            if rec.failure_code:
                                tool_result["failure_code"] = rec.failure_code
                        last_tool_summary = f"{tc.name}: {tool_result.get('status')}"

                    msgs.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(tool_result, ensure_ascii=False),
                    })

            if not final_reply and self.arbiter.is_valid_epoch(expected_epoch):
                # Never leave the user in silence when round budget runs out
                if last_tool_summary:
                    final_reply = f"已完成本轮检查（达最大轮次），最新结果：{last_tool_summary}"
                else:
                    final_reply = "刚才思考轮次用完了，请再告诉我你想看或做什么。"

            if final_reply and self.arbiter.is_valid_epoch(expected_epoch):
                await self._say(final_reply)
            return final_reply

    async def _execute_visual_skill(
        self,
        args: dict[str, Any],
        expected_epoch: int,
        escalation_budget: int,
    ) -> dict[str, Any]:
        if not isinstance(args, dict) or args.get("_parse_error"):
            return {
                "status": "failed",
                "failure_code": "invalid_params",
                "detail": "run_visual_skill requires valid JSON object arguments",
            }
        subgoal_raw = args.get("subgoal")
        if not isinstance(subgoal_raw, str) or not subgoal_raw.strip():
            return {
                "status": "failed",
                "failure_code": "invalid_params",
                "detail": "run_visual_skill requires non-empty string 'subgoal'",
            }
        subgoal = subgoal_raw.strip()

        raw_steps = args.get("max_steps", 6)
        if isinstance(raw_steps, bool):
            return {"status": "failed", "failure_code": "invalid_params", "detail": "max_steps must be an integer"}
        try:
            max_steps = max(1, min(12, int(6 if raw_steps is None else raw_steps)))
        except (TypeError, ValueError):
            return {"status": "failed", "failure_code": "invalid_params", "detail": f"invalid max_steps: {raw_steps!r}"}

        cam_raw = args.get("camera_mode", "both")
        if not isinstance(cam_raw, str) or cam_raw not in ("both", "head", "wrist"):
            return {
                "status": "failed",
                "failure_code": "invalid_params",
                "detail": f"camera_mode must be 'both', 'head', or 'wrist', got {cam_raw!r}",
            }

        rua_res = await self.rua.run(
            subgoal=subgoal,
            expected_epoch=expected_epoch,
            max_steps=max_steps,
            camera_mode=cam_raw,
        )
        judge: dict[str, Any] = {"verdict": "skipped"}
        used_escalation = False
        if bool(args.get("verify_with_judge", True)) and rua_res.card.status in ("succeeded", "partial"):
            self._progress("[REA JudgeGate] 首尾帧验收中...")
            judge = await self._boundary_judge_gate(subgoal, rua_res)
            verdict = judge.get("verdict")
            reason = str(judge.get("reason", ""))
            self._progress(f"[REA JudgeGate] {verdict}: {reason[:60]}")

            if verdict == "not_done":
                if escalation_budget > 0:
                    used_escalation = True
                rua_res.card.status = "failed"
                rua_res.card.failure_code = "silent_failure"
                suffix = f"JudgeGate: {reason}" if reason else "JudgeGate: not_done"
                self.timeline.update_folded_event_status(
                    rua_res.card.event_id,
                    "failed",
                    failure_code="silent_failure",
                    summary_suffix=suffix,
                )
                if hasattr(self.mem, "update_episode_status"):
                    self.mem.update_episode_status(
                        rua_res.card.event_id,
                        "failed",
                        failure_code="silent_failure",
                        summary_suffix=suffix,
                    )
            elif verdict == "done" and rua_res.card.status == "partial":
                rua_res.card.status = "succeeded"
                rua_res.card.failure_code = None
                suffix = f"JudgeGate: {reason}" if reason else "JudgeGate: done"
                self.timeline.update_folded_event_status(
                    rua_res.card.event_id,
                    "succeeded",
                    failure_code=None,
                    summary_suffix=suffix,
                )
                if hasattr(self.mem, "update_episode_status"):
                    self.mem.update_episode_status(
                        rua_res.card.event_id,
                        "succeeded",
                        failure_code=None,
                        summary_suffix=suffix,
                    )

        return {
            "status": rua_res.card.status,
            "summary": rua_res.card.summary,
            "failure_code": rua_res.card.failure_code,
            "tried_params": rua_res.card.tried_params,
            "steps_taken": rua_res.steps_taken,
            "judge_gate": judge,
            "evidence_image": rua_res.final_image_path,
            "_used_escalation": used_escalation,
        }

    def _handle_manage_mission(self, args: Any) -> dict[str, Any]:
        if not isinstance(args, dict) or args.get("_parse_error"):
            return {"status": "failed", "failure_code": "invalid_params", "detail": "manage_mission requires a JSON object"}
        action = args.get("action", "create")
        if not isinstance(action, str) or action not in ("create", "complete", "cancel"):
            return {"status": "failed", "failure_code": "invalid_params", "detail": f"invalid action: {action!r}"}
        if action == "create":
            kind = args.get("kind", "mission")
            if not isinstance(kind, str) or kind not in ("duty", "mission", "reminder"):
                return {"status": "failed", "failure_code": "invalid_params", "detail": f"invalid kind: {kind!r}"}
            raw_delay = args.get("delay_seconds", 0.0)
            if isinstance(raw_delay, bool):
                return {"status": "failed", "failure_code": "invalid_params", "detail": "delay_seconds must be numeric"}
            try:
                delay = float(0.0 if raw_delay is None else raw_delay)
            except (TypeError, ValueError):
                return {"status": "failed", "failure_code": "invalid_params", "detail": f"invalid delay_seconds: {raw_delay!r}"}
            if not math.isfinite(delay) or delay < 0.0:
                return {"status": "failed", "failure_code": "invalid_params", "detail": f"invalid delay_seconds: {raw_delay!r}"}

            mid = f"ms_{uuid.uuid4().hex[:6]}"
            item = HorizonItem(
                item_id=mid,
                kind=kind,  # type: ignore[arg-type]
                goal=str(args.get("goal", "") or ""),
                next_step_on_arrival=str(args.get("next_step_on_arrival", "") or ""),
                trigger_ts=(time.time() + delay) if (kind == "reminder" and delay > 0) else None,
            )
            self.horizons[mid] = item
            return {"status": "succeeded", "mission_id": mid, "kind": item.kind}
        mid = str(args.get("mission_id", "") or "")
        item = self.horizons.get(mid)
        if not item:
            return {"status": "failed", "failure_code": "not_found", "detail": f"mission {mid} not found"}
        item.status = "completed" if action == "complete" else "cancelled"
        return {"status": "succeeded", "mission_id": mid, "new_status": item.status}
