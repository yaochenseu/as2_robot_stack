"""System 1: Built-in RUA Visual-Action Fast Loop (deepseek-flash thinking=disabled).

Implements Pillar 4 + Tactical Enhancer A (MobileRUA + ActiveMoMa + ORA Code-Mode):
- Reads the EXACT SAME CanonicalTimeline trunk as System 2 (never forgets taboos/corefs).
- Captures live Head D455 (with green PiPER X reachability overlay) + Wrist D435i close-up.
- Supports Code-Mode multi-tool batches in a single fast VLM turn.
- Checks control_epoch before EVERY single physical tool call for <100 ms interruptibility.
- On completion / failure / interrupt, triggers 0 ms in-place Event Folding with HORMA pointers.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import dataclass
from typing import Any, Callable

from as2_mind.core.arbiter import ChannelArbiter
from as2_mind.core.blackboard import WorldStateBlackboard
from as2_mind.core.timeline import CanonicalTimeline, FoldedEventCard
from as2_mind.ecm.base import ECMRegistry
from as2_mind.memory.memory_epm import MemoryEPM
from as2_mind.providers.llm_client import MultimodalLLMClient, _strip_dsml_markup, build_multimodal_user_message

RUA_SYSTEM_PROMPT = """你是 Unitree As2 四足机器狗 + PiPER X 六轴机械臂的 System 1 视觉-动作快执行环（RUA）。
你会收到：
1. 与主大脑完全一致的【统一连续意识流】与【VENOM 保真记忆/安全禁忌】（即使早期对话已滚动截断，禁忌与坐标仍会注入；请严格遵守人类此前提到的任何安全禁忌，如“别碰红杯子/red_hot_cup”）；
2. 实时双视角图像（已经附在消息中！当同时附送两张图时，**图1是独立 640x480 头部 D455，图2是独立 640x480 腕部 D435i**；每张图的网格坐标均为各自整幅图的 `0..1000`！直接读图上绿色网格线坐标调用 `pixel_to_3d`，严禁将单图坐标折半或混淆两图！）。

核心高效策略（严禁重复无效调用）：
- **第一步禁止重复调用 `get_rgbd`**：最新双视角图像已经直接附在第一条消息里，直接看图行动！
- **禁止重复完全相同的 `pixel_to_3d` 调用**：底盘与机械臂未移动前，同一像素坐标的 3D 结果不会变化，重复调用会被直接拦截，拿到结果后立刻进入下一步！
- **观察位测桌面物品请只用 `camera="head"`**：机械臂在观察位时腕部相机朝桌外地板，不要用 `wrist` 对桌面测 `pixel_to_3d`。
- **纯查看/识别/记忆任务（如“桌面都有啥”“看看桌子上有什么”）**：
  - 第 1 步：直接看图辨认每个物品，瞄准**物品本体中心像素**（勿点旁边桌面或远处地板），单轮并行调用 `pixel_to_3d(camera="head", u=..., v=..., normalized=True, frame="world")` 测坐标；
  - 第 2 步：拿到 3D 坐标后，单轮并行调用 `remember_visual_object` 记库（能辨认标准物品请优先使用英文 ID：`blue_cup`, `green_bottle`, `red_hot_cup`, `yellow_banana`, `medicine_box`, `soup_can`, `f5_medicine_bottle`, `f5_glasses_box`, `f5_banana`，`room` 填当前真实桌面/区域名如 `"客厅茶几"` 或 `"五楼休息桌"`，不要乱填其他无关航点！），并**同时调用 `finish_subgoal(status="succeeded", summary="列出所有看到的物品名称、颜色与坐标")`** 立刻结束！若画面中明确不存在用户问的物品（如紫色独角兽），诚实报告不存在并结束，严禁编造或乱记！
- **物理操作任务（推、拨、抓、放、按按钮、探背篮）**：
  - 坐标系提示：传 `frame="base_link"` 或 `frame="arm_base"` 时，+X=前、+Y=左、+Z=上；在 `world` 系下，若机器狗朝向 `yaw≈±180°`（面朝 `-X`，如客厅茶几），**画面左侧对应更小的 `world y`（`-Y_world`），画面右侧对应更大的 `world y`（`+Y_world`）**，请先用 `pixel_to_3d` 实测左右像素的 `world y` 再规划推扫方向（或直接用 `frame="base_link"`/`"arm_base"`）。
  - **底盘平移符号铁律**：`move_base_relative` 的 `dy_m > 0` 永远是往机器人【左侧 / 画面左侧】平移，`dy_m < 0` 永远是往【右侧 / 画面右侧】平移！即使机器人朝向 `yaw≈±180°`（面向茶几，画面左侧对应 world `-Y`），要向画面左侧靠拢依然必须传正数 `dy_m > 0`（绝对不要传负数！）。
  - **防过冲与视野保留靠拢铁律**：在桌前（如客厅茶几，机器狗在 `x=-2.15, y=1.55, yaw=-180°`，物品在 `x≈-3.05`）若水平距离 `horiz_dist > 0.68m`，仅当目标位于画面边缘（`u < 280` 或 `u > 720`）时才用一次 `move_base_relative(dx_m=0.18, dy_m=±0.16)`（`dx_m <= 0.20`，`|dy_m| <= 0.20`，严禁 `|dy_m| >= 0.30` 以免同桌禁忌物跑出 0° 俯仰头相机的水平视野，也严禁 `dx_m > 0.22` 顶桌沿或把桌前物切出底边！）；若目标已在画面中区（`u=280..720`），只需 `dy_m=0.0` 向前靠拢 `dx_m=0.16` 即可。**每次调用 `move_base_relative` 后物体在画面中的像素 `(u,v)` 会改变，务必看最新图像再选像素，严禁沿用移动前的旧 `(u,v)`！** 若操作后需同时观察左右两端的物体，可调用 `move_base_relative(dx_m=-0.12, dy_m=0.0)` 略退以收全画面。
  - **遮挡与机械臂复位铁律**：若腕部/前臂在画面中遮挡了桌面目标视线、或 `pixel_to_3d(head)` 打到/被机器臂自身遮挡、或上一轮抓取/推动失败后手臂仍伸在桌前，先调用 `return_arm_obs` 收回观察位再重新定位！
  - 遇到 `unreachable` 且返回 `robot_delta_hint` 时：严格按其中的 `dy_m` 与 `dyaw_deg` 调整站位（若已靠近桌沿，将 `dx_m` 限幅在 `<= 0.15` 以免顶桌超时）；若 `move_base_relative` 返回 `timeout`/受阻，改用侧移 `dy_m`、微调 `dyaw_deg` 或略微后退 `dx_m=-0.08`，不要继续硬顶 `dx_m > 0`。
  - **优先使用 `memory_context` 与 `nearest_object_candidate`（禁止拿空桌面坐标推/抓！）**：
    - 如果上方【VENOM 保真记忆】已记录目标物体的世界坐标（例如 `green_bottle: (-3.08, 1.16, 0.63)`），**直接以该记忆坐标为基础规划 `move_base_relative` 和 `move_arm_eef` / `pick_at_3d`**，绝不要用点到空桌面的 `z ≈ 0.500` 坐标！
    - 如果 `pixel_to_3d` 返回了 `nearest_object_candidate`（或在 `hint` 中给出了高出桌面的物体候选坐标），**立即采纳该候选坐标执行 `move_arm_eef` / `pick_at_3d`**！
    - 若既无记忆坐标又未返回候选、且 `pixel_to_3d` 返回 `z ≈ 0.500`（`0.49~0.51`），说明点到了空木桌面而非物体本体（瓶子/杯子应在 `z >= 0.54`，香蕉等薄物应在 `z ≈ 0.52~0.56`），请看清图像中目标彩色本体正中心重新测一次（勿假设物体在画面正中央 `u=500`）。只要目标距底座或 arm_base 在 ~0.68m 内（或位于绿圈内），请直接尝试 `move_arm_eef` / `pick_at_3d`，不要反复测像素后空手放弃！
  - **直接施力推/拨物体高度与轨迹铁律**：推物体时，机械臂末端高度必须放在**目标物体实际高度 `z ≈ 0.56~0.59m`**（`obj_z + 0.03`，**绝不可设为 `0.78m` 空挥，也不可用空桌面 `0.500m`**）：同时注意 `pixel_to_3d` 测得的是物体朝向相机的**前表面**，推扫时深度方向须深入物体中心约 `3cm`（如面朝 `-X` 时取 `x ≈ obj_x - 0.03`，不要只用 `obj_x + 0.01` 从物体前方擦空掠过！）。若要求往画面左侧推，先移到目标物**画面右侧（`yaw≈±180°` 时为更大 `world y`）** 约 `8cm` 且远离红杯子(`red_hot_cup`)的预备点（同高度 `z ≈ 0.57m`），再在**同一高度**向画面左侧（更小 `world y`）水平横扫穿过物体 `15~20cm` 完成推动！
  - **抓取放背篮靠拢与夹爪宽度铁律（`pick_at_3d`）**：在 `客厅茶几` 初始位（`x≈-2.15`）准备用 `pick_at_3d` 抓取桌物（如 `yellow_banana`）时，若目标距底盘 `> 0.70m`，先调用 `move_base_relative(dx_m=0.18, dy_m=0.0)` 向前靠拢至 `x≈-2.33`（若目标偏右如 `y≈1.87` 可同时 `dy_m=-0.15` 对准），再对物体高出桌面的坐标（`z ≈ 0.52~0.56`）调用 `pick_at_3d`；**调用 `pick_at_3d` 时必须始终传 `close_width_mm <= 6.0`（默认 `4.0`，夹爪碰到物体会自动停住，传 `>= 18` 会夹空 `yellow_banana` 等细长物！）**，随后调用 `place_in_basket`、`inspect_basket`、`retrieve_from_basket`、`return_arm_obs`、`press_elevator`。
  - 物理写入动作完成后系统会自动附送最新实拍图，确认目标已达成后立刻调用 `finish_subgoal` 结束闭环（保持面向桌面，不要多余转向离开）。
"""

FINISH_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "finish_subgoal",
        "description": "结束当前System 1视觉闭环并原地折叠中间过程。仅在验证完成或确认需要升级给慢脑Replan时调用。",
        "parameters": {
            "type": "object",
            "properties": {
                "status": {"type": "string", "enum": ["succeeded", "failed", "partial"]},
                "summary": {"type": "string", "description": "1-2句简洁实测结果摘要（含实测位置/是否移动/是否抓牢）"},
                "failure_code": {"type": "string", "default": ""},
            },
            "required": ["status", "summary"],
        },
    },
}

RUA_ALLOWED_TOOLS = {
    "get_rgbd",
    "pixel_to_3d",
    "get_world_snapshot",
    "move_arm_eef",
    "move_arm_joints",
    "set_gripper",
    "move_base_relative",
    "pick_at_3d",
    "press_elevator",
    "return_arm_obs",
    "inspect_basket",
    "place_in_basket",
    "retrieve_from_basket",
    "remember_visual_object",
}


@dataclass
class RUAResult:
    card: FoldedEventCard
    initial_image_path: str
    final_image_path: str
    steps_taken: int
    total_llm_s: float


def _extract_separate_vlm_images(data: dict[str, Any]) -> list[str]:
    """Prefer separate 640x480 head/wrist images so 0..1000 normalized VLM coordinates never suffer 2x dual-panel skew."""
    out: list[str] = []
    if data.get("head_image_path"):
        out.append(str(data["head_image_path"]))
    if data.get("wrist_image_path"):
        out.append(str(data["wrist_image_path"]))
    if not out and data.get("image_path"):
        out.append(str(data["image_path"]))
    return out


class System1RUALoop:
    """Fast visual-action closed loop powered by deepseek-flash (no-thinking multimodal)."""

    def __init__(
        self,
        fast_llm: MultimodalLLMClient,
        registry: ECMRegistry,
        bb: WorldStateBlackboard,
        arbiter: ChannelArbiter,
        timeline: CanonicalTimeline,
        mem: MemoryEPM,
        progress_callback: Callable[[str], None] | None = None,
    ) -> None:
        self.fast_llm = fast_llm
        self.registry = registry
        self.bb = bb
        self.arbiter = arbiter
        self.timeline = timeline
        self.mem = mem
        self.progress_callback = progress_callback

    def _progress(self, msg: str) -> None:
        if self.progress_callback:
            try:
                self.progress_callback(msg)
            except Exception:
                pass

    @staticmethod
    def _prune_old_images(msgs: list[dict[str, Any]], keep_last: int = 2) -> None:
        """Keep only the latest `keep_last` image_url blocks inside active RUA working messages."""
        img_locs: list[tuple[int, int]] = []
        for mi, m in enumerate(msgs):
            content = m.get("content")
            if isinstance(content, list):
                for pi, part in enumerate(content):
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        img_locs.append((mi, pi))
        if len(img_locs) <= keep_last:
            return
        to_drop = set(img_locs[:-keep_last])
        for mi, m in enumerate(msgs):
            content = m.get("content")
            if isinstance(content, list):
                m["content"] = [
                    part for pi, part in enumerate(content) if (mi, pi) not in to_drop
                ]

    async def run(
        self,
        subgoal: str,
        expected_epoch: int,
        mission_id: str | None = None,
        max_steps: int = 8,
        camera_mode: str = "both",
    ) -> RUAResult:
        t_start = time.time()
        win = self.timeline.open_event(
            intent=subgoal, epoch=expected_epoch, tier_used="T0_RUA", mission_id=mission_id
        )
        tools = self.registry.openai_schemas(names=RUA_ALLOWED_TOOLS) + [FINISH_TOOL_SCHEMA]

        total_llm_s = 0.0
        final_status: str = "partial"
        final_summary: str = "达到最大视觉闭环步数"
        final_fail_code: str | None = None
        init_img = ""
        last_img = ""
        steps_taken = 0
        had_write_step = False
        episode_recorded = False
        seen_ro_signatures: set[str] = set()
        ro_cache: dict[str, dict[str, Any]] = {}
        suppress_ro_tools: set[str] = set()
        get_rgbd_used_since_write = False

        try:
            # Capture initial frame f_0 for REA BoundaryJudgeGate comparison!
            self._progress(f"[S1 RUA] 启动视觉闭环: {subgoal[:60]}")
            init_rec = await self.registry.execute("get_rgbd", {"camera": camera_mode, "overlay_reach_mask": True}, expected_epoch)
            init_img = str(init_rec.data.get("image_path") or "")
            if init_img:
                win.recent_image_paths.append(init_img)
            last_img = init_img
            init_vlm_imgs = _extract_separate_vlm_images(init_rec.data) or list(win.recent_image_paths)

            await self.bb.refresh_once()
            rxy = (float(self.bb.pose.get("x", 0.0)), float(self.bb.pose.get("y", 0.0)))
            memory_context = self.mem.build_prompt_summary(self.bb.floor_id, robot_xy=rxy)
            # Standard multi-turn tool conversation inside ActiveEventWindow (folded in 0 ms on exit!)
            msgs = self.timeline.render_for_system1_rua(
                system_prompt=RUA_SYSTEM_PROMPT,
                subgoal=subgoal,
                world_summary=self.bb.render_prompt_summary(),
                live_image_paths=init_vlm_imgs,
                step_idx=1,
                max_steps=max_steps,
                memory_context=memory_context,
            )

            for step_idx in range(1, max_steps + 1):
                if not self.arbiter.is_valid_epoch(expected_epoch):
                    final_status = "interrupted"
                    final_summary = "用户打断/急停，视觉闭环立即中止"
                    final_fail_code = "epoch_stale"
                    break

                steps_taken = step_idx
                self._prune_old_images(msgs, keep_last=2)
                step_tools = [t for t in tools if t["function"]["name"] not in suppress_ro_tools] or tools
                resp = await self.fast_llm.chat(msgs, tools=step_tools, max_tokens=900)
                total_llm_s += resp.elapsed_s

                if not self.arbiter.is_valid_epoch(expected_epoch):
                    final_status = "interrupted"
                    final_summary = "模型推理期间收到打断信号，丢弃本轮动作"
                    final_fail_code = "epoch_stale"
                    break

                if not resp.tool_calls:
                    final_status = "succeeded"
                    final_summary = _strip_dsml_markup(resp.content or "").strip() or "视觉闭环结束"
                    self._progress(f"[S1 step {step_idx}/{max_steps}] 直接完成 ({resp.elapsed_s:.1f}s)")
                    break

                tc_names = ", ".join(tc.name for tc in resp.tool_calls)
                self._progress(f"[S1 step {step_idx}/{max_steps}] ({resp.elapsed_s:.1f}s) -> {tc_names}")

                # Append proper assistant tool_calls turn so model sees exact history!
                msgs.append({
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
                })

                done = False
                step_had_write = False
                step_captured_imgs: list[str] = []
                aborted_mid_batch = False
                all_duplicate_ro = True
                saw_ro_call = False
                ro_names_in_step: set[str] = set()

                for idx_tc, tc in enumerate(resp.tool_calls):
                    if not self.arbiter.is_valid_epoch(expected_epoch):
                        final_status = "interrupted"
                        final_summary = "批执行中途收到打断，停止剩余原子步"
                        final_fail_code = "epoch_stale"
                        done = True
                        break
                    tc_args = tc.arguments if isinstance(tc.arguments, dict) else {}
                    if tc.name == "finish_subgoal":
                        all_duplicate_ro = False
                        final_status = str(tc_args.get("status", "succeeded"))
                        final_summary = str(tc_args.get("summary", "完成"))
                        fc = str(tc_args.get("failure_code", "")).strip()
                        final_fail_code = fc or None
                        msgs.append({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps({"status": "finished"}, ensure_ascii=False),
                        })
                        done = True
                        break

                    if aborted_mid_batch:
                        all_duplicate_ro = False
                        msgs.append({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps({"status": "skipped", "reason": "previous_step_failed"}, ensure_ascii=False),
                        })
                        continue

                    tool_obj = self.registry.get(tc.name)
                    if tc.name == "get_rgbd":
                        if get_rgbd_used_since_write:
                            suppress_ro_tools.add("get_rgbd")
                        get_rgbd_used_since_write = True
                        suppress_ro_tools.add("get_rgbd")
                    is_ro = tool_obj is not None and tool_obj.access_mode == "READ_ONLY" and tc.name != "get_rgbd"
                    ro_sig = ""
                    is_dup_ro = False
                    if is_ro:
                        saw_ro_call = True
                        ro_names_in_step.add(tc.name)
                        try:
                            ro_sig = f"{tc.name}:{json.dumps(tc_args, sort_keys=True, ensure_ascii=False)}"
                        except TypeError:
                            ro_sig = f"{tc.name}:{tc_args!r}"
                        is_dup_ro = ro_sig in seen_ro_signatures
                        seen_ro_signatures.add(ro_sig)
                        if not is_dup_ro:
                            all_duplicate_ro = False
                    else:
                        all_duplicate_ro = False

                    if is_dup_ro:
                        tool_payload = {
                            "status": "cached_duplicate",
                            "cached_result": dict(ro_cache.get(ro_sig, {})),
                            "warning": "DUPLICATE_CALL_BLOCKED: use previous result and proceed to next action!",
                        }
                        msgs.append({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(tool_payload, ensure_ascii=False),
                        })
                        continue

                    rec = await self.registry.execute(tc.name, tc_args, expected_epoch)
                    if is_ro and rec.status == "succeeded" and ro_sig:
                        ro_cache[ro_sig] = dict(rec.data)
                    if tool_obj is not None and tool_obj.access_mode == "WRITE":
                        had_write_step = True
                        step_had_write = True
                        seen_ro_signatures.clear()
                        ro_cache.clear()
                        suppress_ro_tools.clear()
                        get_rgbd_used_since_write = False
                    if rec.ghost_dropped:
                        final_status = "interrupted"
                        final_summary = "幽灵回调已隔离"
                        final_fail_code = "epoch_stale"
                        done = True
                        break

                    step_img = rec.data.get("image_path") or rec.data.get("wrist_image_path") or None
                    if step_img:
                        last_img = str(step_img)
                    step_vlm = _extract_separate_vlm_images(rec.data)
                    if step_vlm:
                        step_captured_imgs = step_vlm
                    win.record_step(tc.name, tc_args, rec.data, image_path=step_img)

                    msgs.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(rec.data, ensure_ascii=False),
                    })

                    if rec.status != "succeeded":
                        final_fail_code = rec.failure_code
                        aborted_mid_batch = True

                if done:
                    break

                # Attach fresh visual frame ONLY after physical writes or explicit get_rgbd (no wasteful re-grabs!)
                if step_idx < max_steps:
                    if step_had_write:
                        await asyncio.sleep(0.10)
                        await self.bb.refresh_once()
                        obs_rec = await self.registry.execute("get_rgbd", {"camera": camera_mode, "overlay_reach_mask": True}, expected_epoch)
                        if obs_rec.data.get("image_path"):
                            last_img = str(obs_rec.data["image_path"])
                            win.recent_image_paths.append(last_img)
                            if len(win.recent_image_paths) > 2:
                                win.recent_image_paths = win.recent_image_paths[-2:]
                            obs_vlm_imgs = _extract_separate_vlm_images(obs_rec.data) or [last_img]
                            msgs.append(build_multimodal_user_message(
                                f"物理动作已执行完毕（步 {step_idx}/{max_steps}）。当前状态：\n{self.bb.render_prompt_summary()}\n"
                                f"这是最新实拍画面（独立图，网格 0..1000），请检查效果；若目标已达成请调用 finish_subgoal。",
                                obs_vlm_imgs,
                            ))
                    elif step_captured_imgs:
                        msgs.append(build_multimodal_user_message(
                            f"这是你刚才请求的最新画面（步 {step_idx}/{max_steps}，独立图网格 0..1000），请基于画面继续，完成后调用 finish_subgoal。",
                            step_captured_imgs,
                        ))
                    elif saw_ro_call and all_duplicate_ro:
                        suppress_ro_tools.update(ro_names_in_step or {"pixel_to_3d", "get_world_snapshot"})
                        msgs.append({
                            "role": "user",
                            "content": "你刚刚重复调用了完全相同的只读查询（位置未变化）。已暂时屏蔽重复只读工具，请直接使用已有坐标执行下一步（如 remember_visual_object、move_base_relative、move_arm_eef）或调用 finish_subgoal 结束！",
                        })
                    else:
                        p = self.bb.pose
                        pose_str = (
                            f"floor={self.bb.floor_id}, x={float(p.get('x', 0.0)):.2f}, "
                            f"y={float(p.get('y', 0.0)):.2f}, yaw={math.degrees(float(p.get('yaw', 0.0))):.1f}°"
                        )
                        last_step_hint = "（只剩最后 1 步了，完成后请调用 finish_subgoal 汇总汇报！）" if step_idx == max_steps - 1 else ""
                        msgs.append({
                            "role": "user",
                            "content": (
                                f"已获取以上观测坐标（步 {step_idx}/{max_steps}）。当前位姿：{pose_str}。"
                                f"请直接基于坐标执行下一步动作（如 remember_visual_object、move_base_relative 靠拢/侧移对准、move_arm_eef 推/抓，或 finish_subgoal），不要重复相同像素查询！{last_step_hint}"
                            ),
                        })

            # Capture final verification frame f_k if not interrupted
            if final_status != "interrupted":
                if had_write_step:
                    await asyncio.sleep(0.10)
                    end_rec = await self.registry.execute("get_rgbd", {"camera": camera_mode, "overlay_reach_mask": True}, expected_epoch)
                    if end_rec.data.get("image_path"):
                        last_img = str(end_rec.data["image_path"])

            pose = self.bb.pose
            loc_hint = f"{self.bb.floor_id} ({pose.get('x', 0.0):.2f}, {pose.get('y', 0.0):.2f})"
            status_typed = final_status if final_status in ("succeeded", "failed", "interrupted", "partial", "unknown") else "partial"
            card = self.timeline.fold_active_event(
                status=status_typed,  # type: ignore[arg-type]
                summary=final_summary,
                failure_code=final_fail_code,
                location_hint=loc_hint,
                cycle_id=self.bb.cycle_id,
                final_image_path=last_img or None,
            )
            assert card is not None
            self._progress(f"[S1 已折叠] {card.status} ({card.elapsed_s:.1f}s, {steps_taken}步): {card.summary[:90]}")

            # Persist episode + update REA RouteMemory
            self.mem.record_episode(
                event_id=card.event_id,
                mission_id=mission_id,
                started_at=t_start,
                ended_at=time.time(),
                floor_id=self.bb.floor_id,
                robot_x=float(pose.get("x", 0.0)),
                robot_y=float(pose.get("y", 0.0)),
                intent=subgoal,
                tier_used="T0_RUA",
                status=card.status,
                failure_code=card.failure_code,
                summary=card.summary,
                key_image_path=last_img,
                raw_trace_path=card.raw_trace_path,
            )
            self.mem.update_route_stats(
                task_pattern=subgoal[:40],
                skill_name="system1_rua",
                tier="T0_RUA",
                succeeded=(card.status == "succeeded"),
                elapsed_s=card.elapsed_s,
            )
            episode_recorded = True
            return RUAResult(
                card=card,
                initial_image_path=init_img,
                final_image_path=last_img,
                steps_taken=steps_taken,
                total_llm_s=round(total_llm_s, 2),
            )
        except asyncio.CancelledError:
            final_status = "interrupted"
            final_summary = "视觉闭环任务被取消"
            final_fail_code = "interrupted"
            raise
        except Exception as exc:
            final_status = "failed"
            final_summary = f"视觉闭环异常: {exc!r}"
            final_fail_code = "hardware_fault"
            raise
        finally:
            if self.timeline.active_window is win:
                pose = self.bb.pose
                loc_hint = f"{self.bb.floor_id} ({pose.get('x', 0.0):.2f}, {pose.get('y', 0.0):.2f})"
                status_typed = final_status if final_status in ("succeeded", "failed", "interrupted", "partial", "unknown") else "interrupted"
                fallback_card = self.timeline.fold_active_event(
                    status=status_typed,  # type: ignore[arg-type]
                    summary=final_summary,
                    failure_code=final_fail_code,
                    location_hint=loc_hint,
                    cycle_id=self.bb.cycle_id,
                    final_image_path=last_img or None,
                )
                if fallback_card is not None and not episode_recorded:
                    try:
                        self.mem.record_episode(
                            event_id=fallback_card.event_id,
                            mission_id=mission_id,
                            started_at=t_start,
                            ended_at=time.time(),
                            floor_id=self.bb.floor_id,
                            robot_x=float(pose.get("x", 0.0)),
                            robot_y=float(pose.get("y", 0.0)),
                            intent=subgoal,
                            tier_used="T0_RUA",
                            status=fallback_card.status,
                            failure_code=fallback_card.failure_code,
                            summary=fallback_card.summary,
                            key_image_path=last_img,
                            raw_trace_path=fallback_card.raw_trace_path,
                        )
                    except Exception:
                        pass
