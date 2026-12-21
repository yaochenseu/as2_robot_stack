"""Event-Driven RUA StrollSupervisor (System 1 VLM + VENOM Appearance + Lease Handover).

Coordinates with real `follow_ant` (`follow_service.py` on :8090):
- Polls `GET /follow/rua/state` (trust_env=False) as RUA liveness heartbeat for CHECK_IN anti-preemption.
- Rate-limited, event-driven System 1 VLM adjudication (`deepseek-flash` thinking=disabled):
  1. `CHECK_IN` / `needs_decision` / persistent `pointing_active` / spoken user prompt -> `POST /follow/rua/intent`
  2. `reid_ambiguous` / multi-candidate swap risk -> VENOM `person_memory` + VLM -> `POST /follow/rua/owner_feedback`
  3. `LEAD_AHEAD` ~2.0 s forward lookahead -> detects closed glass door / gate / barrier / dead-end -> `"check_in"` + spoken alert
- Bidirectional `FOLLOW <-> NAV` motion lease handover via `/tmp/as2_motion_lease.json`
  (zero `(0,0,0)` UDP 9998 overwrite, zero `pkill`).
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

import cv2
import httpx
import numpy as np

from as2_mind.core.arbiter import ChannelArbiter, MotionLeaseFile
from as2_mind.core.blackboard import WorldStateBlackboard
from as2_mind.core.timeline import CanonicalTimeline
from as2_mind.memory.memory_epm import MemoryEPM
from as2_mind.providers.llm_client import (
    MultimodalLLMClient,
    _strip_dsml_markup,
    build_multimodal_user_message,
)

VALID_RUA_ACTIONS: tuple[str, ...] = (
    "lead_to",
    "lead_dir",
    "yield_pass",
    "check_in",
    "turn_back_find",
    "stop_wait",
)

STROLL_DECISION_SYSTEM_PROMPT = """你是 Unitree As2 四足机器狗的 System 1 伴随散步快决策裁判（RUA）。
你的任务是结合【头摄实拍画面】、【3D人体几何特征】、【VENOM人物外貌记忆】和【近期对话上下文】，
立即为机器狗底层伴随控制器选择唯一精准的语义动作。

严格动作集（只能从以下 6 个 action 中选 1 个，绝不能编造其它词）：
1. "lead_dir": 主人指向左/右/前、或身体朝向明确走廊方向准备出发，需填写 yaw_deg (base_link坐标系，0=正前，+左/-右) 和 dist_m (1.5~4.5)。
2. "lead_to": 明确指定前方目标坐标 (x, y, frame="base_link") 进行领跑（如岔路出口/靠边宽敞处）。
3. "yield_pass": 前方出现窄门/狭窄通道 (doorway_ahead=true 或通道宽 <1.35m)，指定穿过门后的安全坐标 (x, y, frame="base_link") 一口气穿门。
4. "stop_wait": 主人站在原地低头看手机 (posture_hint="looking_down")、抬手叫停、或无出发意图，保持原地对眼静止 (ttl_s=4.0~8.0)。
5. "check_in": 前方有潜在风险/需要向主人确认/靠边等候 (可填 pull_side="left"|"right")。
6. "turn_back_find": 主人丢失、不在视野内或明显折返/召唤，需转身寻回 (可填 hint_side="left"|"right")。

注意：
- 仅在看到真实明确指向动作 (`pointing_active=true` 或画面手臂平举/斜举指向) 时按指向角下发 `lead_dir`；若主人只是站着低头看手机 (`looking_down`)，务必下发 `stop_wait`，绝不误领跑！
- 若刚到达岔路口 (`junction_ahead=true` 或 `decision_reason` 含 `junction`)，根据主人手指方向/朝向或用户口头指示选择分支 `lead_dir`；若不明确，下发 `stop_wait` 并用简短中文 `spoken_reply` 询问主人往左还是往右。
- 严格只输出单个 JSON 对象，格式：
{"action":"...","yaw_deg":0.0,"dist_m":3.0,"x":2.5,"y":0.0,"speed":0.55,"ttl_s":6.0,"pull_side":"right","hint_side":"left","spoken_reply":"","reason":"一句话依据"}"""

STROLL_REID_SYSTEM_PROMPT = """你是 Unitree As2 的人物身份视觉核验器。
图中有多位行人候选，框上已标出 [ID=...] 与距离/相似度。
请对比【VENOM主人外貌记忆】与画面中各候选人的衣着颜色、背包、体态与位置，判断谁是真主人。
严格只输出单个 JSON 对象：
{"owner_track_id": 1, "reject_track_ids": [2], "confidence": 0.9, "appearance_desc": "简短中文衣着描述", "reason": "一句话依据"}"""

STROLL_LOOKAHEAD_SYSTEM_PROMPT = """你是 Unitree As2 领跑前瞻视觉安全哨兵。
机器狗正在前方领跑 (LEAD_AHEAD)，激光雷达可能看不清透明玻璃门、门禁闸机、细警戒线/围栏或前方封闭死胡同。
请查看头摄前方画面，判断是否在前方 ~4 米内存在需要立刻停下靠边提醒主人的障碍/死路（如关闭的玻璃门、门禁闸机、路障围栏、死胡同）。
注意：普通畅通走廊、开放门洞或远处正常行人不要误报。
严格只输出单个 JSON 对象：
{"hazard_detected": false, "hazard_type": "none|closed_glass_door|access_gate|barrier|dead_end", "confidence": 0.0, "pull_side": "right", "spoken_warning": "", "reason": "一句话"}"""


def _extract_json_obj(raw: str) -> dict[str, Any] | None:
    txt = _strip_dsml_markup(raw or "").strip()
    if not txt:
        return None
    s = txt.find("{")
    e = txt.rfind("}")
    if s < 0 or e <= s:
        return None
    try:
        parsed = json.loads(txt[s : e + 1])
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        v = float(val)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _safe_int(val: Any, default: int | None = None) -> int | None:
    if val is None or isinstance(val, bool):
        return default
    try:
        v = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    return int(val) if isinstance(val, int) else int(round(v))


def _extract_bbox_hsv_sig(img_bgr: np.ndarray, bbox_xyxy: list[float] | tuple[float, ...] | None) -> list[float] | None:
    """Compute 16-float normalized upper(8)+lower(8) Hue signature matching vision_person_node."""
    if bbox_xyxy is None or len(bbox_xyxy) < 4:
        return None
    h_img, w_img = img_bgr.shape[:2]
    coords: list[float] = []
    for v in bbox_xyxy[:4]:
        if v is None or isinstance(v, bool):
            return None
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(fv):
            return None
        coords.append(fv)
    x1, y1, x2, y2 = coords
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    if bw < 12.0 or bh < 24.0:
        return None
    ix1 = max(0, min(w_img - 1, int(round(x1 + 0.22 * bw))))
    ix2 = max(ix1 + 2, min(w_img, int(round(x1 + 0.78 * bw))))
    uy1 = max(0, min(h_img - 1, int(round(y1 + 0.18 * bh))))
    uy2 = max(uy1 + 2, min(h_img, int(round(y1 + 0.52 * bh))))
    ly1 = uy2
    ly2 = max(ly1 + 2, min(h_img, int(round(y1 + 0.82 * bh))))

    def _h8(crop: np.ndarray) -> list[float]:
        if crop.size == 0:
            return [0.0] * 8
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0], None, [8], [0, 180]).flatten().astype(np.float32)
        s = float(hist.sum())
        if s > 1e-6:
            hist /= s
        return [round(float(v), 4) for v in hist]

    return _h8(img_bgr[uy1:uy2, ix1:ix2]) + _h8(img_bgr[ly1:ly2, ix1:ix2])


class StrollSupervisor:
    """Event-driven RUA supervisor bridging `follow_ant` (:8090), System 1 VLM, VENOM & NAV lease."""

    def __init__(
        self,
        fast_llm: MultimodalLLMClient,
        bb: WorldStateBlackboard,
        arbiter: ChannelArbiter,
        timeline: CanonicalTimeline,
        mem: MemoryEPM,
        *,
        follow_base_url: str = "http://127.0.0.1:8090",
        lease_path: str | Path | None = None,
        capture_dir: str | Path = "/home/yzc/as2_mind/data/captures",
        speak_callback: Callable[[str], Awaitable[None]] | None = None,
        progress_callback: Callable[[str], None] | None = None,
        poll_interval_s: float = 0.45,
        decision_cooldown_s: float = 1.6,
        lookahead_interval_s: float = 2.0,
        reid_cooldown_s: float = 2.0,
        dual_frame_delay_s: float = 0.4,
    ) -> None:
        self.fast_llm = fast_llm
        self.bb = bb
        self.arbiter = arbiter
        self.timeline = timeline
        self.mem = mem
        self.follow_base_url = follow_base_url.rstrip("/")
        self.lease_file = MotionLeaseFile(lease_path)
        self.capture_dir = Path(capture_dir)
        self.capture_dir.mkdir(parents=True, exist_ok=True)
        self.speak_callback = speak_callback
        self.progress_callback = progress_callback

        self.poll_interval_s = max(0.15, float(poll_interval_s))
        self.decision_cooldown_s = max(0.4, float(decision_cooldown_s))
        self.lookahead_interval_s = max(0.5, float(lookahead_interval_s))
        self.reid_cooldown_s = max(0.5, float(reid_cooldown_s))
        self.dual_frame_delay_s = max(0.0, float(dual_frame_delay_s))

        self._http = httpx.AsyncClient(trust_env=False, timeout=5.0)
        self._active: bool = False
        self._paused_for_nav: bool = False
        self._stop = asyncio.Event()
        self._task: asyncio.Task[Any] | None = None
        self._nav_renew_task: asyncio.Task[Any] | None = None
        self._base_inv_id: str | None = None
        self._step_lock = asyncio.Lock()

        # Event-driven rate limiting & state edge tracking
        self._last_fsm_state: str = "IDLE"
        self._last_decision_reason: str = ""
        self._last_decision_t: float = -1e9
        self._last_lookahead_t: float = -1e9
        self._last_reid_t: float = -1e9
        self._last_pointing_sig: tuple[int, int] | None = None
        self._pointing_first_seen: dict[int, float] = {}
        self._last_spoken_t: float = -1e9
        self._last_spoken_text: str = ""
        self._pending_user_prompt: str = ""
        self._last_rua_state: dict[str, Any] = {}
        self._last_confirmed_owner_tid: int | None = None
        self._intent_history: list[dict[str, Any]] = []
        self._feedback_history: list[dict[str, Any]] = []
        self._lookahead_alerts: list[dict[str, Any]] = []

    @property
    def active(self) -> bool:
        return self._active

    @property
    def paused_for_nav(self) -> bool:
        return self._paused_for_nav

    @property
    def last_rua_state(self) -> dict[str, Any]:
        return dict(self._last_rua_state)

    @property
    def intent_history(self) -> list[dict[str, Any]]:
        return list(self._intent_history)

    @property
    def feedback_history(self) -> list[dict[str, Any]]:
        return list(self._feedback_history)

    @property
    def lookahead_alerts(self) -> list[dict[str, Any]]:
        return list(self._lookahead_alerts)

    def _progress(self, msg: str) -> None:
        if self.progress_callback:
            try:
                self.progress_callback(msg)
            except Exception:
                pass

    async def _say(self, text: str, *, min_gap_s: float = 2.0) -> None:
        clean = str(text or "").strip()
        if not clean:
            return
        now = time.monotonic()
        if clean == self._last_spoken_text and (now - self._last_spoken_t) < max(4.0, min_gap_s):
            return
        if (now - self._last_spoken_t) < min_gap_s:
            return
        self._last_spoken_t = now
        self._last_spoken_text = clean
        self.timeline.append("assistant_reply", clean, epoch=self.arbiter.epoch, speaker="robot")
        if self.speak_callback:
            try:
                await self.speak_callback(clean)
            except Exception:
                pass

    def submit_user_prompt(self, text: str) -> None:
        """Queue a spoken/text stroll hint (e.g. '往左走' / '等我一下') for next fast VLM decision."""
        clean = str(text or "").strip()
        if clean:
            self._pending_user_prompt = clean

    async def close(self) -> None:
        await self.stop_stroll(release_lease=False)
        await self._http.aclose()

    def _is_adjudication_valid(self, entry_epoch: int) -> bool:
        if not self.arbiter.is_valid_epoch(entry_epoch):
            return False
        if self.arbiter.estopped:
            return False
        if not self._active or self._paused_for_nav:
            return False
        if self.lease_file.current_owner() == "NAV":
            return False
        return True

    async def _on_base_channel_preempted(self) -> None:
        """ChannelArbiter stop_callback invoked BEFORE a competing `base` tool (e.g. navigate_to) runs."""
        if self.arbiter.estopped:
            await self.stop_stroll(release_lease=True)
            return
        await self.preempt_for_nav(reason="arbiter_base_preempt")

    async def start_stroll(
        self,
        *,
        dry_run: bool = False,
        max_vx: float | None = None,
        preferred_side: str | int | None = None,
        control_mode: str = "leash_lead",
        expected_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Acquire FOLLOW lease (releasing stale NAV), start follow_service, and launch monitor."""
        ep = self.arbiter.epoch if expected_epoch is None else expected_epoch
        if self.arbiter.estopped:
            return {"status": "failed", "failure_code": "safety_lock", "detail": "estopped"}

        # Cancel NAV lease renewal if any & release NAV lease cleanly before starting FOLLOW
        if self._nav_renew_task is not None and not self._nav_renew_task.done():
            self._nav_renew_task.cancel()
            await asyncio.gather(self._nav_renew_task, return_exceptions=True)
            self._nav_renew_task = None

        cur_lease = self.lease_file.current_owner()
        if cur_lease == "NAV":
            self.lease_file.release("NAV", reason="handover_nav_to_follow")

        # Acquire arbiter `base` channel with preempt callback so NAV tools cleanly preempt stroll
        inv_id, err = await self.arbiter.acquire_channels(
            ["base"],
            owner="stroll_follow",
            expected_epoch=ep,
            stop_callback=self._on_base_channel_preempted,
            preempt=True,
        )
        if err is not None or inv_id is None:
            return {"status": "failed", "failure_code": err or "channel_busy"}
        self._base_inv_id = inv_id

        # Ensure /tmp/as2_motion_lease.json reflects FOLLOW ownership
        self.lease_file.acquire("FOLLOW", ttl_s=15.0, force=True, reason="stroll_supervisor_start")

        cfg_body: dict[str, Any] = {"control_mode": control_mode, "dry_run": bool(dry_run)}
        if max_vx is not None:
            cfg_body["max_vx"] = float(max_vx)
        if preferred_side is not None:
            if isinstance(preferred_side, str):
                cfg_body["preferred_side"] = -1 if preferred_side.strip().lower() in ("right", "r", "-1") else 1
            else:
                cfg_body["preferred_side"] = int(preferred_side)

        try:
            await self._http.post(f"{self.follow_base_url}/follow/config", json=cfg_body)
        except Exception:
            pass

        start_body: dict[str, Any] = {"dry_run": bool(dry_run)}
        if max_vx is not None:
            start_body["max_vx"] = float(max_vx)
        if preferred_side is not None:
            start_body["preferred_side"] = cfg_body["preferred_side"]

        try:
            r = await self._http.post(f"{self.follow_base_url}/follow/start", json=start_body)
            resp_json = r.json() if r.content else {}
            if r.status_code >= 400:
                await self.arbiter.release_channels(["base"], inv_id)
                self._base_inv_id = None
                return {"status": "failed", "failure_code": "follow_start_rejected", "detail": resp_json}
        except Exception as exc:
            await self.arbiter.release_channels(["base"], inv_id)
            self._base_inv_id = None
            return {"status": "failed", "failure_code": "hardware_fault", "detail": repr(exc)}

        self._paused_for_nav = False
        self._active = True
        self._stop.clear()
        self._last_fsm_state = "CHECK_IN"
        self._last_decision_reason = ""
        self._last_lookahead_t = time.monotonic()
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._monitor_loop(), name="stroll-supervisor")
        self._progress("[StrollSupervisor] 伴随散步监督已启动 (FOLLOW)")
        return {"status": "succeeded", "active": True, "lease_owner": self.lease_file.current_owner()}

    async def stop_stroll(self, *, release_lease: bool = True) -> dict[str, Any]:
        """Stop StrollSupervisor cleanly (never emits UDP 9998 zero-vel if NAV lease holds)."""
        self._active = False
        self._paused_for_nav = False
        self._stop.set()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        self._task = None

        if self._nav_renew_task is not None and not self._nav_renew_task.done():
            self._nav_renew_task.cancel()
            await asyncio.gather(self._nav_renew_task, return_exceptions=True)
        self._nav_renew_task = None

        if self._base_inv_id is not None:
            await self.arbiter.release_channels(["base"], self._base_inv_id)
            self._base_inv_id = None

        # Only call /follow/stop if NAV is NOT holding the motion lease (to avoid zero-vel overwrite!)
        if self.lease_file.current_owner() != "NAV":
            try:
                await self._http.post(f"{self.follow_base_url}/follow/stop", json={}, timeout=0.5)
            except Exception:
                pass
            if release_lease:
                self.lease_file.release("FOLLOW", reason="stroll_stopped")
        self.bb.follow_state = {**self.bb.follow_state, "active": False}
        return {"status": "succeeded", "active": False}

    async def preempt_for_nav(self, reason: str = "nav_interrupt") -> dict[str, Any]:
        """Handover FOLLOW -> NAV cleanly: write NAV lease atomically BEFORE follow_ant yields."""
        if self.arbiter.estopped:
            await self.stop_stroll(release_lease=True)
            return {
                "status": "stopped_on_estop",
                "was_active": False,
                "lease_owner": self.lease_file.current_owner(),
            }
        was_active = self._active
        self._active = False
        self._paused_for_nav = True
        self._stop.set()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        self._task = None

        # Atomically write NAV lease first! follow_ant immediately yields UDP 9998 with zero (0,0,0) packets.
        self.lease_file.acquire("NAV", ttl_s=15.0, force=True, reason=reason)
        if self._base_inv_id is not None:
            await self.arbiter.release_channels(["base"], self._base_inv_id)
            self._base_inv_id = None

        self.bb.follow_state = {**self.bb.follow_state, "active": False, "yielded_to_nav": True}

        if self._nav_renew_task is None or self._nav_renew_task.done():
            self._nav_renew_task = asyncio.create_task(self._nav_lease_renew_loop(), name="stroll-nav-lease")

        self._progress(f"[StrollSupervisor] FOLLOW -> NAV 租约已让渡 ({reason})")
        return {"status": "succeeded", "was_active": was_active, "lease_owner": "NAV"}

    async def _nav_lease_renew_loop(self) -> None:
        """Keep NAV lease alive while navigation/alignment is running."""
        try:
            while self._paused_for_nav and not self.arbiter.estopped:
                await asyncio.sleep(1.0)
                if not self._paused_for_nav:
                    break
                cur = self.lease_file.current_owner()
                if cur in (None, "NAV"):
                    self.lease_file.acquire("NAV", ttl_s=15.0, force=True, reason="nav_active_renew")
                else:
                    break
        except asyncio.CancelledError:
            return

    async def on_nav_finished(self, *, auto_resume: bool = False) -> dict[str, Any]:
        """Release NAV lease after navigation/alignment completes, optionally resuming stroll."""
        if self._nav_renew_task is not None and not self._nav_renew_task.done():
            self._nav_renew_task.cancel()
            await asyncio.gather(self._nav_renew_task, return_exceptions=True)
        self._nav_renew_task = None
        if self.lease_file.current_owner() == "NAV":
            self.lease_file.release("NAV", reason="nav_finished")
        if auto_resume and self._paused_for_nav:
            return await self.resume_stroll()
        self._paused_for_nav = False
        return {"status": "succeeded", "lease_owner": self.lease_file.current_owner()}

    async def resume_stroll(self, *, dry_run: bool = False) -> dict[str, Any]:
        """Bidirectional handover NAV -> FOLLOW."""
        if self._nav_renew_task is not None and not self._nav_renew_task.done():
            self._nav_renew_task.cancel()
            await asyncio.gather(self._nav_renew_task, return_exceptions=True)
        self._nav_renew_task = None
        if self.lease_file.current_owner() == "NAV":
            self.lease_file.release("NAV", reason="handover_nav_to_follow")
        self._paused_for_nav = False
        return await self.start_stroll(dry_run=dry_run)

    async def _monitor_loop(self) -> None:
        try:
            while self._active and not self._stop.is_set():
                try:
                    await self.step_once()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self._progress(f"[StrollSupervisor] poll/step warn: {exc!r}")
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=self.poll_interval_s)
                    break
                except asyncio.TimeoutError:
                    continue
        except asyncio.CancelledError:
            return

    async def _fetch_rua_state(self) -> dict[str, Any] | None:
        try:
            r = await self._http.get(f"{self.follow_base_url}/follow/rua/state")
            if r.status_code == 200:
                data = r.json()
                if isinstance(data, dict):
                    return data
        except Exception:
            return None
        return None

    async def _fetch_frame_bgr(self) -> tuple[np.ndarray | None, dict[str, Any]]:
        try:
            r = await self._http.get(f"{self.follow_base_url}/follow/rua/frame.jpg")
            if r.status_code != 200 or not r.content:
                return None, {"status": r.status_code}
            arr = np.frombuffer(r.content, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            meta: dict[str, Any] = {}
            hdr_intr = r.headers.get("X-Camera-Intrinsics")
            if hdr_intr:
                try:
                    meta = json.loads(hdr_intr)
                except Exception:
                    pass
            return bgr, meta
        except Exception as exc:
            return None, {"error": repr(exc)}

    def _annotate_candidates_image(
        self,
        bgr: np.ndarray,
        candidates: list[dict[str, Any]],
        tag: str,
    ) -> Path:
        vis = bgr.copy()
        for c in candidates:
            bbox = c.get("bbox_xyxy")
            tid = c.get("track_id")
            is_own = bool(c.get("is_owner", False))
            color = (40, 220, 80) if is_own else (40, 140, 255)
            label = f"ID={tid}{'*' if is_own else ''} d={c.get('dist_m', '?')}m {c.get('posture_hint', '')}"
            if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                x1, y1, x2, y2 = [int(round(_safe_float(v, 0.0))) for v in bbox]
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                cv2.putText(vis, label, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2)
            if c.get("pointing_active") and c.get("pointing_yaw_base_deg") is not None:
                pyaw = _safe_float(c.get("pointing_yaw_base_deg"), 0.0)
                cv2.putText(
                    vis,
                    f"POINT yaw={pyaw:+.0f}deg",
                    (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (0, 240, 255),
                    2,
                )
        out_path = self.capture_dir / f"rua_{tag}_{int(time.time() * 1000)}.jpg"
        cv2.imwrite(str(out_path), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        return out_path

    def _sync_blackboard_follow(self, st: dict[str, Any]) -> None:
        owner_in_base = (st.get("owner") or {}).get("in_base")
        leash = st.get("leash") or {}
        self.bb.follow_state = {
            **self.bb.follow_state,
            "active": bool(st.get("active", False)),
            "yielded_to_nav": bool(st.get("yielded_to_nav", False)),
            "fsm_state": st.get("state"),
            "uwb_dist_m": leash.get("dist_m"),
            "owner_xy": (
                [owner_in_base.get("x"), owner_in_base.get("y")]
                if isinstance(owner_in_base, dict)
                else self.bb.follow_state.get("owner_xy")
            ),
            "rua_state": st,
        }

    def _update_pointing_tracking(self, candidates: list[dict[str, Any]], now: float) -> dict[str, Any] | None:
        active_tids: set[int] = set()
        persistent_ptr: dict[str, Any] | None = None
        for c in candidates:
            tid = _safe_int(c.get("track_id"), None)
            yaw = _safe_float(c.get("pointing_yaw_base_deg"), float("nan"))
            if tid is None:
                continue
            if bool(c.get("pointing_active", False)) and math.isfinite(yaw):
                active_tids.add(tid)
                t0 = self._pointing_first_seen.setdefault(tid, now)
                if (now - t0) >= 0.30 and (c.get("is_owner") or len(candidates) == 1):
                    persistent_ptr = c
        for tid in [k for k in self._pointing_first_seen if k not in active_tids]:
            del self._pointing_first_seen[tid]
        return persistent_ptr

    def _should_run_reid(self, st: dict[str, Any], now: float) -> bool:
        if (now - self._last_reid_t) < self.reid_cooldown_s:
            return False
        candidates = st.get("candidates") or []
        if len(candidates) < 2:
            # Even with 1 candidate, if owner is locked & verified we don't need Re-ID VLM
            return False
        owner = st.get("owner") or {}
        if not owner.get("locked"):
            return True
        owner_cand = next((c for c in candidates if c.get("is_owner")), None)
        if owner_cand is None:
            return True
        if self._last_confirmed_owner_tid is not None and _safe_int(owner_cand.get("track_id"), -1) != self._last_confirmed_owner_tid:
            return True
        # Check if any non-owner candidate has high HSV similarity or closer UWB distance than current owner
        leash_d = (st.get("leash") or {}).get("dist_m")
        owner_sim = _safe_float(owner_cand.get("hsv_sim", owner_cand.get("reid_score", 0.0)), 0.0)
        if owner_sim < 0.50:
            return True
        for c in candidates:
            if c.get("is_owner"):
                continue
            csim = _safe_float(c.get("hsv_sim", c.get("reid_score", 0.0)), 0.0)
            if csim >= max(0.55, owner_sim - 0.08):
                return True
            if isinstance(leash_d, (int, float)) and isinstance(owner_cand.get("dist_m"), (int, float)) and isinstance(c.get("dist_m"), (int, float)):
                ld = _safe_float(leash_d, 0.0)
                if abs(_safe_float(c["dist_m"], 0.0) - ld) + 0.25 < abs(_safe_float(owner_cand["dist_m"], 0.0) - ld):
                    return True
        return False

    def _should_run_decision(self, st: dict[str, Any], persistent_ptr: dict[str, Any] | None, now: float) -> bool:
        if self._pending_user_prompt:
            return True
        fsm = str(st.get("state", "IDLE"))
        needs_dec = bool(st.get("needs_decision", False))
        dec_reason = str(st.get("decision_reason", ""))
        active_act = st.get("active_intent_action")

        if persistent_ptr is not None:
            ptr_yaw = int(round(_safe_float(persistent_ptr.get("pointing_yaw_base_deg"), 0.0) / 15.0))
            ptr_sig = (_safe_int(persistent_ptr.get("track_id"), -1) or -1, ptr_yaw)
            if active_act != "lead_dir" or ptr_sig != self._last_pointing_sig:
                if (now - self._last_decision_t) >= 1.0:
                    return True

        if needs_dec:
            entered_checkin = (fsm == "CHECK_IN" and self._last_fsm_state != "CHECK_IN")
            new_reason = (dec_reason != self._last_decision_reason)
            if entered_checkin or new_reason or (now - self._last_decision_t) >= self.decision_cooldown_s:
                return True
        return False

    def _should_run_lookahead(self, st: dict[str, Any], now: float) -> bool:
        if str(st.get("state", "")) != "LEAD_AHEAD":
            return False
        return (now - self._last_lookahead_t) >= self.lookahead_interval_s

    async def step_once(self, *, now: float | None = None) -> dict[str, Any]:
        """Execute one event-driven RUA poll + adjudication tick."""
        async with self._step_lock:
            t_now = time.monotonic() if now is None else float(now)
            if self.lease_file.current_owner() == "NAV":
                return {"status": "yielded_to_nav"}

            st = await self._fetch_rua_state()
            if st is None:
                return {"status": "follow_offline"}
            self._last_rua_state = st
            self._sync_blackboard_follow(st)

            if not st.get("active", False) or st.get("yielded_to_nav", False) or st.get("estopped", False):
                self._last_fsm_state = str(st.get("state", "IDLE"))
                return {"status": "inactive", "state": self._last_fsm_state}

            candidates = list(st.get("candidates") or [])
            persistent_ptr = self._update_pointing_tracking(candidates, t_now)
            events: list[str] = []

            # 1. Re-ID disambiguation / owner_feedback
            if self._should_run_reid(st, t_now):
                self._last_reid_t = t_now
                reid_res = await self._run_reid_adjudication(st, candidates)
                events.append(f"reid:{reid_res.get('status')}")
                if (
                    reid_res.get("status") == "suppressed_stale"
                    or self.arbiter.estopped
                    or not self._active
                    or self._paused_for_nav
                ):
                    return {"status": "suppressed_stale", "state": str(st.get("state", "IDLE")), "events": events}
                # Refresh state after owner_feedback
                st2 = await self._fetch_rua_state()
                if st2 is not None:
                    st = st2
                    self._last_rua_state = st
                    self._sync_blackboard_follow(st)
                    candidates = list(st.get("candidates") or [])

            # 2. Salient decision (CHECK_IN / needs_decision / pointing_active / user prompt)
            if self._should_run_decision(st, persistent_ptr, t_now):
                self._last_decision_t = t_now
                self._last_decision_reason = str(st.get("decision_reason", ""))
                if persistent_ptr is not None and persistent_ptr.get("pointing_yaw_base_deg") is not None:
                    self._last_pointing_sig = (
                        _safe_int(persistent_ptr.get("track_id"), -1) or -1,
                        int(round(_safe_float(persistent_ptr.get("pointing_yaw_base_deg"), 0.0) / 15.0)),
                    )
                dec_res = await self._run_decision_adjudication(st, candidates, persistent_ptr)
                events.append(f"decision:{dec_res.get('action', dec_res.get('status'))}")

            # 3. LEAD_AHEAD ~2s forward path lookahead for LiDAR-blind hazards
            elif self._should_run_lookahead(st, t_now):
                self._last_lookahead_t = t_now
                la_res = await self._run_lead_ahead_lookahead(st)
                events.append(f"lookahead:{la_res.get('hazard_detected', False)}")

            self._last_fsm_state = str(st.get("state", "IDLE"))
            return {"status": "ok", "state": self._last_fsm_state, "events": events}

    async def _run_reid_adjudication(
        self,
        st: dict[str, Any],
        candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        entry_epoch = self.arbiter.epoch
        bgr, _ = await self._fetch_frame_bgr()
        if not self._is_adjudication_valid(entry_epoch):
            return {"status": "suppressed_stale"}
        owner_mem = self.mem.get_owner_appearance("owner")
        cand_summaries: list[dict[str, Any]] = []
        cand_sigs: dict[int, list[float] | None] = {}
        for c in candidates:
            tid = _safe_int(c.get("track_id"), -1)
            sig = _extract_bbox_hsv_sig(bgr, c.get("bbox_xyxy")) if bgr is not None else None
            cand_sigs[tid] = sig
            venom_score = self.mem.score_candidate_appearance(sig, track_id=tid, person_id="owner")
            cand_summaries.append(
                {
                    "track_id": tid,
                    "dist_m": c.get("dist_m"),
                    "bearing_deg": c.get("bearing_deg"),
                    "is_owner_curr": c.get("is_owner"),
                    "hsv_sim": c.get("hsv_sim"),
                    "venom_appearance_score": venom_score,
                    "posture_hint": c.get("posture_hint"),
                }
            )

        img_paths: list[Path] = []
        if bgr is not None:
            img_paths.append(self._annotate_candidates_image(bgr, candidates, "reid"))

        owner_desc = (
            f"已验证={bool(owner_mem.get('verified'))}, 外貌={owner_mem.get('appearance', '未知')}, "
            f"历史track_ids={(owner_mem.get('metadata') or {}).get('track_id_history', [])}"
            if owner_mem
            else "暂无已记录主人外貌（结合UWB距离与清晰主视角辨认）"
        )
        leash = st.get("leash") or {}
        prompt = (
            f"【VENOM主人外貌记忆】{owner_desc}\n"
            f"【UWB绳距】dist_m={leash.get('dist_m')} (注意：UWB角度不可信，仅距离可信)\n"
            f"【候选行人】{json.dumps(cand_summaries, ensure_ascii=False)}\n"
            f"请选出真主人 track_id 及应拒绝的路人 reject_track_ids。"
        )

        chosen_tid: int | None = None
        reject_tids: list[int] = []
        reason = "venom_reid"
        app_desc = ""
        conf = 0.75

        try:
            resp = await self.fast_llm.chat(
                [
                    {"role": "system", "content": STROLL_REID_SYSTEM_PROMPT},
                    build_multimodal_user_message(prompt, img_paths or None),
                ],
                max_tokens=260,
            )
            parsed = _extract_json_obj(resp.content)
            if parsed and parsed.get("owner_track_id") is not None:
                parsed_tid = _safe_int(parsed.get("owner_track_id"), None)
                if parsed_tid is not None:
                    chosen_tid = parsed_tid
                    reject_tids = [
                        rtid
                        for x in (parsed.get("reject_track_ids") or [])
                        if (rtid := _safe_int(x, None)) is not None and rtid != chosen_tid
                    ]
                conf = max(0.0, min(1.0, _safe_float(parsed.get("confidence", 0.85), 0.85)))
                app_desc = str(parsed.get("appearance_desc", "")).strip()
                reason = str(parsed.get("reason", "vlm_reid")).strip() or "vlm_reid"
        except Exception as exc:
            reason = f"vlm_reid_err:{exc!r}"

        if not self._is_adjudication_valid(entry_epoch):
            return {"status": "suppressed_stale"}

        valid_tids = {tid for c in candidates if (tid := _safe_int(c.get("track_id"), -1)) is not None}
        if chosen_tid not in valid_tids:
            # Deterministic VENOM + UWB-distance fallback
            leash_d = leash.get("dist_m")
            def _score_fn(item: dict[str, Any]) -> float:
                sc = _safe_float(item.get("venom_appearance_score", 0.5), 0.5)
                if isinstance(leash_d, (int, float)) and isinstance(item.get("dist_m"), (int, float)):
                    sc -= 0.15 * abs(_safe_float(item["dist_m"], 0.0) - _safe_float(leash_d, 0.0))
                return sc
            best = max(cand_summaries, key=_score_fn) if cand_summaries else None
            if best is not None:
                chosen_tid = _safe_int(best.get("track_id"), None)
                reject_tids = [
                    tid
                    for c in cand_summaries
                    if (tid := _safe_int(c.get("track_id"), None)) is not None and tid != chosen_tid
                ]

        if chosen_tid is None:
            return {"status": "skipped", "reason": "no_candidates"}

        if not self._is_adjudication_valid(entry_epoch):
            return {"status": "suppressed_stale"}

        sig_chosen = cand_sigs.get(chosen_tid)
        for rtid in reject_tids:
            fb_rej = {"track_id": rtid, "action": "reject", "reason": f"distractor:{reason}", "reject_ttl_s": 8.0}
            try:
                await self._http.post(f"{self.follow_base_url}/follow/rua/owner_feedback", json=fb_rej)
                self._feedback_history.append(fb_rej)
            except Exception:
                pass

        fb_conf: dict[str, Any] = {"track_id": chosen_tid, "action": "confirm", "reason": reason}
        if sig_chosen is not None:
            fb_conf["appearance_hint"] = {"sig": sig_chosen}
        try:
            await self._http.post(f"{self.follow_base_url}/follow/rua/owner_feedback", json=fb_conf)
            self._feedback_history.append(fb_conf)
            self._last_confirmed_owner_tid = chosen_tid
        except Exception:
            pass

        chosen_cand = next((c for c in candidates if _safe_int(c.get("track_id"), -1) == chosen_tid), None)
        xw = _safe_float(chosen_cand["x_world"], float("nan")) if chosen_cand and chosen_cand.get("x_world") is not None else None
        yw = _safe_float(chosen_cand["y_world"], float("nan")) if chosen_cand and chosen_cand.get("y_world") is not None else None
        self.mem.upsert_owner_appearance(
            person_id="owner",
            name="主人",
            appearance=app_desc,
            hsv_sig=sig_chosen,
            track_id=chosen_tid,
            confidence=conf,
            verified=(conf >= 0.78),
            floor_id=self.bb.floor_id,
            x=xw if xw is not None and math.isfinite(xw) else None,
            y=yw if yw is not None and math.isfinite(yw) else None,
            notes=f"confirmed_by_reid:{reason[:40]}",
        )
        self._progress(f"[StrollSupervisor] Re-ID 确认真主人 ID={chosen_tid} (拒绝={reject_tids})")
        return {"status": "confirmed", "owner_track_id": chosen_tid, "rejected": reject_tids}

    async def _run_decision_adjudication(
        self,
        st: dict[str, Any],
        candidates: list[dict[str, Any]],
        persistent_ptr: dict[str, Any] | None,
    ) -> dict[str, Any]:
        entry_epoch = self.arbiter.epoch
        user_prompt = self._pending_user_prompt
        self._pending_user_prompt = ""

        bgr1, _ = await self._fetch_frame_bgr()
        if not self._is_adjudication_valid(entry_epoch):
            return {"status": "suppressed_stale"}
        img_paths: list[Path] = []
        if bgr1 is not None:
            img_paths.append(self._annotate_candidates_image(bgr1, candidates, "dec1"))

        # Optional 0.4 s dual-frame when posture is ambiguous (not clearly pointing or looking down)
        primary_cand = persistent_ptr or next((c for c in candidates if c.get("is_owner")), None) or (candidates[0] if candidates else None)
        need_dual = (
            self.dual_frame_delay_s > 0.0
            and not user_prompt
            and primary_cand is not None
            and not bool(primary_cand.get("pointing_active"))
            and str(primary_cand.get("posture_hint", "")) not in ("looking_down", "pointing_left", "pointing_right", "pointing_forward")
        )
        if need_dual:
            await asyncio.sleep(self.dual_frame_delay_s)
            if not self._is_adjudication_valid(entry_epoch):
                return {"status": "suppressed_stale"}
            bgr2, _ = await self._fetch_frame_bgr()
            if not self._is_adjudication_valid(entry_epoch):
                return {"status": "suppressed_stale"}
            if bgr2 is not None:
                img_paths.append(self._annotate_candidates_image(bgr2, candidates, "dec2"))

        geom_summary = [
            {
                "track_id": c.get("track_id"),
                "is_owner": c.get("is_owner"),
                "dist_m": c.get("dist_m"),
                "bearing_deg": c.get("bearing_deg"),
                "torso_yaw_base_deg": c.get("torso_yaw_base_deg"),
                "pointing_active": c.get("pointing_active"),
                "pointing_yaw_base_deg": c.get("pointing_yaw_base_deg"),
                "vel_xy": c.get("vel_xy"),
                "posture_hint": c.get("posture_hint"),
            }
            for c in candidates
        ]
        owner_mem = self.mem.get_owner_appearance("owner")
        owner_desc = owner_mem.get("appearance", "") if owner_mem else ""
        recent_ctx = self.timeline.render_trunk_text(limit=6)
        corridor = st.get("corridor") or {}
        leash = st.get("leash") or {}

        prompt = (
            f"【当前伴随状态】state={st.get('state')}, needs_decision={st.get('needs_decision')}, "
            f"decision_reason={st.get('decision_reason')}\n"
            f"【绳距与通道】leash={json.dumps(leash, ensure_ascii=False)}, corridor={json.dumps(corridor, ensure_ascii=False)}\n"
            f"【3D人体几何特征】{json.dumps(geom_summary, ensure_ascii=False)}\n"
            f"【VENOM主人记忆】{owner_desc or '无'}\n"
            f"【近期对话】{recent_ctx}\n"
            f"【主人刚刚口头指示】{user_prompt or '(无)'}\n"
            f"请严格从 {VALID_RUA_ACTIONS} 选择最合理的 action 并输出 JSON。"
        )

        parsed: dict[str, Any] | None = None
        try:
            resp = await self.fast_llm.chat(
                [
                    {"role": "system", "content": STROLL_DECISION_SYSTEM_PROMPT},
                    build_multimodal_user_message(prompt, img_paths or None),
                ],
                max_tokens=320,
            )
            parsed = _extract_json_obj(resp.content)
        except Exception as exc:
            self._progress(f"[StrollSupervisor] fast_llm decision warn: {exc!r}")

        action = str((parsed or {}).get("action", "")).strip().lower()
        if not self._is_adjudication_valid(entry_epoch):
            return {"status": "suppressed_stale", "action": action}
        if action not in VALID_RUA_ACTIONS:
            return {"status": "invalid_or_empty_vlm", "raw": parsed}

        intent_payload: dict[str, Any] = {
            "action": action,
            "frame": "base_link",
            "source": "stroll_supervisor_s1",
        }
        if parsed and parsed.get("ttl_s") is not None:
            ttl_val = _safe_float(parsed.get("ttl_s"), float("nan"))
            if math.isfinite(ttl_val):
                intent_payload["ttl_s"] = max(1.0, min(20.0, ttl_val))
        if parsed and parsed.get("speed") is not None:
            spd_val = _safe_float(parsed.get("speed"), float("nan"))
            if math.isfinite(spd_val):
                intent_payload["speed"] = max(0.15, min(0.85, spd_val))

        if action == "lead_dir":
            yaw_raw = (parsed or {}).get("yaw_deg")
            yaw_fallback = (
                _safe_float(persistent_ptr.get("pointing_yaw_base_deg"), 0.0)
                if persistent_ptr is not None
                else 0.0
            )
            yaw_val = _safe_float(yaw_raw, yaw_fallback) if yaw_raw is not None else yaw_fallback
            intent_payload["yaw_deg"] = max(-180.0, min(180.0, yaw_val))
            dist_val = _safe_float((parsed or {}).get("dist_m", 3.0), 3.0)
            intent_payload["dist_m"] = max(1.0, min(5.0, dist_val))
        elif action in ("lead_to", "yield_pass"):
            front_m = _safe_float(corridor.get("front_free_m", 3.0), 3.0)
            default_x = max(1.5, min(3.8, front_m - 0.3)) if action == "lead_to" else 3.2
            px_val = _safe_float((parsed or {}).get("x"), float("nan"))
            py_val = _safe_float((parsed or {}).get("y"), float("nan"))
            if not math.isfinite(px_val):
                px_val = default_x
            if not math.isfinite(py_val):
                py_val = 0.0
            intent_payload["x"] = px_val
            intent_payload["y"] = py_val
        elif action == "check_in":
            pull_side = str((parsed or {}).get("pull_side", "right")).strip().lower()
            intent_payload["pull_side"] = "left" if pull_side == "left" else "right"
            if parsed and parsed.get("reason"):
                intent_payload["reason"] = str(parsed["reason"])[:60]
        elif action == "turn_back_find":
            hint_side = str((parsed or {}).get("hint_side", "left")).strip().lower()
            intent_payload["hint_side"] = "right" if hint_side == "right" else "left"

        if not self._is_adjudication_valid(entry_epoch):
            return {"status": "suppressed_stale", "action": action}

        try:
            r = await self._http.post(f"{self.follow_base_url}/follow/rua/intent", json=intent_payload)
            res_data = r.json() if r.content else {}
            if r.status_code == 200:
                self._intent_history.append(intent_payload)
                self._progress(f"[StrollSupervisor] 下发 RUA 意图: {intent_payload}")
                spoken = str((parsed or {}).get("spoken_reply", "")).strip()
                if spoken and self._is_adjudication_valid(entry_epoch):
                    await self._say(spoken, min_gap_s=2.5)
                # Update owner appearance in VENOM if verified owner is visible with bbox
                if bgr1 is not None and primary_cand is not None:
                    sig = _extract_bbox_hsv_sig(bgr1, primary_cand.get("bbox_xyxy"))
                    if sig is not None:
                        px_w = _safe_float(primary_cand.get("x_world"), float("nan"))
                        py_w = _safe_float(primary_cand.get("y_world"), float("nan"))
                        self.mem.upsert_owner_appearance(
                            person_id="owner",
                            name="主人",
                            hsv_sig=sig,
                            track_id=_safe_int(primary_cand.get("track_id"), 0) or 0,
                            confidence=0.80,
                            verified=bool(primary_cand.get("is_owner")),
                            floor_id=self.bb.floor_id,
                            x=px_w if math.isfinite(px_w) else None,
                            y=py_w if math.isfinite(py_w) else None,
                        )
                return {"status": "submitted", "action": action, "response": res_data}
            return {"status": "rejected", "action": action, "http_code": r.status_code, "detail": res_data}
        except Exception as exc:
            return {"status": "http_error", "action": action, "detail": repr(exc)}

    async def _run_lead_ahead_lookahead(self, st: dict[str, Any]) -> dict[str, Any]:
        entry_epoch = self.arbiter.epoch
        bgr, _ = await self._fetch_frame_bgr()
        if not self._is_adjudication_valid(entry_epoch):
            return {"hazard_detected": False, "status": "suppressed_stale"}
        if bgr is None:
            return {"hazard_detected": False, "reason": "no_frame"}
        img_path = self.capture_dir / f"rua_lookahead_{int(time.time() * 1000)}.jpg"
        cv2.imwrite(str(img_path), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

        corridor = st.get("corridor") or {}
        prompt = (
            f"当前处于 LEAD_AHEAD 前向领跑中。LiDAR 读数：front_free_m={corridor.get('front_free_m')}, "
            f"w_left_m={corridor.get('w_left_m')}, w_right_m={corridor.get('w_right_m')}。\n"
            f"请检查前方实拍画面是否存在 LiDAR 可能漏检的关闭玻璃门、门禁闸机、围栏/路障或死胡同。"
        )
        try:
            resp = await self.fast_llm.chat(
                [
                    {"role": "system", "content": STROLL_LOOKAHEAD_SYSTEM_PROMPT},
                    build_multimodal_user_message(prompt, [img_path]),
                ],
                max_tokens=220,
            )
            parsed = _extract_json_obj(resp.content)
        except Exception as exc:
            return {"hazard_detected": False, "reason": f"vlm_error:{exc!r}"}

        if not self._is_adjudication_valid(entry_epoch):
            return {"hazard_detected": False, "status": "suppressed_stale"}

        if not parsed or not bool(parsed.get("hazard_detected", False)):
            return {"hazard_detected": False}

        conf = _safe_float(parsed.get("confidence", 0.0), 0.0)
        if conf < 0.65:
            return {"hazard_detected": False, "low_confidence": conf}

        hazard_type = str(parsed.get("hazard_type", "barrier"))
        pull_side = "left" if str(parsed.get("pull_side", "right")).strip().lower() == "left" else "right"
        warning = str(parsed.get("spoken_warning", "")).strip() or f"前方发现障碍（{hazard_type}），我先靠边停下等您。"
        intent_payload = {
            "action": "check_in",
            "pull_side": pull_side,
            "reason": f"lookahead_hazard:{hazard_type}",
        }
        try:
            await self._http.post(f"{self.follow_base_url}/follow/rua/intent", json=intent_payload)
            self._intent_history.append(intent_payload)
            self._lookahead_alerts.append({"ts": time.time(), "hazard_type": hazard_type, "warning": warning})
            self._progress(f"[StrollSupervisor] 2s 前瞻预警 ({hazard_type}) -> check_in")
            if self._is_adjudication_valid(entry_epoch):
                await self._say(warning, min_gap_s=2.0)
        except Exception:
            pass
        return {"hazard_detected": True, "hazard_type": hazard_type, "warning": warning}
