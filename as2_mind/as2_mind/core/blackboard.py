"""Authoritative WorldStateBlackboard with 3-tier cycle-based freshness (FRESH / USABLE / STALE).

Single-writer facts collector:
- Background WebSocket subscriber to as2_hmi (ws://127.0.0.1:8080/ws)
- Background lightweight HTTP pollers to as2_follow (:8090) & arm state (:8091)
- Zero-copy mmap readers for head D455 (/dev/shm/as2_head_rgbd.bin) & wrist D435i (/dev/shm/as2_wrist_rgbd.bin)
- Emits async BodyEvents (e.g. nav_arrived, nav_blocked, estop_triggered) directly into the runtime!
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Literal

import httpx
import websockets

from as2_mind.perception.shm_reader import (
    DEFAULT_HEAD_SHM,
    DEFAULT_WRIST_SHM,
    RGBDFrame,
    ShmRGBDReader,
)

FreshnessTier = Literal["FRESH", "USABLE", "STALE"]


@dataclass
class BodyEvent:
    kind: Literal["nav_arrived", "nav_blocked", "estop_triggered", "floor_changed", "follow_lost"]
    summary: str
    ts: float = field(default_factory=time.time)
    data: dict[str, Any] = field(default_factory=dict)


class WorldStateBlackboard:
    """Single-writer real-time robot & environment state snapshot."""

    def __init__(
        self,
        hmi_ws_url: str = "ws://127.0.0.1:8080/ws",
        follow_base_url: str = "http://127.0.0.1:8090",
        arm_base_url: str = "http://127.0.0.1:8091",
        head_shm_path: str = DEFAULT_HEAD_SHM,
        wrist_shm_path: str = DEFAULT_WRIST_SHM,
    ) -> None:
        self.hmi_ws_url = hmi_ws_url
        self.follow_base_url = follow_base_url.rstrip("/")
        self.arm_base_url = arm_base_url.rstrip("/")
        self.head_reader = ShmRGBDReader(head_shm_path, "head")
        self.wrist_reader = ShmRGBDReader(wrist_shm_path, "wrist")

        self._http = httpx.AsyncClient(trust_env=False, timeout=5.0)
        self._tasks: list[asyncio.Task[Any]] = []
        self._stop = asyncio.Event()
        self._event_callbacks: list[Callable[[BodyEvent], Awaitable[None]]] = []

        # Authoritative single-writer state fields
        self.cycle_id: int = 0
        self.step_id: int = 0
        self.hmi_connected: bool = False
        self.floor_id: str = "floor1"
        self.floors: list[str] = ["floor1", "floor5"]
        self.pose: dict[str, float] = {"x": 0.0, "y": 0.0, "yaw": 0.0, "t": 0.0}
        self.nav_status: str = "IDLE"
        self.nav_goal: dict[str, Any] | None = None
        self.nav_dist: float = 0.0
        self.points: list[dict[str, Any]] = []
        self.estop: bool = False

        self.follow_state: dict[str, Any] = {}
        self.arm_state: dict[str, Any] = {}
        self._last_motion_pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._prev_nav_status: str = "IDLE"
        self._prev_floor: str = "floor1"
        self._last_arrived_goal: Any = None
        self._nav_active_seen: bool = False

    def on_body_event(self, cb: Callable[[BodyEvent], Awaitable[None]]) -> None:
        self._event_callbacks.append(cb)

    async def _emit(self, ev: BodyEvent) -> None:
        for cb in self._event_callbacks:
            try:
                await cb(ev)
            except Exception:
                pass

    async def start(self) -> None:
        self._stop.clear()
        await self.refresh_once()
        self._tasks = [
            asyncio.create_task(self._hmi_ws_loop(), name="bb-hmi-ws"),
            asyncio.create_task(self._poll_loop(), name="bb-poll"),
        ]

    async def stop(self) -> None:
        self._stop.set()
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        await self._http.aclose()
        self.head_reader.close()
        self.wrist_reader.close()

    def mark_new_step(self) -> int:
        self.step_id += 1
        self._last_motion_pose = (self.pose["x"], self.pose["y"], self.pose["yaw"])
        return self.step_id

    def classify_freshness(self, obs_cycle_id: int, obs_step_id: int) -> FreshnessTier:
        """3-tier cycle-based freshness (NOT brittle wall-clock binary expiration)."""
        if self.cycle_id - obs_cycle_id <= 3:
            return "FRESH"
        if obs_step_id == self.step_id:
            dx = self.pose["x"] - self._last_motion_pose[0]
            dy = self.pose["y"] - self._last_motion_pose[1]
            if math.hypot(dx, dy) < 0.08:
                return "USABLE"
        return "STALE"

    async def refresh_once(self) -> None:
        """One-shot synchronous refresh of HTTP states (useful in tests & startup)."""
        try:
            r = await self._http.get(f"{self.follow_base_url}/follow/status")
            if r.status_code == 200:
                self.follow_state = r.json()
        except Exception:
            pass
        try:
            r = await self._http.get(f"{self.arm_base_url}/arm/state")
            if r.status_code == 200:
                self.arm_state = r.json()
        except Exception:
            pass
        try:
            hmi_http = self.hmi_ws_url.replace("ws://", "http://").replace("/ws", "/state")
            r = await self._http.get(hmi_http)
            if r.status_code == 200:
                await self._ingest_hmi_snapshot(r.json())
        except Exception:
            pass

    async def _ingest_hmi_snapshot(self, msg: dict[str, Any]) -> None:
        if msg.get("type") not in ("state_snapshot", None):
            return
        events_to_emit: list[BodyEvent] = []
        if "pose" in msg:
            self.pose = dict(msg["pose"])
        if "floor_id" in msg:
            new_floor = str(msg["floor_id"])
            if self._prev_floor and new_floor != self._prev_floor:
                events_to_emit.append(
                    BodyEvent(kind="floor_changed", summary=f"楼层已切换至 {new_floor}", data={"floor_id": new_floor})
                )
            self._prev_floor = new_floor
            self.floor_id = new_floor
        if "floors" in msg:
            self.floors = list(msg["floors"])
        if "points" in msg:
            self.points = list(msg["points"])
        if "goal" in msg:
            self.nav_goal = msg["goal"]
        if "dist" in msg:
            self.nav_dist = float(msg["dist"])
        if "estop" in msg:
            new_estop = bool(msg["estop"])
            if new_estop and not self.estop:
                events_to_emit.append(BodyEvent(kind="estop_triggered", summary="底层触发急停(ESTOP)"))
            self.estop = new_estop
        if "status" in msg:
            st = str(msg["status"])
            if st in ("MOVING", "PLANNING", "ALIGNING"):
                self._nav_active_seen = True
            if st == "ARRIVED" and (
                self._prev_nav_status in ("MOVING", "ALIGNING", "PLANNING")
                or (
                    not self._nav_active_seen
                    and self.nav_goal is not None
                    and self.nav_goal != self._last_arrived_goal
                )
            ):
                gname = (self.nav_goal or {}).get("name") or f"({self.pose['x']:.2f},{self.pose['y']:.2f})"
                self._nav_active_seen = False
                self._last_arrived_goal = dict(self.nav_goal) if isinstance(self.nav_goal, dict) else self.nav_goal
                events_to_emit.append(
                    BodyEvent(kind="nav_arrived", summary=f"已到达目标点 {gname}", data={"goal": self.nav_goal, "pose": dict(self.pose)})
                )
            elif st == "BLOCKED" and self._prev_nav_status != "BLOCKED":
                self._nav_active_seen = False
                events_to_emit.append(
                    BodyEvent(kind="nav_blocked", summary="导航路径受阻(BLOCKED)", data={"goal": self.nav_goal})
                )
            elif st in ("IDLE", "ESTOP"):
                self._nav_active_seen = False
            self._prev_nav_status = st
            self.nav_status = st
        self.cycle_id += 1
        for ev in events_to_emit:
            await self._emit(ev)

    async def _hmi_ws_loop(self) -> None:
        while not self._stop.is_set():
            try:
                async with websockets.connect(self.hmi_ws_url, proxy=None, open_timeout=3) as ws:
                    self.hmi_connected = True
                    async for raw in ws:
                        if self._stop.is_set():
                            break
                        try:
                            await self._ingest_hmi_snapshot(json.loads(raw))
                        except Exception:
                            pass
            except asyncio.CancelledError:
                break
            except Exception:
                self.hmi_connected = False
                await asyncio.sleep(0.5)

    async def _poll_loop(self) -> None:
        while not self._stop.is_set():
            try:
                r_f = await self._http.get(f"{self.follow_base_url}/follow/status")
                if r_f.status_code == 200:
                    self.follow_state = r_f.json()
            except Exception:
                pass
            try:
                r_a = await self._http.get(f"{self.arm_base_url}/arm/state")
                if r_a.status_code == 200:
                    self.arm_state = r_a.json()
            except Exception:
                pass
            await asyncio.sleep(0.18)

    def read_camera(self, camera: Literal["head", "wrist"] = "head") -> RGBDFrame | None:
        return self.head_reader.read() if camera == "head" else self.wrist_reader.read()

    def snapshot(self) -> dict[str, Any]:
        return {
            "cycle_id": self.cycle_id,
            "step_id": self.step_id,
            "floor_id": self.floor_id,
            "floors": self.floors,
            "pose": {
                "x": round(float(self.pose.get("x", 0.0)), 3),
                "y": round(float(self.pose.get("y", 0.0)), 3),
                "yaw_deg": round(math.degrees(float(self.pose.get("yaw", 0.0))), 1),
            },
            "nav_status": self.nav_status,
            "nav_goal": self.nav_goal,
            "nav_dist_m": round(self.nav_dist, 2),
            "waypoints": [p["name"] for p in self.points],
            "follow_active": bool(self.follow_state.get("active", False)),
            "owner_xy": self.follow_state.get("owner_xy"),
            "uwb_dist_m": self.follow_state.get("uwb_dist_m"),
            "arm_joints_deg": self.arm_state.get("joints_deg", []),
            "arm_tcp_world": self.arm_state.get("tcp_world", []),
            "arm_tcp_arm_base": self.arm_state.get("tcp_arm_base", []),
            "gripper_width_mm": self.arm_state.get("gripper_width_mm"),
            "object_in_gripper": self.arm_state.get("object_detected", False),
            "estop": self.estop,
        }

    def render_prompt_summary(self) -> str:
        s = self.snapshot()
        return (
            f"楼层={s['floor_id']} (可选:{s['floors']}) | 位姿=({s['pose']['x']}, {s['pose']['y']}, yaw={s['pose']['yaw_deg']}°) | "
            f"导航={s['nav_status']} (距目标{s['nav_dist_m']}m) | 伴随跟随={'开启' if s['follow_active'] else '关闭'} "
            f"(主人位置={s['owner_xy']}, UWB距={s['uwb_dist_m']}m)\n"
            f"当前楼层语义航点={s['waypoints']}\n"
            f"机械臂TCP(world)={s['arm_tcp_world']} | 夹爪开度={s['gripper_width_mm']}mm | 夹持检测={s['object_in_gripper']} | 急停={s['estop']}"
        )
