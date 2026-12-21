"""Channel-level single-writer arbiter + control_epoch + VENOM Ghost-Return Isolation.

Enforces Iron Laws 3 & 5:
- `base` channel (as2_nav / as2_follow / move_base_relative / sport_action) is single-writer.
- `arm_can0` channel (piper_dog / press_simple / move_arm_eef / gripper) is single-writer.
- `base` and `arm_can0` are NOT mutually locked! Concurrent base+arm coordination is allowed.
- Read-only actions (`channels=[]`) NEVER acquire locks and NEVER block.
- Any user stop/interrupt increments `control_epoch` and quarantines all prior in-flight
  invocation IDs so late hardware callbacks (Ghost Returns) are dropped silently.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable


DEFAULT_MOTION_LEASE_PATH = "/tmp/as2_motion_lease.json"


class MotionLeaseFile:
    """Thread-safe atomic reader/writer for `/tmp/as2_motion_lease.json` (`FOLLOW` <-> `NAV`)."""

    def __init__(self, lease_path: str | Path | None = None, default_ttl_s: float = 15.0) -> None:
        env_path = os.environ.get("AS2_MOTION_LEASE_PATH", "").strip()
        if lease_path is None:
            resolved = env_path or DEFAULT_MOTION_LEASE_PATH
        else:
            raw_str = str(lease_path)
            resolved = env_path if (raw_str == DEFAULT_MOTION_LEASE_PATH and env_path) else raw_str
        self.lease_path = Path(resolved)
        self.default_ttl_s = float(default_ttl_s)
        self._lock = threading.Lock()
        self._seq = 0

    def _read_raw(self) -> dict[str, Any]:
        if not self.lease_path.exists():
            return {}
        try:
            data = json.loads(self.lease_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _write_raw(self, data: dict[str, Any]) -> None:
        self.lease_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = (
            self.lease_path.parent
            / f".{self.lease_path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}.tmp"
        )
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(data, ensure_ascii=True))
            f.flush()
        os.replace(str(tmp), str(self.lease_path))
        try:
            os.chmod(str(self.lease_path), 0o666)
        except OSError:
            pass

    def read_record(self) -> dict[str, Any]:
        with self._lock:
            return self._read_raw()

    @staticmethod
    def _safe_seq(data: dict[str, Any]) -> int:
        """Parse 'seq' defensively: a corrupt lease must never crash acquire/release."""
        if not isinstance(data, dict):
            return 0
        try:
            return int(data.get("seq", 0) or 0)
        except (TypeError, ValueError):
            return 0

    def current_owner(self, now: float | None = None) -> str | None:
        t = time.time() if now is None else float(now)
        with self._lock:
            data = self._read_raw()
            owner = str(data.get("owner", "") or "").strip()
            try:
                exp = float(data.get("expires_at", 0.0))
            except (TypeError, ValueError):
                return None
            if owner and owner != "IDLE" and t <= exp:
                return owner
            return None

    def acquire(
        self,
        owner: str,
        ttl_s: float | None = None,
        now: float | None = None,
        force: bool = False,
        reason: str = "as2_mind",
    ) -> tuple[bool, str | None]:
        t = time.time() if now is None else float(now)
        ttl = self.default_ttl_s if ttl_s is None else float(ttl_s)
        with self._lock:
            data = self._read_raw()
            cur = str(data.get("owner", "") or "").strip() or None
            if cur == "IDLE":
                cur = None
            try:
                exp = float(data.get("expires_at", 0.0))
            except (TypeError, ValueError):
                exp = 0.0
            if (not force) and cur and cur != owner and t <= exp:
                return False, str(cur)
            prev_seq = self._safe_seq(data)
            self._seq = max(self._seq + 1, prev_seq + 1)
            self._write_raw(
                {
                    "owner": str(owner),
                    "updated_at": t,
                    "expires_at": t + ttl,
                    "pid": os.getpid(),
                    "reason": str(reason),
                    "seq": self._seq,
                }
            )
            return True, str(owner)

    def release(self, owner: str | None = None, reason: str = "released", force: bool = False) -> bool:
        t = time.time()
        with self._lock:
            data = self._read_raw()
            cur = str(data.get("owner", "") or "").strip() or None
            if force or owner is None or cur is None or cur == "IDLE" or cur == owner:
                if self.lease_path.exists():
                    prev_seq = self._safe_seq(data)
                    self._seq = max(self._seq + 1, prev_seq + 1)
                    self._write_raw(
                        {
                            "owner": "IDLE",
                            "updated_at": t,
                            "expires_at": 0.0,
                            "pid": os.getpid(),
                            "reason": str(reason),
                            "seq": self._seq,
                        }
                    )
                return True
            return False


@dataclass
class ChannelLease:
    channel: str
    owner: str
    invocation_id: str
    epoch: int
    acquired_ts: float
    stop_callback: Callable[[], Awaitable[None]] | None = None


@dataclass
class ExecutionReceipt:
    invocation_id: str
    expected_epoch: int
    current_epoch: int
    ghost_dropped: bool
    status: str
    failure_code: str | None = None
    data: dict[str, Any] = field(default_factory=dict)


class ChannelArbiter:
    """Async per-channel single-writer lease manager with Ghost-Return Isolation."""

    VALID_CHANNELS = ("base", "arm_can0")

    def __init__(self, estop_hardware_fn: Callable[[], Awaitable[None]] | None = None) -> None:
        self._lock = asyncio.Lock()
        self._epoch: int = 1
        self._estopped: bool = False
        self._leases: dict[str, ChannelLease | None] = {c: None for c in self.VALID_CHANNELS}
        self._quarantined: set[str] = set()
        self._estop_hardware_fn = estop_hardware_fn
        self._epoch_listeners: list[Callable[[int, str], None]] = []

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def estopped(self) -> bool:
        return self._estopped

    def add_epoch_listener(self, cb: Callable[[int, str], None]) -> None:
        self._epoch_listeners.append(cb)

    def _notify_epoch(self, new_epoch: int, reason: str) -> None:
        for cb in self._epoch_listeners:
            try:
                cb(new_epoch, reason)
            except Exception:
                pass

    async def bump_epoch(self, reason: str = "user_interrupt") -> int:
        """Increment control_epoch and quarantine every currently active invocation."""
        async with self._lock:
            self._epoch += 1
            for ch, lease in self._leases.items():
                if lease is not None:
                    self._quarantined.add(lease.invocation_id)
            new_ep = self._epoch
        self._notify_epoch(new_ep, reason)
        return new_ep

    async def estop_all(self, reason: str = "voice_estop") -> int:
        """Immediate <100 ms L0 E-Stop across all channels + quarantine all in-flight calls."""
        callbacks: list[Callable[[], Awaitable[None]]] = []
        async with self._lock:
            self._estopped = True
            self._epoch += 1
            new_ep = self._epoch
            for ch, lease in self._leases.items():
                if lease is not None:
                    self._quarantined.add(lease.invocation_id)
                    if lease.stop_callback is not None:
                        callbacks.append(lease.stop_callback)
                    self._leases[ch] = None
        # Fire hardware stop first for lowest latency
        if self._estop_hardware_fn is not None:
            try:
                await self._estop_hardware_fn()
            except Exception:
                pass
        for cb in callbacks:
            try:
                await cb()
            except Exception:
                pass
        self._notify_epoch(new_ep, reason)
        return new_ep

    async def clear_estop(self) -> None:
        async with self._lock:
            self._estopped = False

    def is_valid_epoch(self, expected_epoch: int, invocation_id: str | None = None) -> bool:
        if expected_epoch != self._epoch:
            return False
        if invocation_id and invocation_id in self._quarantined:
            return False
        return True

    async def acquire_channels(
        self,
        channels: list[str],
        owner: str,
        expected_epoch: int,
        stop_callback: Callable[[], Awaitable[None]] | None = None,
        preempt: bool = True,
    ) -> tuple[str | None, str | None]:
        """Acquire leases on requested channels. Returns (invocation_id, failure_code)."""
        inv_id = f"inv_{uuid.uuid4().hex[:10]}"
        if not channels:
            # Read-only: zero preconditions, never blocked!
            return inv_id, None

        preempt_cbs: list[Callable[[], Awaitable[None]]] = []
        async with self._lock:
            if self._estopped:
                return None, "safety_lock"
            if expected_epoch != self._epoch:
                return None, "epoch_stale"
            for ch in channels:
                if ch not in self._leases:
                    raise ValueError(f"Invalid channel: {ch}")
                cur = self._leases[ch]
                if cur is not None:
                    if not preempt:
                        return None, "channel_busy"
                    self._quarantined.add(cur.invocation_id)
                    if cur.stop_callback is not None:
                        preempt_cbs.append(cur.stop_callback)
                    self._leases[ch] = None

        # Preempt old holder outside lock before granting new lease
        for cb in preempt_cbs:
            try:
                await cb()
            except Exception:
                pass

        async with self._lock:
            if self._estopped:
                return None, "safety_lock"
            if expected_epoch != self._epoch:
                return None, "epoch_stale"
            now = time.time()
            for ch in channels:
                self._leases[ch] = ChannelLease(
                    channel=ch,
                    owner=owner,
                    invocation_id=inv_id,
                    epoch=expected_epoch,
                    acquired_ts=now,
                    stop_callback=stop_callback,
                )
        return inv_id, None

    async def release_channels(self, channels: list[str], invocation_id: str) -> None:
        if not channels:
            return
        async with self._lock:
            for ch in channels:
                cur = self._leases.get(ch)
                if cur is not None and cur.invocation_id == invocation_id:
                    self._leases[ch] = None

    def filter_receipt(
        self,
        invocation_id: str,
        expected_epoch: int,
        raw_result: dict[str, Any],
    ) -> ExecutionReceipt:
        """VENOM Ghost-Return Isolation: drop stale/quarantined callbacks silently."""
        cur_ep = self._epoch
        if expected_epoch != cur_ep or invocation_id in self._quarantined:
            return ExecutionReceipt(
                invocation_id=invocation_id,
                expected_epoch=expected_epoch,
                current_epoch=cur_ep,
                ghost_dropped=True,
                status="ghost_dropped",
                failure_code="epoch_stale",
                data={},
            )
        return ExecutionReceipt(
            invocation_id=invocation_id,
            expected_epoch=expected_epoch,
            current_epoch=cur_ep,
            ghost_dropped=False,
            status=str(raw_result.get("status", "succeeded")),
            failure_code=raw_result.get("failure_code"),
            data=raw_result,
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "epoch": self._epoch,
            "estopped": self._estopped,
            "leases": {
                ch: ({"owner": l.owner, "invocation_id": l.invocation_id, "epoch": l.epoch} if l else None)
                for ch, l in self._leases.items()
            },
        }
