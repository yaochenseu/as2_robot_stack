"""AEROS ECM base manifest, contract, and dynamic registry.

Enforces anti-conservatism rules (改进对照.md):
- Never silently hide actions from the tool menu; if a precondition fails, return
  an explicit structured failure_code + human-readable reason.
- READ_ONLY capabilities have ZERO preconditions and NEVER acquire channel locks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Literal

from as2_mind.core.arbiter import ChannelArbiter, ExecutionReceipt

TierKind = Literal["T0", "T1", "T2", "MEM"]
AccessMode = Literal["READ_ONLY", "WRITE"]
BlockingMode = Literal["INSTANT", "BACKGROUND_ASYNC", "BOUNDED_SYNC"]


@dataclass
class ECMTool:
    name: str
    description: str
    parameters: dict[str, Any]
    tier: TierKind
    access_mode: AccessMode
    channels_required: list[str]
    blocking_mode: BlockingMode
    handler: Callable[[dict[str, Any], int], Awaitable[dict[str, Any]]]
    stop_handler: Callable[[], Awaitable[None]] | None = None
    version: str = "1.0.0"

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": f"[{self.tier}|{self.blocking_mode}] {self.description}",
                "parameters": self.parameters,
            },
        }


class ECMRegistry:
    """Central capability registry enforcing ChannelArbiter + Ghost-Return Isolation."""

    def __init__(self, arbiter: ChannelArbiter) -> None:
        self.arbiter = arbiter
        self._tools: dict[str, ECMTool] = {}

    def register(self, tool: ECMTool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> ECMTool | None:
        return self._tools.get(name)

    def openai_schemas(self, tiers: set[TierKind] | None = None, names: set[str] | None = None) -> list[dict[str, Any]]:
        out = []
        for t in self._tools.values():
            if tiers is not None and t.tier not in tiers:
                continue
            if names is not None and t.name not in names:
                continue
            out.append(t.to_openai_schema())
        return out

    async def execute(self, name: str, args: dict[str, Any], expected_epoch: int) -> ExecutionReceipt:
        tool = self._tools.get(name)
        if tool is None:
            return ExecutionReceipt(
                invocation_id="inv_unknown",
                expected_epoch=expected_epoch,
                current_epoch=self.arbiter.epoch,
                ghost_dropped=False,
                status="failed",
                failure_code="not_found",
                data={"detail": f"Unknown tool: {name}"},
            )

        if not isinstance(args, dict):
            return ExecutionReceipt(
                invocation_id="inv_invalid_args",
                expected_epoch=expected_epoch,
                current_epoch=self.arbiter.epoch,
                ghost_dropped=False,
                status="failed",
                failure_code="invalid_params",
                data={"detail": f"Expected JSON object args for {name}, got {type(args).__name__}"},
            )

        # READ_ONLY tools: zero preconditions, never blocked by locks or estop!
        if tool.access_mode == "READ_ONLY" or not tool.channels_required:
            try:
                raw = await tool.handler(args, expected_epoch)
            except Exception as e:
                raw = {"status": "failed", "failure_code": "hardware_fault", "detail": repr(e)}
            return ExecutionReceipt(
                invocation_id="inv_ro",
                expected_epoch=expected_epoch,
                current_epoch=self.arbiter.epoch,
                ghost_dropped=False,
                status=str(raw.get("status", "succeeded")),
                failure_code=raw.get("failure_code"),
                data=raw,
            )

        inv_id, err = await self.arbiter.acquire_channels(
            channels=tool.channels_required,
            owner=tool.name,
            expected_epoch=expected_epoch,
            stop_callback=tool.stop_handler,
            preempt=True,
        )
        if err is not None or inv_id is None:
            return ExecutionReceipt(
                invocation_id=inv_id or "inv_rejected",
                expected_epoch=expected_epoch,
                current_epoch=self.arbiter.epoch,
                ghost_dropped=(err == "epoch_stale"),
                status="failed",
                failure_code=err,
                data={"detail": f"Channel acquisition rejected: {err}"},
            )

        raw: dict[str, Any] = {"status": "failed"}
        try:
            raw = await tool.handler(args, expected_epoch)
        except Exception as e:
            raw = {"status": "failed", "failure_code": "hardware_fault", "detail": repr(e)}
        finally:
            # BACKGROUND_ASYNC tools (navigate_to / follow_uwb) keep channel lease ONLY when accepted/succeeded!
            if tool.blocking_mode != "BACKGROUND_ASYNC" or raw.get("status") not in ("accepted", "succeeded"):
                await self.arbiter.release_channels(tool.channels_required, inv_id)

        return self.arbiter.filter_receipt(inv_id, expected_epoch, raw)
