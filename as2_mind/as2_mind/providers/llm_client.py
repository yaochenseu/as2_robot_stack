"""Unified async multimodal LLM client for System 2 (slow) & System 1 (fast).

Verified live against DeepSeek V4.1 Flash (`deepseek-flash`):
- System 2 slow mode: `reasoning_effort="high"` (deep multi-step planning, judge, replan).
- System 1 fast mode: `extra_body={"thinking": {"type": "disabled"}}` + `reasoning_effort="none"`
  (native multimodal vision + tool calling without CoT latency).
Also supports any OpenAI-compatible VLM endpoint (Qwen MaaS, local vLLM ActiveMoMa-8B, etc.).
"""

from __future__ import annotations

import base64
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import proxy_bypass

import httpx


@dataclass(frozen=True)
class ModelProfile:
    name: str
    model: str
    api_base: str
    api_key: str
    thinking_mode: str = "high"  # "high" | "medium" | "low" | "disabled"
    temperature: float = 0.2
    max_tokens: int = 2048
    timeout_s: float = 60.0


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    content: str
    reasoning_content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    elapsed_s: float = 0.0


_DSML_PAIRED_RE = re.compile(
    r"<[｜|]DSML[｜|]\s*([A-Za-z_][A-Za-z0-9_]*)[^>]*>[\s\S]*?</[｜|]DSML[｜|]\s*\1\s*>"
)
_DSML_ANY_TAG_OR_TAIL_RE = re.compile(r"<[｜|]DSML[｜|][\s\S]*$")
_DSML_STRAY_TAG_RE = re.compile(r"</?[｜|]DSML[｜|][^>]*>")


def _strip_dsml_markup(text: str) -> str:
    """Strip any leaked DeepSeek DSML XML tool-call markup from model text content."""
    if not text or "DSML" not in text:
        return text
    cleaned = text
    for _ in range(4):
        nxt = _DSML_PAIRED_RE.sub("", cleaned)
        if nxt == cleaned:
            break
        cleaned = nxt
    cleaned = _DSML_STRAY_TAG_RE.sub("", cleaned)
    cleaned = _DSML_ANY_TAG_OR_TAIL_RE.sub("", cleaned)
    return cleaned.strip()


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    """Parse tool-call arguments strictly into a dict so downstream .get() never crashes."""
    if raw_args is None:
        return {}
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return {"_raw": raw_args, "_parse_error": "invalid_json"}
        if isinstance(parsed, dict):
            return parsed
        return {"_raw": parsed, "_parse_error": "expected_json_object"}
    return {"_raw": raw_args, "_parse_error": "expected_json_object"}


def encode_image_data_url(image_path: str | Path, mime: str = "image/jpeg") -> str:
    data = Path(image_path).read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_multimodal_user_message(text: str, image_paths: list[str | Path] | None = None) -> dict[str, Any]:
    if not image_paths:
        return {"role": "user", "content": text}
    parts: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for p in image_paths:
        path = Path(p)
        if not path.exists():
            continue
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        parts.append({"type": "image_url", "image_url": {"url": encode_image_data_url(path, mime)}})
    return {"role": "user", "content": parts}


_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


class _HTTPStatusError(RuntimeError):
    """Internal HTTP error carrying status code, parsed Retry-After, and truncated body."""

    def __init__(self, status_code: int, retry_after_s: float | None = None, body: str = "") -> None:
        self.status_code = int(status_code)
        self.retry_after_s = retry_after_s
        self.body = body
        super().__init__(f"HTTP {self.status_code}: {self.body}")


def _parse_retry_after(header_value: str | None) -> float | None:
    """Parse HTTP Retry-After header (numeric seconds or HTTP-date); return None if absent/expired/invalid."""
    if not header_value:
        return None
    raw = str(header_value).strip()
    if not raw:
        return None
    try:
        secs = float(raw)
        if math.isfinite(secs) and secs > 0.0:
            return secs
        return None
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    delta = (dt - datetime.now(timezone.utc)).total_seconds()
    if math.isfinite(delta) and delta > 0.0:
        return delta
    return None


def _compute_backoff_s(err: Exception, attempt: int) -> float:
    """Compute retry delay (seconds) honoring Retry-After or exponential backoff + jitter."""
    if isinstance(err, _HTTPStatusError):
        if err.retry_after_s is not None and math.isfinite(err.retry_after_s) and err.retry_after_s > 0.0:
            return min(30.0, max(0.5, err.retry_after_s))
        if err.status_code == 429:
            return min(30.0, 2.0 * (2**attempt)) + random.uniform(0.0, 0.75)
    return min(15.0, 0.8 * (2**attempt)) + random.uniform(0.0, 0.35)


class MultimodalLLMClient:
    """Lightweight, proxy-aware OpenAI-compatible Chat Completions client."""

    def __init__(self, profile: ModelProfile) -> None:
        self.profile = profile
        # Honor explicit HTTP(S)_PROXY env vars cleanly while resisting unsupported ALL_PROXY=socks://
        base_url = profile.api_base.rstrip("/")
        headers = {
            "Authorization": f"Bearer {profile.api_key}",
            "Content-Type": "application/json",
        }
        timeout = httpx.Timeout(profile.timeout_s, connect=15.0)
        try:
            self._client = httpx.AsyncClient(
                base_url=base_url,
                headers=headers,
                timeout=timeout,
                trust_env=True,
            )
        except (ValueError, ImportError, httpx.InvalidURL):
            parsed = urlparse(base_url)
            host = parsed.hostname or ""
            is_local = host in ("127.0.0.1", "localhost", "::1") or (bool(host) and proxy_bypass(host))
            hp = None
            if not is_local:
                for env_name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
                    cand = (os.environ.get(env_name) or "").strip()
                    if cand and not cand.lower().startswith("socks"):
                        hp = cand
                        break
            if hp:
                self._client = httpx.AsyncClient(
                    base_url=base_url,
                    headers=headers,
                    timeout=timeout,
                    proxy=hp,
                    trust_env=True,
                )
            else:
                self._client = httpx.AsyncClient(
                    base_url=base_url,
                    headers=headers,
                    timeout=timeout,
                    trust_env=False,
                )

    async def close(self) -> None:
        await self._client.aclose()

    def _build_payload(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.profile.model,
            "messages": messages,
            "max_tokens": max_tokens or self.profile.max_tokens,
        }
        mode = self.profile.thinking_mode.lower()
        if mode in ("disabled", "none", "off"):
            payload["thinking"] = {"type": "disabled"}
            payload["reasoning_effort"] = "none"
            payload["temperature"] = self.profile.temperature
        elif mode in ("low", "medium", "high"):
            payload["reasoning_effort"] = mode
        else:
            payload["temperature"] = self.profile.temperature

        if tools:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
        return payload

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        max_tokens: int | None = None,
        retries: int = 5,
    ) -> LLMResponse:
        payload = self._build_payload(messages, tools=tools, tool_choice=tool_choice, max_tokens=max_tokens)
        max_retries = max(0, int(retries))
        last_err: Exception | None = None
        for attempt in range(max_retries + 1):
            t0 = time.monotonic()
            try:
                resp = await self._client.post("/chat/completions", json=payload)
                if resp.status_code >= 400:
                    headers = getattr(resp, "headers", None)
                    raw_ra = None
                    if headers is not None and hasattr(headers, "get"):
                        raw_ra = headers.get("Retry-After")
                        if raw_ra is None:
                            raw_ra = headers.get("retry-after")
                    err = _HTTPStatusError(
                        status_code=resp.status_code,
                        retry_after_s=_parse_retry_after(raw_ra),
                        body=(resp.text or "")[:400],
                    )
                    if err.status_code not in _RETRYABLE_STATUS_CODES:
                        raise err
                    raise err
                data = resp.json()
                elapsed = time.monotonic() - t0
                if not isinstance(data, dict):
                    raise TypeError(f"Expected JSON object in LLM response, got {type(data).__name__}")
                choices = data["choices"]
                if not isinstance(choices, list):
                    raise TypeError(f"Expected list for choices, got {type(choices).__name__}")
                choice = choices[0]
                if not isinstance(choice, dict):
                    raise TypeError(f"Expected dict for choices[0], got {type(choice).__name__}")
                msg = choice.get("message") or {}
                if not isinstance(msg, dict):
                    raise TypeError(f"Expected dict for message, got {type(msg).__name__}")
                raw_calls = msg.get("tool_calls") or []
                parsed_calls: list[ToolCall] = []
                for tc in raw_calls:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") or {}
                    if not isinstance(fn, dict):
                        fn = {}
                    args = _parse_tool_arguments(fn.get("arguments", "{}"))
                    parsed_calls.append(ToolCall(id=str(tc.get("id", "")), name=str(fn.get("name", "")), arguments=args))
                usage = data.get("usage") or {}
                details = usage.get("prompt_tokens_details") or {}
                return LLMResponse(
                    content=_strip_dsml_markup(msg.get("content") or ""),
                    reasoning_content=msg.get("reasoning_content") or "",
                    tool_calls=parsed_calls,
                    finish_reason=choice.get("finish_reason") or "stop",
                    prompt_tokens=int(usage.get("prompt_tokens", 0)),
                    completion_tokens=int(usage.get("completion_tokens", 0)),
                    cached_tokens=int(details.get("cached_tokens", usage.get("prompt_cache_hit_tokens", 0))),
                    elapsed_s=elapsed,
                )
            except _HTTPStatusError as e:
                if e.status_code not in _RETRYABLE_STATUS_CODES:
                    raise
                last_err = e
                if attempt < max_retries:
                    await _async_sleep(_compute_backoff_s(e, attempt))
            except (httpx.TimeoutException, httpx.TransportError, json.JSONDecodeError) as e:
                last_err = e
                if attempt < max_retries:
                    await _async_sleep(_compute_backoff_s(e, attempt))
            except (KeyError, IndexError, TypeError) as e:
                raise RuntimeError(f"LLM response schema error: {type(e).__name__}: {e}") from e
        raise RuntimeError(f"LLM request failed after {max_retries + 1} attempts: {last_err}")


async def _async_sleep(sec: float) -> None:
    import asyncio
    await asyncio.sleep(sec)


def load_profiles_from_config(cfg: dict[str, Any]) -> dict[str, ModelProfile]:
    """Build named ModelProfiles resolving env vars or secrets cleanly."""
    profiles: dict[str, ModelProfile] = {}
    for role, raw in (cfg.get("models") or {}).items():
        key = raw.get("api_key") or ""
        if not key and raw.get("api_key_env"):
            key = os.environ.get(raw["api_key_env"], "")
        profiles[role] = ModelProfile(
            name=role,
            model=str(raw["model"]),
            api_base=str(raw["api_base"]),
            api_key=str(key),
            thinking_mode=str(raw.get("thinking_mode", "high")),
            temperature=float(raw.get("temperature", 0.2)),
            max_tokens=int(raw.get("max_tokens", 2048)),
            timeout_s=float(raw.get("timeout_s", 60.0)),
        )
    return profiles
