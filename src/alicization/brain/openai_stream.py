"""One streaming client for every OpenAI-compatible chat backend (local vLLM, DeepSeek, Volcengine Ark).

``ChatStream.stream(body)`` POSTs ``/chat/completions`` with ``stream: true`` and yields ``Delta`` items as the
server-sent events arrive. Leaving the ``async for`` early (``break``, task cancellation) closes the HTTP
response, which closes the upstream connection: vLLM aborts the request when its client disconnects, the API
providers stop billing output.

The API key is read from the environment variable *named* in the config (``api_key_env``); the key itself never
appears in a config, a log line or an error message.

Connection failures (connect timeout, refused, reset during the handshake, DNS) happen before the request reaches
the server, so the request is retried up to ``connect_retries`` times after ``retry_backoff_s``. The same goes for
a kept-alive connection that the server closed while it sat idle (the request dies before any status line:
``RemoteProtocolError`` / ``ReadError`` / ``WriteError``). Nothing is retried once a response status line has
arrived (HTTP errors, stream errors) or after a read timeout.

Connection reuse: after the ``[DONE]`` event the rest of the body (normally only the terminating chunk, about 1 ms
later) is read for at most ``drain_timeout_s``. Without that the response is closed unfinished and httpx throws
the connection away, so every turn opened a new one: measured against api.deepseek.com on 2026-11-11, time to the
response headers 298 / 707 ms (p50 / p90) on new connections against 279 / 295 ms on a reused one, and the first
token 120 ms (p50) / 456 ms (p90) earlier (internal architecture).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import re
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

log = logging.getLogger("openai_stream")
# Raised only while the connection is being established: the request never reached the server.
CONNECT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout)
PING_TIMEOUT_S = 3.0   # a keep-warm ping gives up after this long
PING_WAIT_S = 0.4      # longest a completion waits for a ping in flight
# A pooled connection the server already closed: the request fails before any status line and is safe to resend.
STALE_ERRORS = (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError)


class UpstreamError(RuntimeError):
    """The backend answered with an error status, a malformed stream or an ``error`` event."""


@dataclass
class ToolCallDelta:
    index: int
    id: str | None = None
    name: str | None = None
    arguments: str = ""


@dataclass
class Delta:
    content: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCallDelta] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None


@dataclass
class BackendOptions:
    base_url: str
    model: str
    api_key_env: str | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)
    extra_headers: dict[str, str] = field(default_factory=dict)
    connect_timeout_s: float = 2.5     # per attempt (TCP + TLS handshake)
    connect_retries: int = 2           # extra attempts after a connection-level failure (see module doc)
    retry_backoff_s: float = 0.2       # pause before each retry
    read_timeout_s: float = 60.0       # longest gap between two stream chunks (also covers time to first chunk)
    supports_audio: bool = False
    keepalive_s: float = 120.0         # keep the (TLS) connection: a new handshake costs 100-300 ms per turn
    drain_timeout_s: float = 0.25      # after [DONE]: read the body to its end so the connection is reusable (0 = off)
    keepwarm_s: float = 0.0            # > 0: while the worker is in use, GET ``keepwarm_path`` this often (KeepWarm)
    keepwarm_path: str = "/models"     # cheap authenticated GET on the same connection pool (no tokens)
    keepwarm_linger_s: float = 120.0   # keep pinging this long after the last client left / the last request
    trust_env: bool = False            # ignore *_PROXY variables (local servers must not go through a proxy)
    api_mode: str = "chat"             # "chat" (/chat/completions) | "responses" (/responses) | "anthropic" (/messages)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BackendOptions":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


# API hygiene: never send these top-level fields to OpenAI or OpenAI-compatible APIs (even if empty).
FORBIDDEN_OPENAI_TOP_LEVEL_KEYS = frozenset({"safety_identifier", "user", "conversation", "metadata"})


def _redact(text: str, secret: str | None) -> str:
    return text.replace(secret, "***") if secret else text


def _chat_to_responses_body(chat_body: dict[str, Any]) -> dict[str, Any]:
    """Translate a Chat Completions request dict into an OpenAI ``/v1/responses`` streaming body."""
    messages = chat_body.get("messages") or []
    instructions_parts: list[str] = []
    inp: list[dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        content = m.get("content")
        if role in ("system", "developer"):
            if isinstance(content, str) and content.strip():
                if not inp:
                    instructions_parts.append(content)
                else:
                    inp.append({"role": "developer", "content": content})
            continue
        if role == "assistant":
            if isinstance(content, str) and content:
                inp.append({"role": "assistant", "content": content})
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                call_id = str(tc.get("id") or tc.get("call_id") or "")
                name = str(fn.get("name") or "")
                args = fn.get("arguments")
                if not isinstance(args, str):
                    args = json.dumps(args if args is not None else {}, ensure_ascii=False)
                if call_id and name:
                    inp.append({
                        "type": "function_call",
                        "call_id": call_id,
                        "name": name,
                        "arguments": args,
                    })
            continue
        if role == "tool":
            call_id = str(m.get("tool_call_id") or "")
            out_str = content if isinstance(content, str) else json.dumps(content if content is not None else "", ensure_ascii=False)
            if call_id:
                inp.append({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": out_str,
                })
            continue
        # Default: user message
        inp.append({"role": role or "user", "content": content if content is not None else ""})

    b: dict[str, Any] = {
        "model": chat_body["model"],
        "input": inp if inp else [{"role": "user", "content": ""}],
        "stream": True,
        "store": False,
    }
    if instructions_parts:
        b["instructions"] = "\n\n".join(instructions_parts)

    max_out = chat_body.get("max_output_tokens") or chat_body.get("max_completion_tokens") or chat_body.get("max_tokens")
    if max_out is not None:
        b["max_output_tokens"] = int(max_out)

    effort = chat_body.get("reasoning_effort")
    if isinstance(chat_body.get("reasoning"), dict):
        b["reasoning"] = dict(chat_body["reasoning"])
    elif isinstance(effort, str) and effort.strip():
        b["reasoning"] = {"effort": effort.strip()}

    raw_tools = chat_body.get("tools")
    if isinstance(raw_tools, list) and raw_tools:
        flat_tools: list[dict[str, Any]] = []
        for t in raw_tools:
            if not isinstance(t, dict):
                continue
            if t.get("type") == "function" and isinstance(t.get("function"), dict):
                fn = t["function"]
                flat_tools.append({
                    "type": "function",
                    "name": fn.get("name"),
                    "description": fn.get("description") or "",
                    "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
                })
            else:
                flat_tools.append(t)
        if flat_tools:
            b["tools"] = flat_tools

    tc_val = chat_body.get("tool_choice")
    if tc_val is not None:
        if isinstance(tc_val, dict) and tc_val.get("type") == "function" and isinstance(tc_val.get("function"), dict):
            b["tool_choice"] = {"type": "function", "name": tc_val["function"].get("name")}
        else:
            b["tool_choice"] = tc_val

    for k in ("temperature", "top_p"):
        if k in chat_body and chat_body[k] is not None:
            b[k] = chat_body[k]

    for fk in FORBIDDEN_OPENAI_TOP_LEVEL_KEYS:
        b.pop(fk, None)
    return b


def _responses_usage_to_chat(usage: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(usage, dict):
        return None
    in_tok = int(usage.get("input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    in_det = usage.get("input_tokens_details") or {}
    out_det = usage.get("output_tokens_details") or {}
    return {
        "prompt_tokens": in_tok,
        "completion_tokens": out_tok,
        "total_tokens": int(usage.get("total_tokens") or (in_tok + out_tok)),
        "prompt_tokens_details": {"cached_tokens": int(in_det.get("cached_tokens") or 0)},
        "completion_tokens_details": {"reasoning_tokens": int(out_det.get("reasoning_tokens") or 0)},
    }


_ANTHROPIC_ID_RE = re.compile(r"[^a-zA-Z0-9_-]")


def _sanitize_anthropic_id(raw_id: str) -> str:
    cleaned = _ANTHROPIC_ID_RE.sub("_", str(raw_id or "")).strip("_")
    return cleaned or "call_0"


def _chat_to_anthropic_body(chat_body: dict[str, Any]) -> dict[str, Any]:
    """Translate an OpenAI Chat Completions request dict into an Anthropic ``/v1/messages`` streaming body.

    Enforces Anthropic's strict alternating user/assistant turn ordering, pairs every ``tool_use`` with an
    immediate ``tool_result`` (synthesizing a cancellation placeholder if a prior call was interrupted),
    and attaches up to 3 ``ephemeral`` prompt-caching breakpoints (system, last tool, penultimate message).
    """
    messages = chat_body.get("messages") or []
    system_parts: list[str] = []
    raw_turns: list[dict[str, Any]] = []

    def _append_turn(role: str, blocks: list[dict[str, Any]]) -> None:
        clean_blocks = [
            bl for bl in blocks
            if not (bl.get("type") == "text" and not str(bl.get("text") or "").strip())
        ]
        if not clean_blocks:
            return
        if raw_turns and raw_turns[-1]["role"] == role:
            raw_turns[-1]["content"].extend(clean_blocks)
        else:
            raw_turns.append({"role": role, "content": list(clean_blocks)})

    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        content = m.get("content")
        if role in ("system", "developer"):
            if isinstance(content, str) and content.strip():
                if not raw_turns:
                    system_parts.append(content)
                else:
                    _append_turn("user", [{"type": "text", "text": f"[System note] {content}"}])
            continue
        if role == "assistant":
            blocks: list[dict[str, Any]] = []
            if isinstance(content, str) and content.strip():
                blocks.append({"type": "text", "text": content})
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                call_id = _sanitize_anthropic_id(str(tc.get("id") or tc.get("call_id") or ""))
                name = str(fn.get("name") or "")
                args_raw = fn.get("arguments")
                if isinstance(args_raw, dict):
                    args_obj = args_raw
                elif isinstance(args_raw, str) and args_raw.strip():
                    try:
                        parsed = json.loads(args_raw)
                        args_obj = parsed if isinstance(parsed, dict) else {"value": parsed}
                    except json.JSONDecodeError:
                        args_obj = {}
                else:
                    args_obj = {}
                if name:
                    blocks.append({
                        "type": "tool_use",
                        "id": call_id,
                        "name": name,
                        "input": args_obj,
                    })
            _append_turn("assistant", blocks)
            continue
        if role == "tool":
            call_id = _sanitize_anthropic_id(str(m.get("tool_call_id") or ""))
            out_str = content if isinstance(content, str) else json.dumps(content if content is not None else "", ensure_ascii=False)
            if call_id:
                _append_turn("user", [{
                    "type": "tool_result",
                    "tool_use_id": call_id,
                    "content": out_str or "(empty)",
                }])
            continue
        # Default: user message
        if isinstance(content, str):
            _append_turn("user", [{"type": "text", "text": content}])
        elif isinstance(content, list):
            u_blocks: list[dict[str, Any]] = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    txt = str(part.get("text") or "")
                    if txt.strip():
                        u_blocks.append({"type": "text", "text": txt})
                elif isinstance(part, str) and part.strip():
                    u_blocks.append({"type": "text", "text": part})
            _append_turn("user", u_blocks)

    # Guarantee Anthropic invariants: first turn must be user, every tool_use must be matched by tool_result
    # in the immediately following user turn, and no orphan tool_result blocks may appear.
    if not raw_turns or raw_turns[0]["role"] != "user":
        raw_turns.insert(0, {"role": "user", "content": [{"type": "text", "text": "(call connected)"}]})

    fixed_turns: list[dict[str, Any]] = []
    i = 0
    while i < len(raw_turns):
        cur = raw_turns[i]
        if cur["role"] == "user":
            prev_use_ids: set[str] = set()
            if fixed_turns and fixed_turns[-1]["role"] == "assistant":
                prev_use_ids = {
                    bl["id"] for bl in fixed_turns[-1]["content"] if bl.get("type") == "tool_use"
                }
            kept: list[dict[str, Any]] = []
            seen_res: set[str] = set()
            for bl in cur["content"]:
                if bl.get("type") == "tool_result":
                    tid = bl.get("tool_use_id")
                    if tid in prev_use_ids and tid not in seen_res:
                        kept.append(bl)
                        seen_res.add(tid)
                else:
                    kept.append(bl)
            # Prepend placeholder tool_results for any unanswered tool_use from previous assistant turn
            missing = [tid for tid in prev_use_ids if tid not in seen_res]
            if missing:
                placeholders = [
                    {"type": "tool_result", "tool_use_id": tid, "content": "(cancelled)"}
                    for tid in missing
                ]
                kept = placeholders + kept
            if not kept:
                kept = [{"type": "text", "text": "(continued)"}]
            # Anthropic requires tool_result blocks to precede text blocks in a user message
            res_blocks = [b for b in kept if b.get("type") == "tool_result"]
            other_blocks = [b for b in kept if b.get("type") != "tool_result"]
            fixed_turns.append({"role": "user", "content": res_blocks + other_blocks})
        else:
            fixed_turns.append(cur)
            use_ids = [bl["id"] for bl in cur["content"] if bl.get("type") == "tool_use"]
            if use_ids and (i + 1 >= len(raw_turns) or raw_turns[i + 1]["role"] != "user"):
                fixed_turns.append({
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": tid, "content": "(cancelled)"} for tid in use_ids],
                })
        i += 1

    if fixed_turns[-1]["role"] == "assistant":
        fixed_turns.append({"role": "user", "content": [{"type": "text", "text": "Please continue."}]})

    # Attach rolling prompt-cache breakpoint on penultimate turn (caches full multi-turn prefix)
    if len(fixed_turns) >= 2:
        penult_blocks = fixed_turns[-2]["content"]
        if penult_blocks:
            penult_blocks[-1] = {**penult_blocks[-1], "cache_control": {"type": "ephemeral"}}

    max_out = chat_body.get("max_tokens") or chat_body.get("max_completion_tokens") or chat_body.get("max_output_tokens") or 1024
    b: dict[str, Any] = {
        "model": chat_body["model"],
        "max_tokens": int(max_out),
        "messages": fixed_turns,
        "stream": True,
    }
    if system_parts:
        b["system"] = [{
            "type": "text",
            "text": "\n\n".join(system_parts),
            "cache_control": {"type": "ephemeral"},
        }]

    raw_tools = chat_body.get("tools")
    if isinstance(raw_tools, list) and raw_tools:
        anth_tools: list[dict[str, Any]] = []
        for t in raw_tools:
            if not isinstance(t, dict):
                continue
            if t.get("type") == "function" and isinstance(t.get("function"), dict):
                fn = t["function"]
                anth_tools.append({
                    "name": fn.get("name"),
                    "description": fn.get("description") or "",
                    "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
                })
            elif "name" in t and "input_schema" in t:
                anth_tools.append(dict(t))
        if anth_tools:
            anth_tools[-1] = {**anth_tools[-1], "cache_control": {"type": "ephemeral"}}
            b["tools"] = anth_tools

    # Anthropic rejects requests containing tool_use/tool_result history blocks if `tools` is omitted
    # (e.g. text-only follow-up after tool dedupe or max tool rounds); supply a disabled placeholder tool.
    injected_noop = False
    if not b.get("tools"):
        has_tool_history = any(
            bl.get("type") in ("tool_use", "tool_result")
            for turn in fixed_turns
            for bl in turn.get("content") or []
)
        if has_tool_history:
            b["tools"] = [{
                "name": "_noop",
                "description": "No-op placeholder when tool calling is disabled for this turn.",
                "input_schema": {"type": "object", "properties": {}},
            }]
            b["tool_choice"] = {"type": "none"}
            injected_noop = True

    tc_val = chat_body.get("tool_choice")
    if tc_val is not None and b.get("tools") and not injected_noop:
        if tc_val == "auto":
            b["tool_choice"] = {"type": "auto"}
        elif tc_val == "required":
            b["tool_choice"] = {"type": "any"}
        elif tc_val == "none":
            b["tool_choice"] = {"type": "none"}
        elif isinstance(tc_val, dict) and tc_val.get("type") == "function" and isinstance(tc_val.get("function"), dict):
            b["tool_choice"] = {"type": "tool", "name": tc_val["function"].get("name")}
        elif isinstance(tc_val, dict):
            b["tool_choice"] = dict(tc_val)

    thinking = chat_body.get("thinking")
    if isinstance(thinking, dict):
        b["thinking"] = dict(thinking)
    if isinstance(chat_body.get("output_config"), dict):
        b["output_config"] = dict(chat_body["output_config"])

    # Anthropic forbids temperature when extended thinking is enabled
    if not b.get("thinking"):
        if "temperature" in chat_body and chat_body["temperature"] is not None:
            b["temperature"] = chat_body["temperature"]
    if isinstance(chat_body.get("stop"), list) and chat_body["stop"]:
        b["stop_sequences"] = list(chat_body["stop"])

    for fk in FORBIDDEN_OPENAI_TOP_LEVEL_KEYS:
        b.pop(fk, None)
    return b


def _anthropic_usage_to_chat(usage: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(usage, dict):
        return None
    base_in = int(usage.get("input_tokens") or 0)
    cache_read = int(usage.get("cache_read_input_tokens") or 0)
    cache_create = int(usage.get("cache_creation_input_tokens") or 0)
    total_in = base_in + cache_read + cache_create
    out_tok = int(usage.get("output_tokens") or 0)
    return {
        "prompt_tokens": total_in,
        "completion_tokens": out_tok,
        "total_tokens": total_in + out_tok,
        "prompt_tokens_details": {
            "cached_tokens": cache_read,
            "cache_creation_tokens": cache_create,
        },
        "completion_tokens_details": {"reasoning_tokens": 0},
    }


class ChatStream:
    def __init__(self, opts: BackendOptions, client: httpx.AsyncClient | None = None):
        self.opts = opts
        self._key = os.environ.get(opts.api_key_env) if opts.api_key_env else None
        if opts.api_key_env and not self._key:
            raise RuntimeError(f"environment variable {opts.api_key_env} is not set")
        headers = {"Content-Type": "application/json", **opts.extra_headers}
        if opts.api_mode == "anthropic":
            headers.setdefault("anthropic-version", "2023-06-01")
            if self._key:
                headers["x-api-key"] = self._key
        elif self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        timeout = httpx.Timeout(connect=opts.connect_timeout_s, read=opts.read_timeout_s, write=30.0, pool=10.0)
        self._client = client or httpx.AsyncClient(base_url=opts.base_url.rstrip("/"), headers=headers,
                                                   timeout=timeout,
                                                   limits=httpx.Limits(max_keepalive_connections=8,
                                                                       keepalive_expiry=opts.keepalive_s),
                                                   trust_env=opts.trust_env)
        self.active = 0                # completions in flight
        self.last_used = 0.0           # time.monotonic() of the last upstream traffic (completion or ping)
        self._ping_lock = asyncio.Lock()   # held by a keep-warm ping (see _after_ping)

    async def aclose(self) -> None:
        await self._client.aclose()

    def body(self, messages: list[dict[str, Any]], **params: Any) -> dict[str, Any]:
        """Request body: model + messages + call parameters, then the backend's ``extra_body`` merged on top
        (one level deep for dict values such as ``chat_template_kwargs``)."""
        b: dict[str, Any] = {"model": self.opts.model, "messages": messages, "stream": True,
                             **{k: v for k, v in params.items() if v is not None and k not in FORBIDDEN_OPENAI_TOP_LEVEL_KEYS}}
        for k, v in (self.opts.extra_body or {}).items():
            if k in FORBIDDEN_OPENAI_TOP_LEVEL_KEYS:
                continue
            if isinstance(v, dict) and isinstance(b.get(k), dict):
                b[k] = {**v, **b[k]}
            elif k not in b:
                b[k] = v
        for fk in FORBIDDEN_OPENAI_TOP_LEVEL_KEYS:
            b.pop(fk, None)
        return b

    async def stream(self, body: dict[str, Any], info: dict[str, Any] | None = None) -> AsyncIterator[Delta]:
        """Yields the deltas of one completion. ``info["attempts"]`` (if given) counts the connection attempts."""
        attempt = 0
        self.active += 1
        try:
            await self._after_ping()
            while True:
                attempt += 1
                if info is not None:
                    info["attempts"] = attempt
                try:
                    async with contextlib.aclosing(self._stream_once(body)) as once:   # closes the response on exit
                        async for d in once:
                            yield d
                    return
                except _ConnectFailed as e:
                    if attempt > max(0, self.opts.connect_retries):
                        raise UpstreamError(e.message) from e.__cause__
                    log.info("connection failed (%s); retry %d/%d", e.kind, attempt, self.opts.connect_retries)
                    await asyncio.sleep(self.opts.retry_backoff_s)   # a cancel here ends the request: no new attempt
        finally:
            self.active -= 1
            self.last_used = time.monotonic()

    async def _stream_once(self, body: dict[str, Any]) -> AsyncIterator[Delta]:
        if self.opts.api_mode == "responses":
            async for d in self._stream_once_responses(body):
                yield d
            return
        if self.opts.api_mode == "anthropic":
            async for d in self._stream_once_anthropic(body):
                yield d
            return
        entered = False   # set once the status line arrived: from then on nothing is retried
        try:
            async with self._client.stream("POST", "/chat/completions", json=body) as r:
                entered = True
                if r.status_code != 200:
                    raw = (await r.aread()).decode("utf-8", "replace")[:600]
                    raise UpstreamError(f"HTTP {r.status_code}: {_redact(raw, self._key)}")
                lines = r.aiter_lines()
                async for line in lines:
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        await self._drain(lines)
                        return
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError as e:
                        raise UpstreamError(f"bad stream chunk: {data[:200]}") from e
                    if "error" in obj and not obj.get("choices"):
                        err = obj["error"]
                        msg = err.get("message", err) if isinstance(err, dict) else err
                        raise UpstreamError(f"stream error: {_redact(str(msg), self._key)[:400]}")
                    yield _parse_chunk(obj)
        except CONNECT_ERRORS as e:
            msg = "timeout (ConnectTimeout)" if isinstance(e, httpx.TimeoutException) else \
                f"transport error ({type(e).__name__}: {_redact(str(e), self._key)})"
            if entered:
                raise UpstreamError(msg) from e
            raise _ConnectFailed(msg, type(e).__name__) from e
        except STALE_ERRORS as e:
            msg = f"transport error ({type(e).__name__}: {_redact(str(e), self._key)})"
            if entered:
                raise UpstreamError(msg) from e
            raise _ConnectFailed(msg, type(e).__name__) from e   # idle connection closed by the server: resend
        except httpx.TimeoutException as e:
            raise UpstreamError(f"timeout ({type(e).__name__})") from e
        except httpx.TransportError as e:
            raise UpstreamError(f"transport error ({type(e).__name__}: {_redact(str(e), self._key)})") from e

    async def _stream_once_responses(self, chat_body: dict[str, Any]) -> AsyncIterator[Delta]:
        req_body = _chat_to_responses_body(chat_body)
        entered = False
        fc_index_by_item: dict[str, int] = {}
        next_fc_idx = 0
        saw_fc = False
        try:
            async with self._client.stream("POST", "/responses", json=req_body) as r:
                entered = True
                if r.status_code != 200:
                    raw = (await r.aread()).decode("utf-8", "replace")[:600]
                    raise UpstreamError(f"HTTP {r.status_code}: {_redact(raw, self._key)}")
                lines = r.aiter_lines()
                async for line in lines:
                    if not line or line.startswith(":") or line.startswith("event:"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if not data or data == "[DONE]":
                        await self._drain(lines)
                        return
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError as e:
                        raise UpstreamError(f"bad responses chunk: {data[:200]}") from e
                    etype = obj.get("type")
                    if etype == "response.output_text.delta":
                        delta = obj.get("delta") or ""
                        if delta:
                            yield Delta(content=delta)
                    elif etype in ("response.reasoning_summary_text.delta", "response.reasoning_text.delta"):
                        delta = obj.get("delta") or ""
                        if delta:
                            yield Delta(reasoning=delta)
                    elif etype == "response.output_item.added":
                        item = obj.get("item") or {}
                        if item.get("type") == "function_call":
                            iid = str(item.get("id") or f"fc_{next_fc_idx}")
                            idx = next_fc_idx
                            next_fc_idx += 1
                            fc_index_by_item[iid] = idx
                            saw_fc = True
                            yield Delta(tool_calls=[ToolCallDelta(
                                index=idx,
                                id=str(item.get("call_id") or iid),
                                name=str(item.get("name") or ""),
                                arguments="",
)])
                    elif etype == "response.function_call_arguments.delta":
                        iid = str(obj.get("item_id") or "")
                        idx = fc_index_by_item.get(iid, max(0, next_fc_idx - 1))
                        delta = obj.get("delta") or ""
                        if delta:
                            yield Delta(tool_calls=[ToolCallDelta(index=idx, arguments=delta)])
                    elif etype in ("response.completed", "response.incomplete"):
                        resp_obj = obj.get("response") or {}
                        usage = _responses_usage_to_chat(resp_obj.get("usage"))
                        fr = "tool_calls" if saw_fc else ("length" if etype == "response.incomplete" else "stop")
                        yield Delta(finish_reason=fr, usage=usage)
                        await self._drain(lines)
                        return
                    elif etype in ("response.failed", "error"):
                        err = obj.get("error") or (obj.get("response") or {}).get("error") or obj
                        msg = err.get("message", err) if isinstance(err, dict) else err
                        raise UpstreamError(f"responses error: {_redact(str(msg), self._key)[:400]}")
        except CONNECT_ERRORS as e:
            msg = "timeout (ConnectTimeout)" if isinstance(e, httpx.TimeoutException) else \
                f"transport error ({type(e).__name__}: {_redact(str(e), self._key)})"
            if entered:
                raise UpstreamError(msg) from e
            raise _ConnectFailed(msg, type(e).__name__) from e
        except STALE_ERRORS as e:
            msg = f"transport error ({type(e).__name__}: {_redact(str(e), self._key)})"
            if entered:
                raise UpstreamError(msg) from e
            raise _ConnectFailed(msg, type(e).__name__) from e
        except httpx.TimeoutException as e:
            raise UpstreamError(f"timeout ({type(e).__name__})") from e
        except httpx.TransportError as e:
            raise UpstreamError(f"transport error ({type(e).__name__}: {_redact(str(e), self._key)})") from e

    async def _stream_once_anthropic(self, chat_body: dict[str, Any]) -> AsyncIterator[Delta]:
        req_body = _chat_to_anthropic_body(chat_body)
        entered = False
        block_to_tc_idx: dict[int, int] = {}
        tc_has_json: dict[int, bool] = {}
        next_tc_idx = 0
        saw_tc = False
        stop_reason: str | None = None
        usage_acc: dict[str, Any] = {}
        try:
            async with self._client.stream("POST", "/messages", json=req_body) as r:
                entered = True
                if r.status_code != 200:
                    raw = (await r.aread()).decode("utf-8", "replace")[:600]
                    raise UpstreamError(f"HTTP {r.status_code}: {_redact(raw, self._key)}")
                lines = r.aiter_lines()
                async for line in lines:
                    if not line or line.startswith(":") or line.startswith("event:"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if not data or data == "[DONE]":
                        await self._drain(lines)
                        return
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError as e:
                        raise UpstreamError(f"bad anthropic chunk: {data[:200]}") from e
                    etype = obj.get("type")
                    if etype == "message_start":
                        msg_u = (obj.get("message") or {}).get("usage")
                        if isinstance(msg_u, dict):
                            usage_acc.update(msg_u)
                    elif etype == "content_block_start":
                        bidx = int(obj.get("index", 0))
                        cb = obj.get("content_block") or {}
                        if cb.get("type") == "tool_use":
                            tc_idx = next_tc_idx
                            next_tc_idx += 1
                            block_to_tc_idx[bidx] = tc_idx
                            tc_has_json[tc_idx] = False
                            saw_tc = True
                            yield Delta(tool_calls=[ToolCallDelta(
                                index=tc_idx,
                                id=str(cb.get("id") or f"toolu_{tc_idx}"),
                                name=str(cb.get("name") or ""),
                                arguments="",
)])
                    elif etype == "content_block_delta":
                        bidx = int(obj.get("index", 0))
                        delta = obj.get("delta") or {}
                        dtype = delta.get("type")
                        if dtype == "text_delta":
                            txt = delta.get("text") or ""
                            if txt:
                                yield Delta(content=txt)
                        elif dtype == "thinking_delta":
                            th = delta.get("thinking") or ""
                            if th:
                                yield Delta(reasoning=th)
                        elif dtype == "input_json_delta":
                            pj = delta.get("partial_json") or ""
                            tc_idx = block_to_tc_idx.get(bidx, max(0, next_tc_idx - 1))
                            if pj:
                                tc_has_json[tc_idx] = True
                                yield Delta(tool_calls=[ToolCallDelta(index=tc_idx, arguments=pj)])
                    elif etype == "content_block_stop":
                        bidx = int(obj.get("index", 0))
                        if bidx in block_to_tc_idx:
                            tc_idx = block_to_tc_idx[bidx]
                            if not tc_has_json.get(tc_idx):
                                tc_has_json[tc_idx] = True
                                yield Delta(tool_calls=[ToolCallDelta(index=tc_idx, arguments="{}")])
                    elif etype == "message_delta":
                        delta = obj.get("delta") or {}
                        if delta.get("stop_reason"):
                            stop_reason = str(delta["stop_reason"])
                        if isinstance(obj.get("usage"), dict):
                            for uk, uv in obj["usage"].items():
                                if uv is not None:
                                    usage_acc[uk] = uv
                    elif etype == "message_stop":
                        fr = "length" if stop_reason == "max_tokens" else (
                            "tool_calls" if (saw_tc or stop_reason == "tool_use") else "stop"
)
                        yield Delta(finish_reason=fr, usage=_anthropic_usage_to_chat(usage_acc))
                        await self._drain(lines)
                        return
                    elif etype == "error":
                        err = obj.get("error") or obj
                        msg = err.get("message", err) if isinstance(err, dict) else err
                        raise UpstreamError(f"anthropic error: {_redact(str(msg), self._key)[:400]}")
        except CONNECT_ERRORS as e:
            msg = "timeout (ConnectTimeout)" if isinstance(e, httpx.TimeoutException) else \
                f"transport error ({type(e).__name__}: {_redact(str(e), self._key)})"
            if entered:
                raise UpstreamError(msg) from e
            raise _ConnectFailed(msg, type(e).__name__) from e
        except STALE_ERRORS as e:
            msg = f"transport error ({type(e).__name__}: {_redact(str(e), self._key)})"
            if entered:
                raise UpstreamError(msg) from e
            raise _ConnectFailed(msg, type(e).__name__) from e
        except httpx.TimeoutException as e:
            raise UpstreamError(f"timeout ({type(e).__name__})") from e
        except httpx.TransportError as e:
            raise UpstreamError(f"transport error ({type(e).__name__}: {_redact(str(e), self._key)})") from e

    async def _drain(self, lines: AsyncIterator[str]) -> None:
        """Read what follows ``[DONE]`` (the end of the chunked body) so httpx can put the connection back into
        its pool. Bounded: a server that keeps the body open only costs ``drain_timeout_s`` and the connection."""
        if self.opts.drain_timeout_s <= 0:
            return
        try:
            async with asyncio.timeout(self.opts.drain_timeout_s):
                async for _ in lines:
                    pass
        except (TimeoutError, httpx.HTTPError):
            pass

    async def _after_ping(self) -> None:
        """A completion that starts while a keep-warm ping is in flight waits for it (at most ``PING_WAIT_S``):
        the ping occupies the pooled connection, and sending at once would open a new, slow one. A ping takes
        0.2-0.3 s every ``keepwarm_s``, so this happens to about one turn in a hundred."""
        if not self._ping_lock.locked():
            return
        try:
            async with asyncio.timeout(PING_WAIT_S):
                async with self._ping_lock:
                    pass
        except TimeoutError:
            pass

    async def ping(self) -> float | None:
        """One keep-warm request on the pooled connection; returns its duration in ms, None when it failed.
        Any HTTP status counts: the point is traffic on the connection, not the answer."""
        t = time.monotonic()
        async with self._ping_lock:
            try:
                r = await self._client.get(self.opts.keepwarm_path, timeout=httpx.Timeout(PING_TIMEOUT_S))
                await r.aread()
            except httpx.HTTPError:
                return None
            finally:
                self.last_used = time.monotonic()
        return (time.monotonic() - t) * 1000


class KeepWarm:
    """Keeps the upstream connection hot while the worker is in use (``backend.keepwarm_s`` > 0; API backends).

    A reused connection that sat idle is still slow to answer: against api.deepseek.com (CloudFront in front of
    the API, measured 2026-11-11) the response headers came after about 280 ms when the connection had carried
    traffic in the last 20 s, about 470 ms after 60-150 s of silence, and about 680 ms on a new connection (the
    edge drops an idle one somewhere between 150 and 300 s). One small GET every ``keepwarm_s`` keeps the first
    case: first token 1063 / 1294 ms (p50 / p90) against 1240-1296 / 1533-1818 ms without it.

    ``touch(kind)`` is the worker socket's activity hook (``UdsServer.on_activity``): ``connect`` when a client
    connects, ``request`` for every request. Pings run while a client stays attached (``attached()`` > 0, i.e. a
    session uses this brain) or for ``keepwarm_linger_s`` after the last request; never while a completion is in
    flight, and only when the connection has been silent for a whole interval. A new session gets one ping
    right away (``SETTLE_S`` after it connects), so the connection is open before its first turn. The server's
    availability probes (connect, ``ping``, close within a few ms) are gone before the settle time and cause
    nothing."""

    SETTLE_S = 0.3

    def __init__(self, chat: ChatStream, attached: Callable[[], int] | None = None) -> None:
        self.chat, self.opts = chat, chat.opts
        self.attached = attached or (lambda: 0)
        self._last_request = float("-inf")
        self._task: asyncio.Task[None] | None = None
        self.pings = 0
        self.failures = 0

    @property
    def enabled(self) -> bool:
        return self.opts.keepwarm_s > 0

    def touch(self, kind: str = "request") -> None:
        if kind == "request":
            self._last_request = time.monotonic()
        if self.enabled and (self._task is None or self._task.done()):
            self._task = asyncio.get_running_loop().create_task(self._run())

    def wanted(self) -> bool:
        return self.attached() > 0 or time.monotonic() - self._last_request < self.opts.keepwarm_linger_s

    def due_in(self) -> float:
        """Seconds until the next ping is due (<= 0: now). A completion in flight postpones it."""
        if self.chat.active:
            return min(1.0, self.opts.keepwarm_s)
        return self.chat.last_used + self.opts.keepwarm_s - time.monotonic()

    async def _run(self) -> None:
        await asyncio.sleep(min(self.SETTLE_S, self.opts.keepwarm_s))
        while self.wanted():
            wait = self.due_in()
            if wait > 0:
                await asyncio.sleep(min(wait, self.opts.keepwarm_s))
                continue
            ms = await self.chat.ping()
            self.pings += 1
            if ms is None:
                self.failures += 1
            log.debug("keep-warm ping %s", "failed" if ms is None else f"{ms:.0f} ms")

    def close(self) -> None:
        if self._task is not None:
            self._task.cancel()


class _ConnectFailed(Exception):
    def __init__(self, message: str, kind: str) -> None:
        super().__init__(message)
        self.message, self.kind = message, kind


def _parse_chunk(obj: dict[str, Any]) -> Delta:
    d = Delta(usage=obj.get("usage"))
    for ch in obj.get("choices") or []:
        delta = ch.get("delta") or {}
        d.content += delta.get("content") or ""
        d.reasoning += delta.get("reasoning_content") or delta.get("reasoning") or ""
        for tc in delta.get("tool_calls") or []:
            fn = tc.get("function") or {}
            d.tool_calls.append(ToolCallDelta(index=int(tc.get("index", 0)), id=tc.get("id"),
                                              name=fn.get("name"), arguments=fn.get("arguments") or ""))
        if ch.get("finish_reason"):
            d.finish_reason = ch["finish_reason"]
    return d


def _has_lone_surrogate(obj: Any) -> bool:
    if isinstance(obj, str):
        return any(0xD800 <= ord(ch) <= 0xDFFF for ch in obj)
    if isinstance(obj, dict):
        return any(_has_lone_surrogate(k) or _has_lone_surrogate(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return any(_has_lone_surrogate(x) for x in obj)
    return False


def _all_finite_json(obj: Any) -> bool:
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, dict):
        return all(_all_finite_json(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_all_finite_json(x) for x in obj)
    return True


def _no_dup_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON object key: {k!r}")
        out[k] = v
    return out


class ToolCallAccumulator:
    """Joins streamed tool-call fragments (by ``index``) into complete calls with parsed arguments."""

    def __init__(self) -> None:
        self._calls: dict[int, dict[str, Any]] = {}
        self._order: list[int] = []
        self._emitted: set[int] = set()
        self._used_ids: set[str] = set()
        self._synth_counter: int = 0

    def _is_ready_object(self, i: int) -> bool:
        c = self._calls.get(i)
        if not c or not (c.get("name") or "").strip():
            return False
        raw = (c.get("arguments") or "").strip()
        if not raw or not raw.startswith("{"):
            return False
        try:
            args = json.loads(raw, object_pairs_hook=_no_dup_object_pairs)
        except (json.JSONDecodeError, ValueError):
            return False
        return isinstance(args, dict) and _all_finite_json(args) and not _has_lone_surrogate(args)

    def _alloc_id(self, explicit_id: str | None, index: int) -> str:
        sid = (explicit_id or "").strip()
        if sid:
            self._used_ids.add(sid)
            return sid
        reserved = set(self._used_ids)
        for other in self._calls.values():
            oid = (other.get("id") or "").strip()
            if oid:
                reserved.add(oid)
        while True:
            cand = f"call_auto_{index}_{self._synth_counter}"
            self._synth_counter += 1
            if cand not in reserved:
                self._used_ids.add(cand)
                return cand

    def add(self, d: ToolCallDelta) -> list[dict[str, Any]]:
        """Add one fragment; emits earlier indices only if already complete JSON objects (supports interleaved streaming)."""
        if d.index not in self._calls:
            self._calls[d.index] = {"id": None, "name": "", "arguments": ""}
            self._order.append(d.index)
        c = self._calls[d.index]
        if d.id:
            c["id"] = d.id
        if d.name and not c["name"]:   # the name comes whole in the first fragment (OpenAI, vLLM, DeepSeek, Ark)
            c["name"] = d.name
        c["arguments"] += d.arguments
        return [
            self._finish(i)
            for i in self._order
            if i < d.index and i not in self._emitted and self._is_ready_object(i)
        ]

    def finish_all(self) -> list[dict[str, Any]]:
        return [self._finish(i) for i in self._order if i not in self._emitted]

    @property
    def started(self) -> bool:
        return bool(self._order)

    def _finish(self, i: int) -> dict[str, Any]:
        self._emitted.add(i)
        c = self._calls[i]
        raw = c["arguments"].strip()
        out: dict[str, Any] = {"id": self._alloc_id(c["id"], i), "name": c["name"]}
        if not raw:
            out["arguments"] = None
            out["arguments_raw"] = raw
            out["error"] = "arguments are empty"
            return out
        try:
            args = json.loads(raw, object_pairs_hook=_no_dup_object_pairs)
            if not isinstance(args, dict):
                out["arguments"] = None
                out["arguments_raw"] = raw
                out["error"] = "arguments must be a JSON object"
            elif not _all_finite_json(args):
                out["arguments"] = None
                out["arguments_raw"] = raw
                out["error"] = "arguments contain non-finite numbers"
            elif _has_lone_surrogate(args):
                out["arguments"] = None
                out["arguments_raw"] = raw
                out["error"] = "arguments contain invalid Unicode surrogates"
            else:
                out["arguments"] = args
                out["arguments_raw"] = raw
        except (json.JSONDecodeError, ValueError):
            out["arguments"] = None
            out["arguments_raw"] = raw
            out["error"] = "arguments are not valid JSON"
        return out
