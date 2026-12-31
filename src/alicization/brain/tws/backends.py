"""Local serving backends for Training-Free Think-While-Speaking (TWS).

Two open-source Alicization-native local protocols share one async ``TwsBackend`` interface:
  1. ``VllmCompletionBackend`` (``vllm_completions``) — local vLLM ``/v1/completions`` for text
     cascade reasoning models (Qwen3.8-27B / Qwen3.6 / Qwen3) with Automatic Prefix Caching.
  2. ``VllmOmniAudioBackend``  (``vllm_omni_chat``)   — local vLLM-Omni ``/v1/chat/completions``
     for native audio reasoning models (``fishaudio/realtime1-mini-thinker``) using
     ``input_audio`` + ``continue_final_message`` + Automatic Prefix Caching.

Hardening invariants:
  * Explicit terminal-frame enforcement: premature EOF without a finish_reason / [DONE] raises
    ``UpstreamError`` instead of pretending the reply ended normally.
  * Immediate loop exit on terminal frame (never stall waiting for server socket EOF).
  * Separate request-submitted, HTTP-200 active-generation, terminal-ok, and terminal-error
    lifecycle counters so connection stalls never claim active-generation credit and transport
    failures never disappear into clean playback-only states (R9-P1-07 / R9-P2-10).
  * Trusted ChatML serialization neutralizing special message-boundary tokens from untrusted
    message or tool-schema fields (R9-P2-12).
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
import numpy as np

from alicization.brain.openai_stream import BackendOptions, ToolCallAccumulator, ToolCallDelta, UpstreamError
from alicization.brain.tws.config import TwsConfig, validate_think_delimiters
from alicization.brain.tws.pace import OPEN_THINK_GUARD, SPOKEN_STYLE, estimate_tokens, norm_lang
from alicization.brain.tws.spoken import PublicTextFilter, all_json_values_finite

log = logging.getLogger("tws.backends")

VALID_TERMINAL_FINISH_REASONS = frozenset({"stop", "length", "tool_calls", "function_call"})
_SSE_DONE_SENTINEL = "__sse_done__"


def _accepts_done_sentinel(fn: Any) -> bool:
    try:
        return "emit_done_sentinel" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


_OMNI_CONTROL_TOKENS: tuple[str, ...] = (
    "<|im_start|>",
    "<|im_end|>",
    "<|role_end|>",
    "<|endoftext|>",
    "<think>",
    "</think>",
    "<|audio_bos|>",
    "<|audio_eos|>",
    "<|AUDIO|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|audio_pad|>",
    "<|vision_start|>",
    "<|vision_end|>",
)


def _consume_task_exc(task: asyncio.Task[Any]) -> None:
    if task.cancelled():
        return
    with contextlib.suppress(BaseException):
        task.exception()


async def _next_sse_line_bounded(
    line_iter: AsyncIterator[str],
    deadline: float | None,
) -> tuple[bool, str]:
    """Read next SSE line; when ``deadline`` is set (optional trailing usage wait), bound by wall-clock deadline (RT-P0-03)."""
    if deadline is None:
        try:
            return True, await line_iter.__anext__()
        except StopAsyncIteration:
            return False, ""
    remaining = deadline - time.monotonic()
    if remaining <= 0.0:
        return False, ""
    task: asyncio.Task[str] = asyncio.create_task(line_iter.__anext__())
    _done, pending = await asyncio.wait({task}, timeout=remaining)
    if pending:
        task.cancel()
        await asyncio.wait({task}, timeout=min(0.02, max(0.005, remaining * 0.1)))
        if not task.done():
            task.add_done_callback(_consume_task_exc)
        else:
            _consume_task_exc(task)
        return False, ""
    if task.cancelled():
        return False, ""
    exc = task.exception()
    if exc is not None:
        if isinstance(exc, StopAsyncIteration):
            return False, ""
        raise exc
    return True, task.result()


def resolve_effective_tools(
    tools: list[dict[str, Any]] | None,
    tool_choice: Any = None,
) -> tuple[list[dict[str, Any]] | None, Any, set[str]]:
    """Resolve OpenAI ``tools`` + ``tool_choice`` into ``(effective_tools, outbound_choice, allowed_names)`` (R10-P1-01 / RT-P1-06)."""
    if not tools:
        if tool_choice is None or tool_choice in ("none", "auto"):
            return None, ("none" if tool_choice == "none" else None), set()
        if tool_choice == "required":
            raise ValueError("tool_choice='required' requires at least one offered tool")
        if isinstance(tool_choice, dict):
            raise ValueError(f"named tool_choice {tool_choice!r} requires offered tools")
        raise ValueError(f"unsupported tool_choice: {tool_choice!r}")

    offered: dict[str, dict[str, Any]] = {}
    ordered_tools: list[dict[str, Any]] = []
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"].strip():
            name = fn["name"].strip()
            if name not in offered:
                offered[name] = t
                ordered_tools.append(t)

    if tool_choice == "none":
        return None, "none", set()
    if tool_choice is None or tool_choice == "auto":
        return (ordered_tools or None), ("auto" if ordered_tools else None), set(offered.keys())
    if tool_choice == "required":
        if not offered:
            raise ValueError("tool_choice='required' requires at least one valid offered tool")
        return ordered_tools, "required", set(offered.keys())
    if isinstance(tool_choice, dict):
        fn_spec = tool_choice.get("function") if isinstance(tool_choice.get("function"), dict) else tool_choice
        target = fn_spec.get("name") if isinstance(fn_spec, dict) else None
        if not isinstance(target, str) or not target.strip():
            raise ValueError(f"invalid dict tool_choice without function name: {tool_choice!r}")
        tname = target.strip()
        if tname not in offered:
            raise ValueError(f"named tool_choice {tname!r} is not in offered tools")
        return [offered[tname]], {"type": "function", "function": {"name": tname}}, {tname}
    raise ValueError(f"unsupported tool_choice: {tool_choice!r}")


# ------------------------------------------------------------------ shared contracts
@dataclass
class TurnContext:
    """Immutable turn inputs shared by F and all A forks within one ``respond`` call."""

    messages: list[dict[str, Any]]
    lang: str = "ja"
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    max_output_tokens: int | None = None
    stream_usage: bool = False
    audio16k: np.ndarray | None = None
    sampling: dict[str, Any] = field(default_factory=dict)
    stop: tuple[str, ...] = ()
    after_cut: bool = False
    is_tool_continuation: bool = False


@dataclass
class StreamPiece:
    """One incremental chunk from F or A."""

    reasoning: str = ""
    text: str = ""
    tokens: int = 0
    reasoning_tokens: int | None = None         # exact/estimated reasoning tokens when same frame holds both
    text_tokens: int | None = None              # exact/estimated answer tokens when same frame holds both
    boundary_token_offset: int | None = None    # exact 1-based token offset of last thought boundary in this frame
    pending_dot_token_offset: int | None = None # exact 1-based token offset of trailing `<digit>.` pending resolution
    token_char_ends: tuple[int, ...] | None = None  # optional cumulative char ends in `text` per decoded token
    think_closed: bool = False                  # F decoded </think> (natural model closure)
    finish_reason: str | None = None
    stream_done: bool = False                   # clean SSE [DONE] received before async HTTP cleanup
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, Any] | None = None


class TwsBackend(Protocol):
    async def stream_think(
        self,
        ctx: TurnContext,
        *,
        max_tokens: int,
        temperature: float,
    ) -> AsyncIterator[StreamPiece]: ...

    async def stream_speak(
        self,
        ctx: TurnContext,
        *,
        kind: str,                              # answer | opener | think | final | probe
        thought: str,
        spoken: str,
        prompt_note: str,
        max_tokens: int,
        temperature: float,
    ) -> AsyncIterator[StreamPiece]: ...

    async def probe_once(
        self,
        ctx: TurnContext,
        *,
        thought: str,
        question: str,
    ) -> str: ...

    async def aclose(self) -> None: ...


class ThinkTagSplitter:
    """Depth-aware splitter for a raw Formulation stream starting inside ``<think>``.

    Tracks nested ``open_tag`` / ``close_tag`` (plus default ``<think>``/``</think>`` when distinct)
    starting from implicit depth 1, so inner nested ``</think>`` tags NEVER prematurely leak outer
    private reasoning into the answer stream. Optionally strips a leading ``open_tag`` even when
    split across SSE chunks.
    """

    def __init__(self, close_tag: str = "</think>", open_tag: str = "<think>", strip_open: bool = False) -> None:
        self._pairs: tuple[tuple[str, str], ...] = validate_think_delimiters(open_tag, close_tag)
        self.close_tag = close_tag
        self.open_tag = open_tag
        self.strip_open = strip_open
        self._head_checked = not strip_open
        self._head_buf = ""
        self._strip_post_open_nl = False
        self._strip_post_close_nl = False
        self._stack: list[tuple[str, str]] = [(open_tag, close_tag)]
        self.closed = False
        self.pending = ""

    @property
    def depth(self) -> int:
        return len(self._stack)

    def push(self, piece: str) -> tuple[str, bool, str]:
        """Returns ``(reasoning_delta, just_closed, text_delta)``."""
        if not piece:
            return "", False, ""
        if not self._head_checked:
            self._head_buf += piece
            trimmed = self._head_buf.lstrip(" \t\r\n")
            if not trimmed:
                return "", False, ""
            if trimmed.startswith(self.open_tag):
                self._head_checked = True
                self._strip_post_open_nl = True
                piece = trimmed[len(self.open_tag) :]
                self._head_buf = ""
            elif self.open_tag.startswith(trimmed):
                return "", False, ""
            else:
                self._head_checked = True
                piece = self._head_buf
                self._head_buf = ""
        if self._strip_post_open_nl and not self.closed:
            piece = piece.lstrip("\r\n")
            if not piece:
                return "", False, ""
            self._strip_post_open_nl = False
        if self.closed:
            if self._strip_post_close_nl:
                piece = piece.lstrip("\r\n")
                if not piece:
                    return "", False, ""
                self._strip_post_close_nl = False
            return "", False, piece
        s = self.pending + piece
        self.pending = ""
        r_parts: list[str] = []
        i = 0
        n = len(s)
        while i < n and not self.closed:
            _cur_open, cur_close = self._stack[-1]
            best_idx = -1
            best_kind = ""
            best_pair: tuple[str, str] | None = None
            best_len = 0
            c_idx = s.find(cur_close, i)
            if c_idx >= 0:
                best_idx = c_idx
                best_kind = "close"
                best_len = len(cur_close)
            for pair in self._pairs:
                op = pair[0]
                o_idx = s.find(op, i)
                if o_idx >= 0 and (
                    best_idx < 0 or o_idx < best_idx or (o_idx == best_idx and len(op) > best_len)
                ):
                    best_idx = o_idx
                    best_kind = "open"
                    best_pair = pair
                    best_len = len(op)
            if best_idx >= 0:
                cands = (cur_close, *(op for op, _cl in self._pairs))
                earliest_partial = -1
                for tag in cands:
                    for k in range(1, len(tag)):
                        if s.endswith(tag[:k]):
                            p_start = n - k
                            if i <= p_start < best_idx and (earliest_partial < 0 or p_start < earliest_partial):
                                earliest_partial = p_start
                if earliest_partial >= 0:
                    r_parts.append(s[i:earliest_partial])
                    self.pending = s[earliest_partial:]
                    break
                if best_kind == "open" and best_pair is not None:
                    r_parts.append(s[i : best_idx + best_len])
                    self._stack.append(best_pair)
                    i = best_idx + best_len
                    continue
                # Matching closing tag for current top frame
                r_parts.append(s[i:best_idx])
                self._stack.pop()
                i = best_idx + best_len
                if not self._stack:
                    self.closed = True
                    raw_after = s[i:]
                    after = raw_after.lstrip("\r\n")
                    # Persist post-close newline stripping across frames until first non-newline char (R10-P2-03).
                    self._strip_post_close_nl = not bool(after)
                    return "".join(r_parts), True, after
                # Inner nested close: keep tag in reasoning and continue inside outer span
                r_parts.append(cur_close)
                continue
            rem = s[i:]
            hold = 0
            cands = (cur_close, *(op for op, _cl in self._pairs))
            for tag in cands:
                for k in range(1, len(tag)):
                    if rem.endswith(tag[:k]):
                        hold = max(hold, k)
            if hold:
                r_parts.append(rem[:-hold])
                self.pending = rem[-hold:]
            else:
                r_parts.append(rem)
            break
        return "".join(r_parts), False, ""

    def flush(self) -> tuple[str, str]:
        p = self._head_buf + self.pending
        self._head_buf = self.pending = ""
        if not p:
            return "", ""
        return ("", p) if self.closed else (p, "")


# ------------------------------------------------------------------ deterministic ChatML renderer (Qwen3/3.6/3.8)
def _sanitize_chatml_text(text: str, boundary_tokens: Sequence[str]) -> str:
    """Neutralize special ChatML message-boundary spellings inside untrusted text/tool fields (R9-P2-12)."""
    if not text:
        return ""
    out = text
    for tok in sorted(set(t for t in boundary_tokens if t), key=len, reverse=True):
        if tok in out:
            if len(tok) >= 2:
                out = out.replace(tok, tok[0] + "\u200b" + tok[1:])
            else:
                out = out.replace(tok, "")
    return out


def _sanitize_json_obj(obj: Any, boundary_tokens: Sequence[str]) -> Any:
    if isinstance(obj, str):
        return _sanitize_chatml_text(obj, boundary_tokens)
    if isinstance(obj, list):
        return [_sanitize_json_obj(x, boundary_tokens) for x in obj]
    if isinstance(obj, dict):
        return {
            _sanitize_chatml_text(str(k), boundary_tokens): _sanitize_json_obj(v, boundary_tokens)
            for k, v in obj.items()
        }
    return obj


def _render_tools_block(
    tools: list[dict[str, Any]],
    tool_format: str,
    boundary_tokens: Sequence[str],
    tool_choice: Any = None,
) -> str:
    if not tools:
        return ""
    forced_name: str | None = None
    if isinstance(tool_choice, dict):
        fn_spec = tool_choice.get("function") if isinstance(tool_choice.get("function"), dict) else tool_choice
        if isinstance(fn_spec, dict) and isinstance(fn_spec.get("name"), str) and fn_spec["name"].strip():
            forced_name = _sanitize_chatml_text(fn_spec["name"].strip(), boundary_tokens)
    must_call = tool_choice == "required" or forced_name is not None
    if tool_format == "qwen3_coder":
        blocks: list[str] = []
        for t in tools:
            fn = t.get("function") if isinstance(t, dict) else None
            if not isinstance(fn, dict):
                continue
            name = _sanitize_chatml_text(str(fn.get("name") or ""), boundary_tokens)
            desc = _sanitize_chatml_text(str(fn.get("description") or ""), boundary_tokens)
            params = fn.get("parameters") or {}
            props = params.get("properties") or {}
            req = set(params.get("required") or ())
            lines = [f"<function>\n<name>{name}</name>\n<description>{desc}</description>\n<parameters>"]
            for pk, pv in props.items():
                if not isinstance(pv, dict):
                    continue
                pk_s = _sanitize_chatml_text(str(pk), boundary_tokens)
                ptype = _sanitize_chatml_text(str(pv.get("type", "string")), boundary_tokens)
                pdesc = _sanitize_chatml_text(str(pv.get("description", "")), boundary_tokens)
                p_req = " (required)" if pk in req else ""
                # Preserve recursive schema constraints (enum, array items, nested object properties/required)
                # so /v1/completions prompts never lose grading-critical nested keys or enum values.
                extra_schema: dict[str, Any] = {}
                for sk in ("enum", "items", "properties", "required", "additionalProperties", "default"):
                    if sk in pv and (pv[sk] is not None or sk == "default"):
                        extra_schema[sk] = pv[sk]
                if extra_schema:
                    schema_str = json.dumps(_sanitize_json_obj(extra_schema, boundary_tokens), ensure_ascii=False)
                    pdesc = f"{pdesc} [schema: {schema_str}]" if pdesc else f"[schema: {schema_str}]"
                lines.append(
                    f"<parameter>\n<name>{pk_s}</name>\n<type>{ptype}{p_req}</type>\n"
                    f"<description>{pdesc}</description>\n</parameter>"
                )
            lines.append("</parameters>\n</function>")
            blocks.append("\n".join(lines))
        if forced_name is not None:
            directive = f"You MUST call the function `{forced_name}` and ONLY reply in the following format:\n"
        elif must_call:
            directive = "You MUST call one of the above functions and ONLY reply in the following format:\n"
        else:
            directive = "If you choose to call a function ONLY reply in the following format:\n"
        return (
            "\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
            + "\n".join(blocks)
            + f"\n</tools>\n\n{directive}"
            "<tool_call>\n<function=example_function_name>\n"
            "<parameter=example_parameter_1>value</parameter>\n</function>\n</tool_call>"
        )
    # Hermes JSON tool format
    rendered = "\n".join(
        json.dumps(_sanitize_json_obj(t, boundary_tokens), ensure_ascii=False) for t in tools
    )
    if forced_name is not None:
        header = f"You MUST call the function `{forced_name}` to assist with the user query.\n"
    elif must_call:
        header = "You MUST call one or more of the following functions to assist with the user query.\n"
    else:
        header = "You may call one or more functions to assist with the user query.\n"
    return (
        f"\n\n# Tools\n\n{header}"
        f"<tools>\n{rendered}\n</tools>\n\n"
        'For each function call, return a json object within <tool_call></tool_call> XML tags:\n'
        '<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
    )


def _format_assistant_tool_call(tc: dict[str, Any], tool_format: str, boundary_tokens: Sequence[str]) -> str:
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
    name = _sanitize_chatml_text(str(fn.get("name") or ""), boundary_tokens)
    raw_args = fn.get("arguments")
    if isinstance(raw_args, str):
        try:
            args_obj = json.loads(raw_args) if raw_args.strip() else {}
        except json.JSONDecodeError:
            args_obj = {}
    elif isinstance(raw_args, dict):
        args_obj = raw_args
    else:
        args_obj = {}
    safe_args = _sanitize_json_obj(args_obj, boundary_tokens)
    if tool_format == "qwen3_coder":
        params = "".join(
            f"\n<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}\n</parameter>"
            for k, v in (safe_args.items() if isinstance(safe_args, dict) else ())
        )
        return f"<tool_call>\n<function={name}>{params}\n</function>\n</tool_call>"
    payload = json.dumps({"name": name, "arguments": safe_args}, ensure_ascii=False)
    return f"<tool_call>\n{payload}\n</tool_call>"


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for p in content:
            if isinstance(p, dict) and p.get("type") == "text":
                parts.append(str(p.get("text") or ""))
            elif isinstance(p, str):
                parts.append(p)
        return "\n".join(parts)
    return "" if content is None else str(content)


def render_chatml_prompt(
    messages: Sequence[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    tool_format: str = "qwen3_coder",
    im_start: str = "<|im_start|>",
    im_end: str = "<|im_end|>",
    think_open: str = "<think>",
    think_close: str = "</think>",
) -> str:
    """Deterministically render OpenAI chat messages into raw Qwen3 ChatML ending with assistant open.

    All untrusted message text, role names, tool responses, and tool schemas pass through a single
    serialization boundary neutralizing configured ChatML & reasoning boundary markers (R9-P2-12).
    """
    boundary_tokens = tuple(
        dict.fromkeys((im_start, im_end, think_open, think_close, "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"))
    )
    tool_block = _render_tools_block(tools or [], tool_format, boundary_tokens, tool_choice=tool_choice) if tools else ""
    out: list[str] = []
    has_system = bool(messages) and messages[0].get("role") == "system"
    if not has_system and tool_block:
        out.append(f"{im_start}system\n{tool_block.lstrip()}{im_end}\n")
    for idx, m in enumerate(messages):
        raw_role = str(m.get("role") or "user")
        role = raw_role if raw_role in ("system", "user", "assistant", "tool") else "user"
        text = _sanitize_chatml_text(_content_to_text(m.get("content")), boundary_tokens)
        if idx == 0 and role == "system" and tool_block:
            text = text.rstrip() + tool_block
        if role == "assistant" and m.get("tool_calls"):
            calls_txt = "\n".join(
                _format_assistant_tool_call(tc, tool_format, boundary_tokens) for tc in m["tool_calls"]
            )
            body = f"{text}\n{calls_txt}" if text else calls_txt
            out.append(f"{im_start}assistant\n{body}{im_end}\n")
        elif role == "tool":
            out.append(f"{im_start}user\n<tool_response>\n{text}\n</tool_response>{im_end}\n")
        else:
            out.append(f"{im_start}{role}\n{text}{im_end}\n")
    out.append(f"{im_start}assistant\n")
    return "".join(out)


def _build_httpx_client(opts: BackendOptions, tws: TwsConfig, *, base_url_override: str | None = None) -> httpx.AsyncClient:
    headers = {"Content-Type": "application/json", **opts.extra_headers}
    timeout = httpx.Timeout(
        connect=max(opts.connect_timeout_s, 15.0),
        read=max(opts.read_timeout_s, tws.stream_read_timeout_s),
        write=60.0,
        pool=30.0,
    )
    return httpx.AsyncClient(
        base_url=(base_url_override or opts.base_url).rstrip("/"),
        headers=headers,
        timeout=timeout,
        limits=httpx.Limits(max_connections=32, max_keepalive_connections=16, keepalive_expiry=opts.keepalive_s),
        trust_env=opts.trust_env,
    )


# ------------------------------------------------------------------ 1) Local vLLM /v1/completions (Qwen3.8-27B)
class VllmCompletionBackend:
    """In-place dual-stream backend over local vLLM ``/v1/completions`` (Automatic Prefix Caching)."""

    def __init__(
        self,
        opts: BackendOptions,
        tws: TwsConfig,
        *,
        sampling_keys: Sequence[str] = ("temperature", "top_p", "top_k", "repetition_penalty", "seed"),
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.opts = opts
        self.tws = tws
        self.sampling_keys = tuple(sampling_keys)
        self._owns_client = client is None
        self._client = client or _build_httpx_client(opts, tws)
        self._in_flight_submitted: int = 0
        self._active_generations: int = 0
        self._terminal_ok_count: int = 0
        self._terminal_error_count: int = 0
        self._last_terminal_error: str = ""
        self._trailing_usage_timeout_s: float = 1.0
        self._locked_tool_drops_total: int = 0

    def _on_locked_tool_deltas(self, ctx: TurnContext, kind: str, tcs: Sequence[ToolCallDelta]) -> None:
        """Hook invoked right before dropping server-emitted structured tool deltas under lock_tool_execution."""
        if tcs:
            self._locked_tool_drops_total += len(tcs)

    def active_generation_count(self) -> int:
        """Return count of HTTP-200-accepted vLLM completion streams currently awaiting active model generation."""
        return self._active_generations

    @property
    def active_generations(self) -> int:
        return self._active_generations

    def reset_lifecycle_counters(self) -> None:
        self._terminal_ok_count = 0
        self._terminal_error_count = 0
        self._last_terminal_error = ""

    def generation_lifecycle_snapshot(self) -> dict[str, Any]:
        """Return distinct request-submitted, accepted-active, terminal-ok, and terminal-error states (R9-P1-07 / R9-P2-10)."""
        return {
            "in_flight_submitted": self._in_flight_submitted,
            "active_generations": self._active_generations,
            "terminal_ok_count": self._terminal_ok_count,
            "terminal_error_count": self._terminal_error_count,
            "last_terminal_error": self._last_terminal_error,
        }

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _boundary_tokens(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys((
                self.tws.im_start,
                self.tws.im_end,
                self.tws.think_open,
                self.tws.think_close,
                *_OMNI_CONTROL_TOKENS,
            ))
        )

    def _base_prompt(self, ctx: TurnContext) -> str:
        # Reject audio-only user messages on the text completion backend instead of silently dropping audio (R10-P2-05).
        for m in ctx.messages:
            if m.get("role") != "user":
                continue
            c = m.get("content")
            if isinstance(c, list):
                has_aud = any(isinstance(p, dict) and p.get("type") in ("input_audio", "audio_16k") for p in c)
                has_txt = any(
                    (isinstance(p, dict) and p.get("type") == "text" and str(p.get("text") or "").strip())
                    or (isinstance(p, str) and p.strip())
                    for p in c
                )
                if has_aud and not has_txt:
                    raise ValueError(
                        "VllmCompletionBackend cannot accept audio-only user messages without an ASR transcript"
                    )
        eff_tools, eff_choice, _allowed = resolve_effective_tools(ctx.tools, ctx.tool_choice)
        return render_chatml_prompt(
            ctx.messages,
            tools=eff_tools,
            tool_choice=eff_choice,
            tool_format=self.tws.tool_format,
            im_start=self.tws.im_start,
            im_end=self.tws.im_end,
            think_open=self.tws.think_open,
            think_close=self.tws.think_close,
        )

    def _completion_body(
        self,
        prompt: str,
        *,
        max_tokens: int,
        temperature: float,
        stop: Sequence[str],
        sampling: dict[str, Any],
        stream_usage: bool = False,
    ) -> dict[str, Any]:
        if "n" in sampling and sampling["n"] not in (None, 1):
            raise ValueError(f"TWS requires n == 1, got sampling['n']={sampling['n']!r}")
        if (self.opts.extra_body or {}).get("n") not in (None, 1):
            raise ValueError(f"TWS requires n == 1, got extra_body['n']={self.opts.extra_body.get('n')!r}")
        body: dict[str, Any] = {
            "model": self.opts.model,
            "prompt": prompt,
            "stream": True,
            "n": 1,
            "max_tokens": max(1, int(max_tokens)),
            "temperature": float(temperature),
            "skip_special_tokens": False,
        }
        if stream_usage:
            body["stream_options"] = {"include_usage": True}
        stops = list(dict.fromkeys([s for s in stop if s]))
        if stops:
            body["stop"] = stops
        _COMPLETION_RESERVED = frozenset({
            "model", "prompt", "messages", "stream", "n", "max_tokens", "max_completion_tokens",
            "temperature", "skip_special_tokens", "stream_options", "stop",
            "tools", "tool_choice", "functions", "function_call",
            "chat_template_kwargs", "continue_final_message", "add_generation_prompt", "echo",
        })
        for k in self.sampling_keys:
            if k in _COMPLETION_RESERVED:
                continue
            if k in sampling and sampling[k] is not None:
                body[k] = sampling[k]
        return body

    async def _stream_completion(
        self,
        body: dict[str, Any],
        *,
        emit_done_sentinel: bool = False,
    ) -> AsyncIterator[tuple[str, str | None, dict[str, Any] | None]]:
        saw_terminal = False
        gen_active = False
        recorded_terminal = False
        self._in_flight_submitted += 1

        def _mark_gen_inactive() -> None:
            nonlocal gen_active
            if gen_active:
                gen_active = False
                self._active_generations = max(0, self._active_generations - 1)

        def _record_ok() -> None:
            nonlocal recorded_terminal
            if not recorded_terminal:
                recorded_terminal = True
                self._terminal_ok_count += 1

        def _record_err(msg: str) -> None:
            nonlocal recorded_terminal
            if not recorded_terminal:
                recorded_terminal = True
                self._terminal_error_count += 1
                self._last_terminal_error = msg[:300]

        try:
            async with self._client.stream("POST", "/completions", json=body) as r:
                try:
                    if r.status_code != 200:
                        raw = (await r.aread()).decode("utf-8", "replace")[:600]
                        err = f"vLLM /completions HTTP {r.status_code}: {raw}"
                        _record_err(err)
                        raise UpstreamError(err)
                    # Only credit active model generation AFTER server accepts request with HTTP 200 (R9-P2-10).
                    gen_active = True
                    self._active_generations += 1
                    expect_trailing_usage = bool((body.get("stream_options") or {}).get("include_usage"))
                    saw_choice_finish = False
                    trailing_frames = 0
                    trailing_raw_lines = 0
                    trailing_deadline: float | None = None
                    line_iter = r.aiter_lines().__aiter__()
                    while True:
                        try:
                            has_line, line = await _next_sse_line_bounded(line_iter, trailing_deadline)
                        except httpx.HTTPError:
                            if saw_choice_finish:
                                return
                            raise
                        if not has_line:
                            break
                        if saw_choice_finish:
                            trailing_raw_lines += 1
                            if trailing_raw_lines > 32 or (
                                trailing_deadline is not None and time.monotonic() >= trailing_deadline
                            ):
                                return
                        if not line or line.startswith(":"):
                            continue
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            saw_terminal = True
                            _mark_gen_inactive()
                            _record_ok()
                            if emit_done_sentinel and not saw_choice_finish:
                                yield "", _SSE_DONE_SENTINEL, None
                            return
                        try:
                            obj = json.loads(data)
                        except json.JSONDecodeError as e:
                            if saw_choice_finish:
                                return
                            _mark_gen_inactive()
                            err = f"bad completion chunk: {data[:200]}"
                            _record_err(err)
                            raise UpstreamError(err) from e
                        if not isinstance(obj, dict):
                            if saw_choice_finish:
                                return
                            _mark_gen_inactive()
                            err = f"bad completion chunk type {type(obj).__name__}: {data[:200]}"
                            _record_err(err)
                            raise UpstreamError(err)
                        if "error" in obj and not obj.get("choices"):
                            if saw_choice_finish:
                                return
                            _mark_gen_inactive()
                            err = f"completion stream error: {str(obj['error'])[:400]}"
                            _record_err(err)
                            raise UpstreamError(err)
                        usage = obj.get("usage")
                        choices = obj.get("choices") or []
                        if saw_choice_finish:
                            if usage:
                                yield "", None, usage
                                return
                            trailing_frames += 1
                            if trailing_frames >= 4:
                                return
                            continue
                        for ch in choices:
                            if int(ch.get("index", 0)) != 0:
                                _mark_gen_inactive()
                                err = f"unexpected multi-choice completion index {ch.get('index')!r}"
                                _record_err(err)
                                raise UpstreamError(err)
                            txt = ch.get("text") or ""
                            fr = ch.get("finish_reason")
                            if fr:
                                if fr not in VALID_TERMINAL_FINISH_REASONS:
                                    _mark_gen_inactive()
                                    err = f"completion stream non-success finish_reason={fr!r}"
                                    _record_err(err)
                                    raise UpstreamError(err)
                                saw_terminal = True
                                saw_choice_finish = True
                                _mark_gen_inactive()
                                _record_ok()
                            yield txt, fr, usage
                            if fr:
                                if not expect_trailing_usage or usage is not None:
                                    return
                                trailing_deadline = time.monotonic() + max(0.05, float(self._trailing_usage_timeout_s))
                                break
                        if usage and not choices:
                            yield "", None, usage
                    _mark_gen_inactive()
                except httpx.HTTPError as e:
                    _mark_gen_inactive()
                    err = f"vLLM /completions transport error ({type(e).__name__}: {e})"
                    _record_err(err)
                    raise UpstreamError(err) from e
                except BaseException:
                    _mark_gen_inactive()
                    raise
        except httpx.HTTPError as e:
            _mark_gen_inactive()
            err = f"vLLM /completions transport error ({type(e).__name__}: {e})"
            _record_err(err)
            raise UpstreamError(err) from e
        finally:
            _mark_gen_inactive()
            self._in_flight_submitted = max(0, self._in_flight_submitted - 1)
        if not saw_terminal:
            err = "vLLM /completions stream ended before terminal frame"
            _record_err(err)
            raise UpstreamError(err)

    async def stream_think(
        self,
        ctx: TurnContext,
        *,
        max_tokens: int,
        temperature: float,
    ) -> AsyncIterator[StreamPiece]:
        base_prompt = self._base_prompt(ctx)
        prompt = f"{base_prompt}{self.tws.think_open}\n" if self.tws.prompt_prefills_think_open else base_prompt
        body = self._completion_body(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stop=(self.tws.im_end, *ctx.stop),
            sampling=ctx.sampling,
            stream_usage=ctx.stream_usage,
        )
        splitter = ThinkTagSplitter(
            self.tws.think_close,
            self.tws.think_open,
            strip_open=not self.tws.prompt_prefills_think_open,
        )
        flushed_done = False
        _sc_kw = {"emit_done_sentinel": True} if _accepts_done_sentinel(self._stream_completion) else {}
        async with contextlib.aclosing(self._stream_completion(body, **_sc_kw)) as inner:
            async for txt, fr, usage in inner:
                if fr == _SSE_DONE_SENTINEL:
                    flushed_done = True
                    rem_r, rem_t = splitter.flush()
                    if rem_r:
                        r_toks = estimate_tokens(rem_r)
                        yield StreamPiece(
                            reasoning=rem_r,
                            tokens=r_toks,
                            reasoning_tokens=r_toks,
                            text_tokens=0,
                            stream_done=(not rem_t),
                        )
                    if rem_t:
                        t_toks = estimate_tokens(rem_t)
                        yield StreamPiece(
                            text=rem_t,
                            tokens=t_toks,
                            reasoning_tokens=0,
                            text_tokens=t_toks,
                            stream_done=True,
                        )
                    if not rem_r and not rem_t:
                        yield StreamPiece(stream_done=True)
                    break
                r_delta, just_closed, t_delta = splitter.push(txt)
                r_toks = estimate_tokens(r_delta) if r_delta else 0
                t_toks = estimate_tokens(t_delta) if t_delta else 0
                if r_delta or t_delta or just_closed or fr or usage:
                    # Keep same-frame reasoning + </think> + answer in one StreamPiece with separate
                    # reasoning_tokens / text_tokens so natural closure at max_think_tokens is never lost!
                    yield StreamPiece(
                        reasoning=r_delta,
                        text=t_delta,
                        tokens=r_toks + t_toks,
                        reasoning_tokens=r_toks,
                        text_tokens=t_toks,
                        think_closed=just_closed,
                        finish_reason=fr,
                        usage=usage,
                    )
        if not flushed_done:
            rem_r, rem_t = splitter.flush()
            if rem_r:
                r_toks = estimate_tokens(rem_r)
                yield StreamPiece(reasoning=rem_r, tokens=r_toks, reasoning_tokens=r_toks, text_tokens=0)
            if rem_t:
                t_toks = estimate_tokens(rem_t)
                yield StreamPiece(text=rem_t, tokens=t_toks, reasoning_tokens=0, text_tokens=t_toks)

    def _build_speak_prompt(self, ctx: TurnContext, *, kind: str, thought: str, spoken: str, prompt_note: str) -> str:
        base = self._base_prompt(ctx)
        btoks = self._boundary_tokens()
        # Neutralize control/role boundaries in re-interpolated model outputs (R10-P1-02).
        thought = _sanitize_chatml_text(thought, btoks)
        spoken = _sanitize_chatml_text(spoken, btoks)
        prompt_note = _sanitize_chatml_text(prompt_note, btoks)
        t_open, t_close = self.tws.think_open, self.tws.think_close
        im_s, im_e = self.tws.im_start, self.tws.im_end
        lang = norm_lang(ctx.lang)
        if kind == "answer":
            return f"{base}{t_open}\n{SPOKEN_STYLE[lang]}\n{t_close}\n\n"
        if kind == "opener":
            # Place MPS-style opening instruction in a trailing user turn (preserving 100% KV prefix on conversation
            # history) plus a short internal guard inside <think> so reasoning models do not jump to a verdict.
            asst_tail = f"{im_s}assistant\n"
            hist_prefix = base[:-len(asst_tail)] if base.endswith(asst_tail) else base
            return (
                f"{hist_prefix}{im_s}user\n{prompt_note}{im_e}\n"
                f"{im_s}assistant\n{t_open}\n{OPEN_THINK_GUARD[lang]}\n{SPOKEN_STYLE[lang]}\n{t_close}\n\n"
            )
        if kind == "final":
            return f"{base}{t_open}\n{thought}\n{prompt_note}\n{SPOKEN_STYLE[lang]}\n{t_close}\n\n{spoken}"
        if kind == "probe":
            return (
                f"{base}{t_open}\n{thought}\n{t_close}\n\n{im_e}\n"
                f"{im_s}user\n{prompt_note}{im_e}\n"
                f"{im_s}assistant\n{t_open}\n\n{t_close}\n\n"
            )
        # kind == "think" (mid-thought fork)
        if self.tws.mid_style == "inline_think":
            return f"{base}{t_open}\n{thought}\n{prompt_note}\n{t_close}\n\n{spoken}"
        return (
            f"{base}{t_open}\n{thought}\n{t_close}\n\n{im_e}\n"
            f"{im_s}user\n{prompt_note}{im_e}\n"
            f"{im_s}assistant\n{t_open}\n\n{t_close}\n\n{spoken}"
        )

    async def stream_speak(
        self,
        ctx: TurnContext,
        *,
        kind: str,
        thought: str,
        spoken: str,
        prompt_note: str,
        max_tokens: int,
        temperature: float,
    ) -> AsyncIterator[StreamPiece]:
        prompt = self._build_speak_prompt(ctx, kind=kind, thought=thought, spoken=spoken, prompt_note=prompt_note)
        body = self._completion_body(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            stop=(self.tws.im_end, *ctx.stop),
            sampling=ctx.sampling,
            stream_usage=ctx.stream_usage,
        )
        async with contextlib.aclosing(self._stream_completion(body)) as inner:
            async for txt, fr, usage in inner:
                toks = estimate_tokens(txt) if txt else 0
                if txt or fr or usage:
                    yield StreamPiece(text=txt, tokens=toks, finish_reason=fr, usage=usage)

    async def probe_once(self, ctx: TurnContext, *, thought: str, question: str) -> str:
        prompt = self._build_speak_prompt(ctx, kind="probe", thought=thought, spoken="", prompt_note=question)
        body = self._completion_body(
            prompt,
            max_tokens=4,
            temperature=0.0,
            stop=(self.tws.im_end, "\n"),
            sampling={},
        )
        out: list[str] = []
        async with contextlib.aclosing(self._stream_completion(body)) as stream:
            async for txt, _fr, _usage in stream:
                if txt:
                    out.append(txt)
        return "".join(out).strip()


def normalize_closed_assistant(
    *,
    thought: str,
    note: str = "",
    style: str = "",
    spoken: str = "",
    think_open: str = "<think>",
    think_close: str = "</think>",
    compact: bool = False,
) -> str:
    """Format a closed in-place assistant message aligned with Jinja ``|trim`` & ``continue_final_message=True``.

    Jinja chat templates (including ``fishaudio/realtime1-mini-thinker``, Qwen3.x, and Bailing V3 / Ming-3.0)
    normalize whitespace around ``<think>...</think>`` before checking ``continue_final_message``.
    Set ``compact=True`` for templates like Bailing V3 (Ming-3.0) that render ``<think>{inner}</think>{spoken}``
    without surrounding newlines; keep ``compact=False`` (default) for Qwen3 / Realtime1 templates.
    """
    inner_parts = [p.strip() for p in (thought, note, style) if p and p.strip()]
    inner = "\n".join(inner_parts)
    spoken_clean = spoken.strip() if spoken else ""
    if compact:
        return f"{think_open}{inner}{think_close}{spoken_clean}"
    if inner:
        return f"{think_open}\n{inner}\n{think_close}\n\n{spoken_clean}"
    return f"{think_open}\n\n{think_close}\n\n{spoken_clean}"


# ------------------------------------------------------------------ 2) Local vLLM-Omni /v1/chat/completions (Realtime1-Mini-Thinker)
class VllmOmniAudioBackend:
    """Native Audio LLM dual-stream backend over local open-source vLLM-Omni ``/v1/chat/completions``.

    Designed for open-weight ``fishaudio/realtime1-mini-thinker`` served with ``vllm serve ... --omni``,
    ``--enable-prefix-caching``, ``--reasoning-parser qwen3``, and
    ``--enable-auto-tool-choice --tool-call-parser qwen3_coder`` (``--reasoning-parser qwen3`` is required
    alongside ``qwen3_coder`` on vLLM-Omni so streaming tool requests do not silently strip ``</think>``):
      * Passes raw user audio via OpenAI ``input_audio`` WAV parts (no ASR required).
      * F runs with ``chat_template_kwargs: {enable_thinking: true}`` and ``skip_special_tokens: false``;
        explicitly honors ``tws.prompt_prefills_think_open`` (default True for Fish template) so nested
        ``<think>`` blocks never prematurely close outer reasoning.
      * A forks require ``inline_think`` (last assistant message holds ``<think>\\n{thought}\\n{note}\\n</think>\\n\\n{spoken}``
        with ``continue_final_message: true, add_generation_prompt: false`` and
        ``chat_template_kwargs: {enable_thinking: false}``), so Jinja2 templates never strip
        history ``<think>`` blocks and vLLM/vLLM-Omni reasoning parsers (0.32 and 0.35+) always start
        directly in content mode for already-closed continuations. Actual prefix-cache and per-process
        multimodal preprocessing cache hit rates depend on prompt length vs model block geometry and
        should be measured directly.
    """

    def __init__(
        self,
        opts: BackendOptions,
        tws: TwsConfig,
        *,
        sampling_keys: Sequence[str] = ("temperature", "top_p", "top_k", "repetition_penalty", "seed"),
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.opts = opts
        self.tws = tws
        self.sampling_keys = tuple(sampling_keys)
        self._owns_client = client is None
        self._client = client or _build_httpx_client(opts, tws)
        self._in_flight_submitted: int = 0
        self._active_generations: int = 0
        self._terminal_ok_count: int = 0
        self._terminal_error_count: int = 0
        self._last_terminal_error: str = ""
        self._trailing_usage_timeout_s: float = 1.0
        self._locked_tool_drops_total: int = 0

    def _on_locked_tool_deltas(self, ctx: TurnContext, kind: str, tcs: Sequence[ToolCallDelta]) -> None:
        """Hook invoked right before dropping server-emitted structured tool deltas under lock_tool_execution."""
        if tcs:
            self._locked_tool_drops_total += len(tcs)

    @property
    def active_generations(self) -> int:
        return self._active_generations

    def active_generation_count(self) -> int:
        """Return count of HTTP-200-accepted vLLM-Omni chat streams currently awaiting active model generation."""
        return self._active_generations

    def reset_lifecycle_counters(self) -> None:
        self._terminal_ok_count = 0
        self._terminal_error_count = 0
        self._last_terminal_error = ""

    def generation_lifecycle_snapshot(self) -> dict[str, Any]:
        """Return distinct request-submitted, accepted-active, terminal-ok, and terminal-error states (R9-P1-07 / R9-P2-10)."""
        return {
            "in_flight_submitted": self._in_flight_submitted,
            "active_generations": self._active_generations,
            "terminal_ok_count": self._terminal_ok_count,
            "terminal_error_count": self._terminal_error_count,
            "last_terminal_error": self._last_terminal_error,
        }

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _omni_boundary_tokens(self) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys((
                self.tws.im_start,
                self.tws.im_end,
                self.tws.think_open,
                self.tws.think_close,
                *_OMNI_CONTROL_TOKENS,
            ))
        )

    def _normalize_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        sanitize_last_assistant: bool = True,
    ) -> list[dict[str, Any]]:
        """Convert inline ``audio_16k`` ndarray parts to OpenAI ``input_audio`` AND neutralize ChatML boundaries (R10-P1-02)."""
        btoks = self._omni_boundary_tokens()
        out: list[dict[str, Any]] = []
        last_idx = len(messages) - 1
        for idx, m in enumerate(messages):
            skip_sanitize = (not sanitize_last_assistant) and (idx == last_idx) and m.get("role") == "assistant"
            content = m.get("content")
            nm = dict(m)
            if isinstance(content, str):
                if not skip_sanitize:
                    nm["content"] = _sanitize_chatml_text(content, btoks)
            elif isinstance(content, list):
                new_parts: list[dict[str, Any]] = []
                for p in content:
                    if isinstance(p, dict) and p.get("type") == "audio_16k" and p.get("audio") is not None:
                        from ..chat_messages import audio_part

                        new_parts.append(audio_part(p["audio"]))
                    elif isinstance(p, dict) and p.get("type") == "text":
                        txt_val = str(p.get("text") or "")
                        new_parts.append({**p, "text": txt_val if skip_sanitize else _sanitize_chatml_text(txt_val, btoks)})
                    elif isinstance(p, str):
                        new_parts.append(p if skip_sanitize else _sanitize_chatml_text(p, btoks))  # type: ignore[arg-type]
                    else:
                        new_parts.append(p)
                nm["content"] = new_parts
            if not skip_sanitize and isinstance(nm.get("tool_calls"), list):
                nm["tool_calls"] = _sanitize_json_obj(nm["tool_calls"], btoks)
            if not skip_sanitize and isinstance(nm.get("name"), str):
                nm["name"] = _sanitize_chatml_text(nm["name"], btoks)
            out.append(nm)
        return out

    def _chat_body(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float,
        enable_thinking: bool,
        continue_final: bool,
        tools: list[dict[str, Any]] | None,
        tool_choice: Any = None,
        lock_tool_execution: bool = False,
        stop: Sequence[str],
        sampling: dict[str, Any],
        stream_usage: bool = False,
        sanitize_last_assistant: bool = True,
    ) -> dict[str, Any]:
        if "n" in sampling and sampling["n"] not in (None, 1):
            raise ValueError(f"TWS requires n == 1, got sampling['n']={sampling['n']!r}")
        if (self.opts.extra_body or {}).get("n") not in (None, 1):
            raise ValueError(f"TWS requires n == 1, got extra_body['n']={self.opts.extra_body.get('n')!r}")
        eff_tools, out_choice, _allowed = resolve_effective_tools(tools, tool_choice)
        body: dict[str, Any] = {
            "model": self.opts.model,
            "messages": self._normalize_messages(messages, sanitize_last_assistant=sanitize_last_assistant),
            "stream": True,
            "n": 1,
            "max_tokens": max(1, int(max_tokens)),
            "temperature": float(temperature),
            "skip_special_tokens": False,
            "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
        }
        if stream_usage:
            body["stream_options"] = {"include_usage": True}
        if continue_final:
            body["continue_final_message"] = True
            body["add_generation_prompt"] = False
        stops = list(dict.fromkeys([s for s in stop if s]))
        if stops:
            body["stop"] = stops
        if eff_tools:
            # Always keep offered tool definitions visible in the prompt prefix so speculative
            # opener/think/probe forks stay tool-aware and preserve APC KV prefix sharing with F.
            # When `lock_tool_execution=True`, pass `tool_choice="none"` (vLLM/vLLM-Omni keep
            # tools in the chat template by default while disabling server tool-call dispatch).
            body["tools"] = eff_tools
            if lock_tool_execution:
                body["tool_choice"] = "none"
            elif out_choice is not None:
                body["tool_choice"] = out_choice
        _CHAT_RESERVED = frozenset({
            "model", "messages", "prompt", "stream", "n", "max_tokens", "max_completion_tokens",
            "temperature", "skip_special_tokens", "chat_template_kwargs", "continue_final_message",
            "add_generation_prompt", "stream_options", "stop", "tools", "tool_choice",
            "functions", "function_call", "echo",
        })
        for k in self.sampling_keys:
            if k in _CHAT_RESERVED:
                continue
            if k in sampling and sampling[k] is not None:
                body[k] = sampling[k]
        # Merge any backend-level extra_body without overriding our per-stream thinking/n/tool flags
        for k, v in (self.opts.extra_body or {}).items():
            if k == "chat_template_kwargs" and isinstance(v, dict):
                body["chat_template_kwargs"] = {**v, **body["chat_template_kwargs"]}
            elif k not in body and k not in _CHAT_RESERVED:
                body[k] = v
        return body

    async def _stream_chat(
        self,
        body: dict[str, Any],
        *,
        emit_done_sentinel: bool = False,
    ) -> AsyncIterator[tuple[str, str, list[ToolCallDelta], str | None, dict[str, Any] | None]]:
        saw_terminal = False
        gen_active = False
        recorded_terminal = False
        self._in_flight_submitted += 1

        def _mark_gen_inactive() -> None:
            nonlocal gen_active
            if gen_active:
                gen_active = False
                self._active_generations = max(0, self._active_generations - 1)

        def _record_ok() -> None:
            nonlocal recorded_terminal
            if not recorded_terminal:
                recorded_terminal = True
                self._terminal_ok_count += 1

        def _record_err(msg: str) -> None:
            nonlocal recorded_terminal
            if not recorded_terminal:
                recorded_terminal = True
                self._terminal_error_count += 1
                self._last_terminal_error = msg[:300]

        try:
            async with self._client.stream("POST", "/chat/completions", json=body) as r:
                try:
                    if r.status_code != 200:
                        raw = (await r.aread()).decode("utf-8", "replace")[:600]
                        err = f"vLLM-Omni /chat/completions HTTP {r.status_code}: {raw}"
                        _record_err(err)
                        raise UpstreamError(err)
                    # Only credit active model generation AFTER server accepts request with HTTP 200 (R9-P2-10).
                    gen_active = True
                    self._active_generations += 1
                    expect_trailing_usage = bool((body.get("stream_options") or {}).get("include_usage"))
                    saw_choice_finish = False
                    trailing_frames = 0
                    trailing_raw_lines = 0
                    trailing_deadline: float | None = None
                    line_iter = r.aiter_lines().__aiter__()
                    while True:
                        try:
                            has_line, line = await _next_sse_line_bounded(line_iter, trailing_deadline)
                        except httpx.HTTPError:
                            if saw_choice_finish:
                                return
                            raise
                        if not has_line:
                            break
                        if saw_choice_finish:
                            trailing_raw_lines += 1
                            if trailing_raw_lines > 32 or (
                                trailing_deadline is not None and time.monotonic() >= trailing_deadline
                            ):
                                return
                        if not line or line.startswith(":"):
                            continue
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            saw_terminal = True
                            _mark_gen_inactive()
                            _record_ok()
                            if emit_done_sentinel and not saw_choice_finish:
                                yield "", "", [], _SSE_DONE_SENTINEL, None
                            return
                        try:
                            obj = json.loads(data)
                        except json.JSONDecodeError as e:
                            if saw_choice_finish:
                                return
                            _mark_gen_inactive()
                            err = f"bad chat chunk: {data[:200]}"
                            _record_err(err)
                            raise UpstreamError(err) from e
                        if not isinstance(obj, dict):
                            if saw_choice_finish:
                                return
                            _mark_gen_inactive()
                            err = f"bad chat chunk type {type(obj).__name__}: {data[:200]}"
                            _record_err(err)
                            raise UpstreamError(err)
                        if "error" in obj and not obj.get("choices"):
                            if saw_choice_finish:
                                return
                            _mark_gen_inactive()
                            err = f"chat stream error: {str(obj['error'])[:400]}"
                            _record_err(err)
                            raise UpstreamError(err)
                        usage = obj.get("usage")
                        choices = obj.get("choices") or []
                        if saw_choice_finish:
                            if usage:
                                yield "", "", [], None, usage
                                return
                            trailing_frames += 1
                            if trailing_frames >= 4:
                                return
                            continue
                        if not choices:
                            if usage:
                                yield "", "", [], None, usage
                            continue
                        for ch in choices:
                            if int(ch.get("index", 0)) != 0:
                                _mark_gen_inactive()
                                err = f"unexpected multi-choice chat index {ch.get('index')!r}"
                                _record_err(err)
                                raise UpstreamError(err)
                            delta = ch.get("delta") or {}
                            content = delta.get("content") or ""
                            reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
                            tcs: list[ToolCallDelta] = []
                            for tc in delta.get("tool_calls") or ():
                                fn = tc.get("function") or {}
                                tcs.append(ToolCallDelta(
                                    index=int(tc.get("index", 0)),
                                    id=tc.get("id"),
                                    name=fn.get("name"),
                                    arguments=fn.get("arguments") or "",
                                ))
                            fr = ch.get("finish_reason")
                            if fr:
                                if fr not in VALID_TERMINAL_FINISH_REASONS:
                                    _mark_gen_inactive()
                                    err = f"chat stream non-success finish_reason={fr!r}"
                                    _record_err(err)
                                    raise UpstreamError(err)
                                saw_terminal = True
                                saw_choice_finish = True
                                _mark_gen_inactive()
                                _record_ok()
                            yield reasoning, content, tcs, fr, usage
                            if fr:
                                if not expect_trailing_usage or usage is not None:
                                    return
                                trailing_deadline = time.monotonic() + max(0.05, float(self._trailing_usage_timeout_s))
                                break
                    _mark_gen_inactive()
                except httpx.HTTPError as e:
                    _mark_gen_inactive()
                    err = f"vLLM-Omni transport error ({type(e).__name__}: {e})"
                    _record_err(err)
                    raise UpstreamError(err) from e
                except BaseException:
                    _mark_gen_inactive()
                    raise
        except httpx.HTTPError as e:
            _mark_gen_inactive()
            err = f"vLLM-Omni transport error ({type(e).__name__}: {e})"
            _record_err(err)
            raise UpstreamError(err) from e
        finally:
            _mark_gen_inactive()
            self._in_flight_submitted = max(0, self._in_flight_submitted - 1)
        if not saw_terminal:
            err = "vLLM-Omni /chat/completions stream ended before terminal frame"
            _record_err(err)
            raise UpstreamError(err)

    async def stream_think(
        self,
        ctx: TurnContext,
        *,
        max_tokens: int,
        temperature: float,
    ) -> AsyncIterator[StreamPiece]:
        body = self._chat_body(
            list(ctx.messages),
            max_tokens=max_tokens,
            temperature=temperature,
            enable_thinking=True,
            continue_final=False,
            tools=ctx.tools,
            tool_choice=ctx.tool_choice,
            stop=ctx.stop,
            sampling=ctx.sampling,
            stream_usage=ctx.stream_usage,
        )
        # Honor explicit prompt_prefills_think_open framing contract (R10-P1-03).
        splitter = ThinkTagSplitter(
            self.tws.think_close,
            self.tws.think_open,
            strip_open=not self.tws.prompt_prefills_think_open,
        )
        post_close_pf = PublicTextFilter(open_tag=self.tws.think_open, close_tag=self.tws.think_close)
        server_parsed_reasoning = bool(self.tws.server_reasoning_parser)
        if server_parsed_reasoning:
            splitter.closed = True
        think_closed_emitted = False
        acc = ToolCallAccumulator()
        tainted_tc_indices: set[int] = set()
        tainted_tc_ids: set[str] = set()
        deferred_tcs: list[ToolCallDelta] = []
        last_fr: str | None = None
        flushed_terminal = False

        def _taint_tcs(tcs_in: Sequence[ToolCallDelta]) -> None:
            for tc in tcs_in:
                idx_tc = getattr(tc, "index", 0)
                id_tc = getattr(tc, "id", "") or ""
                tainted_tc_indices.add(idx_tc)
                if id_tc:
                    tainted_tc_ids.add(id_tc)
                if hasattr(acc, "_emitted") and isinstance(acc._emitted, set):
                    acc._emitted.add(idx_tc)
                if hasattr(acc, "_calls") and isinstance(acc._calls, dict):
                    acc._calls.pop(idx_tc, None)
                if hasattr(acc, "_order") and isinstance(acc._order, list) and idx_tc in acc._order:
                    acc._order.remove(idx_tc)

        def _ingest_tcs(
            tcs_in: Sequence[ToolCallDelta],
            *,
            def_blocked: bool,
            unresolved: bool,
            entered_blocked: bool,
        ) -> list[dict[str, Any]]:
            em: list[dict[str, Any]] = []
            if def_blocked or entered_blocked:
                if deferred_tcs:
                    _taint_tcs(deferred_tcs)
                    deferred_tcs.clear()
                if def_blocked:
                    _taint_tcs(tcs_in)
                    return []
            if unresolved:
                deferred_tcs.extend(tcs_in)
                return []
            batch = [*deferred_tcs, *tcs_in]
            deferred_tcs.clear()
            for tc in batch:
                idx_tc = getattr(tc, "index", 0)
                id_tc = getattr(tc, "id", "") or ""
                if idx_tc in tainted_tc_indices or (id_tc and id_tc in tainted_tc_ids):
                    _taint_tcs((tc,))
                    continue
                em.extend(acc.add(tc))
            return [c for c in em if c.get("id") not in tainted_tc_ids and all_json_values_finite(c.get("arguments"))]

        def _resolve_terminal_tcs(fr_val: str | None) -> list[dict[str, Any]]:
            """Flush deferred Omni tool calls on the terminal frame itself so early consumer break never drops them (RT-P1-08)."""
            nonlocal flushed_terminal
            flushed_terminal = True
            post_close_pf.flush(drop_partial_tool=(fr_val == "length"))
            if splitter.closed and not post_close_pf.definitely_blocks_structured_tools and fr_val in ("stop", "tool_calls", "function_call", None):
                out_c = _ingest_tcs((), def_blocked=False, unresolved=False, entered_blocked=False) if deferred_tcs else []
                out_c.extend(
                    c for c in acc.finish_all()
                    if c.get("id") not in tainted_tc_ids and all_json_values_finite(c.get("arguments"))
                )
                return out_c
            deferred_tcs.clear()
            return []

        _sc_kw = {"emit_done_sentinel": True} if _accepts_done_sentinel(self._stream_chat) else {}
        async with contextlib.aclosing(self._stream_chat(body, **_sc_kw)) as inner:
            async for r_raw, c_raw, tcs, fr, usage in inner:
                if fr == _SSE_DONE_SENTINEL:
                    rem_r, rem_t = splitter.flush()
                    if rem_t:
                        post_close_pf.push(rem_t)
                    rem_calls = _resolve_terminal_tcs(last_fr)
                    if rem_r:
                        r_toks = estimate_tokens(rem_r)
                        yield StreamPiece(
                            reasoning=rem_r,
                            tokens=r_toks,
                            reasoning_tokens=r_toks,
                            text_tokens=0,
                            stream_done=(not rem_t and not rem_calls),
                        )
                    if rem_t or rem_calls:
                        just_closed = not think_closed_emitted
                        if just_closed:
                            think_closed_emitted = True
                        t_toks = estimate_tokens(rem_t) if rem_t else 0
                        yield StreamPiece(
                            text=rem_t,
                            tokens=t_toks,
                            reasoning_tokens=0,
                            text_tokens=t_toks,
                            think_closed=just_closed,
                            tool_calls=rem_calls,
                            stream_done=True,
                        )
                    if not rem_r and not rem_t and not rem_calls:
                        yield StreamPiece(stream_done=True)
                    break
                if fr:
                    last_fr = fr
                emitted_calls: list[dict[str, Any]] = []
                if r_raw:
                    server_parsed_reasoning = True
                    splitter.closed = True  # server separates reasoning_content from content
                    if c_raw:
                        post_close_pf.push(c_raw)
                    def_b = post_close_pf.definitely_blocks_structured_tools
                    unres = post_close_pf.has_unresolved_prefix
                    ent_b = bool(c_raw and post_close_pf.last_push_entered_blocked)
                    emitted_calls.extend(
                        [] if fr == "length" else _ingest_tcs(tcs, def_blocked=def_b, unresolved=unres, entered_blocked=ent_b)
                    )
                    if fr:
                        emitted_calls.extend(_resolve_terminal_tcs(fr))
                        if fr == "length":
                            emitted_calls.clear()
                    r_toks = estimate_tokens(r_raw)
                    has_valid_tcs = bool(tcs and fr != "length" and not def_b and not unres)
                    if c_raw or emitted_calls or has_valid_tcs:
                        just_closed = not think_closed_emitted
                        if just_closed:
                            think_closed_emitted = True
                        t_toks = estimate_tokens(c_raw) if c_raw else 0
                        yield StreamPiece(
                            reasoning=r_raw,
                            text=c_raw,
                            tokens=r_toks + t_toks,
                            reasoning_tokens=r_toks,
                            text_tokens=t_toks,
                            think_closed=just_closed,
                            finish_reason=fr,
                            tool_calls=emitted_calls,
                            usage=usage,
                        )
                    else:
                        yield StreamPiece(
                            reasoning=r_raw,
                            tokens=r_toks,
                            reasoning_tokens=r_toks,
                            text_tokens=0,
                            think_closed=False,
                            finish_reason=fr,
                            usage=usage,
                        )
                    continue
                if server_parsed_reasoning:
                    if c_raw:
                        post_close_pf.push(c_raw)
                    def_b = post_close_pf.definitely_blocks_structured_tools
                    unres = post_close_pf.has_unresolved_prefix
                    ent_b = bool(c_raw and post_close_pf.last_push_entered_blocked)
                    emitted_calls.extend(
                        [] if fr == "length" else _ingest_tcs(tcs, def_blocked=def_b, unresolved=unres, entered_blocked=ent_b)
                    )
                    if fr:
                        emitted_calls.extend(_resolve_terminal_tcs(fr))
                        if fr == "length":
                            emitted_calls.clear()
                    has_valid_tcs = bool(tcs and fr != "length" and not def_b and not unres)
                    has_answer_signal = bool(c_raw or emitted_calls or has_valid_tcs)
                    just_closed = not think_closed_emitted and has_answer_signal
                    if just_closed:
                        think_closed_emitted = True
                    if c_raw or just_closed or emitted_calls or fr or usage:
                        t_toks = estimate_tokens(c_raw) if c_raw else 0
                        yield StreamPiece(
                            text=c_raw,
                            tokens=t_toks,
                            reasoning_tokens=0,
                            text_tokens=t_toks,
                            think_closed=just_closed,
                            finish_reason=fr,
                            tool_calls=emitted_calls,
                            usage=usage,
                        )
                else:
                    r_delta, just_closed, t_delta = splitter.push(c_raw)
                    if just_closed:
                        think_closed_emitted = True
                    if splitter.closed and t_delta:
                        post_close_pf.push(t_delta)
                    def_b = (not splitter.closed) or post_close_pf.definitely_blocks_structured_tools
                    unres = splitter.closed and post_close_pf.has_unresolved_prefix
                    ent_b = bool(splitter.closed and t_delta and post_close_pf.last_push_entered_blocked)
                    emitted_calls.extend(
                        [] if fr == "length" else _ingest_tcs(tcs, def_blocked=def_b, unresolved=unres, entered_blocked=ent_b)
                    )
                    if fr:
                        rem_r_f, rem_t_f = splitter.flush()
                        if rem_r_f:
                            r_delta += rem_r_f
                        if rem_t_f:
                            t_delta += rem_t_f
                            post_close_pf.push(rem_t_f)
                        emitted_calls.extend(_resolve_terminal_tcs(fr))
                        if fr == "length":
                            emitted_calls.clear()
                    r_toks = estimate_tokens(r_delta) if r_delta else 0
                    t_toks = estimate_tokens(t_delta) if t_delta else 0
                    if r_delta or t_delta or just_closed or emitted_calls or fr or usage:
                        yield StreamPiece(
                            reasoning=r_delta,
                            text=t_delta,
                            tokens=r_toks + t_toks,
                            reasoning_tokens=r_toks,
                            text_tokens=t_toks,
                            think_closed=just_closed,
                            finish_reason=fr,
                            tool_calls=emitted_calls,
                            usage=usage,
                        )
        if not flushed_terminal:
            rem_r, rem_t = splitter.flush()
            if rem_t:
                post_close_pf.push(rem_t)
            rem_calls = _resolve_terminal_tcs(last_fr)
            if rem_r:
                r_toks = estimate_tokens(rem_r)
                yield StreamPiece(reasoning=rem_r, tokens=r_toks, reasoning_tokens=r_toks, text_tokens=0)
            if rem_t or rem_calls:
                t_toks = estimate_tokens(rem_t) if rem_t else 0
                yield StreamPiece(text=rem_t, tokens=t_toks, reasoning_tokens=0, text_tokens=t_toks, tool_calls=rem_calls)

    def _build_speak_messages(
        self,
        ctx: TurnContext,
        *,
        kind: str,
        thought: str,
        spoken: str,
        prompt_note: str,
    ) -> tuple[list[dict[str, Any]], bool, bool]:
        """Returns ``(messages, enable_thinking, continue_final)``."""
        if self.tws.mid_style != "inline_think":
            raise ValueError(
                "VllmOmniAudioBackend requires tws.mid_style='inline_think' "
                "(chat templates strip historical <think> on user_turn)"
            )
        base = list(ctx.messages)
        btoks = self._omni_boundary_tokens()
        t_open, t_close = self.tws.think_open, self.tws.think_close
        thought = _sanitize_chatml_text(thought, btoks)
        spoken = _sanitize_chatml_text(spoken, btoks)
        prompt_note = _sanitize_chatml_text(prompt_note, btoks)
        lang = norm_lang(ctx.lang)
        # All speaking/probe continuations prefill an already-closed `<think>...</think>\n\n{spoken}` block
        # with `continue_final_message=True, add_generation_prompt=False`. Passing `enable_thinking=False`
        # produces the exact same rendered prompt (templates only inspect `enable_thinking` under
        # `add_generation_prompt`) while ensuring vLLM/vLLM-Omni's Qwen3 reasoning parser initializes directly
        # in CONTENT state across both v0.32 and v0.35+ instead of routing speech into `delta.reasoning`.
        compact = self.tws.think_template_style == "compact"
        if kind == "answer":
            body = normalize_closed_assistant(
                thought="", style=SPOKEN_STYLE[lang], spoken="", think_open=t_open, think_close=t_close, compact=compact
            )
            return base + [{"role": "assistant", "content": body}], False, True
        if kind == "opener":
            # Deliver MPS-style opening instruction in a trailing user turn (preserving 100% audio + KV prefix cache
            # on base) plus a short <think> guard so audio-reasoning models frame the premise without guessing answers.
            body = normalize_closed_assistant(
                thought=OPEN_THINK_GUARD[lang],
                style=SPOKEN_STYLE[lang],
                spoken="",
                think_open=t_open,
                think_close=t_close,
                compact=compact,
            )
            if compact:
                # Bailing V3 / Ming-3.0 (think_template_style="compact"): do not append a second synthetic user turn
                # after user audio (triggers greedy echoing of OPEN_NOTE into spoken output and cascades into
                # FINAL_NOTE_AFTER_OPENER). Keep the single inline <think> guard + spoken style directly after the
                # real user turn, matching kind="think"/"final" (verified 0/30 meta-leak & 0/30 3rd-person echo).
                return base + [{"role": "assistant", "content": body}], False, True
            return base + [{"role": "user", "content": prompt_note}, {"role": "assistant", "content": body}], False, True
        if kind == "final":
            body = normalize_closed_assistant(
                thought=thought, note=prompt_note, style=SPOKEN_STYLE[lang], spoken=spoken,
                think_open=t_open, think_close=t_close, compact=compact,
            )
            return base + [{"role": "assistant", "content": body}], False, True
        if kind == "probe":
            body = normalize_closed_assistant(
                thought=thought, note=prompt_note, spoken="", think_open=t_open, think_close=t_close, compact=compact
            )
            return base + [{"role": "assistant", "content": body}], False, True
        # kind == "think" (mid-thought fork, inline_think only)
        body = normalize_closed_assistant(
            thought=thought, note=prompt_note, spoken=spoken, think_open=t_open, think_close=t_close, compact=compact
        )
        return base + [{"role": "assistant", "content": body}], False, True

    async def stream_speak(
        self,
        ctx: TurnContext,
        *,
        kind: str,
        thought: str,
        spoken: str,
        prompt_note: str,
        max_tokens: int,
        temperature: float,
    ) -> AsyncIterator[StreamPiece]:
        msgs, enable_thinking, cont_final = self._build_speak_messages(
            ctx, kind=kind, thought=thought, spoken=spoken, prompt_note=prompt_note
        )
        # Keep ctx.tools visible across all A-forks (preserving tool-awareness & APC KV prefix sharing),
        # while hard-locking tool execution on speculative/probe forks until </think> closes.
        lock_tools = kind not in ("final", "answer")
        body = self._chat_body(
            msgs,
            max_tokens=max_tokens,
            temperature=temperature,
            enable_thinking=enable_thinking,
            continue_final=cont_final,
            tools=ctx.tools,
            tool_choice=ctx.tool_choice,
            lock_tool_execution=lock_tools,
            stop=ctx.stop,
            sampling=ctx.sampling,
            stream_usage=ctx.stream_usage,
            sanitize_last_assistant=False,
        )
        acc = ToolCallAccumulator()
        speak_pf = PublicTextFilter(open_tag=self.tws.think_open, close_tag=self.tws.think_close)
        tainted_tc_indices: set[int] = set()
        tainted_tc_ids: set[str] = set()
        deferred_tcs: list[ToolCallDelta] = []
        last_fr: str | None = None
        flushed_terminal = False

        def _taint_tcs(tcs_in: Sequence[ToolCallDelta]) -> None:
            for tc in tcs_in:
                idx_tc = getattr(tc, "index", 0)
                id_tc = getattr(tc, "id", "") or ""
                tainted_tc_indices.add(idx_tc)
                if id_tc:
                    tainted_tc_ids.add(id_tc)
                if hasattr(acc, "_emitted") and isinstance(acc._emitted, set):
                    acc._emitted.add(idx_tc)
                if hasattr(acc, "_calls") and isinstance(acc._calls, dict):
                    acc._calls.pop(idx_tc, None)
                if hasattr(acc, "_order") and isinstance(acc._order, list) and idx_tc in acc._order:
                    acc._order.remove(idx_tc)

        def _resolve_speak_terminal_tcs(fr_val: str | None) -> list[dict[str, Any]]:
            nonlocal flushed_terminal
            flushed_terminal = True
            speak_pf.flush(drop_partial_tool=(fr_val == "length"))
            if lock_tools:
                deferred_tcs.clear()
                return []
            out_c: list[dict[str, Any]] = []
            if not speak_pf.definitely_blocks_structured_tools and fr_val in ("stop", "tool_calls", "function_call", None):
                for tc in deferred_tcs:
                    idx_tc = getattr(tc, "index", 0)
                    id_tc = getattr(tc, "id", "") or ""
                    if idx_tc in tainted_tc_indices or (id_tc and id_tc in tainted_tc_ids):
                        _taint_tcs((tc,))
                        continue
                    out_c.extend(acc.add(tc))
                deferred_tcs.clear()
                out_c.extend(acc.finish_all())
                out_c = [
                    c for c in out_c
                    if c.get("id") not in tainted_tc_ids and all_json_values_finite(c.get("arguments"))
                ]
            else:
                deferred_tcs.clear()
            return out_c

        async with contextlib.aclosing(self._stream_chat(body)) as inner:
            async for _r, c_raw, tcs, fr, usage in inner:
                if fr:
                    last_fr = fr
                if c_raw:
                    speak_pf.push(c_raw)
                emitted_calls: list[dict[str, Any]] = []
                if lock_tools:
                    # Defense-in-depth hard lock: never emit structured tool calls during opener/think/probe
                    # even if an upstream server ignores tool_choice="none".
                    if tcs:
                        self._on_locked_tool_deltas(ctx, kind, tcs)
                        _taint_tcs(tcs)
                        tcs = []
                    if fr:
                        _resolve_speak_terminal_tcs(fr)
                    if c_raw or fr or usage:
                        yield StreamPiece(
                            text=c_raw,
                            tokens=estimate_tokens(c_raw) if c_raw else 0,
                            finish_reason=fr,
                            tool_calls=[],
                            usage=usage,
                        )
                    continue
                def_b = speak_pf.definitely_blocks_structured_tools
                unres = speak_pf.has_unresolved_prefix
                ent_b = bool(c_raw and speak_pf.last_push_entered_blocked)
                if fr == "length":
                    _taint_tcs(deferred_tcs)
                    deferred_tcs.clear()
                    _taint_tcs(tcs)
                    tcs = []
                elif def_b or ent_b:
                    if deferred_tcs:
                        _taint_tcs(deferred_tcs)
                        deferred_tcs.clear()
                    if def_b:
                        _taint_tcs(tcs)
                        tcs = []
                if fr != "length":
                    if unres and not def_b:
                        deferred_tcs.extend(tcs)
                    elif not def_b:
                        batch = [*deferred_tcs, *tcs]
                        deferred_tcs.clear()
                        for tc in batch:
                            idx_tc = getattr(tc, "index", 0)
                            id_tc = getattr(tc, "id", "") or ""
                            if idx_tc in tainted_tc_indices or (id_tc and id_tc in tainted_tc_ids):
                                _taint_tcs((tc,))
                                continue
                            emitted_calls.extend(acc.add(tc))
                if fr:
                    emitted_calls.extend(_resolve_speak_terminal_tcs(fr))
                    if fr == "length":
                        emitted_calls.clear()
                if emitted_calls:
                    emitted_calls = [
                        c for c in emitted_calls
                        if c.get("id") not in tainted_tc_ids and all_json_values_finite(c.get("arguments"))
                    ]
                if c_raw or emitted_calls or fr or usage:
                    yield StreamPiece(
                        text=c_raw,
                        tokens=estimate_tokens(c_raw) if c_raw else 0,
                        finish_reason=fr,
                        tool_calls=emitted_calls,
                        usage=usage,
                    )
        if not flushed_terminal:
            rem_calls = _resolve_speak_terminal_tcs(last_fr)
            if rem_calls:
                yield StreamPiece(tool_calls=rem_calls)

    async def probe_once(self, ctx: TurnContext, *, thought: str, question: str) -> str:
        msgs, enable_thinking, cont_final = self._build_speak_messages(
            ctx, kind="probe", thought=thought, spoken="", prompt_note=question
        )
        # Do NOT pass stop=("\n",): Jinja templates with `|trim` strip trailing newlines after `</think>`,
        # so models like realtime1-mini-thinker emit `\n\n` as their first continuation token before YES/NO.
        body = self._chat_body(
            msgs,
            max_tokens=8,
            temperature=0.0,
            enable_thinking=enable_thinking,
            continue_final=cont_final,
            tools=ctx.tools,
            tool_choice=ctx.tool_choice,
            lock_tool_execution=True,
            stop=(),
            sampling={},
            sanitize_last_assistant=False,
        )
        out: list[str] = []
        async with contextlib.aclosing(self._stream_chat(body)) as stream:
            async for _r, c_raw, _tcs, _fr, _u in stream:
                if _tcs:
                    self._on_locked_tool_deltas(ctx, "probe", _tcs)
                if c_raw:
                    out.append(c_raw)
                    stripped_lead = "".join(out).lstrip(" \t\r\n")
                    if stripped_lead and "\n" in stripped_lead:
                        break
        for line in "".join(out).splitlines():
            s = line.strip()
            if s:
                return s
        return ""


def build_tws_backend(
    opts: BackendOptions,
    tws: TwsConfig,
    *,
    sampling_keys: Sequence[str] = ("temperature", "top_p", "top_k", "repetition_penalty", "seed"),
    client: httpx.AsyncClient | None = None,
) -> TwsBackend:
    """Factory creating the local open-source TWS backend matching ``tws.protocol``."""
    if tws.protocol == "vllm_completions":
        return VllmCompletionBackend(opts, tws, sampling_keys=sampling_keys, client=client)
    if tws.protocol == "vllm_omni_chat":
        return VllmOmniAudioBackend(opts, tws, sampling_keys=sampling_keys, client=client)
    raise ValueError(f"unsupported tws.protocol: {tws.protocol!r}")
