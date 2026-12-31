"""Pure-asyncio dual-stream Think-While-Speaking (TWS) coordinator for Alicization.

Coordinates Formulation (F) and Articulation (A) on a single unmodified local model:
  * F runs in a background asyncio task, streaming private ``<think>`` tokens until the model closes
    thinking (``</think>``) or hits ``max_think_tokens``.
  * Zero-RTT fast pass-through (Path A): if F closes naturally before A ever emits a speculative
    segment, F's own post-``</think>`` reply (and any valid tool calls) streams straight out without
    starting a redundant ``final`` request, bounded independently by ``max_continuation_tokens``.
  * Dual-stream overlap: once F passes the mind-pacing gate (``first_think_tokens`` / ``pace_tokens``)
    and the playback watermark gate (``buffered_s <= tau`` and ``pending < max_pending_segments``), A
    forks from F's current prefix to speak short, settled clauses while F keeps thinking in parallel.
    Every speculative read and probe races against F termination so completed F answers never stall.
  * In-place final continuation (Path B): once F finishes after A has spoken speculatively (or hits
    ``max_think_tokens``), F is cancelled cleanly and A
    continues from F's finished thinking + already-spoken prefix so nothing is repeated and the final
    reasoning conclusion (or tool call) completes cleanly.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from alicization.brain.openai_stream import UpstreamError
from alicization.brain.tws.backends import (
    StreamPiece,
    TurnContext,
    TwsBackend,
    resolve_effective_tools,
)
from alicization.brain.tws.config import TwsConfig
from alicization.brain.tws.pace import (
    FINAL_NOTE,
    FINAL_NOTE_AFTER_OPENER,
    FINAL_NOTE_TOOLS,
    GATE_CHECKS,
    GATE_SAID,
    LIMIT_NOTE,
    LIMIT_NOTE_AFTER_OPENER,
    LIMIT_NOTE_TOOLS,
    MID,
    MID_INLINE,
    OPEN_NOTE,
    Pace,
    estimate_tokens,
    messages_have_audio,
    norm_lang,
    parse_probe_verdict,
    wants_thinking,
)
from alicization.brain.tws.spoken import (
    SEGMENT_PUNCT,
    PublicTextFilter,
    SpokenPipeline,
    _in_url_token,
    all_json_values_finite,
    control_spellings_for_config,
    find_opener_clause_end,
    find_opener_sentence_end,
    first_sentence_end,
    last_segment_mark,
    parse_tool_calls_from_text,
    segment_mark_positions,
    speakable,
)

log = logging.getLogger("tws.engine")

ClauseCallback = Callable[[str, int, int, bool], Awaitable[None]]
ToolCallback = Callable[[dict[str, Any]], Awaitable[None]]
EventCallback = Callable[[str, dict[str, Any]], Awaitable[None]]
NormalizerFn = Callable[[str, str], str]

GATE_SAID_CHARS = 120

_TOKEN_SPAN_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u9fff]|[A-Za-z0-9]+|[^\u3040-\u30ff\u3400-\u9fffA-Za-z0-9]+"
)
_WORD_OR_CJK_RE = re.compile(r"^(?:[\u3040-\u30ff\u3400-\u9fff]|[A-Za-z0-9]+)$")


def _estimate_speech_seconds(text: str, seconds_per_char: float) -> float:
    if not text:
        return 0.0
    units = sum(1.0 if "\u3040" <= ch <= "\u9fff" else 0.35 for ch in text if not ch.isspace())
    return max(0.15, units * seconds_per_char)


def _join_emitted_clauses(clauses: list[str]) -> str:
    """Join already-normalized audible clauses with clean ASCII word-boundary spacing."""
    out = ""
    for part in clauses:
        if not part:
            continue
        if not out:
            out = part
            continue
        if (
            out[-1].isascii()
            and not out[-1].isspace()
            and part[0].isascii()
            and not part[0].isspace()
            and part[0] not in ",.!?;:)]}'\"”’"
        ):
            out += " " + part
        else:
            out += part
    return out


def _truncate_text_to_tokens(text: str, max_tokens: int) -> tuple[str, int]:
    """Conservatively bound a text chunk to at most ``max_tokens`` estimated tokens."""
    if max_tokens <= 0 or not text:
        return "", 0
    parts: list[str] = []
    used = 0
    for m in _TOKEN_SPAN_RE.finditer(text):
        if used >= max_tokens:
            break
        span = m.group(0)
        is_tok = bool(_WORD_OR_CJK_RE.match(span))
        if is_tok:
            used += 1
        parts.append(span)
    out = "".join(parts)
    if not out:
        return "", 0
    return out, max(1, used) if out.strip() else 1


def _safe_truncated_cut(pending: str) -> int:
    """When a mid-call hits max_segment_tokens, avoid splitting an incomplete trailing ASCII word."""
    if not pending:
        return 0
    if not (pending[-1].isascii() and pending[-1].isalnum()):
        return len(pending)
    i = len(pending)
    while i > 0 and pending[i - 1].isascii() and pending[i - 1].isalnum():
        i -= 1
    return i  # 0 if the entire pending chunk is one unfinished ASCII word (keep buffered for continuation)


def _segment_mark_positions(text: str, before: str = "", marks: str = SEGMENT_PUNCT) -> list[int]:
    """Return all indices just after safe punctuation marks in ``text``, in ascending order."""
    return segment_mark_positions(text, before, marks)


def _token_offset_at_char(
    cut_pos: int,
    clean: str,
    *,
    prev_tokens: int,
    add_tokens: int,
    least: int,
    token_char_ends: tuple[int, ...] | None,
) -> int:
    """Return cumulative token offset at character slice end ``cut_pos`` within ``clean`` (R8-P2-04 / R9-P2-03).

    Uses exact per-token character end offsets when available (propagated through filtering),
    falling back to proportional word-token estimation on SSE protocols that do not expose token IDs.
    """
    if token_char_ends:
        for idx_t, end_c in enumerate(token_char_ends, 1):
            if end_c >= cut_pos:
                return prev_tokens + idx_t
        return prev_tokens + len(token_char_ends)
    if prev_tokens >= least:
        return prev_tokens + add_tokens
    suffix = clean[cut_pos:]
    if not suffix.strip():
        return prev_tokens + add_tokens
    p_est = estimate_tokens(clean[:cut_pos])
    s_est = estimate_tokens(suffix)
    prop = (add_tokens * p_est) // max(1, p_est + s_est)
    return prev_tokens + min(max(0, add_tokens - 1), p_est, prop)


def _push_filter_with_token_ends(
    pub_filter: PublicTextFilter,
    raw_text: str,
    token_char_ends: tuple[int, ...] | None,
) -> tuple[str, tuple[int, ...] | None]:
    """Push ``raw_text`` through ``pub_filter`` preserving exact per-token clean char ends (R9-P2-03).

    When ``token_char_ends`` is supplied, feeding each token slice sequentially through the
    chunk-invariant ``PublicTextFilter`` yields exact filtered text and exact per-token offsets
    even when ``<think>...</think>`` spans share characters with subsequent public text.
    """
    if not token_char_ends:
        return pub_filter.push(raw_text), None
    clean_parts: list[str] = []
    clean_ends: list[int] = []
    acc_len = 0
    prev_e = 0
    n_raw = len(raw_text)
    for raw_e in token_char_ends:
        e = max(prev_e, min(n_raw, int(raw_e)))
        seg = pub_filter.push(raw_text[prev_e:e])
        if seg:
            clean_parts.append(seg)
            acc_len += len(seg)
        clean_ends.append(acc_len)
        prev_e = e
    if prev_e < n_raw:
        tail = pub_filter.push(raw_text[prev_e:])
        if tail:
            clean_parts.append(tail)
            acc_len += len(tail)
            if clean_ends:
                clean_ends[-1] = acc_len
    return "".join(clean_parts), tuple(clean_ends) if clean_ends else None


def _offered_tool_names(tools: list[dict[str, Any]] | None) -> set[str]:
    names: set[str] = set()
    for t in tools or ():
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"].strip():
            names.add(fn["name"].strip())
    return names


def _reraise_if_parent_cancelling(exc: BaseException) -> None:
    """Re-raise ``asyncio.CancelledError`` if the current task has pending external cancellation.

    Prevents a cleanup exception (e.g. ``UpstreamError`` raised inside an async generator's
    ``finally`` during ``aclosing()``) from swallowing parent task cancellation.
    """
    cur = asyncio.current_task()
    if cur is not None and getattr(cur, "cancelling", lambda: 0)() > 0:
        raise asyncio.CancelledError() from exc


_DETACHED_CLEANUP_TASKS: set[asyncio.Task[Any]] = set()


def _consume_bg_task_exception(task: asyncio.Task[Any]) -> None:
    """Retrieve eventual exceptions from timed-out detached cleanup tasks and release strong references."""
    _DETACHED_CLEANUP_TASKS.discard(task)
    if task.cancelled():
        return
    with contextlib.suppress(BaseException):
        task.exception()


def _detach_timed_out_task(task: asyncio.Task[Any]) -> None:
    _DETACHED_CLEANUP_TASKS.add(task)
    task.add_done_callback(_consume_bg_task_exception)


async def _bounded_await_task(
    task: asyncio.Task[Any],
    *,
    timeout_s: float,
    cancel_first: bool = False,
    cleanup_state: dict[str, bool] | None = None,
) -> tuple[bool, Any, BaseException | None]:
    """Wait at most ``timeout_s`` wall-clock seconds for ``task`` to settle without hanging on cancellation-resistant tasks.

    Returns ``(settled, result, exc)``. Unlike ``asyncio.wait_for()``, which blocks indefinitely if a
    cancelled coroutine catches ``CancelledError`` and awaits forever, ``asyncio.wait(..., timeout=...)``
    imposes a hard wall-clock bound and detaches stuck cleanup tasks with exception retrieval (RT-P0-02).
    """
    bound = max(0.005, float(timeout_s))
    if cancel_first and not task.done():
        task.cancel()
    if not task.done():
        try:
            _done, pending = await asyncio.wait({task}, timeout=bound)
        except asyncio.CancelledError:
            if not task.done():
                task.cancel()
                _detach_timed_out_task(task)
            raise
        if pending:
            if cleanup_state is not None:
                cleanup_state["timed_out"] = True
            if not task.done():
                task.cancel()
            _done2, pending2 = await asyncio.wait({task}, timeout=min(0.01, bound * 0.25))
            if pending2:
                _detach_timed_out_task(task)
                return False, None, None
            _consume_bg_task_exception(task)
            return False, None, None
    if task.cancelled():
        return True, None, asyncio.CancelledError()
    exc = task.exception()
    if exc is not None:
        return True, None, exc
    return True, task.result(), None


@contextlib.asynccontextmanager
async def _cancel_preserving_aclosing(
    ait: Any,
    *,
    timeout_s: float = 3.0,
    cleanup_state: dict[str, bool] | None = None,
) -> AsyncIterator[Any]:
    """Close an async generator within a hard ``timeout_s`` wall-clock bound while preserving parent cancellation (RT-P0-02)."""
    try:
        yield ait
    finally:
        aclose_fn = getattr(ait, "aclose", None)
        if aclose_fn is not None:
            close_task: asyncio.Task[Any] = asyncio.create_task(aclose_fn())
            settled, _res, exc = await _bounded_await_task(
                close_task, timeout_s=timeout_s, cancel_first=False, cleanup_state=cleanup_state
            )
            if settled and isinstance(exc, Exception):
                _reraise_if_parent_cancelling(exc)
                raise exc


def _piece_text_tokens(piece: StreamPiece) -> int:
    """Return answer token count respecting explicit zero counts on decoder-drain pieces."""
    if piece.text_tokens is not None:
        return max(0, int(piece.text_tokens))
    if piece.tokens > 0:
        return int(piece.tokens)
    return 1 if piece.text else 0


def _piece_reasoning_tokens(piece: StreamPiece) -> int:
    """Return reasoning token count respecting explicit zero counts on decoder-drain pieces."""
    if piece.reasoning_tokens is not None:
        return max(0, int(piece.reasoning_tokens))
    if piece.tokens > 0 and (piece.reasoning or (not piece.text and not piece.think_closed)):
        return int(piece.tokens)
    return 1 if piece.reasoning else 0


async def _read_next(
    ait: AsyncIterator[StreamPiece],
    *,
    cancelled: asyncio.Event,
    extra_events: tuple[asyncio.Event, ...] = (),
    timeout_s: float = 3.0,
    cleanup_state: dict[str, bool] | None = None,
) -> tuple[str, Any]:
    """Cancellation-aware single-step async-iterator reader with bounded cleanup & cleanup-exception propagation (R10-P1-08 / R10-P2-19)."""
    if cancelled.is_set():
        return "cancelled", None
    for ev in extra_events:
        if ev.is_set():
            return "event", None

    next_task: asyncio.Task[StreamPiece] = asyncio.create_task(ait.__anext__())
    wait_c = asyncio.create_task(cancelled.wait())
    extra_waiters = tuple(asyncio.create_task(ev.wait()) for ev in extra_events)
    waiters = (wait_c, *extra_waiters)
    next_consumed = False
    outcome: tuple[str, Any] = ("cancelled", None)
    try:
        await asyncio.wait({next_task, *waiters}, return_when=asyncio.FIRST_COMPLETED)
        for w in waiters:
            if not w.done():
                w.cancel()
        await asyncio.gather(*waiters, return_exceptions=True)

        if cancelled.is_set():
            outcome = ("cancelled", None)
        elif next_task.done():
            next_consumed = True
            if next_task.cancelled():
                outcome = ("child_cancelled", None)
            else:
                exc = next_task.exception()
                if exc is not None:
                    outcome = ("eof", None) if isinstance(exc, StopAsyncIteration) else ("error", exc)
                elif any(ev.is_set() for ev in extra_events):
                    outcome = ("event", None)
                else:
                    outcome = ("item", next_task.result())
        elif any(ev.is_set() for ev in extra_events):
            outcome = ("event", None)
        else:
            next_consumed = True
            if next_task.cancelled():
                outcome = ("child_cancelled", None)
            else:
                exc = next_task.exception()
                if exc is not None:
                    outcome = ("eof", None) if isinstance(exc, StopAsyncIteration) else ("error", exc)
                else:
                    outcome = ("item", next_task.result())
    finally:
        for w in waiters:
            if not w.done():
                w.cancel()
        if waiters:
            await asyncio.gather(*waiters, return_exceptions=True)
        cleanup_exc: BaseException | None = None
        if not next_consumed:
            settled, _res, exc = await _bounded_await_task(
                next_task, timeout_s=timeout_s, cancel_first=True, cleanup_state=cleanup_state
            )
            if settled and isinstance(exc, Exception) and not isinstance(exc, StopAsyncIteration):
                cleanup_exc = exc
        # Preserve genuine cleanup failures raised while cancelling an opener/stream on competing event (R10-P2-19).
        if cleanup_exc is not None and outcome[0] == "event" and not cancelled.is_set():
            outcome = ("error", cleanup_exc)
    return outcome


async def _await_cancelable(
    coro: Awaitable[Any],
    *,
    cancelled: asyncio.Event,
    extra_events: tuple[asyncio.Event, ...] = (),
    timeout_s: float = 3.0,
    cleanup_state: dict[str, bool] | None = None,
) -> tuple[str, Any]:
    """Run a one-shot coroutine (e.g. ``probe_once``) racing against cancellation with bounded cleanup (R10-P1-08 / R10-P2-19)."""
    if cancelled.is_set():
        if hasattr(coro, "close"):
            coro.close()
        return "cancelled", None
    for ev in extra_events:
        if ev.is_set():
            if hasattr(coro, "close"):
                coro.close()
            return "event", None

    task = asyncio.create_task(coro)  # type: ignore[arg-type]
    wait_c = asyncio.create_task(cancelled.wait())
    extra_waiters = tuple(asyncio.create_task(ev.wait()) for ev in extra_events)
    waiters = (wait_c, *extra_waiters)
    task_consumed = False
    outcome: tuple[str, Any] = ("cancelled", None)
    try:
        await asyncio.wait({task, *waiters}, return_when=asyncio.FIRST_COMPLETED)
        for w in waiters:
            if not w.done():
                w.cancel()
        await asyncio.gather(*waiters, return_exceptions=True)

        if cancelled.is_set():
            outcome = ("cancelled", None)
        elif task.done():
            task_consumed = True
            if task.cancelled():
                outcome = ("child_cancelled", None)
            else:
                exc = task.exception()
                if exc is not None:
                    outcome = ("error", exc)
                elif any(ev.is_set() for ev in extra_events):
                    outcome = ("event", None)
                else:
                    outcome = ("ok", task.result())
        elif any(ev.is_set() for ev in extra_events):
            outcome = ("event", None)
        else:
            task_consumed = True
            if task.cancelled():
                outcome = ("child_cancelled", None)
            else:
                exc = task.exception()
                if exc is not None:
                    outcome = ("error", exc)
                else:
                    outcome = ("ok", task.result())
    finally:
        for w in waiters:
            if not w.done():
                w.cancel()
        if waiters:
            await asyncio.gather(*waiters, return_exceptions=True)
        cleanup_exc: BaseException | None = None
        if not task_consumed:
            settled, _res, exc = await _bounded_await_task(
                task, timeout_s=timeout_s, cancel_first=True, cleanup_state=cleanup_state
            )
            if settled and isinstance(exc, Exception):
                cleanup_exc = exc
        if cleanup_exc is not None and outcome[0] == "event" and not cancelled.is_set():
            outcome = ("error", cleanup_exc)
    return outcome


def extract_usage_tokens(usage: dict[str, Any] | None) -> dict[str, int] | None:
    """Extract normalized prompt / cached / uncached-prefill / completion token counts from OpenAI/vLLM usage."""
    if not isinstance(usage, dict):
        return None
    pt_raw = usage.get("prompt_tokens")
    ct_raw = usage.get("completion_tokens")
    if pt_raw is None and ct_raw is None:
        return None
    prompt_tokens = max(0, int(pt_raw or 0))
    completion_tokens = max(0, int(ct_raw or 0))
    details = usage.get("prompt_tokens_details")
    cached_raw: Any = None
    if isinstance(details, dict) and details.get("cached_tokens") is not None:
        cached_raw = details.get("cached_tokens")
    elif usage.get("cached_tokens") is not None:
        cached_raw = usage.get("cached_tokens")
    elif usage.get("prompt_cache_hit_tokens") is not None:
        cached_raw = usage.get("prompt_cache_hit_tokens")
    has_cached = cached_raw is not None
    cached_tokens = min(prompt_tokens, max(0, int(cached_raw or 0))) if has_cached else 0
    uncached = max(0, prompt_tokens - cached_tokens)
    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "uncached_prefill_tokens": uncached,
        "completion_tokens": completion_tokens,
        "cached_reported": 1 if has_cached else 0,
    }


class _UsageAccumulator:
    """Accumulates per-call OpenAI/vLLM token & KV prefix cache usage across F and A streams."""

    def __init__(self) -> None:
        self.f_prompt = 0
        self.f_cached = 0
        self.f_uncached = 0
        self.f_completion = 0
        self.f_calls = 0
        self.f_cached_reported = 0
        self.a_prompt = 0
        self.a_cached = 0
        self.a_uncached = 0
        self.a_completion = 0
        self.a_calls = 0
        self.a_cached_reported = 0
        self._seen_ids: set[int] = set()

    def record(self, stream_kind: str, usage: dict[str, Any] | None) -> dict[str, int] | None:
        if usage is None or id(usage) in self._seen_ids:
            return None
        parsed = extract_usage_tokens(usage)
        if parsed is None:
            return None
        self._seen_ids.add(id(usage))
        if stream_kind == "formulation":
            self.f_prompt += parsed["prompt_tokens"]
            self.f_cached += parsed["cached_tokens"]
            self.f_uncached += parsed["uncached_prefill_tokens"]
            self.f_completion += parsed["completion_tokens"]
            self.f_calls += 1
            self.f_cached_reported += parsed["cached_reported"]
        else:
            self.a_prompt += parsed["prompt_tokens"]
            self.a_cached += parsed["cached_tokens"]
            self.a_uncached += parsed["uncached_prefill_tokens"]
            self.a_completion += parsed["completion_tokens"]
            self.a_calls += 1
            self.a_cached_reported += parsed["cached_reported"]
        return parsed

    def summary(self, *, a_model_calls: int = 0) -> dict[str, Any]:
        tot_prompt = self.f_prompt + self.a_prompt
        tot_cached = self.f_cached + self.a_cached
        tot_uncached = self.f_uncached + self.a_uncached
        tot_comp = self.f_completion + self.a_completion
        a_hit = round(self.a_cached / self.a_prompt, 4) if (self.a_prompt > 0 and self.a_cached_reported > 0) else None
        tot_hit = round(tot_cached / tot_prompt, 4) if (tot_prompt > 0 and (self.f_cached_reported + self.a_cached_reported) > 0) else None
        extra_ratio = round(self.a_uncached / self.f_prompt, 4) if (self.f_prompt > 0 and self.a_calls > 0) else None
        return {
            "f_usage_calls": self.f_calls,
            "a_usage_calls": self.a_calls,
            "a_calls_without_usage": max(0, int(a_model_calls) - self.a_calls),
            "f_prompt_tokens": self.f_prompt,
            "f_cached_tokens": self.f_cached,
            "f_uncached_prefill_tokens": self.f_uncached,
            "f_completion_tokens": self.f_completion,
            "a_prompt_tokens": self.a_prompt,
            "a_cached_tokens": self.a_cached,
            "a_uncached_prefill_tokens": self.a_uncached,
            "a_completion_tokens": self.a_completion,
            "total_prompt_tokens": tot_prompt,
            "total_cached_tokens": tot_cached,
            "total_uncached_prefill_tokens": tot_uncached,
            "total_completion_tokens": tot_comp,
            "cached_reported_calls": self.f_cached_reported + self.a_cached_reported,
            "kv_cache_hit_rate": tot_hit,
            "a_kv_cache_hit_rate": a_hit,
            "extra_prefill_tokens": self.a_uncached,
            "extra_prefill_ratio_vs_f": extra_ratio,
        }


class PlaybackMonitor:
    """Tracks real downlink audio watermark fed by DuplexController + local in-flight clause estimates."""

    def __init__(self, seconds_per_char: float = 0.18, clock: Callable[[], float] = time.monotonic) -> None:
        self.seconds_per_char = seconds_per_char
        self.clock = clock
        self.has_controller_ack = False
        self.unplayed_s = 0.0
        self.pending_clauses = 0
        self.tts_lead_s = 0.0
        self.controller_seen_clauses = 0
        self._local_emitted: dict[int, tuple[float, float]] = {}  # clause_index -> (t_emit, est_s)
        self._fallback_play_end = 0.0
        self._fallback_gaps_s: list[float] = []
        self._emit_count = 0
        self.changed = asyncio.Event()

    def on_emit(self, clause_index: int, text: str) -> None:
        now = self.clock()
        est = _estimate_speech_seconds(text, self.seconds_per_char)
        if self._emit_count > 0:
            gap = max(0.0, now - self._fallback_play_end)
            self._fallback_gaps_s.append(round(gap, 4))
        self._emit_count += 1
        self._local_emitted[clause_index] = (now, est)
        self._fallback_play_end = max(self._fallback_play_end, now) + est

    def rebuffer_metrics(self) -> dict[str, Any]:
        """Return inter-segment playback gap / rebuffering summary for this turn."""
        gaps = list(self._fallback_gaps_s)
        stalls_10ms = [g for g in gaps if g > 0.01]
        stalls_100ms = [g for g in gaps if g > 0.10]
        return {
            "transitions": len(gaps),
            "rebuffer_events": len(stalls_10ms),
            "rebuffer_events_100ms": len(stalls_100ms),
            "rebuffer_gap_total_s": round(sum(stalls_10ms), 4),
            "rebuffer_gap_max_s": round(max(gaps), 4) if gaps else 0.0,
            "inter_segment_gaps_s": gaps,
        }

    def update_from_controller(self, state: dict[str, Any]) -> None:
        self.has_controller_ack = True
        if state.get("unplayed_s") is not None:
            self.unplayed_s = max(0.0, float(state["unplayed_s"]))
        if state.get("pending_clauses") is not None:
            self.pending_clauses = max(0, int(state["pending_clauses"]))
        if state.get("tts_lead_s") is not None:
            self.tts_lead_s = max(0.0, float(state["tts_lead_s"]))
        if state.get("seen_clauses") is not None:
            self.controller_seen_clauses = max(self.controller_seen_clauses, int(state["seen_clauses"]))
            for idx in list(self._local_emitted):
                if idx < self.controller_seen_clauses:
                    del self._local_emitted[idx]
        self.changed.set()

    def schedule_state(self) -> tuple[float, int]:
        """Returns ``(estimated_unplayed_seconds, pending_segments_count)``."""
        if self.has_controller_ack:
            unseen_est = sum(
                est for idx, (_, est) in self._local_emitted.items() if idx >= self.controller_seen_clauses
            )
            unseen_cnt = sum(1 for idx in self._local_emitted if idx >= self.controller_seen_clauses)
            return self.unplayed_s + unseen_est, self.pending_clauses + unseen_cnt
        now = self.clock()
        rem = max(0.0, self._fallback_play_end - now)
        recent_pending = sum(1 for t_emit, _ in self._local_emitted.values() if now - t_emit < 0.35)
        return rem, recent_pending

    def lead_seconds(self) -> float:
        return self.tts_lead_s


@dataclass
class TwsTurnResult:
    text: str = ""
    text_raw: str = ""
    reasoning: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None
    cancelled: bool = False
    usage: dict[str, Any] | None = None
    metrics: dict[str, Any] = field(default_factory=dict)


class TwsTurnEngine:
    """Runs one full assistant turn under Training-Free dual-stream orchestration."""

    def __init__(
        self,
        backend: TwsBackend,
        cfg: TwsConfig,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.backend = backend
        self.cfg = cfg
        self.clock = clock

    async def run(
        self,
        ctx: TurnContext,
        *,
        user_text: str | None,
        monitor: PlaybackMonitor,
        cancelled: asyncio.Event,
        on_clause: ClauseCallback,
        on_tool_call: ToolCallback,
        on_event: EventCallback,
        normalizer: NormalizerFn = lambda text, _lang: text,
    ) -> TwsTurnResult:
        t0 = self.clock()
        lang = norm_lang(ctx.lang)
        controls = control_spellings_for_config(self.cfg)
        eff_tools, eff_tool_choice, offered_tools = resolve_effective_tools(ctx.tools, ctx.tool_choice)
        requires_tool = eff_tool_choice == "required" or isinstance(eff_tool_choice, dict)
        required_tool_name = (
            str((eff_tool_choice.get("function") or {}).get("name") or "").strip()
            if isinstance(eff_tool_choice, dict)
            else None
        )
        cleanup_state: dict[str, bool] = {"timed_out": False}
        abort_s = self.cfg.abort_timeout_s
        public_tokens_used = 0

        def _cap_public_tokens(default_cap: int) -> int:
            if ctx.max_output_tokens is None:
                return max(1, int(default_cap))
            rem = int(ctx.max_output_tokens) - public_tokens_used
            return max(0, min(int(default_cap), rem))

        has_audio = (ctx.audio16k is not None) or messages_have_audio(ctx.messages)
        think = wants_thinking(self.cfg, user_text, has_audio=has_audio)
        f_temp = float(
            self.cfg.f_temperature
            if self.cfg.f_temperature is not None
            else ctx.sampling.get("temperature", 0.6)
        )
        a_temp = float(
            self.cfg.a_temperature
            if self.cfg.a_temperature is not None
            else min(0.4, float(ctx.sampling.get("temperature", 0.3)))
        )

        def _new_pipeline() -> SpokenPipeline:
            return SpokenPipeline(
                hold_chars=self.cfg.hold_chars,
                spoken_v2=self.cfg.spoken_v2,
                math_speech=self.cfg.math_speech,
                lang=lang,
                controls=controls,
                think_open=self.cfg.think_open,
                think_close=self.cfg.think_close,
            )

        def _new_public_filter() -> PublicTextFilter:
            return PublicTextFilter(
                open_tag=self.cfg.think_open,
                close_tag=self.cfg.think_close,
                controls=controls,
            )

        pipeline = _new_pipeline()
        sent_pos = 0
        opening_chars = 0
        opening_was_model = False
        opener_attempted = False
        opener_emitted = False
        opener_status = "not_applicable"
        clause_index = 0
        first_token_sent = False
        first_emit_at: float | None = None
        first_substantive_at: float | None = None
        substantive_emitted = False
        # Strictly tracks speculative speech (opening / opener / mid-thought), NEVER Path A direct clauses!
        speculative_emitted = False
        emitted_clauses: list[str] = []
        a_model_calls = 0
        probe_calls = 0
        f_preempted_calls = 0
        cancelled_model_calls = 0
        early_stopped_calls = 0
        ttft_think_ms: float | None = None
        think_closed_at: float | None = None
        think_overshoot_tokens = 0
        continuation_overshoot_tokens = 0
        answer_lead_s: float | None = None
        emitted_calls: list[dict[str, Any]] = []
        seen_call_ids: set[str] = set()
        speech_boundary_signaled = False
        usage_last: dict[str, Any] | None = None
        usage_acc = _UsageAccumulator()
        calls_log: list[dict[str, Any]] = []
        finish_reason: str | None = None

        f_still_thinking: Callable[[], bool] = lambda: True

        def _emitted_text() -> str:
            return _join_emitted_clauses(emitted_clauses)

        def _continuation_spoken_prefix(pipe: SpokenPipeline, cur_sent_pos: int) -> str:
            """Build model continuation prefix from authoritative emitted speech + retained lexical tail."""
            emitted = _emitted_text()
            retained = pipe.committed[cur_sent_pos:] + pipe.uncommitted
            if not emitted:
                return retained
            if not retained:
                return emitted
            return _join_emitted_clauses([emitted, retained])

        async def _emit_first_token() -> None:
            nonlocal first_token_sent
            if not first_token_sent and not cancelled.is_set():
                first_token_sent = True
                await on_event("first_token", {"ms": (self.clock() - t0) * 1000.0})

        async def _emit_clause(
            raw_text: str,
            tokens: int,
            *,
            final: bool = False,
            is_opening: bool = False,
            speculative: bool = False,
            require_thinking: bool = False,
        ) -> tuple[str, str | None]:
            """Single owner of normalization & clause emission. Returns ``(status, emitted_text)``
            where status is ``emitted | filtered | aborted``.
            """
            nonlocal clause_index, first_emit_at, first_substantive_at, speculative_emitted, substantive_emitted
            if cancelled.is_set():
                return "aborted", None
            if require_thinking and not f_still_thinking():
                return "aborted", None
            text = normalizer(raw_text, lang).strip()
            if not text or not speakable(text):
                return "filtered", None
            await _emit_first_token()
            if cancelled.is_set():
                return "aborted", None
            if require_thinking and not f_still_thinking():
                return "aborted", None
            idx = clause_index
            if is_opening:
                await on_event("tws_opening_emit", {"index": idx, "text": text})
                if cancelled.is_set() or (require_thinking and not f_still_thinking()):
                    if not cancelled.is_set():
                        await on_event("tws_opening_aborted", {"index": idx, "reason": "f_done_during_callback"})
                    return "aborted", None
            # Atomic commit point (no await before updating engine state)
            clause_index += 1
            now = self.clock()
            if first_emit_at is None:
                first_emit_at = now
            if speculative:
                speculative_emitted = True
            if not is_opening:
                substantive_emitted = True
                if first_substantive_at is None:
                    first_substantive_at = now
            emitted_clauses.append(text)
            monitor.on_emit(idx, text)
            if final:
                nonlocal speech_boundary_signaled
                speech_boundary_signaled = True
            await on_clause(text, idx, max(1, tokens), final)
            return "emitted", text

        async def _release_pipeline(
            pipe: SpokenPipeline,
            *,
            drain: bool,
            marks: str = SEGMENT_PUNCT,
            tokens: int = 1,
            is_opening: bool = False,
            final_chunk: bool = False,
            speculative: bool = False,
            require_thinking: bool = False,
            preserve_word_tail: bool = False,
            min_cut_pos: int = 0,
        ) -> str | None:
            nonlocal sent_pos
            if cancelled.is_set():
                return None
            pending = pipe.committed[sent_pos:]
            if not pending:
                return None
            if drain:
                cut = _safe_truncated_cut(pending) if preserve_word_tail else len(pending)
            else:
                search_start = max(sent_pos, min_cut_pos)
                if search_start >= len(pipe.committed):
                    return None
                comma_min = self.cfg.comma_min_chars
                if comma_min > 0 and _has_substantive() and ("," in marks or "，" in marks):
                    strong_marks = "".join(c for c in marks if c not in ",，")
                    rel_strong = (
                        last_segment_mark(pipe.committed[search_start:], pipe.committed[:search_start], strong_marks)
                        if strong_marks
                        else 0
                    )
                    strong_cut = ((search_start - sent_pos) + rel_strong) if rel_strong > 0 else 0
                    if strong_cut >= self.cfg.emit_min_chars:
                        cut = strong_cut
                    else:
                        rel_any = last_segment_mark(pipe.committed[search_start:], pipe.committed[:search_start], marks)
                        any_cut = ((search_start - sent_pos) + rel_any) if rel_any > 0 else 0
                        cut = any_cut if any_cut >= max(self.cfg.emit_min_chars, comma_min) else 0
                else:
                    rel_cut = last_segment_mark(pipe.committed[search_start:], pipe.committed[:search_start], marks)
                    cut = ((search_start - sent_pos) + rel_cut) if rel_cut > 0 else 0
            if not cut:
                return None
            if not drain and cut < self.cfg.emit_min_chars:
                return None
            chunk = pending[:cut]
            if not speakable(chunk):
                # Consume finalized non-speakable punctuation so it never blocks or pollutes later clauses
                sent_pos += cut
                return None
            status, emitted_text = await _emit_clause(
                chunk,
                tokens,
                final=final_chunk,
                is_opening=is_opening,
                speculative=speculative,
                require_thinking=require_thinking,
            )
            if status in ("emitted", "filtered"):
                # Advance cursor on BOTH emitted and normalizer-filtered finalized clauses so rejected
                # input can neither suppress nor reappear in subsequent valid clauses!
                sent_pos += cut
            return emitted_text

        def _filter_authorized_tool_calls(
            calls: list[dict[str, Any]], *, enforce_offered: bool = True
        ) -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            local_seen = set(seen_call_ids)
            reserved_ids = set(local_seen)
            for c in calls:
                if isinstance(c, dict) and c.get("id"):
                    reserved_ids.add(str(c["id"]))
            synth_seq = len(emitted_calls)
            for c in calls:
                if not isinstance(c, dict):
                    continue
                name = c.get("name")
                args_val = c.get("arguments")
                if not isinstance(name, str) or not name.strip() or not isinstance(args_val, dict):
                    continue
                if c.get("error") or not all_json_values_finite(args_val):
                    continue
                if enforce_offered and name.strip() not in offered_tools:
                    continue
                raw_cid = str(c.get("id") or "").strip()
                if raw_cid:
                    cid = raw_cid
                else:
                    while f"call_tws_{synth_seq}" in reserved_ids:
                        synth_seq += 1
                    cid = f"call_tws_{synth_seq}"
                    synth_seq += 1
                    reserved_ids.add(cid)
                if cid in local_seen:
                    continue
                local_seen.add(cid)
                out.append({**c, "id": cid, "name": name.strip()})
            return out

        async def _emit_tool_calls(calls: list[dict[str, Any]], *, enforce_offered: bool = True) -> None:
            for item in _filter_authorized_tool_calls(calls, enforce_offered=enforce_offered):
                if cancelled.is_set():
                    return
                seen_call_ids.add(item["id"])
                emitted_calls.append(item)
                await on_tool_call(item)

        def _validate_required_tool_choice() -> None:
            if cancelled.is_set() or not requires_tool:
                return
            if not emitted_calls:
                raise UpstreamError(f"required tool_choice={eff_tool_choice!r} was not satisfied by model output")
            if required_tool_name and not any(c.get("name") == required_tool_name for c in emitted_calls):
                raise UpstreamError(
                    f"named tool_choice={required_tool_name!r} was not satisfied by model output"
                )

        async def _signal_clause_end_if_needed(*, has_tools: bool) -> None:
            nonlocal speech_boundary_signaled
            if cancelled.is_set() or speech_boundary_signaled:
                return
            if emitted_clauses or not has_tools:
                speech_boundary_signaled = True
                await on_event("clause_end", {"index": clause_index})

        def _has_substantive() -> bool:
            return substantive_emitted

        def _current_tau() -> float:
            if not self.cfg.tau_auto or answer_lead_s is None:
                return self.cfg.tau_seconds
            return max(self.cfg.tau_seconds, answer_lead_s + monitor.lead_seconds() + self.cfg.tau_margin)

        def _note_answer_lead(began: float) -> None:
            nonlocal answer_lead_s
            lead = max(0.0, self.clock() - began)
            answer_lead_s = lead if answer_lead_s is None else 0.5 * (answer_lead_s + lead)

        def _flush_parsed_text_tools(
            pipe: SpokenPipeline,
            *,
            truncated: bool = False,
            fr: str | None = None,
        ) -> list[dict[str, Any]]:
            if truncated or fr not in ("stop", "tool_calls", "function_call", None):
                return []
            if not eff_tools or pipe.tool_filter.rejected or not pipe.tool_filter.in_call or not pipe.tool_filter.captured:
                return []
            return parse_tool_calls_from_text(
                pipe.tool_filter.captured,
                eff_tools,
                require_complete=True,
                think_open=self.cfg.think_open,
                think_close=self.cfg.think_close,
            )

        # -------------------------------------------------------------- Fast no-think path
        if not think:
            began = self.clock()
            toks_acc = 0
            total_toks = 0
            ans_raw_buf = ""
            ans_raw_deltas: list[str] = []
            ans_emitted_parts: list[str] = []
            ans_deferred_tcs: list[dict[str, Any]] = []
            ans_max_toks = _cap_public_tokens(self.cfg.max_continuation_tokens)
            if not cancelled.is_set() and ans_max_toks > 0:
                a_model_calls += 1
                async with _cancel_preserving_aclosing(
                    self.backend.stream_speak(
                        ctx,
                        kind="answer",
                        thought="",
                        spoken="",
                        prompt_note="",
                        max_tokens=ans_max_toks,
                        temperature=a_temp,
                    ),
                    timeout_s=abort_s,
                    cleanup_state=cleanup_state,
                ) as stream:
                    ait = stream.__aiter__()
                    while True:
                        status, val = await _read_next(
                            ait, cancelled=cancelled, timeout_s=abort_s, cleanup_state=cleanup_state
                        )
                        if status == "cancelled":
                            cancelled_model_calls += 1
                            break
                        if status == "eof":
                            break
                        if status == "child_cancelled":
                            raise RuntimeError("no-think answer stream was cancelled unexpectedly")
                        if status == "error":
                            raise val
                        piece: StreamPiece = val
                        if piece.usage:
                            usage_last = piece.usage
                            usage_acc.record("answer", piece.usage)
                        add_t = _piece_text_tokens(piece)
                        if add_t > 0:
                            toks_acc += add_t
                            total_toks += add_t
                            public_tokens_used += add_t
                        if piece.text:
                            ans_raw_buf += piece.text
                            ans_raw_deltas.append(piece.text)
                            pipeline.push(piece.text)
                            if not requires_tool:
                                em = await _release_pipeline(pipeline, drain=False, tokens=max(1, toks_acc))
                                if em is not None:
                                    ans_emitted_parts.append(em)
                                    toks_acc = 0
                        pf_a = pipeline.public_filter
                        if piece.finish_reason == "length" or pf_a.definitely_blocks_structured_tools or (piece.text and pf_a.last_push_entered_blocked):
                            ans_deferred_tcs.clear()
                        if piece.finish_reason != "length" and not pf_a.definitely_blocks_structured_tools:
                            if pf_a.has_unresolved_prefix:
                                if piece.tool_calls:
                                    ans_deferred_tcs.extend(piece.tool_calls)
                            else:
                                ready_tcs = _filter_authorized_tool_calls([*ans_deferred_tcs, *piece.tool_calls])
                                ans_deferred_tcs.clear()
                                if ready_tcs:
                                    pipeline.flush_downstream_speech()
                                    em = await _release_pipeline(
                                        pipeline, drain=True, tokens=max(1, toks_acc), final_chunk=True
                                    )
                                    if em is not None:
                                        ans_emitted_parts.append(em)
                                    else:
                                        await _signal_clause_end_if_needed(has_tools=True)
                                    toks_acc = 0
                                    await _emit_tool_calls(ready_tcs)
                        if piece.finish_reason:
                            finish_reason = piece.finish_reason
                            if not ctx.stream_usage or piece.usage is not None:
                                break
            if not cancelled.is_set():
                pipeline.seal(drop_partial_tool=(finish_reason == "length"))
                pending_struct_tcs = (
                    list(ans_deferred_tcs)
                    if (
                        ans_deferred_tcs
                        and not pipeline.public_filter.definitely_blocks_structured_tools
                        and finish_reason in ("stop", "tool_calls", "function_call", None)
                    )
                    else []
                )
                ans_deferred_tcs.clear()
                text_tools = _flush_parsed_text_tools(pipeline, truncated=(finish_reason == "length"), fr=finish_reason)
                terminal_tcs = _filter_authorized_tool_calls([*pending_struct_tcs, *text_tools], enforce_offered=True)
                if requires_tool and not emitted_calls and not terminal_tcs:
                    _validate_required_tool_choice()
                # Always release pre-tool speech BEFORE dispatching text-extracted/deferred tool callbacks (RT-P1-09).
                em_fin = await _release_pipeline(
                    pipeline, drain=True, tokens=max(1, toks_acc), final_chunk=True
                )
                if em_fin is not None:
                    ans_emitted_parts.append(em_fin)
                else:
                    await _signal_clause_end_if_needed(has_tools=bool(emitted_calls or terminal_tcs))
                if terminal_tcs:
                    await _emit_tool_calls(terminal_tcs, enforce_offered=True)
                _validate_required_tool_choice()
            is_cancelled = cancelled.is_set()
            calls_log.append({
                "call": len(calls_log) + 1,
                "kind": "answer",
                "reason": "no_think",
                "think_tokens": 0,
                "new_tokens": 0,
                "tokens": total_toks,
                "f_prefix_text": "",
                "said_prefix": "",
                "raw_text": ans_raw_buf,
                "raw_deltas": ans_raw_deltas,
                "ended_by": "cancelled" if is_cancelled else (finish_reason or "stop"),
                "started_s": round(began - t0, 4),
                "made_s": round(self.clock() - t0, 4),
                "seconds": round(self.clock() - began, 3),
                "text": _join_emitted_clauses(ans_emitted_parts),
                "emitted": bool(ans_emitted_parts),
            })
            return TwsTurnResult(
                text=_emitted_text(),
                text_raw=pipeline.committed,
                reasoning="",
                tool_calls=emitted_calls,
                finish_reason="cancelled" if is_cancelled else ("tool_calls" if emitted_calls else (finish_reason or "stop")),
                cancelled=is_cancelled,
                usage=usage_last,
                metrics=self._build_metrics(
                    t0, ttft_think_ms, first_emit_at, first_substantive_at, think_closed_at,
                    0, None, opening_chars, calls_log,
                    think=False,
                    opener_attempted=opener_attempted,
                    opener_emitted=opener_emitted,
                    opener_status=opener_status,
                    think_overshoot_tokens=0,
                    continuation_overshoot_tokens=0,
                    a_model_calls=a_model_calls,
                    probe_calls=probe_calls,
                    f_preempted_calls=f_preempted_calls,
                    cancelled_model_calls=cancelled_model_calls,
                    early_stopped_calls=early_stopped_calls,
                    speech_segments=len(emitted_clauses),
                    cancel_cleanup_timed_out=cleanup_state["timed_out"],
                    kv_cache_usage=usage_acc.summary(a_model_calls=a_model_calls),
                    rebuffering=monitor.rebuffer_metrics(),
                ),
            )

        # -------------------------------------------------------------- Dual-stream path (F + A)
        pace = Pace(self.cfg)
        f_thought_parts: list[str] = []
        f_char_len = 0
        f_tokens = 0
        f_token_char_map: list[list[int]] = [[0, 0]]
        f_direct_tokens = 0

        def _record_f_map() -> None:
            pair = [f_tokens, f_char_len]
            if f_token_char_map[-1] != pair:
                f_token_char_map.append(pair)
        f_last_progress_at = t0
        f_closed_by: str | None = None          # model | limit
        f_error: BaseException | None = None
        f_cancel_expected = False
        f_stream_entered = False
        f_stream_active = False
        f_stream_completed = False
        f_closing = False
        f_stream_cancelled_counted = False
        f_progress = asyncio.Event()
        f_think_done = asyncio.Event()
        direct_queue: asyncio.Queue[StreamPiece | None] = asyncio.Queue()
        direct_queue_closed = False

        def _close_direct_queue() -> None:
            nonlocal direct_queue_closed
            if not direct_queue_closed:
                direct_queue_closed = True
                direct_queue.put_nowait(None)

        def _direct_cont_cap() -> int:
            return (
                min(self.cfg.max_continuation_tokens, max(1, int(ctx.max_output_tokens)))
                if ctx.max_output_tokens is not None
                else self.cfg.max_continuation_tokens
            )

        def _enqueue_direct_piece(piece: StreamPiece, t_toks: int) -> bool:
            """Enforce ``max_continuation_tokens`` (and request ``max_output_tokens``) on Path A."""
            nonlocal f_direct_tokens, continuation_overshoot_tokens
            cont_cap = _direct_cont_cap()
            if t_toks <= 0:
                # Never enqueue a mixed reasoning+answer piece with reasoning tokens attached!
                direct_queue.put_nowait(
                    StreamPiece(
                        text=piece.text,
                        tokens=0,
                        reasoning_tokens=0,
                        text_tokens=0,
                        think_closed=piece.think_closed,
                        finish_reason=piece.finish_reason,
                        tool_calls=piece.tool_calls,
                        usage=piece.usage,
                    )
                )
                return False
            remaining = cont_cap - f_direct_tokens
            if remaining <= 0:
                direct_queue.put_nowait(StreamPiece(finish_reason="length", usage=piece.usage))
                return True
            if t_toks > remaining:
                # Truncate oversized estimated-token text chunk to remaining budget; record any unavoidable overshoot
                if piece.text:
                    kept_txt, kept_toks = _truncate_text_to_tokens(piece.text, remaining)
                    if kept_txt:
                        f_direct_tokens += kept_toks
                        if kept_toks > remaining:
                            continuation_overshoot_tokens += kept_toks - remaining
                        direct_queue.put_nowait(
                            StreamPiece(
                                text=kept_txt,
                                tokens=kept_toks,
                                reasoning_tokens=0,
                                text_tokens=kept_toks,
                                think_closed=piece.think_closed,
                                finish_reason="length",
                                usage=piece.usage,
                            )
                        )
                        return True
                continuation_overshoot_tokens += t_toks - remaining
                f_direct_tokens += t_toks
                direct_queue.put_nowait(
                    StreamPiece(
                        text=piece.text,
                        tokens=t_toks,
                        reasoning_tokens=0,
                        text_tokens=t_toks,
                        think_closed=piece.think_closed,
                        finish_reason="length",
                        usage=piece.usage,
                    )
                )
                return True
            f_direct_tokens += t_toks
            if f_direct_tokens >= cont_cap and not piece.finish_reason:
                direct_queue.put_nowait(
                    StreamPiece(
                        text=piece.text,
                        tokens=t_toks,
                        reasoning_tokens=0,
                        text_tokens=t_toks,
                        think_closed=piece.think_closed,
                        finish_reason="length",
                        tool_calls=piece.tool_calls,
                        usage=piece.usage,
                    )
                )
                return True
            direct_queue.put_nowait(
                StreamPiece(
                    text=piece.text,
                    tokens=t_toks,
                    reasoning_tokens=0,
                    text_tokens=t_toks,
                    think_closed=piece.think_closed,
                    finish_reason=piece.finish_reason,
                    tool_calls=piece.tool_calls,
                    usage=piece.usage,
                )
            )
            return False

        def _notify_f_closed(ts: float) -> None:
            cb = getattr(self.backend, "on_formulation_closed", None)
            if callable(cb):
                cb(ctx, ts)

        async def _run_formulation() -> None:
            nonlocal f_tokens, f_char_len, f_closed_by, f_error, f_stream_entered, f_stream_active
            nonlocal f_stream_completed, f_closing, f_stream_cancelled_counted, cancelled_model_calls
            nonlocal ttft_think_ms, think_closed_at, usage_last, think_overshoot_tokens, f_last_progress_at
            f_max_toks = self.cfg.max_think_tokens + _direct_cont_cap()
            awaiting_closure_at_limit = False
            closure_lookahead_frames = 0
            max_closure_lookahead = max(4, len(self.cfg.think_close))

            def _close_f_state(reason: str) -> None:
                nonlocal f_closed_by, think_closed_at
                f_closed_by = reason
                think_closed_at = self.clock()
                pace.finalize()
                _notify_f_closed(think_closed_at)
                f_think_done.set()
                f_progress.set()
            try:
                f_stream_entered = True
                f_stream_active = True
                async with _cancel_preserving_aclosing(
                    self.backend.stream_think(
                        ctx,
                        max_tokens=f_max_toks,
                        temperature=f_temp,
                    ),
                    timeout_s=abort_s,
                    cleanup_state=cleanup_state,
                ) as stream:
                    try:
                        async for piece in stream:
                            if cancelled.is_set():
                                return
                            if piece.usage:
                                usage_last = piece.usage
                                usage_acc.record("formulation", piece.usage)
                            if f_closed_by is None:
                                r_toks = _piece_reasoning_tokens(piece)
                                t_toks = (
                                    max(0, int(piece.text_tokens))
                                    if piece.text_tokens is not None
                                    else (
                                        piece.tokens
                                        if (piece.text and not piece.reasoning)
                                        else (estimate_tokens(piece.text) if piece.text else 0)
                                    )
                                )
                                if awaiting_closure_at_limit:
                                    # Bounded closure lookahead at exact max_think_tokens:
                                    # accept zero-token decoder flushes (already counted IDs) and immediately arriving </think>,
                                    # while rejecting ANY additional reasoning tokens beyond budget!
                                    if r_toks > 0:
                                        think_overshoot_tokens += r_toks
                                        _close_f_state("limit")
                                        return
                                    if piece.reasoning:
                                        f_thought_parts.append(piece.reasoning)
                                        f_char_len += len(piece.reasoning)
                                        _record_f_map()
                                        pace.observe(
                                            piece.reasoning,
                                            f_tokens,
                                            boundary_token_offset=piece.boundary_token_offset,
                                            pending_dot_token_offset=piece.pending_dot_token_offset,
                                        )
                                        f_progress.set()
                                    if piece.think_closed:
                                        if piece.finish_reason or piece.stream_done:
                                            f_stream_completed = True
                                        _close_f_state("model")
                                        if speculative_emitted:
                                            return
                                        if piece.text or piece.tool_calls or piece.finish_reason or piece.usage:
                                            if _enqueue_direct_piece(piece, t_toks):
                                                return
                                        if piece.stream_done:
                                            _close_direct_queue()
                                            return
                                        continue
                                    if piece.finish_reason in ("stop", "length") or piece.stream_done:
                                        f_stream_completed = True
                                        _close_f_state("limit")
                                        return
                                    closure_lookahead_frames += 1
                                    if closure_lookahead_frames > max_closure_lookahead:
                                        _close_f_state("limit")
                                        return
                                    continue
                                if piece.reasoning or r_toks > 0:
                                    if piece.reasoning and ttft_think_ms is None:
                                        ttft_think_ms = (self.clock() - t0) * 1000.0
                                        await on_event("tws_think_start", {"ms": round(ttft_think_ms, 1)})
                                        if cancelled.is_set():
                                            return
                                    remaining_think = self.cfg.max_think_tokens - f_tokens
                                    if r_toks > remaining_think:
                                        # Bound coalesced crossing reasoning piece BEFORE appending (R5-P2-08 / R10-P1-09)
                                        kept_r = ""
                                        kept_t = 0
                                        if piece.reasoning and remaining_think > 0:
                                            kept_r, _ = _truncate_text_to_tokens(piece.reasoning, remaining_think)
                                            kept_t = estimate_tokens(kept_r) if kept_r else 0
                                            if kept_t > remaining_think:
                                                kept_r, kept_t = "", 0
                                        if kept_r and kept_t > 0:
                                            f_thought_parts.append(kept_r)
                                            f_char_len += len(kept_r)
                                            f_tokens += kept_t
                                            f_last_progress_at = self.clock()
                                            _record_f_map()
                                            pace.observe(kept_r, f_tokens)
                                            think_overshoot_tokens += max(0, r_toks - kept_t)
                                        else:
                                            think_overshoot_tokens += r_toks
                                        _close_f_state("limit")
                                        return
                                    if piece.reasoning:
                                        f_thought_parts.append(piece.reasoning)
                                        f_char_len += len(piece.reasoning)
                                    f_tokens += r_toks
                                    f_last_progress_at = self.clock()
                                    _record_f_map()
                                    # Advance Pace on EVERY reasoning-token increment, including empty UTF-8 decoder frames (R6-P2-03, R7-P2-06)
                                    pace.observe(
                                        piece.reasoning,
                                        f_tokens,
                                        boundary_token_offset=piece.boundary_token_offset,
                                        pending_dot_token_offset=piece.pending_dot_token_offset,
                                    )
                                    f_progress.set()
                                if piece.think_closed:
                                    # Same-frame natural closure is preserved even when f_tokens == max_think_tokens!
                                    if piece.finish_reason or piece.stream_done:
                                        f_stream_completed = True
                                    _close_f_state("model")
                                    if speculative_emitted:
                                        return
                                    if piece.text or piece.tool_calls or piece.finish_reason or piece.usage:
                                        if _enqueue_direct_piece(piece, t_toks):
                                            return
                                    if piece.stream_done:
                                        _close_direct_queue()
                                        return
                                    continue
                                if f_tokens >= self.cfg.max_think_tokens:
                                    if piece.finish_reason in ("stop", "length") or piece.stream_done:
                                        f_stream_completed = True
                                        _close_f_state("limit")
                                        return
                                    # Allow bounded lookahead for immediately following </think> or zero-token decoder flush
                                    awaiting_closure_at_limit = True
                                    continue
                                if (piece.finish_reason in ("stop", "length") or piece.stream_done) and not piece.think_closed:
                                    f_stream_completed = True
                                    _close_f_state("limit")
                                    return
                            else:
                                if piece.finish_reason or piece.stream_done:
                                    f_stream_completed = True
                                if speculative_emitted:
                                    return
                                t_toks = _piece_text_tokens(piece)
                                if piece.text or piece.tool_calls or piece.finish_reason or piece.usage:
                                    if _enqueue_direct_piece(piece, t_toks):
                                        return
                                if piece.stream_done:
                                    _close_direct_queue()
                                    return
                    finally:
                        f_closing = True
                # Stream ended cleanly
                f_stream_completed = True
                if f_closed_by is None and not cancelled.is_set():
                    _close_f_state("limit")
            except asyncio.CancelledError:
                if not f_cancel_expected and not cancelled.is_set() and f_error is None:
                    f_error = RuntimeError("formulation task was cancelled unexpectedly")
                raise
            except BaseException as exc:
                f_error = exc
            finally:
                f_stream_active = False
                if (
                    cancelled.is_set()
                    and f_stream_entered
                    and not f_stream_completed
                    and not f_stream_cancelled_counted
                ):
                    f_stream_cancelled_counted = True
                    cancelled_model_calls += 1
                _notify_f_closed(self.clock())
                f_think_done.set()
                f_progress.set()
                _close_direct_queue()

        async def _run_content_gate(
            thought_snap: str,
            cand: str,
            *,
            num_checks: int | None = None,
            extra_events: tuple[asyncio.Event, ...] = (),
        ) -> tuple[bool, str, float, str]:
            """Returns ``(ok, verdict_str, elapsed_s, status)`` where status is ok|cancelled|event."""
            nonlocal probe_calls, cancelled_model_calls, f_preempted_calls
            if not speakable(cand):
                return True, "empty", 0.0, "ok"
            gb = self.clock()
            # Use authoritative audible speech ONLY (never unheard uncommitted buffers)
            said_tail = _emitted_text()[-GATE_SAID_CHARS:].strip()
            said_str = GATE_SAID[lang].format(said=said_tail) if said_tail else ""
            verdicts: list[str] = []
            ok = True
            checks = GATE_CHECKS[lang][: (self.cfg.gate_checks if num_checks is None else num_checks)]
            for q_tpl, want in checks:
                if cancelled.is_set():
                    return False, "cancelled", self.clock() - gb, "cancelled"
                if any(ev.is_set() for ev in extra_events):
                    return False, "event", self.clock() - gb, "event"
                probe_calls += 1
                st, val = await _await_cancelable(
                    self.backend.probe_once(
                        ctx,
                        thought=thought_snap,
                        question=q_tpl.format(cand=cand.strip(), said=said_str),
                    ),
                    cancelled=cancelled,
                    extra_events=extra_events,
                    timeout_s=abort_s,
                    cleanup_state=cleanup_state,
                )
                if st == "cancelled":
                    cancelled_model_calls += 1
                    return False, "cancelled", self.clock() - gb, "cancelled"
                if st == "event":
                    f_preempted_calls += 1
                    return False, "event", self.clock() - gb, "event"
                if st == "child_cancelled":
                    raise RuntimeError("content gate probe was cancelled unexpectedly")
                if st == "error":
                    raise val
                ans = str(val or "")
                verdicts.append(ans)
                got_v = parse_probe_verdict(ans, lang)
                want_v = parse_probe_verdict(want, lang)
                if got_v is None or got_v != want_v:
                    ok = False
                    break
            return ok, "/".join(verdicts), self.clock() - gb, "ok"

        async def _run_mid_call(reason: str) -> None:
            nonlocal pipeline, sent_pos, a_model_calls, f_preempted_calls, cancelled_model_calls, early_stopped_calls, public_tokens_used
            if cancelled.is_set() or not f_still_thinking():
                return
            limit = _cap_public_tokens(self.cfg.max_segment_tokens)
            if limit <= 0:
                return
            began = self.clock()
            thought_snap = "".join(f_thought_parts)
            think_tok_snap = f_tokens
            f_ready_at_snap = f_last_progress_at
            new_toks = pace.consume(think_tok_snap)
            # Authoritative emitted speech + intentionally retained lexical suffix (excluding rejected text)
            spoken_snap = _continuation_spoken_prefix(pipeline, sent_pos)
            audible_said_snap = _emitted_text()
            has_said = bool(spoken_snap.strip())
            if self.cfg.mid_style == "inline_think":
                prompt_note = MID_INLINE[lang][1 if has_said else 0]
            else:
                prompt_note = MID[lang][1 if has_said else 0]
            least = self.cfg.min_segment_tokens if _has_substantive() else self.cfg.first_min_segment_tokens

            staged = self.cfg.content_gate
            # Snapshot pre-call pipeline unconditionally so zero-emission mid-calls never leave residue!
            pre_mid_pipe = pipeline.copy()
            pre_mid_sent_pos = sent_pos
            work_pipe = pipeline.copy() if staged else pipeline
            # Isolated request-local unified reasoning + bare-JSON + XML tool filter (R7-P2-01)
            mid_pub_filter = _new_public_filter()
            call_tokens = 0
            pending_emit_tokens = 0
            call_raw_buf = ""
            call_raw_deltas: list[str] = []
            emitted_raw_text = ""
            emitted_raw_deltas: list[str] = []
            call_ended_by = "stop"
            first_emit_recorded = False
            mid_emitted_parts: list[str] = []
            aborted_for_f = False
            eligible_from_pos: int | None = None
            pending_lookahead_punct: tuple[str, int] | None = None
            a_model_calls += 1

            async with _cancel_preserving_aclosing(
                self.backend.stream_speak(
                    ctx,
                    kind="think",
                    thought=thought_snap,
                    spoken=spoken_snap,
                    prompt_note=prompt_note,
                    max_tokens=limit,
                    temperature=a_temp,
                ),
                timeout_s=abort_s,
                cleanup_state=cleanup_state,
            ) as stream:
                ait = stream.__aiter__()
                while True:
                    # Race every mid-call read against BOTH barge-in cancel AND F termination!
                    st, val = await _read_next(
                        ait,
                        cancelled=cancelled,
                        extra_events=(f_think_done,),
                        timeout_s=abort_s,
                        cleanup_state=cleanup_state,
                    )
                    if st == "cancelled":
                        cancelled_model_calls += 1
                        call_ended_by = "cancelled"
                        break
                    if st == "child_cancelled":
                        raise RuntimeError("mid-thought stream was cancelled unexpectedly")
                    if st == "error":
                        raise val
                    if st == "event" or not f_still_thinking():
                        aborted_for_f = True
                        f_preempted_calls += 1
                        call_ended_by = "aborted_f_done"
                        break
                    if st == "eof":
                        break
                    piece: StreamPiece = val
                    if piece.usage:
                        usage_last = piece.usage
                        usage_acc.record("think", piece.usage)
                    prev_call_tokens = call_tokens
                    add_t = _piece_text_tokens(piece)
                    if add_t > 0:
                        call_tokens += add_t
                        pending_emit_tokens += add_t
                    if piece.text:
                        clean, exact_ends = _push_filter_with_token_ends(
                            mid_pub_filter, piece.text, piece.token_char_ends
                        )
                        if clean:
                            prev_raw = call_raw_buf
                            # Resolve a deferred trailing `<digit>,`, `<digit>:`, or `<scheme>:` from the
                            # previous frame as soon as a confirming lookahead char arrives (R9-P2-03).
                            if pending_lookahead_punct is not None:
                                p_kind, p_tok = pending_lookahead_punct
                                pending_lookahead_punct = None
                                resolved = (
                                    (not clean[0].isdigit())
                                    if p_kind == "digit"
                                    else ((not clean[0].isalnum()) if p_kind == "url_dot" else (clean[0] != "/"))
                                )
                                if resolved and p_tok >= least:
                                    if eligible_from_pos is None:
                                        eligible_from_pos = 0
                                    call_ended_by = "punct"
                                    if not piece.finish_reason:
                                        early_stopped_calls += 1
                                    break
                            cut_mark = 0
                            crossing_deferred = False
                            if call_tokens >= least:
                                mark_positions = _segment_mark_positions(clean, spoken_snap + prev_raw, SEGMENT_PUNCT)
                                for m_pos in mark_positions:
                                    tok_at_m = _token_offset_at_char(
                                        m_pos,
                                        clean,
                                        prev_tokens=prev_call_tokens,
                                        add_tokens=add_t,
                                        least=least,
                                        token_char_ends=exact_ends,
                                    )
                                    if tok_at_m >= least:
                                        cut_mark = m_pos
                                        break
                                    crossing_deferred = True
                            if call_tokens >= least and eligible_from_pos is None and not crossing_deferred:
                                eligible_from_pos = len(work_pipe.committed)

                            if cut_mark > 0:
                                take = clean[:cut_mark]
                                call_raw_buf += take
                                call_raw_deltas.append(take)
                                if crossing_deferred:
                                    pre_take_len = len(work_pipe.committed)
                                    work_pipe.push_downstream(take)
                                    eligible_from_pos = pre_take_len
                                else:
                                    work_pipe.push_downstream(take)
                                if not staged:
                                    em = await _release_pipeline(
                                        work_pipe,
                                        drain=False,
                                        tokens=max(1, pending_emit_tokens),
                                        speculative=True,
                                        require_thinking=True,
                                        min_cut_pos=eligible_from_pos or 0,
                                    )
                                    if em is not None:
                                        mid_emitted_parts.append(em)
                                        public_tokens_used += max(1, pending_emit_tokens)
                                        if not (work_pipe.committed[sent_pos:] + work_pipe.uncommitted):
                                            emitted_raw_text = call_raw_buf
                                            emitted_raw_deltas = list(call_raw_deltas)
                                        else:
                                            emitted_raw_text = _join_emitted_clauses(mid_emitted_parts)
                                            emitted_raw_deltas = [emitted_raw_text] if emitted_raw_text else []
                                        pending_emit_tokens = 0
                                        if not first_emit_recorded:
                                            first_emit_recorded = True
                                            _note_answer_lead(began)
                                call_ended_by = "punct"
                                if not piece.finish_reason:
                                    early_stopped_calls += 1
                                break

                            # Evaluate newline-derived boundary INDEPENDENTLY of earlier deferred comma (R7-P2-05, R8-P2-04),
                            # and split at the last eligible newline so unheard suffix after '\n' is never pushed
                            # or logged into raw_text if F finishes during callback (R5-P2-04)!
                            nl_eligible = False
                            nl_crossing_deferred = False
                            nl_cut = 0
                            if not staged and call_tokens >= least and "\n" in clean:
                                nl_positions = [idx_n + 1 for idx_n, ch_n in enumerate(clean) if ch_n == "\n"]
                                for n_pos in nl_positions:
                                    tok_at_nl = _token_offset_at_char(
                                        n_pos,
                                        clean,
                                        prev_tokens=prev_call_tokens,
                                        add_tokens=add_t,
                                        least=least,
                                        token_char_ends=exact_ends,
                                    )
                                    if tok_at_nl >= least:
                                        nl_cut = n_pos
                                        nl_eligible = True
                                    else:
                                        nl_crossing_deferred = True
                            if nl_eligible and nl_cut > 0:
                                pre_nl, tail_nl = clean[: nl_cut - 1], clean[nl_cut:]
                                if pre_nl:
                                    call_raw_buf += pre_nl
                                    call_raw_deltas.append(pre_nl)
                                    work_pipe.push_downstream(pre_nl)
                                if crossing_deferred:
                                    eligible_from_pos = len(work_pipe.committed)
                                elif eligible_from_pos is None:
                                    eligible_from_pos = len(work_pipe.committed)
                                call_raw_buf += "\n"
                                call_raw_deltas.append("\n")
                                work_pipe.push_downstream("\n")
                                em = await _release_pipeline(
                                    work_pipe,
                                    drain=False,
                                    tokens=max(1, pending_emit_tokens),
                                    speculative=True,
                                    require_thinking=True,
                                    min_cut_pos=eligible_from_pos or 0,
                                )
                                if em is not None:
                                    mid_emitted_parts.append(em)
                                    public_tokens_used += max(1, pending_emit_tokens)
                                    if not (work_pipe.committed[sent_pos:] + work_pipe.uncommitted):
                                        emitted_raw_text = call_raw_buf
                                        emitted_raw_deltas = list(call_raw_deltas)
                                    else:
                                        emitted_raw_text = _join_emitted_clauses(mid_emitted_parts)
                                        emitted_raw_deltas = [emitted_raw_text] if emitted_raw_text else []
                                    pending_emit_tokens = 0
                                    if not first_emit_recorded:
                                        first_emit_recorded = True
                                        _note_answer_lead(began)
                                if cancelled.is_set():
                                    cancelled_model_calls += 1
                                    call_ended_by = "cancelled"
                                    break
                                if not f_still_thinking():
                                    aborted_for_f = True
                                    if not piece.finish_reason:
                                        f_preempted_calls += 1
                                    call_ended_by = "aborted_f_done"
                                    break
                                if tail_nl:
                                    call_raw_buf += tail_nl
                                    call_raw_deltas.append(tail_nl)
                                    work_pipe.push_downstream(tail_nl)
                            else:
                                call_raw_buf += clean
                                call_raw_deltas.append(clean)
                                work_pipe.push_downstream(clean)
                                if crossing_deferred or nl_crossing_deferred:
                                    eligible_from_pos = len(work_pipe.committed)
                            # Track trailing `<digit>,`, `<digit>:`, or `<scheme>:` lacking lookahead (R9-P2-03)
                            full_ctx = spoken_snap + call_raw_buf
                            if len(full_ctx) >= 2 and full_ctx[-1] in (",", ":") and full_ctx[-2].isdigit():
                                pending_lookahead_punct = (
                                    "digit",
                                    _token_offset_at_char(
                                        len(clean),
                                        clean,
                                        prev_tokens=prev_call_tokens,
                                        add_tokens=add_t,
                                        least=least,
                                        token_char_ends=exact_ends,
                                    ),
                                )
                            elif full_ctx.endswith(":") and full_ctx[:-1].lower().endswith(("http", "https", "ftp", "file")):
                                pending_lookahead_punct = (
                                    "scheme",
                                    _token_offset_at_char(
                                        len(clean),
                                        clean,
                                        prev_tokens=prev_call_tokens,
                                        add_tokens=add_t,
                                        least=least,
                                        token_char_ends=exact_ends,
                                    ),
                                )
                            elif full_ctx.endswith(".") and _in_url_token(full_ctx[:-1]):
                                pending_lookahead_punct = (
                                    "url_dot",
                                    _token_offset_at_char(
                                        len(clean),
                                        clean,
                                        prev_tokens=prev_call_tokens,
                                        add_tokens=add_t,
                                        least=least,
                                        token_char_ends=exact_ends,
                                    ),
                                )
                        if mid_pub_filter.in_call or mid_pub_filter.tool_rejected:
                            call_ended_by = "tool_suppressed"
                            if not piece.finish_reason:
                                early_stopped_calls += 1
                            break
                    if call_tokens >= limit:
                        call_ended_by = "stop" if piece.finish_reason == "stop" else "truncated"
                        if not piece.finish_reason:
                            early_stopped_calls += 1
                        break
                    if piece.finish_reason:
                        call_ended_by = "truncated" if piece.finish_reason == "length" else str(piece.finish_reason)
                        break

            if cancelled.is_set():
                if not mid_emitted_parts:
                    pipeline = pre_mid_pipe
                    sent_pos = pre_mid_sent_pos
                else:
                    pipeline.adopt_prefix(_emitted_text())
                    sent_pos = len(pipeline.committed)
                return

            if aborted_for_f or not f_still_thinking():
                # F already finished: discard any remaining unemitted speculative work; preserve already-emitted speech
                if not mid_emitted_parts:
                    pipeline = pre_mid_pipe
                    sent_pos = pre_mid_sent_pos
                else:
                    # Rebuild clean pipeline aligned with already-emitted clauses; discard unemitted speculative filter state
                    pipeline.adopt_prefix(_emitted_text())
                    sent_pos = len(pipeline.committed)
                rec = {
                    "call": len(calls_log) + 1,
                    "kind": "think",
                    "reason": reason,
                    "think_tokens": think_tok_snap,
                    "new_tokens": new_toks,
                    "tokens": call_tokens,
                    "f_prefix_text": thought_snap,
                    "said_prefix": audible_said_snap,
                    "raw_text": emitted_raw_text if mid_emitted_parts else "",
                    "raw_deltas": emitted_raw_deltas if mid_emitted_parts else [],
                    "ended_by": call_ended_by,
                    "started_s": round(began - t0, 4),
                    "f_prefix_ready_s": round(f_ready_at_snap - t0, 4),
                    "made_s": round(self.clock() - t0, 4),
                    "seconds": round(self.clock() - began, 3),
                    "text": _join_emitted_clauses(mid_emitted_parts),
                    "emitted": bool(mid_emitted_parts),
                    "rolled_back": not bool(mid_emitted_parts),
                    "gate": "",
                    "verdict": "",
                    "gate_s": 0.0,
                }
                calls_log.append(rec)
                await on_event("tws_step", rec)
                return

            tail_mp = mid_pub_filter.flush(drop_partial_tool=True)
            if tail_mp:
                call_raw_buf += tail_mp
                call_raw_deltas.append(tail_mp)
                work_pipe.push_downstream(tail_mp)

            gate_status = ""
            gate_verdict = ""
            gate_s = 0.0
            preserve_tail = call_ended_by == "truncated"
            # At natural mid-call completion (stop/punct), resolve completed trailing emphasis delimiters
            # (e.g. `Keep **important**`) WITHOUT flushing genuinely unclosed drafts (`**draft`, R7-P2-03)!
            if not preserve_tail:
                work_pipe.flush_completed_delimiters()
            # Gate inspects the EXACT pending delivery range from sent_pos (including any retained lexical tail!)
            cand = work_pipe.committed[sent_pos:] + work_pipe.uncommitted
            if staged:
                gate_failed = False
                try:
                    ok, gate_verdict, gate_s, g_st = await _run_content_gate(
                        thought_snap, cand, extra_events=(f_think_done,)
                    )
                except asyncio.CancelledError:
                    cur = asyncio.current_task()
                    if cur is not None and getattr(cur, "cancelling", lambda: 0)() > 0:
                        raise
                    ok, gate_verdict, gate_s, g_st = False, "error:CancelledError", 0.0, "error"
                    gate_failed = True
                except Exception as exc:
                    _reraise_if_parent_cancelling(exc)
                    ok, gate_verdict, gate_s, g_st = False, f"error:{type(exc).__name__}", 0.0, "error"
                    gate_failed = True

                if g_st == "cancelled" or cancelled.is_set():
                    if not mid_emitted_parts:
                        pipeline = pre_mid_pipe
                        sent_pos = pre_mid_sent_pos
                    return
                if f_error is not None:
                    raise f_error
                if gate_failed:
                    gate_status = "error"
                    pipeline = pre_mid_pipe
                    sent_pos = pre_mid_sent_pos
                elif g_st == "event" or not f_still_thinking():
                    if g_st != "event":
                        f_preempted_calls += 1
                    pipeline = pre_mid_pipe
                    sent_pos = pre_mid_sent_pos
                    return
                else:
                    gate_status = "empty" if not speakable(cand) else ("pass" if ok else "reject")
                    if ok and speakable(cand):
                        saved_pipe = pipeline
                        saved_sent = sent_pos
                        pipeline = work_pipe
                        em = await _release_pipeline(
                            pipeline,
                            drain=True,
                            tokens=max(1, call_tokens),
                            speculative=True,
                            require_thinking=True,
                            preserve_word_tail=preserve_tail,
                        )
                        if em is not None:
                            mid_emitted_parts.append(em)
                            public_tokens_used += max(1, call_tokens)
                            _note_answer_lead(began)
                        else:
                            pipeline = saved_pipe
                            sent_pos = saved_sent
            else:
                em = await _release_pipeline(
                    pipeline,
                    drain=True,
                    tokens=max(1, pending_emit_tokens or call_tokens),
                    speculative=True,
                    require_thinking=True,
                    preserve_word_tail=preserve_tail,
                )
                if em is not None:
                    mid_emitted_parts.append(em)
                    public_tokens_used += pending_emit_tokens
                    pending_emit_tokens = 0
                    if not first_emit_recorded:
                        _note_answer_lead(began)

            rolled_back = False
            retained_lexical = ""
            if not mid_emitted_parts:
                pipeline = pre_mid_pipe
                sent_pos = pre_mid_sent_pos
                rolled_back = bool(speakable(cand) or call_raw_buf.strip())
            else:
                # Discard any unclosed Markdown / formatting buffers from the completed mid-call (R5-P2-03, R6-P2-01),
                # preserving ONLY an explicitly retained lexical continuation: either an unfinished trailing ASCII
                # word already past SpokenText (committed[sent_pos:]) or a trailing numeric fragment in math.tail
                # when SpokenText holds no unclosed Markdown delimiter!
                if preserve_tail:
                    tail_comm = pipeline.committed[sent_pos:]
                    tail_math = (
                        pipeline.math.tail
                        if (pipeline.math is not None and not pipeline.spoken.tail)
                        else ""
                    )
                    retained_lexical = tail_comm + tail_math
                pipeline.adopt_prefix(_emitted_text())
                sent_pos = len(pipeline.committed)
                if retained_lexical.strip():
                    pipeline.push_downstream(retained_lexical)
                else:
                    retained_lexical = ""

            if cancelled.is_set():
                return

            emitted_str = _join_emitted_clauses(mid_emitted_parts)
            rec = {
                "call": len(calls_log) + 1,
                "kind": "think",
                "reason": reason,
                "think_tokens": think_tok_snap,
                "new_tokens": new_toks,
                "tokens": call_tokens,
                "f_prefix_text": thought_snap,
                "said_prefix": audible_said_snap,
                "raw_text": call_raw_buf,
                "raw_deltas": call_raw_deltas,
                "retained_tail": retained_lexical,
                "ended_by": call_ended_by,
                "started_s": round(began - t0, 4),
                "f_prefix_ready_s": round(f_ready_at_snap - t0, 4),
                "made_s": round(self.clock() - t0, 4),
                "seconds": round(self.clock() - began, 3),
                "text": emitted_str,
                "emitted": bool(mid_emitted_parts),
                "rolled_back": rolled_back,
                "gate": gate_status,
                "verdict": gate_verdict,
                "gate_s": round(gate_s, 3),
            }
            calls_log.append(rec)
            await on_event("tws_step", rec)

        f_task = asyncio.create_task(_run_formulation())
        f_still_thinking = lambda: (
            not f_think_done.is_set() and f_closed_by is None and f_error is None and not f_task.done()
        )

        def _on_f_done(_t: asyncio.Task[None]) -> None:
            f_think_done.set()
            f_progress.set()
            _close_direct_queue()

        f_task.add_done_callback(_on_f_done)

        async def _cancel_f_task() -> None:
            nonlocal f_cancel_expected, f_stream_cancelled_counted, cancelled_model_calls, f_error
            should_cancel = not f_task.done() and (cancelled.is_set() or (not f_stream_completed and not f_closing))
            if should_cancel:
                f_cancel_expected = True
            settled, _res, f_exc = await _bounded_await_task(
                f_task,
                timeout_s=abort_s,
                cancel_first=should_cancel,
                cleanup_state=cleanup_state,
            )
            if settled and isinstance(f_exc, Exception) and f_error is None:
                f_error = f_exc
            if (
                cancelled.is_set()
                and f_stream_entered
                and not f_stream_completed
                and not f_stream_cancelled_counted
            ):
                f_stream_cancelled_counted = True
                cancelled_model_calls += 1

        try:
            # A tool result resumes the same user turn. Do not inject another OPEN_NOTE or
            # force the continuation off the direct path by speaking a second opener.
            if self.cfg.first_segment == "speak_first" and (
                ctx.is_tool_continuation or (ctx.messages and ctx.messages[-1].get("role") == "tool")
            ):
                opener_status = "suppressed_tool_continuation"
                pace.open(0)
            elif self.cfg.first_segment == "speak_first" and requires_tool:
                opener_status = "suppressed_required_tool"
                pace.open(0)
            elif self.cfg.first_segment == "speak_first" and not pace.opened and not cancelled.is_set():
                opener_attempted = True
                ob = self.clock()
                opener_pipe = _new_pipeline()
                if True:
                    otoks = 0
                    oraw = ""
                    o_ended_by = "stop"
                    o_aborted_f_done = False
                    o_failed = False
                    o_stream_completed = False
                    opener_pub_filter = _new_public_filter()
                    opener_soft_cap = _cap_public_tokens(self.cfg.opener_max_tokens)
                    opener_hard_cap = _cap_public_tokens(
                        self.cfg.opener_max_tokens + self.cfg.opener_grace_tokens
                    )
                    opener_clause_min = min(8, max(1, int(self.cfg.emit_min_chars)))
                    if opener_soft_cap <= 0:
                        pace.open(0)
                        opener_status = "budget_exhausted"
                    else:
                        a_model_calls += 1
                        in_grace = False
                        try:
                            opener_stream = self.backend.stream_speak(
                                ctx,
                                kind="opener",
                                thought="",
                                spoken="",
                                prompt_note=OPEN_NOTE[lang],
                                max_tokens=opener_hard_cap,
                                temperature=a_temp,
                            )
                            async with _cancel_preserving_aclosing(
                                opener_stream, timeout_s=abort_s, cleanup_state=cleanup_state
                            ) as stream:
                                ait = stream.__aiter__()
                                while True:
                                    if cancelled.is_set():
                                        cancelled_model_calls += 1
                                        o_ended_by = "cancelled"
                                        break
                                    if not f_still_thinking():
                                        o_aborted_f_done = True
                                        o_ended_by = "aborted_f_done"
                                        break
                                    st, val = await _read_next(
                                        ait,
                                        cancelled=cancelled,
                                        extra_events=(f_think_done,),
                                        timeout_s=abort_s,
                                        cleanup_state=cleanup_state,
                                    )
                                    if st == "cancelled":
                                        cancelled_model_calls += 1
                                        o_ended_by = "cancelled"
                                        break
                                    # Check opener stream failures BEFORE F-done preemption so concurrent F completion
                                    # never erases opener infrastructure failures (R9-P1-06).
                                    if st == "child_cancelled":
                                        o_failed = True
                                        o_ended_by = "error:CancelledError"
                                        oraw = ""
                                        break
                                    if st == "error":
                                        o_failed = True
                                        o_ended_by = f"error:{type(val).__name__}"
                                        oraw = ""
                                        break
                                    if st == "event" or not f_still_thinking():
                                        o_aborted_f_done = True
                                        o_ended_by = "aborted_f_done"
                                        break
                                    if st == "eof":
                                        o_stream_completed = True
                                        break
                                    piece = val
                                    if piece.usage:
                                        usage_last = piece.usage
                                        usage_acc.record("opener", piece.usage)
                                    o_add = _piece_text_tokens(piece)
                                    otoks += o_add
                                    if piece.text:
                                        # Sanitize pre-controls, private reasoning, bare Hermes JSON & XML tools BEFORE boundary detection (RT-P1-02)!
                                        clean_o = opener_pub_filter.push(piece.text)
                                        if clean_o:
                                            oraw += clean_o
                                            # Prefer a completed sentence end (best TTS prosody) before soft cap and inside grace window
                                            cut_end = find_opener_sentence_end(oraw, final=bool(piece.finish_reason))
                                            if cut_end > 0:
                                                oraw = oraw[:cut_end]
                                                o_ended_by = "punct"
                                                if piece.finish_reason:
                                                    o_stream_completed = True
                                                else:
                                                    early_stopped_calls += 1
                                                break
                                        if opener_pub_filter.in_call or opener_pub_filter.tool_rejected:
                                            o_ended_by = "tool_suppressed"
                                            if piece.finish_reason:
                                                o_stream_completed = True
                                            else:
                                                early_stopped_calls += 1
                                            break
                                    # Soft Cap -> Grace Window: once >= opener_soft_cap without sentence end, accept a safe
                                    # balanced clause boundary (or keep streaming up to opener_hard_cap for the first safe mark).
                                    if otoks >= opener_soft_cap:
                                        clause_end = find_opener_clause_end(
                                            oraw,
                                            final=bool(piece.finish_reason),
                                            min_chars=opener_clause_min,
                                            prefer_last=not in_grace,
                                        )
                                        if clause_end > 0:
                                            oraw = oraw[:clause_end]
                                            o_ended_by = "punct"
                                            if piece.finish_reason:
                                                o_stream_completed = True
                                            else:
                                                early_stopped_calls += 1
                                            break
                                        in_grace = True
                                    if otoks >= opener_hard_cap:
                                        o_ended_by = "stop" if piece.finish_reason == "stop" else "truncated"
                                        if piece.finish_reason:
                                            o_stream_completed = True
                                        else:
                                            early_stopped_calls += 1
                                        break
                                    if piece.finish_reason:
                                        o_stream_completed = True
                                        o_ended_by = "truncated" if piece.finish_reason == "length" else str(piece.finish_reason)
                                        break
                        except asyncio.CancelledError:
                            cur = asyncio.current_task()
                            if cur is not None and getattr(cur, "cancelling", lambda: 1)() > 0:
                                raise
                            o_failed = True
                            o_ended_by = "error:CancelledError"
                            oraw = ""
                        except Exception as exc:
                            _reraise_if_parent_cancelling(exc)
                            o_failed = True
                            o_ended_by = f"error:{type(exc).__name__}"
                            oraw = ""

                        pace.open(0)
                        if not cancelled.is_set() and not o_failed and not o_aborted_f_done and not f_still_thinking():
                            o_aborted_f_done = True
                            o_ended_by = "aborted_f_done"

                        if cancelled.is_set():
                            opener_status = "cancelled"
                        elif o_failed:
                            # Always preserve opener infrastructure failure even if F completed concurrently (R9-P1-06).
                            opener_status = "error"
                            rec = {
                                "call": len(calls_log) + 1,
                                "kind": "opener",
                                "reason": "speak_first",
                                "think_tokens": 0,
                                "new_tokens": 0,
                                "tokens": otoks,
                                "f_prefix_text": "",
                                "said_prefix": "",
                                "raw_text": "",
                                "raw_deltas": [],
                                "ended_by": o_ended_by,
                                "started_s": round(ob - t0, 4),
                                "made_s": round(self.clock() - t0, 4),
                                "seconds": round(self.clock() - ob, 3),
                                "text": "",
                                "emitted": False,
                            }
                            calls_log.append(rec)
                            await on_event("tws_step", rec)
                        elif o_aborted_f_done:
                            # Count f_preempted_calls ONLY if the opener model request itself was preempted mid-stream (R5-P2-10)
                            if not o_stream_completed:
                                f_preempted_calls += 1
                            opener_status = "aborted_f_done"
                        else:
                            opener_no_boundary = False
                            if o_ended_by not in ("punct", "tool_suppressed"):
                                tail_op = opener_pub_filter.flush(drop_partial_tool=True)
                                if tail_op:
                                    oraw += tail_op
                                fin_cut = find_opener_sentence_end(oraw, final=True)
                                if fin_cut > 0:
                                    oraw = oraw[:fin_cut]
                                    o_ended_by = "punct"
                                else:
                                    clause_cut = find_opener_clause_end(
                                        oraw,
                                        final=True,
                                        min_chars=opener_clause_min,
                                        prefer_last=True,
                                    )
                                    if clause_cut > 0:
                                        oraw = oraw[:clause_cut]
                                        o_ended_by = "punct"
                                    elif speakable(oraw):
                                        # TwinFin A2 guarantee: never force-emit an unpunctuated half-sentence
                                        # stub into standalone TTS; suppress cleanly so think/final takes over.
                                        opener_no_boundary = True
                            opener_text = ""
                            if not opener_no_boundary and o_ended_by != "tool_suppressed":
                                opener_pipe.push_downstream(oraw)
                                opener_pipe.seal(drop_partial_tool=True)
                                opener_text = opener_pipe.committed.strip()
                            gate_status = ""
                            gate_verdict = ""
                            gate_s = 0.0
                            gate_ok = True
                            gate_failed = False
                            if self.cfg.content_gate and speakable(opener_text):
                                # Recover from opener content-gate probe failures while keeping healthy F alive!
                                try:
                                    gate_ok, gate_verdict, gate_s, g_st = await _run_content_gate(
                                        "", opener_text, num_checks=1, extra_events=(f_think_done,)
                                    )
                                    if g_st == "cancelled" or cancelled.is_set():
                                        opener_status = "cancelled"
                                        gate_ok = False
                                    elif g_st == "event" or not f_still_thinking():
                                        opener_status = "aborted_f_done"
                                        o_aborted_f_done = True
                                        gate_ok = False
                                    else:
                                        gate_status = "pass" if gate_ok else "reject"
                                except asyncio.CancelledError:
                                    cur = asyncio.current_task()
                                    if cur is not None and getattr(cur, "cancelling", lambda: 1)() > 0:
                                        raise
                                    gate_ok = False
                                    gate_failed = True
                                    gate_status = "error"
                                    gate_verdict = "error:CancelledError"
                                except Exception as exc:
                                    _reraise_if_parent_cancelling(exc)
                                    gate_ok = False
                                    gate_failed = True
                                    gate_status = "error"
                                    gate_verdict = f"error:{type(exc).__name__}"
                            if cancelled.is_set():
                                opener_status = "cancelled"
                            elif gate_failed:
                                # Always preserve opener gate failure even if F completed concurrently (R9-P1-06).
                                opener_status = "gate_error"
                                rec = {
                                    "call": len(calls_log) + 1,
                                    "kind": "opener",
                                    "reason": "speak_first",
                                    "think_tokens": 0,
                                    "new_tokens": 0,
                                    "tokens": otoks,
                                    "f_prefix_text": "",
                                    "said_prefix": "",
                                    "raw_text": oraw,
                                    "raw_deltas": [oraw] if oraw else [],
                                    "ended_by": "gate_error",
                                    "started_s": round(ob - t0, 4),
                                    "made_s": round(self.clock() - t0, 4),
                                    "seconds": round(self.clock() - ob, 3),
                                    "text": "",
                                    "emitted": False,
                                    "gate": gate_status,
                                    "verdict": gate_verdict,
                                    "gate_s": round(gate_s, 3),
                                }
                                calls_log.append(rec)
                                await on_event("tws_step", rec)
                            elif o_aborted_f_done or not f_still_thinking():
                                opener_status = "aborted_f_done"
                            else:
                                emitted_opener = None
                                if gate_ok and speakable(opener_text):
                                    _st, emitted_opener = await _emit_clause(
                                        opener_text,
                                        max(1, otoks),
                                        final=False,
                                        is_opening=True,
                                        speculative=True,
                                        require_thinking=True,
                                    )
                                if emitted_opener is not None:
                                    opener_emitted = True
                                    opening_was_model = True
                                    public_tokens_used += max(1, otoks)
                                    opener_status = "emitted_model"
                                    _note_answer_lead(ob)
                                    pipeline.adopt_prefix(emitted_opener)
                                    sent_pos = len(pipeline.committed)
                                    opening_chars = len(emitted_opener)
                                elif cancelled.is_set():
                                    opener_status = "cancelled"
                                elif gate_failed:
                                    opener_status = "gate_error"
                                elif not gate_ok:
                                    opener_status = "gate_rejected"
                                elif not f_still_thinking():
                                    opener_status = "aborted_f_done"
                                else:
                                    opener_status = (
                                        "no_boundary"
                                        if opener_no_boundary
                                        else (
                                            "filtered"
                                            if speakable(opener_text)
                                            else ("tool_suppressed" if o_ended_by == "tool_suppressed" else "empty")
                                        )
                                    )

                                if opener_status != "aborted_f_done":
                                    rec = {
                                        "call": len(calls_log) + 1,
                                        "kind": "opener",
                                        "reason": "speak_first",
                                        "think_tokens": 0,
                                        "new_tokens": 0,
                                        "tokens": otoks,
                                        "f_prefix_text": "",
                                        "said_prefix": "",
                                        "raw_text": oraw,
                                        "raw_deltas": [oraw] if oraw else [],
                                        "ended_by": o_ended_by if emitted_opener is not None else opener_status,
                                        "started_s": round(ob - t0, 4),
                                        "made_s": round(self.clock() - t0, 4),
                                        "seconds": round(self.clock() - ob, 3),
                                        "text": emitted_opener or "",
                                        "emitted": emitted_opener is not None,
                                        "gate": gate_status,
                                        "verdict": gate_verdict,
                                        "gate_s": round(gate_s, 3),
                                    }
                                    calls_log.append(rec)
                                    if not cancelled.is_set():
                                        await on_event("tws_step", rec)

            # Main cooperative scheduling loop while F is thinking
            while not cancelled.is_set() and f_still_thinking():
                reason = None if requires_tool else pace.reason(f_tokens)
                buffered_s, pending_segs = monitor.schedule_state()
                tau = _current_tau()
                if self.cfg.disable_watermark:
                    # Internal scheduling ablation: bypass playback watermark & pending-segment gate independently of pacing_mode.
                    watermark_ok = True
                else:
                    watermark_ok = (buffered_s <= tau or not _has_substantive()) and pending_segs < self.cfg.max_pending_segments
                if reason is not None and watermark_ok and _cap_public_tokens(self.cfg.max_segment_tokens) > 0:
                    await _run_mid_call(reason)
                    continue

                f_progress.clear()
                monitor.changed.clear()
                if cancelled.is_set() or not f_still_thinking():
                    break
                w_f = asyncio.create_task(f_progress.wait())
                w_m = asyncio.create_task(monitor.changed.wait())
                w_c = asyncio.create_task(cancelled.wait())
                waiters_main = (w_f, w_m, w_c)
                try:
                    await asyncio.wait(waiters_main, timeout=self.cfg.poll_interval_s, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for w in waiters_main:
                        if not w.done():
                            w.cancel()
                    await asyncio.gather(*waiters_main, return_exceptions=True)

            if cancelled.is_set():
                await _cancel_f_task()
                _record_f_map()
                return TwsTurnResult(
                    text=_emitted_text(),
                    text_raw=pipeline.committed,
                    reasoning="".join(f_thought_parts),
                    tool_calls=emitted_calls,
                    finish_reason="cancelled",
                    cancelled=True,
                    usage=usage_last,
                    metrics=self._build_metrics(
                        t0, ttft_think_ms, first_emit_at, first_substantive_at, think_closed_at,
                        f_tokens, f_closed_by, opening_chars, calls_log,
                        think=True,
                        opener_attempted=opener_attempted,
                        opener_emitted=opener_emitted,
                        opener_status=opener_status,
                        think_overshoot_tokens=think_overshoot_tokens,
                        continuation_overshoot_tokens=continuation_overshoot_tokens,
                        a_model_calls=a_model_calls,
                        probe_calls=probe_calls,
                        f_preempted_calls=f_preempted_calls,
                        cancelled_model_calls=cancelled_model_calls,
                        early_stopped_calls=early_stopped_calls,
                        speech_segments=len(emitted_clauses),
                        f_token_char_map=list(f_token_char_map),
                        cancel_cleanup_timed_out=cleanup_state["timed_out"],
                        kv_cache_usage=usage_acc.summary(a_model_calls=a_model_calls),
                        rebuffering=monitor.rebuffer_metrics(),
                    ),
                )

            if f_error is not None:
                raise f_error
            if f_task.done() and f_closed_by is None:
                if f_task.cancelled():
                    raise RuntimeError("formulation task was cancelled unexpectedly")
                exc = f_task.exception()
                if exc is not None:
                    raise exc
                f_closed_by = "limit"

            # Path A: Zero-RTT direct pass-through (F finished before A ever emitted speculative speech,
            # continuing directly on the open vLLM / vLLM-Omni streaming response after </think>).
            if f_closed_by == "model" and not speculative_emitted:
                toks_acc = 0
                total_direct_toks = 0
                pre_direct_public_tokens = public_tokens_used
                direct_finish_reason: str | None = None
                began_direct = self.clock()
                direct_raw_buf = ""
                direct_raw_deltas: list[str] = []
                direct_emitted_parts: list[str] = []
                direct_deferred_tcs: list[dict[str, Any]] = []
                while not cancelled.is_set():
                    q_get = asyncio.create_task(direct_queue.get())
                    c_wait = asyncio.create_task(cancelled.wait())
                    q_consumed = False
                    try:
                        done_q, _ = await asyncio.wait({q_get, c_wait}, return_when=asyncio.FIRST_COMPLETED)
                        if not c_wait.done():
                            c_wait.cancel()
                        await asyncio.gather(c_wait, return_exceptions=True)
                        if cancelled.is_set() or q_get not in done_q:
                            break
                        q_consumed = True
                        piece = q_get.result()
                    finally:
                        to_join_q: list[asyncio.Task[Any]] = [c_wait]
                        if not c_wait.done():
                            c_wait.cancel()
                        if not q_consumed:
                            if not q_get.done():
                                q_get.cancel()
                            to_join_q.append(q_get)
                        await asyncio.gather(*to_join_q, return_exceptions=True)
                    if piece is None:
                        break
                    if piece.usage:
                        usage_last = piece.usage
                    add_t = _piece_text_tokens(piece)
                    if add_t > 0:
                        toks_acc += add_t
                        total_direct_toks += add_t
                        public_tokens_used += add_t
                    if piece.text:
                        direct_raw_buf += piece.text
                        direct_raw_deltas.append(piece.text)
                        pipeline.push(piece.text)
                        if not requires_tool:
                            em = await _release_pipeline(pipeline, drain=False, tokens=max(1, toks_acc))
                            if em is not None:
                                direct_emitted_parts.append(em)
                                toks_acc = 0
                    pf_d = pipeline.public_filter
                    if piece.finish_reason == "length" or pf_d.definitely_blocks_structured_tools or (piece.text and pf_d.last_push_entered_blocked):
                        direct_deferred_tcs.clear()
                    if piece.finish_reason != "length" and not pf_d.definitely_blocks_structured_tools:
                        if pf_d.has_unresolved_prefix:
                            if piece.tool_calls:
                                direct_deferred_tcs.extend(piece.tool_calls)
                        else:
                            ready_tcs = _filter_authorized_tool_calls([*direct_deferred_tcs, *piece.tool_calls])
                            direct_deferred_tcs.clear()
                            if ready_tcs:
                                pipeline.flush_downstream_speech()
                                em = await _release_pipeline(
                                    pipeline, drain=True, tokens=max(1, toks_acc), final_chunk=True
                                )
                                if em is not None:
                                    direct_emitted_parts.append(em)
                                else:
                                    await _signal_clause_end_if_needed(has_tools=True)
                                toks_acc = 0
                                await _emit_tool_calls(ready_tcs)
                    if piece.finish_reason:
                        direct_finish_reason = piece.finish_reason

                if cancelled.is_set():
                    await _cancel_f_task()
                    _record_f_map()
                    return TwsTurnResult(
                        text=_emitted_text(),
                        text_raw=pipeline.committed,
                        reasoning="".join(f_thought_parts),
                        tool_calls=emitted_calls,
                        finish_reason="cancelled",
                        cancelled=True,
                        usage=usage_last,
                        metrics=self._build_metrics(
                            t0, ttft_think_ms, first_emit_at, first_substantive_at, think_closed_at,
                            f_tokens, f_closed_by, opening_chars, calls_log,
                            think=True,
                            opener_attempted=opener_attempted,
                            opener_emitted=opener_emitted,
                            opener_status=opener_status,
                            think_overshoot_tokens=think_overshoot_tokens,
                            continuation_overshoot_tokens=continuation_overshoot_tokens,
                            a_model_calls=a_model_calls,
                            probe_calls=probe_calls,
                            f_preempted_calls=f_preempted_calls,
                            cancelled_model_calls=cancelled_model_calls,
                            early_stopped_calls=early_stopped_calls,
                            speech_segments=len(emitted_clauses),
                            f_token_char_map=list(f_token_char_map),
                            cancel_cleanup_timed_out=cleanup_state["timed_out"],
                            kv_cache_usage=usage_acc.summary(a_model_calls=a_model_calls),
                            rebuffering=monitor.rebuffer_metrics(),
                        ),
                    )
                if f_error is not None:
                    raise f_error
                if f_task.done() and f_task.cancelled() and not f_cancel_expected:
                    raise RuntimeError("formulation task was cancelled unexpectedly")

                pipeline.seal(drop_partial_tool=(direct_finish_reason == "length"))
                pending_direct_struct = (
                    list(direct_deferred_tcs)
                    if (
                        direct_deferred_tcs
                        and not pipeline.public_filter.definitely_blocks_structured_tools
                        and direct_finish_reason in ("stop", "tool_calls", "function_call", None)
                    )
                    else []
                )
                direct_deferred_tcs.clear()
                text_tools = _flush_parsed_text_tools(
                    pipeline, truncated=(direct_finish_reason == "length"), fr=direct_finish_reason
                )
                terminal_direct_tcs = _filter_authorized_tool_calls(
                    [*pending_direct_struct, *text_tools], enforce_offered=True
                )
                if requires_tool and not emitted_calls and not terminal_direct_tcs:
                    # If Path A actually generated post-</think> content without calling the required tool, fail explicitly;
                    # if Path A generated nothing at all (e.g. think closed at length), fall through to Path B cleanly.
                    if direct_raw_buf.strip():
                        _validate_required_tool_choice()
                    em_fin = None
                else:
                    em_fin = await _release_pipeline(
                        pipeline, drain=True, tokens=max(1, toks_acc), final_chunk=True
                    )
                    if em_fin is not None:
                        direct_emitted_parts.append(em_fin)
                    elif direct_emitted_parts or emitted_calls or terminal_direct_tcs:
                        await _signal_clause_end_if_needed(has_tools=bool(emitted_calls or terminal_direct_tcs))
                    if terminal_direct_tcs:
                        await _emit_tool_calls(terminal_direct_tcs, enforce_offered=True)
                if cancelled.is_set():
                    await _cancel_f_task()
                    _record_f_map()
                    return TwsTurnResult(
                        text=_emitted_text(),
                        text_raw=pipeline.committed,
                        reasoning="".join(f_thought_parts),
                        tool_calls=emitted_calls,
                        finish_reason="cancelled",
                        cancelled=True,
                        usage=usage_last,
                        metrics=self._build_metrics(
                            t0, ttft_think_ms, first_emit_at, first_substantive_at, think_closed_at,
                            f_tokens, f_closed_by, opening_chars, calls_log,
                            think=True,
                            opener_attempted=opener_attempted,
                            opener_emitted=opener_emitted,
                            opener_status=opener_status,
                            think_overshoot_tokens=think_overshoot_tokens,
                            continuation_overshoot_tokens=continuation_overshoot_tokens,
                            a_model_calls=a_model_calls,
                            probe_calls=probe_calls,
                            f_preempted_calls=f_preempted_calls,
                            cancelled_model_calls=cancelled_model_calls,
                            early_stopped_calls=early_stopped_calls,
                            speech_segments=len(emitted_clauses),
                            f_token_char_map=list(f_token_char_map),
                            cancel_cleanup_timed_out=cleanup_state["timed_out"],
                            kv_cache_usage=usage_acc.summary(a_model_calls=a_model_calls),
                            rebuffering=monitor.rebuffer_metrics(),
                        ),
                    )
                if direct_emitted_parts or emitted_calls:
                    await _cancel_f_task()
                    if not cancelled.is_set() and f_error is not None:
                        raise f_error
                    _validate_required_tool_choice()
                    is_cancelled = cancelled.is_set()
                    calls_log.append({
                        "call": len(calls_log) + 1,
                        "kind": "final",
                        "reason": "zero_rtt_passthrough",
                        "think_tokens": f_tokens,
                        "new_tokens": f_tokens - pace.seen,
                        "tokens": total_direct_toks,
                        "f_prefix_text": "".join(f_thought_parts),
                        "said_prefix": "",
                        "raw_text": direct_raw_buf,
                        "raw_deltas": direct_raw_deltas,
                        "ended_by": "cancelled" if is_cancelled else (direct_finish_reason or "stop"),
                        "started_s": round(began_direct - t0, 4),
                        "f_prefix_ready_s": round((think_closed_at or f_last_progress_at) - t0, 4),
                        "made_s": round(self.clock() - t0, 4),
                        "seconds": round(self.clock() - began_direct, 3),
                        "text": _join_emitted_clauses(direct_emitted_parts),
                        "emitted": bool(direct_emitted_parts),
                    })
                    _record_f_map()
                    return TwsTurnResult(
                        text=_emitted_text(),
                        text_raw=pipeline.committed,
                        reasoning="".join(f_thought_parts),
                        tool_calls=emitted_calls,
                        finish_reason="cancelled" if is_cancelled else ("tool_calls" if emitted_calls else (direct_finish_reason or "stop")),
                        cancelled=is_cancelled,
                        usage=usage_last,
                        metrics=self._build_metrics(
                            t0, ttft_think_ms, first_emit_at, first_substantive_at, think_closed_at,
                            f_tokens, f_closed_by, opening_chars, calls_log,
                            think=True,
                            opener_attempted=opener_attempted,
                            opener_emitted=opener_emitted,
                            opener_status=opener_status,
                            think_overshoot_tokens=think_overshoot_tokens,
                            continuation_overshoot_tokens=continuation_overshoot_tokens,
                            a_model_calls=a_model_calls,
                            probe_calls=probe_calls,
                            f_preempted_calls=f_preempted_calls,
                            cancelled_model_calls=cancelled_model_calls,
                            early_stopped_calls=early_stopped_calls,
                            speech_segments=len(emitted_clauses),
                            f_token_char_map=list(f_token_char_map),
                            cancel_cleanup_timed_out=cleanup_state["timed_out"],
                            kv_cache_usage=usage_acc.summary(a_model_calls=a_model_calls),
                            rebuffering=monitor.rebuffer_metrics(),
                        ),
                    )
                # Path A yielded no speakable output and no tool calls: reset pipeline, budget & finish_reason before Path B (RT-P1-12)
                pipeline = _new_pipeline()
                sent_pos = 0
                public_tokens_used = pre_direct_public_tokens
                finish_reason = None

            # Path B: F closed after speculative speech (or hit max_think_tokens / empty Path A)
            await _cancel_f_task()
            if not cancelled.is_set() and f_error is not None:
                raise f_error

            thought_full = "".join(f_thought_parts)

            if not cancelled.is_set():
                finish_reason = None  # Fresh completion reason for independent Path B generation (RT-P1-12)
                fb = self.clock()
                if eff_tools:
                    note = FINAL_NOTE_TOOLS[lang] if f_closed_by == "model" else LIMIT_NOTE_TOOLS[lang]
                elif opener_emitted and first_substantive_at is None:
                    note = FINAL_NOTE_AFTER_OPENER[lang] if f_closed_by == "model" else LIMIT_NOTE_AFTER_OPENER[lang]
                else:
                    note = FINAL_NOTE[lang] if f_closed_by == "model" else LIMIT_NOTE[lang]
                spoken_prefix = _continuation_spoken_prefix(pipeline, sent_pos)
                audible_said_final = _emitted_text()
                toks_acc = 0
                total_final_toks = 0
                final_raw_buf = ""
                final_raw_deltas: list[str] = []
                final_emitted_parts: list[str] = []
                final_deferred_tcs: list[dict[str, Any]] = []
                final_cap = _cap_public_tokens(self.cfg.max_continuation_tokens)
                if final_cap > 0:
                    a_model_calls += 1
                    async with _cancel_preserving_aclosing(
                        self.backend.stream_speak(
                            ctx,
                            kind="final",
                            thought=thought_full,
                            spoken=spoken_prefix,
                            prompt_note=note,
                            max_tokens=final_cap,
                            temperature=a_temp,
                        ),
                        timeout_s=abort_s,
                        cleanup_state=cleanup_state,
                    ) as stream:
                        ait = stream.__aiter__()
                        while True:
                            st, val = await _read_next(
                                ait, cancelled=cancelled, timeout_s=abort_s, cleanup_state=cleanup_state
                            )
                            if st == "cancelled":
                                cancelled_model_calls += 1
                                break
                            if st == "eof":
                                break
                            if st == "child_cancelled":
                                raise RuntimeError("final continuation stream was cancelled unexpectedly")
                            if st == "error":
                                raise val
                            piece = val
                            if piece.usage:
                                usage_last = piece.usage
                                usage_acc.record("final", piece.usage)
                            add_t = _piece_text_tokens(piece)
                            if add_t > 0:
                                toks_acc += add_t
                                total_final_toks += add_t
                                public_tokens_used += add_t
                            if piece.text:
                                final_raw_buf += piece.text
                                final_raw_deltas.append(piece.text)
                                pipeline.push(piece.text)
                                if not requires_tool:
                                    em = await _release_pipeline(pipeline, drain=False, tokens=max(1, toks_acc))
                                    if em is not None:
                                        final_emitted_parts.append(em)
                                        toks_acc = 0
                            pf_f = pipeline.public_filter
                            if piece.finish_reason == "length" or pf_f.definitely_blocks_structured_tools or (piece.text and pf_f.last_push_entered_blocked):
                                final_deferred_tcs.clear()
                            if piece.finish_reason != "length" and not pf_f.definitely_blocks_structured_tools:
                                if pf_f.has_unresolved_prefix:
                                    if piece.tool_calls:
                                        final_deferred_tcs.extend(piece.tool_calls)
                                else:
                                    ready_tcs = _filter_authorized_tool_calls([*final_deferred_tcs, *piece.tool_calls])
                                    final_deferred_tcs.clear()
                                    if ready_tcs:
                                        pipeline.flush_downstream_speech()
                                        em = await _release_pipeline(
                                            pipeline, drain=True, tokens=max(1, toks_acc), final_chunk=True
                                        )
                                        if em is not None:
                                            final_emitted_parts.append(em)
                                        else:
                                            await _signal_clause_end_if_needed(has_tools=True)
                                        toks_acc = 0
                                        await _emit_tool_calls(ready_tcs)
                            if piece.finish_reason:
                                finish_reason = piece.finish_reason
                                if not ctx.stream_usage or piece.usage is not None:
                                    break
                else:
                    finish_reason = "length"
                if not cancelled.is_set():
                    pipeline.seal(drop_partial_tool=(finish_reason == "length"))
                    pending_final_struct = (
                        list(final_deferred_tcs)
                        if (
                            final_deferred_tcs
                            and not pipeline.public_filter.definitely_blocks_structured_tools
                            and finish_reason in ("stop", "tool_calls", "function_call", None)
                        )
                        else []
                    )
                    final_deferred_tcs.clear()
                    text_tools = _flush_parsed_text_tools(pipeline, truncated=(finish_reason == "length"), fr=finish_reason)
                    terminal_final_tcs = _filter_authorized_tool_calls(
                        [*pending_final_struct, *text_tools], enforce_offered=True
                    )
                    if requires_tool and not emitted_calls and not terminal_final_tcs:
                        _validate_required_tool_choice()
                    em_fin = await _release_pipeline(
                        pipeline, drain=True, tokens=max(1, toks_acc), final_chunk=True
                    )
                    if em_fin is not None:
                        final_emitted_parts.append(em_fin)
                    if terminal_final_tcs:
                        await _emit_tool_calls(terminal_final_tcs, enforce_offered=True)
                    will_rescue = (
                        opener_emitted
                        and first_substantive_at is None
                        and not final_emitted_parts
                        and not emitted_calls
                        and not cancelled.is_set()
                        and not requires_tool
                        and _cap_public_tokens(self.cfg.max_continuation_tokens) > 0
                    )
                    if em_fin is None and not will_rescue:
                        await _signal_clause_end_if_needed(has_tools=bool(emitted_calls or terminal_final_tcs))
                    _validate_required_tool_choice()
                    calls_log.append({
                        "call": len(calls_log) + 1,
                        "kind": "final",
                        "reason": "final" if f_closed_by == "model" else "limit_final",
                        "think_tokens": f_tokens,
                        "new_tokens": f_tokens - pace.seen,
                        "tokens": total_final_toks,
                        "f_prefix_text": thought_full,
                        "said_prefix": audible_said_final,
                        "raw_text": final_raw_buf,
                        "raw_deltas": final_raw_deltas,
                        "ended_by": "cancelled" if cancelled.is_set() else (finish_reason or "stop"),
                        "started_s": round(fb - t0, 4),
                        "f_prefix_ready_s": round((think_closed_at or f_last_progress_at) - t0, 4),
                        "made_s": round(self.clock() - t0, 4),
                        "seconds": round(self.clock() - fb, 3),
                        "text": _join_emitted_clauses(final_emitted_parts),
                        "emitted": bool(final_emitted_parts),
                    })

                    # One-shot MPS continuation rescue: if speak_first emitted only an opening premise and the
                    # primary continue_final_message final call stopped empty (immediate EOS after opener period),
                    # retry once without repeating the opener prefix so the user always gets the reasoned answer.
                    if will_rescue:
                        rescue_cap = _cap_public_tokens(self.cfg.max_continuation_tokens)
                        if rescue_cap > 0:
                            rb = self.clock()
                            if eff_tools:
                                rescue_note = (
                                    FINAL_NOTE_TOOLS[lang]
                                    if f_closed_by == "model"
                                    else LIMIT_NOTE_TOOLS[lang]
                                )
                            else:
                                rescue_note = (
                                    FINAL_NOTE_AFTER_OPENER[lang]
                                    if f_closed_by == "model"
                                    else LIMIT_NOTE_AFTER_OPENER[lang]
                                )
                            rescue_pipe = _new_pipeline()
                            prev_committed = pipeline.committed
                            pipeline = rescue_pipe
                            sent_pos = 0
                            r_toks_acc = 0
                            r_total_toks = 0
                            r_raw_buf = ""
                            r_raw_deltas: list[str] = []
                            r_emitted_parts: list[str] = []
                            r_deferred_tcs: list[dict[str, Any]] = []
                            r_finish_reason: str | None = None
                            a_model_calls += 1
                            async with _cancel_preserving_aclosing(
                                self.backend.stream_speak(
                                    ctx,
                                    kind="final",
                                    thought=thought_full,
                                    spoken="",
                                    prompt_note=rescue_note,
                                    max_tokens=rescue_cap,
                                    temperature=a_temp,
                                ),
                                timeout_s=abort_s,
                                cleanup_state=cleanup_state,
                            ) as r_stream:
                                r_ait = r_stream.__aiter__()
                                while True:
                                    st, val = await _read_next(
                                        r_ait, cancelled=cancelled, timeout_s=abort_s, cleanup_state=cleanup_state
                                    )
                                    if st == "cancelled":
                                        cancelled_model_calls += 1
                                        break
                                    if st == "eof":
                                        break
                                    if st == "child_cancelled":
                                        raise RuntimeError("final rescue stream was cancelled unexpectedly")
                                    if st == "error":
                                        raise val
                                    piece = val
                                    if piece.usage:
                                        usage_last = piece.usage
                                        usage_acc.record("final_rescue", piece.usage)
                                    add_t = _piece_text_tokens(piece)
                                    if add_t > 0:
                                        r_toks_acc += add_t
                                        r_total_toks += add_t
                                        public_tokens_used += add_t
                                    if piece.text:
                                        r_raw_buf += piece.text
                                        r_raw_deltas.append(piece.text)
                                        rescue_pipe.push(piece.text)
                                        em = await _release_pipeline(rescue_pipe, drain=False, tokens=max(1, r_toks_acc))
                                        if em is not None:
                                            r_emitted_parts.append(em)
                                            r_toks_acc = 0
                                    pf_r = rescue_pipe.public_filter
                                    if piece.finish_reason == "length" or pf_r.definitely_blocks_structured_tools or (piece.text and pf_r.last_push_entered_blocked):
                                        r_deferred_tcs.clear()
                                    if piece.finish_reason != "length" and not pf_r.definitely_blocks_structured_tools:
                                        if pf_r.has_unresolved_prefix:
                                            if piece.tool_calls:
                                                r_deferred_tcs.extend(piece.tool_calls)
                                        else:
                                            ready_r_tcs = _filter_authorized_tool_calls([*r_deferred_tcs, *piece.tool_calls])
                                            r_deferred_tcs.clear()
                                            if ready_r_tcs:
                                                rescue_pipe.flush_downstream_speech()
                                                em = await _release_pipeline(
                                                    rescue_pipe, drain=True, tokens=max(1, r_toks_acc), final_chunk=True
                                                )
                                                if em is not None:
                                                    r_emitted_parts.append(em)
                                                else:
                                                    await _signal_clause_end_if_needed(has_tools=True)
                                                r_toks_acc = 0
                                                await _emit_tool_calls(ready_r_tcs)
                                    if piece.finish_reason:
                                        r_finish_reason = piece.finish_reason
                                        if not ctx.stream_usage or piece.usage is not None:
                                            break
                            if not cancelled.is_set():
                                rescue_pipe.seal(drop_partial_tool=(r_finish_reason == "length"))
                                pending_r_struct = (
                                    list(r_deferred_tcs)
                                    if (
                                        r_deferred_tcs
                                        and not rescue_pipe.public_filter.definitely_blocks_structured_tools
                                        and r_finish_reason in ("stop", "tool_calls", "function_call", None)
                                    )
                                    else []
                                )
                                r_deferred_tcs.clear()
                                r_text_tools = _flush_parsed_text_tools(
                                    rescue_pipe, truncated=(r_finish_reason == "length"), fr=r_finish_reason
                                )
                                terminal_r_tcs = _filter_authorized_tool_calls(
                                    [*pending_r_struct, *r_text_tools], enforce_offered=True
                                )
                                em_r = await _release_pipeline(
                                    rescue_pipe, drain=True, tokens=max(1, r_toks_acc), final_chunk=True
                                )
                                if em_r is not None:
                                    r_emitted_parts.append(em_r)
                                else:
                                    await _signal_clause_end_if_needed(has_tools=bool(emitted_calls or terminal_r_tcs))
                                if terminal_r_tcs:
                                    await _emit_tool_calls(terminal_r_tcs, enforce_offered=True)
                                finish_reason = r_finish_reason or finish_reason
                                # Preserve combined committed text for text_raw traceability
                                if prev_committed and rescue_pipe.committed:
                                    rescue_pipe.committed = _join_emitted_clauses([prev_committed, rescue_pipe.committed])
                                elif prev_committed:
                                    rescue_pipe.committed = prev_committed
                                calls_log.append({
                                    "call": len(calls_log) + 1,
                                    "kind": "final",
                                    "reason": "final_rescue",
                                    "think_tokens": f_tokens,
                                    "new_tokens": 0,
                                    "tokens": r_total_toks,
                                    "f_prefix_text": thought_full,
                                    "said_prefix": audible_said_final,
                                    "raw_text": r_raw_buf,
                                    "raw_deltas": r_raw_deltas,
                                    "ended_by": "cancelled" if cancelled.is_set() else (r_finish_reason or "stop"),
                                    "started_s": round(rb - t0, 4),
                                    "f_prefix_ready_s": round((think_closed_at or f_last_progress_at) - t0, 4),
                                    "made_s": round(self.clock() - t0, 4),
                                    "seconds": round(self.clock() - rb, 3),
                                    "text": _join_emitted_clauses(r_emitted_parts),
                                    "emitted": bool(r_emitted_parts),
                                })

            is_cancelled = cancelled.is_set()
            _record_f_map()
            return TwsTurnResult(
                text=_emitted_text(),
                text_raw=pipeline.committed,
                reasoning=thought_full,
                tool_calls=emitted_calls,
                finish_reason="cancelled" if is_cancelled else ("tool_calls" if emitted_calls else (finish_reason or "stop")),
                cancelled=is_cancelled,
                usage=usage_last,
                metrics=self._build_metrics(
                    t0, ttft_think_ms, first_emit_at, first_substantive_at, think_closed_at,
                    f_tokens, f_closed_by, opening_chars, calls_log,
                    think=True,
                    opener_attempted=opener_attempted,
                    opener_emitted=opener_emitted,
                    opener_status=opener_status,
                    think_overshoot_tokens=think_overshoot_tokens,
                    continuation_overshoot_tokens=continuation_overshoot_tokens,
                    a_model_calls=a_model_calls,
                    probe_calls=probe_calls,
                    f_preempted_calls=f_preempted_calls,
                    cancelled_model_calls=cancelled_model_calls,
                    early_stopped_calls=early_stopped_calls,
                    speech_segments=len(emitted_clauses),
                    f_token_char_map=list(f_token_char_map),
                    cancel_cleanup_timed_out=cleanup_state["timed_out"],
                    kv_cache_usage=usage_acc.summary(a_model_calls=a_model_calls),
                    rebuffering=monitor.rebuffer_metrics(),
                ),
            )
        finally:
            await _cancel_f_task()

    def _build_metrics(
        self,
        t0: float,
        ttft_think_ms: float | None,
        first_emit_at: float | None,
        first_substantive_at: float | None,
        think_closed_at: float | None,
        think_tokens: int,
        think_closed_by: str | None,
        opening_chars: int,
        calls_log: list[dict[str, Any]],
        *,
        think: bool = True,
        opener_attempted: bool = False,
        opener_emitted: bool = False,
        opener_status: str = "not_applicable",
        think_overshoot_tokens: int = 0,
        continuation_overshoot_tokens: int = 0,
        a_model_calls: int = 0,
        probe_calls: int = 0,
        f_preempted_calls: int = 0,
        cancelled_model_calls: int = 0,
        early_stopped_calls: int = 0,
        speech_segments: int = 0,
        f_token_char_map: list[list[int]] | None = None,
        cancel_cleanup_timed_out: bool = False,
        kv_cache_usage: dict[str, Any] | None = None,
        rebuffering: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        overlap_s = 0.0
        if first_substantive_at is not None and think_closed_at is not None and think_closed_at > first_substantive_at:
            overlap_s = round(think_closed_at - first_substantive_at, 3)
        total_overlap_s = 0.0
        if first_emit_at is not None and think_closed_at is not None and think_closed_at > first_emit_at:
            total_overlap_s = round(think_closed_at - first_emit_at, 3)
        aborted_model_calls = f_preempted_calls + cancelled_model_calls
        out: dict[str, Any] = {
            "tws_protocol": self.cfg.protocol,
            "first_segment": self.cfg.first_segment,
            "think": think,
            "ttft_think_ms": round(ttft_think_ms, 1) if ttft_think_ms is not None else None,
            "first_emit_ms": round((first_emit_at - t0) * 1000.0, 1) if first_emit_at is not None else None,
            "first_substantive_ms": round((first_substantive_at - t0) * 1000.0, 1) if first_substantive_at is not None else None,
            "turn_wall_s": round(self.clock() - t0, 4),
            "opening_chars": opening_chars,
            "opener_attempted": opener_attempted,
            "opener_emitted": opener_emitted,
            "opener_status": opener_status,
            "think_ms": round((think_closed_at - t0) * 1000.0, 1) if think_closed_at is not None else None,
            "overlap_s": overlap_s,
            "total_overlap_s": total_overlap_s,
            "think_tokens": think_tokens,
            "think_overshoot_tokens": think_overshoot_tokens,
            "think_observed_tokens": think_tokens + think_overshoot_tokens,
            "continuation_overshoot_tokens": continuation_overshoot_tokens,
            "budget_enforcement": "estimated_sse_chunks",
            "think_closed_by": think_closed_by,
            "cancel_cleanup_timed_out": bool(cancel_cleanup_timed_out),
            "a_calls": a_model_calls,
            "a_model_calls": a_model_calls,
            "probe_calls": probe_calls,
            "f_preempted_calls": f_preempted_calls,
            "cancelled_model_calls": cancelled_model_calls,
            "early_stopped_calls": early_stopped_calls,
            "aborted_model_calls": aborted_model_calls,
            "logged_calls": len(calls_log),
            "speech_segments": speech_segments,
            "f_token_char_map": f_token_char_map if f_token_char_map is not None else [],
            "calls": calls_log,
        }
        if kv_cache_usage is not None:
            out["kv_cache_usage"] = kv_cache_usage
        if rebuffering is not None:
            out["rebuffering"] = rebuffering
        return out
