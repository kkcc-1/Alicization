"""Standard OpenAI Realtime API WebSocket endpoint (``/v1/realtime``) bridging directly into DuplexController.

Allows any unmodified OpenAI Realtime GA or Beta client — including official Sierra ``sierra-research/tau2-bench``
(``--audio-native-provider alice --audio-native-model alice``) —
to evaluate ALICE end-to-end with zero client modifications.

Design highlights:
  * Supports both GA (``session.audio.{input,output}.format``, ``output_modalities``, ``response.output_audio.delta``,
    ``response.output_audio_transcript.delta``) and Beta (``input_audio_format``, ``output_audio_format``, ``modalities``)
    session payloads.
  * Preserves official ``instructions`` verbatim on ``ctl.cfg.persona`` (no persona-catalog wrapper).
  * High-fidelity stateful Kaiser-windowed polyphase FIR resampling via ``serving/telephony_audio.py``
    (``audio/pcmu``, ``audio/pcma``, ``audio/pcm`` <-> 16 kHz uplink / 44.1 kHz downlink).
  * Backchannel-safe barge-in signaling: suppresses ``input_audio_buffer.speech_started`` while assistant audio is
    playing until ``DuplexController`` actually decides to interrupt (``playback.cancel``), preventing false client-side
    audio truncation on absorbed backchannels or background noise.
  * Per-round tool-call response framing: closes the current OpenAI Realtime response with ``response.done`` once all
    parallel ``function_call`` items of a round are emitted, then opens a fresh ``response.created`` when tool results
    resume generation — compatible with both eager clients (Sierra ``tau2``) and ``response.done``-waiting clients.
  * Continuous virtual playback clock driving ``ctl.on_playback_ack`` / ``ctl.on_playback_ended``, with exact
    millisecond settlement on ``conversation.item.truncate`` or ``playback.cancel``.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hmac
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

from alicization.core.controller import clean_spoken_markdown
from alicization.core.session import DOWNLINK_RATE, UPLINK_RATE
from alicization.serving.telephony_audio import (
    RealtimeAudioFormat,
    TelephonyDownlinkConverter,
    TelephonyUplinkConverter,
    parse_realtime_audio_format,
)

log = logging.getLogger("serving.realtime")

_NO_LEADING_SPACE_CHARS = frozenset(".,!?;:)'\"”’]}…")


def _join_clause_delta(prev_transcript: str, text: str) -> str:
    """Insert a single space between adjacent Latin/ASCII clauses while leaving CJK untouched."""
    if not text or not prev_transcript:
        return text
    if prev_transcript[-1].isspace() or text[0].isspace():
        return text
    if text[0] in _NO_LEADING_SPACE_CHARS:
        return text
    if prev_transcript[-1].isascii() and text[0].isascii():
        return " " + text
    return text


def _tail_clause_text(full_text: str, unplayed_ratio: float) -> str:
    """Slice the unspoken suffix of a partially-played clause on a word boundary for C1-A pcm_tail resumes.

    Snaps backward to the preceding whitespace on space-delimited text so codes/numbers/words are never cut in half.
    """
    s = (full_text or "").strip()
    if not s:
        return ""
    r = max(0.0, min(1.0, float(unplayed_ratio)))
    if r >= 0.95:
        return s
    if r <= 0.02:
        return ""
    cut = int(round(len(s) * (1.0 - r)))
    if cut <= 0:
        return s
    if cut >= len(s):
        return ""
    # For space-delimited text (English/Latin), snap cut backward to the start of the word containing `cut`
    if " " in s and not s[cut - 1].isspace() and not s[cut].isspace():
        prev_sp = s.rfind(" ", 0, cut)
        cut = (prev_sp + 1) if prev_sp >= 0 else 0
    return s[cut:].lstrip()


def _evt_id() -> str:
    return "evt_" + uuid.uuid4().hex[:16]


def _chat_usage_to_realtime(usage: dict[str, Any] | None) -> dict[str, Any] | None:
    """Convert OpenAI Chat Completions ``usage`` dict into OpenAI Realtime GA ``response.done.response.usage``."""
    if not isinstance(usage, dict):
        return None
    prompt = usage.get("prompt_tokens")
    comp = usage.get("completion_tokens")
    if prompt is None and comp is None:
        # Already in Realtime shape (input_tokens / output_tokens)
        if "input_tokens" in usage or "output_tokens" in usage:
            return dict(usage)
        return None
    in_tok = int(prompt or 0)
    out_tok = int(comp or 0)
    prompt_det = usage.get("prompt_tokens_details") or {}
    comp_det = usage.get("completion_tokens_details") or {}
    cached = int(prompt_det.get("cached_tokens") or 0)
    reasoning = int(comp_det.get("reasoning_tokens") or 0)
    out: dict[str, Any] = {
        "total_tokens": int(usage.get("total_tokens") or (in_tok + out_tok)),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "input_token_details": {
            "text_tokens": in_tok,
            "audio_tokens": 0,
            "cached_tokens": cached,
            "cached_tokens_details": {
                "text_tokens": cached,
                "audio_tokens": 0,
            },
        },
        "output_token_details": {
            "text_tokens": out_tok,
            "audio_tokens": 0,
            **({"reasoning_tokens": reasoning} if reasoning else {}),
        },
    }
    return out


def _translate_tools(raw_tools: list[Any]) -> dict[str, Any]:
    """Translate OpenAI Realtime (flat) or Chat Completions (nested) tool defs into Alice client_tools payload."""
    tools: list[dict[str, Any]] = []
    for entry in raw_tools:
        if not isinstance(entry, dict):
            continue
        if entry.get("type") == "function" and isinstance(entry.get("function"), dict):
            fn = entry["function"]
            name = fn.get("name")
            desc = fn.get("description") or ""
            params = fn.get("parameters")
        else:
            name = entry.get("name")
            desc = entry.get("description") or ""
            params = entry.get("parameters")
        if not isinstance(name, str) or not name:
            continue
        if not isinstance(params, dict):
            params = {"type": "object", "properties": {}}
        if "type" not in params:
            params = {"type": "object", **params}
        if not desc:
            desc = name
        tools.append({
            "name": name,
            "description": str(desc),
            "parameters": params,
        })
    return {"version": 1, "tools": tools}


def _extract_bearer(ws: WebSocket) -> str | None:
    auth = ws.headers.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        tok = auth[7:].strip()
        if tok:
            return tok
    return None


def resolve_realtime_api_key(rt_cfg: dict[str, Any]) -> str | None:
    env_name = rt_cfg.get("api_key_env")
    if isinstance(env_name, str) and env_name.strip():
        val = (os.environ.get(env_name.strip()) or "").strip()
        if val:
            return val
    direct = rt_cfg.get("api_key")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    return None


def resolve_brain_id_for_model(brains: Any, requested_model: str | None) -> str | None:
    """Resolve ``?model=<name>`` against ``BrainRegistry`` (exact match or stripping ``alice-`` prefix)."""
    if brains is None:
        return None
    if requested_model:
        m = requested_model.strip()
        if m in brains:
            return m
        if m.startswith("alice-"):
            stripped = m[len("alice-"):]
            if stripped in brains:
                return stripped
    return brains.default


@dataclass
class _RespState:
    response_id: str
    epoch: int
    audio_handle: int
    rt_seq: int = 0
    msg_seq: int = 0
    rt_resp_id: str = ""
    rt_open: bool = False
    msg_item_id: str = ""
    msg_item_added: bool = False
    msg_output_index: int = 0
    msg_item_start_sample_44k: int = 0
    msg_transcript: str = ""
    output_items: list[dict[str, Any]] = field(default_factory=list)
    next_out_idx: int = 0
    clauses: dict[int, str] = field(default_factory=dict)
    emitted_clauses: set[int] = field(default_factory=set)
    # Continuous 44.1 kHz playback tracking locked to client uplink audio clock (16 kHz)
    total_downlink_samples_44k: int = 0
    played_samples_44k: int = 0
    uplink_anchor_16k: int | None = None
    last_uplink_16k: int = 0
    last_uplink_mono: float = 0.0
    cancel_uplink_16k: int | None = None
    playback_task: asyncio.Task[None] | None = None
    ctl_done: bool = False
    settled: bool = False
    cancelled: bool = False
    cancel_settle_task: asyncio.Task[None] | None = None
    # Per-round tool calls
    expected_round_calls: int = 0
    emitted_round_calls: int = 0
    serial_client_tools: bool = False
    round_usage: dict[str, Any] | None = None
    # Resumed-response metadata (from response.resumed): when both cut_partial and pcm_tail are True,
    # clause 0 streams only the unplayed PCM tail (ratio = resumed_unplayed_ratio), so emit its unspoken tail text.
    is_resumed: bool = False
    resumed_cut_partial: bool = False
    resumed_pcm_tail: bool = False
    resumed_unplayed_ratio: float = 1.0

    def open_rt_response(self) -> str:
        self.rt_seq += 1
        self.rt_resp_id = f"resp_{self.response_id}_{self.rt_seq}"
        self.rt_open = True
        self.msg_item_id = ""
        self.msg_item_added = False
        self.msg_output_index = 0
        self.msg_item_start_sample_44k = self.total_downlink_samples_44k
        self.msg_transcript = ""
        self.output_items = []
        self.next_out_idx = 0
        return self.rt_resp_id


class RealtimeSink:
    """``OutputSink`` translating ``DuplexController`` events & 44.1 kHz audio into OpenAI Realtime GA events."""

    def __init__(
        self,
        ws: WebSocket,
        *,
        in_fmt: RealtimeAudioFormat,
        out_fmt: RealtimeAudioFormat,
        pace_virtual_playback: bool = True,
        virtual_ack_interval_s: float = 0.08,
        truncate_grace_s: float = 0.60,
    ):
        self.ws = ws
        self.in_fmt = in_fmt
        self.out_fmt = out_fmt
        self.pace_virtual_playback = pace_virtual_playback
        self.virtual_ack_interval_s = virtual_ack_interval_s
        self.truncate_grace_s = truncate_grace_s
        self.output_modalities: list[str] = ["audio"]
        self.downlink_conv = TelephonyDownlinkConverter(out_fmt, source_rate=DOWNLINK_RATE)
        self.ctl: Any = None
        self._send_lock = asyncio.Lock()
        self._closed = False
        self._resps: dict[str, _RespState] = {}
        self._by_handle: dict[tuple[int, int], _RespState] = {}
        self._item_to_resp: dict[str, tuple[_RespState, int]] = {}  # msg_item_id -> (rs, item_start_sample_44k)
        self._active_resp: _RespState | None = None
        # Barge-in-safe speech_started tracking
        self._speech_open = False
        self._deferred_speech_start_ms: int | None = None
        self._user_item_seq = 0
        self._current_user_item_id: str | None = None
        self._turn_to_user_item: dict[str, str] = {}

    def bind(self, ctl: Any) -> None:
        self.ctl = ctl

    def set_formats(self, in_fmt: RealtimeAudioFormat, out_fmt: RealtimeAudioFormat) -> None:
        self.in_fmt = in_fmt
        if out_fmt != self.out_fmt:
            self.out_fmt = out_fmt
            self.downlink_conv = TelephonyDownlinkConverter(out_fmt, source_rate=DOWNLINK_RATE)

    async def send_json(self, payload: dict[str, Any]) -> None:
        if self._closed:
            return
        if "event_id" not in payload:
            payload = {"event_id": _evt_id(), **payload}
        async with self._send_lock:
            if self._closed:
                return
            await self.ws.send_text(json.dumps(payload, ensure_ascii=False))

    def _next_user_item_id(self) -> str:
        self._user_item_seq += 1
        iid = f"item_usr_{self._user_item_seq:04d}"
        self._current_user_item_id = iid
        return iid

    def _is_audibly_playing(self) -> bool:
        rs = self._active_resp
        if self.ctl is not None and getattr(getattr(self.ctl, "cfg", None), "thinking_safe_duplex", False):
            # When thinking_safe_duplex is enabled, trust actual unrendered audio rather than raw play_state
            # so speech_started is never deferred after a short receipt finished playing during silent tool wait.
            if rs is not None and not rs.cancelled and not rs.settled and rs.total_downlink_samples_44k > rs.played_samples_44k:
                return True
            active_fn = getattr(self.ctl, "_is_actively_playing", None)
            if callable(active_fn):
                return bool(active_fn())
            return False
        if self.ctl is not None and getattr(self.ctl, "play_state", "idle") in ("body", "draining"):
            return True
        return bool(
            rs is not None
            and not rs.cancelled
            and not rs.settled
            and rs.total_downlink_samples_44k > rs.played_samples_44k
        )

    async def _ensure_rt_open(self, rs: _RespState) -> None:
        if rs.rt_open:
            return
        rid = rs.open_rt_response()
        await self.send_json({
            "type": "response.created",
            "response": {
                "id": rid,
                "object": "realtime.response",
                "status": "in_progress",
                "output": [],
            },
        })

    async def _ensure_msg_item(self, rs: _RespState, *, is_audio: bool) -> None:
        await self._ensure_rt_open(rs)
        if rs.msg_item_added:
            return
        rs.msg_seq += 1
        rs.msg_item_id = f"item_msg_{rs.response_id}_{rs.msg_seq}"
        rs.msg_item_added = True
        rs.msg_transcript = ""
        rs.msg_output_index = rs.next_out_idx
        rs.next_out_idx += 1
        rs.msg_item_start_sample_44k = rs.total_downlink_samples_44k
        self._item_to_resp[rs.msg_item_id] = (rs, rs.msg_item_start_sample_44k)
        await self.send_json({
            "type": "response.output_item.added",
            "response_id": rs.rt_resp_id,
            "output_index": rs.msg_output_index,
            "item": {
                "id": rs.msg_item_id,
                "object": "realtime.item",
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
                "content": [],
            },
        })
        await self.send_json({
            "type": "response.content_part.added",
            "response_id": rs.rt_resp_id,
            "item_id": rs.msg_item_id,
            "output_index": rs.msg_output_index,
            "content_index": 0,
            "part": {"type": "audio", "transcript": ""} if is_audio else {"type": "text", "text": ""},
        })

    async def _close_msg_item(self, rs: _RespState, *, status: str = "completed") -> None:
        if not rs.msg_item_added:
            return
        is_audio = "audio" in self.output_modalities
        if is_audio:
            await self.send_json({
                "type": "response.output_audio.done",
                "response_id": rs.rt_resp_id,
                "item_id": rs.msg_item_id,
                "output_index": rs.msg_output_index,
                "content_index": 0,
            })
            await self.send_json({
                "type": "response.output_audio_transcript.done",
                "response_id": rs.rt_resp_id,
                "item_id": rs.msg_item_id,
                "output_index": rs.msg_output_index,
                "content_index": 0,
                "transcript": rs.msg_transcript,
            })
            part = {"type": "audio", "transcript": rs.msg_transcript}
        else:
            await self.send_json({
                "type": "response.text.done",
                "response_id": rs.rt_resp_id,
                "item_id": rs.msg_item_id,
                "output_index": rs.msg_output_index,
                "content_index": 0,
                "text": rs.msg_transcript,
            })
            part = {"type": "text", "text": rs.msg_transcript}
        await self.send_json({
            "type": "response.content_part.done",
            "response_id": rs.rt_resp_id,
            "item_id": rs.msg_item_id,
            "output_index": rs.msg_output_index,
            "content_index": 0,
            "part": part,
        })
        item = {
            "id": rs.msg_item_id,
            "object": "realtime.item",
            "type": "message",
            "status": status,
            "role": "assistant",
            "content": [part],
        }
        await self.send_json({
            "type": "response.output_item.done",
            "response_id": rs.rt_resp_id,
            "output_index": rs.msg_output_index,
            "item": item,
        })
        rs.output_items.append(item)
        rs.msg_item_added = False

    async def _close_rt_response(self, rs: _RespState, *, status: str = "completed") -> None:
        if not rs.rt_open:
            return
        await self._close_msg_item(rs, status="incomplete" if status == "cancelled" else status)
        usage = _chat_usage_to_realtime(rs.round_usage)
        rs.round_usage = None
        resp_obj: dict[str, Any] = {
            "id": rs.rt_resp_id,
            "object": "realtime.response",
            "status": status,
            "output": list(rs.output_items),
        }
        if usage is not None:
            resp_obj["usage"] = usage
        await self.send_json({
            "type": "response.done",
            "response": resp_obj,
        })
        rs.rt_open = False

    # ------------------------------------------------------------------ virtual playback clock
    def _ensure_playback_task(self, rs: _RespState) -> None:
        if not self.pace_virtual_playback or rs.settled or rs.cancelled:
            return
        if rs.playback_task is None or rs.playback_task.done():
            rs.playback_task = asyncio.create_task(self._playback_loop(rs))

    async def _playback_loop(self, rs: _RespState) -> None:
        """Advance virtual playback cursor locked to client uplink sample clock (exact on both 1x live and slow/fast
        discrete-time clients like tau2), with idle-uplink fallback only after stream silence post-completion."""
        last_t = time.monotonic()
        try:
            while not self._closed and not rs.settled and not rs.cancelled:
                await asyncio.sleep(self.virtual_ack_interval_s)
                if self._closed or rs.settled or rs.cancelled:
                    return
                now = time.monotonic()
                dt = min(max(0.0, now - last_t), self.virtual_ack_interval_s * 1.5)
                last_t = now
                if rs.played_samples_44k < rs.total_downlink_samples_44k:
                    det = getattr(self.ctl, "detector", None) if self.ctl is not None else None
                    pos = int(getattr(det, "position", 0)) if det is not None else None
                    advanced = False
                    if pos is not None and rs.uplink_anchor_16k is not None:
                        if pos > rs.last_uplink_16k:
                            rs.last_uplink_16k = pos
                            rs.last_uplink_mono = now
                            sim_44k = int(round(max(0, pos - rs.uplink_anchor_16k) * DOWNLINK_RATE / UPLINK_RATE))
                            new_played = min(rs.total_downlink_samples_44k, max(rs.played_samples_44k, sim_44k))
                            if new_played > rs.played_samples_44k:
                                rs.played_samples_44k = new_played
                                advanced = True
                        elif rs.ctl_done and (now - rs.last_uplink_mono) >= 6.0:
                            # Uplink stream stopped after response completed (e.g., one-shot test client): settle cleanly
                            step = int(round(dt * DOWNLINK_RATE))
                            rs.played_samples_44k = min(rs.total_downlink_samples_44k, rs.played_samples_44k + max(step, 1))
                            advanced = True
                    else:
                        step = int(round(dt * DOWNLINK_RATE))
                        rs.played_samples_44k = min(rs.total_downlink_samples_44k, rs.played_samples_44k + max(step, 1))
                        advanced = True
                    if advanced and self.ctl is not None:
                        await self.ctl.on_playback_ack({
                            "response_id": rs.response_id,
                            "epoch": rs.epoch,
                            "audio_handle": rs.audio_handle,
                            "rendered_samples": rs.played_samples_44k,
                            "final": False,
                            "provisional": True,
                        })
                if rs.ctl_done and rs.played_samples_44k >= rs.total_downlink_samples_44k:
                    await self._settle_playback(rs, rs.total_downlink_samples_44k, reason="ended")
                    return
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            log.exception("realtime virtual playback loop failed")

    async def _settle_playback(self, rs: _RespState, rendered_samples: int, *, reason: str) -> None:
        if rs.settled:
            return
        rs.settled = True
        # Use the uplink position frozen at playback.cancel (if cancelled) so cancel settlement does not overshoot by
        # an extra tick while waiting for conversation.item.truncate or fallback grace.
        det = getattr(self.ctl, "detector", None) if self.ctl is not None else None
        pos = rs.cancel_uplink_16k if (reason == "cancel" and rs.cancel_uplink_16k is not None) else (
            int(getattr(det, "position", 0)) if det is not None else None
        )
        if pos is not None and rs.uplink_anchor_16k is not None and pos > rs.last_uplink_16k:
            sim_44k = int(round(max(0, pos - rs.uplink_anchor_16k) * DOWNLINK_RATE / UPLINK_RATE))
            rs.played_samples_44k = min(rs.total_downlink_samples_44k, max(rs.played_samples_44k, sim_44k))
        clamped = min(max(0, rendered_samples), rs.total_downlink_samples_44k)
        # Keep settlement monotonic: tau2's DiscreteTimeOpenAIAdapter reports per-tick bytes (<=200ms) rather than
        # cumulative item playback in conversation.item.truncate, so never roll back below uplink-tracked playback.
        rs.played_samples_44k = max(rs.played_samples_44k, clamped)
        if rs.playback_task is not None and not rs.playback_task.done() and rs.playback_task is not asyncio.current_task():
            rs.playback_task.cancel()
        if rs.cancel_settle_task is not None and not rs.cancel_settle_task.done() and rs.cancel_settle_task is not asyncio.current_task():
            rs.cancel_settle_task.cancel()
        if self.ctl is not None:
            if reason == "ended":
                await self.ctl.on_playback_ended({
                    "response_id": rs.response_id,
                    "epoch": rs.epoch,
                    "audio_handle": rs.audio_handle,
                    "rendered_samples": rs.played_samples_44k,
                })
            else:
                await self.ctl.on_playback_ack({
                    "response_id": rs.response_id,
                    "epoch": rs.epoch,
                    "audio_handle": rs.audio_handle,
                    "rendered_samples": rs.played_samples_44k,
                    "final": True,
                    "reason": reason,
                })
        # If user began speaking near the tail of the reply without triggering cancel, emit speech_started now
        if reason == "ended" and self._deferred_speech_start_ms is not None and not self._speech_open:
            if self.ctl is not None and getattr(self.ctl.detector.state, "value", "silence") != "silence":
                ms = self._deferred_speech_start_ms
                self._deferred_speech_start_ms = None
                self._speech_open = True
                iid = self._next_user_item_id()
                await self.send_json({
                    "type": "input_audio_buffer.speech_started",
                    "audio_start_ms": ms,
                    "item_id": iid,
                })

    async def _cancel_settle_fallback(self, rs: _RespState) -> None:
        """If the client does not send conversation.item.truncate within truncate_grace_s, settle from virtual clock."""
        try:
            await asyncio.sleep(self.truncate_grace_s)
            if not rs.settled:
                await self._settle_playback(rs, rs.played_samples_44k, reason="cancel")
        except asyncio.CancelledError:
            pass

    async def on_client_truncate(self, item_id: str, content_index: int, audio_end_ms: int) -> None:
        """Handle client ``conversation.item.truncate`` on barge-in."""
        entry = self._item_to_resp.get(item_id)
        if entry is not None:
            rs, start_44k = entry
            rendered_44k = start_44k + int(round(max(0, audio_end_ms) * DOWNLINK_RATE / 1000.0))
            rendered_44k = min(rs.total_downlink_samples_44k, max(0, rendered_44k))
            await self._settle_playback(rs, rendered_44k, reason="cancel")
            sess = getattr(self.ctl, "session", None) if self.ctl is not None else None
            if sess is not None and hasattr(sess, "log"):
                sess.log(
                    "realtime.truncate",
                    item_id=item_id,
                    response_id=rs.response_id,
                    audio_end_ms=audio_end_ms,
                    settled_samples=rs.played_samples_44k,
                    total_samples=rs.total_downlink_samples_44k,
                )
        await self.send_json({
            "type": "conversation.item.truncated",
            "item_id": item_id,
            "content_index": content_index,
            "audio_end_ms": audio_end_ms,
        })

    # ------------------------------------------------------------------ OutputSink interface
    async def send_event(self, event: dict[str, Any]) -> None:
        typ = event.get("type")
        if typ == "input_audio_buffer.speech_started":
            ms = int(round(float(event.get("at_sample") or 0) * 1000.0 / UPLINK_RATE))
            if self._is_audibly_playing():
                # Defer speech_started while assistant audio is playing so absorbed backchannels / noise
                # do not falsely truncate assistant audio in clients like tau2's DiscreteTimeOpenAIAdapter.
                self._deferred_speech_start_ms = ms
                return
            self._deferred_speech_start_ms = None
            self._speech_open = True
            iid = self._next_user_item_id()
            await self.send_json({
                "type": "input_audio_buffer.speech_started",
                "audio_start_ms": ms,
                "item_id": iid,
            })
            return

        if typ == "input_audio_buffer.speech_stopped":
            ms = int(round(float(event.get("at_sample") or 0) * 1000.0 / UPLINK_RATE))
            if self._speech_open:
                self._speech_open = False
                iid = self._current_user_item_id or self._next_user_item_id()
                await self.send_json({
                    "type": "input_audio_buffer.speech_stopped",
                    "audio_end_ms": ms,
                    "item_id": iid,
                })
                await self.send_json({
                    "type": "input_audio_buffer.committed",
                    "item_id": iid,
                })
            else:
                self._deferred_speech_start_ms = None
            return

        if typ == "conversation.item.transcript":
            tid = str(event.get("turn_id") or "")
            iid = self._turn_to_user_item.get(tid) or self._current_user_item_id or self._next_user_item_id()
            if tid:
                self._turn_to_user_item[tid] = iid
            await self.send_json({
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": iid,
                "content_index": 0,
                "transcript": str(event.get("text") or ""),
            })
            return

        if typ == "response.created":
            rid = str(event["response_id"])
            rs = _RespState(
                response_id=rid,
                epoch=int(event["epoch"]),
                audio_handle=int(event["audio_handle"]),
            )
            self._resps[rid] = rs
            self._by_handle[(rs.epoch, rs.audio_handle)] = rs
            self._active_resp = rs
            self.downlink_conv.reset()
            await self._ensure_rt_open(rs)
            return

        if typ == "response.usage":
            rid = str(event.get("response_id") or "")
            rs = self._resps.get(rid)
            if rs is not None and isinstance(event.get("usage"), dict):
                rs.round_usage = event["usage"]
            return

        if typ == "response.resumed":
            rid = str(event.get("response_id") or "")
            rs = self._resps.get(rid)
            if rs is not None:
                rs.is_resumed = True
                rs.resumed_cut_partial = bool(event.get("cut_partial"))
                rs.resumed_pcm_tail = bool(event.get("pcm_tail"))
                tail_s = int(event.get("pcm_tail_samples") or 0)
                ratio = 1.0
                if rs.resumed_cut_partial and rs.resumed_pcm_tail and tail_s > 0:
                    sess = getattr(self.ctl, "session", None) if self.ctl is not None else None
                    old_rid = str(event.get("resume_of") or "")
                    old_r = sess.responses.get(old_rid) if (sess is not None and old_rid) else None
                    from_idx = int(event.get("from_clause") or 0)
                    orig_len = 0
                    if old_r is not None:
                        local_idx = from_idx - int(getattr(old_r, "resume_base", 0) or 0)
                        if 0 <= local_idx < len(old_r.clauses):
                            oc = old_r.clauses[local_idx]
                            if oc.start_sample is not None and oc.end_sample is not None and oc.end_sample > oc.start_sample:
                                orig_len = oc.end_sample - oc.start_sample
                    # Prefer repeating over losing unspoken text if original clause bounds are unavailable
                    ratio = max(0.0, min(1.0, tail_s / orig_len)) if orig_len > 0 else 1.0
                rs.resumed_unplayed_ratio = ratio
            return

        if typ == "response.text.delta":
            rid = str(event.get("response_id") or "")
            rs = self._resps.get(rid)
            if rs is None or rs.cancelled:
                return
            cidx = int(event.get("clause_index") or 0)
            text = str(event.get("text") or "")
            if self.ctl is not None and getattr(getattr(self.ctl, "cfg", None), "strip_markdown_for_tts", False):
                text = clean_spoken_markdown(text)
            rs.clauses[cidx] = text
            if "audio" not in self.output_modalities:
                if cidx == 0 and rs.resumed_cut_partial and rs.resumed_pcm_tail:
                    text = _tail_clause_text(text, rs.resumed_unplayed_ratio)
                    if not text:
                        rs.emitted_clauses.add(cidx)
                        return
                await self._ensure_msg_item(rs, is_audio=False)
                rs.emitted_clauses.add(cidx)
                delta = _join_clause_delta(rs.msg_transcript, text)
                rs.msg_transcript += delta
                await self.send_json({
                    "type": "response.text.delta",
                    "response_id": rs.rt_resp_id,
                    "item_id": rs.msg_item_id,
                    "output_index": rs.msg_output_index,
                    "content_index": 0,
                    "delta": delta,
                })
            return

        if typ == "harness.tool_calls":
            rid = str(event.get("response_id") or "")
            rs = self._resps.get(rid)
            if rs is None or rs.cancelled:
                return
            calls = event.get("calls") or []
            ct = self.ctl.harness.client_tools if (self.ctl is not None and self.ctl.harness is not None) else None
            if ct is not None:
                n_client = sum(1 for c in calls if ct.owns(c.get("name")))
            else:
                n_client = len(calls)
            rs.serial_client_tools = bool(event.get("serial"))
            rs.expected_round_calls = 1 if (rs.serial_client_tools and n_client > 0) else n_client
            rs.emitted_round_calls = 0
            return

        if typ == "client_tool.call":
            rid = str(event.get("response_id") or "")
            rs = self._resps.get(rid) or self._active_resp
            if rs is None or rs.cancelled:
                return
            await self._ensure_rt_open(rs)
            # If the model spoke a preamble before calling tools in this round, close the message item first.
            if rs.msg_item_added:
                await self._flush_clause_transcripts(rs)
                await self._close_msg_item(rs, status="completed")
            call_id = str(event["call_id"])
            name = str(event["name"])
            raw_args = event.get("arguments")
            if isinstance(raw_args, str):
                args_json = raw_args
            else:
                args_json = json.dumps(raw_args if raw_args is not None else {}, ensure_ascii=False)
            fc_item_id = f"item_fc_{call_id}"
            out_idx = rs.next_out_idx
            rs.next_out_idx += 1
            await self.send_json({
                "type": "response.output_item.added",
                "response_id": rs.rt_resp_id,
                "output_index": out_idx,
                "item": {
                    "id": fc_item_id,
                    "object": "realtime.item",
                    "type": "function_call",
                    "status": "in_progress",
                    "call_id": call_id,
                    "name": name,
                    "arguments": "",
                },
            })
            await self.send_json({
                "type": "response.function_call_arguments.delta",
                "response_id": rs.rt_resp_id,
                "item_id": fc_item_id,
                "output_index": out_idx,
                "call_id": call_id,
                "name": name,
                "delta": args_json,
            })
            await self.send_json({
                "type": "response.function_call_arguments.done",
                "response_id": rs.rt_resp_id,
                "item_id": fc_item_id,
                "output_index": out_idx,
                "call_id": call_id,
                "name": name,
                "arguments": args_json,
            })
            fc_done = {
                "id": fc_item_id,
                "object": "realtime.item",
                "type": "function_call",
                "status": "completed",
                "call_id": call_id,
                "name": name,
                "arguments": args_json,
            }
            await self.send_json({
                "type": "response.output_item.done",
                "response_id": rs.rt_resp_id,
                "output_index": out_idx,
                "item": fc_done,
            })
            rs.output_items.append(fc_done)
            rs.emitted_round_calls += 1
            # Once all parallel function calls of this round are out (or each call when serialized 1-by-1),
            # close this OpenAI Realtime response so both eager and response.done-waiting clients proceed cleanly.
            if rs.serial_client_tools or rs.expected_round_calls <= 0 or rs.emitted_round_calls >= rs.expected_round_calls:
                await self._close_rt_response(rs, status="completed")
                if rs.serial_client_tools:
                    rs.emitted_round_calls = 0
            return

        if typ == "playback.cancel":
            rid = str(event.get("response_id") or "")
            rs = self._resps.get(rid) or self._active_resp
            if rs is not None and not rs.cancelled:
                rs.cancelled = True
                # Freeze uplink playback clock at the exact moment cancel fires (avoids +1 tick overshoot)
                det = getattr(self.ctl, "detector", None) if self.ctl is not None else None
                if det is not None and hasattr(det, "position"):
                    rs.cancel_uplink_16k = int(getattr(det, "position", 0))
                if rs.playback_task is not None and not rs.playback_task.done():
                    rs.playback_task.cancel()
                # Now that DuplexController truly decided to interrupt, emit speech_started so the client
                # truncates buffered agent audio and reports exact audio_end_ms via conversation.item.truncate.
                # Even when _speech_open is already True (e.g. onset_wait timed out while user was still
                # speaking), re-emit speech_started if unplayed downlink audio remains buffered on the client.
                has_unplayed = (
                    self.pace_virtual_playback
                    and rs.total_downlink_samples_44k > rs.played_samples_44k
                )
                if not self._speech_open or has_unplayed:
                    det = getattr(self.ctl, "detector", None) if self.ctl is not None else None
                    pos_ms = int(round((getattr(det, "position", 0) if det is not None else 0) * 1000.0 / UPLINK_RATE))
                    ms = self._deferred_speech_start_ms if self._deferred_speech_start_ms is not None else pos_ms
                    self._deferred_speech_start_ms = None
                    was_open = self._speech_open
                    self._speech_open = True
                    iid = (
                        self._current_user_item_id
                        if (was_open and self._current_user_item_id)
                        else self._next_user_item_id()
                    )
                    await self.send_json({
                        "type": "input_audio_buffer.speech_started",
                        "audio_start_ms": ms,
                        "item_id": iid,
                    })
                if rs.rt_open:
                    await self.send_json({
                        "type": "response.cancelled",
                        "response_id": rs.rt_resp_id,
                    })
                    await self._close_rt_response(rs, status="cancelled")
                if not rs.settled and self.pace_virtual_playback:
                    already_drained = (
                        self.ctl is not None
                        and getattr(getattr(self.ctl, "cfg", None), "thinking_safe_duplex", False)
                        and rs.played_samples_44k >= rs.total_downlink_samples_44k
                    )
                    if (rs.total_downlink_samples_44k == 0 and rs.msg_seq == 0) or already_drained:
                        # Zero unrendered audio left: settle immediately on next tick instead of blocking
                        # waiting for a client truncate that can never arrive.
                        rs.cancel_settle_task = asyncio.create_task(
                            self._settle_playback(rs, rs.played_samples_44k, reason="cancel")
                        )
                    else:
                        rs.cancel_settle_task = asyncio.create_task(self._cancel_settle_fallback(rs))
            return

        if typ == "response.cancelled_before_audio":
            rid = str(event.get("response_id") or "")
            rs = self._resps.get(rid)
            if rs is not None:
                rs.cancelled = True
                rs.settled = True
                if rs.rt_open:
                    await self.send_json({
                        "type": "response.cancelled",
                        "response_id": rs.rt_resp_id,
                    })
                    await self._close_rt_response(rs, status="cancelled")
            return

        if typ == "response.done":
            rid = str(event.get("response_id") or "")
            rs = self._resps.get(rid)
            if rs is None:
                return
            rs.ctl_done = True
            if not rs.cancelled:
                await self._flush_clause_transcripts(rs)
                status = str(event.get("status") or "completed")
                if status not in ("completed", "cancelled", "failed", "incomplete"):
                    status = "completed"
                if rs.rt_open:
                    await self._close_rt_response(rs, status=status)
                if rs.total_downlink_samples_44k > 0 and not rs.settled:
                    self._ensure_playback_task(rs)
                elif rs.total_downlink_samples_44k == 0:
                    rs.settled = True
            return

        if typ == "error":
            await self.send_json({
                "type": "error",
                "error": {
                    "type": "server_error",
                    "code": str(event.get("code") or "server_error"),
                    "message": str(event.get("message") or "internal error"),
                },
            })
            return

    async def _flush_clause_transcripts(self, rs: _RespState, *, up_to_sample_44k: int | None = None) -> None:
        """Emit ``response.output_audio_transcript.delta`` for clauses whose audio has begun streaming."""
        if "audio" not in self.output_modalities or not rs.msg_item_added:
            return
        strip_md = bool(
            self.ctl is not None and getattr(getattr(self.ctl, "cfg", None), "strip_markdown_for_tts", False)
        )
        sess = getattr(self.ctl, "session", None) if self.ctl is not None else None
        ctl_resp = sess.responses.get(rs.response_id) if sess is not None else None
        if ctl_resp is not None and ctl_resp.clauses:
            for c in ctl_resp.clauses:
                if c.index in rs.emitted_clauses or c.skipped or not c.text:
                    continue
                if c.start_sample is None:
                    continue
                if up_to_sample_44k is not None and c.start_sample > up_to_sample_44k:
                    continue
                rs.emitted_clauses.add(c.index)
                text = clean_spoken_markdown(c.text) if strip_md else c.text
                if c.index == 0 and rs.resumed_cut_partial and rs.resumed_pcm_tail:
                    # Clause 0 of a C1-A pcm_tail resume streams only the unplayed audio tail; emit the
                    # corresponding unspoken suffix on a word boundary so neither opener duplicates nor tail info drops.
                    # When pcm_tail=False (full re-synthesis fallback), emit the full clause text unchanged.
                    text = _tail_clause_text(text, rs.resumed_unplayed_ratio)
                if not text:
                    continue
                delta = _join_clause_delta(rs.msg_transcript, text)
                rs.msg_transcript += delta
                await self.send_json({
                    "type": "response.output_audio_transcript.delta",
                    "response_id": rs.rt_resp_id,
                    "item_id": rs.msg_item_id,
                    "output_index": rs.msg_output_index,
                    "content_index": 0,
                    "delta": delta,
                })
        elif up_to_sample_44k is None:
            for idx in sorted(rs.clauses):
                if idx in rs.emitted_clauses:
                    continue
                rs.emitted_clauses.add(idx)
                text = rs.clauses[idx]
                if strip_md:
                    text = clean_spoken_markdown(text)
                if idx == 0 and rs.resumed_cut_partial and rs.resumed_pcm_tail:
                    text = _tail_clause_text(text, rs.resumed_unplayed_ratio)
                if not text:
                    continue
                delta = _join_clause_delta(rs.msg_transcript, text)
                rs.msg_transcript += delta
                await self.send_json({
                    "type": "response.output_audio_transcript.delta",
                    "response_id": rs.rt_resp_id,
                    "item_id": rs.msg_item_id,
                    "output_index": rs.msg_output_index,
                    "content_index": 0,
                    "delta": delta,
                })

    async def send_audio(self, epoch: int, audio_handle: int, seq: int, start_sample: int, pcm16: bytes) -> None:
        if self._closed or "audio" not in self.output_modalities:
            return
        rs = self._by_handle.get((epoch, audio_handle))
        if rs is None or rs.cancelled:
            return
        out_bytes, _n_out = self.downlink_conv.convert(pcm16)
        end_44k = start_sample + len(pcm16) // 2
        if not out_bytes:
            rs.total_downlink_samples_44k = max(rs.total_downlink_samples_44k, end_44k)
            return
        await self._ensure_msg_item(rs, is_audio=True)
        det = getattr(self.ctl, "detector", None) if self.ctl is not None else None
        if det is not None and hasattr(det, "position"):
            pos = int(getattr(det, "position", 0))
            now_mono = time.monotonic()
            if rs.uplink_anchor_16k is None:
                rs.uplink_anchor_16k = pos
                rs.last_uplink_16k = pos
                rs.last_uplink_mono = now_mono
            else:
                # B1 fix: if a tool-call round or TTS silence gap let the client finish playing all previously
                # queued downlink audio (sim_44k >= total_downlink_samples_44k), re-anchor uplink clock at `pos`
                # so the silence gap is never credited as played audio for the new post-tool segment!
                sim_44k = int(round(max(0, pos - rs.uplink_anchor_16k) * DOWNLINK_RATE / UPLINK_RATE))
                if sim_44k >= rs.total_downlink_samples_44k:
                    rs.played_samples_44k = max(rs.played_samples_44k, rs.total_downlink_samples_44k)
                    rs.uplink_anchor_16k = pos - int(round(rs.total_downlink_samples_44k * UPLINK_RATE / DOWNLINK_RATE))
                    rs.last_uplink_16k = pos
                    rs.last_uplink_mono = now_mono
        rs.total_downlink_samples_44k = max(rs.total_downlink_samples_44k, end_44k)
        await self.send_json({
            "type": "response.output_audio.delta",
            "response_id": rs.rt_resp_id,
            "item_id": rs.msg_item_id,
            "output_index": rs.msg_output_index,
            "content_index": 0,
            "delta": base64.b64encode(out_bytes).decode("ascii"),
        })
        await self._flush_clause_transcripts(rs, up_to_sample_44k=end_44k)
        self._ensure_playback_task(rs)

    async def close(self) -> None:
        self._closed = True
        for rs in list(self._resps.values()):
            for t in (rs.playback_task, rs.cancel_settle_task):
                if t is not None and not t.done():
                    t.cancel()


class OpenAIRealtimeSession:
    """Drives one ``/v1/realtime`` WebSocket connection onto a ``DuplexController``."""

    def __init__(
        self,
        ws: WebSocket,
        ctl: Any,
        sink: RealtimeSink,
        *,
        model_name: str,
        in_fmt: RealtimeAudioFormat,
        out_fmt: RealtimeAudioFormat,
        instructions_suffix: str = "",
    ):
        self.ws = ws
        self.ctl = ctl
        self.sink = sink
        self.model_name = model_name
        self.in_fmt = in_fmt
        self.out_fmt = out_fmt
        self.instructions_suffix = instructions_suffix or ""
        self.uplink_conv = TelephonyUplinkConverter(in_fmt, target_rate=UPLINK_RATE)
        self.instructions: str = ctl.cfg.persona or ""
        self.tools_raw: list[dict[str, Any]] = []
        self.voice: str = "alloy"
        self.reasoning: dict[str, Any] | None = None
        self.sink.bind(ctl)

    def _session_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.ctl.session.session_id,
            "object": "realtime.session",
            "type": "realtime",
            "model": self.model_name,
            "output_modalities": list(self.sink.output_modalities),
            "instructions": self.instructions,
            "tools": list(self.tools_raw),
            "tool_choice": "auto",
            "audio": {
                "input": {
                    "format": self.in_fmt.ga_dict,
                    "turn_detection": {"type": "server_vad"},
                },
                "output": {
                    "format": self.out_fmt.ga_dict,
                    "voice": self.voice,
                },
            },
        }
        if self.reasoning is not None:
            d["reasoning"] = dict(self.reasoning)
        return d

    async def send_session_created(self) -> None:
        await self.sink.send_json({
            "type": "session.created",
            "session": self._session_dict(),
        })

    async def handle_message(self, msg: dict[str, Any]) -> None:
        typ = str(msg.get("type") or "")
        if typ == "session.update":
            await self._on_session_update(msg.get("session") or {})
        elif typ == "input_audio_buffer.append":
            b64 = msg.get("audio")
            if isinstance(b64, str) and b64:
                try:
                    raw = base64.b64decode(b64, validate=True)
                except Exception as e:
                    await self.sink.send_json({
                        "type": "error",
                        "error": {"type": "invalid_request_error", "code": "invalid_audio", "message": f"invalid base64 audio: {e}"},
                    })
                    return
                pcm16 = self.uplink_conv.convert(raw)
                if pcm16:
                    await self.ctl.push_uplink(pcm16)
        elif typ == "input_audio_buffer.clear":
            self.uplink_conv.reset()
            await self.sink.send_json({"type": "input_audio_buffer.cleared"})
        elif typ == "input_audio_buffer.commit":
            iid = self.sink._current_user_item_id or self.sink._next_user_item_id()
            await self.sink.send_json({"type": "input_audio_buffer.committed", "item_id": iid})
        elif typ == "conversation.item.create":
            await self._on_item_create(msg.get("item") or {})
        elif typ == "conversation.item.truncate":
            item_id = str(msg.get("item_id") or "")
            try:
                content_index = int(msg.get("content_index") or 0)
                audio_end_ms = int(msg.get("audio_end_ms") or 0)
            except (TypeError, ValueError):
                await self.sink.send_json({
                    "type": "error",
                    "error": {"type": "invalid_request_error", "code": "invalid_truncate", "message": "content_index and audio_end_ms must be integers"},
                })
                return
            await self.sink.on_client_truncate(item_id, content_index, audio_end_ms)
        elif typ == "response.create":
            # After function_call_output, DuplexController automatically resumes once all calls in the round resolve.
            # Treat response.create as a graceful no-op in that case so standard OpenAI Realtime clients work seamlessly.
            self.ctl.session.log("realtime.response_create", gen_state=self.ctl.gen_state, play_state=self.ctl.play_state)
        elif typ == "response.cancel":
            await self.ctl.on_client_cancel({"reason": "client_cancel"})
        else:
            self.ctl.session.log("realtime.ignored_event", event_type=typ)

    async def _on_session_update(self, s: dict[str, Any]) -> None:
        if not isinstance(s, dict):
            await self.sink.send_json({
                "type": "error",
                "error": {"type": "invalid_request_error", "code": "invalid_session", "message": "session must be an object"},
            })
            return

        # Modalities (GA: output_modalities; Beta: modalities)
        mods = s.get("output_modalities") if "output_modalities" in s else s.get("modalities")
        if isinstance(mods, list) and mods:
            self.sink.output_modalities = [str(m) for m in mods]

        # Audio formats (GA: audio.input.format / audio.output.format; Beta: input_audio_format / output_audio_format)
        audio_block = s.get("audio") if isinstance(s.get("audio"), dict) else {}
        in_block = audio_block.get("input") if isinstance(audio_block.get("input"), dict) else {}
        out_block = audio_block.get("output") if isinstance(audio_block.get("output"), dict) else {}
        raw_in_fmt = in_block.get("format") if "format" in in_block else s.get("input_audio_format")
        raw_out_fmt = out_block.get("format") if "format" in out_block else s.get("output_audio_format")
        try:
            new_in = parse_realtime_audio_format(raw_in_fmt, default=self.in_fmt)
            new_out = parse_realtime_audio_format(raw_out_fmt, default=self.out_fmt)
        except ValueError as e:
            await self.sink.send_json({
                "type": "error",
                "error": {"type": "invalid_request_error", "code": "invalid_audio_format", "message": str(e)},
            })
            return
        if new_in != self.in_fmt:
            self.in_fmt = new_in
            self.uplink_conv = TelephonyUplinkConverter(new_in, target_rate=UPLINK_RATE)
        if new_out != self.out_fmt:
            self.out_fmt = new_out
        self.sink.set_formats(self.in_fmt, self.out_fmt)

        if isinstance(out_block.get("voice"), str):
            self.voice = out_block["voice"]
        elif isinstance(s.get("voice"), str):
            self.voice = s["voice"]

        # Optional transcription language hint (only if controller ear_language is not already fixed)
        tr = in_block.get("transcription") if isinstance(in_block.get("transcription"), dict) else {}
        tr_lang = tr.get("language")
        if isinstance(tr_lang, str) and tr_lang in ("en", "ja", "zh") and self.ctl.cfg.ear_language is None:
            self.ctl.cfg.ear_language = tr_lang

        # Verbatim client instructions (+ optional configured cascaded voice-delivery suffix)
        if "instructions" in s and isinstance(s["instructions"], str):
            self.instructions = s["instructions"]
            if self.instructions_suffix:
                self.ctl.cfg.persona = f"{self.instructions.rstrip()}\n\n{self.instructions_suffix.strip()}"
            else:
                self.ctl.cfg.persona = self.instructions
            self.ctl.cfg.personas = {}
            self.ctl.persona_provider = None
            if self.ctl.harness is not None:
                self.ctl.harness.prompt_provider = None
            self.ctl.session.log("realtime.instructions", chars=len(self.instructions),
                                 suffix_chars=len(self.instructions_suffix))

        if "reasoning" in s and isinstance(s["reasoning"], dict):
            self.reasoning = dict(s["reasoning"])

        # Tools declaration
        if "tools" in s and isinstance(s["tools"], list):
            self.tools_raw = list(s["tools"])
            payload = _translate_tools(self.tools_raw)
            res = await self.ctl.on_client_tools(payload)
            if res.get("status") not in ("ok", None):
                await self.sink.send_json({
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "code": "invalid_tools",
                        "message": f"failed to register tools: status={res.get('status')}",
                    },
                })
                return

        await self.sink.send_json({
            "type": "session.updated",
            "session": self._session_dict(),
        })

    async def _on_item_create(self, item: dict[str, Any]) -> None:
        if not isinstance(item, dict):
            return
        item_type = item.get("type")
        item_id = str(item.get("id") or f"item_{uuid.uuid4().hex[:12]}")
        if item_type == "function_call_output":
            call_id = str(item.get("call_id") or "")
            raw_out = item.get("output")
            out_str = raw_out if isinstance(raw_out, str) else json.dumps(raw_out, ensure_ascii=False)
            await self.sink.send_json({
                "type": "conversation.item.created",
                "item": {**item, "id": item_id},
            })
            if call_id:
                status = self.ctl.on_client_tool_result(call_id, "ok", {"text": out_str}, None)
                self.ctl.session.log("realtime.tool_output", call_id=call_id, status=status, chars=len(out_str))
            return
        await self.sink.send_json({
            "type": "conversation.item.created",
            "item": {**item, "id": item_id},
        })

    async def run(self) -> None:
        await self.send_session_created()
        while True:
            msg = await self.ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            text = msg.get("text")
            if not text:
                continue
            try:
                data = json.loads(text)
            except ValueError as e:
                await self.sink.send_json({
                    "type": "error",
                    "error": {"type": "invalid_request_error", "code": "invalid_json", "message": str(e)},
                })
                continue
            if not isinstance(data, dict):
                continue
            await self.handle_message(data)


def check_realtime_auth(ws: WebSocket, rt_cfg: dict[str, Any]) -> bool:
    """Verify ``Authorization: Bearer <token>`` for ``/v1/realtime`` (strictly fail-closed)."""
    expected = resolve_realtime_api_key(rt_cfg)
    if not expected:
        return False
    provided = _extract_bearer(ws)
    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))
