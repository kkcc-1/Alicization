"""Codec for the browser wire protocol ``alicization.v0`` (internal architecture).

Pure Python, no framework imports. Two things live here:

* JSON events. Server->client events are dataclasses with ``to_dict()`` / ``to_json()``;
  client->server events are dataclasses produced by ``parse_client_event`` which validates every
  field and raises :class:`ProtocolError` on anything malformed. Both directions can be built and
  parsed so a Python test client can drive a server and a server can be contract-tested.
* The 20-byte little-endian header of binary PCM16 frames::

      u8 kind (0 = uplink user audio, 1 = downlink assistant audio) | u8 reserved | u16 epoch |
      u32 audio_handle | u32 seq | u32 start_sample | u32 n_samples

  The sample rate is not repeated in the header: uplink is ``UPLINK_RATE`` (16 kHz, 80 ms = 1280
  samples per frame), downlink is ``DOWNLINK_RATE`` (44.1 kHz), both fixed by ``session.created``.
  Note this is *not* the 28-byte header of the internal UDS link (``alicization.ipc.framing``).

Every JSON event, in both directions, carries ``instance_id``: the connection is bound to one server
instance by ``session.created`` and events from another instance are dropped by the receiver.

Unknown top-level keys are preserved in ``extra`` (and re-emitted by ``to_dict``) so diagnostic
extensions such as ``state`` or ``t_*`` timing fields pass through without a protocol bump.

Client tools (servers with ``controller.harness.client_tools.enabled``; internal architecture): the
client (the desktop app) declares tools that run on the user's computer with ``session.update.client_tools``;
the brain calls them through ``client_tool.call`` (server -> client) and gets ``client_tool.result``
(client -> server). ``session.created`` then carries ``features: ["client_tools"]`` and the limits
(``client_tools: {version, max_tools, timeout_s, max_result_bytes, name_prefix}``); a client sends
``client_tools`` only after it has seen the feature. A call that ends on the server's side first (timeout, the reply
was cancelled, the session is closing) is withdrawn with ``client_tool.cancel`` (server -> client). The declaration is validated by
:func:`validate_client_tools` with the server's limits (``error {code: bad_client_tools}``), not by the event
parser, so a bad declaration does not drop the other fields of the same ``session.update``.
"""

from __future__ import annotations

import json
import math
import re
import struct
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any, ClassVar

PROTOCOL = "alicization.v0"

UPLINK_RATE = 16000
UPLINK_FRAME_MS = 80
UPLINK_FRAME_SAMPLES = UPLINK_RATE * UPLINK_FRAME_MS // 1000  # 1280
DOWNLINK_RATE = 44100
DOWNLINK_FORMAT = "pcm16"

KIND_UPLINK = 0
KIND_DOWNLINK = 1

ACK_INTERVAL_MS = 200          # progress playback.ack cadence
CANCEL_FADE_MS = 15            # browser fade-out on playback.cancel (spec: 10-20 ms)
FINAL_ACK_TIMEOUT_S = 2.0      # server gives up waiting for the final ack after this

ACK_REASONS = frozenset({"progress", "cancel", "ended", "error"})
RESPONSE_STATUSES = frozenset({"completed", "cancelled", "failed", "truncated"})
TRANSCRIPT_STATUSES = frozenset({"pending", "done", "failed", "unclear", "empty"})

U8_MAX = 0xFF
U16_MAX = 0xFFFF
U32_MAX = 0xFFFF_FFFF
_JSON_INT_MAX = 2**53 - 1  # keep integers exactly representable in JS


class ProtocolError(ValueError):
    """Raised for malformed events or binary headers."""


# --------------------------------------------------------------------------------------------
# Binary audio frame header
# --------------------------------------------------------------------------------------------

_HDR = struct.Struct("<BBHIIII")
AUDIO_HEADER_SIZE = _HDR.size  # 20
assert AUDIO_HEADER_SIZE == 20


@dataclass(frozen=True, slots=True)
class AudioHeader:
    kind: int
    epoch: int
    audio_handle: int
    seq: int
    start_sample: int
    n_samples: int
    reserved: int = 0

    @property
    def sample_rate(self) -> int:
        return UPLINK_RATE if self.kind == KIND_UPLINK else DOWNLINK_RATE

    @property
    def end_sample(self) -> int:
        return self.start_sample + self.n_samples

    def pack(self) -> bytes:
        return pack_audio_header(self.kind, self.epoch, self.audio_handle, self.seq,
                                 self.start_sample, self.n_samples, reserved=self.reserved)


def _check_range(name: str, value: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProtocolError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0 or value > hi:
        raise ProtocolError(f"{name}={value} out of range 0..{hi}")
    return value


def pack_audio_header(kind: int, epoch: int, audio_handle: int, seq: int, start_sample: int,
                      n_samples: int, *, reserved: int = 0) -> bytes:
    """Pack the 20-byte header. Raises ProtocolError if any field is out of range."""
    _check_range("kind", kind, U8_MAX)
    if kind not in (KIND_UPLINK, KIND_DOWNLINK):
        raise ProtocolError(f"kind must be {KIND_UPLINK} or {KIND_DOWNLINK}, got {kind}")
    return _HDR.pack(kind, _check_range("reserved", reserved, U8_MAX),
                     _check_range("epoch", epoch, U16_MAX),
                     _check_range("audio_handle", audio_handle, U32_MAX),
                     _check_range("seq", seq, U32_MAX),
                     _check_range("start_sample", start_sample, U32_MAX),
                     _check_range("n_samples", n_samples, U32_MAX))


def unpack_audio_header(b: bytes | bytearray | memoryview) -> AudioHeader:
    """Parse the first 20 bytes of a binary frame. Trailing bytes (the PCM) are ignored."""
    if len(b) < AUDIO_HEADER_SIZE:
        raise ProtocolError(f"binary frame too short for header: {len(b)} < {AUDIO_HEADER_SIZE}")
    kind, reserved, epoch, handle, seq, start, n = _HDR.unpack_from(b, 0)
    if kind not in (KIND_UPLINK, KIND_DOWNLINK):
        raise ProtocolError(f"unknown audio frame kind {kind}")
    return AudioHeader(kind, epoch, handle, seq, start, n, reserved)


def pack_audio_frame(header: AudioHeader, pcm: bytes | bytearray | memoryview) -> bytes:
    """Header + PCM16LE payload; the payload length must match ``n_samples``."""
    if len(pcm) != 2 * header.n_samples:
        raise ProtocolError(f"pcm length {len(pcm)} != 2 * n_samples ({2 * header.n_samples})")
    return header.pack() + bytes(pcm)


def unpack_audio_frame(b: bytes | bytearray | memoryview) -> tuple[AudioHeader, memoryview]:
    """Split a binary frame into (header, pcm view). The PCM length must match ``n_samples``."""
    hdr = unpack_audio_header(b)
    pcm = memoryview(b)[AUDIO_HEADER_SIZE:]
    if len(pcm) != 2 * hdr.n_samples:
        raise ProtocolError(f"pcm length {len(pcm)} != 2 * n_samples ({2 * hdr.n_samples})")
    return hdr, pcm


# --------------------------------------------------------------------------------------------
# Field validators (shared by both directions)
# --------------------------------------------------------------------------------------------

def _need_obj(obj: Any, what: str = "event") -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise ProtocolError(f"{what} must be a JSON object, got {type(obj).__name__}")
    return obj


def _get(obj: Mapping[str, Any], key: str, *, optional: bool) -> Any:
    if key not in obj or obj[key] is None:
        if optional:
            return None
        raise ProtocolError(f"missing field {key!r}")
    return obj[key]


def _str(obj: Mapping[str, Any], key: str, *, optional: bool = False,
         allow_empty: bool = False) -> str | None:
    v = _get(obj, key, optional=optional)
    if v is None:
        return None
    if not isinstance(v, str):
        raise ProtocolError(f"{key} must be a string, got {type(v).__name__}")
    if not v and not allow_empty:
        raise ProtocolError(f"{key} must not be empty")
    return v


def _int(obj: Mapping[str, Any], key: str, *, lo: int = 0, hi: int = _JSON_INT_MAX,
         optional: bool = False) -> int | None:
    v = _get(obj, key, optional=optional)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int):
        # JSON numbers that happen to be integral floats (e.g. 3.0) are also accepted.
        if isinstance(v, float) and v.is_integer() and math.isfinite(v):
            v = int(v)
        else:
            raise ProtocolError(f"{key} must be an integer, got {v!r}")
    if v < lo or v > hi:
        raise ProtocolError(f"{key}={v} out of range {lo}..{hi}")
    return v


def _num(obj: Mapping[str, Any], key: str, *, lo: float = 0.0,
         optional: bool = False) -> float | None:
    v = _get(obj, key, optional=optional)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ProtocolError(f"{key} must be a number, got {v!r}")
    v = float(v)
    if not math.isfinite(v) or v < lo:
        raise ProtocolError(f"{key}={v} must be finite and >= {lo}")
    return v


def _bool(obj: Mapping[str, Any], key: str, *, optional: bool = False) -> bool | None:
    v = _get(obj, key, optional=optional)
    if v is None:
        return None
    if not isinstance(v, bool):
        raise ProtocolError(f"{key} must be a boolean, got {v!r}")
    return v


def _enum(obj: Mapping[str, Any], key: str, allowed: frozenset[str]) -> str:
    v = _str(obj, key)
    if v not in allowed:
        raise ProtocolError(f"{key}={v!r} not in {sorted(allowed)}")
    return v  # type: ignore[return-value]


def _extra(obj: Mapping[str, Any], known: frozenset[str]) -> dict[str, Any] | None:
    rest = {k: v for k, v in obj.items() if k not in known}
    return rest or None


# --------------------------------------------------------------------------------------------
# Event base
# --------------------------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class Event:
    """Base for both directions. Subclasses set ``TYPE`` and list their wire fields in order."""

    TYPE: ClassVar[str] = ""

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"type": self.TYPE}
        extra = None
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name == "extra":
                extra = v
                continue
            if v is None and f.name in _OPTIONAL_FIELDS.get(type(self), ()):
                continue
            d[f.name] = v
        if extra:
            for k, v in extra.items():
                if k in d:
                    raise ProtocolError(f"extra field {k!r} would override a protocol field")
                d[k] = v
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))


# Optional fields that are omitted from the wire form when None (other fields are always emitted).
_OPTIONAL_FIELDS: dict[type, tuple[str, ...]] = {}


def _optional(*names: str):
    def deco(cls):
        _OPTIONAL_FIELDS[cls] = names
        return cls
    return deco


def default_audio_formats() -> dict[str, Any]:
    """The ``audio`` block of ``session.created`` for v0 (fixed wire rates)."""
    return {
        "input": {"sample_rate": UPLINK_RATE, "frame_ms": UPLINK_FRAME_MS},
        "output": {"sample_rate": DOWNLINK_RATE, "format": DOWNLINK_FORMAT},
    }


# Playback-buffer advertisement (optional ``audio.output`` keys of ``session.created``, servers with
# ``serving.audio_prebuffer_ms`` / ``serving.audio_rebuffer_ms``): the client's start gate (audio queued before a
# reply starts playing) and its rebuffer gate (audio queued again after a mid-reply underrun), in ms of downlink
# audio. A client uses them unless its user set a value; older clients ignore them. Absent = the client's own values.
AUDIO_BUFFER_KEYS = ("prebuffer_ms", "rebuffer_ms")
AUDIO_BUFFER_MAX_MS = 2000


def audio_formats(*, prebuffer_ms: int | None = None, rebuffer_ms: int | None = None) -> dict[str, Any]:
    """``default_audio_formats()`` plus the optional playback-buffer advertisement in ``audio.output``. With both
    None it is exactly ``default_audio_formats()`` (same keys, same order)."""
    a = default_audio_formats()
    for key, v in zip(AUDIO_BUFFER_KEYS, (prebuffer_ms, rebuffer_ms), strict=True):
        if v is not None:
            if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= AUDIO_BUFFER_MAX_MS:
                raise ProtocolError(f"audio.output.{key} must be an integer 0..{AUDIO_BUFFER_MAX_MS}, got {v!r}")
            a["output"][key] = v
    return a


# --------------------------------------------------------------------------------------------
# Server -> client events
# --------------------------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class SessionCreated(Event):
    TYPE: ClassVar[str] = "session.created"
    session_id: str
    instance_id: str
    protocol: str = PROTOCOL
    audio: Mapping[str, Any] = field(default_factory=default_audio_formats)
    extra: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class SpeechStarted(Event):
    TYPE: ClassVar[str] = "input_audio_buffer.speech_started"
    instance_id: str
    input_revision: int
    at_sample: int
    extra: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class SpeechStopped(Event):
    TYPE: ClassVar[str] = "input_audio_buffer.speech_stopped"
    instance_id: str
    input_revision: int
    at_sample: int
    extra: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class ResponseCreated(Event):
    TYPE: ClassVar[str] = "response.created"
    instance_id: str
    response_id: str
    turn_id: str
    epoch: int
    audio_handle: int
    extra: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class ResponseTextDelta(Event):
    TYPE: ClassVar[str] = "response.text.delta"
    instance_id: str
    response_id: str
    epoch: int
    text: str
    clause_index: int
    extra: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class PlaybackCancel(Event):
    TYPE: ClassVar[str] = "playback.cancel"
    instance_id: str
    cancel_id: str
    response_id: str
    cancelled_epoch: int
    new_epoch: int
    extra: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class ResponseDone(Event):
    TYPE: ClassVar[str] = "response.done"
    instance_id: str
    response_id: str
    epoch: int
    status: str
    n_clauses: int
    extra: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class ConversationItemTranscript(Event):
    TYPE: ClassVar[str] = "conversation.item.transcript"
    instance_id: str
    turn_id: str
    revision: int
    text: str
    status: str
    extra: Mapping[str, Any] | None = None


@_optional("response_id")
@dataclass(frozen=True, slots=True)
class ErrorEvent(Event):
    TYPE: ClassVar[str] = "error"
    instance_id: str
    code: str
    message: str
    response_id: str | None = None
    extra: Mapping[str, Any] | None = None


# Agent-harness panel state (sent only when the server runs with controller.harness.enabled; a client that
# does not know these types ignores them). Each carries a full snapshot, never a delta.

@dataclass(frozen=True, slots=True)
class HarnessTasks(Event):
    """Task ledger: ``tasks`` = [{task_id, kind, title, status, summary, created_at, updated_at, backend?}],
    newest first. ``status``: queued | running | waiting_permission | stopping | completed | failed | cancelled."""

    TYPE: ClassVar[str] = "harness.tasks"
    instance_id: str
    tasks: list[Any]
    extra: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class HarnessPermissions(Event):
    """Background-agent permission requests waiting for a person: ``pending`` = [{request_id, task_id, backend,
    title, important, expires_at, details}]. Answer with ``permission.respond``."""

    TYPE: ClassVar[str] = "harness.permissions"
    instance_id: str
    pending: list[Any]
    extra: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class HarnessNotifications(Event):
    """Notification queue: [{notification_id, kind, task_id, status, state, reason?, offer?}], newest first;
    ``state``: queued | waiting | held | speaking | delivered | undelivered. ``held`` (harness stale_results): the
    user moved on to another request; the result is kept (panel: has a result, not announced) but never announced
    on its own. ``waiting`` (stale_results.cut_wait_s): the user cut the request's reply short and their next
    clear turn has not been judged yet (``reason: awaiting_next_turn``). ``reason``: superseded (held); for an undelivered one also dismissed (the user cancelled it) | answered_in_turn
    (asked again and answered at once by the search de-duplication). ``offer``: a one-line mention
    of a held result (stale_results.hint: offer), not the result itself."""

    TYPE: ClassVar[str] = "harness.notifications"
    instance_id: str
    notifications: list[Any]
    extra: Mapping[str, Any] | None = None


TRANSLATION_STATUSES = frozenset({"ok", "failed"})
TRANSLATE_TARGETS = frozenset({"zh"})


@_optional("text", "truncated", "ms", "model")
@dataclass(frozen=True, slots=True)
class ResponseTranslation(Event):
    """Display-only translation of one reply (servers with a ``translate`` config section only;
    internal architecture). ``status`` ok carries ``text``; failed carries none. May arrive before or after
    ``response.done`` and after the next turn has started."""

    TYPE: ClassVar[str] = "response.translation"
    instance_id: str
    response_id: str
    target: str
    status: str
    text: str | None = None
    truncated: bool | None = None
    ms: int | None = None
    model: str | None = None
    extra: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class ClientToolCall(Event):
    """Run one declared client tool (servers with client tools only; internal architecture). ``call_id`` is
    unique on the server; ``arguments`` passed the server's basic schema check (``harness.tools.check_arguments``);
    ``turn_id`` / ``response_id`` name the user turn and the reply the call belongs to. The server waits
    ``timeout_ms`` for the matching ``client_tool.result`` and treats the call as ``timeout`` after that."""

    TYPE: ClassVar[str] = "client_tool.call"
    instance_id: str
    call_id: str
    name: str
    arguments: Mapping[str, Any]
    turn_id: str
    response_id: str
    timeout_ms: int
    extra: Mapping[str, Any] | None = None


CLIENT_TOOL_CANCEL_REASONS = frozenset({"timeout", "reply_cancelled", "closing"})


@dataclass(frozen=True, slots=True)
class ClientToolCancel(Event):
    """Withdraw a ``client_tool.call`` that ended on the server's side before the client answered (protocol section
    4b): ``reason`` timeout (the server stopped waiting), reply_cancelled (the reply the call belonged to was
    cancelled, e.g. the user talked over it) or closing (the session is ending). The client closes a confirmation
    still open and does not run the tool; a tool already running finishes and its result is dropped by the server as
    late; a call already answered ignores it. Sent best effort."""

    TYPE: ClassVar[str] = "client_tool.cancel"
    instance_id: str
    call_id: str
    reason: str
    extra: Mapping[str, Any] | None = None


CLIENT_AGENTS_FEATURE = "client_agents"
CLIENT_AGENTS_VERSION = 1
CLIENT_AGENT_OPS = frozenset({"session_open", "session_resume", "prompt", "cancel", "permission_respond"})
CLIENT_AGENT_EVENT_TYPES = frozenset({
    "turn_started", "activity", "progress", "permission_request", "permission_resolved",
    "turn_complete", "turn_error", "session_closed",
})


@_optional("idempotency_key", "session_id", "cwd", "text", "replace", "job_ref", "request_id", "decision")
@dataclass(frozen=True, slots=True)
class ClientAgentCommand(Event):
    """Server -> Desktop async command for a desktop-hosted ACP agent (feature ``client_agents`` only)."""

    TYPE: ClassVar[str] = "client_agent.command"
    instance_id: str
    command_id: str
    op: str
    backend: str
    idempotency_key: str | None = None
    session_id: str | None = None
    cwd: str | None = None
    text: str | None = None
    replace: bool | None = None
    job_ref: str | None = None
    request_id: str | None = None
    decision: str | None = None
    extra: Mapping[str, Any] | None = None


@_optional("boot_id")
@dataclass(frozen=True, slots=True)
class ClientAgentHelloAck(Event):
    """Server -> Desktop acknowledgement for ``client_agent.hello`` carrying server's confirmed ``acked_seq``."""

    TYPE: ClassVar[str] = "client_agent.hello_ack"
    instance_id: str
    device_id: str
    acked_seq: int
    backends: list[str]
    boot_id: str | None = None
    extra: Mapping[str, Any] | None = None


ServerEvent = (SessionCreated | SpeechStarted | SpeechStopped | ResponseCreated | ResponseTextDelta
               | PlaybackCancel | ResponseDone | ConversationItemTranscript | ErrorEvent
               | HarnessTasks | HarnessPermissions | HarnessNotifications | ResponseTranslation | ClientToolCall
               | ClientToolCancel | ClientAgentCommand | ClientAgentHelloAck)

SERVER_EVENT_TYPES: dict[str, type] = {
    cls.TYPE: cls for cls in (SessionCreated, SpeechStarted, SpeechStopped, ResponseCreated,
                              ResponseTextDelta, PlaybackCancel, ResponseDone,
                              ConversationItemTranscript, ErrorEvent,
                              HarnessTasks, HarnessPermissions, HarnessNotifications, ResponseTranslation,
                              ClientToolCall, ClientToolCancel, ClientAgentCommand, ClientAgentHelloAck)
}


def _audio_formats(obj: Any) -> Mapping[str, Any]:
    a = _need_obj(obj, "audio")
    for side in ("input", "output"):
        s = _need_obj(_get(a, side, optional=False), f"audio.{side}")
        _int(s, "sample_rate", lo=1)
        if side == "output":
            for key in AUDIO_BUFFER_KEYS:   # optional playback-buffer advertisement
                _int(s, key, lo=0, hi=AUDIO_BUFFER_MAX_MS, optional=True)
    return dict(a)


def parse_server_event(obj: Any) -> ServerEvent:
    """Validate a server->client event (dict) and return its dataclass."""
    o = _need_obj(obj)
    t = _str(o, "type")
    cls = SERVER_EVENT_TYPES.get(t)  # type: ignore[arg-type]
    if cls is None:
        raise ProtocolError(f"unknown server event type {t!r}")
    inst = _str(o, "instance_id")
    if cls is SessionCreated:
        proto = _str(o, "protocol")
        if proto != PROTOCOL:
            raise ProtocolError(f"protocol {proto!r} != {PROTOCOL!r}")
        known = frozenset({"type", "session_id", "instance_id", "protocol", "audio"})
        return SessionCreated(_str(o, "session_id"), inst, proto,
                              _audio_formats(_get(o, "audio", optional=False)), _extra(o, known))
    if cls in (SpeechStarted, SpeechStopped):
        known = frozenset({"type", "instance_id", "input_revision", "at_sample"})
        return cls(inst, _int(o, "input_revision"), _int(o, "at_sample"), _extra(o, known))
    if cls is ResponseCreated:
        known = frozenset({"type", "instance_id", "response_id", "turn_id", "epoch",
                           "audio_handle"})
        return ResponseCreated(inst, _str(o, "response_id"), _str(o, "turn_id"),
                               _int(o, "epoch", hi=U16_MAX), _int(o, "audio_handle", hi=U32_MAX),
                               _extra(o, known))
    if cls is ResponseTextDelta:
        known = frozenset({"type", "instance_id", "response_id", "epoch", "text", "clause_index"})
        return ResponseTextDelta(inst, _str(o, "response_id"), _int(o, "epoch", hi=U16_MAX),
                                 _str(o, "text", allow_empty=True), _int(o, "clause_index"),
                                 _extra(o, known))
    if cls is PlaybackCancel:
        known = frozenset({"type", "instance_id", "cancel_id", "response_id", "cancelled_epoch",
                           "new_epoch"})
        old, new = _int(o, "cancelled_epoch", hi=U16_MAX), _int(o, "new_epoch", hi=U16_MAX)
        if new <= old:
            raise ProtocolError(f"new_epoch ({new}) must be greater than cancelled_epoch ({old})")
        return PlaybackCancel(inst, _str(o, "cancel_id"), _str(o, "response_id"), old, new,
                              _extra(o, known))
    if cls is ResponseDone:
        known = frozenset({"type", "instance_id", "response_id", "epoch", "status", "n_clauses"})
        return ResponseDone(inst, _str(o, "response_id"), _int(o, "epoch", hi=U16_MAX),
                            _enum(o, "status", RESPONSE_STATUSES), _int(o, "n_clauses"),
                            _extra(o, known))
    if cls is ConversationItemTranscript:
        known = frozenset({"type", "instance_id", "turn_id", "revision", "text", "status"})
        return ConversationItemTranscript(inst, _str(o, "turn_id"), _int(o, "revision"),
                                          _str(o, "text", allow_empty=True),
                                          _enum(o, "status", TRANSCRIPT_STATUSES), _extra(o, known))
    if cls is ResponseTranslation:
        known = frozenset({"type", "instance_id", "response_id", "target", "status", "text", "truncated", "ms", "model"})
        status = _enum(o, "status", TRANSLATION_STATUSES)
        text = _str(o, "text", optional=status != "ok", allow_empty=False)
        if status != "ok" and text is not None:
            raise ProtocolError("a failed translation carries no text")
        truncated = _bool(o, "truncated", optional=True)
        return ResponseTranslation(inst, _str(o, "response_id"), _enum(o, "target", TRANSLATE_TARGETS), status, text,
                                   truncated, _int(o, "ms", optional=True), _str(o, "model", optional=True, allow_empty=True),
                                   _extra(o, known))
    if cls in (HarnessTasks, HarnessPermissions, HarnessNotifications):
        key = {HarnessTasks: "tasks", HarnessPermissions: "pending", HarnessNotifications: "notifications"}[cls]
        v = _get(o, key, optional=False)
        if not isinstance(v, list):
            raise ProtocolError(f"{key} must be a list")
        return cls(inst, list(v), _extra(o, frozenset({"type", "instance_id", key})))
    if cls is ClientToolCall:
        known = frozenset({"type", "instance_id", "call_id", "name", "arguments", "turn_id", "response_id",
                           "timeout_ms"})
        args = _need_obj(_get(o, "arguments", optional=False), "arguments")
        return ClientToolCall(inst, _str(o, "call_id"), _str(o, "name"), dict(args),
                              _str(o, "turn_id", allow_empty=True), _str(o, "response_id", allow_empty=True),
                              _int(o, "timeout_ms", lo=1), _extra(o, known))
    if cls is ClientToolCancel:
        return ClientToolCancel(inst, _str(o, "call_id"), _enum(o, "reason", CLIENT_TOOL_CANCEL_REASONS),
                                _extra(o, frozenset({"type", "instance_id", "call_id", "reason"})))
    if cls is ClientAgentCommand:
        known = frozenset({"type", "instance_id", "command_id", "op", "backend", "idempotency_key", "session_id",
                           "cwd", "text", "replace", "job_ref", "request_id", "decision"})
        return ClientAgentCommand(
            inst,
            _str(o, "command_id"),
            _enum(o, "op", CLIENT_AGENT_OPS),
            _str(o, "backend"),
            idempotency_key=_str(o, "idempotency_key", optional=True),
            session_id=_str(o, "session_id", optional=True),
            cwd=_str(o, "cwd", optional=True, allow_empty=True),
            text=_str(o, "text", optional=True, allow_empty=True),
            replace=_bool(o, "replace", optional=True),
            job_ref=_str(o, "job_ref", optional=True),
            request_id=_str(o, "request_id", optional=True),
            decision=_str(o, "decision", optional=True),
            extra=_extra(o, known),
)
    if cls is ClientAgentHelloAck:
        known = frozenset({"type", "instance_id", "device_id", "acked_seq", "backends", "boot_id"})
        bs = _get(o, "backends", optional=False)
        if not isinstance(bs, list) or not all(isinstance(x, str) for x in bs):
            raise ProtocolError("client_agent.hello_ack backends must be a list of strings")
        return ClientAgentHelloAck(
            inst,
            _str(o, "device_id"),
            _int(o, "acked_seq"),
            list(bs),
            boot_id=_str(o, "boot_id", optional=True),
            extra=_extra(o, known),
)
    known = frozenset({"type", "instance_id", "code", "message", "response_id"})
    return ErrorEvent(inst, _str(o, "code"), _str(o, "message", allow_empty=True),
                      _str(o, "response_id", optional=True), _extra(o, known))


# --------------------------------------------------------------------------------------------
# Client -> server events
# --------------------------------------------------------------------------------------------

REPLY_LANGUAGES = frozenset({"ja", "zh", "en"})
INPUT_LANGUAGES = frozenset({"auto", "ja", "zh", "en"})


@_optional("persona", "audio", "aec", "ns", "agc", "resume", "reply_language", "input_language", "user_id",
           "brain", "persona_id", "translate", "client_tools", "tts_emotion")
@dataclass(frozen=True, slots=True)
class SessionUpdate(Event):
    """``audio.{input,output}.sample_rate`` are the *wire* rates the client will send / expects
    (16000 / 44100 in v0); the browser's actual device rate travels as
    ``audio.{input,output}.device_sample_rate``. ``aec/ns/agc`` are the constraint values the
    browser actually applied (``None`` = not reported). ``reply_language`` (ja | zh | en) selects
    the language the assistant answers in; ``input_language`` (auto | ja | zh) says what the user
    speaks (transcription and turn-taking rules). Unset keeps the server default for either.
    ``user_id`` (optional, at most 128 characters) names the user whose long-term memory the agent harness
    uses; the server sanitises it and ignores it when the harness is off.

    Desk servers (a ``brains`` / ``personas`` section in the pipeline config, internal architecture):
    ``brain`` selects the reply model from the next reply on (unknown id -> ``error {code: unknown_brain}``);
    ``persona_id`` selects a built-in persona card (unknown -> ``error {code: unknown_persona}``); a non-empty
    ``persona`` (at most 4000 characters are used) is a custom persona card that takes precedence over
    ``persona_id``, and ``persona: ""`` drops it. Servers without those sections ignore ``brain`` / ``persona_id``.

    ``translate: {enabled: bool}`` (optional ``target: "zh"``) turns the display-only reply translation on / off
    from the next reply on (internal architecture); servers without a ``translate`` section ignore it.

    ``client_tools: {version: 1, tools: [{name, description, parameters, timeout_s?}]}`` (servers whose
    ``session.created`` lists the ``client_tools`` feature; internal architecture) declares the tools the
    client runs on the user's computer, replacing the session's earlier declaration; ``tools: []`` or
    ``client_tools: null`` clears it (the parser turns ``null`` into ``{"version": 1, "tools": []}``). The value is
    kept as sent: :func:`validate_client_tools` checks it with the server's limits (``error {code:
    bad_client_tools}``, the session's tools unchanged); a server without the feature answers ``error {code:
    client_tools_disabled}`` once per session and ignores it."""

    TYPE: ClassVar[str] = "session.update"
    instance_id: str
    persona: str | None = None
    audio: Mapping[str, Any] | None = None
    aec: bool | None = None
    ns: bool | None = None
    agc: bool | None = None
    resume: Mapping[str, Any] | None = None
    reply_language: str | None = None
    input_language: str | None = None
    extra: Mapping[str, Any] | None = None
    user_id: str | None = None
    brain: str | None = None
    persona_id: str | None = None
    translate: Mapping[str, Any] | None = None
    client_tools: Any = None
    tts_emotion: bool | None = None


def _translate_update(obj: Any) -> Mapping[str, Any]:
    t = _need_obj(obj, "translate")
    unknown = set(t) - {"enabled", "target"}
    if unknown:
        raise ProtocolError(f"translate has unknown fields {sorted(unknown)}")
    _bool(t, "enabled")
    if t.get("target") is not None:
        _enum(t, "target", TRANSLATE_TARGETS)
    return dict(t)


# --------------------------------------------------------------------------------------------
# Client tools (internal architecture; the wire contract both sides implement)
# --------------------------------------------------------------------------------------------

CLIENT_TOOLS_FEATURE = "client_tools"
CLIENT_TOOLS_VERSION = 1
CLIENT_TOOL_DESCRIPTION_MAX = 600            # characters
CLIENT_TOOL_PARAMETERS_MAX_BYTES = 4096      # UTF-8 bytes of the compact JSON serialisation
CLIENT_TOOL_TIMEOUT_MIN_S = 1
CLIENT_TOOL_TIMEOUT_MAX_S = 60
CLIENT_TOOL_NAME_TAIL = "[a-z0-9_]{1,48}"    # after the server's name prefix (``desktop_``)


class ClientToolsError(ProtocolError):
    """A ``session.update.client_tools`` declaration the server refuses (``error {code: bad_client_tools}``)."""


@dataclass(frozen=True, slots=True)
class ClientToolSpec:
    """One validated client tool. ``timeout_s`` None = the server's ``client_tools.timeout_s``."""

    name: str
    description: str
    parameters: Mapping[str, Any]
    timeout_s: float | None = None


def _client_tools_raw(o: Mapping[str, Any]) -> Any:
    """``session.update.client_tools`` as sent (validated later with the server's limits); absent -> None, ``null``
    -> an empty declaration (clear the session's client tools)."""
    if "client_tools" not in o:
        return None
    v = o["client_tools"]
    return {"version": CLIENT_TOOLS_VERSION, "tools": []} if v is None else v


def _json_bytes(v: Any) -> int:
    return len(json.dumps(v, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def validate_client_tools(obj: Any, *, max_tools: int = 24, name_prefix: str = "desktop_",
                          reserved: frozenset[str] | set[str] = frozenset(),
                          name_pattern: str | None = None,
                          max_description_chars: int = CLIENT_TOOL_DESCRIPTION_MAX,
                          max_parameters_bytes: int = CLIENT_TOOL_PARAMETERS_MAX_BYTES,
                          strict_property_types: bool = True) -> list[ClientToolSpec]:
    """Check a ``session.update.client_tools`` value against the contract and the server's limits and return the
    tools in the order sent; raise :class:`ClientToolsError` with the first problem found.

    ``name_pattern`` (None by default) is a full-name regex that replaces the prefix rule so external/benchmark
    tool names reach the brain unchanged."""
    if not isinstance(obj, Mapping):
        raise ClientToolsError(f"client_tools must be a JSON object or null, got {type(obj).__name__}")
    ver = obj.get("version")
    if isinstance(ver, bool) or ver != CLIENT_TOOLS_VERSION:
        raise ClientToolsError(f"client_tools.version must be {CLIENT_TOOLS_VERSION}, got {ver!r}")
    tools = obj.get("tools")
    if not isinstance(tools, list):
        raise ClientToolsError("client_tools.tools must be a list")
    if len(tools) > max_tools:
        raise ClientToolsError(f"client_tools.tools has {len(tools)} tools; at most {max_tools} are allowed")
    name_rule = name_pattern if name_pattern is not None else "^" + name_prefix + CLIENT_TOOL_NAME_TAIL + "$"
    name_re = re.compile(name_pattern if name_pattern is not None
                         else "^" + re.escape(name_prefix) + CLIENT_TOOL_NAME_TAIL + "$")
    out: list[ClientToolSpec] = []
    seen: set[str] = set()
    for i, t in enumerate(tools):
        where = f"client_tools.tools[{i}]"
        if not isinstance(t, Mapping):
            raise ClientToolsError(f"{where} must be an object")
        name = t.get("name")
        if not isinstance(name, str) or not name_re.match(name):
            raise ClientToolsError(f"{where}.name must match {name_rule}, got {name!r}")
        where = f"client tool {name!r}"
        if name in seen:
            raise ClientToolsError(f"{where} is declared twice")
        if name in reserved:
            raise ClientToolsError(f"{where} has the name of a server tool")
        seen.add(name)
        desc = t.get("description")
        if not isinstance(desc, str):
            raise ClientToolsError(f"{where}: description must be a string")
        if len(desc) > max_description_chars:
            raise ClientToolsError(f"{where}: description is {len(desc)} characters; at most "
                                   f"{max_description_chars} are allowed")
        params = t.get("parameters")
        if not isinstance(params, Mapping) or params.get("type") != "object":
            raise ClientToolsError(f"{where}: parameters must be a JSON Schema object ({{\"type\": \"object\", ...}})")
        props = params.get("properties")
        if props is not None and not (isinstance(props, Mapping) and all(isinstance(v, Mapping) for v in props.values())):
            raise ClientToolsError(f"{where}: parameters.properties must be an object of schemas")
        if strict_property_types:
            for pname, pspec in (props or {}).items():
                # the keywords the server's argument check reads (harness.tools.check_arguments) must have its shapes
                ptype, penum, pmin = pspec.get("type"), pspec.get("enum"), pspec.get("minLength")
                if (ptype is not None and not isinstance(ptype, str)) or (penum is not None and not isinstance(penum, list)) \
                        or (pmin is not None and (isinstance(pmin, bool) or not isinstance(pmin, int) or pmin < 0)):
                    raise ClientToolsError(f"{where}: parameters.properties.{pname}: type must be a string, enum a list and "
                                           f"minLength a non-negative integer")
        req = params.get("required")
        if req is not None and not (isinstance(req, list) and all(isinstance(r, str) for r in req)):
            raise ClientToolsError(f"{where}: parameters.required must be a list of strings")
        try:
            size = _json_bytes(params)
        except (TypeError, ValueError) as e:
            raise ClientToolsError(f"{where}: parameters are not JSON: {e}") from e
        if size > max_parameters_bytes:
            raise ClientToolsError(f"{where}: parameters are {size} bytes serialised; at most "
                                   f"{max_parameters_bytes} are allowed")
        tmo = t.get("timeout_s")
        if tmo is not None:
            if isinstance(tmo, bool) or not isinstance(tmo, (int, float)) or not math.isfinite(tmo) \
                    or not CLIENT_TOOL_TIMEOUT_MIN_S <= tmo <= CLIENT_TOOL_TIMEOUT_MAX_S:
                raise ClientToolsError(f"{where}: timeout_s must be a number from {CLIENT_TOOL_TIMEOUT_MIN_S} to "
                                       f"{CLIENT_TOOL_TIMEOUT_MAX_S}, got {tmo!r}")
            tmo = float(tmo)
        out.append(ClientToolSpec(name, desc, json.loads(json.dumps(params)), tmo))
    return out


@_optional("response_id")
@dataclass(frozen=True, slots=True)
class ResponseCancel(Event):
    TYPE: ClassVar[str] = "response.cancel"
    instance_id: str
    response_id: str | None = None
    extra: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class PlaybackAck(Event):
    """``rendered_samples`` counts *source* (``sample_rate``) samples actually rendered by the
    playback worklet for ``response_id``; ``epoch`` is that response's epoch (not the client's
    current epoch, which differs after a cancel)."""

    TYPE: ClassVar[str] = "playback.ack"
    instance_id: str
    response_id: str
    epoch: int
    ack_seq: int
    rendered_samples: int
    sample_rate: int
    client_audio_time: float
    final: bool
    reason: str
    extra: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class PlaybackEnded(Event):
    TYPE: ClassVar[str] = "playback.ended"
    instance_id: str
    response_id: str
    epoch: int
    rendered_samples: int
    extra: Mapping[str, Any] | None = None


PERMISSION_DECISIONS = frozenset({"allow", "deny"})


@dataclass(frozen=True, slots=True)
class TaskStop(Event):
    """Stop one background task of the harness panel (no effect when the harness is off)."""

    TYPE: ClassVar[str] = "task.stop"
    instance_id: str
    task_id: str
    extra: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class PermissionRespond(Event):
    """A person's one-time answer to one pending permission request (allow | deny). There is no
    "always allow"."""

    TYPE: ClassVar[str] = "permission.respond"
    instance_id: str
    request_id: str
    decision: str
    extra: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class TurnAnswer(Event):
    """Answer an utterance the addressee gate did not answer (``turn.not_addressed``, controller.addressee); no
    effect when the gate is off or the turn is no longer kept."""

    TYPE: ClassVar[str] = "turn.answer"
    instance_id: str
    turn_id: str
    extra: Mapping[str, Any] | None = None



CLIENT_TOOL_STATUSES = frozenset({"ok", "error", "denied", "timeout", "unavailable"})


@dataclass(frozen=True, slots=True)
class ClientToolResult(Event):
    """The client's answer to one ``client_tool.call``. ``status``: ok | error | denied (the user declined, or the
    tool's local policy is off) | timeout (the client's own confirmation timed out) | unavailable (this computer
    cannot do it). ``data`` is a JSON object (``null`` = none); ``error`` a short text or ``null``. A result for an
    unknown or finished ``call_id`` is logged and ignored by the server (no error event)."""

    TYPE: ClassVar[str] = "client_tool.result"
    instance_id: str
    call_id: str
    status: str
    data: Mapping[str, Any] | None = None
    error: str | None = None
    extra: Mapping[str, Any] | None = None


@_optional("active_sessions", "last_event_seq", "boot_id")
@dataclass(frozen=True, slots=True)
class ClientAgentHello(Event):
    """Desktop -> Server declaration of local ACP backends and reconnect state (feature ``client_agents``)."""

    TYPE: ClassVar[str] = "client_agent.hello"
    instance_id: str
    device_id: str
    backends: list[Mapping[str, Any]]
    active_sessions: list[Mapping[str, Any]] | None = None
    last_event_seq: int | None = None
    boot_id: str | None = None
    extra: Mapping[str, Any] | None = None


@_optional("session_id", "job_ref", "cwd", "note", "error")
@dataclass(frozen=True, slots=True)
class ClientAgentReceipt(Event):
    """Desktop -> Server acknowledgement for one ``client_agent.command``."""

    TYPE: ClassVar[str] = "client_agent.receipt"
    instance_id: str
    command_id: str
    backend: str
    status: str
    session_id: str | None = None
    job_ref: str | None = None
    cwd: str | None = None
    note: str | None = None
    error: str | None = None
    extra: Mapping[str, Any] | None = None


@_optional("session_id", "job_ref", "payload")
@dataclass(frozen=True, slots=True)
class ClientAgentEvent(Event):
    """Desktop -> Server asynchronous ACP agent lifecycle/activity/permission/completion event."""

    TYPE: ClassVar[str] = "client_agent.event"
    instance_id: str
    seq: int
    backend: str
    event_type: str
    session_id: str | None = None
    job_ref: str | None = None
    payload: Mapping[str, Any] | None = None
    extra: Mapping[str, Any] | None = None


ClientEvent = (SessionUpdate | ResponseCancel | PlaybackAck | PlaybackEnded | TaskStop | PermissionRespond
               | TurnAnswer | ClientToolResult | ClientAgentHello | ClientAgentReceipt | ClientAgentEvent)

CLIENT_EVENT_TYPES: dict[str, type] = {
    cls.TYPE: cls for cls in (SessionUpdate, ResponseCancel, PlaybackAck, PlaybackEnded, TaskStop, PermissionRespond,
                              TurnAnswer, ClientToolResult, ClientAgentHello, ClientAgentReceipt, ClientAgentEvent)
}


def _session_update_audio(obj: Any) -> Mapping[str, Any]:
    a = _need_obj(obj, "audio")
    for side in ("input", "output"):
        s = _get(a, side, optional=True)
        if s is None:
            continue
        s = _need_obj(s, f"audio.{side}")
        _int(s, "sample_rate", lo=1)
        _int(s, "device_sample_rate", lo=1, optional=True)
        if side == "input":
            _int(s, "frame_ms", lo=1, optional=True)
    return dict(a)


def _resume(obj: Any) -> Mapping[str, Any]:
    r = _need_obj(obj, "resume")
    _str(r, "instance_id")
    _int(r, "last_epoch", hi=U16_MAX)
    _str(r, "last_response_id")
    _int(r, "rendered_samples")
    return dict(r)


def parse_client_event(obj: Any) -> ClientEvent:
    """Validate a client->server JSON event (already decoded) and return its dataclass.

    Raises :class:`ProtocolError` for a non-object, an unknown ``type``, a missing or mistyped
    field, an out-of-range integer, a bad enum value, or a ``final``/``reason`` mismatch.
    """
    o = _need_obj(obj)
    t = _str(o, "type")
    cls = CLIENT_EVENT_TYPES.get(t)  # type: ignore[arg-type]
    if cls is None:
        raise ProtocolError(f"unknown client event type {t!r}")
    inst = _str(o, "instance_id")
    if cls is SessionUpdate:
        known = frozenset({"type", "instance_id", "persona", "audio", "aec", "ns", "agc", "resume", "reply_language",
                           "input_language", "user_id", "brain", "persona_id", "translate", "client_tools",
                           "tts_emotion"})
        audio = _get(o, "audio", optional=True)
        resume = _get(o, "resume", optional=True)
        lang = _str(o, "reply_language", optional=True)
        if lang is not None and lang not in REPLY_LANGUAGES:
            raise ProtocolError(f"reply_language must be one of {sorted(REPLY_LANGUAGES)}, got {lang!r}")
        uid = _str(o, "user_id", optional=True, allow_empty=True)
        if uid is not None and len(uid) > 128:
            raise ProtocolError("user_id is longer than 128 characters")
        in_lang = _str(o, "input_language", optional=True)
        if in_lang is not None and in_lang not in INPUT_LANGUAGES:
            raise ProtocolError(f"input_language must be one of {sorted(INPUT_LANGUAGES)}, got {in_lang!r}")
        return SessionUpdate(
            inst, _str(o, "persona", optional=True, allow_empty=True),
            _session_update_audio(audio) if audio is not None else None,
            _bool(o, "aec", optional=True), _bool(o, "ns", optional=True),
            _bool(o, "agc", optional=True),
            _resume(resume) if resume is not None else None, lang, in_lang, _extra(o, known), user_id=uid,
            brain=_str(o, "brain", optional=True), persona_id=_str(o, "persona_id", optional=True),
            translate=_translate_update(o["translate"]) if o.get("translate") is not None else None,
            client_tools=_client_tools_raw(o),
            tts_emotion=_bool(o, "tts_emotion", optional=True))
    if cls is ClientToolResult:
        known = frozenset({"type", "instance_id", "call_id", "status", "data", "error"})
        data = _get(o, "data", optional=True)
        return ClientToolResult(inst, _str(o, "call_id"), _enum(o, "status", CLIENT_TOOL_STATUSES),
                                dict(_need_obj(data, "data")) if data is not None else None,
                                _str(o, "error", optional=True, allow_empty=True), _extra(o, known))
    if cls is ClientAgentHello:
        known = frozenset({"type", "instance_id", "device_id", "backends", "active_sessions", "last_event_seq", "boot_id"})
        bs = _get(o, "backends", optional=False)
        if not isinstance(bs, list) or not all(isinstance(x, Mapping) for x in bs):
            raise ProtocolError("client_agent.hello backends must be a list of objects")
        act = _get(o, "active_sessions", optional=True)
        if act is not None and (not isinstance(act, list) or not all(isinstance(x, Mapping) for x in act)):
            raise ProtocolError("client_agent.hello active_sessions must be a list of objects")
        return ClientAgentHello(
            inst,
            _str(o, "device_id"),
            [dict(x) for x in bs],
            [dict(x) for x in act] if act is not None else None,
            _int(o, "last_event_seq", optional=True),
            boot_id=_str(o, "boot_id", optional=True),
            extra=_extra(o, known),
)
    if cls is ClientAgentReceipt:
        known = frozenset({"type", "instance_id", "command_id", "backend", "status", "session_id", "job_ref",
                           "cwd", "note", "error"})
        return ClientAgentReceipt(
            inst,
            _str(o, "command_id"),
            _str(o, "backend"),
            _str(o, "status"),
            session_id=_str(o, "session_id", optional=True),
            job_ref=_str(o, "job_ref", optional=True),
            cwd=_str(o, "cwd", optional=True, allow_empty=True),
            note=_str(o, "note", optional=True, allow_empty=True),
            error=_str(o, "error", optional=True, allow_empty=True),
            extra=_extra(o, known),
)
    if cls is ClientAgentEvent:
        known = frozenset({"type", "instance_id", "seq", "backend", "event_type", "session_id", "job_ref", "payload"})
        payload = _get(o, "payload", optional=True)
        return ClientAgentEvent(
            inst,
            _int(o, "seq"),
            _str(o, "backend"),
            _enum(o, "event_type", CLIENT_AGENT_EVENT_TYPES),
            session_id=_str(o, "session_id", optional=True),
            job_ref=_str(o, "job_ref", optional=True),
            payload=dict(_need_obj(payload, "payload")) if payload is not None else None,
            extra=_extra(o, known),
)
    if cls is ResponseCancel:
        known = frozenset({"type", "instance_id", "response_id"})
        return ResponseCancel(inst, _str(o, "response_id", optional=True), _extra(o, known))
    if cls is PlaybackAck:
        known = frozenset({"type", "instance_id", "response_id", "epoch", "ack_seq",
                           "rendered_samples", "sample_rate", "client_audio_time", "final",
                           "reason"})
        final = _bool(o, "final")
        reason = _enum(o, "reason", ACK_REASONS)
        if final == (reason == "progress"):
            raise ProtocolError(f"final={final} is inconsistent with reason={reason!r}")
        return PlaybackAck(inst, _str(o, "response_id"), _int(o, "epoch", hi=U16_MAX),
                           _int(o, "ack_seq"), _int(o, "rendered_samples"),
                           _int(o, "sample_rate", lo=1), _num(o, "client_audio_time"),
                           final, reason, _extra(o, known))
    if cls is TaskStop:
        return TaskStop(inst, _str(o, "task_id"), _extra(o, frozenset({"type", "instance_id", "task_id"})))
    if cls is TurnAnswer:
        return TurnAnswer(inst, _str(o, "turn_id"), _extra(o, frozenset({"type", "instance_id", "turn_id"})))
    if cls is PermissionRespond:
        return PermissionRespond(inst, _str(o, "request_id"), _enum(o, "decision", PERMISSION_DECISIONS),
                                 _extra(o, frozenset({"type", "instance_id", "request_id", "decision"})))
    known = frozenset({"type", "instance_id", "response_id", "epoch", "rendered_samples"})
    return PlaybackEnded(inst, _str(o, "response_id"), _int(o, "epoch", hi=U16_MAX),
                         _int(o, "rendered_samples"), _extra(o, known))


# --------------------------------------------------------------------------------------------
# Text-frame helpers
# --------------------------------------------------------------------------------------------

def parse_event(obj: Any) -> ServerEvent | ClientEvent:
    """Parse an event of either direction (dispatch on ``type``)."""
    o = _need_obj(obj)
    t = _str(o, "type")
    if t in CLIENT_EVENT_TYPES:
        return parse_client_event(o)
    if t in SERVER_EVENT_TYPES:
        return parse_server_event(o)
    raise ProtocolError(f"unknown event type {t!r}")


def _loads(text: str | bytes) -> Any:
    try:
        return json.loads(text)
    except (ValueError, TypeError, UnicodeDecodeError) as e:
        raise ProtocolError(f"invalid JSON text frame: {e}") from e


def decode_client_text(text: str | bytes) -> ClientEvent:
    """JSON text frame from the browser -> validated client event."""
    return parse_client_event(_loads(text))


def decode_server_text(text: str | bytes) -> ServerEvent:
    """JSON text frame from the server -> validated server event (for Python test clients)."""
    return parse_server_event(_loads(text))


def encode_event(ev: Event) -> str:
    return ev.to_json()


__all__ = [
    "PROTOCOL", "UPLINK_RATE", "UPLINK_FRAME_MS", "UPLINK_FRAME_SAMPLES", "DOWNLINK_RATE",
    "DOWNLINK_FORMAT", "KIND_UPLINK", "KIND_DOWNLINK", "ACK_INTERVAL_MS", "CANCEL_FADE_MS",
    "FINAL_ACK_TIMEOUT_S", "ACK_REASONS", "RESPONSE_STATUSES", "TRANSCRIPT_STATUSES",
    "AUDIO_HEADER_SIZE", "ProtocolError", "AudioHeader", "pack_audio_header",
    "unpack_audio_header", "pack_audio_frame", "unpack_audio_frame", "default_audio_formats",
    "audio_formats", "AUDIO_BUFFER_KEYS", "AUDIO_BUFFER_MAX_MS",
    "Event", "SessionCreated", "SpeechStarted", "SpeechStopped", "ResponseCreated",
    "ResponseTextDelta", "PlaybackCancel", "ResponseDone", "ConversationItemTranscript",
    "ErrorEvent", "ServerEvent", "SERVER_EVENT_TYPES", "parse_server_event", "SessionUpdate",
    "ResponseCancel", "PlaybackAck", "PlaybackEnded", "ClientEvent", "CLIENT_EVENT_TYPES",
    "HarnessTasks", "HarnessPermissions", "HarnessNotifications", "TaskStop", "PermissionRespond", "TurnAnswer",
    "ResponseTranslation", "TRANSLATION_STATUSES", "TRANSLATE_TARGETS",
    "PERMISSION_DECISIONS",
    "ClientToolCall", "ClientToolCancel", "ClientToolResult", "ClientToolSpec", "ClientToolsError",
    "CLIENT_TOOL_STATUSES", "CLIENT_TOOL_CANCEL_REASONS",
    "CLIENT_TOOLS_FEATURE", "CLIENT_TOOLS_VERSION", "validate_client_tools",
    "CLIENT_AGENTS_FEATURE", "CLIENT_AGENTS_VERSION", "CLIENT_AGENT_OPS", "CLIENT_AGENT_EVENT_TYPES",
    "ClientAgentCommand", "ClientAgentHelloAck", "ClientAgentHello", "ClientAgentReceipt", "ClientAgentEvent",
    "parse_client_event", "parse_event", "decode_client_text", "decode_server_text",
    "encode_event",
]
