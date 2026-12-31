"""FastAPI + WebSocket server: one DuplexController per WebSocket session, speaking alicization.v0.

Routes
  GET  /            -> web/index.html (static client)
  GET  /health      -> {"ok": true, "instance_id": ..., "sessions": n, "version": "V16" | null, "commit": ... | null,
                     "updated_at": "2026-11-18T18:05:12Z" | null,
                     "event_loop_lag_ms": {"p50", "p99", "max" (last 60 s), "lifetime_max", ...}}
  GET  /info        -> page facts (pipeline, voice, languages, protocol, version, commit, updated_at)
  GET  /api/info    -> the same plus ``features`` (["client_tools"] when this server runs client tools)
  WS   /ws          -> protocol session (JSON text frames + 20-byte-header binary audio frames)
"""

from __future__ import annotations

import asyncio
import bisect
import contextlib
import gzip
import hashlib
import hmac
import json
import logging
import math
import os
import re
import sys
import time
import uuid
import weakref
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Form, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles

from alicization.config import controller_config_from, load_pipeline_config
from alicization.brain.style_director import build_director
from alicization.core.canvas_hooks import CANVAS_CLIENT_EVENTS
from alicization.core.controller import DuplexController
from alicization.harness.prompting import PersonaCatalog
from alicization.serving import access as A
from alicization.serving import protocol as P
from alicization.serving import version as V
from alicization.serving.admin import (
    ApiError,
    enforce_allowed_host,
    enforce_same_origin,
    enforce_same_origin_headers,
    error_response,
    install_admin_routes,
)
from alicization.serving.brains import BrainRegistry
from alicization.serving.desk import DeskSession
from alicization.serving.static import web_dir
from alicization.serving.translate import TranslatingSink, build_translator
from alicization.serving.voices import VoiceCatalog
from alicization.tts.client import TtsClient
from alicization.turn.silero import SileroVAD, VadConfig, build_vad, silero_session
from alicization.turn.smart_turn import SmartTurn
from alicization.turn.textclf import TextClassifier
from alicization.understand.client import UnderstandClient

log = logging.getLogger("serving")

DEFAULT_SMART_TURN_REPO = "pipecat-ai/smart-turn-v3"
DEFAULT_SMART_TURN_FILE = "smart-turn-v3.2-cpu.onnx"
DEFAULT_SILERO_VAD_REPO = "istupakov/silero-vad-onnx"
DEFAULT_SILERO_VAD_FILE = "silero_vad.onnx"


def resolve_onnx_model(env_var: str, repo_id: str, filename: str) -> str:
    """Return ``os.environ[env_var]`` when set; otherwise download/reuse ``filename`` from Hugging Face."""
    val = (os.environ.get(env_var) or "").strip()
    if val:
        return val
    from huggingface_hub import hf_hub_download

    log.info("fetching %s/%s from Hugging Face (set %s to use a local file)", repo_id, filename, env_var)
    return hf_hub_download(repo_id=repo_id, filename=filename)

PROTOCOL_EVENT_BUILDERS = {
    "input_audio_buffer.speech_started": lambda iid, e: P.SpeechStarted(iid, e["input_revision"], e["at_sample"], extra=_extra(e, "input_revision", "at_sample")),
    "input_audio_buffer.speech_stopped": lambda iid, e: P.SpeechStopped(iid, e["input_revision"], e["at_sample"], extra=_extra(e, "input_revision", "at_sample")),
    "response.created": lambda iid, e: P.ResponseCreated(iid, e["response_id"], e["turn_id"], e["epoch"], e["audio_handle"], extra=_extra(e, "response_id", "turn_id", "epoch", "audio_handle")),
    "response.text.delta": lambda iid, e: P.ResponseTextDelta(iid, e["response_id"], e["epoch"], e["text"], e["clause_index"], extra=_extra(e, "response_id", "epoch", "text", "clause_index")),
    "playback.cancel": lambda iid, e: P.PlaybackCancel(iid, e["cancel_id"], e["response_id"], e["cancelled_epoch"], e["new_epoch"], extra=_extra(e, "cancel_id", "response_id", "cancelled_epoch", "new_epoch")),
    "response.done": lambda iid, e: P.ResponseDone(iid, e["response_id"], e["epoch"], e["status"], e["n_clauses"], extra=_extra(e, "response_id", "epoch", "status", "n_clauses")),
    "conversation.item.transcript": lambda iid, e: P.ConversationItemTranscript(iid, e["turn_id"], e.get("revision", 0), e.get("text", ""), e.get("status", "done"), extra=_extra(e, "turn_id", "revision", "text", "status")),
    "error": lambda iid, e: P.ErrorEvent(iid, e.get("code", "error"), e.get("message", ""), e.get("response_id"), extra=_extra(e, "code", "message", "response_id")),
    # agent harness panel (only emitted when controller.harness.enabled)
    "harness.tasks": lambda iid, e: P.HarnessTasks(iid, e["tasks"], extra=_extra(e, "tasks")),
    "harness.permissions": lambda iid, e: P.HarnessPermissions(iid, e["pending"], extra=_extra(e, "pending")),
    "harness.notifications": lambda iid, e: P.HarnessNotifications(iid, e["notifications"], extra=_extra(e, "notifications")),
    # display-only reply translation (only emitted when the config has a translate section)
    "response.translation": lambda iid, e: P.ResponseTranslation(iid, e["response_id"], e["target"], e["status"], e.get("text"), e.get("truncated"), e.get("ms"), e.get("model"), extra=_extra(e, "response_id", "target", "status", "text", "truncated", "ms", "model")),
    # a client tool to run on the user's computer (only with controller.harness.client_tools.enabled)
    "client_tool.call": lambda iid, e: P.ClientToolCall(iid, e["call_id"], e["name"], e["arguments"], e["turn_id"], e["response_id"], e["timeout_ms"], extra=_extra(e, "call_id", "name", "arguments", "turn_id", "response_id", "timeout_ms")),
    "client_tool.cancel": lambda iid, e: P.ClientToolCancel(iid, e["call_id"], e["reason"], extra=_extra(e, "call_id", "reason")),
    # desktop-hosted ACP agent commands (only with controller.harness.client_agents.enabled)
    "client_agent.command": lambda iid, e: P.ClientAgentCommand(
        iid, e["command_id"], e["op"], e["backend"],
        idempotency_key=e.get("idempotency_key"), session_id=e.get("agent_session_id"), cwd=e.get("cwd"),
        text=e.get("text"), replace=e.get("replace"), job_ref=e.get("job_ref"),
        request_id=e.get("request_id"), decision=e.get("decision"),
        extra=_extra(e, "command_id", "op", "backend", "idempotency_key", "agent_session_id", "cwd",
                     "text", "replace", "job_ref", "request_id", "decision"),
),
    "client_agent.hello_ack": lambda iid, e: P.ClientAgentHelloAck(
        iid, e["device_id"], int(e.get("acked_seq") or 0), list(e.get("backends") or []),
        boot_id=e.get("boot_id"),
        extra=_extra(e, "device_id", "acked_seq", "backends", "boot_id"),
),
}
_SKIP_EXTRA = {"type", "session_id", "instance_id"}


def _extra(e: dict[str, Any], *used: str) -> dict[str, Any] | None:
    ex = {k: v for k, v in e.items() if k not in used and k not in _SKIP_EXTRA}
    # the client reads optional diagnostics: server monotonic time and state lights
    if "t" in ex:
        ex["t_server"] = ex.pop("t")
    return ex or None


class WebSocketSink:
    """OutputSink adapter: controller events -> protocol JSON / binary frames."""

    def __init__(self, ws: WebSocket, instance_id: str):
        self.ws = ws
        self.instance_id = instance_id
        self.sent_frames = 0
        self._lock = asyncio.Lock()

    async def send_event(self, event: dict[str, Any]) -> None:
        typ = event["type"]
        builder = PROTOCOL_EVENT_BUILDERS.get(typ)
        if builder is not None:
            try:
                payload = builder(self.instance_id, event).to_json()
            except Exception as e:  # noqa: BLE001 - never let a diagnostic kill the session
                log.warning("event build failed for %s: %s", typ, e)
                payload = json.dumps({**event, "instance_id": self.instance_id}, ensure_ascii=False, default=str)
        else:
            # diagnostic (non-protocol) event; the client logs it and ignores otherwise
            d = {k: v for k, v in event.items() if k != "session_id"}
            d["instance_id"] = self.instance_id
            if "t" in d:
                d["t_server"] = d.pop("t")
            payload = json.dumps(d, ensure_ascii=False, default=str)
        async with self._lock:
            await self.ws.send_text(payload)

    async def send_audio(self, epoch: int, audio_handle: int, seq: int, start_sample: int, pcm16: bytes) -> None:
        hdr = P.AudioHeader(P.KIND_DOWNLINK, epoch & 0xFFFF, audio_handle, seq, start_sample, len(pcm16) // 2)
        frame = P.pack_audio_frame(hdr, pcm16)
        async with self._lock:
            await self.ws.send_bytes(frame)
        self.sent_frames += 1


# ---------------------------------------------------------------------------------------------- event-loop lag
LOOP_LAG_INTERVAL_S = 0.05      # drift sampler period
LOOP_LAG_WINDOW_S = 60.0        # sliding window of /health event_loop_lag_ms
# per-session histogram bucket upper edges (ms): factor 2**0.25 from 0.05 ms to ~90 s
_LAG_EDGES: tuple[float, ...] = tuple(0.05 * 2 ** (i / 4) for i in range(84))


def _nearest_rank(sorted_vals: list[float], q: float) -> float:
    return sorted_vals[min(len(sorted_vals) - 1, max(0, math.ceil(q * len(sorted_vals)) - 1))]


class _LagSpan:
    """Loop drift seen while one session was open (bounded: a histogram, not the samples)."""

    __slots__ = ("__weakref__", "hist", "max_ms", "n", "opened", "over_50ms", "total_ms")

    def __init__(self, opened: dict[str, Any]):
        self.opened = opened
        self.n = 0
        self.total_ms = 0.0
        self.max_ms = 0.0
        self.over_50ms = 0
        self.hist = [0] * (len(_LAG_EDGES) + 1)

    def add(self, drift_ms: float) -> None:
        self.n += 1
        self.total_ms += drift_ms
        self.max_ms = max(self.max_ms, drift_ms)
        if drift_ms > 50.0:
            self.over_50ms += 1
        self.hist[bisect.bisect_left(_LAG_EDGES, drift_ms)] += 1

    def _quantile(self, q: float) -> float:
        # upper edge of the bucket that holds the q-quantile: at most ~19 % above the exact value, never above max
        rank, c = max(1, math.ceil(q * self.n)), 0
        for i, k in enumerate(self.hist):
            c += k
            if c >= rank:
                return round(min(_LAG_EDGES[i], self.max_ms) if i < len(_LAG_EDGES) else self.max_ms, 3)
        return round(self.max_ms, 3)

    def stats(self) -> dict[str, Any]:
        if not self.n:
            return {"n": 0, "mean": None, "p50": None, "p99": None, "max": None, "over_50ms": 0}
        return {"n": self.n, "mean": round(self.total_ms / self.n, 3), "p50": self._quantile(0.5),
                "p99": self._quantile(0.99), "max": round(self.max_ms, 3), "over_50ms": self.over_50ms}


class LoopLagMonitor:
    """Event-loop drift sampler, one app task: ``await asyncio.sleep(interval)`` in a loop, drift = how much later
    than requested the loop resumed it (ms). Any stall of the shared loop shows up here whoever caused it (a
    synchronous model load at session open, a GIL-holding worker thread, a large json.dumps); a stall of S ms
    reads as at least S - interval. This is unlike ``DuplexController.turn_telemetry()``'s lag, which is measured
    inside ``push_uplink`` and only sees the uplink handler's own synchronous time.

    Keeps the samples of the last ``window_s`` (``snapshot()``: /health ``event_loop_lag_ms``), the lifetime max,
    and per-session spans (``open_span`` / ``close_span``: what a session saw while it was open)."""

    def __init__(self, interval_s: float | None = None, window_s: float | None = None, clock: Any = time.perf_counter):
        self.interval_s = float(LOOP_LAG_INTERVAL_S if interval_s is None else interval_s)
        self.window_s = float(LOOP_LAG_WINDOW_S if window_s is None else window_s)
        self.clock = clock
        self.samples_total = 0
        self.lifetime_max_ms = 0.0
        self._win: deque[tuple[float, float]] = deque()
        # weak: a span whose handler died before close_span (an exception in the close path) is dropped with it
        self._spans: weakref.WeakSet[_LagSpan] = weakref.WeakSet()
        self._task: asyncio.Task[None] | None = None

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def start(self) -> None:
        if not self.running:
            self._task = asyncio.get_running_loop().create_task(self._run(), name="loop-lag-sampler")

    async def stop(self) -> None:
        t, self._task = self._task, None
        if t is not None:
            t.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t

    async def _run(self) -> None:
        iv = self.interval_s
        while True:
            t0 = self.clock()
            await asyncio.sleep(iv)
            t1 = self.clock()
            self.record(max(0.0, (t1 - t0 - iv) * 1000.0), t1)

    def record(self, drift_ms: float, now: float | None = None) -> None:
        now = self.clock() if now is None else now
        self.samples_total += 1
        self.lifetime_max_ms = max(self.lifetime_max_ms, drift_ms)
        self._win.append((now, drift_ms))
        self._trim(now)
        for sp in self._spans:
            sp.add(drift_ms)

    def _trim(self, now: float) -> None:
        cut = now - self.window_s
        while self._win and self._win[0][0] < cut:
            self._win.popleft()

    def snapshot(self) -> dict[str, Any]:
        """Sliding-window p50 / p99 / max (exact, ms; None before the first sample) and the lifetime max."""
        self._trim(self.clock())
        vals = sorted(d for _, d in self._win)
        out: dict[str, Any] = {"interval_ms": round(self.interval_s * 1000.0, 3), "window_s": self.window_s,
                               "n": len(vals), "p50": None, "p99": None, "max": None,
                               "lifetime_max": round(self.lifetime_max_ms, 3), "samples_total": self.samples_total,
                               "running": self.running}
        if vals:
            out.update(p50=round(_nearest_rank(vals, 0.5), 3), p99=round(_nearest_rank(vals, 0.99), 3),
                       max=round(vals[-1], 3))
        return out

    def open_span(self) -> _LagSpan:
        sp = _LagSpan(self.snapshot())
        self._spans.add(sp)
        return sp

    def close_span(self, sp: _LagSpan) -> dict[str, Any]:
        """{session: drift stats while the span was open, at_open / at_close: ``snapshot()`` then and now}."""
        self._spans.discard(sp)
        return {"session": sp.stats(), "at_open": sp.opened, "at_close": self.snapshot()}


# ---------------------------------------------------------------------------------------------- session close
def write_session_log(
    out_dir: str,
    session_id: str,
    events: list[dict[str, Any]],
    *,
    part_path: str | None = None,
) -> None:
    """Blocking: ``<out_dir>/<session_id>.jsonl``, one event per line (the closing session's diagnostic log).

    When ``part_path`` already holds incrementally spilled earlier events, serializes and appends the remaining
    in-RAM tail atomically (truncating back to pre-write size on write error and NEVER unlinking ``part_path`` on
    serialization ``RuntimeError`` so retries keep all prior spilled events intact), then atomically renames
    ``part_path`` -> ``<session_id>.jsonl``. Otherwise writes ``<session_id>.jsonl.tmp`` and renames."""
    from alicization.core.session import append_jsonl_atomic

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{session_id}.jsonl")
    if part_path and os.path.exists(part_path):
        append_jsonl_atomic(part_path, events)
        os.replace(part_path, path)
        return
    payload = "".join(json.dumps(e, ensure_ascii=False, default=str) + "\n" for e in events).encode("utf-8")
    tmp = path + ".tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(payload)
            f.flush()
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


async def persist_session_log(out_dir: str, ctl: Any) -> None:
    """Write the session log in a worker thread: drains any incremental event-spill file first, disables further
    mid-session spilling before snapshotting, then atomically finalizes ``<session_id>.jsonl``."""
    drain = getattr(ctl.session, "drain_event_spill", None)
    if callable(drain):
        await drain()
    part_path = getattr(ctl.session, "event_spill_path", None)
    if hasattr(ctl.session, "event_spill_path"):
        ctl.session.event_spill_path = None
    sid, events = ctl.session.session_id, list(ctl.session.events)
    try:
        await asyncio.to_thread(write_session_log, out_dir, sid, events, part_path=part_path)
    except RuntimeError:
        # an event's dict was changed by a loop task while the worker serialized it: write it here instead
        write_session_log(out_dir, sid, events, part_path=part_path)


def log_session_telemetry(ctl: Any, loop_lag: dict[str, Any] | None, ws_close: dict[str, Any] | None = None) -> None:
    """One ``session.telemetry`` record at close: the app sampler's loop lag over the session, the controller's
    turn-scoring counters (``turn_telemetry()``) and, for a WebSocket session, how it closed."""
    fields: dict[str, Any] = {}
    tt = getattr(ctl, "turn_telemetry", None)
    if callable(tt):
        try:
            fields = dict(tt())
        except Exception as e:  # noqa: BLE001 - telemetry never breaks the close
            log.warning("turn_telemetry failed: %s", e)
    # the controller's probe runs inside push_uplink: it measures the uplink handler's own synchronous time, not
    # the event loop's lag (that is loop_lag), so it is renamed here
    if "event_loop_max_lag_ms" in fields:
        fields["uplink_handler_max_ms"] = fields.pop("event_loop_max_lag_ms")
    if ws_close is not None:
        fields["ws_close_code"] = ws_close.get("code")
        fields["ws_close_reason"] = ws_close.get("reason")
    ctl.session.log("session.telemetry", loop_lag=loop_lag, **fields)


def _last_response_id(ctl: Any) -> str | None:
    return next(reversed(ctl.session.responses), None) if ctl.session.responses else None


def _cap_blas_threads() -> None:
    """OpenBLAS to one thread unless OPENBLAS_NUM_THREADS was set above 1 (see ``cli._configure_native_threads``):
    the env default only acts on libraries loaded after it, so the already-loaded pools are capped through
    threadpoolctl too. Only OpenBLAS is touched (no OMP / MKL)."""
    raw = (os.environ.get("OPENBLAS_NUM_THREADS") or "").strip()
    try:
        explicit = int(raw) if raw else None
    except ValueError:
        explicit = None
    if explicit is not None and explicit > 1:
        log.info("OPENBLAS_NUM_THREADS=%d set explicitly: OpenBLAS thread cap not applied", explicit)
        return
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # OpenBLAS copies loaded from now on
    try:
        from threadpoolctl import ThreadpoolController
    except ImportError:
        log.info("threadpoolctl not installed; OpenBLAS pools loaded before start-up keep their size")
        return
    try:
        # select(internal_api=...) rather than threadpool_limits(1, user_api="blas"), which would cap MKL too
        ThreadpoolController().select(internal_api="openblas").limit(limits=1)
        log.info("OpenBLAS limited to 1 thread (OPENBLAS_NUM_THREADS=%s)", os.environ.get("OPENBLAS_NUM_THREADS"))
    except Exception as e:  # noqa: BLE001 - a capacity setting, never fatal
        log.warning("OpenBLAS thread cap failed: %s", e)


def _malformed_client_tool_result(ctl: DuplexController | None, text: str, err: Exception) -> None:
    """A ``client_tool.result`` the parser refused (bad status, data not an object ...) but whose ``call_id`` is
    readable: the waiting call ends now as ``error`` instead of running into its timeout (``bad_event`` is sent too)."""
    if ctl is None:
        return
    try:
        o = json.loads(text)
    except (ValueError, TypeError):
        return
    if isinstance(o, dict) and o.get("type") == "client_tool.result" and isinstance(o.get("call_id"), str) \
            and o["call_id"]:
        ctl.on_client_tool_result(o["call_id"], "error", None, f"malformed client_tool.result: {err}"[:300])


def _tree_version(web, subs: tuple[str, ...]) -> str:
    """Short content hash of ``web/<sub>`` (files, recursively) for each of ``subs``."""
    h = hashlib.sha256()
    for sub in subs:
        q = web / sub
        files = sorted(q.rglob("*")) if q.is_dir() else [q]
        for f in files:
            if f.is_file():
                h.update(str(f.relative_to(web)).encode()); h.update(f.read_bytes())
    return h.hexdigest()[:10]


async def _probe_tts_full_capabilities(
    tts: TtsClient, tts_multi: TtsClient | None,
) -> tuple[TtsClient | None, frozenset[str], bool, bool]:
    """Query connected TTS worker(s) and return
    ``(effective_tts_multi, lora_modes_for_routing, primary_has_base, multi_has_base)``.

    Non-Japanese fine-tuned LoRAs (e.g. ``zh``, ``en``) are only advertised if the worker that actually
    serves non-Japanese clauses (``effective_tts_multi``) reports them — preventing cross-worker misrouting
    when ``tts`` has extra LoRAs while ``tts_multi`` is a separate ``--base-only`` worker.
    """
    async def _one(cli: TtsClient) -> tuple[set[str], bool, bool]:
        try:
            info = await asyncio.wait_for(cli.info(), timeout=2.0)
            lora_modes = {str(m).strip().lower() for m in (info.get("lora_modes") or ()) if str(m).strip()}
            all_modes = {str(m).strip().lower() for m in (info.get("modes") or ()) if str(m).strip()}
            unified = bool(info.get("unified", False))
            has_base = unified or bool(info.get("base_only", False)) or ("base" in all_modes)
            return lora_modes, unified, has_base
        except Exception as e:  # noqa: BLE001 - best-effort capability probe
            log.debug("tts info probe skipped: %s", e)
            return set(), False, False

    primary_modes, primary_unified, primary_has_base = await _one(tts)
    eff_multi = tts_multi
    if eff_multi is None:
        if primary_unified or any(m != "ja" for m in primary_modes):
            eff_multi = tts
            multi_modes = set(primary_modes)
            multi_has_base = primary_has_base
        else:
            multi_modes = set()
            multi_has_base = False
    elif eff_multi is tts:
        multi_modes = set(primary_modes)
        multi_has_base = primary_has_base
    else:
        multi_modes, _, multi_has_base = await _one(eff_multi)

    routing_modes = ({"ja"} if (not primary_modes or "ja" in primary_modes) else set()) | {
        m for m in multi_modes if m != "ja"
    }
    return eff_multi, frozenset(routing_modes or {"ja"}), primary_has_base, multi_has_base


async def _probe_tts_capabilities(tts: TtsClient, tts_multi: TtsClient | None) -> tuple[TtsClient | None, frozenset[str]]:
    """Backward-compatible wrapper returning ``(effective_tts_multi, lora_modes_for_routing)``."""
    eff_multi, routing_modes, _, _ = await _probe_tts_full_capabilities(tts, tts_multi)
    return eff_multi, routing_modes


def _asset_version(web) -> str:
    """Short hash of the app code (html/js/css/worklets); vendor and model files are pinned bytes."""
    return _tree_version(web, ("index.html", "debug.html", "js", "css", "worklets"))


# Pinned-bytes directories with a content hash of their own (/v/<hash>/vendor/..., /v/<hash>/assets/...): the page
# names their bases in <meta name="alice-<dir>-base"> (web/index.html, read by web/js/live2d.js), so the LivLiv runtime
# (~114 KB) and the Kujira character model (~1.3 MB) keep their URLs, and stay cached, across app-code deploys.
STATIC_VERSIONED_DIRS = ("vendor", "assets")


def _static_versions(web) -> dict[str, str]:
    return {sub: _tree_version(web, (sub,)) for sub in STATIC_VERSIONED_DIRS}


IMMUTABLE = "public, max-age=31536000, immutable"
# Served gzip-encoded when the request accepts it (built once per file version, in a worker thread). Covers
# character manifests (model.json / keyforms.json) and packaged .livliv archives.
GZIP_MEDIA_TYPES = {".json": "application/json", ".livliv": "application/octet-stream"}
GZIP_LEVEL = 6


def accepts_gzip(accept_encoding: str | None) -> bool:
    """Whether an ``Accept-Encoding`` header admits gzip: ``gzip`` / ``x-gzip``, else ``*``, with a non-zero q."""
    named: float | None = None
    star: float | None = None
    for part in (accept_encoding or "").split(","):
        token, _, params = part.partition(";")
        token = token.strip().lower()
        if token not in ("gzip", "x-gzip", "*"):
            continue
        q = 1.0
        for p in params.split(";"):
            k, _, v = p.partition("=")
            if k.strip().lower() == "q":
                try:
                    q = float(v.strip())
                except ValueError:
                    q = 0.0
        if token == "*":
            star = q
        else:
            named = q
    if named is not None:
        return named > 0
    return star is not None and star > 0


def _gzip_file(path) -> tuple[bytes, str]:
    """(gzip body with a zero mtime, strong ETag of that representation) of the file at ``path``."""
    data = path.read_bytes()
    return gzip.compress(data, compresslevel=GZIP_LEVEL, mtime=0), '"' + hashlib.sha256(data).hexdigest()[:20] + '-gz"'


class GzipCache:
    """Gzip bodies of ``GZIP_MEDIA_TYPES`` files, keyed by path and rebuilt when the file's mtime or size changes.
    The compression (~5 ms for Kujira's model.json or optional .livliv packs) runs in a worker thread, never on the event loop. Single-flight: requests
    that arrive while a build of the same file version is running wait for that build instead of starting their own
    (a burst of cold page loads after a restart compresses the file once)."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[tuple[int, int], bytes, str]] = {}
        self._building: dict[str, tuple[tuple[int, int], asyncio.Future]] = {}

    async def get(self, path) -> tuple[bytes, str]:
        st = path.stat()
        sig = (st.st_mtime_ns, st.st_size)
        key = str(path)
        ent = self._entries.get(key)
        if ent is not None and ent[0] == sig:
            return ent[1], ent[2]
        inflight = self._building.get(key)
        loop = asyncio.get_running_loop()
        if inflight is None or inflight[0] != sig or inflight[1].get_loop() is not loop:
            task = loop.create_task(asyncio.to_thread(_gzip_file, path))
            inflight = (sig, task)
            self._building[key] = inflight

            def _done(t: asyncio.Future, key: str = key, sig: tuple[int, int] = sig) -> None:
                exc = None if t.cancelled() else t.exception()   # retrieved even when every waiter went away
                cur = self._building.get(key)
                if cur is None or cur[1] is not t:
                    return                       # superseded by a build of a newer version: that one fills the entry
                del self._building[key]          # a failed build is retried by the next request
                if not t.cancelled() and exc is None:
                    body, etag = t.result()
                    self._entries[key] = (sig, body, etag)

            task.add_done_callback(_done)
        # shield: a waiter that goes away (client disconnect) does not cancel the build the others wait for
        return await asyncio.shield(inflight[1])


def audio_buffer_advert(serving_cfg: dict[str, Any]) -> dict[str, int]:
    """``serving.audio_prebuffer_ms`` / ``audio_rebuffer_ms`` -> the ``P.audio_formats`` keywords that advertise them in
    ``session.created.audio.output`` (the page's playback start gate, and its rebuffer gate after an underrun, which
    defaults to the start gate). Both unset or null (the default) -> {} (session.created as before; the page keeps its
    own 400 ms). Raises ValueError on a bad value."""
    def ms(key: str) -> int | None:
        v = serving_cfg.get(key)
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= P.AUDIO_BUFFER_MAX_MS:
            raise ValueError(f"serving.{key} must be null or an integer 0..{P.AUDIO_BUFFER_MAX_MS} (ms), got {v!r}")
        return v

    pre, re_ = ms("audio_prebuffer_ms"), ms("audio_rebuffer_ms")
    if re_ is None and pre is not None:
        re_ = pre
        # The page always follows an advertised rebuffer gate (also for users who pinned their own prebuffer), so
        # this moves the mid-reply underrun recovery off the page's tuned 400 ms too. Say so; set both to keep it.
        log.warning("serving.audio_rebuffer_ms unset: advertising rebuffer_ms=%d (= audio_prebuffer_ms) to every "
                    "page; set serving.audio_rebuffer_ms explicitly (e.g. 400) to keep the page's rebuffer gate", pre)
    out: dict[str, int] = {}
    if pre is not None:
        out["prebuffer_ms"] = pre
    if re_ is not None:
        out["rebuffer_ms"] = re_
    return out


def validate_harness_config(harness_cfg: dict[str, Any]) -> None:
    """Start-up check of the harness settings that are otherwise only read when a conversation starts or in a
    background task that swallows errors: controller.harness keys, session_notes, and the built-in memory's
    config (memory.background included). Raises ValueError."""
    from alicization.harness.runtime import HarnessConfig
    from alicization.harness.session_notes import NotesConfig
    hc = HarnessConfig.from_mapping(harness_cfg)
    NotesConfig.from_mapping(hc.session_notes)
    mem = hc.memory or {}
    if str(mem.get("factory") or "").endswith("harness.memory:harness_memory"):
        from alicization.harness.memory.config import MemoryConfig
        kw = {k: v for k, v in dict(mem.get("kwargs") or {}).items() if k not in ("user_id", "language", "llm", "embedder")}
        MemoryConfig.from_dict(kw)


def create_app(config_path: str) -> FastAPI:
    cfg = load_pipeline_config(config_path)
    instance_id = "srv-" + uuid.uuid4().hex[:8]
    # release label (highest desk-v<N> tag merged into this checkout's HEAD, or DESK_VERSION), once per process;
    # None on any failure, never fatal
    release = V.detect_version()
    release["updated_at"] = V.detect_updated_at()   # server start = when this release went live
    app = FastAPI(title="Alicization", version="0.28.0")
    # Same-origin only by default (no wildcard CORS) so external web pages cannot read local memory or voice data.

    @app.middleware("http")
    async def same_origin_gate(request: Request, call_next):  # type: ignore[no-untyped-def]
        path = request.url.path
        try:
            if path.startswith("/api/") or path == "/info":
                enforce_same_origin(request)
            elif path != "/health":
                enforce_allowed_host(request.headers, fallback_host=request.url.netloc)
        except ApiError as e:
            resp = error_response(e.code, e.message, e.status)
            resp.headers["Cache-Control"] = "no-store"
            return resp
        return await call_next(request)

    @app.middleware("http")
    async def cache_headers(request: Request, call_next):  # type: ignore[no-untyped-def]
        """App code must revalidate (Cloudflare would otherwise give browsers a 4 h TTL); model/vendor files are immutable."""
        resp = await call_next(request)
        path = request.url.path
        if resp.status_code >= 400:
            resp.headers.setdefault("Cache-Control", "no-store")
        elif path.startswith(("/assets/", "/vendor/", "/v/", "/characters/")):
            resp.headers.setdefault("Cache-Control", "public, max-age=86400")
        elif request.method == "GET":
            resp.headers.setdefault("Cache-Control", "no-cache")
        return resp
    password = os.environ.get("ALICIZATION_ACCESS_PASSWORD") or (cfg.get("access") or {}).get("password") or None
    pw_file = (cfg.get("access") or {}).get("password_file")
    if not password and pw_file:
        # a file the operator keeps at mode 0600 (the password never appears in a config, a command line or a log)
        with open(pw_file, encoding="utf-8") as f:
            password = f.read().strip() or None
        if not password:
            raise ValueError(f"access.password_file {pw_file} is empty")

    def _secure(request: Request) -> bool:
        return request.headers.get("x-forwarded-proto", request.url.scheme) == "https"

    @app.middleware("http")
    async def access_gate(request: Request, call_next):  # type: ignore[no-untyped-def]
        path = request.url.path
        if password and path not in A.OPEN_PATHS and not A.is_granted(password, request.cookies.get(A.COOKIE_NAME)):
            if path.startswith(("/info", "/api/")) or request.headers.get("accept", "").startswith("application/json"):
                return JSONResponse({"error": "unauthorized"}, status_code=401, headers={"Cache-Control": "no-store"})
            target = path + ("?" + request.url.query if request.url.query else "")
            return RedirectResponse(f"/login?next={target}", status_code=302, headers={"Cache-Control": "no-store"})
        return await call_next(request)

    @app.get("/login")
    async def login_form(request: Request) -> HTMLResponse:
        if not password:
            return HTMLResponse(status_code=302, headers={"location": "/"})
        return HTMLResponse(A.login_page(request.query_params.get("next", "/")))

    @app.post("/login")
    async def login_submit(request: Request, password_field: str = Form(alias="password"), next: str = Form("/")) -> HTMLResponse:
        if not password or not hmac.compare_digest(password_field, password):
            return HTMLResponse(A.login_page(next, error=True), status_code=401)
        resp = RedirectResponse(A.safe_next(next), status_code=303)
        resp.set_cookie(A.COOKIE_NAME, A.token_for(password), max_age=A.COOKIE_MAX_AGE, httponly=True,
                        samesite="lax", secure=_secure(request), path="/")
        return resp
    state: dict[str, Any] = {"cfg": cfg, "instance_id": instance_id, "smart_turn": None, "sessions": 0}
    # event-loop drift sampler (started at the end of start-up; /health event_loop_lag_ms, session.telemetry)
    loop_lag = LoopLagMonitor()
    app.state.loop_lag = loop_lag
    # (monotonic close time, session id, last response id) of recently closed /ws sessions: session.resume_requested
    recent_closes: deque[tuple[float, str, str | None]] = deque(maxlen=256)
    # serving.prewarm_*: load lazily loaded models at start-up, before /health answers (default off: a warm memory
    # embedder changes the first turns' retrieval from keyword-fallback to hybrid, i.e. to the steady state)
    serving_cfg = cfg.get("serving") if isinstance(cfg.get("serving"), dict) else {}
    prewarm_memory = bool(serving_cfg.get("prewarm_memory_embedder", False))
    prewarm_speaker = bool(serving_cfg.get("prewarm_speaker", False))
    # start-up waits at most this long for each prewarm (default 60 s; 0 or less = no limit): with the weights not in
    # the local cache, the embedder's warmup downloads them, which can outlast a deploy script's /health wait
    _pw_timeout = float(serving_cfg.get("prewarm_timeout_s", 60.0) or 0.0)
    prewarm_timeout_s: float | None = _pw_timeout if _pw_timeout > 0 else None
    # serving.audio_prebuffer_ms / audio_rebuffer_ms (default null): advertised to the page in session.created; a bad
    # value stops start-up here
    audio_advert = audio_buffer_advert(serving_cfg)
    if audio_advert:
        log.info("session.created advertises the playback buffer: %s", audio_advert)
    # controller.turn_model (turn/voxturn.py): one VoxTurn client per process, shared by the sessions (their score
    # calls run on this event loop, one at a time). A bad block stops start-up here; an absent worker does not.
    from alicization.turn.voxturn import TurnModelConfig, VoxTurnClient
    tm_cfg = TurnModelConfig.from_config((cfg.get("controller") or {}).get("turn_model"))
    vt_cfg = tm_cfg.voxturn if tm_cfg is not None else None
    state["voxturn"] = (VoxTurnClient(vt_cfg.socket, vt_cfg.timeout_ms, vt_cfg.cooldown_s)
                        if vt_cfg is not None else None)
    socks = cfg.get("sockets", {})
    # Desk server (internal architecture): several resident reply workers chosen per session, and built-in /
    # custom persona cards. Both None without the config sections (single worker, configured persona: as before).
    brains = BrainRegistry.from_config(cfg)
    personas = PersonaCatalog.from_config(cfg.get("personas"))
    voices = VoiceCatalog.from_config(cfg)
    if brains is not None:
        log.info("brains: default %s, %s", brains.default, ", ".join(f"{b.id}({b.arch})" for b in brains.items.values()))
    if personas is not None:
        log.info("personas: default %s, %s", personas.default, ", ".join(personas.entries))
    if voices.writable:
        log.info("voices: custom upload enabled (%s)", voices.root)

    # Display-only translation of the replies (internal architecture); None without a translate section.
    translator = build_translator(cfg.get("translate"))
    if translator is not None:
        log.info("translate: target %s, default %s, model %s%s", translator.cfg.target,
                 "on" if translator.cfg.default_on else "off", translator._name(translator.primary),
                 f", fallback {translator._name(translator.fallback)}" if translator.fallback is not None else "")

    harness_cfg = dict((cfg.get("controller") or {}).get("harness") or {})
    harness_on = bool(harness_cfg.get("enabled"))
    if harness_on:
        validate_harness_config(harness_cfg)   # a bad value stops start-up here (the server never reports ready)
    ctrl_cfg = cfg.get("controller") or {}
    pro_on = bool((ctrl_cfg.get("proactive_companion") or {}).get("enabled"))
    ux_cfg_raw = ctrl_cfg.get("conversational_ux") or {}
    ux_on = bool(ux_cfg_raw.get("enabled"))
    ux_pres_on = bool(ux_on and ux_cfg_raw.get("presence_check_enabled"))
    bg_on = bool((harness_cfg.get("background_agents") or {}).get("enabled"))
    pres_on = bool((harness_cfg.get("presence_check") or {}).get("enabled"))
    ca_on = bool((harness_cfg.get("client_agents") or {}).get("enabled"))
    canvas_on = bool((harness_cfg.get("canvas") or {}).get("enabled"))
    bench_env = os.environ.get("ALICIZATION_BENCH", "").strip().lower() in ("1", "true", "yes")
    if bench_env and (bg_on or pres_on or ca_on or pro_on or ux_on or canvas_on):
        raise ValueError(
            "ALICIZATION_BENCH=1 forbids enabling background_agents, presence_check, client_agents, "
            "proactive_companion, conversational_ux, or canvas "
            f"(got background_agents={bg_on}, presence_check={pres_on}, client_agents={ca_on}, "
            f"proactive_companion={pro_on}, conversational_ux={ux_on}, canvas={canvas_on})"
)
    if harness_on and pres_on and ux_pres_on:
        raise ValueError(
            "conflicting presence checks: both controller.harness.presence_check.enabled and "
            "controller.conversational_ux.presence_check_enabled are true; disable one"
)
    cfg_sha = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
    log.info("harness flags (cfg_sha=%s): harness=%s background_agents=%s presence_check=%s client_agents=%s proactive=%s ux=%s",
             cfg_sha, harness_on, bg_on, pres_on, ca_on, pro_on, ux_on)
    # Client tools (internal architecture): tools the desktop app runs on the user's computer, declared per
    # session. Needs the harness; off -> no feature, session.created / session.updated as before.
    from alicization.harness.client_tools import client_tools_config
    ct_cfg = client_tools_config(harness_cfg.get("client_tools"))
    if ct_cfg["enabled"] and not harness_on:
        log.warning("controller.harness.client_tools.enabled needs controller.harness.enabled; client tools are off")
    client_tools_on = bool(ct_cfg["enabled"] and harness_on)
    client_agents_on = bool(ca_on and harness_on)
    features = []
    if client_tools_on:
        features.append(P.CLIENT_TOOLS_FEATURE)
    if client_agents_on:
        features.append(P.CLIENT_AGENTS_FEATURE)
    # VAD (turn/silero.py): off = one plain Silero per session (V23); a bad block stops start-up here
    vad_cfg = VadConfig.from_config(cfg)
    if vad_cfg.max3:
        log.info("vad: max3, %d staggered instances every %d frames + never-reset Silero (floor %s dBFS, hold %s)",
                 vad_cfg.instances, vad_cfg.period_frames, vad_cfg.floor_dbfs, vad_cfg.plain_hold_frames)
    elif vad_cfg.staggered_reset:
        log.info("vad: staggered reset, %d instances, every %d frames", vad_cfg.instances, vad_cfg.period_frames)
    if vad_cfg.word_layer is not None:
        log.info("vad: word layer %s", vad_cfg.word_layer.describe())

    async def _preload_session_models() -> None:
        """Build the shared Silero session and parse the EOU / overlap classifiers once (process-wide caches), so
        no session open pays them on the event loop (~60 ms Silero + ~60 ms classifiers, more when cold)."""
        try:
            await asyncio.to_thread(silero_session, state["silero_onnx"])
        except Exception as e:  # noqa: BLE001 - the first session builds it (and reports the error), as before
            log.warning("silero session not preloaded: %s", e)
        ctrl = cfg.get("controller") or {}
        oj = ctrl.get("overlap_judge")
        for path in (ctrl.get("incomplete_model"), oj.get("model") if isinstance(oj, dict) else None):
            if not path:
                continue
            try:
                await asyncio.to_thread(TextClassifier.load, path)
            except Exception as e:  # noqa: BLE001 - the controller logs it again and falls back, as before
                log.warning("text classifier %s not preloaded: %s", path, e)

    async def _prebuild_ssl_contexts() -> None:
        """Build the process-wide SSL contexts (``net_utils.shared_ssl_context`` for trust_env True and False) in a
        worker thread, so the first pooled LLM call (translate, judges, escalate) does not build one, about 6 ms of
        CPU each, on the event loop. Lossless: the same contexts are built lazily otherwise."""
        from alicization import net_utils
        try:
            await asyncio.to_thread(lambda: (net_utils.shared_ssl_context(True), net_utils.shared_ssl_context(False)))
        except Exception as e:  # noqa: BLE001 - the first client builds them, as before
            log.warning("shared SSL contexts not prebuilt: %s", e)

    async def _prewarm_memory_embedder() -> None:
        """serving.prewarm_memory_embedder: load the memory embedder of the process-wide store (the one
        start_memory_catchup and every session's runtime use) and run one embed."""
        from alicization.harness.runtime import HarnessConfig, load_factory
        hc = HarnessConfig.from_mapping(harness_cfg)
        if not hc.memory.get("factory"):
            log.info("prewarm: no harness memory configured")
            return
        mem = load_factory(hc.memory["factory"])(**dict(hc.memory.get("kwargs") or {}))
        warm = getattr(getattr(mem, "store", None), "warmup", None)
        if not callable(warm):
            log.info("prewarm: memory %s has no store.warmup", type(mem).__name__)
            return
        t0 = time.perf_counter()
        await asyncio.to_thread(warm)
        log.info("prewarm: memory embedder ready in %.0f ms", (time.perf_counter() - t0) * 1000.0)

    async def _prewarm_speaker_model() -> None:
        """serving.prewarm_speaker: build the CAM++ onnxruntime session the addressee gate uses (otherwise
        built at the first session open, ~600 ms that hold the GIL)."""
        raw = (cfg.get("controller") or {}).get("addressee") or {}
        if not raw.get("enabled"):
            return
        from alicization.addressee import AddresseeConfig
        from alicization.addressee import speaker as spk
        sp = AddresseeConfig.from_mapping(raw).speaker
        if not os.path.exists(sp.model):
            log.warning("prewarm: speaker model not found: %s", sp.model)
            return
        t0 = time.perf_counter()
        await asyncio.to_thread(spk._session, sp.model, sp.threads)
        log.info("prewarm: speaker model ready in %.0f ms", (time.perf_counter() - t0) * 1000.0)

    async def _run_prewarm(name: str, fn: Any) -> None:
        """One prewarm step, never fatal and bounded by ``serving.prewarm_timeout_s``. On a timeout start-up goes on;
        the load keeps running in its worker thread (a thread cannot be cancelled), so the shared model is still
        ready early; a session that needs it before then behaves as without a prewarm (both loads are locked)."""
        tm: asyncio.Timeout | None = None
        try:
            async with asyncio.timeout(prewarm_timeout_s) as tm:
                await fn()
        except TimeoutError as e:
            if tm is not None and tm.expired():
                log.warning("prewarm: %s not ready after %g s; start-up goes on, the load continues in the "
                            "background", name, prewarm_timeout_s)
            else:
                log.warning("prewarm: %s failed: %s", name, e)
        except Exception as e:  # noqa: BLE001 - as without the prewarm: loaded lazily by the first user
            log.warning("prewarm: %s failed: %s", name, e)

    @app.on_event("startup")
    async def _startup() -> None:
        if vad_cfg.word_layer is not None:
            # load the word layer's recognizers once, off the event loop (sessions share them)
            from alicization.turn.word_layer import preload_models
            await asyncio.to_thread(preload_models, vad_cfg.word_layer)
        if harness_on:
            if bg_on or ca_on:
                from alicization.harness.runtime import build_agent_host
                try:
                    state["agent_host"], state["agent_host_close"] = build_agent_host(harness_cfg)
                except Exception as e:  # noqa: BLE001 - the harness still runs without background agents
                    log.warning("harness agent_host unavailable: %s", e)
                    state["agent_host"], state["agent_host_close"] = None, None
                state["harness_backend"], state["harness_backend_close"] = None, None
            else:
                # one background agent per server (each conversation opens its own agent session lazily)
                from alicization.harness.runtime import build_backend
                try:
                    state["harness_backend"], state["harness_backend_close"] = build_backend(harness_cfg)
                except Exception as e:  # noqa: BLE001 - the harness still runs, without background agents
                    log.warning("harness backend unavailable: %s", e)
                    state["harness_backend"], state["harness_backend_close"] = None, None
            # memory catch-up: consolidate sessions a previous process ended (or crashed in) without finishing;
            # runs in a daemon thread in the background, so it neither delays start-up nor holds shutdown
            from alicization.harness.runtime import start_memory_catchup
            state["memory_catchup"] = start_memory_catchup(harness_cfg)
        state["smart_turn"] = SmartTurn(
            resolve_onnx_model("SMART_TURN_ONNX", DEFAULT_SMART_TURN_REPO, DEFAULT_SMART_TURN_FILE)
)
        state["silero_onnx"] = resolve_onnx_model("SILERO_VAD_ONNX", DEFAULT_SILERO_VAD_REPO, DEFAULT_SILERO_VAD_FILE)
        vt = state["voxturn"]
        if vt is not None:
            if await asyncio.to_thread(vt.ping, 1000.0):
                log.info("voxturn worker up: %s (languages %s, threshold %s, re-check %s ms)", vt.path,
                         vt_cfg.languages, vt_cfg.complete_threshold, vt_cfg.recheck_interval_ms)
            else:
                log.warning("voxturn worker not reachable at %s (%s); smart-turn is used until it answers",
                            vt.path, vt.last_error)
        # The style director may hold a model (~1 GB, seconds to load): build it once per process, not per session.
        state["director"] = build_director(cfg.get("style_director"), (cfg.get("tts") or {}).get("default_emotion"))
        log.info("style director: %s", type(state["director"]).__name__)
        await _preload_session_models()
        await _prebuild_ssl_contexts()
        if prewarm_memory and harness_on:
            # on failure or timeout, as before: the first search loads it (keyword fallback meanwhile)
            await _run_prewarm("memory embedder", _prewarm_memory_embedder)
        if prewarm_speaker:
            await _run_prewarm("speaker model", _prewarm_speaker_model)   # else the first session builds it
        loop_lag.start()       # last: measures serving, not the start-up loads above
        log.info("instance %s ready; config %s", instance_id, config_path)

    @app.on_event("shutdown")
    async def _shutdown() -> None:
        await loop_lag.stop()
        for key in ("agent_host_close", "harness_backend_close"):
            closer = state.get(key)
            if closer is not None:
                try:
                    r = closer()
                    if asyncio.iscoroutine(r):
                        await r
                except Exception as e:  # noqa: BLE001
                    log.warning("harness %s failed: %s", key, e)
        # pooled LLM HTTP clients (harness/llm.py, when that module provides the pool; not imported = no clients)
        try:
            harness_llm = sys.modules.get("alicization.harness.llm")
            for fn_name in ("aclose_pooled_clients", "close_pooled_sync_clients"):
                closer = getattr(harness_llm, fn_name, None) if harness_llm is not None else None
                if closer is not None:
                    r = closer()
                    if asyncio.iscoroutine(r):
                        await r
        except Exception as e:  # noqa: BLE001
            log.warning("closing pooled LLM clients failed: %s", e)

    @app.get("/health")
    async def health() -> JSONResponse:
        return JSONResponse({"ok": True, "instance_id": instance_id, "sessions": state["sessions"],
                             "version": release["version"], "commit": release["commit"],
                             "updated_at": release["updated_at"],
                             **({"turn_model": {"voxturn": state["voxturn"].state}} if state["voxturn"] is not None else {}),
                             "event_loop_lag_ms": loop_lag.snapshot()})

    @app.get("/api/brains")
    async def api_brains() -> JSONResponse:
        """The brain switcher before a session exists: same shape as ``session.created.brains``."""
        if brains is None:
            return JSONResponse({"error": "this server has no brain registry"}, status_code=404)
        snap = await brains.snapshot()
        if personas is not None:
            snap["personas"] = personas.snapshot()   # built-in cards, also listed before a session exists
        return JSONResponse(snap)

    @app.get("/api/personas")
    async def api_personas() -> JSONResponse:
        """Built-in persona cards before a session exists: same shape as ``session.created.personas``."""
        if personas is None:
            return JSONResponse({"error": "this server has no persona catalog"}, status_code=404)
        return JSONResponse(personas.snapshot())

    # owner admin routes (persona cards, memory, self-hosted custom voices; internal architecture)
    tts_admin_sockets = {
        "ja": socks.get("tts"),
        "multi": socks.get("tts_multilingual") or socks.get("tts"),
    }
    hub = install_admin_routes(app, catalog=personas, harness_cfg=harness_cfg, voices=voices,
                               tts_sockets=tts_admin_sockets)

    def _info() -> dict[str, Any]:
        tts = cfg.get("tts", {})
        base_voice = tts.get("voice_name") or cfg.get("voice_name")
        voice_name = voices.display_name() if voices.writable or base_voice else base_voice
        return {"instance_id": instance_id, "pipeline": cfg.get("name"),
                "voice_name": voice_name,
                "voices_writable": voices.writable,
                "character": cfg.get("character", {"name": "Kujira", "model": "/assets/kujira/model.json"}),
                "languages": {"reply": sorted(P.REPLY_LANGUAGES), "input": sorted(P.INPUT_LANGUAGES),
                              "multilingual_voice": bool(socks.get("tts_multilingual"))},
                "protocol": P.PROTOCOL, "version": release["version"], "commit": release["commit"],
                "updated_at": release["updated_at"]}

    @app.get("/info")
    async def info() -> JSONResponse:
        """Non-secret facts the user-facing page shows (pipeline name, voice, character)."""
        return JSONResponse(_info())

    @app.get("/api/info")
    async def api_info() -> JSONResponse:
        """``/info`` plus ``features``: what this server offers a client beyond the base protocol (the desktop app
        reads it before it opens a session; ``client_tools`` = it may declare tools, internal architecture)."""
        return JSONResponse({**_info(), "features": list(features)})

    def _note_resume(ctl: DuplexController | None, resume: Any, opened_mono: float) -> None:
        """``session.update.resume`` (protocol invariant 4, not implemented): log what the client asked to resume
        and how long after the previous session's close, to measure how often a connection drops and comes back."""
        r = dict(resume or {})
        rid = r.get("last_response_id")
        now = time.monotonic()
        prev = next((c for c in reversed(recent_closes) if rid and c[2] == rid), None)
        # the old connection may still look open here (a dropped TCP connection is noticed only at the ping timeout).
        # A desk whose controller is closed is on its close path (it stays in the hub until its log is written, and
        # is in recent_closes from before that): it does not count as open.
        prev_open = bool(rid) and any(getattr(d, "ctl", None) not in (None, ctl) and not getattr(d.ctl, "closed", False)
                                      and rid in d.ctl.session.responses for d in list(hub.sessions))
        rec = {"prev_instance_id": r.get("instance_id"), "same_instance": r.get("instance_id") == instance_id,
               "last_response_id": rid, "last_epoch": r.get("last_epoch"),
               "rendered_samples": r.get("rendered_samples"),
               "prev_session_id": prev[1] if prev is not None else None,
               "gap_s": round(now - prev[0], 3) if prev is not None else None,
               "prev_session_open": prev_open,
               "since_last_close_s": round(now - recent_closes[-1][0], 3) if recent_closes else None,
               "since_open_s": round(now - opened_mono, 3)}
        if ctl is not None:
            ctl.session.log("session.resume_requested", **rec)
        log.info("session %s: resume requested %s", ctl.session.session_id if ctl is not None else None,
                 json.dumps(rec, ensure_ascii=False))

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        try:
            enforce_same_origin_headers(ws.headers, fallback_host=ws.url.netloc)
        except ApiError:
            await ws.close(code=4403, reason="forbidden origin")
            return
        if password and not A.is_granted(password, ws.cookies.get(A.COOKIE_NAME)):
            await ws.close(code=4401, reason="unauthorized")
            return
        await ws.accept()
        state["sessions"] += 1
        opened_mono = time.monotonic()
        lag_span = loop_lag.open_span()        # covers the session's own open as well
        ws_close: dict[str, Any] | None = None
        sink = WebSocketSink(ws, instance_id)
        tsink = TranslatingSink(sink, translator) if translator is not None else None
        desk = DeskSession(brains, personas, voices=voices)
        last_danmaku_reply_t = 0.0
        danmaku_tokens = 5.0
        danmaku_tokens_t = time.monotonic()
        # with a registry the reply worker comes from the session's brain pool (connected in the try block)
        und = UnderstandClient(socks["understand_main"]) if brains is None else None
        ov = UnderstandClient(socks["understand_overlap"]) if socks.get("understand_overlap") else None
        tts = TtsClient(socks["tts"])
        # optional second voice for Chinese / English replies (the Japanese voice cannot read them)
        tts_multi = TtsClient(socks["tts_multilingual"]) if socks.get("tts_multilingual") else None
        ctl: DuplexController | None = None
        try:
            if und is not None:
                await und.connect()
            else:
                und = await desk.connect_default()
            if ov is not None:
                await ov.connect()
            await tts.connect()
            if tts_multi is not None:
                try:
                    await tts_multi.connect(retries=3)
                except Exception as e:  # noqa: BLE001 - the session still works, in the Japanese voice only
                    log.warning("multilingual TTS unavailable: %s", e)
                    tts_multi = None
            tts_multi, tts_lora_modes, tts_primary_base, tts_multi_base = await _probe_tts_full_capabilities(tts, tts_multi)
            ccfg = controller_config_from(cfg)
            ccfg.turn_audio_dir = cfg.get("turn_audio_dir")
            silero_path = (os.environ.get("SILERO_VAD_ONNX") or "").strip() or state.get("silero_onnx") or resolve_onnx_model(
                "SILERO_VAD_ONNX", DEFAULT_SILERO_VAD_REPO, DEFAULT_SILERO_VAD_FILE
)
            silero = build_vad(silero_path, vad_cfg, plain=SileroVAD)
            harness = None
            if harness_on:
                from alicization.harness.runtime import build_runtime
                harness = build_runtime(ccfg.harness, backend=state.get("harness_backend"),
                                        agent_host=state.get("agent_host"))
            ctl = DuplexController(ccfg, tsink or sink, und, ov, tts, silero, state["smart_turn"].predict, instance_id=instance_id,
                                   director=state["director"], tts_multi=tts_multi, harness=harness,
                                   word_layer=vad_cfg.word_layer, turn_model_client=state["voxturn"],
                                   tts_lora_modes=tts_lora_modes,
                                   tts_base_capable=(tts_primary_base, tts_multi_base))
            if cfg.get("session_log_dir") and bool(serving_cfg.get("session_event_spill", False)):
                ctl.session.configure_event_spill(
                    os.path.join(cfg["session_log_dir"], f"{ctl.session.session_id}.jsonl.part")
)
            desk.attach(ctl)
            hub.add(desk)
            created_extra = await desk.created_extra()
            if tsink is not None:
                tsink.bind(ctl.session.log)
                created_extra = {**(created_extra or {}), "translate": tsink.created_block()}
            ct_caps = ctl.client_tools_capabilities() if client_tools_on else None
            if ct_caps is not None:
                created_extra = {**(created_extra or {}), "features": list(features), "client_tools": ct_caps}
            ca_caps = ctl.client_agents_capabilities() if client_agents_on else None
            if ca_caps is not None:
                created_extra = {**(created_extra or {}), "features": list(features), "client_agents": ca_caps}
            await ws.send_text(P.SessionCreated(ctl.session.session_id, instance_id, audio=P.audio_formats(**audio_advert),
                                                extra=created_extra).to_json())
            pro_init = ctl._companion_proactive_state()
            if pro_init is not None:
                await sink.send_event({
                    "type": "proactive.state",
                    "session_id": ctl.session.session_id,
                    "instance_id": instance_id,
                    **pro_init,
                })
            if ctl.harness is not None:
                await ctl.harness_start()
            log.info("session %s opened", ctl.session.session_id)
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    ws_close = {"code": msg.get("code"), "reason": msg.get("reason") or None}
                    break
                if msg.get("bytes") is not None:
                    try:
                        hdr, pcm = P.unpack_audio_frame(msg["bytes"])
                    except P.ProtocolError as e:
                        await sink.send_event({"type": "error", "code": "bad_audio_frame", "message": str(e), "t": time.monotonic()})
                        continue
                    if hdr.kind == P.KIND_UPLINK:
                        await ctl.push_uplink(bytes(pcm))
                    continue
                text = msg.get("text")
                if not text:
                    continue
                # Optional non-protocol proactive companion control frames (strictly ignored when disabled).
                try:
                    raw_obj = json.loads(text)
                except Exception:  # noqa: BLE001
                    raw_obj = None
                if isinstance(raw_obj, dict) and raw_obj.get("type") in CANVAS_CLIENT_EVENTS:
                    await ctl.on_canvas_message(raw_obj)      # harness/canvas (answers "error" when it is off)
                    continue
                if isinstance(raw_obj, dict) and raw_obj.get("type") in ("proactive.dismiss", "proactive.config"):
                    ptype = raw_obj.get("type")
                    if ptype == "proactive.dismiss":
                        sid_raw = raw_obj.get("suggestion_id")
                        ctl._companion_proactive_dismiss(
                            suggestion_id=str(sid_raw) if isinstance(sid_raw, str) and sid_raw.strip() else None
)
                    else:
                        patch = {k: v for k, v in raw_obj.items() if k != "type"}
                        try:
                            st = ctl._companion_proactive_update(patch)
                        except ValueError as e:
                            await sink.send_event({
                                "type": "error",
                                "code": "bad_proactive_config",
                                "message": str(e),
                                "t": time.monotonic(),
                            })
                        else:
                            await sink.send_event({
                                "type": "proactive.state",
                                "session_id": ctl.session.session_id,
                                "instance_id": instance_id,
                                **st,
                            })
                    continue
                if isinstance(raw_obj, dict) and raw_obj.get("type") == "live.danmaku":
                    now_t = time.monotonic()
                    # Unified token bucket across ALL live.danmaku frames (including reply=False / busy) to bound log growth.
                    danmaku_tokens = min(5.0, danmaku_tokens + max(0.0, now_t - danmaku_tokens_t) * 5.0)
                    danmaku_tokens_t = now_t
                    if danmaku_tokens < 1.0:
                        await sink.send_event({
                            "type": "live.danmaku.ack",
                            "session_id": ctl.session.session_id,
                            "instance_id": instance_id,
                            "accepted": False,
                            "reply": bool(raw_obj.get("reply", True)),
                            "reason": "rate_limited",
                        })
                        continue
                    danmaku_tokens -= 1.0
                    raw_text = raw_obj.get("text")
                    raw_author = raw_obj.get("author")
                    want_reply = raw_obj.get("reply", True)
                    if not isinstance(raw_text, str) or not isinstance(want_reply, bool):
                        await sink.send_event({
                            "type": "error",
                            "code": "bad_danmaku",
                            "message": "弹幕格式无效（text 必须为字符串，reply 必须为布尔值）",
                            "t": time.monotonic(),
                        })
                        continue
                    _dm_bidi = r"[\u200b\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]"
                    _dm_ctrl = r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]"
                    clean_text = re.sub(r"\s+", " ", re.sub(_dm_ctrl, " ", re.sub(_dm_bidi, "", raw_text))).strip()
                    if not clean_text or len(clean_text) > 300:
                        await sink.send_event({
                            "type": "error",
                            "code": "bad_danmaku",
                            "message": "弹幕内容必须在 1–300 字之间",
                            "t": time.monotonic(),
                        })
                        continue
                    clean_author = (
                        re.sub(r"\s+", " ", re.sub(_dm_ctrl, "", re.sub(_dm_bidi, "", raw_author))).strip()[:32]
                        if isinstance(raw_author, str) and raw_author.strip()
                        else None
)
                    if not want_reply:
                        ctl.session.log("live.danmaku", text=clean_text, author=clean_author, reply=False)
                        await sink.send_event({
                            "type": "live.danmaku.ack",
                            "session_id": ctl.session.session_id,
                            "instance_id": instance_id,
                            "accepted": True,
                            "reply": False,
                            "text": clean_text,
                            **({"author": clean_author} if clean_author else {}),
                        })
                        continue
                    if last_danmaku_reply_t and (now_t - last_danmaku_reply_t) < 1.0:
                        await sink.send_event({
                            "type": "live.danmaku.ack",
                            "session_id": ctl.session.session_id,
                            "instance_id": instance_id,
                            "accepted": False,
                            "reply": True,
                            "reason": "rate_limited",
                            "text": clean_text,
                            **({"author": clean_author} if clean_author else {}),
                        })
                        continue
                    try:
                        res = await ctl.on_text_turn(clean_text, author=clean_author)
                    except ValueError as e:
                        await sink.send_event({
                            "type": "error",
                            "code": "bad_danmaku",
                            "message": str(e),
                            "t": time.monotonic(),
                        })
                        continue
                    if res.get("accepted"):
                        last_danmaku_reply_t = now_t
                    await sink.send_event({
                        "type": "live.danmaku.ack",
                        "session_id": ctl.session.session_id,
                        "instance_id": instance_id,
                        "reply": True,
                        **res,
                    })
                    continue
                try:
                    ev = P.decode_client_text(text)
                except P.ProtocolError as e:
                    await sink.send_event({"type": "error", "code": "bad_event", "message": str(e), "t": time.monotonic()})
                    _malformed_client_tool_result(ctl, text, e)
                    continue
                if isinstance(ev, P.SessionUpdate):
                    if ev.resume is not None:
                        _note_resume(ctl, ev.resume, opened_mono)     # measurement only: resume is not implemented
                    if isinstance(ev.audio, dict):
                        out_audio = ev.audio.get("output")
                        if isinstance(out_audio, dict) and "prebuffer_ms" in out_audio:
                            ctl.set_client_prebuffer_ms(out_audio.get("prebuffer_ms"))
                    if ev.persona and personas is None:
                        ctl.cfg.persona = ev.persona     # no catalog: the free text replaces the configured persona
                    # the same path as a spoken request (controller.language_switch_mode: auto); the harness hears of the
                    # reply language below, after the memory user of this update
                    ctl.update_languages(ev.reply_language, ev.input_language, source="client", notify_harness=False)
                    if ev.tts_emotion is not None:
                        ctl.set_tts_emotion(bool(ev.tts_emotion))
                    updated = {"type": "session.updated", "instance_id": instance_id,
                               "session_id": ctl.session.session_id,
                               "aec": ev.aec, "ns": ev.ns, "agc": ev.agc,
                               "reply_language": ctl.cfg.reply_language,
                               "input_language": ctl.cfg.input_language,
                               "tts_emotion": bool(ctl.cfg.tts_emotion),
                               "audio": dict(ev.audio or {})}
                    loaded_pro_st = None
                    if ctl.harness is not None:
                        # memory user (harness only; without the harness the field is ignored as before)
                        if ev.user_id is not None:
                            r = ctl.on_session_user(ev.user_id) or {}
                            updated["user"] = {"status": r.get("status")}
                            bound_uid = getattr(ctl.harness, "user_id", None)
                            if bound_uid:
                                loaded_pro_st = await ctl._companion_proactive_load_prefs_async(str(bound_uid))
                        if ev.reply_language:
                            ctl.harness.set_reply_language(ev.reply_language)
                    if brains is not None or personas is not None:
                        added, errors = await desk.apply_update(ev)
                        updated.update(added)
                        for err in errors:
                            await sink.send_event({"type": "error", **err, "t": time.monotonic()})
                    if tsink is not None:
                        if ev.translate is not None:
                            tsink.set_enabled(ev.translate["enabled"])
                        updated["translate"] = tsink.block()
                    if ev.client_tools is not None:
                        # declare / replace / clear this session's client tools; errors go out before session.updated
                        await ctl.on_client_tools(ev.client_tools)
                    await ws.send_text(json.dumps(updated, ensure_ascii=False))
                    if loaded_pro_st is not None:
                        await sink.send_event({
                            "type": "proactive.state",
                            "session_id": ctl.session.session_id,
                            "instance_id": instance_id,
                            **loaded_pro_st,
                        })
                elif isinstance(ev, P.PlaybackAck):
                    await ctl.on_playback_ack(ev.to_dict())
                elif isinstance(ev, P.PlaybackEnded):
                    await ctl.on_playback_ended(ev.to_dict())
                elif isinstance(ev, P.ResponseCancel):
                    await ctl.on_client_cancel(ev.to_dict())
                elif isinstance(ev, P.TaskStop):
                    await ctl.on_task_stop(ev.task_id)
                elif isinstance(ev, P.PermissionRespond):
                    await ctl.on_permission_respond(ev.request_id, ev.decision)
                elif isinstance(ev, P.TurnAnswer):
                    await ctl.on_answer_request(ev.turn_id)    # controller.addressee: "answer this" on the page
                elif isinstance(ev, P.ClientToolResult):
                    ctl.on_client_tool_result(ev.call_id, ev.status, dict(ev.data) if ev.data is not None else None,
                                              ev.error)
                elif isinstance(ev, P.ClientAgentHello):
                    await ctl.on_client_agent_hello(
                        ev.device_id, [dict(b) for b in ev.backends],
                        active_sessions=[dict(s) for s in ev.active_sessions] if ev.active_sessions is not None else None,
                        last_event_seq=ev.last_event_seq,
                        boot_id=ev.boot_id,
)
                elif isinstance(ev, P.ClientAgentReceipt):
                    ctl.on_client_agent_receipt(ev.to_dict())
                elif isinstance(ev, P.ClientAgentEvent):
                    ctl.on_client_agent_event(ev.to_dict())
        except WebSocketDisconnect as e:
            ws_close = {"code": e.code, "reason": getattr(e, "reason", None) or None}
        except Exception as e:  # noqa: BLE001
            log.exception("session failed")
            try:
                await ws.send_text(P.ErrorEvent(instance_id, "session_failed", str(e)).to_json())
            except Exception:  # noqa: BLE001
                pass
        finally:
            state["sessions"] -= 1
            try:
                try:
                    if ctl is not None:
                        await ctl.close()
                        if tsink is not None:
                            await tsink.close()       # translations still running are cancelled (logged as such)
                finally:
                    lag = loop_lag.close_span(lag_span)
                    if ctl is not None:
                        with contextlib.suppress(Exception):
                            log_session_telemetry(ctl, lag, ws_close or {"code": None, "reason": None})
                        recent_closes.append((time.monotonic(), ctl.session.session_id, _last_response_id(ctl)))
                        # persist the session event log for later analysis (off the loop; complete before we go on)
                        out_dir = cfg.get("session_log_dir")
                        if out_dir:
                            await persist_session_log(out_dir, ctl)
                        log.info("session %s closed (ws close code %s)", ctl.session.session_id,
                                 (ws_close or {}).get("code"))
            finally:
                # also when the handler is cancelled at one of the awaits above (e.g. at server shutdown): the worker
                # sockets are closed and the desk leaves the hub (no admin broadcasts to it, no "still open" resume)
                for c in (und if brains is None else None, ov, tts, tts_multi):
                    if c is not None:
                        c.close()
                hub.discard(desk)
                desk.close()

    # Optional standard OpenAI Realtime API WebSocket endpoint (opt-in via realtime_api.enabled: true).
    # Exposes /v1/realtime for standard OpenAI Realtime GA/Beta voice clients without
    # altering any existing /ws or product behavior.
    rt_cfg = dict(cfg.get("realtime_api") or {})
    if rt_cfg.get("enabled"):
        from alicization.serving.openai_realtime import (
            OpenAIRealtimeSession,
            RealtimeSink,
            check_realtime_auth,
            resolve_brain_id_for_model,
)
        from alicization.serving.telephony_audio import parse_realtime_audio_format

        rt_path = str(rt_cfg.get("path") or "/v1/realtime")
        rt_default_in = parse_realtime_audio_format(rt_cfg.get("default_input_format") or {"type": "audio/pcmu"})
        rt_default_out = parse_realtime_audio_format(rt_cfg.get("default_output_format") or {"type": "audio/pcmu"})
        rt_pace = bool(rt_cfg.get("pace_virtual_playback", True))
        rt_default_model = str(rt_cfg.get("default_model") or "alicization")
        log.info("realtime_api: enabled on %s (in=%s, out=%s)", rt_path, rt_default_in.ga_dict, rt_default_out.ga_dict)

        @app.websocket(rt_path)
        async def realtime_endpoint(ws: WebSocket) -> None:
            if not check_realtime_auth(ws, rt_cfg):
                await ws.close(code=4401, reason="unauthorized")
                return
            await ws.accept()
            state["sessions"] += 1
            req_model = (ws.query_params.get("model") or "").strip() or rt_default_model
            sink = RealtimeSink(ws, in_fmt=rt_default_in, out_fmt=rt_default_out, pace_virtual_playback=rt_pace)
            desk = DeskSession(brains, None)  # No PersonaCatalog on /v1/realtime: instructions are verbatim
            und = UnderstandClient(socks["understand_main"]) if brains is None else None
            ov = UnderstandClient(socks["understand_overlap"]) if socks.get("understand_overlap") else None
            tts = TtsClient(socks["tts"])
            tts_multi = TtsClient(socks["tts_multilingual"]) if socks.get("tts_multilingual") else None
            ctl: DuplexController | None = None
            lag_span = loop_lag.open_span()
            try:
                if und is not None:
                    await und.connect()
                else:
                    assert desk.pool is not None and brains is not None
                    bid = resolve_brain_id_for_model(brains, req_model) or brains.default
                    und = await desk.pool.get(bid)
                    desk.brain_id = bid
                if ov is not None:
                    await ov.connect()
                await tts.connect()
                if tts_multi is not None:
                    try:
                        await tts_multi.connect(retries=3)
                    except Exception as e:  # noqa: BLE001
                        log.warning("realtime: multilingual TTS unavailable: %s", e)
                        tts_multi = None
                tts_multi, tts_lora_modes, tts_primary_base, tts_multi_base = await _probe_tts_full_capabilities(tts, tts_multi)
                ccfg = controller_config_from(cfg)
                ccfg.turn_audio_dir = cfg.get("turn_audio_dir")
                silero_path = (os.environ.get("SILERO_VAD_ONNX") or "").strip() or state.get("silero_onnx") or resolve_onnx_model(
                    "SILERO_VAD_ONNX", DEFAULT_SILERO_VAD_REPO, DEFAULT_SILERO_VAD_FILE
)
                silero = build_vad(silero_path, vad_cfg, plain=SileroVAD)
                harness = None
                if harness_on:
                    from alicization.harness.runtime import build_runtime
                    harness = build_runtime(ccfg.harness, backend=state.get("harness_backend"))
                ctl = DuplexController(
                    ccfg, sink, und, ov, tts, silero, state["smart_turn"].predict,
                    instance_id=instance_id, director=state["director"], tts_multi=tts_multi,
                    harness=harness, word_layer=vad_cfg.word_layer, turn_model_client=state["voxturn"],
                    tts_lora_modes=tts_lora_modes,
                    tts_base_capable=(tts_primary_base, tts_multi_base),
)
                if cfg.get("session_log_dir") and bool(serving_cfg.get("session_event_spill", False)):
                    ctl.session.configure_event_spill(
                        os.path.join(cfg["session_log_dir"], f"{ctl.session.session_id}.jsonl.part")
)
                desk.attach(ctl)
                if ctl.harness is not None:
                    await ctl.harness_start()
                rt_sess = OpenAIRealtimeSession(
                    ws, ctl, sink, model_name=req_model, in_fmt=rt_default_in, out_fmt=rt_default_out,
                    instructions_suffix=str(rt_cfg.get("instructions_suffix") or ""),
)
                log.info("realtime session %s opened (model=%s, brain=%s)", ctl.session.session_id, req_model, desk.brain_id)
                await rt_sess.run()
            except WebSocketDisconnect:
                pass
            except Exception as e:  # noqa: BLE001
                log.exception("realtime session failed")
                with contextlib.suppress(Exception):
                    await sink.send_json({
                        "type": "error",
                        "error": {"type": "server_error", "code": "session_failed", "message": str(e)},
                    })
            finally:
                state["sessions"] -= 1
                try:
                    try:
                        await sink.close()
                        if ctl is not None:
                            await ctl.close()
                    finally:
                        lag = loop_lag.close_span(lag_span)
                        if ctl is not None:
                            with contextlib.suppress(Exception):
                                log_session_telemetry(ctl, lag)
                            out_dir = cfg.get("session_log_dir")
                            if out_dir:
                                await persist_session_log(out_dir, ctl)
                            log.info("realtime session %s closed", ctl.session.session_id)
                finally:
                    # also when the handler is cancelled at one of the awaits above (as in ws_endpoint)
                    for c in (und if brains is None else None, ov, tts, tts_multi):
                        if c is not None:
                            c.close()
                    desk.close()

    # the static client is served from the root (index.html, app.js, style.css, worklets/);
    # mounted last so /ws and /health keep precedence
    # App code is served under a content-hash prefix (/v/<ver>/js/main.js ...) and the two HTML entry points are
    # rewritten to point there: a new deploy gets new URLs, so edge caches (Cloudflare) and browsers can never
    # hand out a stale engine/worklet. Relative imports and import.meta.url keep the prefix automatically.
    web = web_dir()
    web_root = web.resolve()
    app.state.asset_version = _asset_version(web)
    # vendor/ and assets/ carry their own hashes (STATIC_VERSIONED_DIRS): unchanged by deploys of app code only
    static_versions = _static_versions(web)
    app.state.static_versions = static_versions
    log.info("asset version %s; %s", app.state.asset_version,
             ", ".join(f"{k} {v}" for k, v in static_versions.items()))
    gzip_cache = GzipCache()

    def _entry(name: str) -> HTMLResponse:
        html = (web / name).read_text(encoding="utf-8")
        ver = app.state.asset_version
        for prefix in ("js/", "css/", "worklets/"):
            html = html.replace(f'src="{prefix}', f'src="v/{ver}/{prefix}').replace(f'href="{prefix}', f'href="v/{ver}/{prefix}')
        for sub, sver in static_versions.items():
            html = html.replace(f'src="{sub}/', f'src="v/{sver}/{sub}/').replace(f'href="{sub}/', f'href="v/{sver}/{sub}/')
            html = html.replace(f'<meta name="alice-{sub}-base" content="{sub}/">',
                                f'<meta name="alice-{sub}-base" content="v/{sver}/{sub}/">')
        return HTMLResponse(html, headers={"Cache-Control": "no-cache"})

    async def _file_response(request: Request, target, cache_control: str) -> Response:
        """``target`` with ``cache_control``; a ``GZIP_MEDIA_TYPES`` file gzip-encoded when the request accepts it."""
        media_type = GZIP_MEDIA_TYPES.get(target.suffix.lower())
        if media_type is None:
            return FileResponse(str(target), headers={"Cache-Control": cache_control})
        headers = {"Cache-Control": cache_control, "Vary": "Accept-Encoding"}
        if not accepts_gzip(request.headers.get("accept-encoding")):
            return FileResponse(str(target), media_type=media_type, headers=headers)
        body, etag = await gzip_cache.get(target)
        headers["ETag"] = etag
        inm = [t.strip() for t in request.headers.get("if-none-match", "").split(",")]
        if etag in inm or "W/" + etag in inm or "*" in inm:
            return Response(status_code=304, headers=headers)
        headers["Content-Encoding"] = "gzip"
        return Response(body, media_type=media_type, headers=headers)

    @app.get("/")
    @app.get("/index.html")
    async def index() -> HTMLResponse:
        return _entry("index.html")

    @app.get("/debug.html")
    async def debug_page() -> HTMLResponse:
        return _entry("debug.html")

    @app.get("/v/{ver}/{path:path}")
    async def versioned(request: Request, ver: str, path: str) -> Response:
        target = (web / path).resolve()
        if not str(target).startswith(str(web_root) + os.sep) or not target.is_file():
            return JSONResponse({"error": "not found"}, status_code=404)
        # Only the current hash of the file's tree may be cached for good. A page loaded before a deploy asks for its
        # old hash and gets today's file: no-store, so no cache keeps the old URL pointing at new bytes.
        current = static_versions.get(target.relative_to(web_root).parts[0], app.state.asset_version)
        return await _file_response(request, target, IMMUTABLE if ver == current else "no-store")

    chars_dir_cfg = os.environ.get("ALICIZATION_CHARACTERS_DIR") or cfg.get("characters_dir")
    chars_root = (
        Path(chars_dir_cfg).expanduser().resolve()
        if chars_dir_cfg
        else (web_root.parent / "deploy" / "data" / "characters").resolve()
)
    char_allowed_exts = frozenset({".json", ".webp", ".png", ".jpg", ".jpeg", ".livliv", ".md", ".txt"})

    @app.get("/characters/{path:path}")
    async def local_character(request: Request, path: str) -> Response:
        """Serve user-fetched on-demand LivLiv characters from the git-ignored local characters directory."""
        if not chars_root.is_dir():
            return JSONResponse({"error": "not found"}, status_code=404, headers={"Cache-Control": "no-store"})
        target = (chars_root / path).resolve()
        if (
            not target.is_relative_to(chars_root)
            or not target.is_file()
            or target.suffix.lower() not in char_allowed_exts
):
            return JSONResponse({"error": "not found"}, status_code=404, headers={"Cache-Control": "no-store"})
        cache_ctl = "private, no-store" if password else "public, max-age=3600"
        resp = await _file_response(request, target, cache_ctl)
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        return resp

    app.mount("/", StaticFiles(directory=str(web), html=True), name="web")
    return app


def run(config_path: str, host: str = "127.0.0.1", port: int = 18800) -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    _cap_blas_threads()
    uvicorn.run(create_app(config_path), host=host, port=port, log_level="info", ws_max_size=8 * 1024 * 1024)
