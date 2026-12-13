"""VoxTurn v1 as the end-of-turn model of Chinese turns (internal architecture).

VoxTurn v1 (CC BY-NC 4.0, Qwen3-ASR-0.6B backbone) runs in its own GPU process (turn/voxturn_worker.py); the server
asks it synchronously over a unix socket, like it calls smart-turn in-process. This module holds what the server side
needs and nothing that imports torch:

* ``TurnModelConfig``: ``controller.turn_model`` (unknown keys raise, like ``pause_policy``);
* the wire protocol shared with the worker (length-prefixed frames as ipc/framing.py: a JSON frame, and for ``score``
  a second frame of raw float32 samples);
* ``VoxTurnClient.predict(audio) -> p_eot``: a blocking client with a whole-request timeout, reconnecting after a
  broken connection and resting (cooldown) after consecutive failures, so a dead worker costs no timeout per frame;
* ``TurnModelRouter``: the controller's score_fn when ``turn_model`` is configured. It picks the model of each end-of-turn
  candidate once (VoxTurn for the configured languages, else smart-turn) and returns an ``endpoint.TurnScore`` carrying
  the model's own threshold / re-check interval; a failed VoxTurn call falls back to smart-turn for that judgement.
"""

from __future__ import annotations

import json
import logging
import socket
import struct
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from alicization.ipc.framing import KIND_JSON, MAX_FRAME, encode_json
from alicization.turn.endpoint import TurnScore

log = logging.getLogger(__name__)

SR = 16000
WINDOW_SAMPLES = 8 * SR          # the model hears the last 8 s (voxturn.fit_window); only those are sent
KIND_F32 = 2                     # raw float32 little-endian mono samples (follows a ``score`` JSON frame)
_LEN = struct.Struct("<I")

MODEL_VOXTURN = "voxturn"
MODEL_SMART_TURN = "smart_turn"
MODEL_FALLBACK = "smart_turn_fallback"


# ---------------------------------------------------------------------------------------------------------- config
def _parse_params(m: Any, name: str, default_thr: float, default_recheck: float) -> tuple[float, float]:
    if not isinstance(m, dict):
        raise ValueError(f"{name} must be a mapping")
    unknown = set(m) - {"complete_threshold", "recheck_interval_ms"}
    if unknown:
        raise ValueError(f"unknown {name} keys: {sorted(unknown)}")
    thr = m.get("complete_threshold", default_thr)
    rec = m.get("recheck_interval_ms", default_recheck)
    if isinstance(thr, bool) or not isinstance(thr, (int, float)) or not (0.0 < float(thr) <= 1.0):
        raise ValueError(f"{name}.complete_threshold must be in (0, 1], got {thr!r}")
    if isinstance(rec, bool) or not isinstance(rec, (int, float)) or float(rec) <= 0.0:
        raise ValueError(f"{name}.recheck_interval_ms must be > 0, got {rec!r}")
    return float(thr), float(rec)


@dataclass
class VoxTurnConfig:
    socket: str
    languages: list[str] = field(default_factory=lambda: ["zh"])
    complete_threshold: float = 0.7
    recheck_interval_ms: float = 200.0
    timeout_ms: float = 150.0
    cooldown_s: float = 5.0      # after consecutive failures: no call for this long (smart-turn is used meanwhile)
    # Optional per-language (complete_threshold, recheck_interval_ms) overrides (V26 M-A4)
    per_language: dict[str, tuple[float, float]] = field(default_factory=dict)
    # Optional (complete_threshold, recheck_interval_ms) for auto sessions with no language prior yet (Turn 1)
    auto_no_prior: tuple[float, float] | None = None


@dataclass
class TurnModelConfig:
    voxturn: VoxTurnConfig | None = None

    @classmethod
    def from_config(cls, d: dict[str, Any] | None) -> TurnModelConfig | None:
        """``controller.turn_model``; None / {} = not configured (V23 behaviour)."""
        if not d:
            return None
        unknown = set(d) - {"voxturn"}
        if unknown:
            raise ValueError(f"unknown controller.turn_model keys: {sorted(unknown)}")
        v = d.get("voxturn")
        if not v:
            return cls(voxturn=None)
        known = {"socket", "languages", "complete_threshold", "recheck_interval_ms", "timeout_ms", "cooldown_s",
                 "per_language", "auto_no_prior"}
        unknown = set(v) - known
        if unknown:
            raise ValueError(f"unknown controller.turn_model.voxturn keys: {sorted(unknown)}")
        if not v.get("socket"):
            raise ValueError("controller.turn_model.voxturn.socket is required")
        langs = v.get("languages", ["zh"])
        if isinstance(langs, str) or not all(isinstance(x, str) for x in langs):
            raise ValueError(f"controller.turn_model.voxturn.languages must be a list of language codes, got {langs!r}")
        def_thr = float(v.get("complete_threshold", 0.7))
        def_rec = float(v.get("recheck_interval_ms", 200.0))
        per_lang: dict[str, tuple[float, float]] = {}
        pl_raw = v.get("per_language")
        if pl_raw is not None:
            if not isinstance(pl_raw, dict):
                raise ValueError("controller.turn_model.voxturn.per_language must be a mapping")
            for k, val in pl_raw.items():
                per_lang[str(k)] = _parse_params(val, f"controller.turn_model.voxturn.per_language.{k}",
                                                 def_thr, def_rec)
        anp_raw = v.get("auto_no_prior")
        anp = None
        if anp_raw is not None:
            anp = _parse_params(anp_raw, "controller.turn_model.voxturn.auto_no_prior", def_thr, def_rec)
        return cls(voxturn=VoxTurnConfig(socket=str(v["socket"]), languages=list(langs),
                                         complete_threshold=def_thr, recheck_interval_ms=def_rec,
                                         timeout_ms=float(v.get("timeout_ms", 150.0)),
                                         cooldown_s=float(v.get("cooldown_s", 5.0)),
                                         per_language=per_lang, auto_no_prior=anp))


# ---------------------------------------------------------------------------------------------------------- wire
def send_frame(sock: socket.socket, kind: int, body: bytes) -> None:
    sock.sendall(_LEN.pack(len(body) + 1) + bytes([kind]) + body)


def _recv_exact(sock: socket.socket, n: int, deadline: float | None) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        if deadline is not None:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("voxturn: timed out")
            sock.settimeout(left)
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("voxturn: connection closed")
        buf += chunk
    return bytes(buf)


def recv_frame(sock: socket.socket, deadline: float | None = None) -> tuple[int, bytes]:
    (length,) = _LEN.unpack(_recv_exact(sock, _LEN.size, deadline))
    if length < 1 or length > MAX_FRAME:
        raise ValueError(f"voxturn: bad frame length {length}")
    body = _recv_exact(sock, length, deadline)
    return body[0], body[1:]


def recv_json(sock: socket.socket, deadline: float | None = None) -> dict[str, Any]:
    kind, body = recv_frame(sock, deadline)
    if kind != KIND_JSON:
        raise ValueError(f"voxturn: expected a JSON frame, got kind {kind}")
    return json.loads(body.decode("utf-8"))


def score_request(rid: int, audio: np.ndarray) -> bytes:
    """The two frames of a ``score`` request (the last 8 s of 16 kHz mono audio as float32)."""
    a = np.ascontiguousarray(np.asarray(audio, np.float32)[-WINDOW_SAMPLES:], dtype="<f4")
    body = a.tobytes()
    return (encode_json({"id": rid, "op": "score", "n": int(a.size), "sr": SR})
            + _LEN.pack(len(body) + 1) + bytes([KIND_F32]) + body)


# ---------------------------------------------------------------------------------------------------------- client
class VoxTurnUnavailable(RuntimeError):
    """The worker could not answer (not running, timed out, failed, or resting after failures)."""


class VoxTurnClient:
    """Blocking client of one worker socket. ``predict`` raises ``VoxTurnUnavailable`` on any failure; the caller falls
    back. A failure closes the connection (a late answer must not be read as the next one) and the next call reconnects;
    after ``fail_streak`` consecutive failures no call is attempted for ``cooldown_s``."""

    fail_streak = 2

    def __init__(self, path: str, timeout_ms: float = 150.0, cooldown_s: float = 5.0,
                 clock: Callable[[], float] = time.monotonic):
        self.path = path
        self.timeout_s = float(timeout_ms) / 1000.0
        self.cooldown_s = float(cooldown_s)
        self.clock = clock
        self._sock: socket.socket | None = None
        self._lock = threading.Lock()
        self._rid = 0
        self._fails = 0
        self._rest_until = 0.0
        self.state = "unknown"          # unknown | up | down (last attempt) - /health
        self.last_error: str | None = None
        self.last_model_ms: float | None = None
        self.n_ok = 0
        self.n_fail = 0

    # -- connection
    def _connect(self, deadline: float) -> socket.socket:
        from alicization.ipc.uds import af_unix_path
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            s.settimeout(max(1e-3, deadline - time.monotonic()))
            s.connect(af_unix_path(self.path))
        except Exception:
            s.close()
            raise
        return s

    def close(self) -> None:
        with self._lock:
            self._drop()

    def _drop(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def resting(self) -> bool:
        return self.clock() < self._rest_until

    # -- requests
    def _call(self, payload: bytes, rid: int, timeout_s: float) -> dict[str, Any]:
        if self.resting():
            raise VoxTurnUnavailable("cooldown")
        deadline = time.monotonic() + timeout_s
        try:
            if self._sock is None:
                self._sock = self._connect(deadline)
            self._sock.settimeout(max(1e-3, deadline - time.monotonic()))
            self._sock.sendall(payload)
            r = recv_json(self._sock, deadline)
            if r.get("id") != rid:
                raise ValueError(f"voxturn: answer to request {r.get('id')!r}, expected {rid}")
            if r.get("error"):
                raise RuntimeError(f"voxturn worker: {r['error']}")
        except Exception as e:
            self._drop()
            self._fails += 1
            self.n_fail += 1
            self.state = "down"
            self.last_error = f"{type(e).__name__}: {e}"
            if self._fails >= self.fail_streak:
                self._rest_until = self.clock() + self.cooldown_s
            raise VoxTurnUnavailable(self.last_error) from e
        self._fails = 0
        self.n_ok += 1
        self.state = "up"
        return r

    def predict(self, audio: np.ndarray) -> float:
        """P(end of turn) of the last 8 s of ``audio`` (16 kHz mono float)."""
        with self._lock:
            self._rid += 1
            r = self._call(score_request(self._rid, audio), self._rid, self.timeout_s)
        self.last_model_ms = r.get("model_ms")
        return float(r["p_eot"])

    def score(self, audio: np.ndarray) -> dict[str, Any]:
        """The whole ``score`` answer (p_eot, model_ms) - for measurements."""
        with self._lock:
            self._rid += 1
            return self._call(score_request(self._rid, audio), self._rid, self.timeout_s)

    def ping(self, timeout_ms: float | None = None) -> bool:
        """One ``ping`` (no cooldown check, so a probe can find a restarted worker); updates ``state``."""
        with self._lock:
            self._rid += 1
            rest, self._rest_until = self._rest_until, 0.0
            try:
                self._call(encode_json({"id": self._rid, "op": "ping"}), self._rid,
                           (timeout_ms if timeout_ms is not None else max(1000.0, self.timeout_s * 1000)) / 1000.0)
                return True
            except VoxTurnUnavailable:
                self._rest_until = max(self._rest_until, rest)
                return False

    def info(self, timeout_ms: float = 2000.0) -> dict[str, Any]:
        with self._lock:
            self._rid += 1
            rest, self._rest_until = self._rest_until, 0.0
            try:
                return self._call(encode_json({"id": self._rid, "op": "info"}), self._rid, timeout_ms / 1000.0)
            finally:
                self._rest_until = max(self._rest_until, rest)


# ---------------------------------------------------------------------------------------------------------- routing
def uses_voxturn(input_language: str, session_language: str | None, languages: list[str],
                 *, auto_no_prior: tuple[float, float] | None = None) -> bool:
    """The routing rule (internal architecture): a session whose input language is one of ``languages``,
    an ``auto`` session whose recent longer user turns are in one of them, or an ``auto`` session without a prior
    (or in an unconfigured language) when ``auto_no_prior`` is configured."""
    if input_language in languages:
        return True
    if input_language == "auto":
        if session_language is not None and session_language in languages:
            return True
        if auto_no_prior is not None:
            return True
    return False


def resolve_voxturn_route(cfg: VoxTurnConfig, input_language: str,
                          session_language: str | None) -> tuple[bool, float, float]:
    """Return ``(use_voxturn, complete_threshold, recheck_interval_ms)`` for a turn candidate.

    * Explicit language (``input_language != "auto"``): uses ``per_language[lang]`` if present, else default
      ``(complete_threshold, recheck_interval_ms)`` if ``lang in languages``, else ``(False, 0, 0)``.
    * ``input_language == "auto"``: if ``session_language`` matches ``per_language`` or ``languages``, uses that
      language's parameters; otherwise uses ``auto_no_prior`` when configured, else ``(False, 0, 0)``.
    """
    if input_language != "auto":
        if input_language in cfg.languages:
            thr, rec = cfg.per_language.get(input_language, (cfg.complete_threshold, cfg.recheck_interval_ms))
            return True, thr, rec
        return False, 0.0, 0.0
    if session_language is not None and session_language in cfg.languages:
        thr, rec = cfg.per_language.get(session_language, (cfg.complete_threshold, cfg.recheck_interval_ms))
        return True, thr, rec
    if cfg.auto_no_prior is not None:
        return True, cfg.auto_no_prior[0], cfg.auto_no_prior[1]
    return False, 0.0, 0.0


class TurnModelRouter:
    """score_fn of the endpoint detector when ``controller.turn_model`` is configured.

    ``candidate_key()`` identifies the current end-of-turn candidate (the detector's turn start and input revision):
    the model (and per-language threshold / recheck interval) is chosen once at its first judgement and kept for the
    whole candidate; only a failed VoxTurn call is replaced, for that judgement, by smart-turn at smart-turn's own
    threshold and interval."""

    log_every_s = 30.0

    def __init__(self, cfg: VoxTurnConfig, smart_turn: Callable[[np.ndarray], float] | None,
                 client: VoxTurnClient | None, use_voxturn: Callable[[], bool],
                 candidate_key: Callable[[], Any], st_threshold: float, st_recheck_ms: float,
                 clock: Callable[[], float] = time.monotonic,
                 route_fn: Callable[[], tuple[bool, float, float]] | None = None):
        self.cfg = cfg
        self.smart_turn = smart_turn
        self.client = client
        self.use_voxturn = use_voxturn
        self.route_fn = route_fn
        self.candidate_key = candidate_key
        self.st_threshold = float(st_threshold)
        self.st_recheck_ms = float(st_recheck_ms)
        self.clock = clock
        self._key: Any = object()
        self._model = MODEL_SMART_TURN
        self._vt_threshold = float(cfg.complete_threshold)
        self._vt_recheck_ms = float(cfg.recheck_interval_ms)
        self._last_log = -1e18
        self._suppressed = 0
        self.n_voxturn_calls = 0
        self.n_smart_turn_calls = 0
        self.n_fallback = 0
        self.candidate_fallback_seen = False

    @property
    def fallback_rate(self) -> float:
        return (self.n_fallback / self.n_voxturn_calls) if self.n_voxturn_calls else 0.0

    def _smart(self, audio: np.ndarray, model: str) -> TurnScore:
        if self.smart_turn is None:
            raise RuntimeError("no smart-turn scorer")
        self.n_smart_turn_calls += 1
        return TurnScore(float(self.smart_turn(audio)), model, self.st_threshold, self.st_recheck_ms)

    def score_for(self, audio: np.ndarray, key: Any,
                  route_override: tuple[bool, float, float] | None = None) -> TurnScore:
        """Thread-safe scoring entry point using a caller-snapshotted candidate key and optional route tuple."""
        if key != self._key:
            self._key = key
            self.candidate_fallback_seen = False
            if self.client is None:
                self._model = MODEL_SMART_TURN
            elif route_override is not None:
                use, thr, rec = route_override
                self._model = MODEL_VOXTURN if use else MODEL_SMART_TURN
                if use:
                    self._vt_threshold = float(thr)
                    self._vt_recheck_ms = float(rec)
            elif self.route_fn is not None:
                use, thr, rec = self.route_fn()
                self._model = MODEL_VOXTURN if use else MODEL_SMART_TURN
                if use:
                    self._vt_threshold = float(thr)
                    self._vt_recheck_ms = float(rec)
            else:
                self._model = MODEL_VOXTURN if self.use_voxturn() else MODEL_SMART_TURN
                self._vt_threshold = float(self.cfg.complete_threshold)
                self._vt_recheck_ms = float(self.cfg.recheck_interval_ms)
        if self._model != MODEL_VOXTURN:
            return self._smart(audio, MODEL_SMART_TURN)
        self.n_voxturn_calls += 1
        try:
            p = self.client.predict(audio)
        except Exception as e:  # noqa: BLE001 - any failure: this judgement is smart-turn's
            self.n_fallback += 1
            self.candidate_fallback_seen = True
            self._log_fallback(e)
            return self._smart(audio, MODEL_FALLBACK)
        return TurnScore(p, MODEL_VOXTURN, self._vt_threshold, self._vt_recheck_ms)

    def __call__(self, audio: np.ndarray) -> TurnScore:
        return self.score_for(audio, self.candidate_key())

    def _log_fallback(self, e: Exception) -> None:
        now = self.clock()
        if now - self._last_log < self.log_every_s:
            self._suppressed += 1
            return
        more = f" ({self._suppressed} more since the last message)" if self._suppressed else ""
        log.warning("voxturn unavailable, smart-turn used for this judgement: %s%s", e, more)
        self._last_log = now
        self._suppressed = 0
