"""Silero VAD (ONNX) streaming wrapper. 16 kHz, 512-sample frames (32 ms)."""

from __future__ import annotations

import bisect
import logging
import math
import os
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

FRAME = 512
CONTEXT = 64
SAMPLE_RATE = 16000

log = logging.getLogger("silero")

# One onnxruntime session per (model file, intra-op threads, spinning) for the whole process. A VAD object keeps
# its recurrent state and context in Python (``_state`` / ``_context``) and passes them to every ``run``, so the
# session itself is stateless and can serve every connection; ``InferenceSession.run`` is thread-safe (the VAD runs
# on the event-loop thread anyway). Building a session costs ~60 ms (GIL held) and ~9 MiB per WebSocket otherwise.
# The key holds the file's identity (mtime, ctime, size, inode): a model replaced at the same path is used by the
# sessions opened after that (open ones keep the graph they started with), as when each session built its own.
_SESSIONS: dict[tuple[str, int, bool, tuple[int, int, int, int] | None], Any] = {}
_SESSIONS_LOCK = threading.Lock()


def _file_identity(real_path: str) -> tuple[int, int, int, int] | None:
    try:
        st = os.stat(real_path)
    except OSError:
        return None             # building the session raises the error, as without the cache
    return (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino)


def default_threads() -> int:
    """Intra-op threads of the Silero session: ``SILERO_VAD_THREADS`` (default 1, minimum 1).

    One thread is bit-identical to two for this tiny model (+0.02 ms per 32 ms frame), and a second intra-op thread
    busy-waits between frames: with ORT's default spinning it kept about one CPU core busy per connected session."""
    raw = (os.environ.get("SILERO_VAD_THREADS") or "").strip()
    if not raw:
        return 1
    try:
        return max(1, int(raw))
    except ValueError:
        log.warning("SILERO_VAD_THREADS=%r is not an integer; using 1", raw)
        return 1


def _new_session(onnx_path: str, threads: int, allow_spinning: bool) -> Any:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    if not allow_spinning:
        # workers sleep between the 32 ms frames instead of spinning (no effect with a single intra-op thread)
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])


def silero_session(onnx_path: str, threads: int | None = None, *, shared: bool = True) -> Any:
    """The onnxruntime session for ``onnx_path``: ``threads`` None = ``default_threads()``. With more than one
    thread, intra-op spinning is switched off. ``shared`` (default) returns the process-wide session of this
    (real path, threads, spinning, file identity) key, building it once; ``shared=False`` builds a private one."""
    n = default_threads() if threads is None else max(1, int(threads))
    spin = n <= 1          # one thread: ORT's default options, there is no intra-op pool that could spin
    if not shared:
        return _new_session(onnx_path, n, spin)
    real = os.path.realpath(onnx_path)
    key = (real, n, spin, _file_identity(real))
    sess = _SESSIONS.get(key)
    if sess is not None:
        return sess
    with _SESSIONS_LOCK:
        sess = _SESSIONS.get(key)
        if sess is None:
            sess = _new_session(onnx_path, n, spin)
            for k in [k for k in _SESSIONS if k[:3] == key[:3]]:
                del _SESSIONS[k]            # an older version of the same file
            _SESSIONS[key] = sess
    return sess


class SileroVAD:
    def __init__(self, onnx_path: str, threads: int | None = None, *, shared: bool = True):
        # threads None = SILERO_VAD_THREADS (default 1); the session is shared by all VADs of the process
        self._sess = silero_session(onnx_path, threads, shared=shared)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        # Silero v5/v6 ONNX expects the previous 64 samples as context in front of each 512 frame.
        self._context = np.zeros((1, CONTEXT), dtype=np.float32)
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, CONTEXT), dtype=np.float32)

    def describe(self) -> dict[str, Any]:
        """The ``vad.mode`` session-log record."""
        return {"mode": "silero"}

    def __call__(self, frame: np.ndarray) -> float:
        """Return speech probability for one 512-sample float32 frame."""
        if frame.shape[0] != FRAME:
            raise ValueError(f"Silero expects {FRAME} samples, got {frame.shape[0]}")
        x = np.concatenate((self._context, np.ascontiguousarray(frame, dtype=np.float32)[None, :]), axis=1)
        out = self._sess.run(None, {"input": x, "state": self._state, "sr": self._sr})
        self._state = np.ascontiguousarray(out[1], dtype=np.float32)
        self._context = x[:, -CONTEXT:]
        return float(np.asarray(out[0]).reshape(-1)[0])


class StaggeredResetSileroVAD:
    """Silero with periodic state resets, several instances out of phase, output = the largest probability (A3).

    Silero's recurrent state is never cleared in a session; under steady noise it drifts and speech stops being
    detected (./deploy). Here ``instances`` copies of the model each clear their
    state and 64-sample context every ``period_frames`` frames; copy j clears at frames j*period//instances + m*period
    (copy 0 not at frame 0, where all states are fresh anyway), so some copy has always run for at least
    (instances-1)/instances of a period. With 2 instances and 31 frames this is the reference ``ResetStaggered(1)`` of
    the offline experiment frame for frame. The copies share one ONNX session and run as one batch (the batch rows
    are computed independently: identical to running them one by one).
    """

    def __init__(self, onnx_path: str, threads: int | None = None, period_frames: int = 31, instances: int = 2, *,
                 shared: bool = True):
        if period_frames < 2:
            raise ValueError(f"period_frames must be >= 2, got {period_frames}")
        if instances < 1 or instances > period_frames:
            raise ValueError(f"instances must be in 1..period_frames, got {instances}")
        self._sess = silero_session(onnx_path, threads, shared=shared)
        self.period_frames = int(period_frames)
        self.instances = int(instances)
        self._offsets = [j * self.period_frames // self.instances for j in range(self.instances)]
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, self.instances, 128), dtype=np.float32)
        self._context = np.zeros((self.instances, CONTEXT), dtype=np.float32)
        self._i = 0          # frames since construction / reset()

    def describe(self) -> dict[str, Any]:
        return {"mode": "staggered_reset", "period_frames": self.period_frames,
                "period_ms": self.period_frames * FRAME * 1000 // SAMPLE_RATE, "instances": self.instances,
                "offsets_frames": list(self._offsets)}

    def __call__(self, frame: np.ndarray) -> float:
        if frame.shape[0] != FRAME:
            raise ValueError(f"Silero expects {FRAME} samples, got {frame.shape[0]}")
        i = self._i
        if i > 0:
            for j, off in enumerate(self._offsets):
                if i >= off and (i - off) % self.period_frames == 0:
                    self._state[:, j] = 0.0
                    self._context[j] = 0.0
        f = np.ascontiguousarray(frame, dtype=np.float32)[None, :]
        x = np.concatenate((self._context, np.repeat(f, self.instances, axis=0)), axis=1)
        out = self._sess.run(None, {"input": x, "state": self._state, "sr": self._sr})
        self._state = np.array(out[1], dtype=np.float32)          # own copy: rows are zeroed in place above
        self._context = np.ascontiguousarray(x[:, -CONTEXT:])
        self._i = i + 1
        return float(np.max(np.asarray(out[0]).reshape(-1)))


class NoiseFloor:
    """Causal noise-floor estimate in dBFS for the max3 F rule.

    Frame level ``d = 10*log10(mean(x**2) + 1e-10)`` (x in [-1, 1], computed in float64); the floor of frame i is the
    ``percentile``-th percentile (numpy default linear interpolation) of the levels of the previous ``window_frames``
    frames, the current frame excluded; frame 0 uses its own level. Same as the offline ``energy_src``
    (calibration notes).
    """

    def __init__(self, window_frames: int = 94, percentile: float = 10.0):
        if window_frames < 1:
            raise ValueError(f"window_frames must be >= 1, got {window_frames}")
        if not 0.0 <= percentile <= 100.0:
            raise ValueError(f"percentile must be in [0, 100], got {percentile}")
        self.window_frames = int(window_frames)
        self.percentile = float(percentile)
        self.reset()

    def reset(self) -> None:
        self._hist: deque[float] = deque(maxlen=self.window_frames)
        self._sorted: list[float] = []      # the same values, sorted (percentile without numpy call overhead)

    @staticmethod
    def level_db(frame: np.ndarray) -> float:
        f = np.asarray(frame, dtype=np.float64)
        return float(10.0 * np.log10(np.mean(f * f) + 1e-10))

    def _percentile(self) -> float:
        """``np.percentile(self._hist, self.percentile)`` (method 'linear'), same float operations as numpy 2.x."""
        a = self._sorted
        n = len(a)
        q = self.percentile / 100.0
        v = (n - 1) * q                                          # numpy 'linear' get_virtual_index
        lo = math.floor(v)
        g = v - lo
        lo = min(max(lo, 0), n - 1)
        hi = min(lo + 1, n - 1)
        x0, x1 = a[lo], a[hi]
        d = x1 - x0
        return x1 - d * (1.0 - g) if g >= 0.5 else x0 + d * g   # numpy _lerp

    def push_level(self, d: float) -> float:
        """Floor for a frame of level ``d`` (dB), then remember ``d`` for the frames after it."""
        d = float(d)
        floor = self._percentile() if self._hist else d
        if len(self._hist) == self.window_frames:
            old = self._hist[0]
            del self._sorted[bisect.bisect_left(self._sorted, old)]
        self._hist.append(d)
        bisect.insort(self._sorted, d)
        return floor

    def __call__(self, frame: np.ndarray) -> float:
        return self.push_level(self.level_db(frame))


class PlainHoldLimit:
    """max3 T rule: the never-reset Silero may hold a turn on its own for at most ``hold_frames`` frames.

    Per frame (after the F rule): while ``plain >= off`` and every other source is below ``off`` a counter grows,
    otherwise it is cleared. When it exceeds ``hold_frames`` the plain source is muted (output 0) from that frame on,
    until a frame where ``plain < off`` itself; that frame is judged normally. Same as fuse.py ``build()`` (comb, T).
    """

    def __init__(self, hold_frames: int, off: float = 0.35):
        if hold_frames < 0:
            raise ValueError(f"hold_frames must be >= 0, got {hold_frames}")
        self.hold_frames = int(hold_frames)
        self.off = float(off)
        self.reset()

    def reset(self) -> None:
        self._run = 0
        self._muted = False
        self.mutes = 0           # times the limit kicked in
        self.muted_frames = 0    # frames output as 0 because of it

    def __call__(self, plain: float, other: float) -> float:
        if self._muted:
            if plain < self.off:
                self._muted = False
            else:
                self.muted_frames += 1
                return 0.0
        if plain >= self.off and other < self.off:
            self._run += 1
            if self._run > self.hold_frames:
                self._muted = True
                self._run = 0
                self.mutes += 1
                self.muted_frames += 1
                return 0.0
        else:
            self._run = 0
        return plain


class Max3SileroVAD:
    """A3 (``StaggeredResetSileroVAD``) plus a never-reset Silero (= V23 ``SileroVAD``), per-frame max of the three.

    The never-reset copy ("plain") recovers voices that a freshly cleared Silero misses, but its drifted state also
    holds turns open in noise. So it takes part only
      F: while the causal noise floor (``NoiseFloor``) is below ``floor_dbfs`` (None = always), and
      T: until it has held the turn alone for ``plain_hold_frames`` frames (``PlainHoldLimit``; None = no limit);
    output = max(A3, plain after F then T). All copies share one ONNX session and run as one batch: rows
    0..instances-1 are the A3 copies (same schedule as ``StaggeredResetSileroVAD``), the last row is plain.
    Offline reference ``A_max3F``: calibration notes ``SileroBank`` + fuse.py (comb, F -30, T 8).
    ``hold_threshold`` is the T rule's ``off`` (V23 endpoint.end_threshold 0.35).
    """

    def __init__(self, onnx_path: str, threads: int | None = None, period_frames: int = 31, instances: int = 2,
                 floor_dbfs: float | None = -30.0, plain_hold_frames: int | None = 8,
                 floor_window_frames: int = 94, floor_percentile: float = 10.0, hold_threshold: float = 0.35, *,
                 shared: bool = True):
        if period_frames < 2:
            raise ValueError(f"period_frames must be >= 2, got {period_frames}")
        if instances < 1 or instances > period_frames:
            raise ValueError(f"instances must be in 1..period_frames, got {instances}")
        self._sess = silero_session(onnx_path, threads, shared=shared)
        self.period_frames = int(period_frames)
        self.instances = int(instances)
        self._rows = self.instances + 1
        self._offsets = [j * self.period_frames // self.instances for j in range(self.instances)]
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.floor_dbfs = None if floor_dbfs is None else float(floor_dbfs)
        self._floor = NoiseFloor(floor_window_frames, floor_percentile) if self.floor_dbfs is not None else None
        self._hold = PlainHoldLimit(plain_hold_frames, hold_threshold) if plain_hold_frames is not None else None
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, self._rows, 128), dtype=np.float32)
        self._context = np.zeros((self._rows, CONTEXT), dtype=np.float32)
        self._i = 0                  # frames since construction / reset()
        self._floor_muted = 0        # frames where the F rule kept plain out
        if self._floor is not None:
            self._floor.reset()
        if self._hold is not None:
            self._hold.reset()

    def describe(self) -> dict[str, Any]:
        return {"mode": "max3", "period_frames": self.period_frames,
                "period_ms": self.period_frames * FRAME * 1000 // SAMPLE_RATE, "instances": self.instances,
                "offsets_frames": list(self._offsets), "floor_dbfs": self.floor_dbfs,
                "plain_hold_frames": None if self._hold is None else self._hold.hold_frames,
                "floor_window_frames": None if self._floor is None else self._floor.window_frames,
                "floor_percentile": None if self._floor is None else self._floor.percentile}

    def stats(self) -> dict[str, Any]:
        """Counters since construction / reset()."""
        return {"mode": "max3", "frames": self._i, "plain_floor_muted_frames": self._floor_muted,
                "plain_hold_mutes": 0 if self._hold is None else self._hold.mutes,
                "plain_hold_muted_frames": 0 if self._hold is None else self._hold.muted_frames}

    def __call__(self, frame: np.ndarray) -> float:
        if frame.shape[0] != FRAME:
            raise ValueError(f"Silero expects {FRAME} samples, got {frame.shape[0]}")
        i = self._i
        if i > 0:
            for j, off in enumerate(self._offsets):
                if i >= off and (i - off) % self.period_frames == 0:
                    self._state[:, j] = 0.0
                    self._context[j] = 0.0
        f = np.ascontiguousarray(frame, dtype=np.float32)[None, :]
        x = np.concatenate((self._context, np.repeat(f, self._rows, axis=0)), axis=1)
        out = self._sess.run(None, {"input": x, "state": self._state, "sr": self._sr})
        self._state = np.array(out[1], dtype=np.float32)          # own copy: rows are zeroed in place above
        self._context = np.ascontiguousarray(x[:, -CONTEXT:])
        self._i = i + 1
        pr = np.asarray(out[0]).reshape(-1)
        a3 = float(np.max(pr[: self.instances]))
        plain = float(pr[self.instances])
        if self._floor is not None and self._floor(frame) >= self.floor_dbfs:
            plain = 0.0
            self._floor_muted += 1
        if self._hold is not None:
            plain = self._hold(plain, a3)
        return max(a3, plain)


@dataclass
class VadConfig:
    """Top-level ``vad:`` block of a pipeline config. Off (the default) = one plain ``SileroVAD`` (V23)."""

    staggered_reset: bool = False
    period_ms: float = 992.0      # 31 frames of 32 ms
    instances: int = 2
    # max3 (Max3SileroVAD): A3 copies (period_ms / instances above) + a never-reset Silero under the F / T rules
    max3: bool = False
    floor_dbfs: float | None = -30.0
    plain_hold_frames: int | None = 8
    floor_window_frames: int = 94
    floor_percentile: float = 10.0
    # vad.word_layer (turn/word_layer.py WordLayerConfig): None = off; the controller builds its turn detector with it
    word_layer: Any = None

    @property
    def period_frames(self) -> int:
        return max(2, round(self.period_ms * SAMPLE_RATE / FRAME / 1000.0))

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> VadConfig:
        """``vad: {staggered_reset: {enabled: bool, period_ms: 992, instances: 2},
        max3: {enabled: bool, floor_dbfs: -30.0 | null, plain_hold_frames: 8 | null, floor_window_frames: 94,
        floor_percentile: 10}, word_layer: {enabled: bool, mode: punion | sunion, ...}}``; missing = off. max3 on
        does not need staggered_reset.enabled (it takes only its period_ms / instances). word_layer: see
        turn/word_layer.py ``WordLayerConfig`` (parsed here so a bad block stops start-up; None when off)."""
        v = dict((cfg or {}).get("vad") or {})
        unknown = set(v) - {"staggered_reset", "max3", "word_layer"}
        if unknown:
            raise ValueError(f"unknown vad keys: {sorted(unknown)}")
        sr = dict(v.get("staggered_reset") or {})
        unknown = set(sr) - {"enabled", "period_ms", "instances"}
        if unknown:
            raise ValueError(f"unknown vad.staggered_reset keys: {sorted(unknown)}")
        mx = dict(v.get("max3") or {})
        unknown = set(mx) - {"enabled", "floor_dbfs", "plain_hold_frames", "floor_window_frames", "floor_percentile"}
        if unknown:
            raise ValueError(f"unknown vad.max3 keys: {sorted(unknown)}")
        fd = mx.get("floor_dbfs", -30.0)
        ph = mx.get("plain_hold_frames", 8)
        out = cls(staggered_reset=bool(sr.get("enabled", False)), period_ms=float(sr.get("period_ms", 992.0)),
                  instances=int(sr.get("instances", 2)), max3=bool(mx.get("enabled", False)),
                  floor_dbfs=None if fd is None else float(fd), plain_hold_frames=None if ph is None else int(ph),
                  floor_window_frames=int(mx.get("floor_window_frames", 94)),
                  floor_percentile=float(mx.get("floor_percentile", 10.0)))
        # bad max3 values stop start-up here instead of failing at the first session
        if out.floor_window_frames < 1:
            raise ValueError(f"vad.max3.floor_window_frames must be >= 1, got {out.floor_window_frames}")
        if not 0.0 <= out.floor_percentile <= 100.0:
            raise ValueError(f"vad.max3.floor_percentile must be in [0, 100], got {out.floor_percentile}")
        if out.plain_hold_frames is not None and out.plain_hold_frames < 0:
            raise ValueError(f"vad.max3.plain_hold_frames must be >= 0 or null, got {out.plain_hold_frames}")
        if v.get("word_layer") is not None:
            from alicization.turn.word_layer import WordLayerConfig

            wl = WordLayerConfig.from_dict(v["word_layer"])
            out.word_layer = wl if wl.enabled else None
        return out


def build_vad(onnx_path: str, vcfg: VadConfig | None = None,
              plain: Callable[[str], Callable[[np.ndarray], float]] | None = None) -> Callable[[np.ndarray], float]:
    """The session's VAD. Off: ``plain(onnx_path)`` (default ``SileroVAD``; callers pass their module's name so a
    test can replace it), exactly the V23 construction. max3 wins over staggered_reset when both are on."""
    if vcfg is not None and vcfg.max3:
        return Max3SileroVAD(onnx_path, period_frames=vcfg.period_frames, instances=vcfg.instances,
                             floor_dbfs=vcfg.floor_dbfs, plain_hold_frames=vcfg.plain_hold_frames,
                             floor_window_frames=vcfg.floor_window_frames, floor_percentile=vcfg.floor_percentile)
    if vcfg is None or not vcfg.staggered_reset:
        return (plain or SileroVAD)(onnx_path)
    return StaggeredResetSileroVAD(onnx_path, period_frames=vcfg.period_frames, instances=vcfg.instances)
