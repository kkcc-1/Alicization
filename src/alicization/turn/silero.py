"""Silero VAD (ONNX) streaming wrapper. 16 kHz, 512-sample frames (32 ms)."""

from __future__ import annotations

import bisect
import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

FRAME = 512
CONTEXT = 64
SAMPLE_RATE = 16000


class SileroVAD:
    def __init__(self, onnx_path: str, threads: int = 2):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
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
    detected. Here ``instances`` copies of the model each clear their
    state and 64-sample context every ``period_frames`` frames; copy j clears at frames j*period//instances + m*period
    (copy 0 not at frame 0, where all states are fresh anyway), so some copy has always run for at least
    (instances-1)/instances of a period. With 2 instances and 31 frames this is the reference ``ResetStaggered(1)`` of
    the offline experiment frame for frame. The copies share one ONNX session and run as one batch (the batch rows
    are computed independently: identical to running them one by one).
    """

    def __init__(self, onnx_path: str, threads: int = 2, period_frames: int = 31, instances: int = 2):
        import onnxruntime as ort

        if period_frames < 2:
            raise ValueError(f"period_frames must be >= 2, got {period_frames}")
        if instances < 1 or instances > period_frames:
            raise ValueError(f"instances must be in 1..period_frames, got {instances}")
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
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
    (periodic LSTM state reset).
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
    """``StaggeredResetSileroVAD`` plus a never-reset ``SileroVAD``, taking per-frame max of the three.

    The never-reset copy ("plain") recovers voices that a freshly cleared Silero misses, but its drifted state also
    holds turns open in noise. So it takes part only
      F: while the causal noise floor (``NoiseFloor``) is below ``floor_dbfs`` (None = always), and
      T: until it has held the turn alone for ``plain_hold_frames`` frames (``PlainHoldLimit``; None = no limit);
    output = max(A3, plain after F then T). All copies share one ONNX session and run as one batch: rows
    0..instances-1 are the A3 copies (same schedule as ``StaggeredResetSileroVAD``), the last row is plain.
    Combines three staggered/persistent Silero instances with an RMS floor gate and hysteresis hold.
    ``hold_threshold`` matches the endpoint off threshold (default 0.35).
    """

    def __init__(self, onnx_path: str, threads: int = 2, period_frames: int = 31, instances: int = 2,
                 floor_dbfs: float | None = -30.0, plain_hold_frames: int | None = 8,
                 floor_window_frames: int = 94, floor_percentile: float = 10.0, hold_threshold: float = 0.35):
        import onnxruntime as ort

        if period_frames < 2:
            raise ValueError(f"period_frames must be >= 2, got {period_frames}")
        if instances < 1 or instances > period_frames:
            raise ValueError(f"instances must be in 1..period_frames, got {instances}")
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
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


class SpeechEnergyGate:
    """Causal noise-floor-adaptive speech energy gate (O(1) per 32 ms frame).

    In quiet rooms (causal ambient floor < ``floor_dbfs``) the gate is transparent so soft / far-field callers
    pass unaffected. Once ambient background noise is present (ambient floor >= ``floor_dbfs``), frames are
    allowed only while the sliding ``rms_window_frames`` linear-power RMS reaches ``min_speech_dbfs``.

    Ambient floor estimation excludes pure digital-zero padding (``<= silence_ignore_dbfs``, e.g. pre-connect
    silence) so initial zeros do not blind the gate to background noise, and—once seeded—updates only on
    non-speech frames (``vad_prob < floor_speech_max_prob``) so sustained soft speech in a quiet room never
    elevates the floor and cuts itself off. Note: on frame 0 with zero prior room-noise samples, a soft caller
    and same-level background speech are acoustically indistinguishable until a quiet non-speech frame is observed.
    """

    def __init__(self, min_speech_dbfs: float = -29.0, floor_dbfs: float = -62.0,
                 rms_window_frames: int = 10, floor_window_frames: int = 188, floor_percentile: float = 25.0,
                 silence_ignore_dbfs: float = -90.0, floor_speech_max_prob: float = 0.35):
        if rms_window_frames < 1:
            raise ValueError(f"rms_window_frames must be >= 1, got {rms_window_frames}")
        if floor_window_frames < 1:
            raise ValueError(f"floor_window_frames must be >= 1, got {floor_window_frames}")
        if not 0.0 <= floor_percentile <= 100.0:
            raise ValueError(f"floor_percentile must be in [0, 100], got {floor_percentile}")
        if not 0.0 <= floor_speech_max_prob <= 1.0:
            raise ValueError(f"floor_speech_max_prob must be in [0, 1], got {floor_speech_max_prob}")
        self.min_speech_dbfs = float(min_speech_dbfs)
        self.floor_dbfs = float(floor_dbfs)
        self.rms_window_frames = int(rms_window_frames)
        self.silence_ignore_dbfs = float(silence_ignore_dbfs)
        self.floor_speech_max_prob = float(floor_speech_max_prob)
        self._floor = NoiseFloor(floor_window_frames, floor_percentile)
        self.reset()

    def reset(self) -> None:
        self._floor.reset()
        self._pows: deque[float] = deque(maxlen=self.rms_window_frames)
        self._pow_sum: float = 0.0
        self._has_floor: bool = False
        self._cur_floor: float = -100.0
        self.last_allowed: bool = True
        self.frames: int = 0
        self.gated_frames: int = 0

    def describe(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "min_speech_dbfs": self.min_speech_dbfs,
            "floor_dbfs": self.floor_dbfs,
            "rms_window_frames": self.rms_window_frames,
            "floor_window_frames": self._floor.window_frames,
            "floor_percentile": self._floor.percentile,
            "silence_ignore_dbfs": self.silence_ignore_dbfs,
            "floor_speech_max_prob": self.floor_speech_max_prob,
        }

    def stats(self) -> dict[str, Any]:
        return {"frames": self.frames, "gated_frames": self.gated_frames}

    def allow(self, frame: np.ndarray, vad_prob: float | None = None) -> bool:
        f = np.asarray(frame, dtype=np.float64)
        pw = float(np.mean(f * f)) if f.size else 0.0
        db = float(10.0 * np.log10(pw + 1e-10))
        if db > self.silence_ignore_dbfs:
            if not self._has_floor or vad_prob is None or vad_prob < self.floor_speech_max_prob:
                self._cur_floor = self._floor.push_level(db)
                self._has_floor = True
        if len(self._pows) == self.rms_window_frames:
            self._pow_sum -= self._pows[0]
        self._pows.append(pw)
        self._pow_sum += pw
        rms_db = float(10.0 * np.log10(max(self._pow_sum / len(self._pows), 0.0) + 1e-10))
        allowed = (not self._has_floor) or (self._cur_floor < self.floor_dbfs) or (rms_db >= self.min_speech_dbfs)
        self.last_allowed = allowed
        self.frames += 1
        if not allowed:
            self.gated_frames += 1
        return allowed


class GatedVAD:
    """Wraps a streaming VAD with ``SpeechEnergyGate``. Always advances the inner VAD to keep recurrent state
    warm, zeroing output probability on gated frames and exposing ``speech_gate_allowed()`` for downstream sync."""

    def __init__(self, inner: Callable[[np.ndarray], float], gate: SpeechEnergyGate):
        self.inner = inner
        self.gate = gate

    def reset(self) -> None:
        self.gate.reset()
        reset_fn = getattr(self.inner, "reset", None)
        if callable(reset_fn):
            reset_fn()

    def speech_gate_allowed(self) -> bool:
        return self.gate.last_allowed

    def describe(self) -> dict[str, Any]:
        desc_fn = getattr(self.inner, "describe", None)
        base = dict(desc_fn()) if callable(desc_fn) else {"mode": "custom"}
        base["speech_gate"] = self.gate.describe()
        return base

    def stats(self) -> dict[str, Any]:
        st_fn = getattr(self.inner, "stats", None)
        base = dict(st_fn()) if callable(st_fn) else {}
        base["speech_gate"] = self.gate.stats()
        return base

    def __call__(self, frame: np.ndarray) -> float:
        prob = float(self.inner(frame))
        return prob if self.gate.allow(frame, vad_prob=prob) else 0.0


@dataclass
class SpeechGateConfig:
    """Optional ``vad.speech_gate`` block. Off by default (identical to prior behavior)."""

    enabled: bool = False
    min_speech_dbfs: float = -29.0
    floor_dbfs: float = -62.0
    rms_window_frames: int = 10
    floor_window_frames: int = 188
    floor_percentile: float = 25.0
    silence_ignore_dbfs: float = -90.0
    floor_speech_max_prob: float = 0.35

    @classmethod
    def from_dict(cls, m: dict[str, Any] | None) -> SpeechGateConfig:
        d = dict(m or {})
        unknown = set(d) - {"enabled", "min_speech_dbfs", "floor_dbfs", "rms_window_frames",
                            "floor_window_frames", "floor_percentile", "silence_ignore_dbfs",
                            "floor_speech_max_prob"}
        if unknown:
            raise ValueError(f"unknown vad.speech_gate keys: {sorted(unknown)}")
        out = cls(
            enabled=bool(d.get("enabled", False)),
            min_speech_dbfs=float(d.get("min_speech_dbfs", -29.0)),
            floor_dbfs=float(d.get("floor_dbfs", -62.0)),
            rms_window_frames=int(d.get("rms_window_frames", 10)),
            floor_window_frames=int(d.get("floor_window_frames", 188)),
            floor_percentile=float(d.get("floor_percentile", 25.0)),
            silence_ignore_dbfs=float(d.get("silence_ignore_dbfs", -90.0)),
            floor_speech_max_prob=float(d.get("floor_speech_max_prob", 0.35)),
        )
        if out.rms_window_frames < 1:
            raise ValueError(f"vad.speech_gate.rms_window_frames must be >= 1, got {out.rms_window_frames}")
        if out.floor_window_frames < 1:
            raise ValueError(f"vad.speech_gate.floor_window_frames must be >= 1, got {out.floor_window_frames}")
        if not 0.0 <= out.floor_percentile <= 100.0:
            raise ValueError(f"vad.speech_gate.floor_percentile must be in [0, 100], got {out.floor_percentile}")
        if not 0.0 <= out.floor_speech_max_prob <= 1.0:
            raise ValueError(f"vad.speech_gate.floor_speech_max_prob must be in [0, 1], got {out.floor_speech_max_prob}")
        return out


@dataclass
class VadConfig:
    """Top-level ``vad:`` block of a pipeline config. Off (the default) = one plain ``SileroVAD``."""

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
    # vad.speech_gate (SpeechGateConfig): None = off; wraps VAD + syncs with word_layer when enabled
    speech_gate: SpeechGateConfig | None = None

    @property
    def period_frames(self) -> int:
        return max(2, round(self.period_ms * SAMPLE_RATE / FRAME / 1000.0))

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None) -> VadConfig:
        """``vad: {staggered_reset: {enabled: bool, period_ms: 992, instances: 2},
        max3: {enabled: bool, floor_dbfs: -30.0 | null, plain_hold_frames: 8 | null, floor_window_frames: 94,
        floor_percentile: 10}, speech_gate: {enabled: bool, ...}, word_layer: {enabled: bool, mode: punion | sunion, ...}}``;
        missing = off. max3 on does not need staggered_reset.enabled (it takes only its period_ms / instances).
        word_layer: see turn/word_layer.py ``WordLayerConfig`` (parsed here so a bad block stops start-up; None when off)."""
        v = dict((cfg or {}).get("vad") or {})
        unknown = set(v) - {"staggered_reset", "max3", "word_layer", "speech_gate"}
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
        if v.get("speech_gate") is not None:
            sg = SpeechGateConfig.from_dict(v["speech_gate"])
            out.speech_gate = sg if sg.enabled else None
        if v.get("word_layer") is not None:
            from alicization.turn.word_layer import WordLayerConfig

            wl = WordLayerConfig.from_dict(v["word_layer"])
            out.word_layer = wl if wl.enabled else None
        return out


def build_vad(onnx_path: str, vcfg: VadConfig | None = None,
              plain: Callable[[str], Callable[[np.ndarray], float]] | None = None) -> Callable[[np.ndarray], float]:
    """The session's VAD. Off: ``plain(onnx_path)`` (default ``SileroVAD``; callers pass their module's name so a
    test can replace it). max3 takes precedence over staggered_reset when both are enabled."""
    if vcfg is not None and vcfg.max3:
        vad: Callable[[np.ndarray], float] = Max3SileroVAD(
            onnx_path, period_frames=vcfg.period_frames, instances=vcfg.instances,
            floor_dbfs=vcfg.floor_dbfs, plain_hold_frames=vcfg.plain_hold_frames,
            floor_window_frames=vcfg.floor_window_frames, floor_percentile=vcfg.floor_percentile)
    elif vcfg is None or not vcfg.staggered_reset:
        vad = (plain or SileroVAD)(onnx_path)
    else:
        vad = StaggeredResetSileroVAD(onnx_path, period_frames=vcfg.period_frames, instances=vcfg.instances)
    if vcfg is not None and vcfg.speech_gate is not None and vcfg.speech_gate.enabled:
        sg = vcfg.speech_gate
        gate = SpeechEnergyGate(
            min_speech_dbfs=sg.min_speech_dbfs,
            floor_dbfs=sg.floor_dbfs,
            rms_window_frames=sg.rms_window_frames,
            floor_window_frames=sg.floor_window_frames,
            floor_percentile=sg.floor_percentile,
            silence_ignore_dbfs=sg.silence_ignore_dbfs,
            floor_speech_max_prob=sg.floor_speech_max_prob,
        )
        return GatedVAD(vad, gate)
    return vad
