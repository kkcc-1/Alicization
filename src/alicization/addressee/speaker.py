"""Speaker embeddings for the addressee gate: CAM++ (3D-Speaker zh-cn 16k common, Apache-2.0) on onnxruntime, CPU.

Runs inside the controller process: the Kaldi fbank is computed here in numpy (no torch import in the server),
the graph on onnxruntime with one intra-op thread, every call on a small dedicated thread pool so the event loop
never waits on it. ``SpeakerEncoder.embed`` returns an L2-normalised 192-d vector or None (too short / error).

The front end matches standard torchaudio Kaldi fbank extraction (``num_mel_bins=80``, ``dither=0``,
mean normalisation over time on float ``[-1, 1]`` audio): the numpy fbank below computes the exact same features
(povey window, pre-emphasis .97, DC removal, 512-point FFT, power spectrum, 80 mel bins 20 Hz..Nyquist,
log with float32 epsilon floor, ``snip_edges``).

Voiced-part cropping trims to voiced regions: 20 ms frames, voiced = above -55 dBFS and within 30 dB of the
loudest frame, from the first to the last voiced frame.
"""
from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

log = logging.getLogger("addressee.speaker")

SR = 16000
_FRAME = 400          # 25 ms
_SHIFT = 160          # 10 ms
_NFFT = 512
_N_MELS = 80
_EPS = float(np.finfo(np.float32).eps)


def _mel(f: np.ndarray | float) -> np.ndarray | float:
    return 1127.0 * np.log(1.0 + np.asarray(f) / 700.0)


def _mel_banks() -> np.ndarray:
    """(80, 257) triangular filters, exactly torchaudio.compliance.kaldi.get_mel_banks + its zero Nyquist column."""
    n_fft_bins = _NFFT // 2
    lo, hi = _mel(20.0), _mel(SR / 2)
    delta = (hi - lo) / (_N_MELS + 1)
    b = np.arange(_N_MELS, dtype=np.float32)[:, None]
    left, center, right = lo + b * delta, lo + (b + 1.0) * delta, lo + (b + 2.0) * delta
    mel = _mel((SR / _NFFT) * np.arange(n_fft_bins, dtype=np.float32))[None, :].astype(np.float32)
    up = (mel - left) / (center - left)
    down = (right - mel) / (right - center)
    banks = np.maximum(0.0, np.minimum(up, down)).astype(np.float32)
    return np.pad(banks, ((0, 0), (0, 1)))


_BANKS = _mel_banks()
_WINDOW = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(_FRAME) / (_FRAME - 1))) ** 0.85


def fbank(wav: np.ndarray) -> np.ndarray:
    """Kaldi fbank (torchaudio defaults, num_mel_bins=80, dither=0), mean-normalised over time: [T, 80] float32."""
    x = np.asarray(wav, dtype=np.float32)
    n = 1 + (len(x) - _FRAME) // _SHIFT
    if n <= 0:
        return np.zeros((0, _N_MELS), np.float32)
    idx = np.arange(_FRAME)[None, :] + _SHIFT * np.arange(n)[:, None]
    fr = x[idx].astype(np.float64)
    fr = fr - fr.mean(axis=1, keepdims=True)
    prev = np.concatenate([fr[:, :1], fr[:, :-1]], axis=1)
    fr = (fr - 0.97 * prev) * _WINDOW
    spec = np.abs(np.fft.rfft(fr, n=_NFFT, axis=1)) ** 2
    mel = spec.astype(np.float32) @ _BANKS.T
    f = np.log(np.maximum(mel, _EPS)).astype(np.float32)
    return f - f.mean(axis=0, keepdims=True)


def voiced_span(x: np.ndarray, floor_db: float = -55.0, rel_db: float = 30.0) -> tuple[int, int]:
    """(start, end) samples of the first..last voiced 20 ms frame (signals/acoustic.py trim); (0, 0) if none."""
    fr = 320
    n = len(x) // fr
    if n == 0:
        return 0, 0
    f = np.asarray(x[: n * fr], dtype=np.float64).reshape(n, fr)
    db = 20 * np.log10(np.sqrt((f ** 2).mean(1)) + 1e-9)
    m = (db > floor_db) & (db > db.max() - rel_db)
    idx = np.flatnonzero(m)
    if len(idx) == 0:
        return 0, 0
    return int(idx[0] * fr), int((idx[-1] + 1) * fr)


@dataclass
class SpeakerConfig:
    model: str = "./models/campplus/campplus_cn_common.onnx"
    threads: int = 1                 # onnxruntime intra-op threads per call
    workers: int = 2                 # dedicated thread pool (process-wide)
    crop_s: float = 1.0              # the turn's voiced audio used for the similarity (from its first voiced frame)
    profile_crop_s: float = 8.0      # profile: the whole voiced turn (params v2), capped at this many seconds
    min_voiced_s: float = 1.0        # shorter turns give "unknown" (no similarity)
    timeout_ms: float = 400.0        # one embedding; on timeout the turn's speaker is "unknown"
    threshold: float = 0.32          # cosine to the main profile below this = another person (params v2)
    ema: float = 0.2                 # profile update v = normalize(0.8 v + 0.2 e)
    max_speakers: int = 3            # registered other speakers (second speaker etc.)
    # Per-session calibration of the voice threshold (profile.SpeakerProfile.session_threshold).
    # Off: uses the fixed ``threshold``.
    #   evidence        similarities of answered turns matched to the main speaker
    #   cold            fewer than calib_min_turns of evidence -> cold_threshold
    #   calibrated      min(threshold, calib_quantile(evidence) - calib_margin), clamped at band_lo
    #   uncertain band  [band_lo, session_threshold) -> answered only if content judge >= uncertain_respond_p
    # The profile itself is updated only by turns at or above ``threshold``.
    calibrate: bool = False
    cold_threshold: float = 0.28
    band_lo: float = 0.15
    calib_min_turns: int = 1
    calib_quantile: float = 0.2
    calib_margin: float = 0.10
    calib_window: int = 30           # most recent evidence kept
    # A voice outside the profile ("other" / "uncertain") that is at least this many dB louder than the main
    # speaker is treated as foreground speech (bypasses speaker rejection; content rule decides). None = off.
    louder_db: float | None = None
    # Relative-loudness background gate (None = off): a non-main voice at least this many dB quieter than the
    # main speaker (level_rel_db <= -quieter_db) is treated as background audio rather than directed speech.
    quieter_db: float | None = None
    # Optional extensions when quieter_db is enabled: apply the same quietness gate to weak main-speaker matches
    # (quieter_db_main) and suppress barge-in yield for quiet background overlaps (quieter_no_yield).
    quieter_db_main: float | None = None
    quieter_no_yield: bool = False
    # Optional cold-start weak-main soft downgrade while the assistant is speaking or holding a reply:
    # downgrades low-similarity, quiet raw "main" matches to "uncertain" without updating the speaker profile.
    weak_main_quiet: dict[str, Any] | None = None

    @classmethod
    def from_mapping(cls, m: dict[str, Any] | None) -> "SpeakerConfig":
        m = dict(m or {})
        unknown = set(m) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown addressee.speaker keys: {sorted(unknown)}")
        c = cls(**m)
        for k in ("quieter_db", "quieter_db_main"):
            v = getattr(c, k)
            if v is not None:
                if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
                    raise ValueError(f"addressee.speaker.{k}: null or a positive number of dB")
                setattr(c, k, float(v))
        if not isinstance(c.quieter_no_yield, bool):
            raise ValueError("addressee.speaker.quieter_no_yield: true | false")
        if c.weak_main_quiet is not None:
            if not isinstance(c.weak_main_quiet, dict):
                raise ValueError("addressee.speaker.weak_main_quiet: mapping or null")
            w_unknown = set(c.weak_main_quiet) - {"enabled", "sim_cap"}
            if w_unknown:
                raise ValueError(f"unknown addressee.speaker.weak_main_quiet keys: {sorted(w_unknown)}")
            en = c.weak_main_quiet.get("enabled", False)
            if not isinstance(en, bool):
                raise ValueError("addressee.speaker.weak_main_quiet.enabled: true | false")
            sc = c.weak_main_quiet.get("sim_cap", 0.44)
            if isinstance(sc, bool) or not isinstance(sc, (int, float)) or not (0.0 < float(sc) <= 1.0):
                raise ValueError("addressee.speaker.weak_main_quiet.sim_cap: number in (0, 1]")
            c.weak_main_quiet = {"enabled": en, "sim_cap": float(sc)}
        wmq_on = bool(c.weak_main_quiet and c.weak_main_quiet.get("enabled"))
        if c.quieter_db is None and (c.quieter_db_main is not None or c.quieter_no_yield or wmq_on):
            raise ValueError("addressee.speaker.quieter_db_main / quieter_no_yield / weak_main_quiet need speaker.quieter_db")
        return c


_POOL: ThreadPoolExecutor | None = None
_SESSIONS: dict[tuple[str, int], Any] = {}
_LOAD = threading.Lock()


def _pool(workers: int) -> ThreadPoolExecutor:
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="addressee-spk")
    return _POOL


def _session(path: str, threads: int) -> Any:
    key = (path, threads)
    s = _SESSIONS.get(key)
    if s is not None:
        return s
    with _LOAD:
        s = _SESSIONS.get(key)
        if s is not None:
            return s
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, threads)
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        # Graph optimisations off: onnxruntime 1.26 (the server's .venv) folds this graph's shape-dependent pooling
        # for the export length, giving wrong embeddings at other lengths (cosine to torch .47-.98; 1.32 is right).
        # Unoptimized ONNX execution matches the reference PyTorch embeddings at every length.
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        _SESSIONS[key] = s
    return s


class SpeakerEncoder:
    """CAM++ embeddings off the event loop. One instance per controller; the ONNX session and the pool are shared."""

    def __init__(self, cfg: SpeakerConfig):
        self.cfg = cfg
        self.error: str | None = None
        if not os.path.exists(cfg.model):
            self.error = f"model not found: {cfg.model}"
            return
        if (cfg.model, cfg.threads) not in _SESSIONS:
            # load once per process in the background (first load ~0.3-1 s; a call before it is done waits on it)
            _pool(cfg.workers).submit(_session, cfg.model, cfg.threads)

    def embed_sync(self, wav: np.ndarray, crop_s: float | None = None) -> np.ndarray | None:
        """Blocking: voiced part of ``wav`` (16 kHz float), its first ``crop_s`` seconds -> unit vector."""
        a, b = voiced_span(wav)
        x = wav[a:b]
        if crop_s:
            x = x[: int(crop_s * SR)]
        f = fbank(x)
        if len(f) < 10:
            return None
        s = _session(self.cfg.model, self.cfg.threads)
        e = s.run(None, {s.get_inputs()[0].name: f[None]})[0][0].astype(np.float32)
        nrm = float(np.linalg.norm(e))
        return e / nrm if nrm > 0 else None

    async def embed(self, wav: np.ndarray, crop_s: float | None = None) -> tuple[np.ndarray | None, dict[str, Any]]:
        """(unit vector or None, info {ms, error?}). Never raises; on timeout the computation finishes in the pool."""
        t0 = time.perf_counter()
        if self.error:
            return None, {"error": self.error, "ms": 0.0}
        loop = asyncio.get_running_loop()
        fut = loop.run_in_executor(_pool(self.cfg.workers), self.embed_sync, wav, crop_s)
        try:
            e = await asyncio.wait_for(fut, timeout=self.cfg.timeout_ms / 1000.0)
            return e, {"ms": round((time.perf_counter() - t0) * 1000, 1)}
        except asyncio.TimeoutError:
            return None, {"error": "timeout", "ms": round((time.perf_counter() - t0) * 1000, 1)}
        except Exception as ex:  # noqa: BLE001 - "unknown", never fatal
            log.warning("speaker embedding failed: %s", ex)
            return None, {"error": f"{type(ex).__name__}: {ex}", "ms": round((time.perf_counter() - t0) * 1000, 1)}
