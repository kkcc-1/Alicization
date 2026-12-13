"""Speaker embeddings for the addressee gate: CAM++ (3D-Speaker zh-cn 16k common, Apache-2.0) on onnxruntime, CPU.

Runs inside the controller process: the Kaldi fbank is computed here in numpy (no torch import in the server),
the graph on onnxruntime with one intra-op thread, every call on a small dedicated thread pool so the event loop
never waits on it. ``SpeakerEncoder.embed`` returns an L2-normalised 192-d vector or None (too short / error).

The front end matches the offline experiment (calibration notes: torchaudio kaldi.fbank with
num_mel_bins=80, dither=0, then mean normalisation over time, on float [-1, 1] audio): the numpy fbank below is
the same computation (povey window, pre-emphasis .97, DC removal, 512-point FFT, power spectrum, 80 mel bins
20 Hz..Nyquist, log with float32 epsilon floor, snip_edges). internal architecture for the measured gap.

Voiced-part cropping also matches the experiment (signals/acoustic.py ``trim``): 20 ms frames, voiced = above
-55 dBFS and within 30 dB of the loudest frame, from the first to the last voiced frame.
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


_WORKSPACE = os.environ.get("WORKSPACE") or os.getcwd()   # unset or empty: the default


@dataclass
class SpeakerConfig:
    model: str = f"{_WORKSPACE}/cache/modelscope/campplus/campplus_cn_common.onnx"
    threads: int = 1                 # onnxruntime intra-op threads per call
    workers: int = 2                 # dedicated thread pool (process-wide)
    crop_s: float = 1.0              # the turn's voiced audio used for the similarity (from its first voiced frame)
    profile_crop_s: float = 8.0      # profile: the whole voiced turn (params v2), capped at this many seconds
    min_voiced_s: float = 1.0        # shorter turns give "unknown" (no similarity)
    timeout_ms: float = 400.0        # one embedding; on timeout the turn's speaker is "unknown"
    threshold: float = 0.32          # cosine to the main profile below this = another person (params v2)
    ema: float = 0.2                 # profile update v = normalize(0.8 v + 0.2 e)
    max_speakers: int = 3            # registered other speakers (second speaker etc.)
    # Per-session calibration of the voice rule (profile.SpeakerProfile.session_threshold; internal architecture
    # "声纹门按会话自校准"). Off: the fixed ``threshold`` and nothing else.
    #   evidence        the similarities of this session's answered turns that were taken for the main speaker
    #   cold            fewer than calib_min_turns of them: the threshold is cold_threshold
    #   calibrated      min(threshold, the calib_quantile of the evidence - calib_margin), not below band_lo
    #   uncertain band  a voice in [band_lo, session threshold) is neither "main" nor "other": it is answered when
    #                   the content judge is confident (fuse.Thresholds.uncertain_respond_p)
    # The profile itself is still updated only by turns at or above ``threshold``.
    calibrate: bool = False
    cold_threshold: float = 0.28
    band_lo: float = 0.15
    calib_min_turns: int = 1
    calib_quantile: float = 0.2
    calib_margin: float = 0.10
    calib_window: int = 30           # the most recent evidence kept
    # A voice that is not the profile's ("other" / "uncertain") but at least this many dB louder than the main
    # speaker (median level of the answered main-speaker turns) is someone at the device, not a bystander: the voice
    # rule does not apply to it, the content rule decides as for the main speaker (rule speaker_louder_pass when
    # answered). Nothing is learned from it (no registration, no calibration evidence). None = off.
    # The case: someone else speaks first in a session, so the profile is the bystander's and the user's own turns
    # are "another voice" (HumDial "third party before": the user's request was answered in 9 of 150 sessions in the
    # 2026-11-16 regression, 150 on V19). There the user is 6.7 dB louder than the profile voice (median; >= 3 dB in
    # 141 of 172 turns), while a real third party after the user is 6.9 dB quieter (>= 3 dB louder: 0 of 182 turns;
    # >= 0 dB: 5) and the synthetic background voices 12-18 dB quieter.
    louder_db: float | None = None
    # (2026-11-22, rule background_level; None = off) a voice that is not the main speaker's ("unknown" / "uncertain" /
    # "other") and at least this many dB quieter than the main speaker (level_rel_db <= -quieter_db; needs the main
    # speaker's level, i.e. an answered main-speaker turn) is not said to her, unless the user asked her to answer it.
    # The case: a TV in the background, its short sentences "unknown" (too short for a voice verdict) and answered on
    # content (tau-Voice telecom call 99dbc2f0acec, -10.6 .. -23.6 dB). The value comes from the offline experiment
    # (./deploy), not from any benchmark.
    quieter_db: float | None = None
    # (2026-11-22, both off by default; each needs quieter_db) quieter_db_main: the same rule for a voice matched as
    # the main speaker when it is at least this many dB quieter (a far voice the profile took for the user's: the
    # profile was made from a background sentence). quieter_no_yield: a piece of speech over her reply that the rule
    # would block (background_level, either threshold) does not stop her: no yield, no interrupt, the playback goes
    # on (core/addressee_hooks._addr_quiet_overlap); a stop / pause request (turn/stop_intent.hold_intent) and a short
    # answer (addressee/short_answer.py) always take the usual path.
    quieter_db_main: float | None = None
    quieter_no_yield: bool = False
    # (V26 M-B2, default off; needs quieter_db) cold-start weak-main soft downgrade: when raw speaker match is
    # "main" in cold mode while she is speaking / holding a reply, with sim < sim_cap (default 0.44, historical
    # lower bound of real main-speaker similarity in addressee/profile.py) and level_rel_db <= -quieter_db,
    # downgrade effective speaker label to "uncertain" (after background_level check, so never hard-blocked and
    # never teaching profile / levels).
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
        # Unoptimised it equals the torch model at every length (internal architecture).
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
