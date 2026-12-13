"""Prosodic cues at the end of a user's speech segment (W10, pause handling v2).

Pure numpy, ~2-4 ms per call on the last 1.5 s: usable inside the controller at ``turn_end``. The segment is the
turn audio up to the turn end; trailing silence is located and ignored here (every feature is measured relative to
the last voiced frame), so the amount of silence after the speech does not leak into the features.

Features (speaker-normalised where it matters: pitch in semitones relative to the segment's median F0, energy in
dB relative to the segment's 90th percentile):

* pitch level of the last 50 / 200 / 500 ms, slopes over the last 200 / 500 ms, final pitch relative to the
  maximum / minimum of the last second, pitch range of the segment
* voicing fraction of the last 100 / 200 / 300 ms, length of the final voiced run (final lengthening),
  voicing strength (autocorrelation peak) of the last 100 ms (creak / breathiness)
* energy of the last 100 / 300 ms, energy slope over the last 200 ms, time since the energy was last near its
  segment peak (energy decay)
* syllable-rate proxy (energy peaks per second) over the whole segment and the last second (final slowing)
* zero-crossing rate and spectral centroid of the last 100 ms (devoiced / breathy endings)
* duration of the segment
"""

from __future__ import annotations

import numpy as np

SR = 16000
HOP = 160          # 10 ms
WIN = 640          # 40 ms analysis window for pitch
F0_MIN, F0_MAX = 60.0, 450.0

NAMES = (
    "f0_last50", "f0_last200", "f0_last500", "f0_slope200", "f0_slope500", "f0_last_vs_max1s", "f0_last_vs_min1s",
    "f0_range", "voiced100", "voiced200", "voiced300", "final_voiced_run_ms", "vstrength100",
    "e_last100", "e_last300", "e_slope200", "e_decay_ms", "rate_all", "rate_last1s", "rate_ratio",
    "zcr100", "centroid100", "dur_s", "has_f0",
)


def _frames(x: np.ndarray, win: int, hop: int) -> np.ndarray:
    if len(x) < win:
        x = np.concatenate([x, np.zeros(win - len(x), np.float32)])
    n = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def _energy_db(x: np.ndarray) -> np.ndarray:
    fr = _frames(x, 320, HOP)
    return 10 * np.log10((fr.astype(np.float64) ** 2).mean(1) + 1e-10)


def last_voiced_index(x: np.ndarray, floor_db: float = -45.0, rel_db: float = 35.0) -> int:
    """Sample index just after the last frame that is clearly speech (absolute and relative energy floor)."""
    e = _energy_db(x)
    if len(e) == 0:
        return 0
    thr = max(floor_db, float(np.percentile(e, 95)) - rel_db)
    v = np.where(e > thr)[0]
    if len(v) == 0:
        return 0
    return min(len(x), int(v[-1] * HOP + 320))


def pitch_track(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalised-autocorrelation F0 per 10 ms frame (0 = unvoiced) and the voicing strength."""
    fr = _frames(x, WIN, HOP).astype(np.float64)
    fr = fr - fr.mean(1, keepdims=True)
    fr *= np.hanning(WIN)[None, :]
    nfft = 2048
    spec = np.fft.rfft(fr, nfft)
    ac = np.fft.irfft(np.abs(spec) ** 2, nfft)[:, :WIN]
    ac0 = ac[:, :1] + 1e-12
    acn = ac / ac0
    lo, hi = int(SR / F0_MAX), int(SR / F0_MIN)
    seg = acn[:, lo:hi]
    k = np.argmax(seg, 1)
    peak = seg[np.arange(len(seg)), k]
    lag = (k + lo).astype(np.float64)
    # parabolic interpolation
    kk = np.clip(k + lo, 1, acn.shape[1] - 2)
    a, b, c = acn[np.arange(len(acn)), kk - 1], acn[np.arange(len(acn)), kk], acn[np.arange(len(acn)), kk + 1]
    den = a - 2 * b + c
    lag = lag + np.where(np.abs(den) > 1e-9, 0.5 * (a - c) / np.where(np.abs(den) > 1e-9, den, 1), 0)
    f0 = SR / np.maximum(lag, 1)
    e = _energy_db(x)[: len(f0)]
    if len(e) < len(f0):
        e = np.concatenate([e, np.full(len(f0) - len(e), -100.0)])
    voiced = (peak > 0.45) & (e > max(-50.0, float(np.percentile(e, 95)) - 30))
    return np.where(voiced, f0, 0.0), peak


def _slope(y: np.ndarray) -> float:
    if len(y) < 3:
        return 0.0
    t = np.arange(len(y)) * HOP / SR
    return float(np.polyfit(t, y, 1)[0])


def _peaks_per_s(e: np.ndarray) -> float:
    if len(e) < 5:
        return 0.0
    sm = np.convolve(e, np.ones(5) / 5, mode="same")
    pk = (sm[1:-1] > sm[:-2]) & (sm[1:-1] >= sm[2:]) & (sm[1:-1] > np.percentile(sm, 60))
    return float(pk.sum() / (len(e) * HOP / SR))


def features(audio: np.ndarray, max_s: float = 4.0) -> np.ndarray:
    """Feature vector (``NAMES`` order) of the speech that ends at the last voiced frame of ``audio``."""
    x = np.asarray(audio, np.float32)
    end = last_voiced_index(x)
    x = x[max(0, end - int(max_s * SR)): end]
    out = np.zeros(len(NAMES), np.float32)
    if len(x) < WIN * 2:
        return out
    f0, strength = pitch_track(x)
    e = _energy_db(x)
    n = min(len(f0), len(e))
    f0, strength, e = f0[:n], strength[:n], e[:n]
    vmask = f0 > 0
    d: dict[str, float] = {"dur_s": len(x) / SR}
    e_ref = float(np.percentile(e, 90))
    if vmask.sum() >= 5:
        st = np.where(vmask, 12 * np.log2(np.maximum(f0, 1) / np.median(f0[vmask])), np.nan)
        vidx = np.where(vmask)[0]
        def last_ms(ms):
            w = st[max(0, n - ms // 10):]
            w = w[~np.isnan(w)]
            return w
        def lastv(k):
            return st[vidx[-k:]]
        d["f0_last50"] = float(np.mean(lastv(5)))
        d["f0_last200"] = float(np.mean(lastv(20)))
        d["f0_last500"] = float(np.mean(lastv(50)))
        d["f0_slope200"] = _slope(lastv(20))
        d["f0_slope500"] = _slope(lastv(50))
        w1 = last_ms(1000)
        if len(w1):
            d["f0_last_vs_max1s"] = d["f0_last50"] - float(np.max(w1))
            d["f0_last_vs_min1s"] = d["f0_last50"] - float(np.min(w1))
        allv = st[vidx]
        d["f0_range"] = float(np.percentile(allv, 90) - np.percentile(allv, 10))
        # final voiced run
        run = 0
        for v in vmask[::-1]:
            if v:
                run += 1
            elif run:
                break
        d["final_voiced_run_ms"] = run * 10.0
        d["has_f0"] = 1.0
    for ms in (100, 200, 300):
        d[f"voiced{ms}"] = float(vmask[max(0, n - ms // 10):].mean())
    d["vstrength100"] = float(strength[max(0, n - 10):].mean())
    d["e_last100"] = float(e[max(0, n - 10):].mean() - e_ref)
    d["e_last300"] = float(e[max(0, n - 30):].mean() - e_ref)
    d["e_slope200"] = _slope(e[max(0, n - 20):])
    near = np.where(e > e_ref - 6)[0]
    d["e_decay_ms"] = float((n - 1 - near[-1]) * 10) if len(near) else 0.0
    d["rate_all"] = _peaks_per_s(e)
    d["rate_last1s"] = _peaks_per_s(e[max(0, n - 100):])
    d["rate_ratio"] = d["rate_last1s"] / d["rate_all"] if d["rate_all"] > 0 else 1.0
    tail = x[-1600:]
    d["zcr100"] = float(np.mean(np.abs(np.diff(np.sign(tail))) > 0))
    spec = np.abs(np.fft.rfft(tail * np.hanning(len(tail))))
    freqs = np.fft.rfftfreq(len(tail), 1 / SR)
    d["centroid100"] = float((spec * freqs).sum() / (spec.sum() + 1e-9) / 1000.0)
    for i, k in enumerate(NAMES):
        out[i] = d.get(k, 0.0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
