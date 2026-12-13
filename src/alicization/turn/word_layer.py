"""Word-level speech evidence (``vad.word_layer``): a small always-on CPU recognizer whose output tokens count as
"someone is speaking", united with the acoustic VAD. Off by default.

Specification = the offline reference of offline calibration, round 2 (calibration notes: ``zf_evidence``,
``WordDet2``, ``run_punion``, ``word_segments``, ``merge``; sim.py ``sv_evidence``, ``noise_floor_db``; probes.py /
zf.py / sv.py for the model calls). The frozen parameters are in
./deploy; nothing here chooses or changes them.

Pieces
  * models: a streaming zipformer transducer (sherpa-onnx; English or multilingual) fed frame by frame, or a
    SenseVoice-small CTC model probed on the last ``window_s`` seconds every ``hop_s`` seconds (onnxruntime).
    ``sherpa_onnx`` / ``kaldi_native_fbank`` are imported only when such a model is built.
  * evidence: ``(t_avail, t_audio, conf, alive)`` - when the result is known, the audio time it covers, the token
    times that count towards an onset (confirmed) and the token times that keep a word turn alive. Zipformer greedy
    output is final, so conf == alive; SenseVoice needs ``k`` consecutive probes for a token to be confirmed.
  * ``WordDetector``: the word turn state machine (``WordDet2``) including the delivered-audio rule: a token at or
    before ``block + delta`` (block = end of the latest delivered / closed segment) does not count for an onset.
  * ``EvidenceFeed``: runs a model synchronously (deterministic: a result becomes usable ``lat`` seconds after the
    audio it covers, as in the offline simulation) or on a worker thread (a result is used at the first frame after
    it arrives).
  * ``PUnionDetector``: probability-level union. Same interface as ``EndpointDetector`` (it wraps one, whose
    judgement is unchanged): the detector sees ``max(prob, w)`` with ``w = 1`` while the word layer is open; a turn
    opened by the word layer starts at its first token - ``pre``; on ``turn_end`` the word turn ends too.

Times inside this module are seconds from the start of the uplink (sample position / 16000).
"""

from __future__ import annotations

import bisect
import logging
import math
import os
import queue
import threading
import time
import unicodedata
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from alicization.turn.endpoint import EndpointDetector, EndpointEvent

log = logging.getLogger(__name__)

FRAME = 512
SR = 16000
FS = FRAME / SR

DEFAULT_MODELS_DIR = "./downloads"
# model key -> (directory under models_dir, file suffix); see calibration notes
ZF_MODELS = {
    "zf_en": ("sherpa-onnx-streaming-zipformer-en-2023-06-26", "epoch-99-avg-1-chunk-16-left-128.int8"),
    # multilingual (ar/en/id/ja/ru/th/vi/zh) streaming zipformer 2025-02-10 (PengChengStarling); decoder is fp32 only
    "zf_ml": ("sherpa-onnx-streaming-zipformer-ar_en_id_ja_ru_th_vi_zh-2025-02-10",
              "epoch-75-avg-11-chunk-16-left-128.int8"),
}
ZF_MODELS_FP32 = {
    "zf_en": ("sherpa-onnx-streaming-zipformer-en-2023-06-26", "epoch-99-avg-1-chunk-16-left-128"),
}
SV_MODEL = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
MODEL_KINDS = ("none", "zf_en", "zf_ml", "sv")
PRECISIONS = ("int8", "fp32")
LANGS = ("ja", "zh", "en")


# ---------------------------------------------------------------------------------------------------- configuration
@dataclass
class WordLangParams:
    """Word layer parameters of one session language (FROZEN.json ``by_lang.<lang>``)."""

    model: str = "none"           # none | zf_en | zf_ml | sv
    precision: str = "int8"       # int8 (default, backward compatible) | fp32 (full-precision unquantized ONNX)
    n_min: int = 2                # tokens (outside the delivered audio) within the last S s that open a word turn
    S: float = 1.0
    T: float = 0.6                # close when audio time - last alive token time >= T
    pre: float = 1.5              # word turn audio starts at the first token - pre
    post: float = 0.4             # word segment ends at the last token + post (segment-level union)
    delta: float = 0.2            # delivered-audio rule margin
    lat: float = 0.03             # synchronous mode: a result is usable lat s after the audio it covers
    floor_db: float | None = None  # quiet gate (noise floor below this): see PUnionDetector / SUnionDetector
    dedup: float = 0.1            # tokens closer than this count once
    # SenseVoice only
    theta: float = 0.5            # a token is alive when its posterior >= theta
    k: int = 2                    # ... and confirmed when alive (same id, +-tol) in k consecutive probes
    tol: float = 0.15
    edge: float = 0.2             # tokens within edge s of a truncated window's left end are ignored
    hop_s: float = 0.24
    window_s: float = 1.6

    _KEYS = ("model", "precision", "n_min", "S", "T", "pre", "post", "delta", "lat", "floor_db", "dedup", "theta", "k", "tol",
             "edge", "hop_s", "window_s")

    @classmethod
    def from_dict(cls, lang: str, d: dict[str, Any] | None) -> WordLangParams:
        d = dict(d or {})
        unknown = set(d) - set(cls._KEYS)
        if unknown:
            raise ValueError(f"unknown vad.word_layer.by_lang.{lang} keys: {sorted(unknown)}")
        model = str(d.get("model", "none"))
        if model not in MODEL_KINDS:
            raise ValueError(f"vad.word_layer.by_lang.{lang}.model must be one of {MODEL_KINDS}, got {model!r}")
        precision = str(d.get("precision", "int8"))
        if precision not in PRECISIONS:
            raise ValueError(f"vad.word_layer.by_lang.{lang}.precision must be one of {PRECISIONS}, got {precision!r}")
        if precision == "fp32" and model != "none" and model not in ZF_MODELS_FP32:
            raise ValueError(f"vad.word_layer.by_lang.{lang}: fp32 precision is only available for {sorted(ZF_MODELS_FP32)}, got {model!r}")
        fd = d.get("floor_db")
        p = cls(model=model, precision=precision, n_min=int(d.get("n_min", 2)), S=float(d.get("S", 1.0)), T=float(d.get("T", 0.6)),
                pre=float(d.get("pre", 1.5)), post=float(d.get("post", 0.4)), delta=float(d.get("delta", 0.2)),
                lat=float(d.get("lat", 0.2 if model == "sv" else 0.03)), floor_db=None if fd is None else float(fd),
                dedup=float(d.get("dedup", 0.1)), theta=float(d.get("theta", 0.5)), k=int(d.get("k", 2)),
                tol=float(d.get("tol", 0.15)), edge=float(d.get("edge", 0.2)), hop_s=float(d.get("hop_s", 0.24)),
                window_s=float(d.get("window_s", 1.6)))
        if p.n_min < 1:
            raise ValueError(f"vad.word_layer.by_lang.{lang}.n_min must be >= 1, got {p.n_min}")
        if p.k < 1:
            raise ValueError(f"vad.word_layer.by_lang.{lang}.k must be >= 1, got {p.k}")
        if p.lat < 0 or p.T <= 0 or p.S <= 0 or p.hop_s <= 0 or p.window_s <= 0:
            raise ValueError(f"vad.word_layer.by_lang.{lang}: lat >= 0 and T, S, hop_s, window_s > 0 required")
        return p


@dataclass
class WordLayerConfig:
    """``vad.word_layer`` block. Off (the default) = no word layer: the controller builds a plain EndpointDetector."""

    enabled: bool = False
    mode: str = "punion"          # punion (probability-level union) | sunion (segment-level union)
    models_dir: str = DEFAULT_MODELS_DIR
    threads: int = 1              # recognizer threads
    sync: bool = False            # True: run the recognizer in the frame loop (deterministic, lat simulated)
    merge_gap_s: float = 0.3      # sunion: segments this close (audio time) join one turn
    by_lang: dict[str, WordLangParams] = field(default_factory=dict)

    _KEYS = ("enabled", "mode", "models_dir", "threads", "sync", "merge_gap_s", "by_lang")

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> WordLayerConfig:
        d = dict(d or {})
        unknown = set(d) - set(cls._KEYS)
        if unknown:
            raise ValueError(f"unknown vad.word_layer keys: {sorted(unknown)}")
        mode = str(d.get("mode", "punion"))
        if mode not in ("punion", "sunion"):
            raise ValueError(f"vad.word_layer.mode must be punion or sunion, got {mode!r}")
        bl = dict(d.get("by_lang") or {})
        unknown = set(bl) - set(LANGS)
        if unknown:
            raise ValueError(f"unknown vad.word_layer.by_lang languages: {sorted(unknown)} (known: {list(LANGS)})")
        out = cls(enabled=bool(d.get("enabled", False)), mode=mode,
                  models_dir=str(d.get("models_dir") or DEFAULT_MODELS_DIR), threads=int(d.get("threads", 1)),
                  sync=bool(d.get("sync", False)), merge_gap_s=float(d.get("merge_gap_s", 0.3)),
                  by_lang={lang: WordLangParams.from_dict(lang, v) for lang, v in bl.items()})
        if out.threads < 1:
            raise ValueError(f"vad.word_layer.threads must be >= 1, got {out.threads}")
        return out

    def params(self, lang: str | None) -> WordLangParams | None:
        """The parameters for a session language; None = no word layer for it (missing or model none)."""
        p = self.by_lang.get(lang or "")
        return None if p is None or p.model == "none" else p

    def describe(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "mode": self.mode, "sync": self.sync, "threads": self.threads,
                "by_lang": {k: (f"{v.model}:{v.precision}" if v.precision != "int8" else v.model)
                            for k, v in self.by_lang.items()}}


# ---------------------------------------------------------------------------------------------------- word turn
Evidence = tuple[float, float, list[float], list[float]]     # (t_avail, t_audio, conf, alive)


@dataclass
class WordDetector:
    """Word turn state machine; frame for frame the offline ``WordDet2`` (sim2.py).

    ``update`` takes one evidence item, ``tick`` is the zipformer's per-frame "no new token" check (SenseVoice decides
    only at probes: ``use_tick`` False). Events: ``("open", t_avail, start)`` / ``("close", end, t_ready)``."""

    n_min: int = 2
    S: float = 1.0
    T: float = 0.6
    pre: float = 1.5
    post: float = 0.4
    delta: float = 0.2
    dedup: float = 0.1
    use_tick: bool = True
    block: float = -1e9           # tokens at or before block + delta do not count for an onset
    active: bool = False
    recent: list[float] = field(default_factory=list)
    last_tau: float = -1e9
    first_tau: float = 0.0

    @classmethod
    def from_params(cls, p: WordLangParams) -> WordDetector:
        return cls(n_min=p.n_min, S=p.S, T=p.T, pre=p.pre, post=p.post, delta=p.delta, dedup=p.dedup,
                   use_tick=p.model != "sv")

    def update(self, t_avail: float, t_audio: float, conf: Sequence[float], alive: Sequence[float]) -> list[tuple]:
        ev: list[tuple] = []
        lim = self.block + self.delta
        if not self.active:
            self.recent = [t for t in self.recent if t >= t_audio - self.S and t > lim]
            for t in conf:
                if t > lim and t >= t_audio - self.S and all(abs(t - r) > self.dedup for r in self.recent):
                    self.recent.append(t)
            if len(self.recent) >= self.n_min:
                self.active = True
                self.first_tau = min(self.recent)
                self.last_tau = max(self.recent + [t for t in alive if t > lim])
                self.recent = []
                ev.append(("open", t_avail, max(0.0, self.first_tau - self.pre)))
            return ev
        if alive:
            self.last_tau = max(self.last_tau, max(alive))
        if t_audio - self.last_tau >= self.T:
            self.active = False
            ev.append(("close", min(t_audio, self.last_tau + self.post), t_avail))
        return ev

    def tick(self, t_audio: float, t_avail: float) -> list[tuple]:
        if self.use_tick and self.active and t_audio - self.last_tau >= self.T:
            self.active = False
            return [("close", min(t_audio, self.last_tau + self.post), t_avail)]
        return []


# ---------------------------------------------------------------------------------------------------- noise floor
class RollingFloor:
    """Causal background level per frame (the quiet gate): the ``q``-th percentile (numpy linear) of the frame levels
    ``10*log10(mean(x**2) + 1e-12)`` (float64) of the last ``window_s`` seconds, the current frame included, as
    float32. Same values as the offline ``sim.noise_floor_db`` (6 s, q = 2)."""

    def __init__(self, window_s: float = 6.0, q: float = 2.0):
        self.window = max(1, int(window_s / FS))
        self.q = float(q)
        self.reset()

    def reset(self) -> None:
        self._hist: deque[float] = deque()
        self._sorted: list[float] = []

    def push(self, frame: np.ndarray) -> float:
        f = np.asarray(frame, dtype=np.float64)
        d = float(10 * np.log10(np.mean(f ** 2) + 1e-12))
        if len(self._hist) == self.window:
            old = self._hist.popleft()
            del self._sorted[bisect.bisect_left(self._sorted, old)]
        self._hist.append(d)
        bisect.insort(self._sorted, d)
        a = self._sorted
        n = len(a)
        v = (n - 1) * (self.q / 100.0)
        lo = math.floor(v)
        g = v - lo
        lo = min(max(lo, 0), n - 1)
        hi = min(lo + 1, n - 1)
        x0, x1 = a[lo], a[hi]
        dd = x1 - x0
        val = x1 - dd * (1.0 - g) if g >= 0.5 else x0 + dd * g
        return float(np.float32(val))


# ---------------------------------------------------------------------------------------------------- models
_MODEL_CACHE: dict[tuple, Any] = {}
_MODEL_LOCK = threading.Lock()


def _is_symbol(tok: str) -> bool:
    s = tok.replace("▁", "").strip()
    return not s or all(unicodedata.category(c)[0] in "PSZ" for c in s)


class ZipformerModel:
    """A shared sherpa-onnx streaming transducer (one per model, precision, and thread count per process); decoding of
    the sessions' streams is serialized by ``lock``."""

    def __init__(self, kind: str, models_dir: str, threads: int = 1, precision: str = "int8"):
        import sherpa_onnx  # optional dependency: only with the word layer on

        table = ZF_MODELS_FP32 if precision == "fp32" else ZF_MODELS
        sub, suf = table[kind]
        d = os.path.join(models_dir, sub)
        dec = f"{d}/decoder-{suf}.onnx"
        if kind == "zf_ml" and precision == "int8":
            dec = f"{d}/decoder-epoch-75-avg-11-chunk-16-left-128.onnx"
        self.kind = kind
        self.precision = precision
        self.rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=f"{d}/tokens.txt", encoder=f"{d}/encoder-{suf}.onnx", decoder=dec,
            joiner=f"{d}/joiner-{suf}.onnx", num_threads=threads, sample_rate=SR, feature_dim=80,
            decoding_method="greedy_search", provider="cpu", enable_endpoint_detection=False)
        self.lock = threading.Lock()

    @classmethod
    def shared(cls, kind: str, models_dir: str, threads: int = 1, precision: str = "int8") -> ZipformerModel:
        key = ("zf", kind, precision, models_dir, threads)
        with _MODEL_LOCK:
            m = _MODEL_CACHE.get(key)
            if m is None:
                m = _MODEL_CACHE[key] = cls(kind, models_dir, threads, precision=precision)
            return m


class ZipformerStream:
    """One session's recognizer stream: ``step(frame)`` -> the new tokens ``[(token time s, token)]`` (stream time)."""

    def __init__(self, model: ZipformerModel):
        self.model = model
        self.s = model.rec.create_stream()
        self._n = 0

    def step(self, frame: np.ndarray) -> list[tuple[float, str]]:
        rec = self.model.rec
        with self.model.lock:
            self.s.accept_waveform(SR, frame)
            did = False
            while rec.is_ready(self.s):
                rec.decode_stream(self.s)
                did = True
            if not did:
                return []
            r = rec.get_result_all(self.s)
            toks, ts = list(r.tokens), list(r.timestamps)
        if len(toks) <= self._n:
            return []
        out = []
        for k in range(self._n, len(toks)):
            out.append((float(ts[k]) if k < len(ts) else None, toks[k]))
        self._n = len(toks)
        return out


class SenseVoiceModel:
    """SenseVoice-small CTC on onnxruntime (calibration notes). ``probe(x, lang)`` -> greedy content
    tokens ``[(time s relative to x, token id, posterior)]``."""

    LFR_M, LFR_N = 7, 6
    OUT_HOP = LFR_N * 0.010

    def __init__(self, model_dir: str, threads: int = 1):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.s = ort.InferenceSession(f"{model_dir}/model.int8.onnx", so, providers=["CPUExecutionProvider"])
        meta = self.s.get_modelmeta().custom_metadata_map
        self.neg_mean = np.array([float(v) for v in meta["neg_mean"].split(",")], np.float32)
        self.inv_std = np.array([float(v) for v in meta["inv_stddev"].split(",")], np.float32)
        self.lang_id = {k[5:]: int(v) for k, v in meta.items() if k.startswith("lang_")}
        self.without_itn = int(meta["without_itn"])
        self.tokens = [ln.rsplit(" ", 1)[0] if " " in ln else ln.rstrip("\n")
                       for ln in open(f"{model_dir}/tokens.txt", encoding="utf-8").read().splitlines()]
        punct = set("。、，,.!?！？…・「」『』\"'“”‘’-—:：;；()（）▁ ")
        self.is_content = np.zeros(len(self.tokens), bool)
        for i, t in enumerate(self.tokens):
            if t.startswith("<") and t.endswith(">"):
                continue
            s = t.replace("▁", "")
            if s and not all(c in punct for c in s):
                self.is_content[i] = True

    @classmethod
    def shared(cls, models_dir: str, threads: int = 1) -> SenseVoiceModel:
        key = ("sv", models_dir, threads)
        with _MODEL_LOCK:
            m = _MODEL_CACHE.get(key)
            if m is None:
                m = _MODEL_CACHE[key] = cls(os.path.join(models_dir, SV_MODEL), threads)
            return m

    def _fbank(self, x: np.ndarray) -> np.ndarray:
        import kaldi_native_fbank as knf  # optional dependency: only with the word layer on

        opts = knf.FbankOptions()
        opts.frame_opts.dither = 0.0
        opts.frame_opts.snip_edges = True
        opts.frame_opts.samp_freq = SR
        opts.frame_opts.window_type = "hamming"
        opts.mel_opts.num_bins = 80
        f = knf.OnlineFbank(opts)
        f.accept_waveform(SR, (x * 32768.0).astype(np.float32).tolist())
        f.input_finished()
        n = f.num_frames_ready
        if n == 0:
            return np.zeros((0, 80), np.float32)
        return np.stack([f.get_frame(i) for i in range(n)]).astype(np.float32)

    def _lfr(self, feats: np.ndarray) -> np.ndarray:
        M, N = self.LFR_M, self.LFR_N
        T = feats.shape[0]
        pad = (M - 1) // 2
        feats = np.concatenate([np.repeat(feats[:1], pad, 0), feats], 0)
        T_lfr = int(np.ceil(T / N))
        out = []
        for i in range(T_lfr):
            seg = feats[i * N: i * N + M]
            if seg.shape[0] < M:
                seg = np.concatenate([seg, np.repeat(feats[-1:], M - seg.shape[0], 0)], 0)
            out.append(seg.reshape(-1))
        return np.stack(out).astype(np.float32)

    def probe(self, x: np.ndarray, lang: str) -> list[tuple[float, int, float]]:
        f = self._lfr(self._fbank(x))
        f = (f + self.neg_mean) * self.inv_std
        logits = self.s.run(None, {
            "x": f[None], "x_length": np.array([f.shape[0]], np.int32),
            "language": np.array([self.lang_id.get(lang, 0)], np.int32),
            "text_norm": np.array([self.without_itn], np.int32)})[0][0]
        lg = logits[4:]
        m = lg.max(axis=1, keepdims=True)
        p = np.exp(lg - m)
        p /= p.sum(axis=1, keepdims=True)
        ids = p.argmax(axis=1)
        toks = []
        prev = -1
        for i, kk in enumerate(ids):
            kk = int(kk)
            if kk != prev and kk != 0:
                toks.append((i * self.OUT_HOP, kk, float(p[i, kk])))
            prev = kk
        return [(t, kk, pp) for t, kk, pp in toks if self.is_content[kk]]


# ---------------------------------------------------------------------------------------------------- evidence sources
class ZfEvidence:
    """Zipformer tokens -> evidence. ``feed(frame)`` returns ``[(t_audio, conf, alive)]`` (source time: seconds since
    this source's first frame); punctuation / symbol tokens are dropped (sim2.zf_evidence)."""

    def __init__(self, stream: Any):
        self.stream = stream      # .step(frame) -> [(token time, token)]
        self._n = 0

    def feed(self, frame: np.ndarray) -> list[tuple[float, list[float], list[float]]]:
        self._n += len(frame)
        new = self.stream.step(frame)
        t_fed = self._n / SR
        taus = [(t_fed if tau is None else tau) for tau, tok in new if not _is_symbol(tok)]
        return [(t_fed, taus, taus)] if taus else []


class SvEvidence:
    """SenseVoice probes -> evidence (sim.sv_evidence): a probe every ``hop_s`` on the last ``window_s`` seconds; a
    token is alive if its posterior >= theta (and it is not within ``edge`` of a truncated window's left end),
    confirmed if a token of the same id within +-tol was alive in each of the previous k-1 probes."""

    def __init__(self, model: Any, p: WordLangParams, lang: str):
        self.model = model        # .probe(x, lang) -> [(rel time, id, posterior)] (content tokens)
        self.p = p
        self.lang = lang if lang in LANGS else "auto"
        self.hs = int(round(p.hop_s * SR))
        self.ws = int(round(p.window_s * SR))
        self._buf = np.zeros(0, np.float32)    # the last ws samples
        self._n = 0                             # samples fed
        self._next = self.hs                    # sample count of the next probe
        self._hist: list[list[tuple[float, int]]] = []

    def feed(self, frame: np.ndarray) -> list[tuple[float, list[float], list[float]]]:
        frame = np.asarray(frame, dtype=np.float32)
        out = []
        self._n += len(frame)
        self._buf = np.concatenate([self._buf, frame])
        while self._next <= self._n:
            end = self._next
            st = max(0, end - self.ws)                 # the window [st, end) in source samples
            off = self._n - len(self._buf)             # source sample index of buf[0]
            x = self._buf[st - off:end - off]
            t0 = st / SR
            toks = [(t0 + t, kk, pp) for t, kk, pp in self.model.probe(x, self.lang)]
            out.append(self._evidence(end / SR, t0, toks))
            self._next += self.hs
        # the next probe ends after self._n, so its window starts after self._n - ws
        if len(self._buf) > self.ws:
            self._buf = self._buf[-self.ws:]
        return out

    def _evidence(self, t: float, t0: float, toks: list[tuple[float, int, float]]):
        p = self.p
        alive = [(tt, kk) for tt, kk, pp in toks if pp >= p.theta and (t0 == 0 or tt >= t0 + p.edge)]
        conf = []
        if p.k <= 1:
            conf = [tt for tt, _ in alive]
        else:
            for tt, kk in alive:
                ok = len(self._hist) >= p.k - 1
                if ok:
                    for h in self._hist[-(p.k - 1):]:
                        if not any(kk == k2 and abs(tt - t2) <= p.tol for t2, k2 in h):
                            ok = False
                            break
                if ok:
                    conf.append(tt)
        self._hist.append(alive)
        if len(self._hist) > 8:
            self._hist.pop(0)
        return (t, conf, [tt for tt, _ in alive])


def preload_models(cfg: WordLayerConfig) -> None:
    """Load every recognizer the configured languages use (the process-wide shared instances)."""
    for p in cfg.by_lang.values():
        if p.model == "sv":
            SenseVoiceModel.shared(cfg.models_dir, cfg.threads)
        elif p.model != "none":
            ZipformerModel.shared(p.model, cfg.models_dir, cfg.threads, precision=p.precision)


def build_source(p: WordLangParams, lang: str, cfg: WordLayerConfig) -> Any:
    if p.model == "sv":
        return SvEvidence(SenseVoiceModel.shared(cfg.models_dir, cfg.threads), p, lang)
    return ZfEvidence(ZipformerStream(ZipformerModel.shared(p.model, cfg.models_dir, cfg.threads, precision=p.precision)))


class EvidenceFeed:
    """Runs an evidence source for one session from audio position ``offset`` (samples) on.

    sync: the source runs in the caller's frame loop; an item is released at the first ``poll(t_now)`` with
          ``t_now >= t_audio + lat`` (the offline simulation's timing).
    thread: the source runs on a worker thread; an item is released at the first ``poll`` after it arrived, with
          ``t_avail`` = that poll's ``t_now``. ``late_s`` keeps how late items were (t_avail - t_audio)."""

    def __init__(self, source: Any, offset: int, lat: float, sync: bool = True):
        self.source = source
        self.offset_s = offset / SR
        self.lat = float(lat)
        self.sync = sync
        self._pending: deque[tuple[float, float, list[float], list[float]]] = deque()
        self.compute_s = 0.0
        self.late_s: deque[float] = deque(maxlen=20000)    # thread mode: t_avail - t_audio of the latest items
        self._q: queue.Queue | None = None
        self._out: deque | None = None
        self._thread: threading.Thread | None = None
        if not sync:
            self._q = queue.Queue()
            self._out = deque()
            self._thread = threading.Thread(target=self._run, args=(self._q, self._out), name="word-layer", daemon=True)
            self._thread.start()

    def _abs(self, items):
        o = self.offset_s
        if o == 0.0:
            return items
        return [(t + o, [c + o for c in conf], [a + o for a in alive]) for t, conf, alive in items]

    def _run(self, q: queue.Queue, out: deque) -> None:
        while True:
            frame = q.get()
            if frame is None:
                return
            t0 = time.perf_counter()
            try:
                items = self.source.feed(frame)
            except Exception:  # noqa: BLE001 - a broken recognizer must not take the session down
                log.exception("word layer recognizer failed; the word layer stops for this session")
                return
            self.compute_s += time.perf_counter() - t0
            if items:
                out.append(self._abs(items))

    def feed(self, frame: np.ndarray) -> None:
        if self.sync:
            t0 = time.perf_counter()
            items = self.source.feed(frame)
            self.compute_s += time.perf_counter() - t0
            for t, conf, alive in self._abs(items):
                self._pending.append((t + self.lat, t, conf, alive))
        else:
            assert self._q is not None
            self._q.put(np.array(frame, dtype=np.float32, copy=True))

    def poll(self, t_now: float) -> list[Evidence]:
        out: list[Evidence] = []
        if self.sync:
            while self._pending and self._pending[0][0] <= t_now:
                out.append(self._pending.popleft())
            return out
        assert self._out is not None
        while self._out:
            for t, conf, alive in self._out.popleft():
                out.append((t_now, t, conf, alive))
                self.late_s.append(t_now - t)
        return out

    def pending_min(self) -> float | None:
        """sync mode: the earliest release time of an item already computed but not yet released (None: none, or
        thread mode, where it is not known)."""
        if self.sync and self._pending:
            return self._pending[0][0]
        return None

    def close(self) -> None:
        if self._q is not None:
            self._q.put(None)
            self._q = None


# ---------------------------------------------------------------------------------------------------- shared wrapper
class _DetectorProxy:
    """The ``EndpointDetector`` surface the controller uses, forwarded to the wrapped detector."""

    inner: EndpointDetector

    @property
    def cfg(self):
        return self.inner.cfg

    @property
    def state(self):
        return self.inner.state

    @property
    def position(self) -> int:
        return self.inner.position

    @property
    def turn_start(self):
        return self.inner.turn_start

    @property
    def input_revision(self) -> int:
        return self.inner.input_revision

    @property
    def _last_voiced(self):
        return self.inner._last_voiced

    @property
    def score_fn(self):
        return self.inner.score_fn

    @property
    def trace(self) -> bool:
        return self.inner.trace

    @trace.setter
    def trace(self, v: bool) -> None:
        self.inner.trace = v

    @property
    def vote_fn(self):
        return self.inner.vote_fn

    @vote_fn.setter
    def vote_fn(self, fn) -> None:
        self.inner.vote_fn = fn

    def turn_audio(self) -> np.ndarray:
        return self.inner.turn_audio()


class _WordLayerBase(_DetectorProxy):
    """Language tracking, the evidence feed, the word turn and the quiet-gate floor, shared by both unions."""

    def __init__(self, inner: EndpointDetector, cfg: WordLayerConfig, lang_fn: Callable[[], str | None],
                 preroll_ms: float = 0.0,
                 source_factory: Callable[[WordLangParams, str], Any] | None = None):
        self.inner = inner
        self.wcfg = cfg
        self.lang_fn = lang_fn
        self.preroll = int(round(max(0.0, preroll_ms) * SR / 1000.0))
        self._source_factory = source_factory or (lambda p, lang: build_source(p, lang, cfg))
        self._floor = RollingFloor() if any(p.floor_db is not None for p in cfg.by_lang.values()) else None
        self._lang: str | None = object()  # type: ignore[assignment]  # sentinel: first push sets up
        self.params: WordLangParams | None = None
        self.wd: WordDetector | None = None
        self.feed: EvidenceFeed | None = None
        self._frames = 0
        self.stats: dict[str, Any] = {"lang_switches": 0, "word_opens": 0}

    def _switch(self, lang: str | None) -> None:
        """(Re)start the word layer for ``lang`` at the current position: fresh recognizer stream, fresh word turn."""
        if self.feed is not None:
            self.feed.close()
        self._lang = lang
        self.params = self.wcfg.params(lang)
        self.wd = WordDetector.from_params(self.params) if self.params is not None else None
        self.feed = None
        if self.params is not None:
            src = self._source_factory(self.params, lang or "")
            self.feed = EvidenceFeed(src, self.inner.position, self.params.lat, sync=self.wcfg.sync)
        self.stats["lang_switches"] += 1
        self._on_switch()

    def _on_switch(self) -> None:  # pragma: no cover - overridden
        pass

    def _begin_frame(self, frame: np.ndarray) -> float | None:
        lang = self.lang_fn()
        if lang != self._lang:
            self._switch(lang)
        fl = self._floor.push(frame) if self._floor is not None else None
        if self.feed is not None:
            self.feed.feed(frame)
        return fl

    def close(self) -> None:
        if self.feed is not None:
            self.feed.close()

    def reset(self) -> None:
        self.inner.reset()

    def describe(self) -> dict[str, Any]:
        return {"word_layer": dict(self.wcfg.describe(), lang=self._lang if isinstance(self._lang, str) else None)}


class PUnionDetector(_WordLayerBase):
    """Probability-level union (sim2.run_punion). The wrapped EndpointDetector gets ``max(prob, w)``, w = 1 while the
    word turn is open (as known at this frame). Turn audio start (``EndpointEvent.audio_start_sample``, set on
    speech_started and turn_end only when the word layer moved it):
      * word-driven turn (prob < speech_threshold on the onset frames): first token - pre;
      * otherwise turn start - preroll, or the first token - pre if a word turn is open and that is earlier.
    turn_end also ends the word turn (its tokens are inside the delivered audio). Quiet gate (``floor_db``): while the
    noise floor is below it, w does not hold open a turn the acoustic VAD started."""

    def __init__(self, *a: Any, **kw: Any):
        super().__init__(*a, **kw)
        self._q_hist: deque[float] = deque(maxlen=self.inner.cfg.onset_frames + self.inner.cfg.confirm_frames)
        self._last_end = 0.0            # seconds: end of the latest delivered turn (the word layer's block)
        self._onset_tau: float | None = None
        self._cur_source: str | None = None
        self._cur_start: int | None = None

    def _on_switch(self) -> None:
        self._onset_tau = None

    def push(self, frame: np.ndarray, prob: float, t_now: float | None = None) -> list[EndpointEvent]:
        """One 512-sample frame and its acoustic probability. ``t_now`` (seconds; default the frame end) is when the
        probability is known: synchronous evidence is released up to it (tests / offline equivalence pass the
        VAD's ready time)."""
        self._frames += 1
        t_audio = self._frames * FS
        if t_now is None:
            t_now = t_audio
        fl = self._begin_frame(frame)
        wd = self.wd
        if wd is not None and self.feed is not None:
            for ta, ta_audio, conf, alive in self.feed.poll(t_now):
                wd.block = self._last_end
                for e in wd.update(ta, ta_audio, conf, alive):
                    if e[0] == "open":
                        self._onset_tau = wd.first_tau
                        self.stats["word_opens"] += 1
            wd.tick(t_audio, t_now)
        w = 1.0 if (wd is not None and wd.active) else 0.0
        p = self.params
        if (w and p is not None and p.floor_db is not None and fl is not None and self._cur_source is not None
                and self._cur_source != "word" and fl < p.floor_db):
            w = 0.0   # quiet: the word layer may open a turn but does not hold an acoustic turn open
        q = float(prob)
        self._q_hist.append(q)
        events = self.inner.push(frame, max(q, w))
        for ev in events:
            if ev.kind == "speech_started":
                ts = ev.turn_start_sample if ev.turn_start_sample is not None else ev.at_sample
                word_driven = max(self._q_hist) < self.inner.cfg.speech_threshold and self._onset_tau is not None
                start = None
                if word_driven:
                    start = int(round((self._onset_tau - p.pre) * SR))
                    self._cur_source = "word"
                else:
                    if wd is not None and wd.active and self._onset_tau is not None:
                        ws = int(round((self._onset_tau - p.pre) * SR))
                        if ws < ts - self.preroll:
                            start = ws
                    self._cur_source = "base"
                self._cur_start = start
                ev.audio_start_sample = start
            elif ev.kind == "turn_end" and self._cur_source is not None:
                ev.audio_start_sample = self._cur_start
                self._last_end = max(self._last_end, ev.at_sample / SR)
                self._cur_source = None
                self._cur_start = None
                self._onset_tau = None
                if wd is not None:
                    wd.active, wd.recent = False, []
        return events

    def take_pending_score(self) -> tuple[int | None, int, int, np.ndarray] | None:
        return self.inner.take_pending_score()

    def apply_score_result(self, turn_start: int | None, input_revision: int, result: Any,
                           t_now: float | None = None) -> list[EndpointEvent]:
        events = self.inner.apply_score_result(turn_start, input_revision, result)
        wd = self.wd
        for ev in events:
            if ev.kind == "turn_end" and self._cur_source is not None:
                ev.audio_start_sample = self._cur_start
                self._last_end = max(self._last_end, ev.at_sample / SR)
                self._cur_source = None
                self._cur_start = None
                self._onset_tau = None
                if wd is not None:
                    wd.active, wd.recent = False, []
        return events


@dataclass
class _Seg:
    """One member of a segment-level union group (seconds)."""

    src: str                      # base | word
    emit: float                   # when it was known that it started
    start: float                  # audio start
    end: float | None = None      # audio end (None while open)
    t_ready: float | None = None  # when it closed (None while open)
    first_tau: float = 0.0        # word: first token
    last_tau: float = -1e9        # word: last token so far (lower bound of its end while open)
    end_ev: EndpointEvent | None = None   # base: the detector's turn_end


@dataclass
class _Group:
    members: list[_Seg]
    emit: float
    start: float

    def open_members(self) -> list[_Seg]:
        return [m for m in self.members if m.t_ready is None]

    def t_ready(self) -> float:
        return max(m.t_ready for m in self.members)      # only when none is open

    def end(self) -> float:
        return max(m.end for m in self.members)          # only when none is open


class SUnionDetector(_WordLayerBase):
    """Segment-level union (sim2.base_segments + word_segments + merge), causal, with the EndpointDetector interface.

    The wrapped EndpointDetector runs on the acoustic probability alone (its judgement is unchanged) and gives the
    "base" segments; the word layer alone gives "word" segments (start = first token - pre, end = last token + post,
    the delivered-audio rule with block = the latest end of a delivered base segment or a closed word segment). A
    segment joins the open group when it starts before the group is delivered (the group is delivered when its last
    member has closed) and its audio range is within ``merge_gap_s`` of the group's; a word segment does not join while
    the noise floor is below ``floor_db`` (quiet gate). The controller sees one ``speech_started`` per group and one
    ``turn_end`` when the group is delivered; a group that is not a single detector turn carries its audio range in
    ``audio_start_sample`` / ``audio_end_sample``.

    The join test uses the members' final audio ranges offline; here they are known only as lower bounds while a
    member is open (a detector turn ends at or after the current position; a word segment at or after its last token +
    min(T, post)). When a bound cannot decide while a member is still open, the segment joins and
    ``stats['undetermined']`` counts it (offline it might have started a second, overlapping group; the controller
    takes one turn at a time). Once every member has closed the test is exact."""

    def __init__(self, *a: Any, **kw: Any):
        super().__init__(*a, **kw)
        self.gap = float(self.wcfg.merge_gap_s)
        self._base_done: list[tuple[float, float]] = []   # (t_ready, end) of closed detector turns
        self._base_last_end = 0.0
        self._own_end = -1e9                               # latest end of a closed word segment
        self._base: _Seg | None = None
        self._word: _Seg | None = None
        self._word_in_group = False
        self._g: _Group | None = None
        self._floors: dict[int, float] = {}
        self.delivered: deque[dict[str, Any]] = deque(maxlen=64)   # group records (equivalence checks, logs)
        self.stats.update(undetermined=0, deferred=0, floor_dropped=0, word_only_groups=0)

    # --------------------------------------------------------------- interface
    @property
    def state(self):
        from alicization.turn.endpoint import InputState

        s = self.inner.state
        if self._g is not None and s in (InputState.SILENCE, InputState.ONSET_CANDIDATE):
            return InputState.SPEAKING      # a turn (group) is open although the detector is idle
        return s

    def _on_switch(self) -> None:
        # a word segment of the previous language ends here
        w = self._word
        if w is not None:
            t = self._frames * FS
            self._close_word(t, t, [])

    # --------------------------------------------------------------- word side
    def _block(self, ta: float) -> float:
        b = -1e9
        for tr, end in self._base_done:
            if tr <= ta and end > b:
                b = end
        return max(b, self._own_end)

    def _close_word(self, end: float, t_ready: float, out: list[EndpointEvent]) -> None:
        w = self._word
        if w is None:
            return
        w.end, w.t_ready = end, t_ready
        self._own_end = max(self._own_end, end)
        self._word = None
        self._word_in_group = False

    def _word_events(self, evs: list[tuple], out: list[EndpointEvent]) -> None:
        wd = self.wd
        for e in evs:
            if e[0] == "open":
                self.stats["word_opens"] += 1
                seg = _Seg("word", e[1], e[2], first_tau=wd.first_tau, last_tau=wd.last_tau)
                self._word = seg
                self._word_in_group = self._open(seg, out)
            else:
                self._close_word(e[1], e[2], out)

    # --------------------------------------------------------------- grouping
    def _lb_end(self, m: _Seg) -> float:
        if m.t_ready is not None:
            return m.end
        if m.src == "base":
            return self.inner.position / SR
        p = self.params
        return m.last_tau + (min(p.T, p.post) if p is not None else 0.0)

    def _open(self, seg: _Seg, out: list[EndpointEvent]) -> bool:
        """A segment starts. Returns whether it is part of a group (False: dropped by the quiet gate)."""
        g = self._g
        if g is not None:
            open_m = g.open_members()
            if open_m or seg.emit <= g.t_ready():
                c1 = seg.start <= max(self._lb_end(m) for m in g.members) + self.gap   # exact once all closed
                c2 = self._lb_end(seg) >= g.start - self.gap
                if c1 or open_m:
                    if not (c1 and c2):
                        self.stats["undetermined"] += 1
                    if seg.src == "word" and self._quiet(seg.emit):
                        self.stats["floor_dropped"] += 1
                        return False
                    g.members.append(seg)
                    g.start = min(g.start, seg.start)
                    return True
            self._deliver(out)
        self._g = _Group([seg], seg.emit, seg.start)
        if seg.src == "word":
            self.stats["word_only_groups"] += 1
            out.append(EndpointEvent("speech_started", self.inner.position, self.inner.input_revision,
                                     int(round(seg.first_tau * SR)), reason="word_layer",
                                     audio_start_sample=int(round(seg.start * SR))))
        return True

    def _quiet(self, emit: float) -> bool:
        p = self.params
        if p is None or p.floor_db is None or not self._floors:
            return False
        i = max(0, int(emit / FS) - 1)
        i = min(i, max(self._floors))
        fl = self._floors.get(i)
        return fl is not None and fl < p.floor_db

    def _deliver(self, out: list[EndpointEvent], passthrough: EndpointEvent | None = None) -> None:
        g = self._g
        self._g = None
        rec = {"t_started_emit": g.emit, "seg_start": g.start, "seg_end": g.end(), "t_ready": g.t_ready(),
               "source": "+".join(dict.fromkeys(m.src for m in g.members)), "n_members": len(g.members)}
        self.delivered.append(rec)
        if passthrough is not None:
            out.append(passthrough)          # a single detector turn, delivered when it ended: unchanged
            return
        base = [m for m in g.members if m.src == "base" and m.end_ev is not None]
        a0, a1 = int(round(g.start * SR)), int(round(g.end() * SR))
        if base:
            ev = replace(base[-1].end_ev, at_sample=self.inner.position, audio_start_sample=a0, audio_end_sample=a1)
        else:
            ev = EndpointEvent("turn_end", self.inner.position, self.inner.input_revision,
                               int(round(min(m.first_tau for m in g.members) * SR)), reason="word_layer",
                               audio_start_sample=a0, audio_end_sample=a1)
        out.append(ev)

    # --------------------------------------------------------------- frame
    def push(self, frame: np.ndarray, prob: float, t_now: float | None = None) -> list[EndpointEvent]:
        """One frame. ``t_now`` (default the frame end) is when the detector's result for it is known (base segment
        times); word evidence is released up to the frame end (sync mode)."""
        self._frames += 1
        k = self._frames - 1
        t_frame = self._frames * FS
        if t_now is None:
            t_now = t_frame
        fl = self._begin_frame(frame)
        if fl is not None:
            self._floors[k] = fl
            self._floors.pop(k - 8, None)
        out: list[EndpointEvent] = []
        wd = self.wd
        if wd is not None and self.feed is not None:
            for ta, ta_audio, conf, alive in self.feed.poll(t_frame):
                wd.block = self._block(ta)
                self._word_events(wd.update(ta, ta_audio, conf, alive), out)
                if self._word is not None:
                    self._word.last_tau = wd.last_tau
            self._word_events(wd.tick(t_frame, t_frame + self.params.lat), out)
        passthrough = None
        for ev in self.inner.push(frame, prob):
            if ev.kind == "speech_started":
                ts = ev.turn_start_sample if ev.turn_start_sample is not None else ev.at_sample
                seg = _Seg("base", t_now, max(ts / SR - self.preroll / SR, self._base_last_end, 0.0))
                self._base = seg
                self._open(seg, out)
                if self._g is not None and self._g.members == [seg]:
                    out.append(ev)               # the detector's turn opens the group: its own event
            elif ev.kind == "turn_end" and self._base is not None:
                b = self._base
                self._base = None
                b.end, b.t_ready, b.end_ev = ev.at_sample / SR, t_now, ev
                self._base_done.append((t_now, b.end))
                self._base_last_end = max(self._base_last_end, b.end)
                g = self._g
                if g is not None and g.members == [b] and self._can_deliver(g):
                    self._deliver(out, passthrough=ev)
                    passthrough = ev
            else:
                out.append(ev)
        g = self._g
        if g is not None and passthrough is None and not g.open_members():
            if self._can_deliver(g):
                self._deliver(out)
            else:
                self.stats["deferred"] += 1
        return out

    def take_pending_score(self) -> tuple[int | None, int, int, np.ndarray] | None:
        return self.inner.take_pending_score()

    def apply_score_result(self, turn_start: int | None, input_revision: int, result: Any,
                           t_now: float | None = None) -> list[EndpointEvent]:
        t_frame = self._frames * FS
        if t_now is None:
            t_now = t_frame
        out: list[EndpointEvent] = []
        passthrough = None
        for ev in self.inner.apply_score_result(turn_start, input_revision, result):
            if ev.kind == "turn_end" and self._base is not None:
                b = self._base
                self._base = None
                b.end, b.t_ready, b.end_ev = ev.at_sample / SR, t_now, ev
                self._base_done.append((t_now, b.end))
                self._base_last_end = max(self._base_last_end, b.end)
                g = self._g
                if g is not None and g.members == [b] and self._can_deliver(g):
                    self._deliver(out, passthrough=ev)
                    passthrough = ev
            else:
                out.append(ev)
        g = self._g
        if g is not None and passthrough is None and not g.open_members():
            if self._can_deliver(g):
                self._deliver(out)
            else:
                self.stats["deferred"] += 1
        return out

    def _can_deliver(self, g: _Group) -> bool:
        """No segment can still start at or before the group's delivery time (sync: no word result computed but
        not yet released up to then; thread mode: deliver at once)."""
        pm = self.feed.pending_min() if self.feed is not None else None
        return pm is None or pm > g.t_ready()

    def final_group(self, dur: float) -> dict[str, Any] | None:
        """Offline event files only: the group still open when a stream ends (open members end at the stream end)."""
        g = self._g
        if g is None:
            return None
        ends, ready = [], []
        for m in g.members:
            if m.t_ready is None:
                ends.append(self._frames * FS if m.src == "base" else dur)
                ready.append(None)
            else:
                ends.append(m.end)
                ready.append(m.t_ready)
        return {"t_started_emit": g.emit, "seg_start": g.start, "seg_end": max(ends),
                "t_ready": None if None in ready else max(ready),
                "source": "+".join(dict.fromkeys(m.src for m in g.members)), "n_members": len(g.members)}


def build_turn_detector(endpoint_cfg: Any, score_fn: Callable[[np.ndarray], float] | None,
                        word_layer: WordLayerConfig | None = None,
                        lang_fn: Callable[[], str | None] | None = None, preroll_ms: float = 0.0,
                        source_factory: Callable[[WordLangParams, str], Any] | None = None) -> Any:
    """The controller's turn detector: a plain ``EndpointDetector`` unless ``vad.word_layer`` is on."""
    det = EndpointDetector(endpoint_cfg, score_fn=score_fn)
    if word_layer is None or not word_layer.enabled:
        return det
    lf = lang_fn or (lambda: None)
    if word_layer.mode == "punion":
        return PUnionDetector(det, word_layer, lf, preroll_ms=preroll_ms, source_factory=source_factory)
    return SUnionDetector(det, word_layer, lf, preroll_ms=preroll_ms, source_factory=source_factory)
