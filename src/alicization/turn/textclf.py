"""Tiny text classifiers for turn-taking decisions on ASR transcripts (pure Python at run time, JSON model files).

A model is a logistic regression over sparse features of the transcript: end-anchored suffixes (the last 1..k
characters, which carry the Japanese / Chinese sentence-final morphology), character n-grams of the last
``window`` characters, the punctuation the ASR put at the end, a length bucket and optional numeric extras
(e.g. the clip duration for overlap decisions). Trained offline; this module
only extracts the same features and scores them, in well under a millisecond, with no numpy / sklearn import.

Model JSON::

    {"format": "alicization-textclf-v1", "task": "eou" | "overlap", "features": {...FeatureConfig...},
     "langs": {"ja": {"bias": b, "weights": {feature: w}, "threshold": t, ...}, "zh": {...}},
     "meta": {...}}
"""

from __future__ import annotations

import json
import math
import os
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any

# Everything the ASR may put around the words; the last such run decides the ending-punctuation feature.
_PUNCT = (
    "\\s\u3002\u3001\uff0c\uff0e,.!\uff01?\uff1f\u2026\u30fb"
    "\u300c\u300d\u300e\u300f\uff08\uff09()\\[\\]\u3010\u3011\"'\uff1a:\uff1b;~\u301c"
)
_TRAIL_RE = re.compile(f"[{_PUNCT}]+$")
_INNER_RE = re.compile(f"[{_PUNCT}]+")


def normalize(text: str) -> tuple[str, str]:
    """(normalized words, ending punctuation class) for an ASR transcript."""
    t = unicodedata.normalize("NFKC", text or "").strip().lower()
    m = _TRAIL_RE.search(t)
    tail = m.group(0) if m else ""
    if "?" in tail:
        end = "q"
    elif "!" in tail:
        end = "x"
    elif "\u3001" in tail or "," in tail or "\uff0c" in tail:
        end = "c"
    elif "\u2026" in tail or "..." in tail:
        end = "e"
    elif tail.strip():
        end = "p"
    else:
        end = "n"
    words = _INNER_RE.sub("", t)
    return words, end


@dataclass
class FeatureConfig:
    suffix_max: int = 5          # end-anchored suffixes S1..S<k>
    ngram_max: int = 3           # character n-grams (1..n) of the last `window` characters
    window: int = 10
    prefix_max: int = 0          # start-anchored prefixes P1..P<k> (useful for short overlap phrases)
    whole_max: int = 0           # the whole normalized text as one feature when it is at most this long
    length_buckets: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 12, 20)
    numeric: tuple[str, ...] = ()   # names of numeric extras (passed at predict time)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FeatureConfig":
        d = dict(d)
        for k in ("length_buckets", "numeric"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)


def features(text: str, cfg: FeatureConfig, extras: dict[str, float] | None = None) -> dict[str, float]:
    words, end = normalize(text)
    f: dict[str, float] = {f"END:{end}": 1.0}
    n = len(words)
    if n == 0:
        f["EMPTY"] = 1.0
    b = next((i for i, lim in enumerate(cfg.length_buckets) if n <= lim), len(cfg.length_buckets))
    f[f"LEN:{b}"] = 1.0
    for k in range(1, min(cfg.suffix_max, n) + 1):
        f[f"S{k}:{words[-k:]}"] = 1.0
        f[f"S{k}{end}:{words[-k:]}"] = 1.0 if k <= 2 else 0.0
    for k in range(1, min(cfg.prefix_max, n) + 1):
        f[f"P{k}:{words[:k]}"] = 1.0
    if cfg.whole_max and 0 < n <= cfg.whole_max:
        f[f"W:{words}"] = 1.0
    w = words[-cfg.window:]
    for g in range(1, cfg.ngram_max + 1):
        for i in range(0, len(w) - g + 1):
            key = f"G{g}:{w[i:i + g]}"
            f[key] = f.get(key, 0.0) + 1.0
    for name in cfg.numeric:
        v = (extras or {}).get(name)
        if v is not None:
            f[f"NUM:{name}"] = float(v)
    return {k: v for k, v in f.items() if v}


MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def resolve_model_path(path: str) -> str:
    """``builtin:<name>`` = a model file shipped in alicization/turn/models/; anything else is a filesystem path."""
    if path.startswith("builtin:"):
        return os.path.join(MODEL_DIR, path[len("builtin:"):])
    return path


@dataclass
class LangModel:
    bias: float
    weights: dict[str, float]
    threshold: float = 0.5
    extra: dict[str, Any] = field(default_factory=dict)
    features: FeatureConfig | None = None     # per-language feature set (default: the model's)


class TextClassifier:
    def __init__(self, task: str, cfg: FeatureConfig, langs: dict[str, LangModel], meta: dict[str, Any] | None = None):
        self.task = task
        self.cfg = cfg
        self.langs = langs
        self.meta = meta or {}

    @classmethod
    def load(cls, path: str) -> "TextClassifier":
        path = resolve_model_path(path)
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("format") != "alicization-textclf-v1":
            raise ValueError(f"{path}: not an alicization-textclf-v1 model")
        langs = {k: LangModel(bias=float(v["bias"]), weights={a: float(b) for a, b in v["weights"].items()},
                              threshold=float(v.get("threshold", 0.5)), extra=dict(v.get("extra") or {}),
                              features=FeatureConfig.from_dict(v["features"]) if v.get("features") else None)
                 for k, v in d["langs"].items()}
        return cls(d["task"], FeatureConfig.from_dict(d.get("features") or {}), langs, d.get("meta"))

    def to_dict(self) -> dict[str, Any]:
        return {"format": "alicization-textclf-v1", "task": self.task, "features": asdict(self.cfg),
                "langs": {k: {"bias": v.bias, "threshold": v.threshold, "extra": v.extra,
                              **({"features": asdict(v.features)} if v.features is not None else {}),
                              "weights": {a: round(b, 4) for a, b in sorted(v.weights.items())}}
                          for k, v in self.langs.items()},
                "meta": self.meta}

    def lang_for(self, lang: str | None) -> str:
        if lang in self.langs:
            return lang  # type: ignore[return-value]
        return "ja" if "ja" in self.langs else next(iter(self.langs))

    def prob(self, text: str, lang: str | None = "ja", extras: dict[str, float] | None = None) -> float:
        m = self.langs[self.lang_for(lang)]
        z = m.bias + sum(m.weights.get(k, 0.0) * v for k, v in features(text, m.features or self.cfg, extras).items())
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        e = math.exp(z)
        return e / (1.0 + e)

    def threshold(self, lang: str | None = "ja") -> float:
        return self.langs[self.lang_for(lang)].threshold
