"""Repeat-to-accept ("say it again") tracker for the addressee gate.

A turn arriving within ``window_s`` of a turn judged "not addressed", from the same speaker, that either
repeats nearly the same words (normalized character similarity >= ``min_sim``) or calls the assistant by
name at its start or end is always answered. The first repeat lowers the content threshold to conservative
mode; the second disables content rejection for the remainder of the session.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from alicization.turn.lexicon import multilingual_lexicon

_LEX = multilingual_lexicon("addressee_repeat")
_STRIP = re.compile(r"[\s\W_]+")
_HONORIFIC: tuple[str, ...] = tuple(_LEX["honorific"])
_NOT_VOCATIVE: tuple[str, ...] = tuple(_LEX["not_vocative"])


def norm(text: str) -> str:
    return _STRIP.sub("", unicodedata.normalize("NFKC", text or "")).lower()


def similarity(a: str, b: str) -> float:
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def calls_name(text: str, names: list[str]) -> bool:
    """True when the utterance starts or ends with a vocative call to one of ``names``."""
    t = norm(text)
    for n in names:
        n = norm(n)
        if not n:
            continue
        if t.startswith(n) and not t[len(n):].startswith(_NOT_VOCATIVE):
            return True
        for h in ("",) + tuple(norm(x) for x in _HONORIFIC):
            if t.endswith(n + h):
                return True
    return False


@dataclass
class RepeatConfig:
    enabled: bool = True
    window_s: float = 10.0
    min_sim: float = 0.5
    same_voice_min: float = 0.32     # cosine similarity between the two turns' embeddings (when available)
    register_voice: bool = False     # register repeated speaker voice as an additional known speaker
    skip_merged: bool = False        # skip when the ignored turn's audio was merged in front of this turn

    @classmethod
    def from_mapping(cls, m: dict[str, Any] | None) -> "RepeatConfig":
        m = dict(m or {})
        unknown = set(m) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown addressee.repeat keys: {sorted(unknown)}")
        return cls(**m)


@dataclass
class RepeatTracker:
    cfg: RepeatConfig
    last: dict[str, Any] | None = None    # latest not-addressed turn: {t, text, emb}
    hits: int = field(default=0)          # repeat-to-accept count in this session

    def note_ignored(self, t: float, text: str, emb: np.ndarray | None, turn_id: str | None = None) -> None:
        self.last = {"t": t, "text": text or "", "emb": emb, "turn_id": turn_id}

    def check(self, t: float, text: str, emb: np.ndarray | None, names: list[str],
              merged: tuple[str, ...] | list[str] = ()) -> dict[str, Any] | None:
        """Return ``{why, sim?}`` when this turn qualifies as a repeat, else None."""
        if not self.cfg.enabled or self.last is None or t - self.last["t"] > self.cfg.window_s:
            return None
        if self.cfg.skip_merged and self.last.get("turn_id") is not None and self.last["turn_id"] in merged:
            return None
        if emb is not None and self.last["emb"] is not None and float(emb @ self.last["emb"]) < self.cfg.same_voice_min:
            return None                                   # another voice
        if calls_name(text, names):
            return {"why": "name"}
        s = similarity(text, self.last["text"])
        if s >= self.cfg.min_sim:
            return {"why": "repeat", "sim": round(s, 3)}
        return None

    def hit(self) -> None:
        self.hits += 1
        self.last = None
