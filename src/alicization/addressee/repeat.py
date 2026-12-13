"""「重说就接」: a turn that comes within ``window_s`` of one judged "not addressed", from the same voice, and either
says nearly the same thing (normalised character similarity >= ``min_sim``) or calls her by name at its start /
end, is always answered; the first one moves the session to the conservative threshold, the second turns the
content rule off for the session (fuse.Thresholds.strict). Similarity: NFKC, lower case, whitespace and punctuation
removed, difflib ratio >= ``min_sim`` (.5, params v2 ``resay``)."""
from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

import numpy as np

_STRIP = re.compile(r"[\s\W_]+")
_HONORIFIC = ("さん", "ちゃん", "様", "さま", "くん")
# a name followed by one of these is talked about, not called (アリスが言ってた / 爱丽丝说)
_NOT_VOCATIVE = ("が", "は", "の", "も", "に", "を", "と", "って", "から", "的", "说", "刚", "也", "她", "在", "跟", "和")


def norm(text: str) -> str:
    return _STRIP.sub("", unicodedata.normalize("NFKC", text or "")).lower()


def similarity(a: str, b: str) -> float:
    a, b = norm(a), norm(b)
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def calls_name(text: str, names: list[str]) -> bool:
    """The utterance starts or ends with one of ``names`` (a vocative: 「アリス、…」「…，爱丽丝」)."""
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
    same_voice_min: float = 0.32     # cosine between the two turns' embeddings (when both have one)
    # A turn answered because the speaker said it again (or asked for it on the page) in a voice the voice rule
    # calls another person: register that voice as a further speaker, so its next turns are judged like the main
    # speaker's. Without it a user whose voice is not the profile's (someone else spoke first in the session: HumDial
    # "third party before", 141 of 150 sessions in the 2026-11-16 regression) has to say everything twice.
    register_voice: bool = False
    # a turn whose audio has the ignored turn joined in front of it (controller.overlap2 merge: a swallowed piece is
    # put before the next turn) contains the ignored words, which is not "saying it again" (HumDial third party
    # after, 2026-11-16: 17 third-party turns answered through this)
    skip_merged: bool = False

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
    last: dict[str, Any] | None = None    # the latest not-addressed turn: {t, text, emb}
    hits: int = field(default=0)          # "say it again" events in this session (fuse.Thresholds.strict)

    def note_ignored(self, t: float, text: str, emb: np.ndarray | None, turn_id: str | None = None) -> None:
        self.last = {"t": t, "text": text or "", "emb": emb, "turn_id": turn_id}

    def check(self, t: float, text: str, emb: np.ndarray | None, names: list[str],
              merged: tuple[str, ...] | list[str] = ()) -> dict[str, Any] | None:
        """{why, sim?} when this turn is a repeat (answer it), else None. ``merged``: ids of turns whose audio this
        turn carries in front of its own (skip_merged)."""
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
