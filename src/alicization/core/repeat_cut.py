"""``controller.repeat_cut``: detect and cut replies that start repeating their opening clause."""
from __future__ import annotations

import re

_PUNCT = re.compile(
    r"[\s\u3001\u3002\uff0c,.\uff0e\uff01\uff1f!?\u300c\u300d\u300e\u300f\"'\u201c\u201d\uff08\uff09()\u2026\uff1a:\uff1b;]"
)
MIN_CHARS = 6            # openings shorter than this may legitimately recur


def _norm(s: str) -> str:
    return _PUNCT.sub("", s or "").lower()


def _grams(s: str, n: int = 3) -> set[str]:
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


def repeats_opening(clause: str, first: str) -> bool:
    """``clause`` (a later clause of the same generation) says the generation's first clause again."""
    a, b = _norm(first), _norm(clause)
    if len(a) < MIN_CHARS or len(b) < MIN_CHARS:
        return False
    if a == b or b.startswith(a) or a.startswith(b):
        return True
    ga, gb = _grams(a), _grams(b)
    return len(ga & gb) / max(1, min(len(ga), len(gb))) >= 0.8 and 0.5 <= len(b) / len(a) <= 2.0


OPENING_CHARS = 12      # controller.repeat_cut_mode: opening - the opening is the first clauses up to this length
LOOSE = 0.7             # ... and a later clause sharing this much (3-gram overlap) with a first clause of >= 12 chars


def _loosely_repeats(clause: str, first: str) -> bool:
    a, b = _norm(first), _norm(clause)
    if len(a) < OPENING_CHARS or len(b) < OPENING_CHARS:
        return False
    ga, gb = _grams(a), _grams(b)
    return len(ga & gb) / max(1, min(len(ga), len(gb))) >= LOOSE and 0.5 <= len(b) / len(a) <= 2.0


class OpeningGuard:
    """``controller.repeat_cut_mode: opening``: buffer clauses once they resemble the reply's opening
    (first ``OPENING_CHARS`` characters) and cut if the reply starts repeating from the beginning."""

    def __init__(self) -> None:
        self.opening = ""
        self.first = ""
        self.n = 0
        self.complete = False
        self.held: list = []

    def feed(self, clause) -> tuple[str, list]:
        t = _norm(clause.text)
        self.n += 1
        if self.n == 1:
            self.first = clause.text
        if not self.complete:
            self.opening += t
            self.complete = len(self.opening) >= OPENING_CHARS
            return "pass", [clause]
        if not self.held and _loosely_repeats(clause.text, self.first):
            return "cut", []                          # the first clause said again in other words
        buf = "".join(_norm(c.text) for c in self.held) + t
        if buf and self.opening.startswith(buf):
            self.held.append(clause)
            if len(buf) >= len(self.opening):
                return "cut", []
            return "hold", []
        out, self.held = self.held + [clause], []
        if self.opening.startswith(t) and t:          # the departing clause may itself start the opening again
            self.held = [clause]
            return "pass", out[:-1]
        return "pass", out

    def flush(self) -> list:
        out, self.held = self.held, []
        return out
