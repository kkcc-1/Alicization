"""controller.repeat_cut: a reply that starts over (says its opening again) is cut there.

Qwen3.8 with the desk prompt wrote some replies twice in one generation - the whole reply, then "\\n\\n\\n" and the
same reply again (English announcements 30-78 % on NUMREAD-v1; the 2026-11-18 acceptance run dF02 in Chinese). The
clause segmenter drops the blank lines, so the controller sees only that a later clause says the first clause
again. A second paragraph with new content (「…很方便。」 then 「至于具体价格，…」) is not touched.
"""
from __future__ import annotations

import re

_PUNCT = re.compile(r"[\s、。，,.．！？!?「」『』\"'“”（）()…：:；;]")
MIN_CHARS = 6            # an opening shorter than this (「はい、」) may well come again legitimately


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
    """controller.repeat_cut_mode: opening. The opening = the first clauses until it has ``OPENING_CHARS`` characters
    (「Yes,」 alone is too short to tell, 「Yes, the results are in.」 is not). A later run of clauses that reads like
    the opening is held; once it covers the whole opening the reply is starting over (cut); a clause that departs
    from it releases what was held."""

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
