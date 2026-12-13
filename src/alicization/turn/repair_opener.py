"""Resume evidence classifiers: self-repair openers, explicit "go on" phrases, and pause-only holds.

* ``repair_opener(text) -> "opener" | None``: True when an utterance consists solely of self-repair
  opener words and fillers (e.g., "Oh no! Sorry.", "Actually...", "I mean,") with no trailing question mark.
* ``explicit_go_on(text) -> bool``: True when an utterance explicitly invites the assistant to continue
  (e.g., "Sorry, go ahead.", "No worries, continue.").
* ``pause_only(text) -> bool``: True when an utterance only asks the assistant to wait briefly
  (e.g., "Hold on a second.", "Sorry, wait.").

Pure, stateless, sub-millisecond. Multilingual lexicons are loaded from
``src/alicization/turn/models/multilingual_turn_lexicon.json``.
"""

from __future__ import annotations

import re

from alicization.turn.lexicon import multilingual_lexicon
from alicization.turn.stop_intent import _CLAUSE_SPLIT_RE, normalize

_LEX = multilingual_lexicon("turn_repair_opener")

_SEP = (
    r"[\s\u3001\u3002\uff0c,.!\uff01?\uff1f\u2026~\uff5e\u301c\u30fb"
    r"\-\u2014:\uff1a;\uff1b\u300c\u300d\u300e\u300f\"'()\uff08\uff09]"
)
_SEP_RUN = re.compile(rf"^{_SEP}+")
_SEP_ALL = re.compile(rf"{_SEP}+")
_END = r"(?![a-z0-9'])"

_OPENERS: tuple[str, ...] = tuple(_LEX["openers"])
_TAIL: str = _LEX["tail"]
_FILLERS: tuple[str, ...] = tuple(_LEX["fillers"])


class _Longest:
    """Match each alternative independently and keep the longest match."""

    def __init__(self, words: tuple[str, ...], tail: str = "") -> None:
        self._rx = [re.compile(rf"(?:{w}){tail}{_END}") for w in words]

    def match(self, s: str) -> re.Match[str] | None:
        best = None
        for rx in self._rx:
            m = rx.match(s)
            if m and (best is None or m.end() > best.end()):
                best = m
        return best


_OPENER_RE = _Longest(_OPENERS, _TAIL)
_FILLER_RE = _Longest(_FILLERS)

_EXCLUDED = frozenset(_LEX["excluded"])
_QUESTION_END = re.compile(rf"\?{_SEP}*$")


def _strip_lead(s: str, extra: _Longest | None = None) -> tuple[str, int]:
    """Strip separators, fillers, openers (and optional ``extra``) from the start."""
    openers = 0
    while s:
        m = _SEP_RUN.match(s)
        if m:
            s = s[m.end():]
            continue
        best, is_op = 0, False
        for rx, op in ((_OPENER_RE, True), (_FILLER_RE, False), (extra, False)):
            if rx is None:
                continue
            mm = rx.match(s)
            if mm and mm.end() > best:
                best, is_op = mm.end(), op
        if not best:
            break
        s = s[best:]
        openers += is_op
    return s, openers


def _norm(text: str | None) -> str:
    return normalize(text or "").replace("\u2019", "'").replace("\u2018", "'")


def repair_opener(text: str | None) -> str | None:
    """Return ``"opener"`` when the utterance is only repair-opener words and fillers, else None."""
    s = _norm(text)
    if not s or _QUESTION_END.search(s):
        return None
    if _SEP_ALL.sub("", s) in _EXCLUDED:
        return None
    rest, openers = _strip_lead(s)
    return "opener" if not rest and openers else None


# ------------------------------------------------------------------------------------------------- explicit go on
_ACKS: tuple[str, ...] = tuple(_LEX["acks"])
_ACK_RE = _Longest(_ACKS)
_GO_ON: tuple[str, ...] = tuple(_LEX["go_on"])
_GO_ON_UNIT = rf"(?:please\s+)?(?:{'|'.join(_GO_ON)})"
_GO_ON_TAIL: str = _LEX["go_on_tail"]
_GO_ON_RE = re.compile(rf"^{_GO_ON_UNIT}(?:\s*{_GO_ON_UNIT})*{_GO_ON_TAIL}{_END}\s*$")

_POLITE_CLAUSE_RE = re.compile(_LEX["polite_clause_pattern"])
_SEP_TRAIL = re.compile(rf"{_SEP}+$")
_CLAUSE_SPLIT_KEEP = re.compile(rf"({_CLAUSE_SPLIT_RE.pattern})")


def explicit_go_on(text: str | None) -> bool:
    """True when the utterance only invites the assistant to continue speaking."""
    s = _norm(text)
    if not s or _QUESTION_END.search(s):
        return False
    clauses: list[str] = []
    before: list[str] = []
    pending = ""
    parts = _CLAUSE_SPLIT_KEEP.split(s)
    for j, part in enumerate(parts):
        if j % 2:
            pending += part
            continue
        c = _SEP_TRAIL.sub("", part.strip())
        if c:
            clauses.append(c)
            before.append(pending)
            pending = ""
    while len(clauses) > 1 and _POLITE_CLAUSE_RE.match(_SEP_RUN.sub("", clauses[-1])):
        clauses.pop()
        if "?" in before.pop():
            return False
    if not clauses:
        return False
    for i, c in enumerate(clauses):
        rest, _ = _strip_lead(c, _ACK_RE)
        if i == len(clauses) - 1:
            return bool(rest) and _GO_ON_RE.match(rest) is not None
        if rest and _GO_ON_RE.match(rest) is None:
            return False
    return False


# ------------------------------------------------------------------------------------------------- pause only
_PAUSE_UNITS: tuple[str, ...] = tuple(_LEX["pause_units"])
_PAUSE_TAIL: str = _LEX["pause_tail"]
_SOFTENERS: tuple[str, ...] = tuple(_LEX["softeners"])
_PAUSE_RE = _Longest(_PAUSE_UNITS, _PAUSE_TAIL)
_SOFTENER_RE = _Longest(_SOFTENERS)
_OPENER_NO_WAIT_RE = _Longest(tuple(w for w in _OPENERS if "wait" not in w), _TAIL)


def pause_only(text: str | None) -> bool:
    """True when the utterance only asks the assistant to wait briefly."""
    from alicization.turn.stop_intent import detect_stop
    s = _norm(text)
    if not s or _QUESTION_END.search(s) or detect_stop(text or "") is not None:
        return False
    units = 0
    while s:
        m = _SEP_RUN.match(s)
        if m:
            s = s[m.end():]
            continue
        best, is_unit = 0, False
        mu = _PAUSE_RE.match(s)
        if mu:
            best, is_unit = mu.end(), True
        for rx in ((_OPENER_NO_WAIT_RE, _FILLER_RE, _ACK_RE, _SOFTENER_RE) if not units
                   else (_OPENER_NO_WAIT_RE, _FILLER_RE, _SOFTENER_RE)):
            mm = rx.match(s)
            if mm and mm.end() > best:
                best, is_unit = mm.end(), False
        if not best:
            break
        s = s[best:]
        units += is_unit
    return not s and units >= 1
