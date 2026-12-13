"""Stop-intent, pause-hold, new-content, and benign silent-wait classifiers.

* ``detect_stop(text) -> StopIntent | None``: detects explicit stop / cancellation openings
  (``kind="bare"`` or ``kind="redirect"`` with trailing ``rest``).
* ``hold_intent(text) -> "stop" | "pause" | None``: classifies whether speech asks to stop or pause.
* ``new_content(text) -> str | None``: extracts substantive content after leading pauses/go-ons.
* ``is_benign_wait_utterance`` / ``is_status_checkin_utterance``: closed-class English waiting and
  telephony line-check detectors used during read-only tool / thinking holds.

Multilingual stop/pause patterns are loaded from ``src/alicization/turn/models/multilingual_turn_lexicon.json``.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from alicization.turn.lexicon import multilingual_lexicon

_LEX = multilingual_lexicon("turn_stop_intent")

_SEP = (
    r"[\s\u3001\u3002\uff0c,.!\uff01?\uff1f\u2026~\uff5e\u30fb"
    r"\-\u2014:\uff1a;\uff1b\u300c\u300d\u300e\u300f\"'()\uff08\uff09]"
)
_FILLERS: tuple[str, ...] = tuple(_LEX["fillers"])
_FILLER_RE = re.compile(rf"^(?:{_SEP}+|(?:{'|'.join(_FILLERS)})(?={_SEP}|$|[^a-z]))")

_TING_COMPOUND: str = _LEX["ting_compound"]
_STOP_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (name, re.compile(pat, re.IGNORECASE)) for name, pat in _LEX["stop_patterns"]
]
_TAIL_BARE = re.compile(_LEX["tail_bare_pattern"], re.IGNORECASE)
_WAIT_RE = re.compile(_LEX["wait_pattern"], re.IGNORECASE)


@dataclass(frozen=True)
class StopIntent:
    kind: str          # bare | redirect
    phrase: str        # matched stop phrase (normalized)
    rest: str = ""     # trailing request text when kind == "redirect"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "phrase": self.phrase, "rest": self.rest}


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").strip().lower()


def _strip_fillers(s: str) -> str:
    while True:
        m = _FILLER_RE.match(s) or _WAIT_RE.match(s)
        if not m or not m.group(0):
            return s
        s = s[m.end():]


def _match_stop(s: str) -> tuple[str, int] | None:
    for name, p in _STOP_PATTERNS:
        m = p.match(s)
        if m and m.end() > 0:
            return name, m.end()
    return None


_SEP_RE = re.compile(rf"{_SEP}+")


def detect_stop(text: str) -> StopIntent | None:
    """Detect an explicit stop / cancel command at the start of a user utterance, or return None."""
    s = _strip_fillers(normalize(text))
    if not s:
        return None
    hit = _match_stop(s)
    if hit is None:
        return None
    _name, end = hit
    rest = s[end:]
    while True:
        r = _strip_fillers(rest)
        again = _match_stop(r) if r else None
        if again is not None:
            rest = r[again[1]:]
            continue
        m = _TAIL_BARE.match(r) if r else None
        if m is not None:
            rest = r[m.end():]
            continue
        rest = r
        break
    rest = rest.strip()
    phrase = _SEP_RE.sub("", s[: len(s) - len(rest)]) if rest else _SEP_RE.sub("", s)
    if not _SEP_RE.sub("", rest):
        return StopIntent("bare", phrase)
    return StopIntent("redirect", phrase, rest)


STOP_REPLIES: dict[str, str] = dict(_LEX["stop_replies"])


def stop_reply(language: str | None, override: str | None = None) -> str:
    o = (override or "").strip()
    return o or STOP_REPLIES.get(language or "ja", STOP_REPLIES["ja"])


REDIRECT_NOTE: str = _LEX["redirect_note"]


# ---------------------------------------------------------------------------------------------- pause / stop / none
_PAUSE_ACK: str = _LEX["pause_ack"]
_PAUSE_UNIT: str = _LEX["pause_unit"]
_PAUSE_CLAUSE_RE = re.compile(
    rf"^(?:please )?(?:{_PAUSE_ACK}[ \u3001\uff0c,]*)*(?:(?:{_PAUSE_UNIT})[ \u3001\uff0c,]*)+(?: please)?$",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(r"[\u3002\uff0e.!\uff01?\uff1f\u2026,\uff0c\u3001;\uff1b]+")


def hold_intent(text: str) -> str | None:
    """Return ``"stop"``, ``"pause"``, or None for a user utterance."""
    if not text:
        return None
    if detect_stop(text) is not None:
        return "stop"
    t = normalize(text)
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(t) if c.strip()]
    while clauses and re.fullmatch(rf"{_PAUSE_ACK}+", clauses[0], re.IGNORECASE):
        clauses.pop(0)
    if clauses and _PAUSE_CLAUSE_RE.match(clauses[0]):
        return "pause"
    return None


# ---------------------------------------------------------------------------------------------- new content
_GO_ON: str = _LEX["go_on"]
_GO_ON_TAIL: str = _LEX["go_on_tail"]
_GO_ON_RE = re.compile(rf"^(?:{_GO_ON})(?:[ \u3001\uff0c,]*(?:{_GO_ON}))*{_GO_ON_TAIL}$", re.IGNORECASE)
_LEAD_RE = re.compile(rf"^(?:{_PAUSE_ACK}(?=[ \u3001\uff0c,]|$)|{_PAUSE_UNIT}|please)[ \u3001\uff0c,]*", re.IGNORECASE)


def new_content(text: str) -> str | None:
    """Extract substantive content beyond pause/go-on fillers, or return None."""
    if not text or detect_stop(text) is not None:
        return None
    rest: list[str] = []
    for c in _CLAUSE_SPLIT_RE.split(normalize(text)):
        c = c.strip()
        while c:
            m = _LEAD_RE.match(c)
            if not m or not m.group(0):
                break
            c = c[m.end():].strip()
        if c and not _GO_ON_RE.match(c):
            rest.append(c)
    return "\uff0c".join(rest) or None


# ---------------------------------------------------------------------------------------------- silent-phase benign wait
# Closed-class universal English waiting, acknowledgement, and line-check utterances that carry zero new request
# constraints, zero identifiers, and zero stop/negation intent. Used by ``controller.thinking_safe_duplex`` when
# deciding whether an utterance arriving during silent thinking / tool execution should be absorbed rather than
# cancelling in-flight read-only work.
_WAIT_ACK_ATOM = (
    r"ok|okay|sure|alright|all right|got it|gotcha|thanks|thank you|great|fine|sounds good|good|"
    r"yeah|yep|yes|mm+|mm+ ?hm+|uh ?huh|right|cool|perfect|wonderful|of course|certainly|"
    r"go ahead|please go ahead|go on|carry on|okay please|ok please|yes please|sure please"
)
_WAIT_PATIENCE_ATOM = (
    r"take your time|no rush|no problem|no worries|"
    r"i'?ll wait(?: a (?:bit|little|moment|sec|second)(?: longer)?)?|"
    r"i will wait(?: a (?:bit|little|moment|sec|second)(?: longer)?)?|"
    r"i'?ll hold(?: a (?:bit|little|moment)(?: longer)?)?|"
    r"i will hold(?: a (?:bit|little|moment)(?: longer)?)?|"
    r"i'?ll keep holding|i will keep holding|"
    r"i'?ll hang on(?: a (?:bit|little|moment)(?: longer)?)?|"
    r"i will hang on(?: a (?:bit|little|moment)(?: longer)?)?|"
    r"i'?m waiting|i am waiting|i'?m still waiting|i am still waiting|still waiting|"
    r"happy to wait|standing by|i'?m here|i am here|i'?m still here|i am still here|still here|"
    r"i'?m listening|i am listening|no hurry|appreciate it|i appreciate it|i get it|i understand"
)
_WAIT_CHECKIN_ATOM = (
    r"hello|hi|hey|are you there|are you still there|still there|you there|can you hear me|"
    r"hello are you there|anyone there"
)
_TRUNCATED_CHECKIN_RE = re.compile(r"^(?:hello|hi|hey)\s+are you$", re.IGNORECASE)
_WAIT_STATUS_ATOM = (
    r"any updates?(?: on (?:that|those|this|it))?|any luck|did you find anything|have you found anything|"
    r"what did you find|are you still checking|still checking|are you still looking|still looking|"
    r"are you still working(?: on (?:that|this|it))?|how(?:'?s| is) it (?:going|looking)|just checking(?: in)?|"
    r"did you get (?:that|it|anything)"
)
_WAIT_UNIT = rf"(?:{_WAIT_ACK_ATOM}|{_WAIT_PATIENCE_ATOM})"
_WAIT_PHRASE_RE = re.compile(
    rf"^(?:{_WAIT_UNIT})(?:\s+{_WAIT_UNIT}){{0,4}}$",
    re.IGNORECASE,
)
_WAIT_CHECKIN_RE = re.compile(
    rf"^(?:(?:{_WAIT_CHECKIN_ATOM})(?:\s+(?:{_WAIT_CHECKIN_ATOM}))?)$",
    re.IGNORECASE,
)
_STATUS_CHECKIN_FORBID_RE = re.compile(
    r"\b(?:not|never|don'?t|won'?t|can'?t|actually|instead|but|stop|cancel|"
    r"change|switch|different|wrong|are you (?:sure|certain|right|serious|kidding))\b",
    re.IGNORECASE,
)
_STATUS_CHECKIN_PIECE = rf"(?:{_WAIT_CHECKIN_ATOM}|{_WAIT_STATUS_ATOM}|{_WAIT_ACK_ATOM}|{_WAIT_PATIENCE_ATOM}|sorry|please)"
_STATUS_CHECKIN_CORE_RE = re.compile(rf"\b(?:{_WAIT_CHECKIN_ATOM}|{_WAIT_STATUS_ATOM})\b", re.IGNORECASE)
_STATUS_CHECKIN_FULL_RE = re.compile(
    rf"^(?:{_STATUS_CHECKIN_PIECE})(?:\s+{_STATUS_CHECKIN_PIECE}){{0,5}}$",
    re.IGNORECASE,
)
_PUNCT_SPACE_RE = re.compile(r"[^a-z0-9'\s]+")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uac00-\ud7af]")


def _clean_wait_text(text: str) -> str:
    raw_norm = normalize(text).replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    return " ".join(_PUNCT_SPACE_RE.sub(" ", raw_norm).split())


def is_benign_wait_utterance(text: str, *, allow_checkin: bool = True) -> bool:
    """Return True iff ``text`` is strictly a closed-class benign waiting/acknowledgement (or presence check-in when
    ``allow_checkin=True``) utterance with zero stop intent, zero digits, and zero substantive content."""
    raw = (text or "").strip()
    if not raw or _CJK_RE.search(raw) or detect_stop(raw) is not None:
        return False
    if any(ch.isdigit() for ch in raw):
        return False
    cleaned = _clean_wait_text(raw)
    if not cleaned or len(cleaned.split()) > 12:
        return False
    if _STATUS_CHECKIN_FORBID_RE.search(cleaned):
        return False
    if _WAIT_PHRASE_RE.match(cleaned):
        return True
    if allow_checkin and _WAIT_CHECKIN_RE.match(cleaned):
        return True
    return False


def is_status_checkin_utterance(text: str) -> bool:
    """Return True iff ``text`` is a pure universal telephony presence/status check-in (e.g. 'Hello? Any updates?',
    'Are you still checking?', 'Okay, yeah, what did you find?') carrying zero stop/negation intent, zero digits,
    and zero new constraints. Intended strictly for read-only thinking/tool wait (never during write tools)."""
    raw = (text or "").strip()
    if not raw or _CJK_RE.search(raw) or detect_stop(raw) is not None:
        return False
    if any(ch.isdigit() for ch in raw):
        return False
    cleaned = _clean_wait_text(raw)
    if not cleaned or len(cleaned.split()) > 12:
        return False
    if _STATUS_CHECKIN_FORBID_RE.search(cleaned):
        return False
    if _TRUNCATED_CHECKIN_RE.match(cleaned):
        return True
    if not _STATUS_CHECKIN_CORE_RE.search(cleaned):
        return False
    return bool(_STATUS_CHECKIN_FULL_RE.match(cleaned))
