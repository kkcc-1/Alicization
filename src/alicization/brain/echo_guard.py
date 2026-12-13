"""Bare one-line / trailing-fragment reply detector (request field ``bare_retry``).

Detects degenerate short replies that only echo the user's topic or end abruptly at a comma or
ellipsis, allowing the brain worker to retry once with ``retry_note`` appended to the reminder.
"""

from __future__ import annotations

import re

from alicization.turn.lexicon import multilingual_lexicon

_LEX = multilingual_lexicon("brain_echo_guard")

MAX_BARE_CHARS = 14
COMMA_END = ("\u3001", "\uff0c", ",")
TRAIL_END = COMMA_END + ("\u2026", "\u2025")
_BARE_JA = re.compile(_LEX["bare_ja_pattern"])
RETRY_NOTES: dict[str, str] = dict(_LEX["retry_notes"])


def is_bare_reply(text: str) -> bool:
    """True when a reply is only a bare echo line or ends abruptly at a comma or ellipsis."""
    t = (text or "").strip()
    if not t:
        return False
    if t.endswith(TRAIL_END):
        return True
    return len(t) <= MAX_BARE_CHARS and _BARE_JA.fullmatch(t) is not None


SENTENCE_END = ("\u3002", "\uff01", "\uff1f", "!", "?")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
# Common English abbreviations whose trailing period does not end a sentence
_ABBREV = frozenset({
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "rd", "ave", "blvd", "mt", "ft",
    "vs", "etc", "eg", "ie", "us", "uk", "am", "pm", "no", "fig", "vol", "approx",
    "inc", "co", "ltd", "corp", "dept", "gov", "sen", "rep", "gen", "col", "lt", "sgt",
    "jan", "feb", "mar", "apr", "aug", "sep", "sept", "oct", "nov", "dec",
})


def _has_latin_sentence_period(t: str) -> bool:
    """True when a pure-Latin string already contains a completed sentence ending in '.'.

    Excludes ellipses ('...'), decimal numbers ('3.5'), domains ('a.com'), single-letter initials ('J.'),
    and common abbreviations ('Dr.', 'e.g.'). Never matches text containing CJK characters.
    """
    if "." not in t or _CJK_RE.search(t) or not _LATIN_RE.search(t):
        return False
    n = len(t)
    for i, ch in enumerate(t):
        if ch != ".":
            continue
        if (i > 0 and t[i - 1] == ".") or (i + 1 < n and t[i + 1] == "."):
            continue
        after = t[i + 1:]
        if after and not (after[0].isspace() or after[0] in "\"')]}»\u201d\u2019"):
            continue
        if i == 0 or not ("A" <= t[i - 1] <= "Z" or "a" <= t[i - 1] <= "z"):
            continue
        j = i - 1
        while j >= 0 and (t[j].isalpha() or t[j] == "."):
            j -= 1
        tok = t[j + 1:i]
        compact = tok.replace(".", "").lower()
        if len(compact) <= 1 or compact in _ABBREV or "." in tok:
            continue
        return True
    return False


def may_be_bare(text_so_far: str) -> bool:
    """True while the streamed prefix could still terminate as a bare or trailing-comma reply."""
    t = (text_so_far or "").strip()
    if len(t) > MAX_BARE_CHARS:
        return False
    if (any(ch in t for ch in SENTENCE_END) or _has_latin_sentence_period(t)) and not is_bare_reply(t):
        return False
    return True


def retry_note(lang: str) -> str:
    return RETRY_NOTES.get(lang) or RETRY_NOTES["ja"]
