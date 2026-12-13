"""Linguistic incompleteness check for Japanese utterance prefixes.

Provides a high-precision fallback check when no end-of-utterance text classifier is loaded:
transcripts ending in bare case particles, te-form, or conjunctive markers are flagged as
incomplete, while sentence-final expressions and explicit question/exclamation marks are complete.
"""

from __future__ import annotations

import re

from alicization.turn.lexicon import multilingual_lexicon

_LEX = multilingual_lexicon("turn_incomplete")
_TRAIL = re.compile(
    r"[\s\u3002\u3001\uff0c\uff0e,.!\uff01?\uff1f\u2026\u300c\u300d\u300e\u300f\uff08\uff09()\"'\uff1a:\uff1b;]+$"
)
_COMMA_END = re.compile(r"[\u3001\uff0c,]\s*$")
COMPLETE_END = ("\uff1f", "?", "\uff01", "!")
EXCEPTIONS: tuple[str, ...] = tuple(_LEX["exceptions"])
MARKERS: tuple[str, ...] = tuple(_LEX["markers"])


def looks_incomplete(text: str) -> tuple[bool, str]:
    """Return (incomplete, reason). Trailing ASR punctuation is ignored except ? and !."""
    raw = (text or "").strip()
    if not raw:
        return False, "empty"
    if raw.endswith(COMPLETE_END):
        return False, "question_or_exclamation"
    if _COMMA_END.search(raw):
        return True, "trailing_comma"
    t = _TRAIL.sub("", raw)
    if not t:
        return False, "empty"
    if t.endswith(EXCEPTIONS):
        return False, "final_expression"
    for m in sorted(MARKERS, key=len, reverse=True):
        if t.endswith(m):
            return True, f"ends_with:{m}"
    return False, "no_marker"
