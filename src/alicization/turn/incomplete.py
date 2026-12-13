"""Japanese incompleteness check on a transcript of the user's utterance so far.

smart-turn v3 calls almost every Japanese mid-sentence pause "complete" (0.95+ for 「このスマホは」, 「週末に友達と」…),
so the endpoint decision gets a second, linguistic opinion: a transcript that ends in a bare case particle,
a te-form or another conjunctive form is a sentence still in progress. The list is deliberately strict
(high precision): けど / から / し can close a casual sentence and are not markers; final particles and
question marks always count as complete. Measured on the verified dev stimuli (2026-11-09): 8/14 pauses
detected, 0/76 complete sentences flagged.
"""

from __future__ import annotations

import re

_TRAIL = re.compile(r"[\s。、，．,.!！?？…「」『』（）()\"'：:；;]+$")
_COMMA_END = re.compile(r"[、，,]\s*$")
COMPLETE_END = ("？", "?", "！", "!")
# sentence-final expressions that happen to end with a marker character
EXCEPTIONS = ("こんにちは", "こんばんは", "だって", "なんて", "って何", "じゃ", "では", "んだが", "だが", "ですが", "のですが", "けども")
MARKERS = (
    "て", "で", "って",                        # te-form / quotative continuation
    "は", "が", "を", "に", "へ", "と", "の", "も", "や", "とか",   # bare case / listing particles
    "たら", "れば", "なら", "のに", "ので", "ながら", "たり", "ば", "けれど",   # conjunctive forms
)


def looks_incomplete(text: str) -> tuple[bool, str]:
    """Return (incomplete, reason). Punctuation the ASR appends is ignored except ? and !."""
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
