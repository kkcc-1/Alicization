"""Lone non-lexical filler detector (``controller.addressee.lone_filler``, default off).

A transcript is a lone filler when, after NFKC normalization, lowercasing, and removing punctuation,
symbols, and whitespace, it consists strictly of non-lexical filler units (repeats allowed).
Meaningful affirmative answers (such as yes / okay / yeah / uh-huh / mm-hmm) are excluded.
"""
from __future__ import annotations

import re
import unicodedata

from alicization.turn.lexicon import multilingual_lexicon

EN_FILLERS = ["uh", "um", "umm", "uhm", "hmm", "hm", "mm", "mmm", "oh", "ah", "er", "erm", "eh"]
CJK_FILLERS: list[str] = list(multilingual_lexicon("addressee_filler")["cjk_fillers"])
_CJK_RE = re.compile("^(?:" + "|".join(sorted(map(re.escape, CJK_FILLERS), key=len, reverse=True)) + ")+$")


def is_filler(text: str | None) -> bool:
    s = unicodedata.normalize("NFKC", text or "").lower()
    s = "".join(c if unicodedata.category(c)[0] in "LN" else " " for c in s)
    toks = s.split()
    if not toks:
        return False
    latin = [t for t in toks if all("a" <= ch <= "z" for ch in t)]
    other = "".join(t for t in toks if t not in latin)
    if latin and not all(t in EN_FILLERS for t in latin):
        return False
    if other and not _CJK_RE.match(other):
        return False
    return True
