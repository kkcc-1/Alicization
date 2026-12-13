"""Short yes/no/OK answer exemption for the background-level speaker filter.

A one- or two-word answer often has too few voiced frames for reliable loudness separation from
background speech, so closed-class short answers (yes / no / OK / please / right) are exempted
from the relative-loudness background gate.
"""
from __future__ import annotations

import re
import unicodedata

from alicization.turn.lexicon import multilingual_lexicon

_LEX = multilingual_lexicon("addressee_short_answer")
EN_ANSWERS = ["yes", "yeah", "yep", "no", "nope", "okay", "ok", "sure", "right", "correct", "please", "go ahead",
              "that's right", "no thanks"]
JA_ANSWERS: list[str] = list(_LEX["ja_answers"])
ZH_ANSWERS: list[str] = list(_LEX["zh_answers"])
MAX_WORDS = 3
MAX_CJK_CHARS = 6

_EN = {tuple(p.split()) for p in EN_ANSWERS}
_CJK = set(JA_ANSWERS) | set(ZH_ANSWERS)
_CJK_RE = re.compile("^(?:" + "|".join(sorted(map(re.escape, _CJK), key=len, reverse=True)) + ")+$")


def _norm(text: str) -> str:
    s = unicodedata.normalize("NFKC", text or "").lower().replace("\u2019", "'")
    return "".join(c if (unicodedata.category(c)[0] in "LN" or c == "'") else " " for c in s)


def _en_ok(tokens: list[str]) -> bool:
    i = 0
    while i < len(tokens):
        for n in (2, 1):
            if tuple(tokens[i:i + n]) in _EN:
                i += n
                break
        else:
            return False
    return True


def is_short_answer(text: str | None) -> bool:
    toks = _norm(text or "").split()
    if not toks:
        return False
    latin = [t for t in toks if all("a" <= ch <= "z" or ch == "'" for ch in t)]
    if latin and len(latin) == len(toks):
        return len(toks) <= MAX_WORDS and _en_ok(toks)
    if latin:
        return False                     # mixed scripts: not a plain answer
    s = "".join(toks)
    return len(s) <= MAX_CJK_CHARS and bool(_CJK_RE.match(s))
