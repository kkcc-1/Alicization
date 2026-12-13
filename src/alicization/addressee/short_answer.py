"""A short yes / no / OK answer (exemption of rule background_level, speaker.quieter_db).

A turn whose whole text is such an answer is never blocked by background_level, whatever her previous line was and
whether she is speaking: a one- or two-word answer is too short for its level (the median dBFS of its voiced frames)
to tell the user from the background - it comes out low - and these words are exactly how a user answers quietly
(FDB v3: 「Yes.」 / 「Okay.」 15-26 dB below the user's own earlier turns, after a statement of hers as well as during
her question). Coordinator's decision 2026-11-22.

``is_short_answer(text)``: the whole turn, punctuation removed, is made of the closed answer units below (yes / no /
OK / please / right; ja / zh / en), at most 3 words (Latin) or 6 characters (CJK). The list is closed and written by
hand from the coordinator's specification, not fitted on any log. ``turn.second_look.AFFIRMATIVES`` was not reused:
it has no negative answers and holds longer request forms (「查一下」「就是这个」) that are not answers.
"""
from __future__ import annotations

import re
import unicodedata

EN_ANSWERS = ["yes", "yeah", "yep", "no", "nope", "okay", "ok", "sure", "right", "correct", "please", "go ahead",
              "that's right", "no thanks"]
JA_ANSWERS = ["はい", "いいえ", "うん", "ううん", "そう", "そうです", "お願いします", "大丈夫", "結構です"]
ZH_ANSWERS = ["是", "是的", "不是", "对", "不对", "好", "好的", "可以", "不用", "行", "嗯"]
MAX_WORDS = 3
MAX_CJK_CHARS = 6

_EN = {tuple(p.split()) for p in EN_ANSWERS}
_CJK = set(JA_ANSWERS) | set(ZH_ANSWERS)
_CJK_RE = re.compile("^(?:" + "|".join(sorted(map(re.escape, _CJK), key=len, reverse=True)) + ")+$")


def _norm(text: str) -> str:
    s = unicodedata.normalize("NFKC", text or "").lower().replace("’", "'")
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
