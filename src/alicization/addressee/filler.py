"""Lone non-lexical filler (controller.addressee.lone_filler, default off).

The list and the matching are copied verbatim from the offline rule C (offline calibration, 2026-11-21:
./deploy ``addendum_CD.rule_C``, code
calibration notes ``is_filler``). Nothing added or removed. A text is a lone filler when, after
NFKC, lower-casing and removing punctuation / symbols / spaces, it consists only of these units (repeats allowed).
Meaningful answers (对 / 好 / 是 / はい / ええ / yes / okay / yeah / uh-huh / mm-hmm) are not in the list.

Known consequence of the verbatim composition rule: 「うん」 is う + ん, both units, so it counts as a filler although R's
note lists うん among the affirmative answers (the product rule only applies while she has said nothing in the
session and is not speaking, so an answer to her question is never affected).
"""
from __future__ import annotations

import re
import unicodedata

EN_FILLERS = ["uh", "um", "umm", "uhm", "hmm", "hm", "mm", "mmm", "oh", "ah", "er", "erm", "eh"]
CJK_FILLERS = ["嗯", "啊", "哦", "呃", "唔", "噢", "额", "哎", "唉", "欸", "诶", "呀",
               "えっと", "うーん", "えー", "あー", "うー", "んー", "おー", "え", "あ", "う", "ん", "お", "ー"]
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
