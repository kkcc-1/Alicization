"""What the user's next short utterance says about a request that is still pending (harness ``stale_results``).

``classify_followup(text)`` -> ``"cancel" | "add" | "replace" | None`` from three small phrase tables (Japanese,
Chinese, English). It is only applied to short utterances (at most ``MAX_CHARS`` characters after normalisation):
a longer one is left to the model, the search de-duplication and the late-result preface.

* ``cancel``  - the user takes the request back (「不用查了」「もういいよ」「never mind」): stop it and withdraw a
                result that has not been spoken yet;
* ``add``     - the user wants this as well (「顺便…」「あと、…も調べて」「also」): both results are kept;
* ``replace`` - the user wants something else instead (「不是…是…」「それより」「instead」): a result of the old
                request is held back (not spoken unless asked again).

The tables are a first draft (internal architecture, ./deploy
diag-asr-notify.md section 2.3); they were written against hand-made examples, not an annotated set. The function
is pure so it can later be replaced by a judge model behind the same signature.
"""

from __future__ import annotations

import re
import unicodedata

MAX_CHARS = 25

# punctuation the patterns may anchor on (after NFKC full-width marks become ASCII, except 、。)
_P = r"[，。！？、,.!?\s…~～]"

CANCEL = [re.compile(p, re.I) for p in (
    # zh
    r"不用(查|找|搜|说|讲|看|念|管)?了",
    r"别(查|找|搜|说|讲|念)了",
    r"不(要|需要|想听)了",
    rf"(^|{_P}|还是)算了",
    # 「取消」 on its own (end of a clause, with a particle) or with what is cancelled; not 「帮我取消静音」「取消明天的会」
    rf"取消(吧|了|啊|呀|嘛|掉吧)?({_P}|$)",
    r"取消(搜索|查询|查找|任务|这个|那个|它|刚才)",
    # ja
    # not when followed by ね / な (praise: 「やっぱりいいですね」「やっぱりいいなあ」)
    r"(もう|やっぱり?)(いい|結構|大丈夫)(?!(?:です|よ|や|わ)?[ねな])(です|よ|や|わ)?",
    r"やっぱり?.{1,10}は(いい|結構|大丈夫)(です|よ|や|わ)(?![ねな])",      # 「やっぱりニュースはいいや」
    r"調べなくて(も)?(いい|大丈夫|結構)",
    r"言わなくていい",
    r"やめて",
    r"キャンセル",
    r"(い|要)らない",
    # en
    r"\bnever ?mind\b",
    r"\bcancel( it| that)?\b",
    r"\bforget (it|that)\b",
    r"\bdon'?t (bother|need)\b",
)]

ADD = [re.compile(p, re.I) for p in (
    # zh
    r"顺便", r"另外", r"还有",
    r"也(帮我|给我|再)?(查|找|搜|看)",
    # ja
    rf"(^|{_P})あと(?!で)",
    r"ついでに", r"それと",
    r"も(調べ|探し|検索し)て",
    # en
    r"\balso\b", r"\bas well\b", r"\bin addition\b",
)]

REPLACE = [re.compile(p, re.I) for p in (
    # zh
    r"还是.{0,12}吧",
    r"不是.{0,12}(而是|是)",
    r"先别",
    # ja
    r"それより",
    r"(じゃ|では)なくて",
    # en
    r"\binstead\b", r"\brather\b", r"\bnot\b.{1,30}\bbut\b",
)]


def normalize(text: str) -> str:
    """NFKC, lower case, trimmed; used for matching."""
    return unicodedata.normalize("NFKC", text or "").strip().lower()


def short_len(text: str) -> int:
    """Length in characters without spaces and punctuation (the ``MAX_CHARS`` measure)."""
    return sum(1 for ch in normalize(text) if not (ch.isspace() or unicodedata.category(ch)[0] in "PS"))


def classify_followup(text: str, max_chars: int = MAX_CHARS) -> str | None:
    """``cancel`` / ``add`` / ``replace`` for a short utterance that matches a table, else None (also for an
    utterance longer than ``max_chars``). Cancel is checked first, then add, then replace."""
    s = normalize(text)
    if not s or short_len(s) > max_chars:
        return None
    for label, table in (("cancel", CANCEL), ("add", ADD), ("replace", REPLACE)):
        if any(p.search(s) for p in table):
            return label
    return None
