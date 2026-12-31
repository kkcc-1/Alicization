"""Did the user's own words answer a permission request?

``respond_permission`` is the reply model's call: it decides that the user said yes. On a complaint about being
asked ("why does it keep asking for permission? isn't it done yet?") it has said "let me approve that for you"
and called the tool. ``spoken_decision`` reads the transcript itself and the runtime goes by both: the model's
decision stands only when the words say the same (``HarnessRuntime.resolve_permission``).

Deliberately lexical and narrow: a clause of the transcript must begin with a word of consent or of refusal.
A question ("can it?", "好了吗", "行不行", anything the transcript ends with a question mark) answers nothing, and a word inside another ("做好" is not "好") does not
count. What is not understood is no answer: the request stays pending, she asks again, and the panel's buttons
are always there.
"""
from __future__ import annotations

import re

_CLAUSE = re.compile(r"([^，。！？、；：,.!?;:~～…\n]+)([，。！？、；：,.!?;:~～…\n]*)")      # (words, what ends them)
_NOD = re.compile(r"^(?:嗯+|うん|ええ|mm+|mhm|uh-huh)$")
_FILLER = re.compile(r"^(?:嗯+|啊+|哦+|噢+|呃+|额+|诶+|哎+|那就?|那么|就|えっと|あの|じゃあ?|まあ|well|um+|uh+|oh)+")
_ASKS = re.compile(r"(?:吗|么|呢|没有|ですか|かな|の)$")       # ("好了吗", "好了没有")
_EITHER = re.compile(r"(.)不\1|可不可以|能不能")               # ("行不行", "要不要"; looked at after "不行不行")

_NO_ZH = ("不行", "不可以", "不允许", "不同意", "不要", "不用", "不准", "不给", "不能", "不许", "别", "拒绝", "先不", "算了",
          "否", "停", "取消")
_YES_ZH = ("可以", "允许", "同意", "批准", "准了", "没问题", "没事", "好", "行", "嗯", "对", "是的", "是", "中", "成", "要",
           "给权限", "给它权限", "给你权限", "给他权限", "授权", "通过", "放行", "写吧", "弄吧", "做吧", "搞吧", "去吧", "来吧",
           "点吧", "继续", "让它写", "让他写", "让她写", "都行", "都可以", "随便", "一直允许", "确认", "确定")
# after a one-syllable yes only these may follow ("好的", "行吧"; not "好慢", "行李", and not "对了": by the way)
_TAIL_ZH = re.compile(r"^(?:的|吧|啊|呀|哦|嘞|咧|滴|哒|好|行|可以|没问题|嗯|对)*$")
_SHORT_ZH = frozenset({"好", "行", "嗯", "对", "是", "中", "成", "要"})

_NO_JA = ("だめ", "ダメ", "駄目", "いいえ", "いや", "やめ", "許可しない", "しないで", "いらない", "待って", "まって")
_YES_JA = ("いいよ", "いいです", "いいね", "いい", "はい", "うん", "ええ", "どうぞ", "お願い", "おねがい", "許可", "オーケー",
           "オッケー", "大丈夫", "だいじょうぶ", "了解", "かまわない", "構わない")

_NO_EN = re.compile(r"^(?:no|nope|nah|don'?t|do not|deny|denied|refuse|stop|never|not now|cancel)\b")
_YES_EN = re.compile(r"^(?:yes|yeah|yep|yup|sure|ok|okay|go ahead|go on|allow(?: it)?|allowed|approved?|fine|"
                     r"do it|please do|alright|all right|granted?|confirm(?:ed)?)\b")


def _one(clause: str) -> str | None:
    c = clause.strip().lower()
    if _NOD.match(c):
        return "allow"
    c = _FILLER.sub("", c).strip()
    if not c:
        return None
    if _NO_EN.match(c):
        return "deny"
    if _YES_EN.match(c):
        return "allow"
    if _ASKS.search(c) and not c.startswith(("没问题", "没事")):
        return None
    for w in _NO_JA:
        if c.startswith(w.lower()):
            return "deny"
    for w in _NO_ZH:
        if c.startswith(w):
            return "deny"
    if _EITHER.search(c):
        return None
    for w in _YES_JA:
        if c.startswith(w.lower()):
            return "allow"
    for w in _YES_ZH:
        if c.startswith(w) and (w not in _SHORT_ZH or _TAIL_ZH.match(c[len(w):])):
            return "allow"
    return None


def spoken_decision(text: str) -> str | None:
    """"allow" / "deny" when a clause of ``text`` begins with consent / refusal, None when none does or when both
    are there ("可以…算了不要了" is not for a machine to settle)."""
    found = {d for d in (_one(c) for c, end in _CLAUSE.findall(text or "") if "?" not in end and "？" not in end) if d}
    return found.pop() if len(found) == 1 else None


__all__ = ["spoken_decision"]
