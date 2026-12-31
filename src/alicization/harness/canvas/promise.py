"""A reply that says the page work is being done, and called nothing.

``promised(reply, user) -> bool``: the reply commits to making or changing something on the canvas ("这就给你做
封面", "ページを追加しますね", "I'll add that slide"), in words alone. The reply model does this now and then,
above all when it speaks before it thinks: the user hears that the work has begun and nothing has. The
controller then hands the user's own words to the page builder itself (core/canvas_hooks.py), which is what the
call would have carried anyway.

Not a promise: a reply that asks something first, one that says it will not ("我先不改封面了", "I won't change
it"; "没问题，这就做" and "No problem, I'll make it" are promises all the same), one that only talks about a page
("这一页讲的是…"), and one that commits to something that is not page work (reading it out, turning to a page,
putting the canvas away). Words a spoken page command has already acted on are not looked at at all (the caller
checks).
"""

from __future__ import annotations

import re
import unicodedata

_NOUN = (r"(?:页|頁|封面|幻灯|ppt|画布|畫布|图表|圖表|示意图|示意圖|地图|地圖|表格|目录|目錄"
         r"|ページ|スライド|表紙|図|キャンバス|\bpages?\b|\bslides?\b|\bcover\b|\bdeck\b|\bdiagram\b|\bchart\b|\bcanvas\b)")
_ASK = re.compile(r"[?？]|(?:吗|嗎|呢|ですか|ますか|でしょうか)[。.!！~～]*$")
# a "no" that stands before the verb of making, in the same clause ("我先不把第二页改掉了", "追加しなくて大丈夫",
# "I cannot make it"). Idioms that have one and promise all the same are taken out first
_IDIOM = re.compile(r"没问题|沒問題|不好意思|没关系|沒關係|不客气|不客氣|不错|不錯|不过|不過|no problem|no worries"
                    r"|すみません|すいません", re.I)
_NOT = re.compile(
    r"(?:不|别|別|没|沒|甭)[^，。、,.!！?？\s]{0,8}?(?:做|加|补|補|改|画|畫|写|寫|生成|删|刪|添|调整|調整|更新)"
    r"|(?:作|足|直|描|書|変|消|追加|作成)[^、。\s]{0,4}?(?:ません|ない|なく|ずに)"
    r"|(?:n't|\bnot|\bnever|\bcannot)\s+(?:\w+\s+){0,3}(?:make|add|draw|write|fix|change|update|create|build|redo|remove)\b",
    re.I)
_WILL = {
    "zh": re.compile(r"我来|我來|这就|這就|马上|馬上|我先|帮你|幫你|给你|給你|立刻|稍等|我去|等我"),
    "ja": re.compile(r"(?:ます|ますね|ますよ|ましょう|ておきます|ていきます|すぐに|今から|お待ち)"),
    "en": re.compile(r"\b(?:i'll|i will|let me|i'm going to|i am going to|on it|right away|coming up)\b"),
}
_MAKE = {
    "zh": re.compile(r"做|加|补|補|改|画|畫|写|寫|生成|删|刪|添|调整|調整|更新"),
    "ja": re.compile(r"作り|作って|作成|追加|足し|直し|描き|書き|変え|消し"),
    "en": re.compile(r"\b(?:make|add|draw|write|fix|change|update|create|build|redo|remove)\b"),
}
_NOUN_RE = re.compile(_NOUN, re.IGNORECASE)


def _lang(text: str) -> str:
    if re.search(r"[\u3041-\u3096\u30a1-\u30fa]", text):
        return "ja"
    return "zh" if re.search(r"[\u4e00-\u9fff]", text) else "en"


def promised(reply: str, user: str) -> bool:
    """See the module docstring. ``reply``: what was said in this round; ``user``: the words it answers."""
    said = unicodedata.normalize("NFKC", reply or "").strip().lower()
    heard = unicodedata.normalize("NFKC", user or "").strip().lower()
    if not said or not heard or _ASK.search(said) or _NOT.search(_IDIOM.sub("", said)):
        return False
    lang = _lang(said)
    if not (_WILL[lang].search(said) and _MAKE[lang].search(said)):
        return False
    # what is to be made is named by her or by the user ("第二页再补充两条" - "好,我来补两条。")
    return bool(_NOUN_RE.search(said) or _NOUN_RE.search(heard))


__all__ = ["promised"]
