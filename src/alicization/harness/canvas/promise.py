"""A reply that says the page work is being done, and called nothing.

``promised(reply, user) -> bool``: the reply commits to making or changing something on the canvas ("这就给你做
封面", "ページを追加しますね", "I'll add that slide"), in words alone. The reply model does this now and then,
above all when it speaks before it thinks: the user hears that the work has begun and nothing has. The
controller then hands the user's own words to the page builder itself (core/canvas_hooks.py), which is what the
call would have carried anyway.

The reply is read clause by clause (between its punctuation), and a commitment is one clause that says so by
itself:

  * Chinese: a word of doing it now ("我来", "这就", "马上", "帮你") and, after it, a verb of making. Nothing
    before that verb in the clause may take it back, make it an offer or put it in the past ("我先不改封面了",
    "目前无法帮你生成", "我马上取消第二页的生成", "我可以帮你加一页", "已经给你做好了"). A "不…的" that says which
    thing is meant does not ("这就把不需要的内容删掉").
  * Japanese: a verb of making in a form that commits ("作りますね", "追加しておきます", "作成してお見せします").
    "追加しません", "追加はやめておきます" and "作らないでおきます" are not that form.
  * English: "I'll" / "I will" / "let me" / "I'm going to" and a verb of making at most three words on, none
    of them a "not", "never", "be" or "keep" ("I will not change it", "I will be unable to make it").

What another clause says does not change that: "没问题，这就做", "这就给你做封面，要是不合适我再改" and "I'll make
it, it won't take long" are promises. Not a promise: a reply that asks something, one that only talks about a
page ("这一页讲的是…"), and one that commits to something that is not page work (reading it out, turning to a
page, putting the canvas away). Words a spoken page command has already acted on, and words that only took
something back, are not looked at at all (the caller checks).

A miss here leaves things as they were without this check (she said so and nothing happens); a false hit
starts work nobody asked for. Where the two pull apart, the pattern chooses the miss.
"""

from __future__ import annotations

import re
import unicodedata

_NOUN = (r"(?:页|頁|封面|幻灯|ppt|画布|畫布|图表|圖表|示意图|示意圖|地图|地圖|表格|目录|目錄"
         r"|ページ|スライド|表紙|図|キャンバス|\bpages?\b|\bslides?\b|\bcover\b|\bdeck\b|\bdiagram\b|\bchart\b|\bcanvas\b)")
_NOUN_RE = re.compile(_NOUN, re.IGNORECASE)
_ASK = re.compile(r"[?？]|(?:吗|嗎|呢|ですか|ますか|でしょうか)[。.!！~～]*$")
_CLAUSE = re.compile(r"[，。、,.!！?？;；:：~～…\n]+")

# ---- Chinese
_ZH_WILL = re.compile(r"我来|我來|这就|這就|马上|馬上|我先|帮你|幫你|给你|給你|立刻|稍等|我去|等我|现在就|現在就")
# (not the 画 of 画面 / 画布, the 加 of 参加 / 更加 / 加油, the 改 of 改天)
_ZH_MAKE = re.compile(r"做|(?<![参參更])加(?!油)|补|補|改(?![天日])|画(?![面布])|畫(?![面布])|写|寫|生成|删|刪|添|调整|調整|更新"
                      r"|安排|搞定|弄")
_ZH_DONE = re.compile(r"(?:好|完|上|出来|出來|掉|过|過)?(?:了|啦|咯)")      # "做好了", "加上啦": it says the work is over
_ZH_IDIOM = re.compile(r"没问题|沒問題|不好意思|没关系|沒關係|不客气|不客氣|不错|不錯|没事|沒事|别担心|別擔心|不用担心|不用擔心"
                       r"|别急|別急|不着急|不著急")
_ZH_WHICH = re.compile(r"(?:不|没|沒|未)[^的\s]{1,5}的")              # "不需要的内容": which thing, not a "no"
_ZH_BACK = re.compile(r"不|别|別|没|沒|甭|未|勿|无法|無法|无需|無需|无须|無須|取消|停止|暂停|暫停|中止|撤销|撤銷|放弃|放棄"
                      r"|算了|可以|如果|要是|假如|的话|的話|要不|已经|已經|刚才|剛才|刚刚|剛剛|之前")

# ---- Japanese: the making verb itself, in a form that commits
_JA_END = r"(?:ます(?![かん])|ましょう)"
_JA_PROMISE = re.compile(
    r"(?:(?:作り|足し|直し|描き|書き|変え|消し|加え)(?:し|いたし)?"
    r"|(?:作成|追加|修正|更新)(?:し|いたし))" + _JA_END +
    # a て-form and what is done with it ("作っておきます", "作成して間もなくお見せします")
    r"|(?:作って|足して|直して|描いて|書いて|変えて|消して|加えて|(?:作成|追加|修正|更新)して)"
    r"(?:(?!ない|ませ)[^\s]){0,12}?" + _JA_END)

# ---- English
_EN_PROMISE = re.compile(
    r"\b(?:i'll|i will|let me|i'm going to|i am going to|i'm gonna)\s+((?:[\w']+\s+){0,3}?)"
    r"(?:make|add|draw|write|fix|change|update|create|build|redo|remove)\b"
    r"|\b(?:i'm|i am)\s+(?:(?:now|just)\s+)?"
    r"(?:making|adding|drawing|writing|fixing|changing|updating|creating|building|redoing|removing)\b")
_EN_BACK = re.compile(r"\b(?:not|never|be|have|need|stop|cancel|skip|leave|keep|hold|wait|unable)\b|n't\b")


def _lang(text: str) -> str:
    if re.search(r"[\u3041-\u3096\u30a1-\u30fa]", text):
        return "ja"
    return "zh" if re.search(r"[\u4e00-\u9fff]", text) else "en"


def _zh(clause: str) -> bool:
    will = _ZH_WILL.search(clause)
    make = _ZH_MAKE.search(clause, will.start()) if will is not None else None
    if make is None or _ZH_DONE.match(clause, make.end()):
        return False
    before = _ZH_WHICH.sub("", _ZH_IDIOM.sub("", clause[:make.start()]))
    return not _ZH_BACK.search(before)


def _en(clause: str) -> bool:
    return any(not _EN_BACK.search(m.group(1) or "") for m in _EN_PROMISE.finditer(clause))


_COMMITS = {"zh": _zh, "ja": lambda clause: bool(_JA_PROMISE.search(clause)), "en": _en}


def promised(reply: str, user: str) -> bool:
    """See the module docstring. ``reply``: what was said in this round; ``user``: the words it answers."""
    said = unicodedata.normalize("NFKC", reply or "").replace("\u2019", "'").strip().lower()
    heard = unicodedata.normalize("NFKC", user or "").strip().lower()
    if not said or not heard or _ASK.search(said):
        return False
    commits = _COMMITS[_lang(said)]
    if not any(commits(c.strip()) for c in _CLAUSE.split(said) if c.strip()):
        return False
    # what is to be made is named by her or by the user ("第二页再补充两条" - "好,我来补两条。")
    return bool(_NOUN_RE.search(said) or _NOUN_RE.search(heard))


__all__ = ["promised"]
