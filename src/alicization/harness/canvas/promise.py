"""A reply that says the page work is being done, and called nothing.

``promised(reply, user) -> bool``: the user asked for something to be made or changed on the canvas, the reply
says in words that she is doing it ("这就给你做封面", "ページを追加しますね", "I'll add that slide"), and the
controller found no tool call in it. The reply model does this now and then, above all when it speaks before it
thinks: the user hears that the work has begun and nothing has. The controller then hands the user's own words
to the page builder itself (core/canvas_hooks.py), which is what the call would have carried anyway.

Both sides have to say it, each in one clause of its own (a clause: what stands between two marks of
punctuation):

  * the user asked for it: a verb of making ("做", "加", "改", "作って", "add") in a clause that does not take it
    back ("别改了", "取消第二页的生成", "追加しなくていい", "don't change it") and does not ask whether it is
    done ("做好了吗");
  * she said she is doing it: in Chinese a word of doing it now ("我来", "这就", "马上", "帮你") and a verb of
    making after it; in Japanese a verb of making in a form that commits ("作りますね", "追加しておきます"); in
    English a verb of making a few words after "I'll" / "I will" / "let me" / "I'm going to". Nothing in that
    clause may take it back, offer it or put it in the past ("我先不改封面了", "目前无法帮你生成", "我可以帮你加一
    页", "已经给你做好了", "追加しません", "I will not change it"). A "不…的" that says which thing is meant does
    not ("这就把不需要的内容删掉"), nor does what another clause says ("没问题，这就做", "这就做，要是不合适我再
    改");
  * a page is named, by her or by the user ("第二页再补充两条" - "好，我来补两条。");
  * and the reply asks nothing.

With the request read from the user's own words, a reply that only sounds like a commitment starts nothing: "我来
给你做个总结" to "帮我总结一下这几页", "我来念一下这页写的字" to "帮我读一下这一页". Words a spoken page command
has already acted on, and words that were a stop, are not looked at at all (the caller checks).

A miss here leaves things as they were without this check (she said so and nothing happens); a false hit
starts work nobody asked for. Where the two pull apart, the pattern chooses the miss: a request or a commitment
in words it does not know gets no call.
"""

from __future__ import annotations

import re
import unicodedata

_NOUN = (r"(?:页|頁|封面|幻灯|ppt|画布|畫布|图表|圖表|示意图|示意圖|地图|地圖|表格|目录|目錄"
         r"|ページ|スライド|表紙|図|キャンバス|\bpages?\b|\bslides?\b|\bcover\b|\bdeck\b|\bdiagram\b|\bchart\b|\bcanvas\b)")
_NOUN_RE = re.compile(_NOUN, re.IGNORECASE)
_ASK = re.compile(r"[?？]|(?:吗|嗎|呢|ですか|ますか|ましょうか|でしょうか)[。.!！~～]*$")
_CLAUSE = re.compile(r"[，。、,.!！?？;；:：~～…\n]+")

# ---- Chinese
_ZH_WILL = re.compile(r"我来|我來|这就|這就|马上|馬上|我先|帮你|幫你|给你|給你|立刻|稍等|我去|等我|现在就|現在就")
# (not the 画 of 画面 / 画布, the 加 of 参加 / 更加 / 加油, the 改 of 改天)
_ZH_MAKE = re.compile(r"做|(?<![参參更])加(?!油)|补|補|改(?![天日])|画(?![面布])|畫(?![面布])|写|寫|生成|删|刪|添|调整|調整|更新"
                      r"|安排")
# "做好了", "写完啦": over; "改了吗", "做好没": asked about
_ZH_DONE = re.compile(r"(?:好|完|过|過)(?:了|啦|咯)|(?:好|完|过|過)?(?:了|啦)?(?:吗|嗎|没有|沒有|没|沒)")
_ZH_IDIOM = re.compile(r"没问题|沒問題|不好意思|没关系|沒關係|不客气|不客氣|不错|不錯|没事|沒事|别担心|別擔心|不用担心|不用擔心"
                       r"|别急|別急|不着急|不著急|能不能|可不可以|行不行|好不好")
_ZH_WHICH = re.compile(r"(?:不|没|沒|未)[^的\s]{1,5}的")              # "不需要的内容": which thing, not a "no"
_ZH_NO = r"不|别|別|没|沒|甭|未|勿|无法|無法|无需|無需|无须|無須|取消|停|中止|撤销|撤銷|放弃|放棄|算了"
_ZH_BACK = {"user": re.compile(_ZH_NO),                                                    # taken back
            "reply": re.compile(_ZH_NO + r"|可以|如果|要是|假如|的话|的話|要不|已经|已經")}      # ... offered, or past

# ---- Japanese: the making verb itself. A request names it in any form; a commitment has it in a form that commits
_JA_MAKE = re.compile(r"作っ|作り|作る|作成|追加|足し|足す|直し|直す|描い|描き|描く|書い|書き|書く|変え|消し|消す|修正|更新")
# (the "no" of a making verb, or a word of stopping: 「要点が足りなくなっているので追加しますね」 takes nothing back)
_JA_BACK = re.compile(r"(?:作ら|足さ|直さ|描か|書か|変え|消さ|(?:作成|追加|修正|更新)(?:し|でき))な[いくか]|ません|やめ|止め|中止"
                      r"|いらな|不要|必要(?:が|は)?な|キャンセル|ストップ")
_JA_END = r"(?:ます|ましょう)(?!か(?:ね|な)?$)"
_JA_PROMISE = re.compile(
    r"(?:(?:作り|足し|直し|描き|書き|変え|消し|加え)(?:し|いたし)?"
    r"|(?:作成|追加|修正|更新)(?:し|いたし)"
    r"|(?:作って|足して|直して|描いて|書いて|変えて|消して|加えて|(?:作成|追加|修正|更新)して)(?:おき|み|いき|しまい))" + _JA_END)

# ---- English
_EN_MAKE = r"(?:make(?!\s+sure)|add|draw|write|fix|change|update|create|build|redo|remove)"
_EN_ASKED = re.compile(r"\b" + _EN_MAKE + r"\b")
_EN_PROMISE = re.compile(r"\b(?:i'll|i will|let me|i'm going to|i am going to|i'm gonna)\s+(?:[\w']+\s+){0,4}?" + _EN_MAKE + r"\b")
_EN_BACK = re.compile(r"\b(?:no|not|never|unable|cannot|stop|cancel|skip|leave|keep)\b|n't\b")


def _lang(text: str) -> str:
    if re.search(r"[\u3041-\u3096\u30a1-\u30fa]", text):
        return "ja"
    return "zh" if re.search(r"[\u4e00-\u9fff]", text) else "en"


def _zh_free(clause: str, who: str) -> bool:
    """Nothing in the clause takes the making back (in a reply: nor offers it, nor puts it in the past)."""
    return not _ZH_BACK[who].search(_ZH_WHICH.sub("", _ZH_IDIOM.sub("", clause)))


def _zh_made(clause: str, start: int = 0) -> bool:
    """A verb of making from ``start`` on that is not said as done."""
    return any(not _ZH_DONE.match(clause, m.end()) for m in _ZH_MAKE.finditer(clause, start))


def _zh_commits(clause: str) -> bool:
    will = _ZH_WILL.search(clause)
    return will is not None and _zh_made(clause, will.start()) and _zh_free(clause, "reply")


# (reply clause -> she says she is doing it, user clause -> the user asked for it)
_READ = {
    "zh": (_zh_commits, lambda c: _zh_made(c) and _zh_free(c, "user")),
    "ja": (lambda c: bool(_JA_PROMISE.search(c)) and not _JA_BACK.search(c),
           lambda c: bool(_JA_MAKE.search(c)) and not _JA_BACK.search(c)),
    "en": (lambda c: bool(_EN_PROMISE.search(c)) and not _EN_BACK.search(c),
           lambda c: bool(_EN_ASKED.search(c)) and not _EN_BACK.search(c)),
}


def _any(text: str, test) -> bool:
    return any(test(c.strip()) for c in _CLAUSE.split(text) if c.strip())


def promised(reply: str, user: str) -> bool:
    """See the module docstring. ``reply``: what was said in this round; ``user``: the words it answers."""
    said = unicodedata.normalize("NFKC", reply or "").replace("\u2019", "'").strip().lower()
    heard = unicodedata.normalize("NFKC", user or "").replace("\u2019", "'").strip().lower()
    if not said or not heard or _ASK.search(said):
        return False
    if not _any(said, _READ[_lang(said)][0]) or not _any(heard, _READ[_lang(heard)][1]):
        return False
    return bool(_NOUN_RE.search(said) or _NOUN_RE.search(heard))


__all__ = ["promised"]
