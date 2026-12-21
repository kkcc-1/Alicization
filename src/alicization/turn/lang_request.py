"""Does the user ask, in words, for replies in another language (controller ``language_switch_hint``)?

``detect_language_request(text, current) -> LanguageRequest | None``. The reply language is a page setting
(``session.update.reply_language``); saying 「说中文」 or "Can you speak English?" does not change it. With the
option on, the controller answers such a turn with one fixed line *in the language asked for* telling where the
setting is (``language_switch_line``), and the page offers a one-click switch (event ``language.switch_suggested``).

A request is a whole clause (split at punctuation) that is only the request, after fillers such as 「那个」「ねえ」
「hey」 and with a polite tail (「吧」「好吗」「ください」「please」); one more clause may say why (「我听不懂日语」).
A leading stop (「停停，说中文」, ``turn/stop_intent.detect_stop`` redirect) is looked through.

* zh: 「说中文」「讲普通话」「用中文跟我说」「你能用中文回答吗」「咱们说中文吧」「换成中文」「改用英语」「English please」
* ja: 「中国語で話して」「日本語でお願い」「英語で答えてください」「日本語にして」「中国語に切り替えて」
* en: "speak English", "can you speak English?", "English please", "please reply in Chinese", "switch to Japanese"

Asking whether she can speak it counts too (``kind="ask"``; the line then opens with a yes): 「你能说中文吗」「你会说中文吗」
「会讲普通话吗」「中国語話せる？」「英語しゃべれる？」"do you speak English?" "are you able to speak Japanese?". A
live session (reply language English): 「你能说中文吗？」 was answered "I'm afraid I can only speak English in this
conversation".

Not a request (None): a question about words in a language (「中文怎么说」「英語で何て言うの」"how do you say it in
English"), talk about a language (「英语老师」「我在学英语」「我会说中文」「日本語上手だね」"my English teacher"),
negations (「不要说中文」「英語で話さないで」"don't speak English"), and a request for - or a question about - the
language she already answers in (``current``: 「你会说日语吗」 while she answers in Japanese goes to the brain).

Pure, stateless and sub-millisecond, like ``detect_stop``: the single place this is decided, so a judge model can
replace it behind the same signature later.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

LANGS = ("ja", "zh", "en")

# language names (after NFKC + lower case), per target language
_NAMES = {
    "zh": r"(?:中文|汉语|漢語|普通话|普通話|国语|國語|华语|華語|中国话|中國話|中国語|中国语|ちゅうごくご|chinese|mandarin)",
    "ja": r"(?:日语|日語|日文|日本话|日本話|日本語|にほんご|japanese)",
    "en": r"(?:英语|英語|英文|えいご|english|イングリッシュ)",
}

def _name(i: int) -> str:
    # a fresh copy of the alternation with numbered group names (several templates in one regex)
    return "(?:" + "|".join(f"(?P<{k}{i}>{v})" for k, v in _NAMES.items()) + ")"


_SEP = r"[\s、。，,.!！?？…~～・\-—:：;；「」『』\"'()（）]"
# fillers in front of the request (longest first; a Latin word must end there: 「so」 is not the start of 「sorry」)
_HEAD_WORDS = ("那个", "那個", "嗯", "哎", "喂", "诶", "欸", "好了", "好吧", "好", "行", "来", "來", "那么", "那麼", "那就",
               "那", "所以", "对了", "對了", "ねえ", "ねぇ", "ね", "あのね", "あの", "えっと", "えーと", "じゃあ", "じゃ",
               "では", "すみません", "すいません", "ちょっと", "あ",
               "hey", "hi", "ok", "okay", "so", "um", "umm", "uh", "well", "sorry", "excuse me", "actually", "oh")
_HEAD = ("(?:(?:" + "|".join(re.escape(w) + ("(?![a-z])" if w[0].isascii() else "")
                             for w in sorted(_HEAD_WORDS, key=len, reverse=True)) + ")" + _SEP + "*)*")
# polite / question tails after the request
_TAIL_ZH = (r"(?:吧|啊|呀|嘛|呗|唄|哈|呢|好吗|好嗎|好不好|行吗|行嗎|行不行|可以吗|可以嗎|可不可以|成吗|"
            r"就行|就好|就可以|就行了|谢谢|謝謝|吗|嗎|呗|一下|好了|拜托|拜託|please)*")
_TAIL_JA = (r"(?:ください|下さい|くれ(?:る|ない|ます|ません)?(?:か)?|ちょうだい|もらえ(?:る|ない|ます|ません)(?:か)?|"
            r"いただけ(?:る|ない|ます|ません)(?:か)?|ほしい|欲しい|お願い(?:します|できる|できます)?|おねがい(?:します)?|"
            r"ね|よ|な|か|の|かな|かしら|ます|ませんか|る|ない(?=か)|です|please)*")
_TAIL_EN = r"(?:(?:\s*,?\s*)(?:please|now|from now on|instead|thanks|thank you|for me|with me|to me|ok|okay|again))*"

# zh verbs of speaking / answering
_V_ZH = r"(?:说话|說話|说|說|讲话|講話|讲|講|聊天|聊|回答|回复|回覆|回|答|交流|沟通|溝通|对话|對話|跟我说|跟我讲|和我说|和我讲)"
_WHO_ZH = r"(?:跟我|和我|同我|给我|給我|对我|對我)?"
_CAN_ZH = r"(?:能不能|能否|能|可以|可不可以|可否|麻烦|麻煩|请|請|拜托|拜託)?"
_ABLE_ZH = r"(?:能不能|能否|能|可以|可不可以|会不会|會不會|会|會)"     # an ability question (kind ask)
_YOU_ZH = r"(?:你|您|咱们|咱們|咱|我们|我們)?"

# ja verbs after 「<language>で」
_V_JA = (r"(?:話して|はなして|話せる|話せます|話そう|しゃべって|喋って|しゃべろう|喋ろう|答えて|こたえて|返事して|返して|"
         r"返事を?して|お願い|おねがい|頼む|たのむ|言って|いって|会話して|話しかけて|やりとりして|対応して|回答して|話そ)")

_EN_LANG = r"(?:in )?"
_V_EN = r"(?:speak|talk|reply|answer|respond|chat)"


def _templates() -> list[re.Pattern[str]]:
    i = iter(range(1000))
    t = []
    # ---- zh
    # 「用中文跟我说」「你能用中文回答吗」「请用英语」「用中文吧」
    t.append(rf"{_YOU_ZH}{_CAN_ZH}{_WHO_ZH}(?:改用|换用|換用|用|拿){_name(next(i))}{_WHO_ZH}{_V_ZH}?")
    # 「说中文」「你跟我说中文」「讲普通话」「咱说普通话」「来，咱说普通话」
    t.append(rf"{_YOU_ZH}{_CAN_ZH}{_WHO_ZH}(?:说|說|讲|講)(?:一下|点|點)?{_name(next(i))}")
    # 「换成中文」「改成英语」「切到英文」「回复改成中文」「语言换成中文」
    t.append(rf"{_YOU_ZH}{_CAN_ZH}(?:(?:回复|回覆|回答|语言|語言|说话|說話)(?:的语言|的語言)?)?"
             rf"(?:换|換|改|切换|切換|切|转|轉)(?:成|到|为|為|回|用)?{_name(next(i))}(?:吧)?(?:回复|回答|说|說)?")
    # 「你会说中文吗」「会讲普通话吗」「你会中文吗」「能不能说中文」 (ability questions; not 「我会说中文」: no 我)
    t.append(rf"{_YOU_ZH}{_ABLE_ZH}{_WHO_ZH}(?:说|說|讲|講)?{_name(next(i))}")
    # 「中文就行」 is too short to tell; 「English please」 is in the en block
    # ---- ja
    # 「中国語で話して」「日本語でお願い」「英語で答えてください」「中国語で話せる？」
    t.append(rf"(?:これから|今から|ここから|次から|以降|もう)?{_name(next(i))}(?:で|でも){_V_JA}?")
    # 「中国語話せる？」「英語しゃべれる？」「日本語できますか」 (ability questions)
    t.append(rf"{_name(next(i))}(?:で|を|が|は|も)?(?:話せ|はなせ|しゃべれ|喋れ|でき)(?:る|ます|ません)?")
    # 「日本語にして」「中国語に切り替えて」「英語に変えて」
    t.append(rf"(?:言語を?|返事を?|返事の言語を?)?{_name(next(i))}(?:に|へ)(?:して|切り替えて|切りかえて|きりかえて|変えて|かえて|替えて|戻して|もどして)")
    # ---- en
    t.append(rf"(?:(?:can|could|would|will|do) you |are you able to |please |can we |could we |let'?s |let us |"
             rf"i want you to |i'd like you to |i would like you to |i need you to )*(?:please )?{_V_EN}(?: to me| with me)? "
             rf"{_EN_LANG}{_name(next(i))}")
    t.append(rf"(?:(?:can|could|would|will) you |please |can we |let'?s )*(?:please )?(?:switch|change|go|move)(?: over)?"
             rf"(?: back)? to {_name(next(i))}")
    t.append(rf"(?:(?:in )?{_name(next(i))}),? please")
    t.append(rf"(?:can|could) (?:we|you) (?:do|have) (?:this|it|that) in {_name(next(i))}")
    return [re.compile(p) for p in t]


_TEMPLATES = _templates()
_HEAD_RE = re.compile(rf"^{_HEAD}")
_TAIL_RE = re.compile(rf"(?:{_TAIL_ZH}|{_TAIL_JA}|{_TAIL_EN})$")
# (a comma after a Latin word is not split: "english, please" is one clause)
_CLAUSE_SPLIT = re.compile(r"(?<![a-z])[。．.!！?？…,，、;；]+|(?<=[a-z])[.!?;！？。]+(?=\s|$)|(?<=[a-z]),(?=\s*[^\sa-z])")
# a clause saying why (allowed next to the request): 「我听不懂日语」「日本語わからない」"I don't understand Japanese"
_REASON = re.compile(
    r"^(?:我|あたし|わたし|私|僕|ぼく|俺)?(?:(?:听|聽|看)?不(?:太)?懂|听不(?:太)?懂|聽不(?:太)?懂|看不懂|不会|不會)?"
    r"(?:日语|日語|日文|日本語|英语|英語|英文|中文|中国語)?(?:が|は)?(?:听不懂|聽不懂|不懂|わからない|分からない|わかんない|分かんない|苦手|"
    r"できない|話せない)?(?:啊|呀|的|だから|なので|から|です|よ|ね)*$"
    r"|^i (?:don'?t|do not|can'?t|cannot) (?:understand|speak|read)(?: (?:chinese|japanese|english|that|it))?(?: (?:well|very well))?$"
    r"|^(?:谢谢|謝謝|拜托了|拜託了|拜托|拜託|麻烦了|麻煩了|ありがとう|お願い(?:します)?|ください|please|thanks|thank you|"
    r"ok|okay)$")
# never a request: negation, word questions
_NEG = re.compile(
    r"不要|不用|别|別|不想|甭|怎么说|怎麼說|什么意思|什麼意思|怎么讲|怎麼講|怎么念|怎么写|好难|好難|"
    r"ないで|なくて|ないでね|何て|なんて|何と|なんと|どう言う|どういう|どう書|上手|"
    r"\b(?:don'?t|do not|never|stop) (?:speak|speaking|talk|talking|reply|replying|answer|use|using|switch)\b|\bhow do (?:you|i) say\b|\bwhat'?s\b|\bwhat is\b|\bhow to say\b")
# kind ask: the request asks whether she can (an ability word) and is a question
_ABLE = re.compile(r"能|会|會|可以|可否|話せ|はなせ|しゃべれ|喋れ|でき|\bcan\b|\bcould\b|\bdo you\b|\bare you able\b")
_QUESTION = re.compile(r"(?:吗|嗎|么|麼|か|かな|かしら|る)$|^(?:can|could|do|are|would|will) ")


@dataclass(frozen=True)
class LanguageRequest:
    target: str        # ja | zh | en: the language asked for
    phrase: str        # the clause that asked (normalised text)
    kind: str = "request"   # request | ask (「你能说中文吗」: can she speak it?)

    def to_dict(self) -> dict[str, Any]:
        return {"target": self.target, "phrase": self.phrase, "kind": self.kind}


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").strip().lower()


def japanese_turn(text: str) -> bool:
    """A request for Japanese content this turn, independent of the session language."""
    for clause in re.split(r"[。.!?！？\n]", normalize(text)):
        if re.search(r"不要|不用|别|別|不想|ないで|やめて|\b(?:not|never|don't)\b", clause):
            continue
        if re.search(rf"(?:用|换成|翻译成|翻譯成|译成)\s*{_NAMES['ja']}\s*(?:来|再|帮我|幫我|給我|给我|跟我|和我|向我|对我)*"
                     r"(?:说|說|讲|講|回答|回复|回覆|告别|道别|打招呼|重复|重複|念|读|写|表达|告诉|介紹|介绍|解释|$)"
                     rf"|{_NAMES['ja']}\s*(?:该|该要|要|应该|應該)?(?:怎么|怎麼)(?:说|說|讲|講|念|写)"
                     r"|日本語で.{0,24}(?:言って|答えて|話して|教えて|お願い)"
                     r"|\b(?:say|reply|answer|speak|translate|tell me)\b.{0,80}\b(?:in|into) japanese\b", clause):
            return True
    return False


def _clause_target(c: str) -> str | None:
    c = c.strip()
    while True:      # fillers in front (「来，咱…」 is split already; 「来咱说普通话」 is not)
        m = _HEAD_RE.match(c)
        if not m or not m.group(0):
            break
        c = c[m.end():]
    c = re.sub(r"\s+", " ", c).strip()
    if not c:
        return None
    cands = [c]
    for _ in range(2):           # without the polite tail (「说中文吧」), once or twice (「…てください、ね」)
        m = _TAIL_RE.search(cands[-1])
        if not m or m.start() >= len(cands[-1]):
            break
        cands.append(cands[-1][:m.start()].strip())
    for cand in cands:
        if not cand:
            continue
        for p in _TEMPLATES:
            m = p.fullmatch(cand)
            if m:
                for k, v in m.groupdict().items():
                    if v is not None and k[:2] in LANGS:
                        return k[:2]
    return None


def detect_language_request(text: str, current: str | None = None) -> LanguageRequest | None:
    """The language the user asks her to answer in (see the module docstring), or None. ``current``: the reply
    language now; a request for it is not one."""
    s = normalize(text)
    if not s:
        return None
    from alicization.turn.stop_intent import detect_stop
    it = detect_stop(s)
    if it is not None:
        if it.kind != "redirect":
            return None
        s = it.rest                       # 「停停，说中文」: what follows the stop
    if _NEG.search(s):
        return None
    clauses = [c.strip() for c in _CLAUSE_SPLIT.split(s) if c and c.strip(" \t" + "　")]
    clauses = [c for c in clauses if _HEAD_RE.sub("", c).strip()]
    if not clauses or len(clauses) > 3:
        return None
    hit: tuple[str, str] | None = None
    for c in clauses:
        tgt = _clause_target(c)
        if tgt is not None:
            if hit is not None and hit[0] != tgt:
                return None               # two different languages asked for: unclear
            hit = (tgt, c)
            continue
        if not _REASON.match(re.sub(r"\s+", " ", c).strip()):
            return None                   # something else is said too: not only a language request
    if hit is None or (current and hit[0] == current):
        return None
    c = _HEAD_RE.sub("", hit[1]).strip()
    asked = bool(_ABLE.search(c)) and bool(re.search(r"[?？]", s) or _QUESTION.search(c))
    return LanguageRequest(hit[0], hit[1], "ask" if asked else "request")


# The fixed line she says instead of a reply: LANGUAGE_SWITCH_LINES[spoken][target]. Normally spoken == target (the
# user asked for that language, so the line is in it); with no voice for the target language (no multilingual TTS
# worker) the line is spoken in the reply language. Names follow the page (web/index.html): the gear button at the
# top right (aria-label 设置) and the select 「回复的语言（输出）」 with the options 日语 / 中文 / English.
LANGUAGE_SWITCH_LINES = {
    "zh": {"zh": "好的，想让我说中文的话，点右上角的齿轮，把「回复的语言」改成中文就行。",
           "ja": "好的，想让我说日语的话，点右上角的齿轮，把「回复的语言」改成日语就行。",
           "en": "好的，想让我说英语的话，点右上角的齿轮，把「回复的语言」改成English就行。"},
    "en": {"en": "Sure! To have me reply in English, click the gear icon at the top right and set the reply "
                 "language to English.",
           "zh": "Sure! To have me reply in Chinese, click the gear icon at the top right and set the reply "
                 "language to Chinese.",
           "ja": "Sure! To have me reply in Japanese, click the gear icon at the top right and set the reply "
                 "language to Japanese."},
    "ja": {"ja": "日本語でお話ししますね。右上の歯車を押して、返事の言語を日本語にしてください。",
           "zh": "中国語でのお返事は、右上の歯車を押して、返事の言語を中国語にすると切り替わります。",
           "en": "英語でのお返事は、右上の歯車を押して、返事の言語を英語にすると切り替わります。"},
}


# controller.language_switch_mode auto: the reply language has been switched; a short confirmation in the new language
# (request: 「说中文」, ask: 「你能说中文吗」). A persona card's ``lang_switched_reply`` replaces it.
LANGUAGE_SWITCHED_LINES = {
    "zh": {"request": "好的，接下来我说中文。", "ask": "可以的，接下来我说中文。"},
    "en": {"request": "Sure, I'll speak English from now on.", "ask": "Yes, I can. I'll speak English from now on."},
    "ja": {"request": "はい、ここからは日本語でお話ししますね。", "ask": "はい、話せますよ。ここからは日本語でお話ししますね。"},
}


def language_switched_line(target: str, kind: str = "request", override: str | None = None) -> str:
    """The confirmation after an automatic switch to ``target`` (language_switch_mode auto)."""
    o = (override or "").strip()
    if o:
        return o
    lines = LANGUAGE_SWITCHED_LINES.get(target, LANGUAGE_SWITCHED_LINES["ja"])
    return lines.get(kind, lines["request"])


# kind ask (「你能说中文吗」), spoken in the language asked for: the same line opening with a yes
LANGUAGE_SWITCH_ASK_LINES = {
    "zh": "可以的，想让我说中文的话，点右上角的齿轮，把「回复的语言」改成中文就行。",
    "en": "Yes! To have me reply in English, click the gear icon at the top right and set the reply language to English.",
    "ja": "はい、日本語でもお話しできますよ。右上の歯車を押して、返事の言語を日本語にしてください。",
}


def language_switch_line(target: str, spoken: str | None = None, override: str | None = None,
                         kind: str = "request") -> str:
    """The fixed line for a request for ``target``, spoken in ``spoken`` (default: ``target``). ``override``: the
    persona card's own line (``lang_switch_reply``, only used when spoken == target). ``kind`` ask: the line opens
    with a yes (LANGUAGE_SWITCH_ASK_LINES)."""
    spoken = spoken or target
    o = (override or "").strip()
    if o and spoken == target:
        return o
    if kind == "ask" and spoken == target and target in LANGUAGE_SWITCH_ASK_LINES:
        return LANGUAGE_SWITCH_ASK_LINES[target]
    return LANGUAGE_SWITCH_LINES.get(spoken, LANGUAGE_SWITCH_LINES["ja"]).get(target, LANGUAGE_SWITCH_LINES["ja"]["ja"])
