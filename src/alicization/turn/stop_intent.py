"""Does the user's utterance tell the assistant to stop (harness ``stale_results.stop_phrases``)?

``detect_stop(text) -> StopIntent | None``. A stop is a stop word at the *start* of the utterance (after fillers such
as 「ねえ」「那个」「hey」 and punctuation): 「停 / 停下 / 停停停 / 别说了 / ストップ / 止めて / やめて / stop」 and the
cancellation phrases of ``turn/followup.py`` (「不用查了」「算了」「もういい」「never mind」…).

* ``kind="bare"``     the utterance only says stop (「停。」「ストップストップ」「止めてください」「stop it」);
* ``kind="redirect"`` a stop followed by something else (「停停停，给我讲一下黄仁勋」): ``rest`` is that part.

Not a stop (None): the word inside content or a compound (「停车场在哪」「停电了」「ストップウォッチ」「bus stop」
「stop sign」), a negation (「别停」「止めないで」「don't stop」), reported speech (「他让我停下」 does not start with it),
backchannels, and 「等一下 / 待って / hold on」 (those only pause the current speech; the controller's barge-in already
does that and nothing is cancelled).

Unlike ``classify_followup`` there is no length limit: 「停，给我讲一下…」 is a stop whatever follows. The function is
pure, stateless and sub-millisecond; it is the single place the decision is made, so a judge model can replace it
behind the same signature later (internal architecture, 叫停与改口).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

# separators and fillers in front of / between stop words (after NFKC + lower case)
_SEP = r"[\s、。，,.!！?？…~～・\-—:：;；「」『』\"'()（）]"
_FILLERS = (
    # ja
    # a lone あ / え / お / ん in front: an onset the ear wrote down (「おストップストップ。」 from a synthetic 「ストップストップ」)
    "ねえ", "ねぇ", "ねー", "ね", "あのね", "あの[ーう]?", "えっと", "えーと", "ええと", "えー", "あっ", "おい", "ちょっと",
    "あ", "え", "お", "ん",
    "ちょ", "いや", "ごめん", "すみません", "すいません",
    # zh
    "那个", "那個", "哎呀", "哎", "喂", "嗯", "诶", "欸", "唉", "啊", "呃", "哦", "好了", "行了", "先",
    # en
    "hey", "ok", "okay", "oh", "um+", "uh+", "wait no", "please",
)
_FILLER_RE = re.compile(rf"^(?:{_SEP}+|(?:{'|'.join(_FILLERS)})(?={_SEP}|$|[^a-z]))")

# compounds / content words that start with 停 but are not "stop!"
_TING_COMPOUND = "车車电電机機用留顿頓业業课課水牌放靠产產战戰滞滯歇泊工薪职職摆擺火息格映播在线線运運了"
_STOP_PATTERNS: list[tuple[str, re.Pattern[str]]] = [(name, re.compile(p, re.IGNORECASE)) for name, p in (
    # ---- zh
    ("停止", r"停止(?:吧|啊|一下)?"),
    ("停", rf"停(?:{_SEP}*停)*(?:一下|下来|下來|下|住|吧|啊|呀|嘛|了(?![吗嗎没沒]))?(?![{_TING_COMPOUND}吗嗎])"),
    # 「别说了」「先别说，…」; not 「不要说他坏话」 (no 了 / pause after the verb) nor 「不用说，…」 ("needless to say")
    ("别说了", rf"(?:先)?(?:别|別|不要|甭)(?:再)?(?:说话|說話|讲话|講話|说|說|讲|講|念|播|查|找|搜)(?:了|啦|(?={_SEP}|$))"),
    ("不用查了", r"不用(?:再)?(?:说|說|讲|講|念|播|查|找|搜)(?:了|啦)"),
    ("打住", r"打住"),
    ("闭嘴", r"(?:闭嘴|閉嘴|安静一下|安靜一下)"),
    ("够了", r"(?:够了|夠了)(?![吗嗎没沒])"),
    ("不用了", r"(?:不用了|不要了|不需要了|不想听了|不想聽了)"),
    ("算了", r"算了(?!一|账|帳|出|好)"),
    ("取消", r"取消(?:吧|了|啊|掉吧)?(?=$|[\s，。！？、,.!?…]|搜索|查询|查找|任务|这个|那个|它|刚才)"),
    # ---- ja
    ("ストップ", r"(?:ストップ|すとっぷ)(?!ウォッチ|うぉっち)(?:して|しろ)?"),
    ("止めて", r"(?:止め|とめ|やめ)(?:て(?:おいて|ちょうだい)?|ろ)(?!ない|る|た|の)"),
    ("止まって", r"(?:止ま|とま)(?:って|れ)"),
    ("黙って", r"(?:黙って|だまって|静かにして)"),
    ("もういい", r"(?:もう|やっぱり?)(?:いい|結構|大丈夫)(?!(?:です|よ|や|わ)?[ねな])(?:です|よ|や|わ)?"),
    ("調べなくていい", r"(?:調べなくて|言わなくて|話さなくて)(?:も)?(?:いい|大丈夫|結構)"),
    ("キャンセル", r"キャンセル(?!待ち|料)"),
    ("いらない", rf"(?:い|要)らない(?=$|{_SEP}|よ|です|か)"),
    # ---- en
    ("stop", r"stop(?![a-z])(?! (?:sign|by|at|on|over|light|watch)\b)(?:(?: it| that| talking| there| now| please)\b)*"),
    ("never mind", r"never ?mind\b"),
    ("cancel", r"cancel\b(?: it| that)?"),
    ("forget it", r"forget (?:it|that|about it)\b"),
    ("enough", rf"(?:that'?s )?enough(?=$|{_SEP}| already| of that| about that)"),
    ("shut up", r"(?:shut up|be quiet)\b"),
)]
# what may follow a stop word and still leave the utterance a bare stop: politeness, sentence particles, the object
# of the stopping (「停止搜索」「ストップして」「止めてください」「stop it」), thanks, and the stop words again
_TAIL_BARE = re.compile(
    r"^(?:" + "|".join((
        r"ください", r"下さい", r"くれ", r"ちょうだい", r"お願い(?:します)?", r"です", r"ね", r"よ", r"な", r"わ", r"って",
        r"吧", r"啊", r"呀", r"嘛", r"了", r"啦", r"哈", r"一下", r"吧你", r"谢谢", r"謝謝", r"好吗", r"好嗎", r"好不好", r"行吗",
        r"please", r"thanks", r"thank you", r"right now", r"now", r"it", r"that", r"the search", r"searching", r"the news",
        r"搜索", r"查询", r"查找", r"任务", r"这个", r"这些", r"那个", r"它", r"播报", r"说话", r"說話", r"讲话", r"講話", r"话", r"話",
        r"検索", r"それ", r"その話", r"話", r"説明", r"調べもの", r"調べ物", r"ニュース",
)) + rf")(?={_SEP}|$)",
    re.IGNORECASE,
)
# pause requests (「等一下」「待って」「hold on」): not a stop on their own - only the current speech stops, which the
# controller's barge-in already does. Skipped like a filler, so 「等一下，别查了」 is still a stop.
_WAIT_RE = re.compile(rf"^(?:等一下|等一等|等等|等下|等会儿?|等會兒?|稍等(?:一下)?|待って(?:ください)?|まって|待て|まて|hold on|wait(?: a (?:sec(?:ond)?|minute|moment))?)(?={_SEP}|$|[^a-z])", re.IGNORECASE)


@dataclass(frozen=True)
class StopIntent:
    kind: str          # bare | redirect
    phrase: str        # the stop word as it was matched (normalised text, e.g. 「停停停」「止めてください」)
    rest: str = ""     # what follows the stop (redirect), normalised text
    # one of the stop words names the talking (「别说了」「闭嘴」「黙って」「stop talking」) and none takes a request
    # back: what is to stop is the voice. 「停停停，别说了」 is said to a voice that will not end, not to the page
    # being made in the background; 「别说了，取消吧」 is said to both.
    speech: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = {"kind": self.kind, "phrase": self.phrase, "rest": self.rest}
        return {**d, "speech": True} if self.speech else d


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").strip().lower()


def _strip_fillers(s: str) -> str:
    while True:
        m = _FILLER_RE.match(s) or _WAIT_RE.match(s)
        if not m or not m.group(0):
            return s
        s = s[m.end():]


_SPEECH_NAMES = {"闭嘴", "黙って", "shut up"}
_SPEECH_VERB = re.compile(r"说|說|讲|講|念|播|听|聽|言わなくて|話さなくて|talking")
_WORK_VERB = re.compile(r"查|找|搜|調べ")
# the object of a stopping that is the work (「停止任务」「stop the search」), among what ``_TAIL_BARE`` lets follow
_TAIL_WORK = re.compile(r"the search|searching|搜索|查询|查找|任务|検索|調べもの|調べ物", re.I)
# words that take a request back: with one of them in it, an utterance is not said to the voice alone
_WORK_NAMES = {"不用查了", "不用了", "算了", "取消", "調べなくていい", "キャンセル", "いらない", "もういい",
               "never mind", "cancel", "forget it"}


def _aim(name: str, matched: str) -> str:
    """What a stop word is said to: "speech" (「别说了」「不想听了」「闭嘴」), "work" (「别查了」「算了」「取消」) or
    "" for one that names neither (「停」「够了」「stop」)."""
    if _WORK_VERB.search(matched):
        return "work"
    if name in _SPEECH_NAMES or _SPEECH_VERB.search(matched):
        return "speech"
    return "work" if name in _WORK_NAMES else ""


def _match_stop(s: str) -> tuple[str, int] | None:
    for name, p in _STOP_PATTERNS:
        m = p.match(s)
        if m and m.end() > 0:
            return name, m.end()
    return None


_SEP_RE = re.compile(rf"{_SEP}+")


def detect_stop(text: str) -> StopIntent | None:
    """The stop intent of one user utterance (see the module docstring), or None."""
    s = _strip_fillers(normalize(text))
    if not s:
        return None
    hit = _match_stop(s)
    if hit is None:
        return None
    name, end = hit
    aims = {_aim(name, s[:end])}
    rest = s[end:]
    # more stop words, fillers and bare tails after the first one (「停停，别说了」「ストップ、止めて」「止めてください」)
    while True:
        r = _strip_fillers(rest)
        again = _match_stop(r) if r else None
        if again is not None:
            aims.add(_aim(again[0], r[: again[1]]))
            rest = r[again[1]:]
            continue
        m = _TAIL_BARE.match(r) if r else None
        if m is not None:
            if _TAIL_WORK.fullmatch(m.group(0)):
                aims.add("work")                 # 「别说了，停止任务」: the stopping has an object, and it is the work
            rest = r[m.end():]
            continue
        rest = r
        break
    rest = rest.strip()
    speech = "speech" in aims and "work" not in aims      # 「停停停，别说了」 is; 「别说了，别查了」「闭嘴，算了」 are not
    phrase = _SEP_RE.sub("", s[: len(s) - len(rest)]) if rest else _SEP_RE.sub("", s)
    if not _SEP_RE.sub("", rest):
        return StopIntent("bare", phrase, speech=speech)
    return StopIntent("redirect", phrase, rest, speech=speech)


# the fixed reply to a bare stop (harness stale_results.stop_reply), by reply language; a persona card may override
# it (card field ``stop_reply`` / ``localized.<lang>.stop_reply``)
STOP_REPLIES = {"ja": "はい。", "zh": "好。", "en": "Okay."}


def stop_reply(language: str | None, override: str | None = None) -> str:
    o = (override or "").strip()
    return o or STOP_REPLIES.get(language or "ja", STOP_REPLIES["ja"])


# what a cascade brain adds to the request's reminder when it gives the LLM only the request after a stop
# (harness stale_results.stop_redirect: rest). Japanese like the harness rules; it applies to every reply language.
REDIRECT_NOTE = ("（ユーザーはこの発話の最初に「止めて」と言い、それまでの話や調べもの・その結果を取り消した。取り消した件は"
                 "もう終わっているので一切触れず（「〇〇はやめておきます」「〇〇はまだ調べています」とも言わない）、"
                 "この発話の頼みにだけ、最初の一文から答える。）")


# ---------------------------------------------------------------------------------------------- pause / stop / none
# The one closed definition every "may she talk on?" exit reads (controller.addressee.split, internal architecture):
# a pause asks her to wait (she does not talk on over it; nothing in the background is cancelled), a stop is
# ``detect_stop``. Whole command clauses only: the first clause after leading acknowledgements must be nothing but
# pause words (repeats, punctuation, a polite tail allowed). Not a pause: 「等」「对」「好」「可以了」「ちょっと」「えっと」
# 「はい」「okay」「go on」, 「等下班」「等会儿见」, a list ending in 「等等」, 「待ってる」「待ち合わせ」, 「waiter」
# 「can't wait」「don't wait」「hold on to it」, reported speech (「他说等下」).
_PAUSE_ACK = r"(?:对|對|嗯|啊|好|うん|ええ|あ|え|oh|ok|okay)"
_PAUSE_UNIT = (r"等等|等一下|等一等|等下|等会儿?|等會兒?|稍等(?:一下)?|"
               r"ちょっと待って(?:ください|下さい)?|ちょっとまって(?:ください)?|待って(?:ください|下さい)?|まって(?:ください)?|"
               r"待て|まて|wait(?: a (?:sec|second|minute|moment))?|hold on|hang on")
_PAUSE_CLAUSE_RE = re.compile(rf"^(?:please )?(?:{_PAUSE_ACK}[ 、，,]*)*(?:(?:{_PAUSE_UNIT})[ 、，,]*)+(?: please)?$",
                              re.IGNORECASE)
_CLAUSE_SPLIT_RE = re.compile(r"[。．.!！?？…,，、;；]+")


def hold_intent(text: str) -> str | None:
    """"stop" (``detect_stop``), "pause" (the first clause after acknowledgements is a whole pause command:
    「等等等等，可以了」「对，等下」「ちょっと待って」「hold on」) or None."""
    if not text:
        return None
    if detect_stop(text) is not None:
        return "stop"
    t = normalize(text)
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(t) if c.strip()]
    while clauses and re.fullmatch(rf"{_PAUSE_ACK}+", clauses[0], re.IGNORECASE):
        clauses.pop(0)
    if clauses and _PAUSE_CLAUSE_RE.match(clauses[0]):
        return "pause"
    return None


# ---------------------------------------------------------------------------------------------- new content (R2-B)
# What a user said over a reply of hers that got cut off, beyond "wait" / "go on": controller.cut_switch_note gives the
# model a note to answer it rather than finish the cut reply (V22 acceptance test tA01: 「等等，那三星呢？」 over a news
# announcement; the model said 「抱歉，刚才的话还没说完。」 and read the old result to the end). Whole clauses only, like
# hold_intent: leading acknowledgements and pause words are stripped from every clause, and a clause left with nothing
# or with a "go on" phrase only carries no content.
_GO_ON = (
    # zh
    r"继续|繼續|继续说|繼續說|继续讲|繼續講|接着说|接著說|接着讲|接著講|你继续|你繼續|你接着说|你说|你說|说吧|說吧|讲吧|講吧|"
    r"请说|請說|请继续|請繼續|好了|可以了|行了|好的|好|行|对|對|是|嗯+|没事|沒事|没事了|沒事了|没关系|沒關係|然后呢|然後呢|"
    r"后来呢|後來呢|我在听|我在聽|在听|在聽|听着呢|聽著呢|不好意思|抱歉|我想想|我想一下|让我想想|讓我想想|"
    r"是吗|是嗎|是嘛|真的吗|真的嗎|这样啊|這樣啊|原来如此|原來如此|"
    # ja
    r"続けて|つづけて|続けていいよ|続けてください|続けて下さい|どうぞ|いいよ|いいです|うん+|はい|ええ|それで|それから|"
    r"大丈夫|大丈夫です|ごめん|ごめんね|ごめんなさい|すみません|失礼|なんでもない|何でもない|なんでもないです|聞いてるよ|"
    r"考えさせて|ちょっと考えさせて|そうなんだ|そうなの|そうなんですね|なるほど|へえ+|へー+|"
    # en
    r"go on|go ahead|continue|please continue|carry on|keep going|sorry|never ?mind|nothing|yes|yeah|right|i'?m listening"
)
_GO_ON_TAIL = r"(?:吧|啊|呀|哈|呢|嘛|了|啦|ね|よ|な|ください|下さい|please)*"
_GO_ON_RE = re.compile(rf"^(?:{_GO_ON})(?:[ 、，,]*(?:{_GO_ON}))*{_GO_ON_TAIL}$", re.IGNORECASE)
_LEAD_RE = re.compile(rf"^(?:{_PAUSE_ACK}(?=[ 、，,]|$)|{_PAUSE_UNIT}|please)[ 、，,]*", re.IGNORECASE)


def new_content(text: str) -> str | None:
    """The part of an utterance that is more than waiting / letting her go on (normalised clauses joined by 「，」), or
    None: 「等等，那三星呢？」 -> 「那三星呢」; 「等等。」「等一下，继续吧」「ちょっと待って。続けて」「hold on」 -> None. A stop
    (``detect_stop``) is None too: the stop path (stale_results.stop_redirect) owns those turns."""
    if not text or detect_stop(text) is not None:
        return None
    rest: list[str] = []
    for c in _CLAUSE_SPLIT_RE.split(normalize(text)):
        c = c.strip()
        while c:
            m = _LEAD_RE.match(c)
            if not m or not m.group(0):
                break
            c = c[m.end():].strip()
        if c and not _GO_ON_RE.match(c):
            rest.append(c)
    return "，".join(rest) or None
