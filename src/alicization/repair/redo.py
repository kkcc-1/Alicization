"""The re-issued turn after a resolved correction (controller.repair), and the copied-opening check.

The model gets both words and the corrected request as text (the diagnosis: with the original word given as text
Qwen3.8 redid the request 8 of 8 times; with only the user's spelled-out hint it rarely did). The wording states facts
and what to do; it has no negative instruction and no line that could be spoken as it is."""
from __future__ import annotations

import re

REDO_TEXT = {
    "zh": "（用户在纠正刚才听错的词：『{old}』应为『{new}』。）\n改好的请求：{fixed}",
    "ja": "（ユーザーは聞き間違えられた言葉を直しています：『{old}』は正しくは『{new}』。）\n直した依頼：{fixed}",
}
REDO_NOTE = {
    "zh": "用户刚纠正了一个听错的词。用纠正后的词把改好的请求重新做一遍：需要查的就重新查；回答从改好的请求本身说起，一两句。",
    "ja": "ユーザーが聞き間違いを直した。直した言葉で、直した依頼をもう一度行う：調べる必要があれば新しく調べる。返事は直した依頼の中身から始め、一、二文で。",
}
# (5c, controller.repair.announce_family) after a homophone-family swap the user cannot hear which writing she took:
# her first words name it with a way to tell it apart, so a wrong swap is rejected at once
ANNOUNCE_NOTE = {
    "zh": "回答的第一句先这样说：「{new}，{describe}，对吧——」，然后用改好的请求重新做一遍：需要查的就重新查；一两句。",
    "ja": "返事の最初は「{new}（{describe}）ですね。」と言い、それから直した依頼をもう一度行う：調べる必要があれば新しく"
          "調べる。一、二文で。",
}
FRESH_NOTE = {
    "zh": "这次的回答换一种说法开头，从改好的请求的内容说起。",
    "ja": "今回の返事は、直した依頼の中身から始まる新しい言い方にする。",
}
UNPARSED_TEXT = {
    "zh": "（用户在纠正刚才请求里听错的词。刚才的请求：{request}）\n用户现在说：{text}",
    "ja": "（ユーザーはさきほどの依頼の聞き間違いを直しています。さきほどの依頼：{request}）\nユーザーの今の言葉：{text}",
}
# (the user's words of a confirming turn are not quoted: as the ear wrote them they hold the misheard writing -
# 「不是高伟山，是高伟山。」 - and the model took 「是高伟山」 from the quote and searched for 高伟山)
CONFIRM_TEXT = {
    "zh": "（用户把刚才请求里的词又说了一遍，是在确认：就是『{word}』，没有听错。语音识别可能把用户这句话里的这个词写成了别的同音字，以『{word}』为准。）\n刚才的请求：{request}",
    "ja": "（ユーザーはさきほどの依頼の言葉をもう一度言って確認しています：『{word}』で合っていて、聞き間違いではありません。音声認識がこの発話の中のその言葉を同じ読みの別の字で書くことがありますが、正しいのは『{word}』です。）\nさきほどの依頼：{request}",
}
CONFIRM_NOTE = {
    "zh": "按刚才的请求接着回答，一两句；需要的话可以再查一次，查的时候用『{word}』这个写法。",
    "ja": "さきほどの依頼のまま続けて答える（一、二文）。必要なら『{word}』の書き方でもう一度調べる。",
}
ASK_CHAR_TEXT = {
    "zh": "（用户在纠正刚才请求里的『{heard}』，但听不出要换成哪个字。用户的原话是「{text}」。）\n先用一句话问用户是哪个字。",
    "ja": "（ユーザーはさきほどの依頼の『{heard}』を直そうとしていますが、どの字か聞き取れません。ユーザーの言葉は「{text}」。）\nどの字か一言で聞く。",
}
# no_candidate: brain - a correction of a word of the request with nothing to resolve it by (「不是正宗，是正宗」 for
# 伊达正宗): the model is told what is being corrected and may use what it knows (伊达政宗); it asks when it does not
GUESS_TEXT = {
    "zh": "（用户在纠正刚才请求里的『{heard}』：读音就是这样，但字写错了；用户的原话是「{text}」，语音识别把它也写成了同音字，看不出是哪个字。）\n刚才的请求：{request}",
    "ja": "（ユーザーはさきほどの依頼の『{heard}』を直そうとしています：読みはそのままで、字が違います。ユーザーの言葉は「{text}」で、音声認識が同じ読みの字で書いたため、どの字かは分かりません。）\nさきほどの依頼：{request}",
}
GUESS_NOTE = {
    "zh": "如果你知道这个读音对应的常见的正确写法（真实的人名、地名、作品名），就用它把刚才的请求重做一遍，回答里说出这个写法；想不出来就用一句话问用户是哪个字。",
    "ja": "この読みに当たる、よく知られた正しい書き方（実在の人名・地名・作品名）を知っていれば、それでさきほどの依頼をもう一度行い、返事の中でその書き方を言う。思い当たらなければ、どの字か一言で聞く。",
}
ASK_ONE_TEXT = {
    "zh": "（用户在纠正刚才请求里的『{heard}』。读音相同的词有『{write}』。用户的原话是「{text}」。）\n先用一句话向用户确认：要说的是不是『{write}』。",
    "ja": "（ユーザーはさきほどの依頼の『{heard}』を直そうとしています。同じ読みの言葉に『{write}』があります。ユーザーの言葉は「{text}」。）\n『{write}』のことか、一言で確かめる。",
}
ASK_NOTE = {
    "zh": "『{heard}』可能是{n}个读音相同的地方：{opts}。查之前先用一句话问用户是哪一个（把这几个说法原样说出来）。",
    "ja": "『{heard}』は同じ読みの場所が{n}つある：{opts}。調べる前に、どれのことか一言で聞く（この言い分けをそのまま使う）。",
}


# the question of a correcting turn (several writings, the correction does not tell them apart): the turn is sent
# without tools and the user's words are not quoted - the ear wrote both of its words as one of the candidates
# (「不是小山，是小山」), and the model, reading them, picked that one and promised a lookup instead of asking
ASK_PICK_TEXT = {
    "zh": "（用户在纠正刚才请求里的『{heard}』，但读音相同的词语音识别会写成一样的字，听不出用户要的是哪一个。）\n读音相同的有{n}个：{opts}。这一轮只用一句话问用户是哪一个（把这几个说法原样说出来）；不要自己选，也不要说去查。",
    "ja": "（ユーザーはさきほどの依頼の『{heard}』を直そうとしていますが、同じ読みの言葉は音声認識が同じ字で書くため、どれのことか聞き取れません。）\n同じ読みのものが{n}つある：{opts}。このターンは、どれのことか一言で聞くだけにする（この言い分けをそのまま使う）。自分では選ばず、調べるとも言わない。",
}
ASK_ONLY_NOTE = {
    "zh": "这一轮只问这一句：不要自己猜，也不要说去查。",
    "ja": "このターンはそれを聞くだけにする：自分では決めず、調べるとも言わない。",
}


def _lang(lang: str | None) -> str:
    return "zh" if lang == "zh" else "ja"


def redo_text(lang: str, old: str, new: str, fixed: str) -> str:
    return REDO_TEXT[_lang(lang)].format(old=old, new=new, fixed=fixed)


def unparsed_text(lang: str, request: str, text: str) -> str:
    return UNPARSED_TEXT[_lang(lang)].format(request=request, text=text)


def history_text(lang: str, old: str, new: str, fixed: str) -> str:
    """What later turns read for the correcting turn (HistoryItem.model_text): the corrected request itself."""
    return ("（纠正：{o}→{n}）{f}" if _lang(lang) == "zh" else "（訂正：{o}→{n}）{f}").format(o=old, n=new, f=fixed)


def history_confirm_text(lang: str, word: str) -> str:
    """What later turns read for a confirming turn (the words as heard may hold the misheard writing)."""
    return ("（用户确认：是『{w}』）" if _lang(lang) == "zh" else "（ユーザーの確認：『{w}』で合っている）").format(w=word)


def ask_note(lang: str, amb: list[dict]) -> str:
    """The note for the brain on the first hearing of an ambiguous place name (the options and how to tell them
    apart come from the system; the question itself is the brain's, in persona)."""
    a = amb[0]
    sep = "、" if _lang(lang) == "zh" else "／"
    opts = sep.join(f"{o['write']}（{o['describe']}）" for o in a["options"])
    return ASK_NOTE[_lang(lang)].format(heard=a["heard"], n=len(a["options"]), opts=opts)


_ACK_RX = re.compile(r"『[^』]{1,3}』の字を使う|「[^」]{1,3}」の字を使う|的字[呀啊吧]?[，,。]|の字ですね|字だったのですね")


def _norm(s: str) -> str:
    return re.sub(r"[\s、。，,．.！!？?…「」『』（）()]", "", s or "")


def copied_opening(prev_reply: str, clause: str, n: int = 6) -> str | None:
    """Why the redo's first clause looks like a copy of her previous reply, or None. Rules: the first ``n``
    characters equal those of her previous reply; or an acknowledgement of the character only (「『杉』の字を使う
    『武蔵杉』ですね」, the diagnosed reply) without anything else."""
    a, b = _norm(prev_reply), _norm(clause)
    if a and b and len(b) >= n and a[:n] == b[:n]:
        return "same_opening"
    if _ACK_RX.search(clause or ""):
        return "char_ack"
    return None


def confirm_text(lang: str, word: str, request: str) -> str:
    L = _lang(lang)
    return CONFIRM_TEXT[L].format(word=word, request=request) + "\n" + CONFIRM_NOTE[L].format(word=word)


def guess_text(lang: str, heard: str, text: str, request: str) -> str:
    L = _lang(lang)
    return GUESS_TEXT[L].format(heard=heard, text=text, request=request) + "\n" + GUESS_NOTE[L]


def ask_text(lang: str, ask: dict, text: str) -> str:
    """She asks which writing (options from the system) or which character (no options)."""
    opts = ask.get("options") or []
    L = _lang(lang)
    if len(opts) == 1:
        return ASK_ONE_TEXT[L].format(heard=ask.get("heard", ""), write=opts[0]["write"], text=text) + ASK_ONLY_NOTE[L]
    if opts:
        return ASK_PICK_TEXT[L].format(heard=ask.get("heard", ""), n=len(opts), opts="、".join(
            o["write"] + (f"（{o['describe']}）" if o.get("describe") else "") for o in opts))
    return ASK_CHAR_TEXT[L].format(heard=ask.get("heard", ""), text=text) + ASK_ONLY_NOTE[L]


def announce_note(lang: str, new: str, describe: str) -> str:
    """The note of a redo after a homophone-family swap (controller.repair.announce_family)."""
    return ANNOUNCE_NOTE[_lang(lang)].format(new=new, describe=describe)
