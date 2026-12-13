"""Is the user's turn a question about who the assistant is (its name, a self-introduction)?

Used by the audio-brain guards (core/audio_brain.py, internal architecture): a character card's
self-introduction line (``speech.catchphrases[].identity: true``) belongs only to such turns. Deterministic phrase rules on the ear's transcript (ja / zh / en); a turn
that only mentions a name in passing (「名前、なんて読むの？」 is still asking for it) or talks about someone else's name
(「お兄さんの名前は？」) is decided by the rules below, not by a model.
"""

from __future__ import annotations

import re
import unicodedata

# "you" in the question: 你 / あなた / 君 / アリス ... (the persona's name is passed in by the caller)
_JA = re.compile(
    r"(あなた|貴方|きみ|君|おまえ|お前|そっち|そちら)(は|って|の|、)?\s*(誰|だれ|何者|なにもの|どなた|どちら様|どちらさま|なんて名前|何て名前|名前|お名前)"
    r"|^(ねえ|ねぇ|えっと|あの)?[、,\s]*(誰|だれ|どなた)(です|なの)?(か)?[?？。]?$"
    r"|^(ねえ|ねぇ|えっと|あの)?[、,\s]*(お?名前)(は|を教えて|なんて|何て|教えて|聞いて)"
    r"|(^|あなたの|貴方の|君の|きみの)(お?名前)(を)?(教えて|聞かせて|なんて言う|何て言う|なんていう|何ていう)"
    r"|自己紹介"
    r"|(何て|なんて)(呼べば|呼んだら)"
    r"|名乗って")
_ZH = re.compile(r"你是谁|你是哪位|你是什么人|你叫什么|你的名字|你叫啥|怎么称呼你|该怎么称呼|自我介绍|介绍一下你自己|介绍下你自己|你谁啊|你谁呀")
_EN = re.compile(r"\bwho are you\b|\bwhat(?:'s| is) your name\b|\byour name\b|\bintroduce yourself\b|\bwho am i talking to\b",
                 re.I)
# a name question about somebody else (「お兄さんの名前は？」「那个人叫什么」) is not about the assistant
_OTHER_JA = re.compile(r"(さん|様|さま|くん|ちゃん|兄|姉|弟|妹|母|父|友だち|友達|彼|彼女|その人|あの人|この人|犬|猫)の(お?名前)")
_OTHER_ZH = re.compile(r"(他|她|它|那个人|这个人|你哥哥|你妹妹|你朋友|你的狗|你的猫)(叫什么|的名字|是谁)")


def _norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "").strip()


def is_identity_question(text: str, names: list[str] | tuple[str, ...] = ()) -> bool:
    """True when ``text`` (one user turn, any of ja / zh / en) asks who the assistant is, its name, or for a
    self-introduction. ``names``: the character's names (「アリスは誰？」 is not a question about the assistant's
    identity, but 「アリスって何者？」 is; only 何者 / 誰 right after the name counts)."""
    t = _norm(text)
    if not t:
        return False
    if _OTHER_JA.search(t) or _OTHER_ZH.search(t):
        return False
    if _JA.search(t) or _ZH.search(t) or _EN.search(t):
        return True
    for n in names or ():
        n = _norm(n)
        if n and re.search(re.escape(n) + r"(さん|様)?(は|って)?\s*(誰|だれ|何者|なにもの)", t):
            return True
    return False
