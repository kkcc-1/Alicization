"""Input / reply language: prompt lines, per-turn reminder, script detection and Chinese turn-taking word lists.

Two independent session settings (``session.update``):

* ``reply_language`` (ja | zh | en) - the language the assistant answers in.
* ``input_language`` (auto | ja | zh | en) - the language the user speaks (not mentioned in the prompt). ``auto`` keeps the Japanese-centred
  prompts (the understanding model then *translates* foreign speech into the reply language when it
  transcribes); ``zh`` switches transcription, the unfinished-sentence check and the overlap word lists to Chinese.

Why the reply language needs more than a line in the system prompt: Step-Audio 2 mini follows the language
of the user's turn. Measured 2026-11-10 on persona-bench-v1 (120 Chinese / English user turns, Japanese
reply wanted): system prompt alone 3/120 Japanese, plus a one-line reminder next to the user turn 111/120.
The glyph normalisation in the worker then turns a Chinese reply into Japanese-looking kanji
(「我喜歓喫寿司和拉麺！」) which the Japanese TTS reads as nonsense. So the controller (1) repeats the rule
next to the user turn, (2) checks the script of every clause before it is spoken and regenerates once with
the first token forced into the right script, and (3) sends a clause that is still in another language to
the multilingual voice when one is configured.
"""

from __future__ import annotations

import re

REPLY_LANGUAGES = ("ja", "zh", "en")
INPUT_LANGUAGES = ("auto", "ja", "zh", "en")

# Appended to the persona (controller.system_prompt).
LANGUAGE_RULES = {
    "ja": "返事は必ず日本語でしてください。ユーザーが中国語や英語で話しても日本語で答えてください。",
    "zh": "回答必须使用简体中文。即使用户说的是日语或英语，也要用中文回答。",
    "en": "Always answer in English, even when the user speaks Japanese or Chinese.",
}
# The prompt does not say which language the user speaks. With Japanese speech and Chinese replies, a line
# such as 「用户说的是日语。听懂内容后，用简体中文回答。」 made the model translate the user's sentence back instead
# of answering it (judged relevant 73.6% in one run with the line; 86.5% in both runs without). With Chinese
# speech and Japanese replies the line made no difference (two runs each way, 85-94%: run-to-run noise).
# input_language therefore only selects the transcription prompt and the turn-taking rules, unless a line is
# listed here ("<reply><-<input>") or in controller.input_notes.
INPUT_NOTES: dict[str, str] = {}
# A short system turn placed right before the current user turn (worker ``reminder``).
REMINDERS = {
    "ja": "必ず日本語だけで答える。相手が中国語や英語で話しても、日本語で答える。",
    "zh": "必须只用简体中文回答。即使对方说的是日语或英语，也用中文回答。",
    "en": "Answer only in English, even if the user speaks Japanese or Chinese.",
}
# First-token constraint for the one regeneration after a reply started in the wrong language (worker
# ``sampling.first_script`` / ``ban_script``): a reply that starts with kana stays Japanese, and so on.
FORCED_SAMPLING = {
    "ja": {"first_script": "kana"},
    "zh": {"first_script": "han", "ban_script": "kana"},
    "en": {"first_script": "latin"},
}

_KANA = re.compile(r"[぀-ゟ゠-ヺー-ヿ]")   # hiragana + katakana, not the ・ middle dot
_HAN = re.compile(r"[㐀-鿿]")
_LATIN = re.compile(r"[A-Za-z]")
_QUOTED = re.compile(r"[「『“\"《][^」』”\"》]*[」』”\"》]")
_NAME = re.compile(r"アリス|ありす|Alice|爱丽丝", re.IGNORECASE)   # the character's name is kana in every language
_TAG = re.compile(r"\[[^\]]*\]")
# Characters of everyday Chinese that Japanese text does not use (also after the worker's s2t -> t2jp glyph
# normalisation). 我 is added for kana-free text only (我が / 我々 are Japanese but come with kana).
ZH_ONLY = frozenset("你吗嗎呢吧很啊呀哦嗯们們这這么麼哪怎她它喔噢咱")
ZH_SHORT = ZH_ONLY | frozenset("我")
# guard_script: English-looking text without the reply language's own script in a ja / zh reply, with fewer
# Latin letters than this, is a phrase (「Thank you、」): held back and judged with the next clause. From this
# length on it is an English sentence and regenerated at once.
GUARD_EN_MIN_LATIN = 20


def detect_script(text: str) -> str:
    """Language of a piece of reply text by script: ``ja`` | ``zh`` | ``en`` | ``unknown``.

    ``unknown`` = too little evidence (empty, "OK", kanji without kana such as 「大丈夫？」「了解！」 or a list of
    names 「東京塔、浅草寺、」 - Japanese and Chinese share them): the caller keeps such a fragment back and
    decides on it together with the next one. Kana-free text counts as Chinese when it has a character
    Japanese does not use, or 8+ ideographs (no spoken Japanese clause goes that long without kana).
    Quoted text and the character's name are ignored, so 「我叫「アリス」。」 is Chinese and
    「『你好』って言うんだよ」 is Japanese."""
    t, kana, han, latin = _counts(text)
    n = kana + han + latin
    if n == 0:
        return "unknown"
    if latin >= 6 and latin / n >= 0.6:
        return "en"
    if kana == 0:
        return "zh" if _kana_free_zh(t, han) else "unknown"
    if kana / n < 0.5 and any(c in ZH_ONLY for c in t):
        return "zh"
    return "ja"


def _counts(text: str) -> tuple[str, int, int, int]:
    """(text without tags / quotes / the character's name, #kana, #han, #latin)."""
    t = _NAME.sub("", _QUOTED.sub("", _TAG.sub("", text or "")))
    return t, len(_KANA.findall(t)), len(_HAN.findall(t)), len(_LATIN.findall(t))


def _kana_free_zh(t: str, han: int) -> str:
    """Chinese evidence in kana-free text: ``strong`` (a ZH_SHORT character), ``weak`` (8+ ideographs and
    nothing else) or ``""``."""
    if any(c in ZH_SHORT for c in t):
        return "strong"
    return "weak" if han >= 8 else ""


def zh_evidence(text: str) -> str:
    """Why detect_script calls ``text`` Chinese: ``strong`` | ``weak`` | ``""`` (not Chinese, or Chinese for
    another reason such as ZH_ONLY characters next to a little kana). ``weak`` = kana-free, 8+ ideographs and
    no ZH_SHORT character: a long kanji compound such as 「完全自律型音声対話基盤、」 is Japanese too."""
    if detect_script(text) != "zh":
        return ""
    t, kana, han, _ = _counts(text)
    return _kana_free_zh(t, han) if kana == 0 else ""


# kanji_zh_evidence: Chinese written in Japanese glyphs (the worker's opencc s2t -> t2jp turns a Chinese reply into
# 「寿喜焼的話，先用洋葱和豆腐舗底，」, no kana). Characters and two-character words of Chinese grammar, in both the
# simplified and the converted forms, that a kana-free Japanese clause (a name, an address, a title, a menu, a
# four-character idiom) does not use. V22 acceptance tF01 (2026-11-19).
ZH_GRAMMAR_CHARS = frozenset("这這们們吗嗎呢吧么麼很您她它哪咱啊呀哦嗯个没沒还還给让讓说话该該")
ZH_GRAMMAR_WORDS = ("的话", "的話", "然后", "然後", "一下", "什么", "什麼", "怎么", "怎麼", "可以", "就是", "不是", "因为",
                    "因為", "但是", "如果", "已经", "已經", "一个", "一個", "那个", "那個", "就很", "很多", "我们", "我們",
                    "你们", "你們", "的时候", "的時候", "不要", "不会", "不會", "一点", "一點", "一些", "怎样", "怎樣",
                    "这样", "這樣", "那样", "那樣", "所以", "先把", "再把", "再加", "再放", "再用", "最后", "起来", "起來",
                    "出来", "出來", "下来", "下來", "进去", "進去", "过来", "過來", "得很", "着吃", "著吃", "的是", "是在",
                    "也是", "都是", "就会", "就會", "还是", "還是", "或者", "以及", "非常好", "一定要",
                    "的地方", "的东西", "的東西", "放入", "加入", "倒入", "就好", "就行", "即可")
KANJI_ZH_MIN_HAN = 4
# controller.language_rewrite: the note of the request that rewrites a Chinese reply (reply language ja only)
REWRITE_NOTES = {
    # The user heard nothing of the Chinese draft: a note saying 「さっきの返事は中国語になってしまった」 made her apologise
    # for it out loud (KANJIZH test, 5 of 9 rewrites; dev probe 3 / 36 -> 0 / 36 with this wording)
    "ja": "【重要】下書きが中国語になっていた（相手にはまだ何も聞こえていない）：「{text}」。この内容を、日本語の話し言葉で"
          "一、二文にして答える。謝ったり、言い直したことや言葉のことに触れたりしない。前置きだけで終わらせず、中身を答える。"
          "中国語の文や言い回しは使わない。最初の文字はひらがなかカタカナにする。",
}


# controller.language_guard_decimal: 「一点」 before a digit is a decimal point (「百三十一点六三ユーロ」, 「一点五兆円」),
# not the Chinese word 「一点」 (a little)
_DECIMAL_ITTEN = re.compile(r"一[点點](?=[〇零一二三四五六七八九0-9０-９])")

# controller.language_guard_kanji_zh_mode: v2. The v1 rule looks at every kana-free stretch inside a clause, and many
# entries of the lists above are Japanese too: 還 (還付, 還元, 返還), 該 (該当, 当該), 没 (没収, 日没), 一個, 加入, 出来高,
# 不要, 再加熱, 再放送, and strings that straddle two Japanese words (許可以外, 場所以外, 一定要件, 目的地方面, 転倒入院).
# 「所得税の還付申告は、」, 「あなたの加入期間や年齢によって…」, 「標準偏差一個分高い…」 read as Chinese (V23-L: 7 of 1,148
# clauses of kanji-dense Japanese replies). v2 judges whole pieces between punctuation marks that have no kana at
# all (a Chinese clause has none; a Japanese clause has its particles and endings), and of the entries that are also
# Japanese it takes the three characters only inside Chinese two-character words, the words only in a piece of
# KANJI_ZH_WEAK_MIN_HAN ideographs or more (a Japanese kana-free piece is a short list item: 「加入期間、」).
_PIECE_PUNCT = re.compile(r"[\s、，。．,.！？!?：:；;…‥—―～〜「」『』（）()\[\]【】《》“”\"'・]+")
ZH_WEAK_CHARS = frozenset("還該没沒")
ZH_CHAR_WORDS = ("還有", "還是", "還要", "還没", "還沒", "還未", "還能", "還在", "還會", "還会", "還不", "還可", "還想", "還算",
                 "還得", "没有", "沒有", "没能", "没事", "没問", "没関", "没什", "没法", "没錯", "没想", "応該", "應該", "該怎",
                 "該不", "該説", "該是", "該有")
ZH_WEAK_WORDS = ("一点", "一點", "一個", "加入", "出来", "不要", "不会", "再加", "再放", "再用", "再把", "先把", "所以",
                 "一定要", "的地方", "的東西", "放入", "倒入", "即可", "下来", "起来", "過来", "進去", "非常好")
KANJI_ZH_WEAK_MIN_HAN = 6
_ZH_STRONG_CHARS = ZH_GRAMMAR_CHARS - ZH_WEAK_CHARS
_ZH_STRONG_WORDS = tuple(w for w in ZH_GRAMMAR_WORDS if w not in ZH_WEAK_WORDS) + ZH_CHAR_WORDS


def kanji_zh_evidence(text: str, decimal: bool = False, mode: str = "v1") -> bool:
    """True when a kana-free stretch of the text reads as Chinese grammar: at least KANJI_ZH_MIN_HAN ideographs and a
    character of ZH_GRAMMAR_CHARS or a word of ZH_GRAMMAR_WORDS (quotes, tags and the character's name ignored). Text
    with kana is cut at its kana: 「ふふっ、草莓的話，」 has the stretch 「、草莓的話，」. ``decimal``
    (controller.language_guard_decimal): 「一点」 followed by a digit is a number being read, not the word.
    ``mode`` (controller.language_guard_kanji_zh_mode) ``v2``: the stretch is a whole piece between punctuation marks
    without any kana (「ふふっ、草莓的話，」 still has the piece 「草莓的話」; 「所得税の還付申告は、」 has none), and the
    entries that are also Japanese count only as described above (ZH_CHAR_WORDS, ZH_WEAK_WORDS)."""
    t, _, _, _ = _counts(text)
    if mode == "v2":
        for piece in _PIECE_PUNCT.split(t):
            han = len(_HAN.findall(piece))
            if han < KANJI_ZH_MIN_HAN or _KANA.search(piece):
                continue
            words = _DECIMAL_ITTEN.sub("一\u30fb", piece) if decimal else piece
            if any(c in _ZH_STRONG_CHARS for c in piece) or any(w in words for w in _ZH_STRONG_WORDS):
                return True
            if han >= KANJI_ZH_WEAK_MIN_HAN and any(w in words for w in ZH_WEAK_WORDS):
                return True
        return False
    for seg in _KANA.split(t):
        if len(_HAN.findall(seg)) < KANJI_ZH_MIN_HAN:
            continue
        words = _DECIMAL_ITTEN.sub("一\u30fb", seg) if decimal else seg
        if any(c in ZH_GRAMMAR_CHARS for c in seg) or any(w in words for w in ZH_GRAMMAR_WORDS):
            return True
    return False


def guard_script(text: str, reply_language: str) -> str:
    """detect_script for the reply-language guard.

    * With a ``ja`` / ``en`` reply, weak Chinese evidence (zh_evidence) is not enough to condemn a clause, so
      it reads ``unknown`` (held back at the start of a reply, let through after the reply language is
      confirmed). A ``zh`` reply keeps detect_script's answer.
    * With a ``ja`` / ``zh`` reply, English-looking text is only condemned when it is a real English sentence.
      Text that also has the reply language's own script (kana for ``ja``; kanji without kana for ``zh``) is a
      sentence of the reply language quoting English (「Thank you ですね。」) and reads as that language. Without
      it, a short phrase (fewer than GUARD_EN_MIN_LATIN letters, 「Thank you、」) reads ``unknown``, so the
      controller judges it together with the next clause (「Thank you、」+「でございます。」 is Japanese).
      Measured 2026-11-12 on the live voice path: such replies were regenerated and the forced retry made them
      worse. detect_script itself (and so the TTS routing) is unchanged."""
    script = detect_script(text)
    if script == "zh" and reply_language != "zh" and zh_evidence(text) == "weak":
        return "unknown"
    if script == "en" and reply_language in ("ja", "zh"):
        _, kana, han, latin = _counts(text)
        if reply_language == "ja" and kana:
            return "ja"
        if reply_language == "zh" and han and not kana:
            return "zh"
        if latin < GUARD_EN_MIN_LATIN:
            return "unknown"
    return script


def wrong_language(script: str, reply_language: str) -> bool:
    """True when a clause of script ``script`` (detect_script) is not in ``reply_language``."""
    return script in REPLY_LANGUAGES and reply_language in REPLY_LANGUAGES and script != reply_language


def asr_language(input_language: str | None, reply_language: str) -> str:
    """Prompt language for transcribing the user. ``auto``: the reply language, so the text history stays in
    one language (Step-Audio translates foreign speech rather than transcribing it). A Qwen3-ASR ear is sent
    ``auto`` instead when ``asr_auto_language`` is on (controller ``_turn_asr_language``): forced into the wrong
    language it does not translate, it writes garbage (internal architecture, 2026-11-12)."""
    return input_language if input_language in ("ja", "zh", "en") else (reply_language or "ja")


# ---------------------------------------------------------------- Chinese turn-taking vocabulary
# Used for transcripts without kana (simplified and traditional forms: the model writes either).
AIZUCHI_WORDS_ZH = ("嗯", "哦", "噢", "喔", "啊", "哎", "诶", "欸", "对", "對", "是", "好", "行", "可以", "原来如此", "原來如此",
                    "这样", "這樣", "真的", "哇", "哈哈", "没错", "沒錯", "确实", "確實", "然后呢", "然後呢", "明白", "知道了",
                    "懂了", "有道理", "厉害", "厲害", "不错", "不錯", "太好了", "太棒了", "也是", "难怪", "難怪")
INTERRUPT_WORDS_ZH = ("等等", "等一下", "等下", "等会", "等會", "停", "不是", "不对", "不對", "别说了", "別說了", "打住", "慢着", "慢著",
                      "听我说", "聽我說", "我想问", "我想問", "不用了", "算了", "够了", "夠了", "闭嘴", "閉嘴", "安静", "安靜")
NEGATION_MARKERS_ZH = ("不是", "不对", "不對", "不行", "不要", "不用", "没有", "沒有", "别", "別", "但是", "可是")

# Unfinished Chinese utterance: ends in a word that cannot close a sentence (high precision on purpose).
_TRAIL_ZH = re.compile(r"[\s。，、．,.!！?？…「」『』（）()\"'：:；;]+$")
INCOMPLETE_END_ZH = ("但是", "可是", "不过", "不過", "然后", "然後", "因为", "因為", "所以", "而且", "并且", "並且", "还有", "還有",
                     "或者", "如果", "要是", "虽然", "雖然", "比如", "比如说", "比如說", "的话", "的話", "的时候", "的時候",
                     "和", "跟", "把", "被", "向", "从", "從", "对于", "對於", "关于", "關於", "就是说", "就是說", "也就是")


def has_kana(text: str) -> bool:
    return bool(_KANA.search(text or ""))


def looks_incomplete_zh(text: str) -> tuple[bool, str]:
    """(incomplete, reason) for a Chinese transcript; same contract as turn.incomplete.looks_incomplete."""
    raw = (text or "").strip()
    if not raw:
        return False, "empty"
    if raw.endswith(("？", "?", "！", "!")):
        return False, "question_or_exclamation"
    if re.search(r"[，,、]\s*$", raw):
        return True, "trailing_comma"
    t = _TRAIL_ZH.sub("", raw)
    for m in sorted(INCOMPLETE_END_ZH, key=len, reverse=True):
        if t.endswith(m) and len(t) > len(m):
            return True, f"ends_with:{m}"
    return False, "no_marker"
