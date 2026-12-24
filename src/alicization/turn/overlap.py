"""Backchannel / interrupt decision for user speech that overlaps the assistant's reply.

``rule_decision`` is the hand-written policy the controller has used since the first release (word lists tuned to
Step-Audio 2 mini's spelling); it is the default and must not change behaviour. ``OverlapJudge`` adds the
options for the dedicated ASR worker (``controller.overlap_judge``): the language the ASR reports picks the word
lists, the lists can be extended with the spellings Qwen3-ASR produces (``LISTS_ASR_JA`` / ``LISTS_ASR_ZH``,
derived from training data, internal architecture), and a trained text classifier
(``turn/textclf.py``, task ``overlap``) can make the call with the lists as fallback.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from alicization.turn.language import AIZUCHI_WORDS_ZH, INTERRUPT_WORDS_ZH, NEGATION_MARKERS_ZH, has_kana

AIZUCHI_WORDS = ("うん", "ええ", "はい", "そう", "なるほど", "へえ", "へー", "ふーん", "ふん", "はあ", "おお", "うんうん", "ええと",
                 "確かに", "たしかに", "そっか", "そうなんだ", "そうなの", "ほんと", "本当", "マジ", "すごい", "いいね", "わかる",
                 "わあ", "うわ", "おー", "あー", "あっ", "ん", "はいはい", "ふむ", "それで", "それから", "うそ", "やば")
INTERRUPT_WORDS = ("待って", "まって", "違う", "ちがう", "やめて", "止めて", "とめて", "ちょっと", "ストップ", "いや", "え？", "えっ", "ごめん", "あの")
NEGATION_MARKERS = ("ない", "違", "ちが", "じゃなくて", "でも", "いや")
_CJK = re.compile(r"[぀-ヿ㐀-鿿]")
_LATIN_LETTER = re.compile(r"[A-Za-z]")
OVERLAP_STRIP_RE = re.compile(r"[\s。、，．,.!！?？…・「」『』（）()\[\]【】\"'：:；;]+")


@dataclass(frozen=True)
class WordLists:
    aizuchi: tuple[str, ...]
    interrupts: tuple[str, ...]
    negations: tuple[str, ...]


LISTS_JA = WordLists(AIZUCHI_WORDS, INTERRUPT_WORDS, NEGATION_MARKERS)
LISTS_NONE = WordLists((), (), ())       # latin_language: no word lists (stop words come from stop_interrupts)
LISTS_ZH = WordLists(AIZUCHI_WORDS_ZH, INTERRUPT_WORDS_ZH, NEGATION_MARKERS_ZH)

# Additions for Qwen3-ASR (``python -m offline training derive-lists``: openings of the training-pool
# transcripts seen >= 5 times in one class and never in the other, not already covered; topical strings dropped).
# 「待て」 is added by hand: the first turn-taking A/B lost 「待て待て」 to it (internal architecture). Chinese: same
# procedure on the synthesized Chinese pool (「哎呀」 dropped: a common exclamation in backchannels too).
LISTS_ASR_JA = WordLists(
    AIZUCHI_WORDS + ("ああわ", "左様", "ああそうな", "それいい", "ああな", "それは確", "ほう", "あわ", "おそ", "それはな", "はわ", "啊啊"),
    INTERRUPT_WORDS + ("待て", "まて", "それよ", "今の", "もう", "もっ", "あそうい", "すみ", "結論", "え今", "そうじ", "違い", "その説",
                       "えそれ", "今な", "あそれ", "さっ", "短く", "話変", "詳し", "途中", "それはち", "話を戻"),
    NEGATION_MARKERS,
)
LISTS_ASR_ZH = WordLists(
    AIZUCHI_WORDS_ZH + ("原来是", "天哪", "然后发", "然后呀", "呵呵", "我的", "不会", "我懂", "接下", "然后咋", "然后怎"),
    INTERRUPT_WORDS_ZH + ("先别", "麻烦", "我插", "稍等", "我问", "不好", "你先", "哎先", "嗯先", "我打", "哦不", "哎我", "哎等",
                          "那个", "听听", "打断", "别往", "错了", "先打", "啊先", "我有"),
    NEGATION_MARKERS_ZH,
)


def rule_decision(norm: str, lists: WordLists, sustained: bool) -> str:
    """The controller's original policy on a normalized transcript: interrupt | backchannel | ignore."""
    is_aizuchi = bool(norm) and any(norm.startswith(w) or norm == w for w in lists.aizuchi) \
        and not any(m in norm for m in lists.negations) and len(norm) <= 8
    is_interrupt = any(w in norm for w in lists.interrupts)
    # Policy: keep talking unless the user clearly objects or says something sentence-sized. Short reactions
    # default to backchannel; 1-2 characters are usually echo / noise and carry no decision.
    if is_interrupt and not is_aizuchi:
        return "interrupt"
    if is_aizuchi:
        return "backchannel"
    if len(norm) <= 2:
        return "ignore"
    if len(norm) <= 6 and not sustained:
        # a short reaction that already ended is a backchannel; speech still going on at barge_in_ms is
        # only spared when it is recognisably an aizuchi (うんうん、なるほど…)
        return "backchannel"
    return "interrupt"


# ---------------------------------------------------------------- closed-class backchannels (turnfix D1)
# The trained Chinese overlap model learned "a stop phrase or else a backchannel": ordinary questions and requests
# spoken over the reply (「你好，你是谁？」「有什么热点新闻？」) scored as backchannels and were swallowed at turn end
# (./deploy section 4.1). With ``backchannel_closed_class`` a
# "backchannel" verdict only stands for a short closed-class reaction; anything else interrupts, as the original rule
# did ("keep talking only for something recognisably an aizuchi").
WH_WORDS = {
    "zh": ("谁", "誰", "什么", "什麼", "怎么", "怎麼", "哪", "为什么", "為什麼", "为啥", "為啥", "几", "幾", "多少", "啥", "咋"),
    "ja": ("何", "なに", "なんで", "誰", "だれ", "どこ", "いつ", "なぜ", "どれ", "いくら", "どうして", "どう", "どの", "どんな"),
}
# leading interjections / fillers that carry no content of their own
INTERJECTION_RE = {
    "ja": re.compile(r"^[あえおへほふうんーっぁぇぉ]{1,4}"),
    "zh": re.compile(r"^[啊哦嗯噢喔哎诶欸哇呃额嚯嘿哈呀]{1,4}"),
}
_PUNCT = "，。、！？,.!?…；;：:"
# Chinese one-character aizuchi words that also open ordinary sentences (「是我让你讲…」「好像…」「对了，…」): they open a
# backchannel only when repeated (「对对对」), followed by a particle (「是的」「对呀」「好吧」), by punctuation in the
# transcript (「行，…」) or by another aizuchi word (「是这样啊」「好厉害」). 了 is left out on purpose: 「对了」「好了」 change
# the subject or ask to stop.
SINGLE_OPENERS = {"zh": "是对對好行"}
OPENER_FOLLOW = {"zh": "的啊呀吧哦嘛呢吗嗎啦嘞"}
# Reactions that ask the speaker to go on (a reply that keeps playing answers them), laugh or agree; counted as aizuchi
# words by the closed-class rule only (the overlap word lists are unchanged).
CLOSED_EXTRA = {"zh": ("我在听", "在听", "听着呢", "继续说", "继续讲", "接着说", "接着讲", "你继续", "你说", "后来呢", "后来呀",
                       "笑死", "太逗", "有意思"),
                "ja": ("その通り", "おっしゃる通り", "さようで", "知らなかった", "面白い", "いいな", "初耳")}
# Chinese degree words in front of an aizuchi word (「这么厉害」「也太厉害了」): skipped when looking for the opening.
INTENSIFIER_RE = {"zh": re.compile(r"^(这么|那么|也太|太|真是|真的|真|超级|超|特别|非常)")}
# per-language limits: max_chars = longest normalized transcript that can still be a backchannel; max_rest = most
# characters left after removing every aizuchi word and the leading interjection (None = no limit)
CLOSED_CLASS_DEFAULTS: dict[str, dict[str, Any]] = {
    "ja": {"max_chars": 10, "max_rest": None},
    "zh": {"max_chars": 8, "max_rest": None},
}


def closed_class(text: str, lang: str, lists: WordLists, max_chars: int, max_rest: int | None = None) -> tuple[bool, str]:
    """(is a closed-class backchannel, reason) for a transcript.

    Closed class = at most two characters; or at most ``max_chars`` (normalized), no negation, opening (after an
    interjection) with an aizuchi word, and what is left after removing the aizuchi words is not a question of its
    own (a wh-word) and, when ``max_rest`` is set, not longer than that."""
    norm = OVERLAP_STRIP_RE.sub("", text or "")
    ok, why = _closed_class(text, norm, lang, lists, max_chars, max_rest)
    if not ok and lang == "ja" and _KATAKANA.search(norm):
        # the ASR writes some aizuchi in katakana (「フムフム」); the lists are in hiragana
        hira = norm.translate(_KATA2HIRA)
        if _closed_class(hira, hira, lang, lists, max_chars, max_rest)[0]:
            return True, "aizuchi_katakana"
    return ok, why


_KATAKANA = re.compile(r"[ァ-ヶ]")
_KATA2HIRA = {c: c - 0x60 for c in range(ord("ァ"), ord("ヶ") + 1)}


def _closed_class(text: str, norm: str, lang: str, lists: WordLists, max_chars: int,
                  max_rest: int | None) -> tuple[bool, str]:
    if len(norm) <= 2:
        return True, "short"
    if not _CJK.search(norm):
        # Latin only (「Hmm.」, Qwen3-ASR's 「Ja.」 for a short いや): the rule is about CJK sentences; the model decides
        return True, "no_cjk"
    if len(norm) > max_chars:
        return False, "long"
    if any(m in norm for m in lists.negations):
        return False, "negation"
    words = tuple(lists.aizuchi) + CLOSED_EXTRA.get(lang, ())
    intj = INTERJECTION_RE.get(lang, INTERJECTION_RE["ja"])
    body = intj.sub("", norm)
    deg = INTENSIFIER_RE.get(lang)
    if deg is not None and body:
        m = deg.match(body)
        if (m and not any(body.startswith(w) for w in words)       # 「太好了」 is an aizuchi word itself
                and any(len(w) >= 2 and body[m.end():].startswith(w) for w in words)):   # 「这么厉害」, not 「太好笑」
            body = body[m.end():]
    if body and not any(body.startswith(w) or norm.startswith(w) for w in words):
        return False, "no_aizuchi_opening"
    singles = SINGLE_OPENERS.get(lang, "")
    if body and singles:
        opener = max((w for w in words if body.startswith(w)), key=len, default="")
        if len(opener) == 1 and opener in singles and len(body) > 1:
            raw = re.sub(r"\s+", "", text or "")
            raw = re.sub(rf"^[{re.escape(_PUNCT)}]*(?:{intj.pattern[1:]})?[{re.escape(_PUNCT)}]*", "", raw)
            nxt = body[1]
            if not (nxt == opener or nxt in OPENER_FOLLOW.get(lang, "") or (len(raw) > 1 and raw[1] in _PUNCT)
                    or any(body[1:].startswith(w) for w in words)):
                return False, "opener_not_aizuchi"
    rest = body
    for w in sorted(words, key=len, reverse=True):
        rest = rest.replace(w, "")
    if len(rest) >= 2 and any(w in rest for w in WH_WORDS.get(lang, WH_WORDS["ja"])):
        return False, "question"
    if max_rest is not None and len(rest) > max_rest:
        return False, "content"
    return True, "aizuchi"


def legacy_lists(norm: str, input_language: str) -> WordLists:
    """The original language choice: a kana-free transcript uses the Chinese lists unless the input is ja."""
    if norm and not has_kana(norm) and input_language != "ja":
        return LISTS_ZH
    return LISTS_JA


class OverlapJudge:
    """The configurable decision (controller.overlap_judge). Keys:

    ``lists``: ``legacy`` (default lists) | ``asr`` (LISTS_ASR_*: the lists plus Qwen3-ASR spellings)
    ``language_from_asr``: pick ja / zh lists by the language the ASR worker reports (else by kana, as before)
    ``model``: path of a turn/textclf.py model (task overlap); its decision wins, the lists are the fallback when
    the model cannot be loaded. ``threshold`` overrides the model's per-language threshold;
    ``sustained_threshold`` the one used at barge_in_ms (default: the same).
    ``list_interrupts``: an interrupt word of the lists also stops the reply when the model scores below threshold
    (unless the transcript opens with an aizuchi), so a stop word missing from the training data still works.
    ``short_language_chars``: transcripts this short use ``default_language`` (ja) instead of the ASR's language guess.
    ``ignore_chars``: transcripts of at most this many characters are ``ignore`` (no decision) unless a list hits.
    ``stop_interrupts`` (default false): speech that is a stop (``turn/stop_intent.detect_stop``: 「停」「ストップ」
    「stop」 at its start) always interrupts; offline the v2 model called a short English "stop" a backchannel
    (./deploy).
    ``latin_language`` (default None = off): the language half of the model that a Latin-script transcript is judged
    with (``en``) instead of ``default_language``, when the model has that half, the ASR reported that language (or the
    input language is it), the transcript has at least ``latin_min_letters`` (3) letters (Qwen3-ASR writes a short
    Japanese 「いや」 as "Ja.") and the session's recent longer user turns are not Japanese / Chinese
    (``session_language`` of ``decide``). That language has no word lists and no closed class; the global ``threshold``
    / ``sustained_threshold`` do not apply to it (the model's own threshold, or ``latin_threshold``).
    ``backchannel_closed_class`` (default false): a ``backchannel`` verdict (model or lists) stands only for a
    closed-class transcript (``closed_class``); anything else becomes ``interrupt``. ``true`` = both languages; a list
    (``[ja]``) or a mapping (``{ja: true, zh: false}``) switches it per judged language. ``closed_class`` overrides
    the per-language limits: ``{zh: {max_chars, max_rest}, ja: {...}}`` (defaults ``CLOSED_CLASS_DEFAULTS``).
    """

    def __init__(self, cfg: dict[str, Any] | None):
        cfg = dict(cfg or {})
        self.cfg = cfg
        self.lists_kind = cfg.get("lists", "legacy")
        self.language_from_asr = bool(cfg.get("language_from_asr", True))
        self.ignore_chars = int(cfg.get("ignore_chars", 2))
        self.short_language_chars = int(cfg.get("short_language_chars", 0))
        self.default_language = str(cfg.get("default_language", "ja"))
        cc = cfg.get("backchannel_closed_class", False)
        if isinstance(cc, dict):
            self.closed_langs = {str(k) for k, v in cc.items() if v}
        elif isinstance(cc, (list, tuple, set)):
            self.closed_langs = {str(x) for x in cc}
        else:
            self.closed_langs = {"ja", "zh"} if cc else set()
        self.closed_class_on = bool(self.closed_langs)
        self.closed_limits = {lang: {**d, **((cfg.get("closed_class") or {}).get(lang) or {})}
                              for lang, d in CLOSED_CLASS_DEFAULTS.items()}
        # controller.overlap2 short_by_session: () -> "ja" | "zh" | None, the session's language prior; when set, a
        # transcript of at most short_language_chars uses it instead of default_language (None = as before)
        self.session_language: Any = None
        self.latin_language = cfg.get("latin_language") or None
        self.latin_min_letters = int(cfg.get("latin_min_letters", 3))
        self.en_closed_backchannel_downgrade = bool(cfg.get("en_closed_backchannel_downgrade", False))
        self.model = None
        self.model_error: str | None = None
        if cfg.get("model"):
            try:
                from alicization.turn.textclf import TextClassifier
                self.model = TextClassifier.load(cfg["model"])
            except Exception as e:  # noqa: BLE001
                self.model_error = f"{type(e).__name__}: {e}"

    def lists_for(self, lang: str) -> WordLists:
        if lang == "en" or (self.latin_language and lang == self.latin_language):
            return LISTS_NONE
        if self.lists_kind == "asr":
            return LISTS_ASR_ZH if lang == "zh" else LISTS_ASR_JA
        return LISTS_ZH if lang == "zh" else LISTS_JA

    def latin_eligible(self, norm: str, asr_language: str | None, input_language: str,
                       session_language: str | None = None) -> bool:
        """latin_language: is this (normalized) transcript judged with the Latin-script half (or English rules when no model is loaded)?"""
        lat = self.latin_language
        if not lat or not norm or _CJK.search(norm):
            return False
        if self.model is not None and lat not in self.model.langs:
            return False
        min_letters = 1 if input_language == lat else self.latin_min_letters
        if len(_LATIN_LETTER.findall(norm)) < min_letters:
            return False
        if input_language != lat and session_language in ("ja", "zh"):
            return False
        return asr_language == lat or input_language == lat

    def language(self, norm: str, asr_language: str | None, input_language: str,
                 session_language: str | None = None) -> str:
        if input_language in ("ja", "zh", "en"):
            return input_language
        if self.latin_eligible(norm, asr_language, input_language, session_language):
            return self.latin_language  # type: ignore[return-value]
        if len(norm) <= self.short_language_chars:
            # the ASR's language guess on one or two characters is noise (Japanese 「えー」 -> 「哎」 zh, 「いや」 -> 「呀」)
            if self.session_language is not None:
                sl = self.session_language()
                if sl in ("ja", "zh"):
                    return sl            # overlap2: the session's language (「我是」 in a Chinese session)
            return self.default_language
        if not _CJK.search(norm):
            return self.default_language     # Latin only: Qwen3-ASR writes a short 「いや」 as 「Ja.」 in auto mode
        if self.language_from_asr and asr_language in ("ja", "zh"):
            return asr_language  # type: ignore[return-value]
        return "zh" if (norm and not has_kana(norm)) else "ja"

    def decide(self, text: str, asr_language: str | None, input_language: str, sustained: bool,
               duration_s: float | None = None, session_language: str | None = None,
               skip_en_bc_downgrade: bool = False) -> tuple[str, dict[str, Any]]:
        decision, info = self._decide(text, asr_language, input_language, sustained, duration_s, session_language)
        if decision != "interrupt" and self.cfg.get("stop_interrupts"):
            from alicization.turn.stop_intent import detect_stop
            if detect_stop(text) is not None:
                info["stop_phrase"] = True
                return "interrupt", info
        if decision == "backchannel" and info.get("lang", "ja") in self.closed_langs:
            lang = info.get("lang", "ja")
            lim = self.closed_limits.get(lang, self.closed_limits["ja"])
            ok, why = closed_class(text, lang, self.lists_for(lang), int(lim["max_chars"]), lim.get("max_rest"))
            info["closed_class"] = ok
            if not ok:
                # not recognisably an aizuchi: speech over the reply that says something stops it
                info["not_closed_class"] = why
                return "interrupt", info
        if (self.en_closed_backchannel_downgrade and decision == "interrupt" and not skip_en_bc_downgrade
                and info.get("lang") == "en" and not info.get("stop_phrase") and not info.get("list_interrupt")):
            # V26 M-B3.3: an English classifier interrupt whose entire non-empty, digit/CJK-free utterance belongs
            # to the frozen English closed backchannel class (and is not a stop/pause/repair or yes/no answer) is
            # downgraded to backchannel; D4 400 ms re-judgement handles continuations like "Okay, yeah, but...".
            norm_en = OVERLAP_STRIP_RE.sub("", text or "")
            if (norm_en and _LATIN_LETTER.search(norm_en)
                    and not _CJK.search(text or "") and not re.search(r"\d", text or "")):
                from alicization.turn.repair_opener import repair_opener
                from alicization.turn.second_look import in_backchannel_class_en
                from alicization.turn.stop_intent import detect_stop, hold_intent
                if (detect_stop(text) is None and hold_intent(text) is None
                        and repair_opener(text) is None and in_backchannel_class_en(text)):
                    info["en_closed_downgraded"] = True
                    return "backchannel", info
        return decision, info

    def _decide(self, text: str, asr_language: str | None, input_language: str, sustained: bool,
                duration_s: float | None = None, session_language: str | None = None) -> tuple[str, dict[str, Any]]:
        norm = OVERLAP_STRIP_RE.sub("", text or "")
        lang = self.language(norm, asr_language, input_language, session_language)
        lists = self.lists_for(lang)
        latin = lang == "en" or (bool(self.latin_language) and lang == self.latin_language)
        if not latin and input_language not in ("ja", "zh", "en") and 0 < len(norm) <= self.short_language_chars:
            # language unknown: a short stop word of either language counts (「停」「等等」 / 「待て」)
            other = self.lists_for("zh" if lang == "ja" else "ja")
            lists = WordLists(lists.aizuchi + other.aizuchi, lists.interrupts + other.interrupts, lists.negations)
        info: dict[str, Any] = {"lang": lang}
        if (self.model is not None and norm and lang in self.model.langs and sustained
                and len(norm) <= self.ignore_chars and not any(w in norm for w in lists.interrupts)):
            # one or two characters after barge_in_ms of speech (a drawn-out 「えー」 → 「哎」): no decision, as in the
            # original rule; the overlap deadline still stops the reply if the speech goes on
            return "ignore", info
        if self.model is not None and norm and lang in self.model.langs:
            p = self.model.prob(text, lang, {"dur": duration_s or 0.0, "sustained": 1.0 if sustained else 0.0})
            thr = self.cfg.get("latin_threshold") if latin else self.cfg.get("sustained_threshold" if sustained else "threshold")
            thr = float(thr) if thr is not None else self.model.threshold(lang)
            info.update(p_interrupt=round(p, 4), threshold=thr)
            if p >= thr:
                return "interrupt", info
            if self.cfg.get("list_interrupts") and any(w in norm for w in lists.interrupts) \
                    and not (any(norm.startswith(w) for w in lists.aizuchi) and len(norm) <= 8):
                info["list_interrupt"] = True    # an explicit stop word the model has not seen (「算了」「慢着」)
                return "interrupt", info
            if len(norm) <= self.ignore_chars and not any(norm.startswith(w) for w in lists.aizuchi):
                return "ignore", info
            return "backchannel", info
        if not norm:
            return "ignore", info
        return rule_decision(norm, lists, sustained), info
