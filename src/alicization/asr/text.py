"""Language codes, output clean-up and scoring helpers shared by the ASR worker and ``eval.asr_eval``, and the
degenerate-transcript check used by the brain worker and the controller (``degenerate_transcript``).

Pure Python (no torch / numpy) so every env can import it.
"""

from __future__ import annotations

import re
import unicodedata

# Request hint -> Qwen3-ASR canonical language name (None = let the model detect the language).
QWEN_LANG = {"ja": "Japanese", "zh": "Chinese", "en": "English", "yue": "Cantonese", "ko": "Korean"}
QWEN_LANG_REV = {v: k for k, v in QWEN_LANG.items()}
# Request hint -> SenseVoice language token ("auto" = detect).
SENSEVOICE_LANG = {"ja": "ja", "zh": "zh", "en": "en", "yue": "yue", "ko": "ko"}
AUTO = ("", "auto", None)

_SV_TAG = re.compile(r"<\|([^|]*)\|>")


def normalize_hint(language: str | None, default: str = "ja") -> str:
    """Request ``language`` -> one of ja / zh / en / yue / ko / auto (unknown values fall back to ``default``)."""
    lang = (language if language is not None else default) or "auto"
    lang = str(lang).strip().lower()
    if lang in ("auto", "detect"):
        return "auto"
    if lang.startswith("zh") or lang in ("cmn", "chinese"):
        return "zh"
    if lang.startswith("ja") or lang == "japanese":
        return "ja"
    if lang.startswith("en") or lang == "english":
        return "en"
    if lang in ("yue", "cantonese"):
        return "yue"
    if lang in ("ko", "korean"):
        return "ko"
    return default


def qwen_language_code(name: str | None) -> str:
    """Qwen3-ASR detected-language string ("Japanese", "Chinese,English", "") -> first ISO-ish code or ""."""
    if not name:
        return ""
    first = name.split(",")[0].strip()
    return QWEN_LANG_REV.get(first, first.lower())


def parse_sensevoice(raw: str) -> tuple[str, str, dict[str, str]]:
    """``<|ja|><|NEUTRAL|><|Speech|><|withitn|>text`` -> (language, text, tags)."""
    tags = _SV_TAG.findall(raw or "")
    text = _SV_TAG.sub("", raw or "").strip()
    meta = {}
    if tags:
        meta["language"] = tags[0]
    if len(tags) > 1:
        meta["emotion"] = tags[1]
    if len(tags) > 2:
        meta["event"] = tags[2]
    lang = tags[0] if tags and tags[0] not in ("nospeech",) else ""
    return lang, text, meta


# ---------------------------------------------------------------- scoring
_PUNCT = re.compile(r"[\s、。，．,.!！?？…・「」『』（）()\[\]【】\"'：:；;―—\-〜~]+")


def norm_for_cer(s: str) -> str:
    """NFKC, drop punctuation and spaces, lower-case Latin. Keeps kana/kanji distinctions (a CER on characters)."""
    s = unicodedata.normalize("NFKC", s or "")
    return _PUNCT.sub("", s).lower()


# ---------------------------------------------------------------- degenerate transcripts
# A unit of 2-8 characters six or more times back to back, or one character ten or more times. Qwen3-ASR forced
# into the wrong language loops on a filler (「あの、」 x 48, 2026-11-12, ./deploy
# diag-asr-notify.md 1.2): greedy decoding never stops. 「停停停停停停」 「哈哈哈哈哈哈哈」 「はいはいはいはい」 stay below.
_REPEAT = re.compile(r"(.{2,8}?)\1{5,}|(.)\2{9,}", re.S)
DEGENERATE_RATE_CHARS = 30       # the speaking-rate rule needs at least this many characters ...
DEGENERATE_RATE_CPS = 12.0       # ... at more than this many characters per second (real speech: max 9.1, p95 7.5)
# Latin-script transcripts (English) are measured in words, not letters: a normal English question read at an even
# pace is 11.1 letters / s at the median and 13.8 at most (Big-Bench Audio, 1,000 clips, Qwen3-ASR auto), so the
# character rule above flagged 389 / 1,000 of them. The same clips are 2.44 words / s at the median, 3.24 at p95 and
# 3.76 at most; fast conversational English is about 4-5 words / s. Six words / s is 1.6x the measured maximum.
DEGENERATE_RATE_WORDS = 8        # the word rule needs at least this many words ...
DEGENERATE_RATE_WPS = 6.0        # ... at more than this many words per second
_KANA_RE = re.compile(r"[぀-ヿ]")
_LATIN_RE = re.compile(r"[a-z]")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3100-\u312f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)*")


def degenerate_transcript(text: str | None, audio_s: float | None, finish_reason: str | None = None) -> str | None:
    """Why a transcript looks like a decoding failure rather than what was said: ``token_cap`` (the ASR stopped at
    its token limit), ``repeat`` (see ``_REPEAT``), ``rate`` (``too_fast``: at least 30 characters at more than 12
    per second of audio, or for mostly-Latin text at least 8 words at more than 6 per second: a fluent invention,
    e.g. under a repetition penalty), or None. Characters are counted after
    ``norm_for_cer`` (no punctuation, no spaces). A transcript that only fails the rule because the user really
    repeated a word (「はい」 x 6) is let through by the caller when a retry gives the same text and it is not
    ``too_fast`` (asr/retry.py)."""
    if finish_reason == "length":
        return "token_cap"
    t = norm_for_cer(text or "")
    if not t:
        return None
    if _REPEAT.search(t):
        return "repeat"
    if too_fast(text, audio_s):
        return "rate"
    return None


def latin_dominant(text: str | None) -> bool:
    """An English-like transcript: at least half of the characters left by ``norm_for_cer`` are Latin letters and
    there is no kana, CJK ideograph or Hangul at all. A Chinese or Japanese sentence full of English names
    (「Millie说真话。Raymond说Millicent说真话。」, 『ONE PIECE』の作者) is not: it keeps the character rule, so every
    judgement on text with any Chinese / Japanese in it is the same as before."""
    t = norm_for_cer(text or "")
    return bool(t) and not _CJK_RE.search(t) and 2 * len(_LATIN_RE.findall(t)) >= len(t)


def too_fast(text: str | None, audio_s: float | None) -> bool:
    """Nobody speaks that fast. Chinese / Japanese (and anything not mostly Latin letters): at least 30 characters
    (after ``norm_for_cer``) at more than 12 per second of audio (real transcripts: at most 9.1 / s, p95 7.5 / s).
    Mostly Latin letters (``latin_dominant``): at least 8 words at more than 6 words per second (see
    ``DEGENERATE_RATE_WPS``)."""
    if not audio_s:
        return False
    if latin_dominant(text):
        n = len(_WORD_RE.findall(unicodedata.normalize("NFKC", text or "")))
        return n >= DEGENERATE_RATE_WORDS and n / audio_s > DEGENERATE_RATE_WPS
    t = norm_for_cer(text or "")
    return len(t) >= DEGENERATE_RATE_CHARS and len(t) / audio_s > DEGENERATE_RATE_CPS


def retry_language(requested: str | None, bad_text: str | None) -> str:
    """Language for the one retry after a degenerate transcript: a forced language -> ``auto``; ``auto`` -> the
    other of ja / zh, judged from the bad text (kana -> it was read as Japanese -> ``zh``, else ``ja``); a bad text in
    mostly Latin letters (``latin_dominant``: the ear heard English) -> ``en`` (forcing ja / zh on English speech
    makes Qwen3-ASR translate it)."""
    if normalize_hint(requested, "auto") != "auto":
        return "auto"
    if latin_dominant(bad_text):
        return "en"
    return "zh" if _KANA_RE.search(bad_text or "") else "ja"


def edit_distance(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
            prev, d[j] = d[j], cur
    return d[len(b)]


def cer_counts(ref: str, hyp: str) -> tuple[int, int]:
    """(edits, reference length) after ``norm_for_cer``; corpus CER = sum(edits) / sum(lengths)."""
    r, h = norm_for_cer(ref), norm_for_cer(hyp)
    return edit_distance(r, h), len(r)


def _kata_to_hira(s: str) -> str:
    return "".join(chr(ord(c) - 0x60) if 0x30A1 <= ord(c) <= 0x30F6 else c for c in s)


_VOWEL_ROWS = {
    "あ": "あかがさざただなはばぱまやらわ", "い": "いきぎしじちぢにひびぴみり", "う": "うくぐすずつづぬふぶぷむゆる",
    "え": "えけげせぜてでねへべぺめれ", "お": "おこごそぞとどのほぼぽもよろを",
}
_ROW_OF = {c: v for v, row in _VOWEL_ROWS.items() for c in row}


def norm_phrase(s: str) -> str:
    """Looser match for short reactions: folds katakana to hiragana and small kana to full size, drops the
    long-vowel mark, vowel elongations (「へえ」 = 「へー」 = 「へぇ」, 「そう」 = 「そー」) and repeated characters.
    Chinese is only NFKC-normalised (no simplified / traditional table)."""
    s = _kata_to_hira(norm_for_cer(s))
    s = s.translate(str.maketrans("ぁぃぅぇぉっゃゅょ", "あいうえおつやゆよ")).replace("ー", "")
    out: list[str] = []
    for c in s:
        if out and out[-1] == c:
            continue
        if out and c in _VOWEL_ROWS and (_ROW_OF.get(out[-1]) == c or (c == "う" and _ROW_OF.get(out[-1]) == "お")):
            continue
        out.append(c)
    return "".join(out)
