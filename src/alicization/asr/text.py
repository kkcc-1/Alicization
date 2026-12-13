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
_PUNCT = re.compile(
    r"[\s\u3001\u3002\uff0c\uff0e,.!\uff01?\uff1f\u2026\u30fb\u300c\u300d\u300e\u300f"
    r"\uff08\uff09()\[\]\u3010\u3011\"'\uff1a:\uff1b;\u2015\u2014\-\u301c~]+"
)


def norm_for_cer(s: str) -> str:
    """NFKC, drop punctuation and spaces, lower-case Latin. Keeps kana/kanji distinctions."""
    s = unicodedata.normalize("NFKC", s or "")
    return _PUNCT.sub("", s).lower()


# ---------------------------------------------------------------- degenerate transcripts
# A unit of 2-8 characters repeated six or more times back to back, or one character ten or more times.
_REPEAT = re.compile(r"(.{2,8}?)\1{5,}|(.)\2{9,}", re.S)
DEGENERATE_RATE_CHARS = 30       # character-rate rule requires at least this many characters ...
DEGENERATE_RATE_CPS = 12.0       # ... at more than this many characters per second
DEGENERATE_RATE_WORDS = 8        # word-rate rule for mostly-Latin transcripts requires at least this many words ...
DEGENERATE_RATE_WPS = 6.0        # ... at more than this many words per second
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_LATIN_RE = re.compile(r"[a-z]")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3100-\u312f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['\u2019][A-Za-z]+)*")


def degenerate_transcript(text: str | None, audio_s: float | None, finish_reason: str | None = None) -> str | None:
    """Detect ASR decoding failures: ``token_cap``, ``repeat``, ``rate``, or None."""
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
    """True for English-like transcripts: at least half Latin letters after ``norm_for_cer`` and no CJK/Hangul."""
    t = norm_for_cer(text or "")
    return bool(t) and not _CJK_RE.search(t) and 2 * len(_LATIN_RE.findall(t)) >= len(t)


def too_fast(text: str | None, audio_s: float | None) -> bool:
    """Flag implausibly high speaking rates (words/s for Latin-dominant text, chars/s otherwise)."""
    if not audio_s:
        return False
    if latin_dominant(text):
        n = len(_WORD_RE.findall(unicodedata.normalize("NFKC", text or "")))
        return n >= DEGENERATE_RATE_WORDS and n / audio_s > DEGENERATE_RATE_WPS
    t = norm_for_cer(text or "")
    return len(t) >= DEGENERATE_RATE_CHARS and len(t) / audio_s > DEGENERATE_RATE_CPS


def retry_language(requested: str | None, bad_text: str | None) -> str:
    """Choose the fallback language for one retry after a degenerate transcript."""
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


from alicization.turn.lexicon import multilingual_lexicon as _load_lex

_ASR_TEXT_LEX = _load_lex("asr_text")
_VOWEL_ROWS: dict[str, str] = dict(_ASR_TEXT_LEX["vowel_rows"])
_ROW_OF = {c: v for v, row in _VOWEL_ROWS.items() for c in row}
_SMALL_KANA_TABLE = str.maketrans(_ASR_TEXT_LEX["small_kana_from"], _ASR_TEXT_LEX["small_kana_to"])
_PROLONGED_MARK: str = _ASR_TEXT_LEX["prolonged_mark"]
_VOWEL_U: str = _ASR_TEXT_LEX["vowel_u"]
_VOWEL_O: str = _ASR_TEXT_LEX["vowel_o"]


def norm_phrase(s: str) -> str:
    """Looser match for short reactions: folds katakana/small kana and drops vowel elongations and repeats."""
    s = _kata_to_hira(norm_for_cer(s))
    s = s.translate(_SMALL_KANA_TABLE).replace(_PROLONGED_MARK, "")
    out: list[str] = []
    for c in s:
        if out and out[-1] == c:
            continue
        if out and c in _VOWEL_ROWS and (_ROW_OF.get(out[-1]) == c or (c == _VOWEL_U and _ROW_OF.get(out[-1]) == _VOWEL_O)):
            continue
        out.append(c)
    return "".join(out)
