"""Input / reply language settings, script detection, and multilingual turn-taking vocabularies.

Two independent session settings (``session.update``):

* ``reply_language`` (ja | zh | en) - the language the assistant answers in.
* ``input_language`` (auto | ja | zh) - optional hint for user speech language.

Non-English prompt rules, character sets, and vocabulary tables are loaded from
``src/alicization/turn/models/multilingual_turn_lexicon.json`` to preserve exact
multilingual routing behavior while keeping all Python source files in English.
"""

from __future__ import annotations

import re

from alicization.turn.lexicon import multilingual_lexicon

_LEX = multilingual_lexicon("turn_language")

REPLY_LANGUAGES = ("ja", "zh", "en")
INPUT_LANGUAGES = ("auto", "ja", "zh")

LANGUAGE_RULES: dict[str, str] = dict(_LEX["language_rules"])
INPUT_NOTES: dict[str, str] = {}
REMINDERS: dict[str, str] = dict(_LEX["reminders"])

FORCED_SAMPLING = {
    "ja": {"first_script": "kana"},
    "zh": {"first_script": "han", "ban_script": "kana"},
    "en": {"first_script": "latin"},
}

_KANA = re.compile(r"[\u3040-\u309f\u30a0-\u30fa\u30fc-\u30ff]")
_HAN = re.compile(r"[\u3400-\u9fff]")
_LATIN = re.compile(r"[A-Za-z]")
_QUOTED = re.compile(r"[\u300c\u300e\u201c\"\u300a][^\u300d\u300f\u201d\"\u300b]*[\u300d\u300f\u201d\"\u300b]")
_NAME = re.compile(_LEX["name_pattern"])
_TAG = re.compile(r"\[[^\]]*\]")

ZH_ONLY = frozenset(_LEX["zh_only"])
ZH_SHORT = ZH_ONLY | frozenset("\u6211")
GUARD_EN_MIN_LATIN = 20


def detect_script(text: str) -> str:
    """Detect script of a reply fragment: ``ja`` | ``zh`` | ``en`` | ``unknown``."""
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
    """Return ``(stripped_text, #kana, #han, #latin)`` ignoring tags, quotes, and name tokens."""
    t = _NAME.sub("", _QUOTED.sub("", _TAG.sub("", text or "")))
    return t, len(_KANA.findall(t)), len(_HAN.findall(t)), len(_LATIN.findall(t))


def _kana_free_zh(t: str, han: int) -> str:
    """Chinese evidence in kana-free text: ``strong`` | ``weak`` | ``""``."""
    if any(c in ZH_SHORT for c in t):
        return "strong"
    return "weak" if han >= 8 else ""


def zh_evidence(text: str) -> str:
    """Return ``strong`` | ``weak`` | ``""`` describing why ``detect_script`` classifies text as Chinese."""
    if detect_script(text) != "zh":
        return ""
    t, kana, han, _ = _counts(text)
    return _kana_free_zh(t, han) if kana == 0 else ""


ZH_GRAMMAR_CHARS = frozenset(_LEX["zh_grammar_chars"])
ZH_GRAMMAR_WORDS: tuple[str, ...] = tuple(_LEX["zh_grammar_words"])
KANJI_ZH_MIN_HAN = 4
REWRITE_NOTES: dict[str, str] = dict(_LEX["rewrite_notes"])

_DECIMAL_ITTEN = re.compile(_LEX["decimal_itten_pattern"])
_PIECE_PUNCT = re.compile(
    r"[\s\u3001\uff0c\u3002\uff0e,.\uff01\uff1f!?\uff1a:\uff1b;\u2026\u2025\u2014\u2015"
    r"\uff5e\u301c\u300c\u300d\u300e\u300f\uff08\uff09()\[\]\u3010\u3011\u300a\u300b\u201c\u201d\"'\u30fb]+"
)
ZH_WEAK_CHARS = frozenset(_LEX["zh_weak_chars"])
ZH_CHAR_WORDS: tuple[str, ...] = tuple(_LEX["zh_char_words"])
ZH_WEAK_WORDS: tuple[str, ...] = tuple(_LEX["zh_weak_words"])
KANJI_ZH_WEAK_MIN_HAN = 6
_ZH_STRONG_CHARS = ZH_GRAMMAR_CHARS - ZH_WEAK_CHARS
_ZH_STRONG_WORDS = tuple(w for w in ZH_GRAMMAR_WORDS if w not in ZH_WEAK_WORDS) + ZH_CHAR_WORDS


def kanji_zh_evidence(text: str, decimal: bool = False, mode: str = "v1") -> bool:
    """Return True when a kana-free segment contains Chinese grammatical markers."""
    t, _, _, _ = _counts(text)
    if mode == "v2":
        for piece in _PIECE_PUNCT.split(t):
            han = len(_HAN.findall(piece))
            if han < KANJI_ZH_MIN_HAN or _KANA.search(piece):
                continue
            words = _DECIMAL_ITTEN.sub("\u4e00\u30fb", piece) if decimal else piece
            if any(c in _ZH_STRONG_CHARS for c in piece) or any(w in words for w in _ZH_STRONG_WORDS):
                return True
            if han >= KANJI_ZH_WEAK_MIN_HAN and any(w in words for w in ZH_WEAK_WORDS):
                return True
        return False
    for seg in _KANA.split(t):
        if len(_HAN.findall(seg)) < KANJI_ZH_MIN_HAN:
            continue
        words = _DECIMAL_ITTEN.sub("\u4e00\u30fb", seg) if decimal else seg
        if any(c in ZH_GRAMMAR_CHARS for c in seg) or any(w in words for w in ZH_GRAMMAR_WORDS):
            return True
    return False


def guard_script(text: str, reply_language: str) -> str:
    """``detect_script`` wrapper used by the reply-language guard."""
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
    """True when ``script`` is a concrete language other than ``reply_language``."""
    return script in REPLY_LANGUAGES and reply_language in REPLY_LANGUAGES and script != reply_language


def asr_language(input_language: str | None, reply_language: str) -> str:
    """Resolve the transcription language hint from session input and reply language."""
    return input_language if input_language in ("ja", "zh", "en") else (reply_language or "ja")


AIZUCHI_WORDS_ZH: tuple[str, ...] = tuple(_LEX["aizuchi_words_zh"])
INTERRUPT_WORDS_ZH: tuple[str, ...] = tuple(_LEX["interrupt_words_zh"])
NEGATION_MARKERS_ZH: tuple[str, ...] = tuple(_LEX["negation_markers_zh"])

_TRAIL_ZH = re.compile(
    r"[\s\u3002\uff0c\u3001\uff0e,.!\uff01?\uff1f\u2026\u300c\u300d\u300e\u300f\uff08\uff09()\"'\uff1a:\uff1b;]+$"
)
INCOMPLETE_END_ZH: tuple[str, ...] = tuple(_LEX["incomplete_end_zh"])


def has_kana(text: str) -> bool:
    return bool(_KANA.search(text or ""))


def looks_incomplete_zh(text: str) -> tuple[bool, str]:
    """Return ``(incomplete, reason)`` for a Chinese transcript."""
    raw = (text or "").strip()
    if not raw:
        return False, "empty"
    if raw.endswith(("\uff1f", "?", "\uff01", "!")):
        return False, "question_or_exclamation"
    if re.search(r"[\uff0c,\u3001]\s*$", raw):
        return True, "trailing_comma"
    t = _TRAIL_ZH.sub("", raw)
    for m in sorted(INCOMPLETE_END_ZH, key=len, reverse=True):
        if t.endswith(m) and len(t) > len(m):
            return True, f"ends_with:{m}"
    return False, "no_marker"
