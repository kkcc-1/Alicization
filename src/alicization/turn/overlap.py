"""Backchannel / interrupt decision for user speech that overlaps the assistant's reply.

``rule_decision`` provides a deterministic word-list fallback; ``OverlapJudge`` combines ASR
language routing, optional trained text classifiers (``turn/textclf.py``), closed-class backchannel
guards, and explicit stop-phrase checks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from alicization.turn.language import AIZUCHI_WORDS_ZH, INTERRUPT_WORDS_ZH, NEGATION_MARKERS_ZH, has_kana
from alicization.turn.lexicon import multilingual_lexicon

_LEX = multilingual_lexicon("turn_overlap")

AIZUCHI_WORDS: tuple[str, ...] = tuple(_LEX["aizuchi_words"])
INTERRUPT_WORDS: tuple[str, ...] = tuple(_LEX["interrupt_words"])
NEGATION_MARKERS: tuple[str, ...] = tuple(_LEX["negation_markers"])
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")
_LATIN_LETTER = re.compile(r"[A-Za-z]")
OVERLAP_STRIP_RE = re.compile(
    r"[\s\u3002\u3001\uff0c\uff0e,.!\uff01?\uff1f\u2026\u30fb\u300c\u300d\u300e\u300f"
    r"\uff08\uff09()\[\]\u3010\u3011\"'\uff1a:\uff1b;]+"
)


@dataclass(frozen=True)
class WordLists:
    aizuchi: tuple[str, ...]
    interrupts: tuple[str, ...]
    negations: tuple[str, ...]


LISTS_JA = WordLists(AIZUCHI_WORDS, INTERRUPT_WORDS, NEGATION_MARKERS)
LISTS_NONE = WordLists((), (), ())       # latin_language: no CJK word lists (stop words use stop_interrupts)
LISTS_ZH = WordLists(AIZUCHI_WORDS_ZH, INTERRUPT_WORDS_ZH, NEGATION_MARKERS_ZH)

LISTS_ASR_JA = WordLists(
    AIZUCHI_WORDS + tuple(_LEX["asr_ja_extra_aizuchi"]),
    INTERRUPT_WORDS + tuple(_LEX["asr_ja_extra_interrupts"]),
    NEGATION_MARKERS,
)
LISTS_ASR_ZH = WordLists(
    AIZUCHI_WORDS_ZH + tuple(_LEX["asr_zh_extra_aizuchi"]),
    INTERRUPT_WORDS_ZH + tuple(_LEX["asr_zh_extra_interrupts"]),
    NEGATION_MARKERS_ZH,
)


def rule_decision(norm: str, lists: WordLists, sustained: bool) -> str:
    """Fallback overlap policy on a normalized transcript: ``interrupt | backchannel | ignore``."""
    is_aizuchi = bool(norm) and any(norm.startswith(w) or norm == w for w in lists.aizuchi) \
        and not any(m in norm for m in lists.negations) and len(norm) <= 8
    is_interrupt = any(w in norm for w in lists.interrupts)
    if is_interrupt and not is_aizuchi:
        return "interrupt"
    if is_aizuchi:
        return "backchannel"
    if len(norm) <= 2:
        return "ignore"
    if len(norm) <= 6 and not sustained:
        return "backchannel"
    return "interrupt"


# ---------------------------------------------------------------- closed-class backchannels
WH_WORDS: dict[str, tuple[str, ...]] = {k: tuple(v) for k, v in _LEX["wh_words"].items()}
INTERJECTION_RE: dict[str, re.Pattern[str]] = {
    k: re.compile(v) for k, v in _LEX["interjection_patterns"].items()
}
_PUNCT = "\uff0c\u3002\u3001\uff01\uff1f,.!?\u2026\uff1b;\uff1a:"
SINGLE_OPENERS: dict[str, str] = dict(_LEX["single_openers"])
OPENER_FOLLOW: dict[str, str] = dict(_LEX["opener_follow"])
CLOSED_EXTRA: dict[str, tuple[str, ...]] = {k: tuple(v) for k, v in _LEX["closed_extra"].items()}
INTENSIFIER_RE: dict[str, re.Pattern[str]] = {
    k: re.compile(v) for k, v in _LEX["intensifier_patterns"].items()
}
CLOSED_CLASS_DEFAULTS: dict[str, dict[str, Any]] = {
    "ja": {"max_chars": 10, "max_rest": None},
    "zh": {"max_chars": 8, "max_rest": None},
}


def closed_class(text: str, lang: str, lists: WordLists, max_chars: int, max_rest: int | None = None) -> tuple[bool, str]:
    """Return ``(is_closed_class_backchannel, reason)`` for a transcript."""
    norm = OVERLAP_STRIP_RE.sub("", text or "")
    ok, why = _closed_class(text, norm, lang, lists, max_chars, max_rest)
    if not ok and lang == "ja" and _KATAKANA.search(norm):
        hira = norm.translate(_KATA2HIRA)
        if _closed_class(hira, hira, lang, lists, max_chars, max_rest)[0]:
            return True, "aizuchi_katakana"
    return ok, why


_KATAKANA = re.compile(r"[\u30a1-\u30f6]")
_KATA2HIRA = {c: c - 0x60 for c in range(0x30A1, 0x30F6 + 1)}


def _closed_class(text: str, norm: str, lang: str, lists: WordLists, max_chars: int,
                  max_rest: int | None) -> tuple[bool, str]:
    if len(norm) <= 2:
        return True, "short"
    if not _CJK.search(norm):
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
        if (m and not any(body.startswith(w) for w in words)
                and any(len(w) >= 2 and body[m.end():].startswith(w) for w in words)):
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
    """Fallback list selection: kana-free text uses Chinese lists unless input is Japanese."""
    if norm and not has_kana(norm) and input_language != "ja":
        return LISTS_ZH
    return LISTS_JA


class OverlapJudge:
    """Configurable overlap decision engine (``controller.overlap_judge``)."""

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
        if self.latin_language and lang == self.latin_language:
            return LISTS_NONE
        if self.lists_kind == "asr":
            return LISTS_ASR_ZH if lang == "zh" else LISTS_ASR_JA
        return LISTS_ZH if lang == "zh" else LISTS_JA

    def latin_eligible(self, norm: str, asr_language: str | None, input_language: str,
                       session_language: str | None = None) -> bool:
        """True when a normalized Latin-script transcript should use the Latin classifier half."""
        lat = self.latin_language
        if not lat or self.model is None or lat not in self.model.langs or not norm or _CJK.search(norm):
            return False
        if len(_LATIN_LETTER.findall(norm)) < self.latin_min_letters:
            return False
        if session_language in ("ja", "zh"):
            return False
        return asr_language == lat or input_language == lat

    def language(self, norm: str, asr_language: str | None, input_language: str,
                 session_language: str | None = None) -> str:
        if input_language in ("ja", "zh"):
            return input_language
        if self.latin_eligible(norm, asr_language, input_language, session_language):
            return self.latin_language  # type: ignore[return-value]
        if len(norm) <= self.short_language_chars:
            if self.session_language is not None:
                sl = self.session_language()
                if sl in ("ja", "zh"):
                    return sl
            return self.default_language
        if not _CJK.search(norm):
            return self.default_language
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
                info["not_closed_class"] = why
                return "interrupt", info
        if (self.en_closed_backchannel_downgrade and decision == "interrupt" and not skip_en_bc_downgrade
                and info.get("lang") == "en" and not info.get("stop_phrase") and not info.get("list_interrupt")):
            # Downgrade pure English closed-class backchannels (no digits, CJK, stop, pause, or repair)
            # from classifier interrupt to backchannel; downstream re-judgement handles continuations.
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
        latin = bool(self.latin_language) and lang == self.latin_language
        if not latin and input_language not in ("ja", "zh") and 0 < len(norm) <= self.short_language_chars:
            other = self.lists_for("zh" if lang == "ja" else "ja")
            lists = WordLists(lists.aizuchi + other.aizuchi, lists.interrupts + other.interrupts, lists.negations)
        info: dict[str, Any] = {"lang": lang}
        if (self.model is not None and norm and sustained and len(norm) <= self.ignore_chars
                and not any(w in norm for w in lists.interrupts)):
            return "ignore", info
        if self.model is not None and norm:
            p = self.model.prob(text, lang, {"dur": duration_s or 0.0, "sustained": 1.0 if sustained else 0.0})
            thr = self.cfg.get("latin_threshold") if latin else self.cfg.get("sustained_threshold" if sustained else "threshold")
            thr = float(thr) if thr is not None else self.model.threshold(lang)
            info.update(p_interrupt=round(p, 4), threshold=thr)
            if p >= thr:
                return "interrupt", info
            if self.cfg.get("list_interrupts") and any(w in norm for w in lists.interrupts) \
                    and not (any(norm.startswith(w) for w in lists.aizuchi) and len(norm) <= 8):
                info["list_interrupt"] = True
                return "interrupt", info
            if len(norm) <= self.ignore_chars and not any(norm.startswith(w) for w in lists.aizuchi):
                return "ignore", info
            return "backchannel", info
        if not norm:
            return "ignore", info
        return rule_decision(norm, lists, sustained), info
