"""Short-utterance language prior for whole-turn transcription in ``auto`` (turnfix e2e round 2, 2026-11-12).

Qwen3-ASR in ``auto`` writes a short Japanese reaction in Chinese characters (「うん」 -> 「嗯。」, 「は」 -> 「哈。」;
./deploy). The controller knows which language this user has been
speaking in their longer turns and sends it with the request (``asr_prior``: ``{language, max_audio_s, max_chars}``;
``prior_request``). After the normal checked transcription (``asr/retry.py`` ``checked_transcribe``, unchanged), a
result of at most ``max_chars`` characters from at most ``max_audio_s`` seconds of audio, in another language than
the prior, is transcribed once more in the prior language, and of the two the one in the prior language is used
(``apply_short_prior``). Known cost: a user who really switches language for a short word (「好」 after Japanese
turns) is pulled back to the prior language.

Pure Python; ``meta`` gets a ``prior`` entry (no transcript text).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from alicization.asr.retry import CheckedTranscript, TranscribeCall
from alicization.asr.text import degenerate_transcript, norm_for_cer

_KANA = re.compile(r"[ぁ-ゖァ-ヺー]")
_HAN = re.compile(r"[㐀-鿿]")
_LATIN = re.compile(r"[A-Za-z]")
LANGS = ("ja", "zh", "en")


def text_language(text: str, reported: str | None = None) -> str | None:
    """Language of a (short) transcript: kana -> ja, Latin letters only -> en, Chinese characters only -> what the
    ASR reported if that is ja or zh, else zh; nothing to tell -> None."""
    t = text or ""
    if _KANA.search(t):
        return "ja"
    han, latin = bool(_HAN.search(t)), bool(_LATIN.search(t))
    if han:
        r = (reported or "").lower()[:2]
        return r if r in ("ja", "zh") else "zh"
    if latin:
        return "en"
    return None


def session_prior(turns: list[tuple[str, int, float]], *, long_s: float = 1.5, long_chars: int = 5,
                  last: int = 3) -> str | None:
    """The language of the session's recent longer user turns: ``turns`` = (language, chars, audio seconds) in order;
    the majority of the last ``last`` turns with at least ``long_s`` seconds or ``long_chars`` characters, the latest
    one on a tie; None without such a turn."""
    longs = [lang for lang, chars, audio_s in turns if lang in LANGS and (chars >= long_chars or audio_s >= long_s)][-last:]
    if not longs:
        return None
    counts = Counter(longs)
    best = max(counts.values())
    for lang in reversed(longs):
        if counts[lang] == best:
            return lang
    return None


def prior_request(language: str | None, max_audio_s: float = 1.2, max_chars: int = 2) -> dict[str, Any] | None:
    return {"language": language, "max_audio_s": max_audio_s, "max_chars": max_chars} if language in LANGS else None


async def apply_short_prior(call: TranscribeCall, ct: CheckedTranscript, prior: dict[str, Any] | None,
                            audio_s: float | None) -> CheckedTranscript:
    """``ct`` (from ``checked_transcribe``) or, for a short result in another language than ``prior``, the
    transcription in the prior language when that one is in the prior language. Never raises on the second call.

    When ``prior`` carries ``speech_s`` (V27-3 ``controller.asr_prior_measure: speech``), the short-utterance duration
    gate compares ``speech_s`` against ``max_audio_s`` while ``degenerate_transcript`` keeps ``audio_s``."""
    if not prior or ct.status != "ok":
        return ct
    lang = prior.get("language")
    sp_raw = prior.get("speech_s")
    if sp_raw is not None:
        if isinstance(sp_raw, bool) or not isinstance(sp_raw, (int, float)) or not math.isfinite(float(sp_raw)):
            return ct
        dur_s: float | None = max(0.0, float(sp_raw))
    else:
        dur_s = audio_s
    if lang not in LANGS or dur_s is None or dur_s > float(prior.get("max_audio_s", 1.2)):
        return ct
    n = norm_for_cer(ct.text)
    if not n or len(n) > int(prior.get("max_chars", 2)):
        return ct
    got = text_language(ct.text, ct.language)
    if got is None or got == lang:
        return ct
    entry: dict[str, Any] = {"language": lang, "from": got, "chars": len(n)}
    if sp_raw is not None:
        entry["speech_s"] = round(dur_s, 3)
    meta = dict(ct.meta)
    meta["prior"] = entry
    try:
        text2, rep2 = await call(lang)
    except Exception as e:  # noqa: BLE001 - keep the first result
        entry.update(outcome="error", error=f"{type(e).__name__}"[:60])
        return CheckedTranscript(ct.text, ct.status, ct.language, meta)
    text2 = (text2 or "").strip()
    lang2 = text_language(text2)     # by script only: an ASR forced to a language reports that language
    entry.update(retry_language=lang2, retry_chars=len(norm_for_cer(text2)))
    if text2 and norm_for_cer(text2) == n:
        entry["outcome"] = "same"        # the same characters in both languages (「对。」): nothing to choose
        return CheckedTranscript(ct.text, ct.status, ct.language, meta)
    if text2 and lang2 == lang and degenerate_transcript(text2, audio_s) is None:
        entry["outcome"] = "prior"
        meta.update(language=rep2 or lang, chars=len(norm_for_cer(text2)))
        return CheckedTranscript(text2, "ok", rep2 or lang, meta)
    entry["outcome"] = "kept"
    return CheckedTranscript(ct.text, ct.status, ct.language, meta)
