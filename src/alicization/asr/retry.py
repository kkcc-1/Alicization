"""One checked transcription of a user turn: transcribe, and when the result is degenerate
(``asr.text.degenerate_transcript``) retry once in another language; still degenerate -> ``unclear``.

Shared by the cascade brain worker (``brain/openai_worker.py``) and the controller
(``core/controller.py`` ``_transcribe_later``).

``meta`` never holds transcript text: it records only request parameters, ASR metadata,
latency, and whether/why a retry occurred.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from alicization.asr.text import degenerate_transcript, norm_for_cer, retry_language, too_fast
from alicization.turn.lexicon import multilingual_lexicon

_LEX = multilingual_lexicon("asr_retry")

# Fixed fallback replies when a turn cannot be transcribed (keyed by reply language).
UNCLEAR_REPLIES: dict[str, str] = dict(_LEX["unclear_replies"])
# History placeholder for an unclear user turn (keyed by reply language).
UNCLEAR_HISTORY: dict[str, str] = dict(_LEX["unclear_history"])

# call(language) -> (text, language the ASR reports or None). Raising on the first attempt propagates.
TranscribeCall = Callable[[str], Awaitable[tuple[str, str | None]]]


@dataclass
class CheckedTranscript:
    text: str                        # "" when unclear
    status: str                      # ok | unclear
    language: str | None = None      # language the ASR reported for ``text``
    meta: dict[str, Any] = field(default_factory=dict)


def unclear_reply(language: str | None, override: str | None = None) -> str:
    o = (override or "").strip()
    return o or UNCLEAR_REPLIES.get(language or "ja", UNCLEAR_REPLIES["ja"])


def unclear_history(language: str | None) -> str:
    return UNCLEAR_HISTORY.get(language or "ja", UNCLEAR_HISTORY["ja"])


def _attempt(language: str, reported: str | None, text: str, reason: str | None) -> dict[str, Any]:
    return {"language_requested": language, "language": reported, "chars": len(norm_for_cer(text)), "degenerate": reason}


async def checked_transcribe(call: TranscribeCall, language: str, audio_s: float | None) -> CheckedTranscript:
    """Transcribe with ``language``; on a degenerate result retry once with ``retry_language`` and use the retry if
    it is fine. Both degenerate: identical retry text is accepted (the user genuinely repeated a word) when it
    could have been spoken in that time (``too_fast`` false: a decoding loop that repeats itself in both languages,
    e.g. on an ear that ignores the language hint, is not accepted), otherwise ``unclear``. An empty or failed retry
    is ``unclear`` too (the first result is known to be bad).

    ``meta``: ``language_requested``, ``language`` (reported), ``chars`` (of the text used; 0 when unclear),
    ``audio_s``, ``retried``, ``degenerate`` (first attempt), ``outcome`` (first | retry | same_twice | unclear),
    and when retried ``attempts`` (per attempt: requested / reported language, chars, degenerate) and
    ``retry_error``."""
    text1, lang1 = await call(language)
    text1 = (text1 or "").strip()
    reason1 = degenerate_transcript(text1, audio_s)
    meta: dict[str, Any] = {"language_requested": language, "language": lang1, "chars": len(norm_for_cer(text1)),
                            "audio_s": round(audio_s, 3) if audio_s else audio_s, "retried": False,
                            "degenerate": reason1, "outcome": "first"}
    if reason1 is None:
        return CheckedTranscript(text1, "ok", lang1, meta)
    lang2 = retry_language(language, text1)
    meta["retried"] = True
    attempts = [_attempt(language, lang1, text1, reason1)]
    meta["attempts"] = attempts
    try:
        text2, rep2 = await call(lang2)
    except Exception as e:  # noqa: BLE001 - a failed retry leaves the turn unclear, it does not fail the reply
        attempts.append(_attempt(lang2, None, "", None))
        meta.update(retry_error=f"{type(e).__name__}: {e}"[:200], outcome="unclear", chars=0)
        return CheckedTranscript("", "unclear", lang1, meta)
    text2 = (text2 or "").strip()
    reason2 = degenerate_transcript(text2, audio_s)
    attempts.append(_attempt(lang2, rep2, text2, reason2))
    n1, n2 = norm_for_cer(text1), norm_for_cer(text2)
    if reason2 is None and n2:
        meta.update(language=rep2, chars=len(n2), outcome="retry")
        return CheckedTranscript(text2, "ok", rep2, meta)
    if n2 and n2 == n1 and reason1 == "repeat" and not too_fast(text1, audio_s):
        meta["outcome"] = "same_twice"
        return CheckedTranscript(text1, "ok", lang1, meta)
    meta.update(outcome="unclear", chars=0)
    return CheckedTranscript("", "unclear", lang1, meta)
