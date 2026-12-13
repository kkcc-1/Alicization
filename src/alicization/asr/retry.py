"""One checked transcription of a user turn: transcribe, and when the result is degenerate
(``asr.text.degenerate_transcript``) retry once in another language; still degenerate -> ``unclear``.

Shared by the cascade brain worker (``brain/openai_worker.py``, the turn it answers) and the controller
(``core/controller.py`` ``_transcribe_later``: audio brains, and cascade replies cancelled before their ``done``).
Pure Python. Design and measurements: internal architecture (「退化转写」),
./deploy 1.4.

``meta`` never holds transcript text: it goes into session logs and events (what was asked, what the ASR
reported, how long, whether and why it was retried).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from alicization.asr.text import degenerate_transcript, norm_for_cer, retry_language, too_fast

# What the assistant says instead of answering when the turn could not be transcribed (reply language). A
# persona card can replace it (``unclear_reply``, brain/persona.py). Fixed text, not the model: told to ask the
# user to repeat, Qwen3.8 did so 3/3 at the start of a conversation but only 1/4 at the end of a real one
# (diag-asr-notify.md 1.4 F3); given the garbage itself it answered 「大丈夫ですよ、ゆっくりで構いません」.
UNCLEAR_REPLIES = {
    "ja": "すみません、うまく聞き取れませんでした。もう一度お願いできますか？",
    "zh": "抱歉，刚才没听清，可以再说一遍吗？",
    "en": "Sorry, I didn't catch that. Could you say it again?",
}
# The user's history item of such a turn (reply language: the model reads it in the next turns).
UNCLEAR_HISTORY = {
    "ja": "（聞き取れなかった発話）",
    "zh": "（没听清的话）",
    "en": "(inaudible)",
}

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
    it is fine. Both degenerate: the same text twice is accepted (the user really said 「はい」 six times) when it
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
