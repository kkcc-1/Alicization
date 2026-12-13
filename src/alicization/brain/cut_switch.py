"""Topic-switch note when the user speaks new content over a cut-off assistant reply.

When the conversation history ends with an interrupted assistant reply followed by user speech,
``apply`` appends ``cut_switch.note`` to the reminder if the user's words carry substantive new
content (beyond pause/go-on phrases or exempt telephony status check-ins).
"""

from __future__ import annotations

import re
from typing import Any

from alicization.turn.lexicon import multilingual_lexicon
from alicization.turn.stop_intent import (
    is_benign_wait_utterance,
    is_status_checkin_utterance,
    new_content,
)

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uac00-\ud7af]")

NOTES: dict[str, str] = dict(multilingual_lexicon("brain_cut_switch")["notes"])


def note_for(language: str | None) -> str:
    return NOTES.get(language or "ja", NOTES["ja"])


def checkin_only(words: str | None) -> bool:
    """True iff ``words`` is strictly a non-CJK benign waiting phrase or telephony status check-in."""
    if not words or not words.strip() or _CJK_RE.search(words):
        return False
    return is_benign_wait_utterance(words, allow_checkin=True) or is_status_checkin_utterance(words)


def apply(req: dict[str, Any], transcript: str | None) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Return ``(request, info)``. Appends the topic-switch note only when new content is detected."""
    cs = req.get("cut_switch")
    if not isinstance(cs, dict):
        return req, None
    words = " ".join(x for x in (str(cs.get("pending") or "").strip(), (transcript or "").strip()) if x)
    if (transcript or "").strip() and bool(cs.get("checkin_exempt")) and checkin_only(words):
        return req, {"applied": False, "content": None}
    content = new_content(words) if (transcript or "").strip() else None
    if not content or not cs.get("note"):
        return req, {"applied": False, "content": content}
    reminder = "\n".join(x for x in ((req.get("reminder") or "").strip(), str(cs["note"])) if x)
    return dict(req, reminder=reminder), {"applied": True, "content": content}
