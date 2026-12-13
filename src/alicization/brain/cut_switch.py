"""Words over a cut-off reply (controller.cut_switch_note, R2-B of the V22 acceptance).

The controller sends the request field ``cut_switch`` ({"note", "pending"}) when the model history ends with a reply
of hers the user cut off (``HistoryItem.cut``) followed only by the user's words (``pending``: those already in the
history, e.g. 「等等。」 of a turn whose reply was dropped). The cascade worker knows the turn's transcript only after
transcribing it; ``apply`` then adds ``note`` to the reminder when the user's words carry new content
(``turn.stop_intent.new_content``: more than 「等等」「继续」…). A pause / "go on" only - or no transcript - leaves the
request exactly as without the field. V22 acceptance tA01: 「等等，那三星呢？」 over a news announcement; Qwen3.8 said
「抱歉，刚才的话还没说完。」 and read the old result to the end instead of looking up Samsung.
"""

from __future__ import annotations

from typing import Any

from alicization.turn.stop_intent import new_content

# reply language of the turn; Chinese / Japanese / English like the other per-language notes of the controller
NOTES = {
    "zh": "（你上一句话被用户打断了，还没说完。用户这次说了新的问题、要求或话题：不要接着说、也不要从头重说被打断的内容，"
          "直接回应用户现在说的，需要查就去查。）",
    "ja": "（さっきの返事はユーザーにさえぎられて途中で終わった。ユーザーは新しい質問・頼み・話題を出した。さえぎられた話の続きも"
          "言い直しもせず、今言われたことにそのまま答える。調べる必要があれば調べる。）",
    "en": "(The user cut off your last reply and now brings up a new question, request or topic: do not go on with the "
          "cut-off reply or say it again; respond to what they say now, and look it up if it needs looking up.)",
}


def note_for(language: str | None) -> str:
    return NOTES.get(language or "ja", NOTES["ja"])


def apply(req: dict[str, Any], transcript: str | None) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """(request, info). Without the field: (req, None), unchanged. With it: info {applied, content}; the note is
    appended to the reminder only when ``applied``."""
    cs = req.get("cut_switch")
    if not isinstance(cs, dict):
        return req, None
    words = " ".join(x for x in (str(cs.get("pending") or "").strip(), (transcript or "").strip()) if x)
    content = new_content(words) if (transcript or "").strip() else None
    if not content or not cs.get("note"):
        return req, {"applied": False, "content": content}
    reminder = "\n".join(x for x in ((req.get("reminder") or "").strip(), str(cs["note"])) if x)
    return dict(req, reminder=reminder), {"applied": True, "content": content}
