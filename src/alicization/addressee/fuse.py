"""Fusion rule of the addressee gate.

Inputs: speaker match (main | known | uncertain | other | unknown), P(addressed) from the content judge
(None = no verdict), whether the judge timed out, whether the turn contains words, whether the assistant has
spoken yet in the session, and how many repeat-to-accept ("say it again") events fired in this session.

Rules (``rule`` names are recorded in session traces):
- multi_party: speaker filtering is off; every voice is judged like the main speaker.
- another voice (``other``): not addressed (``speaker_other``) unless P(addressed) >= ``other_respond_p`` (.995),
  in which case it is answered and registered as an additional speaker (``speaker_other_but_addressed``).
  No judge verdict -> not addressed (``speaker_other``) unless ``other_timeout_pass`` is True.
- uncertain band (``uncertain``): answered when P(addressed) >= ``uncertain_respond_p``
  (``speaker_uncertain_pass``); no words -> not addressed; no judge verdict -> answered (``timeout_pass``).
- louder voice (``louder``): speaker rule bypassed; content rule decides as for main speaker.
- main / registered / unknown voice: ignored only when P(addressed) < strict threshold
  (``content_not_addressed``). ``require_her_prev`` exempts the first turn (``first_turn_pass``).
  ``strict_p_idle_main`` optionally lowers the threshold while the assistant is idle (``idle_main_pass``).
  ``clarify_pass`` exempts turns immediately following an assistant clarification prompt.
- otherwise ``pass`` (or ``timeout_pass`` when the judge timed out)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from alicization.turn.lexicon import multilingual_lexicon

_CLARIFY = re.compile(multilingual_lexicon("addressee_fuse")["clarification_pattern"], re.I)
_SENT_SPLIT = re.compile(r"(?<=[\u3002\uff01\uff1f!?.])")


def asks_clarification(text: str | None) -> bool:
    """True when the assistant's final sentence asks the user to repeat, choose, or confirm."""
    if not text:
        return False
    t = text.strip().rstrip("\u2026")
    parts = [x for x in _SENT_SPLIT.split(t) if x.strip()]
    tail = "".join(parts[-2:]) if parts else t
    return bool(_CLARIFY.search(tail))


@dataclass
class Thresholds:
    strict_p: float = 0.01243              # balanced: P(addressed) below this -> not addressed
    strict_p_after_resay: float = 0.00522  # conservative, after one repeat-to-accept event in the session
    resay_disable_after: int = 2           # after this many repeats, content judge no longer ignores
    other_respond_p: float = 0.995         # another voice is answered only at or above this P(addressed)
    other_timeout_pass: bool = True        # True: pass on timeout for other voice; False: reject as speaker_other
    uncertain_respond_p: float = 0.99      # uncertain-band voice threshold
    strict_p_idle_main: float | None = None
    clarify_pass: bool = False
    uncertain_respond_p_idle: float | None = None

    @classmethod
    def from_mapping(cls, m: dict[str, Any] | None) -> "Thresholds":
        m = dict(m or {})
        unknown = set(m) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown addressee.thresholds keys: {sorted(unknown)}")
        conv = {"resay_disable_after": int, "other_timeout_pass": bool, "clarify_pass": bool,
                "strict_p_idle_main": lambda v: None if v is None else float(v),
                "uncertain_respond_p_idle": lambda v: None if v is None else float(v)}
        return cls(**{k: conv.get(k, float)(v) for k, v in m.items()})

    def strict(self, resays: int) -> float | None:
        """The strict threshold in force after ``resays`` repeat events; None disables content rejection."""
        if resays >= self.resay_disable_after:
            return None
        return self.strict_p_after_resay if resays >= 1 else self.strict_p


def decide(speaker: str, p_addr: float | None, *, has_words: bool, judge_timed_out: bool, multi_party: bool,
           th: Thresholds, resays: int = 0, her_prev: bool = True, require_her_prev: bool = True,
           idle: bool = False, clarify: bool = False) -> tuple[bool, str, bool]:
    """(addressed, rule, register_other)."""
    if multi_party:
        speaker = "unknown"
    if speaker == "other":
        if not has_words:
            return False, "speaker_other", False
        if p_addr is None:
            return (True, "timeout_pass", False) if th.other_timeout_pass else (False, "speaker_other", False)
        if p_addr >= th.other_respond_p:
            return True, "speaker_other_but_addressed", True
        return False, "speaker_other", False
    if speaker == "uncertain":
        if not has_words:
            return False, "speaker_uncertain", False
        if p_addr is None:
            return True, "timeout_pass", False
        bar = th.uncertain_respond_p
        if idle and th.uncertain_respond_p_idle is not None:
            bar = min(bar, th.uncertain_respond_p_idle)
        if p_addr >= bar:
            return True, "speaker_uncertain_pass", False
        return False, "speaker_uncertain", False
    ok = "speaker_louder_pass" if speaker == "louder" else "pass"
    if p_addr is None:
        return True, ("timeout_pass" if judge_timed_out else ok), False
    strict = th.strict(resays)
    if strict is None or p_addr >= strict:
        return True, ok, False
    if require_her_prev and not her_prev:
        return True, "first_turn_pass", False
    if th.clarify_pass and clarify and speaker in ("main", "known", "unknown"):
        return True, "clarify_pass", False
    if idle and speaker in ("main", "known") and th.strict_p_idle_main is not None and p_addr >= th.strict_p_idle_main:
        return True, "idle_main_pass", False
    return False, "content_not_addressed", False
