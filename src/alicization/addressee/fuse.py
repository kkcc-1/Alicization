"""Fusion rule of the addressee gate (./deploy revisions 3 and 4; parameters
configs/addressee/params-v2.json).

Inputs: the speaker match (main | known | uncertain | other | unknown), P(addressed to her) from the content judge (None = no
verdict), whether the judge ran out of time, whether the turn has words, whether she has said anything yet in this
session (her previous line), and how many times "say it again" (repeat.py) fired in this session.

Rules (``rule`` names are what the regression counts):
- multi_party: the speaker rule is off; every voice is judged like the main speaker.
- another voice (``other``): not addressed (``speaker_other``) unless P(addressed) >= ``other_respond_p`` (.995):
  answered and the voice registered as a further speaker (``speaker_other_but_addressed``). No verdict from the
  judge (timed out / failed) -> not addressed either (``speaker_other``): the voice already says "someone else"
  and only a sure content verdict may overrule it (``other_timeout_pass: true`` restores the earlier answer,
  ``timeout_pass``). No words -> not addressed.
- a voice in the uncertain band (speaker.calibrate: just below the session threshold): answered when P(addressed)
  >= ``uncertain_respond_p`` (``speaker_uncertain_pass``), else not (``speaker_uncertain``); no words -> not
  addressed; no verdict from the judge -> answered (``timeout_pass``): the voice alone does not say "someone else",
  and the turn may be the user's own interruption.
- a voice that is not the profile's but clearly louder than the main speaker (``louder``, speaker.louder_db):
  the voice rule does not apply, the content rule decides as for the main speaker (``speaker_louder_pass`` when
  answered).
- main / registered / unknown voice: not addressed only when P(addressed) < the strict threshold
  (``content_not_addressed``): ``strict_p`` (balanced preset), after the first "say it again" ``strict_p_after_resay``
  (conservative), after the second never (content cannot ignore any more in this session).
  ``require_her_prev``: before she has said anything in the session the content judge may not ignore
  (``first_turn_pass``).
  ``strict_p_idle_main`` (None = off): while she is silent (not speaking, nothing held) a main / registered voice
  is held to this lower line (``idle_main_pass`` when only it lets the turn in): there no resume can make up for a
  wrong "not to her" (dialogue bench 2026-11-16: 「名前はポチっていうんだ。」 P .0097 was dropped, and the dog's
  name with it). ``clarify_pass``: her previous line asked the user to say it again / which one / whether X
  (``asks_clarification``, or a pending correction question): the main / registered / unknown voice is not
  ignored on content (``clarify_pass``).
- otherwise ``pass`` (``timeout_pass`` when the verdict did not come in time)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# her line asks the user to say it again / to pick one / to confirm (ja / zh / en); used with clarify_pass
_CLARIFY = re.compile(
    r"もう一度|もう一回|もういちど|聞き取れ|聞こえ(?:なかった|ません|づら)|聞き逃|どちらの[^。！？]{0,12}(?:ですか|でしょうか)"
    r"|どちら(?:ですか|でしょうか|のこと)|どれ(?:のこと|ですか|でしょうか)|ということ(?:ですか|でしょうか)"
    r"|って(?:こと|意味)(?:ですか|でしょうか|？)|でよろしい(?:ですか|でしょうか)|で合って"
    r"|再说一[遍次]|再讲一[遍次]|没听清|没听到|听不清|是哪一[个位]|是哪个|指的是哪|你说的是|你是说|是指|确认一下"
    r"|say (?:that|it) again|didn'?t (?:catch|hear)|which one|do you mean|did you mean|pardon", re.I)


def asks_clarification(text: str | None) -> bool:
    """Her line asks the user to repeat / choose / confirm (only its last sentence counts: a reply that answers and
    then adds an aside is not a clarification request)."""
    if not text:
        return False
    t = text.strip().rstrip("…")
    parts = [x for x in re.split(r"(?<=[。！？!?\.])", t) if x.strip()]
    tail = "".join(parts[-2:]) if parts else t
    return bool(_CLARIFY.search(tail))


@dataclass
class Thresholds:
    strict_p: float = 0.01243            # balanced: P(addressed) below this -> not addressed
    strict_p_after_resay: float = 0.00522  # conservative, after one "say it again" in the session
    resay_disable_after: int = 2         # this many "say it again" in the session: content no longer ignores
    other_respond_p: float = 0.995       # another voice is answered only at or above this P(addressed)
    # another voice and no content verdict (the judge timed out / failed): True (code default = earlier behaviour) =
    # answered, rule timeout_pass; False (desk) = not addressed, rule speaker_other (regression 2026-11-16: 4
    # background voices of DuplexAddr D were answered through timeout_pass)
    other_timeout_pass: bool = True
    # a voice in the uncertain band (speaker.calibrate) is answered at or above this P(addressed): far above the main
    # speaker's bar (strict_p), just below another voice's (other_respond_p). Replay of the 2026-11-16 regression: at
    # .9 real third parties who say something that sounds like a request get through (HumDial third party after:
    # 125 of 146 sessions not answered, 129 at .99), for one more main-speaker turn lost (dialogue bench 0 -> 1 of 240)
    uncertain_respond_p: float = 0.99
    # she is silent and the voice is the main / a registered speaker: P(addressed) below this -> not addressed
    # (None = strict_p as for any turn; desk: half the lowest P of any turn known to be said to her in the dev and
    # regression records, internal architecture)
    strict_p_idle_main: float | None = None
    # her previous line asked the user to say it again / which one / whether X: the content rule does not ignore
    clarify_pass: bool = False
    # she is silent and the voice is in the uncertain band: answered at or above this (None = uncertain_respond_p).
    # Off in desk: the dialogue bench lost 「去公园野餐怎么样？」 (P .755) / 「さらに二を引くと？」 (.967) to the band; .7 would
    # also answer 5 DuplexAddr F background voices in the dev + regression records (internal architecture)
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
        """The strict threshold in force after ``resays`` "say it again" events; None = content cannot ignore."""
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
