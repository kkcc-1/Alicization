"""``controller.repair`` (internal architecture). Unknown keys raise; the block absent (or ``enabled: false``) = the
behaviour without it, byte for byte.

  enabled            false
  hold_ms            300     the brain's first output waits at most this long after the turn's words for the verdict
  repair_timeout_ms  150     the earfix worker's ``repair`` op (deterministic parse / resolution)
  pending_ttl_s      180     a pending request older than this is dropped
  pending_max_turns  3       ... or after this many later user turns that were not corrections
  judge              {enabled: false, endpoint: {...}, threshold: .5, timeout_ms: 600}
                     a single-token "is this a correction?" for forms without an explicit pattern (a name alone, the
                     request said again) whose resolution changed something; the local Qwen3.8 by default.
                     prompt: candidate (r6) = the judge is shown what the request would become (or the confirmation /
                     the question) and few-shot hard cases; plain = the 5d prompt without the candidate
  redo_dedupe        true    the re-issued lookup is not answered by web_search.dedupe_s
  copy_check         true    the redo's first clause opening like her previous reply (「『X』の字を使う…ですね」) is
                             generated once more
  learn              true    the corrected word goes into the session / user layers of the earfix worker
  ask                false   first hearing of a name that reads like two real places (zh 武藏小山 = 武蔵小山 / 武蔵小杉):
                             the brain is told to ask which one (earfix worker ``ambiguous: true`` must be on)
  escalate           {enabled: false, llm: {preset: deepseek-flash, extra_body: thinking on}, timeout_s: 6, then: null}
                     a recognised correction the resolver could not resolve: the corrected words and the request
                     (nothing else) go to DeepSeek. llm.max_tokens is the output limit (800 when not given; thinking
                     tokens count). then: {llm, timeout_s} = a second call when the first gives nothing usable
                     (repair/escalate.py lists the three settings that were measured). no_candidate: false keeps
                     the tier away from the "nothing to resolve it by" turns (see no_candidate below)
  no_candidate       pass    a correction that names what is wrong but gives nothing to resolve it by (「不是正宗，是
                             正宗」 for 伊达正宗: no lexicon word of that sound). The upgrade tier takes it first when
                             it is on (escalate.no_candidate, default true; no answer -> the brain gets the request
                             and the user's words, like any correction the tier could not resolve). The tier off:
                             pass = not taken over, the brain answers the turn as it is; brain = taken over, the
                             model is told what is being corrected and to use the best-known writing; ask = she asks
                             which character (a turn without tools). RepairHint dev, 36 such turns (18 sentences
                             x 2 seeds), right word / redone: ask 11% / 0%, brain 11% / 8%, pass 17% / 14%; the tier
                             (T2) first: then ask 28% / 22%, then brain 28% / 28%, then the request and the words
                             (pass) 25% / 25%; the tier adds about 1.1 s (p90 1.3 s) on these turns
  neutral_dedupe_note true   the not-found note of a de-duplicated web_search states the fact only (no
                             「同じ検索はくり返さない」, which kept the model from searching again after a correction)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

JUDGE_DEFAULTS: dict[str, Any] = {"enabled": False, "endpoint": None, "threshold": 0.5, "timeout_ms": 600.0,
                                  "prompt": "candidate"}
ESCALATE_DEFAULTS: dict[str, Any] = {"enabled": False, "llm": None, "timeout_s": 6.0, "then": None, "no_candidate": True}
ESCALATE_THEN_KEYS = {"llm", "timeout_s"}
DEFAULT_ESCALATE_LLM = {"preset": "deepseek-flash", "extra_body": {"thinking": {"type": "enabled"}}}


@dataclass
class RepairConfig:
    enabled: bool = False
    hold_ms: float = 300.0
    repair_timeout_ms: float = 150.0
    pending_ttl_s: float = 180.0
    pending_max_turns: int = 3
    judge: dict[str, Any] = field(default_factory=lambda: dict(JUDGE_DEFAULTS))
    redo_dedupe: bool = True
    copy_check: bool = True
    learn: bool = True
    ask: bool = False
    escalate: dict[str, Any] = field(default_factory=lambda: dict(ESCALATE_DEFAULTS))
    neutral_dedupe_note: bool = True
    no_candidate: str = "pass"
    # (5c) after a homophone-family swap her first words name the writing she took and how to tell it apart
    # (「武藏小山，山峰的山，对吧——」); off by default
    announce_family: bool = False

    @classmethod
    def from_mapping(cls, m: dict[str, Any] | None) -> "RepairConfig":
        m = dict(m or {})
        unknown = set(m) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown controller.repair keys: {sorted(unknown)}")
        j = dict(m.pop("judge", None) or {})
        bad = set(j) - set(JUDGE_DEFAULTS)
        if bad:
            raise ValueError(f"unknown controller.repair.judge keys: {sorted(bad)}")
        e = dict(m.pop("escalate", None) or {})
        bad = set(e) - set(ESCALATE_DEFAULTS)
        if bad:
            raise ValueError(f"unknown controller.repair.escalate keys: {sorted(bad)}")
        t = e.get("then")
        if t is not None and (not isinstance(t, dict) or set(t) - ESCALATE_THEN_KEYS):
            raise ValueError("controller.repair.escalate.then: a mapping with llm and timeout_s")
        c = cls(**m)
        c.judge = {**JUDGE_DEFAULTS, **j}
        c.escalate = {**ESCALATE_DEFAULTS, **e}
        if c.judge["enabled"] and not c.judge.get("endpoint"):
            raise ValueError("controller.repair.judge needs an endpoint")
        if c.judge.get("prompt") not in ("candidate", "plain"):
            raise ValueError("controller.repair.judge.prompt: candidate | plain")
        if c.no_candidate not in ("pass", "brain", "ask"):
            raise ValueError("controller.repair.no_candidate: pass | brain | ask")
        if c.hold_ms < 0 or c.repair_timeout_ms <= 0 or c.pending_ttl_s <= 0:
            raise ValueError("controller.repair: hold_ms >= 0, repair_timeout_ms > 0, pending_ttl_s > 0")
        return c
