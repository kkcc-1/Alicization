"""Second opinion for ``think`` (``controller.harness.reason.escalate``; internal architecture "升级层").

The arms experiment's policy P2 (reports/arms-report.md 2e): the local solver runs twice at the same time - the
ordinary pass (temperature 0) and a second pass with ``second_temperature`` / ``second_seed`` (0.7 / 7 there). Same
answer: it is used, nothing leaves the machine. Different answers: the question goes to ``llm`` (default
``deepseek-flash``, thinking off) with the same solver prompt and no tools, within ``timeout_s``; when that fails or
times out, the first local answer is used. What is sent out: only this question as the solver sees it (the user's
words, the last ``history_turns`` turns of the conversation, the clock line when ``reason.clock`` is on).

Off by default .

Config ``controller.harness.reason.escalate`` (unknown keys raise):

  enabled             false
  llm                 deepseek-flash   LLMConfig mapping or preset name
  timeout_s           6.0              the escalation request's own limit (added to the tool's time budget)
  max_tokens          1000
  second_temperature  0.7              the second local pass
  second_seed         7
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from alicization.harness.llm import LLMConfig

ESCALATE_DEFAULTS: dict[str, Any] = {"enabled": False, "llm": "deepseek-flash", "timeout_s": 6.0, "max_tokens": 1000,
                                     "second_temperature": 0.7, "second_seed": 7}


@dataclass
class EscalateConfig:
    enabled: bool = False
    llm: LLMConfig | None = None
    timeout_s: float = 6.0
    max_tokens: int = 1000
    second_temperature: float = 0.7
    second_seed: int | None = 7

    @classmethod
    def from_mapping(cls, d: dict[str, Any] | None) -> "EscalateConfig":
        raw = dict(d or {})
        unknown = sorted(set(raw) - set(ESCALATE_DEFAULTS))
        if unknown:
            raise ValueError(f"unknown controller.harness.reason.escalate keys: {unknown}")
        c = {**ESCALATE_DEFAULTS, **raw}
        if float(c["timeout_s"]) <= 0 or int(c["max_tokens"]) < 50:
            raise ValueError("reason.escalate: timeout_s > 0 and max_tokens >= 50")
        llm = None
        if c["enabled"]:
            llm = c["llm"] if isinstance(c["llm"], LLMConfig) else LLMConfig.from_dict(c["llm"])
        return cls(enabled=bool(c["enabled"]), llm=llm, timeout_s=float(c["timeout_s"]),
                   max_tokens=int(c["max_tokens"]), second_temperature=float(c["second_temperature"]),
                   second_seed=None if c["second_seed"] is None else int(c["second_seed"]))

    def second_sampling(self) -> dict[str, Any]:
        s: dict[str, Any] = {"temperature": self.second_temperature}
        if self.second_seed is not None:
            s["seed"] = self.second_seed
        return s


_WORDS = re.compile(r"\w+", re.UNICODE)


def same_answer(a: str, b: str) -> bool:
    """Two ``Answer:`` lines say the same thing: their words (lower-cased, punctuation dropped) are equal, or one
    is the other with more words after it ("Yes" / "Yes, Millie tells the truth."; dev en-864 escalated for this).
    "8" and "80" differ (whole words only)."""
    wa, wb = _WORDS.findall((a or "").lower()), _WORDS.findall((b or "").lower())
    if not wa or not wb:
        return False
    n = min(len(wa), len(wb))
    return wa[:n] == wb[:n]
