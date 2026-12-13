"""The pending request (controller.repair): the user's last request that led to a lookup / a tool call / an answer
she could not give, kept outside the history window (the window of 12 items pushed it out in the diagnosed
conversation, f8703d9e0882), so a correction several turns later still has something to correct."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

LOOKUP_TOOLS = frozenset({"web_search", "get_weather", "handoff", "think", "memory_search", "recall"})


@dataclass
class Pending:
    turn_id: str
    raw: str                         # the transcript as heard
    text: str                        # what the model read (earfix-recovered, or a previous correction)
    lang: str = "ja"
    queries: list[str] = field(default_factory=list)   # web_search queries / tool arguments it led to
    tools: list[str] = field(default_factory=list)
    status: str = "open"             # open | answered | not_found | corrected
    created: float = 0.0
    updated: float = 0.0
    later_turns: int = 0             # user turns since, that were not corrections
    ask: list[dict[str, Any]] = field(default_factory=list)   # earfix ``ambiguous``: she was told to ask which one
    corrections: list[dict[str, str]] = field(default_factory=list)
    settled: list[str] = field(default_factory=list)    # words the user corrected to or confirmed (newest last)
    fresh_turn: str = ""             # the user turn of the last correction, and the word it put into the request
    fresh_word: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"turn_id": self.turn_id, "raw": self.raw, "text": self.text, "lang": self.lang,
                "queries": list(self.queries), "tools": list(self.tools), "status": self.status,
                "later_turns": self.later_turns, "ask": bool(self.ask), "corrections": list(self.corrections)}


class PendingStore:
    """At most one pending request per session (the newest)."""

    def __init__(self, ttl_s: float = 180.0, max_turns: int = 3, clock: Callable[[], float] = time.monotonic):
        self.ttl_s, self.max_turns, self.clock = ttl_s, max_turns, clock
        self.cur: Pending | None = None

    def get(self) -> Pending | None:
        p = self.cur
        if p is None:
            return None
        if self.clock() - p.updated > self.ttl_s or p.later_turns >= self.max_turns:
            self.cur = None
            return None
        return p

    def record(self, *, turn_id: str, raw: str, text: str, lang: str, tools: list[str], queries: list[str],
               ask: list[dict[str, Any]] | None = None) -> Pending:
        now = self.clock()
        self.cur = Pending(turn_id=turn_id, raw=raw, text=text or raw, lang=lang, queries=list(queries),
                           tools=list(tools), created=now, updated=now, ask=list(ask or []))
        return self.cur

    def note_turn(self, turn_id: str) -> None:
        """A later user turn that was not a correction (and started no request of its own)."""
        p = self.cur
        if p is not None and p.turn_id != turn_id:
            p.later_turns += 1

    def _is(self, expect: Pending | None) -> Pending | None:
        """The current pending request, when it is ``expect`` (or no ``expect`` is given); else None: a late call
        about an older request never writes into the newer one (fifth round)."""
        p = self.cur
        if p is None or (expect is not None and p is not expect):
            return None
        return p

    def corrected(self, old: str, new: str, fixed: str, turn_id: str = "", expect: Pending | None = None) -> None:
        p = self._is(expect)
        if p is None:
            return
        p.corrections.append({"old": old, "new": new})
        p.fresh_turn, p.fresh_word = turn_id, new
        p.settled = [w for w in p.settled if w != old]
        if new and new not in p.settled:
            p.settled.append(new)
        p.text = fixed
        p.status = "corrected"
        p.ask = []
        p.later_turns = 0
        p.updated = self.clock()

    def touch(self, settled: str = "", expect: Pending | None = None) -> None:
        """The user confirmed the request (``settled``: the confirmed word) or was asked about it: it stays pending
        from now."""
        p = self._is(expect)
        if p is not None:
            p.later_turns = 0
            p.updated = self.clock()
            if settled and settled not in p.settled:
                p.settled.append(settled)

    def set_status(self, status: str) -> None:
        if self.cur is not None:
            self.cur.status = status
            self.cur.updated = self.clock()

    def clear(self) -> None:
        self.cur = None
