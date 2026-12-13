"""Controller side of earfix (controller.earfix; internal architecture).

The earfix worker itself runs in its own environment (envs/earfix); the cascade brain worker calls its ``fix``
op with the request block built here, and the controller fires ``learn`` after each reply. Nothing here runs
unless ``controller.earfix.enabled`` is true, so with the block absent the controller behaves exactly as before.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

log = logging.getLogger("earfix_link")


@dataclass
class EarfixLinkConfig:
    enabled: bool = False
    socket: str = ""                 # the earfix worker's UDS path
    timeout_ms: float = 200.0        # hard budget of one fix call inside the brain worker
    persona: str = ""                # persona id when the session has not chosen one (desk: the catalogue default)
    context_turns: int = 4           # recent user / assistant lines sent with fix (the judge's context)
    learn: bool = True               # background ``learn`` when the session is idle (never awaited by a turn)
    learn_idle_s: float = 5.0        # ... after this long with nobody speaking and no reply in progress
    learn_turns: int = 6
    learn_lookups: bool = True       # include announced lookup results (notification items) in learn's turns
    learn_timeout_s: float = 60.0
    late_fix_timeout_ms: float = 1000.0   # background fix of a transcript the cancelled reply did not return
    # an English-like transcript (asr/text.py latin_dominant: no kana / CJK / Hangul, Latin letters at least half)
    # is not sent to the worker: no fix in the brain worker (the request block carries skip_latin), no late fix, no
    # learn for that turn. The tables are Japanese / Chinese spellings; on English the reading match paired common
    # phrases with names (「Can you」 -> 甘雨) on 71 % of the turns of FDB v1 turn-taking and rewrote 1 turn in 1,061
    # while every candidate cost a judge call (median 153 ms). False = as before.
    skip_latin: bool = False
    # the earfix worker's own settings (earfix/service.py ServiceConfig); launch.sh writes them to its config file
    worker: dict | None = None

    @classmethod
    def from_mapping(cls, m: dict[str, Any] | None) -> EarfixLinkConfig:
        m = dict(m or {})
        unknown = set(m) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown controller.earfix keys: {sorted(unknown)}")
        return cls(**m)


def _text_of(item: Any) -> str:
    if item.role == "user":
        return getattr(item, "text_for_model", None) or item.text
    if item.role == "notification":
        env = (item.data or {}).get("envelope")
        return str(env)[:400] if env else ""
    return item.text


_DETACHED: set[asyncio.Task[Any]] = set()    # learns started at session close (outlive the session's link)


class EarfixLink:
    """Per session. ``learn`` scheduling: a user turn's reply marks the turn pending (``mark_turn``); a watcher
    starts ``learn`` once the session has been idle (``idle()``) for ``learn_idle_s``; at most one learn runs per
    session and each user turn triggers at most one; any activity (``on_activity``: the user starts speaking, a
    reply starts) stops the watcher and cancels a running learn, which cancels it on the worker as well (the
    model request is closed). ``close`` runs one last learn for a pending turn, detached from the session."""

    def __init__(self, cfg: EarfixLinkConfig, *, idle: Any = None, history: Any = None, ids: Any = None):
        self.cfg = cfg
        self._client = None
        self._tasks: set[asyncio.Task[Any]] = set()
        self.idle = idle or (lambda: True)                   # () -> bool
        self.history = history or (lambda: [])               # () -> list[HistoryItem]
        self.ids = ids or (lambda: (None, None, ""))         # () -> (persona, user, session)
        self._pending: str | None = None                     # user turn whose learn has not started
        self._learned: set[str] = set()
        self._watch: asyncio.Task[Any] | None = None
        self._running: asyncio.Task[Any] | None = None
        self.started = 0                                     # learns started (tests / diagnostics)
        self.cancelled = 0

    def client(self):
        if self._client is None:
            from alicization.earfix.client import EarfixClient
            self._client = EarfixClient(self.cfg.socket)
        return self._client

    def request_block(self, *, persona: str | None, user: str | None, session: str, history: list[Any],
                      exclude_turn: str | None = None) -> dict[str, Any]:
        """The ``earfix`` field of a respond request (the brain worker passes it on to the worker's ``fix``)."""
        lines = [h for h in history if h.role in ("user", "assistant") and h.text and h.turn_id != exclude_turn
                 and h.status != "unclear"]
        ctx = [{"role": h.role, "text": _text_of(h)} for h in lines[-self.cfg.context_turns:]]
        prev = next((h.text for h in reversed(lines) if h.role == "assistant"), "")
        blk: dict[str, Any] = {"socket": self.cfg.socket, "timeout_ms": self.cfg.timeout_ms, "session": session,
                               "context": ctx, "prev": prev}
        if persona or self.cfg.persona:
            blk["persona"] = persona or self.cfg.persona
        if user:
            blk["user"] = user
        if self.cfg.skip_latin:
            blk["skip_latin"] = True
        return blk

    def skips(self, text: str | None) -> bool:
        """``skip_latin`` is on and ``text`` is English-like: no fix / learn for it."""
        if not self.cfg.skip_latin:
            return False
        from alicization.asr.text import latin_dominant
        return latin_dominant(text)

    def fix_later(self, turn_id: str, text: str, fields: dict[str, Any], apply: Any) -> asyncio.Task[Any] | None:
        """Background ``fix`` of a transcript that no reply worker fixed; ``apply(turn_id, raw, fixed)`` on a
        rewrite. Failures are dropped (the history keeps the transcript as heard)."""
        client = self.client()

        async def run() -> None:
            r = await client.fix(self.cfg.late_fix_timeout_ms / 1000.0, text=text, **fields)
            if r.get("action") == "rewrite" and r.get("text") and r["text"] != text:
                apply(turn_id, text, r["text"])
            elif r.get("error"):
                log.info("earfix late fix: %s", r["error"])

        try:
            t = asyncio.get_running_loop().create_task(run())
        except RuntimeError:
            return None
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)
        return t

    # ------------------------------------------------------------------ idle-time learn
    def mark_turn(self, turn_id: str) -> None:
        """A cascade reply to user turn ``turn_id`` finished its text: learn once the session is idle."""
        if not self.cfg.learn or turn_id in self._learned:
            return
        self._pending = turn_id
        self._start_watch()

    def on_activity(self) -> None:
        """The user started speaking or a reply started: no learn now; a running one is cancelled."""
        if self._watch is not None and not self._watch.done():
            self._watch.cancel()
        self._watch = None
        if self._running is not None and not self._running.done():
            self._running.cancel()
            self.cancelled += 1

    def _turn_skipped(self, turn_id: str) -> bool:
        """skip_latin: the user turn ``turn_id`` was English-like (its learn is not run)."""
        if not self.cfg.skip_latin:
            return False
        heard = next((h.text for h in reversed(self.history() or [])
                      if h.role == "user" and h.turn_id == turn_id), None)
        return heard is not None and self.skips(heard)

    def _start_watch(self) -> None:
        if self._watch is not None and not self._watch.done():
            return
        try:
            self._watch = asyncio.get_running_loop().create_task(self._watch_idle())
        except RuntimeError:
            self._watch = None

    async def _watch_idle(self) -> None:
        since: float | None = None
        loop = asyncio.get_running_loop()
        while self._pending is not None:
            if self.idle():
                since = loop.time() if since is None else since
                if loop.time() - since >= self.cfg.learn_idle_s:
                    break
            else:
                since = None
            await asyncio.sleep(min(0.2, max(0.02, self.cfg.learn_idle_s / 10)))
        tid = self._pending
        if tid is None or (self._running is not None and not self._running.done()):
            return
        self._pending = None
        self._learned.add(tid)
        if self._turn_skipped(tid):
            return
        persona, user, session = self.ids()
        self._running = self.learn_later(persona=persona, user=user, session=session, history=self.history())
        if self._running is not None:
            self.started += 1

    def learn_later(self, *, persona: str | None, user: str | None, session: str, history: list[Any],
                    reply_text: str = "", detached: bool = False) -> asyncio.Task[Any] | None:
        """Background ``learn`` on the recent turns; returns at once (the task is kept until it ends)."""
        if not self.cfg.learn:
            return None
        roles = ("user", "assistant", "notification") if self.cfg.learn_lookups else ("user", "assistant")
        items = [h for h in history if h.role in roles and h.status != "unclear"
                 and not (h.role == "user" and self.skips(h.text))]      # skip_latin: English turns stay out
        turns = [{"role": "lookup" if h.role == "notification" else h.role, "text": _text_of(h)} for h in items]
        turns = [t for t in turns if t["text"]][-self.cfg.learn_turns:]
        if reply_text and not (turns and turns[-1]["role"] == "assistant" and turns[-1]["text"] == reply_text):
            turns.append({"role": "assistant", "text": reply_text})
        if not any(t["role"] == "user" for t in turns):
            return None
        fields: dict[str, Any] = {"turns": turns, "session": session}
        if persona or self.cfg.persona:
            fields["persona"] = persona or self.cfg.persona
        if user:
            fields["user"] = user

        client = self.client()

        async def run() -> None:
            r = await client.call("learn", self.cfg.learn_timeout_s, **fields)
            if r.get("error"):
                log.info("earfix learn: %s", r["error"])
            if detached:
                client.close()

        try:
            t = asyncio.get_running_loop().create_task(run())
        except RuntimeError:
            return None
        bag = _DETACHED if detached else self._tasks
        bag.add(t)
        t.add_done_callback(bag.discard)
        return t

    def close(self) -> None:
        """Session end: stop the watcher, keep a running learn, and learn a pending turn once more (detached)."""
        if self._watch is not None and not self._watch.done():
            self._watch.cancel()
        tid, self._pending = self._pending, None
        running = self._running is not None and not self._running.done()
        if (tid is not None and tid not in self._learned and not running and self.cfg.learn
                and not self._turn_skipped(tid)):
            self._learned.add(tid)
            persona, user, session = self.ids()
            if self.learn_later(persona=persona, user=user, session=session, history=self.history(),
                                detached=True) is not None:
                self.started += 1
                self._client = None          # the detached learn closes its client when done
                return
        if running:
            # let the running learn finish on its own; it holds the client
            self._tasks.discard(self._running)
            _DETACHED.add(self._running)
            self._running.add_done_callback(_DETACHED.discard)
            self._client = None
            return
        if self._client is not None:
            self._client.close()
