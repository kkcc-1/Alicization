"""Session notes (V21): what the user said earlier in THIS conversation, kept in memory only.

The model's history holds the last ``window_items`` turns. Each time ``every`` more user turns have scrolled out of
that window, the stretch that left it (and was not read yet; at most ``memory.consolidate.max_turns`` lines per
pass) is sent to the memory's consolidation model (``memory.consolidate.llm`` through ``MemoryStore.bg_chat``, kind
``notes``: a background call that yields to the foreground calls of the same API host) with the prompt of arm F of
the MemZH runs (``consolidate.SYSTEM_PROMPT_F1``). Its proposals are checked by the same ``Applier`` as the
session-end consolidation and applied to an in-memory copy (``:memory:`` SQLite) of the user's active long-term
items, read once, read-only, at the first pass. What changed there becomes the notes, rendered as a section of the
preloaded memory block (``MemoryBlock.notes``, before its rule line):

* a new thing the user said (with USER evidence)                         -> one line
* every long-term item of the snapshot that is no longer current there    -> one PINNED line, whatever happened in
  between: 「更新：<its current text>」 or 「不再成立：<its text and date>」
* near-term items carry their date
* no free summary line (it has no USER evidence)

``max_chars``: plain lines are dropped first (the oldest first), pinned lines last (with a warning).

Simple rules instead of repairs (internal architecture):

* a retracted turn that a pass read (or that the pass in flight reads, or that a note sent to it cites): every
  note goes, the watermark goes back to 0, the generation moves on (the pass in flight is discarded), and the next
  chance rebuilds from the turns that were not retracted, chunk by chunk;
* the owner edits this user's memory on the desk page: the notes are off for the rest of this conversation;
* a persona switch: the pass in flight is discarded (the notes stay).

Invariants: nothing here writes the user's library on disk (the snapshot is a ``mode=ro`` connection); the
session-end consolidation is V20's; notes never leave this conversation; a killed process loses them and leaves
nothing to clean up; all state is read and written on the event loop thread (worker threads of the module's own
small executor only read the snapshot and make the model call, which is not sent once the pass was cancelled).

Config ``controller.harness.session_notes``: ``{enabled: false, every: 6, window_items: 12, max_chars: 1500,
retry_s: 30, per_turn: 0}``.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
import threading
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from datetime import date, datetime
from typing import Any, Callable

log = logging.getLogger("harness.session_notes")

SOURCE = "notes:"
WD = {"zh": "一二三四五六日", "ja": "月火水木金土日"}
LABELS = {
    "zh": {"updated": "更新：", "gone": "不再成立："},
    "ja": {"updated": "更新：", "gone": "もう当てはまらない："},
    "en": {"updated": "Updated: ", "gone": "No longer true: "},
}
HEADER = {   # text() only (diagnostics); the prompt uses persona.MEMORY_TEXT[lang]["notes"]
    "zh": "【这场对话里用户早些时候说过的事】", "ja": "【この会話で先ほどユーザーが話したこと】",
    "en": "[What the user said earlier in this conversation]",
}

# the notes' own small pool: the default executor also runs the TTS style rendering of every clause
EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="session-notes")
# the snapshots have a thread of their own: never queued behind model calls (a memory_save waits for its snapshot)
SNAP_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="session-notes-snap")


class NotSent(RuntimeError):
    """The pass was cancelled before its request went out."""


@dataclass
class NotesConfig:
    enabled: bool = False
    every: int = 6             # user turns that left the window since the last pass
    window_items: int = 12     # = controller.history_max_items: the turns the model still sees (approximately)
    max_chars: int = 1500      # rendered notes; plain lines go first, pinned lines last
    max_turn_chars: int = 300
    per_turn: int = 0          # >0: also put the that-many notes most related to the user's turn into its reminder
    retry_s: float = 30.0      # after a failed / skipped pass: try again this long after, even with no new turn
    resolve_weekdays: bool | None = None   # the notes' weekday fix; None = as memory.consolidate.resolve_weekdays

    @classmethod
    def from_mapping(cls, d: dict[str, Any] | None) -> "NotesConfig":
        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        bad = sorted(set(d) - known)
        if bad:
            raise ValueError(f"unknown controller.harness.session_notes keys: {bad}")
        c = cls(**d)
        if not isinstance(c.enabled, bool):
            raise ValueError("session_notes.enabled must be true or false")
        for k, lo in (("every", 1), ("window_items", 0), ("max_chars", 100), ("max_turn_chars", 20), ("per_turn", 0)):
            v = getattr(c, k)
            if isinstance(v, bool) or not isinstance(v, int) or v < lo:
                raise ValueError(f"session_notes.{k} must be an integer >= {lo}, got {v!r}")
        if c.resolve_weekdays is not None and not isinstance(c.resolve_weekdays, bool):
            raise ValueError("session_notes.resolve_weekdays must be true, false or unset")
        if isinstance(c.retry_s, bool) or not isinstance(c.retry_s, (int, float)) or not (0 < c.retry_s < 86400):
            raise ValueError(f"session_notes.retry_s must be a positive number of seconds, got {c.retry_s!r}")
        return c


def memory_library(user_id: str) -> Any:
    """A ``Library`` on ``:memory:`` (same schema, same Applier): never a file."""
    from alicization.harness.memory.db import Library
    lib = Library.__new__(Library)
    lib.path, lib.user_id = ":memory:", user_id
    lib.lock = threading.RLock()
    lib.conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
    lib.conn.row_factory = sqlite3.Row
    lib.version = 0
    lib._vec_cache = {}
    lib._migrate()
    return lib


def read_snapshot(path: str, today: date, grace_days: int, *,
                  default_upcoming_ttl_days: int | None = None,
                  default_ongoing_ttl_days: int | None = None,
                  tz: Any = None, persona_id: str | None = None,
                  persona_scoped: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(worker thread) the active facts and near-term items of a library file, through a read-only connection, in
    one read transaction; no file -> nothing. Never creates, migrates or switches the journal of anything."""
    if not os.path.exists(path):
        return [], []
    from alicization.harness.memory.consolidate import expire_cutoff
    # a served library: always a plain read-only connection (immutable=1 would skip the locks and could read a
    # page mid-checkpoint); it may create the -shm / -wal side files, never touches the data
    uri = "file:" + urllib.parse.quote(os.path.abspath(path)) + "?mode=ro"
    c = sqlite3.connect(uri, uri=True, timeout=5.0, isolation_level=None)
    try:
        c.row_factory = sqlite3.Row
        c.execute("BEGIN")
        facts = [dict(r) for r in c.execute("SELECT * FROM facts WHERE state='active' ORDER BY id")]
        near = [dict(r) for r in c.execute("SELECT * FROM near_items WHERE state='active' ORDER BY id")]
        contested: set[tuple[str, int]] = set()
        if c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_conflicts'").fetchone():
            for cr in c.execute("SELECT item_kind, item_a_id, item_b_id FROM memory_conflicts WHERE state='open'"):
                contested.add((str(cr["item_kind"]), int(cr["item_a_id"])))
                contested.add((str(cr["item_kind"]), int(cr["item_b_id"])))
        c.execute("COMMIT")
    finally:
        c.close()
    def _scope_ok(r: dict[str, Any]) -> bool:
        sc = r.get("scope") or "user"
        if sc == "persona":
            return bool(persona_scoped and persona_id and r.get("persona_id") == persona_id)
        return True
    facts = [r for r in facts if (r.get("tier") or "core") == "core" and _scope_ok(r) and ("fact", int(r["id"])) not in contested]
    near = [
        r for r in near
        if (r.get("tier") or "core") == "core" and _scope_ok(r) and ("near", int(r["id"])) not in contested
        and not expire_cutoff(
            r, today, grace_days,
            default_upcoming_ttl_days=default_upcoming_ttl_days,
            default_ongoing_ttl_days=default_ongoing_ttl_days,
            tz=tz,
)
    ]
    return facts, near


class SessionNotes:
    """One conversation's notes. ``store``: the user's ``MemoryStore`` (its config, its model and ``bg_chat``; its
    library is only ever read, read-only). ``session_id`` / ``user_id`` / ``now`` / ``name``: callables of the
    runtime. ``spawn``: the runtime's task spawner."""

    def __init__(self, cfg: NotesConfig, *, store: Any, session_id: Callable[[], str | None],
                 user_id: Callable[[], str], now: Callable[[], datetime], name: Callable[[], str | None],
                 spawn: Callable[[Any], asyncio.Task[Any]],
                 persona_entities: Callable[[], list[str]] | None = None,
                 persona_id: Callable[[], str | None] | None = None,
                 persona_scoped: bool = False):
        self.cfg, self.store = cfg, store
        self._sid, self._uid, self._now, self._name, self._spawn = session_id, user_id, now, name, spawn
        self._persona_entities = persona_entities
        self._persona_id = persona_id
        self._persona_scoped = bool(persona_scoped)
        self.items: list[dict[str, Any]] = []      # committed turns of this conversation (role, text, turn_id, ts)
        self.read_upto = 0                          # items before this index were read by a finished pass
        self.lib: Any = None                        # in-memory copy of the user's active items + this session's notes
        self.gen = 0                                # moves on whenever a pass in flight must be discarded
        self.disabled: str | None = None            # why the notes are off for the rest of the conversation
        self.task: asyncio.Task[Any] | None = None
        self.again = False
        self._inflight: dict[str, Any] = {}         # gen, items (ids), cited (item ids the notes sent to it cite)
        self._cancel: threading.Event | None = None
        self._retry: Any = None
        self._not_before = 0.0                      # loop time before which no pass starts (after a failure)
        self._catch_up = 0                          # after a reset: read again up to here without the `every` bar
        self._snap: Any = None                      # the long-term items as the conversation began (a future)
        self._next = 1
        self.version = 0
        # called on the event loop whenever ``version`` moves (the runtime's prompt_rev; prefix prime). None = nothing
        self.on_change: Callable[[], None] | None = None
        self.passes: list[dict[str, Any]] = []      # reports (diagnostics; no text)
        self.closed = False

    # ------------------------------------------------------------------ input (event loop)
    def on_item(self, role: str, text: str, turn_id: str | None) -> None:
        if self.closed or role not in ("user", "assistant") or not text:
            return
        if self._snap is None:
            self._take_snapshot()                   # at the first committed turn: before any tool of this session
        pid = self._persona_id() if self._persona_id is not None else None
        self.items.append({"id": self._next, "role": role, "text": text, "turn_id": turn_id,
                           "ts": self._now().timestamp(), "retracted": False, "persona_id": pid})
        self._next += 1
        self._maybe_run()

    def _take_snapshot(self) -> None:
        """The user's long-term items as this conversation began (read-only, in a worker thread). A fact the brain
        saves later in this conversation (memory_save) is then a note too, as the session-end pass sees it."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        now = self._now()
        pc = self.store.cfg.preload
        pid = self._persona_id() if self._persona_id is not None else None
        pscoped = self._persona_scoped
        self._snap = loop.run_in_executor(
            SNAP_EXECUTOR,
            lambda: read_snapshot(
                self.store.library_path(self._uid()), now.date(), int(pc.upcoming_grace_days),
                default_upcoming_ttl_days=pc.default_upcoming_ttl_days,
                default_ongoing_ttl_days=pc.default_ongoing_ttl_days,
                tz=self.store.tz, persona_id=pid, persona_scoped=pscoped,
),
)

    async def snapshot_ready(self, timeout: float = 1.0) -> None:
        """Before a tool writes this user's long-term memory: let the snapshot of the conversation's start be read
        first (at most ``timeout``; then the write goes on, logged)."""
        if self._snap is None and not self.closed and self.disabled is None:
            self._take_snapshot()           # a memory_save before any committed turn: the snapshot first
        fut = self._snap
        if fut is None or fut.done():
            return
        try:
            await asyncio.wait_for(asyncio.shield(fut), timeout)
        except asyncio.TimeoutError:
            log.warning("session notes: snapshot not ready after %.1f s; the memory write goes on", timeout)
        except Exception:  # noqa: BLE001 - a failed snapshot is read again by the next pass
            pass

    def retract(self, turn_id: str, role: str | None = None) -> None:
        """A committed turn turned out not to be said to her. If any pass has read it (or the pass in flight reads it,
        or was sent a note citing it), every note goes and the conversation is read again; else nothing changes."""
        gone, read = set(), False
        for n, it in enumerate(self.items):
            if it["turn_id"] == turn_id and not it["retracted"] and (role is None or it["role"] == role):
                it["retracted"] = True
                gone.add(it["id"])
                read = read or n < self.read_upto
        if not gone:
            return
        inf = self._inflight
        if read or (inf and (gone & inf["items"] or gone & inf["cited"])):
            self._reset("retract")

    def disable(self, reason: str) -> None:
        """The notes are off for the rest of this conversation (the owner edited this user's memory)."""
        if self.disabled is None:
            log.info("session notes off for this conversation (%s)", reason)
            self.passes.append({"status": "disabled", "reason": reason})
        self._reset(reason)
        self.disabled = reason

    def persona_changed(self) -> None:
        """Another persona: a pass in flight was written for the previous one (discarded); when persona_scoped
        is active, advance past previous persona's turns and drop the cached snapshot so persona-private rows
        and prior persona dialogue never leak across a mid-session switch."""
        if self._persona_scoped:
            self._bump()
            if self.lib is not None:
                try:
                    self.lib.conn.close()
                except Exception:  # noqa: BLE001
                    pass
                self.lib = None
            self._snap = None
            self.read_upto = len(self.items)
            self._catch_up = 0
            self._moved()
            return
        self._bump()

    def reset(self) -> None:
        """Another user id was bound before anything was written: start empty."""
        self._bump()
        if self.task is not None and not self.task.done():
            self.task.cancel()
        self.items, self.read_upto, self.lib, self.again, self._snap = [], 0, None, False, None
        self.disabled, self._catch_up, self._not_before = None, 0, 0.0   # another user: their own session
        self._moved()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._bump()
        if self.task is not None and not self.task.done():
            self.task.cancel()
        if self._retry is not None:
            self._retry.cancel()
        if self.lib is not None:
            try:
                self.lib.conn.close()
            except Exception:  # noqa: BLE001
                pass
            self.lib = None

    def _moved(self) -> None:
        """What the notes say (the memory block's notes section) may have changed."""
        self.version += 1
        if self.on_change is not None:
            try:
                self.on_change()
            except Exception:  # noqa: BLE001
                log.exception("session notes change listener failed")

    def _bump(self) -> None:
        self.gen += 1
        if self._cancel is not None:
            self._cancel.set()          # a worker thread waiting for its slot does not send the request

    def _reset(self, reason: str) -> None:
        self._bump()
        if self.lib is not None:
            try:
                self.lib.conn.close()
            except Exception:  # noqa: BLE001
                pass
        self._catch_up = max(self._catch_up, self.read_upto)
        self.lib, self.read_upto = None, 0
        self._moved()
        self.passes.append({"status": "reset", "reason": reason})
        self._schedule_retry(0.0)

    # ------------------------------------------------------------------ scheduling (event loop)
    def _due(self) -> list[dict[str, Any]]:
        if self.disabled is not None or self.closed:
            return []
        end = len(self.items) - self.cfg.window_items
        if end <= self.read_upto:
            return []
        region = self.items[self.read_upto:end]
        if self.read_upto < self._catch_up:          # rebuilding what was read before a reset: no `every` bar
            region = region[: self._catch_up - self.read_upto]
        elif sum(1 for it in region if it["role"] == "user" and not it["retracted"]) < self.cfg.every:
            return []
        return region[: max(1, int(self.store.cfg.consolidate.max_turns))]      # one bounded chunk per pass

    def _maybe_run(self) -> None:
        if self.closed:
            return
        try:
            if asyncio.get_running_loop().time() < self._not_before:
                return                  # after a failure: only the retry timer starts the next pass
        except RuntimeError:
            pass
        if self.task is not None and not self.task.done():
            if self._due():
                self.again = True
            return
        stretch = self._due()
        if not stretch:
            return
        try:
            self.task = self._spawn(self._pass(stretch, self.gen, self.read_upto))
        except RuntimeError:          # no running loop (sync tests)
            pass

    def _schedule_retry(self, delay: float) -> None:
        """One timer; until it fires no pass starts (new turns and a pass's own follow-up included)."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        delay = max(0.0, delay, self._not_before - loop.time())    # a later retry time already set is kept
        if self._retry is not None:
            self._retry.cancel()
        self._not_before = loop.time() + delay if delay > 0 else 0.0

        def fire() -> None:
            self._not_before = 0.0
            self._retry = None
            self._maybe_run()
        self._retry = loop.call_later(delay, fire)

    async def idle(self, seconds: float) -> None:
        if self.task is not None and not self.task.done():
            await asyncio.wait({self.task}, timeout=seconds)

    # ------------------------------------------------------------------ one pass
    async def _pass(self, stretch: list[dict[str, Any]], gen0: int, start: int) -> None:
        from alicization.harness.llm_gate import CoolingDown
        from alicization.harness.memory.consolidate import SYSTEM_PROMPT_F1, build_messages
        rep: dict[str, Any] = {"items": len(stretch)}
        if self.closed or self.disabled is not None or self.gen != gen0 or self.read_upto != start:
            self.passes.append({**rep, "status": "discarded"})     # queued before a retract / owner edit / persona
            if not self.closed:
                asyncio.get_running_loop().call_soon(self._maybe_run)   # the block is picked up again
            return
        cancel = threading.Event()
        self._cancel = cancel
        loop = asyncio.get_running_loop()
        retry = False
        self._inflight = {"gen": gen0, "items": {it["id"] for it in stretch}, "cited": set()}
        try:
            uid = self._uid()
            now = self._now()
            if self.lib is None:
                if self._snap is None:
                    self._take_snapshot()
                try:
                    facts, near = await asyncio.shield(self._snap)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    self._snap = None               # read it again next time
                    raise
                if self.closed or self.gen != gen0:
                    rep["status"] = "discarded"
                    return
                self._build_lib(uid, facts, near)
            turns = [{"id": it["id"], "ts": it["ts"], "role": it["role"], "text": it["text"][: self.cfg.max_turn_chars]}
                     for it in stretch if not it["retracted"]]
            if not any(t["role"] == "user" for t in turns):
                self.read_upto = start + len(stretch)
                rep["status"] = "skipped"
                return
            sday = datetime.fromtimestamp(turns[0]["ts"], self.store.tz).date()
            facts = [dict(r) for r in self.lib.q("SELECT * FROM facts WHERE state='active' ORDER BY id")]
            items = [dict(r) for r in self.lib.q("SELECT * FROM near_items WHERE state='active' ORDER BY id")]
            cc = self.store.cfg.consolidate
            if cc.scoped_prompt and len(facts) > cc.scoped_max_facts:
                keep_keys = set(cc.single_keys) | {"care", "health"}
                from alicization.harness.memory import text as _mt
                q_terms = _mt.content_terms(" ".join(t["text"] for t in turns if t["role"] == "user"))
                pinned = [f for f in facts if f["key"] in keep_keys]
                rest = [f for f in facts if f["key"] not in keep_keys]
                rest.sort(key=lambda f: (len(q_terms & _mt.content_terms(f["text"])), float(f.get("updated_ts") or 0)),
                          reverse=True)
                facts = (pinned + rest)[: cc.scoped_max_facts]
            self._inflight["cited"] = self._cited(facts + items)
            from alicization.harness.memory import gate as G
            from alicization.harness.memory.consolidate import SYSTEM_PROMPT_V2, SYSTEM_PROMPT_V21, SYSTEM_PROMPT_V22
            if cc.prompt == "v22":
                prompt = SYSTEM_PROMPT_V22
            elif cc.prompt == "v21":
                prompt = SYSTEM_PROMPT_V21
            elif cc.prompt == "v2":
                prompt = SYSTEM_PROMPT_V2
            else:
                prompt = SYSTEM_PROMPT_F1
            msg_kw: dict[str, Any] = {"system_prompt": prompt}
            if cc.calendar_reference:
                msg_kw["calendar_ref"] = G.calendar_reference(sday, now.date())
            if cc.date_glosses:
                msg_kw["date_glosses"] = True
                msg_kw["tz"] = self.store.tz
            if cc.write_gate and self._persona_entities is not None:
                ents = self._persona_entities()
                if ents:
                    msg_kw["persona_entities"] = ents
            msgs = build_messages(character_name=self._name() or self.store.cfg.character_name, transcript=turns,
                                  facts=[{"ref": f"F{r['id']}", "key": r["key"], "text": r["text"]} for r in facts],
                                  items=[{"ref": f"N{r['id']}",
                                          **{k: r.get(k) for k in ("text", "status", "event_date", "expires", "structured_json")}}
                                         for r in items],
                                  session_date=sday, today=now.date(), **msg_kw)
            try:
                out = await loop.run_in_executor(EXECUTOR, self._call, msgs, cancel)
            except (CoolingDown, NotSent) as e:
                rep["status"] = "cooldown" if isinstance(e, CoolingDown) else "not_sent"
                retry = isinstance(e, CoolingDown)
                return
            except Exception as e:  # noqa: BLE001 - the next pass (or the retry) reads the stretch again
                rep.update(status="failed", error=type(e).__name__)
                log.warning("session notes pass failed: %s", type(e).__name__)
                retry = True
                return
            if self.closed or self.disabled is not None or self.gen != gen0:
                rep["status"] = "discarded"          # retracted / owner edit / persona switch / closed meanwhile
                return
            if not _well_formed(out):
                rep["status"] = "bad_output"         # the stretch is read again
                retry = True
                return
            self._apply(out, turns, sday, rep)
            self.read_upto = start + len(stretch)
            rep["status"] = "done"
            self._not_before = 0.0
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            rep.update(status="failed", error=type(e).__name__)
            log.exception("session notes pass failed")
            retry = True
        finally:
            self._inflight = {}
            if self._cancel is cancel:
                self._cancel = None
            self.passes.append(rep)
            if len(self.passes) > 200:
                del self.passes[:-200]
            if not self.closed:
                if retry:
                    self._schedule_retry(self._retry_delay())
                if self.again or self._due():
                    self.again = False
                    loop.call_soon(self._maybe_run)

    def _retry_delay(self) -> float:
        try:
            from alicization.harness.llm_gate import GATE
            llm = self.store._get_llm()
            left = GATE.cooldown_left(getattr(llm, "host", "") or "default")
        except Exception:  # noqa: BLE001
            left = 0.0
        return max(float(self.cfg.retry_s), left)

    def _call(self, msgs: list[dict[str, str]], cancel: threading.Event) -> Any:
        """(worker thread) the model call; not sent when the pass was cancelled meanwhile."""
        if cancel.is_set():
            raise NotSent()
        llm = self.store._get_llm()
        res = self.store.bg_chat(llm, msgs, kind="notes", session_id=self._sid(), skip_in_cooldown=True,
                                 should_send=lambda: not cancel.is_set(), json_mode=True)
        if res is None:
            raise NotSent()
        return res.json()

    @staticmethod
    def _cited(rows: list[dict[str, Any]]) -> set[int]:
        from alicization.harness.memory.db import loads
        out: set[int] = set()
        for r in rows:
            if r.get("source") != SOURCE:
                continue
            try:
                out |= {int(x) for x in (loads(r.get("evidence")) or [])}
            except (TypeError, ValueError):
                continue
        return out

    def _build_lib(self, uid: str, facts: list[dict[str, Any]], near: list[dict[str, Any]]) -> None:
        lib = memory_library(uid)
        with lib.tx() as c:
            for f in facts:
                c.execute(
                    "INSERT INTO facts(id, key, text, state, speaker, source, session_id, evidence, created_ts, "
                    "updated_ts, persona_id, scope, asserted_ts, commit_ts, origin, tier) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (f["id"], f["key"], f["text"], "active", f.get("speaker") or "user", "base", None, None,
                     f.get("created_ts") or 0.0, f.get("updated_ts") or 0.0,
                     f.get("persona_id"), f.get("scope") or "user",
                     f.get("asserted_ts") or f.get("updated_ts") or 0.0,
                     f.get("commit_ts") or f.get("updated_ts") or 0.0,
                     f.get("origin") or "consolidate", f.get("tier") or "core"),
)
            for n in near:
                c.execute(
                    "INSERT INTO near_items(id, text, status, event_date, expires, state, speaker, source, "
                    "session_id, evidence, created_ts, updated_ts, persona_id, scope, kind, ttl_days, structured_json, "
                    "asserted_ts, commit_ts, origin, tier) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (n["id"], n["text"], n["status"], n.get("event_date"), n.get("expires"), "active",
                     n.get("speaker") or "user", "base", None, None, n.get("created_ts") or 0.0,
                     n.get("updated_ts") or 0.0, n.get("persona_id"), n.get("scope") or "user",
                     n.get("kind") or "plan", n.get("ttl_days"),
                     n.get("structured_json"), n.get("asserted_ts") or n.get("updated_ts") or 0.0,
                     n.get("commit_ts") or n.get("updated_ts") or 0.0,
                     n.get("origin") or "consolidate", n.get("tier") or "core"),
)
        self.lib = lib

    def apply_external(self, op: str, **payload: Any) -> None:
        """Immediately mirror an in-session ``memory_save`` / ``memory_forget`` into the in-memory working copy so
        SessionNotes never holds stale/contradictory entries after voice tool writes."""
        if self.lib is None or self.closed or self.disabled is not None:
            return
        from alicization.harness.memory.consolidate import Applier
        now_t = self._now().timestamp()
        if op == "save":
            text = str(payload.get("text") or "").strip()
            if not text:
                return
            ap = Applier(self.lib, session_id=self._sid(), ts=now_t, source=SOURCE, tz=self.store.tz,
                         is_explicit=True, origin="explicit",
                         infer_keys=bool(self.store.cfg.consolidate.infer_keys),
                         single_keys=tuple(self.store.cfg.consolidate.single_keys))
            with self.lib.tx() as c:
                if payload.get("kind") == "near":
                    ed = payload.get("event_date")
                    ap.add_item(c, text, "upcoming" if ed else "ongoing", ed, ed, "user-explicit", None,
                                evidence_ts=now_t)
                else:
                    ap.add_fact(c, str(payload.get("key") or "other"), text, "user-explicit", None,
                                evidence_ts=now_t)
            self._moved()
        elif op == "forget":
            refs = payload.get("refs") or []
            texts = [str(t) for t in (payload.get("texts") or []) if t]
            if not refs and not texts:
                return
            from alicization.harness.memory import text as T
            with self.lib.tx() as c:
                for kind, rid in refs:
                    tbl = "facts" if kind == "fact" else "near_items"
                    # Persistent DB ids only align with source='base' rows copied verbatim by _build_lib!
                    c.execute(f"UPDATE {tbl} SET state='forgotten', updated_ts=? WHERE id=? AND source='base' AND state='active'",
                              (now_t, int(rid)))
                for txt in texts:
                    clean_txt = txt.split(": ", 1)[1] if (": " in txt and txt[0] in ("F", "N") and txt.split(": ", 1)[0][1:].isdigit()) else txt
                    norm = T.normalize(clean_txt)
                    for tbl in ("facts", "near_items"):
                        for r in c.execute(f"SELECT id, text FROM {tbl} WHERE state='active'").fetchall():
                            if T.normalize(r["text"]) == norm:
                                c.execute(f"UPDATE {tbl} SET state='forgotten', updated_ts=? WHERE id=?",
                                          (now_t, r["id"]))
            self._moved()

    def _apply(self, out: dict[str, Any], turns: list[dict[str, Any]], sday: date, rep: dict[str, Any]) -> None:
        from alicization.harness.memory.consolidate import Applier
        kw = self.store._applier_kw(scratch=True)   # keep write_gate/infer_keys; skip persistent tombstones/evidence cascade
        rw = self.cfg.resolve_weekdays         # its own switch; unset = as memory.consolidate (the session-end pass)
        if rw is None:
            rw = bool(self.store.cfg.consolidate.resolve_weekdays)
        kw.pop("resolve_weekdays", None)
        kw["tz"] = self.store.tz
        if rw:
            kw["resolve_weekdays"] = True
        if self._persona_entities is not None:
            ents = self._persona_entities()
            if ents:
                kw["persona_entities"] = ents
        if self._persona_id is not None:
            pid = self._persona_id()
            if pid:
                kw["persona_id"] = pid
                kw["persona_scoped"] = self._persona_scoped
        ap = Applier(self.lib, session_id=self._sid(), ts=self._now().timestamp(), source=SOURCE,
                     gate_mode="notes", **kw)
        with self.lib.tx() as c:
            r = ap.apply_model_output(c, out, turns, sday)
        rej = r.rejected or {}
        rep.update(added=len(r.added), updated=len(r.updated), removed=len(r.removed),
                   rejected=sum(len(v) if isinstance(v, (list, tuple)) else int(v) for v in rej.values())
                   if isinstance(rej, dict) else len(rej))
        self._moved()

    # ------------------------------------------------------------------ output (event loop)
    def entries(self, lang: str) -> list[tuple[bool, float, int, str]]:
        """(pinned, written at, row, line), oldest first. Pinned: one line per long-term item of the snapshot that
        is no longer current in this conversation (its current text, or that it no longer holds)."""
        if self.lib is None:
            return []
        lb = LABELS.get(lang, LABELS["zh"])
        out: list[tuple[bool, float, int, str]] = []
        from alicization.harness.memory import text as T
        for table, dated in (("facts", False), ("near_items", True)):
            rows = {r["id"]: dict(r) for r in self.lib.q(f"SELECT * FROM {table} ORDER BY id")}
            active_added_norms = {
                (T.normalize(r["text"]), r.get("event_date") if dated else None)
                for r in rows.values()
                if r["source"] == SOURCE and r["state"] == "active"
            }
            tails: set[int] = set()
            for r in rows.values():
                if r["source"] != "base" or r["state"] == "active":
                    continue
                if r["state"] == "forgotten":
                    # User explicitly forgot this item via memory_forget: exclude from retrieval via invalid_refs()
                    # but NEVER echo its retracted plaintext back into the prompt as "不再成立：<secret>".
                    continue
                cur, seen = r, {r["id"]}
                while cur["state"] == "superseded" and cur.get("superseded_by") in rows and cur["superseded_by"] not in seen:
                    cur = rows[cur["superseded_by"]]
                    seen.add(cur["id"])
                tails.add(cur["id"])
                if cur["state"] == "active" and cur["id"] != r["id"]:
                    line = lb["updated"] + cur["text"] + (_date_note(cur.get("event_date"), lang) if dated else "")
                    out.append((True, cur["created_ts"], cur["id"], line))
                else:
                    # If the user cancelled and then re-added the exact same item in this conversation, do not emit
                    # a contradictory "No longer true: X" alongside active "X".
                    if (T.normalize(r["text"]), r.get("event_date") if dated else None) in active_added_norms:
                        continue
                    line = lb["gone"] + r["text"] + (_date_note(r.get("event_date"), lang) if dated else "")
                    out.append((True, cur.get("updated_ts") or 0.0, r["id"], line))
            for r in rows.values():
                if r["source"] == SOURCE and r["state"] == "active" and r["id"] not in tails:
                    out.append((False, r["created_ts"], r["id"],
                                r["text"] + (_date_note(r.get("event_date"), lang) if dated else "")))
        out.sort(key=lambda x: (x[1], x[2]))
        return out

    def bounded_lines(self, lang: str) -> list[str]:
        """The note lines within ``max_chars``: plain lines dropped first (oldest first), pinned ones last."""
        ent = self.entries(lang)
        size = lambda e: len(e[3]) + 2  # noqa: E731
        total = sum(size(e) for e in ent)
        dropped = pinned_dropped = 0
        for spare_pinned in (True, False):
            for e in list(ent):
                if total <= self.cfg.max_chars:
                    break
                if e[0] and spare_pinned:
                    continue
                ent.remove(e)
                total -= size(e)
                dropped += 1
                pinned_dropped += int(e[0])
        if dropped:
            log.info("session notes: %d line(s) dropped (max_chars %d)", dropped, self.cfg.max_chars)
        if pinned_dropped:
            log.warning("session notes: %d pinned line(s) (a changed long-term item) dropped (max_chars %d)",
                        pinned_dropped, self.cfg.max_chars)
        return [e[3] for e in ent]

    def invalid_refs(self) -> set[tuple[str, int]]:
        """(kind, id) of the long-term items of the snapshot that this conversation's notes say are no longer
        current: retrieval and memory_search do not hand them to the brain. Empty when the notes are off / reset."""
        if self.lib is None or self.disabled is not None or self.closed:
            return set()
        out: set[tuple[str, int]] = set()
        for table, kind in (("facts", "fact"), ("near_items", "near")):
            out |= {(kind, r["id"]) for r in self.lib.q(f"SELECT id FROM {table} WHERE source='base' AND state!='active'")}
        return out

    def lines(self, lang: str) -> list[str]:
        return [e[3] for e in self.entries(lang)]

    def address(self) -> str | None | bool:
        """How the user wants to be called, as this conversation's notes have it: the text of the current row with the
        ``address`` key written by a pass; False when the snapshot's address no longer holds and nothing replaced it;
        None when the notes say nothing about it."""
        if self.lib is None:
            return None
        cur = self.lib.q("SELECT text FROM facts WHERE key='address' AND state='active' AND source=? ORDER BY id DESC",
                         (SOURCE,))
        if cur:
            return cur[0]["text"]
        gone = self.lib.q("SELECT 1 FROM facts WHERE key='address' AND source='base' AND state!='active'")
        still = self.lib.q("SELECT 1 FROM facts WHERE key='address' AND state='active'")
        return False if gone and not still else None

    def related(self, query: str, lang: str, *, limit: int | None = None) -> list[str]:
        """``per_turn`` (or explicit ``limit`` for ``memory_search``): the note lines most related to the user's
        words (character bigram overlap; in memory, no disk, no model), best first; [] when off or no overlap."""
        k = self.cfg.per_turn if limit is None else int(limit)
        if k <= 0 or not query:
            return []
        from alicization.harness.memory import text as T
        q = T.normalize(query)
        qb = {q[i:i + 2] for i in range(len(q) - 1)}
        if not qb:
            return []
        scored = []
        for n, line in enumerate(self.bounded_lines(lang)):
            t = T.normalize(line)
            hit = len(qb & {t[i:i + 2] for i in range(len(t) - 1)})
            if hit:
                scored.append((-hit, n, line))
        return [x for _, _, x in sorted(scored)[:k]]

    def text(self, lang: str) -> str | None:
        """Diagnostics: the notes as one block (the prompt renders them inside the memory block)."""
        lines = self.bounded_lines(lang)
        return "\n".join([HEADER.get(lang, HEADER["zh"])] + ["・" + x for x in lines]) if lines else None


def _well_formed(out: Any) -> bool:
    """The consolidation output's shape: an object whose ``profile`` and ``near_term`` are both arrays, and a string
    or null ``summary`` if any."""
    if not isinstance(out, dict):
        return False
    if not all(isinstance(out.get(k), list) for k in ("profile", "near_term")):
        return False
    return out.get("summary") is None or isinstance(out.get("summary"), str)


def _date_note(d: str | None, lang: str) -> str:
    if not d:
        return ""
    try:
        x = date.fromisoformat(str(d)[:10])
    except ValueError:
        return ""
    if lang == "en":
        return f" ({x.isoformat()}, {x.strftime('%A')})"
    wd = WD.get(lang, WD["zh"])[x.weekday()]
    return f"（{x.month}月{x.day}日 周{wd}）" if lang != "ja" else f"（{x.month}月{x.day}日（{wd}））"
