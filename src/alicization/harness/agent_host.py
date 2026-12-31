"""Process-level AgentTaskHost: decouples background ACP agent lifecycles from single WebSocket sessions.

Built on top of ``BackendRegistry`` / ``BackendAdaptor``:
- Multi-backend (Claude Code, Codex, AGY, plus desktop-hosted ``RemoteClientAcpBackend``)
- Multi-session isolation (each independent handoff gets its own ACP session; ``task_id`` appends/replaces in-session)
- Survives WebSocket disconnects (detach without cancelling active agent work; reattach delivers buffered results once)
- SQLite-backed session ID & task persistence with explicit ``session/resume`` recovery across restarts
- Bounded per-task real-time activity ring buffer for ``task_list(task_id=...)`` without polluting Qwen context
- Subscription-only enforcement (refuses backends reporting API-key billing when ``require_subscription=True``)
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import copy
import inspect
import logging
import os
import re
import secrets
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from alicization.harness.backends import describe
from alicization.harness.backends.acp import BackendError
from alicization.harness.backends.registry import BackendRegistry
from alicization.harness.ledger import TERMINAL, Task, TaskLedger

log = logging.getLogger("harness.agent_host")

_DENIAL_ABORT = re.compile(r"cancel|reject|denied|declined|not allowed|permission", re.I)
ACTIVITY_RING_MAX = 20
ACTIVITY_ITEM_CHARS = 140
DETAIL_TOOL_MAX_CHARS = 1500
SUMMARY_CONCLUSION_CHARS = 1500


def _attr(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        ps = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in ps or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in ps.values())


def _remote_bkey(owner_id: str, rb: Any) -> str:
    dev = getattr(rb, "device_id", None)
    return f"remote:{owner_id}:{dev}:{rb.name}" if dev else f"remote:{owner_id}:{rb.name}"


class AgentSessionStore:
    """Lightweight SQLite store for persisted background-agent tasks and ACP session IDs."""

    def __init__(self, path: str | None = None):
        self.path = path or ":memory:"
        if self.path != ":memory:":
            parent = os.path.dirname(os.path.abspath(self.path))
            if parent:
                os.makedirs(parent, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if self.path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS agent_tasks (
                task_id TEXT NOT NULL,
                owner_id TEXT NOT NULL,
                backend TEXT NOT NULL,
                backend_key TEXT,
                acp_session_id TEXT,
                job_ref TEXT,
                cwd TEXT,
                mode TEXT,
                status TEXT NOT NULL,
                title TEXT NOT NULL,
                summary TEXT NOT NULL DEFAULT '',
                detail TEXT NOT NULL DEFAULT '',
                batch_id TEXT,
                origin_turn TEXT,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                announced INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (owner_id, task_id)
)
            """
)
        # Safe additive schema migration for pre-existing databases without backend_key.
        cols = {row[1] for row in self._conn.execute("PRAGMA table_info(agent_tasks)").fetchall()}
        if "backend_key" not in cols:
            self._conn.execute("ALTER TABLE agent_tasks ADD COLUMN backend_key TEXT")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_agent_tasks_owner ON agent_tasks(owner_id, updated_at)")
        self._conn.commit()

    def total_rows(self) -> int:
        cur = self._conn.execute("SELECT COUNT(*) FROM agent_tasks")
        row = cur.fetchone()
        return int(row[0]) if row is not None else 0

    def upsert(self, row: dict[str, Any]) -> None:
        self._conn.execute(
            """
            INSERT INTO agent_tasks (
                task_id, owner_id, backend, backend_key, acp_session_id, job_ref, cwd, mode, status,
                title, summary, detail, batch_id, origin_turn, created_at, updated_at, announced
) VALUES (
                :task_id, :owner_id, :backend, :backend_key, :acp_session_id, :job_ref, :cwd, :mode, :status,
                :title, :summary, :detail, :batch_id, :origin_turn, :created_at, :updated_at, :announced
)
            ON CONFLICT(owner_id, task_id) DO UPDATE SET
                backend=excluded.backend,
                backend_key=COALESCE(excluded.backend_key, agent_tasks.backend_key),
                acp_session_id=COALESCE(excluded.acp_session_id, agent_tasks.acp_session_id),
                job_ref=COALESCE(excluded.job_ref, agent_tasks.job_ref),
                cwd=COALESCE(excluded.cwd, agent_tasks.cwd),
                mode=COALESCE(excluded.mode, agent_tasks.mode),
                status=excluded.status,
                title=excluded.title,
                summary=excluded.summary,
                detail=CASE WHEN excluded.detail != '' THEN excluded.detail ELSE agent_tasks.detail END,
                batch_id=COALESCE(excluded.batch_id, agent_tasks.batch_id),
                origin_turn=COALESCE(excluded.origin_turn, agent_tasks.origin_turn),
                updated_at=excluded.updated_at,
                announced=MAX(agent_tasks.announced, excluded.announced)
            """,
            {
                "task_id": row["task_id"],
                "owner_id": row["owner_id"],
                "backend": row.get("backend") or "",
                "backend_key": row.get("backend_key"),
                "acp_session_id": row.get("acp_session_id"),
                "job_ref": row.get("job_ref"),
                "cwd": row.get("cwd"),
                "mode": row.get("mode"),
                "status": row.get("status") or "queued",
                "title": row.get("title") or "",
                "summary": row.get("summary") or "",
                "detail": row.get("detail") or "",
                "batch_id": row.get("batch_id"),
                "origin_turn": row.get("origin_turn"),
                "created_at": float(row.get("created_at") or 0.0),
                "updated_at": float(row.get("updated_at") or 0.0),
                "announced": int(bool(row.get("announced", False))),
            },
)
        self._conn.commit()

    def mark_announced(self, owner_id: str, task_id: str) -> None:
        self._conn.execute("UPDATE agent_tasks SET announced = 1 WHERE owner_id = ? AND task_id = ?", (owner_id, task_id))
        self._conn.commit()

    def get(self, owner_id: str, task_id: str) -> dict[str, Any] | None:
        cur = self._conn.execute("SELECT * FROM agent_tasks WHERE owner_id = ? AND task_id = ?", (owner_id, task_id))
        r = cur.fetchone()
        return dict(r) if r is not None else None

    def list_owner(self, owner_id: str, limit: int = 50) -> list[dict[str, Any]]:
        cur = self._conn.execute(
            "SELECT * FROM agent_tasks WHERE owner_id = ? ORDER BY updated_at DESC LIMIT ?",
            (owner_id, limit),
)
        return [dict(r) for r in cur.fetchall()]

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._conn.close()


@dataclass
class HostPermission:
    request_id: str
    task_id: str | None
    owner_id: str
    backend: str
    session_id: str | None
    title: str
    important: bool
    received_at: float
    expires_at: float | None = None
    details: dict[str, Any] = field(default_factory=dict)
    backend_key: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "task_id": self.task_id,
            "backend": self.backend,
            "title": self.title,
            "important": self.important,
            "expires_at": self.expires_at,
            "details": self.details,
        }


@dataclass
class _OwnerState:
    owner_id: str
    ledger: TaskLedger
    activities: dict[str, collections.deque[str]] = field(default_factory=dict)
    permissions: dict[str, HostPermission] = field(default_factory=dict)
    pending_results: list[dict[str, Any]] = field(default_factory=list)  # undelivered while detached
    subscribers: list[Any] = field(default_factory=list)                 # attached HarnessRuntimes
    remote_backends: dict[str, Any] = field(default_factory=dict)        # desktop-hosted client_agent backends
    default_remote_backend: str | None = None
    loaded_from_store: bool = False


def _canvas_meta(task: Any) -> dict[str, Any]:
    """Notification meta of a canvas task's result: which canvas (harness/canvas), nothing for other tasks."""
    cid = task.meta.get("canvas_id") if task is not None else None
    return {"canvas_id": cid} if cid else {}


class AgentTaskHost:
    """Server-scoped manager for multi-backend ACP tasks, sessions, activities, and reconnect recovery."""

    def __init__(
        self,
        registry: BackendRegistry | None = None,
        *,
        state_path: str | None = None,
        default_cwd: str | None = None,
        allowed_cwd_roots: list[str] | tuple[str, ...] | None = None,
        prompt_notes: dict[str, str] | str | None = None,
        require_subscription: bool = True,
        announce_permissions: str = "all",
        max_active_tasks: int = 3,
        clock: Callable[[], float] = time.time,
        canvas: Any = None,
):
        self.registry = registry
        self.store = AgentSessionStore(state_path)
        self.default_cwd = default_cwd
        self.allowed_cwd_roots: tuple[str, ...] = tuple(
            os.path.realpath(os.path.abspath(p))
            for p in (allowed_cwd_roots or ())
            if isinstance(p, str) and p.strip()
)
        self.prompt_notes = prompt_notes or {}
        self.require_subscription = require_subscription
        self.announce_permissions = announce_permissions
        self.max_active_tasks = max(0, int(max_active_tasks))
        self.clock = clock
        self._owners: dict[str, _OwnerState] = {}
        self._pumps: dict[tuple[str, str], asyncio.Task[Any]] = {}   # (backend_key, session_id) -> pump task
        self._orphans: dict[str, list[Any]] = {}                      # job_ref -> early events before ledger update
        self._job_owner: dict[tuple[str, str], tuple[str, str]] = {}  # (backend_key, job_ref) -> (owner_id, task_id)
        self._session_owner: dict[tuple[str, str], str] = {}          # (backend_key, session_id) -> owner_id
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._closed = False
        self._task_seq = self.store.total_rows()
        # Live Canvas (harness/canvas): None unless controller.harness.canvas.enabled. Everything below that
        # touches it is behind ``self.canvas is not None``.
        self.canvas = canvas
        self._canvas_loops: dict[tuple[str, str], asyncio.Task[Any]] = {}
        self._canvas_nudge: dict[tuple[str, str], asyncio.Event] = {}
        self._canvas_steers: Any = None          # harness/canvas/steer.py: change requests waiting for a page boundary
        if canvas is not None:
            from alicization.harness.canvas.steer import SteerInbox
            self._canvas_steers = SteerInbox()
        if canvas is not None and registry is not None:
            for bname in registry.names():
                with contextlib.suppress(Exception):
                    registry.get(bname).permission_policy = canvas.permission_policy

    def _validate_local_cwd(self, raw_cwd: str | None, eff_cwd: str | None) -> str | None:
        """Enforce allowed_cwd_roots on local ACP sessions (blocks parent/outside/symlink escapes)."""
        if not self.allowed_cwd_roots:
            return None
        if isinstance(raw_cwd, str) and raw_cwd.strip() and not os.path.isabs(raw_cwd):
            return f"cwd {raw_cwd!r} must be an absolute path inside allowed_cwd_roots"
        if eff_cwd is None:
            return "cwd is required when allowed_cwd_roots is configured"
        resolved = os.path.realpath(os.path.abspath(eff_cwd))
        for root in self.allowed_cwd_roots:
            try:
                if os.path.commonpath([resolved, root]) == root:
                    return None
            except ValueError:
                continue
        return f"cwd {eff_cwd!r} resolves outside allowed_cwd_roots"

    # ------------------------------------------------------------------ owner & subscriber lifecycle
    def _owner(self, owner_id: str) -> _OwnerState:
        oid = owner_id or "default"
        st = self._owners.get(oid)
        if st is None:
            st = _OwnerState(
                owner_id=oid,
                ledger=TaskLedger(clock=self.clock, on_change=lambda o=oid: self._ledger_changed(o)),
)
            self._owners[oid] = st
            self._hydrate_owner(st)
        return st

    def _hydrate_owner(self, st: _OwnerState) -> None:
        if st.loaded_from_store:
            return
        st.loaded_from_store = True
        rows = list(reversed(self.store.list_owner(st.owner_id, limit=50)))
        for r in rows:
            status = r["status"]
            # Any non-terminal task persisted from a prior process is explicitly marked interrupted/failed so
            # we never silently pretend it is still running or replay side effects.
            if status not in TERMINAL:
                status = "failed"
                prev_summary = (r.get("summary") or "").strip()
                r["status"] = status
                r["summary"] = "interrupted by server restart (resume available by task_id)"
                if prev_summary and not (r.get("detail") or "").strip():
                    r["detail"] = prev_summary
                self.store.upsert(r)
            tid = r["task_id"]
            t = Task(
                task_id=tid,
                kind="agent",
                title=r["title"],
                status=status,
                summary=r.get("summary") or "",
                detail=r.get("detail") or "",
                created_at=float(r.get("created_at") or 0.0),
                updated_at=float(r.get("updated_at") or 0.0),
                meta={
                    "backend": r.get("backend") or "",
                    "backend_key": r.get("backend_key"),
                    "session_id": r.get("acp_session_id"),
                    "job_ref": r.get("job_ref"),
                    "cwd": r.get("cwd"),
                    "mode": r.get("mode"),
                    "batch_id": r.get("batch_id"),
                    "origin_turn": r.get("origin_turn"),
                    "persisted": True,
                },
)
            st.ledger._tasks[tid] = t
            # Advance sequence counter past hydrated numeric ids (task-N / atask-N-hex; never match trailing hex digits)
            m = re.match(r"^(?:a?task)-(\d+)", tid)
            if m:
                self._task_seq = max(self._task_seq, int(m.group(1)))
        if self.canvas is not None:
            # agent_tasks has no canvas column: the boards remember which tasks worked on them
            for b in self.canvas.boards(st.owner_id):
                for tid in b.task_ids:
                    t = st.ledger.get(tid)
                    if t is not None:
                        t.meta["canvas_id"] = b.canvas_id
                # nothing of the process before is at work: a change that waited on it is not shown as waiting
                # for ever, nor carried out behind a later request
                if b.mark_steers([s.seq for s in b.pending_steers()], "dropped", self.clock()):
                    self.canvas.save(b)
            self._canvas_mirror(st.owner_id)

    def attach(self, owner_id: str, runtime: Any) -> None:
        """Attach a conversation's HarnessRuntime to receive live updates & flush buffered results."""
        oid = owner_id or "default"
        st = self._owner(oid)
        if runtime not in st.subscribers:
            st.subscribers.append(runtime)
        # Flush completed results that landed while the user was disconnected.
        # Do NOT call store.mark_announced here: PresenceGate may hold the result until the user confirms
        # and actual playback settles (mark_task_announced / requeue_unannounced on disconnect).
        if st.pending_results:
            pending = list(st.pending_results)
            st.pending_results.clear()
            for item in pending:
                self._deliver_to_runtime(runtime, item)
        # Never push or announce pre-existing permissions onto an unauthenticated anonymous "default" socket
        # (a freshly connected client has not yet sent session.update.user_id).
        if oid != "default":
            for hp in list(st.permissions.values()):
                runtime.on_host_permission(hp)
                if self.announce_permissions == "all" or hp.important:
                    task = st.ledger.get(hp.task_id) if hp.task_id else None
                    self._deliver_to_runtime(
                        runtime,
                        {
                            "kind": "permission",
                            "task_id": hp.task_id,
                            "status": "pending",
                            "payload": {
                                "request_id": hp.request_id,
                                "task": task.title if task is not None else hp.backend,
                                "action": hp.title,
                                "important": hp.important,
                            },
                            "meta": {
                                "request_id": hp.request_id,
                                "origin_turn": task.meta.get("origin_turn") if task else None,
                            },
                        },
)
        runtime._changed("tasks")
        runtime._changed("permissions")

    def mark_task_announced(self, owner_id: str, task_id: str | None) -> None:
        """Mark a task result announced in SQLite only after playback settled or the user dismissed it."""
        if not task_id:
            return
        self.store.mark_announced(owner_id or "default", task_id)

    def requeue_unannounced(self, owner_id: str, items: list[dict[str, Any]]) -> int:
        """Return undelivered / presence-held agent task results back to ``pending_results`` on WS disconnect."""
        if not items:
            return 0
        st = self._owner(owner_id)
        existing_tids = {x.get("task_id") for x in st.pending_results if x.get("task_id")}
        added = 0
        for item in items:
            if item.get("kind") != "task_result":
                continue
            tid = item.get("task_id")
            if tid and tid in existing_tids:
                continue
            st.pending_results.append(item)
            if tid:
                existing_tids.add(tid)
            added += 1
        if len(st.pending_results) > 32:
            st.pending_results = st.pending_results[-32:]
        return added

    def detach(self, owner_id: str, runtime: Any) -> None:
        """Detach a closing WebSocket's runtime. NEVER cancels running local agent tasks.
        Marks remote desktop backends offline when no active subscriber remains so new tasks do not route to a dead WS."""
        oid = owner_id or "default"
        st = self._owners.get(oid)
        if st is not None and runtime in st.subscribers:
            st.subscribers.remove(runtime)
        if st is not None and not st.subscribers and st.remote_backends:
            for bname, rb in list(st.remote_backends.items()):
                if hasattr(rb, "mark_disconnected"):
                    rb.mark_disconnected(
                        on_grace_expired=lambda _o=oid, _n=bname, _rb=rb: self.unregister_remote_backend(
                            _o, _n, expected=_rb
)
)

    def withdraw_device_permissions(self, owner_id: str, device_id: str, reason: str = "boot_changed") -> int:
        """Withdraw every pending permission belonging to ``device_id`` (e.g. after desktop restart)."""
        oid = owner_id or "default"
        st = self._owners.get(oid)
        if st is None:
            return 0
        prefix = f"remote:{oid}:{device_id}:"
        rids: list[str] = []
        for rid, hp in list(st.permissions.items()):
            if hp.backend_key.startswith(prefix):
                rids.append(rid)
            elif not hp.backend_key:
                rb = st.remote_backends.get(hp.backend)
                if rb is not None and getattr(rb, "device_id", None) == device_id:
                    rids.append(rid)
        for rid in rids:
            self._forget_permission(oid, rid, reason=reason)
        return len(rids)

    def _withdraw_task_permissions(self, owner_id: str, task_id: str, reason: str) -> int:
        oid = owner_id or "default"
        st = self._owners.get(oid)
        if st is None:
            return 0
        rids = [rid for rid, hp in list(st.permissions.items()) if hp.task_id == task_id]
        for rid in rids:
            self._forget_permission(oid, rid, reason=reason)
        return len(rids)

    def reconcile_remote_sessions(
        self,
        owner_id: str,
        device_id: str,
        live_sessions: set[tuple[str, str]],
        *,
        boot_changed: bool = False,
) -> list[str]:
        """Mark in-flight remote tasks for ``device_id`` as ``session_lost`` if the desktop no longer holds them."""
        oid = owner_id or "default"
        st = self._owner(oid)
        if boot_changed:
            self.withdraw_device_permissions(oid, device_id, reason="boot_changed")
        lost: list[str] = []
        dev_prefix = f"remote:{oid}:{device_id}:"
        legacy_prefix = f"remote:{oid}:"
        for t in list(st.ledger.tasks(active_only=True)):
            bkey = str(t.meta.get("backend_key") or "")
            if not bkey.startswith(legacy_prefix):
                continue
            bname = str(t.meta.get("backend") or "")
            rb = st.remote_backends.get(bname)
            if bkey.startswith(dev_prefix):
                pass
            elif bkey == f"remote:{oid}:{bname}" and rb is not None and getattr(rb, "device_id", None) == device_id:
                pass
            else:
                continue
            sid = t.meta.get("session_id")
            if (sid and (bname, sid) not in live_sessions) or (boot_changed and (not sid or (bname, sid) not in live_sessions)):
                lost.append(t.task_id)
                if rb is not None and sid and hasattr(rb, "close_session_local"):
                    rb.close_session_local(sid)
                self._withdraw_task_permissions(oid, t.task_id, reason="session_lost")
                self._fail_task(
                    oid,
                    t.task_id,
                    f"session_lost: desktop agent {bname!r} no longer has active session {str(sid or '')[:12]}",
                    reason="session_lost",
)
        return lost

    def register_remote_backend(self, owner_id: str, backend: Any, *, is_default: bool = False) -> None:
        """Register a desktop-hosted RemoteClientAcpBackend for one owner."""
        st = self._owner(owner_id)
        st.remote_backends[backend.name] = backend
        if is_default or st.default_remote_backend is None:
            st.default_remote_backend = backend.name
        self._notify_change(owner_id, "tasks")

    def unregister_remote_backend(self, owner_id: str, name: str | None = None, *, expected: Any = None) -> None:
        st = self._owners.get(owner_id or "default")
        if st is None:
            return
        if name is None:
            st.remote_backends.clear()
            st.default_remote_backend = None
        else:
            if expected is not None and st.remote_backends.get(name) is not expected:
                return
            st.remote_backends.pop(name, None)
            if st.default_remote_backend == name:
                st.default_remote_backend = next(iter(st.remote_backends), None)

    # ------------------------------------------------------------------ backend resolution
    def available_backends(self, owner_id: str | None = None) -> list[str]:
        names: list[str] = []
        if owner_id:
            st = self._owners.get(owner_id)
            if st is not None:
                for n, rb in st.remote_backends.items():
                    if getattr(rb, "connected", True) and n not in names:
                        names.append(n)
        if self.registry is not None:
            for n in self.registry.names():
                # (a backend that only makes canvas pages is not one a task can name: canvases get it by default)
                if n not in names and not getattr(self.registry.get(n), "canvas_only", False):
                    names.append(n)
        return names

    def _canvas_backend(self, name: str | None) -> tuple[Any, str] | None:
        """The agent that makes a new canvas, which must be one on this server (a desktop-hosted agent writes on
        the user's computer, where its pages cannot be watched). Unnamed: the page builder inside this server
        when it is on, else this server's default agent. None: ``name`` is not an agent of this server."""
        reg = self.registry
        if reg is None:
            return None
        if not name:
            name = next((n for n in reg.names() if getattr(reg.get(n), "canvas_only", False)), reg.default_name)
        if name not in reg.names():
            return None
        return reg.get(name), f"local:{name}"

    def _resolve_backend(self, owner_id: str, name: str | None = None, *, allow_offline_remote: bool = False) -> tuple[Any, str]:
        oid = owner_id or "default"
        st = self._owner(oid)
        # Prefer connected desktop-hosted remote backend for this owner when registered and matching.
        if name and name in st.remote_backends:
            rb = st.remote_backends[name]
            if allow_offline_remote or getattr(rb, "connected", True):
                return rb, _remote_bkey(oid, rb)
        if not name and st.default_remote_backend and st.default_remote_backend in st.remote_backends:
            b = st.remote_backends[st.default_remote_backend]
            if allow_offline_remote or getattr(b, "connected", True):
                return b, _remote_bkey(oid, b)
        if not name:
            for b in st.remote_backends.values():
                if allow_offline_remote or getattr(b, "connected", True):
                    return b, _remote_bkey(oid, b)
        if self.registry is not None:
            b = self.registry.get(name)
            return b, f"local:{b.name}"
        raise BackendError(f"no connected background agent backend available for {name or 'default'!r}")

    def _resolve_backend_by_key(
        self,
        owner_id: str,
        bkey: str | None,
        fallback_name: str | None = None,
        *,
        allow_offline_remote: bool = False,
) -> tuple[Any, str]:
        """Resolve an existing task/permission's exact backend endpoint, failing closed instead of misrouting."""
        oid = owner_id or "default"
        if not bkey:
            return self._resolve_backend(oid, fallback_name, allow_offline_remote=allow_offline_remote)
        if bkey.startswith("remote:"):
            st = self._owner(oid)
            for rb in st.remote_backends.values():
                cand_key = _remote_bkey(oid, rb)
                legacy_key = f"remote:{oid}:{rb.name}"
                if bkey in (cand_key, legacy_key):
                    if allow_offline_remote or getattr(rb, "connected", True):
                        return rb, cand_key
                    raise BackendError(f"original desktop backend {rb.name!r} is offline")
            raise BackendError(f"original desktop backend {bkey!r} is no longer connected")
        if bkey.startswith("local:"):
            lname = bkey[len("local:"):]
            if self.registry is not None:
                b = self.registry.get(lname)
                return b, f"local:{b.name}"
            raise BackendError(f"original local backend {lname!r} is unavailable")
        return self._resolve_backend(oid, fallback_name, allow_offline_remote=allow_offline_remote)

    def _prompt_note_for(self, backend_name: str) -> str:
        note = self.prompt_notes
        if isinstance(note, dict):
            note = note.get(backend_name, "")
        return str(note or "").strip()

    def _mint_task_id(self) -> str:
        self._task_seq += 1
        return f"atask-{self._task_seq}-{secrets.token_hex(3)}"

    # ------------------------------------------------------------------ handoff / append / replace
    def submit_handoff(
        self,
        owner_id: str,
        instruction: str,
        *,
        title: str | None = None,
        backend_name: str | None = None,
        task_id: str | None = None,
        replace: bool = False,
        origin_turn: str | None = None,
        origin_session: str | None = None,
        batch_id: str | None = None,
        cwd: str | None = None,
        deliverable: str | None = None,
        screen: dict[str, Any] | None = None,
        asked: str | None = None,
        _steered: bool = False,
) -> dict[str, Any]:
        """Accept a new background task OR append/replace in an existing task's ACP session.

        Returns an immediate receipt dict; session creation / resume / prompting runs asynchronously.
        ``deliverable="canvas"`` (harness/canvas): the task gets its own working directory, whose finished pages
        are published to the canvas board as they appear; a follow-up into a canvas task's session stays on that
        canvas whatever ``deliverable`` says, and is a change request: it waits for the page being written to be
        finished unless ``replace`` (harness/canvas/steer.py). ``screen``: what the user was looking at then.
        """
        st = self._owner(owner_id)
        owner_id = st.owner_id                       # (the name the owner is kept under: the canvas is read by it)
        if deliverable not in (None, "canvas"):
            return {"status": "rejected", "error": f"unknown deliverable {deliverable!r}"}
        if deliverable == "canvas" and self.canvas is None:
            return {"status": "error", "error": "the canvas is not enabled on this server"}
        if task_id:
            existing = st.ledger.get(task_id)
            if existing is None:
                return {"status": "not_found", "error": f"unknown task_id {task_id!r}"}
            if deliverable == "canvas" and not existing.meta.get("canvas_id"):
                # (harness/canvas: a follow-up never turns a task into a canvas, and saying "accepted" would promise one)
                return {"status": "rejected",
                        "error": f"task {task_id} is not a canvas: leave task_id out to start a new canvas"}
            target_backend = backend_name or existing.meta.get("backend") or None
            if backend_name and existing.meta.get("backend") and backend_name != existing.meta["backend"]:
                return {
                    "status": "rejected",
                    "error": f"task {task_id} belongs to backend {existing.meta['backend']!r}, not {backend_name!r}",
                }
            # Validate exact original backend endpoint synchronously before issuing receipt (N2: fail closed)
            try:
                backend, bkey = self._resolve_backend_by_key(
                    owner_id,
                    existing.meta.get("backend_key"),
                    target_backend,
)
            except (KeyError, BackendError) as exc:
                return {"status": "error", "error": str(exc)}
            if self.require_subscription and hasattr(backend, "is_api_key_billing") and backend.is_api_key_billing():
                return {"status": "rejected", "error": f"backend {backend.name!r} is using API-key billing, not subscription"}
            is_remote = bkey.startswith("remote:")
            cand_cwd = cwd if (cwd and os.path.isabs(cwd)) else None
            prev_cwd = existing.meta.get("cwd")
            if is_remote:
                # Never inject server-local default_cwd onto a desktop client; keep desktop's own cwd or None.
                eff_cwd = cand_cwd or (prev_cwd if str(existing.meta.get("backend_key") or "").startswith("remote:") else None)
            else:
                def_cwd = self.default_cwd if (self.default_cwd and os.path.isabs(self.default_cwd)) else None
                eff_cwd = cand_cwd or (prev_cwd if (prev_cwd and os.path.isabs(prev_cwd)) else None) or def_cwd
                cwd_err = self._validate_local_cwd(cwd, eff_cwd)
                if cwd_err is not None:
                    return {"status": "rejected", "error": cwd_err}
            if existing.meta.get("canvas_id") and self.canvas is not None and not _steered:
                return self._canvas_steer(owner_id, existing, backend, instruction, replace=replace, title=title,
                                          screen=screen, origin_turn=origin_turn, origin_session=origin_session,
                                          batch_id=batch_id, asked=asked)
            follow_tid = self._mint_task_id()
            eff_title = (title or instruction).strip()[:60]
            if replace and existing.meta.get("session_id"):
                # Suppress spurious "cancelled" voice notification on the superseded turn of the same session.
                ex_sid = existing.meta.get("session_id")
                for active_t in st.ledger.tasks(active_only=True):
                    # (one that somebody stopped stays that: harness/canvas reads who took a turn off)
                    if active_t.meta.get("session_id") == ex_sid and not active_t.meta.get("stop_requested"):
                        st.ledger.update(active_t.task_id, stop_requested="replace")
            st.ledger._tasks[follow_tid] = Task(
                task_id=follow_tid,
                kind="agent",
                title=eff_title,
                status="queued",
                created_at=self.clock(),
                updated_at=self.clock(),
                meta={
                    "backend": backend.name,
                    "backend_key": bkey,
                    "session_id": existing.meta.get("session_id"),
                    "parent_task_id": task_id,
                    "replace": bool(replace),
                    "cwd": eff_cwd,
                    "origin_turn": origin_turn,
                    "origin_session": origin_session,
                    "batch_id": batch_id or origin_turn,
                    **({"canvas_id": existing.meta["canvas_id"]} if existing.meta.get("canvas_id") else {}),
                },
)
            self._persist_task(owner_id, st.ledger.get(follow_tid))
            if existing.meta.get("canvas_id"):
                self._canvas_begin(owner_id, existing.meta["canvas_id"], follow_tid)
            self._notify_change(owner_id, "tasks")
            self._spawn(
                self._run_handoff_async(
                    owner_id,
                    follow_tid,
                    backend,
                    bkey,
                    instruction,
                    resume_sid=existing.meta.get("session_id"),
                    replace=replace,
                    cwd=eff_cwd,
)
)
            out_follow: dict[str, Any] = {
                "status": "accepted",
                "task_id": follow_tid,
                "backend": backend.name,
                "session_id": existing.meta.get("session_id"),
                "note": "cancelling active step and updating the same session" if replace else "appended to the same agent session",
            }
            if existing.meta.get("canvas_id"):
                out_follow["canvas_id"] = existing.meta["canvas_id"]
            return out_follow

        # Brand-new independent task -> enforce concurrency cap before allocating a dedicated ACP session
        if self.max_active_tasks > 0:
            active_now = len(st.ledger.tasks(active_only=True))
            if active_now >= self.max_active_tasks:
                return {
                    "status": "rejected",
                    "error": (
                        f"already running {active_now} background task(s) (limit {self.max_active_tasks}); "
                        "wait for one to finish or stop one first"
),
                }
        try:
            picked = self._canvas_backend(backend_name) if deliverable == "canvas" else None
            backend, bkey = picked or self._resolve_backend(owner_id, backend_name)
        except (KeyError, BackendError) as exc:
            return {"status": "error", "error": str(exc)}
        if deliverable != "canvas" and getattr(backend, "canvas_only", False):
            return {"status": "rejected", "error": f"backend {backend.name!r} only makes canvas pages"}
        if self.require_subscription and hasattr(backend, "is_api_key_billing") and backend.is_api_key_billing():
            return {"status": "rejected", "error": f"backend {backend.name!r} is using API-key billing, not subscription"}
        is_remote = bkey.startswith("remote:")
        cand_cwd = cwd if (cwd and os.path.isabs(cwd)) else None
        if is_remote:
            # Never force server-local cwd onto desktop; None lets desktop select from its approved whitelist.
            eff_cwd = cand_cwd
        else:
            def_cwd = self.default_cwd if (self.default_cwd and os.path.isabs(self.default_cwd)) else None
            eff_cwd = cand_cwd or def_cwd
            # (a canvas works in a directory of its own, checked below: no other one has to be there for it)
            cwd_err = None if deliverable == "canvas" else self._validate_local_cwd(cwd, eff_cwd)
            if cwd_err is not None:
                return {"status": "rejected", "error": cwd_err}
        new_tid = self._mint_task_id()
        eff_title = (title or instruction).strip()[:60]
        now = self.clock()
        canvas_meta: dict[str, Any] = {}
        if deliverable == "canvas":
            if is_remote:
                return {"status": "rejected",
                        "error": "a canvas needs a background agent on this server (a desktop-hosted agent writes "
                                 "on the user's computer, where its pages cannot be watched)"}
            cdir = self.canvas.directory(owner_id, new_tid)
            cwd_err = self._validate_local_cwd(cdir, cdir)
            if cwd_err is not None:
                return {"status": "rejected", "error": f"canvas directory: {cwd_err}"}
            _board, eff_cwd = self.canvas.create(owner_id, new_tid, eff_title)
            instruction = f"{instruction}\n\n{self.canvas.contract()}"
            canvas_meta = {"canvas_id": new_tid}
        st.ledger._tasks[new_tid] = Task(
            task_id=new_tid,
            kind="agent",
            title=eff_title,
            status="queued",
            created_at=now,
            updated_at=now,
            meta={
                "backend": backend.name,
                "backend_key": bkey,
                "cwd": eff_cwd,
                "origin_turn": origin_turn,
                "origin_session": origin_session,
                "batch_id": batch_id or origin_turn,
                **canvas_meta,
            },
)
        self._persist_task(owner_id, st.ledger.get(new_tid))
        if canvas_meta:
            self._canvas_begin(owner_id, new_tid, new_tid)
        self._notify_change(owner_id, "tasks")
        self._spawn(
            self._run_handoff_async(
                owner_id,
                new_tid,
                backend,
                bkey,
                instruction,
                resume_sid=None,
                replace=False,
                cwd=eff_cwd,
)
)
        out_new: dict[str, Any] = {
            "status": "accepted",
            "task_id": new_tid,
            "backend": backend.name,
            "note": "the result will arrive later as a notification",
        }
        if canvas_meta:
            out_new["canvas_id"] = new_tid
            out_new["note"] = "pages appear on the canvas as they are finished; the result arrives as a notification"
        return out_new

    async def _run_handoff_async(
        self,
        owner_id: str,
        task_id: str,
        backend: Any,
        bkey: str,
        instruction: str,
        *,
        resume_sid: str | None,
        replace: bool,
        cwd: str | None,
) -> None:
        st = self._owner(owner_id)
        try:
            if resume_sid:
                # Only treat sessions explicitly in idle/busy state as live (never "resuming" or "closed").
                live_sids = (
                    {s.get("id") for s in backend.sessions() if s.get("state") in ("idle", "busy")}
                    if hasattr(backend, "sessions")
                    else set()
)
                if resume_sid in live_sids:
                    sess_id = resume_sid
                    sess_obj: Any = resume_sid
                else:
                    if not hasattr(backend, "resume_session"):
                        raise BackendError(f"session_lost: backend {backend.name!r} does not support session resume")
                    try:
                        if _accepts_kwarg(backend.resume_session, "idempotency_key"):
                            sess_obj = await backend.resume_session(resume_sid, cwd, idempotency_key=f"{task_id}:resume")
                        else:
                            sess_obj = await backend.resume_session(resume_sid, cwd)
                        sess_id = _attr(sess_obj, "id") or resume_sid
                    except Exception as exc:  # noqa: BLE001
                        self._fail_task(
                            owner_id,
                            task_id,
                            f"session_lost: could not resume session {resume_sid[:12]} ({exc})"[:300],
                            reason="session_lost",
)
                        return
            else:
                if _accepts_kwarg(backend.create_session, "idempotency_key"):
                    sess_obj = await backend.create_session(cwd, idempotency_key=f"{task_id}:open")
                else:
                    sess_obj = await backend.create_session(cwd)
                sess_id = _attr(sess_obj, "id")
            eff_sess_cwd = _attr(sess_obj, "cwd")
            if isinstance(eff_sess_cwd, str) and eff_sess_cwd:
                st.ledger.update(task_id, cwd=eff_sess_cwd)
            if self.require_subscription and hasattr(backend, "is_api_key_billing") and backend.is_api_key_billing():
                self._fail_task(
                    owner_id,
                    task_id,
                    f"backend {backend.name!r} reported API-key billing; refusing task under subscription-only policy",
                    reason="subscription_required",
)
                return
            self._ensure_pump(owner_id, backend, bkey, sess_obj, sess_id)
        except Exception as exc:  # noqa: BLE001
            self._fail_task(owner_id, task_id, f"the background agent could not start: {type(exc).__name__}: {exc}"[:300])
            return

        t = st.ledger.get(task_id)
        if t is None or t.done:
            return
        if t.meta.get("stop_requested"):
            # Cancelled / superseded by a replace while session setup was in flight: transition to terminal cancelled
            # so this task never stays stuck in "queued" occupying a concurrency slot.
            self._withdraw_task_permissions(owner_id, task_id, reason="stopped")
            t_c = st.ledger.update(task_id, "cancelled", session_id=sess_id, backend_key=bkey, summary="stopped")
            self._persist_task(owner_id, t_c)
            return
        note = self._prompt_note_for(backend.name)
        if t.meta.get("canvas_id") and self.canvas is not None:
            instruction = self._canvas_fold_steers(owner_id, t, instruction)
        full_instruction = f"{note}\n\n{instruction}" if note else instruction
        try:
            prompt_kw: dict[str, Any] = {}
            if _accepts_kwarg(backend.prompt, "replace"):
                prompt_kw["replace"] = replace
            if _accepts_kwarg(backend.prompt, "idempotency_key"):
                prompt_kw["idempotency_key"] = f"{task_id}:prompt"
            r = await backend.prompt(sess_obj, full_instruction, **prompt_kw)
        except Exception as exc:  # noqa: BLE001
            self._fail_task(owner_id, task_id, f"{type(exc).__name__}: {exc}"[:300])
            return

        status, job = _attr(r, "status"), _attr(r, "job_ref")
        if status == "rejected" or not job:
            self._fail_task(owner_id, task_id, _attr(r, "note") or "the background agent refused the task")
            return
        sid_final = _attr(r, "session_id") or sess_id
        # Re-check if task was stopped while prompt() was in flight (N8): cancel immediately, never resurrect!
        cur_t = st.ledger.get(task_id)
        if cur_t is None or cur_t.done or cur_t.meta.get("stop_requested"):
            with contextlib.suppress(Exception):
                await backend.cancel(sid_final, job)
            if cur_t is not None and not cur_t.done:
                t_c = st.ledger.update(
                    task_id, "cancelled", job_ref=job, session_id=sid_final, backend_key=bkey, summary="stopped"
)
                self._persist_task(owner_id, t_c)
            return
        self._job_owner[(bkey, job)] = (owner_id, task_id)
        self._session_owner[(bkey, sid_final)] = owner_id
        t = st.ledger.update(
            task_id,
            "running" if status == "accepted" else "queued",
            job_ref=job,
            session_id=sid_final,
            backend_key=bkey,
            summary=_attr(r, "note") or "",
)
        self._persist_task(owner_id, t)
        for ev in self._orphans.pop(f"{bkey}:{job}", []):
            self._on_backend_event(bkey, ev)
        if t is not None and t.meta.get("canvas_id") and self.canvas is not None:
            self._canvas_started(owner_id, t, backend)

    def _ensure_pump(self, owner_id: str, backend: Any, bkey: str, sess_obj: Any, sess_id: str) -> None:
        key = (bkey, sess_id)
        self._session_owner[key] = owner_id
        existing = self._pumps.get(key)
        if existing is not None and not existing.done():
            return
        stream = backend.events(sess_obj)
        task = asyncio.get_running_loop().create_task(self._pump(bkey, sess_id, stream))
        self._pumps[key] = task

        def _cleanup(_t: asyncio.Task[Any], k: tuple[str, str] = key) -> None:
            if self._pumps.get(k) is _t:
                self._pumps.pop(k, None)

        task.add_done_callback(_cleanup)

    async def _pump(self, bkey: str, sess_id: str, events: Any) -> None:
        try:
            async for ev in events:
                try:
                    self._on_backend_event(bkey, ev)
                except Exception:  # noqa: BLE001
                    log.exception("agent_host event handling failed")
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            log.exception("agent_host event stream failed for %s:%s", bkey, sess_id)

    def _on_backend_event(self, bkey: str, ev: Any) -> None:
        typ = _attr(ev, "type")
        sid = _attr(ev, "session_id")
        if typ == "session_closed":
            owner_id = self._session_owner.get((bkey, sid)) if sid else None
            if owner_id:
                st = self._owner(owner_id)
                for rid in [r for r, p in st.permissions.items() if p.session_id == sid]:
                    self._forget_permission(owner_id, rid, reason="session_closed")
            return

        job = _attr(ev, "job_ref")
        mapping = self._job_owner.get((bkey, job)) if job else None
        if mapping is None:
            if job and typ in ("permission_request", "turn_complete", "turn_error", "progress", "activity", "turn_started"):
                self._orphans.setdefault(f"{bkey}:{job}", []).append(ev)
            if typ == "permission_resolved":
                rid = _attr(ev, "request_id") or ""
                for oid, st in self._owners.items():
                    if rid in st.permissions:
                        self._forget_permission(oid, rid, reason="resolved")
            return

        owner_id, tid = mapping
        st = self._owner(owner_id)
        task = st.ledger.get(tid)
        if task is None:
            return

        if typ == "turn_started":
            if not task.done:
                t = st.ledger.update(tid, "running")
                self._persist_task(owner_id, t)
        elif typ == "activity":
            kind = _attr(ev, "kind") or "activity"
            text = _attr(ev, "text") or ""
            status_tag = _attr(ev, "tool_status")
            if text:
                line = describe.one_line(describe.redact(text))[:ACTIVITY_ITEM_CHARS]
                prefix = f"{kind}/{status_tag}" if status_tag else kind
                ring = st.activities.setdefault(tid, collections.deque(maxlen=ACTIVITY_RING_MAX))
                entry = f"[{prefix}] {line}"
                if not ring or ring[-1] != entry:
                    ring.append(entry)
                if kind in ("tool", "plan") and not task.done:
                    st.ledger.update(tid, summary=line[:160])
            if self.canvas is not None and task.meta.get("canvas_id"):
                self._canvas_activity(owner_id, task, kind, text, status_tag, _attr(ev, "details"), _attr(ev, "extra"))
        elif typ == "progress":
            summary = describe.one_line(describe.redact(_attr(ev, "summary") or ""))[:160]
            if summary:
                ring = st.activities.setdefault(tid, collections.deque(maxlen=ACTIVITY_RING_MAX))
                entry = f"[progress] {summary}"
                if not ring or ring[-1] != entry:
                    ring.append(entry)
                if not task.done:
                    st.ledger.update(tid, summary=summary)
        elif typ == "permission_request":
            if task.done:
                return
            rid = _attr(ev, "request_id")
            details = _attr(ev, "details")
            ddict = details.to_dict() if hasattr(details, "to_dict") else dict(details or {})
            ddict.pop("raw_input", None)
            important = bool(_attr(ev, "important", True))
            exp = _attr(ev, "expires_at")
            hp = HostPermission(
                request_id=rid,
                task_id=tid,
                owner_id=owner_id,
                backend=_attr(ev, "backend") or task.meta.get("backend") or "",
                session_id=sid,
                title=describe.one_line(
                    describe.sanitize_command_for_display(describe.redact(_attr(ev, "title") or ""))
)[:300],
                important=important,
                received_at=self.clock(),
                expires_at=exp,
                details=ddict,
                backend_key=bkey,
)
            st.permissions[rid] = hp
            st.ledger.update(tid, "waiting_permission")
            for rt in list(st.subscribers):
                rt.on_host_permission(hp)
            if self.announce_permissions == "all" or important:
                self._emit_result_or_permission(
                    owner_id,
                    {
                        "kind": "permission",
                        "task_id": tid,
                        "status": "pending",
                        "payload": {"request_id": rid, "task": task.title, "action": hp.title, "important": important},
                        "meta": {"request_id": rid, "origin_turn": task.meta.get("origin_turn")},
                    },
)
            self._notify_change(owner_id, "permissions")
        elif typ == "permission_resolved":
            self._forget_permission(owner_id, _attr(ev, "request_id") or "", reason=f"resolved:{_attr(ev, 'decision')}")
        elif typ == "turn_complete":
            # Single-terminal lock (N1): never overwrite terminal state or emit a duplicate announcement.
            self._withdraw_task_permissions(owner_id, tid, reason="turn_complete")
            if task.done:
                return
            raw_summary = describe.redact(_attr(ev, "summary") or "")
            raw_detail = describe.redact(_attr(ev, "detail") or "")
            conclusion = describe.clamp_conclusion(raw_summary or raw_detail, SUMMARY_CONCLUSION_CHARS)
            canvas_facts = self._canvas_finish(owner_id, task)
            t = st.ledger.update(tid, "completed", summary=conclusion[:400], detail=raw_detail or conclusion)
            if t is not None:
                t.meta["conclusion"] = conclusion
                t.meta["elapsed_s"] = round(max(0.0, self.clock() - t.created_at), 1)
            self._persist_task(owner_id, t)
            if self._canvas_replaced(task):
                return                               # harness/canvas: the turn that replaced it speaks for the canvas
            self._emit_result_or_permission(
                owner_id,
                {
                    "kind": "task_result",
                    "task_id": tid,
                    "status": "completed",
                    "payload": {
                        "task": task.title,
                        "backend": task.meta.get("backend") or "",
                        "summary": conclusion,
                        **({"canvas": canvas_facts} if canvas_facts else {}),
                    },
                    "meta": {
                        "origin_turn": task.meta.get("origin_turn"),
                        "batch_id": task.meta.get("batch_id"),
                        "task_elapsed_s": max(0.0, self.clock() - task.created_at),
                        "is_agent_task": True,
                        **({"canvas_id": task.meta["canvas_id"]} if canvas_facts else {}),
                    },
                },
)
            self._canvas_turn_over(owner_id, task, ok=True)
        elif typ == "turn_error":
            # Single-terminal lock (N1): never overwrite terminal state or emit a duplicate announcement.
            self._withdraw_task_permissions(owner_id, tid, reason="turn_error")
            if task.done:
                return
            err = describe.redact(_attr(ev, "error") or "failed")
            detail = describe.redact(_attr(ev, "detail") or "")
            cancelled = err == "cancelled" or _attr(ev, "stop_reason") == "cancelled"
            self._canvas_finish(owner_id, task)      # pages finished before the stop stay on the canvas
            denied = task.meta.get("denied")
            if denied and not task.meta.get("stop_requested") and (cancelled or _DENIAL_ABORT.search(err)):
                why = f"許可しなかったので中止: {denied}"
                t = st.ledger.update(tid, "cancelled", summary=why, detail=detail, cancel_reason="permission_denied")
                self._persist_task(owner_id, t)
                self._emit_result_or_permission(
                    owner_id,
                    {
                        "kind": "task_result",
                        "task_id": tid,
                        "status": "cancelled",
                        "payload": {
                            "task": task.title,
                            "reason": "permission_denied",
                            "declined": denied,
                            "summary": "ユーザーが許可しなかったので、作業を止めた",
                        },
                        "meta": {
                            "origin_turn": task.meta.get("origin_turn"),
                            "batch_id": task.meta.get("batch_id"),
                            "task_elapsed_s": max(0.0, self.clock() - task.created_at),
                            "is_agent_task": True,
                            **_canvas_meta(task),
                        },
                    },
)
                self._canvas_turn_over(owner_id, task, ok=False)
                return
            t = st.ledger.update(tid, "cancelled" if cancelled else "failed", summary=err, detail=detail)
            self._persist_task(owner_id, t)
            if not (cancelled and task.meta.get("stop_requested")) and not self._canvas_replaced(task):
                self._emit_result_or_permission(
                    owner_id,
                    {
                        "kind": "task_result",
                        "task_id": tid,
                        "status": "cancelled" if cancelled else "failed",
                        "payload": {"task": task.title, "summary": err},
                        "meta": {
                            "origin_turn": task.meta.get("origin_turn"),
                            "batch_id": task.meta.get("batch_id"),
                            "task_elapsed_s": max(0.0, self.clock() - task.created_at),
                            "is_agent_task": True,
                            **_canvas_meta(task),
                        },
                    },
)
            self._canvas_turn_over(owner_id, task, ok=False)

    def _fail_task(self, owner_id: str, task_id: str, why: str, *, reason: str | None = None) -> None:
        st = self._owner(owner_id)
        owner_id = st.owner_id                       # (as in stop_task)
        cur = st.ledger.get(task_id)
        if cur is None or cur.done:
            return
        self._withdraw_task_permissions(owner_id, task_id, reason=reason or "failed")
        t = st.ledger.update(task_id, "failed", summary=why)
        if t is not None:
            if reason:
                t.meta["fail_reason"] = reason
            self._persist_task(owner_id, t)
            payload: dict[str, Any] = {"task": t.title, "summary": why}
            if reason:
                payload["reason"] = reason
            self._emit_result_or_permission(
                owner_id,
                {
                    "kind": "task_result",
                    "task_id": task_id,
                    "status": "failed",
                    "payload": payload,
                    "meta": {
                        "origin_turn": t.meta.get("origin_turn"),
                        "batch_id": t.meta.get("batch_id"),
                        "task_elapsed_s": max(0.0, self.clock() - t.created_at),
                        "is_agent_task": True,
                        **_canvas_meta(t),
                    },
                },
)
            self._canvas_drop_steers(owner_id, t)
            self._canvas_clear_replaced(owner_id, t)     # (what it was to replace is still at work)

    def _emit_result_or_permission(self, owner_id: str, item: dict[str, Any]) -> None:
        st = self._owner(owner_id)
        if st.subscribers:
            # Deliver to the most recently attached active subscriber.
            # Do NOT call store.mark_announced here (I6): PresenceGate may hold this notification until
            # playback settles; HarnessRuntime.close() requeues undelivered agent results automatically.
            rt = st.subscribers[-1]
            self._deliver_to_runtime(rt, item)
        elif item.get("kind") == "task_result":
            # User is disconnected: hold in pending_results so reconnect delivers it once.
            st.pending_results.append(item)
            if len(st.pending_results) > 32:
                st.pending_results = st.pending_results[-32:]

    @staticmethod
    def _deliver_to_runtime(rt: Any, item: dict[str, Any]) -> None:
        rt.on_host_notification(
            kind=item["kind"],
            task_id=item.get("task_id"),
            status=item["status"],
            payload=item["payload"],
            meta=item.get("meta") or {},
)

    def _forget_permission(self, owner_id: str, request_id: str, reason: str) -> None:
        st = self._owners.get(owner_id)
        if st is None:
            return
        hp = st.permissions.pop(request_id, None)
        for rt in list(st.subscribers):
            rt.on_host_permission_resolved(request_id, reason)
        if hp is not None:
            if hp.task_id:
                t = st.ledger.get(hp.task_id)
                if t is not None and t.status == "waiting_permission" and not any(
                    p.task_id == hp.task_id for p in st.permissions.values()
):
                    st.ledger.update(hp.task_id, "running")
            self._notify_change(owner_id, "permissions")

    # ------------------------------------------------------------------ canvas (harness/canvas)
    def _ledger_changed(self, owner_id: str) -> None:
        if self.canvas is not None:
            self._canvas_mirror(owner_id)
        self._notify_change(owner_id, "tasks")

    def _canvas_mirror(self, owner_id: str) -> None:
        """A canvas shows the status of the newest task working on it."""
        st = self._owners.get(owner_id)
        if st is None:
            return
        for b in self.canvas.boards(owner_id):
            t = st.ledger.get(b.active_task) if b.active_task else None
            if t is not None and b.set_status(t.status, self.clock()):
                self.canvas.save(b)
                self._notify_canvas(owner_id, b.canvas_id)

    def _canvas_begin(self, owner_id: str, canvas_id: str, task_id: str) -> None:
        b = self.canvas.get(owner_id, canvas_id) if self.canvas is not None else None
        if b is None:
            return
        if b.set_status("queued", self.clock(), task_id=task_id):
            self.canvas.save(b)
        self._notify_canvas(owner_id, canvas_id)
        self._canvas_watch(owner_id, canvas_id)

    def _canvas_running(self, owner_id: str, canvas_id: str) -> bool:
        st = self._owners.get(owner_id)
        return st is not None and any(t.meta.get("canvas_id") == canvas_id for t in st.ledger.tasks(active_only=True))

    def _canvas_watch(self, owner_id: str, canvas_id: str) -> None:
        key = (owner_id, canvas_id)
        cur = self._canvas_loops.get(key)
        if cur is not None and not cur.done():
            return
        try:
            self._canvas_loops[key] = self._spawn(self._canvas_loop(owner_id, canvas_id))
        except RuntimeError:        # no running loop (sync construction in tests): the caller scans by hand
            pass

    async def _canvas_loop(self, owner_id: str, canvas_id: str) -> None:
        """Scan the canvas directory while a task works on it. The file reads run in a worker thread; the board
        is only touched here, on the event loop."""
        key = (owner_id, canvas_id)
        nudge = self._canvas_nudge.setdefault(key, asyncio.Event())
        period = float(self.canvas.cfg["scan_ms"]) / 1000.0
        try:
            while not self._closed:
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(nudge.wait(), timeout=period)
                nudge.clear()
                if not self._canvas_running(owner_id, canvas_id):
                    return                               # the terminal event did the last scan
                try:
                    await asyncio.to_thread(self.canvas.scan_io, owner_id, canvas_id)
                    self._canvas_publish(owner_id, canvas_id)
                except Exception:  # noqa: BLE001 - a bad scan must not end the watch
                    log.exception("canvas scan failed for %s", canvas_id)
        finally:
            if self._canvas_loops.get(key) is asyncio.current_task():
                self._canvas_loops.pop(key, None)

    def _canvas_publish(self, owner_id: str, canvas_id: str, *, boundary: bool = True) -> None:
        """Put on the board what the scans since the last call found, oldest first. A scan the watch loop had
        under way when the turn ended is published by the turn's last scan, before its own; the loop then finds
        nothing left to publish (so an older page list never replaces a newer one)."""
        for res in self.canvas.take_scans(owner_id, canvas_id):
            self._canvas_apply(owner_id, canvas_id, res, boundary=boundary)

    def _canvas_apply(self, owner_id: str, canvas_id: str, res: Any, *, boundary: bool = True) -> list[Any]:
        """Publish what a scan found. ``boundary``: a page finished now is the moment waiting change requests are
        carried out (not so for the last scan of a turn that is over: ``_canvas_turn_over`` decides then)."""
        b = self.canvas.get(owner_id, canvas_id)
        before = b.revision if b is not None else -1
        pages = self.canvas.apply(owner_id, canvas_id, res)
        if b is not None and b.revision != before:
            self._notify_canvas(owner_id, canvas_id)
        if pages and boundary:
            self._canvas_boundary(owner_id, canvas_id)
        return pages

    def _canvas_live(self, owner_id: str, canvas_id: str) -> Task | None:
        """The newest task at work on a canvas that nobody stopped or replaced, or None."""
        st = self._owners.get(owner_id)
        live = [t for t in st.ledger.tasks(active_only=True)
                if t.meta.get("canvas_id") == canvas_id and not t.meta.get("stop_requested")] if st is not None else []
        return live[-1] if live else None

    def _canvas_task_now(self, owner_id: str, t: Task, source: str) -> Task | None:
        """Asked to stop ``t``: the task to stop instead, if ``t`` is a task of a canvas that is over or on its
        way out (finished, stopped, or replaced by the turn that carries out a change and not yet reported as
        ended) while another task is at work on that canvas. "Stop it" is said of the canvas: the reply model and
        the user know it by the id of its first task, or by the id a change was accepted under, and the task that
        writes it now is one whose id they were never shown. That is the reply model's ``task_stop`` (``voice``)
        and nothing else: the panel names tasks one by one (there a row is a row), and a stop the user's words
        set off has picked its tasks itself, by the turn that started each (``HarnessRuntime.on_user_stop``;
        the task that took the place of one it picked may be the very turn's that says stop). With nothing
        writing the canvas any more it is the task its board is with, the last one it was given to, once that
        has ended: what it was about to say is all a stop can still take back. (A turn on its way out, as ``t``
        may be then, has been told to stop already.)"""
        cid = t.meta.get("canvas_id")
        if self.canvas is None or source != "voice" or not cid or not (t.done or t.meta.get("stop_requested")):
            return None
        now = self._canvas_live(owner_id, cid)
        if now is None:
            b, st = self.canvas.get(owner_id, cid), self._owners.get(owner_id)
            last = st.ledger.get(b.active_task) if (b is not None and st is not None and b.active_task) else None
            now = last if last is not None and last.done else None
        return now if now is not None and now.task_id != t.task_id else None

    def _canvas_replaced_jobs(self, owner_id: str, t: Task, queued_only: bool) -> list[Task]:
        cid = t.meta.get("canvas_id") if self.canvas is not None else None
        st = self._owners.get(owner_id)
        if not cid or st is None:
            return []
        # (replaced, or stopped by the user with a stop that did not get through: neither is to run)
        return [x for x in st.ledger.tasks(active_only=True)
                if x.meta.get("canvas_id") == cid and x.meta.get("stop_requested") and x.meta.get("job_ref")
                and (x.status == "queued" or not queued_only)]

    def _canvas_clear_replaced(self, owner_id: str, t: Task, queued_only: bool = False) -> None:
        """``_canvas_stop_replaced`` from where nothing can be awaited; nothing is started when there is nothing
        to stop."""
        if self._canvas_replaced_jobs(owner_id, t, queued_only):
            try:
                self._spawn(self._canvas_stop_replaced(owner_id, t, queued_only))
            except RuntimeError:                         # no loop (a task marked failed outside of one)
                pass

    async def _canvas_stop_replaced(self, owner_id: str, t: Task, queued_only: bool = False) -> None:
        """The turns of ``t``'s canvas that were replaced (or stopped) and still hold a job on their backend are
        stopped by name. A turn is replaced by the prompt of the next one, and that prompt stops one turn only, the one that
        is running: so this is needed (1) when ``t``, the turn that carries out a change, was stopped or failed
        before its prompt was sent, with the turn it was to replace still at work, and (2) with ``queued_only``,
        once ``t``'s prompt is out, for a replaced turn that waits in the backend's queue behind it."""
        for old in self._canvas_replaced_jobs(owner_id, t, queued_only):
            m = old.meta
            try:
                backend, _ = self._resolve_backend_by_key(owner_id, m.get("backend_key"), m.get("backend"),
                                                          allow_offline_remote=True)
                await backend.cancel(m.get("session_id"), m["job_ref"])
            except Exception:  # noqa: BLE001 - what was asked for has been done; this is logged
                log.exception("could not stop the replaced turn %s of canvas %s", old.task_id, m.get("canvas_id"))

    def _canvas_replaced(self, task: Task) -> bool:
        """``task`` is a canvas turn that a change request has replaced. Should it end by itself before the agent
        hears of that, it speaks for nothing: the turn that took its place is at work on the canvas."""
        return bool(self.canvas is not None and task.meta.get("canvas_id") and task.meta.get("stop_requested") == "replace")

    def _canvas_boundary(self, owner_id: str, canvas_id: str) -> None:
        """A page was just finished, or the wait for one ran out: the pending change requests are carried out now,
        if a turn is there to be changed. A task that was stopped is left alone; one whose agent has not been given
        its instruction yet takes them along with it (``_canvas_fold_steers``)."""
        b = self.canvas.get(owner_id, canvas_id)
        cur = self._canvas_live(owner_id, canvas_id)
        if b is not None and b.pending_steers() and cur is not None and cur.meta.get("job_ref"):
            self._canvas_apply_steers(owner_id, canvas_id)

    def _canvas_steer(self, owner_id: str, existing: Task, backend: Any, text: str, *, replace: bool,
                      title: str | None, screen: dict[str, Any] | None, origin_turn: str | None,
                      origin_session: str | None, batch_id: str | None, asked: str | None = None) -> dict[str, Any]:
        """A change request for a canvas (harness/canvas/steer.py says when it is carried out). ``text`` goes to
        the agent whole; ``asked`` is the request alone, for the board's short form of it."""
        cid = existing.meta["canvas_id"]
        b = self.canvas.get(owner_id, cid)
        if b is None:
            return {"status": "not_found", "error": f"unknown canvas {cid!r}"}
        key = (owner_id, cid)
        screen = copy.deepcopy(screen)               # (as it was when they asked: the session's own goes on changing)
        s = b.add_steer(text, self.clock(), asked=asked, turn=origin_turn, session=origin_session, screen=screen)
        w = self._canvas_steers.note(key, seq=s.seq, anchor=existing.task_id, title=title,
                                     origin_turn=origin_turn, origin_session=origin_session, batch_id=batch_id)
        cur = self._canvas_live(owner_id, cid)
        if cur is None:
            # nothing is at work on it (at most a turn on its way out): one more turn in its session, right away
            return self._canvas_apply_steers(owner_id, cid) or {"status": "error", "error": "nothing to apply"}
        out = {"status": "accepted", "task_id": cur.task_id, "canvas_id": cid, "backend": backend.name}
        if not cur.meta.get("job_ref"):
            # its agent has not been given the instruction yet (the session is being set up): there is no turn to
            # replace and no second session to open; the request goes in with the instruction
            note = "the task has not started yet: the change goes in with what it was asked to make"
        elif self._canvas_hand_steers(owner_id, cid, cur, backend):
            return {**out, "note": "the change was handed to the running task"}
        elif replace or self.canvas.cfg["steer"]["mode"] == "now":
            return self._canvas_apply_steers(owner_id, cid) or {"status": "error", "error": "nothing to apply"}
        else:
            w.timers.append(self._spawn(self._canvas_steer_wait(owner_id, cid, s.seq)))
            note = "the change is applied when the page being written is finished; finished pages are kept"
        self.canvas.save(b)
        self._notify_canvas(owner_id, cid)
        return {**out, "note": note}

    def canvas_unask(self, owner_id: str, origin_turn: str | None, origin_session: str | None = None) -> list[str]:
        """The user took back what the turn ``origin_turn`` asked for (a "stop" said right after it). A change
        request of that turn that nothing has come of yet is no task, so a stop of tasks does not reach it: it is
        dropped here and never carried out. That is one that waits for its moment, and one handed to an agent that
        reads them between its steps and has not read it. What other turns asked for stays, and so does the work
        itself. Returns the canvases a request was dropped from."""
        out: list[str] = []
        if self.canvas is None or not origin_turn:
            return out
        owner_id = self._owner(owner_id).owner_id
        for b in self.canvas.boards(owner_id):
            mine = [s for s in b.steers if s.turn == origin_turn
                    and (not s.session or not origin_session or s.session == origin_session)]
            back = [s.seq for s in mine
                    if s.state == "pending" or (s.state == "applied" and self._canvas_unhand(owner_id, s))]
            if not b.take_back_steers(back, self.clock()):
                continue
            key, rest = (owner_id, b.canvas_id), b.pending_steers()
            if not rest:
                self._canvas_steers.take(key)                # (and no timer is left to carry out nothing)
            else:
                self._canvas_steers.keep(key, [s.seq for s in rest])    # (the turn to come is all theirs)
            self.canvas.save(b)
            self._notify_canvas(owner_id, b.canvas_id)
            out.append(b.canvas_id)
        return out

    def _canvas_unhand(self, owner_id: str, steer: Any) -> bool:
        """Take a change request back from the agent it was handed to (``_canvas_hand_steers``). False: its task
        is over, its backend cannot give requests back, or the agent has read it: it is part of the work now."""
        st = self._owners.get(owner_id)
        t = st.ledger.get(steer.task_id) if (st is not None and steer.task_id) else None
        if t is None or t.done:
            return False
        try:
            backend, _ = self._resolve_backend_by_key(owner_id, t.meta.get("backend_key"), t.meta.get("backend"),
                                                      allow_offline_remote=True)
            back = getattr(backend, "withdraw_steer", None)
            return bool(back is not None and back(t.meta.get("session_id"), steer.seq))
        except Exception:  # noqa: BLE001 - then it stays where it is
            log.exception("could not take change %s back from task %s", steer.seq, t.task_id)
            return False

    def _canvas_hand_steers(self, owner_id: str, canvas_id: str, task: Task, backend: Any) -> bool:
        """A backend that reads change requests between its own steps is handed the pending ones: nothing is
        cancelled. False when ``backend`` is not such a backend (or the task has no session to hand them to)."""
        native = getattr(backend, "enqueue_steer", None)
        sid = task.meta.get("session_id")
        b = self.canvas.get(owner_id, canvas_id)
        if native is None or not sid or b is None or backend.capabilities().steering != "native":
            return False
        busy = getattr(backend, "is_busy", None)
        if busy is not None and not busy(sid):
            return False                             # its turn is over already (the news is on its way): one more turn
        pend = b.pending_steers()
        self._canvas_steers.take((owner_id, canvas_id))
        for s in pend:
            native(sid, self.canvas.steer_instruction(owner_id, canvas_id, [s]), seq=s.seq)
        b.mark_steers([s.seq for s in pend], "applied", self.clock(), task_id=task.task_id)
        self.canvas.save(b)
        self._notify_canvas(owner_id, canvas_id)
        return True

    def _canvas_fold_steers(self, owner_id: str, task: Task, instruction: str) -> str:
        """Change requests that came before the task's agent was given its instruction go in with it."""
        from alicization.harness.canvas.steer import fold_instruction
        cid = task.meta["canvas_id"]
        b = self.canvas.get(owner_id, cid)
        pend = b.pending_steers() if b is not None else []
        if not pend:
            return instruction
        self._canvas_steers.take((owner_id, cid))
        b.mark_steers([s.seq for s in pend], "applied", self.clock(), task_id=task.task_id)
        self.canvas.save(b)
        self._notify_canvas(owner_id, cid)
        return fold_instruction(instruction, pend, b)

    def _canvas_started(self, owner_id: str, task: Task, backend: Any) -> None:
        """The task's agent has its instruction now. A change request that came while it was being sent could not
        go in with it. If ``task`` is a turn that carries out changes, it is replaced at once by one that carries
        out those and the new one (it has only just begun). If it is the task that was given what the canvas is to
        be, it is not: the turn that replaces it says the changes and nothing of that, so the request waits as one
        does that comes while a task is at work."""
        cid = task.meta["canvas_id"]
        # its prompt stopped the turn that was running. A replaced turn that only waits in the backend's queue
        # (a change that was itself replaced before it began) is not touched by that, and would run afterwards
        self._canvas_clear_replaced(owner_id, task, queued_only=True)
        b = self.canvas.get(owner_id, cid)
        if b is None or not b.pending_steers() or self._canvas_hand_steers(owner_id, cid, task, backend):
            return
        if task.meta.get("parent_task_id"):
            # (``task`` is replaced before it has done anything: what it was to carry out goes along)
            self._canvas_apply_steers(owner_id, cid, fresh=task)
            return
        w = self._canvas_steers.note((owner_id, cid))
        w.timers.append(self._spawn(self._canvas_steer_wait(owner_id, cid, b.pending_steers()[-1].seq)))

    async def _canvas_steer_wait(self, owner_id: str, canvas_id: str, seq: int) -> None:
        """No page boundary came in time: the change is not kept waiting any longer."""
        await asyncio.sleep(float(self.canvas.cfg["steer"]["boundary_wait_s"]))
        b = self.canvas.get(owner_id, canvas_id)
        if b is not None and any(s.seq == seq for s in b.pending_steers()):
            self._canvas_boundary(owner_id, canvas_id)

    def _canvas_unread_steers(self, owner_id: str, b: Any, fresh: Task | None = None) -> list[Any]:
        """The change requests of ``b`` whose turn has done nothing of them. One that has not begun: it waits in
        its agent's queue, behind a turn that is on its way out; the agent has read nothing of it, and the turn
        that replaces it takes it out of that queue (``_canvas_started``). And ``fresh``, a turn replaced in the
        moment its instruction reached the agent: begun or not, it is stopped before it has done anything. What
        such a turn was to carry out is in no instruction that is acted on, unless the turn that takes its place
        says it too. (One the user stopped is not among them: that is taken back.)"""
        st = self._owners.get(owner_id)
        out = []
        for s in b.steers:
            t = st.ledger.get(s.task_id) if (st is not None and s.state == "applied" and s.task_id) else None
            if t is None or t.done or t.meta.get("stop_requested") not in (None, "replace"):
                continue
            if t.status == "queued" or (fresh is not None and t.task_id == fresh.task_id):
                out.append(s)
        return out

    def _canvas_apply_steers(self, owner_id: str, canvas_id: str, fresh: Task | None = None) -> dict[str, Any] | None:
        """Carry out every pending change request of a canvas in one turn of its session: replacing the turn
        that is running, or as one more turn when none is. Replacing a turn that has done nothing yet (it has not
        begun, or it is ``fresh``), the new one carries out what that one was to carry out as well
        (``_canvas_unread_steers``), in the order asked."""
        b = self.canvas.get(owner_id, canvas_id)
        pend = b.pending_steers() if b is not None else []
        if not pend:
            return None
        st = self._owner(owner_id)
        replace = self._canvas_running(owner_id, canvas_id)
        unread = self._canvas_unread_steers(owner_id, b, fresh) if replace else []
        w = self._canvas_steers.take((owner_id, canvas_id))
        # the turn goes into the canvas's session: that of the newest of its tasks that has one
        known = [t for t in (st.ledger.get(i) for i in reversed(b.task_ids)) if t is not None]
        anchor = next((t for t in known if t.meta.get("session_id")), None) or st.ledger.get(w.anchor) \
            or (known[0] if known else None)
        text = self.canvas.steer_instruction(owner_id, canvas_id, unread + pend)
        # a new session never heard how pages are to be written; and a turn that said so and is replaced before it
        # has done anything (``fresh``) may not have been taken in: the turn in its place says it again
        rules = (anchor is not None and not anchor.meta.get("session_id")) \
            or (fresh is not None and bool(fresh.meta.get("canvas_rules")))
        if rules:
            text = f"{text}\n\n{self.canvas.contract()}"
        r = self.submit_handoff(
            owner_id, text, title=w.title, task_id=anchor.task_id if anchor is not None else canvas_id,
            replace=replace, origin_turn=w.origin_turn,
            origin_session=w.origin_session, batch_id=w.batch_id, _steered=True)
        ok = r.get("status") in ("accepted", "queued")
        b.mark_steers([s.seq for s in pend], "applied" if ok else "dropped", self.clock(), task_id=r.get("task_id"))
        if ok:
            b.pass_on_steers([s.seq for s in unread], r.get("task_id"))
            if rules:
                st.ledger.update(r["task_id"], canvas_rules=True)
        self.canvas.save(b)
        self._notify_canvas(owner_id, canvas_id)
        return r

    def _canvas_drop_steers(self, owner_id: str, task: Task | None) -> None:
        """``task`` was stopped or failed: change requests still waiting on its canvas are not started behind the
        user's back, and no timer is left to do it later."""
        cid = task.meta.get("canvas_id") if (task is not None and self.canvas is not None) else None
        b = self.canvas.get(owner_id, cid) if cid else None
        if b is None:
            return
        live = self._canvas_live(owner_id, cid)
        if live is not None and live.task_id != task.task_id:
            # ``task`` is not what writes the canvas any more (it was replaced, and its end is reported late or it
            # is stopped once more): what waits there waits on the task that took its place
            return
        self._canvas_steers.take((owner_id, cid))
        if b.mark_steers([s.seq for s in b.pending_steers()], "dropped", self.clock()):
            self.canvas.save(b)
            self._notify_canvas(owner_id, cid)

    def _canvas_turn_over(self, owner_id: str, task: Task, ok: bool) -> None:
        """A canvas task's turn is over and recorded as such. Change requests still waiting (no page was finished
        after them): one more turn when the work went on to its end, nothing when it was stopped or failed."""
        cid = task.meta.get("canvas_id") if self.canvas is not None else None
        b = self.canvas.get(owner_id, cid) if cid else None
        if b is None or task.meta.get("stop_requested") == "replace":
            return                                     # (replaced: the requests travel with the turn that replaced it)
        if not ok:
            self._canvas_drop_steers(owner_id, task)
        elif b.pending_steers():
            self._canvas_apply_steers(owner_id, cid)

    def _canvas_activity(self, owner_id: str, task: Task, kind: str, text: str, tool_status: Any,
                         details: Any, extra: Any = None) -> None:
        cid = task.meta["canvas_id"]
        if kind in ("draft", "writes"):
            # of the built-in page builder (harness/canvas/runner.py): for this user's screens, kept nowhere
            b = self.canvas.get(owner_id, cid)
            extra = extra if isinstance(extra, dict) else {}
            if b is None or task.done:
                return
            if kind == "writes":
                files = extra.get("files")
                if isinstance(files, list) and all(isinstance(f, str) for f in files):
                    self._canvas_tell(owner_id, "on_host_canvas_writes", cid, list(files))
                return
            # a draft: only of a page the board lists and has not shown yet. A page the user can see stays as it
            # is until its new version is whole
            page = next((p for p in b.pages if p.file == extra.get("file")), None)
            seq, doc = extra.get("seq"), extra.get("html")
            if page is not None and not page.ready and isinstance(seq, int) and isinstance(doc, str):
                self._canvas_tell(owner_id, "on_host_canvas_draft", cid,
                                  {"id": page.page_id, "page": page.index, "seq": seq, "html": doc})
            return
        if kind == "plan":
            from alicization.harness.canvas.hub import plan_entries
            b = self.canvas.get(owner_id, cid)
            entries = plan_entries(text)
            if b is not None and entries and b.set_plan(entries, self.clock()):
                self.canvas.save(b)
                self._notify_canvas(owner_id, cid)
        elif kind == "tool" and tool_status == "completed" and _attr(details, "tool_kind") == "edit":
            ev = self._canvas_nudge.get((owner_id, cid))
            if ev is not None:
                ev.set()                                 # a file was just written: look now, not in 400 ms

    def _canvas_finish(self, owner_id: str, task: Task) -> dict[str, Any] | None:
        """The task's turn ended: one last scan (a page written in its final step counts as finished without
        waiting for a second look). Returns the facts the result announcement may mention, or None."""
        cid = task.meta.get("canvas_id") if self.canvas is not None else None
        if not cid:
            return None
        try:
            self.canvas.scan_io(owner_id, cid, final=True)
            self._canvas_publish(owner_id, cid, boundary=False)
        except Exception:  # noqa: BLE001
            log.exception("final canvas scan failed for %s", cid)
        b = self.canvas.get(owner_id, cid)
        if b is None:
            return None
        done, total = b.progress()
        return {"canvas_id": cid, "title": b.title, "pages_ready": done, "pages_total": total}

    def _notify_canvas(self, owner_id: str, canvas_id: str) -> None:
        self._canvas_tell(owner_id, "on_host_canvas", canvas_id)

    def _canvas_tell(self, owner_id: str, method: str, *args: Any) -> None:
        """Call ``method`` on every conversation of this user that has it (and on nobody else's)."""
        st = self._owners.get(owner_id)
        if st is None:
            return
        for rt in list(st.subscribers):
            fn = getattr(rt, method, None)
            if fn is not None:
                try:
                    fn(*args)
                except Exception:  # noqa: BLE001
                    log.exception("canvas listener failed")

    def canvas_boards(self, owner_id: str) -> list[Any]:
        return self.canvas.boards(owner_id or "default") if self.canvas is not None else []

    def canvas_board(self, owner_id: str, canvas_id: str | None) -> Any:
        return self.canvas.get(owner_id or "default", canvas_id) if self.canvas is not None else None

    def canvas_document(self, owner_id: str, canvas_id: str, index: int, rev: int | None = None,
                        page_id: str | None = None) -> Any:
        if self.canvas is None:
            return None
        return self.canvas.document(owner_id or "default", canvas_id, index, rev, page_id)

    def delete_canvas_page(self, owner_id: str, canvas_id: str, index: int) -> Any:
        """Remove one page (0-based) from a canvas at the user's word; the page that was removed, or None."""
        if self.canvas is None:
            return None
        gone = self.canvas.delete_page(owner_id or "default", canvas_id, index)
        if gone is not None:
            self._notify_canvas(owner_id or "default", canvas_id)
        return gone

    # ------------------------------------------------------------------ control APIs
    def owner_tasks(self, owner_id: str) -> list[Task]:
        st = self._owners.get(owner_id or "default")
        return list(st.ledger.tasks()) if st is not None else []

    def get_task(self, owner_id: str, task_id: str) -> Task | None:
        st = self._owners.get(owner_id or "default")
        return st.ledger.get(task_id) if st is not None else None

    def update_task_meta(self, owner_id: str, task_id: str, **meta: Any) -> Task | None:
        st = self._owners.get(owner_id or "default")
        if st is None or st.ledger.get(task_id) is None:
            return None
        return st.ledger.update(task_id, **meta)

    async def stop_task(self, owner_id: str, task_id: str, source: str) -> dict[str, Any]:
        st = self._owner(owner_id)
        owner_id = st.owner_id                       # (the name the owner is kept under: the canvas is read by it)
        t = st.ledger.get(task_id)
        if t is None:
            return {"status": "not_found", "task_id": task_id}
        live = self._canvas_task_now(owner_id, t, source)        # harness/canvas
        if live is not None:
            return {**await self.stop_task(owner_id, live.task_id, source), "canvas_id": t.meta["canvas_id"]}
        if t.done:
            # Remove any buffered undelivered result for this task
            before = len(st.pending_results)
            st.pending_results = [x for x in st.pending_results if x.get("task_id") != task_id]
            if len(st.pending_results) < before:
                self.mark_task_announced(owner_id, task_id)
                return {"status": "dismissed", "task_id": task_id, "task_status": t.status}
            return {"status": "already_finished", "task_id": task_id, "task_status": t.status}
        if not self._canvas_replaced(t):             # (replaced already: it stays that, whoever stops it once more)
            st.ledger.update(task_id, stop_requested=source)
        self._canvas_drop_steers(owner_id, t)        # (whichever way the stop goes from here)
        job_ref = t.meta.get("job_ref")
        sid = t.meta.get("session_id")
        if not job_ref:
            st.ledger.update(task_id, "cancelled", summary="stopped before it started")
            self._persist_task(owner_id, st.ledger.get(task_id))
            await self._canvas_stop_replaced(owner_id, t)        # harness/canvas
            return {"status": "stopped", "task_id": task_id}
        try:
            backend, _ = self._resolve_backend_by_key(
                owner_id,
                t.meta.get("backend_key"),
                t.meta.get("backend"),
                allow_offline_remote=True,
)
            r = await backend.cancel(sid, job_ref)
        except Exception as exc:  # noqa: BLE001
            return {"status": "error", "task_id": task_id, "error": f"{type(exc).__name__}: {exc}"[:200]}
        if r == "stopped":
            self._withdraw_task_permissions(owner_id, task_id, reason="stopped")
            st.ledger.update(task_id, "cancelled", summary="stopped")
            self._persist_task(owner_id, st.ledger.get(task_id))
        elif r == "stopping":
            st.ledger.update(task_id, "stopping")
        return {"status": r, "task_id": task_id}

    async def resolve_permission(self, owner_id: str, request_id: str, decision: str, source: str) -> dict[str, Any]:
        st = self._owner(owner_id)
        hp = st.permissions.get(request_id)
        if hp is None:
            return {"status": "not_found", "request_id": request_id, "pending": list(st.permissions) or None}
        if hp.task_id:
            t_cur = st.ledger.get(hp.task_id)
            if t_cur is None or t_cur.done:
                self._forget_permission(owner_id, request_id, reason="task_finished")
                return {
                    "status": "withdrawn",
                    "request_id": request_id,
                    "decision": decision,
                    "note": "task already finished",
                }
        try:
            backend, _ = self._resolve_backend_by_key(
                owner_id,
                hp.backend_key,
                hp.backend,
                allow_offline_remote=True,
)
            res = await backend.respond_permission(request_id, decision)
        except Exception as exc:  # noqa: BLE001
            return {"status": "error", "request_id": request_id, "error": f"{type(exc).__name__}: {exc}"[:200]}
        status = _attr(res, "status", "delivered")
        if status == "delivered" and decision == "deny" and hp.task_id:
            st.ledger.update(hp.task_id, denied=(hp.title or "an operation")[:200], denied_by=source)
        if status == "delivered":
            for rt in list(st.subscribers):      # every conversation of this user: one of them may not have seen it
                told = getattr(rt, "on_host_permission_answered", None)
                if told is not None:
                    told(request_id, decision, source)
        if status in ("delivered", "already_resolved", "expired", "withdrawn", "not_found"):
            self._forget_permission(owner_id, request_id, reason=f"answered:{source}" if status == "delivered" else status)
        out: dict[str, Any] = {"status": status, "request_id": request_id, "decision": decision}
        if _attr(res, "reason"):
            out["note"] = _attr(res, "reason")
        return out

    # ------------------------------------------------------------------ query / snapshot
    def active_batch_count(self, owner_id: str, batch_id: str | None) -> int:
        """How many tasks sharing ``batch_id`` are still running/queued/waiting_permission."""
        if not batch_id:
            return 0
        st = self._owners.get(owner_id)
        if st is None:
            return 0
        return sum(1 for t in st.ledger.tasks(active_only=True) if t.meta.get("batch_id") == batch_id)

    def task_snapshot(
        self,
        owner_id: str,
        *,
        task_id: str | None = None,
        include_finished: bool = False,
        detail: bool = False,
) -> dict[str, Any]:
        st = self._owner(owner_id)
        now = self.clock()
        if task_id:
            t = st.ledger.get(task_id)
            if t is None:
                return {"status": "not_found", "task_id": task_id}
            ring = list(st.activities.get(task_id, ()))[-5:]
            perms = [
                {"request_id": p.request_id, "action": p.title[:160]}
                for p in st.permissions.values()
                if p.task_id == task_id
            ]
            item: dict[str, Any] = {
                "task_id": t.task_id,
                "title": t.title,
                "backend": t.meta.get("backend") or "",
                "status": t.status,
                "session_id": t.meta.get("session_id"),
                "elapsed_s": round(max(0.0, (t.updated_at if t.done else now) - t.created_at), 1),
                "summary": (t.meta.get("conclusion") or t.summary)[:400],
                "recent_activity": ring,
                "pending_permissions": perms,
            }
            if detail:
                full = t.meta.get("conclusion") or t.detail or t.summary
                if full:
                    item["detail"] = describe.clamp_conclusion(full, DETAIL_TOOL_MAX_CHARS)
            return {"status": "ok", "task": item}

        tasks = []
        for t in st.ledger.tasks(active_only=not include_finished)[-10:]:
            ring = list(st.activities.get(t.task_id, ()))[-2:]
            row: dict[str, Any] = {
                "task_id": t.task_id,
                "title": t.title,
                "backend": t.meta.get("backend") or "",
                "status": t.status,
                "session_id": t.meta.get("session_id"),
                "elapsed_s": round(max(0.0, (t.updated_at if t.done else now) - t.created_at), 1),
                "summary": t.summary[:160],
            }
            if ring:
                row["latest_activity"] = ring[-1]
            tasks.append(row)
        perms = [
            {"request_id": p.request_id, "task_id": p.task_id, "backend": p.backend, "action": p.title[:160]}
            for p in st.permissions.values()
        ]
        return {
            "status": "ok",
            "backends": self.available_backends(owner_id),
            "tasks": tasks,
            "pending_permissions": perms,
        }

    def ledger_tasks_for_panel(self, owner_id: str) -> list[dict[str, Any]]:
        st = self._owner(owner_id)
        out = []
        for t in reversed(list(st.ledger._tasks.values())):
            d = t.to_dict()
            ring = list(st.activities.get(t.task_id, ()))[-5:]
            if ring:
                d["recent_activity"] = ring
            if t.meta.get("session_id"):
                d["session_id"] = t.meta["session_id"]
            out.append(d)
        return out

    def _persist_task(self, owner_id: str, t: Task | None) -> None:
        if t is None:
            return
        self.store.upsert(
            {
                "task_id": t.task_id,
                "owner_id": owner_id,
                "backend": t.meta.get("backend") or "",
                "backend_key": t.meta.get("backend_key"),
                "acp_session_id": t.meta.get("session_id"),
                "job_ref": t.meta.get("job_ref"),
                "cwd": t.meta.get("cwd"),
                "mode": t.meta.get("mode"),
                "status": t.status,
                "title": t.title,
                "summary": t.summary,
                "detail": t.detail,
                "batch_id": t.meta.get("batch_id"),
                "origin_turn": t.meta.get("origin_turn"),
                "created_at": t.created_at,
                "updated_at": t.updated_at,
            }
)

    def _notify_change(self, owner_id: str, kind: str) -> None:
        st = self._owners.get(owner_id)
        if st is None:
            return
        for rt in list(st.subscribers):
            rt._changed(kind)

    def _spawn(self, coro: Any) -> asyncio.Task[Any]:
        t = asyncio.get_running_loop().create_task(coro)
        self._bg_tasks.add(t)
        t.add_done_callback(self._bg_tasks.discard)
        return t

    async def shutdown(self) -> None:
        """Full server shutdown: cancel pumps, close local registry & SQLite store."""
        if self._closed:
            return
        self._closed = True
        for t in list(self._pumps.values()) + list(self._bg_tasks):
            t.cancel()
        if self._pumps or self._bg_tasks:
            await asyncio.gather(*list(self._pumps.values()), *list(self._bg_tasks), return_exceptions=True)
        self._pumps.clear()
        if self.registry is not None:
            with contextlib.suppress(Exception):
                await self.registry.close()
        if self.canvas is not None:
            self._canvas_steers.close()
            self.canvas.close()
        self.store.close()
