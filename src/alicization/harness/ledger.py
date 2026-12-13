"""Task ledger: one row per slow piece of work (web search, background agent task) for one conversation.

Tools create a row and return its id in a receipt; the backend event pump and the search runner update it;
the web panel shows ``snapshot()``. Statuses::

    queued -> running <-> waiting_permission -> completed | failed | cancelled
                      -> stopping (stop requested, waiting for the backend) -> cancelled
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

TERMINAL = frozenset({"completed", "failed", "cancelled"})
STATUSES = frozenset({"queued", "running", "waiting_permission", "stopping"}) | TERMINAL
MAX_SUMMARY = 400


@dataclass
class Task:
    task_id: str
    kind: str                       # search | agent | ...
    title: str
    status: str = "queued"
    summary: str = ""
    detail: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)   # backend, session_id, job_ref, stop_requested, ...

    @property
    def done(self) -> bool:
        return self.status in TERMINAL

    def to_dict(self, detail: bool = False) -> dict[str, Any]:
        d = {"task_id": self.task_id, "kind": self.kind, "title": self.title, "status": self.status,
             "summary": self.summary, "created_at": self.created_at, "updated_at": self.updated_at}
        if self.meta.get("backend"):
            d["backend"] = self.meta["backend"]
        if self.meta.get("cancel_reason"):
            d["reason"] = self.meta["cancel_reason"]      # e.g. permission_denied (the user declined a request)
        if self.meta.get("lookup"):
            d["lookup"] = self.meta["lookup"]             # web_search diagnostics (query, backends, timings)
        if self.meta.get("assumed"):
            d["assumed"] = self.meta["assumed"]           # askback: searched with a provisional condition
        if self.meta.get("assumed_superseded_by"):
            d["superseded_by"] = self.meta["assumed_superseded_by"]   # askback: the user gave the condition
        if detail and self.detail:
            d["detail"] = self.detail
        return d


class TaskLedger:
    def __init__(self, clock: Callable[[], float] = time.time, on_change: Callable[[], None] | None = None,
                 keep: int = 50):
        self._clock = clock
        self._tasks: dict[str, Task] = {}
        self._ids = itertools.count(1)
        self._on_change = on_change
        self.keep = keep

    def create(self, kind: str, title: str, status: str = "queued", **meta: Any) -> str:
        task_id = f"task-{next(self._ids)}"
        now = self._clock()
        self._tasks[task_id] = Task(task_id, kind, (title or kind).strip()[:200], status, created_at=now,
                                    updated_at=now, meta=dict(meta))
        self._trim()
        self._changed()
        return task_id

    def update(self, task_id: str, status: str | None = None, summary: str | None = None,
               detail: str | None = None, **meta: Any) -> Task | None:
        """Change a row. A finished task keeps its terminal status (late events cannot revive it)."""
        t = self._tasks.get(task_id)
        if t is None:
            return None
        if status is not None:
            if status not in STATUSES:
                raise ValueError(f"unknown task status {status!r}")
            if not t.done:
                t.status = status
        if summary is not None:
            t.summary = summary.strip()[:MAX_SUMMARY]
        if detail is not None:
            t.detail = detail
        t.meta.update(meta)
        t.updated_at = self._clock()
        self._changed()
        return t

    def get(self, task_id: str) -> Task | None:
        return self._tasks.get(task_id)

    def find(self, **meta: Any) -> Task | None:
        """Most recent task whose meta matches every given key (e.g. ``job_ref=...``)."""
        for t in reversed(list(self._tasks.values())):
            if all(t.meta.get(k) == v for k, v in meta.items()):
                return t
        return None

    def tasks(self, active_only: bool = False) -> list[Task]:
        return [t for t in self._tasks.values() if not (active_only and t.done)]

    def snapshot(self) -> dict[str, Any]:
        return {"tasks": [t.to_dict() for t in reversed(list(self._tasks.values()))]}

    def _trim(self) -> None:
        if len(self._tasks) <= self.keep:
            return
        for tid in [t.task_id for t in self._tasks.values() if t.done][: len(self._tasks) - self.keep]:
            self._tasks.pop(tid, None)

    def _changed(self) -> None:
        if self._on_change is not None:
            try:
                self._on_change()
            except Exception:  # noqa: BLE001 - a UI callback must not break bookkeeping
                pass
