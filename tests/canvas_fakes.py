"""Test doubles for the canvas tests: a scripted background-agent backend and a recording runtime."""

from __future__ import annotations

import asyncio
import itertools
import os
from typing import Any

from alicization.harness.backends.types import BackendCapabilities, BackendEvent, BackendSession, Receipt


class FakeStream:
    def __init__(self, backend: "FakeBackend"):
        self.q: asyncio.Queue = asyncio.Queue()
        backend.streams.append(self)

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = await self.q.get()
        if item is None:
            raise StopAsyncIteration
        return item


class FakeBackend:
    """Implements the ``BackendAdaptor`` surface ``AgentTaskHost`` uses. Tests drive it with ``emit`` and by
    writing files into ``cwd_of(session)``; nothing happens on its own."""

    def __init__(self, name: str = "fake"):
        self.name = name
        self.streams: list[FakeStream] = []
        self.sessions_: dict[str, BackendSession] = {}
        self.prompts: list[dict[str, Any]] = []          # every prompt() call
        self.cancels: list[tuple[str, str | None]] = []
        self._ids = itertools.count(1)
        self.active: dict[str, str] = {}                 # session id -> running job
        self.permission_policy: Any = None

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities()

    def is_api_key_billing(self) -> bool:
        return False

    async def create_session(self, cwd: str | None = None) -> BackendSession:
        sid = f"s{next(self._ids)}"
        s = BackendSession(id=sid, backend=self.name, cwd=cwd or os.getcwd())
        self.sessions_[sid] = s
        return s

    def sessions(self) -> list[dict]:
        return [{"id": sid, "state": "busy" if sid in self.active else "idle"} for sid in self.sessions_]

    async def prompt(self, session: Any, text: str, *, replace: bool = False) -> Receipt:
        sid = session.id if isinstance(session, BackendSession) else session
        job = f"{self.name}-job-{next(self._ids)}"
        self.prompts.append({"session": sid, "text": text, "replace": replace, "job": job})
        if replace and sid in self.active:
            old = self.active.pop(sid)
            self.cancels.append((sid, old))
            self.emit(BackendEvent("turn_error", self.name, sid, old, error="cancelled", stop_reason="cancelled"))
        self.active[sid] = job
        self.emit(BackendEvent("turn_started", self.name, sid, job))
        return Receipt("accepted", job_ref=job, session_id=sid)

    def events(self, session: Any = None):
        return FakeStream(self)

    async def cancel(self, session: Any, job_ref: str | None = None) -> str:
        sid = session.id if isinstance(session, BackendSession) else session
        self.cancels.append((sid, job_ref))
        job = self.active.pop(sid, None)
        if job:
            self.emit(BackendEvent("turn_error", self.name, sid, job, error="cancelled", stop_reason="cancelled"))
        return "stopping"

    async def respond_permission(self, request_id: str, decision: str) -> Any:
        return {"status": "delivered"}

    def is_busy(self, session: Any) -> bool:
        sid = session.id if isinstance(session, BackendSession) else session
        return sid in self.active

    async def close(self) -> None:
        for s in self.streams:
            s.q.put_nowait(None)

    # ---- test drivers
    def emit(self, ev: BackendEvent) -> None:
        for s in self.streams:
            s.q.put_nowait(ev)

    def cwd_of(self, sid: str) -> str:
        return self.sessions_[sid].cwd

    def finish(self, sid: str, summary: str = "done") -> None:
        job = self.active.pop(sid)
        self.emit(BackendEvent("turn_complete", self.name, sid, job, stop_reason="end_turn", summary=summary))


class FakeRegistry:
    def __init__(self, backend: FakeBackend):
        self.backend = backend
        self.default_name = backend.name

    def names(self) -> list[str]:
        return [self.backend.name]

    def get(self, name: str | None = None) -> FakeBackend:
        if name not in (None, self.backend.name):
            raise KeyError(name)
        return self.backend

    async def close(self) -> None:
        await self.backend.close()


class FakeRuntime:
    """Stands in for a conversation's ``HarnessRuntime`` as an ``AgentTaskHost`` subscriber."""

    def __init__(self) -> None:
        self.notifications: list[dict[str, Any]] = []
        self.canvas_changes: list[str] = []
        self.changes: list[str] = []
        self.permissions: list[Any] = []

    def on_host_notification(self, **kw: Any) -> None:
        self.notifications.append(kw)

    def on_host_permission(self, hp: Any) -> None:
        self.permissions.append(hp)

    def on_host_permission_resolved(self, request_id: str, reason: str) -> None:
        pass

    def on_host_canvas(self, canvas_id: str) -> None:
        self.canvas_changes.append(canvas_id)

    def _changed(self, kind: str) -> None:
        self.changes.append(kind)


async def until(cond, timeout: float = 3.0, step: float = 0.01) -> None:
    """Wait for ``cond()`` (the host works in background tasks)."""
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not cond():
        if loop.time() > end:
            raise AssertionError("condition not reached in time")
        await asyncio.sleep(step)


PAGE = "<!doctype html><html><head><title>{title}</title></head><body><h1>{title}</h1>{body}</body></html>"


def write(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
