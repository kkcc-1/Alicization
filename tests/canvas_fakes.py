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
        if job_ref is not None and self.active.get(sid) != job_ref:
            return "not_found"                       # (as the real backends: one job is stopped, never another)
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


class QueueingBackend(FakeBackend):
    """A session that runs one turn at a time and queues the rest, as the ACP backend does: ``replace`` puts the
    new turn at the head of the queue and asks the running one to stop, which it has done only when the agent
    says so (``ended``); a turn that waits in the queue is stopped only when it is named."""

    def __init__(self, name: str = "fake"):
        super().__init__(name)
        self.queue: dict[str, list[str]] = {}
        self.started: list[str] = []                     # jobs in the order their turns began

    def _begin(self, sid: str, job: str) -> None:
        self.active[sid] = job
        self.started.append(job)
        self.emit(BackendEvent("turn_started", self.name, sid, job))

    async def prompt(self, session: Any, text: str, *, replace: bool = False) -> Receipt:
        sid = session.id if isinstance(session, BackendSession) else session
        job = f"{self.name}-job-{next(self._ids)}"
        self.prompts.append({"session": sid, "text": text, "replace": replace, "job": job})
        if sid not in self.active:
            self._begin(sid, job)
            return Receipt("accepted", job_ref=job, session_id=sid)
        if replace:
            self.queue.setdefault(sid, []).insert(0, job)
            self.cancels.append((sid, self.active[sid]))
        else:
            self.queue.setdefault(sid, []).append(job)
        return Receipt("queued", job_ref=job, session_id=sid)

    async def cancel(self, session: Any, job_ref: str | None = None) -> str:
        sid = session.id if isinstance(session, BackendSession) else session
        self.cancels.append((sid, job_ref))
        if job_ref in self.queue.get(sid, []):
            self.queue[sid].remove(job_ref)
            self.emit(BackendEvent("turn_error", self.name, sid, job_ref, error="cancelled", stop_reason="cancelled"))
            return "stopped"
        if sid not in self.active or (job_ref is not None and self.active[sid] != job_ref):
            return "not_found"
        return "stopping"

    def ended(self, sid: str, summary: str | None = None) -> None:
        """The agent reports the end of the running turn (``summary``: it finished; else it was stopped); the
        next one in the queue begins."""
        job = self.active.pop(sid)
        if summary is None:
            self.emit(BackendEvent("turn_error", self.name, sid, job, error="cancelled", stop_reason="cancelled"))
        else:
            self.emit(BackendEvent("turn_complete", self.name, sid, job, stop_reason="end_turn", summary=summary))
        if self.queue.get(sid):
            self._begin(sid, self.queue[sid].pop(0))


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


class FakeFloor:
    """Stands in for ``core.canvas_hooks.FloorView``: a clock and the user's speech, moved by the test."""

    def __init__(self) -> None:
        self.t = 100.0
        self.last_sound = 0.0
        self.speech = 0
        self.is_free = True
        self.is_suppressed = False
        self.is_crisis = False
        self.halted = False                       # the user pressed "stop the reply" and has not spoken since
        self.turn_marks: dict[str, int] = {}      # turn id -> speech count when that turn ended
        self.assistant_end = 0.0                  # when her last reply finished playing
        self.user_seen = 100.0                    # when the user last spoke to her or touched the page

    def now(self) -> float:
        return self.t

    def free(self) -> bool:
        return self.is_free and not self.halted

    def stopped(self) -> bool:
        return self.halted

    def quiet_s(self) -> float:
        return self.t - self.last_sound

    def speech_seq(self) -> int:
        return self.speech

    def turn_speech_seq(self, turn_id: str) -> int | None:
        return self.turn_marks.get(turn_id)

    def since_assistant_s(self) -> float:
        return self.t - self.assistant_end

    def user_idle_s(self) -> float:
        return self.t - self.user_seen

    def user_speaks(self) -> None:
        self.speech += 1
        self.last_sound = self.t

    def suppressed(self) -> bool:
        return self.is_suppressed or self.is_crisis

    def crisis(self) -> bool:
        return self.is_crisis


def canvas_stack(tmp_path, canvas: dict[str, Any] | None = None, harness: dict[str, Any] | None = None,
                 backend: Any = None, **host_kw: Any):
    """A real ``HarnessRuntime`` with the canvas on, over a real ``AgentTaskHost`` and a scripted backend.
    ``harness``: more of ``controller.harness``. Returns (runtime, host, hub, backend, floor)."""
    from alicization.harness.agent_host import AgentTaskHost
    from alicization.harness.canvas.hub import CanvasHub
    from alicization.harness.runtime import HarnessRuntime

    be = backend or FakeBackend()
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    cv = {"enabled": True, "scan_ms": 50, **(canvas or {})}
    hub = CanvasHub(cv, root=str(ws / "canvas"), store_dir=str(tmp_path / "store"),
                    state_path=str(tmp_path / "agents.sqlite3"))
    host = AgentTaskHost(FakeRegistry(be), state_path=str(tmp_path / "agents.sqlite3"), default_cwd=str(ws),
                         allowed_cwd_roots=[str(ws)], canvas=hub, **host_kw)
    rt = HarnessRuntime({"enabled": True, "canvas": cv, "background_agents": {"enabled": True}, **(harness or {})},
                        agent_host=host)
    host.attach(rt.user_id, rt)
    floor = FakeFloor()
    rt.canvas_session.floor = floor
    return rt, host, hub, be, floor


async def make_canvas(rt, host, be, titles: list[str], ready: int | None = None, notes: Any = None,
                      page_notes: list[Any] | None = None, origin_turn: str | None = None) -> str:
    """Start a canvas through the host and let its agent write ``titles`` (the first ``ready`` finished).
    ``notes``: the same for every page; ``page_notes``: one entry per page."""
    import json
    import os

    r = host.submit_handoff(rt.user_id, "pages", title="Deck", deliverable="canvas", origin_turn=origin_turn)
    cid = r["canvas_id"]
    await until(lambda: be.prompts)
    d = be.cwd_of(be.prompts[-1]["session"])
    n = len(titles) if ready is None else ready
    write(os.path.join(d, "manifest.json"), json.dumps({"title": "光合作用入门", "pages": [
        {"file": f"page-{i + 1}.html", "title": t,
         **({"notes": page_notes[i]} if page_notes is not None else {"notes": notes} if notes is not None else {})}
        for i, t in enumerate(titles)]}))
    for i, t in enumerate(titles[:n]):
        write(os.path.join(d, f"page-{i + 1}.html"), PAGE.format(title=t, body="<p>…</p>"))
    b = host.canvas_board(rt.user_id, cid)
    await until(lambda: len(b.pages) == len(titles) and sum(p.ready for p in b.pages) == n)
    return cid


def views(cs) -> list[dict[str, Any]]:
    """The ``canvas.view`` events a canvas session has queued, without their running numbers."""
    return [{k: v for k, v in ev.items() if k != "seq"} for ev in cs.drain_views()]
