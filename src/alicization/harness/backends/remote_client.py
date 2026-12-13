"""RemoteClientAcpBackend: server-side BackendAdaptor backed by the Electron desktop app over WebSocket.

Implements the exact same ``BackendAdaptor`` interface as ``AcpBackend``, translating
``create_session`` / ``resume_session`` / ``prompt`` / ``cancel`` / ``respond_permission``
into asynchronous ``client_agent.command`` frames over the session WebSocket and normalizing
inbound ``client_agent.event`` frames into ``BackendEvent`` streams.

Completely decoupled from synchronous ``client_tools`` (no 60s timeout, never cancelled on reply barge-in).
Includes boot-generation sequence tracking, reconnect sender rebinding, overall turn timeout watchdog,
and disconnect grace expiration so remote tasks can never hang indefinitely.
"""

from __future__ import annotations

import asyncio
import collections
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from alicization.harness.backends import describe
from alicization.harness.backends.acp import BackendError
from alicization.harness.backends.types import (
    BackendCapabilities,
    BackendEvent,
    BackendSession,
    CancelResult,
    PermissionDetails,
    PermissionOption,
    PreflightReport,
    Receipt,
)
from alicization.harness.permissions import ResolveResult

MAX_REMOTE_TEXT_CHARS = 32_768


class _RemoteEventStream:
    _END = object()

    def __init__(self, owner: RemoteClientAcpBackend, session_id: str | None):
        self._owner = owner
        self.session_id = session_id
        self.queue: asyncio.Queue[Any] = asyncio.Queue()
        owner._subscribers.append(self)
        if owner._closed:
            self.queue.put_nowait(self._END)

    def __aiter__(self) -> _RemoteEventStream:
        return self

    async def __anext__(self) -> BackendEvent:
        item = await self.queue.get()
        if item is self._END:
            self._detach()
            raise StopAsyncIteration
        return item

    def end(self) -> None:
        self.queue.put_nowait(self._END)

    def _detach(self) -> None:
        if self in self._owner._subscribers:
            self._owner._subscribers.remove(self)

    async def aclose(self) -> None:
        self._detach()


class RemoteClientAcpBackend:
    """Proxies one desktop-hosted ACP agent (e.g. local Claude / Codex / AGY on user's PC)."""

    def __init__(
        self,
        name: str,
        *,
        device_id: str,
        send_command: Callable[[dict[str, Any]], Awaitable[None]],
        boot_id: str | None = None,
        auth_kind: str | None = None,
        workspaces: list[str] | None = None,
        command_timeout_s: float = 30.0,
        turn_timeout_s: float = 1800.0,
        disconnect_grace_s: float = 180.0,
):
        self.name = name
        self.device_id = device_id
        self.boot_id = boot_id
        self._send = send_command
        self.connected = True
        self._auth_kind = auth_kind
        self.workspaces = list(workspaces or [])
        self.command_timeout_s = command_timeout_s
        self.turn_timeout_s = turn_timeout_s
        self.disconnect_grace_s = disconnect_grace_s
        self._caps = BackendCapabilities(steering="queued", image_input=False, permission_forwarding=True)
        self._pending_cmds: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._sessions: dict[str, dict[str, Any]] = {}
        self._subscribers: list[_RemoteEventStream] = []
        self._turn_timers: dict[str, asyncio.Task[None]] = {}
        self._disconnect_timer: asyncio.Task[None] | None = None
        self._last_seq: int = 0
        self._closed = False
        self.recent_events: collections.deque[BackendEvent] = collections.deque(maxlen=200)

    @property
    def last_seq(self) -> int:
        return self._last_seq

    def reset_seq_for_new_boot(self, boot_id: str | None) -> None:
        """Desktop main process restarted: reset expected seq watermark, cancel stale timers, and close old sessions."""
        self.boot_id = boot_id
        self._last_seq = 0
        for t in list(self._turn_timers.values()):
            if not t.done():
                t.cancel()
        self._turn_timers.clear()
        for s in self._sessions.values():
            s["state"] = "closed"
            s["active_job"] = None
            s["queued_jobs"] = []

    def close_session_local(self, sid: str) -> list[str]:
        """Close local tracking and cancel all timers for one session lost during reconciliation."""
        s = self._sessions.get(sid)
        if s is None:
            return []
        jobs: list[str] = []
        active = s.get("active_job")
        if isinstance(active, str) and active:
            jobs.append(active)
            self._cancel_turn_timer(active)
        for qj in list(s.get("queued_jobs") or []):
            if isinstance(qj, str) and qj:
                jobs.append(qj)
                self._cancel_turn_timer(qj)
        s["state"] = "closed"
        s["active_job"] = None
        s["queued_jobs"] = []
        return jobs

    def rebind_sender(self, send_command: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
        """Swap WebSocket sender transparently after desktop client reconnects."""
        self._send = send_command
        self.connected = True
        if self._disconnect_timer is not None and not self._disconnect_timer.done():
            self._disconnect_timer.cancel()
        self._disconnect_timer = None

    def mark_disconnected(self, *, on_grace_expired: Callable[[], None] | None = None) -> None:
        """Mark the underlying WS disconnected so new tasks do not route here and stuck jobs expire."""
        self.connected = False
        for fut in list(self._pending_cmds.values()):
            if not fut.done():
                fut.set_exception(BackendError(f"remote desktop agent {self.name!r} disconnected"))
        self._pending_cmds.clear()
        has_active = any(
            s.get("state") == "busy" or s.get("active_job") or s.get("queued_jobs")
            for s in self._sessions.values()
)
        if has_active and self.disconnect_grace_s > 0:
            if self._disconnect_timer is not None and not self._disconnect_timer.done():
                self._disconnect_timer.cancel()
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return

            async def _grace() -> None:
                await asyncio.sleep(self.disconnect_grace_s)
                if self.connected or self._closed:
                    return
                for sid, s in list(self._sessions.items()):
                    jobs: list[str] = []
                    active = s.get("active_job")
                    if isinstance(active, str) and active:
                        jobs.append(active)
                    for qj in list(s.get("queued_jobs") or []):
                        if isinstance(qj, str) and qj and qj not in jobs:
                            jobs.append(qj)
                    if s.get("state") == "busy" or jobs:
                        s["state"] = "closed"
                        s["active_job"] = None
                        s["queued_jobs"] = []
                        for job in jobs:
                            self._cancel_turn_timer(job)
                            self._emit(
                                BackendEvent(
                                    "turn_error",
                                    self.name,
                                    sid,
                                    job,
                                    error="desktop agent disconnected before task completed",
)
)
                if on_grace_expired is not None:
                    on_grace_expired()

            self._disconnect_timer = loop.create_task(_grace())

    def capabilities(self) -> BackendCapabilities:
        return self._caps

    @property
    def auth_status(self) -> dict[str, Any] | None:
        return {"kind": self._auth_kind} if self._auth_kind else None

    def is_api_key_billing(self) -> bool:
        return str(self._auth_kind or "").lower() in ("api_key", "apikey", "api-key", "gateway", "external")

    async def preflight(self) -> PreflightReport:
        return PreflightReport(
            backend=self.name,
            protocol_version=1,
            agent_info={"name": f"desktop:{self.device_id}:{self.name}"},
            agent_capabilities={"loadSession": True, "sessionCapabilities": {"resume": {}}},
            auth_methods=[],
            capabilities=self._caps,
            pid=None,
            auth_status=self.auth_status,
)

    async def _dispatch(self, op: str, payload: dict[str, Any], *, idempotency_key: str | None = None) -> dict[str, Any]:
        if self._closed:
            raise BackendError(f"remote backend {self.name!r} is closed")
        if not self.connected:
            raise BackendError(f"remote desktop agent {self.name!r} is offline")
        cmd_id = f"ca_{secrets.token_hex(6)}"
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        self._pending_cmds[cmd_id] = fut
        # Use `agent_session_id` internally so controller `_emit`'s conversation `session_id` never collides!
        wire_payload = dict(payload)
        agent_sid = wire_payload.pop("session_id", None)
        try:
            await self._send(
                {
                    "command_id": cmd_id,
                    "idempotency_key": idempotency_key or cmd_id,
                    "op": op,
                    "backend": self.name,
                    "agent_session_id": agent_sid,
                    **wire_payload,
                }
)
            return await asyncio.wait_for(fut, self.command_timeout_s)
        except asyncio.TimeoutError as exc:
            raise BackendError(f"remote desktop agent {self.name!r} timed out on {op}") from exc
        finally:
            self._pending_cmds.pop(cmd_id, None)

    async def create_session(self, cwd: str | None = None, *, idempotency_key: str | None = None) -> BackendSession:
        # Never force a server-local cwd onto the desktop; None lets desktop select from its approved whitelist.
        r = await self._dispatch("session_open", {"cwd": cwd}, idempotency_key=idempotency_key)
        if r.get("status") != "ok" or not r.get("session_id"):
            raise BackendError(f"remote {self.name!r} session_open failed: {r.get('error') or r.get('status')}")
        sid = str(r["session_id"])
        eff_cwd = str(r.get("cwd") or cwd or "")
        self._sessions[sid] = {"id": sid, "cwd": eff_cwd, "state": "idle", "active_job": None, "queued_jobs": []}
        return BackendSession(id=sid, backend=self.name, cwd=eff_cwd, mode_asks=True, mode_selected="default")

    async def resume_session(self, session_id: str, cwd: str | None = None, *, idempotency_key: str | None = None) -> BackendSession:
        r = await self._dispatch("session_resume", {"session_id": session_id, "cwd": cwd}, idempotency_key=idempotency_key)
        if r.get("status") != "ok":
            raise BackendError(f"remote {self.name!r} session_resume failed: {r.get('error') or r.get('status')}")
        eff_cwd = str(r.get("cwd") or cwd or "")
        self._sessions[session_id] = {"id": session_id, "cwd": eff_cwd, "state": "idle", "active_job": None, "queued_jobs": []}
        return BackendSession(id=session_id, backend=self.name, cwd=eff_cwd, mode_asks=True, mode_selected="default")

    async def prompt(
        self,
        session: BackendSession | str,
        text: str,
        *,
        replace: bool = False,
        idempotency_key: str | None = None,
) -> Receipt:
        sid = session.id if isinstance(session, BackendSession) else session
        r = await self._dispatch(
            "prompt",
            {"session_id": sid, "text": text, "replace": bool(replace)},
            idempotency_key=idempotency_key,
)
        status = str(r.get("status") or "rejected")
        if status not in ("accepted", "queued", "rejected"):
            status = "rejected"
        job = r.get("job_ref")
        if status == "accepted" and isinstance(job, str) and job:
            if sid in self._sessions:
                self._sessions[sid]["state"] = "busy"
                self._sessions[sid]["active_job"] = job
            self._arm_turn_timer(sid, job)
        elif status == "queued" and isinstance(job, str) and job:
            # Queued behind an active turn: do NOT overwrite active_job or arm turn_timeout_s until turn_started.
            if sid in self._sessions:
                q = self._sessions[sid].setdefault("queued_jobs", [])
                if job not in q:
                    q.append(job)
                self._sessions[sid]["state"] = "busy"
        return Receipt(
            status=status,  # type: ignore[arg-type]
            job_ref=job,
            session_id=r.get("session_id") or sid,
            note=r.get("error") or r.get("note"),
)

    async def cancel(self, session: BackendSession | str, job_ref: str | None = None) -> CancelResult:
        sid = session.id if isinstance(session, BackendSession) else session
        r = await self._dispatch("cancel", {"session_id": sid, "job_ref": job_ref})
        st = str(r.get("status") or "not_found")
        if st == "stopped":
            self._cancel_turn_timer(job_ref)
            if sid in self._sessions and job_ref:
                q = self._sessions[sid].get("queued_jobs")
                if isinstance(q, list) and job_ref in q:
                    q.remove(job_ref)
        return st if st in ("stopping", "stopped", "not_found") else "not_found"  # type: ignore[return-value]

    async def respond_permission(self, request_id: str, decision: str) -> ResolveResult:
        r = await self._dispatch("permission_respond", {"request_id": request_id, "decision": decision})
        st = str(r.get("status") or "not_found")
        return ResolveResult(st, request_id, decision=decision, reason=r.get("error"))  # type: ignore[arg-type]

    def events(self, session: BackendSession | str | None = None) -> AsyncIterator[BackendEvent]:
        sid = session.id if isinstance(session, BackendSession) else session
        return _RemoteEventStream(self, sid)

    def sessions(self) -> list[dict[str, Any]]:
        return list(self._sessions.values())

    def is_busy(self, session: BackendSession | str) -> bool:
        sid = session.id if isinstance(session, BackendSession) else session
        return (self._sessions.get(sid) or {}).get("state") == "busy"

    def _arm_turn_timer(self, sid: str, job: str) -> None:
        if self.turn_timeout_s <= 0:
            return
        self._cancel_turn_timer(job)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _timeout() -> None:
            await asyncio.sleep(self.turn_timeout_s)
            if self._closed:
                return
            self._turn_timers.pop(job, None)
            if sid in self._sessions and self._sessions[sid].get("active_job") == job:
                q = self._sessions[sid].get("queued_jobs") or []
                self._sessions[sid]["state"] = "busy" if q else "idle"
                self._sessions[sid]["active_job"] = None
            if self.connected and not self._closed:
                # Best-effort cancel so the remote desktop ACP turn does not keep executing or emit late side effects.
                async def _best_effort_cancel() -> None:
                    try:
                        await self.cancel(sid, job)
                    except Exception:  # noqa: BLE001
                        pass

                loop.create_task(_best_effort_cancel())
            self._emit(
                BackendEvent(
                    "turn_error",
                    self.name,
                    sid,
                    job,
                    error=f"remote agent turn timed out after {int(self.turn_timeout_s)}s",
)
)

        self._turn_timers[job] = loop.create_task(_timeout())

    def _cancel_turn_timer(self, job: str | None) -> None:
        if not job:
            return
        t = self._turn_timers.pop(job, None)
        if t is not None and not t.done():
            t.cancel()

    def _emit(self, be: BackendEvent) -> None:
        self.recent_events.append(be)
        for sub in list(self._subscribers):
            if sub.session_id is None or sub.session_id == be.session_id:
                sub.queue.put_nowait(be)

    # -- inbound from WebSocket --------------------------------------------------------------

    def on_receipt(self, receipt: dict[str, Any]) -> bool:
        cmd_id = receipt.get("command_id")
        fut = self._pending_cmds.get(cmd_id) if isinstance(cmd_id, str) else None
        if fut is None or fut.done():
            return False
        fut.set_result(receipt)
        return True

    def on_event(self, ev: dict[str, Any]) -> bool:
        seq = ev.get("seq")
        if isinstance(seq, int):
            if seq <= self._last_seq:
                return False  # deduplicate replayed event on reconnect
            self._last_seq = seq
        etype = str(ev.get("event_type") or "")
        sid = ev.get("session_id")
        job = ev.get("job_ref")
        payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
        if sid and sid in self._sessions:
            s = self._sessions[sid]
            q = s.setdefault("queued_jobs", [])
            if etype == "turn_started":
                if job in q:
                    q.remove(job)
                s["state"] = "busy"
                s["active_job"] = job
                if isinstance(job, str) and job:
                    self._arm_turn_timer(sid, job)
            elif etype in ("turn_complete", "turn_error"):
                if job in q:
                    q.remove(job)
                if s.get("active_job") == job:
                    s["active_job"] = None
                    s["state"] = "busy" if q else "idle"
            elif etype == "session_closed":
                s["state"] = "closed"
                active = s.get("active_job")
                if isinstance(active, str) and active:
                    self._cancel_turn_timer(active)
                for qj in list(q):
                    self._cancel_turn_timer(qj)
                s["active_job"] = None
                q.clear()
        elif etype == "turn_started" and isinstance(sid, str) and isinstance(job, str) and job:
            self._arm_turn_timer(sid, job)
        if etype in ("turn_complete", "turn_error", "session_closed"):
            self._cancel_turn_timer(job)

        be: BackendEvent | None = None
        if etype == "turn_started":
            be = BackendEvent("turn_started", self.name, sid, job)
        elif etype == "activity":
            be = BackendEvent(
                "activity",
                self.name,
                sid,
                job,
                kind=payload.get("kind") or "tool",
                text=describe.clean_text(str(payload.get("text") or ""), 400),
                tool_status=payload.get("tool_status"),
)
        elif etype == "progress":
            be = BackendEvent(
                "progress",
                self.name,
                sid,
                job,
                summary=describe.clean_text(str(payload.get("summary") or ""), 300),
)
        elif etype == "permission_request":
            opts = tuple(
                PermissionOption(
                    str(o.get("option_id") or ""),
                    describe.one_line(describe.sanitize_command_for_display(describe.redact(str(o.get("label") or ""))))[:256],
                    o.get("kind") or "other",
)
                for o in (payload.get("options") or [])
                if isinstance(o, dict)
)
            safe_title = describe.one_line(
                describe.sanitize_command_for_display(describe.redact(str(payload.get("title") or "")))
)[:300]
            det = PermissionDetails(
                tool_kind=payload.get("tool_kind"),
                title=safe_title,
)
            be = BackendEvent(
                "permission_request",
                self.name,
                sid,
                job,
                request_id=str(payload.get("request_id") or ""),
                title=safe_title,
                options=opts,
                details=det,
                important=bool(payload.get("important", True)),
                expires_at=payload.get("expires_at"),
)
        elif etype == "permission_resolved":
            be = BackendEvent(
                "permission_resolved",
                self.name,
                sid,
                job,
                request_id=str(payload.get("request_id") or ""),
                decision=payload.get("decision"),
                outcome=payload.get("outcome"),
)
        elif etype == "turn_complete":
            be = BackendEvent(
                "turn_complete",
                self.name,
                sid,
                job,
                stop_reason=payload.get("stop_reason") or "end_turn",
                summary=describe.redact(str(payload.get("summary") or ""))[:MAX_REMOTE_TEXT_CHARS],
                detail=describe.redact(str(payload.get("detail") or ""))[:MAX_REMOTE_TEXT_CHARS] or None,
)
        elif etype == "turn_error":
            be = BackendEvent(
                "turn_error",
                self.name,
                sid,
                job,
                stop_reason=payload.get("stop_reason"),
                error=describe.redact(str(payload.get("error") or "failed"))[:1000],
                detail=describe.redact(str(payload.get("detail") or ""))[:MAX_REMOTE_TEXT_CHARS] or None,
)
        elif etype == "session_closed":
            be = BackendEvent("session_closed", self.name, sid, error=describe.clean_text(str(payload.get("error") or ""), 500))

        if be is None:
            return False
        self._emit(be)
        return True

    async def close(self) -> None:
        self._closed = True
        self.connected = False
        if self._disconnect_timer is not None and not self._disconnect_timer.done():
            self._disconnect_timer.cancel()
        self._disconnect_timer = None
        for t in list(self._turn_timers.values()):
            if not t.done():
                t.cancel()
        self._turn_timers.clear()
        for fut in list(self._pending_cmds.values()):
            if not fut.done():
                fut.set_exception(BackendError(f"remote backend {self.name!r} closed"))
        self._pending_cmds.clear()
        for sub in list(self._subscribers):
            sub.end()
