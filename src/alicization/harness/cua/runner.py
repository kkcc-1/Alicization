"""The executor itself: the backend ``cua_runner``.

To ``AgentTaskHost`` it is a backend like the others (sessions, ``prompt``, events, ``cancel``,
``respond_permission``). Behind that it owns one machine (a ``Computer``) and runs one turn at a time on it: a desk
has one screen and one pair of hands, so a prompt that arrives while a turn is running is refused, whichever
session it is for. A session keeps what it was asked and what it did, so a follow-up after a finished turn goes on
from there.

One step of a turn:

1. *Look.* Ask the machine whether the user has taken it over; if so nothing is sent until they are done (or the
   turn fails after ``pause_timeout_s``). Then take a new frame.
2. *Decide.* One model call, one decision (``actions.py``). An unusable answer is never carried out; two in a row
   end the turn.
3. *Gate.* ``risk.py`` says whether the action may go ahead, needs the user's yes, or is never done.
4. *Ask* (commit actions only). A request is parked with the permission broker and announced as a
   ``permission_request`` event. Only a one-time approval lets the action through, and only if the screen still
   shows the same target when the answer arrives: the machine is looked at again, and when the target is gone or
   has changed the approval is dropped and the model decides afresh. A denial ends the turn. No answer in time
   ends it as failed. An action that needed a yes needs a new one every time; a repeat says so in its title.
5. *Act*, on the frame the decision (or the approval) was checked against. ``stale_frame`` is answered by looking
   again and trying once more if the target is still there.
6. *Settle*, then start over.

When the model says the task is finished, the screen is looked at once more and a second model call checks the
claim. A claim the check rejects goes back into the history; after ``verify_rejections`` of them the turn fails
and says that completion could not be confirmed.

A turn always ends with exactly one event, ``turn_complete`` or ``turn_error``. Stopping it (``cancel``, ``close``)
sends no further action, drops an action that was decided but not yet handed to the machine, withdraws a parked
request, and says so when an action was already under way. Budgets: model decisions (``max_steps``), one deadline
for everything a turn waits for (``max_seconds``), failed actions in a row, and the same action on a screen that
does not change.

What is kept out of events and of the session history: screenshots, the text that was typed (a model note that
repeats it is scrubbed), and whatever a model provider sent back with an error.

Billing: an endpoint called with an API key is billed by use, so the backend refuses to be built for one unless
``allow_api_key_billing`` is given. It reports no ``is_api_key_billing`` of its own: the host's subscription rule
is about agents that could run on a subscription and stays as it is for those.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import dataclasses
import hashlib
import itertools
import logging
import re
import secrets
import time
from dataclasses import dataclass, field
from typing import Any

from alicization.harness.backends.types import (BackendCapabilities, BackendEvent, BackendSession, PermissionDetails,
                                                 PermissionOption, PreflightReport, Receipt)
from alicization.harness.cua import NAME, RunnerSettings
from alicization.harness.cua.actions import find_element, index_elements
from alicization.harness.cua.model import CuaModel, ModelError, Profile
from alicization.harness.cua.risk import COMMIT, REFUSED, REJECTED, Verdict, classify, target_set
from alicization.harness.cua.types import (STALE_FRAME, UNSUPPORTED, USER_BUSY, Action, ActionResult, Computer,
                                           Element, Observation)
from alicization.harness.llm import LLMConfig
from alicization.harness.permissions import PermissionBroker

log = logging.getLogger(__name__)

INSTRUCTION_CHARS = 4000
INSTRUCTIONS_KEPT = 10
_OPTIONS = (PermissionOption("allow_once", "Allow once", "allow_once"),
            PermissionOption("reject_once", "Deny", "reject_once"))


class _End(Exception):
    """The turn is over: carries the terminal event."""

    def __init__(self, typ: str, **kw: Any):
        super().__init__(typ)
        self.typ, self.kw = typ, kw


@dataclass
class _Session:
    info: BackendSession
    history: collections.deque[str]
    events: asyncio.Queue = field(default_factory=asyncio.Queue)
    instructions: list[str] = field(default_factory=list)
    committed: set[tuple[Any, ...]] = field(default_factory=set)   # commit actions that were carried out
    typed: list[str] = field(default_factory=list)   # what was typed: scrubbed from whatever is said about it
    steps: int = 0                       # numbering of the history's step lines, across turns
    used: int = 0                        # order of last use: the idle session used longest ago is dropped first


@dataclass
class _Job:
    ref: str
    session: _Session
    deadline: float
    task: asyncio.Task[None] | None = None
    finished: bool = False               # its terminal event is out
    cancelled: bool = False
    in_flight: str | None = None         # the note of an action the machine is carrying out right now
    pause_said: bool = False             # the user has been told that the turn waits for them
    announced: set[str] = field(default_factory=set)   # requests whose end has been said


def _label(el: Element | None) -> str | None:
    if el is None:
        return None
    name = " ".join(el.name.split())[:60]
    return f'"{name}"' if name else (" ".join(el.role.split())[:30] or "element")


def _what(action: Action, target: Element | None) -> str:
    """What an action does, in words that hold neither pixels nor the text typed."""
    where = _label(target) or ("at ({:.0f}, {:.0f})".format(*action.point) if action.point else "the screen")
    if action.kind == "click":
        verb = "right-click" if action.button == "right" else "double-click" if action.count == 2 else "click"
        return f"{verb} {where}"
    if action.kind == "type":
        return f"type {len(action.text or '')} characters into {where}" + (" and press Enter" if action.submit else "")
    if action.kind == "wait":
        return f"wait {action.seconds:g} s"
    return action.kind


TYPED_KEPT = 20


def _scrub(text: str, typed: list[str]) -> str:
    """``text`` without anything that was typed (a model's note or summary may repeat it)."""
    for t in typed:
        if len(t) >= 4:
            text = re.sub(re.escape(t), "[text]", text, flags=re.I)
    return text


def _key(action: Action, target: Element | None) -> tuple[Any, ...]:
    """What makes two actions "the same": kind, target (by role and name, else by a coarse position), how."""
    point = action.point
    where: Any = (target.role, target.name) if target is not None else (
        (round(point[0] / 10), round(point[1] / 10)) if point else None)
    return (action.kind, where, action.button, action.count, action.submit,
            hashlib.sha1((action.text or "").encode()).hexdigest() if action.text else None)


def _names(action: Action, obs: Observation) -> list[tuple[str, str]]:
    return sorted((e.role, e.name) for e in target_set(action, obs.elements))


def _same_target(action: Action, old: Observation, new: Observation) -> Action | None:
    """The action re-aimed at ``new`` when that frame still shows what it was aimed at in ``old``, else None.
    An element is the same when role and name are and the boxes overlap; a point is the same when the elements
    under it are, and, where none is known, when the screenshot is unchanged."""
    if action.kind == "wait":
        return action
    aimed = action
    if action.element is not None:
        was = find_element(old.elements, action.element)
        if was is None:
            return None
        now = next((e for e in new.elements if e.role == was.role and e.name == was.name
                    and (was.rect is None or (e.rect is not None and e.rect.overlaps(was.rect)))), None)
        if now is None:
            return None
        aimed = dataclasses.replace(action, element=now.ref)
    before = _names(action, old)
    if before != _names(aimed, new):
        return None
    if not before and old.image != new.image:
        return None
    return aimed


class CuaRunnerBackend:
    """See the module docstring. ``computer``: the machine. ``llm``: the model endpoint (an ``LLMConfig`` or what
    ``LLMConfig.from_dict`` takes). ``broker``: the permission broker to park requests with (the registry's shared
    one, so a panel shows them; its own when none is given). ``transport``: an ``httpx`` transport, for tests.
    ``trace``: set it to a list and every model step appends a record (the development command does)."""

    name = NAME

    def __init__(self, computer: Computer, llm: LLMConfig | dict[str, Any] | str, *,
                 profile: Profile | None = None, settings: RunnerSettings | None = None,
                 allow_api_key_billing: bool = False, broker: PermissionBroker | None = None,
                 transport: Any = None):
        cfg = llm if isinstance(llm, LLMConfig) else LLMConfig.from_dict(llm)
        if cfg.api_key_env and not allow_api_key_billing:
            raise ValueError(f"the model endpoint for {NAME} is called with an API key ({cfg.api_key_env}) and "
                             "billed by use; pass allow_api_key_billing=True to accept that")
        self.computer = computer
        self.settings = settings or RunnerSettings()
        self.model = CuaModel(cfg, profile, transport)
        self.broker = broker or PermissionBroker(timeout_s=self.settings.permission_timeout_s)
        self.trace: list[dict[str, Any]] | None = None
        self._sessions: dict[str, _Session] = {}
        self._job: _Job | None = None
        self._ids = itertools.count(1)
        self._uses = itertools.count(1)
        self._closed = False

    # ------------------------------------------------------------------ what the host asks of a backend
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(steering="none", image_input=False, permission_forwarding=True)

    async def preflight(self) -> PreflightReport:
        return PreflightReport(backend=self.name, protocol_version=0, agent_info={"model": self.model.cfg.model},
                               agent_capabilities={}, auth_methods=[], capabilities=self.capabilities(), pid=None)

    async def create_session(self, cwd: str | None = None) -> BackendSession:
        if self._closed:
            raise RuntimeError(f"{self.name} is closed")
        idle = sorted((s for s in self._sessions.values() if not self._runs(s)), key=lambda s: s.used)
        while len(self._sessions) >= self.settings.max_sessions and idle:
            gone = idle.pop(0)
            del self._sessions[gone.info.id]
            gone.events.put_nowait(None)             # its event stream ends; its id is unknown from now on
        s = _Session(BackendSession(id=f"cua-{secrets.token_hex(6)}", backend=self.name, cwd=cwd or ""),
                     history=collections.deque(maxlen=self.settings.history_max), used=next(self._uses))
        self._sessions[s.info.id] = s
        return s.info

    def _of(self, session: Any) -> _Session | None:
        return self._sessions.get(session.id if isinstance(session, BackendSession) else session)

    def _runs(self, s: _Session | None) -> bool:
        return s is not None and self._job is not None and self._job.session is s

    def sessions(self) -> list[dict[str, Any]]:
        return [{"id": sid, "state": "busy" if self._runs(s) else "idle"} for sid, s in self._sessions.items()]

    def is_busy(self, session: Any) -> bool:
        return self._runs(self._of(session))

    def events(self, session: Any = None) -> Any:
        s = self._of(session)
        if s is None:
            raise KeyError(f"unknown session {session!r}")
        return _Stream(s.events)

    async def prompt(self, session: Any, text: str) -> Receipt:
        s = self._of(session)
        if s is None or self._closed:
            return Receipt("rejected", note="unknown session")
        if self._job is not None:
            return Receipt("rejected", note="the computer is busy with another task")
        text = (text or "").strip()
        if not text:
            return Receipt("rejected", note="empty instruction")
        s.instructions.append(text[:INSTRUCTION_CHARS])
        del s.instructions[:-INSTRUCTIONS_KEPT]
        s.used = next(self._uses)
        job = self._job = _Job(f"{self.name}-job-{next(self._ids)}", s,
                               deadline=time.monotonic() + self.settings.max_seconds)
        self._emit(job, "turn_started")            # here, not in the task: a turn stopped before its first step
        job.task = asyncio.get_running_loop().create_task(self._run(job))   # still starts before it ends
        return Receipt("accepted", job_ref=job.ref, session_id=s.info.id)

    async def cancel(self, session: Any, job_ref: str | None = None) -> str:
        job = self._job
        if job is None or job.session is not self._of(session) or (job_ref and job.ref != job_ref):
            return "not_found"
        self._stop(job)
        return "stopping"

    async def respond_permission(self, request_id: str, decision: str) -> Any:
        return self.broker.resolve(request_id, decision)

    async def close(self) -> None:
        self._closed = True
        job = self._job
        if job is not None:
            self._stop(job)
        for s in self._sessions.values():
            s.events.put_nowait(None)
        if job is not None and job.task is not None:
            await asyncio.gather(job.task, return_exceptions=True)
        with contextlib.suppress(Exception):
            await self.computer.close()

    # ------------------------------------------------------------------ events and the end of a turn
    def _emit(self, job: _Job, typ: str, **kw: Any) -> None:
        job.session.events.put_nowait(BackendEvent(typ, self.name, job.session.info.id, job.ref, **kw))

    def _finish(self, job: _Job, typ: str, **kw: Any) -> None:
        """The one terminal event of a job; whatever comes second is dropped."""
        if job.finished:
            return
        job.finished = True
        if self._job is job:
            self._job = None
        self._emit(job, typ, **kw)

    def _resolved(self, job: _Job, pending: Any) -> None:
        res = pending.resolution
        if res is None or pending.request_id in job.announced:
            return
        job.announced.add(pending.request_id)
        self._emit(job, "permission_resolved", request_id=pending.request_id, decision=res.decision,
                   outcome=res.outcome, option_id=res.option_id, by_us=res.by_us, reason=res.reason)

    def _stop(self, job: _Job) -> None:
        if job.finished:
            return
        job.cancelled = True
        for pending in self.broker.withdraw(backend=self.name, session_id=job.session.info.id,
                                            reason="the task was stopped"):
            self._resolved(job, pending)
        detail = f"stopped while an action was being carried out: {job.in_flight}" if job.in_flight else None
        if job.task is not None:
            job.task.cancel()                        # nothing further is sent to the machine or the model
        self._finish(job, "turn_error", error="cancelled", stop_reason="cancelled", detail=detail)

    def _record(self, **rec: Any) -> None:
        if self.trace is not None:
            self.trace.append(rec)

    async def _bounded(self, job: _Job, aw: Any) -> Any:
        """Await something a turn waits for, but never past the turn's deadline."""
        left = job.deadline - time.monotonic()
        try:
            if left <= 0:
                raise TimeoutError
            return await asyncio.wait_for(aw, left)
        except TimeoutError:
            if asyncio.iscoroutine(aw):
                aw.close()
            raise _End("turn_error",
                       error=f"time budget exhausted ({self.settings.max_seconds:g} s)") from None

    # ------------------------------------------------------------------ one turn
    async def _run(self, job: _Job) -> None:
        try:
            await self._turn(job)
        except asyncio.CancelledError:
            self._finish(job, "turn_error", error="cancelled", stop_reason="cancelled")   # (if ``_stop`` has not)
            raise
        except _End as end:
            self._finish(job, end.typ, **end.kw)
        except ModelError as exc:
            self._finish(job, "turn_error", error=str(exc))
        except Exception as exc:  # noqa: BLE001 - whatever went wrong ends the turn with one event
            log.exception("%s turn failed", self.name)
            self._finish(job, "turn_error", error=f"the executor failed ({type(exc).__name__})")

    def _say_paused(self, job: _Job) -> None:
        """One progress event per pause, however the machine reported it (its status, or a refused action)."""
        if not job.pause_said:
            job.pause_said = True
            self._emit(job, "progress", summary="paused: the user is using the computer")

    async def _wait_while_paused(self, job: _Job) -> None:
        cfg = self.settings
        status = await self._bounded(job, self.computer.status())
        if not status.connected:
            raise _End("turn_error", error="the computer is not connected")
        if not status.paused:
            return
        self._say_paused(job)
        until = time.monotonic() + cfg.pause_timeout_s
        while status.paused:
            if time.monotonic() >= until:
                raise _End("turn_error", error=f"the user kept using the computer for more than "
                                               f"{cfg.pause_timeout_s:g} s; stopped")
            await self._bounded(job, asyncio.sleep(cfg.pause_poll_s))
            status = await self._bounded(job, self.computer.status())
        job.session.history.append("(paused while the user was using the computer; the screen may have changed)")

    async def _turn(self, job: _Job) -> None:
        cfg, s = self.settings, job.session
        decisions = invalid_run = error_run = rejections = same = 0
        last: tuple[Any, ...] | None = None
        while True:
            if decisions >= cfg.max_steps:
                raise _End("turn_error", error=f"step budget exhausted ({cfg.max_steps} steps)")
            await self._wait_while_paused(job)
            obs: Observation = await self._bounded(job, self.computer.observe())
            index = index_elements(obs, self.model.profile.max_elements)
            decisions += 1
            decision, info = await self._bounded(
                job, self.model.decide(list(s.instructions), list(s.history), obs, index))
            call = {"latency_ms": round(info.latency_ms, 1), "usage": info.usage}
            if decision.dropped:
                s.history.append(f"({decision.dropped} more function calls in the same answer were ignored: "
                                 "one step at a time)")
            if decision.kind == "invalid":
                invalid_run += 1
                s.history.append(f"(unusable answer, nothing was done: {decision.text})")
                self._record(kind="invalid", note=decision.text, calls=[call])
                if invalid_run >= cfg.invalid_decisions:
                    raise _End("turn_error", error=f"the model gave {invalid_run} unusable answers in a row "
                                                   f"({decision.text})")
                continue
            invalid_run = 0
            said = _scrub(decision.text, s.typed)   # the model's own words, without what was typed
            if decision.kind == "fail":
                self._record(kind="fail", note=said, calls=[call])
                raise _End("turn_error", error=said)
            if decision.kind == "done":
                fresh = await self._bounded(job, self.computer.observe())
                check, vinfo = await self._bounded(
                    job, self.model.verify(list(s.instructions), list(s.history), fresh, decision.text))
                why = _scrub(check.reason, s.typed)
                self._record(kind="done", note=said, verified=check.complete, reason=why,
                             calls=[call, {"latency_ms": round(vinfo.latency_ms, 1), "usage": vinfo.usage}])
                if check.complete:
                    s.history.append(f"(finished: {said})")
                    raise _End("turn_complete", stop_reason="end_turn", summary=said or "done")
                rejections += 1
                s.history.append(f"(said to be finished, but a check of the screen disagreed: {why})")
                if rejections >= cfg.verify_rejections:
                    raise _End("turn_error", detail=f"claimed: {said}",
                               error=f"could not confirm that the task was finished: {why}")
                continue

            action: Action = decision.action
            if action.text and action.text not in s.typed:
                s.typed.append(action.text)
                del s.typed[:-TYPED_KEPT]
            verdict = classify(action, obs.elements, decision.risk)
            what = _what(action, verdict.target)
            note = _scrub(decision.note, s.typed)
            key = _key(action, verdict.target)
            seen = (key, hashlib.sha1(obs.image).hexdigest())
            same = same + 1 if seen == last else 1
            last = seen
            rec: dict[str, Any] = {"kind": action.kind, "target": _label(verdict.target), "note": note,
                                   "risk": verdict.cls, "calls": [call]}
            if action.text:
                rec["text_len"] = len(action.text)
            if same >= cfg.stuck_fail:
                self._record(**rec, result="stuck")
                raise _End("turn_error", error=f"stuck: the same step was tried {same} times and the screen did "
                                               f"not change ({what})")
            if verdict.cls in (REFUSED, REJECTED):
                s.history.append(f"(not done: {what}: {verdict.reason})")
                self._record(**rec, result=verdict.cls)
                continue
            if verdict.cls == COMMIT:
                await self._approve(job, what, key, verdict)
                fresh = await self._bounded(job, self.computer.observe())
                aimed = _same_target(action, obs, fresh)
                if aimed is None:
                    s.history.append(f"(approved, but the screen changed before it was done, so nothing was done: "
                                     f"{what})")
                    self._record(**rec, result="approval_stale")
                    continue
                action, obs = aimed, fresh
            if job.cancelled:
                return                               # decided, not handed over: dropped
            result = await self._dispatch(job, action, obs, note)
            if result.code == STALE_FRAME:           # the machine has moved on: look again, try once more
                fresh = await self._bounded(job, self.computer.observe())
                aimed = _same_target(action, obs, fresh)
                if aimed is not None and not job.cancelled:
                    result = await self._dispatch(job, aimed, fresh, note)
            s.steps += 1
            if result.ok:
                error_run = 0
                job.pause_said = False
                s.history.append(f"{s.steps}. {what} ({note}) -> ok")
                if verdict.cls == COMMIT:
                    s.committed.add(key)
                self._emit(job, "activity", kind="tool", text=note, tool_status="completed")
                if decision.progress:
                    self._emit(job, "progress", summary=_scrub(decision.progress, s.typed))
            else:
                error_run += 1
                code = result.code or "error"
                if code == USER_BUSY:                # not carried out: the top of the loop waits for the user
                    self._say_paused(job)
                s.history.append(f"{s.steps}. {what} ({note}) -> failed: {code}")
                self._emit(job, "activity", kind="tool", text=note, tool_status="failed")
                if error_run >= cfg.action_errors:
                    self._record(**rec, result=code)
                    raise _End("turn_error", error=f"the last {error_run} actions failed ({code})")
            self._record(**rec, result="ok" if result.ok else result.code or "error")
            if same == cfg.stuck_hint:
                s.history.append("(the screen has not changed after this step; do not repeat it, try another way)")
            if cfg.settle_s > 0:
                await self._bounded(job, asyncio.sleep(cfg.settle_s))

    async def _dispatch(self, job: _Job, action: Action, obs: Observation, note: str) -> ActionResult:
        job.in_flight = note
        try:
            results = await self._bounded(job, self.computer.act([action], obs.frame_id))
        finally:
            job.in_flight = None
        return results[0] if results else ActionResult(False, UNSUPPORTED, "the machine gave no result")

    async def _approve(self, job: _Job, what: str, key: tuple[Any, ...], verdict: Verdict) -> None:
        """Ask for the user's yes. Returns only on a one-time approval; everything else ends the turn."""
        s, cfg = job.session, self.settings
        title = what[:1].upper() + what[1:]
        if key in s.committed:
            title += " (again: this was already done once in this task)"
        details = PermissionDetails(tool_name=key[0], tool_kind="execute", title=title)
        pending = self.broker.register(backend=self.name, session_id=s.info.id, job_ref=job.ref, title=title,
                                       options=_OPTIONS, details=details, timeout_s=cfg.permission_timeout_s)
        self._emit(job, "permission_request", request_id=pending.request_id, title=title, options=_OPTIONS,
                   details=details, important=pending.important, expires_at=pending.expires_at,
                   reason=verdict.reason)
        try:
            res = await self._bounded(job, asyncio.shield(pending.future))
        finally:
            if pending.resolution is None:           # the wait ended first: nobody may answer it afterwards
                self.broker.withdraw(backend=self.name, session_id=s.info.id,
                                     reason="the task ended before an answer")
            self._resolved(job, pending)
        if res.outcome == "selected" and res.option_kind == "allow_once":
            return
        if res.decision == "deny":
            raise _End("turn_error", error=f"the user did not allow: {title}", stop_reason="cancelled")
        if res.decision == "expired":
            raise _End("turn_error", error=f"no answer to the confirmation within {cfg.permission_timeout_s:g} s; "
                                           f"stopped before: {title}")
        raise _End("turn_error", error=f"the confirmation was not an approval, so nothing was done: {title}",
                   stop_reason="cancelled")


class _Stream:
    """The events of one session, until the session or the backend ends."""

    def __init__(self, q: asyncio.Queue):
        self._q = q

    def __aiter__(self) -> "_Stream":
        return self

    async def __anext__(self) -> BackendEvent:
        ev = await self._q.get()
        if ev is None:
            self._q.put_nowait(None)                 # (for whoever else reads this session)
            raise StopAsyncIteration
        return ev


__all__ = ["CuaRunnerBackend"]
