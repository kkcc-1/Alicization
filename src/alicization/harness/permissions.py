"""Permission broker for background coding agents.

Rules (plan section 07, Qwen-Live-Harness `permission-broker.ts` / README 「语音授权与全局授权模式」):

- Every agent permission request is parked here under a fresh request id until a person answers.
- Nothing is ever approved automatically; there is no "allow-all" mode in this broker.
- An approval always selects the agent's narrowest one-time option (`allow_once`). When the agent
  offers none, the request is cancelled and the reason says why; a persistent grant
  (`allow_always`) is never chosen. A denial picks `reject_once`, else cancels.
- A request is resolved exactly once. Later votes on a resolved, expired or withdrawn id are
  refused with that status.
- Requests expire after a timeout and are then cancelled toward the agent.

`classify_operation` only decides what is worth announcing by voice. It never approves anything.
"""

from __future__ import annotations

import asyncio
import json
import re
import secrets
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:  # no runtime import: backends imports this module
    from .backends.types import PermissionDetails, PermissionOption

ResolveStatus = Literal["delivered", "already_resolved", "expired", "withdrawn", "not_found", "invalid"]

DEFAULT_TIMEOUT_S = 300.0
_HISTORY = 256


@dataclass
class Resolution:
    """How a parked request ended. `response` is the exact ACP RequestPermissionResponse."""

    outcome: Literal["selected", "cancelled"]
    decision: str  # allow / deny / cancel / expired / withdrawn
    option_id: str | None
    option_kind: str | None
    by_us: bool
    reason: str | None
    resolved_at: float

    @property
    def response(self) -> dict:
        if self.outcome == "selected":
            return {"outcome": {"outcome": "selected", "optionId": self.option_id}}
        return {"outcome": {"outcome": "cancelled"}}


@dataclass
class PendingPermission:
    request_id: str
    backend: str
    session_id: str
    job_ref: str | None
    title: str
    options: tuple[PermissionOption, ...]
    details: PermissionDetails
    important: bool
    created_at: float
    expires_at: float
    future: asyncio.Future = field(repr=False)
    resolution: Resolution | None = None
    _timer: asyncio.TimerHandle | None = field(default=None, repr=False)

    def to_dict(self) -> dict:
        d = {
            "request_id": self.request_id,
            "backend": self.backend,
            "session_id": self.session_id,
            "job_ref": self.job_ref,
            "title": self.title,
            "options": [{"option_id": o.option_id, "label": o.label, "kind": o.kind} for o in self.options],
            "details": self.details.to_dict(),
            "important": self.important,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "state": "pending" if self.resolution is None else self.resolution.decision,
        }
        if self.resolution is not None:
            d["resolution"] = {
                "outcome": self.resolution.outcome,
                "option_id": self.resolution.option_id,
                "option_kind": self.resolution.option_kind,
                "by_us": self.resolution.by_us,
                "reason": self.resolution.reason,
                "resolved_at": self.resolution.resolved_at,
            }
        return {k: v for k, v in d.items() if v is not None}


@dataclass(frozen=True)
class ResolveResult:
    status: ResolveStatus
    request_id: str
    decision: str | None = None
    outcome: str | None = None
    option_id: str | None = None
    reason: str | None = None


def choose_option(options: tuple[PermissionOption, ...], decision: str) -> tuple[PermissionOption | None, str | None]:
    """The single-use rule. Returns (option, reason-if-cancelled)."""
    if decision == "allow":
        for o in options:
            if o.kind == "allow_once":
                return o, None
        return None, ("the agent offered no one-time approval option; the request was cancelled "
                      "instead of granting a persistent permission")
    if decision == "deny":
        for o in options:
            if o.kind == "reject_once":
                return o, None
        return None, "the agent offered no one-time reject option; the request was cancelled"
    return None, None


class PermissionBroker:
    def __init__(self, timeout_s: float = DEFAULT_TIMEOUT_S, now: Callable[[], float] = time.time,
                 on_change: Callable[[], None] | None = None):
        self.timeout_s = timeout_s
        self._now = now
        self._pending: dict[str, PendingPermission] = {}
        self._done: OrderedDict[str, PendingPermission] = OrderedDict()
        self._on_change = on_change

    # -- registry ------------------------------------------------------------------------------

    def register(self, *, backend: str, session_id: str, job_ref: str | None, title: str,
                 options: tuple[PermissionOption, ...], details: PermissionDetails,
                 timeout_s: float | None = None) -> PendingPermission:
        loop = asyncio.get_running_loop()
        request_id = f"perm-{secrets.token_hex(4)}"
        while request_id in self._pending or request_id in self._done:
            request_id = f"perm-{secrets.token_hex(4)}"
        now = self._now()
        timeout = self.timeout_s if timeout_s is None else timeout_s
        pending = PendingPermission(
            request_id=request_id, backend=backend, session_id=session_id, job_ref=job_ref, title=title,
            options=options, details=details, important=is_important(details), created_at=now,
            expires_at=now + timeout, future=loop.create_future(),
)
        pending._timer = loop.call_later(timeout, self._expire, request_id)
        self._pending[request_id] = pending
        self._changed()
        return pending

    def get(self, request_id: str) -> PendingPermission | None:
        return self._pending.get(request_id) or self._done.get(request_id)

    def pending(self, backend: str | None = None, session_id: str | None = None) -> list[PendingPermission]:
        return [p for p in self._pending.values()
                if (backend is None or p.backend == backend) and (session_id is None or p.session_id == session_id)]

    # -- resolution ----------------------------------------------------------------------------

    def resolve(self, request_id: str, decision: str) -> ResolveResult:
        """A person's vote. Single use: only the first vote on a pending id is delivered."""
        if decision not in ("allow", "deny", "cancel"):
            return ResolveResult("invalid", request_id, reason=f"unknown decision {decision!r} "
                                 "(only allow, deny or cancel; persistent grants are not supported)")
        pending = self._pending.get(request_id)
        if pending is None:
            done = self._done.get(request_id)
            if done is None or done.resolution is None:
                return ResolveResult("not_found", request_id)
            status: ResolveStatus = {"expired": "expired", "withdrawn": "withdrawn"}.get(
                done.resolution.decision, "already_resolved")  # type: ignore[assignment]
            return ResolveResult(status, request_id, decision=done.resolution.decision,
                                 outcome=done.resolution.outcome, option_id=done.resolution.option_id)
        option, reason = choose_option(pending.options, decision)
        res = self._settle(pending, decision, option, reason, by_us=True)
        return ResolveResult("delivered", request_id, decision=decision, outcome=res.outcome,
                             option_id=res.option_id, reason=res.reason)

    def withdraw(self, *, backend: str | None = None, session_id: str | None = None,
                 reason: str = "the turn ended before an answer") -> list[PendingPermission]:
        """Cancel parked requests because their turn was cancelled, the agent died or we shut down."""
        out = []
        for p in self.pending(backend, session_id):
            self._settle(p, "withdrawn", None, reason, by_us=False)
            out.append(p)
        return out

    def _expire(self, request_id: str) -> None:
        pending = self._pending.get(request_id)
        if pending is not None:
            self._settle(pending, "expired", None, f"no answer within {self.timeout_s:.0f} s; cancelled",
                         by_us=False)

    def _settle(self, pending: PendingPermission, decision: str, option: PermissionOption | None,
                reason: str | None, by_us: bool) -> Resolution:
        res = Resolution(
            outcome="selected" if option else "cancelled", decision=decision,
            option_id=option.option_id if option else None, option_kind=option.kind if option else None,
            by_us=by_us, reason=reason, resolved_at=self._now(),
)
        pending.resolution = res
        if pending._timer is not None:
            pending._timer.cancel()
        self._pending.pop(pending.request_id, None)
        self._done[pending.request_id] = pending
        while len(self._done) > _HISTORY:
            self._done.popitem(last=False)
        if not pending.future.done():
            pending.future.set_result(res)
        self._changed()
        return res

    # -- UI ------------------------------------------------------------------------------------

    def snapshot(self, recent: int = 20) -> dict:
        done = list(self._done.values())[-recent:]
        return {
            "pending": [p.to_dict() for p in self._pending.values()],
            "recent": [p.to_dict() for p in reversed(done)],
        }

    def _changed(self) -> None:
        if self._on_change is not None:
            try:
                self._on_change()
            except Exception:
                pass


# -- classification (announcement policy only) ---------------------------------------------------

_INSPECT_KINDS = {"read", "search", "think"}
_SHELL_WRAPPER = re.compile(r"^(?:/usr/bin/|/bin/)?(?:bash|zsh|sh)$")
_COMPOSITION = re.compile(r"[;&|<>$`\n\r(){}]")
_RISKY_FLAGS = re.compile(r"(?:^|\s)(?:--(?:output|ext-diff|textconv|exec|upload-pack)(?:=|\s|$)|-o\s|-exec\b|-delete\b)")
_INSPECT_COMMANDS = [
    re.compile(r"^(?:/usr/bin/|/bin/)?(?:pwd|ls|cat|head|tail|wc|stat|file|du|df|whoami|date|uname)(?:\s.*)?$"),
    re.compile(r"^(?:/usr/bin/|/bin/)?(?:grep|rg|egrep|fgrep)(?:\s.*)?$"),
    re.compile(r"^(?:/usr/bin/)?git\s+(?:status|diff|log|show|branch|rev-parse|ls-files|blame)(?:\s.*)?$"),
]


def _unwrap(command: str) -> str:
    command = command.strip()
    try:
        argv = json.loads(command)
    except ValueError:
        return command
    if isinstance(argv, list) and all(isinstance(a, str) for a in argv):
        if len(argv) == 3 and _SHELL_WRAPPER.match(argv[0]) and argv[1] in ("-c", "-lc"):
            return argv[2].strip()
        return " ".join(argv)
    return command


def classify_operation(details: PermissionDetails | None) -> tuple[Literal["inspect", "important"], str]:
    """Separate simple inspection from state-changing, networked or unknown operations.

    Used only to decide what is worth announcing by voice. It never approves anything.
    Unknown, incomplete or composed commands are important by default.
    """
    if details is None or details.incomplete:
        return "important", "details incomplete"
    if details.command:
        cmd = _unwrap(details.command)
        if _COMPOSITION.search(cmd):
            return "important", "composed command (pipe, redirect, substitution or chaining)"
        if _RISKY_FLAGS.search(cmd):
            return "important", "command writes output or runs helpers"
        if any(p.match(cmd) for p in _INSPECT_COMMANDS):
            return "inspect", "simple inspection command"
        return "important", "command may change state or use the network"
    kind = (details.tool_kind or "").lower()
    if kind in _INSPECT_KINDS:
        return "inspect", f"{kind} operation"
    if kind == "fetch":
        return "important", "network access"
    if kind in ("edit", "delete", "move", "execute"):
        return "important", f"{kind} operation"
    return "important", "unclassified operation"


def is_important(details: PermissionDetails | None) -> bool:
    return classify_operation(details)[0] == "important"


def describe_for_ui(pending: PendingPermission) -> dict[str, Any]:
    """Compact card for a permission panel."""
    kind, why = classify_operation(pending.details)
    return {**pending.to_dict(), "classification": kind, "classification_reason": why}
