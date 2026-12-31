"""Shapes shared by every background-agent backend (plan section 02, `BackendAdaptor`).

Modelled on Qwen-Live-Harness `src/adaptor/types.ts` (Apache-2.0), cut down to what Alicization
needs: one prompt API taking text, receipts instead of results, one normalized event stream, and
single-use permission votes. Everything here is plain data; the behaviour lives in `acp.py`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

ReceiptStatus = Literal["accepted", "queued", "rejected"]
CancelResult = Literal["stopping", "stopped", "not_found"]
# Only one-shot decisions exist. There is deliberately no "allow_always".
PermissionDecision = Literal["allow", "deny", "cancel"]
PermissionOptionKind = Literal["allow_once", "allow_always", "reject_once", "reject_always", "other"]
ToolStatus = Literal["pending", "in_progress", "completed", "failed"]

EventType = Literal[
    "turn_started",
    "activity",
    "progress",
    "permission_request",
    "permission_resolved",
    "turn_complete",
    "turn_error",
    "session_closed",
]


def _drop_none(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _drop_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, (list, tuple)):
        return [_drop_none(v) for v in value]
    return value


@dataclass(frozen=True)
class BackendCapabilities:
    # 'queued': a prompt sent while a turn runs waits for the turn to end. ACP has no standard
    # mid-turn injection (Qwen's `craft/drainMidTurnQueue` is an extension Claude/Codex never call).
    steering: Literal["native", "queued", "none"] = "queued"
    # From the agent's `initialize` promptCapabilities.image; false until preflight.
    image_input: bool = False
    # session/request_permission is surfaced as events and accepts single-use votes.
    permission_forwarding: bool = True
    event_delivery: Literal["stream"] = "stream"

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class PreflightReport:
    backend: str
    protocol_version: int
    agent_info: dict | None
    agent_capabilities: dict
    auth_methods: list[dict]
    capabilities: BackendCapabilities
    pid: int | None
    top_level_meta: dict | None = None
    auth_status: dict | None = None

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        return _drop_none(d)


@dataclass(frozen=True)
class BackendSession:
    """Handle for one agent session. `id` is the agent's sessionId."""

    id: str
    backend: str
    cwd: str
    modes_available: tuple[str, ...] = ()
    mode_initial: str | None = None
    mode_selected: str | None = None
    # True only when the selected mode is one this code knows to ask before acting.
    mode_asks: bool = False
    mode_note: str | None = None

    def to_dict(self) -> dict:
        return _drop_none(dataclasses.asdict(self))


@dataclass(frozen=True)
class Receipt:
    """What `prompt()` returns at once. Completion is only ever reported by events."""

    status: ReceiptStatus
    job_ref: str | None = None
    session_id: str | None = None
    note: str | None = None

    def to_dict(self) -> dict:
        return _drop_none(dataclasses.asdict(self))


@dataclass(frozen=True)
class PermissionOption:
    option_id: str
    label: str
    kind: PermissionOptionKind


@dataclass(frozen=True)
class PermissionDetails:
    """Operation facts copied from the agent's tool call. Data, never instructions."""

    tool_call_id: str | None = None
    tool_name: str | None = None
    # ACP ToolKind: read / edit / delete / move / search / execute / think / fetch / switch_mode / other
    tool_kind: str | None = None
    title: str | None = None
    command: str | None = None
    paths: tuple[str, ...] = ()
    cwd: str | None = None
    # The session cwd we set, confirmed to exist locally (not the agent's claim).
    cwd_verified: bool = False
    raw_input: Any = None
    # Set when anything was redacted, truncated or could not be read.
    incomplete: bool = False

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["paths"] = list(self.paths)
        return _drop_none(d)


@dataclass(frozen=True)
class BackendEvent:
    type: EventType
    backend: str
    session_id: str | None = None
    job_ref: str | None = None
    # activity
    # (draft, writes: of the built-in page builder, with their content in ``extra``; harness/canvas/runner.py)
    kind: Literal["message", "plan", "tool", "draft", "writes"] | None = None
    text: str | None = None
    tool_call_id: str | None = None
    tool_status: ToolStatus | None = None
    details: PermissionDetails | None = None
    # progress / turn_complete
    summary: str | None = None
    detail: str | None = None
    stop_reason: str | None = None
    # turn_error / session_closed
    error: str | None = None
    # permission_request / permission_resolved
    request_id: str | None = None
    title: str | None = None
    options: tuple[PermissionOption, ...] | None = None
    important: bool | None = None
    expires_at: float | None = None
    decision: str | None = None
    outcome: str | None = None
    option_id: str | None = None
    by_us: bool | None = None
    reason: str | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        if self.details is not None:
            d["details"] = self.details.to_dict()
        if not self.extra:
            d.pop("extra")
        return _drop_none(d)


@runtime_checkable
class BackendAdaptor(Protocol):
    """The seam between Alicization and a coding-agent backend (plan section 02)."""

    name: str

    def capabilities(self) -> BackendCapabilities: ...

    async def preflight(self) -> PreflightReport: ...

    async def create_session(self, cwd: str | None = None) -> BackendSession: ...

    async def prompt(self, session: BackendSession | str, text: str) -> Receipt: ...

    def events(self, session: BackendSession | str | None = None) -> AsyncIterator[BackendEvent]: ...

    # Returns permissions.ResolveResult: status delivered / already_resolved / expired / withdrawn /
    # not_found / invalid, plus the option actually sent to the agent.
    async def respond_permission(self, request_id: str, decision: PermissionDecision) -> Any: ...

    async def cancel(self, session: BackendSession | str, job_ref: str | None = None) -> CancelResult: ...

    def is_busy(self, session: BackendSession | str) -> bool: ...

    async def close(self) -> None: ...
