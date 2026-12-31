"""`AcpBackend`: drives one ACP agent process (Claude Code / Codex adapters) as a background backend.

Design follows Qwen-Live-Harness `src/adaptor/acp-adaptor.ts` (Apache-2.0). Protocol facts used
(ACP schema v1, `@agentclientprotocol/sdk` 2.5.0 `schema/v1/schema.json`):

- `initialize` {protocolVersion, clientCapabilities, clientInfo} -> {protocolVersion, agentCapabilities,
  authMethods, agentInfo}. We speak protocol version 1 and refuse anything else. We declare
  fs.readTextFile / fs.writeTextFile / terminal all false so the agent uses its own tools.
- `session/new` {cwd, mcpServers: []} -> {sessionId, modes?: {currentModeId, availableModes[{id,name}]},
  configOptions?}. `session/set_mode` {sessionId, modeId} picks the asking approval mode.
- `configOptions`: [{id, category, type: "select", currentValue, options: [{value, name}] or groups of them}].
  `session/set_config_option` {sessionId, configId, value} -> {configOptions} sets one. A backend's
  `config_options` (its model, how hard it thinks) are set this way on every session, new or resumed, in the
  order written; one the agent does not offer, or would not take, fails the session.
- `session/prompt` {sessionId, prompt: ContentBlock[]} -> {stopReason}. A second prompt while one is
  in flight would preempt the running turn, so prompts are queued here and sent one at a time.
- `session/cancel` {sessionId} is a notification; the agent then ends the turn with
  stopReason "cancelled". Pending `session/request_permission` calls must be answered "cancelled".
- `session/update` {sessionId, update: {sessionUpdate: agent_message_chunk | plan | tool_call |
  tool_call_update | current_mode_update | ...}} notifications stream activity.
- `session/request_permission` {sessionId, toolCall, options[{optionId,name,kind}]} is an agent->client
  request answered with {outcome: {outcome: "selected", optionId} | {outcome: "cancelled"}}.
"""

from __future__ import annotations

import asyncio
import base64
import collections
import os
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from ..permissions import PermissionBroker, ResolveResult
from . import describe
from .jsonrpc import (
    AUTH_REQUIRED,
    METHOD_NOT_FOUND,
    AgentExited,
    JsonRpcProcess,
    RpcError,
    build_child_env,
)
from .types import (
    BackendCapabilities,
    BackendEvent,
    BackendSession,
    CancelResult,
    PreflightReport,
    Receipt,
)

PROTOCOL_VERSION = 1
CLIENT_NAME = "alicization"
CLIENT_VERSION = "0.0.1"
# Modes known to ask before acting: Claude / AGY "default"; Codex "read-only".
ASKING_MODES = ("default", "read-only")


def option_values(opt: Mapping[str, Any]) -> list[str]:
    """The values a ``select`` config option can take (flat, or in groups)."""
    out: list[Any] = []
    for v in opt.get("options") or []:
        if isinstance(v, dict) and "value" in v:
            out.append(v["value"])
        elif isinstance(v, dict) and isinstance(v.get("options"), list):
            out += [x.get("value") for x in v["options"] if isinstance(x, dict)]
    return [v for v in out if isinstance(v, str)]


def _default_log_dir() -> str:
    deploy = os.environ.get("DESK_DEPLOY")
    if deploy:
        return os.path.join(os.path.abspath(deploy), "logs", "backends")
    return os.path.join(os.getcwd(), "deploy", "logs", "backends")


DEFAULT_LOG_DIR = _default_log_dir()


class BackendError(RuntimeError):
    pass


@dataclass
class _Session:
    info: BackendSession
    generation: int
    closed: bool = False
    busy: bool = False
    active_job: str | None = None
    cancelling_job: str | None = None
    buffer: str = ""
    final_segment: str = ""
    saw_tool_since_text: bool = False
    replaying: bool = False
    resuming: bool = False
    queue: collections.deque = field(default_factory=collections.deque)  # (job_ref, blocks)
    mode_current: str | None = None


class _EventStream:
    """One subscriber. Registered at creation, so nothing emitted after `events()` returns is lost."""

    _END = object()

    def __init__(self, owner: AcpBackend, session_id: str | None):
        self._owner = owner
        self.session_id = session_id
        self.queue: asyncio.Queue = asyncio.Queue()
        owner._subscribers.append(self)
        if owner._ended:
            self.queue.put_nowait(self._END)

    def __aiter__(self) -> _EventStream:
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


class AcpBackend:
    def __init__(
        self,
        name: str,
        argv: list[str],
        env: Mapping[str, str] | None = None,
        default_cwd: str | None = None,
        session_mode: str | None = None,
        log_dir: str = DEFAULT_LOG_DIR,
        broker: PermissionBroker | None = None,
        init_timeout_s: float = 60.0,
        request_timeout_s: float = 60.0,
        max_queued: int = 8,
        strict_asking_mode: bool = False,
        require_subscription: bool = False,
        turn_timeout_s: float | None = None,
        config_options: Mapping[str, str] | None = None,
):
        self.name = name
        self.argv = list(argv)
        self.env = dict(env or {})
        self.default_cwd = default_cwd
        self.session_mode = session_mode
        self.log_dir = log_dir
        self.broker = broker or PermissionBroker()
        self.init_timeout_s = init_timeout_s
        self.request_timeout_s = request_timeout_s
        self.max_queued = max_queued
        self.strict_asking_mode = strict_asking_mode
        self.require_subscription = require_subscription
        self.turn_timeout_s = turn_timeout_s
        self.config_options: dict[str, str] = dict(config_options or {})
        # Optional ``fn(session: BackendSession, details: PermissionDetails) -> "allow" | None`` consulted before a
        # permission request is parked for the user. None (the default) = every request asks, as before. Set by
        # the canvas hub for file writes inside a task's own canvas directory (harness/canvas, opt-in).
        self.permission_policy: Any = None
        self._proc: JsonRpcProcess | None = None
        self._generation = 0
        self._report: PreflightReport | None = None
        self._caps = BackendCapabilities()
        self._agent_caps: dict[str, Any] = {}
        self._top_level_meta: dict[str, Any] = {}
        self._auth_status: dict[str, Any] | None = None
        self._sessions: dict[str, _Session] = {}
        self._subscribers: list[_EventStream] = []
        self._start_lock = asyncio.Lock()
        self._job_seq = 0
        self._tasks: set[asyncio.Task] = set()
        self._closing = False
        self._ended = False
        self.recent_events: collections.deque[BackendEvent] = collections.deque(maxlen=500)

    # -- public API --------------------------------------------------------------------------

    def capabilities(self) -> BackendCapabilities:
        return self._caps

    @property
    def auth_status(self) -> dict[str, Any] | None:
        return dict(self._auth_status) if isinstance(self._auth_status, dict) else None

    @property
    def supports_resume(self) -> bool:
        sc = self._agent_caps.get("sessionCapabilities") or self._agent_caps.get("session_capabilities") or {}
        return isinstance(sc, dict) and "resume" in sc

    @property
    def supports_load(self) -> bool:
        return bool(self._agent_caps.get("loadSession") or self._agent_caps.get("load_session"))

    def is_api_key_billing(self) -> bool:
        """True if the adapter explicitly reported API-key / external billing instead of subscription login."""
        st = self._auth_status
        if not isinstance(st, dict):
            return False
        if isinstance(st.get("authStatus"), dict):
            st = st["authStatus"]
        bad_kinds = ("api_key", "apikey", "api-key", "gateway", "external")
        if str(st.get("kind") or "").lower() in bad_kinds:
            return True
        api_src = str(st.get("apiKeySource") or st.get("api_key_source") or "").strip().lower()
        if api_src and api_src not in ("none", "oauth", "subscription", "account"):
            return True
        top_meta = st.get("_meta")
        if isinstance(top_meta, dict):
            cc = top_meta.get("claudeCode")
            if isinstance(cc, dict) and str(cc.get("kind") or "").lower() in bad_kinds:
                return True
        accounts = st.get("accounts")
        if isinstance(accounts, list):
            sole = len(accounts) == 1
            for acc in accounts:
                if not isinstance(acc, dict):
                    continue
                if acc.get("active") or sole:
                    if str(acc.get("kind") or "").lower() in bad_kinds:
                        return True
                    meta = acc.get("_meta") or {}
                    cc = meta.get("claudeCode") if isinstance(meta, dict) else None
                    if isinstance(cc, dict) and str(cc.get("kind") or "").lower() in bad_kinds:
                        return True
        return False

    def is_unauthenticated(self) -> bool:
        """True if the adapter explicitly reported an unauthenticated / logged-out state."""
        st = self._auth_status
        if not isinstance(st, dict):
            return False
        if isinstance(st.get("authStatus"), dict):
            st = st["authStatus"]
        state = str(st.get("state") or st.get("status") or "").lower()
        return state in ("unauthenticated", "logged_out", "expired")

    def subscription_state(self) -> str:
        """Three-state billing posture: 'verified' | 'forbidden' | 'unauthenticated' | 'unverified_local_env_clean'."""
        if self.is_api_key_billing():
            return "forbidden"
        if self.is_unauthenticated():
            return "unauthenticated"
        st = self._auth_status
        if isinstance(st, dict):
            if isinstance(st.get("authStatus"), dict):
                st = st["authStatus"]
            good_kinds = ("account", "oauth", "subscription", "chatgpt", "claudeai")
            if str(st.get("kind") or "").lower() in good_kinds:
                return "verified"
            if str(st.get("state") or "").lower() == "authenticated":
                return "verified"
            accounts = st.get("accounts")
            if isinstance(accounts, list):
                for acc in accounts:
                    if not isinstance(acc, dict):
                        continue
                    meta = acc.get("_meta") or {}
                    cc = meta.get("claudeCode") if isinstance(meta, dict) else None
                    if isinstance(cc, dict) and str(cc.get("kind") or "").lower() in good_kinds:
                        return "verified"
        return "unverified_local_env_clean"

    @property
    def stderr_log(self) -> str:
        return os.path.join(self.log_dir, f"{self.name}.stderr.log")

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc else None

    async def preflight(self) -> PreflightReport:
        await self._ensure_started()
        assert self._report is not None
        return self._report

    async def create_session(self, cwd: str | None = None) -> BackendSession:
        cwd = cwd or self.default_cwd
        if not cwd or not os.path.isabs(cwd) or not os.path.isdir(cwd):
            raise BackendError(f"backend {self.name!r}: cwd must be an existing absolute directory, got {cwd!r}")
        proc = await self._ensure_started()
        try:
            resp = await proc.request("session/new", {"cwd": cwd, "mcpServers": []}, self.request_timeout_s)
        except RpcError as exc:
            if exc.code == AUTH_REQUIRED:
                raise BackendError(f"backend {self.name!r} requires authentication: log the agent CLI in "
                                   f"under its own HOME ({exc.message})") from exc
            raise BackendError(f"backend {self.name!r}: session/new failed: {exc}") from exc
        except (TimeoutError, AgentExited) as exc:
            raise BackendError(f"backend {self.name!r}: session/new failed: {exc!r}") from exc
        if not isinstance(resp, dict) or not isinstance(resp.get("sessionId"), str) or not resp["sessionId"]:
            raise BackendError(f"backend {self.name!r}: session/new returned no sessionId")
        sid = resp["sessionId"]
        info = await self._select_mode(proc, sid, cwd, resp)
        await self._apply_config_options(proc, sid, resp)
        self._sessions[sid] = _Session(info=info, generation=self._generation, mode_current=info.mode_selected)
        return info

    async def resume_session(self, session_id: str, cwd: str | None = None) -> BackendSession:
        """Resume a persisted ACP session across process restarts.

        Prefers ``session/resume`` (no history replay) when advertised; falls back to
        ``session/load`` with replay suppression so old chunks never pollute active buffers.
        Always re-selects the asking approval mode.
        """
        if not isinstance(session_id, str) or not session_id.strip():
            raise BackendError(f"backend {self.name!r}: session_id must be a non-empty string")
        cwd = cwd or self.default_cwd
        if not cwd or not os.path.isabs(cwd) or not os.path.isdir(cwd):
            raise BackendError(f"backend {self.name!r}: cwd must be an existing absolute directory, got {cwd!r}")
        proc = await self._ensure_started()
        existing = self._sessions.get(session_id)
        if existing is not None and not existing.closed and existing.generation == self._generation:
            if existing.resuming:
                raise BackendError(f"backend {self.name!r}: session {session_id} is currently resuming")
            return existing.info
        method = "session/resume" if self.supports_resume else ("session/load" if self.supports_load else None)
        if method is None:
            raise BackendError(f"backend {self.name!r} does not advertise session/resume or session/load")
        # Pre-register a resuming/replay-guarded placeholder so concurrent prompts are rejected and any
        # failure (including strict_asking_mode rejection) cleans it up completely.
        placeholder = _Session(
            info=BackendSession(id=session_id, backend=self.name, cwd=cwd),
            generation=self._generation,
            replaying=(method == "session/load"),
            resuming=True,
)
        self._sessions[session_id] = placeholder
        try:
            try:
                resp = await proc.request(
                    method,
                    {"sessionId": session_id, "cwd": cwd, "mcpServers": []},
                    self.request_timeout_s,
)
            except RpcError as exc:
                if exc.code == AUTH_REQUIRED:
                    raise BackendError(f"backend {self.name!r} requires authentication: {exc.message}") from exc
                raise BackendError(f"backend {self.name!r}: {method} failed: {exc}") from exc
            except (TimeoutError, AgentExited) as exc:
                raise BackendError(f"backend {self.name!r}: {method} failed: {exc!r}") from exc
            resp_dict = resp if isinstance(resp, dict) else {}
            info = await self._select_mode(proc, session_id, cwd, resp_dict)
            await self._apply_config_options(proc, session_id, resp_dict)
        except Exception:
            if self._sessions.get(session_id) is placeholder:
                self._sessions.pop(session_id, None)
            raise
        if placeholder.closed or self._sessions.get(session_id) is not placeholder:
            raise BackendError(f"backend {self.name!r}: session {session_id} closed while resuming")
        # Update placeholder in place so no live state is replaced mid-flight.
        placeholder.info = info
        placeholder.mode_current = info.mode_selected
        placeholder.replaying = False
        placeholder.resuming = False
        return info

    async def prompt(self, session: BackendSession | str, text: str,
                     images: list[tuple[str, bytes]] | None = None, *, replace: bool = False) -> Receipt:
        sid = session.id if isinstance(session, BackendSession) else session
        state = self._sessions.get(sid)
        if state is None or state.closed or state.generation != self._generation or self._proc is None:
            return Receipt("rejected", session_id=sid,
                           note="that session is closed (its agent exited or was shut down); create a new session")
        if state.resuming:
            return Receipt("rejected", session_id=sid,
                           note="that session is still resuming; retry once resume finishes")
        if self.require_subscription and self.is_api_key_billing():
            return Receipt("rejected", session_id=sid,
                           note="backend reported API-key billing; refusing task under subscription-only policy")
        if not isinstance(text, str) or not text.strip():
            return Receipt("rejected", session_id=sid, note="empty prompt")
        if images and not self._caps.image_input:
            return Receipt("rejected", session_id=sid, note="this agent does not accept images")
        blocks: list[dict] = [{"type": "text", "text": text}]
        for mime, data in images or []:
            blocks.append({"type": "image", "mimeType": mime, "data": base64.b64encode(data).decode()})
        if not state.busy and not state.queue:
            job = self._mint_job()
            self._begin_turn(state, job, blocks)
            return Receipt("accepted", job_ref=job, session_id=sid)
        if len(state.queue) >= self.max_queued:
            return Receipt("rejected", session_id=sid,
                           note="the session is busy and its queue is full; wait or stop the current task")
        job = self._mint_job()
        if replace and state.busy:
            # Cancel current turn and run the replacement prompt immediately next in the SAME ACP session.
            state.queue.appendleft((job, blocks))
            await self.cancel(sid, state.active_job)
            return Receipt("queued", job_ref=job, session_id=sid,
                           note="cancelling current step and running updated requirement in the same session")
        state.queue.append((job, blocks))
        return Receipt("queued", job_ref=job, session_id=sid,
                       note=f"queued behind the running task (position {len(state.queue)})")

    def events(self, session: BackendSession | str | None = None) -> AsyncIterator[BackendEvent]:
        sid = session.id if isinstance(session, BackendSession) else session
        return _EventStream(self, sid)

    def is_busy(self, session: BackendSession | str) -> bool:
        sid = session.id if isinstance(session, BackendSession) else session
        state = self._sessions.get(sid)
        return bool(state and state.busy)

    def sessions(self) -> list[dict]:
        out = []
        for st in self._sessions.values():
            d = st.info.to_dict()
            st_label = "closed" if st.closed else "resuming" if st.resuming else "busy" if st.busy else "idle"
            d.update(state=st_label,
                     active_job=st.active_job, queued=[j for j, _ in st.queue], mode_current=st.mode_current)
            out.append({k: v for k, v in d.items() if v is not None})
        return out

    async def respond_permission(self, request_id: str, decision: str) -> ResolveResult:
        pending = self.broker.get(request_id)
        if pending is None or pending.backend != self.name:
            return ResolveResult("not_found", request_id)
        return self.broker.resolve(request_id, decision)

    async def cancel(self, session: BackendSession | str, job_ref: str | None = None) -> CancelResult:
        """Stop one job. `job_ref=None` means the running turn. Never touches other jobs."""
        sid = session.id if isinstance(session, BackendSession) else session
        state = self._sessions.get(sid)
        if state is None or state.closed or self._proc is None:
            return "not_found"
        if job_ref is not None:
            for item in list(state.queue):
                if item[0] == job_ref:
                    state.queue.remove(item)
                    self._emit(BackendEvent("turn_error", self.name, sid, job_ref, error="cancelled",
                                            stop_reason="cancelled"))
                    return "stopped"
            if job_ref != state.active_job:
                return "not_found"
        if not state.busy or state.active_job is None:
            return "not_found"
        if state.cancelling_job == state.active_job:
            return "stopping"
        state.cancelling_job = state.active_job
        # ACP: on session/cancel the client MUST answer every pending permission with "cancelled".
        self.broker.withdraw(backend=self.name, session_id=sid, reason="the task was cancelled")
        try:
            await self._proc.notify("session/cancel", {"sessionId": sid})
        except AgentExited:
            return "stopping"  # the exit handler reports the turn's end
        return "stopping"

    async def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        for state in self._sessions.values():
            if not state.closed:
                self._close_session(state, "the backend is shutting down")
        proc, self._proc = self._proc, None
        if proc is not None:
            await proc.close()
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._ended = True
        for sub in list(self._subscribers):
            sub.end()

    # -- startup -----------------------------------------------------------------------------

    async def _ensure_started(self) -> JsonRpcProcess:
        if self._closing:
            raise BackendError(f"backend {self.name!r} is closed")
        async with self._start_lock:
            if self._proc is not None and not self._proc.exited.is_set():
                return self._proc
            return await self._start()

    async def _start(self) -> JsonRpcProcess:
        self._generation += 1
        gen = self._generation
        proc = JsonRpcProcess(
            self.argv, build_child_env(self.env), cwd=self.default_cwd if self.default_cwd and
            os.path.isdir(self.default_cwd) else None, stderr_log=self.stderr_log,
            on_request=self._on_request, on_notification=self._on_notification,
            on_exit=lambda code: self._on_exit(gen, code), name=self.name,
)
        try:
            await proc.start()
        except OSError as exc:
            raise BackendError(f"backend {self.name!r} failed to spawn {self.argv[0]!r}: {exc}") from exc
        params = {
            "protocolVersion": PROTOCOL_VERSION,
            "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False},
            "clientInfo": {"name": CLIENT_NAME, "version": CLIENT_VERSION},
        }
        try:
            init = await proc.request("initialize", params, self.init_timeout_s)
        except (TimeoutError, RpcError, AgentExited) as exc:
            await proc.close()
            what = "timed out" if isinstance(exc, asyncio.TimeoutError) else str(exc)
            raise BackendError(f"backend {self.name!r} failed to initialize: {what} (see {self.stderr_log})") from exc
        if not isinstance(init, dict):
            await proc.close()
            raise BackendError(f"backend {self.name!r}: initialize returned {type(init).__name__}")
        version = init.get("protocolVersion")
        if version != PROTOCOL_VERSION:
            await proc.close()
            raise BackendError(f"backend {self.name!r} speaks ACP protocol {version!r}; this client needs "
                               f"{PROTOCOL_VERSION}")
        agent_caps = init.get("agentCapabilities") if isinstance(init.get("agentCapabilities"), dict) else {}
        top_meta = init.get("_meta") if isinstance(init.get("_meta"), dict) else {}
        self._agent_caps = agent_caps
        self._top_level_meta = top_meta
        prompt_caps = agent_caps.get("promptCapabilities") if isinstance(agent_caps.get("promptCapabilities"),
                                                                         dict) else {}
        self._caps = BackendCapabilities(steering="queued", image_input=prompt_caps.get("image") is True,
                                         permission_forwarding=True)
        # Query auth/status if advertised (e.g. Claude Code ACP reports subscription plan & account).
        auth_caps = agent_caps.get("auth") if isinstance(agent_caps.get("auth"), dict) else {}
        if "status" in auth_caps:
            try:
                ast = await proc.request("auth/status", {}, min(self.request_timeout_s, 10.0))
                if isinstance(ast, dict):
                    self._auth_status = ast
            except Exception:
                pass
        auth = [m for m in init.get("authMethods") or [] if isinstance(m, dict)]
        self._report = PreflightReport(
            backend=self.name, protocol_version=version,
            agent_info=init.get("agentInfo") if isinstance(init.get("agentInfo"), dict) else None,
            agent_capabilities=agent_caps,
            auth_methods=[{k: m.get(k) for k in ("id", "name", "type") if m.get(k) is not None} for m in auth],
            capabilities=self._caps, pid=proc.pid,
            top_level_meta=top_meta or None,
            auth_status=self.auth_status,
)
        self._proc = proc
        return proc

    async def _apply_config_options(self, proc: Any, sid: str, resp: dict) -> None:
        """Set this backend's ``config_options`` on session ``sid``, in the order written, each checked against
        what the agent offers (``resp``: the answer that opened the session). Nothing is sent when none are
        configured. An option or a value the agent does not offer, a refused request, or an answer that shows
        another value raises ``BackendError``: the session is not used with the agent's own defaults."""
        if not self.config_options:
            return
        offered = resp.get("configOptions") if isinstance(resp.get("configOptions"), list) else []
        for cid, value in self.config_options.items():
            opt = next((o for o in offered if isinstance(o, dict) and o.get("id") == cid), None)
            if opt is None:
                ids = ", ".join(str(o.get("id")) for o in offered if isinstance(o, dict)) or "none"
                raise BackendError(f"backend {self.name!r}: config option {cid!r} is not offered (offered: {ids})")
            if opt.get("category") == "mode":
                raise BackendError(f"backend {self.name!r}: config option {cid!r} is the approval mode: "
                                   f"set it with session_mode, not config_options")
            allowed = option_values(opt)
            if value not in allowed:
                raise BackendError(f"backend {self.name!r}: config option {cid!r} cannot be {value!r} "
                                   f"(allowed: {', '.join(allowed) or 'none'})")
            try:
                out = await proc.request("session/set_config_option",
                                         {"sessionId": sid, "configId": cid, "value": value}, self.request_timeout_s)
            except (TimeoutError, RpcError, AgentExited) as exc:
                raise BackendError(f"backend {self.name!r}: could not set config option {cid!r} to {value!r}: "
                                   f"{exc}") from exc
            if isinstance(out, dict) and isinstance(out.get("configOptions"), list):
                offered = out["configOptions"]       # (one choice can change what the next option offers)
                now = next((o.get("currentValue") for o in offered if isinstance(o, dict) and o.get("id") == cid),
                           value)
                if now != value:
                    raise BackendError(f"backend {self.name!r}: the agent kept config option {cid!r} at "
                                       f"{now!r}, not {value!r}")

    async def _select_mode(self, proc: JsonRpcProcess, sid: str, cwd: str, resp: dict) -> BackendSession:
        modes = resp.get("modes") if isinstance(resp.get("modes"), dict) else None
        available: list[str] = []
        current: str | None = None
        via = None
        config_id = None
        if modes:
            available = [m["id"] for m in modes.get("availableModes") or []
                         if isinstance(m, dict) and isinstance(m.get("id"), str)]
            current = modes.get("currentModeId") if isinstance(modes.get("currentModeId"), str) else None
            via = "set_mode"
        else:  # newer agents may expose the approval mode only as a config option with category "mode"
            for opt in resp.get("configOptions") or []:
                if isinstance(opt, dict) and opt.get("category") == "mode" and opt.get("type") == "select":
                    config_id = opt.get("id")
                    vals = opt.get("options") or []
                    flat = []
                    for v in vals:
                        if isinstance(v, dict) and "value" in v:
                            flat.append(v["value"])
                        elif isinstance(v, dict) and isinstance(v.get("options"), list):  # grouped
                            flat += [x.get("value") for x in v["options"] if isinstance(x, dict)]
                    available = [v for v in flat if isinstance(v, str)]
                    current = opt.get("currentValue") if isinstance(opt.get("currentValue"), str) else None
                    via = "set_config_option"
                    break
        note = None
        target = None
        if self.session_mode:
            if self.strict_asking_mode and self.session_mode not in ASKING_MODES:
                raise BackendError(
                    f"backend {self.name!r}: strict_asking_mode refusing session {sid}: "
                    f"configured mode {self.session_mode!r} is not an asking mode (allowed: {', '.join(ASKING_MODES)})"
)
            if self.session_mode in available:
                target = self.session_mode
            else:
                if self.strict_asking_mode:
                    raise BackendError(
                        f"backend {self.name!r}: strict_asking_mode refusing session {sid}: "
                        f"configured mode {self.session_mode!r} not offered (offered: {', '.join(available) or 'none'})"
)
                note = (f"configured mode {self.session_mode!r} is not offered "
                        f"(offered: {', '.join(available) or 'none'}); falling back to an asking mode")
        if target is None:
            target = next((m for m in ASKING_MODES if m in available), None)
        selected = current
        if target is not None and target != current:
            try:
                if via == "set_mode":
                    await proc.request("session/set_mode", {"sessionId": sid, "modeId": target},
                                       self.request_timeout_s)
                else:
                    await proc.request("session/set_config_option",
                                       {"sessionId": sid, "configId": config_id, "value": target},
                                       self.request_timeout_s)
                selected = target
            except (TimeoutError, RpcError, AgentExited) as exc:
                note = ((note + "; ") if note else "") + f"could not select mode {target!r}: {exc}"
                if self.strict_asking_mode:
                    raise BackendError(
                        f"backend {self.name!r}: strict_asking_mode refusing session {sid}: "
                        f"failed to select asking mode {target!r} ({exc})"
) from exc
        elif target is None:
            note = ((note + "; ") if note else "") + "the agent offers no known asking mode; manual approval " \
                                                      "is not guaranteed"
            if self.strict_asking_mode:
                raise BackendError(
                    f"backend {self.name!r}: strict_asking_mode refusing session {sid}: "
                    f"agent offers no known asking mode (offered: {', '.join(available) or 'none'})"
)
        if self.strict_asking_mode and selected not in ASKING_MODES:
            raise BackendError(
                f"backend {self.name!r}: strict_asking_mode refusing session {sid}: "
                f"effective mode {selected!r} is not an asking mode"
)
        return BackendSession(
            id=sid, backend=self.name, cwd=cwd, modes_available=tuple(available), mode_initial=current,
            mode_selected=selected, mode_asks=selected in ASKING_MODES, mode_note=note,
)

    # -- turns -------------------------------------------------------------------------------

    def _mint_job(self) -> str:
        self._job_seq += 1
        return f"{self.name}-job-{self._job_seq}"

    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def _begin_turn(self, state: _Session, job: str, blocks: list[dict]) -> None:
        # Mark busy synchronously, so a prompt arriving before the task runs is queued, never sent
        # concurrently (a second session/prompt would preempt the running turn).
        sid = state.info.id
        if self._proc is None or state.closed:
            self._emit(BackendEvent("turn_error", self.name, sid, job, error="session closed before the turn started"))
            return
        if self.require_subscription and self.is_api_key_billing():
            self._emit(BackendEvent("turn_error", self.name, sid, job,
                                    error="backend reported API-key billing; refusing turn under subscription-only policy"))
            self._continue(state)
            return
        state.busy, state.active_job, state.cancelling_job = True, job, None
        state.buffer, state.final_segment, state.saw_tool_since_text = "", "", False
        self._emit(BackendEvent("turn_started", self.name, sid, job))
        self._spawn(self._run_turn(state, job, blocks, self._proc))

    async def _run_turn(self, state: _Session, job: str, blocks: list[dict], proc: JsonRpcProcess) -> None:
        sid = state.info.id
        stop_reason = None
        error = None
        try:
            resp = await proc.request("session/prompt", {"sessionId": sid, "prompt": blocks}, timeout=self.turn_timeout_s)
            stop_reason = resp.get("stopReason") if isinstance(resp, dict) else None
        except TimeoutError:
            error = f"agent turn timed out after {self.turn_timeout_s:g} s"
            try:
                await proc.notify("session/cancel", {"sessionId": sid})
            except Exception:
                pass
        except AgentExited:
            if state.closed:
                return  # the exit handler already reported this turn
            error = "the agent process exited during the turn"
        except RpcError as exc:
            error = f"agent error: {describe.clean_text(exc.message, 500)} (code {exc.code})"
        except asyncio.CancelledError:
            return
        if state.closed or state.active_job != job:
            return
        self._end_turn(state, job, stop_reason, error)
        self._continue(state)

    def _end_turn(self, state: _Session, job: str, stop_reason: str | None, error: str | None) -> None:
        sid = state.info.id
        raw_buffer = state.buffer.strip()
        raw_final = state.final_segment.strip()
        # Full-text redaction AFTER chunk reassembly so credentials split across chunks never leak.
        buffer = describe.redact(raw_buffer)
        final_seg = describe.redact(raw_final)
        summary_source = final_seg or buffer
        state.busy, state.active_job, state.cancelling_job = False, None, None
        state.buffer, state.final_segment, state.saw_tool_since_text = "", "", False
        # A permission still parked for this turn can no longer be acted on.
        self.broker.withdraw(backend=self.name, session_id=sid, reason="the turn ended")
        if error is not None:
            self._emit(BackendEvent("turn_error", self.name, sid, job, error=error, detail=buffer or None))
        elif stop_reason == "end_turn":
            self._emit(BackendEvent("turn_complete", self.name, sid, job, stop_reason=stop_reason,
                                    summary=describe.clamp_conclusion(summary_source, describe.MAX_SUMMARY_CHARS),
                                    detail=buffer or None))
        elif stop_reason == "cancelled":
            self._emit(BackendEvent("turn_error", self.name, sid, job, error="cancelled", stop_reason=stop_reason,
                                    detail=buffer or None))
        elif stop_reason == "refusal":
            self._emit(BackendEvent("turn_error", self.name, sid, job, stop_reason=stop_reason,
                                    error="the agent declined to continue the task", detail=buffer or None))
        elif stop_reason in ("max_tokens", "max_turn_requests"):
            self._emit(BackendEvent("turn_error", self.name, sid, job, stop_reason=stop_reason,
                                    error="the task stopped early (token or turn limit); ask to continue it",
                                    detail=buffer or None))
        else:
            self._emit(BackendEvent("turn_error", self.name, sid, job, stop_reason=stop_reason,
                                    error=f"the turn ended unexpectedly (stopReason {stop_reason!r})"))

    def _continue(self, state: _Session) -> None:
        if state.closed or state.busy or not state.queue:
            return
        job, blocks = state.queue.popleft()
        self._begin_turn(state, job, blocks)

    # -- inbound -----------------------------------------------------------------------------

    def _on_notification(self, method: str, params: Any) -> None:
        if method in ("_auth/status_update", "auth/status_update") and isinstance(params, dict):
            st = params.get("authStatus")
            self._auth_status = st if isinstance(st, dict) else params
            return
        if method != "session/update" or not isinstance(params, dict):
            return
        state = self._sessions.get(params.get("sessionId"))  # type: ignore[arg-type]
        if state is None or state.closed or state.replaying:
            return
        update = params.get("update")
        if not isinstance(update, dict):
            return
        sid, job = state.info.id, state.active_job
        kind = update.get("sessionUpdate")
        act = describe.activity_from_update(update, self.name, sid, job, state.info.cwd)
        if act is not None:
            self._emit(act)
        if kind == "agent_message_chunk":
            content = update.get("content")
            if isinstance(content, dict) and isinstance(content.get("text"), str):
                piece = describe.strip_control(content["text"])
                state.buffer = (state.buffer + piece)[-describe.MAX_DETAIL_CHARS:]
                if state.saw_tool_since_text:
                    state.final_segment = piece[-describe.MAX_DETAIL_CHARS:]
                    state.saw_tool_since_text = False
                else:
                    state.final_segment = (state.final_segment + piece)[-describe.MAX_DETAIL_CHARS:]
        elif kind == "tool_call":
            state.saw_tool_since_text = True
            title = update.get("title")
            summary = describe.one_line(describe.redact(title))[:300] if isinstance(title, str) else ""
            self._emit(BackendEvent("progress", self.name, sid, job, summary=summary or "running a tool"))
        elif kind == "current_mode_update" and isinstance(update.get("currentModeId"), str):
            new_mode = update["currentModeId"]
            state.mode_current = new_mode
            if self.strict_asking_mode and new_mode not in ASKING_MODES:
                if self._proc is not None and state.busy:
                    self._spawn(self._proc.notify("session/cancel", {"sessionId": sid}))
                self._close_session(
                    state,
                    f"strict_asking_mode closed session after mode switched to {new_mode!r}",
)

    async def _on_request(self, method: str, params: Any) -> Any:
        if method == "session/request_permission":
            return await self._on_permission(params)
        # fs/* and terminal/* were declined at initialize; everything else is unknown.
        raise RpcError(METHOD_NOT_FOUND, f"method not supported by this client: {method}")

    async def _on_permission(self, params: Any) -> dict:
        cancelled = {"outcome": {"outcome": "cancelled"}}
        if not isinstance(params, dict):
            return cancelled
        state = self._sessions.get(params.get("sessionId"))  # type: ignore[arg-type]
        if state is None or state.closed:
            return cancelled
        details = describe.permission_details(params.get("toolCall"), state.info.cwd)
        options = describe.parse_options(params.get("options"))
        title = describe.clean_text(describe.describe_tool_call(details), 1000)
        policy = self.permission_policy
        if policy is not None:
            try:
                auto = policy(state.info, details, params.get("toolCall"))
            except Exception:  # noqa: BLE001 - a broken policy never approves anything
                auto = None
            if auto == "allow":
                from ..permissions import choose_option
                option, _why = choose_option(options, "allow")      # one-time only, never a persistent grant
                if option is not None:
                    self._emit(BackendEvent(
                        "activity", self.name, state.info.id, state.active_job, kind="tool",
                        text=f"auto-allowed (inside the task's own directory): {title}"[:500], details=details))
                    return {"outcome": {"outcome": "selected", "optionId": option.option_id}}
        pending = self.broker.register(backend=self.name, session_id=state.info.id, job_ref=state.active_job,
                                       title=title, options=options, details=details)
        self._emit(BackendEvent(
            "permission_request", self.name, state.info.id, state.active_job, request_id=pending.request_id,
            title=title, options=options, details=details, important=pending.important,
            expires_at=pending.expires_at,
))
        res = await pending.future
        self._emit(BackendEvent(
            "permission_resolved", self.name, state.info.id, pending.job_ref, request_id=pending.request_id,
            decision=res.decision, outcome=res.outcome, option_id=res.option_id, by_us=res.by_us,
            reason=res.reason,
))
        return res.response

    def _on_exit(self, generation: int, code: int | None) -> None:
        if self._closing or generation != self._generation:
            return
        self._proc = None
        detail = f"the agent process exited unexpectedly (code {code}); see {self.stderr_log}"
        for state in self._sessions.values():
            if state.generation == generation and not state.closed:
                self._close_session(state, detail)

    def _close_session(self, state: _Session, detail: str) -> None:
        sid = state.info.id
        self.broker.withdraw(backend=self.name, session_id=sid, reason=detail)
        if state.busy and state.active_job:
            self._emit(BackendEvent("turn_error", self.name, sid, state.active_job, error=detail))
        for job, _ in state.queue:
            self._emit(BackendEvent("turn_error", self.name, sid, job, error=detail))
        state.queue.clear()
        state.closed, state.busy, state.active_job = True, False, None
        self._emit(BackendEvent("session_closed", self.name, sid, error=detail))

    def _emit(self, event: BackendEvent) -> None:
        self.recent_events.append(event)
        for sub in list(self._subscribers):
            if sub.session_id is None or sub.session_id == event.session_id:
                sub.queue.put_nowait(event)
