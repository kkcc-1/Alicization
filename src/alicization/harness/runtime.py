"""Harness runtime: one per conversation (per ``DuplexController``), off unless ``controller.harness.enabled``.

It owns the tool registry, the task ledger, the notification queue, the view of pending permission requests
and the pump that turns background-agent events into ledger updates and notifications. The controller calls
it through a handful of hooks; nothing here touches audio or playback.

Injection points (all optional; a missing one removes the tools that need it):

* ``backend``          optional background-task backend adaptor.
* ``memory``           optional key-value/history store adaptor.
* ``prompt_provider``  optional ``system_prompt(persona, lang) -> str`` override callable.
* ``web_lookup``       optional lookup callable.
* ``weather_fetch``    optional fetch callable for tests.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import inspect
import json
import logging
import math
import re
import threading
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from alicization.harness.ledger import TaskLedger
from alicization.harness.notifications import (DEDUPE_NOTE_FOUND, DEDUPE_NOTE_NOT_FOUND, DEDUPE_NOTE_NOT_FOUND_NEUTRAL, OFFER, RESULT_KINDS,
                                                 PREAMBLES, Notification, NotificationQueue, harness_rules, instruction_for,
                                                 late_instruction, make_envelope, search_not_found, turn_ordinal,
                                                 with_plain_instruction, without_instruction, without_notification_rules)
from alicization.harness.notifications import NOT_FOUND_HISTORY_MODES, NOT_FOUND_KNOWLEDGE_MODES, with_history_note
from alicization.harness.notifications import MERGE_MAX, MERGED_SEARCH, envelope_text
from alicization.harness.notifications import answer_rule_lines
from alicization.harness.tools import Receipt, Tool, ToolContext, ToolRegistry, ToolResult

log = logging.getLogger("harness")


@dataclass
class HarnessConfig:
    enabled: bool = False
    tools: list[str] | None = None           # names to offer (None = every available built-in)
    max_tool_rounds: int = 3                 # tool rounds per user turn; the last continuation gets no tools
    sync_budget_s: float = 1.5               # sync tools are cut off after this (async tools: receipt deadline)
    transcript_wait_s: float = 1.0           # wait this long for the user's transcript before a continuation
    notification_max_age_s: float = 600.0    # a notification not announced by then is dropped (undelivered)
    floor_quiet_ms: float = 800.0            # silence after the user's last speech before an announcement
    announce_gap_ms: float = 0.0             # optional post-playback gap before an announcement starts
    poll_ms: float = 200.0                   # how often the controller looks for a free floor
    announce_permissions: str = "all"        # all | important
    timezone: str = "UTC"
    default_city: str = "New York"
    weather: dict[str, Any] = field(default_factory=dict)
    user_id: str = "default"                 # session user id when client sends none
    web_search: dict[str, Any] = field(default_factory=dict)
    backend: dict[str, Any] = field(default_factory=dict)
    memory: dict[str, Any] = field(default_factory=dict)
    prompt_provider: dict[str, Any] = field(default_factory=dict)
    retrieval: dict[str, Any] = field(default_factory=dict)
    memory_catchup_min_age_s: float = 0.0
    memory_parts: dict[str, Any] = field(default_factory=dict)
    office: dict[str, Any] = field(default_factory=dict)
    stale_results: dict[str, Any] = field(default_factory=dict)
    tool_factories: list[Any] = field(default_factory=list)
    reason: dict[str, Any] = field(default_factory=dict)
    session_notes: dict[str, Any] = field(default_factory=dict)
    client_tools: dict[str, Any] = field(default_factory=dict)
    preamble: str = "default"                # default | short
    preamble_no_offer: bool = False
    memory_scope: dict[str, Any] = field(default_factory=dict)
    answer_rules: dict[str, Any] = field(default_factory=dict)
    askback: dict[str, Any] = field(default_factory=dict)
    memory_v2_tools: bool = False
    # Deduplication of multi-round tool calls within one reply: "name" | "name_args"
    tool_dedupe: str = "name"
    # Serialize write/unknown/client tool calls across execution barriers within one round while keeping
    # contiguous read-only calls concurrent. False (default) runs all calls via asyncio.gather.
    tool_write_serial: bool = False
    # Realtime API switches:
    #   exclude_used_tools: False keeps all tools offered across continuation rounds.
    #   notification_rules: False drops the ``## [NOTIFICATION]`` block from harness rules.
    #   rules_mode:         "default" | "none" ("none" omits HARNESS_RULES so client instructions pass verbatim).
    exclude_used_tools: bool = True
    notification_rules: bool = True
    rules_mode: str = "default"

    @classmethod
    def from_mapping(cls, d: dict[str, Any] | None) -> "HarnessConfig":
        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"unknown controller.harness keys: {unknown}")
        answer_rule_lines(d.get("answer_rules"))       # unknown keys / versions fail at start-up
        if (d.get("askback") or {}).get("enabled"):
            raise ValueError("controller.harness.askback is not supported in this branch")
        if d.get("preamble", "default") not in PREAMBLES:
            raise ValueError(f"unknown controller.harness.preamble {d['preamble']!r} (one of {PREAMBLES})")
        if d.get("tool_dedupe", "name") not in TOOL_DEDUPE_MODES:
            raise ValueError(f"unknown controller.harness.tool_dedupe {d['tool_dedupe']!r} (one of {TOOL_DEDUPE_MODES})")
        if "tool_write_serial" in d and not isinstance(d["tool_write_serial"], bool):
            raise ValueError(f"controller.harness.tool_write_serial must be bool, got {d['tool_write_serial']!r}")
        if d.get("rules_mode", "default") not in RULES_MODES:
            raise ValueError(f"unknown controller.harness.rules_mode {d['rules_mode']!r} (one of {RULES_MODES})")
        if not isinstance(d.get("exclude_used_tools", True), bool):
            raise ValueError(f"controller.harness.exclude_used_tools must be bool, got {d['exclude_used_tools']!r}")
        if not isinstance(d.get("notification_rules", True), bool):
            raise ValueError(f"controller.harness.notification_rules must be bool, got {d['notification_rules']!r}")
        return cls(**d)


@dataclass
class Continuation:
    """What the next ``respond`` of a turn gets instead of the user's audio."""

    items: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None
    round: int
    kind: str = "tool"                       # tool | notification | fixed
    text: str = ""                           # kind fixed: the line said instead of a model request (no items, tools)


@dataclass
class CallOutcome:
    call: dict[str, Any]                     # {id, name, arguments}
    tool: Tool | None
    result: ToolResult | Receipt

    @property
    def is_receipt(self) -> bool:
        return isinstance(self.result, Receipt)

    def items(self) -> list[dict[str, Any]]:
        return [{"type": "tool_call", "id": self.call["id"], "name": self.call.get("name") or "",
                 "arguments": self.call.get("arguments") if self.call.get("arguments") is not None else {}},
                {"type": "tool_result", "id": self.call["id"], "name": self.call.get("name") or "",
                 "content": self.result.content()}]


@dataclass
class PendingPermission:
    request_id: str
    task_id: str | None
    backend: str
    session_id: str | None
    title: str
    important: bool
    received_at: float                       # runtime clock (same clock as the controller)
    expires_at: float | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"request_id": self.request_id, "task_id": self.task_id, "backend": self.backend, "title": self.title,
                "important": self.important, "expires_at": self.expires_at, "details": self.details}


def load_factory(spec: str) -> Callable[..., Any]:
    """``"package.module:attr.attr"`` -> the object."""
    mod, _, attr = spec.partition(":")
    obj: Any = importlib.import_module(mod)
    for part in attr.split(".") if attr else []:
        obj = getattr(obj, part)
    return obj


async def _maybe_await(v: Any) -> Any:
    return await v if inspect.isawaitable(v) else v


_DENIAL_ABORT = re.compile(r"cancel|reject|denied|declined|not allowed|permission", re.I)
_USER_ID_BAD = re.compile(r"[^A-Za-z0-9_.@-]+")
_KEEP_TASKS: set[asyncio.Task[Any]] = set()
_CLOCK_PREFIXES = ("Current date and time:",)
MAX_MEMORY_CHARS = 2000
RETRIEVAL_DEFAULTS = {"enabled": True, "k": 3, "budget_ms": None, "wait_ms": 0.0, "query_turns": 2,
                      "max_chars": 700,
                      "own_session": "exclude", "own_recent": 8,
                      "kinds": None,
                      "turn_min_age_s": None,
                      "adaptive_gate": False,
                      "turn_bound": False,
                      "persona_scoped": False,
                      "min_score": 0.0,
                      "patch_wait_ms": 25.0}
STALE_DEFAULTS: dict[str, Any] = {
    "hold_superseded": False,
    "supersede_kinds": ["search"],
    "cancel_phrases": False,
    "explicit_cancel": False,
    "late_preface": False,
    "late_after_s": 60.0,
    "order": "fifo",
    "not_found_instruction": False,
    "not_found_history": "keep",
    "echo_check": "off",
    "ask_back_check": "off",
    "number_context": "off",
    "number_fallback": "drop",
    "number_decimal_forms": False,
    "number_hold": "clause",
    "number_note_units": "always",
    "number_check": "off",
    "not_found_knowledge": "allow",
    "history_instruction": "keep",
    "hint": "none",
    "cut_wait_s": 0.0,
    "stop_phrases": False,
    "stop_agent": "previous_turn",
    "stop_reply": False,
    "stop_redirect": "full",
    "supersede_mode": "hold",
    "defer_wait_s": 20.0,
    "merge_same_kind": False,
    "merge_wait_s": 20.0,
}
MERGE_KINDS = frozenset({"search"})
STOP_AGENT_MODES = ("previous_turn", "never", "all")
TOOL_DEDUPE_MODES = ("name", "name_args")
RULES_MODES = ("default", "none")


def _canon_arg(v: Any) -> Any:
    """Canonicalize tool arguments for exact duplicate detection.

    Recursive dict key sort, numeric normalization (1.0 -> 1 while preserving bool/str/null), list order preserved,
    leading/trailing string whitespace trimmed only.
    """
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return int(v) if math.isfinite(v) and v.is_integer() else v
    if isinstance(v, str):
        return v.strip()
    if isinstance(v, dict):
        return {str(k): _canon_arg(val) for k, val in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if isinstance(v, (list, tuple)):
        return [_canon_arg(x) for x in v]
    return repr(v)


def canonical_tool_key(name: str | None, arguments: Any) -> str:
    """Canonical deduplication key for ``(tool_name, arguments)`` under ``harness.tool_dedupe: name_args``."""
    args = arguments
    if args is None:
        args = {}
    elif isinstance(args, str):
        s = args.strip()
        if not s:
            args = {}
        else:
            try:
                parsed = json.loads(s)
                args = {} if parsed is None else parsed
            except (ValueError, TypeError):
                args = s
    return json.dumps([name or "", _canon_arg(args)], sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def normalize_query(q: str) -> str:
    """Search de-duplication key: NFKC, lower case, punctuation and symbols as spaces, spaces collapsed."""
    s = unicodedata.normalize("NFKC", q or "").lower()
    s = "".join(" " if ch.isspace() or unicodedata.category(ch)[0] in "PS" else ch for ch in s)
    return " ".join(s.split())


def sanitize_user_id(raw: Any, default: str = "default") -> str:
    """A client-supplied user id -> a short, path- and log-safe token. Anything else (empty, not a string, only
    unsafe characters) -> ``default``. The memory store maps the id to a directory name of its own as well."""
    if not isinstance(raw, str):
        return default
    s = _USER_ID_BAD.sub("", raw.strip())[:64].strip(".")
    return s or default


def _accepts(fn: Any, name: str) -> bool:
    try:
        ps = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in ps or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in ps.values())


def _hit_text(h: Any) -> str:
    if isinstance(h, str):
        return h
    if isinstance(h, dict):
        return str(h.get("text") or h.get("fact") or h.get("content") or "")
    return str(getattr(h, "text", None) or getattr(h, "fact", None) or h)


def _bounded(text: str, max_chars: int) -> str:
    """Cut at a line boundary (never in the middle of a memory line)."""
    if len(text) <= max_chars:
        return text
    out, used = [], 0
    for line in text.split("\n"):
        if used + len(line) + 1 > max_chars:
            break
        out.append(line)
        used += len(line) + 1
    return "\n".join(out)


def _attr(ev: Any, name: str, default: Any = None) -> Any:
    if isinstance(ev, dict):
        return ev.get(name, default)
    return getattr(ev, name, default)


class HarnessRuntime:
    def __init__(self, cfg: HarnessConfig | dict[str, Any] | None = None, *, backend: Any = None, memory: Any = None,
                 prompt_provider: Any = None, web_lookup: Callable[..., Any] | None = None,
                 weather_fetch: Callable[[str, float], Any] | None = None, registry: ToolRegistry | None = None,
                 clock: Callable[[], float] = time.monotonic, wall_clock: Callable[[], datetime] | None = None,
                 reason_solver: Any = None):
        self.cfg = cfg if isinstance(cfg, HarnessConfig) else HarnessConfig.from_mapping(cfg)
        self.backend = backend
        self.memory = memory
        self.prompt_provider = prompt_provider
        self.web_lookup = web_lookup
        self.weather_fetch = weather_fetch
        self.clock = clock
        self._wall_clock = wall_clock
        self.session_id = ""
        self.reply_language = "ja"
        # Per-brain prompt settings for an audio brain (core/audio_brain.py),
        # set by the controller when the session's brain changes. Defaults = the prompt as before.
        self.persona_profile = "full"            # full | compact: the character card variant
        self.speaker_rules = False               # the tool section for a brain whose tools a co-pilot calls
        self.persona_id: str | None = None       # current persona id (set by controller; used for persona_scoped memory)
        self._listeners: list[Callable[[str], None]] = []
        sc = dict(STALE_DEFAULTS)
        sc.update(self.cfg.stale_results or {})
        unknown = set(sc) - set(STALE_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown controller.harness.stale_results keys: {sorted(unknown)}")
        if sc["history_instruction"] not in ("keep", "drop", "plain"):
            raise ValueError(f"stale_results.history_instruction must be keep, drop or plain, "
                             f"got {sc['history_instruction']!r}")
        if sc["not_found_history"] not in NOT_FOUND_HISTORY_MODES:
            raise ValueError(f"stale_results.not_found_history must be one of {NOT_FOUND_HISTORY_MODES}, "
                             f"got {sc['not_found_history']!r}")
        if sc["echo_check"] not in ("off", "retry"):
            raise ValueError(f"stale_results.echo_check must be off or retry, got {sc['echo_check']!r}")
        if sc["ask_back_check"] not in ("off", "retry"):
            raise ValueError(f"stale_results.ask_back_check must be off or retry, got {sc['ask_back_check']!r}")
        if sc["number_context"] not in ("off", "on"):
            raise ValueError(f"stale_results.number_context must be off or on, got {sc['number_context']!r}")
        if sc["number_fallback"] not in ("drop", "pass"):
            raise ValueError(f"stale_results.number_fallback must be drop or pass, got {sc['number_fallback']!r}")
        if sc["number_note_units"] not in ("always", "same_lang"):
            raise ValueError(f"stale_results.number_note_units must be always or same_lang, "
                             f"got {sc['number_note_units']!r}")
        if sc["number_hold"] not in ("clause", "reply"):
            raise ValueError(f"stale_results.number_hold must be clause or reply, got {sc['number_hold']!r}")
        if sc["number_check"] not in ("off", "retry"):
            raise ValueError(f"stale_results.number_check must be off or retry, got {sc['number_check']!r}")
        if sc["not_found_knowledge"] not in NOT_FOUND_KNOWLEDGE_MODES:
            raise ValueError(f"stale_results.not_found_knowledge must be one of {NOT_FOUND_KNOWLEDGE_MODES}, "
                             f"got {sc['not_found_knowledge']!r}")
        if sc["hint"] not in ("none", "offer"):
            raise ValueError(f"stale_results.hint must be none or offer, got {sc['hint']!r}")
        if sc["stop_agent"] not in STOP_AGENT_MODES:
            raise ValueError(f"stale_results.stop_agent must be one of {STOP_AGENT_MODES}, got {sc['stop_agent']!r}")
        if sc["stop_redirect"] not in ("full", "rest"):
            raise ValueError(f"stale_results.stop_redirect must be full or rest, got {sc['stop_redirect']!r}")
        if sc["supersede_mode"] not in ("hold", "defer"):
            raise ValueError(f"stale_results.supersede_mode must be hold or defer, got {sc['supersede_mode']!r}")
        sc["supersede_kinds"] = list(sc["supersede_kinds"] or [])
        self.stale_cfg = sc
        self.askback_cfg: dict[str, Any] = {"enabled": False}
        self.askback_on = False
        self.askback_judge: Any = None
        self.askback_slots: dict[str, Any] = {}
        self.askback_supply_turns: dict[str, dict[str, Any]] = {}
        self._stops: dict[str, dict[str, Any]] = {}          # turn id -> the stop that turn said (stop_phrases)
        self._awaiting_text: dict[str, dict[str, Any]] = {}   # turn id -> judgement put off until its transcript
        self.ledger = TaskLedger(on_change=lambda: self._changed("tasks"))
        self.notifications = NotificationQueue(clock=clock, max_age_s=self.cfg.notification_max_age_s,
                                               on_change=lambda: self._changed("notifications"),
                                               order=sc["order"])
        self.permissions: dict[str, PendingPermission] = {}
        self._bg: dict[str, asyncio.Task[Any]] = {}          # task_id -> local background work (searches)
        self._spawned: set[asyncio.Task[Any]] = set()
        # Run by close(), in reverse order of registration: tools that hold a connection (the IMAP reader of the
        # office mail tools) register their clean-up here. Sync callables run in a worker thread.
        self.closers: list[Callable[[], Any]] = []
        # Extra lines after HARNESS_RULES in the system prompt, added by tools while the registry is built
        # (e.g. the office tools: mail is enabled but has no credentials, so say so instead of guessing).
        self.prompt_notes: list[str] = []
        self._agent_session: Any = None
        self._agent_lock = asyncio.Lock()
        self._events: Any = None
        self._pump_task: asyncio.Task[None] | None = None
        self._orphans: dict[str, list[Any]] = {}             # backend events whose job_ref is not mapped yet
        self.user_id = sanitize_user_id(self.cfg.user_id)
        self._memory_blocks: dict[str, Any] = {}             # reply language -> preloaded block (raw)
        self._preloads: dict[str, asyncio.Task[Any]] = {}
        self._memory_writes = 0                              # turns / facts written for self.user_id
        self._mem_queue: asyncio.Queue[Any] | None = None    # ordered append_turn writer
        self.dedupe_user_commits = False                       # set by the controller (controller.addressee.split)
        self._committed_user: dict[str, str] = {}
        self._mem_writer: asyncio.Task[None] | None = None
        rc = dict(RETRIEVAL_DEFAULTS)
        rc.update(self.cfg.retrieval or {})
        unknown = set(rc) - set(RETRIEVAL_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown controller.harness.retrieval keys: {sorted(unknown)}")
        self.retrieval_cfg = rc
        ms = dict(self.cfg.memory_scope or {})
        unknown = set(ms) - {"block", "reminder", "referent", "structured", "canonical_merge"}
        if unknown:
            raise ValueError(f"unknown controller.harness.memory_scope keys: {sorted(unknown)}")
        self.scope_block = bool(ms.get("block"))
        self.scope_reminder = bool(ms.get("reminder"))
        self.scope_structured = bool(ms.get("structured"))
        self.scope_canonical_merge = bool(ms.get("canonical_merge"))
        ref = ms.get("referent")
        if isinstance(ref, str) and ref not in ("v1", "v2"):
            raise ValueError(f"unknown controller.harness.memory_scope.referent {ref!r} (true, v1 or v2)")
        self.scope_referent: bool | str = ref if ref == "v2" else bool(ref)
        if (self.cfg.reason or {}).get("enabled"):
            raise ValueError("controller.harness.reason is not supported in this branch")
        self.reason_cfg = None
        self.reason_solver = reason_solver
        self.reason_escalator: Any = None
        self.dedupe_note_neutral = False
        self.reason_triage: Any = None
        self.reason_offered = False
        # Optional rolling consolidation counter (inactive unless configured).
        self._roll_users = 0
        self._roll_task: asyncio.Task[Any] | None = None
        self.notes = self._build_notes()
        self.rolls: list[dict[str, Any]] = []                # reports of the rolling passes (diagnostics)
        self._user_texts: list[str] = []                     # committed user transcripts (retrieval query)
        self._user_text_ids: list[str | None] = []           # ... their turn ids (a retracted turn leaves the query)
        self._retrieved: list[str] = []                      # lines of the last finished retrieval
        self._retrieved_refs: list[Any] = []                 # (kind, id) per line, with session notes on
        self._retrieved_fp: Any = None                       # DB fingerprint captured when self._retrieved was fetched
        self._retrieved_turn_id: str | None = None           # turn_id whose query produced self._retrieved (turn_bound)
        self._retrieval_seq: int = 0                         # monotonic token preventing late retrieval overwrites
        self._retrieval_task: asyncio.Task[None] | None = None
        self._session_meta_saved: bool = False
        self.last_retrieval: dict[str, Any] = {}
        self.after_close: asyncio.Task[Any] | None = None    # memory flush + consolidation (tests await it)
        self.closed = False
        # Client tools of this conversation (client_tools.enabled); None = off: tool_schemas / execute / the prompt
        # take exactly the code paths they took before the option existed.
        from alicization.harness.client_tools import ClientToolBridge, client_tools_config
        ct = client_tools_config(self.cfg.client_tools)
        self.client_tools: ClientToolBridge | None = (
            ClientToolBridge(ct, clock=clock, reserved=lambda: self.registry.names) if ct["enabled"] else None)
        if registry is None:
            tools_out: list[Tool] = []
            for spec in self.cfg.tool_factories or []:
                if isinstance(spec, str):
                    tools_out.extend(load_factory(spec)(self) or [])
                elif isinstance(spec, dict) and spec.get("factory"):
                    tools_out.extend(load_factory(spec["factory"])(self, **dict(spec.get("kwargs") or {})) or [])
            if self.cfg.tools is not None:
                allow = set(self.cfg.tools)
                tools_out = [t for t in tools_out if t.name in allow]
            registry = ToolRegistry(tools_out)
        self.registry = registry

    # ------------------------------------------------------------------ wiring
    def add_listener(self, fn: Callable[[str], None]) -> None:
        """``fn(kind)`` with kind tasks | notifications | permissions whenever that panel state changes."""
        self._listeners.append(fn)

    def _changed(self, kind: str) -> None:
        for fn in list(self._listeners):
            try:
                fn(kind)
            except Exception:  # noqa: BLE001
                log.exception("harness listener failed")

    def _build_notes(self) -> Any:
        if (self.cfg.session_notes or {}).get("enabled"):
            raise ValueError("controller.harness.session_notes is not supported in this branch")
        return None

    def now(self) -> datetime:
        if self._wall_clock is not None:
            return self._wall_clock()
        return datetime.now(ZoneInfo(self.cfg.timezone)) if self.cfg.timezone else datetime.now().astimezone()

    async def start(self, session_id: str) -> None:
        """Called once per conversation: memory preload for the reply language (best effort, 2 s at most)."""
        self.session_id = session_id
        if self._has_memory("preload"):
            await self._preload(self.reply_language or "ja", self.user_id)

    def _has_memory(self, method: str) -> bool:
        return self.memory is not None and hasattr(self.memory, method)

    def persona_name(self) -> str | None:
        """Optional display name returned by the prompt provider, or None."""
        v = getattr(self.prompt_provider, "character_name", None)
        if callable(v):
            v = v()
        if not isinstance(v, str):
            return None
        return v.strip() or None

    def _memory_name_kw(self, fn: Any) -> dict[str, Any]:
        """``{"character_name": <persona name>}`` when the memory method takes it and the persona has a name."""
        name = self.persona_name()
        return {"character_name": name} if name and _accepts(fn, "character_name") else {}

    def persona_entities(self) -> list[str]:
        """Character entity terms (names, relations, likes) for memory v2 attribution gating."""
        p = self.prompt_provider
        if p is None:
            return []
        fn = getattr(p, "entity_terms", None)
        if callable(fn):
            try:
                return [str(x) for x in (fn() or []) if x]
            except Exception:  # noqa: BLE001
                pass
        inner = getattr(p, "provider", None)
        spec = getattr(inner, "spec", None) or getattr(p, "spec", None)
        if spec is not None and hasattr(spec, "entity_terms"):
            try:
                return list(spec.entity_terms())
            except Exception:  # noqa: BLE001
                pass
        name = self.persona_name()
        return [name] if name and len(name) >= 2 else []

    def _memory_persona_kw(self, fn: Any, *, scoped: bool = False, entities: bool = False) -> dict[str, Any]:
        """Optional persona_id / persona_scoped / persona_entities kwargs accepted by ``fn``."""
        kw: dict[str, Any] = {}
        if self.persona_id and _accepts(fn, "persona_id"):
            kw["persona_id"] = self.persona_id
        if scoped and self.retrieval_cfg.get("persona_scoped") and _accepts(fn, "persona_scoped"):
            kw["persona_scoped"] = True
        if entities and _accepts(fn, "persona_entities"):
            ents = self.persona_entities()
            if ents:
                kw["persona_entities"] = ents
        return kw

    def _memory_fp(self, uid: str | None = None) -> Any:
        if self.memory is None:
            return None
        u = uid or self.user_id
        if hasattr(self.memory, "live_fingerprint"):
            return self.memory.live_fingerprint(u)
        if hasattr(self.memory, "content_rev"):
            return self.memory.content_rev(u)
        return None

    def sync_memory_fingerprint(self, *, expect_dest_unchanged: bool = False) -> None:
        """Record current fingerprint after an in-conversation tool write already synced into session notes.
        If ``expect_dest_unchanged`` is True and ``dest_fp`` changed (e.g. a concurrent external forget landed
        between ``store.save()`` and this sync), immediately disable ``self.notes`` and clear cached blocks."""
        try:
            fp = self._memory_fp(self.user_id)
            if fp is None:
                return
            prev = getattr(self, "_last_mem_fp", None)
            external_dest = False
            if (isinstance(prev, tuple) and isinstance(fp, tuple)
                    and len(prev) >= 2 and len(fp) >= 2 and fp[1] != prev[1]):
                if expect_dest_unchanged:
                    external_dest = True
                else:
                    # Even on an in-session supersede, external forgets/retractions/conflicts mutate segments [3:].
                    p_parts = str(prev[1]).split("|")
                    c_parts = str(fp[1]).split("|")
                    if p_parts[3:] != c_parts[3:]:
                        external_dest = True
            if external_dest:
                self._memory_blocks.clear()
                if hasattr(self, "_memory_revs"):
                    self._memory_revs.clear()
                self._retrieved = []
                self._retrieved_refs = []
                self._retrieved_fp = None
                if self.notes is not None:
                    self.notes.disable("external_change")
            self._last_mem_fp = fp
        except Exception:  # noqa: BLE001
            pass

    def _check_external_memory_change(self, lang: str | None = None) -> bool:
        """Detect cross-store or cross-process edits/deletes immediately so neither
        ``_memory_blocks`` nor ``self.notes`` serves forgotten plaintext or stale addresses."""
        if self.memory is None:
            return False
        revs = getattr(self, "_memory_revs", {})
        expected_fp = (revs.get(lang) if (lang and lang in revs) else next(iter(revs.values()), None))
        if expected_fp is None:
            expected_fp = getattr(self, "_last_mem_fp", None)
        if expected_fp is None:
            expected_fp = getattr(self, "_retrieved_fp", None)
        if expected_fp is None:
            return False
        try:
            cur_fp = self._memory_fp(self.user_id)
        except Exception:  # noqa: BLE001
            return False
        if cur_fp is None or cur_fp == expected_fp:
            return False
        dest_changed = (
            isinstance(cur_fp, tuple) and isinstance(expected_fp, tuple)
            and len(cur_fp) >= 2 and len(expected_fp) >= 2
            and cur_fp[1] != expected_fp[1]
        ) or (not isinstance(cur_fp, tuple))
        self._memory_blocks.clear()
        revs.clear()
        self._retrieved = []
        self._retrieved_refs = []
        self._retrieved_fp = None
        self._last_mem_fp = cur_fp
        if dest_changed and self.notes is not None:
            self.notes.disable("external_change")
        if lang:
            self._ensure_preload(lang)
        return True

    # ------------------------------------------------------------------ memory: preload and user identity
    async def _preload(self, lang: str, uid: str) -> None:
        fn = self.memory.preload
        pid_at_start = self.persona_id
        fp_at_start = self._memory_fp(uid)
        try:
            kw: dict[str, Any] = {}
            if _accepts(fn, "language"):
                kw["language"] = lang
            kw.update(self._memory_persona_kw(fn, scoped=True))
            call = fn(uid, **kw) if kw else fn(uid)
            block = await asyncio.wait_for(_maybe_await(call), 2.0)
        except Exception as e:  # noqa: BLE001
            log.warning("memory preload failed: %s", e)
            return
        if uid == self.user_id and pid_at_start == self.persona_id:  # drop stale block if user or persona changed
            fp_now = self._memory_fp(uid) if fp_at_start is not None else None
            if fp_at_start is not None and fp_now != fp_at_start:
                return
            prev_fp = getattr(self, "_last_mem_fp", None)
            ret_fp = getattr(self, "_retrieved_fp", None)
            def _dest_diff(a: Any, b: Any) -> bool:
                return (
                    a is not None and b is not None
                    and isinstance(a, tuple) and isinstance(b, tuple)
                    and len(a) >= 2 and len(b) >= 2 and a[1] != b[1]
                )
            if _dest_diff(prev_fp, fp_at_start) or _dest_diff(ret_fp, fp_at_start):
                self._retrieved = []
                self._retrieved_refs = []
                self._retrieved_fp = None
                if self.notes is not None:
                    self.notes.disable("external_change")
            if fp_at_start is not None:
                if not hasattr(self, "_memory_revs"):
                    self._memory_revs: dict[str, Any] = {}
                self._memory_revs[lang] = fp_at_start
                self._last_mem_fp = fp_at_start
            self._memory_blocks[lang] = block

    def _ensure_preload(self, lang: str) -> None:
        if not self._has_memory("preload") or lang in self._memory_blocks:
            return
        t = self._preloads.get(lang)
        if t is not None and not t.done():
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:          # no running loop (sync tests)
            return
        self._preloads[lang] = self.spawn(self._preload(lang, self.user_id))

    def _memory_block(self, lang: str) -> Any:
        """The preloaded block for ``lang``; invalidates immediately if an external store/process mutated DB."""
        if self._check_external_memory_change(lang):
            return None
        if lang in self._memory_blocks:
            return self._memory_blocks[lang]
        self._ensure_preload(lang)
        return next(iter(self._memory_blocks.values()), None)

    def memory_text(self, lang: str) -> str | None:
        return None

    def _has_block(self, lang: str) -> bool:
        """A preloaded block with something in it (memory_scope.reminder)."""
        b = self._memory_block(lang)
        if b is None or not b:
            return False
        return not b.is_empty() if hasattr(b, "is_empty") else True

    def owner_memory_changed(self) -> None:
        """The owner edited this user's memory on the desk page: the session notes are off for the rest of this
        conversation continues normally, and the preloaded block / retrieval are refreshed."""
        if self.notes is not None:
            self.notes.disable("owner_edit")
        self.refresh_memory()

    def on_persona_changed(self, persona_id: str | None = None) -> None:
        """The conversation's persona changed: a session-notes pass in flight (written for the previous persona) is
        discarded; with ``retrieval.persona_scoped``, drop stale retrieved lines and reload persona-scoped preload."""
        if persona_id is not None:
            self.persona_id = persona_id
        if self.notes is not None:
            self.notes.persona_changed()
        if self.retrieval_cfg.get("persona_scoped"):
            self._retrieved = []
            self._retrieved_refs = []
            self._retrieved_turn_id = None
            self._memory_blocks.clear()
            self.refresh_memory()

    async def notes_snapshot_ready(self, timeout: float = 1.0) -> None:
        """A tool is about to write this user's long-term memory: the session notes' snapshot first (<= 1 s)."""
        if self.notes is not None:
            await self.notes.snapshot_ready(timeout)

    def stop_notes(self) -> None:
        """The conversation is closing: no session-notes pass applies any more (called first thing by the controller)."""
        if self.notes is not None:
            self.notes.close()

    def _memory_address(self) -> str | None:
        self._check_external_memory_change(self.reply_language)
        if self.notes is not None:
            a = self.notes.address()             # the notes changed how the user wants to be called
            if a is False:
                return None
            if a:
                return a
        block = self._memory_block(self.reply_language)
        if isinstance(block, dict):
            return block.get("address")
        return getattr(block, "address", None)

    def set_user(self, raw_user_id: Any) -> dict[str, Any]:
        """``session.update.user_id``: bind memory to this user (sanitised; empty -> the configured default).

        Allowed until the first turn or fact of this conversation was written to memory: a conversation's
        turns all belong to one user. The preloaded block and the retrieved lines of the previous id are
        dropped at once, so nothing of another user's memory reaches a later request."""
        uid = sanitize_user_id(raw_user_id, sanitize_user_id(self.cfg.user_id))
        if uid == self.user_id:
            return {"status": "unchanged", "user_id": uid}
        if self._memory_writes:
            return {"status": "rejected", "user_id": self.user_id,
                    "reason": "this conversation already wrote memory for another user id"}
        self.user_id = uid
        self._memory_blocks.clear()
        if hasattr(self, "_memory_revs"):
            self._memory_revs.clear()
        self._last_mem_fp = None
        self._retrieved_fp = None
        for t in self._preloads.values():
            t.cancel()
        self._preloads.clear()
        if self._retrieval_task is not None:
            self._retrieval_task.cancel()
        self._retrieved, self._user_texts, self._user_text_ids = [], [], []
        if self.notes is not None:
            self.notes.reset()
        if self.memory is not None and hasattr(self.memory, "bind"):
            self.memory.bind(uid)
        self._ensure_preload(self.reply_language or "ja")
        return {"status": "ok", "user_id": uid}

    def set_reply_language(self, lang: str) -> None:
        """The reply language changed (session.update): load the memory block with that language's labels now,
        so the next request does not have to fall back to another language's block."""
        self.reply_language = lang
        self._check_external_memory_change(lang)
        self._ensure_preload(lang)

    def note_memory_write(self) -> None:
        self._memory_writes += 1

    def refresh_memory(self) -> None:
        """This user's memory was changed outside the conversation (the owner edited it on the desk page): reload
        the preloaded block of every language this conversation holds and redo the last retrieval, in the
        background. Until a reload lands the previous block stays in use, so a request never waits for it; the
        first request after it lands (a few ms of SQLite) carries the new block."""
        if self.closed or self.memory is None:
            return
        uid = self.user_id
        # Clear cached preloaded/retrieved blocks synchronously so forgotten/edited plaintext never leaks
        # into an intervening request before the background reload lands.
        langs = list(self._memory_blocks) or [self.reply_language or "ja"]
        self._memory_blocks.clear()
        if hasattr(self, "_memory_revs"):
            self._memory_revs.clear()
        self._retrieved = []
        self._retrieved_refs = []
        self._retrieved_fp = None
        if self._has_memory("preload"):
            for lang in langs:
                t = self._preloads.get(lang)
                if t is not None and not t.done():
                    t.cancel()
                try:
                    self._preloads[lang] = self.spawn(self._preload(lang, uid))
                except RuntimeError:          # no running loop (sync tests)
                    pass
        if self._retrieval_on() and self._user_texts:
            if self._retrieval_task is not None and not self._retrieval_task.done():
                self._retrieval_task.cancel()
            self._retrieval_seq += 1
            last_tid = self._user_text_ids[-1] if self._user_text_ids else self._retrieved_turn_id
            try:
                self._retrieval_task = self.spawn(
                    self._retrieve("\n".join(self._user_texts), uid, turn_id=last_tid, seq=self._retrieval_seq)
                )
            except RuntimeError:
                pass
        else:
            self._retrieved = []
            self._retrieved_refs = []

    def add_closer(self, fn: Callable[[], Any]) -> None:
        """Register a clean-up run by :meth:`close` (sync or async; errors are logged, never raised)."""
        self.closers.append(fn)

    async def _run_closers(self) -> None:
        closers, self.closers = list(reversed(self.closers)), []
        for fn in closers:
            try:
                if asyncio.iscoroutinefunction(fn):
                    await asyncio.wait_for(fn(), 10)
                else:
                    await asyncio.wait_for(asyncio.to_thread(fn), 10)
            except Exception:  # noqa: BLE001
                log.warning("harness closer %r failed", fn, exc_info=True)

    async def close(self) -> None:
        self.closed = True
        if self.notes is not None:
            self.notes.close()                # notes live and die with the conversation
        if self.client_tools is not None:
            # calls waiting on the user's computer end unavailable at once (synchronously, before the cancelled reply
            # task runs again), then each is withdrawn with client_tool.cancel {reason: closing}, best effort
            await self.client_tools.close()
        for t in list(self._bg.values()) + list(self._spawned):
            t.cancel()
        await self._run_closers()
        if self._pump_task is not None:
            self._pump_task.cancel()
        if self._events is not None and hasattr(self._events, "aclose"):
            with contextlib.suppress(Exception):
                await self._events.aclose()
        sess = self._agent_session
        if sess is not None and self.backend is not None:
            for t in self.ledger.tasks(active_only=True):
                if t.kind == "agent" and t.meta.get("job_ref"):
                    with contextlib.suppress(Exception):
                        await self.backend.cancel(sess, t.meta["job_ref"])
        if self.memory is not None and self.session_id:
            # After the call, off the audio loop's path: flush the ordered turn writer, mark the session ended,
            # then consolidate (the store runs it in a daemon thread, so server shutdown never waits for it).
            # Nothing is lost if the process dies first: every turn is already in SQLite and the server's
            # start-up catch-up (consolidate_pending) finishes the job.
            t = asyncio.get_running_loop().create_task(self._after_close())
            _KEEP_TASKS.add(t)
            t.add_done_callback(_KEEP_TASKS.discard)
            self.after_close = t

    async def _after_close(self) -> dict[str, Any] | None:
        if self._mem_queue is not None:
            self._mem_queue.put_nowait(None)
            if self._mem_writer is not None:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(asyncio.shield(self._mem_writer), 30.0)
        if not self._memory_writes:
            return None
        if hasattr(self.memory, "end_session"):
            with contextlib.suppress(Exception):
                await _maybe_await(self.memory.end_session(self.session_id))
        if hasattr(self.memory, "consolidate"):
            try:
                fn = self.memory.consolidate
                ckw = {**self._memory_name_kw(fn), **self._memory_persona_kw(fn, entities=True)}
                rep = await _maybe_await(fn(self.session_id, **ckw))
                for _ in range(240):         # a rolling pass still in its thread: wait for it, then the last stretch
                    if not (isinstance(rep, dict) and rep.get("status") == "busy" and self._roll_task is not None):
                        break
                    await asyncio.sleep(0.5)
                    rep = await _maybe_await(fn(self.session_id, **ckw))
                sc = getattr(self.memory, "selfcheck", None)
                if sc is not None and isinstance(rep, dict) and rep.get("status") in ("done", "skipped"):
                    # memory.selfcheck: probes for this session against what memory can now produce (None = off)
                    kw = {
                        "now": self.now(), "language": self.reply_language or "ja",
                        **self._memory_name_kw(sc),
                        **self._memory_persona_kw(sc, scoped=True, entities=True),
                    }
                    try:
                        chk = await _maybe_await(sc(self.session_id, **kw))
                        if chk is not None:
                            rep = {**rep, "selfcheck": chk}
                    except Exception as e:  # noqa: BLE001
                        log.warning("memory selfcheck failed: %s", e)
                dr = getattr(self.memory, "dream", None)
                if dr is not None and isinstance(rep, dict) and rep.get("status") in ("done", "skipped"):
                    dkw = {"now": self.now(), "language": self.reply_language or "zh", **self._memory_name_kw(dr)}
                    try:
                        drep = await _maybe_await(dr(self.session_id, **dkw))
                        if drep is not None:
                            rep = {**rep, "dream": drep}
                    except Exception as e:  # noqa: BLE001
                        log.warning("memory dream failed: %s", e)
                return rep
            except Exception as e:  # noqa: BLE001
                log.warning("memory consolidation failed (retried at the next start): %s", e)
        return None

    # ------------------------------------------------------------------ memory: rolling consolidation
    def _session_cfg(self) -> Any:
        sc = getattr(self.memory, "session_cfg", None) if self.memory is not None else None
        return sc if sc is not None and getattr(sc, "rolling", False) else None

    def _maybe_roll(self) -> None:
        """An exchange was committed: once ``rolling_every`` user turns have passed, consolidate in the background
        what has left the history window (never the recent turns, never two passes at once)."""
        sc = self._session_cfg()
        if sc is None or self.closed or not self._has_memory("consolidate"):
            return
        if self._roll_users < max(1, int(sc.rolling_every)) or (self._roll_task is not None and not self._roll_task.done()):
            return
        self._roll_users = 0
        try:
            self._roll_task = self.spawn(self._roll(sc))
        except RuntimeError:
            pass

    async def _roll(self, sc: Any) -> None:
        q = self._mem_queue
        for _ in range(200):                 # the turns of this exchange reach the store first
            if q is None or q.empty():
                break
            await asyncio.sleep(0.01)
        fn = self.memory.consolidate
        kw: dict[str, Any] = {"keep_recent": int(sc.window_items), **self._memory_name_kw(fn),
                              **self._memory_persona_kw(fn, entities=True)}
        if _accepts(fn, "now"):
            kw["now"] = self.now()
        try:
            rep = await _maybe_await(fn(self.session_id, **kw))
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - the session-end consolidation covers whatever this pass missed
            log.warning("rolling consolidation failed: %s", e)
            return
        if isinstance(rep, dict):
            self.rolls.append({k: rep.get(k) for k in ("status", "ms", "turns", "added", "updated", "usage", "reason")})
            if rep.get("status") == "done" and getattr(sc, "refresh_preload", True) and not self.closed:
                self.refresh_memory()        # the new facts and the session's summary join the preloaded block

    async def memory_idle(self, seconds: float) -> None:
        """Wait up to ``seconds`` for background memory work of this conversation (a rolling pass and the preload
        it triggers). For tests and evaluation: a real conversation has this gap between two turns anyway."""
        end = self.clock() + max(0.0, seconds)
        while self.clock() < end:
            busy = [t for t in ([self._roll_task, self.notes.task if self.notes is not None else None]
                                + list(self._preloads.values())) if t is not None and not t.done()]
            if not busy:
                return
            await asyncio.wait(busy, timeout=max(0.01, end - self.clock()))

    # ------------------------------------------------------------------ prompt and tools for the controller
    def compose_system_prompt(self, persona: str, lang_lines: list[str], clock: str | None, lang: str) -> str:
        """The whole system prompt, stable parts first so a server-side prefix cache keeps hitting:

        1. persona (the prompt provider's character card for ``lang``, or the configured persona)   fixed
        2. language rule (+ input note) from the controller                                          per session
        3. harness rules (tools, notifications)                                                      fixed
        4. preloaded memory, rendered in the reply language                                           per session
        5. clock line                                                                                 every minute

        Per-turn things (retrieved memories, the reminder) go next to the user turn, not here."""
        head = persona
        p = self.prompt_provider
        if p is not None:
            fn = getattr(p, "system_prompt", p)
            try:
                if self.persona_profile != "full" and getattr(p, "supports_profiles", False):
                    head = fn(persona, lang, profile=self.persona_profile) or persona
                else:
                    head = fn(persona, lang) or persona
            except Exception:  # noqa: BLE001
                log.exception("prompt provider failed; using the configured persona")
        parts = [head] if head else []
        parts += [x for x in lang_lines if x]
        rules = self.rules_text()
        if rules:
            parts.append(rules)
        mp = self.cfg.memory_parts or {}
        if mp.get("system_note"):
            parts.append(str(mp["system_note"]).strip())
        parts += self.prompt_notes
        note = self.client_tools.prompt_note() if self.client_tools is not None else None
        if note:
            parts.append(note)            # only while this session has client tools
        mem = self.memory_text(lang)
        if mem:
            parts.append(mem)
            if mp.get("guardrails"):
                parts.append(str(mp["guardrails"]).strip())
        if clock:
            parts.append(clock)
        return "\n".join(parts)

    def rules_text(self) -> str:
        """The harness rules of the system prompt (``HARNESS_RULES`` plus the enabled stale_results rule lines).
        ``speaker_rules`` (an audio brain whose tool decisions a text co-pilot makes): the tool section says that the
        system runs the tools and the brain only speaks from their results (``harness_rules(speaker=True)``)."""
        if self.cfg.rules_mode == "none":
            return ""
        if self.speaker_rules:
            rules = harness_rules(explicit_cancel=bool(self.stale_cfg["explicit_cancel"]),
                                  late_preface=bool(self.stale_cfg["late_preface"]),
                                  stop=bool(self.stale_cfg["stop_phrases"]), speaker=True,
                                  merged=bool(self.stale_cfg["merge_same_kind"]))
            return rules if self.cfg.notification_rules else without_notification_rules(rules)
        rules = harness_rules(explicit_cancel=bool(self.stale_cfg["explicit_cancel"]),
                              late_preface=bool(self.stale_cfg["late_preface"]),
                              stop=bool(self.stale_cfg["stop_phrases"]), preamble=self.cfg.preamble,
                              merged=bool(self.stale_cfg["merge_same_kind"]),
                              no_offer=bool(self.cfg.preamble_no_offer),
                              answer_rules=self.cfg.answer_rules or None)
        if not self.cfg.notification_rules:
            rules = without_notification_rules(rules)
        return rules

    def reason_on(self) -> bool:
        return False

    def system_prompt(self, base: str, lang: str) -> str:
        """Compatibility form: ``base`` is the controller's joined prompt (persona, language rule, input note,
        clock line); it is split back into its parts and laid out by ``compose_system_prompt``."""
        from alicization.turn.language import LANGUAGE_RULES
        lines = base.split("\n") if base else []
        rule = LANGUAGE_RULES.get(lang)
        cut = max((i for i, ln in enumerate(lines) if ln == rule), default=None) if rule else None
        clock = None
        if lines and lines[-1].startswith(_CLOCK_PREFIXES):
            clock = lines.pop()
        if cut is None or cut >= len(lines):
            return self.compose_system_prompt("\n".join(lines), [], clock, lang)
        return self.compose_system_prompt("\n".join(lines[:cut]), lines[cut:], clock, lang)

    def reminder(self, lang: str, default: str | None, *, turn_id: str | None = None,
                 user_text: str | None = None) -> str | None:
        return default

    def _retrieval_on(self) -> bool:
        return False

    async def retrieve_for_turn(self, user_text: str, turn_id: str | None = None, *,
                                deadline_ms: float | None = None) -> None:
        return None

    def prefetch_retrieval(self, user_text: str, turn_id: str | None = None) -> None:
        return None

    async def _retrieve(self, query: str, uid: str, *, turn_id: str | None = None, seq: int | None = None) -> None:
        rc = self.retrieval_cfg
        budget = rc.get("budget_ms")
        fn = self.memory.search
        kw: dict[str, Any] = {"k": int(rc["k"]), "budget_ms": budget}
        if _accepts(fn, "exclude_session"):
            kw["exclude_session"] = self.session_id   # this conversation's own turns are already in the history
            if rc.get("own_session") == "window" and _accepts(fn, "exclude_recent"):
                kw["exclude_recent"] = max(0, int(rc["own_recent"]))    # ... only the recent ones are
        if _accepts(fn, "language"):
            kw["language"] = self.reply_language or "ja"
        if rc.get("kinds") is not None and _accepts(fn, "kinds"):
            kw["kinds"] = tuple(rc["kinds"])
        if rc.get("turn_min_age_s") is not None and _accepts(fn, "turn_before_ts"):
            kw["turn_before_ts"] = self.now().timestamp() - float(rc["turn_min_age_s"])
        if float(rc.get("min_score") or 0.0) > 0.0 and _accepts(fn, "min_score"):
            kw["min_score"] = float(rc["min_score"])
        refs_on = self.notes is not None and _accepts(fn, "with_refs")
        if refs_on:
            kw["with_refs"] = True             # session notes: keep (kind, id) to drop what the notes undid
        kw.update(self._memory_name_kw(fn))
        kw.update(self._memory_persona_kw(fn, scoped=True))
        t0 = self.clock()
        fp_at_start = self._memory_fp(uid)
        # the store keeps its own budget; this outer limit only guards against a store that does not
        limit = (float(budget) if budget else 100.0) / 1000.0 + 0.25
        try:
            hits = await asyncio.wait_for(_maybe_await(fn(query, **kw)), limit)
            if refs_on:
                pairs = [((k_, i_), t[:200]) for k_, i_, t in (hits or []) if t][: int(rc["k"])]
                refs, lines = [p for p, _ in pairs], [t for _, t in pairs]
            else:
                lines = [t[:200] for t in (_hit_text(h) for h in (hits or [])) if t][: int(rc["k"])]
                refs = []
            status = "ok"
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - slow or broken retrieval: nothing rather than waiting
            lines, refs, status = [], [], f"failed:{type(e).__name__}"
        if uid != self.user_id or (seq is not None and seq != self._retrieval_seq):
            return
        fp_now = self._memory_fp(uid) if fp_at_start is not None else None
        if (fp_at_start is not None and isinstance(fp_at_start, tuple) and isinstance(fp_now, tuple)
                and len(fp_at_start) >= 2 and len(fp_now) >= 2 and fp_now[1] != fp_at_start[1]):
            return
        self._retrieved = lines
        self._retrieved_refs = refs
        self._retrieved_fp = fp_at_start
        if getattr(self, "_last_mem_fp", None) is None and fp_at_start is not None:
            self._last_mem_fp = fp_at_start
        self._retrieved_turn_id = turn_id
        self.last_retrieval = {"query": query, "status": status, "n": len(lines),
                               "ms": (self.clock() - t0) * 1000.0,
                               **({"turn_id": turn_id} if turn_id is not None else {})}

    async def await_retrieval(self) -> None:
        """Before a request: wait at most ``retrieval.wait_ms`` (default 0) for a retrieval in flight."""
        t = self._retrieval_task
        wait = float(self.retrieval_cfg.get("wait_ms") or 0.0)
        if t is None or t.done() or wait <= 0:
            return
        await asyncio.wait({t}, timeout=wait / 1000.0)

    def tool_schemas(self, reason: bool = False) -> list[dict[str, Any]]:
        """Return server + per-session client tool schemas."""
        schemas = self.registry.schemas()
        if self.client_tools is not None and self.client_tools.specs:
            return schemas + self.client_tools.schemas()
        return schemas

    def continuation(self, items: list[dict[str, Any]], round_no: int,
                     exclude: set[str] | frozenset[str] = frozenset(), reason: bool = False) -> Continuation:
        """The next request of a turn after tool round ``round_no``. The last allowed round gets no tools (a text
        answer is forced), and a tool whose result the continuation already carries is not offered again: real
        models (Qwen3.8, 11/150 in the delegate evaluation) otherwise repeat the same call instead of answering
        with its result. A *different* tool stays available for a genuine second step."""
        tools = None
        if round_no < self.cfg.max_tool_rounds:
            tools = [t for t in self.tool_schemas(reason=reason) if t["function"]["name"] not in exclude]
        return Continuation(items=items, tools=tools or None, round=round_no)

    async def execute(self, calls: list[dict[str, Any]], ctx: ToolContext, *,
                      classify: Callable[[str | None], str] | None = None,
                      before_batch: Callable[[list[int], list[dict[str, Any]]], str | list[CallOutcome] | None] | None = None,
                      on_batch_done: Callable[[list[CallOutcome]], None] | None = None
                      ) -> list[CallOutcome]:
        """Run one round of tool calls. Never raises (except cancellation).

        When ``cfg.tool_write_serial`` is False (default), all calls run concurrently via ``asyncio.gather``.
        When True, write/unknown/client tool calls act as ordering barriers and run sequentially in model order while
        contiguous guaranteed read-only calls (``pure``, ``eager``, ``read_only``) still run concurrently.
        ``before_batch(indices, batch_calls)``, when given, runs synchronously before each batch dispatches:
        ``None`` proceeds; ``"gone"`` aborts remaining batches cleanly; a ``list[CallOutcome]`` supplies blocked
        outcomes for that batch without executing its tools.
        """
        async def one(i: int, c: dict[str, Any]) -> CallOutcome:
            call = {"id": str(c.get("id") or f"call_{i}"), "name": c.get("name"), "arguments": c.get("arguments")}
            ct = self.client_tools
            if ct is not None and ct.owns(call["name"]):
                # a client tool waits for the user's computer (its own timeout_s, the client may ask the user first);
                # the bridge ends the call itself, so no sync budget here
                tool, res = await ct.registry.call(call["name"], call["arguments"], ctx, budget_s=None)
                return CallOutcome(call, tool, res)
            t = self.registry.get(call["name"] or "")
            budget = t.budget_s if t is not None and t.budget_s else self.cfg.sync_budget_s
            tool, res = await self.registry.call(call["name"], call["arguments"], ctx, budget_s=budget)
            return CallOutcome(call, tool, res)

        if not self.cfg.tool_write_serial or not calls:
            res_all = list(await asyncio.gather(*(one(i, c) for i, c in enumerate(calls))))
            if on_batch_done is not None and res_all:
                on_batch_done(res_all)
            return res_all

        def is_readonly(c: dict[str, Any]) -> bool:
            name = c.get("name")
            if self.client_tools is not None and self.client_tools.owns(name):
                return False
            if classify is None:
                return False
            return classify(name) in ("pure", "eager", "read_only")

        batches: list[list[tuple[int, dict[str, Any]]]] = []
        ro_run: list[tuple[int, dict[str, Any]]] = []
        for i, c in enumerate(calls):
            if is_readonly(c):
                ro_run.append((i, c))
            else:
                if ro_run:
                    batches.append(ro_run)
                    ro_run = []
                batches.append([(i, c)])
        if ro_run:
            batches.append(ro_run)

        outcomes: list[CallOutcome] = []
        for batch in batches:
            idxs = [i for i, _ in batch]
            bcalls = [c for _, c in batch]
            if before_batch is not None:
                verdict = before_batch(idxs, bcalls)
                if verdict == "gone":
                    break
                if isinstance(verdict, list):
                    outcomes.extend(verdict)
                    continue
            if len(batch) == 1:
                i0, c0 = batch[0]
                b_out = [await one(i0, c0)]
            else:
                b_out = list(await asyncio.gather(*(one(i, c) for i, c in batch)))
            outcomes.extend(b_out)
            if on_batch_done is not None and b_out:
                on_batch_done(b_out)
        return outcomes

    def make_context(self, *, turn_id: str, real_user_turn: bool, turn_started_at: float, user_text: str = "",
                     reply_language: str = "ja", response_id: str = "",
                     history: list[dict[str, Any]] | None = None, turn_text: str = "",
                     no_dedupe: bool = False) -> ToolContext:
        return ToolContext(runtime=self, session_id=self.session_id, turn_id=turn_id, real_user_turn=real_user_turn,
                           turn_started_at=turn_started_at, now=self.now(), reply_language=reply_language,
                           user_text=user_text, response_id=response_id, history=list(history or []),
                           turn_text=turn_text, no_dedupe=no_dedupe)

    # ------------------------------------------------------------------ helpers for tools
    def notify(self, kind: str, task_id: str | None, status: str, payload: dict[str, Any],
               **meta: Any) -> Notification | None:
        """Queue a notification. A result of a task the user cancelled is not queued (None); a result of a task a
        newer request superseded is queued as ``held`` (stale_results)."""
        t = self.ledger.get(task_id) if task_id else None
        result = kind in RESULT_KINDS
        if t is not None and result and t.meta.get("dismissed"):
            return None
        assumed = self._assumed(t) if result else ""
        if assumed:                            # askback: searched with a provisional condition (harness/askback.py)
            payload = {**payload, "assumed": assumed}
        env = make_envelope(kind, task_id, status, payload, output_language=self.reply_language or None)
        hint = instruction_for(kind, status, payload, self.reply_language,
                               not_found=bool(self.stale_cfg["not_found_instruction"]),
                               knowledge=self.stale_cfg["not_found_knowledge"])
        if hint and assumed:
            hint = self._with_assumed_note(hint, self.reply_language, payload)
        elif hint and kind == "search_result":
            hint += self._condition_note(self.reply_language, payload)
        if hint:
            env["instruction"] = hint          # the harness's own wording; the payload stays quoted data
        if t is not None and t.meta.get("origin_turn"):
            meta.setdefault("origin_turn", t.meta["origin_turn"])
        n = self.notifications.push(env, **meta)
        if t is not None and result and t.meta.get("superseded_by"):
            self.notifications.hold(lambda x: x is n, reason="superseded")
        elif t is not None and result and t.meta.get("assumed_superseded_by"):
            self.notifications.hold(lambda x: x is n, reason="assumed_superseded")
        elif t is not None and result and self._awaits_judgement(t):
            self.notifications.wait(lambda x: x is n, until=float(t.meta.get("cut_at", self.clock()))
                                    + float(self.stale_cfg["cut_wait_s"]))
        return n

    # ------------------------------------------------------------------ askback (harness/askback.py)
    def _assumed(self, t: Any) -> str:
        """The provisional condition a search was run with (askback on), else ""."""
        if not self.askback_on or t is None:
            return ""
        return str(t.meta.get("assumed") or "")

    def _condition_note(self, lang: str | None, payload: dict[str, Any] | None) -> str:
        return ""

    def _with_assumed_note(self, ins: str, lang: str | None, payload: dict[str, Any] | None = None) -> str:
        return ins

    def _askback_supersede(self, task_id: str, here: int, turn_id: str | None = None) -> list[str]:
        return []

    def askback_supply_verdict(self, turn_id: str, v: Any) -> list[str]:
        return []

    def askback_judge_get(self) -> Any:
        return None

    def askback_supply_task(self, now_turn: int) -> Any:
        return None

    def _awaits_judgement(self, t: Any) -> bool:
        return (float(self.stale_cfg["cut_wait_s"]) > 0 and bool(t.meta.get("receipt_cut"))
                and t.meta.get("followup") is None)

    @staticmethod
    def _of_task(task_id: str) -> Callable[[Notification], bool]:
        return lambda n: n.envelope.get("task_id") == task_id and n.kind in RESULT_KINDS and not n.meta.get("offer_for")

    # ------------------------------------------------------------------ stale results (stale_results, R1-R8)
    def note_launch(self, task_id: str, *, turn_id: str, response_id: str = "", asked: str = "") -> None:
        """R1: a real user turn's reply started (or, de-duplicated, asked again for) this task. The task now
        belongs to that turn: an earlier cut receipt or supersession no longer applies."""
        t = self.ledger.get(task_id)
        if t is None:
            return
        self.ledger.update(task_id, origin_turn=turn_id, origin_response=response_id,
                           asked=(asked or t.meta.get("asked") or "").strip()[:200],
                           receipt_cut=False, superseded_by=None, followup=None)
        self.notifications.resume(self._of_task(task_id))
        here = turn_ordinal(turn_id)
        if self.askback_on:
            self._askback_supersede(task_id, here, turn_id)   # before the merge: a superseded one never rides along
        if self.stale_cfg["merge_same_kind"]:
            self._merge_into(task_id, here)
        for rec in list(self._stops.values()):
            # the stopped turn's reply ran its tool round after the stop was heard (its receipt came late)
            if turn_ordinal(rec["turn_id"]) > here > -1 and task_id not in rec["seen"]:
                self._apply_stop(rec, [self.ledger.get(task_id)])

    def _merge_into(self, task_id: str, here: int) -> None:
        """merge_same_kind: ``task_id`` was just started (or asked for again) by user turn ``here``. Every search of an
        earlier user turn whose result has not been told yet (still running, or its result queued / waiting) now rides
        along with it (ledger ``merged_into``; one already merged into an older one moves to this newest one)."""
        t = self.ledger.get(task_id)
        if t is None or t.kind not in MERGE_KINDS or here < 0:
            return
        if t.meta.get("merged_into"):
            self.ledger.update(task_id, merged_into=None)        # asked for again: it is the newest request now
        for x in self.ledger.tasks():
            if (x.task_id == task_id or x.kind != t.kind or x.meta.get("dismissed")
                    or x.meta.get("assumed_superseded_by")
                    or not -1 < turn_ordinal(x.meta.get("origin_turn")) < here):
                continue
            untold = not x.done or any(n.state in ("queued", "waiting")
                                       for n in self.notifications._items.values() if self._of_task(x.task_id)(n))
            if untold and x.meta.get("merged_into") != task_id:
                self.ledger.update(x.task_id, merged_into=task_id)

    def merged_with(self, n: Notification) -> list[Notification]:
        """merge_same_kind: the queued results of earlier requests that ride along in ``n``'s announcement (newest
        request first, at most ``MERGE_MAX``). Empty when the option is off or ``n`` is not a search result."""
        if not self.stale_cfg["merge_same_kind"] or n.kind != "search_result" or n.meta.get("offer_for"):
            return []
        tid = n.envelope.get("task_id")
        out = []
        for x in self.notifications._items.values():
            if x is n or x.state != "queued" or x.kind != "search_result" or x.meta.get("offer_for"):
                continue
            t = self.ledger.get(x.envelope.get("task_id") or "")
            if (t is not None and t.meta.get("merged_into") == tid and not t.meta.get("dismissed")
                    and not t.meta.get("assumed_superseded_by")):
                out.append(x)
        out.sort(key=lambda x: (-turn_ordinal(x.meta.get("origin_turn")), -x.created_at))
        return out[:MERGE_MAX]

    def _merge_waits(self, n: Notification) -> bool:
        """merge_same_kind: ``n`` (an earlier request's result) waits for the newer search it rides along with - that
        search is still running or its result is queued (at most ``merge_wait_s``), or it is being announced."""
        if n.kind not in RESULT_KINDS or n.meta.get("offer_for"):
            return False
        t = self.ledger.get(n.envelope.get("task_id") or "")
        host = self.ledger.get(t.meta.get("merged_into") or "") if t is not None else None
        if host is None or host.meta.get("dismissed"):
            return False
        notes = [x for x in self.notifications._items.values() if self._of_task(host.task_id)(x)]
        if any(x.state in ("queued", "waiting", "speaking") for x in notes):
            return True
        if host.done or notes:
            return False                     # told (or dropped / held): this result goes on its own as before
        since = max(n.created_at, float(host.meta.get("started_at", n.created_at)))
        return self.clock() - since < float(self.stale_cfg["merge_wait_s"])

    def receipt_cut(self, task_ids: list[str]) -> None:
        """R2: the reply that started these tasks was cancelled (the user talked over it, or it was dropped before
        any audio); the next real user turn decides what happens to them (``on_user_turn_settled``). With
        ``cut_wait_s`` their results wait for that (state ``waiting``), at most ``cut_wait_s``."""
        now = self.clock()
        wait = float(self.stale_cfg["cut_wait_s"])
        for tid in task_ids:
            if self.ledger.get(tid) is not None:
                self.ledger.update(tid, receipt_cut=True, cut_at=now)
                if wait > 0:
                    self.notifications.wait(self._of_task(tid), until=now + wait)

    def set_asked(self, task_id: str, text: str) -> None:
        t = self.ledger.get(task_id)
        if t is not None and text and not t.meta.get("asked"):
            self.ledger.update(task_id, asked=text.strip()[:200])

    def on_user_turn_settled(self, *, turn_id: str, text: str, launched: list[str], spoke: bool) -> dict[str, str]:
        """Judge tasks from earlier turns once the reply to a user turn settles.

        * cancellation phrase (``cancel_phrases``) -> stop task and withdraw unannounced result;
        * receipt not cut or additive follow-up -> keep;
        * receipt cut + replacement or same-kind task (``hold_superseded``) -> hold or defer;
        * otherwise -> keep.

        Returns ``{task_id: verdict}``."""
        if not (spoke or launched):
            return {}
        sc = self.stale_cfg
        here = turn_ordinal(turn_id)
        cands = [t for t in self.ledger.tasks()
                 if t.meta.get("origin_turn") and t.meta.get("followup") is None
                 and -1 < turn_ordinal(t.meta["origin_turn"]) < here]
        if not cands:
            return {}
        label = None
        stop = self._stops.get(turn_id) if sc["stop_phrases"] else None
        out: dict[str, str] = {}
        for t in cands:
            new_same = [x for x in launched if x != t.task_id and (self.ledger.get(x) is not None)
                        and self.ledger.get(x).kind == t.kind]
            cut = bool(t.meta.get("receipt_cut"))
            if stop is not None:
                # a stop turn (stop_phrases): on_user_stop already applied its scope; what it left alone (an older
                # background-agent task, stale_results.stop_agent) is kept - a cancel phrase does not widen it
                verdict = "stop" if t.meta.get("stopped_by_user") == turn_id else "keep"
            elif label == "cancel" and sc["cancel_phrases"]:
                verdict = "cancel"
                self.withdraw_task(t.task_id, by=turn_id)
            elif not cut or label == "add":
                verdict = "keep"
            elif sc["hold_superseded"] and t.kind in sc["supersede_kinds"] and (label == "replace" or new_same):
                if sc["supersede_mode"] == "defer":
                    # Q1 of REQ-stop-redirect: the newer request is answered first, then this result as a late one
                    # (next_ready keeps it behind a newer search still pending; announcement_item adds the preface)
                    verdict = "defer"
                    self.ledger.update(t.task_id, deferred_by=new_same[0] if new_same else turn_id)
                    self.notifications.resume(self._of_task(t.task_id))
                else:
                    verdict = "hold"
                    self.hold_task(t.task_id, by=new_same[0] if new_same else turn_id)
            else:
                verdict = "keep"
            if verdict == "keep":
                self.notifications.resume(self._of_task(t.task_id))
            self.ledger.update(t.task_id, followup=verdict, followup_turn=turn_id)
            out[t.task_id] = verdict
        for k in [k for k in self._awaiting_text if -1 < turn_ordinal(k) < here]:
            self._awaiting_text.pop(k, None)          # older turns whose transcript never came: judged now
        return out

    def defer_judgement(self, *, turn_id: str, launched: list[str], spoke: bool) -> None:
        """The reply to a user turn settled before the turn's transcript arrived: judge when it does
        (``on_user_text``). Until then the tasks of earlier turns stay unjudged (a cut one keeps waiting)."""
        self._awaiting_text[turn_id] = {"launched": list(launched), "spoke": spoke}

    def on_user_text(self, turn_id: str, text: str, unclear: bool = False) -> dict[str, str]:
        """The transcript of a turn whose judgement was put off. An ``unclear`` turn (the ASR could not transcribe
        it; its text is a placeholder) is not a turn the user really took: nothing is judged, the next clear turn
        does it (or ``cut_wait_s`` runs out)."""
        d = self._awaiting_text.pop(turn_id, None)
        if d is None or unclear or not text:
            return {}
        return self.on_user_turn_settled(turn_id=turn_id, text=text, launched=d["launched"], spoke=d["spoke"])

    # ------------------------------------------------------------------ stop / redirect (stale_results.stop_phrases)
    def stop_intent(self, text: str) -> tuple[Any, str] | None:
        from alicization.turn.stop_intent import detect_stop
        it = detect_stop(text or "")
        if it is not None:
            return it, "detect_stop"
        return None

    def on_user_stop(self, *, turn_id: str, text: str, prev_turn: str | None = None) -> dict[str, Any] | None:
        """A real user turn's text, as soon as the controller has it (``stop_phrases``; idempotent, any number of
        calls per turn). When it is a stop, every task started by an *earlier* turn is dealt with, whatever it was
        judged before:

        * ``supersede_kinds`` (searches): stopped if still running, an unannounced result withdrawn, a later result
          dropped (``withdraw_task``);
        * background-agent tasks: by ``stop_agent`` - ``previous_turn`` stops only one started by ``prev_turn`` (the
          request the user is stopping), ``all`` every one, ``never`` none; naming a task stays the model's
          ``task_stop``;
        * anything else, permission requests and memory notes: left alone.

        Tasks of this turn are never touched. Returns what the call changed (None when the
        text is not a stop, or when nothing new happened): ``{turn_id, phrase, kind, rest, via, prev_turn, new,
        tasks: [{task_id, kind, result}], kept: [{task_id, kind, reason}]}``."""
        if not self.stale_cfg["stop_phrases"] or not text:
            return None
        here = turn_ordinal(turn_id)
        if here < 0:
            return None
        rec = self._stops.get(turn_id)
        new = rec is None
        if rec is None:
            hit = self.stop_intent(text)
            if hit is None:
                return None
            it, via = hit
            rec = {"turn_id": turn_id, "phrase": it.phrase, "kind": it.kind, "rest": it.rest[:200], "via": via,
                   "prev_turn": prev_turn, "seen": set(), "at": self.clock()}
            self._stops[turn_id] = rec
        cands = [t for t in self.ledger.tasks() if -1 < turn_ordinal(t.meta.get("origin_turn")) < here]
        tasks, kept = self._apply_stop(rec, cands)
        if not (new or tasks or kept):
            return None
        return {"turn_id": turn_id, "phrase": rec["phrase"], "kind": rec["kind"], "rest": rec["rest"],
                "via": rec["via"], "prev_turn": rec["prev_turn"], "new": new, "tasks": tasks, "kept": kept}

    def _apply_stop(self, rec: dict[str, Any], cands: list[Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        sc = self.stale_cfg
        tasks: list[dict[str, Any]] = []
        kept: list[dict[str, Any]] = []
        for t in cands:
            if t is None or t.task_id in rec["seen"]:
                continue
            rec["seen"].add(t.task_id)
            reach = False
            if t.kind in sc["supersede_kinds"]:
                reach = True
            elif t.kind == "agent":
                mode = sc["stop_agent"]
                if mode == "all":
                    reach = True
                elif mode == "previous_turn" and rec["prev_turn"] and t.meta.get("origin_turn") == rec["prev_turn"]:
                    reach = True
                else:
                    if self._live(t):
                        kept.append({"task_id": t.task_id, "kind": t.kind,
                                     "reason": "stop_agent_never" if mode == "never" else "older_turn"})
                    continue
            else:
                if self._live(t):
                    kept.append({"task_id": t.task_id, "kind": t.kind, "reason": "kind"})
                continue
            if not reach:
                continue
            if t.meta.get("dismissed"):
                continue                     # cancelled before (an earlier stop, task_stop, a cancel phrase)
            speaking = any(n.state == "speaking" for n in self.notifications._items.values() if self._of_task(t.task_id)(n))
            result = self.withdraw_task(t.task_id, by=rec["turn_id"])
            if result == "none" and (speaking or self._cut_by_barge_in(t.task_id)):
                # being announced (the barge-in settles it, never requeued: see hooks) or its announcement was just
                # cut by this very utterance: it ends here, shown as stopped by the user
                result = "dismissed"
            if result != "none":
                self.ledger.update(t.task_id, stopped_by_user=rec["turn_id"], cancel_reason="user_stop")
            tasks.append({"task_id": t.task_id, "kind": t.kind, "result": result})
        return tasks, kept

    def _cut_by_barge_in(self, task_id: str) -> bool:
        """The task's latest result announcement was cut by the user talking over it (``undelivered / barge_in``)."""
        ns = [n for n in self.notifications._items.values() if self._of_task(task_id)(n)]
        return bool(ns) and ns[-1].state == "undelivered" and ns[-1].reason == "barge_in"

    def _live(self, t: Any) -> bool:
        """Still running, or its result not announced yet (worth naming in the stop log)."""
        return not t.done or any(n.state in ("queued", "waiting", "held", "speaking")
                                 for n in self.notifications._items.values() if self._of_task(t.task_id)(n))

    def stop_of(self, turn_id: str) -> dict[str, Any] | None:
        """The stop a turn said (after ``on_user_stop`` recognised it), else None."""
        return self._stops.get(turn_id)

    def next_ready(self) -> Notification | None:
        """The notification to announce next. ``supersede_mode: defer`` keeps a result behind a newer search that is
        still running or whose result has not been announced yet (at most ``defer_wait_s``); otherwise the queue's
        own choice (``NotificationQueue.next_ready``)."""
        defer = self.stale_cfg["supersede_mode"] == "defer"
        if self.askback_on:
            # a superseded provisional result that came back to the queue (requeued: its announcement was cancelled
            # before any audio) is held again, never announced
            self.notifications.hold(self._askback_held, reason="assumed_superseded")
        if self.stale_cfg["merge_same_kind"]:
            return self.notifications.next_ready(
                skip=lambda n: self._merge_waits(n) or (defer and self._behind_newer(n)))
        if not defer:
            return self.notifications.next_ready()
        return self.notifications.next_ready(skip=self._behind_newer)

    def _askback_held(self, n: Notification) -> bool:
        if n.kind not in RESULT_KINDS or n.meta.get("offer_for"):
            return False
        t = self.ledger.get(n.envelope.get("task_id") or "")
        return t is not None and bool(t.meta.get("assumed_superseded_by"))

    def _behind_newer(self, n: Notification) -> bool:
        if n.kind not in RESULT_KINDS or n.meta.get("offer_for"):
            return False
        o = turn_ordinal(n.meta.get("origin_turn"))
        if o < 0:
            return False
        sc = self.stale_cfg
        now = self.clock()
        wait = float(sc["defer_wait_s"])
        own = n.envelope.get("task_id")
        for t in self.ledger.tasks():
            if (t.task_id == own or t.kind not in sc["supersede_kinds"] or t.meta.get("dismissed")
                    or turn_ordinal(t.meta.get("origin_turn")) <= o):
                continue
            pending = not t.done or any(x.state in ("queued", "waiting", "speaking")
                                        for x in self.notifications._items.values() if self._of_task(t.task_id)(x))
            since = max(n.created_at, float(t.meta.get("started_at", n.created_at)))
            if pending and now - since < wait:
                return True
        return False

    def hold_task(self, task_id: str, by: str) -> None:
        """Hold the task's result (now, or when it arrives): kept, not announced on its own."""
        self.ledger.update(task_id, superseded_by=by)
        self.notifications.hold(self._of_task(task_id), reason="superseded")

    def withdraw_task(self, task_id: str, by: str) -> str:
        """The user cancelled the task: stop it if it is still running and withdraw a result not announced yet.
        Returns stopped | dismissed | stopping | none."""
        t = self.ledger.get(task_id)
        if t is None:
            return "none"
        self.ledger.update(task_id, dismissed=by)
        if t.done:
            dropped = self.notifications.drop(
                lambda n: n.envelope.get("task_id") == task_id and n.kind in RESULT_KINDS, reason="dismissed")
            return "dismissed" if dropped else "none"
        local = self._bg.get(task_id)
        if local is not None:
            self.ledger.update(task_id, stop_requested=by)
            local.cancel()
            self.ledger.update(task_id, "cancelled", summary="stopped")
            return "stopped"
        try:
            self.spawn(self.stop_task(task_id, source=f"phrase:{by}"))
        except RuntimeError:          # no running loop (sync tests)
            return "none"
        return "stopping"

    def find_recent_task(self, kind: str, key: str, within_s: float) -> Any:
        """The newest task of ``kind`` with this de-duplication key started at most ``within_s`` ago."""
        now = self.clock()
        for t in reversed(self.ledger.tasks()):
            if (t.kind == kind and t.meta.get("dedupe_key") == key
                    and now - float(t.meta.get("started_at", -1e18)) <= within_s):
                return t
        return None

    def result_payload(self, task_id: str) -> dict[str, Any] | None:
        """Payload of the newest result notification of a task (whatever its state)."""
        for n in reversed(list(self.notifications._items.values())):
            if n.envelope.get("task_id") == task_id and n.kind in RESULT_KINDS and not n.meta.get("offer_for"):
                return dict(n.envelope.get("payload") or {})
        return None

    def dedupe_search(self, query: str, ctx: ToolContext) -> Receipt | ToolResult | None:
        """R5 (``web_search.dedupe_s``, 0 = off): the same query (normalised) again within the window ->
        still running: the same task's receipt (the task now belongs to this turn); finished with a result: that
        result now, as this call's tool result, and its unannounced notification is withdrawn. None: search."""
        win = float(self.cfg.web_search.get("dedupe_s") or 0)
        if win <= 0 or ctx.no_dedupe:
            return None
        prev = self.find_recent_task("search", normalize_query(query), win)
        if prev is None:
            return None
        if not prev.done:
            self.ledger.update(prev.task_id, dedupe_hits=int(prev.meta.get("dedupe_hits", 0)) + 1)
            return Receipt(prev.task_id, "accepted",
                           note="already searching the same thing; the answer will arrive later as a notification")
        if prev.status != "completed":
            return None                        # failed or stopped: search again
        payload = self.result_payload(prev.task_id)
        if payload is None:
            return None
        self.notifications.drop(lambda n: n.envelope.get("task_id") == prev.task_id and n.kind in RESULT_KINDS,
                                reason="answered_in_turn")
        self.ledger.update(prev.task_id, answered_in=ctx.turn_id,
                           dedupe_hits=int(prev.meta.get("dedupe_hits", 0)) + 1)
        found = not search_not_found(payload)
        lang = ctx.reply_language if ctx.reply_language in ("ja", "zh", "en") else "ja"
        ago = max(0, round(self.clock() - float(prev.meta.get("started_at", self.clock()))))
        data = {"query": query, "answer": payload.get("answer", ""), "as_of": payload.get("as_of", ""),
                "searched_s_ago": ago,
                "note": (DEDUPE_NOTE_FOUND if found else (DEDUPE_NOTE_NOT_FOUND_NEUTRAL if self.dedupe_note_neutral
                                                          else DEDUPE_NOTE_NOT_FOUND))[lang]}
        return ToolResult("ok" if found else "not_found", data)

    def announcement_item(self, n: Notification, last_turn: str | None,
                          earlier: list[Notification] | None = None) -> dict[str, Any]:
        """R7: the history item announcing ``n``. A result whose request is no longer the user's latest turn (or
        that waited ``late_after_s``) carries ``request`` and the late-result instruction.
        merge_same_kind: with results of earlier requests riding along (``earlier``; None = ``merged_with(n)``) the
        envelope carries them as ``earlier`` and the merged-result instruction."""
        sc = self.stale_cfg
        if sc["merge_same_kind"]:
            if earlier is None:
                earlier = self.merged_with(n)
            if earlier:
                return self._merged_item(n, last_turn, earlier)
        if not sc["late_preface"] or n.kind not in RESULT_KINDS or n.meta.get("offer_for"):
            return n.item()
        origin = n.meta.get("origin_turn")
        since = max(0, turn_ordinal(last_turn) - turn_ordinal(origin)) if origin and last_turn else 0
        aged = self.clock() - n.created_at >= float(sc["late_after_s"])
        if not (since > 0 or aged or n.meta.get("waited")):     # waited: cut_wait_s ran out with no clear turn
            return n.item()
        t = self.ledger.get(n.envelope.get("task_id") or "")
        asked = (t.meta.get("asked") if t is not None else "") or (n.envelope.get("payload") or {}).get("query", "")
        env = n.envelope
        ins = late_instruction(n.kind, env.get("status", ""), env.get("payload"), env.get("output_language"),
                               not_found=bool(sc["not_found_instruction"]), knowledge=sc["not_found_knowledge"])
        if self.askback_on and (env.get("payload") or {}).get("assumed"):
            ins = self._with_assumed_note(ins, env.get("output_language"), env.get("payload"))
        elif n.kind == "search_result":
            ins += self._condition_note(env.get("output_language"), env.get("payload"))
        return n.item(late={"asked": asked, "user_turns_since": since, "instruction": ins})

    def _late_request(self, n: Notification, last_turn: str | None) -> dict[str, Any]:
        origin = n.meta.get("origin_turn")
        since = max(0, turn_ordinal(last_turn) - turn_ordinal(origin)) if origin and last_turn else 0
        t = self.ledger.get(n.envelope.get("task_id") or "")
        asked = (t.meta.get("asked") if t is not None else "") or (n.envelope.get("payload") or {}).get("query", "")
        return {"asked": str(asked or "")[:200], "user_turns_since": since}

    def _merged_item(self, n: Notification, last_turn: str | None, earlier: list[Notification]) -> dict[str, Any]:
        """The envelope of ``n`` with ``earlier`` (each: task_id, status, request, payload) and ``MERGED_SEARCH``.
        ``n``'s own ``request`` is added like a late result's when it is one (late_preface)."""
        env = {k: v for k, v in n.envelope.items() if k != "instruction"}
        if self.stale_cfg["late_preface"]:
            req = self._late_request(n, last_turn)
            aged = self.clock() - n.created_at >= float(self.stale_cfg["late_after_s"])
            if req["user_turns_since"] > 0 or aged or n.meta.get("waited"):
                env["request"] = req
        env["earlier"] = [{"task_id": x.envelope.get("task_id", ""), "status": x.envelope.get("status", ""),
                           "request": self._late_request(x, last_turn), "payload": x.envelope.get("payload") or {}}
                          for x in earlier]
        lang = n.envelope.get("output_language") or self.reply_language
        env["instruction"] = MERGED_SEARCH[lang if lang in MERGED_SEARCH else "ja"]
        if self.askback_on and any((x.get("payload") or {}).get("assumed") for x in [env] + env["earlier"]):
            env["instruction"] = self._with_assumed_note(env["instruction"], lang)
        else:
            env["instruction"] += self._condition_note(lang, env.get("payload"))
        return {"type": "notification", "envelope": envelope_text(env)}

    def history_item(self, item: dict[str, Any]) -> dict[str, Any]:
        """The copy of an announcement item kept in the conversation history. ``history_instruction: keep``:
        ``item`` itself; ``drop``: without the envelope's ``instruction`` (it only governs the announcing turn);
        ``plain``: a not-found search result with the ordinary instruction, anything else itself."""
        mode = self.stale_cfg["history_instruction"]
        if mode == "drop":
            item = without_instruction(item)
        elif mode == "plain":
            item = with_plain_instruction(item)
        if self.stale_cfg["not_found_history"] == "note":
            item = with_history_note(item)
        if self.askback_on:
            item = self._history_without_round3_note(item)
        return item

    def _history_without_round3_note(self, item: dict[str, Any]) -> dict[str, Any]:
        return item

    def on_announced(self, n: Notification) -> None:
        """B2 (``hint: offer``): the newer request's result was announced; mention each result it superseded once."""
        if self.stale_cfg["hint"] != "offer" or n.kind not in RESULT_KINDS or n.meta.get("offer_for"):
            return
        tid = n.envelope.get("task_id")
        for h in self.notifications.held():
            t = self.ledger.get(h.envelope.get("task_id") or "")
            if t is None or t.meta.get("superseded_by") != tid or h.meta.get("offered"):
                continue
            h.meta["offered"] = True
            payload = h.envelope.get("payload") or {}
            env = make_envelope(h.kind, t.task_id, "held", {"query": payload.get("query") or t.title},
                                output_language=self.reply_language or None)
            env["instruction"] = OFFER[self.reply_language if self.reply_language in OFFER else "ja"]
            self.notifications.push(env, offer_for=h.notification_id, origin_turn=h.meta.get("origin_turn"))

    def spawn(self, coro: Any, task_id: str | None = None) -> asyncio.Task[Any]:
        t = asyncio.get_running_loop().create_task(coro)
        if task_id:
            self._bg[task_id] = t
            t.add_done_callback(lambda _t, k=task_id: self._bg.pop(k, None))
        else:
            self._spawned.add(t)
            t.add_done_callback(self._spawned.discard)
        return t

    def snapshot_permissions(self) -> dict[str, Any]:
        return {"pending": [p.to_dict() for p in self.permissions.values()]}

    async def stop_task(self, task_id: str, source: str) -> dict[str, Any]:
        t = self.ledger.get(task_id)
        if t is None:
            return {"status": "not_found", "task_id": task_id}
        if t.done:
            if self.stale_cfg["explicit_cancel"]:
                # R4: finished, but its result was not announced yet: withdraw it (the user does not want it)
                dropped = self.notifications.drop(
                    lambda n: n.envelope.get("task_id") == task_id and n.kind in RESULT_KINDS, reason="dismissed")
                if dropped:
                    self.ledger.update(task_id, dismissed=source)
                    return {"status": "dismissed", "task_id": task_id, "task_status": t.status}
            return {"status": "already_finished", "task_id": task_id, "task_status": t.status}
        self.ledger.update(task_id, stop_requested=source)
        local = self._bg.get(task_id)
        if local is not None:
            local.cancel()
            self.ledger.update(task_id, "cancelled", summary="stopped")
            return {"status": "stopped", "task_id": task_id}
        if t.kind == "agent" and self.backend is not None and t.meta.get("job_ref"):
            try:
                r = await self.backend.cancel(t.meta.get("session_id") or self._agent_session, t.meta["job_ref"])
            except Exception as e:  # noqa: BLE001
                return {"status": "error", "task_id": task_id, "error": f"{type(e).__name__}: {e}"[:200]}
            if r == "stopped":
                self.ledger.update(task_id, "cancelled", summary="stopped")
            elif r == "stopping":
                self.ledger.update(task_id, "stopping")
            return {"status": r, "task_id": task_id}
        if t.kind == "agent" and not t.meta.get("job_ref"):
            # not handed to the backend yet (session still starting): the starter sees the flag and gives up
            self.ledger.update(task_id, "cancelled", summary="stopped before it started")
            return {"status": "stopped", "task_id": task_id}
        return {"status": "not_stoppable", "task_id": task_id}

    async def resolve_permission(self, request_id: str, decision: str, source: str,
                                 ctx: ToolContext | None = None) -> dict[str, Any]:
        """One person's answer. ``source="voice"`` only from a real user turn that started after the request
        arrived, and only for a pending request id; ``source="panel"`` is the web panel's allow / deny."""
        if decision not in ("allow", "deny"):
            return {"status": "invalid", "request_id": request_id, "error": "decision must be allow or deny"}
        pp = self.permissions.get(request_id)
        if pp is None:
            return {"status": "not_found", "request_id": request_id,
                    "pending": list(self.permissions) or None}
        if source == "voice":
            if ctx is None or not ctx.real_user_turn:
                return {"status": "rejected", "request_id": request_id,
                        "error": "a permission can only be answered in a real user turn"}
            if ctx.turn_started_at < pp.received_at:
                return {"status": "rejected", "request_id": request_id,
                        "error": "the user has not heard this request yet; ask first"}
        if self.backend is None:
            return {"status": "error", "request_id": request_id, "error": "no background agent"}
        try:
            res = await self.backend.respond_permission(request_id, decision)
        except Exception as e:  # noqa: BLE001
            return {"status": "error", "request_id": request_id, "error": f"{type(e).__name__}: {e}"[:200]}
        status = _attr(res, "status", "delivered")
        if status == "delivered" and decision == "deny" and pp.task_id:
            # Some backends abort the whole turn when a request is rejected; treat that abort as permission denial
            # choice, not a failure (see _on_backend_event, turn_error).
            self.ledger.update(pp.task_id, denied=(pp.title or "an operation")[:200], denied_by=source)
        if status in ("delivered", "already_resolved", "expired", "withdrawn", "not_found"):
            self._forget_permission(request_id, reason=f"answered:{source}" if status == "delivered" else status)
        out = {"status": status, "request_id": request_id, "decision": decision}
        if _attr(res, "reason"):
            out["note"] = _attr(res, "reason")
        return out

    def _forget_permission(self, request_id: str, reason: str) -> None:
        pp = self.permissions.pop(request_id, None)
        self.notifications.drop(lambda n: n.meta.get("request_id") == request_id, reason=reason)
        if pp is not None:
            if pp.task_id:
                t = self.ledger.get(pp.task_id)
                if t is not None and t.status == "waiting_permission" and not any(
                        p.task_id == pp.task_id for p in self.permissions.values()):
                    self.ledger.update(pp.task_id, "running")
            self._changed("permissions")

    # ------------------------------------------------------------------ background agent
    async def ensure_agent_session(self) -> Any:
        if self.backend is None:
            raise RuntimeError("no background agent configured")
        async with self._agent_lock:
            if self._agent_session is None:
                sess = await self.backend.create_session(self.cfg.backend.get("cwd"))
                # subscribe before the first prompt so no event is missed
                self._events = self.backend.events(sess)
                self._agent_session = sess
                self._pump_task = asyncio.get_running_loop().create_task(self._pump(self._events))
            return self._agent_session

    async def run_handoff(self, task_id: str, instruction: str) -> None:
        try:
            sess = await self.ensure_agent_session()
        except Exception as e:  # noqa: BLE001
            self._task_failed(task_id, f"the background agent could not start: {type(e).__name__}: {e}"[:300])
            return
        t = self.ledger.get(task_id)
        if t is None or t.done:            # stopped while the session was starting
            return
        note = self.cfg.backend.get("prompt_note") or ""
        if isinstance(note, dict):       # optional per-backend note mapping
            note = note.get(str(self.cfg.backend.get("name") or getattr(self.backend, "name", "") or ""), "")
        note = str(note or "").strip()
        if note:
            # deployment rules for the agent (e.g. read with Read / Grep instead of Bash, which asks every time)
            instruction = f"{note}\n\n{instruction}"
        try:
            r = await self.backend.prompt(sess, instruction)
        except Exception as e:  # noqa: BLE001
            self._task_failed(task_id, f"{type(e).__name__}: {e}"[:300])
            return
        status, job = _attr(r, "status"), _attr(r, "job_ref")
        if status == "rejected" or not job:
            self._task_failed(task_id, _attr(r, "note") or "the background agent refused the task")
            return
        self.ledger.update(task_id, "running" if status == "accepted" else "queued", job_ref=job,
                           session_id=_attr(r, "session_id") or _attr(sess, "id"),
                           summary=_attr(r, "note") or "")
        for ev in self._orphans.pop(job, []):
            self._on_backend_event(ev)

    def _task_failed(self, task_id: str, why: str) -> None:
        t = self.ledger.update(task_id, "failed", summary=why)
        if t is not None:
            self.notify("task_result", task_id, "failed", {"task": t.title, "summary": why})

    async def _pump(self, events: Any) -> None:
        try:
            async for ev in events:
                try:
                    self._on_backend_event(ev)
                except Exception:  # noqa: BLE001
                    log.exception("backend event handling failed")
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            log.exception("backend event stream failed")

    def _on_backend_event(self, ev: Any) -> None:
        typ = _attr(ev, "type")
        if typ == "session_closed":
            self._agent_session, self._events = None, None
            for rid in [r for r, p in self.permissions.items() if p.session_id == _attr(ev, "session_id")]:
                self._forget_permission(rid, reason="session_closed")
            return
        job = _attr(ev, "job_ref")
        task = self.ledger.find(job_ref=job) if job else None
        if task is None:
            if job and typ in ("permission_request", "turn_complete", "turn_error", "progress", "turn_started"):
                self._orphans.setdefault(job, []).append(ev)
            if typ == "permission_resolved":
                self._forget_permission(_attr(ev, "request_id") or "", reason="resolved")
            return
        tid = task.task_id
        if typ == "turn_started":
            self.ledger.update(tid, "running")
        elif typ == "progress":
            self.ledger.update(tid, summary=_attr(ev, "summary") or "")
        elif typ == "permission_request":
            rid = _attr(ev, "request_id")
            details = _attr(ev, "details")
            ddict = details.to_dict() if hasattr(details, "to_dict") else dict(details or {})
            ddict.pop("raw_input", None)
            important = bool(_attr(ev, "important", True))
            exp = _attr(ev, "expires_at")
            self.permissions[rid] = PendingPermission(rid, tid, _attr(ev, "backend") or "", _attr(ev, "session_id"),
                                                      _attr(ev, "title") or "", important, self.clock(), exp, ddict)
            self.ledger.update(tid, "waiting_permission")
            if self.cfg.announce_permissions == "all" or important:
                self.notify("permission", tid, "pending",
                            {"request_id": rid, "task": task.title, "action": _attr(ev, "title") or "",
                             "important": important}, request_id=rid)
            self._changed("permissions")
        elif typ == "permission_resolved":
            self._forget_permission(_attr(ev, "request_id") or "", reason=f"resolved:{_attr(ev, 'decision')}")
        elif typ == "turn_complete":
            summary = _attr(ev, "summary") or ""
            self.ledger.update(tid, "completed", summary=summary, detail=_attr(ev, "detail") or "")
            self.notify("task_result", tid, "completed", {"task": task.title, "summary": summary})
        elif typ == "turn_error":
            err = _attr(ev, "error") or "failed"
            cancelled = err == "cancelled" or _attr(ev, "stop_reason") == "cancelled"
            denied = task.meta.get("denied")
            if denied and not task.meta.get("stop_requested") and (cancelled or _DENIAL_ABORT.search(err)):
                # Backend aborted the turn after a declined operation: record as cancelled by permission denial
                why = f"Cancelled after permission denied: {denied}"
                self.ledger.update(tid, "cancelled", summary=why, detail=_attr(ev, "detail") or "",
                                   cancel_reason="permission_denied")
                self.notify("task_result", tid, "cancelled",
                            {"task": task.title, "reason": "permission_denied", "declined": denied,
                             "summary": "Stopped because the user declined permission"})
                return
            self.ledger.update(tid, "cancelled" if cancelled else "failed", summary=err,
                               detail=_attr(ev, "detail") or "")
            # a stop the user asked for (voice or panel) was already acknowledged; others are reported
            if not (cancelled and task.meta.get("stop_requested")):
                self.notify("task_result", tid, "cancelled" if cancelled else "failed",
                            {"task": task.title, "summary": err})

    # ------------------------------------------------------------------ memory
    def on_history_item(self, role: str, text: str, turn_id: str, raw: str | None = None, *,
                        persona_id: str | None = None, persona_name: str | None = None) -> None:
        """Committed history (transcribed user turns, played assistant text) -> ``MemoryStore.append_turn``,
        in order, through one writer task; a user turn also starts the per-turn retrieval. ``raw`` (earfix): the
        ASR transcript when ``text`` is the recovered one; kept in the turn's meta as ``asr_raw``.
        ``persona_id`` / ``persona_name``: stamped on the response at creation time so a delayed playback ack after
        a persona switch still credits the original persona."""
        if not text:
            return
        if role == "user" and self.dedupe_user_commits:
            # (controller.addressee.split) one memory row per user turn: the same words again are not a new turn
            # (a joined piece's words are committed when the later piece's request is prepared and again when its
            # own late transcript lands); different words replace the row (retract, then append)
            prev = self._committed_user.get(turn_id)
            if prev == text:
                return
            if prev is not None:
                self.retract_memory_turn(turn_id, role="user")   # only the old user line (her answer stays)
            self._committed_user[turn_id] = text
            for k in list(self._committed_user)[:-512]:
                del self._committed_user[k]
        if role == "user":
            self.prefetch_retrieval(text, turn_id)
        if not self._has_memory("append_turn") or self.closed:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._mem_queue is None:
            self._mem_queue = asyncio.Queue()
            self._mem_writer = loop.create_task(self._memory_writer(self._mem_queue))
        self._memory_writes += 1
        # Stamp persona_id on both user and assistant turns so mixed-persona sessions stay attributable.
        eff_pid = persona_id or self.persona_id
        eff_name = (persona_name or self.persona_name()) if role == "assistant" else None
        raw_val = raw if raw is not None and raw != text else None
        self._mem_queue.put_nowait((role, text, turn_id, eff_name, raw_val, eff_pid))
        if not self._session_meta_saved and self._has_memory("set_session_meta"):
            ents = self.persona_entities()
            if ents:
                self._session_meta_saved = True
                self._mem_queue.put_nowait(("__meta__", "", turn_id, None, {"persona_entities": ents}, None))
        if self.notes is not None:
            self.notes.on_item(role, text, turn_id)     # session notes (memory only; never written to the store)
        if role == "user":
            self._roll_users += 1
        else:
            self._maybe_roll()               # memory.session.rolling; a no-op unless it is on

    def retract_memory_turn(self, turn_id: str, role: str | None = None) -> None:
        """A committed user turn that was not said to her after all (addressee.split.joint_verdict): marked retracted in
        the working log, after any write still queued for it (same writer task, in order)."""
        if self.notes is not None:
            self.notes.retract(turn_id, role)       # session notes citing it go at once (event loop)
        # the retrieval query forgets it too: a search in flight or done with its words is redone without them
        if turn_id in self._user_text_ids:
            keep = [i for i, t in enumerate(self._user_text_ids) if t != turn_id]
            self._user_texts = [self._user_texts[i] for i in keep]
            self._user_text_ids = [self._user_text_ids[i] for i in keep]
            if self._retrieval_task is not None and not self._retrieval_task.done():
                self._retrieval_task.cancel()
            self._retrieval_seq += 1
            self._retrieved = []
            self._retrieved_refs = []
            if self._retrieval_on() and self._user_texts and not self.closed:
                last_tid = self._user_text_ids[-1] if self._user_text_ids else None
                try:
                    self._retrieval_task = self.spawn(
                        self._retrieve("\n".join(self._user_texts), self.user_id, turn_id=last_tid, seq=self._retrieval_seq)
                    )
                except RuntimeError:
                    pass
        if not self._has_memory("retract_turn") or self.closed or self._mem_queue is None:
            return
        self._mem_queue.put_nowait(("__retract__", role or "", turn_id, None))

    async def _memory_writer(self, q: asyncio.Queue[Any]) -> None:
        while True:
            item = await q.get()
            if item is None:
                return
            role, text, turn_id, name = item[:4]
            if role == "__meta__":
                try:
                    patch = item[4] if len(item) > 4 else None
                    if isinstance(patch, dict) and self._has_memory("set_session_meta"):
                        await _maybe_await(self.memory.set_session_meta(self.session_id, patch))
                except Exception as e:  # noqa: BLE001
                    log.warning("memory set_session_meta failed: %s", e)
                continue
            if role == "__retract__":
                try:
                    fn = self.memory.retract_turn
                    kw = {"role": text} if text and _accepts(fn, "role") else {}
                    await _maybe_await(fn(session_id=self.session_id, turn_id=turn_id, **kw))
                except Exception as e:  # noqa: BLE001
                    log.warning("memory retract_turn failed: %s", e)
                continue
            try:
                fn = self.memory.append_turn
                kw: dict[str, Any] = {"character_name": name} if name and _accepts(fn, "character_name") else {}
                raw_val = item[4] if len(item) > 4 else None
                pid = item[5] if len(item) > 5 else None
                if raw_val is not None and _accepts(fn, "meta"):
                    kw["meta"] = {"asr_raw": raw_val}
                if pid and _accepts(fn, "persona_id"):
                    kw["persona_id"] = pid
                await _maybe_await(fn(session_id=self.session_id, role=role, text=text, turn_id=turn_id, **kw))
            except Exception as e:  # noqa: BLE001
                log.warning("memory append_turn failed: %s", e)


def build_runtime(cfg: HarnessConfig | dict[str, Any] | None, *, backend: Any = None, memory: Any = None,
                  prompt_provider: Any = None, **kw: Any) -> HarnessRuntime:
    """Runtime for one conversation. ``memory`` / ``prompt_provider`` default to the configured factories
    (``memory.factory`` / ``prompt_provider.factory``: ``"module:callable"`` called with ``kwargs``)."""
    hc = cfg if isinstance(cfg, HarnessConfig) else HarnessConfig.from_mapping(cfg)
    if memory is None and hc.memory.get("factory"):
        memory = load_factory(hc.memory["factory"])(**dict(hc.memory.get("kwargs") or {}))
    if prompt_provider is None and hc.prompt_provider.get("factory"):
        prompt_provider = load_factory(hc.prompt_provider["factory"])(**dict(hc.prompt_provider.get("kwargs") or {}))
    return HarnessRuntime(hc, backend=backend, memory=memory, prompt_provider=prompt_provider, **kw)


def start_memory_catchup(cfg: HarnessConfig | dict[str, Any] | None) -> "asyncio.Task[Any] | None":
    """Server start: ``consolidate_pending(min_age_s=memory_catchup_min_age_s)`` once, in the background.

    Sessions whose consolidation never ran or failed (process killed, LLM down) are finished here; the store
    keeps their turns and watermark, so nothing is lost. Needs a running loop; returns the task (or None)."""
    hc = cfg if isinstance(cfg, HarnessConfig) else HarnessConfig.from_mapping(cfg)
    if not hc.enabled or not hc.memory.get("factory"):
        return None
    try:
        mem = load_factory(hc.memory["factory"])(**dict(hc.memory.get("kwargs") or {}))
    except Exception as e:  # noqa: BLE001
        log.warning("memory unavailable for the start-up catch-up: %s", e)
        return None
    if mem is None or not hasattr(mem, "consolidate_pending"):
        return None

    async def run() -> Any:
        try:
            r = await _maybe_await(mem.consolidate_pending(min_age_s=hc.memory_catchup_min_age_s))
            log.info("memory catch-up: %d session(s) consolidated", len(r or {}))
            return r
        except Exception as e:  # noqa: BLE001
            log.warning("memory catch-up failed: %s", e)
            return None
    t = asyncio.get_running_loop().create_task(run())
    _KEEP_TASKS.add(t)
    t.add_done_callback(_KEEP_TASKS.discard)
    return t


def build_backend(cfg: HarnessConfig | dict[str, Any] | None) -> Any:
    """Optional external backend factory hook; disabled by default in the customer-service branch."""
    hc = cfg if isinstance(cfg, HarnessConfig) else HarnessConfig.from_mapping(cfg)
    b = hc.backend
    if not b or b.get("enabled") is False:
        return None, None
    if b.get("factory"):
        obj = load_factory(b["factory"])(**dict(b.get("kwargs") or {}))
        return obj, getattr(obj, "close", None)
    raise ValueError("controller.harness.backend requires an explicit factory in this branch")
