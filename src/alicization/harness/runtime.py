"""Harness runtime: one per conversation (per ``DuplexController``), off unless ``controller.harness.enabled``.

It owns the tool registry, the task ledger, the notification queue, the view of pending permission requests
and the pump that turns background-agent events into ledger updates and notifications. The controller calls
it through a handful of hooks (internal architecture); nothing here touches audio or playback.

Injection points (all optional; a missing one removes the tools that need it):

* ``backend``          a ``harness.backends.types.BackendAdaptor`` (e.g. ``BackendRegistry.default``), shared by
                       all conversations of a server; each runtime creates its own agent session lazily, off the
                       reply path, on the first ``handoff``.
* ``memory``           a ``MemoryStore``: ``save(fact, source)``, ``search(query, k, budget_ms)``,
                       ``preload(user_id)``, ``append_turn(...)``, ``consolidate(session_id)``; sync or async.
* ``prompt_provider``  ``system_prompt(persona, lang) -> str`` (object method or plain callable): replaces the
                       configured persona with the character card (``harness.prompting``); optional
                       ``reminder(lang, memory)`` for the per-turn reminder. The runtime owns the layout of the
                       whole system prompt (``compose_system_prompt``); the provider renders the persona only.
* ``web_lookup``       ``(question, now, history=None, timeout_s=...) -> brain.delegate.LookupResult`` (blocking;
                       default ``brain.delegate.web_lookup`` with the configured extraction model).
* ``weather_fetch``    ``(url, timeout) -> json`` for ``get_weather`` (tests inject a fixture).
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

from alicization.harness.consent import spoken_decision
from alicization.harness.ledger import TaskLedger
from alicization.harness.notifications import (DEDUPE_NOTE_FOUND, DEDUPE_NOTE_NOT_FOUND, DEDUPE_NOTE_NOT_FOUND_NEUTRAL, OFFER, RESULT_KINDS,
                                                 PREAMBLES, ROUTING_L2_RULE, Notification, NotificationQueue,
                                                 auto_unknown_instruction, harness_rules, instruction_for,
                                                 late_instruction, make_envelope, search_not_found, turn_ordinal,
                                                 with_plain_instruction, without_instruction, without_notification_rules)
# searchfix (2026-11-19): separate import so the change cherry-picks onto other bases
from alicization.harness.notifications import NOT_FOUND_HISTORY_MODES, NOT_FOUND_KNOWLEDGE_MODES, with_history_note
from alicization.harness.notifications import MERGE_MAX, MERGED_SEARCH, envelope_text
from alicization.harness.notifications import answer_rule_lines
from alicization.harness.tools import Receipt, Tool, ToolContext, ToolRegistry, ToolResult
from alicization.harness.unknown_search import auto_search_config, validate_search_sensitivity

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
    # gap after the assistant's previous reply finished playing (browser's final ack) before an announcement may
    # start: room for the user to take the turn. 0 = no gap (the behaviour before the option existed)
    announce_gap_ms: float = 0.0
    poll_ms: float = 200.0                   # how often the controller looks for a free floor
    announce_permissions: str = "all"        # all | important (inspect-only requests stay on the panel)
    timezone: str = "Asia/Tokyo"
    default_city: str = "東京"
    # get_weather extensions (brain/weather_ext.py; weatherfix 2026-11-19): {aliases, weekly, web_fallback,
    # fallback_extract}, all off by default = the tool's schema, results and requests as before
    weather: dict[str, Any] = field(default_factory=dict)
    user_id: str = "default"                 # memory user when the client sends none (session.update.user_id)
    web_search: dict[str, Any] = field(default_factory=dict)   # {enabled: true, timeout_s: 8, chat: "mod:fn"}
    backend: dict[str, Any] = field(default_factory=dict)      # {factory|config|name, cwd, prompt_note}
    memory: dict[str, Any] = field(default_factory=dict)       # {factory: "mod:fn", kwargs: {...}}
    prompt_provider: dict[str, Any] = field(default_factory=dict)   # {factory: "mod:fn", kwargs: {...}}
    # per-turn memory retrieval for the reminder (internal architecture):
    # {enabled: true, k: 3, budget_ms: null (= the store's), wait_ms: 0, query_turns: 2, max_chars: 700}
    retrieval: dict[str, Any] = field(default_factory=dict)
    memory_catchup_min_age_s: float = 0.0    # server start: consolidate sessions idle at least this long
    # Memory-related prompt text that can be replaced or extended without a code change (internal architecture;
    # the component tree Harness2 edits is materialised into these keys). {} = the built-in text, byte for byte.
    #   system_note        extra lines in the system prompt, right after the harness rules
    #   guardrails         extra lines right after the preloaded memory block
    #   tool_descriptions  {memory_save: "...", memory_search: "..."}: the tool descriptions the model reads
    memory_parts: dict[str, Any] = field(default_factory=dict)
    # desk office tools (agent_sessions, mail_*), see harness/builtin/office.py and internal architecture
    office: dict[str, Any] = field(default_factory=dict)
    # what happens to results the user has moved on from (internal architecture, 通知与注入式发声); keys and
    # defaults in STALE_DEFAULTS below - every default keeps the behaviour from before the option existed
    stale_results: dict[str, Any] = field(default_factory=dict)
    # extra tools from outside the built-in set (benchmarks, experiments): each entry is "module:callable" or
    # {factory: "module:callable", kwargs: {...}}; the callable gets (runtime, **kwargs) and returns a list of Tool.
    # Empty (the default) = only the built-ins. ``tools`` (above) filters these by name like any other tool.
    tool_factories: list[Any] = field(default_factory=list)
    # the think tool and its solver (harness/reason/, internal architecture); keys and defaults in
    # harness/reason/__init__.py REASON_DEFAULTS. Empty / enabled: false = no think tool, prompts as before
    reason: dict[str, Any] = field(default_factory=dict)
    # session notes (harness/session_notes.py, internal architecture): what the user said earlier in this
    # conversation, distilled in the background, kept in memory only. Empty / enabled: false = off
    session_notes: dict[str, Any] = field(default_factory=dict)
    # tools the client (desktop app) declares per session and runs on the user's computer (harness/client_tools.py,
    # internal architecture): {enabled: false, max_tools: 24, timeout_s: 20, max_result_bytes: 16384,
    # name_prefix: "desktop_"}. Off (the default): nothing changes. ``tools`` (above) does not filter them.
    client_tools: dict[str, Any] = field(default_factory=dict)
    # the rule for what the brain says before a tool call (harness/notifications.py): default = 「これからすることを短い
    # 一文だけ」 (the behaviour before the option); short = one very short acknowledgement, the request not restated
    preamble: str = "default"
    # one more rule line after the preamble rule: the preamble before a tool call is never a question (「要不要我帮你
    # 查查…？」 while the search was already called, an earlier session t9). False = the rules as before
    preamble_no_offer: bool = False
    # Memory of earlier conversations kept apart from this request (2026-11-19, experiments/.../membleed): {block: true}
    # titles the preloaded plans / summaries and the per-turn retrieved lines as earlier conversations and adds a rule
    # line (not this request; unclear or misheard -> ask, do not fill it in from memory); {reminder: true} also puts a
    # short form of the rule next to the user's turn. {} (the default) = the prompts exactly as before.
    memory_scope: dict[str, Any] = field(default_factory=dict)
    # Additional tool-section rule lines, {clarify|numbers|names|recency: version} (harness/notifications.ANSWER_RULES).
    answer_rules: dict[str, Any] = field(default_factory=dict)
    # ask back for one missing condition and search with a provisional one meanwhile (harness/askback.py; v23,
    # 2026-11-19): {enabled, rule, supersede}. {} (the default) = prompts, tool schemas and envelopes as before.
    askback: dict[str, Any] = field(default_factory=dict)
    # v2 memory tools (internal architecture): upgrade memory_save with key/kind/date + instant reload
    # and register memory_forget. False (default) keeps tool schemas and behavior byte-identical.
    memory_v2_tools: bool = False
    # V26 M-C1: deduplication of multi-round tool calls within one reply:
    #   "name"      = V25 default (exclude previously used tool names from continuation schemas)
    #   "name_args" = keep tools offered across rounds (up to max_tool_rounds) and deduplicate exact
    #                 (tool_name, canonical_args) calls, returning status="duplicate" + harness.tool_ignored
    tool_dedupe: str = "name"
    # V27-1: serialize write/unknown/client tool calls across execution barriers within one round while keeping
    # contiguous read-only calls concurrent. False (default) preserves V26 asyncio.gather behavior.
    tool_write_serial: bool = False
    # Benchmark / Realtime API switches (defaults preserve 100% product behavior):
    #   exclude_used_tools: False keeps all tools offered across continuation rounds even under tool_dedupe="name"
    #                       (useful when stateful benchmark tools may be called repeatedly within one turn).
    #   notification_rules: False drops the ``## [NOTIFICATION]`` block from harness rules.
    #   rules_mode:         "default" | "none" ("none" omits HARNESS_RULES completely so client instructions are verbatim).
    exclude_used_tools: bool = True
    notification_rules: bool = True
    rules_mode: str = "default"
    # ACP background agent host, long-task presence check, and desktop-hosted client agents.
    # All default-off so existing configs and benchmarks stay byte-identical.
    background_agents: dict[str, Any] = field(default_factory=dict)
    presence_check: dict[str, Any] = field(default_factory=dict)
    client_agents: dict[str, Any] = field(default_factory=dict)
    # Web-search tool-call sensitivity (``conservative`` default = byte-identical to frozen desk.yaml; ``balanced`` /
    # ``proactive`` encourage web_search for unfamiliar external facts) and silent unknown-reply fallback.
    search_sensitivity: str = "conservative"
    auto_search_on_unknown: dict[str, Any] = field(default_factory=dict)
    # Live Canvas (harness/canvas): pages a background agent builds, shown next to the character while it works.
    # Needs background_agents. {} / enabled: false (the default) = no tool, rule line, event or route of it.
    canvas: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, d: dict[str, Any] | None) -> "HarnessConfig":
        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"unknown controller.harness keys: {unknown}")
        answer_rule_lines(d.get("answer_rules"))       # unknown keys / versions fail at start-up
        from alicization.harness.askback import askback_config
        askback_config(d.get("askback"))
        from alicization.harness.presence import presence_config
        presence_config(d.get("presence_check"))
        bg_cfg = background_agents_config(d.get("background_agents"))
        client_agents_config(d.get("client_agents"))
        from alicization.harness.canvas import canvas_config
        if canvas_config(d.get("canvas"))["enabled"] and not bg_cfg["enabled"]:
            raise ValueError("controller.harness.canvas.enabled needs controller.harness.background_agents.enabled")
        validate_search_sensitivity(d.get("search_sensitivity", "conservative"))
        auto_search_config(d.get("auto_search_on_unknown"))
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


PANEL_ANSWER_S = 300.0                   # how long an answer given on the panel is news to the reply model
PANEL_ANSWER_MAX = 8                     # ... and how many of them are kept
PANEL_ANSWER_LINE = {                    # (sentence, "allowed", "denied", between two of them)
    "ja": ("（ユーザーはさっき画面のボタンで許可の求めに答えた：{items}。この件はもう済んでいる。もう一度尋ねない。"
           "respond_permission も呼ばない。）", "許可", "拒否", "、"),
    "zh": ("（用户刚才已经在页面上答复了许可请求：{items}。这些已经处理完，不要再问，也不要为它们调用 "
           "respond_permission。）", "允许", "拒绝", "、"),
    "en": ("(The user has just answered on the page: {items}. That is settled: do not ask again and do not call "
           "respond_permission for it.)", "allowed", "denied", "; "),
}
_DENIAL_ABORT = re.compile(r"cancel|reject|denied|declined|not allowed|permission", re.I)
_USER_ID_BAD = re.compile(r"[^A-Za-z0-9_.@-]+")
_KEEP_TASKS: set[asyncio.Task[Any]] = set()       # post-close work (memory flush + consolidation) kept alive
_CLOCK_PREFIXES = ("現在の日時：", "当前日期时间：", "Current date and time:")
MAX_MEMORY_CHARS = 2000                            # preloaded block in the system prompt
RETRIEVAL_DEFAULTS = {"enabled": True, "k": 3, "budget_ms": None, "wait_ms": 0.0, "query_turns": 2,
                      "max_chars": 700,
                      # this conversation's own raw turns: "exclude" all of them (they are in the history; as before)
                      # or "window": exclude only the most recent own_recent turns - older ones have left the
                      # model's history (controller.history_max_items) and are otherwise nowhere
                      "own_session": "exclude", "own_recent": 8,
                      # which memory kinds the per-turn retrieval may bring (fact | near | episode | turn); None = the
                      # store's (all). Leaving "turn" out keeps earlier conversations' raw lines out of the reminder
                      # (memory_search still finds them)
                      "kinds": None,
                      # raw turns of OTHER conversations said less than this many seconds ago are left out (None = all
                      # kept): the previous conversation's own words are not memories to fill this request with
                      "turn_min_age_s": None,
                      # v2 / v2.1 (internal architecture): all off / 0 by default for backward compatibility
                      "adaptive_gate": False,     # skip auto-retrieval on trivial turns & pure fresh world lookups
                      "turn_bound": False,        # bind retrieved lines to turn_id so previous turn's hits never bleed
                      "persona_scoped": False,    # exclude other personas' episodes and assistant turns
                      "min_score": 0.0,           # drop weak fused hits below this score floor
                      "patch_wait_ms": 25.0}      # cascade UDS op=patch max wait after ASR transcript arrives
# controller.harness.stale_results (./deploy 2.3, R1-R8). All off
# here; configs/pipeline/desk.yaml turns the recommended set on.
STALE_DEFAULTS: dict[str, Any] = {
    "hold_superseded": False,     # R3: receipt cut short + the next turn starts a task of the same kind -> hold
    "supersede_kinds": ["search"],   # task kinds that may be held (background-agent tasks only stop on request)
    "cancel_phrases": False,      # R4 backstop: a short 「不用查了」「もういいよ」 right after the request cancels it
    "explicit_cancel": False,     # R4: rule line + task_stop text; task_stop withdraws a result not yet announced
    "late_preface": False,        # R7: a result announced after the user moved on says first which request it answers
    "late_after_s": 60.0,         # R7: also late when the result waited this long
    "order": "fifo",              # R6: fifo | latest_first (permissions, then the newest user turn's results)
    "not_found_instruction": False,  # R8: a search without an answer: no 「もう一度調べます」
    "not_found_history": "keep",     # keep | note: a not-found search result's history copy also says that numbers
                                     # the assistant gave about it have no source (with any history_instruction)
    "echo_check": "off",             # off | retry: redo announcements that merely echo the receipt (harness/echo_check.py)
    "ask_back_check": "off",         # off | retry: a found result's announcement that asks back before saying anything
                                     # of the result is redone once (harness/echo_check.py). Not in desk: on the
                                     # ECHOQ-v1 test it held 6 / 119 normal replies (「…呢。」, translated results)
    "number_context": "off",         # off | on (number_check): numbers in a name (W27, Galaxy S26, iPhone 17) are not
                                     # checked, and numbers from earlier in the conversation (the user's words, her
                                     # replies, earlier results; last 20 history items) may be said again (v22 r3)
    "number_fallback": "drop",       # drop | pass (number_check): after the redo, a clause that still has a number the
                                     # result lacks is dropped (as before) or spoken as it is (event action=passed)
    "number_decimal_forms": False,   # (number_check) decimal readings the first parser took for two numbers:
                                     # 「三・二兆円」 / 「一・五倍」 (a 「・」 between numerals followed by a unit of
                                     # measure) and 「三点二万亿」 (v23: such correct clauses were judged misreadings)
    "number_hold": "clause",         # clause | reply (number_check): clause = each checked clause is spoken at once;
                                     # a clause that fails redoes the reply after the words already spoken, and the
                                     # redo's repeat of them is skipped (as before - it could stop in mid-sentence or
                                     # say a clause twice). reply = nothing of the announcement of a result with
                                     # numbers is spoken before the whole reply has passed; a redo replaces all of it
    "number_note_units": "always",   # always | same_lang (number_check): the redo's reminder says how to read each
                                     # result number together with the unit as the result writes it (as before);
                                     # same_lang = for a result in another language than the reply, the number only
                                     # (v23: 「二万二百七十日元」 in a Japanese announcement of a Chinese result)
    "number_check": "off",           # off | retry: an announced search result whose clause says a number the result
                                     # does not have (or misreads one: 286.14 -> 两千八百多) is not spoken; the reply
                                     # is generated once more with the result's numbers in the reminder
                                     # (harness/number_check.py; v22 acceptance 2026-11-19)
    "not_found_knowledge": "allow",  # with not_found_instruction: allow = it may add own knowledge (as before); none =
                                     # general remarks only, no specific prices / amounts / dates / quantities
                                     # (searchfix 2026-11-19: made-up hotel prices after a not-found search)
    "history_instruction": "keep",   # keep | drop | plain: drop = the history copy of an announced notification loses
                                     # its instruction (it was for the announcing turn only); plain = only a not-found
                                     # search result's history copy gets the ordinary (not_found off) instruction;
                                     # the announcing turn is unchanged either way
    "hint": "none",               # B2: none | offer (after the newer answer, one line that the held result exists)
    "cut_wait_s": 0.0,            # > 0: a cut receipt's result waits (state waiting) for the user's next clear turn
                                  # to be judged, at most this long; then it is announced as a late result
    # stop / redirect (REQ-stop-redirect.md, internal architecture 叫停与改口). All off / the old behaviour here.
    "stop_phrases": False,        # 「停」「ストップ」「别说了」… at the start of a turn (turn/stop_intent.detect_stop), or a
                                  # short classify_followup cancel: tasks of earlier turns are stopped, their
                                  # unannounced results withdrawn for good, whatever they were judged before
    "stop_agent": "previous_turn",   # which background-agent tasks a stop reaches: previous_turn (only one started by
                                  # the user's previous turn) | never | all
    "stop_reply": False,          # a bare stop gets a fixed short line from a cascade brain (「はい。」「好。」), no LLM call
    "stop_redirect": "full",      # full: the LLM gets the whole 「停停停，给我讲一下黄仁勋」; rest: a cascade brain gives it
                                  # only what follows the stop words (the history keeps the whole transcript)
    "supersede_mode": "hold",     # hold: a superseded result is held (never announced on its own); defer: it is
                                  # announced after the newer request's answer, as a late result
    "defer_wait_s": 20.0,         # defer: a result waits at most this long behind a newer search still pending
    # merge (staleorder 2026-11-19, an earlier session): a newer search request of a later user turn takes the
    # unannounced results of earlier search requests along - one announcement, newest first, the earlier ones in the
    # envelope's ``earlier`` - instead of the earlier result coming out on its own after the newer one
    "merge_same_kind": False,
    "merge_wait_s": 20.0,         # an earlier result waits at most this long for the newer search's result
}
MERGE_KINDS = frozenset({"search"})       # task kinds whose results merge_same_kind merges (search_result envelopes)
STOP_AGENT_MODES = ("previous_turn", "never", "all")
TOOL_DEDUPE_MODES = ("name", "name_args")
RULES_MODES = ("default", "none")

BACKGROUND_AGENTS_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "state_path": None,            # SQLite path for persisted sessions/tasks (None = in-memory)
    "default_cwd": None,           # fallback cwd when backend config omits cwd
    "allowed_cwd_roots": [],       # optional whitelist of allowed root directories for local ACP cwd
    "default_backend": None,       # optional override default backend name
    "config": None,                # BackendRegistry config dict or YAML/JSON path
    # session options per backend, {backend: {option id: value}} (ACP configOptions: an agent's model, how hard
    # it thinks): set on every session of that backend; on top of the same key of an entry in ``config``
    "config_options": {},
    "prompt_note": {},             # per-backend dict or string note prepended to instructions
    "require_subscription": True,  # refuse backends reporting API-key billing
    "strict_asking_mode": True,    # fail closed if asking/read-only mode cannot be applied (never allow auto)
    "announce_permissions": "all",
    "max_active_tasks": 3,         # concurrent active agent tasks cap per owner (0 = unlimited)
    "handoff_recent_turns": 0,     # optional recent user turns prepended to handoff instruction (0 = off)
    # an allow / deny given on the panel is told to the reply model: respond_permission for that request answers
    # already_answered, and the next user turn's reminder says so once (off = not_found and no line, as before)
    "tell_panel_answers": False,
}

CLIENT_AGENTS_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "command_timeout_s": 30.0,
    "max_backends": 8,
}


def background_agents_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    d = dict(raw or {})
    unknown = sorted(set(d) - set(BACKGROUND_AGENTS_DEFAULTS))
    if unknown:
        raise ValueError(f"unknown controller.harness.background_agents keys: {unknown}")
    c = {**BACKGROUND_AGENTS_DEFAULTS, **d}
    c["enabled"] = bool(c["enabled"])
    c["require_subscription"] = bool(c["require_subscription"])
    c["strict_asking_mode"] = bool(c["strict_asking_mode"])
    c["tell_panel_answers"] = bool(c["tell_panel_answers"])
    if c["announce_permissions"] not in ("all", "important"):
        raise ValueError(f"background_agents.announce_permissions must be 'all' or 'important', got {c['announce_permissions']!r}")
    mat = int(c["max_active_tasks"])
    if mat < 0:
        raise ValueError("background_agents.max_active_tasks must be >= 0")
    c["max_active_tasks"] = mat
    hrt = int(c["handoff_recent_turns"])
    if hrt < 0 or hrt > 10:
        raise ValueError("background_agents.handoff_recent_turns must be between 0 and 10")
    c["handoff_recent_turns"] = hrt
    raw_roots = c.get("allowed_cwd_roots")
    if raw_roots is None:
        c["allowed_cwd_roots"] = []
    elif isinstance(raw_roots, (list, tuple)) and all(isinstance(r, str) for r in raw_roots):
        c["allowed_cwd_roots"] = [r.strip() for r in raw_roots if r.strip()]
    else:
        raise ValueError("background_agents.allowed_cwd_roots must be a list of directory paths")
    return c


def client_agents_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    d = dict(raw or {})
    unknown = sorted(set(d) - set(CLIENT_AGENTS_DEFAULTS))
    if unknown:
        raise ValueError(f"unknown controller.harness.client_agents keys: {unknown}")
    c = {**CLIENT_AGENTS_DEFAULTS, **d}
    c["enabled"] = bool(c["enabled"])
    tmo = float(c["command_timeout_s"])
    if tmo <= 0:
        raise ValueError("client_agents.command_timeout_s must be > 0")
    c["command_timeout_s"] = tmo
    mb = int(c["max_backends"])
    if mb < 1:
        raise ValueError("client_agents.max_backends must be >= 1")
    c["max_backends"] = mb
    return c


CANVAS_PANEL_MAX = 8          # boards in one ``canvas.boards`` snapshot


def _canon_arg(v: Any) -> Any:
    """Canonicalize tool arguments for exact duplicate detection (V26 M-C1).

    Recursive dict key sort, numeric normalization (1.0 -> 1 while preserving bool/str/null), list order preserved,
    leading/trailing string whitespace trimmed only (no case folding or semantic normalization).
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
                 reason_solver: Any = None, agent_host: Any = None,
                 unknown_search_decider: Callable[..., Any] | None = None):
        self.cfg = cfg if isinstance(cfg, HarnessConfig) else HarnessConfig.from_mapping(cfg)
        self.backend = backend
        self.agent_host = agent_host
        self.memory = memory
        self.prompt_provider = prompt_provider
        self.web_lookup = web_lookup
        self.weather_fetch = weather_fetch
        self.unknown_search_decider = unknown_search_decider
        self.auto_search_cfg = auto_search_config(self.cfg.auto_search_on_unknown)
        self._last_auto_unknown_at: float = float("-inf")
        self._auto_unknown_turns: set[str] = set()
        self.clock = clock
        self._wall_clock = wall_clock
        self.session_id = ""
        self.reply_language = "ja"
        # Per-brain prompt settings of an audio brain (core/audio_brain.py, internal architecture),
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
        from alicization.harness.askback import askback_config
        self.askback_cfg = askback_config(self.cfg.askback)
        self.askback_on = self.askback_cfg["enabled"]
        self.askback_judge: Any = None                   # built on first use (tests replace it)
        self.askback_slots: dict[str, Any] = {}          # task_id -> asyncio.Future[SlotVerdict] (the slot judge)
        self.askback_supply_turns: dict[str, dict[str, Any]] = {}   # turn_id -> the supply takeover of that turn
        self._stops: dict[str, dict[str, Any]] = {}          # turn id -> the stop that turn said (stop_phrases)
        self._awaiting_text: dict[str, dict[str, Any]] = {}   # turn id -> judgement put off until its transcript
        self.ledger = TaskLedger(on_change=lambda: self._changed("tasks"))
        self.notifications = NotificationQueue(clock=clock, max_age_s=self.cfg.notification_max_age_s,
                                               on_change=lambda: self._changed("notifications"),
                                               order=sc["order"])
        self.permissions: dict[str, PendingPermission] = {}
        self._answered: dict[str, dict[str, Any]] = {}       # request_id -> an answer given on the panel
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
        # Moves on whenever the system prompt's memory block / session notes / persona / language may have changed
        # (the controller's prefix prime re-primes on it; peek_system_prompt). Bookkeeping only: nothing reads it to
        # decide what goes into a prompt. ``on_prompt_change`` (set by the controller) is called after each move.
        self.prompt_rev = 0
        self.on_prompt_change: Callable[[], None] | None = None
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
        ref = ms.get("referent")                           # the reminder rule's 「そこ / 那里 / it」 boundary
        if isinstance(ref, str) and ref not in ("v1", "v2"):
            raise ValueError(f"unknown controller.harness.memory_scope.referent {ref!r} (true, v1 or v2)")
        # true / "v1": as V22; "v2" (V23-N): the sentence also covers a follow-up that has no subject
        self.scope_referent: bool | str = ref if ref == "v2" else bool(ref)
        # think tool (controller.harness.reason): None when off, so nothing below changes
        from alicization.harness.reason import ReasonConfig
        rcfg = ReasonConfig.from_mapping(self.cfg.reason) if self.cfg.reason else None
        self.reason_cfg = rcfg if rcfg is not None and rcfg.enabled else None
        self.reason_solver = reason_solver         # injected solver (tests); else built with the tool
        self.reason_escalator: Any = None          # reason.escalate's API solver (built with the tool; tests replace it)
        self.dedupe_note_neutral = False           # controller.repair.neutral_dedupe_note (set by the controller)
        self.reason_triage: Any = None             # reason.triage's classifier (built on first use; tests replace it)
        # the controller's current brain takes think (a cascade brain with tools); set by DuplexController.set_brain
        self.reason_offered = True
        # memory.session.rolling (internal architecture): user turns since the last rolling consolidation, the
        # pass in flight. Untouched (and no task ever starts) unless the memory's session_cfg.rolling is on.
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
        # Background agent host, long-task presence check, and desktop client agents (all default-off).
        self.background_agents_cfg = background_agents_config(self.cfg.background_agents)
        self.client_agents_cfg = client_agents_config(self.cfg.client_agents)
        self.background_agents_on = bool(self.background_agents_cfg["enabled"])
        self.client_agents_on = bool(self.client_agents_cfg["enabled"])
        from alicization.harness.presence import PresenceGate
        self.presence_gate = PresenceGate(self.cfg.presence_check, clock=clock)
        self._presence_handled_turns: set[str] = set()
        # Live Canvas (harness/canvas): on only when configured AND the process has a canvas hub (the agent host's)
        from alicization.harness.canvas import canvas_config
        self.canvas_cfg = canvas_config(self.cfg.canvas)
        self.canvas_on = bool(self.canvas_cfg["enabled"] and getattr(agent_host, "canvas", None) is not None)
        self.canvas_session: Any = None          # what is on this user's screen (harness/canvas/session.py)
        if self.canvas_on:
            from alicization.harness.canvas.session import CanvasSession
            self.canvas_session = CanvasSession(self, self.canvas_cfg)
        if registry is None:
            from alicization.harness.builtin import build_registry
            registry = build_registry(self)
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

    def _bump_prompt_rev(self) -> None:
        """The system prompt's memory block, session notes, persona or language may have changed."""
        self.prompt_rev += 1
        fn = self.on_prompt_change
        if fn is not None:
            try:
                fn()
            except Exception:  # noqa: BLE001
                log.exception("prompt change listener failed")

    def _build_notes(self) -> Any:
        from alicization.harness.session_notes import NotesConfig, SessionNotes
        nc = NotesConfig.from_mapping(self.cfg.session_notes)
        store = getattr(self.memory, "store", None) if self.memory is not None else None
        if not nc.enabled or store is None or not hasattr(store, "bg_chat"):
            return None
        notes = SessionNotes(nc, store=store, session_id=lambda: self.session_id, user_id=lambda: self.user_id,
                             now=self.now, name=self.persona_name, spawn=self.spawn,
                             persona_entities=self.persona_entities,
                             persona_id=lambda: self.persona_id,
                             persona_scoped=bool(self.retrieval_cfg.get("persona_scoped")))
        notes.on_change = self._bump_prompt_rev     # a pass applied / a reset: the memory block's notes section moved
        return notes

    def now(self) -> datetime:
        if self._wall_clock is not None:
            return self._wall_clock()
        return datetime.now(ZoneInfo(self.cfg.timezone)) if self.cfg.timezone else datetime.now().astimezone()

    async def start(self, session_id: str) -> None:
        """Called once per conversation: memory preload for the reply language (best effort, 2 s at most)."""
        self.session_id = session_id
        if self.agent_host is not None:
            self.agent_host.attach(self.user_id, self)
        if self._has_memory("preload"):
            await self._preload(self.reply_language or "ja", self.user_id)

    def _has_memory(self, method: str) -> bool:
        return self.memory is not None and hasattr(self.memory, method)

    def persona_name(self) -> str | None:
        """The character name of the persona this conversation uses right now (``prompt_provider.character_name``:
        a built-in card's ``identity.name``, a custom card's 名前 line), None without one. The memory labels the
        assistant's lines with it (「アリスが言った」) instead of its configured ``character_name``."""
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
                self._bump_prompt_rev()
            self._last_mem_fp = fp
        except Exception:  # noqa: BLE001
            pass

    def _check_external_memory_change(self, lang: str | None = None) -> bool:
        """Detect cross-store or cross-process (including legacy V25) edits/deletes immediately so neither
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
        self._bump_prompt_rev()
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
            self._bump_prompt_rev()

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
        self._preloads[lang] = self._spawn_preload(lang, self.user_id)

    def _spawn_preload(self, lang: str, uid: str) -> asyncio.Task[Any]:
        t = self.spawn(self._preload(lang, uid))
        if self.on_prompt_change is not None:
            t.add_done_callback(lambda _t, lg=lang: self._preload_ended(lg))
        return t

    def _preload_ended(self, lang: str) -> None:
        """A preload ended without leaving a block for ``lang`` (failed, stale, cancelled): the prompt did not move,
        but a prefix prime that waited for it (``prompt_settling``) may go now. A stored block bumped already."""
        if not self.closed and lang not in self._memory_blocks:
            self._bump_prompt_rev()

    def prompt_settling(self, lang: str) -> bool:
        """A memory block preload for ``lang`` is in flight and no block for it is cached: the system prompt moves
        again (prompt_rev) when it lands. Read-only (the controller's prefix prime waits for that instead of
        priming a prompt about to change)."""
        if lang in self._memory_blocks:
            return False
        t = self._preloads.get(lang)
        return t is not None and not t.done()

    def _memory_block(self, lang: str) -> Any:
        """The preloaded block for ``lang``; invalidates immediately if an external store/process mutated DB."""
        if self._check_external_memory_change(lang):
            return None
        if lang in self._memory_blocks:
            return self._memory_blocks[lang]
        self._ensure_preload(lang)
        return next(iter(self._memory_blocks.values()), None)

    def _peek_memory_block(self, lang: str) -> Any:
        """``_memory_block`` from the cached state only: no external-change check, no preload started."""
        if lang in self._memory_blocks:
            return self._memory_blocks[lang]
        return next(iter(self._memory_blocks.values()), None)

    def memory_text(self, lang: str) -> str | None:
        """The preloaded memory rendered for the system prompt, in the reply language; with session notes, they are
        a section of the block (before its rule line). Without notes the block is exactly what it was."""
        return self._render_memory_text(lang, self._memory_block(lang))

    def _render_memory_text(self, lang: str, block: Any) -> str | None:
        import dataclasses
        notes = self.notes.bounded_lines(lang) if self.notes is not None else []
        if not block and not notes:
            return None
        from alicization.brain.persona import MemoryBlock, render_memory, render_memory_bounded
        if isinstance(block, str):
            text = _bounded(block, MAX_MEMORY_CHARS)
            return text + "\n" + render_memory(MemoryBlock(notes=notes), lang) if notes else text
        if isinstance(block, dict):
            block = MemoryBlock.from_dict(block)
        if block is not None and not isinstance(block, MemoryBlock):
            return _bounded(str(block), MAX_MEMORY_CHARS)
        if block is not None and self.scope_canonical_merge and self.notes is not None:
            bad = self.notes.invalid_refs()
            if bad:
                prof = list(block.profile)
                prefs = list(block.profile_refs)
                if prefs and len(prefs) == len(prof):
                    pairs = [(x, r) for x, r in zip(prof, prefs) if tuple(r) not in bad]
                    prof, prefs = [x for x, _ in pairs], [r for _, r in pairs]
                up = list(block.upcoming)
                urefs = list(block.upcoming_refs)
                if urefs and len(urefs) == len(up):
                    pairs = [(x, r) for x, r in zip(up, urefs) if tuple(r) not in bad]
                    up, urefs = [x for x, _ in pairs], [r for _, r in pairs]
                block = dataclasses.replace(block, profile=prof, profile_refs=prefs, upcoming=up, upcoming_refs=urefs)
            if notes and (block.profile or block.upcoming):
                from alicization.harness.memory import text as _mt
                pinned_pfx = ("更新：", "不再成立：", "もう当てはまらない：", "Updated: ", "No longer true: ")
                existing_bodies: list[str] = []
                for line in list(block.profile) + list(block.upcoming):
                    body = line.split("：", 1)[-1] if "：" in line else (line.split(": ", 1)[-1] if ": " in line else line)
                    existing_bodies.append(_mt.normalize(body))
                deduped_notes: list[str] = []
                for nline in notes:
                    if nline.startswith(pinned_pfx):
                        deduped_notes.append(nline)
                        continue
                    nn = _mt.normalize(nline)
                    if nn and any(eb and (eb == nn or _mt.overlap(eb, nn) >= 0.85) for eb in existing_bodies):
                        continue
                    deduped_notes.append(nline)
                notes = deduped_notes
        if block is not None and self.scope_block:
            block = dataclasses.replace(block, scope=True)       # memory_scope.block
        if not notes:
            if self.scope_structured:
                block = dataclasses.replace(block, structured=True)
                return render_memory_bounded(block, lang, MAX_MEMORY_CHARS, data_note=True)
            return _bounded(render_memory(block, lang, data_note=True), MAX_MEMORY_CHARS)
        block = dataclasses.replace(block, notes=notes) if block is not None else MemoryBlock(notes=notes)
        limit = MAX_MEMORY_CHARS + self.notes.cfg.max_chars
        if self.scope_structured:
            block = dataclasses.replace(block, structured=True)
            return render_memory_bounded(block, lang, limit, data_note=True)
        # the notes have their own bound (session_notes.max_chars): the long-term part keeps MAX_MEMORY_CHARS
        return _bounded(render_memory(block, lang, data_note=True), limit)

    def _has_block(self, lang: str) -> bool:
        """A preloaded block with something in it (memory_scope.reminder)."""
        b = self._memory_block(lang)
        if b is None or not b:
            return False
        return not b.is_empty() if hasattr(b, "is_empty") else True

    def owner_memory_changed(self) -> None:
        """The owner edited this user's memory on the desk page: the session notes are off for the rest of this
        conversation (it goes on as V20 does), and the preloaded block / retrieval are read again."""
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
        self._bump_prompt_rev()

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
        old_uid = self.user_id
        self.user_id = uid
        self._answered.clear()               # (what one user answered is nothing the next one is told)
        if self.agent_host is not None:
            # I6 + N5: return any undelivered agent results for old_uid, wipe old_uid permissions and notifications
            # from this socket before binding the new user_id so nothing leaks across owners.
            self._drain_agent_notifications_to_host(old_uid, drop_local=True)
            self.permissions.clear()
            self.notifications.drop(lambda n: n.kind == "permission", reason="user_switched")
            self.agent_host.detach(old_uid, self)
            self.agent_host.attach(uid, self)
            self._changed("permissions")
            if self.canvas_session is not None:
                self.canvas_session.reset()      # what was on the previous user's screen, what they asked for
                self._changed("canvas")          # the panel gets this user's boards (possibly none)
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
        self._bump_prompt_rev()
        self._ensure_preload(self.reply_language or "ja")
        return {"status": "ok", "user_id": uid}

    def set_reply_language(self, lang: str) -> None:
        """The reply language changed (session.update): load the memory block with that language's labels now,
        so the next request does not have to fall back to another language's block."""
        self.reply_language = lang
        self._check_external_memory_change(lang)
        self._bump_prompt_rev()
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
        self._bump_prompt_rev()
        if self._has_memory("preload"):
            for lang in langs:
                t = self._preloads.get(lang)
                if t is not None and not t.done():
                    t.cancel()
                try:
                    self._preloads[lang] = self._spawn_preload(lang, uid)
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

    def _drain_agent_notifications_to_host(self, owner_id: str, *, drop_local: bool = False) -> None:
        """Persist delivered state and requeue undelivered / presence-held agent task results back to AgentTaskHost."""
        if self.agent_host is None:
            return
        requeue: list[dict[str, Any]] = []
        to_drop: set[str] = set()
        for n in list(self.notifications._items.values()):
            if n.kind != "task_result" or not n.meta.get("is_agent_task"):
                continue
            tid = n.envelope.get("task_id")
            if n.state == "delivered":
                if hasattr(self.agent_host, "mark_task_announced"):
                    self.agent_host.mark_task_announced(owner_id, tid)
            elif n.state in ("queued", "waiting", "held"):
                requeue.append(
                    {
                        "kind": n.kind,
                        "task_id": tid,
                        "status": n.envelope.get("status") or "completed",
                        "payload": dict(n.envelope.get("payload") or {}),
                        "meta": {
                            k: v
                            for k, v in n.meta.items()
                            if k not in ("requeues", "waited", "wait_until", "max_age_s")
                        },
                    }
)
                to_drop.add(n.notification_id)
        if requeue and hasattr(self.agent_host, "requeue_unannounced"):
            self.agent_host.requeue_unannounced(owner_id, requeue)
        if drop_local and to_drop:
            self.notifications.drop(lambda x: x.notification_id in to_drop, reason="requeued_on_switch")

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
        for obj in (self.reason_triage, self.reason_solver, self.reason_escalator, self.askback_judge):
            if obj is not None and hasattr(obj, "aclose"):
                with contextlib.suppress(Exception):
                    await obj.aclose()
        if self.agent_host is not None:
            # I6: requeue any queued/waiting/held (e.g. PresenceGate) agent results before detaching so
            # WebSocket disconnects never lose unannounced long-task results.
            self._drain_agent_notifications_to_host(self.user_id)
            # Decoupled lifecycle: detach this conversation without cancelling active background-agent tasks.
            self.agent_host.detach(self.user_id, self)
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
        return self._compose_system_prompt(persona, lang_lines, clock, lang, self.memory_text)

    def peek_system_prompt(self, persona: str, lang_lines: list[str], clock: str | None, lang: str) -> str:
        """``compose_system_prompt`` from cached state only, for the controller's prefix prime: the memory block as
        it is cached now (no external-change check, no preload, no refresh), the session notes as they stand. It
        never writes harness, memory or notes state. It can differ from the next real compose (an external memory
        edit not noticed yet): a prime of it is then wasted, never wrong."""
        return self._compose_system_prompt(persona, lang_lines, clock, lang,
                                           lambda lg: self._render_memory_text(lg, self._peek_memory_block(lg)))

    def _compose_system_prompt(self, persona: str, lang_lines: list[str], clock: str | None, lang: str,
                               memory_text: Callable[[str], str | None]) -> str:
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
            parts.append(note)            # only while this session has client tools (internal architecture)
        mem = memory_text(lang)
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
                              answer_rules=self.cfg.answer_rules or None,
                              search_sensitivity=self.cfg.search_sensitivity)
        if self.reason_on():
            from alicization.harness.reason import with_rule
            rules = with_rule(rules)        # the think rule, only for a brain that is offered think
        if not self.cfg.notification_rules:
            rules = without_notification_rules(rules)
        if self.background_agents_on or self.client_agents_on:
            rules = rules + "\n" + ROUTING_L2_RULE
        if self.canvas_on:
            from alicization.harness.canvas.tools import CANVAS_RULES
            rules = rules + "\n" + CANVAS_RULES
        return rules

    def reason_on(self) -> bool:
        """``think`` is registered and the current brain takes it (controller.harness.reason)."""
        from alicization.harness.reason import THINK
        return self.reason_cfg is not None and self.reason_offered and self.registry.get(THINK) is not None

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
        """The system turn right before the user turn (``_reminder_core``), plus, with the canvas on, one line
        about what is on the user's screen. The controller asks for it once the user's words of the turn are
        known and before the reply is written, which is also when a short spoken canvas command acts."""
        out = self._reminder_core(lang, default, turn_id=turn_id, user_text=user_text)
        told = self._answered_line(lang, turn_id)
        if told:
            out = f"{out}\n{told}" if out else told
        cs = self.canvas_session
        if cs is None:
            return out
        try:
            line = cs.reminder(lang, turn_id, user_text)
        except Exception:  # noqa: BLE001 - the canvas must never cost the user a reply
            log.exception("canvas reminder failed")
            line = None
        return f"{out}\n{line}" if (out and line) else (line or out)

    def _reminder_core(self, lang: str, default: str | None, *, turn_id: str | None = None,
                       user_text: str | None = None) -> str | None:
        """The per-turn retrieved memories (if any), then the persona spec's reminder when a prompt provider has
        one (else ``default``, today's language reminder)."""
        self._check_external_memory_change(lang)
        lines = list(self._retrieved)
        refs = getattr(self, "_retrieved_refs", None) or []
        if self.retrieval_cfg.get("turn_bound") and turn_id is not None and self._retrieved_turn_id != turn_id:
            lines, refs = [], []                 # never bleed an earlier turn's retrieved hits onto this turn
        if self.retrieval_cfg.get("adaptive_gate") and user_text is not None:
            from alicization.harness.memory.gate import should_auto_retrieve
            if not should_auto_retrieve(user_text):
                lines, refs = [], []
        if self.notes is not None and refs and len(refs) == len(lines):
            bad = self.notes.invalid_refs()      # long-term items this conversation's notes say no longer hold
            if bad:
                lines = [x for x, r in zip(lines, refs) if tuple(r) not in bad]
        if self.notes is not None and self.notes.cfg.per_turn > 0 and (user_text or self._user_texts):
            # session_notes.per_turn: the notes most related to this turn, next to it (outside the prefix cache)
            q_note = user_text or self._user_texts[-1]
            lines += [x for x in self.notes.related(q_note, lang) if x not in lines]
        # v2.1 read-side date gloss: when the user uses relative date words ("这周六", "上周一", "来週の土曜日")
        # and v2.1 features are active, append one deterministic date-reference line so the model never miscounts days.
        date_gloss: str | None = None
        if user_text and self.memory is not None:
            st_obj = getattr(self.memory, "store", None)
            st_cfg = getattr(st_obj, "cfg", None)
            gloss_on = bool(
                self.retrieval_cfg.get("turn_bound")
                or self.scope_structured
                or (st_cfg is not None and (st_cfg.preload.show_weekday or st_cfg.consolidate.date_glosses))
)
            if gloss_on:
                from alicization.harness.memory import text as _mt
                date_gloss = _mt.format_reminder_date_gloss(user_text, self.now().date(), lang)
        # memory_scope.reminder: the rule goes next to the turn whenever this conversation carries memory
        rule = self.scope_reminder and bool(lines or self._has_block(lang))
        p = self.prompt_provider
        if p is not None and hasattr(p, "reminder") and default is not None:
            from alicization.brain.persona import MemoryBlock
            try:
                mb = MemoryBlock(retrieved=lines, address=self._memory_address(), structured=self.scope_structured)
                if self.scope_block or rule:
                    mb.scope, mb.scope_rule = self.scope_block, rule
                    if self.scope_referent:
                        mb.scope_referent = self.scope_referent
                if self.persona_profile != "full" and getattr(p, "supports_profiles", False):
                    rem_out = p.reminder(lang, mb, profile=self.persona_profile) or default
                else:
                    rem_out = p.reminder(lang, mb) or default
                return f"{rem_out}\n{date_gloss}" if date_gloss else rem_out
            except Exception:  # noqa: BLE001
                log.exception("prompt provider reminder failed; using the default reminder")
        if not lines and not rule:
            if date_gloss:
                return f"{default}\n{date_gloss}" if default else date_gloss
            return default
        from alicization.brain.persona import render_retrieved
        if self.scope_block or rule or self.scope_structured:
            from alicization.brain.persona import MemoryBlock
            src: Any = MemoryBlock(retrieved=lines, scope=self.scope_block, scope_rule=rule,
                                   scope_referent=self.scope_referent, structured=self.scope_structured)
        else:
            src = lines
        block = _bounded(render_retrieved(src, lang), int(self.retrieval_cfg["max_chars"]))
        out = block + ("\n" + default if default else "")
        return f"{out}\n{date_gloss}" if date_gloss else out

    # ------------------------------------------------------------------ memory: per-turn retrieval
    def _retrieval_on(self) -> bool:
        return bool(self.retrieval_cfg.get("enabled")) and self._has_memory("search")

    async def retrieve_for_turn(self, user_text: str, turn_id: str | None = None, *,
                                deadline_ms: float | None = None) -> None:
        """Zero-lag per-turn retrieval (``retrieval.turn_bound``): run right before a turn's model call once the
        current turn's transcript is available, gated by ``retrieval.adaptive_gate`` and bounded by ``deadline_ms`` /
        ``wait_ms`` / ``budget_ms`` (explicit ``wait_ms: 0`` never waits)."""
        if not self._retrieval_on() or not user_text or self.closed:
            return
        if self._retrieval_task is not None and not self._retrieval_task.done():
            self._retrieval_task.cancel()
        self._retrieval_seq += 1
        seq = self._retrieval_seq
        if self.retrieval_cfg.get("adaptive_gate"):
            from alicization.harness.memory.gate import should_auto_retrieve
            if not should_auto_retrieve(user_text):
                self._retrieved, self._retrieved_refs, self._retrieved_turn_id = [], [], turn_id
                self.last_retrieval = {"query": user_text, "status": "gated_skip", "n": 0, "ms": 0.0,
                                       **({"turn_id": turn_id} if turn_id is not None else {})}
                return
        n = max(1, int(self.retrieval_cfg["query_turns"]))
        recent = list(self._user_texts[-(n - 1):]) if n > 1 else []
        if not recent or recent[-1] != user_text:
            recent.append(user_text)
        query = "\n".join(recent[-n:])
        task = self.spawn(self._retrieve(query, self.user_id, turn_id=turn_id, seq=seq))
        self._retrieval_task = task
        if deadline_ms is not None:
            wait_ms = max(0.0, float(deadline_ms))
        elif "wait_ms" in (self.cfg.retrieval or {}) and (self.cfg.retrieval or {}).get("wait_ms") is not None:
            wait_ms = max(0.0, float(self.cfg.retrieval["wait_ms"]))
        else:
            raw_w = self.retrieval_cfg.get("wait_ms")
            wait_ms = max(0.0, float(raw_w)) if raw_w is not None and raw_w > 0 else float(self.retrieval_cfg.get("budget_ms") or 60.0)
        if wait_ms > 0:
            await asyncio.wait({task}, timeout=wait_ms / 1000.0)

    def prefetch_retrieval(self, user_text: str, turn_id: str | None = None) -> None:
        """A user transcript was committed: search memory for the recent user turns in the background. The
        result is used by the next request's reminder; it never holds a request back (see ``await_retrieval``)."""
        if not self._retrieval_on() or not user_text or self.closed:
            return
        if self.retrieval_cfg.get("adaptive_gate"):
            from alicization.harness.memory.gate import should_auto_retrieve
            if not should_auto_retrieve(user_text):
                if self._retrieval_task is not None and not self._retrieval_task.done():
                    self._retrieval_task.cancel()
                self._retrieval_seq += 1
                self._retrieved, self._retrieved_refs, self._retrieved_turn_id = [], [], turn_id
                self.last_retrieval = {"query": user_text, "status": "gated_skip", "n": 0, "ms": 0.0,
                                       **({"turn_id": turn_id} if turn_id is not None else {})}
                return
        self._user_texts.append(user_text)
        self._user_text_ids.append(turn_id)
        n = max(1, int(self.retrieval_cfg["query_turns"]))
        self._user_texts = self._user_texts[-n:]
        self._user_text_ids = self._user_text_ids[-n:]
        if self.retrieval_cfg.get("turn_bound") and turn_id is not None and self._retrieved_turn_id == turn_id:
            return                                # retrieve_for_turn already handled this exact turn
        query = "\n".join(self._user_texts)
        if self._retrieval_task is not None and not self._retrieval_task.done():
            self._retrieval_task.cancel()
        self._retrieval_seq += 1
        seq = self._retrieval_seq
        try:
            self._retrieval_task = self.spawn(self._retrieve(query, self.user_id, turn_id=turn_id, seq=seq))
        except RuntimeError:
            pass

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
        """The tools to offer. ``think`` (controller.harness.reason) only with ``reason=True``: the controller asks
        for it for a cascade brain with tools; every other caller (the audio brains' co-pilot) gets the list as
        before. This session's client tools (client_tools, internal architecture) come after the server's,
        for every caller and whatever ``reason`` is (never filtered by ``tools``)."""
        schemas = self.registry.schemas()
        if not (reason or self.reason_cfg is None):
            from alicization.harness.reason import THINK
            schemas = [t for t in schemas if t["function"]["name"] != THINK]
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
                      before_batch: Callable[[list[int], list[dict[str, Any]]], str | list[CallOutcome] | None] | None = None
) -> list[CallOutcome]:
        """Run one round of tool calls. Never raises (except cancellation).

        When ``cfg.tool_write_serial`` is False (default), all calls run concurrently via ``asyncio.gather`` (V26).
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
            return list(await asyncio.gather(*(one(i, c) for i, c in enumerate(calls))))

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
                outcomes.append(await one(i0, c0))
            else:
                outcomes.extend(await asyncio.gather(*(one(i, c) for i, c in batch)))
        return outcomes

    def make_context(self, *, turn_id: str, real_user_turn: bool, turn_started_at: float, user_text: str = "",
                     reply_language: str = "ja", response_id: str = "",
                     history: list[dict[str, Any]] | None = None, turn_text: str = "",
                     no_dedupe: bool = False, reply_text: str = "") -> ToolContext:
        return ToolContext(runtime=self, session_id=self.session_id, turn_id=turn_id, real_user_turn=real_user_turn,
                           turn_started_at=turn_started_at, now=self.now(), reply_language=reply_language,
                           user_text=user_text, response_id=response_id, history=list(history or []),
                           turn_text=turn_text, no_dedupe=no_dedupe, reply_text=reply_text)

    # ------------------------------------------------------------------ helpers for tools
    def notify(self, kind: str, task_id: str | None, status: str, payload: dict[str, Any],
               **meta: Any) -> Notification | None:
        """Queue a notification. A result of a task the user cancelled is not queued (None); a result of a task a
        newer request superseded is queued as ``held`` (stale_results)."""
        t = self.ledger.get(task_id) if task_id else None
        result = kind in RESULT_KINDS
        if t is not None and result and t.meta.get("dismissed"):
            return None
        is_auto_unknown = bool(t is not None and kind == "search_result" and t.meta.get("auto_unknown_search"))
        if is_auto_unknown:
            if status != "completed":
                return None
            if search_not_found(payload) and not self.auto_search_cfg.get("announce_not_found", True):
                return None
        assumed = self._assumed(t) if (result and not is_auto_unknown) else ""
        if assumed:                            # askback: searched with a provisional condition (harness/askback.py)
            payload = {**payload, "assumed": assumed}
        env = make_envelope(kind, task_id, status, payload, output_language=self.reply_language or None)
        if is_auto_unknown:
            hint = auto_unknown_instruction(payload, self.reply_language)
            meta.setdefault("auto_unknown_search", True)
        else:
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
        """askback.basis_note / condition_note: the note for a price search with a day the user gave (else "")."""
        if not self.askback_on:
            return ""
        from alicization.harness.askback import basis_note, condition_note
        return (basis_note(lang, self.askback_cfg["basis_note"], payload)
                or condition_note(lang, self.askback_cfg["condition_note"], payload))

    def _with_assumed_note(self, ins: str, lang: str | None, payload: dict[str, Any] | None = None) -> str:
        """The instruction of a provisional result: marked a going rate by the search model (basis guide,
        askback.basis_note) -> the spelled-out opening; marked exact -> round 2's note (told as the provisional
        condition's result); no mark -> ``askback.note``."""
        from alicization.harness.askback import ASSUMED_NOTE, assumed_note, basis_note
        guide = basis_note(lang, self.askback_cfg["basis_note"], payload) if payload else ""
        if guide:
            return ins + guide
        if payload and payload.get("basis") == "exact" and self.askback_cfg["basis_note"]:
            return ins + ASSUMED_NOTE[lang if lang in ASSUMED_NOTE else "ja"]
        return ins + assumed_note(lang, self.askback_cfg["note"])

    def _askback_supersede(self, task_id: str, here: int, turn_id: str | None = None) -> list[str]:
        """askback.supersede: ``task_id`` (a search) was started by user turn ``here``. Every provisional search of an
        earlier turn whose result has not been told (still running, or its result queued / waiting, or being
        announced right now - the barge-in that cut it settles it) is superseded: its result is held, never
        announced on its own nor merged into the newer one. Returns the superseded task ids."""
        t = self.ledger.get(task_id)
        if not (self.askback_on and self.askback_cfg["supersede"]) or t is None or t.kind != "search" or here < 0:
            return []
        sup = self.askback_supply_turns.get(turn_id or "")
        robust = self.askback_cfg["supersede_rule"] == "robust"
        if sup is not None and not (sup.get("supply") is True) and not robust:
            # the supply judge ran on this turn and did not say the condition was given (a follow-up question about
            # the result, another request): the provisional result is not superseded - V22's merge / late rules
            return []
        out = []
        for x in self.ledger.tasks():
            if (x.task_id == task_id or x.kind != "search" or not x.meta.get("assumed") or x.meta.get("dismissed")
                    or x.meta.get("assumed_superseded_by") or not -1 < turn_ordinal(x.meta.get("origin_turn")) < here):
                continue
            if robust and sup is not None and not (sup.get("supply") is True):
                # supersede_rule robust: no supply verdict (yet: a late one calls askback_supply_verdict; or never:
                # the judge failed) or it said no -> the two queries decide. The same thing asked again with another
                # day supersedes the provisional result; a question about the result does not (it is still told)
                from alicization.harness.askback import same_request_new_condition
                if not same_request_new_condition(str(x.meta.get("brain_query") or x.title),
                                                  str(x.meta.get("assumed") or ""), x.meta.get("askback_slot"), t.title):
                    continue
                self.ledger.update(x.task_id, assumed_superseded_how="query")
            notes = [n for n in self.notifications._items.values() if self._of_task(x.task_id)(n)]
            untold = (not x.done and not notes) or any(n.state in ("queued", "waiting", "speaking") for n in notes)
            if not untold:
                continue
            self.ledger.update(x.task_id, assumed_superseded_by=task_id, merged_into=None)
            self.notifications.hold(self._of_task(x.task_id), reason="assumed_superseded")
            out.append(x.task_id)
        return out

    def askback_supply_verdict(self, turn_id: str, v: Any) -> list[str]:
        """The supply judge's verdict for user turn ``turn_id`` has come (in time, late, or after its gate was closed:
        ``supersede_rule: robust`` never cancels it). It is kept for the searches the turn starts later, and with
        ``robust`` a 'yes' is applied now to every search the turn has already started (the brain searched by itself
        before the verdict; the repair gate re-issued the request): the provisional result is held and taken out of
        the newer search's announcement. Returns the superseded task ids."""
        rec = self.askback_supply_turns.setdefault(turn_id, {})
        rec.update(supply=bool(getattr(v, "supply", False)), condition=str(getattr(v, "condition", "") or ""))
        if getattr(v, "error", None):
            rec["error"] = True
        if not (rec["supply"] and self.askback_on and self.askback_cfg["supersede_rule"] == "robust"):
            return []
        here = turn_ordinal(turn_id)
        out: list[str] = []
        for x in self.ledger.tasks():
            if x.kind == "search" and x.meta.get("origin_turn") == turn_id and not x.meta.get("assumed_superseded_by"):
                out += self._askback_supersede(x.task_id, here, turn_id)
        return out

    def askback_judge_get(self) -> Any:
        """The askback judges (built on first use; None when no endpoint: then askback does nothing)."""
        if self.askback_judge is None:
            from alicization.harness.askback_judge import build_judge
            fallback = self.reason_cfg.llm if self.reason_cfg is not None else None
            if fallback is None and self.cfg.reason:
                from alicization.harness.llm import LLMConfig
                r = (self.cfg.reason or {}).get("llm")
                fallback = LLMConfig.from_dict(r) if r else None
            self.askback_judge = build_judge(self.askback_cfg, fallback) or False
        return self.askback_judge or None

    def askback_supply_task(self, now_turn: int) -> Any:
        """The provisional search the supply judge asks about for user turn ``now_turn``: the newest search with
        ``assumed`` of an earlier turn, not dismissed nor superseded, whose result is not told yet or was told at
        most ``window_s`` ago. None: no supply judge this turn."""
        if not (self.askback_on and self.askback_cfg["supply"]):
            return None
        win = float(self.askback_cfg["window_s"])
        now = self.clock()
        for t in reversed(self.ledger.tasks()):
            if (t.kind != "search" or not t.meta.get("assumed") or t.meta.get("dismissed")
                    or t.meta.get("assumed_superseded_by") or not -1 < turn_ordinal(t.meta.get("origin_turn")) < now_turn):
                continue
            notes = [n for n in self.notifications._items.values() if self._of_task(t.task_id)(n)]
            if not t.done or any(n.state in ("queued", "waiting", "speaking") for n in notes):
                return t
            told = [n.updated_at for n in notes if n.state in ("delivered", "undelivered")]
            if told and now - max(told) <= win:
                return t
            return None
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
        if (self.presence_gate.enabled and n.kind == "task_result" and n.meta.get("batch_id")
                and not n.meta.get("offer_for")):
            bid = n.meta.get("batch_id")
            sibs = [
                x for x in self.notifications._items.values()
                if x is not n and x.state == "queued" and x.kind == "task_result"
                and x.meta.get("batch_id") == bid and not x.meta.get("offer_for")
            ]
            sibs.sort(key=lambda x: x.created_at)
            return sibs[:MERGE_MAX]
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
        """R3 / R4: the reply to a real user turn settled. Every task started by an earlier turn and not judged yet
        is judged once, here (the first later turn the user really took):

        * a short cancellation (「不用查了」, ``cancel_phrases``) -> the task is stopped / its unannounced result
          withdrawn;
        * receipt not cut -> kept (announced as usual);
        * receipt cut + a short "also" (「顺便」「あと」) -> kept;
        * receipt cut + a short "instead" (「不是…是…」「それより」) or this turn started a task of the same kind, for
          ``supersede_kinds`` (``hold_superseded``) -> held: never announced on its own, kept on the panel;
        * anything else -> kept.

        A reply dropped before any audio that started nothing is not a turn the user took: nothing is judged.
        Returns {task_id: verdict}."""
        if not (spoke or launched):
            return {}
        if turn_id in self._presence_handled_turns:
            return {}
        sc = self.stale_cfg
        here = turn_ordinal(turn_id)
        cands = [t for t in self.ledger.tasks()
                 if t.meta.get("origin_turn") and t.meta.get("followup") is None
                 and -1 < turn_ordinal(t.meta["origin_turn"]) < here]
        if not cands:
            return {}
        from alicization.turn.followup import classify_followup
        label = classify_followup(text) if text else None
        cs = getattr(self, "canvas_session", None)
        if label == "cancel" and cs is not None and cs.took_words(turn_id, text):
            label = None                              # harness/canvas: said to the canvas, not about this work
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
        """``(StopIntent, via)`` for a user turn's text, or None. ``via``: ``detect_stop`` (a stop word at the start,
        turn/stop_intent.py: the single decision point) or ``followup`` (a short classify_followup ``cancel`` such
        as 「ニュースはもういいや」, taken as a bare stop: the same scope applies)."""
        from alicization.turn.stop_intent import StopIntent, detect_stop
        it = detect_stop(text or "")
        if it is not None:
            return it, "detect_stop"
        from alicization.turn.followup import classify_followup
        if text and classify_followup(text) == "cancel":
            return StopIntent("bare", "cancel_phrase"), "followup"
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

        Tasks of this turn are never touched (「停，查一下明天的天气」). Returns what the call changed (None when the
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
                   "prev_turn": prev_turn, "seen": set(), "at": self.clock(),
                   # 「别说了」 and nothing else: the voice is to stop. Work a background agent does (a page being
                   # made) goes on; a search whose result would only be read out is still withdrawn.
                   "speech_only": it.kind == "bare" and bool(getattr(it, "speech", False))}
            self._stops[turn_id] = rec
        cands = [t for t in self.ledger.tasks() if -1 < turn_ordinal(t.meta.get("origin_turn")) < here]
        if self.agent_host is not None:
            for ht in self.agent_host.owner_tasks(self.user_id):
                orig_sess = ht.meta.get("origin_session")
                if orig_sess and self.session_id and orig_sess != self.session_id:
                    cands.append(ht)  # started in an earlier WebSocket session
                elif -1 < turn_ordinal(ht.meta.get("origin_turn")) < here:
                    cands.append(ht)
        tasks, kept = self._apply_stop(rec, cands)
        if self.canvas_session is not None and not rec.get("speech_only"):
            tasks += self.canvas_session.stop_said(rec["prev_turn"])   # harness/canvas: a change that turn asked for and that waits
        if not (new or tasks or kept):
            return None
        return {"turn_id": turn_id, "phrase": rec["phrase"], "kind": rec["kind"], "rest": rec["rest"],
                "via": rec["via"], "prev_turn": rec["prev_turn"], "new": new, "tasks": tasks, "kept": kept,
                **({"speech_only": True} if rec.get("speech_only") else {})}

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
                mode = "never" if rec.get("speech_only") else sc["stop_agent"]
                if mode == "all":
                    reach = True
                elif (
                    mode == "previous_turn"
                    and rec["prev_turn"]
                    and t.meta.get("origin_turn") == rec["prev_turn"]
                    and (not t.meta.get("origin_session") or t.meta.get("origin_session") == self.session_id)
):
                    reach = True
                else:
                    if self._live(t):
                        kept.append({"task_id": t.task_id, "kind": t.kind,
                                     "reason": "speech_only" if rec.get("speech_only") else
                                     "stop_agent_never" if mode == "never" else "older_turn"})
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
                if self.ledger.get(t.task_id) is not None:
                    self.ledger.update(t.task_id, stopped_by_user=rec["turn_id"], cancel_reason="user_stop")
                elif self.agent_host is not None:
                    self.agent_host.update_task_meta(self.user_id, t.task_id, stopped_by_user=rec["turn_id"], cancel_reason="user_stop")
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
        is_host_task = False
        if t is None and self.agent_host is not None:
            t = self.agent_host.get_task(self.user_id, task_id)
            is_host_task = t is not None
        if t is None:
            return "none"
        if is_host_task:
            self.agent_host.update_task_meta(self.user_id, task_id, dismissed=by)
        else:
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
        if self.presence_gate.enabled and n.kind == "task_result" and n.meta.get("batch_id"):
            if earlier is None:
                earlier = self.merged_with(n)
            if earlier:
                return self._merged_agent_batch_item(n, earlier)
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
        is_auto_unknown = bool(n.meta.get("auto_unknown_search") or (t is not None and t.meta.get("auto_unknown_search")))
        if is_auto_unknown and n.kind == "search_result" and env.get("status") == "completed":
            ins = auto_unknown_instruction(env.get("payload"), env.get("output_language"))
        else:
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

    def _merged_agent_batch_item(self, n: Notification, siblings: list[Notification]) -> dict[str, Any]:
        """Coalesced multi-agent batch announcement: combine all completed tasks of the same batch into one envelope."""
        env = {k: v for k, v in n.envelope.items() if k != "instruction"}
        env["batch_results"] = [
            {
                "task_id": x.envelope.get("task_id", ""),
                "status": x.envelope.get("status", ""),
                "payload": x.envelope.get("payload") or {},
            }
            for x in siblings
        ]
        lang = n.envelope.get("output_language") or self.reply_language
        instr = {
            "zh": "这是同一批后台任务的结果，请用口语简洁、有条理地一并汇报核心结论，不要逐字念代码或冗长日志。",
            "ja": "同じバッチのバックグラウンド作業の結果です。重要な結論をまとめて簡潔に口語で伝えてください。",
            "en": "These are the results from the same batch of background tasks. Briefly summarize the key conclusions together in spoken language.",
        }
        env["instruction"] = instr.get(lang, instr["zh"])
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
        """The history copy of a search result's announcement carries the instruction round 2 had: the notes of
        ``askback.note`` (n2 / n3), ``condition_note`` and ``basis_note`` (the spelled-out opening words) only govern
        the announcing turn. A provisional result keeps round 2's note; any other result gets the plain instruction
        back, so that the brain's later requests are V22's byte for byte when nothing was provisional."""
        from alicization.harness.askback import ASSUMED_NOTE, assumed_note
        from alicization.harness.notifications import _parsed_envelope
        env = _parsed_envelope(item)
        ins = env.get("instruction") if env is not None else None
        payload = env.get("payload") if env is not None else None
        if not ins or not isinstance(payload, dict) or env.get("kind") != "search_result":
            return item
        lang = env.get("output_language")
        if payload.get("assumed"):
            base = ASSUMED_NOTE[lang if lang in ASSUMED_NOTE else "ja"]
            for note in (self._with_assumed_note("", lang, payload), assumed_note(lang, self.askback_cfg["note"])):
                if note and note != base and ins.endswith(note):
                    return {**item, "envelope": envelope_text({**env, "instruction": ins[:-len(note)] + base})}
            return item
        note = self._condition_note(lang, payload)
        if note and ins.endswith(note):
            return {**item, "envelope": envelope_text({**env, "instruction": ins[:-len(note)]})}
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

    def panel_tasks(self) -> dict[str, Any]:
        """Task snapshot for the web/desktop panel (merges AgentTaskHost tasks when attached)."""
        if self.agent_host is None:
            return self.ledger.snapshot()
        host_tasks = self.agent_host.ledger_tasks_for_panel(self.user_id)
        local_tasks = [t.to_dict() for t in reversed(self.ledger.tasks()) if t.kind != "agent"]
        merged = sorted(host_tasks + local_tasks, key=lambda x: float(x.get("created_at") or 0.0), reverse=True)
        return {"tasks": merged}

    def on_host_notification(
        self,
        *,
        kind: str,
        task_id: str | None,
        status: str,
        payload: dict[str, Any],
        meta: dict[str, Any],
) -> Notification | None:
        """Deliver an AgentTaskHost result or permission notification into this conversation's queue."""
        summary_limit = 1500 if kind == "task_result" else None
        env = make_envelope(
            kind,
            task_id,
            status,
            payload,
            output_language=self.reply_language or None,
            summary_max_chars=summary_limit,
)
        hint = instruction_for(
            kind,
            status,
            payload,
            self.reply_language,
            not_found=bool(self.stale_cfg["not_found_instruction"]),
            knowledge=self.stale_cfg["not_found_knowledge"],
)
        if hint:
            env["instruction"] = hint
        m = dict(meta or {})
        if self.canvas_session is not None and kind == "task_result":
            self.canvas_session.task_ended(m.get("canvas_id"))     # the result is what is said now
        if self.presence_gate.enabled and kind == "task_result" and m.get("is_agent_task"):
            m["max_age_s"] = self.presence_gate.cfg["ttl_s"]
            n = self.notifications.push(env, **m)
            batch_id = str(m.get("batch_id") or task_id or n.notification_id)
            elapsed = float(m.get("task_elapsed_s") or 0.0)
            sibs = self.agent_host.active_batch_count(self.user_id, batch_id) if self.agent_host is not None else 0
            batch = self.presence_gate.register_completion(n.notification_id, batch_id, elapsed, sibs)
            if batch.state != "released":
                self.notifications.hold(lambda x, _id=n.notification_id: x.notification_id == _id, reason="presence_gate")
            else:
                for nid in batch.notification_ids:
                    self.notifications.release(nid)
            return n
        return self.notifications.push(env, **m)

    def on_host_canvas(self, canvas_id: str) -> None:
        """A canvas board of this user changed (AgentTaskHost): the panel gets a fresh ``canvas.boards``."""
        if self.canvas_on:
            b = self.agent_host.canvas_board(self.user_id, canvas_id)
            if b is not None and b.status in ("completed", "failed", "cancelled"):
                self.canvas_session.task_ended(canvas_id)          # also a stop that announces nothing
            self._changed("canvas")

    def on_host_canvas_draft(self, canvas_id: str, draft: dict[str, Any]) -> None:
        """A page of this user's canvas as far as it is written (the built-in page builder): for the panel."""
        if self.canvas_on:
            self.canvas_session.on_draft(canvas_id, draft)

    def on_host_canvas_writes(self, canvas_id: str, files: list[str]) -> None:
        """Which pages the change that is being carried out brings: for a screen that follows it there."""
        if self.canvas_on:
            self.canvas_session.on_writes(canvas_id, files)

    def on_canvas_state(self, raw: Any) -> None:
        """``canvas.state`` from the browser: what the user sees, for the next turn's reminder."""
        if self.canvas_session is not None:
            self.canvas_session.on_state(raw)

    def on_canvas_action(self, raw: Any) -> dict[str, Any] | None:
        """``canvas.action`` from the panel's own buttons."""
        return self.canvas_session.on_action(raw) if self.canvas_session is not None else None

    def canvas_boards(self) -> dict[str, Any]:
        """``canvas.boards``: this user's most recent canvases, newest first (what the browser may know)."""
        if not self.canvas_on:
            return {"boards": []}
        return {"boards": [b.public() for b in self.agent_host.canvas_boards(self.user_id)[:CANVAS_PANEL_MAX]]}

    def canvas_themes(self) -> dict[str, Any] | None:
        """``canvas.themes``: the palettes pages can be shown in, and the one they come in (None when the canvas is
        off, has no theme, or has a stylesheet of the deployment's own)."""
        hub = getattr(self.agent_host, "canvas", None) if self.canvas_on else None
        theme = getattr(hub, "theme", None)
        return theme.registry() if theme is not None else None

    def on_host_permission(self, hp: Any) -> None:
        """Mirror an AgentTaskHost pending permission into this conversation using runtime monotonic clock."""
        self.permissions[hp.request_id] = PendingPermission(
            hp.request_id,
            hp.task_id,
            hp.backend,
            hp.session_id,
            hp.title,
            hp.important,
            self.clock(),
            hp.expires_at,
            dict(hp.details or {}),
)
        self._changed("permissions")

    def on_host_permission_resolved(self, request_id: str, reason: str) -> None:
        self._forget_permission(request_id, reason=reason)

    def on_host_permission_answered(self, request_id: str, decision: str, source: str) -> None:
        """A person's answer reached the agent (said before the request is forgotten here)."""
        self._note_answer(request_id, decision, source)

    def _note_answer(self, request_id: str, decision: str, source: str) -> None:
        """Keep an answer given on the panel: the reply model did not see the click. One given by voice is the
        reply model's own tool call, which it has the result of."""
        pp = self.permissions.get(request_id)
        if pp is None or source != "panel" or not self.background_agents_cfg["tell_panel_answers"]:
            return
        self._answered.pop(request_id, None)
        self._answered[request_id] = {"title": pp.title, "decision": decision, "at": self.clock(), "told": None}
        while len(self._answered) > PANEL_ANSWER_MAX:
            self._answered.pop(next(iter(self._answered)))

    def _panel_answers(self) -> dict[str, dict[str, Any]]:
        now = self.clock()
        for rid in [r for r, a in self._answered.items() if now - a["at"] > PANEL_ANSWER_S]:
            del self._answered[rid]
        return self._answered

    def _answered_line(self, lang: str, turn_id: str | None) -> str | None:
        """What the user answered on the panel, for the first user turn after it (asked again for that turn: the
        same line; a later turn: no longer). A turn the system begins carries no such line and uses none up."""
        if not turn_id:
            return None
        news = [a for a in self._panel_answers().values() if a["told"] in (None, turn_id)]
        if not news:
            return None
        from alicization.harness.backends import describe as _desc
        sentence, yes, no, sep = PANEL_ANSWER_LINE.get(lang) or PANEL_ANSWER_LINE["ja"]
        items = []
        for a in news:
            a["told"] = turn_id
            what = _desc.one_line(_desc.redact(a["title"] or ""))[:60]
            items.append(f"{yes if a['decision'] == 'allow' else no}「{what}」" if what else
                         (yes if a["decision"] == "allow" else no))
        return sentence.format(items=sep.join(items))

    async def stop_task(self, task_id: str, source: str) -> dict[str, Any]:
        t = self.ledger.get(task_id)
        if t is None and self.agent_host is not None:
            r = await self.agent_host.stop_task(self.user_id, task_id, source)
            tid = r.get("task_id") or task_id        # (a canvas named by its id: the task the host took it for)
            if r.get("status") in ("already_finished", "dismissed") and (
                self.stale_cfg["explicit_cancel"] or self.presence_gate.enabled
):
                dropped = self.notifications.drop(
                    lambda n: n.envelope.get("task_id") == tid and n.kind in RESULT_KINDS, reason="dismissed"
)
                if dropped:
                    if hasattr(self.agent_host, "mark_task_announced"):
                        self.agent_host.mark_task_announced(self.user_id, tid)
                    r = {**r, "status": "dismissed"}
            return r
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
            done = self._panel_answers().get(request_id)
            if done is not None:
                return {"status": "already_answered", "request_id": request_id, "decision": done["decision"],
                        "answered_by": "panel",
                        "note": "the user answered this one on the page; nothing is left to do, do not ask again"}
            return {"status": "not_found", "request_id": request_id,
                    "pending": list(self.permissions) or None}
        if source == "voice":
            if ctx is None or not ctx.real_user_turn:
                return {"status": "rejected", "request_id": request_id,
                        "error": "a permission can only be answered in a real user turn"}
            if ctx.turn_started_at < pp.received_at:
                return {"status": "rejected", "request_id": request_id,
                        "error": "the user has not heard this request yet; ask first"}
            # the decision is the reply model's reading; where the transcript is known it has to say so too
            # (harness/consent.py: a complaint about being asked is not a yes)
            words = (ctx.user_text or ctx.turn_text or "").strip()
            if words and spoken_decision(words) != decision:
                return {"status": "rejected", "request_id": request_id,
                        "error": "the user did not say yes or no to this request just now; do not answer for "
                                 "them: ask in one short sentence and wait"}
        if self.agent_host is not None:
            owner_st = self.agent_host._owner(self.user_id)
            if request_id in owner_st.permissions:
                return await self.agent_host.resolve_permission(self.user_id, request_id, decision, source)
        if self.backend is None:
            return {"status": "error", "request_id": request_id, "error": "no background agent"}
        try:
            res = await self.backend.respond_permission(request_id, decision)
        except Exception as e:  # noqa: BLE001
            return {"status": "error", "request_id": request_id, "error": f"{type(e).__name__}: {e}"[:200]}
        status = _attr(res, "status", "delivered")
        if status == "delivered":
            self._note_answer(request_id, decision, source)
        if status == "delivered" and decision == "deny" and pp.task_id:
            # Some agents (codex-acp) abort the whole turn when a request is rejected; that abort is the user's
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
        if isinstance(note, dict):       # per backend: {claude: "...", codex: "..."}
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
                # the agent gave up the whole task because the user declined one operation (codex-acp's reject
                # option ends the turn): a cancellation with its reason, announced as "stopped as you declined"
                why = f"許可しなかったので中止: {denied}"
                self.ledger.update(tid, "cancelled", summary=why, detail=_attr(ev, "detail") or "",
                                   cancel_reason="permission_denied")
                self.notify("task_result", tid, "cancelled",
                            {"task": task.title, "reason": "permission_denied", "declined": denied,
                             "summary": "ユーザーが許可しなかったので、作業を止めた"})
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
    """The shared background agent for a server, or None. ``backend.factory`` (``"module:callable"``, called with
    ``backend.kwargs``) wins; otherwise ``backend.config`` (mapping or YAML/JSON path) or the built-in default
    goes to ``harness.backends.BackendRegistry`` and ``backend.name`` (or the default) is used. Returns
    ``(backend, closer)``; ``backend.enabled: false`` or no ``backend`` section -> ``(None, None)``."""
    hc = cfg if isinstance(cfg, HarnessConfig) else HarnessConfig.from_mapping(cfg)
    b = hc.backend
    if not b or b.get("enabled") is False:
        return None, None
    if b.get("factory"):
        obj = load_factory(b["factory"])(**dict(b.get("kwargs") or {}))
        return obj, getattr(obj, "close", None)
    from alicization.harness.backends import BackendRegistry   # the ACP package
    conf = b.get("config")
    reg = BackendRegistry.from_file(conf) if isinstance(conf, str) else BackendRegistry.from_config(conf)
    return reg.get(b.get("name")), reg.close


def build_agent_host(cfg: HarnessConfig | dict[str, Any] | None) -> tuple[Any, Any]:
    """Process-scoped ``AgentTaskHost`` when ``background_agents.enabled`` or ``client_agents.enabled`` is True.

    Returns ``(host, host.shutdown)`` or ``(None, None)`` when both are off.
    """
    hc = cfg if isinstance(cfg, HarnessConfig) else HarnessConfig.from_mapping(cfg)
    bg = background_agents_config(hc.background_agents)
    ca = client_agents_config(hc.client_agents)
    if not hc.enabled or not (bg["enabled"] or ca["enabled"]):
        return None, None
    from alicization.harness.agent_host import AgentTaskHost
    reg = None
    if bg["enabled"]:
        from alicization.harness.backends import BackendRegistry
        from alicization.harness.backends.acp import ASKING_MODES
        conf = bg.get("config")
        if conf is None and hc.backend and hc.backend.get("config"):
            conf = hc.backend.get("config")
        reg = BackendRegistry.from_file(conf) if isinstance(conf, str) else BackendRegistry.from_config(conf)
        from alicization.harness.backends.registry import config_options as _options
        per = bg.get("config_options") or {}
        if not isinstance(per, dict):
            raise ValueError("background_agents.config_options must map backend names to their options")
        for bname, raw in per.items():
            if bname not in reg.names():
                raise ValueError(f"background_agents.config_options names backend {bname!r}, which is not "
                                 f"configured (configured: {', '.join(reg.names()) or 'none'})")
            reg.get(bname).config_options.update(_options(raw, bname))
        if bg.get("strict_asking_mode") or bg.get("require_subscription"):
            for bname in reg.names():
                b = reg.get(bname)
                if bg.get("strict_asking_mode"):
                    if b.session_mode and b.session_mode not in ASKING_MODES:
                        raise ValueError(
                            f"background_agents.strict_asking_mode refuses backend {bname!r} with non-asking "
                            f"session_mode={b.session_mode!r} (allowed: {ASKING_MODES})"
)
                    b.strict_asking_mode = True
                if bg.get("require_subscription") and hasattr(b, "require_subscription"):
                    b.require_subscription = True
        if bg.get("default_backend"):
            dn = str(bg["default_backend"])
            if dn not in reg.names():
                raise ValueError(f"background_agents.default_backend {dn!r} not in {reg.names()}")
            reg.default_name = dn
    import os as _os
    raw_cwd = bg.get("default_cwd")
    eff_default_cwd: str | None = None
    if isinstance(raw_cwd, str) and raw_cwd.strip():
        eff_default_cwd = _os.path.abspath(raw_cwd.strip())
    elif hc.backend:
        cand = hc.backend.get("cwd")
        if isinstance(cand, str) and _os.path.isabs(cand):
            eff_default_cwd = cand
    eff_allowed_roots = [
        _os.path.abspath(r) for r in (bg.get("allowed_cwd_roots") or ()) if isinstance(r, str) and r.strip()
    ]
    hub = None
    from alicization.harness.canvas import canvas_config
    cv = canvas_config(hc.canvas)
    if cv["enabled"] and bg["enabled"]:
        from alicization.harness.canvas.hub import CanvasHub, store_clear_of
        root = cv["root"] or (_os.path.join(eff_default_cwd, "canvas") if eff_default_cwd else None)
        if not root:
            raise ValueError("controller.harness.canvas needs canvas.root or background_agents.default_cwd")
        root = _os.path.realpath(_os.path.abspath(root))
        if eff_allowed_roots and not any(
                _os.path.commonpath([root, _os.path.realpath(r)]) == _os.path.realpath(r) for r in eff_allowed_roots):
            raise ValueError(f"controller.harness.canvas.root {root!r} is outside background_agents.allowed_cwd_roots")
        sp = bg.get("state_path")
        store = cv["store"] or (_os.path.join(_os.path.dirname(_os.path.abspath(sp)), "canvas")
                                if sp and sp != ":memory:" else _os.path.join(root, ".store"))
        if not cv["store"] and not store_clear_of(store, root):
            store = _os.path.join(root, ".store")    # (the state file lies where the canvases are: a place of its own)
        libs_dir = None
        try:                       # the vendored chart libraries ship with the web client (web/vendor/canvas-libs)
            from alicization.serving.static import web_dir
            libs_dir = _os.path.join(str(web_dir()), "vendor", "canvas-libs")
        except Exception:  # noqa: BLE001 - no web client next to the package: pages simply get no library
            pass
        hub = CanvasHub(cv, root=root, store_dir=_os.path.abspath(store), state_path=sp, libs_dir=libs_dir)
        from alicization.harness.canvas import runner_ready
        if runner_ready(cv["runner"]):
            # the page builder inside this server: one more backend, which new canvases get unless an agent is named
            from alicization.harness.canvas.runner import CanvasRunnerBackend
            builder = CanvasRunnerBackend(cv["runner"], libs=sorted(hub.libs), max_pages=cv["max_pages"],
                                          theme=hub.theme)
            if bg["require_subscription"] and builder.is_api_key_billing():
                log.warning("controller.harness.canvas.runner calls its model with an API key, which "
                            "background_agents.require_subscription rules out: pages are made by the background "
                            "agents only")
            else:
                reg.register(builder)
        elif cv["runner"]["enabled"]:
            log.warning("controller.harness.canvas.runner is enabled but has no model endpoint (llm.base_url and "
                        "llm.model): pages are made by the background agents only")
    host = AgentTaskHost(
        reg,
        state_path=bg.get("state_path"),
        default_cwd=eff_default_cwd,
        allowed_cwd_roots=eff_allowed_roots or None,
        prompt_notes=bg.get("prompt_note") or (hc.backend.get("prompt_note") if hc.backend else None),
        require_subscription=bool(bg["require_subscription"]),
        announce_permissions=str(bg["announce_permissions"]),
        max_active_tasks=int(bg["max_active_tasks"]),
        canvas=hub,
)
    return host, host.shutdown
