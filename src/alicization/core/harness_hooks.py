"""Controller side of the agent harness: the hooks ``DuplexController`` calls when ``self.harness`` is set.

Kept out of controller.py so the non-harness code paths stay as they were: every call site in the controller is
guarded by ``if self.harness is not None`` and lands here. What lives here (internal architecture):

* the tool loop of one reply: offer tools and typed history, take the round's tool calls, run them through the
  runtime, continue the same response (same audio handle, same TTS pump) with a text-only ``respond``;
* injected announcements: the floor-is-free predicate, a synthetic turn (``n<k>``) that calls ``respond`` with no
  audio, no tools and the notification envelope as the last item, and the delivered / undelivered bookkeeping
  (delivered only on the browser's final playback ack that says the announcement played to its end);
* panel state pushed to the client and the client's stop / allow / deny actions;
* client tools (``controller.harness.client_tools``, internal architecture): the session's declaration from
  ``session.update.client_tools``, ``client_tool.call`` / ``client_tool.cancel`` out through ``_emit`` and
  ``client_tool.result`` back.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import deque
from datetime import datetime
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from alicization.asr.retry import unclear_history
from alicization.core.session import ClauseRecord, HistoryItem, ResponseRecord
from alicization.understand.client import RespondResult

if TYPE_CHECKING:
    from alicization.harness.notifications import Notification
    from alicization.harness.runtime import Continuation, HarnessRuntime

log = logging.getLogger("controller.harness")

STOPPED_NOTE = ("The user said stop, and these tasks were stopped: they are not running and will bring no result. Do "
                "not say they are in progress. If the user wants one of them after all, start it again.")
TOOL_CALL_LOST_NOTE = ("The tool call at the end of your last reply was cut off before it was complete, so it did not run "
                       "and nothing was started. Do not say the work has started or is in progress. If the user still "
                       "wants it, call the tool again and keep its arguments short.")

# Tools whose successful result needs no spoken follow-up once the reply has said a full sentence.
QUIET_TOOLS = frozenset({"memory_save", "memory_forget", "respond_permission"})
SENTENCE_END = frozenset("。．.！!？?…♪")

PANEL_EVENTS = {"tasks": "harness.tasks", "permissions": "harness.permissions", "notifications": "harness.notifications"}


class HarnessHooks:
    """Mixin for ``DuplexController``; uses its attributes (session, cfg, clock, states, ``_emit`` ...)."""

    harness: HarnessRuntime | None = None   # class default: instances built without __init__ (tests) are off
    _harness_play_end: float = float("-inf")

    # ------------------------------------------------------------------ setup / teardown
    def _harness_init(self) -> None:
        h = self.harness
        assert h is not None
        self._last_input_at = 0.0
        self._harness_task: asyncio.Task[None] | None = None
        self._harness_dirty: set[str] = set()
        self._harness_flush: asyncio.Task[None] | None = None
        self._harness_deferred: dict[str, list[HistoryItem]] = {}   # replies waiting for their turn's transcript
        self._harness_pending_unknown: dict[str, dict[str, Any]] = {}  # unknown replies waiting for user transcript
        self._harness_play_end = float("-inf")      # when the last reply with audio settled (announce_gap_ms)
        h.reply_language = self.cfg.reply_language or "ja"
        self.session.on_settle = self._harness_on_settle
        self.session.on_commit = self._harness_on_commit
        h.add_listener(self._harness_changed)
        if h.client_tools is not None:
            h.client_tools.attach(send=self._client_tool_send, log=self.session.log, cancel=self._client_tool_cancel)

    async def harness_start(self) -> None:
        """Start the announcement loop and send the first panel snapshots (call after session.created)."""
        h = self.harness
        if h is None or self._harness_task is not None:
            return
        await h.start(self.session.session_id)
        self._harness_task = asyncio.create_task(self._harness_loop())
        for kind in PANEL_EVENTS:
            await self._harness_push(kind)
        if getattr(h, "canvas_on", False):
            # core/canvas_hooks.py (the boards go out once it is known whose conversation this is)
            self._canvas_attach()

    async def _harness_close(self) -> None:
        for t in (self._harness_task, self._harness_flush):
            if t is not None:
                t.cancel()
        self._harness_flush_deferred()
        with contextlib.suppress(Exception):
            await self.harness.close()

    # ------------------------------------------------------------------ panel state
    def _harness_changed(self, kind: str) -> None:
        self._harness_dirty.add(kind)
        if self._harness_flush is None or self._harness_flush.done():
            try:
                self._harness_flush = asyncio.get_running_loop().create_task(self._harness_flush_dirty())
            except RuntimeError:     # no loop (construction in sync code); the next change flushes
                pass

    async def _harness_flush_dirty(self) -> None:
        await asyncio.sleep(0)       # coalesce a burst of changes into one event per panel
        while self._harness_dirty and not self.closed:
            # (the canvas boards before a view of them: the panel drops a view of a page it has not heard of)
            kind = "canvas" if "canvas" in self._harness_dirty else next(iter(self._harness_dirty))
            self._harness_dirty.discard(kind)
            await self._harness_push(kind)

    async def _harness_push(self, kind: str) -> None:
        h = self.harness
        if h is None or self.closed:
            return
        if kind == "tasks":
            await self._emit("harness.tasks", **h.panel_tasks())
        elif kind == "permissions":
            await self._emit("harness.permissions", **h.snapshot_permissions())
        elif kind == "notifications":
            await self._emit("harness.notifications", **h.notifications.snapshot())
        elif kind == "canvas":
            await self._canvas_push()               # core/canvas_hooks.py
        elif kind == "canvas_view":
            await self._canvas_push_views()
        elif kind == "canvas_draft":
            await self._canvas_push_drafts()

    # ------------------------------------------------------------------ client actions (web panel)
    async def on_task_stop(self, task_id: str) -> dict[str, Any]:
        if self.harness is None:
            await self._emit("error", code="harness_disabled", message="task.stop needs the harness")
            return {"status": "disabled"}
        pg = getattr(self.harness, "presence_gate", None)
        if pg is not None:
            pg.mark_user_active()
        r = await self.harness.stop_task(task_id, source="panel")
        await self._emit("harness.action", action="task.stop", **r)
        return r

    async def on_permission_respond(self, request_id: str, decision: str) -> dict[str, Any]:
        if self.harness is None:
            await self._emit("error", code="harness_disabled", message="permission.respond needs the harness")
            return {"status": "disabled"}
        pg = getattr(self.harness, "presence_gate", None)
        if pg is not None:
            pg.mark_user_active()
        r = await self.harness.resolve_permission(request_id, decision, source="panel")
        await self._emit("harness.action", action="permission.respond", **r)
        return r

    # ------------------------------------------------------------------ client tools (the desktop app)
    def client_tools_capabilities(self) -> dict[str, Any] | None:
        """The ``client_tools`` block of ``session.created`` (None when the feature is off on this server)."""
        ct = self.harness.client_tools if self.harness is not None else None
        return ct.capabilities() if ct is not None else None

    async def _client_tool_send(self, fields: dict[str, Any]) -> None:
        await self._emit("client_tool.call", **fields)

    async def _client_tool_cancel(self, fields: dict[str, Any]) -> None:
        await self._emit("client_tool.cancel", **fields)

    async def on_client_tools(self, raw: Any) -> dict[str, Any]:
        """``session.update.client_tools``. Feature off: one ``error {code: client_tools_disabled}`` per session, then
        ignored. A declaration that breaks the contract: ``error {code: bad_client_tools}``, the session's tools stay
        as they were. Returns ``{status: ok | error | disabled, names?}``."""
        ct = self.harness.client_tools if self.harness is not None else None
        if ct is None:
            self.session.log("client_tools.ignored", reason="disabled")
            if not getattr(self, "_client_tools_disabled_sent", False):
                self._client_tools_disabled_sent = True
                await self._emit("error", code="client_tools_disabled",
                                 message="this server does not run client tools (no client_tools feature)")
            return {"status": "disabled"}
        from alicization.serving.protocol import ClientToolsError
        try:
            names = ct.declare(raw)
        except ClientToolsError as e:
            await self._emit("error", code="bad_client_tools", message=str(e))
            return {"status": "error"}
        return {"status": "ok", "names": names}

    def on_client_tool_result(self, call_id: str, status: str, data: dict[str, Any] | None,
                              error: str | None) -> str:
        """``client_tool.result`` -> the waiting call (``resolved``), or logged and ignored (``late`` / ``unknown``;
        also ``disabled`` when this server has no client tools)."""
        ct = self.harness.client_tools if self.harness is not None else None
        if ct is None:
            self.session.log("client_tool.result", call_id=call_id, source="client", status=status, ignored=True,
                             reason="disabled")
            return "disabled"
        return ct.on_result(call_id, status, data, error)

    def on_session_user(self, user_id: Any) -> dict[str, Any] | None:
        """``session.update.user_id`` -> the memory user of this conversation (None when the harness is off:
        the field is then ignored, as by servers that predate it)."""
        if self.harness is None:
            return None
        r = self.harness.set_user(user_id)
        self.session.log("harness.user", status=r.get("status"), user_id=r.get("user_id"))
        if getattr(self.harness, "canvas_on", False):
            self._canvas_user_said()                # core/canvas_hooks.py: this user's boards, if any
        return r

    # ------------------------------------------------------------------ desktop client agents (client_agent.*)
    def client_agents_capabilities(self) -> dict[str, Any] | None:
        h = self.harness
        if h is None or not h.client_agents_on:
            return None
        from alicization.serving.protocol import CLIENT_AGENTS_VERSION
        return {"version": CLIENT_AGENTS_VERSION, "max_backends": int(h.client_agents_cfg["max_backends"])}

    async def _client_agent_send(self, fields: dict[str, Any]) -> None:
        await self._emit("client_agent.command", **fields)

    async def on_client_agent_hello(
        self,
        device_id: str,
        backends: list[dict[str, Any]],
        *,
        active_sessions: list[dict[str, Any]] | None = None,
        last_event_seq: int | None = None,
        boot_id: str | None = None,
) -> dict[str, Any]:
        h = self.harness
        if h is None or not h.client_agents_on or h.agent_host is None:
            self.session.log("client_agents.ignored", reason="disabled")
            if not getattr(self, "_client_agents_disabled_sent", False):
                self._client_agents_disabled_sent = True
                await self._emit("error", code="client_agents_disabled",
                                 message="this server does not run client agents (no client_agents feature)")
            return {"status": "disabled"}
        from alicization.harness.backends.remote_client import RemoteClientAcpBackend
        owner = h.user_id
        host = h.agent_host
        st = host._owner(owner)
        max_b = int(h.client_agents_cfg["max_backends"])
        tmo = float(h.client_agents_cfg["command_timeout_s"])
        registered: list[str] = []
        # N4: Detect boot_id change across ALL existing backends of this device (including omitted ones)
        # BEFORE iterating, so stale seq watermarks and old-boot permissions never pollute the new boot.
        boot_changed = False
        if boot_id:
            for existing_rb in list(st.remote_backends.values()):
                if (
                    isinstance(existing_rb, RemoteClientAcpBackend)
                    and existing_rb.device_id == device_id
                    and existing_rb.boot_id
                    and existing_rb.boot_id != boot_id
):
                    boot_changed = True
                    break
            if boot_changed:
                for existing_rb in list(st.remote_backends.values()):
                    if isinstance(existing_rb, RemoteClientAcpBackend) and existing_rb.device_id == device_id:
                        existing_rb.reset_seq_for_new_boot(boot_id)
                host.withdraw_device_permissions(owner, device_id, reason="boot_changed")
        for b in backends[:max_b]:
            if not isinstance(b, dict) or not b.get("available"):
                continue
            name = str(b.get("name") or "").strip()
            if not name:
                continue
            existing = st.remote_backends.get(name)
            if isinstance(existing, RemoteClientAcpBackend) and existing.device_id == device_id:
                if boot_id and not existing.boot_id:
                    existing.boot_id = boot_id
                existing.rebind_sender(self._client_agent_send)
                if b.get("workspaces") is not None:
                    existing.workspaces = list(b.get("workspaces") or [])
                if b.get("auth_kind") is not None:
                    existing._auth_kind = str(b.get("auth_kind"))
            else:
                rb = RemoteClientAcpBackend(
                    name,
                    device_id=device_id,
                    send_command=self._client_agent_send,
                    boot_id=boot_id,
                    auth_kind=str(b["auth_kind"]) if b.get("auth_kind") else None,
                    workspaces=list(b.get("workspaces") or []),
                    command_timeout_s=tmo,
)
                host.register_remote_backend(owner, rb, is_default=(len(registered) == 0))
            registered.append(name)
        for name, rb in list(st.remote_backends.items()):
            if isinstance(rb, RemoteClientAcpBackend) and rb.device_id == device_id and name not in registered:
                rb.mark_disconnected()
        live_pairs: set[tuple[str, str]] = {
            (str(s.get("backend") or ""), str(s.get("session_id") or ""))
            for s in (active_sessions or [])
            if isinstance(s, dict) and s.get("backend") and s.get("session_id") and s.get("state") != "closed"
        }
        lost = host.reconcile_remote_sessions(owner, device_id, live_pairs, boot_changed=boot_changed)
        acked_seq = max(
            (
                rb.last_seq
                for rb in st.remote_backends.values()
                if isinstance(rb, RemoteClientAcpBackend)
                and rb.device_id == device_id
                and (not boot_id or rb.boot_id == boot_id)
),
            default=0,
)
        await self._emit(
            "client_agent.hello_ack",
            device_id=device_id,
            acked_seq=acked_seq,
            backends=registered,
            boot_id=boot_id,
)
        self.session.log("client_agents.hello", device_id=device_id, boot_id=boot_id, boot_changed=boot_changed,
                         backends=registered, active_sessions=len(live_pairs), lost_tasks=lost,
                         acked_seq=acked_seq, client_last_seq=last_event_seq)
        return {"status": "ok", "backends": registered, "acked_seq": acked_seq, "lost_tasks": lost}

    def on_client_agent_receipt(self, receipt: dict[str, Any]) -> bool:
        h = self.harness
        if h is None or not h.client_agents_on or h.agent_host is None:
            return False
        st = h.agent_host._owner(h.user_id)
        bname = str(receipt.get("backend") or "")
        rb = st.remote_backends.get(bname)
        if rb is not None and hasattr(rb, "on_receipt"):
            return bool(rb.on_receipt(receipt))
        for cand in st.remote_backends.values():
            if hasattr(cand, "on_receipt") and cand.on_receipt(receipt):
                return True
        return False

    def on_client_agent_event(self, ev: dict[str, Any]) -> bool:
        h = self.harness
        if h is None or not h.client_agents_on or h.agent_host is None:
            return False
        st = h.agent_host._owner(h.user_id)
        bname = str(ev.get("backend") or "")
        rb = st.remote_backends.get(bname)
        if rb is not None and hasattr(rb, "on_event"):
            return bool(rb.on_event(ev))
        return False

    # ------------------------------------------------------------------ one response
    def _harness_begin(self, resp: ResponseRecord, injected: Notification | None,
                       presence_batch: Any = None) -> None:
        h = self.harness
        st: dict[str, Any] = {"t0": self.clock(), "round": 0, "mark": 0, "round_items": [], "preamble": False,
                              "office": getattr(self, "brain_office", True)}
        resp.harness = st
        if presence_batch is not None:
            resp.kind = "presence_ping"
            st["presence_batch_id"] = presence_batch.batch_id
            st["presence_count"] = len(presence_batch.notification_ids)
            pg = getattr(h, "presence_gate", None)
            if pg is not None:
                pg.mark_ping_started(presence_batch.batch_id, resp.response_id)
            return
        if injected is not None:
            resp.kind = "notification"
            st["notification_id"] = injected.notification_id
            # a result the user has moved on from says which request it answers (stale_results.late_preface).
            # The history keeps what the model was given, except that with stale_results.history_instruction: drop
            # its copy has no "instruction": that text governs the announcing turn only, and left in the history
            # every later turn reads it (NOT_FOUND's 「このターンでは調べ直せない」 kept the model from searching
            # again even after the user corrected the misheard name). With history_instruction: plain only a
            # not-found search result's copy changes: it gets the ordinary instruction instead of that text.
            # stale_results.merge_same_kind: unannounced results of earlier search requests ride along (one
            # announcement, the earlier ones in the envelope's "earlier"); they settle with this one
            merged = h.merged_with(injected)
            if merged:
                st["merged_ids"] = [x.notification_id for x in merged]
            st["notification_item"] = h.announcement_item(injected, getattr(self, "_last_turn_id", None), merged)
            resp.extra_items.append((0, HistoryItem("notification", "", resp.turn_id,
                                                    data={"envelope": h.history_item(
                                                        st["notification_item"])["envelope"]})))
            h.notifications.mark_speaking(injected.notification_id, resp.response_id)
            for x in merged:
                h.notifications.mark_speaking(x.notification_id, resp.response_id)
        else:
            self._harness_tell_stopped(before=resp.turn_id)      # (a stop whose reply never settled: told by now)
            st["base_items"] = self._office_items(st, self.session.items_for_model(
                exclude_turn=resp.turn_id, merge_user_turns=self.cfg.merge_user_turns,
                max_items=self.cfg.history_max_items))

    def _harness_created_fields(self, resp: ResponseRecord) -> dict[str, Any]:
        if resp.kind == "presence_ping":
            return {"injected": True, "presence_ping": True, "batch_id": resp.harness.get("presence_batch_id")}
        if resp.kind == "proactive":
            return {"injected": True, "proactive": True}
        if resp.kind != "notification":
            return {}
        n = self.harness.notifications.get(resp.harness["notification_id"])
        out = {"injected": True, "notification_id": resp.harness["notification_id"],
               "notification_kind": n.kind if n else None}
        if resp.harness.get("merged_ids"):
            out["merged_notification_ids"] = list(resp.harness["merged_ids"])    # stale_results.merge_same_kind
        return out

    def _harness_echo_guard(self, resp: ResponseRecord, cont: Continuation | None):
        """stale_results.echo_check / ask_back_check: the guard against an announced result that says its task's
        receipt again / asks back before the result (None: not an announcement of a result, or both options off)."""
        sc = self.harness.stale_cfg
        echo_on = sc.get("echo_check", "off") == "retry"
        ask_on = sc.get("ask_back_check", "off") == "retry"
        if cont is None or cont.kind != "notification" or resp.harness is None or not (echo_on or ask_on):
            return None
        from alicization.harness.echo_check import EchoGuard
        n = self.harness.notifications.get(resp.harness.get("notification_id"))
        if n is None or n.kind not in ("search_result", "task_result"):
            return None
        origin = n.meta.get("origin_turn")
        if n.meta.get("auto_unknown_search"):
            receipt = ""   # silent background search had no spoken search receipt; never treat "don't know" as one
        else:
            receipt = "".join(h.text for h in self.session.history
                              if origin and h.turn_id == origin and h.role == "assistant" and h.text)
        p = n.envelope.get("payload") or {}
        answer = None
        if ask_on and n.kind == "search_result" and n.envelope.get("status") == "completed" and isinstance(p, dict):
            answer = str(p.get("answer") or "").strip() or None
        g = EchoGuard(receipt if echo_on else None, answer)
        return g if g.active else None

    def _harness_number_guard(self, resp: ResponseRecord, cont: Continuation | None, lang: str):
        """stale_results.number_check: the clause guard of an announced search result that has numbers (None
        otherwise: other announcements, user turns, tool rounds, the option off)."""
        if (cont is None or cont.kind != "notification" or resp.harness is None
                or self.harness.stale_cfg.get("number_check", "off") != "retry"):
            return None
        from alicization.harness.number_check import (NumberGuard, envelope_allowed, envelope_answers,
                                                       parse_envelope)
        item = resp.harness.get("notification_item") or {}
        env = parse_envelope(item.get("envelope") or "")
        if env is None or env.get("kind") != "search_result" or env.get("status") != "completed":
            return None
        answers = envelope_answers(env)
        if not answers:
            return None
        allowed = envelope_allowed(env)
        t = self.harness.ledger.get(env.get("task_id") or "")
        if t is not None and t.meta.get("asked"):
            allowed.append(str(t.meta["asked"]))
        if self.cfg.timezone:
            from alicization.core.controller import time_line
            allowed.append(time_line(datetime.now(ZoneInfo(self.cfg.timezone)), lang, spoken=True))
        names = self.harness.stale_cfg.get("number_context", "off") == "on"
        if names:
            allowed += self._number_history_texts()
        g = NumberGuard(answers, allowed, names=names, dot=bool(self.harness.stale_cfg.get("number_decimal_forms")))
        return g if g.active else None

    def _number_history_texts(self, n: int = 20) -> list[str]:
        """stale_results.number_context: the texts of the last ``n`` history items (the user's words, her replies,
        earlier results' answers) whose numbers may be said again."""
        from alicization.harness.number_check import envelope_answers, parse_envelope
        out: list[str] = []
        for h in self.session.history[-n:]:
            if h.role in ("user", "assistant") and h.text:
                out.append(h.text)
                mt = getattr(h, "model_text", None)
                if mt and mt != h.text:
                    out.append(mt)
            elif h.role == "notification":
                env = parse_envelope(((h.data or {}).get("envelope")) or "")
                if env:
                    out += envelope_answers(env)
        return out

    def _harness_first_continuation(self, resp: ResponseRecord) -> Continuation | None:
        if resp.kind == "presence_ping":
            from alicization.harness.presence import ping_template
            from alicization.harness.runtime import Continuation
            lang = self.cfg.reply_language or "ja"
            line = ping_template(lang, int(resp.harness.get("presence_count") or 1))
            return Continuation(items=[], tools=None, round=0, kind="fixed", text=line)
        if resp.kind != "notification":
            return None
        from alicization.harness.runtime import Continuation
        items = self.session.items_for_model(exclude_turn=resp.turn_id, merge_user_turns=self.cfg.merge_user_turns,
                                             max_items=self.cfg.history_max_items)
        items = self._office_items(resp.harness, items)
        # an announcement never gets tools: a notification cannot authorise an action
        return Continuation(items=items + [resp.harness["notification_item"]], tools=None, round=0,
                            kind="notification")

    def _harness_presence_intercept(self, resp: ResponseRecord, text: str,
                                    lang: str) -> tuple[str, str, list[str]] | None:
        """Pre-LLM interception of user replies while a presence-check ping is active.

        Returns ``(intent, fixed_line, notification_ids)`` for affirm/defer/dismiss, or ``None`` for normal turns.
        """
        h = self.harness
        pg = getattr(h, "presence_gate", None) if h is not None else None
        if h is None or pg is None or not pg.enabled or resp.harness is None or resp.harness.get("presence_checked"):
            return None
        res = pg.handle_user_reply(text)
        if res is None:
            return None
        resp.harness["presence_checked"] = True
        intent, nids = res
        pg.mark_user_active()
        self.session.log("harness.presence_reply", turn_id=resp.turn_id, intent=intent, notification_ids=nids)
        from alicization.harness.presence import defer_template, dismiss_template
        if intent == "defer":
            h._presence_handled_turns.add(resp.turn_id)
            for nid in nids:
                h.notifications.set_hold_reason(nid, "presence_deferred")
            return ("defer", defer_template(lang), nids)
        if intent == "dismiss":
            h._presence_handled_turns.add(resp.turn_id)
            for nid in nids:
                dropped = h.notifications.drop(lambda x, _id=nid: x.notification_id == _id, reason="user_dismissed")
                if h.agent_host is not None and hasattr(h.agent_host, "mark_task_announced"):
                    for dn in dropped:
                        h.agent_host.mark_task_announced(h.user_id, dn.envelope.get("task_id"))
            return ("dismiss", dismiss_template(lang), nids)
        if intent == "affirm":
            h._presence_handled_turns.add(resp.turn_id)
            for nid in nids:
                h.notifications.release(nid)
            resp.harness["presence_affirm_nids"] = list(nids)
            return ("affirm", "", nids)
        # "other": park the batch quietly and let the LLM answer the user's new topic normally
        for nid in nids:
            h.notifications.set_hold_reason(nid, "presence_parked")
        return None

    def _harness_presence_affirm_continuation(self, resp: ResponseRecord) -> Continuation | None:
        """Convert an affirmed user turn directly into announcing the released agent batch (zero double reply)."""
        h = self.harness
        if h is None or resp.harness is None:
            return None
        nids = list(resp.harness.get("presence_affirm_nids") or [])
        n = next((h.notifications.get(nid) for nid in nids
                  if (h.notifications.get(nid) is not None and h.notifications.get(nid).state == "queued")), None)
        if n is None:
            n = h.next_ready()
        if n is None:
            return None
        st = resp.harness
        resp.kind = "notification"
        st["notification_id"] = n.notification_id
        merged = h.merged_with(n)
        if merged:
            st["merged_ids"] = [x.notification_id for x in merged]
        st["notification_item"] = h.announcement_item(n, getattr(self, "_last_turn_id", None), merged)
        resp.extra_items.append((0, HistoryItem("notification", "", resp.turn_id,
                                                data={"envelope": h.history_item(
                                                    st["notification_item"])["envelope"]})))
        h.notifications.mark_speaking(n.notification_id, resp.response_id)
        for x in merged:
            h.notifications.mark_speaking(x.notification_id, resp.response_id)
        return self._harness_first_continuation(resp)

    def _harness_respond_fields(self, resp: ResponseRecord, cont: Continuation | None) -> dict[str, Any]:
        if cont is not None:
            return {"tools": cont.tools, "items": cont.items}
        # a brain registered with ``tools: false`` (serving/brains.py) is never offered the harness tools
        if not getattr(self, "brain_tools", True):
            resp.harness["brain_no_tools"] = True
            return {"tools": None, "items": resp.harness["base_items"]}
        reason = self._harness_reason_offer(resp)
        if reason:
            resp.harness["reason"] = True      # think stays on offer in this reply's continuations
        tools = self.harness.tool_schemas(reason=reason)
        if not resp.harness.get("office", True):
            tools = [t for t in tools if t["function"]["name"] not in self._office_names()]
        return {"tools": tools or None, "items": resp.harness["base_items"]}

    def _harness_reason_offer(self, resp: ResponseRecord) -> bool:
        """``think`` (controller.harness.reason) for a user turn of a cascade brain with tools; never for an audio
        brain (its co-pilot keeps the V17 tool list) or an announcement."""
        h = self.harness
        return (h is not None and h.reason_cfg is not None and h.reason_on() and resp.kind == "user"
                and getattr(self, "brain_ab", None) is None and getattr(self, "brain_tools", True))

    # reason.triage (harness/reason/triage.py): the parallel "does this need think?" judgement
    def _harness_triage_gate(self, resp: ResponseRecord, cont: Continuation | None) -> Any:
        if cont is not None:
            return None
        sg = self._askback_supply_gate(resp)          # controller.harness.askback: the supply judge takes this turn
        if sg is not None:
            return sg
        from alicization.harness.reason.triage import gate_for
        return gate_for(self, resp)

    def _harness_triage_start(self, gate: Any, text: str) -> None:
        from alicization.harness.askback_judge import SupplyGate
        if isinstance(gate, SupplyGate):
            from alicization.turn.stop_intent import detect_stop
            it = detect_stop(text or "")
            gate.start(text, skip=it is not None and it.kind == "bare")
            return
        from alicization.harness.reason.triage import start_for
        start_for(self, gate, text)

    def _harness_triage_think(self, resp: ResponseRecord, gate: Any) -> None:
        """The triage took over: run think as if the brain had called it (receipt, solver, the brain continues).
        askback's supply gate: run web_search with the judge's new query instead (the condition was just given)."""
        from alicization.harness.askback_judge import SupplyGate
        if isinstance(gate, SupplyGate):
            resp.harness["calls"] = [gate.search_call()]
            resp.harness["askback_supply"] = True
            self.harness.askback_supply_turns.setdefault(resp.turn_id, {}).update(gate.triage.verdict.to_dict())
            self.gen_state = "streaming_text"
            return
        from alicization.harness.reason.triage import think_call
        resp.harness["calls"] = [think_call(gate, self.harness.reason_cfg.problem_arg)]
        resp.harness["triage_think"] = True
        self.gen_state = "streaming_text"

    def _harness_triage_close(self, resp: ResponseRecord, gate: Any) -> None:
        # session log only (not the history, not memory, no client event)
        rid, tid = resp.response_id, resp.turn_id
        from alicization.harness.askback_judge import SupplyGate
        if isinstance(gate, SupplyGate):
            def log(rec: dict[str, Any]) -> None:          # read at log time: a kept judge ends after the close
                v = gate.triage.verdict
                self.session.log("harness.askback_supply", response_id=rid, turn_id=tid,
                                 task_id=gate.triage.task.task_id, supply=v.to_dict() if v is not None else None,
                                 kept=gate.keep_judge, pending_chars=len(gate.pending),
                                 confirmed=bool(getattr(gate.triage, "confirmed", False)), **rec)
            gate.close(log)
            return
        gate.close(lambda rec: self.session.log("harness.reason_triage", response_id=rid, turn_id=tid, **rec))

    def _askback_supply_first(self, gate: Any) -> bool:
        """``askback.supply_first``: ``gate`` is the supply gate and it decides before the repair gate."""
        h = self.harness
        if h is None or not getattr(h, "askback_on", False) or not h.askback_cfg["supply_first"]:
            return False
        from alicization.harness.askback_judge import SupplyGate
        return isinstance(gate, SupplyGate)

    def _askback_supply_gate(self, resp: ResponseRecord) -> Any:
        """controller.harness.askback: a user turn of a cascade brain with tools while a provisional search is untold
        or was told within ``window_s`` -> a gate that holds the brain's first round for the supply judge (the user
        giving / changing that search's condition): yes -> web_search with the new query in place of the round."""
        h = self.harness
        if (h is None or not getattr(h, "askback_on", False) or resp.kind != "user" or resp.ab is not None
                or not getattr(self, "brain_tools", True) or resp.harness.get("askback_supply_used")):
            return None
        from alicization.harness.notifications import turn_ordinal
        task = h.askback_supply_task(turn_ordinal(resp.turn_id))
        if task is None:
            return None
        judge = h.askback_judge_get()
        if judge is None:
            return None
        resp.harness["askback_supply_used"] = True
        # this turn answers a provisional search: no slot judge on its own searches (a late supply verdict let the
        # brain search 「来月の三日」 itself and the slot judge then asked for the party size, voice dev b6-06)
        h.askback_supply_turns.setdefault(resp.turn_id, {"candidate": task.task_id})
        from alicization.harness.askback_judge import SupplyClassifier, SupplyGate
        cls = SupplyClassifier(judge, task, self.cfg.reply_language or "ja", h.now())
        tid = resp.turn_id
        cls.on_verdict = lambda v: h.askback_supply_verdict(tid, v)     # in time or late (supersede_rule robust)
        cls.keep_confirmed = h.askback_cfg["supply_confirm"] == "keep"
        gate = SupplyGate(cls, h.askback_cfg["supply_hold_ms"])
        gate.keep_judge = h.askback_cfg["supersede_rule"] == "robust"
        if h.askback_cfg["judge"]["supply_pending"]:
            from alicization.harness.reason.solver import split_unanswered
            gate.pending = split_unanswered(resp.harness.get("base_items"))[1]
        return gate

    async def _harness_say(self, resp: ResponseRecord, epoch: int, text: str,
                           *, done_event: Any = None) -> ClauseRecord | None:
        """A fixed line spoken as part of this reply (same response, same TTS pump), as if the model had said it."""
        q = self._clause_queue
        if (self.session.epoch != epoch or q is None
                or (resp.stop_v is not None and resp.stop_v != getattr(self, "_stop_version", 0))):
            if done_event is not None:
                done_event.set()
            return None
        c = ClauseRecord(index=len(resp.clauses), text=text, tokens=0, t_text=self.clock(), done_event=done_event)
        resp.clauses.append(c)
        resp.text_full += text
        if resp.first_clause_at is None:
            resp.first_clause_at = c.t_text
        await self._emit("response.text.delta", response_id=resp.response_id, epoch=epoch, text=text,
                         clause_index=c.index, tokens=0)
        if (self.session.epoch != epoch
                or (resp.stop_v is not None and resp.stop_v != getattr(self, "_stop_version", 0))):
            if done_event is not None:
                done_event.set()
            return None
        await q.put((c, True))
        return c

    @staticmethod
    def _office_names() -> frozenset[str]:
        from alicization.harness.builtin.office import OFFICE_TOOL_NAMES
        return OFFICE_TOOL_NAMES

    def _office_items(self, st: dict[str, Any], items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """A brain registered with ``office: false`` (a remote API) gets no session / mail excerpts: earlier
        office tool results in the history are withheld from its requests."""
        if st.get("office", True):
            return items
        from alicization.harness.builtin.office import withhold_office_results
        return withhold_office_results(items)

    def _harness_log_ignored(self, resp: ResponseRecord, st: dict[str, Any], calls: list[dict[str, Any]],
                             reason: str) -> None:
        h = getattr(self, "harness", None)
        if h is None or h.cfg.tool_dedupe != "name_args":
            return
        rnd = st.get("round", 0) + 1
        for c in calls:
            self._emit_soon("harness.tool_ignored", response_id=resp.response_id, round=rnd,
                            name=c.get("name"), call_id=c.get("id"), reason=reason)

    def _harness_note_cut_call(self, resp: ResponseRecord, result: RespondResult) -> None:
        """The token limit ended this reply inside a tool call (the worker says so in ``timing``): the call never ran.
        The history the model reads says so right after what it said, so that a later reply does not take the work
        for started."""
        if self.harness is None or result.tool_calls or result.cancelled or not (result.timing or {}).get("tool_call_cut"):
            return
        from alicization.harness.notifications import envelope_text
        self.session.log("harness.tool_call_cut", response_id=resp.response_id, turn_id=resp.turn_id)
        resp.extra_items.append((len(resp.clauses), HistoryItem("notification", "", resp.turn_id, data={
            "envelope": envelope_text({"kind": "tool_call_lost", "reason": "cut_off", "instruction": TOOL_CALL_LOST_NOTE})})))

    def _harness_tell_stopped(self, before: str | None = None) -> None:
        """A stop ended background work (``_harness_check_stop``): the history the model reads says which. Without
        it a later reply has only the receipt of the task to go by, and has told the user that a page stopped
        seconds before was still being made. The note is written once the reply to the stop is in the history
        (after it and its calls, never between them), at once when that reply was over before the stop was
        recognised, and at the latest before the next reply is written (``before``: the turn that reply answers)."""
        notes = self.__dict__.get("_harness_stop_notes") or {}
        over = self.__dict__.get("_harness_settled_turns") or ()
        h = self.harness
        for turn_id in [t for t in notes if t in over or (before is not None and t != before)]:
            ids = notes.pop(turn_id)
            if not ids or h is None:
                continue
            from alicization.harness.notifications import envelope_text
            titles = []
            for tid in ids:
                t = h.ledger.get(tid) or (h.agent_host.get_task(h.user_id, tid) if h.agent_host is not None else None)
                titles.append({"task_id": tid, "task": getattr(t, "title", "") or ""})
            item = HistoryItem("notification", "", turn_id, data={
                "envelope": envelope_text({"kind": "stopped_by_user", "tasks": titles, "instruction": STOPPED_NOTE})})
            item.revision = self.session.history_revision
            self.session._append(item)

    def _harness_take_calls(self, resp: ResponseRecord, cont: Continuation | None, result: RespondResult) -> bool:
        """True when this round ended in tool calls the controller should run."""
        if result.cancelled or result.error:
            return False
        calls = list(result.tool_calls or [])
        if not calls and cont is None:
            # harness/canvas: "I'll make that page" in words alone: the call is made in her place
            made = self._canvas_promised_call(resp, result)
            calls = [made] if made is not None else []
        if not calls:
            return False
        st = resp.harness
        if cont is None and st.get("brain_no_tools"):
            # no tools were offered (brain with tools: false); a call parsed from the text is never run
            st["ignored_calls"] = st.get("ignored_calls", 0) + len(calls)
            self._harness_log_ignored(resp, st, calls, "brain_no_tools")
            return False
        if cont is None and not st.get("office", True):
            # office tools were not offered to this brain; a call parsed from its text is never run
            keep = [c for c in calls if c.get("name") not in self._office_names()]
            dropped = [c for c in calls if c.get("name") in self._office_names()]
            st["ignored_calls"] = st.get("ignored_calls", 0) + len(dropped)
            if dropped:
                self._harness_log_ignored(resp, st, dropped, "office_withheld")
            if not keep:
                return False
            calls = keep
        if cont is not None:
            offered = {t["function"]["name"] for t in (cont.tools or [])}
            keep = [c for c in calls if c.get("name") in offered]
            if len(keep) < len(calls):
                # a call to a tool this round did not offer (no tools on the last round, or the tool whose result
                # the round already carries; a model may still write one as text): never run it
                dropped = [c for c in calls if c.get("name") not in offered]
                st["ignored_calls"] = st.get("ignored_calls", 0) + len(dropped)
                self._harness_log_ignored(resp, st, dropped, "not_offered")
                log.info("ignoring %d tool call(s) not offered in this round", len(dropped))
            if not keep:
                spoke = any(c.text for c in resp.clauses[st["mark"]:])
                if spoke or st.get("forced_text") or cont.kind != "tool":
                    return False
                # the round produced nothing but an ignored call: one more round with no tools forces an answer
                st["forced_text"] = True
                st["calls"] = []
                self.gen_state = "streaming_text"
                return True
            calls = keep
        st["calls"] = calls
        st["round_reasoning"] = str(getattr(result, "reasoning", "") or "")
        self.gen_state = "streaming_text"     # a tool-call-only reply sent no first_token
        return True

    def _recent_user_words(self, max_turns: int = 3) -> str:
        """What the user said since the last assistant reply (a request split into several turns by pauses
        included), as transcribed so far; for tools that pass the user's own words on (handoff)."""
        out: list[str] = []
        for h in reversed(self.session.history):
            if h.role == "assistant" and h.text:
                break
            if h.role == "user" and h.text and h.status not in ("pending", "unclear"):
                out.append(h.text)
                if len(out) >= max_turns:
                    break
        return " ".join(reversed(out))

    def _harness_turn_words(self, turn_id: str) -> str:
        """This user turn's own transcript (done), or "" (reason: the solver's question, impl3 H3)."""
        for h in self.session.history:
            if h.role == "user" and h.turn_id == turn_id and h.status == "done" and h.text:
                return h.text
        return ""

    def _harness_user_transcript_state(self, turn_id: str) -> tuple[str, str]:
        """Classify the current transcript state of a user turn in session history.

        Returns ``(state, text)`` where ``state`` is one of:
        - ``"done"``: non-empty final transcript available
        - ``"unclear"``: genuine unclear-speech outcome (placeholder text preserved)
        - ``"empty"``: ASR finished successfully with no recognized words
        - ``"failed"``: ASR worker explicitly failed
        - ``"pending"``: still in progress or never arrived
        """
        for h in self.session.history:
            if h.role == "user" and h.turn_id == turn_id:
                if h.status == "done" and h.text:
                    return "done", h.text
                if h.status == "unclear":
                    return "unclear", h.text or ""
                if h.status == "empty":
                    return "empty", ""
                if h.status == "failed":
                    return "failed", ""
        return "pending", ""

    def _continuation_user_text(self, turn_id: str, text: str) -> tuple[str, str]:
        state, latest = self._harness_user_transcript_state(turn_id)
        if state in ("unclear", "empty"):
            latest = latest or unclear_history(self.cfg.reply_language or "ja")
        return state, text or latest

    async def _harness_user_text(self, turn_id: str, timeout_s: float) -> str:
        deadline = self.clock() + timeout_s
        while True:
            state, text = self._harness_user_transcript_state(turn_id)
            if state == "done":
                return text
            if state in ("unclear", "empty", "failed"):
                return ""
            if self.clock() >= deadline:
                return ""
            await asyncio.sleep(0.05)

    async def _harness_tool_round(self, resp: ResponseRecord, epoch: int) -> Continuation | None:
        """Run the round's calls; return the continuation, or None when the reply is finished."""
        h = self.harness
        st = resp.harness
        calls = st.pop("calls")
        round_reasoning = str(st.pop("round_reasoning", "") or "")
        if not calls:
            # forced text round (see _harness_take_calls): same items, no tools
            if self.session.epoch != epoch:
                return None
            await self._emit("harness.forced_text", response_id=resp.response_id, round=st["round"])
            user_text = ""
            tr_state = "done"
            if resp.kind == "user":
                user_text = await self._harness_user_text(resp.turn_id, h.cfg.transcript_wait_s)
                tr_state, user_text = self._continuation_user_text(resp.turn_id, user_text)
            user_text = st.get("repair_user") or user_text      # controller.repair: the corrected request
            if (
                resp.kind == "user"
                and not user_text
                and tr_state in ("failed", "pending")
                and getattr(self.cfg, "benchmark_mode", False)
            ):
                await self._emit(
                    "error",
                    code="tool_continuation_missing_transcript",
                    message=f"user transcript {tr_state} before forced-text tool continuation",
                    reason=tr_state,
                    response_id=resp.response_id,
                    turn_id=resp.turn_id,
                    round=st["round"],
                )
            user = [{"type": "user", "text": user_text}] if user_text else []
            from alicization.harness.runtime import Continuation
            return Continuation(items=st["base_items"] + user + st["round_items"], tools=None, round=st["round"])
        mark = st["mark"]
        if (st.get("reason") and h.reason_cfg is not None and h.reason_cfg.receipt and not resp.text_full.strip()
                and any(c.get("name") == "think" for c in calls)):
            # think with not a word said: a fixed short line, so the user is not left in silence while it works
            from alicization.harness.reason import think_reply
            line = think_reply(self.cfg.reply_language or "ja", self._persona_line("think_reply",
                                                                                  self.cfg.reply_language or "ja"))
            await self._harness_say(resp, epoch, line)
            await self._emit("harness.reason_receipt", response_id=resp.response_id, round=st["round"] + 1, text=line)
        # (controller.resume.tools_on_resume: a resumed reply's round also carries the held text before its cut)
        round_text = st.pop("round_prefix", "") + "".join(c.text for c in resp.clauses[mark:])
        st["mark"] = len(resp.clauses)
        if round_text:
            st["preamble"] = True
        st["round"] += 1
        real = resp.kind == "user"
        dedupe_args = h.cfg.tool_dedupe == "name_args"
        prior_dup_idx: list[int] = []
        same_round_dup_of: dict[int, int] = {}
        fresh_idx: list[int] = list(range(len(calls)))
        fresh_keys: list[str] = []
        if dedupe_args:
            from alicization.harness.runtime import canonical_tool_key
            executed: set[str] = st.setdefault("executed_tool_keys", set())
            seen_round: dict[str, int] = {}
            fresh_idx = []
            for i, c in enumerate(calls):
                key = canonical_tool_key(c.get("name"), c.get("arguments"))
                if key in executed:
                    prior_dup_idx.append(i)
                elif key in seen_round:
                    same_round_dup_of[i] = seen_round[key]
                else:
                    seen_round[key] = i
                    fresh_idx.append(i)
                    fresh_keys.append(key)
        fresh_calls = [calls[i] for i in fresh_idx] if dedupe_args else calls
        all_dup = dedupe_args and not fresh_calls
        user_task = asyncio.create_task(self._harness_user_text(resp.turn_id, h.cfg.transcript_wait_s)) if real else None
        try:
            ctx = None
            fresh_outcomes: list[Any] = []
            round_ran = False
            if all_dup and self.session.epoch != epoch:
                return None
            if not all_dup:
                # controller.tools (core/tool_gate.py): the round waits for the pause guard; off = ("run", "off") at once
                verdict, why = await self._tool_gate(resp, epoch, fresh_calls)
                if verdict == "gone":
                    return None                   # superseded while it waited: nothing runs, nothing follows
                # the user's turn ended at response start; the clock of the context is the controller's
                ctx = h.make_context(turn_id=resp.turn_id, real_user_turn=real, turn_started_at=st["t0"],
                                     reply_language=self.cfg.reply_language or "ja",
                                     user_text=(st.get("user_words") or self._recent_user_words()) if real else "",
                                     response_id=resp.response_id,
                                     history=st.get("base_items") if st.get("reason") else None,
                                     turn_text=self._harness_turn_words(resp.turn_id) if real else "",
                                     # (harness/canvas: everything this reply has said so far, earlier tool rounds included)
                                     **({"reply_text": "".join(c.text for c in resp.clauses[:mark]) + round_text}
                                        if getattr(h, "canvas_on", False) else {}),
                                     **({"no_dedupe": True} if st.get("repair") and getattr(self, "_repair", None) is not None
                                        and self._repair.cfg.redo_dedupe else {}))
                if verdict == "run":
                    round_cls = self._tool_round_class(fresh_calls)
                    drained_by_receipt = False
                    # Optional deterministic spoken receipt on silent read-only lookup rounds (default off).
                    # Fires at most once per response, strictly after dedupe + tool_gate, only when audio is not
                    # held by pause_policy/addressee, and awaits TTS send before emitting client_tool.call so
                    # Realtime message items always close cleanly before function_call items open.
                    ux_filler_line: str | None = None
                    if (
                        real
                        and round_cls in ("eager", "read_only")
                        and not st.get("receipt_spoken")
                        and not resp.text_full.strip()
                        and not round_text.strip()
                        and not resp.clauses
                        and not resp.resume_of
                        and not self._holding()
                        and self.session.epoch == epoch
                        and (resp.stop_v is None or resp.stop_v == getattr(self, "_stop_version", 0))
):
                        if getattr(self, "_ux_cfg", None) is not None and self._ux_cfg.effective_fillers_enabled:
                            ux_filler_line = self._companion_select_filler(
                                "search",
                                lang=self.cfg.reply_language or "ja",
                                preamble_already_emitted=False,
                                trigger_kind="tool_receipt",
)
                        elif self._tools.receipt:
                            ux_filler_line = self._tools.receipt_text
                    if ux_filler_line:
                        st["receipt_spoken"] = True
                        rcpt_line = ux_filler_line
                        rcpt_done = asyncio.Event()
                        t_rcpt = self.clock()
                        rc = await self._harness_say(resp, epoch, rcpt_line, done_event=rcpt_done)
                        if rc is not None:
                            round_text = rcpt_line
                            st["mark"] = len(resp.clauses)
                            st["preamble"] = True
                            tts_done = False
                            wait_s = self._tools.receipt_wait_s
                            if wait_s > 0:
                                try:
                                    async with asyncio.timeout(wait_s):
                                        await rcpt_done.wait()
                                    tts_done = True
                                except TimeoutError:
                                    tts_done = rcpt_done.is_set()
                            playback_drained = False
                            if tts_done and self._tools.receipt_wait_playback and resp.sent_samples > 0:
                                target_samples = resp.sent_samples
                                stall_s = max(0.0, float(self._tools.receipt_playback_wait_s))
                                hard_cap_s = max(stall_s, float(getattr(self._tools, "receipt_playback_progress_cap_s", 45.0)))
                                hard_deadline = self.clock() + hard_cap_s
                                last_rendered = resp.rendered_samples
                                last_progress_at = self.clock()
                                st["draining_preamble"] = True
                                try:
                                    while (
                                        not self.closed
                                        and self.session.epoch == epoch
                                        and resp.status == "active"
                                        and (resp.stop_v is None or resp.stop_v == getattr(self, "_stop_version", 0))
                                        and resp.rendered_samples < target_samples
):
                                        now_pb = self.clock()
                                        if resp.rendered_samples > last_rendered:
                                            last_rendered = resp.rendered_samples
                                            last_progress_at = now_pb
                                        if now_pb >= hard_deadline or (now_pb - last_progress_at) >= stall_s:
                                            break
                                        await asyncio.sleep(0.03)
                                    playback_drained = resp.rendered_samples >= target_samples
                                    margin_s = self._tools.receipt_playback_margin_s
                                    if (
                                        playback_drained
                                        and margin_s > 0
                                        and not self.closed
                                        and self.session.epoch == epoch
                                        and resp.status == "active"
                                        and (resp.stop_v is None or resp.stop_v == getattr(self, "_stop_version", 0))
):
                                        await asyncio.sleep(min(margin_s, max(0.0, hard_deadline - self.clock())))
                                    if playback_drained:
                                        st["drained_samples"] = max(int(st.get("drained_samples") or 0), target_samples)
                                        drained_by_receipt = True
                                finally:
                                    st["draining_preamble"] = False
                            await self._emit(
                                "harness.tool_receipt",
                                response_id=resp.response_id,
                                round=st["round"],
                                text=rcpt_line,
                                waited_ms=round((self.clock() - t_rcpt) * 1000, 1),
                                tts_done=tts_done,
                                playback_drained=playback_drained,
                                sent_samples=resp.sent_samples,
                                rendered_samples=resp.rendered_samples,
)
                            late_rcpt = self._tool_gate_recheck(resp, epoch, fresh_calls, round_cls)
                            if late_rcpt == "gone":
                                return None
                            if late_rcpt is not None:
                                verdict, why = "blocked", late_rcpt
                    # Drain any model-spoken preamble (or slow receipt) clauses already queued on this
                    # response before dispatching tool calls, preventing assistant speech/tool overlap.
                    # Uses an audio-progress watchdog (tracks rendered_samples advancement) so slower-than-realtime
                    # discrete simulators never time out prematurely while audio is actively progressing, and drains
                    # whenever audio has already been transmitted even if a hold state exists.
                    already_drained = int(st.get("drained_samples") or 0)
                    has_sent_undrained = resp.sent_samples > already_drained or resp.rendered_samples < resp.sent_samples
                    if (
                        verdict == "run"
                        and not drained_by_receipt
                        and self._tools.receipt_wait_playback
                        and resp.clauses
                        and (not self._holding() or has_sent_undrained)
                        and not self.closed
                        and self.session.epoch == epoch
                        and resp.status == "active"
                        and (resp.stop_v is None or resp.stop_v == getattr(self, "_stop_version", 0))
):
                        snap_clauses = list(resp.clauses)

                        def _clause_tts_pending(cl: Any) -> bool:
                            if cl.end_sample is not None or cl.skipped or cl.tts_error:
                                return False
                            if cl.done_event is not None and cl.done_event.is_set():
                                return False
                            return True

                        if (
                            any(_clause_tts_pending(c) for c in snap_clauses)
                            or resp.sent_samples > already_drained
                            or resp.rendered_samples < resp.sent_samples
):
                            t_pb = self.clock()
                            stall_s = max(0.0, float(self._tools.receipt_playback_wait_s))
                            hard_cap_s = max(stall_s, float(getattr(self._tools, "receipt_playback_progress_cap_s", 45.0)))
                            hard_deadline = t_pb + hard_cap_s
                            last_progress_at = t_pb
                            st["draining_preamble"] = True
                            try:
                                while (
                                    not self.closed
                                    and self.session.epoch == epoch
                                    and resp.status == "active"
                                    and (resp.stop_v is None or resp.stop_v == getattr(self, "_stop_version", 0))
                                    and any(_clause_tts_pending(c) for c in snap_clauses)
                                    and self.clock() < min(hard_deadline, last_progress_at + stall_s)
):
                                    await asyncio.sleep(0.03)
                                target_samples = max(
                                    [resp.sent_samples]
                                    + [c.end_sample for c in snap_clauses if c.end_sample is not None]
)
                                if target_samples > 0:
                                    last_rendered = resp.rendered_samples
                                    last_progress_at = self.clock()
                                    while (
                                        not self.closed
                                        and self.session.epoch == epoch
                                        and resp.status == "active"
                                        and (resp.stop_v is None or resp.stop_v == getattr(self, "_stop_version", 0))
                                        and resp.rendered_samples < target_samples
):
                                        now_pb = self.clock()
                                        if resp.rendered_samples > last_rendered:
                                            last_rendered = resp.rendered_samples
                                            last_progress_at = now_pb
                                        if now_pb >= hard_deadline or (now_pb - last_progress_at) >= stall_s:
                                            break
                                        await asyncio.sleep(0.03)
                                    pb_drained = resp.rendered_samples >= target_samples
                                    margin_s = self._tools.receipt_playback_margin_s
                                    if (
                                        pb_drained
                                        and target_samples > already_drained
                                        and margin_s > 0
                                        and not self.closed
                                        and self.session.epoch == epoch
                                        and resp.status == "active"
                                        and (resp.stop_v is None or resp.stop_v == getattr(self, "_stop_version", 0))
):
                                        await asyncio.sleep(min(margin_s, max(0.0, hard_deadline - self.clock())))
                                    if pb_drained:
                                        st["drained_samples"] = max(already_drained, target_samples)
                                    await self._emit(
                                        "harness.preamble_drain",
                                        response_id=resp.response_id,
                                        round=st["round"],
                                        waited_ms=round((self.clock() - t_pb) * 1000, 1),
                                        playback_drained=pb_drained,
                                        sent_samples=target_samples,
                                        rendered_samples=resp.rendered_samples,
)
                                late_pb = self._tool_gate_recheck(resp, epoch, fresh_calls, round_cls)
                                if late_pb == "gone":
                                    return None
                                if late_pb is not None:
                                    verdict, why = "blocked", late_pb
                            finally:
                                st["draining_preamble"] = False
                if verdict == "run":
                    # ``serial`` only when on: off keeps the pre-tool_write_serial payload byte for byte (the realtime
                    # bridge reads a missing key as False)
                    await self._emit("harness.tool_calls", response_id=resp.response_id, round=st["round"],
                                     calls=[{"id": c.get("id"), "name": c.get("name")} for c in fresh_calls],
                                     **({"serial": True} if h.cfg.tool_write_serial else {}))
                    # (controller.tools) the one await since the verdict is above: re-checked synchronously before running
                    late = self._tool_gate_recheck(resp, epoch, fresh_calls, self._tool_round_class(fresh_calls))
                    if late == "gone":
                        return None
                    if late is not None:
                        verdict, why = "blocked", late
                if verdict == "run":
                    round_ran = True
                    if h.cfg.tool_write_serial:
                        aborted = False

                        def _before_batch(b_idxs: list[int], b_calls: list[dict[str, Any]]) -> Any:
                            nonlocal aborted
                            if (self.closed or self.session.epoch != epoch
                                    or (resp.stop_v is not None
                                        and resp.stop_v != getattr(self, "_stop_version", 0))):
                                aborted = True
                                return "gone"
                            b_cls = self._tool_round_class(b_calls)
                            b_late = self._tool_gate_recheck(resp, epoch, b_calls, b_cls)
                            if b_late == "gone":
                                aborted = True
                                return "gone"
                            if b_late is not None:
                                norm_b = [{"id": str(c.get("id") or f"call_{k}"), "name": c.get("name"),
                                           "arguments": c.get("arguments")}
                                          for k, c in zip(b_idxs, b_calls)]
                                return self._tool_not_run(norm_b, b_late)
                            if dedupe_args:
                                st.setdefault("executed_tool_keys", set()).update(fresh_keys[k] for k in b_idxs)
                            return None

                        fresh_outcomes = await h.execute(
                            fresh_calls, ctx, classify=self._tool_class, before_batch=_before_batch)
                        if aborted or len(fresh_outcomes) != len(fresh_calls):
                            return None
                    else:
                        if dedupe_args:
                            # Mark keys synchronously right at dispatch (never before cancel/block; always before await
                            # so unknown-outcome writes/calls are never auto-re-dispatched).
                            st.setdefault("executed_tool_keys", set()).update(fresh_keys)
                        fresh_outcomes = await h.execute(fresh_calls, ctx)
                else:
                    # controller.tools: a blocked round - nothing executed, no launch noted
                    await self._emit("harness.tool_blocked", **self._tool_blocked_fields(resp, st, fresh_calls, why))
                    if self._tools.blocked_reply == "silent":
                        return None
                    fresh_outcomes = self._tool_not_run(fresh_calls, why)   # one not_run result per call; the reply goes on
            if prior_dup_idx or same_round_dup_of:
                from alicization.harness.runtime import CallOutcome
                from alicization.harness.tools import ToolResult
                fresh_map = {idx: out for idx, out in zip(fresh_idx, fresh_outcomes)}
                dup_map: dict[int, Any] = {}
                for i in sorted(set(prior_dup_idx) | set(same_round_dup_of)):
                    c = calls[i]
                    cid = str(c.get("id") or f"call_{i}")
                    name = c.get("name")
                    ct = h.client_tools
                    tool = (ct.registry.get(name or "") if (ct is not None and ct.owns(name))
                            else h.registry.get(name or ""))
                    if i in same_round_dup_of and (
                            not round_ran or fresh_map[same_round_dup_of[i]].result.status == "not_run"):
                        # B9 / V27-1: first call in this round was blocked (not_run), never tell the model it executed
                        first_out = fresh_map[same_round_dup_of[i]]
                        dup_map[i] = CallOutcome({"id": cid, "name": name, "arguments": c.get("arguments")}, tool,
                                                 first_out.result)
                    else:
                        st["ignored_calls"] = st.get("ignored_calls", 0) + 1
                        await self._emit("harness.tool_ignored", response_id=resp.response_id, round=st["round"],
                                         name=name, call_id=cid, reason="duplicate")
                        res = ToolResult("duplicate", {
                            "reason": "already_executed",
                            "message": "This exact tool call with identical arguments was already executed in this reply; use the previous result.",
                        })
                        dup_map[i] = CallOutcome({"id": cid, "name": name, "arguments": c.get("arguments")}, tool, res)
                outcomes = [fresh_map[i] if i in fresh_map else dup_map[i] for i in range(len(calls))]
            else:
                outcomes = fresh_outcomes
            user_text = await user_task if user_task is not None else ""
            user_text = st.get("repair_user") or user_text      # controller.repair: the corrected request
        finally:
            if user_task is not None and not user_task.done():
                user_task.cancel()
        if real:
            # stale_results bookkeeping (R1): which turn and reply started each background task
            for o in outcomes:
                if o.is_receipt and o.result.status in ("accepted", "queued"):
                    h.note_launch(o.result.task_id, turn_id=resp.turn_id, response_id=resp.response_id,
                                  asked=ctx.user_text)
                    st.setdefault("launched", []).append(o.result.task_id)
        if self.session.epoch != epoch:
            return None                       # superseded by a new user turn / cancellation
        # all calls of the round, then all results: one assistant message with every tool call, then the tool
        # messages (the OpenAI order; brain/chat_messages.items_to_messages would split [call, result, call, result])
        round_items = [o.items()[0] for o in outcomes] + [o.items()[1] for o in outcomes]
        for it in round_items:
            resp.extra_items.append((st["mark"], HistoryItem(it["type"], "", resp.turn_id,
                                                             data={k: v for k, v in it.items() if k != "type"})))
        for o in outcomes:
            trace = getattr(o.result, "trace", None)
            if trace:
                # the think solver's whole text and timing: session log only (not the history, not memory)
                self.session.log("harness.reason", response_id=resp.response_id, call_id=o.call["id"],
                                 round=st["round"], **trace)
        if st.get("reason") and h.reason_cfg is not None and h.reason_cfg.say_check:
            # reason.say_check: what she says next is checked against this conclusion (controller._respond_once)
            done = [o for o in outcomes if o.call.get("name") == "think" and o.result.status == "ok"]
            if done:
                d = done[-1].result.data
                trace = getattr(done[-1].result, "trace", None) or {}
                work = "\n".join(str(x.get("out") or "") for x in trace.get("tool_trace") or []
                                 if x.get("name") in ("date_calc", "holiday_date", "calc"))
                st["think_said"] = {"answer": str(d.get("answer") or ""), "reason": str(d.get("reason") or ""),
                                    "work": work,
                                    "today": ctx.now.date() if ctx.now is not None else None,
                                    "question": ctx.user_text or ctx.turn_text or "", "tries": 0}
        for o in outcomes:
            res = o.result
            await self._emit("harness.tool_result", response_id=resp.response_id, round=st["round"],
                             call_id=o.call["id"], name=o.call.get("name"),
                             mode=o.tool.mode if o.tool else None, status=res.status,
                             task_id=getattr(res, "task_id", None))
        if round_text:
            asst_item: dict[str, Any] = {"type": "assistant", "text": round_text}
            if round_reasoning:
                asst_item["reasoning_content"] = round_reasoning
            st["round_items"].append(asst_item)
            st["round_items"].extend(round_items)
        elif round_reasoning and round_items and round_items[0].get("type") == "tool_call":
            first_tc = dict(round_items[0])
            first_tc["reasoning_content"] = round_reasoning
            st["round_items"].append(first_tc)
            st["round_items"].extend(round_items[1:])
        else:
            st["round_items"].extend(round_items)
        if (st.get("reason") and h.reason_cfg is not None and h.reason_cfg.failure_reply == "fixed" and outcomes
                and all(o.call.get("name") == "think" and o.result.status not in ("ok", "no_question", "not_run", "duplicate")
                        for o in outcomes)):
            # think gave no conclusion (timeout / error): a fixed line, no continuation. Told only "do not guess",
            # the brain went on with its own answer (dev, concurrency 6: 4 of 6 timeouts, English)
            from alicization.harness.reason import think_failed_reply
            line = think_failed_reply(self.cfg.reply_language or "ja")
            await self._harness_say(resp, epoch, line)
            await self._emit("harness.reason_failed", response_id=resp.response_id, round=st["round"], text=line,
                             status=[o.result.status for o in outcomes])
            return None
        # client_tools.denied_reply: fixed (every call a declined client tool; disjoint from the think case above)
        fixed = await self._harness_denied_reply(resp, outcomes)
        if fixed is not None:
            return fixed
        if (round_text and round_text.rstrip()[-1:] in SENTENCE_END
                and all(self._quiet_outcome(o) for o in outcomes)):
            # The round already said a whole sentence and only saved a memory (「覚えておきますね」 + memory_save):
            # the result adds nothing to say. A continuation here restated it (「はい、覚えておきましたね」) and
            # often copied the previous reply's tail (desk acceptance 2026-11-11, polite persona card, 4/4 such turns).
            await self._emit("harness.ack_suppressed", response_id=resp.response_id, round=st["round"],
                             reason="quiet_tool")
            return None
        ask = await self._askback_ask(resp, outcomes, round_text)
        if ask is not None:
            return ask                        # controller.harness.askback: the slot judge's question after the receipt
        ack = await self._askback_supply_ack(resp, outcomes, round_text)
        if ack is not None:
            return ack                        # askback.supply_ack fixed: one short line for a system-started supply search
        if all(o.is_receipt and o.result.status in ("accepted", "queued") for o in outcomes) and st["preamble"]:
            # Qwen-Live-Harness rule: the reply already said its one-line preamble, so the receipt's
            # acknowledgement would be a duplicate; nothing more is generated for this turn.
            await self._emit("harness.ack_suppressed", response_id=resp.response_id, round=st["round"])
            return None
        if real:
            # Re-check history immediately before constructing the continuation so a transcript
            # that arrived while tools were executing is never lost after user_task's initial wait,
            # and genuine unclear speech preserves its placeholder instead of failing as infra error.
            tr_state, user_text = self._continuation_user_text(resp.turn_id, user_text)
            if (
                not user_text
                and tr_state in ("failed", "pending")
                and getattr(self.cfg, "benchmark_mode", False)
            ):
                await self._emit(
                    "error",
                    code="tool_continuation_missing_transcript",
                    message=f"user transcript {tr_state} before tool continuation",
                    reason=tr_state,
                    response_id=resp.response_id,
                    turn_id=resp.turn_id,
                    round=st["round"],
                )
        user = [{"type": "user", "text": user_text}] if user_text else []
        if all_dup:
            if st.get("forced_text"):
                return None
            st["forced_text"] = True
            await self._emit("harness.forced_text", response_id=resp.response_id, round=st["round"],
                             reason="all_duplicate")
            from alicization.harness.runtime import Continuation
            return Continuation(items=st["base_items"] + user + st["round_items"], tools=None, round=st["round"])
        if dedupe_args or not h.cfg.exclude_used_tools:
            # V26 M-C1 (tool_dedupe=name_args) or benchmark mode (exclude_used_tools=false): keep tools offered
            # across rounds (bounded by max_tool_rounds). Office tool restrictions still apply.
            exclude = frozenset() if st.get("office", True) else self._office_names()
        else:
            # tools whose results this turn already carries are not offered again (the model would repeat the call
            # instead of answering); the last allowed round gets no tools at all
            st.setdefault("used_tools", set()).update(o.call.get("name") or "" for o in outcomes)
            exclude = st["used_tools"] if st.get("office", True) else st["used_tools"] | self._office_names()
        return h.continuation(st["base_items"] + user + st["round_items"], st["round"], exclude=exclude,
                              reason=bool(st.get("reason")))

    async def _harness_denied_reply(self, resp: ResponseRecord, outcomes: list[Any]) -> Continuation | None:
        """``client_tools.denied_reply: fixed``: every call of this round was a client tool and the user declined
        every one -> a fixed line instead of a model continuation (``Continuation(kind="fixed")``; the controller
        says it through the same clause / TTS / history path as model text, without a request). Any other call or
        status in the round -> None (the model answers as before). ja / en: the line leaves out the acknowledgement
        word when the reply already said something (its preamble); zh: a rotating opener + a tail per declined tool
        (client_tools DENIED_TAILS_ZH, ClientToolBridge.denied_opener); the persona card's ``denied_reply`` replaces
        the whole line."""
        h = self.harness
        ct = h.client_tools
        if (ct is None or ct.cfg.get("denied_reply") != "fixed" or not outcomes
                or not all(ct.owns(o.call.get("name")) and o.result.status == "denied" for o in outcomes)):
            return None
        from alicization.harness.client_tools import denied_reply, tool_key
        from alicization.harness.runtime import Continuation
        lang = self.cfg.reply_language or "ja"
        after = bool(resp.text_full.strip())
        override = self._persona_line("denied_reply", lang)
        names = [o.call.get("name") or "" for o in outcomes]
        keys = list(dict.fromkeys(tool_key(n, ct.cfg["name_prefix"]) for n in names))
        # zh: the opener rotates per session (not what the reply began with, not the previous one); an override or
        # another language has none and leaves the rotation where it was
        opener = ct.denied_opener(resp.text_full, h.session_id) if lang == "zh" and not override else None
        line = denied_reply(lang, after, override, tool_keys=keys, opener=opener)
        st = resp.harness
        # ``line``, not ``text``: the session log drops ``text`` fields; this one is ours, not the user's words
        await self._emit("harness.denied_reply", response_id=resp.response_id, round=st["round"], line=line,
                         after_preamble=after, source="persona" if override else "default", calls=names,
                         tool_keys=keys, opener=opener)
        return Continuation(items=[], tools=None, round=st["round"], kind="fixed", text=line)

    async def _askback_ask(self, resp: ResponseRecord, outcomes: list[Any], round_text: str) -> Continuation | None:
        """controller.harness.askback: the round started only searches (receipts) and the slot judge found a missing
        condition for one of them (waited for at most ``ask_wait_ms``): the judge's ``ask`` line is said after the
        receipt (``Continuation(kind="fixed")``: no model request; it always asks). Off, nothing missing, the preamble
        already asked, or no verdict in time: None (V22)."""
        h = self.harness
        if not getattr(h, "askback_on", False) or not outcomes:
            return None
        if not all(o.is_receipt and o.result.status in ("accepted", "queued") for o in outcomes):
            return None
        futs = [h.askback_slots.get(o.result.task_id) for o in outcomes if o.call.get("name") == "web_search"]
        futs = [f for f in futs if f is not None]
        if not futs:
            return None
        from alicization.harness.askback import asked_in
        t0 = self.clock()
        done, _ = await asyncio.wait(futs, timeout=h.askback_cfg["ask_wait_ms"] / 1000.0)
        v = next((f.result() for f in futs if f in done and not f.cancelled() and f.result() is not None), None)
        waited = round((self.clock() - t0) * 1000, 1)
        if v is None or not v.ask:
            late = [f for f in futs if f not in done]
            if late and h.askback_cfg["late_slot"] == "drop":
                for f in late:
                    f.cancel()        # late_slot drop: the question is not asked, so the default is not searched either
            await self._emit("harness.askback", response_id=resp.response_id, action="none", waited_ms=waited,
                             timed_out=len(done) < len(futs))
            return None
        if asked_in(round_text):
            await self._emit("harness.askback", response_id=resp.response_id, action="preamble_asked",
                             waited_ms=waited, missing=v.missing, assumed=v.assumed)
            return None
        await self._emit("harness.askback", response_id=resp.response_id, action="ask", waited_ms=waited,
                         missing=v.missing, assumed=v.assumed, text=v.ask, judge_ms=v.ms)
        from alicization.harness.runtime import Continuation
        return Continuation(items=[], tools=None, round=resp.harness["round"], kind="fixed", text=v.ask)

    async def _askback_supply_ack(self, resp: ResponseRecord, outcomes: list[Any], round_text: str) -> Continuation | None:
        """``askback.supply_ack: fixed``: the supply judge took this turn and the system started the search (no
        preamble from the brain): one short fixed line with the user's condition (``askback.supply_ack``) instead of
        a model continuation. The model's own receipts were two or three sentences (6 - 9 s of speech), and the
        result is only announced once the reply has ended (test3: 12 - 19 s to the result)."""
        h = self.harness
        st = resp.harness
        if (not getattr(h, "askback_on", False) or h.askback_cfg["supply_ack"] == "model" or not st.get("askback_supply")
                or st.get("askback_supply_acked") or round_text.strip() or not outcomes
                or not all(o.call.get("name") == "web_search" and o.is_receipt
                           and o.result.status in ("accepted", "queued") for o in outcomes)):
            return None
        st["askback_supply_acked"] = True
        from alicization.harness.askback import supply_ack
        from alicization.harness.runtime import Continuation
        cond = str((h.askback_supply_turns.get(resp.turn_id) or {}).get("condition") or "")
        line = supply_ack(self.cfg.reply_language or "ja", cond, brief=h.askback_cfg["supply_ack"] == "brief")
        await self._emit("harness.askback", response_id=resp.response_id, action="supply_ack", line=line)
        return Continuation(items=[], tools=None, round=st["round"], kind="fixed", text=line)

    def _quiet_outcome(self, o: Any) -> bool:
        """A tool result that needs no spoken follow-up after a whole sentence. With stale_results.explicit_cancel
        a successful task_stop is one too: the real model said 「やめておきますね。」 and then, in the continuation,
        the same line again (W-NOTIFY acceptance 2026-11-12, local Qwen3.8: 4 of 16 spoken cancellations).
        ``memory_forget`` is quiet only when an item was actually forgotten (never on ambiguous / not_found)."""
        name, status = o.call.get("name"), o.result.status
        if name == "memory_forget":
            data = getattr(o.result, "data", None) or {}
            return status == "ok" and data.get("status") == "forgotten" and int(data.get("forgotten") or 0) > 0
        if name in QUIET_TOOLS and status == "ok":
            return True
        return (name == "task_stop" and status in ("ok", "stopped")
                and bool(self.harness.stale_cfg.get("explicit_cancel")))

    # ------------------------------------------------------------------ settlement / history
    def _harness_on_settle(self, r: ResponseRecord) -> None:
        if r.first_audio_sent_at is not None or r.rendered_samples > 0:
            self._harness_play_end = self.clock()       # the browser's final ack of a reply that played audio
        if r.kind == "presence_ping" and r.harness is not None:
            bid = r.harness.get("presence_batch_id")
            pg = getattr(self.harness, "presence_gate", None)
            if bid and pg is not None:
                heard = bool(r.rendered_samples > 0 and not r.playback_unknown)
                pg.mark_ping_settled(bid, heard=heard, response_id=r.response_id)
            return
        if r.kind == "user" and r.harness is not None:
            # (the reply to this turn is in the history: what its stop ended is said after it)
            self.__dict__.setdefault("_harness_settled_turns", deque(maxlen=64)).append(r.turn_id)
            self._harness_tell_stopped()
            self._harness_settle_user(r)
            return
        if r.kind != "notification" or not r.harness:
            return
        nid = r.harness["notification_id"]
        self._harness_settle_note(r, nid)
        for mid in r.harness.get("merged_ids") or []:
            self._harness_settle_note(r, mid)        # merge_same_kind: an earlier result told in the same reply

    def _harness_settle_note(self, r: ResponseRecord, nid: str) -> None:
        ack = r.final_ack or {}
        q = self.harness.notifications
        note = q.get(nid)
        if note is not None and note.kind in ("task_progress", "canvas_narration"):
            self._canvas_settle_note(r, note)       # core/canvas_hooks.py: never queued again
            return
        if (r.status == "completed" and ack.get("reason") == "ended" and r.rendered_samples > 0
                and not r.playback_unknown):
            q.mark_delivered(nid)
            n = q.get(nid)
            if n is not None:
                if (n.kind == "task_result" and n.meta.get("is_agent_task")
                        and self.harness.agent_host is not None
                        and hasattr(self.harness.agent_host, "mark_task_announced")):
                    self.harness.agent_host.mark_task_announced(self.harness.user_id, n.envelope.get("task_id"))
                self.harness.on_announced(n)            # stale_results.hint: offer
        elif (r.status == "cancelled" and r.first_audio_sent_at is None and r.rendered_samples == 0
                and not r.playback_unknown):
            if self._harness_stopped_note(nid):
                # stale_results.stop_phrases: the speech that cut it short told the assistant to stop (or the task
                # was cancelled meanwhile): withdrawn for good, never back in the queue (REQ-stop-redirect R5)
                q.mark_undelivered(nid, "dismissed")
                return
            # cancelled before a single frame went out (user speech as it was generated): nothing was heard, so
            # it waits for the next free floor rather than being lost
            q.requeue(nid, reason="cancelled_before_audio")
        else:
            reason = ("barge_in" if ack.get("reason") == "cancel" else "playback_unknown" if r.playback_unknown
                      else "nothing_spoken" if r.rendered_samples == 0 else str(ack.get("reason") or r.status))
            n = q.get(nid)
            pg = getattr(self.harness, "presence_gate", None)
            if (reason == "barge_in" and pg is not None and pg.enabled
                    and n is not None and n.meta.get("is_agent_task")):
                # Park interrupted long-task summaries instead of discarding them permanently.
                q.park_speaking(nid, reason="presence_parked")
                pg.park_notifications([nid])
                return
            q.mark_undelivered(nid, reason)

    def _harness_stopped_note(self, nid: str) -> bool:
        """``stop_phrases``: the notification's task was cancelled by the user (a stop, a cancel phrase, task_stop)."""
        h = self.harness
        if not h.stale_cfg.get("stop_phrases"):
            return False
        n = h.notifications.get(nid)
        tid = (n.envelope.get("task_id") if n is not None else "") or ""
        t = h.ledger.get(tid)
        if t is None and h.agent_host is not None and tid:
            t = h.agent_host.get_task(h.user_id, tid)
        return t is not None and bool(t.meta.get("dismissed"))

    def _harness_prev_user_turn(self, turn_id: str) -> str | None:
        """The user's previous real turn (transcribed, not unclear) before ``turn_id``: the request a stop stops."""
        from alicization.harness.notifications import turn_ordinal
        here = turn_ordinal(turn_id)
        best: tuple[int, str] | None = None
        for x in self.session.history:
            if x.role == "user" and x.status == "done" and x.text:
                o = turn_ordinal(x.turn_id)
                if -1 < o < here and (best is None or o > best[0]):
                    best = (o, x.turn_id)
        return best[1] if best else None

    def _harness_check_stop(self, turn_id: str, text: str, source: str, worker: dict[str, Any] | None = None) -> None:
        """stale_results.stop_phrases: a user turn's text, at the first moment the controller has it (the cascade
        worker's early ``transcript`` frame, the reply's transcript, the separate transcription; each call after the
        first only picks up tasks that appeared since). A stop applies its scope at once, before the reply to this
        turn is generated or played (``HarnessRuntime.on_user_stop``); the session log gets ``harness.stop``."""
        h = self.harness
        if h is None or not h.stale_cfg.get("stop_phrases") or not text:
            return
        if turn_id in getattr(h, "_presence_handled_turns", ()):
            return
        pg = getattr(h, "presence_gate", None)
        if pg is not None and pg.enabled and pg.active_ping_batch() is not None:
            from alicization.harness.presence import classify_presence_reply
            if classify_presence_reply(text) in ("defer", "dismiss"):
                return
        if getattr(h, "canvas_on", False) and self._canvas_took_words(turn_id, text):
            return                                  # core/canvas_hooks.py: said to the canvas, not about the work
        r = h.on_user_stop(turn_id=turn_id, text=text, prev_turn=self._harness_prev_user_turn(turn_id))
        if worker and h.stop_of(turn_id) is not None:
            # the cascade brain acted on the stop itself: the fixed stop_reply line for a bare stop (no LLM call), or
            # only the request after the stop words given to the LLM (stop_redirect: rest)
            self.session.log("harness.stop_worker", turn_id=turn_id, worker_intent=worker)
        if r is None:
            return
        fields = {("stop_kind" if k == "kind" else k): v for k, v in r.items() if k != "turn_id"}
        self.session.log("harness.stop", turn_id=turn_id, source=source, **fields)
        stopped = [t["task_id"] for t in r.get("tasks") or [] if t.get("kind") == "agent" and t.get("result") != "none"]
        if stopped:
            # (``_harness_tell_stopped``: the model is told what ended, after the reply to this turn)
            notes = self.__dict__.setdefault("_harness_stop_notes", {})
            notes.setdefault(turn_id, [])[:] = list(dict.fromkeys(notes.get(turn_id, []) + stopped))
            self._harness_tell_stopped()

    def _harness_settle_user(self, r: ResponseRecord) -> None:
        """The reply to a real user turn settled (stale_results R2 / R3): a reply that started background tasks
        and was cancelled marks them (receipt cut short); then the tasks of earlier turns are judged once, with
        this turn's transcript. A turn the ASR could not transcribe (``unclear``, answered with the fixed "please
        say it again") judges nothing: the next clear turn does. A transcript that is not there yet puts the
        judgement off until it arrives (``_harness_on_commit``)."""
        h = self.harness
        launched = list(r.harness.get("launched") or [])
        u = next((x for x in self.session.history if x.role == "user" and x.turn_id == r.turn_id), None)
        status = u.status if u is not None else "pending"
        text = u.text if (u is not None and status == "done") else ""
        for tid in launched:
            h.set_asked(tid, text)
        if r.status == "cancelled" and launched:
            h.receipt_cut(launched)
        spoke = r.rendered_samples > 0
        verdicts: dict[str, str] = {}
        if status == "unclear":
            pass
        elif text:
            self._harness_check_stop(r.turn_id, text, "settle")
            verdicts = h.on_user_turn_settled(turn_id=r.turn_id, text=text, launched=launched, spoke=spoke)
            if getattr(self, "_repair", None) is not None:
                self._repair_settle(r, text)                  # controller.repair: the pending request
        else:
            h.defer_judgement(turn_id=r.turn_id, launched=launched, spoke=spoke)
        if verdicts or (r.status == "cancelled" and launched) or status == "unclear":
            self.session.log("harness.stale_results", turn_id=r.turn_id, response_id=r.response_id,
                             receipt_cut=launched if r.status == "cancelled" else [], verdicts=verdicts,
                             transcript=status)
        # Silent uncertainty-triggered background web search fallback (controller.harness.auto_search_on_unknown):
        # zero latency on the spoken turn; runs only when the reply completed, spoke, and called no tools.
        auto_cfg = getattr(h, "auto_search_cfg", None) or {}
        if (
            auto_cfg.get("enabled")
            and not getattr(self.cfg, "benchmark_mode", False)
            and r.status == "completed"
            and spoke
            and not launched
            and int(r.harness.get("round") or 0) == 0
):
            reply_text = (r.text_full or "".join(c.text for c in r.clauses)).strip()
            if reply_text:
                if status == "done" and text:
                    user_text = (u.model_text or text).strip() if u is not None else text.strip()
                    self._harness_maybe_auto_search_unknown(
                        turn_id=r.turn_id,
                        response_id=r.response_id,
                        user_text=user_text,
                        reply_text=reply_text,
                        turn_started_at=float(r.harness.get("t0", self.clock())),
)
                elif status != "unclear":
                    pend = getattr(self, "_harness_pending_unknown", None)
                    if pend is not None:
                        if len(pend) >= 4:
                            pend.pop(next(iter(pend)), None)
                        pend[r.turn_id] = {
                            "response_id": r.response_id,
                            "reply_text": reply_text,
                            "turn_started_at": float(r.harness.get("t0", self.clock())),
                        }

    def _harness_maybe_auto_search_unknown(
        self,
        *,
        turn_id: str,
        response_id: str,
        user_text: str,
        reply_text: str,
        turn_started_at: float,
) -> None:
        """Silently verify and launch an async web_search after an 'I don't know' reply with no tool call."""
        h = self.harness
        if h is None or self.closed or h.closed or getattr(self.cfg, "benchmark_mode", False):
            return
        cfg = getattr(h, "auto_search_cfg", None) or {}
        if not cfg.get("enabled") or h.registry.get("web_search") is None:
            return
        if turn_id in h._auto_unknown_turns or h.stop_of(turn_id) is not None:
            return
        cooldown_s = float(cfg.get("cooldown_s", 15.0))
        if self.clock() - h._last_auto_unknown_at < cooldown_s:
            return
        from alicization.harness.unknown_search import (
            decide_unknown_search,
            is_non_searchable_user_turn,
            looks_like_unknown_reply,
)
        min_chars = int(cfg.get("min_user_chars", 4))
        if not looks_like_unknown_reply(reply_text) or is_non_searchable_user_turn(user_text, min_chars=min_chars):
            return
        if len(h._auto_unknown_turns) >= 64:
            h._auto_unknown_turns.clear()
        h._auto_unknown_turns.add(turn_id)

        recent = [
            x for x in self.session.history
            if x.role in ("user", "assistant") and x.turn_id != turn_id and (x.model_text or x.text)
        ][-4:]
        recent_snippet = "\n".join(f"{x.role}: {(x.model_text or x.text).strip()}" for x in recent)
        hist_items = [{"type": x.role, "text": (x.model_text or x.text).strip()} for x in recent]

        async def _run() -> None:
            from alicization.harness.builtin.search import launch_search
            from alicization.harness.notifications import turn_ordinal
            from alicization.harness.tools import Receipt

            sensitivity = cfg.get("sensitivity") or h.cfg.search_sensitivity
            llm_cfg = cfg.get("llm") or h.cfg.web_search.get("llm") or "deepseek-flash"
            should_search, query, reason = await decide_unknown_search(
                user_text,
                reply_text,
                history_snippet=recent_snippet,
                reply_language=h.reply_language or "ja",
                sensitivity=sensitivity,
                llm_cfg=llm_cfg,
                decider=getattr(h, "unknown_search_decider", None),
                timeout_s=float(cfg.get("timeout_s", 3.0)),
                min_user_chars=min_chars,
                use_llm_gate=bool(cfg.get("use_llm_gate", True)),
)
            if not should_search or not query:
                self.session.log(
                    "harness.auto_search_unknown",
                    turn_id=turn_id,
                    response_id=response_id,
                    search=False,
                    reason=reason,
                    sensitivity=sensitivity,
)
                return
            if self.closed or h.closed:
                return
            if self.clock() - h._last_auto_unknown_at < cooldown_s:
                self.session.log(
                    "harness.auto_search_unknown",
                    turn_id=turn_id,
                    response_id=response_id,
                    search=False,
                    reason="cooldown",
                    sensitivity=sensitivity,
)
                return
            here_ord = turn_ordinal(turn_id)
            if here_ord >= 0 and any(turn_ordinal(tid) >= here_ord for tid in h._stops):
                self.session.log(
                    "harness.auto_search_unknown",
                    turn_id=turn_id,
                    response_id=response_id,
                    search=False,
                    reason="stopped",
                    sensitivity=sensitivity,
)
                return
            h._last_auto_unknown_at = self.clock()
            ctx = h.make_context(
                turn_id=turn_id,
                real_user_turn=True,
                turn_started_at=turn_started_at,
                user_text=user_text,
                reply_language=h.reply_language or "ja",
                response_id=response_id,
                history=hist_items,
)
            res = launch_search(
                h,
                query,
                ctx,
                note="silent background lookup after unknown reply",
                meta={"auto_unknown_search": True, "origin_turn": turn_id, "asked": user_text[:200]},
                use_default_backend=True,
)
            task_id = res.task_id if isinstance(res, Receipt) else None
            self.session.log(
                "harness.auto_search_unknown",
                turn_id=turn_id,
                response_id=response_id,
                search=True,
                query=query,
                reason=reason,
                sensitivity=sensitivity,
                task_id=task_id,
                deduped=(task_id is None),
)

        h.spawn(_run())

    @staticmethod
    def _commit_to_harness(h: "HarnessRuntime", item: HistoryItem, *, text: str | None = None,
                           raw: str | None = None) -> None:
        from alicization.harness.runtime import _accepts
        kw: dict[str, Any] = {}
        if raw is not None:
            kw["raw"] = raw
        if item.role == "assistant":
            if item.persona_id and _accepts(h.on_history_item, "persona_id"):
                kw["persona_id"] = item.persona_id
            if item.persona_name and _accepts(h.on_history_item, "persona_name"):
                kw["persona_name"] = item.persona_name
        h.on_history_item(item.role, text if text is not None else item.text, item.turn_id, **kw)

    def _harness_on_commit(self, item: HistoryItem) -> None:
        """Committed history -> memory, in conversation order. A reply can be played (committed) before its user
        turn's transcript arrives (a worker without reply transcripts transcribes after the first token); such
        assistant text waits for that transcript, so memory never sees the answer before the question."""
        if item.role not in ("user", "assistant") or not item.text:
            return
        if item.turn_id and item.turn_id.startswith("live-dm-"):
            # Third-party live-room viewer danmaku stays in short-term context but never pollutes owner long-term memory.
            return
        h = self.harness
        if item.role == "assistant":
            u = next((x for x in self.session.history if x.role == "user" and x.turn_id == item.turn_id), None)
            if u is not None and u.status == "unclear":
                return    # the fixed "please say it again" reply to a turn the ASR could not transcribe
            if u is not None and not (u.status == "done" and u.text):
                self._harness_deferred.setdefault(item.turn_id, []).append(item)
                return
            self._commit_to_harness(h, item)
            return
        if item.status != "unclear":
            if getattr(h, "canvas_on", False):
                self._canvas_user_text(item.turn_id, item.text)   # core/canvas_hooks.py
            pg = getattr(h, "presence_gate", None)
            if pg is not None:
                pg.mark_user_active()
            if pg is not None and pg.enabled and pg.active_ping_batch() is not None:
                # Fallback for non-cascade workers that did not emit an early transcript frame.
                pres = pg.handle_user_reply(item.text)
                if pres is not None:
                    intent, nids = pres
                    self.session.log("harness.presence_reply", turn_id=item.turn_id, intent=intent,
                                     notification_ids=nids, via="commit")
                    if intent == "affirm":
                        h._presence_handled_turns.add(item.turn_id)
                        for nid in nids:
                            h.notifications.release(nid)
                    elif intent == "defer":
                        h._presence_handled_turns.add(item.turn_id)
                        for nid in nids:
                            h.notifications.set_hold_reason(nid, "presence_deferred")
                    elif intent == "dismiss":
                        h._presence_handled_turns.add(item.turn_id)
                        for nid in nids:
                            dropped = h.notifications.drop(lambda x, _id=nid: x.notification_id == _id,
                                                           reason="user_dismissed")
                            if h.agent_host is not None and hasattr(h.agent_host, "mark_task_announced"):
                                for dn in dropped:
                                    h.agent_host.mark_task_announced(h.user_id, dn.envelope.get("task_id"))
                    else:
                        for nid in nids:
                            h.notifications.set_hold_reason(nid, "presence_parked")
            self._harness_check_stop(item.turn_id, item.text, "transcript")    # stale_results.stop_phrases
        # a user turn whose reply settled before its transcript arrived (stale_results): judged now
        self.harness.on_user_text(item.turn_id, item.text, unclear=item.status == "unclear")
        pend_unknown = getattr(self, "_harness_pending_unknown", {}).pop(item.turn_id, None)
        if pend_unknown is not None and item.status != "unclear" and item.text:
            self._harness_maybe_auto_search_unknown(
                turn_id=item.turn_id,
                response_id=pend_unknown["response_id"],
                user_text=(item.model_text or item.text).strip(),
                reply_text=pend_unknown["reply_text"],
                turn_started_at=pend_unknown["turn_started_at"],
)
        # a user transcript: older turns whose transcript never came go first, then this turn and its replies
        order = {x.turn_id: i for i, x in enumerate(self.session.history) if x.role == "user"}
        here = order.get(item.turn_id, -1)
        for tid in [t for t in self._harness_deferred if t != item.turn_id and order.get(t, -1) < here]:
            for a in self._harness_deferred.pop(tid):
                self._commit_to_harness(h, a)
        if item.status == "unclear":
            # placeholder text of a turn the ASR could not transcribe: no memory, no retrieval, nor for its reply
            self._harness_deferred.pop(item.turn_id, None)
            return
        if item.model_text:
            # earfix: memory gets the recovered text and keeps the ASR transcript next to it (meta asr_raw)
            self._commit_to_harness(h, item, text=item.model_text, raw=item.text)
        else:
            self._commit_to_harness(h, item)
        for a in self._harness_deferred.pop(item.turn_id, []):
            self._commit_to_harness(h, a)

    def _harness_flush_deferred(self) -> None:
        for tid in list(self._harness_deferred):
            for a in self._harness_deferred.pop(tid):
                self._commit_to_harness(self.harness, a)

    # ------------------------------------------------------------------ announcements
    def floor_free(self) -> bool:
        """No user speech in progress, no reply generated or held, playback confirmed idle (final ack in), and
        ``floor_quiet_ms`` since the user last spoke."""
        return (
            not self.closed
            and self.detector.state.value == "silence"
            and self.gen_state == "idle" and self.play_state == "idle"
            and self.session.current_response is None
            and getattr(self, "_held", None) is None      # controller.resume: a held reply may still be resumed
            and (self._gen_task is None or self._gen_task.done())
            and (self._tts_task is None or self._tts_task.done())
            and self.clock() - self._last_input_at >= self.harness.cfg.floor_quiet_ms / 1000.0
            # room for the user to take the turn after the assistant's previous reply (announce_gap_ms)
            and self.clock() - self._harness_play_end >= self.harness.cfg.announce_gap_ms / 1000.0)

    async def _harness_loop(self) -> None:
        h = self.harness
        while not self.closed:
            await asyncio.sleep(h.cfg.poll_ms / 1000.0)
            try:
                if getattr(h, "canvas_on", False):
                    self._canvas_tick()             # core/canvas_hooks.py
                await self.maybe_announce()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                log.exception("announcement failed")

    async def maybe_announce(self) -> bool:
        """Start announcing the oldest queued notification if the floor is free. Returns True if started."""
        h = self.harness
        pg = getattr(h, "presence_gate", None) if h is not None else None
        if h is not None and pg is not None and pg.enabled:
            actions = pg.check_timeouts(
                lambda bid: h.agent_host.active_batch_count(h.user_id, bid) if h.agent_host is not None else 0
)
            for act, nids in actions:
                if act == "release":
                    for nid in nids:
                        h.notifications.release(nid)
                elif act == "park":
                    for nid in nids:
                        h.notifications.set_hold_reason(nid, "presence_parked")
        if h is None or not self.floor_free():
            return False
        if pg is not None and pg.enabled:
            batch = pg.next_ping_batch()
            if batch is not None:
                self._hold = None
                self._gen_task = asyncio.create_task(
                    self._generate(f"p-{batch.batch_id}", None, 0, presence_batch=batch)
)
                return True
        if getattr(h, "canvas_on", False):
            self._canvas_progress()                 # core/canvas_hooks.py: may queue a word about progress
            self._canvas_lecture()                  # ... or the next point of a walkthrough
        n = h.next_ready()
        if n is None:
            self._companion_maybe_proactive()
            return False
        self._hold = None
        self._gen_task = asyncio.create_task(self._generate(n.notification_id, None, 0, injected=n))
        return True

    async def _harness_speech_started(self) -> bool:
        """The user started talking before an announcement made a sound: drop it (``_harness_on_settle`` queues it
        again). That includes an announcement whose text is all out while the TTS has not sent its first frame
        (gen_state idle): left running it was superseded by the user's turn without ever being closed."""
        resp = self._unsent_reply()
        if resp is not None and resp.kind in ("notification", "presence_ping", "proactive"):
            await self._cancel_generation(reason="user_speech_before_announcement")
            return True
        return False
