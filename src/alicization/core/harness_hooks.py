"""Controller side of the agent harness: the hooks ``DuplexController`` calls when ``self.harness`` is set.

Kept out of controller.py so the non-harness code paths stay as they were: every call site in the controller is
guarded by ``if self.harness is not None`` and lands here:

* the tool loop of one reply: offer tools and typed history, take the round's tool calls, run them through the
  runtime, continue the same response (same audio handle, same TTS pump) with a text-only ``respond``;
* injected announcements: the floor-is-free predicate, a synthetic turn (``n<k>``) that calls ``respond`` with no
  audio, no tools and the notification envelope as the last item, and the delivered / undelivered bookkeeping
  (delivered only on the browser's final playback ack that says the announcement played to its end);
* panel state pushed to the client and the client's stop / allow / deny actions;
* client tools (``controller.harness.client_tools``): the session's declaration from
  ``session.update.client_tools``, ``client_tool.call`` / ``client_tool.cancel`` out through ``_emit`` and
  ``client_tool.result`` back.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import datetime
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from alicization.core.session import ClauseRecord, HistoryItem, ResponseRecord
from alicization.understand.client import RespondResult

if TYPE_CHECKING:
    from alicization.harness.notifications import Notification
    from alicization.harness.runtime import Continuation, HarnessRuntime

log = logging.getLogger("controller.harness")

# Tools whose successful result needs no spoken follow-up once the reply has said a full sentence.
QUIET_TOOLS = frozenset({"memory_save", "memory_forget", "respond_permission"})
SENTENCE_END = frozenset("\u3002\uff0e.\uff01!\uff1f?\u2026\u266a")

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
            kind = self._harness_dirty.pop()
            await self._harness_push(kind)

    async def _harness_push(self, kind: str) -> None:
        h = self.harness
        if h is None or self.closed:
            return
        if kind == "tasks":
            await self._emit("harness.tasks", **h.ledger.snapshot())
        elif kind == "permissions":
            await self._emit("harness.permissions", **h.snapshot_permissions())
        elif kind == "notifications":
            await self._emit("harness.notifications", **h.notifications.snapshot())

    # ------------------------------------------------------------------ client actions (web panel)
    async def on_task_stop(self, task_id: str) -> dict[str, Any]:
        if self.harness is None:
            await self._emit("error", code="harness_disabled", message="task.stop needs the harness")
            return {"status": "disabled"}
        r = await self.harness.stop_task(task_id, source="panel")
        await self._emit("harness.action", action="task.stop", **r)
        return r

    async def on_permission_respond(self, request_id: str, decision: str) -> dict[str, Any]:
        if self.harness is None:
            await self._emit("error", code="harness_disabled", message="permission.respond needs the harness")
            return {"status": "disabled"}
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
        return r

    # ------------------------------------------------------------------ one response
    def _harness_begin(self, resp: ResponseRecord, injected: Notification | None) -> None:
        h = self.harness
        st: dict[str, Any] = {"t0": self.clock(), "round": 0, "mark": 0, "round_items": [], "preamble": False,
                              "office": getattr(self, "brain_office", True)}
        resp.harness = st
        if injected is not None:
            resp.kind = "notification"
            st["notification_id"] = injected.notification_id
            # a result the user has moved on from says which request it answers (stale_results.late_preface).
            # The history keeps what the model was given, except that with stale_results.history_instruction: drop
            # its copy has no "instruction": that text governs the announcing turn only, and left in the history
            # every later turn reads it (keeping per-turn instructions out of persistent history)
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
            st["base_items"] = self._office_items(st, self.session.items_for_model(
                exclude_turn=resp.turn_id, merge_user_turns=self.cfg.merge_user_turns,
                max_items=self.cfg.history_max_items))

    def _harness_created_fields(self, resp: ResponseRecord) -> dict[str, Any]:
        if resp.kind != "notification":
            return {}
        n = self.harness.notifications.get(resp.harness["notification_id"])
        out = {"injected": True, "notification_id": resp.harness["notification_id"],
               "notification_kind": n.kind if n else None}
        if resp.harness.get("merged_ids"):
            out["merged_notification_ids"] = list(resp.harness["merged_ids"])    # stale_results.merge_same_kind
        return out

    def _harness_echo_guard(self, resp: ResponseRecord, cont: Continuation | None):
        return None

    def _harness_number_guard(self, resp: ResponseRecord, cont: Continuation | None, lang: str):
        return None

    def _number_history_texts(self, n: int = 20) -> list[str]:
        return []

    def _harness_first_continuation(self, resp: ResponseRecord) -> Continuation | None:
        if resp.kind != "notification":
            return None
        from alicization.harness.runtime import Continuation
        items = self.session.items_for_model(exclude_turn=resp.turn_id, merge_user_turns=self.cfg.merge_user_turns,
                                             max_items=self.cfg.history_max_items)
        items = self._office_items(resp.harness, items)
        # an announcement never gets tools: a notification cannot authorise an action
        return Continuation(items=items + [resp.harness["notification_item"]], tools=None, round=0,
                            kind="notification")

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
        brain (its co-pilot keeps its tool list) or an announcement."""
        h = self.harness
        return (h is not None and h.reason_cfg is not None and h.reason_on() and resp.kind == "user"
                and getattr(self, "brain_ab", None) is None and getattr(self, "brain_tools", True))

    def _harness_triage_gate(self, resp: ResponseRecord, cont: Continuation | None) -> Any:
        return None

    def _harness_triage_start(self, gate: Any, text: str) -> None:
        return None

    def _harness_triage_think(self, resp: ResponseRecord, gate: Any) -> None:
        return None

    def _harness_triage_close(self, resp: ResponseRecord, gate: Any) -> None:
        return None

    def _askback_supply_first(self, gate: Any) -> bool:
        return False

    def _askback_supply_gate(self, resp: ResponseRecord) -> Any:
        return None

    async def _harness_say(self, resp: ResponseRecord, epoch: int, text: str,
                           *, done_event: Any = None, is_keepalive: bool = False) -> ClauseRecord | None:
        """A fixed line spoken as part of this reply (same response, same TTS pump), as if the model had said it."""
        q = self._clause_queue
        if (self.session.epoch != epoch or q is None
                or (resp.stop_v is not None and resp.stop_v != getattr(self, "_stop_version", 0))):
            if done_event is not None:
                done_event.set()
            return None
        c = ClauseRecord(
            index=len(resp.clauses),
            text=text,
            tokens=0,
            t_text=self.clock(),
            done_event=done_event,
            is_keepalive=bool(is_keepalive),
        )
        resp.clauses.append(c)
        if not is_keepalive:
            resp.text_full += text
        if resp.first_clause_at is None:
            resp.first_clause_at = c.t_text
        # N2: enqueue synchronously via put_nowait (unbounded Queue) BEFORE awaiting _emit so an async
        # cancellation during _emit can never leave an orphaned unqueued clause in resp.clauses.
        q.put_nowait((c, True))
        await self._emit("response.text.delta", response_id=resp.response_id, epoch=epoch, text=text,
                         clause_index=c.index, tokens=0)
        return c

    @staticmethod
    def _office_names() -> frozenset[str]:
        return frozenset()

    def _office_items(self, st: dict[str, Any], items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return items

    def _harness_log_ignored(self, resp: ResponseRecord, st: dict[str, Any], calls: list[dict[str, Any]],
                             reason: str) -> None:
        h = getattr(self, "harness", None)
        if h is None or h.cfg.tool_dedupe != "name_args":
            return
        rnd = st.get("round", 0) + 1
        for c in calls:
            self._emit_soon("harness.tool_ignored", response_id=resp.response_id, round=rnd,
                            name=c.get("name"), call_id=c.get("id"), reason=reason)

    def _harness_take_calls(self, resp: ResponseRecord, cont: Continuation | None, result: RespondResult) -> bool:
        """True when this round ended in tool calls the controller should run."""
        if not result.tool_calls or result.cancelled or result.error:
            return False
        st = resp.harness
        calls = list(result.tool_calls)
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

    async def _harness_user_text(self, turn_id: str, timeout_s: float) -> str:
        deadline = self.clock() + timeout_s
        while True:
            for h in self.session.history:
                if h.role == "user" and h.turn_id == turn_id and h.status == "done" and h.text:
                    return h.text
            if self.clock() >= deadline:
                return ""
            await asyncio.sleep(0.05)

    async def _wait_playback_drain(
        self,
        resp: ResponseRecord,
        epoch: int,
        target_samples: int,
        *,
        already_drained: int,
        pb_deadline: float,
    ) -> bool:
        """Wait until ``resp.rendered_samples >= target_samples`` using progress-anchored stall detection when
        ``receipt_playback_stall_s > 0``, followed by post-drain safety margin (uplink-clock-locked when
        ``preamble_drain_strict`` is enabled and uplink samples are advancing)."""
        stall_s = self._tools.receipt_playback_stall_s
        last_rendered = int(resp.rendered_samples)
        last_prog_t = self.clock()
        while (
            not self.closed
            and self.session.epoch == epoch
            and resp.status == "active"
            and (resp.stop_v is None or resp.stop_v == getattr(self, "_stop_version", 0))
            and resp.rendered_samples < target_samples
            and self.clock() < pb_deadline
            and (stall_s <= 0.0 or (self.clock() - last_prog_t) < stall_s)
        ):
            await asyncio.sleep(0.03)
            cur_rendered = int(resp.rendered_samples)
            if cur_rendered > last_rendered:
                last_rendered = cur_rendered
                last_prog_t = self.clock()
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
            det = getattr(self, "detector", None)
            pos0 = int(getattr(det, "position", 0)) if det is not None else None
            wall_end = min(pb_deadline, self.clock() + margin_s)
            if wall_end > self.clock():
                await asyncio.sleep(wall_end - self.clock())
            uplink_active = (
                det is not None
                and pos0 is not None
                and (pos0 > 0 or int(getattr(det, "position", 0)) > 0)
            )
            if self._tools.preamble_drain_strict and uplink_active:
                # Uplink audio stream is active (e.g., slower-than-realtime discrete simulation whose ticks can pause
                # longer than margin_s): ALWAYS ensure at least ``margin_s`` of simulated uplink audio clock also
                # elapsed after playback drained, tracking uplink progress against stall_s.
                need_uplink = int(round(margin_s * 16000))
                m_stall = stall_s if stall_s > 0.0 else 4.0
                m_cap = min(pb_deadline, self.clock() + max(margin_s * 6.0, min(m_stall, 15.0)))
                last_up = int(getattr(det, "position", pos0))
                last_up_t = self.clock()
                while (
                    not self.closed
                    and self.session.epoch == epoch
                    and resp.status == "active"
                    and (resp.stop_v is None or resp.stop_v == getattr(self, "_stop_version", 0))
                    and (int(getattr(det, "position", pos0)) - pos0) < need_uplink
                    and self.clock() < m_cap
                    and (self.clock() - last_up_t) < m_stall
                ):
                    await asyncio.sleep(0.03)
                    cur_up = int(getattr(det, "position", pos0))
                    if cur_up > last_up:
                        last_up = cur_up
                        last_up_t = self.clock()
        return pb_drained

    async def _harness_tool_round(self, resp: ResponseRecord, epoch: int) -> Continuation | None:
        """Run the round's calls; return the continuation, or None when the reply is finished."""
        h = self.harness
        st = resp.harness
        calls = st.pop("calls")
        st["active_round_has_write"] = any(self._tool_class(c.get("name") or "") == "write" for c in (calls or ()))
        round_reasoning = str(st.pop("round_reasoning", "") or "")
        if not calls:
            # forced text round (see _harness_take_calls): same items, no tools
            if self.session.epoch != epoch:
                return None
            await self._emit("harness.forced_text", response_id=resp.response_id, round=st["round"])
            user_text = await self._harness_user_text(resp.turn_id, 0.0) if resp.kind == "user" else ""
            user_text = st.get("repair_user") or user_text      # controller.repair: the corrected request
            user = [{"type": "user", "text": user_text}] if user_text else []
            from alicization.harness.runtime import Continuation
            return Continuation(items=st["base_items"] + user + st["round_items"], tools=None, round=st["round"])
        mark = st["mark"]
        # (controller.resume.tools_on_resume: a resumed reply's round also carries the held text before its cut)
        round_text = st.pop("round_prefix", "") + "".join(
            c.text for c in resp.clauses[mark:] if not getattr(c, "is_keepalive", False)
        )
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
                                     **({"no_dedupe": True} if st.get("repair") and getattr(self, "_repair", None) is not None
                                        and self._repair.cfg.redo_dedupe else {}))
                if verdict == "run":
                    round_cls = self._tool_round_class(fresh_calls)
                    drained_by_receipt = False
                    # Optional deterministic spoken receipt on silent read-only lookup rounds (default off).
                    # Fires at most once per response, strictly after dedupe + tool_gate, only when audio is not
                    # held by pause_policy/addressee, and awaits TTS send before emitting client_tool.call so
                    # Realtime message items always close cleanly before function_call items open.
                    if (
                        self._tools.receipt
                        and real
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
                        st["receipt_spoken"] = True
                        rcpt_line = self._tools.receipt_text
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
                                pb_deadline = self.clock() + self._tools.receipt_playback_wait_s
                                playback_drained = await self._wait_playback_drain(
                                    resp,
                                    epoch,
                                    target_samples,
                                    already_drained=int(st.get("drained_samples") or 0),
                                    pb_deadline=pb_deadline,
                                )
                                if playback_drained:
                                    st["drained_samples"] = max(int(st.get("drained_samples") or 0), target_samples)
                                    drained_by_receipt = True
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
                            # N4: check liveness before strict playback_undrained so gone/cancelled replies return None.
                            if (
                                self.closed
                                or self.session.epoch != epoch
                                or resp.status != "active"
                                or (resp.stop_v is not None and resp.stop_v != getattr(self, "_stop_version", 0))
                            ):
                                return None
                            # B1: only apply strict undrained block here when TTS actually finished and playback
                            # drain ran; if tts_done=False (slow receipt), fall through to the preamble/slow-receipt
                            # drain branch below so TTS + playback still drain before dispatching tools.
                            if (
                                tts_done
                                and self._tools.preamble_drain_strict
                                and self._tools.receipt_wait_playback
                                and resp.sent_samples > 0
                                and not playback_drained
                            ):
                                verdict, why = "blocked", "playback_undrained"
                            if verdict == "run":
                                late_rcpt = self._tool_gate_recheck(resp, epoch, fresh_calls, round_cls)
                                if late_rcpt == "gone":
                                    return None
                                if late_rcpt is not None:
                                    verdict, why = "blocked", late_rcpt
                    # Drain any model-spoken preamble (or slow receipt) clauses already queued on this
                    # response before dispatching tool calls, preventing assistant speech/tool overlap.
                    if (
                        verdict == "run"
                        and not drained_by_receipt
                        and self._tools.receipt_wait_playback
                        and resp.clauses
                        and (self._tools.preamble_drain_strict or not self._holding())
                        and not self.closed
                        and self.session.epoch == epoch
                        and resp.status == "active"
                        and (resp.stop_v is None or resp.stop_v == getattr(self, "_stop_version", 0))
                    ):
                        snap_clauses = list(resp.clauses)
                        already_drained = int(st.get("drained_samples") or 0)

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
                            pb_deadline = t_pb + self._tools.receipt_playback_wait_s
                            stall_s = self._tools.receipt_playback_stall_s
                            last_done = sum(0 if _clause_tts_pending(c) else 1 for c in snap_clauses)
                            last_tts_prog = t_pb
                            while (
                                not self.closed
                                and self.session.epoch == epoch
                                and resp.status == "active"
                                and (resp.stop_v is None or resp.stop_v == getattr(self, "_stop_version", 0))
                                and any(_clause_tts_pending(c) for c in snap_clauses)
                                and self.clock() < pb_deadline
                                and (stall_s <= 0 or (self.clock() - last_tts_prog) < max(stall_s, 10.0))
                            ):
                                await asyncio.sleep(0.03)
                                cur_done = sum(0 if _clause_tts_pending(c) else 1 for c in snap_clauses)
                                if cur_done > last_done:
                                    last_done = cur_done
                                    last_tts_prog = self.clock()
                            target_samples = max(
                                [resp.sent_samples]
                                + [c.end_sample for c in snap_clauses if c.end_sample is not None]
                            )
                            pb_drained = True
                            if target_samples > 0:
                                pb_drained = await self._wait_playback_drain(
                                    resp,
                                    epoch,
                                    target_samples,
                                    already_drained=already_drained,
                                    pb_deadline=pb_deadline,
                                )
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
                                    strict=bool(self._tools.preamble_drain_strict),
                                )
                            # N4: check liveness before strict playback_undrained so gone/cancelled replies return None.
                            if (
                                self.closed
                                or self.session.epoch != epoch
                                or resp.status != "active"
                                or (resp.stop_v is not None and resp.stop_v != getattr(self, "_stop_version", 0))
                            ):
                                return None
                            if (
                                self._tools.preamble_drain_strict
                                and (
                                    any(_clause_tts_pending(c) for c in snap_clauses)
                                    or (target_samples > already_drained and not pb_drained)
                                )
                            ):
                                verdict, why = "blocked", "playback_undrained"
                            if verdict == "run":
                                late_pb = self._tool_gate_recheck(resp, epoch, fresh_calls, round_cls)
                                if late_pb == "gone":
                                    return None
                                if late_pb is not None:
                                    verdict, why = "blocked", late_pb
                if verdict == "run":
                    tc_kw: dict[str, Any] = {
                        "response_id": resp.response_id,
                        "round": st["round"],
                        "calls": [{"id": c.get("id"), "name": c.get("name")} for c in fresh_calls],
                    }
                    if h.cfg.tool_write_serial:
                        tc_kw["serial"] = True
                    await self._emit("harness.tool_calls", **tc_kw)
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

                        def _on_batch_done(b_out: list[Any]) -> None:
                            done = [o for o in b_out if getattr(o.result, "status", None) not in ("not_run", "duplicate")]
                            if done:
                                st.setdefault("completed_outcomes", []).extend(done)

                        import inspect as _inspect
                        _exec_kw: dict[str, Any] = {"classify": self._tool_class, "before_batch": _before_batch}
                        if "on_batch_done" in _inspect.signature(h.execute).parameters:
                            _exec_kw["on_batch_done"] = _on_batch_done
                        fresh_outcomes = await h.execute(fresh_calls, ctx, **_exec_kw)
                        if "on_batch_done" not in _exec_kw and fresh_outcomes:
                            _on_batch_done(fresh_outcomes)
                        if aborted or len(fresh_outcomes) != len(fresh_calls):
                            self._harness_flush_completed_outcomes(resp)
                            return None
                    else:
                        if dedupe_args:
                            # Mark keys synchronously right at dispatch (never before cancel/block; always before await
                            # so unknown-outcome writes/calls are never auto-re-dispatched).
                            st.setdefault("executed_tool_keys", set()).update(fresh_keys)

                        def _on_batch_done_par(b_out: list[Any]) -> None:
                            done = [o for o in b_out if getattr(o.result, "status", None) not in ("not_run", "duplicate")]
                            if done:
                                st.setdefault("completed_outcomes", []).extend(done)

                        import inspect as _inspect
                        if "on_batch_done" in _inspect.signature(h.execute).parameters:
                            fresh_outcomes = await h.execute(fresh_calls, ctx, on_batch_done=_on_batch_done_par)
                        else:
                            fresh_outcomes = await h.execute(fresh_calls, ctx)
                            if fresh_outcomes:
                                _on_batch_done_par(fresh_outcomes)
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
                        # First call in this round was blocked (not_run), never report it as executed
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
            st["active_round_has_write"] = False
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
            if real:
                st.setdefault("completed_outcomes", []).extend(
                    o for o in outcomes if getattr(o.result, "status", None) not in ("not_run", "duplicate")
                )
            self._harness_flush_completed_outcomes(resp)
            return None                       # superseded by a new user turn / cancellation
        # all calls of the round, then all results: one assistant message with every tool call, then the tool
        # messages (the OpenAI order; brain/chat_messages.items_to_messages would split [call, result, call, result])
        committed_ids = st.setdefault("committed_call_ids", set())
        cur_round = int(st.get("round", 0))
        st["completed_outcomes"] = []
        round_items = [o.items()[0] for o in outcomes] + [o.items()[1] for o in outcomes]
        to_extra = [o for o in outcomes if (cur_round, str(o.call.get("id") or "")) not in committed_ids]
        extra_round_items = [o.items()[0] for o in to_extra] + [o.items()[1] for o in to_extra]
        for o in to_extra:
            cid = str(o.call.get("id") or "")
            if cid:
                committed_ids.add((cur_round, cid))
        for it in extra_round_items:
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
        # client_tools.denied_reply: fixed (every call a declined client tool)
        fixed = await self._harness_denied_reply(resp, outcomes)
        if fixed is not None:
            return fixed
        if (round_text and round_text.rstrip()[-1:] in SENTENCE_END
                and all(self._quiet_outcome(o) for o in outcomes)):
            # The round already spoke a full sentence and only executed a quiet acknowledgment tool:
            # the result adds nothing new to say; skipping continuation avoids repeating the confirmation.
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
            # With tool_dedupe=name_args or exclude_used_tools=false, keep tools offered across rounds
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
        return None

    async def _askback_supply_ack(self, resp: ResponseRecord, outcomes: list[Any], round_text: str) -> Continuation | None:
        return None

    def _quiet_outcome(self, o: Any) -> bool:
        """A tool result that needs no spoken follow-up after a whole sentence. With stale_results.explicit_cancel
        a successful task_stop is one too: once confirmed in the preamble, skip redundant continuation.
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
        if r.kind == "user" and r.harness is not None:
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
        if (r.status == "completed" and ack.get("reason") == "ended" and r.rendered_samples > 0
                and not r.playback_unknown):
            q.mark_delivered(nid)
            n = q.get(nid)
            if n is not None:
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
            q.mark_undelivered(nid, reason)

    def _harness_stopped_note(self, nid: str) -> bool:
        """``stop_phrases``: the notification's task was cancelled by the user (a stop, a cancel phrase, task_stop)."""
        h = self.harness
        if not h.stale_cfg.get("stop_phrases"):
            return False
        n = h.notifications.get(nid)
        t = h.ledger.get((n.envelope.get("task_id") if n is not None else "") or "")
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
        r = h.on_user_stop(turn_id=turn_id, text=text, prev_turn=self._harness_prev_user_turn(turn_id))
        if worker and h.stop_of(turn_id) is not None:
            # the cascade brain acted on the stop itself: the fixed stop_reply line for a bare stop (no LLM call), or
            # only the request after the stop words given to the LLM (stop_redirect: rest)
            self.session.log("harness.stop_worker", turn_id=turn_id, worker_intent=worker)
        if r is None:
            return
        fields = {("stop_kind" if k == "kind" else k): v for k, v in r.items() if k != "turn_id"}
        self.session.log("harness.stop", turn_id=turn_id, source=source, **fields)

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
            self._harness_check_stop(item.turn_id, item.text, "transcript")    # stale_results.stop_phrases
        # a user turn whose reply settled before its transcript arrived (stale_results): judged now
        self.harness.on_user_text(item.turn_id, item.text, unclear=item.status == "unclear")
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

    def _harness_flush_completed_outcomes(self, resp: ResponseRecord | None) -> int:
        """Idempotently flush already-executed tool call/result pairs from an interrupted or superseded round into
        ``resp.extra_items`` before ``apply_final_ack``. Gated on ``thinking_safe_duplex`` to preserve default
        parity. Satisfies session.py's invariant: executed tools happened and must remain visible to subsequent turns."""
        if not self.cfg.thinking_safe_duplex or resp is None or not isinstance(resp.harness, dict):
            return 0
        st = resp.harness
        raw = list(st.get("completed_outcomes") or ())
        if not raw:
            return 0
        if resp.final_ack is not None:
            st["completed_outcomes"] = []
            self.session.log(
                "harness.flush_after_settle_skipped",
                response_id=resp.response_id,
                n_outcomes=len(raw),
            )
            return 0
        committed_ids = st.setdefault("committed_call_ids", set())
        cur_round = int(st.get("round", 0))
        pending = []
        for o in raw:
            if getattr(o.result, "status", None) in ("not_run", "duplicate"):
                continue
            cid = str((o.call or {}).get("id") or "")
            if cid and (cur_round, cid) in committed_ids:
                continue
            pending.append(o)
            if cid:
                committed_ids.add((cur_round, cid))
        st["completed_outcomes"] = []
        if not pending:
            return 0
        # OpenAI / DeepSeek paired order: all assistant tool_calls first, then matching tool_results.
        round_items = [o.items()[0] for o in pending] + [o.items()[1] for o in pending]
        mark = int(st.get("mark", len(resp.clauses)))
        for it in round_items:
            h_item = HistoryItem(
                it["type"],
                "",
                resp.turn_id,
                data={k: v for k, v in it.items() if k != "type"},
            )
            resp.extra_items.append((mark, h_item))
        return len(pending)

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
                await self.maybe_announce()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                log.exception("announcement failed")

    async def maybe_announce(self) -> bool:
        """Start announcing the oldest queued notification if the floor is free. Returns True if started."""
        h = self.harness
        if h is None or not self.floor_free():
            return False
        n = h.next_ready()
        if n is None:
            return False
        self._hold = None
        self._gen_task = asyncio.create_task(self._generate(n.notification_id, None, 0, injected=n))
        return True

    async def _harness_speech_started(self) -> bool:
        """The user started talking before an announcement made a sound: drop it (``_harness_on_settle`` queues it
        again). That includes an announcement whose text is all out while the TTS has not sent its first frame
        (gen_state idle): left running it was superseded by the user's turn without ever being closed."""
        resp = self._unsent_reply()
        if resp is not None and resp.kind == "notification":
            await self._cancel_generation(reason="user_speech_before_announcement")
            return True
        return False
