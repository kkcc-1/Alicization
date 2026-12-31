"""Live Canvas on the controller (harness/canvas): the thin part that touches the socket and the floor.

Everything here is inert unless the conversation's ``HarnessRuntime.canvas_on`` is true. The canvas logic itself
(boards, pages, progress, steering) lives in ``alicization.harness.canvas`` and never imports this module or the
reply worker; what it needs to know about who is speaking it gets through ``FloorView`` below, the one place
that reads the controller's speech state for it.

Client messages (plain JSON next to the protocol, like ``proactive.*``):

* ``canvas.fetch {canvas_id, page, rev?, id?}`` -> ``canvas.page {canvas_id, page, rev, id, html}``, or the same
  with ``missing: true`` and no ``html`` when that page is not there (any more) as asked for. The page is looked
  up under this conversation's user id only, so one user can never fetch another's canvas.

Server events: ``canvas.boards {boards: [...]}`` - a full snapshot of this user's recent canvases, first when it is
known whose conversation this is (``session.update.user_id``, or the first words of a user who names none), then
whenever one of them changes (the browser keeps the highest ``revision`` per canvas and drops anything older).
``canvas.themes {default, categories: [{id, name, palettes: [{id, ref, name, rating, dots, vars}]}]}`` - once a
session, with the built-in theme: the palettes a page can be shown in (``harness/canvas/palettes.py``).
``canvas.draft {canvas_id, id, page, seq, html}`` - a page the built-in page builder is writing, as far as it has
come: a document that can do nothing (``harness/canvas/render.py``), shown until the page itself is there.
"""

from __future__ import annotations

import logging
from typing import Any

log = logging.getLogger(__name__)

CANVAS_CLIENT_EVENTS = ("canvas.fetch", "canvas.state", "canvas.action")


class FloorView:
    """What the canvas may know about the conversation's floor. Reads the controller, changes nothing."""

    def __init__(self, ctl: Any):
        self._ctl = ctl

    def now(self) -> float:
        return float(self._ctl.clock())

    def free(self) -> bool:
        """Nobody is speaking or about to, and nothing forbids her to begin."""
        return bool(self._ctl.floor_free()) and not self.stopped()

    def stopped(self) -> bool:
        """The user pressed "stop the reply" and has not begun a new turn since: the controller lets nothing
        speak that was not asked for (``_stop_blocks``; only with the keys that turn it on)."""
        blocks = getattr(self._ctl, "_stop_blocks", None)
        return bool(blocks(None, injected=True)) if blocks is not None else False

    def quiet_s(self) -> float:
        """Since the user last made a sound."""
        return max(0.0, self.now() - float(getattr(self._ctl, "_last_input_at", 0.0) or 0.0))

    def since_assistant_s(self) -> float:
        """Since the assistant's last audible reply finished playing."""
        return max(0.0, self.now() - float(getattr(self._ctl, "_harness_play_end", float("-inf"))))

    def user_idle_s(self) -> float:
        """Since the user last verifiably spoke to the assistant (the presence gate's clock)."""
        pg = getattr(getattr(self._ctl, "harness", None), "presence_gate", None)
        return float(pg.user_idle_s()) if pg is not None else 0.0

    def speech_seq(self) -> int:
        """Counts every time the user starts to speak: unchanged = the user has not spoken since."""
        return int(getattr(self._ctl, "_sp_n", 0) or 0)

    def turn_speech_seq(self, turn_id: str) -> int | None:
        """``speech_seq`` as it was when that user turn ended (the tool gate's mark), None if not known."""
        return getattr(self._ctl, "_tool_sp_base", {}).get(turn_id)

    def suppressed(self) -> bool:
        """No small talk now: the user asked not to be disturbed, or a crisis tier is active."""
        # the scheduler holds the live setting, but exists only with live outreach; the config is always there
        sched = getattr(self._ctl, "_proactive_scheduler", None)
        for cfg in (getattr(sched, "cfg", None), getattr(self._ctl, "_proactive_cfg", None)):
            if bool(getattr(cfg, "dnd", False)):
                return True
        return self.crisis()

    def crisis(self) -> bool:
        """A crisis tier is active: nothing goes on by itself, not even what the user asked for earlier (a
        walkthrough). "Do not disturb" alone does not hold that back."""
        fn = getattr(self._ctl, "_companion_effective_crisis_tier", None)
        try:
            return bool(callable(fn) and fn() >= 2)
        except Exception:  # noqa: BLE001
            return False


class CanvasHooks:
    """Mixin for ``DuplexController``."""

    def _canvas_on(self) -> bool:
        h = getattr(self, "harness", None)
        return bool(h is not None and getattr(h, "canvas_on", False))

    async def _canvas_push(self) -> None:
        """``canvas.boards``, once it is known whose conversation this is. A socket that has just connected is
        the anonymous user until its ``session.update`` names one: that user's boards are not this client's, and
        a browser that comes back after a lost connection would take their list (most often empty) for the news
        that its own canvases are gone."""
        if self._canvas_on() and not self.closed and getattr(self, "_canvas_whose", False):
            if not getattr(self, "_canvas_themes_sent", False):
                # once a session, before the first boards: the palettes the panel may show pages in
                self._canvas_themes_sent = True
                themes = self.harness.canvas_themes()
                if themes:
                    self.session.log("canvas.themes", default=themes.get("default"))
                    await self.sink.send_event({"type": "canvas.themes", "session_id": self.session.session_id,
                                                "instance_id": self.session.instance_id, "t": self.clock(), **themes})
            await self._emit("canvas.boards", **self.harness.canvas_boards())

    def _canvas_user_said(self) -> None:
        """It is known whose conversation this is: ``session.update`` named the user (also the one the server
        took it for), or the user began to talk without saying. Their boards go out, also when there are none:
        the panel waits for them before it speaks of its screen."""
        if getattr(self, "_canvas_whose", False):
            return
        self._canvas_whose = True
        if self._canvas_on():
            self.harness._changed("canvas")

    def _canvas_attach(self) -> None:
        """Give the conversation's canvas the one object it may read the floor through."""
        cs = getattr(self.harness, "canvas_session", None) if self._canvas_on() else None
        if cs is not None:
            cs.floor = FloorView(self)

    async def _canvas_push_views(self) -> None:
        """``canvas.view``: what the panel should show now (a spoken command or ``canvas_control`` asked)."""
        cs = getattr(self.harness, "canvas_session", None) if self._canvas_on() else None
        if cs is None or self.closed:
            return
        evs = cs.drain_views()
        if evs and not getattr(self, "_canvas_whose", False):
            # a view for a client that has named no user: they are talking by now (a command of their first turn
            # heard early, a tool call of its reply), so they are who the server takes them for. Their boards go
            # first: the panel drops a view of a canvas it has not heard of.
            self._canvas_whose = True
            await self._canvas_push()
        for ev in evs:
            await self._emit("canvas.view", **ev)

    async def _canvas_push_drafts(self) -> None:
        """``canvas.draft``: a page as far as it is written, for the panel to show until the page itself is
        there. To a client that has named its user and been sent that user's boards only; the others' drafts are
        dropped (the next one of a page is a quarter of a second away)."""
        cs = getattr(self.harness, "canvas_session", None) if self._canvas_on() else None
        if cs is None or self.closed:
            return
        evs = cs.drain_drafts()
        if not getattr(self, "_canvas_whose", False):
            return
        for ev in evs:
            # (like a page: the document goes to the browser and not into the session log)
            self.session.log("canvas.draft", **{k: v for k, v in ev.items() if k != "html"}, chars=len(ev.get("html") or ""))
            await self.sink.send_event({"type": "canvas.draft", "session_id": self.session.session_id,
                                        "instance_id": self.session.instance_id, "t": self.clock(), **ev})

    def _canvas_tick(self) -> None:
        """Once per harness poll: run what waited for the user to be clearly done (a page deletion)."""
        cs = getattr(self.harness, "canvas_session", None) if self._canvas_on() else None
        if cs is None:
            return
        for done in cs.tick():
            self.session.log("canvas.command", **done)

    def _canvas_progress(self) -> None:
        """The floor is free and the next notification is about to be picked (``maybe_announce``)."""
        cs = getattr(self.harness, "canvas_session", None) if self._canvas_on() else None
        if cs is not None:
            cs.progress_tick()

    def _canvas_lecture(self) -> None:
        """The floor is free (``maybe_announce``): maybe the next point of a walkthrough of the pages."""
        cs = getattr(self.harness, "canvas_session", None) if self._canvas_on() else None
        if cs is not None:
            cs.lecture_tick()

    def _canvas_lecture_on(self) -> bool:
        cs = getattr(self.harness, "canvas_session", None) if self._canvas_on() else None
        return cs is not None and cs.lecture.active()

    def _canvas_early_text(self) -> bool:
        """Whether this turn's words are wanted before its reply is written (the controller then asks the brain
        for its early transcript and patches the reminder): for a short spoken command, and, commands on or
        off, for a "stop" said while she walks the user through the pages."""
        return self._canvas_on() and (bool(self.harness.canvas_cfg["commands"]["enabled"]) or self._canvas_lecture_on())

    def _canvas_promised_call(self, resp: Any, result: Any) -> dict[str, Any] | None:
        """The ``handoff`` this reply said it was making and did not make (harness/canvas/promise.py), or None.
        It carries the user's own words: to the canvas on the screen when there is one, else as a new one. Only
        for the first round of a reply to a real user turn that was heard whole and offered the tools."""
        if not self._canvas_on() or getattr(resp, "kind", "") != "user" or result.tool_calls:
            return None
        st = resp.harness
        cs = getattr(self.harness, "canvas_session", None)
        if not isinstance(st, dict) or cs is None or st.get("brain_no_tools") or st.get("promised_call") \
                or getattr(result, "cancelled", False):
            return None
        state, heard = self._harness_user_transcript_state(resp.turn_id)
        if state != "done":
            return None
        if cs.command_of(resp.turn_id) is not None:
            # a spoken page command acted on these words (a turn of the page, a page taken out and its short
            # wait): "好的，这就删掉这一页" confirms that, and a call on top would do it twice
            return None
        stop_of = getattr(self.harness, "stop_of", None)
        if callable(stop_of) and (stop_of(resp.turn_id) or {}).get("kind") == "bare":
            # the words took something back and asked for nothing ("取消第二页的生成"): there is nothing to hand
            # over, whatever her answer sounds like ("好的，我马上取消")
            return None
        from alicization.harness.canvas.promise import promised
        said = "".join(c.text or "" for c in resp.clauses[st.get("mark", 0):])
        if not promised(said, heard):
            return None
        import uuid
        args: dict[str, Any] = {"instruction": heard.strip()[:400]}
        board = cs.shown()
        if board is not None and board.task_ids:
            args["task_id"] = board.task_ids[-1]
        else:
            args["deliverable"] = "canvas"
        st["promised_call"] = True
        self.session.log("harness.promised_call", turn_id=resp.turn_id, response_id=resp.response_id,
                         said=said[:120], task_id=args.get("task_id"))
        return {"id": "call_" + uuid.uuid4().hex[:24], "name": "handoff", "arguments": args}

    def _canvas_took_words(self, turn_id: str, text: str) -> bool:
        """Were this turn's words for the canvas and not about the work behind it? The user's "stop" while she
        walks them through the pages is for the walkthrough: it is held, and the pages still being made go on. A
        page command is a page command, also in words the harness reads as a request taken back."""
        cs = getattr(self.harness, "canvas_session", None) if self._canvas_on() else None
        return cs is not None and cs.took_words(turn_id, text)

    def _canvas_settle_note(self, r: Any, n: Any) -> None:
        """The reply that carried one of the canvas's own notifications settled (a progress line, a point of a
        walkthrough). Unlike a result these are never queued again: what nobody heard is written anew, from the
        board or the cursor as it is then."""
        ack = r.final_ack or {}
        heard = not (r.first_audio_sent_at is None and r.rendered_samples == 0 and not r.playback_unknown)
        completed = (r.status == "completed" and ack.get("reason") == "ended" and r.rendered_samples > 0
                     and not r.playback_unknown)
        q = self.harness.notifications
        if completed:
            q.mark_delivered(n.notification_id)
        else:
            q.mark_undelivered(n.notification_id, "barge_in" if heard else "cancelled_before_audio")
        cs = getattr(self.harness, "canvas_session", None)
        if cs is None:
            return
        # nobody heard it, and the user did not cut it off: the reply failed (the reply model, the voice) or was
        # over without a sound. Tried again, but not at the next poll (CanvasSession._settled).
        faulty = not heard and r.status != "cancelled"
        if n.kind == "task_progress":
            cs.progress_settled(n, heard=heard, faulty=faulty)
        else:
            cs.lecture_settled(n, completed=completed, heard=heard, spoken=r.rendered_text()[0], faulty=faulty)

    def _canvas_user_text(self, turn_id: str | None, text: str | None) -> None:
        """A user turn's words at commit: the fallback for a brain whose reply started before they were known."""
        self._canvas_user_said()        # (a client that talks without naming a user is the one it is taken for)
        cs = getattr(self.harness, "canvas_session", None) if self._canvas_on() else None
        if cs is not None and turn_id and text:
            cs.on_command(turn_id, text)

    async def on_canvas_message(self, raw: dict[str, Any]) -> None:
        """One ``canvas.*`` client message. Unknown or malformed ones are answered with ``error``, never raised."""
        if not self._canvas_on():
            await self._emit("error", code="canvas_disabled", message="the canvas is not enabled")
            return
        kind = raw.get("type")
        try:
            if kind == "canvas.fetch":
                await self._canvas_fetch(raw)
            elif kind == "canvas.state":
                self._canvas_state(raw)
            elif kind == "canvas.action":
                await self._canvas_action(raw)
        except Exception:  # noqa: BLE001 - a bad client message must not end the conversation
            log.exception("canvas message failed: %s", kind)
            await self._emit("error", code="canvas_error", message=f"{kind} could not be handled")

    async def _canvas_fetch(self, raw: dict[str, Any]) -> None:
        h = self.harness
        cid, page, rev, pid = raw.get("canvas_id"), raw.get("page"), raw.get("rev"), raw.get("id")
        if not isinstance(cid, str) or isinstance(page, bool) or not isinstance(page, int):
            await self._emit("error", code="bad_event", message="canvas.fetch needs canvas_id and page")
            return
        rev = rev if isinstance(rev, int) and not isinstance(rev, bool) else None
        pid = pid[:40] if isinstance(pid, str) and pid else None
        doc = h.agent_host.canvas_document(h.user_id, cid, page, rev, pid)
        if doc is None:
            await self._emit("canvas.page", canvas_id=cid, page=page, rev=rev, missing=True, **({"id": pid} if pid else {}))
            return
        html, got, got_id = doc
        # not through _emit: the session log must not carry the page itself
        self.session.log("canvas.page", canvas_id=cid, page=page, rev=got, id=got_id, chars=len(html))
        await self.sink.send_event({"type": "canvas.page", "session_id": self.session.session_id,
                                    "instance_id": self.session.instance_id, "t": self.clock(),
                                    "canvas_id": cid, "page": page, "rev": got, "id": got_id, "html": html})

    def _canvas_state(self, raw: dict[str, Any]) -> None:
        """What the user sees (page, headings, selection): kept for the next turn's reminder."""
        fn = getattr(self.harness, "on_canvas_state", None)
        if fn is not None:
            fn(raw)

    async def _canvas_action(self, raw: dict[str, Any]) -> None:
        fn = getattr(self.harness, "on_canvas_action", None)
        if fn is not None:
            r = fn(raw)
            if r is not None:
                await self._emit("canvas.action", **r)


__all__ = ["CANVAS_CLIENT_EVENTS", "CanvasHooks", "FloorView"]
