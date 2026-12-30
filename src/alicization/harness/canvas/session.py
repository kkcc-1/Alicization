"""One conversation's side of the canvas: what is on the user's screen, and acting on it.

``HarnessRuntime`` owns one ``CanvasSession`` when the canvas is on. It keeps the latest ``canvas.state`` the
browser reported, turns short spoken commands and the ``canvas_control`` tool into ``canvas.view`` events, and
writes the reminder line that tells the reply model what the user is looking at.

Two kinds of spoken command:

* turning pages and pausing only change what is shown; they act the moment the utterance is known.
* deleting a page changes the canvas. Like every write in this harness it must not run on a half-finished
  sentence, so it waits (``commands.write_hold_ms`` of silence) and is dropped if the user starts speaking again
  before that; the reply model is told that the page is about to go, not that it is gone.

The floor (who is speaking, since when) is read through the object the controller puts into ``floor``; without
one, nothing that needs timing is done.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Any

from alicization.harness.canvas.announcer import KIND as PROGRESS_KIND, ProgressAnnouncer
from alicization.harness.canvas.board import Board
from alicization.harness.canvas.commands import (LECTURE_ACTIONS, WRITE_ACTIONS, CanvasCommand, note_text,
                                                 parse_command, sanitize_state, screen_line)

log = logging.getLogger(__name__)

CANVAS_KINDS = (PROGRESS_KIND,)                 # the notification kinds that are the canvas's own
TOOL_ACTIONS = ("show", "hide", "goto", "next", "prev", "present", "pause", "resume")   # what the reply model may ask
CONTROL_ACTIONS = (*TOOL_ACTIONS, "first", "last")                                      # + what a spoken command may
_TURNS_KEPT = 64


class CanvasSession:
    def __init__(self, runtime: Any, cfg: dict[str, Any]):
        self.rt = runtime
        self.cfg = cfg
        self.floor: Any = None                       # core.canvas_hooks.FloorView, set by the controller
        self.state: dict[str, Any] | None = None     # the newest canvas.state, sanitized
        self._seq = -1
        self._views: list[dict[str, Any]] = []       # canvas.view events waiting to be sent
        self._turns: OrderedDict[str, dict[str, Any] | None] = OrderedDict()   # turn id -> what its command did
        self._pending: list[dict[str, Any]] = []     # page deletions waiting for the user to be clearly done
        self._after: list[dict[str, Any]] = []       # what became of them: told to the reply model on the next turn
        self.lecture = "idle"                        # idle | playing | paused
        self.lecture_canvas: str | None = None
        self.events: list[dict[str, Any]] = []       # what commands did (newest last, bounded): for the session log
        self.announcer = ProgressAnnouncer(cfg["progress"])

    def reset(self) -> None:
        """Another user from here on: nothing known about the previous one's screen or requests may stay."""
        self.state, self._seq = None, -1
        self._views.clear(), self._turns.clear(), self._pending.clear(), self._after.clear(), self.events.clear()
        self.lecture, self.lecture_canvas = "idle", None
        self.announcer.reset()
        # (results and permission requests are taken out by the runtime; these two kinds are the canvas's own)
        self.rt.notifications.drop(lambda n: n.kind in CANVAS_KINDS, reason="user_switched")

    # ------------------------------------------------------------------ boards
    @property
    def _host(self) -> Any:
        return self.rt.agent_host

    def _board(self, canvas_id: str | None) -> Board | None:
        return self._host.canvas_board(self.rt.user_id, canvas_id) if canvas_id else None

    def shown(self) -> Board | None:
        """The canvas on the user's screen right now, if any."""
        s = self.state
        return self._board(s["canvas_id"]) if s and s.get("visible") and s.get("canvas_id") else None

    def _openable(self) -> Board | None:
        """A canvas worth opening: the one that was shown last, else the newest one with a finished page."""
        last = self._board(self.state.get("canvas_id")) if self.state else None
        if last is not None and last.pages:
            return last
        for b in self._host.canvas_boards(self.rt.user_id):
            if any(p.ready for p in b.pages):
                return b
        return None

    def _page_index(self, b: Board) -> int:
        s = self.state
        i = s.get("page") if s and s.get("canvas_id") == b.canvas_id and isinstance(s.get("page"), int) else 0
        return max(0, min(i, max(0, len(b.pages) - 1)))

    # ------------------------------------------------------------------ from the browser
    def on_state(self, raw: Any) -> bool:
        """``canvas.state``. False when the message was not used (malformed, older than the one already held)."""
        s = sanitize_state(raw)
        if s is None or (s["seq"] and s["seq"] <= self._seq):
            return False
        self._seq = max(self._seq, s["seq"])
        if s["canvas_id"] and self._board(s["canvas_id"]) is None:
            s["canvas_id"], s["visible"] = None, False          # not this user's canvas: nothing is "shown"
        touched = s.pop("interacted")
        self.state = s
        if touched:
            self._touched()
        return True

    def on_action(self, raw: Any) -> dict[str, Any]:
        """``canvas.action`` from the panel's own buttons."""
        action = raw.get("action") if isinstance(raw, dict) else None
        self._touched()
        if action == "close":
            if self.state is not None:
                self.state["visible"] = False
            return {"status": "ok", "action": "close"}
        return {"status": "ignored", "action": str(action)[:40]}

    def _touched(self) -> None:
        pg = getattr(self.rt, "presence_gate", None)
        if pg is not None:
            pg.mark_user_active()                    # a click on the page is the user being here

    # ------------------------------------------------------------------ to the browser
    def _view(self, b: Board, *, page: int | None = None, reason: str, step: int | None = None,
              visible: bool | None = None) -> None:
        ev: dict[str, Any] = {"canvas_id": b.canvas_id, "reason": reason}
        if page is not None:
            ev["page"] = page
        if step:
            ev["step"] = step
        if visible is not None:
            ev["visible"] = visible
        self._views.append(ev)
        # what is shown follows at once, so a second command before the browser's next report still adds up
        st = dict(self.state or {"title": "", "headings": [], "selection": "", "focus": None, "mode": "main", "rev": None})
        st["canvas_id"] = b.canvas_id
        if visible is not None:
            st["visible"] = visible
        if page is not None and page != st.get("page"):
            st.update(page=page, title="", headings=[], selection="", focus=None)
        self.state = st
        self.rt._changed("canvas_view")

    def drain_views(self) -> list[dict[str, Any]]:
        out, self._views = self._views, []
        return out

    # ------------------------------------------------------------------ acting
    def control(self, action: str, page: int | None = None, *, reason: str = "tool") -> dict[str, Any]:
        """Show / hide / turn pages / start, pause or continue the walkthrough. ``page`` is 1-based."""
        if action not in CONTROL_ACTIONS:
            return {"status": "error", "error": f"unknown action {action!r}"}
        if action in ("pause", "resume"):
            if self.lecture == "idle":
                return {"status": "not_active", "note": "no walkthrough is running"}
            self.lecture = "paused" if action == "pause" else "playing"
            return {"status": "ok", "lecture": self.lecture}
        b = self.shown()
        if action == "hide":
            if b is None:
                return {"status": "ok", "note": "no canvas was shown"}
            self._view(b, reason=reason, visible=False)
            return {"status": "ok", "canvas_id": b.canvas_id, "visible": False}
        if b is None and reason == "tool":
            b = self._openable()                     # the model may open a canvas; a spoken page command may not
        if b is None or not b.pages:
            return {"status": "not_found", "note": "there is no canvas to show"}
        total = len(b.pages)
        cur = self._page_index(b)
        if action in ("show", "present"):
            want = cur if page is None else page - 1
        elif action == "goto":
            if page is None:
                return {"status": "error", "error": "goto needs a page"}
            want = page - 1
        else:
            want = {"next": cur + 1, "prev": cur - 1, "first": 0, "last": total - 1}[action]
        if not 0 <= want < total:
            edge = "first" if want < 0 else "last"
            return {"status": "out_of_range", "canvas_id": b.canvas_id, "page": want + 1, "total": total, "edge": edge,
                    "stepped": action in ("next", "prev")}
        self._view(b, page=want, reason=reason, visible=True)
        out = {"status": "ok", "canvas_id": b.canvas_id, "page": want + 1, "total": total, "title": b.pages[want].title,
               "ready": b.pages[want].ready}
        if action == "present":
            self.lecture, self.lecture_canvas = "playing", b.canvas_id
            out["lecture"] = self.lecture
        return out

    def tool_control(self, turn_id: str | None, action: str, page: int | None = None) -> dict[str, Any]:
        """``canvas_control`` from the reply model. The user's own words may already have done it in this turn
        (a spoken command), or may still be about to (a reply written before they were known): one turn moves
        the view once, whoever comes first."""
        hit = self._turns.get(turn_id) if turn_id else None
        if hit is not None and action not in ("hide", "present"):
            return {"status": "ok", "already_done": True, "note": "this was already done at the user's word; do not repeat it"}
        r = self.control(action, page, reason="tool")
        if turn_id and r["status"] == "ok":
            self._turns.setdefault(turn_id, None)
        return r

    def on_command(self, turn_id: str, text: str) -> dict[str, Any] | None:
        """A user utterance that may be a canvas command. Acts at most once per turn; None = not a command here
        (no canvas is shown and no walkthrough runs, or the words are not one)."""
        if not turn_id or not self.cfg["commands"]["enabled"]:
            return None
        if turn_id in self._turns:
            return self._turns[turn_id]
        out = self._run_command(turn_id, parse_command(text))
        self._turns[turn_id] = out
        while len(self._turns) > _TURNS_KEPT:
            self._turns.popitem(last=False)
        if out is not None:
            self.events.append({"turn_id": turn_id, **{k: v for k, v in out.items() if k != "vars"}})
            del self.events[:-_TURNS_KEPT]
            log.info("canvas command turn=%s %s", turn_id, out.get("note"))
        return out

    def _run_command(self, turn_id: str, cmd: CanvasCommand | None) -> dict[str, Any] | None:
        if cmd is None:
            return None
        if cmd.action in LECTURE_ACTIONS:
            if self.lecture == "idle":
                return None
            self.control(cmd.action, reason="command")
            return {"action": cmd.action, "canvas_id": self.lecture_canvas, "note": "paused" if cmd.action == "pause" else "resumed",
                    "vars": {}}
        b = self.shown()
        if b is None:
            return None
        total = len(b.pages)
        if cmd.action in WRITE_ACTIONS:
            index = self._page_index(b) if cmd.page is None else cmd.page - 1
            if not 0 <= index < total:
                return {"action": "delete", "canvas_id": b.canvas_id, "note": "delete_range",
                        "vars": {"page": index + 1, "total": total}}
            if self.floor is None:
                return None                          # no way to tell that the user has finished: leave it to the model
            p = b.pages[index]
            # "the user has not spoken since" counts from the end of this turn's own speech. When the words are
            # only known late (at commit), the user may already be speaking again: then it is not done at all.
            mark = self.floor.turn_speech_seq(turn_id)
            if mark is not None and self.floor.speech_seq() != mark:
                self._after.append({"origin": turn_id, "told": None, "key": "delete_dropped", "vars": {}})
                return {"action": "delete", "canvas_id": b.canvas_id, "note": "delete_dropped", "vars": {}}
            self._pending = [x for x in self._pending if x["canvas_id"] != b.canvas_id or x["page_id"] != p.page_id]
            self._pending.append({"turn_id": turn_id, "canvas_id": b.canvas_id, "page_id": p.page_id,
                                  "speech": self.floor.speech_seq() if mark is None else mark, "at": self.floor.now()})
            return {"action": "delete", "canvas_id": b.canvas_id, "note": "delete_pending", "pending": True,
                    "vars": {"page": index + 1, "title": p.title or "-"}}
        r = self.control(cmd.action, cmd.page, reason="command")
        if r["status"] == "ok":
            return {"action": cmd.action, "canvas_id": b.canvas_id, "note": "moved", "vars": {"page": r["page"]}}
        if r["status"] == "out_of_range":
            if r["stepped"]:
                return {"action": cmd.action, "canvas_id": b.canvas_id, "note": "edge", "vars": {"which": r["edge"]}}
            return {"action": cmd.action, "canvas_id": b.canvas_id, "note": "range", "vars": {"page": r["page"], "total": total}}
        return None

    # ------------------------------------------------------------------ progress (announcer.py)
    def progress_tick(self) -> Any:
        """The floor is free and the next notification is about to be picked: maybe queue a word about progress."""
        if self.floor is None:
            return None
        s = self.state
        visible = s["canvas_id"] if s and s.get("visible") else None
        return self.announcer.poll(self._host.canvas_boards(self.rt.user_id), self.floor, visible=visible,
                                   queue=self.rt.notifications, lang=self.rt.reply_language)

    def progress_settled(self, n: Any, *, heard: bool) -> None:
        if self.floor is not None:
            self.announcer.on_settled(n, heard=heard, now=self.floor.now())

    def progress_asked(self) -> None:
        """The reply model just looked up how the background work is going, to tell the user."""
        if self.floor is not None:
            self.announcer.on_asked(self._host.canvas_boards(self.rt.user_id), self.floor.now())

    def task_ended(self, canvas_id: str | None) -> None:
        if canvas_id:
            self.announcer.on_terminal(canvas_id, self.rt.notifications)

    def tick(self) -> list[dict[str, Any]]:
        """Once per harness poll. Runs the page deletions whose wait is over and forgets the ones the user spoke
        over (returns what ran); lets the announcer see the boards."""
        if self.floor is not None:
            self.announcer.observe(self._host.canvas_boards(self.rt.user_id), self.floor.now())
        if not self._pending or self.floor is None:
            return []
        hold_s = self.cfg["commands"]["write_hold_ms"] / 1000.0
        done: list[dict[str, Any]] = []
        keep: list[dict[str, Any]] = []
        for x in self._pending:
            if self.floor.speech_seq() != x["speech"]:
                self.events.append({"turn_id": x["turn_id"], "action": "delete", "note": "dropped_user_spoke"})
                self._after.append({"origin": x["turn_id"], "told": None, "key": "delete_dropped", "vars": {}})
                continue
            if self.floor.now() - x["at"] < hold_s or self.floor.quiet_s() < hold_s:
                keep.append(x)
                continue
            b = self._board(x["canvas_id"])
            index = next((p.index for p in b.pages if p.page_id == x["page_id"]), None) if b is not None else None
            if index is None:
                continue
            gone = self._host.delete_canvas_page(self.rt.user_id, x["canvas_id"], index)
            if gone is None:
                continue
            done.append({"turn_id": x["turn_id"], "action": "delete", "canvas_id": x["canvas_id"], "page": index + 1,
                         "note": "deleted", "title": gone.title})
            self._after.append({"origin": x["turn_id"], "told": None, "key": "deleted",
                                "vars": {"page": index + 1, "title": gone.title or "-"}})
            # the browser follows the board by itself (frames go with the page id); what this side believes is on
            # screen moves with it, so a command before the browser's next report still counts from the right page
            s = self.state
            if s and s.get("canvas_id") == x["canvas_id"] and isinstance(s.get("page"), int) and s["page"] >= index:
                if s["page"] == index:
                    s.update(title="", headings=[], selection="", focus=None)
                s["page"] = max(0, min(s["page"] - (1 if s["page"] > index else 0), len(b.pages) - 1))
        self._pending = keep
        del self._after[:-8]
        self.events.extend(done)
        del self.events[:-_TURNS_KEPT]
        return done

    # ------------------------------------------------------------------ what the reply model reads
    def reminder(self, lang: str, turn_id: str | None = None, user_text: str | None = None) -> str | None:
        """The screen line of a turn. Reading it for a user turn is also the moment a spoken command acts: the
        utterance is known and the reply has not been written yet."""
        hit = self.on_command(turn_id, user_text) if turn_id and user_text else self._turns.get(turn_id or "")
        notes = [note_text(lang, a["key"], **a["vars"]) for a in self._outcomes(turn_id)]
        if hit is not None:
            notes.append(note_text(lang, hit["note"], **hit["vars"]))
        b = (self._board(hit.get("canvas_id")) if hit is not None else None) or self.shown()
        if b is None and notes:
            b = self._openable()
        return screen_line(b, self.state, lang=lang, notes=notes)

    def _outcomes(self, turn_id: str | None) -> list[dict[str, Any]]:
        """What became of earlier deletions, for the first user turn after them (asked again for that turn: the
        same; a later turn: no longer)."""
        if not turn_id:
            return []
        self._after = [a for a in self._after if a["told"] in (None, turn_id)]
        out = [a for a in self._after if a["origin"] != turn_id]
        for a in out:
            a["told"] = turn_id
        return out


__all__ = ["CONTROL_ACTIONS", "TOOL_ACTIONS", "CanvasSession"]
