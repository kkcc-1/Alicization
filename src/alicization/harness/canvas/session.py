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

Two more things pass through here on their way to the panel and are nothing the reply model reads: drafts of pages
that are being written (``on_draft``), and the one page turn that follows a change request to the page it brought
(``follow``).
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Any

from alicization.harness.canvas.announcer import KIND as PROGRESS_KIND, ProgressAnnouncer
from alicization.harness.canvas.board import Board
from alicization.harness.canvas.commands import (LECTURE_ACTIONS, WRITE_ACTIONS, CanvasCommand, note_text,
                                                 parse_command, sanitize_state, screen_line)
from alicization.harness.canvas.lecture import INSTRUCTION as LECTURE_INSTRUCTION, KIND as LECTURE_KIND, Lecture
from alicization.harness.notifications import make_envelope
from alicization.turn.stop_intent import detect_stop

log = logging.getLogger(__name__)

CANVAS_KINDS = (PROGRESS_KIND, LECTURE_KIND)    # the notification kinds that are the canvas's own
MOVES = ("goto", "next", "prev", "first", "last")
# canvas_control actions that a spoken command of the same turn has already done (keyed by what the command did)
DONE_BY = {**{a: (*MOVES, "show") for a in MOVES}, "pause": ("pause",), "resume": ("resume", "present")}
UNDONE = ("edge", "range")          # what a spoken page command is noted as when the view stayed where it was
TOOL_ACTIONS = ("show", "hide", "goto", "next", "prev", "present", "pause", "resume")   # what the reply model may ask
CONTROL_ACTIONS = (*TOOL_ACTIONS, "first", "last")                                      # + what a spoken command may
_TURNS_KEPT = 64
# An announcement of the canvas's own that nobody heard because its reply failed or came without a sound is tried
# again after this long, twice as long each time in a row, and no longer than the second
RETRY_S = (5.0, 60.0)
FOLLOW_S = 120.0                    # the page a change request brings is turned to if it is done within this long


def stop_word(text: str) -> tuple[str, str] | None:
    """Words that stop her while she is telling the pages. ("bare", ""): the utterance says nothing else
    (「停」「别说了」「暂停」「等一下」). ("redirect", rest): a stop and then something else (「停，翻到第三页」).
    A question that merely begins with "wait" is neither."""
    cmd = parse_command(text)
    if cmd is not None and cmd.action == "pause":
        return "bare", ""
    st = detect_stop(text)
    if st is None:
        return None
    return (st.kind, st.rest) if st.kind == "redirect" else ("bare", "")


class CanvasSession:
    def __init__(self, runtime: Any, cfg: dict[str, Any]):
        self.rt = runtime
        self.cfg = cfg
        self.floor: Any = None                       # core.canvas_hooks.FloorView, set by the controller
        self.state: dict[str, Any] | None = None     # the newest canvas.state, sanitized
        self._seq = -1
        self._views: list[dict[str, Any]] = []       # canvas.view events waiting to be sent
        self._view_seq = 0                           # the number of the newest of them (they are counted)
        self._turns: OrderedDict[str, dict[str, Any] | None] = OrderedDict()   # turn id -> what its command did
        self._pending: list[dict[str, Any]] = []     # page deletions waiting for the user to be clearly done
        self._after: list[dict[str, Any]] = []       # what became of them: told to the reply model on the next turn
        self.lecture = Lecture(cfg["lecture"])       # the walkthrough of a canvas's pages and where it stands
        self._beat: str | None = None                # the notification that carries the walkthrough's beat now out
        self._faults, self._retry_at = 0, 0.0        # announcements lost to a fault in a row; no new one before
        self._stops: OrderedDict[str, tuple[str, str, bool]] = OrderedDict()   # turns whose stop held the walkthrough
        # turns in which the reply model held or ended the walkthrough through the tool (their words may come later)
        self._tool_holds: OrderedDict[str, None] = OrderedDict()
        self.events: list[dict[str, Any]] = []       # what commands did (newest last, bounded): for the session log
        self.announcer = ProgressAnnouncer(cfg["progress"])
        # pages that are being written, as far as they have come and not sent to the panel yet: the newest of each
        self._drafts: dict[tuple[str, str], dict[str, Any]] = {}
        self._follow: dict[str, Any] | None = None   # the change request whose page the screen is to turn to

    def reset(self) -> None:
        """Another user from here on: nothing known about the previous one's screen or requests may stay."""
        self.state, self._seq = None, -1
        # (views that were counted and are now never sent: counted anew, so that no report is held to be older
        # than a view its browser cannot have got)
        self._view_seq = 0
        self._views.clear(), self._turns.clear(), self._pending.clear(), self._after.clear(), self.events.clear()
        self._stops.clear(), self._tool_holds.clear()
        self._drafts.clear()
        self._follow = None
        self.lecture.reset()
        self._beat = None
        self._faults, self._retry_at = 0, 0.0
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
        touched, turned, seen = s.pop("interacted"), s.pop("turned"), s.pop("view")
        if touched:
            self._touched()
        if seen is not None and seen < self._view_seq:
            # made before the browser got the newest view sent to it: it tells of a screen that is gone by now (the
            # browser goes where it was sent and reports again). Only that the user is there counts.
            return False
        self.state = s
        if turned:
            self._follow = None                      # they went somewhere themselves: that is where they are
        if turned and s["canvas_id"] and s["canvas_id"] == self.lecture.canvas_id and isinstance(s.get("page"), int):
            # they turned the page themselves (a click on a page, or a page the panel opened at, is no turn)
            if self.lecture.jump(self._board(s["canvas_id"]), s["page"]):
                self._drop_beat(detach=True)
                self._wanted()
        return True

    def on_action(self, raw: Any) -> dict[str, Any]:
        """``canvas.action`` from the panel's own buttons."""
        action = raw.get("action") if isinstance(raw, dict) else None
        self._touched()
        if action == "close":
            self._follow = None                      # (put away by hand: nothing brings it back but the user)
            if self.state is not None:
                self.state["visible"] = False
            self._end_lecture()                      # (a walkthrough would open it again with its next point)
            return {"status": "ok", "action": "close"}
        return {"status": "ignored", "action": str(action)[:40]}

    def _touched(self) -> None:
        pg = getattr(self.rt, "presence_gate", None)
        if pg is not None:
            pg.mark_user_active()                    # a click on the page is the user being here

    # ------------------------------------------------------------------ to the browser
    def _view(self, b: Board, *, page: int | None = None, reason: str, step: int | None = None,
              visible: bool | None = None) -> None:
        # counted, and the browser says in each report which one it had got by then (``on_state``)
        self._view_seq += 1
        self._follow = None                          # the screen was sent somewhere: a page awaited pulls it no more
        ev: dict[str, Any] = {"canvas_id": b.canvas_id, "reason": reason, "seq": self._view_seq}
        if page is not None:
            ev["page"] = page
        if step:
            ev["step"] = step
        if visible is not None:
            ev["visible"] = visible
        self._views.append(ev)
        # what is shown follows at once, so a second command before the browser's next report still adds up
        st = dict(self.state or {"title": "", "headings": [], "selection": "", "focus": None, "mode": "main", "rev": None})
        other = st.get("canvas_id") != b.canvas_id
        st["canvas_id"] = b.canvas_id
        if visible is not None:
            st["visible"] = visible
        if other or (page is not None and page != st.get("page")):
            # another page, or another canvas (at the same place, too): what the browser read off the page it
            # showed before is not about this one. Its next report says what is.
            st.update(page=page, title="", headings=[], selection="", focus=None, rev=None)
        self.state = st
        self.rt._changed("canvas_view")

    def drain_views(self) -> list[dict[str, Any]]:
        out, self._views = self._views, []
        return out

    # ------------------------------------------------------------------ a page while it is written
    def on_draft(self, canvas_id: str, draft: dict[str, Any]) -> None:
        """A page of this user's canvas as far as the built-in page builder has written it: a document that
        can do nothing (``render.render_draft``), for the panel. Only the newest of a page waits here, and only
        until it is sent: it is on no board, in no file, and the reply model never hears of it."""
        self._drafts[(canvas_id, str(draft.get("id")))] = {"canvas_id": canvas_id, **draft}
        self.rt._changed("canvas_draft")

    def drain_drafts(self) -> list[dict[str, Any]]:
        out, self._drafts = list(self._drafts.values()), {}
        return out

    # ------------------------------------------------------------------ the page a request brings
    def follow(self, canvas_id: str) -> None:
        """The user has just asked for a change to this canvas. When the page that brings is done, the panel
        turns to it once: the first page (in the deck's order) the request adds or writes again. Not when the
        page they are on is itself among those (they see it change where they are), not while a walkthrough of
        the canvas is going on, and not once the screen went elsewhere in the meantime (a page turn, a command,
        the panel closed). Which pages a request brings is known when the built-in page builder says so
        (``on_writes``); of an agent that writes the files itself only a new page can be told from the rest."""
        b = self._board(canvas_id)
        if b is not None:
            self._follow = {"canvas_id": canvas_id, "had": {p.page_id: p.rev for p in b.pages}, "files": None,
                            "until": self.rt.clock() + FOLLOW_S}

    def on_writes(self, canvas_id: str, files: list[str]) -> None:
        f = self._follow
        if f is not None and f["canvas_id"] == canvas_id and f["files"] is None:
            f["files"] = list(files)

    def _follow_tick(self) -> None:
        f = self._follow
        if f is None:
            return
        b = self._board(f["canvas_id"])
        if b is None or self.rt.clock() > f["until"] or (self.lecture.canvas_id == b.canvas_id and self.lecture.active()):
            self._follow = None
            return
        s = self.state
        on = b.pages[self._page_index(b)] if b.pages and s and s.get("canvas_id") == b.canvas_id else None
        if f["files"] is None:
            target = next((p for p in b.pages if p.page_id not in f["had"]), None)
        elif not f["files"] or (on is not None and on.file in f["files"]):
            self._follow = None                      # nothing to turn to, or it happens where they are looking
            return
        else:
            target = next((p for p in b.pages if p.file in f["files"]), None)
        if target is None or not target.ready or target.rev <= f["had"].get(target.page_id, 0):
            return                                   # not there yet
        if on is None or on.page_id != target.page_id:
            self._view(b, page=target.index, reason="follow", visible=True)
        self._follow = None

    # ------------------------------------------------------------------ acting
    def control(self, action: str, page: int | None = None, *, reason: str = "tool") -> dict[str, Any]:
        """Show / hide / turn pages / start, pause or continue the walkthrough. ``page`` is 1-based."""
        if action not in CONTROL_ACTIONS:
            return {"status": "error", "error": f"unknown action {action!r}"}
        if action == "resume":
            cur = self.lecture.cur
            if cur is not None and cur.asking:
                self._drop_beat(detach=True)         # "shall I go on?" is out and has its answer: it counts no more
            self._wanted()
            return self.lecture.resume()
        if action == "pause":
            r = self.lecture.pause()
            self._drop_beat(detach=False)
            return r
        b = self.shown()
        if action == "hide":
            if b is None:
                return {"status": "ok", "note": "no canvas was shown"}
            if b.canvas_id == self.lecture.canvas_id:
                self._end_lecture()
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
        out = {"status": "ok", "canvas_id": b.canvas_id, "page": want + 1, "total": total, "title": b.pages[want].title,
               "ready": b.pages[want].ready}
        if action == "present":
            r = self.lecture.start(b, want)
            if r["status"] != "ok":                  # a page that is not finished is not told (nor turned to for it)
                return {**out, **r}
            self._drop_beat(detach=True)
            self._wanted()
            out["lecture"] = r["lecture"]
            out["note"] = ("the walkthrough has started: the system brings its points one at a time, do not tell "
                           "the pages yourself in this reply")
        elif b.canvas_id == self.lecture.canvas_id and self.lecture.jump(b, want):
            self._drop_beat(detach=True)             # the walkthrough goes where the user turned to
            self._wanted()
        self._view(b, page=want, reason=reason, visible=True)
        return out

    def tool_control(self, turn_id: str | None, action: str, page: int | None = None) -> dict[str, Any]:
        """``canvas_control`` from the reply model. The user's own words may already have done it in this turn
        (a spoken command), or may still be about to (a reply written before they were known): one turn moves
        the view once, whoever comes first."""
        hit = self._turns.get(turn_id) if turn_id else None
        # (a command that changed nothing, there being no such page, has done nothing the tool could repeat)
        if hit is not None and hit["note"] not in UNDONE and action in DONE_BY.get(hit["action"], ()):
            # (only the same kind of thing: 「停，翻到第三页」 held the walkthrough, turning the page is still to do)
            return {"status": "ok", "already_done": True, "note": "this was already done at the user's word; do not repeat it"}
        was_on = self.lecture.active()
        r = self.control(action, page, reason="tool")
        if turn_id and r["status"] == "ok":
            self._turns.setdefault(turn_id, None)
            if was_on and not self.lecture.active():
                # a reply written before the words of its turn were known: a "stop" among them was said while
                # the walkthrough was on, and is about it (``_hold_lecture``)
                self._tool_holds[turn_id] = None
                while len(self._tool_holds) > _TURNS_KEPT:
                    self._tool_holds.popitem(last=False)
        return r

    def on_command(self, turn_id: str, text: str) -> dict[str, Any] | None:
        """A user utterance that may be a canvas command. Acts at most once per turn; None = not a command here
        (no canvas is shown and no walkthrough runs, or the words are not one). A stop said while she is telling
        the pages holds the walkthrough whatever ``commands.enabled`` says: it is not a convenience."""
        if not turn_id:
            return None
        held = self._hold_lecture(turn_id, text)
        if turn_id in self._turns:
            return self._turns[turn_id]
        on = self.cfg["commands"]["enabled"]
        if held is None:
            if not on:
                return None
            cmd = parse_command(text)
            if cmd is None:
                # 「停，翻到第三页」 with no walkthrough to hold: the command is what follows the stop word. (The
                # controller hands over the whole utterance when it checks for a stop, and may hand over only
                # what follows the stop word afterwards: the turn is settled by whichever comes first.)
                said = stop_word(text)
                cmd = parse_command(said[1]) if said is not None and said[0] == "redirect" else None
            out = self._run_command(turn_id, cmd)
        elif held[0] == "bare":
            out = {"action": "pause", "canvas_id": self.lecture.canvas_id, "vars": {},
                   "note": "paused_first" if held[2] else "paused"}
        else:
            # "stop, and ...": the reply is about the rest. A page command in it acts like any other; anything
            # else is the reply model's to answer, which reads in the screen line that the walkthrough is on hold
            out = self._run_command(turn_id, parse_command(held[1])) if on else None
        self._turns[turn_id] = out
        while len(self._turns) > _TURNS_KEPT:
            self._turns.popitem(last=False)
        if out is not None:
            self.events.append({"turn_id": turn_id, **{k: v for k, v in out.items() if k != "vars"}})
            del self.events[:-_TURNS_KEPT]
            log.info("canvas command turn=%s %s", turn_id, out.get("note"))
        return out

    def command_of(self, turn_id: str) -> dict[str, Any] | None:
        """What a spoken command did in this turn (``on_command``'s answer for it), or None. Looks, does nothing."""
        return self._turns.get(turn_id)

    def _run_command(self, turn_id: str, cmd: CanvasCommand | None) -> dict[str, Any] | None:
        if cmd is None:
            return None
        if cmd.action == "pause":
            return None                              # (a walkthrough that was on is held by now: _hold_lecture)
        if cmd.action == "resume":
            if self.control("resume", reason="command")["status"] != "ok":
                return None
            return {"action": "resume", "canvas_id": self.lecture.canvas_id, "note": "resumed", "vars": {}}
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
        if self.lecture.telling() or self.floor.now() < self._retry_at:
            # a walkthrough has the floor (the page strip shows what gets done), or the last announcement was lost
            # to a fault (not at every look). A line that still waits from before is old news here as well, and
            # would be said in place of the walkthrough's next point
            self.announcer.withdraw(self.rt.notifications)
            return None
        s = self.state
        visible = s["canvas_id"] if s and s.get("visible") else None
        return self.announcer.poll(self._host.canvas_boards(self.rt.user_id), self.floor, visible=visible,
                                   queue=self.rt.notifications, lang=self.rt.reply_language)

    def progress_settled(self, n: Any, *, heard: bool, faulty: bool = False) -> None:
        if self.floor is not None:
            self._settled(heard, faulty)
            self.announcer.on_settled(n, heard=heard, now=self.floor.now())

    def _wanted(self) -> None:
        """The walkthrough was asked for just now (started, told to go on, turned to a page): a fault of an
        announcement before it is not waited out any longer. Should the fault still be there, the wait begins
        anew with the next one that is lost."""
        self._faults, self._retry_at = 0, 0.0

    def stop_said(self, prev_turn: str | None) -> list[dict[str, Any]]:
        """The user said stop and it is about the work (``HarnessRuntime.on_user_stop``). Where a stop reaches
        what the turn before started (``stop_agent: previous_turn``), it also takes back a change of a canvas
        that turn asked for and that still waits to be carried out: no task stands for it yet. (``all`` stops the
        canvas's task and what waits on it with it; ``never`` leaves background work alone.) Returns what was
        taken back, as entries of the stop's task list."""
        if not prev_turn or self.rt.stale_cfg["stop_agent"] != "previous_turn":
            return []
        got = self._host.canvas_unask(self.rt.user_id, prev_turn, self.rt.session_id)
        return [{"task_id": cid, "kind": "canvas_change", "result": "dropped"} for cid in got]

    def _settled(self, heard: bool, faulty: bool) -> None:
        """What became of an announcement of the canvas's own. ``faulty``: nobody heard it, and not because the
        user spoke: its reply failed, or came without a sound. It is written again as ever, but not at the very
        next look: a fault that lasts (the reply model, the voice) would be run into at every poll."""
        if heard:
            self._faults = 0
        elif faulty:
            self._faults += 1
            self._retry_at = self.floor.now() + min(RETRY_S[1], RETRY_S[0] * 2 ** (self._faults - 1))

    def progress_asked(self) -> None:
        """The reply model just looked up how the background work is going, to tell the user."""
        if self.floor is not None:
            self.announcer.on_asked(self._host.canvas_boards(self.rt.user_id), self.floor.now())

    def task_ended(self, canvas_id: str | None) -> None:
        if canvas_id:
            self.announcer.on_terminal(canvas_id, self.rt.notifications)

    # ------------------------------------------------------------------ the walkthrough (lecture.py)
    def lecture_tick(self) -> Any:
        """The floor is free and the next notification is about to be picked: maybe the walkthrough's next beat.
        Queues it as a notification of its own kind, moves the page view to what it is about, returns it."""
        lec, q = self.lecture, self.rt.notifications
        if self._beat and (lec.state != "speaking" or self._beat_overtaken()):
            # a backstop: whatever holds, moves or ends the walkthrough takes its unspoken beat back itself. And
            # a point that was queued and has not begun when no point would be begun any more (below): it would
            # be said, as it is, the moment the floor is free. Taken back, it counts as cut short, to be taken up
            # when it is quiet again. (One she has begun to say is not taken back by this: ``_drop_beat``.)
            self._drop_beat(detach=lec.cur is None)
        if self.floor is None or lec.cur is None:
            return None
        cid = lec.cur.canvas_id
        if lec.state == "speaking" or (self._beat and lec.state in ("playing", "waiting")):
            # (the second: held while a point was being said and told to go on before that reply was over. What
            # becomes of it still moves the cursor, so nothing new begins until then)
            n = q.get(self._beat)
            if n is not None and n.state not in ("delivered", "undelivered"):
                return None                          # the beat that is out has not been settled yet
            # it was taken out of the queue without ever being spoken (nobody settles that): not said
            self._beat = None
            lec.settled(self._board(cid), completed=False, heard=False, spoken="", now=self.floor.now())
        if q.pending():
            return None                              # a result, a permission request or a progress line goes first
        if self.floor.now() < self._retry_at:
            return None                              # (the last announcement was lost to a fault: not at every look)
        beat = lec.tick(self._board(cid), self.floor)
        if beat is None:
            return None
        self._view(self._board(cid), page=beat.index, step=beat.step, reason="lecture", visible=True)
        lang = self.rt.reply_language
        env = make_envelope(LECTURE_KIND, cid, "running", beat.payload, output_language=lang or None)
        env["instruction"] = LECTURE_INSTRUCTION[beat.kind].get(lang or "ja") or LECTURE_INSTRUCTION[beat.kind]["ja"]
        n = q.push(env, canvas_id=cid, beat=beat.kind, page=beat.index, step=beat.step)
        self._beat = n.notification_id
        return n

    def _beat_overtaken(self) -> bool:
        """Since the beat that is out was made: "stop the reply" was pressed, a crisis began, or the user spoke
        (a new turn of theirs, which the reply that was to carry the beat did not live to see)."""
        f, cur = self.floor, self.lecture.cur
        if f is None:
            return False
        return bool(f.stopped() or f.crisis()
                    or (cur is not None and cur.speech is not None and f.speech_seq() != cur.speech))

    def lecture_settled(self, n: Any, *, completed: bool, heard: bool, spoken: str, faulty: bool = False) -> None:
        """The reply that carried the beat ``n`` is over (only the beat that is out counts)."""
        lec = self.lecture
        if n.notification_id != self._beat or lec.cur is None or self.floor is None:
            return
        self._beat = None
        self._settled(heard, faulty)
        lec.settled(self._board(lec.cur.canvas_id), completed=completed, heard=heard, spoken=spoken,
                    now=self.floor.now(), faulty=faulty and not heard)

    def lecture_stop(self, turn_id: str, text: str) -> bool:
        """Was this turn's "stop" taken by the walkthrough? Then it is held and nothing else is stopped: the
        pages still being made go on (said once more while it is on hold, the words mean the work itself)."""
        self.on_command(turn_id, text)
        return turn_id in self._stops

    def took_words(self, turn_id: str, text: str) -> bool:
        """Were this turn's words said to the canvas, and not about the work in the background? A stop that held
        the walkthrough; or a page command and nothing else, with the canvas on screen. (「このページいらない」
        removes a page; they are also the words of someone who takes a request back, for which the harness would
        stop the task that makes the pages.)"""
        hit = self.on_command(turn_id, text)
        return turn_id in self._stops or (hit is not None and parse_command(text) is not None)

    def _hold_lecture(self, turn_id: str, text: str) -> tuple[str, str, bool] | None:
        """Once per turn: a stop said while the walkthrough is on holds it. Returns (kind, rest, remind) as
        ``stop_word`` has it, ``remind``: the reply may say how to have it go on; None: this turn held nothing."""
        if turn_id in self._stops:
            return self._stops[turn_id]
        # (on when the words were said: also when this turn's reply has held or ended it through the tool since)
        done = turn_id in self._tool_holds
        stop = stop_word(text) if done or self.lecture.active() else None
        if stop is None:
            return None
        remind = False
        if not done:
            r = self.lecture.pause(tell=stop[0] == "bare")
            self._drop_beat(detach=False)
            remind = bool(r.get("remind"))
        # (done: the reply held it then, and was told then whether to say how it goes on. The words are that
        # turn's stop and hold nothing anew: a walkthrough that is on by now is one a later turn began or told
        # to go on)
        self._stops[turn_id] = (*stop, remind)
        while len(self._stops) > _TURNS_KEPT:
            self._stops.popitem(last=False)
        return self._stops[turn_id]

    def _drop_beat(self, *, detach: bool) -> None:
        """The walkthrough was held, or its cursor went elsewhere: the beat that is out is taken back if it has
        not begun to play. ``detach``: one she is already saying no longer counts either (what becomes of it must
        not move a cursor that is about another page by now); without it, what the user hears of it still does."""
        if self._beat is None:
            return
        gone = self.rt.notifications.drop(lambda n: n.notification_id == self._beat, reason="superseded")
        if gone or detach:
            self._beat = None

    def _end_lecture(self) -> None:
        self.lecture.reset()
        self._drop_beat(detach=True)

    def tick(self) -> list[dict[str, Any]]:
        """Once per harness poll. Runs the page deletions whose wait is over and forgets the ones the user spoke
        over (returns what ran); lets the announcer see the boards."""
        if self.floor is not None:
            self.announcer.observe(self._host.canvas_boards(self.rt.user_id), self.floor.now())
        self._follow_tick()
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
        lec = self.lecture
        if turn_id and lec.canvas_id and (hit is None or hit["action"] not in LECTURE_ACTIONS):
            # where the walkthrough stands, so the reply neither goes on with it by itself nor forgets it. For a
            # turn of the user's only: a turn the system begins (a point of the walkthrough itself, a result, a
            # word on progress) has its own instruction, and "answer and stop" would contradict it
            notes.append(note_text(lang, "lecture_held" if lec.state == "paused" else "lecturing",
                                   page=lec.page_no(self._board(lec.canvas_id))))
        if hit is not None:
            notes.append(note_text(lang, hit["note"], **hit["vars"]))
        b = (self._board(hit.get("canvas_id")) if hit is not None else None) or self.shown() \
            or self._board(lec.canvas_id)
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
