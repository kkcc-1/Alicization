"""Walking the user through a canvas, page by page, and going on after an interruption.

A page's ``notes`` are its talking points: one point is one *beat*, and one beat is one injected reply
(``canvas_narration``) that the reply model speaks in its own voice. A whole page does not fit into one injected
reply (their length is capped), and a reply per point is also what lets the user get a word in: between two
beats the floor is checked like before any other announcement. With each beat goes a ``canvas.view`` naming the
page and the point (``step``), so the page highlights what is being said.

Where the walkthrough stands is kept here, in a cursor, never in the model's memory:

* a beat the user heard to its end is over for good: the cursor moves on, it is never said again;
* a beat that was cut short stays the current one, and what was heard of it is kept (``tail``). When the user has
  been answered and it has been quiet for ``resume_quiet_ms``, the next reply is asked to pick up after those
  very words (``auto_resume: false``: to ask once whether to go on, and wait);
* "stop" / "wait" from the user holds the cursor where it is until they say to go on; how to do that is told to
  them once per walkthrough;
* a page that is changed while it is being told is told again from its first point, once the new version is
  there. After a change request the walkthrough waits for that (``revision_wait_s`` at most: the request may
  have been about another page);
* a page that is not finished is never told: the walkthrough waits for it, or ends when no more work is coming.

``Lecture`` is a state machine over boards and a clock. It imports nothing of the controller and speaks to no
model: ``CanvasSession`` asks it for the next beat when the floor is free and tells it what became of the last.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from alicization.harness.canvas.board import ENDED, Board, Page

KIND = "canvas_narration"
STATES = ("idle", "playing", "speaking", "paused", "waiting", "done")
TAIL_CHARS = 240                         # how much of what was heard is handed back (its end)

# the harness's own wording, carried in the envelope next to the payload (the payload stays quoted data)
INSTRUCTION = {
    "narrate": {
        "ja": "画面のページをユーザーに順番に説明しているところ。payload の say にある要点ひとつだけを、いつもの口調で"
              "一言か二言で話す。番号・ファイル名・JSON は言わない。質問しない。次の要点やページの先取りをしない。"
              "revised が true なら、このページが直ったのでもう一度見ていく、と一言添える。",
        "zh": "你正在把屏幕上的页面一页一页讲给用户听。只讲 payload 的 say 里这一个要点，用你平时的口吻，一两句话。"
              "不说编号、文件名、JSON；不提问；不提前讲后面的要点或下一页。revised 为 true 时，先说一句这一页改好了、"
              "重新看一下。",
        "en": "You are walking the user through the pages on the screen. Say only this one point (payload.say), in "
              "your usual voice, in one or two short sentences. No IDs, file names or JSON; no questions; nothing "
              "of the points or pages that come later. If revised is true, first say this page was changed and "
              "you are going through it again.",
    },
    "resume": {
        "ja": "ページの説明が途中で止まっていた。直前に話したのは payload の said。一言でそこへ戻り、say の要点のうちまだ"
              "話していないところだけを続ける。said をくり返さない。ユーザーが明らかに別の話をしていてまだ続けたそうなら、"
              "無理に戻らず、続きを聞くかどうかだけ一言たずねる。",
        "zh": "刚才的讲解被打断了，你最后说到的是 payload 的 said。用一句话接回去，只把 say 这个要点里还没讲的部分讲完，"
              "不要重复 said。如果用户明显已经转去聊别的并且还想聊，就不要硬接，只问一句要不要接着讲。",
        "en": "The walkthrough was interrupted. The last thing you said is payload.said. Lead back to it in one "
              "sentence and say only what is left of the point in payload.say; do not repeat said. If the user has "
              "clearly moved on to something else and wants to stay there, do not force it: only ask whether to "
              "go on.",
    },
    "ask": {
        "ja": "ページの説明が途中で止まっている。続きを聞くかどうかだけ、一言でたずねる。説明の中身は話さない。",
        "zh": "刚才的讲解被打断了。只问一句要不要接着讲，不要讲内容。",
        "en": "The walkthrough was interrupted. Only ask, in one sentence, whether to go on. Say nothing of its "
              "content.",
    },
}


def beats_of(p: Page) -> list[str]:
    """A page's talking points; a page without notes has one: its title."""
    return list(p.notes) or [p.title or ""]


def _newest_change(b: Board) -> int:
    return max((s.seq for s in b.steers if s.state != "dropped"), default=0)


@dataclass
class Cursor:
    canvas_id: str
    page_id: str
    index: int
    rev: int | None                   # the version being told (None: the page was not finished when its turn came)
    beat: int = 0
    tail: str = ""                    # what the user heard of the current beat before it was cut short
    cut: bool = False                 # the last beat was cut short
    speech: int | None = None         # the floor's speech count when the last beat began
    change: int = 0                   # the newest change request known when this page's turn came
    wait_from: float | None = None    # since when a change to this page is waited for
    page_end: float | None = None     # when the page before this one was finished
    revised: bool = False             # this page is told again because it changed
    reminded: bool = False            # the user was told how to have it go on
    asking: bool = False              # the reply that is out asks whether to go on
    go: bool = False                  # the user said to go on: the next beat is told without asking first


@dataclass
class Beat:
    """One injected reply of the walkthrough."""
    kind: str                         # narrate | resume | ask
    canvas_id: str
    index: int                        # page, 0-based
    step: int                         # the point on that page, 1-based (``data-step``)
    payload: dict[str, Any] = field(default_factory=dict)


class Lecture:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self.state = "idle"
        self.cur: Cursor | None = None

    # ------------------------------------------------------------------ what it is doing
    def active(self) -> bool:
        """A walkthrough is going on (also while it waits for a page). Not: held by the user, over."""
        return self.state in ("playing", "speaking", "waiting")

    def telling(self) -> bool:
        return self.state in ("playing", "speaking")

    @property
    def canvas_id(self) -> str | None:
        return self.cur.canvas_id if self.cur is not None and self.state not in ("idle", "done") else None

    def page_no(self, board: Board | None) -> int:
        """Where the page being told stands now, counted from 1 (pages before it may have come or gone since the
        cursor last looked)."""
        cur = self.cur
        p = next((x for x in board.pages if x.page_id == cur.page_id), None) if board is not None else None
        return (p.index if p is not None else cur.index) + 1

    def reset(self) -> None:
        self.state, self.cur = "idle", None

    # ------------------------------------------------------------------ the user's and the model's word
    def start(self, board: Board, index: int = 0) -> dict[str, Any]:
        p = board.page(index)
        if p is None or not p.ready:
            return {"status": "not_ready", "page": index + 1, "note": "that page is not finished yet"}
        self.cur = Cursor(board.canvas_id, p.page_id, p.index, p.rev, change=_newest_change(board))
        self.state = "playing"
        return {"status": "ok", "lecture": self.state}

    def pause(self, tell: bool = True) -> dict[str, Any]:
        """The user said to stop. ``remind``: the reply to them may say how to have it go on (once per
        walkthrough). ``tell=False``: this reply will be about something else, so it is not that once."""
        if self.cur is None or self.state in ("idle", "done"):
            return {"status": "not_active", "note": "no walkthrough is running"}
        remind = tell and not self.cur.reminded
        self.cur.reminded = self.cur.reminded or remind
        self.cur.go = False
        self.state = "paused"                # (a beat that is out is still settled: what was heard of it counts)
        return {"status": "ok", "lecture": self.state, "remind": remind}

    def resume(self) -> dict[str, Any]:
        """The user said to go on, in whatever state that finds the walkthrough: held; cut short and waiting for
        a quiet moment (to ask whether to go on, with ``auto_resume`` off); asking just that; or telling a point
        that their very words cut short, which is not settled yet."""
        cur = self.cur
        if cur is None or self.state in ("idle", "done"):
            return {"status": "not_active", "note": "no walkthrough is running"}
        answered = cur.asking
        # asked for: no wait for a quiet stretch beyond the free floor every announcement needs, and no question
        cur.cut, cur.speech, cur.asking, cur.go = False, None, False, True
        if self.state == "paused" or (self.state == "speaking" and answered):
            # (the question that is out has its answer: the caller takes it back, see CanvasSession.control)
            self.state = "playing"
        return {"status": "ok", "lecture": self.state}

    def jump(self, board: Board, index: int) -> bool:
        """The user turned to another page of the canvas being told: the walkthrough follows them there."""
        cur = self.cur
        if cur is None or board is None or self.state in ("idle", "done") or board.canvas_id != cur.canvas_id:
            return False
        p = board.page(index)
        if p is None:
            return False
        if p.page_id == cur.page_id:
            # the page being told, wherever it stands by now (pages before it may have come or gone since the
            # cursor last looked): nothing to begin anew
            cur.index = p.index
            return False
        held = self.state == "paused"
        if not self._goto(board, index, None, cut=False):    # a page they chose: told from its top, nothing to pick up
            return False
        self.state = "paused" if held else "playing"
        return True

    # ------------------------------------------------------------------ the next beat
    def tick(self, board: Board | None, floor: Any) -> Beat | None:
        """Called when the floor is free and nothing else waits to be said. The beat to say now, or None."""
        cur = self.cur
        if cur is None:
            return None
        if board is not None:
            # where its page stands is kept as the board has it, also while the walkthrough is held: should that
            # page go, the one that takes its place is found by it
            cur.index = next((x.index for x in board.pages if x.page_id == cur.page_id), cur.index)
        if self.state not in ("playing", "waiting"):
            return None
        if board is None:
            self.reset()                              # the canvas is gone
            return None
        now = floor.now()
        p = self._sync(board, now)
        if p is None or not floor.free() or floor.crisis():
            return None
        cur = self.cur
        quiet = self.cfg["resume_quiet_ms"] / 1000.0
        if cur.cut or (cur.speech is not None and floor.speech_seq() != cur.speech):
            # the user said something since the last beat began: only once they were answered and it is quiet
            if floor.quiet_s() < quiet or floor.since_assistant_s() < quiet:
                return None
        if cur.beat == 0 and cur.page_end is not None and now - cur.page_end < self.cfg["page_gap_ms"] / 1000.0:
            return None
        beats = beats_of(p)
        base = {"canvas": board.title, "page": p.index + 1, "pages": len(board.pages), "page_title": p.title}
        cur.speech = floor.speech_seq()
        self.state = "speaking"
        if cur.cut and not self.cfg["auto_resume"] and not cur.go:
            cur.asking = True
            return Beat("ask", board.canvas_id, p.index, cur.beat + 1, base)
        cur.go = False                                # (said for the beat that begins here)
        payload = {**base, "point": cur.beat + 1, "points": len(beats), "say": beats[cur.beat]}
        if cur.tail:
            payload["said"] = cur.tail
        if cur.revised and cur.beat == 0:
            payload["revised"] = True
        if p.index == len(board.pages) - 1 and cur.beat == len(beats) - 1 and board.status in ENDED:
            payload["last"] = True
        return Beat("resume" if cur.tail else "narrate", board.canvas_id, p.index, cur.beat + 1, payload)

    def _sync(self, board: Board, now: float) -> Page | None:
        """Bring the cursor in line with the board as it is now. Returns the page to tell (state ``playing``),
        or None when there is nothing to tell yet (``waiting``) or any more (``done``)."""
        cur = self.cur
        p = next((x for x in board.pages if x.page_id == cur.page_id), None)
        if p is None:                                 # the page was removed: the one that took its place
            if not self._goto(board, cur.index, None):
                self.state = "done"
                return None
            cur = self.cur
            p = board.page(cur.index)
        while not p.ready:
            if board.status not in ENDED:
                self.state = "waiting"                # it is being made: told when it is there
                return None
            if not self._goto(board, p.index + 1, cur.page_end):   # never finished, nobody at work on it: skipped
                self.state = "done"
                return None
            cur = self.cur
            p = board.page(cur.index)
        cur.index = p.index
        newest = _newest_change(board)
        if cur.rev is None:
            cur.rev, cur.change = p.rev, newest       # finished now: nothing of it was told before
        elif p.rev != cur.rev:
            # it was changed: told again from its first point (its points may be other ones now), which is no
            # picking up of a beat that was cut short
            cur.rev, cur.beat, cur.tail, cur.revised, cur.change, cur.wait_from = p.rev, 0, "", True, newest, None
            cur.cut = False
        elif newest > cur.change:
            # a change was asked for while this page was being told. It may be about this page: wait for what
            # becomes of it, but not for the whole of a long job that is about another one
            waited = cur.wait_from is not None and now - cur.wait_from >= self.cfg["revision_wait_s"]
            if board.status in ENDED or waited:
                cur.change, cur.wait_from = newest, None          # it stayed as it was: on from where it stopped
            else:
                cur.wait_from = now if cur.wait_from is None else cur.wait_from
                self.state = "waiting"
                return None
        else:
            cur.wait_from = None                      # (what was waited for is gone, taken back or failed: the
            #                                           next change gets its whole wait)
        if cur.beat >= len(beats_of(p)):
            # its points became fewer than were told already (notes can change without the page changing, so
            # without a new revision): nothing of it is left to tell
            if not self._goto(board, p.index + 1, now):
                self.state = "done"
                return None
            return self._sync(board, now)
        self.state = "playing"
        return p

    def _goto(self, board: Board | None, index: int, page_end: float | None, cut: bool | None = None) -> bool:
        """Put the cursor at the first point of page ``index``. False: there is no such page. ``cut``: whether
        the walkthrough still counts as cut short there (default: as it was)."""
        p = board.page(index) if board is not None else None
        if p is None:
            return False
        old = self.cur
        self.cur = Cursor(board.canvas_id, p.page_id, p.index, p.rev if p.ready else None,
                          change=_newest_change(board), page_end=page_end, reminded=old.reminded,
                          cut=old.cut if cut is None else cut, speech=old.speech)
        return True

    # ------------------------------------------------------------------ what became of a beat
    def settled(self, board: Board | None, *, completed: bool, heard: bool, spoken: str, now: float,
                faulty: bool = False) -> None:
        """The reply that carried the last beat is over. ``completed``: it played to its end. ``heard``: any of
        it reached the user. ``spoken``: the sentences that played in full. ``faulty``: nobody heard it and nobody
        cut it short (its reply failed, or came without a sound): the point is said again, as if never begun."""
        cur = self.cur
        if cur is None or self.state in ("idle", "done"):
            return
        # (not only while "speaking": the user may have said stop while it was on, and go on before it was over.
        # The caller knows which beat is out; the cursor moves by what became of it in every case)
        held = self.state == "paused"
        if cur.asking:
            cur.asking = False
            if heard:
                cur.reminded = True                   # the question was the telling how to go on
                self.state = "paused"
            else:
                self.state = "paused" if held else "playing"   # nobody heard it: asked again when it is quiet
            return
        if completed:
            cur.tail, cur.cut = "", False
            cur.beat += 1
            p = next((x for x in board.pages if x.page_id == cur.page_id), None) if board is not None else None
            if p is None or (cur.beat >= len(beats_of(p)) and p.rev == cur.rev):
                # (after this page where it stands now: pages before it may have come or gone while it was told;
                # a page that is gone left its place to the one that follows)
                if not self._goto(board, p.index + 1 if p is not None else cur.index, now):
                    self.state = "done"
                    return
        else:
            if not faulty:
                cur.cut = True                        # (cut short, which a walkthrough may have to ask about)
            if heard and spoken.strip():
                cur.tail = (cur.tail + spoken.strip())[-TAIL_CHARS:]
        self.state = "paused" if held else "playing"


__all__ = ["Beat", "INSTRUCTION", "KIND", "Lecture", "beats_of"]
