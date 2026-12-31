"""Changing a canvas while it is being made.

The user says "bigger titles" or "skip the history part" while pages are still coming. The agent's protocol
(ACP) has no way to put words into a running turn, so a change is carried out by ending the turn and going on in
the same session with a new instruction. Done at once, that throws away the page the agent is in the middle of;
so by default the change waits for the page boundary: the moment the page being written is finished and shown.

What the host does with it (``AgentTaskHost``; this module holds the wording and the waiting):

* no task is working on the canvas: one more turn in its session, right away;
* a task was accepted but its agent has not been given the instruction yet (the session is still being set up):
  the request goes in with that instruction (``fold_instruction``). There is no turn to replace yet;
* a task is working: the request goes onto the board as ``pending`` (the panel shows it); at the next finished
  page, after ``steer.boundary_wait_s`` at the latest, or at once when the user asked to replace, every pending
  request is put into one instruction and the turn is replaced with it. The replaced turn announces nothing;
* the backend takes changes itself (``capabilities().steering == "native"``): it is handed the request and
  nothing is cancelled.

A task the user stopped, or one that failed, takes its waiting requests with it: nothing starts work again behind
the user's back. A request made after the stop is a new wish and gets its turn.

The instruction tells the agent what it must not redo: the finished pages are listed, and only what the request
is about may change. Whether a page changed is not taken on the agent's word: the directory watcher publishes a
new revision only for a file whose bytes differ.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from alicization.harness.canvas.board import Board, Steer
from alicization.harness.canvas.commands import clean_text

MODES = ("boundary", "now")


def _screen_lines(board: Board, screen: dict[str, Any] | None) -> list[str]:
    """What the user was looking at when they asked (their words often mean "this one")."""
    if not screen or not screen.get("visible") or screen.get("canvas_id") != board.canvas_id:
        return []
    index = screen.get("page")
    p = board.page(index) if isinstance(index, int) else None
    if p is None:
        return []
    line = f"On the user's screen when they asked: page {p.index + 1} of {len(board.pages)} ({p.file}"
    line += f', "{clean_text(p.title, 60)}").' if p.title else ")."
    f = screen.get("focus")
    if isinstance(f, dict) and (f.get("text") or f.get("id")):
        where = ", ".join(x for x in (f"step {f['step']}" if f.get("step") else "",
                                      f"data-alice-id {f['id']}" if f.get("id") else "") if x)
        line += f' They had just clicked "{clean_text(f.get("text") or f.get("id"), 60)}"' + (f" ({where})." if where else ".")
    if screen.get("selection"):
        line += f' Text they had selected: "{clean_text(screen["selection"], 100)}".'
    return [line]


def _requests(steers: list[Steer]) -> list[str]:
    """What each of ``steers`` asks, whole (the short form on the board is for the panel, not for the agent)."""
    return [t for t in (s.instruction or s.text for s in steers) if t]


def _numbered(board: Board | None, steers: list[Steer], screens: dict[int, Any] | None) -> list[str]:
    """Each request on a line of its own, and under it what the user was looking at when they made that one."""
    out: list[str] = []
    n = 0
    for s in steers:
        t = s.instruction or s.text
        if not t:
            continue
        n += 1
        out.append(f"{n}. {t}")
        if board is not None:
            out += ["   " + line for line in _screen_lines(board, (screens or {}).get(s.seq))]
    return out


def wrap_instruction(board: Board, steers: list[Steer], screens: dict[int, Any] | None = None) -> str:
    """The instruction of the turn that carries out ``steers`` (in the order they were asked). ``screens``: what
    was on the user's screen with each of them, by the request's number (``_Waiting.screens``)."""
    asked = _requests(steers)
    out = ["[Canvas] The user asked for a change to the pages in this directory, which are shown live to them."]
    if len(asked) == 1:
        one = next(s for s in steers if s.instruction or s.text)
        out.append(f"What the user asked: {asked[0]}")
        out += _screen_lines(board, (screens or {}).get(one.seq))
    else:
        out.append("What the user asked, in order (a later request wins where two disagree):")
        out += _numbered(board, steers, screens)
    done = [p for p in board.pages if p.ready]
    todo = [p for p in board.pages if not p.ready]
    if done:
        out.append("Finished pages, already on the user's screen. Keep each of them byte-identical unless the request "
                   "is about it: " + ", ".join(f'{p.file} "{clean_text(p.title, 40)}"' for p in done) + ".")
    if todo:
        out.append("Not finished yet: " + ", ".join(f'{p.file} "{clean_text(p.title, 40)}"' for p in todo) + ".")
    if board.deleted_files:
        out.append("The user removed these pages. Do not bring them back and take them out of manifest.json: "
                   + ", ".join(board.deleted_files[-20:]) + ".")
    out.append("Apply the request to the pages it is about and to the pages not finished yet, then go on with what is "
               "not finished. To add, remove or reorder pages, change manifest.json first.")
    return "\n".join(out)


def fold_instruction(instruction: str, steers: list[Steer], board: Board | None = None,
                     screens: dict[int, Any] | None = None) -> str:
    """``instruction`` of a turn that has not begun, with the change requests that came in the meantime (and,
    given the ``board``, what the user was looking at with each: ``screens`` as for ``wrap_instruction``)."""
    asked = _numbered(board, steers, screens)
    if not asked:
        return instruction
    lines = ["[Canvas] Before you began, the user added the following. It wins where it disagrees with the above; "
             "a later line wins over an earlier one:"]
    return instruction + "\n\n" + "\n".join(lines + asked)


@dataclass
class _Waiting:
    """What goes with the pending requests of one canvas until they are carried out."""
    anchor: str = ""                              # a task of this canvas (its session is where the turn goes)
    title: str | None = None                      # these four: of the turn that carries the requests out, which
    origin_turn: str | None = None                # is one turn for all of them (the newest that brought one)
    origin_session: str | None = None
    batch_id: str | None = None
    timers: list[Any] = field(default_factory=list)
    # request -> what came with that one: the four above, and "screen", which stays that request's own
    asked: dict[int, dict[str, Any]] = field(default_factory=dict)

    def screens(self) -> dict[int, Any]:
        """What the user was looking at with each request (their words often mean "this one")."""
        return {q: c["screen"] for q, c in self.asked.items() if c.get("screen")}


_OF_THE_TURN = ("title", "origin_turn", "origin_session", "batch_id")


class SteerInbox:
    """Per canvas: the context of its pending requests and the timers that end the wait for a page boundary."""

    def __init__(self) -> None:
        self._by: dict[tuple[str, str], _Waiting] = {}

    def note(self, key: tuple[str, str], seq: int | None = None, screen: dict[str, Any] | None = None,
             **ctx: Any) -> _Waiting:
        """``seq``: the request this came with. ``screen``: what the user was looking at when they made it."""
        w = self._by.setdefault(key, _Waiting())
        for k, v in ctx.items():
            if v is not None:
                setattr(w, k, v)
        if seq is not None:
            w.asked[seq] = {"screen": screen, **{k: ctx.get(k) for k in _OF_THE_TURN}}
        return w

    def keep(self, key: tuple[str, str], seqs: list[int]) -> None:
        """Only the requests ``seqs`` still wait (the others were taken back): what goes with them is what came
        with them, and nothing of the ones that are gone."""
        w = self._by.get(key)
        if w is None:
            return
        w.asked = {q: c for q, c in w.asked.items() if q in seqs}
        left = [w.asked[q] for q in sorted(w.asked, reverse=True)]
        for k in _OF_THE_TURN:
            setattr(w, k, next((c[k] for c in left if c[k] is not None), None))

    def take(self, key: tuple[str, str]) -> _Waiting:
        """The context of the requests being carried out now; their timers are no longer needed."""
        w = self._by.pop(key, None) or _Waiting()
        try:
            me = asyncio.current_task()
        except RuntimeError:
            me = None
        for t in w.timers:
            if t is not me:                        # (a timer that ran out is the one carrying them out)
                t.cancel()
        w.timers = []
        return w

    def close(self) -> None:
        for key in list(self._by):
            self.take(key)


__all__ = ["MODES", "SteerInbox", "fold_instruction", "wrap_instruction"]
