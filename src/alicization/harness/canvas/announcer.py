"""A word about progress while a canvas is being made, only in a quiet window.

A canvas task can run for minutes. Its result is announced by the harness as always (``task_result``); in between,
``ProgressAnnouncer`` may queue one ``task_progress`` notification: the reply model then says, in character, what
just got done. How it is said is the model's; whether and when is decided here, by rule:

* never over anyone: the floor is free, the user has been quiet for ``quiet_ms`` and her last reply ended
  ``gap_ms`` ago (both stricter than what a result needs), nothing is suppressed, the user is around;
* never a stream: not before ``first_after_s`` of a task, ``min_gap_s`` between two lines (longer while the user
  is looking at that canvas: the page itself shows the progress), ``max_per_task`` in all;
* only news: milestones no line has mentioned yet, several in one line; with none for ``stall_s``, a single
  "still working";
* results first: nothing is queued while a result or a permission request waits, and a canvas that reached its
  end takes its unspoken progress line with it.

A line is queued at the moment it may be spoken, never kept for later: one that did not get to play is withdrawn
and written again from the board as it is then. One the user heard any part of counts as said.

Time here is the conversation's clock (the floor's ``now``), never a board's timestamps: boards are stamped by the
process-wide host, whose clock is another one. ``observe`` is what notices, on the conversation's clock, that work
began or that something new was finished.

The limits count per run of a canvas (``Board.run``): from the moment work begins on it until that work ends. A
change the user asks for mid-way replaces the task but not the run, so it neither restarts the count nor the wait
before the first line; what the board says was finished in an earlier run is not news.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from alicization.harness.canvas.board import Board
from alicization.harness.notifications import Notification, NotificationQueue, make_envelope

KIND = "task_progress"
NEWS = frozenset({"page_ready", "page_updated", "step_done", "steer_applied"})   # milestones worth a word
ACTIVE = ("queued", "running")
MAX_NEWS = 5

# the harness's own wording, carried in the envelope next to the payload (the payload stays quoted data)
INSTRUCTION = {
    "ja": "後ろの作業はまだ続いている。payload の new にある「今できたところ」を、いつもの口調で一言か二言だけ伝える。"
          "番号・ファイル名・JSON は言わない。質問しない。いつ終わるかを約束しない。"
          "still_working が true なら、まだ作っている途中だとだけ一言伝える。",
    "zh": "后台的工作还在进行。用你平时的口吻，一两句话说一下 payload 的 new 里刚做好的部分。"
          "不说编号、文件名、JSON；不提问；不承诺什么时候做完。still_working 为 true 时，只说一句还在做。",
    "en": "The background work is still going. In your usual voice, say in one or two short sentences what just got "
          "done (payload.new). No IDs, file names or JSON; no questions; no promise of when it will be finished. "
          "If still_working is true, only say that it is still being made.",
}


@dataclass
class _Track:
    """What has been said about one canvas during one run of work on it."""
    run: int = 0
    started_at: float = 0.0
    last_at: float = float("-inf")
    news_at: float = float("-inf")           # when a milestone was last seen to appear
    count: int = 0
    seen: set[str] = field(default_factory=set)
    mentioned: set[str] = field(default_factory=set)
    stalled: bool = False


class ProgressAnnouncer:
    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        self._tracks: dict[str, _Track] = {}
        self._last_any = float("-inf")

    def reset(self) -> None:
        self._tracks.clear()
        self._last_any = float("-inf")

    def observe(self, boards: list[Board], now: float) -> None:
        """Look at the boards (every harness poll, whoever has the floor): work that began starts its clock, a
        milestone that appeared is noted as news of this moment."""
        for b in boards:
            if b.status not in ACTIVE:
                continue
            ids = {m.mid for m in b.milestones if m.kind in NEWS}
            t = self._tracks.get(b.canvas_id)
            if t is None or t.run != b.run:
                # a run first seen now. What earlier runs finished is not news; what this one already finished is
                # (a first page can be there before the first look)
                t = self._tracks[b.canvas_id] = _Track(
                    run=b.run, started_at=now, mentioned={m.mid for m in b.milestones if m.run < b.run})
            if ids - t.seen:
                t.seen |= ids
                t.news_at = now

    # ------------------------------------------------------------------ deciding
    @staticmethod
    def withdraw(queue: NotificationQueue) -> None:
        """A line that was queued but did not get to play is not kept: it would be old news by the time it does."""
        queue.drop(lambda n: n.kind == KIND, reason="superseded")

    def poll(self, boards: list[Board], floor: Any, *, visible: str | None, queue: NotificationQueue,
             lang: str | None) -> Notification | None:
        """Called when the floor is free, right before the next notification is picked. Queues at most one
        progress line and returns it."""
        now = floor.now()
        self.observe(boards, now)
        active = [b for b in boards if b.status in ACTIVE]
        self.withdraw(queue)
        c = self.cfg
        if not c["enabled"] or not active or not floor.free() or floor.suppressed():
            return None
        if (floor.quiet_s() < c["quiet_ms"] / 1000.0 or floor.since_assistant_s() < c["gap_ms"] / 1000.0
                or floor.user_idle_s() > c["absent_after_s"]):
            return None
        if queue.pending() or now - self._last_any < c["min_gap_s"]:
            return None                              # a result or a permission request goes first
        for b in active:
            t = self._tracks[b.canvas_id]
            gap = c["min_gap_s"] * (c["visible_gap_factor"] if visible == b.canvas_id else 1.0)
            if now - t.started_at < c["first_after_s"] or t.count >= c["max_per_task"] or now - t.last_at < gap:
                continue
            fresh = [m for m in b.milestones if m.kind in NEWS and m.mid not in t.mentioned]
            stall = False
            if not fresh:
                stall = not t.stalled and now - max(t.started_at, t.last_at, t.news_at) >= c["stall_s"]
                if not stall:
                    continue
            done, total = b.progress()
            payload: dict[str, Any] = {"task": b.title, "done": done, "total": total,
                                       "new": [m.text for m in fresh[-MAX_NEWS:]]}
            if stall:
                payload["still_working"] = True
            env = make_envelope(KIND, b.active_task or b.canvas_id, "running", payload, output_language=lang or None)
            env["instruction"] = INSTRUCTION.get(lang or "ja") or INSTRUCTION["ja"]
            return queue.push(env, canvas_id=b.canvas_id, milestone_ids=[m.mid for m in fresh], stall=stall)
        return None

    # ------------------------------------------------------------------ what became of a line
    def on_settled(self, n: Notification, *, heard: bool, now: float) -> None:
        """The reply that carried ``n`` is over. ``heard``: any of it reached the user (then its news is said,
        cut short or not); nothing heard = nothing said, the next quiet window writes it again."""
        t = self._tracks.get(n.meta.get("canvas_id") or "")
        if t is None or not heard:
            return
        t.mentioned.update(n.meta.get("milestone_ids") or [])
        t.stalled = t.stalled or bool(n.meta.get("stall"))
        t.count += 1
        t.last_at = self._last_any = now

    def on_asked(self, boards: list[Board], now: float) -> None:
        """The user asked how it is going and was answered: that was a progress report."""
        for b in boards:
            t = self._tracks.get(b.canvas_id)
            if t is not None and b.status in ACTIVE:
                t.mentioned.update(m.mid for m in b.milestones)
                t.last_at = self._last_any = now

    def on_terminal(self, canvas_id: str, queue: NotificationQueue) -> None:
        """The canvas's task ended: its result is what is said now, not a progress line still waiting. (What was
        said stays on record: a task that ends is not always the end of the run.)"""
        queue.drop(lambda n: n.kind == KIND and n.meta.get("canvas_id") == canvas_id, reason="task_ended")


__all__ = ["INSTRUCTION", "KIND", "ProgressAnnouncer"]
