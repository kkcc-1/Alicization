"""The blackboard of one canvas: what a task has planned, what is finished, what the user asked to change.

One ``Board`` per canvas. ``canvas_id`` is the id of the task that created it and stays the same for every later
revision turn in the same agent session (each of those is its own ``task_id``).

``revision`` only moves when something a person could notice changed: the status, the plan, a page, a steer. A
consumer that holds revision ``n`` drops any snapshot with a lower one, so events may be coalesced or arrive late
without the screen ever going back in time.

``milestones`` is the list the progress announcer reads: each has a stable id, so "already mentioned" survives a
replaced or interrupted announcement.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

PLAN_STATES = ("pending", "in_progress", "completed")
STEER_STATES = ("pending", "applied", "dropped")
ENDED = ("completed", "failed", "cancelled")       # a canvas whose work is over (the task statuses that say so)
MAX_PLAN = 24
MAX_MILESTONES = 64
MAX_STEERS = 16
STEER_CHARS = 8000        # a change request as the agent gets it: far more than is said in one turn
TITLE_CHARS = 80
TEXT_CHARS = 200


def _short(text: Any, limit: int) -> str:
    s = " ".join(str(text or "").split())
    return s[:limit]


MAX_BEATS = 12            # spoken beats kept per page
BEAT_CHARS = 300
_SENTENCE_END = re.compile(r"(?<=[。！？!?])\s*|(?<=\.)\s+|\n+")


def normalize_notes(raw: Any) -> list[str]:
    """A page's narration as short beats (a beat is one or two sentences: one spoken turn). The manifest gives
    a list, one beat per ``data-step``; a single string is split at sentence ends."""
    if isinstance(raw, (list, tuple)):
        parts = [_short(x, BEAT_CHARS) for x in raw if isinstance(x, (str, int, float))]
    elif isinstance(raw, str):
        parts = [_short(x, BEAT_CHARS) for x in _SENTENCE_END.split(raw)]
    else:
        parts = []
    return [x for x in parts if x][:MAX_BEATS]


@dataclass
class PlanStep:
    id: str
    text: str
    status: str = "pending"


@dataclass
class Page:
    index: int                # 0-based position in the manifest
    file: str
    title: str = ""
    notes: list[str] = field(default_factory=list)   # narration beats (never shown, never sent to the browser)
    rev: int = 0              # 0 = listed but not finished yet
    digest: str = ""
    size: int = 0
    ready: bool = False
    page_id: str = ""         # stays with the page when its position changes (the browser's cache key)


@dataclass
class Steer:
    seq: int
    text: str                       # what was asked, in short: for the panel and the progress line
    at: float
    state: str = "pending"
    task_id: str | None = None      # the revision turn that carried it, once applied
    instruction: str = ""           # the whole request as the agent gets it ("" on an older board: ``text`` is it)
    turn: str | None = None         # the user turn that asked for it and that turn's session, when known: a stop
    session: str | None = None      # said right after the turn takes back what the turn asked for
    screen: Any = None              # what the user was looking at when they asked (not kept beyond this process)


@dataclass
class Milestone:
    mid: str
    kind: str                 # page_ready | page_updated | step_done | steer_applied
    text: str
    at: float
    page: int | None = None
    run: int = 0              # the board's ``run`` it appeared in


@dataclass
class Board:
    canvas_id: str
    owner_id: str
    title: str = ""
    status: str = "queued"    # the status of the newest task working on it (TaskLedger statuses)
    revision: int = 0
    active_task: str | None = None
    task_ids: list[str] = field(default_factory=list)
    plan: list[PlanStep] = field(default_factory=list)
    pages: list[Page] = field(default_factory=list)
    steers: list[Steer] = field(default_factory=list)
    milestones: list[Milestone] = field(default_factory=list)
    created_at: float = 0.0
    updated_at: float = 0.0
    next_page_seq: int = 1
    deleted_files: list[str] = field(default_factory=list)   # pages the user removed: never listed again
    run: int = 0              # how many times work began on it: a first task, or one more after the work had ended

    # ------------------------------------------------------------------ mutators (each returns True if visible)
    def _bump(self, at: float) -> None:
        self.revision += 1
        self.updated_at = at

    def _mile(self, mid: str, kind: str, text: str, at: float, page: int | None = None) -> Milestone | None:
        if any(m.mid == mid for m in self.milestones):
            return None
        m = Milestone(mid, kind, _short(text, TEXT_CHARS), at, page, self.run)
        self.milestones.append(m)
        del self.milestones[:-MAX_MILESTONES]
        return m

    def set_title(self, title: str, at: float) -> bool:
        t = _short(title, TITLE_CHARS)
        if not t or t == self.title:
            return False
        self.title = t
        self._bump(at)
        return True

    def set_status(self, status: str, at: float, task_id: str | None = None) -> bool:
        changed = status != self.status
        if task_id and task_id not in self.task_ids:
            self.task_ids.append(task_id)
            changed = True
        if task_id and task_id != self.active_task:
            if self.active_task is None or self.status in ENDED:
                self.run += 1                    # (a task that takes over from one still at work stays in its run)
            self.active_task = task_id
            changed = True
        if not changed:
            return False
        self.status = status
        self._bump(at)
        return True

    def set_plan(self, entries: list[tuple[str, str]], at: float) -> bool:
        """``entries``: (status, text) in order. A step that turns ``completed`` becomes a milestone."""
        new: list[PlanStep] = []
        for i, (status, text) in enumerate(entries[:MAX_PLAN]):
            t = _short(text, TEXT_CHARS)
            if not t:
                continue
            new.append(PlanStep(f"s{i + 1}", t, status if status in PLAN_STATES else "pending"))
        if [(s.text, s.status) for s in new] == [(s.text, s.status) for s in self.plan]:
            return False
        was_done = {s.text for s in self.plan if s.status == "completed"}
        self.plan = new
        for s in new:
            if s.status == "completed" and s.text not in was_done:
                self._mile(f"step:{s.text}", "step_done", s.text, at)
        self._bump(at)
        return True

    def sync_pages(self, listed: list[dict[str, Any]], at: float) -> bool:
        """The manifest's page list (order, file, title, notes). Finished pages keep their rev / digest."""
        by_file = {p.file: p for p in self.pages}
        new: list[Page] = []
        for row in listed:
            f = str(row.get("file") or "")
            if not f or f in self.deleted_files or any(p.file == f for p in new):
                continue
            old = by_file.get(f)
            pid = old.page_id if old else ""
            if not pid:
                pid = f"p{self.next_page_seq}"
                self.next_page_seq += 1
            p = Page(index=len(new), file=f, title=_short(row.get("title"), TITLE_CHARS) or (old.title if old else ""),
                     notes=normalize_notes(row.get("notes")) or (old.notes if old else []),
                     rev=old.rev if old else 0, digest=old.digest if old else "",
                     size=old.size if old else 0, ready=old.ready if old else False, page_id=pid)
            new.append(p)
        if [(p.file, p.title, p.index) for p in new] == [(p.file, p.title, p.index) for p in self.pages]:
            # notes are not visible: keep them fresh without a revision
            for p, q in zip(self.pages, new):
                p.notes = q.notes
            return False
        self.pages = new
        self._bump(at)
        return True

    def delete_page(self, index: int, at: float) -> Page | None:
        """The user removed a page. Its file stays on disk (the agent's directory is not edited from here) but is
        never listed again, whatever the manifest says; the remaining pages close the gap."""
        if not 0 <= index < len(self.pages):
            return None
        gone = self.pages.pop(index)
        if gone.file not in self.deleted_files:
            self.deleted_files.append(gone.file)
        for i, p in enumerate(self.pages):
            p.index = i
        self._mile(f"deleted:{gone.file}", "page_deleted", gone.title or f"page {index + 1}", at, index)
        self._bump(at)
        return gone

    def publish_page(self, file: str, digest: str, size: int, at: float, title: str = "") -> Page | None:
        """A page file is complete and its content differs from the last published one: rev + 1."""
        p = next((x for x in self.pages if x.file == file), None)
        if p is None or p.digest == digest:
            return None
        first = p.rev == 0
        p.rev += 1
        p.digest, p.size, p.ready = digest, size, True
        if title and not p.title:
            p.title = _short(title, TITLE_CHARS)
        label = p.title or f"page {p.index + 1}"
        self._mile(f"page:{p.file}:{p.rev}", "page_ready" if first else "page_updated", label, at, p.index)
        self._bump(at)
        return p

    def add_steer(self, text: str, at: float, asked: str | None = None, turn: str | None = None,
                  session: str | None = None, screen: Any = None) -> Steer:
        """``text``: the request as the agent is to get it, kept whole (the caller may have put earlier turns in
        front of it and the user's own words behind it). ``asked``: what was asked alone, when the caller has
        it; the short form is made of that, else of the beginning of ``text``."""
        seq = (self.steers[-1].seq + 1) if self.steers else 1
        s = Steer(seq, _short(asked or text, 400), at, instruction=str(text or "").strip()[:STEER_CHARS],
                  turn=turn, session=session, screen=screen)
        self.steers.append(s)
        del self.steers[:-MAX_STEERS]
        self._bump(at)
        return s

    def pending_steers(self) -> list[Steer]:
        return [s for s in self.steers if s.state == "pending"]

    def mark_steers(self, seqs: list[int], state: str, at: float, task_id: str | None = None) -> list[Steer]:
        out = [s for s in self.steers if s.seq in seqs and s.state == "pending"]
        for s in out:
            s.state, s.task_id = state, task_id
            if state == "applied":
                self._mile(f"steer:{s.seq}", "steer_applied", s.text, at)
        if out:
            self._bump(at)
        return out

    def pass_on_steers(self, seqs: list[int], task_id: str | None) -> None:
        """The turn that was to carry these out was replaced before its agent was given it: ``task_id``, the turn
        that took its place, carries them out."""
        for s in self.steers:
            if s.seq in seqs and s.state == "applied":
                s.task_id = task_id

    def take_back_steers(self, seqs: list[int], at: float) -> list[Steer]:
        """Requests the user took back before anything came of them: ones that still wait, and ones handed to an
        agent that had not read them (the caller knows which). They are no news either."""
        out = [s for s in self.steers if s.seq in seqs and s.state in ("pending", "applied")]
        for s in out:
            s.state = "dropped"
        gone = {f"steer:{s.seq}" for s in out}
        self.milestones = [m for m in self.milestones if m.mid not in gone]
        if out:
            self._bump(at)
        return out

    # ------------------------------------------------------------------ views
    def progress(self) -> tuple[int, int]:
        """(done, total): pages when the manifest lists any, else plan steps."""
        if self.pages:
            return sum(1 for p in self.pages if p.ready), len(self.pages)
        return sum(1 for s in self.plan if s.status == "completed"), len(self.plan)

    def page(self, index: int) -> Page | None:
        return self.pages[index] if 0 <= index < len(self.pages) else None

    def public(self) -> dict[str, Any]:
        """What the browser gets (``canvas.board``). No notes, no file names, no digests."""
        done, total = self.progress()
        return {
            "canvas_id": self.canvas_id, "revision": self.revision, "status": self.status, "title": self.title,
            "task_id": self.active_task,
            "plan": [{"id": s.id, "text": s.text, "status": s.status} for s in self.plan],
            "pages": [{"index": p.index, "id": p.page_id, "title": p.title, "rev": p.rev, "ready": p.ready}
                      for p in self.pages],
            "steers": [{"seq": s.seq, "text": s.text, "state": s.state} for s in self.steers[-4:]],
            "progress": {"done": done, "total": total},
            "updated_at": self.updated_at,
        }

    def to_json(self) -> str:
        d = asdict(self)
        for s in d["steers"]:
            s.pop("screen", None)                    # (of this process: whatever a client sent is not written down)
        return json.dumps(d, ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str) -> "Board":
        d = json.loads(text)
        b = cls(canvas_id=d["canvas_id"], owner_id=d["owner_id"])
        for k in ("title", "status", "revision", "active_task", "created_at", "updated_at", "next_page_seq", "run"):
            if k in d:
                setattr(b, k, d[k])
        b.task_ids = list(d.get("task_ids") or [])
        b.deleted_files = [str(x) for x in d.get("deleted_files") or []]
        b.plan = [PlanStep(**x) for x in d.get("plan") or []]
        b.pages = [Page(**{**x, "notes": normalize_notes(x.get("notes"))}) for x in d.get("pages") or []]
        for p in b.pages:                        # a board stored before pages had ids
            if not p.page_id:
                p.page_id = f"p{b.next_page_seq}"
                b.next_page_seq += 1
        b.steers = [Steer(**x) for x in d.get("steers") or []]
        b.milestones = [Milestone(**x) for x in d.get("milestones") or []]
        return b


__all__ = ["Board", "Milestone", "Page", "PlanStep", "Steer", "normalize_notes"]
