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
from dataclasses import asdict, dataclass, field
from typing import Any

PLAN_STATES = ("pending", "in_progress", "completed")
STEER_STATES = ("pending", "applied", "dropped")
MAX_PLAN = 24
MAX_MILESTONES = 64
MAX_STEERS = 16
TITLE_CHARS = 80
TEXT_CHARS = 200


def _short(text: Any, limit: int) -> str:
    s = " ".join(str(text or "").split())
    return s[:limit]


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
    notes: str = ""           # what to say when walking through this page (never shown, never sent to the browser)
    rev: int = 0              # 0 = listed but not finished yet
    digest: str = ""
    size: int = 0
    ready: bool = False


@dataclass
class Steer:
    seq: int
    text: str
    at: float
    state: str = "pending"
    task_id: str | None = None      # the revision turn that carried it, once applied


@dataclass
class Milestone:
    mid: str
    kind: str                 # page_ready | page_updated | step_done | steer_applied
    text: str
    at: float
    page: int | None = None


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

    # ------------------------------------------------------------------ mutators (each returns True if visible)
    def _bump(self, at: float) -> None:
        self.revision += 1
        self.updated_at = at

    def _mile(self, mid: str, kind: str, text: str, at: float, page: int | None = None) -> Milestone | None:
        if any(m.mid == mid for m in self.milestones):
            return None
        m = Milestone(mid, kind, _short(text, TEXT_CHARS), at, page)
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
        for i, row in enumerate(listed):
            f = str(row.get("file") or "")
            if not f:
                continue
            old = by_file.get(f)
            p = Page(index=i, file=f, title=_short(row.get("title"), TITLE_CHARS) or (old.title if old else ""),
                     notes=str(row.get("notes") or (old.notes if old else ""))[:2000],
                     rev=old.rev if old else 0, digest=old.digest if old else "",
                     size=old.size if old else 0, ready=old.ready if old else False)
            new.append(p)
        if [(p.file, p.title, p.index) for p in new] == [(p.file, p.title, p.index) for p in self.pages]:
            # notes are not visible: keep them fresh without a revision
            for p, q in zip(self.pages, new):
                p.notes = q.notes
            return False
        self.pages = new
        self._bump(at)
        return True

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

    def add_steer(self, text: str, at: float) -> Steer:
        seq = (self.steers[-1].seq + 1) if self.steers else 1
        s = Steer(seq, _short(text, 400), at)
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
            "pages": [{"index": p.index, "title": p.title, "rev": p.rev, "ready": p.ready} for p in self.pages],
            "steers": [{"seq": s.seq, "text": s.text, "state": s.state} for s in self.steers[-4:]],
            "progress": {"done": done, "total": total},
            "updated_at": self.updated_at,
        }

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str) -> "Board":
        d = json.loads(text)
        b = cls(canvas_id=d["canvas_id"], owner_id=d["owner_id"])
        for k in ("title", "status", "revision", "active_task", "created_at", "updated_at"):
            if k in d:
                setattr(b, k, d[k])
        b.task_ids = list(d.get("task_ids") or [])
        b.plan = [PlanStep(**x) for x in d.get("plan") or []]
        b.pages = [Page(**x) for x in d.get("pages") or []]
        b.steers = [Steer(**x) for x in d.get("steers") or []]
        b.milestones = [Milestone(**x) for x in d.get("milestones") or []]
        return b


__all__ = ["Board", "Milestone", "Page", "PlanStep", "Steer"]
