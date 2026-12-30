"""Process-scoped canvas state for ``AgentTaskHost``: the boards, the directory watchers and the page store.

A canvas belongs to one owner (the memory user id, like every agent task) and is never visible to another one:
every lookup here takes the owner id, and the working directory and the snapshot store are keyed by it too.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import sqlite3
import time
from collections.abc import Callable
from typing import Any

from alicization.harness.canvas import canvas_config
from alicization.harness.canvas.artifacts import CanvasStore, CanvasWatcher, Scan, contract, scoped_write
from alicization.harness.canvas.board import Board, Page
from alicization.harness.canvas.render import render_page

log = logging.getLogger("harness.canvas")

_LIB_NAME = re.compile(r"^[A-Za-z0-9._-]{1,40}$")
_PLAN_LINE = re.compile(r"^\[(pending|in_progress|completed)\]\s*(.*)$")


def _part(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", s or "")[:120] or "_"


def plan_entries(text: str) -> list[tuple[str, str]]:
    """``describe.activity_from_update`` renders an ACP plan as ``[status] text`` lines; read them back."""
    out: list[tuple[str, str]] = []
    for line in (text or "").splitlines():
        m = _PLAN_LINE.match(line.strip())
        if m and m.group(2).strip():
            out.append((m.group(1), m.group(2).strip()))
    return out


class CanvasHub:
    def __init__(self, cfg: dict[str, Any] | None, *, root: str, store_dir: str, state_path: str | None = None,
                 libs_dir: str | None = None, clock: Callable[[], float] = time.time):
        self.cfg = canvas_config(cfg)
        self.root = os.path.realpath(os.path.abspath(root))
        self.store = CanvasStore(store_dir)
        self.clock = clock
        self._boards: dict[tuple[str, str], Board] = {}
        self._watchers: dict[tuple[str, str], CanvasWatcher] = {}
        self._loaded: set[str] = set()
        self.libs: dict[str, str] = {}
        if libs_dir and os.path.isdir(libs_dir):
            for name in sorted(os.listdir(libs_dir)):
                stem = name[:-7] if name.endswith(".min.js") else name[:-3] if name.endswith(".js") else None
                if stem and _LIB_NAME.match(stem):
                    with contextlib.suppress(OSError), open(os.path.join(libs_dir, name), encoding="utf-8") as f:
                        self.libs[stem] = f.read()
        self._db = sqlite3.connect(state_path or ":memory:", check_same_thread=False)
        if state_path and state_path != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS canvas_boards (owner_id TEXT NOT NULL, canvas_id TEXT NOT NULL, "
            "revision INTEGER NOT NULL, updated_at REAL NOT NULL, board TEXT NOT NULL, "
            "PRIMARY KEY (owner_id, canvas_id))")
        self._db.commit()

    # ------------------------------------------------------------------ boards
    def _load(self, owner: str) -> None:
        if owner in self._loaded:
            return
        self._loaded.add(owner)
        rows = self._db.execute("SELECT board FROM canvas_boards WHERE owner_id = ? ORDER BY updated_at DESC LIMIT 20",
                                (owner,)).fetchall()
        for (text,) in rows:
            try:
                b = Board.from_json(text)
            except Exception:  # noqa: BLE001 - a row written by a different version: skip it, keep the rest
                log.warning("canvas board of %s could not be read", owner)
                continue
            self._boards.setdefault((owner, b.canvas_id), b)

    def save(self, board: Board) -> None:
        self._db.execute(
            "INSERT INTO canvas_boards (owner_id, canvas_id, revision, updated_at, board) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(owner_id, canvas_id) DO UPDATE SET revision = excluded.revision, "
            "updated_at = excluded.updated_at, board = excluded.board",
            (board.owner_id, board.canvas_id, board.revision, board.updated_at, board.to_json()))
        self._db.commit()

    def get(self, owner: str, canvas_id: str | None) -> Board | None:
        self._load(owner)
        return self._boards.get((owner, canvas_id or ""))

    def boards(self, owner: str) -> list[Board]:
        """This owner's canvases, most recently changed first."""
        self._load(owner)
        return sorted((b for (o, _), b in self._boards.items() if o == owner), key=lambda b: -b.updated_at)

    def directory(self, owner: str, canvas_id: str) -> str:
        return os.path.join(self.root, _part(owner), _part(canvas_id))

    def create(self, owner: str, canvas_id: str, title: str) -> tuple[Board, str]:
        """A new canvas and its (empty) working directory."""
        self._load(owner)
        d = self.directory(owner, canvas_id)
        os.makedirs(d, exist_ok=True)
        now = self.clock()
        b = Board(canvas_id=canvas_id, owner_id=owner, created_at=now, updated_at=now)
        b.set_title(title, now)
        self._boards[(owner, canvas_id)] = b
        self.save(b)
        return b, d

    def owns_directory(self, path: str | None) -> bool:
        """``path`` is a canvas working directory of this hub (``<root>/<owner>/<canvas_id>``)."""
        if not path:
            return False
        full = os.path.realpath(path)
        try:
            if os.path.commonpath([full, self.root]) != self.root:
                return False
        except ValueError:
            return False
        rel = os.path.relpath(full, self.root).split(os.sep)
        return len(rel) == 2 and all(p not in ("", ".", "..") for p in rel)

    def permission_policy(self, session: Any, details: Any) -> str | None:
        """``AcpBackend.permission_policy``: "allow" for a file write inside the session's own canvas directory
        (only with ``auto_allow_scoped_writes``), else None = ask the user as always."""
        if not self.cfg["auto_allow_scoped_writes"]:
            return None
        cwd = getattr(session, "cwd", None)
        if self.owns_directory(cwd) and scoped_write(details, cwd):
            return "allow"
        return None

    def contract(self) -> str:
        return contract(sorted(self.libs))

    # ------------------------------------------------------------------ pages
    def scan_io(self, owner: str, canvas_id: str, final: bool = False) -> Scan:
        """The file half of a scan: read the directory, store the bytes of finished pages. Touches no board, so
        it may run in a worker thread while the event loop keeps serving audio."""
        key = (owner, canvas_id)
        w = self._watchers.get(key)
        if w is None:
            w = self._watchers[key] = CanvasWatcher(self.directory(owner, canvas_id), max_pages=self.cfg["max_pages"],
                                                    max_page_bytes=self.cfg["max_page_bytes"])
        res = w.scan(final=final)
        for pf in res.finished:
            self.store.put(owner, canvas_id, pf.digest, pf.data)
        return res

    def apply(self, owner: str, canvas_id: str, res: Scan) -> list[Page]:
        """The board half (event loop): returns the pages this scan published; the board's revision has moved if
        anything visible changed."""
        b = self.get(owner, canvas_id)
        if b is None:
            return []
        before = b.revision
        now = self.clock()
        if res.title:
            b.set_title(res.title, now)
        b.sync_pages(res.listed, now)
        out: list[Page] = []
        for pf in res.finished:
            pub = b.publish_page(pf.file, pf.digest, len(pf.data), now, title=pf.title)
            if pub is not None:
                out.append(pub)
            elif not any(x.file == pf.file for x in b.pages):
                w = self._watchers.get((owner, canvas_id))
                if w is not None:
                    w.forget(pf.file)          # not on the board (yet): offer it again on a later scan
        if b.revision != before:
            self.save(b)
        return out

    def scan(self, owner: str, canvas_id: str, final: bool = False) -> list[Page]:
        return self.apply(owner, canvas_id, self.scan_io(owner, canvas_id, final=final))

    def document(self, owner: str, canvas_id: str, index: int, rev: int | None = None,
                 page_id: str | None = None) -> tuple[str, int, str] | None:
        """(frame document, rev, page id) of one finished page, or None. Only the newest revision is served: a
        request for an older ``rev``, or for a position that holds another page by now (``page_id``), gets None
        and the browser asks again with the board it has by then."""
        b = self.get(owner, canvas_id)
        p = b.page(index) if b is not None else None
        if p is None or not p.ready or (rev is not None and int(rev) != p.rev) or (page_id and page_id != p.page_id):
            return None
        data = self.store.get(owner, canvas_id, p.digest)
        if data is None:
            return None
        return render_page(data, token=f"{canvas_id}:{p.page_id}:{p.rev}", libs=self.libs), p.rev, p.page_id

    def delete_page(self, owner: str, canvas_id: str, index: int) -> Page | None:
        """The user removed a page (0-based). The file is left alone; the board never lists it again."""
        b = self.get(owner, canvas_id)
        gone = b.delete_page(index, self.clock()) if b is not None else None
        if gone is not None:
            self.save(b)
        return gone

    def follow_up_note(self, owner: str, canvas_id: str) -> str:
        """What a follow-up instruction into a canvas session is given on top of the user's words."""
        b = self.get(owner, canvas_id)
        lines = ["[Canvas] This is a change to the pages you built in this directory, shown live to the user. "
                 "Edit only the pages it affects, keep every other file byte-identical, keep manifest.json in step."]
        if b is not None and b.deleted_files:
            lines.append("The user removed these pages. Do not bring them back and take them out of manifest.json: "
                         + ", ".join(b.deleted_files[-20:]) + ".")
        return "\n".join(lines)

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._db.close()


__all__ = ["CanvasHub", "plan_entries"]
