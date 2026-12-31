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
import threading
import time
from collections.abc import Callable
from typing import Any

from alicization.harness.canvas import canvas_config
from alicization.harness.canvas.artifacts import CanvasStore, CanvasWatcher, Scan, contract, path_part, scoped_write
from alicization.harness.canvas.board import Board, Page
from alicization.harness.canvas.render import render_page
from alicization.harness.canvas.theme import load_theme

log = logging.getLogger("harness.canvas")

_LIB_NAME = re.compile(r"^[A-Za-z0-9._-]{1,40}$")
_PLAN_LINE = re.compile(r"^\[(pending|in_progress|completed)\]\s*(.*)$")


def plan_entries(text: str) -> list[tuple[str, str]]:
    """``describe.activity_from_update`` renders an ACP plan as ``[status] text`` lines; read them back."""
    out: list[tuple[str, str]] = []
    for line in (text or "").splitlines():
        m = _PLAN_LINE.match(line.strip())
        if m and m.group(2).strip():
            out.append((m.group(1), m.group(2).strip()))
    return out


def store_clear_of(store: str, root: str) -> bool:
    """May the snapshots of finished pages be kept in ``store`` when the canvases' directories are under ``root``
    (``<root>/<owner>/<canvas_id>``)? Not in the root itself nor in a directory above it: the snapshots would lie
    among the directories the agents write in, and no directory would be known as a canvas's any more
    (``owns_directory`` leaves out all that is under the store). Under the root only as a directory right below
    it whose name begins with a dot: right below the root are the owners' directories, and none of those begins
    with one (``CanvasHub.directory``), so it is in no owner's directory and in no canvas's."""
    s, r = os.path.realpath(os.path.abspath(store)), os.path.realpath(os.path.abspath(root))
    try:
        if os.path.commonpath([s, r]) == s:
            return False
        if os.path.commonpath([s, r]) == r:
            rel = os.path.relpath(s, r)
            return os.sep not in rel and rel.startswith(".")
    except ValueError:                               # (nothing in common, e.g. another drive)
        pass
    return True


class CanvasHub:
    def __init__(self, cfg: dict[str, Any] | None, *, root: str, store_dir: str, state_path: str | None = None,
                 libs_dir: str | None = None, clock: Callable[[], float] = time.time):
        self.cfg = canvas_config(cfg)
        self.root = os.path.realpath(os.path.abspath(root))
        if not store_clear_of(store_dir, self.root):
            raise ValueError(
                f"controller.harness.canvas.store {store_dir!r} cannot be where the canvases are: not canvas.root "
                f"({self.root!r}) itself, not a directory above it, and under it only a directory right below it "
                f"whose name begins with a dot (such as .store)")
        self.store = CanvasStore(store_dir)
        self.clock = clock
        self._boards: dict[tuple[str, str], Board] = {}
        self._watchers: dict[tuple[str, str], CanvasWatcher] = {}
        # scans of a canvas run one at a time, and what they found is put on the board in the order they ran
        self._scan_locks: dict[tuple[str, str], threading.Lock] = {}
        self._scans: dict[tuple[str, str], list[Scan]] = {}
        self._loaded: set[str] = set()
        # the stylesheet every page gets, if the deployment names one (read once; a bad one stops the start)
        self.theme = load_theme(self.cfg["theme_css"], self.cfg["theme_guide"], self.cfg["theme_palette"])
        self.libs: dict[str, str] = {}
        if libs_dir and os.path.isdir(libs_dir):
            for name in sorted(os.listdir(libs_dir)):
                stem = name[:-7] if name.endswith(".min.js") else name[:-3] if name.endswith(".js") else None
                if stem and _LIB_NAME.match(stem):
                    with contextlib.suppress(OSError), open(os.path.join(libs_dir, name), encoding="utf-8") as f:
                        self.libs[stem] = f.read()
        if state_path and state_path != ":memory:":
            # (a new deployment: the hub is built before the task store, which would otherwise have made this)
            os.makedirs(os.path.dirname(os.path.abspath(state_path)), exist_ok=True)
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
        """``<root>/<owner>/<canvas_id>``. An owner's directory never begins with a dot: those names, right under
        the root, are for what is no owner's (the snapshots, ``store_clear_of``)."""
        mine = path_part(owner)
        return os.path.join(self.root, "_" + mine[1:] if mine.startswith(".") else mine, path_part(canvas_id))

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
        store = os.path.realpath(self.store.root)    # (kept under the root when no other place is configured)
        try:
            if os.path.commonpath([full, self.root]) != self.root or os.path.commonpath([full, store]) == store:
                return False
        except ValueError:
            return False
        rel = os.path.relpath(full, self.root).split(os.sep)
        # (a name with a dot in front, right under the root, is no owner's: ``directory``)
        return len(rel) == 2 and all(p not in ("", ".", "..") for p in rel) and not rel[0].startswith(".")

    def permission_policy(self, session: Any, details: Any, tool_call: Any = None) -> str | None:
        """``AcpBackend.permission_policy``: "allow" for a file write inside the session's own canvas directory
        (only with ``auto_allow_scoped_writes``), else None = ask the user as always. ``tool_call`` is the
        request as the agent sent it: a page is longer than what ``details`` keeps of an input."""
        if not self.cfg["auto_allow_scoped_writes"]:
            return None
        cwd = getattr(session, "cwd", None)
        if self.owns_directory(cwd) and scoped_write(details, cwd, tool_call):
            return "allow"
        return None

    def contract(self) -> str:
        return contract(sorted(self.libs), self.theme.guide if self.theme is not None else "")

    # ------------------------------------------------------------------ pages
    def _scan_lock(self, key: tuple[str, str]) -> threading.Lock:
        return self._scan_locks.setdefault(key, threading.Lock())

    def scan_io(self, owner: str, canvas_id: str, final: bool = False) -> Scan:
        """The file half of a scan: read the directory, store the bytes of finished pages. Touches no board, so
        it may run in a worker thread while the event loop keeps serving audio.

        One scan of a canvas at a time: the watch loop's runs in a worker thread and the last scan of a turn on
        the event loop, and a watcher is not made for both at once. What a scan found waits until ``take_scans``
        hands it to the board, oldest first, so a scan that was under way when a later one was made is put on
        the board before it and never after (its page list is the older one)."""
        key = (owner, canvas_id)
        with self._scan_lock(key):
            w = self._watchers.get(key)
            if w is None:
                w = self._watchers[key] = CanvasWatcher(self.directory(owner, canvas_id),
                                                        max_pages=self.cfg["max_pages"],
                                                        max_page_bytes=self.cfg["max_page_bytes"])
            res = w.scan(final=final)
            for pf in res.finished:
                self.store.put(owner, canvas_id, pf.digest, pf.data)
            self._scans.setdefault(key, []).append(res)
        return res

    def take_scans(self, owner: str, canvas_id: str) -> list[Scan]:
        """What the scans of this canvas found and the board has not been given yet, in the order they ran."""
        key = (owner, canvas_id)
        with self._scan_lock(key):
            return self._scans.pop(key, [])

    def apply(self, owner: str, canvas_id: str, res: Scan) -> list[Page]:
        """The board half (event loop): returns the pages this scan published; the board's revision has moved if
        anything visible changed."""
        b = self.get(owner, canvas_id)
        if b is None:
            return []
        before = b.revision
        notes = [(p.page_id, list(p.notes)) for p in b.pages]
        now = self.clock()
        if res.title:
            b.set_title(res.title, now)
        b.sync_pages(res.listed, now)
        out: list[Page] = []
        for pf in res.finished:
            pub = b.publish_page(pf.file, pf.digest, len(pf.data), now, title=pf.title)
            if pub is not None:
                out.append(pub)
            # (else it is as it was, or a page the user removed that the list still names: the list of this same
            # scan was put on the board just above, so there is no "not on the board yet" to wait for)
        if b.revision != before or [(p.page_id, list(p.notes)) for p in b.pages] != notes:
            # (what she is to say about a page is not shown, so it moves no revision: it is kept all the same)
            self.save(b)
        return out

    def scan(self, owner: str, canvas_id: str, final: bool = False) -> list[Page]:
        self.scan_io(owner, canvas_id, final=final)
        return [p for res in self.take_scans(owner, canvas_id) for p in self.apply(owner, canvas_id, res)]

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
        t = self.theme
        return (render_page(data, token=f"{canvas_id}:{p.page_id}:{p.rev}", libs=self.libs,
                            theme=t.css if t is not None else None, palette=t.vars_css if t is not None else None),
                p.rev, p.page_id)

    def delete_page(self, owner: str, canvas_id: str, index: int) -> Page | None:
        """The user removed a page (0-based). The file is left alone; the board never lists it again."""
        b = self.get(owner, canvas_id)
        gone = b.delete_page(index, self.clock()) if b is not None else None
        if gone is not None:
            self.save(b)
        return gone

    def steer_instruction(self, owner: str, canvas_id: str, steers: list[Any]) -> str:
        """The instruction of the turn that carries out the user's change requests (see ``steer``)."""
        from alicization.harness.canvas.steer import wrap_instruction
        return wrap_instruction(self.get(owner, canvas_id), steers)

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._db.close()


__all__ = ["CanvasHub", "plan_entries", "store_clear_of"]
