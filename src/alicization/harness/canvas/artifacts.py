"""One canvas working directory watched for finished pages, and the store their snapshots go to.

The agent's contract (``CONTRACT`` below, sent with the task): one self-contained HTML file per page plus
``manifest.json`` listing them in order. ``CanvasWatcher.scan()`` reads the directory and says which pages are
*finished and changed*; the caller publishes those (``Board.publish_page``) and stores the bytes it was given, so
the browser is always served exactly what was fingerprinted, never a file the agent is still writing.

A page is finished when all of these hold:

* it is a regular file directly inside the canvas directory (no sub-path, no symlink), ``.html`` / ``.htm`` /
  ``.svg``, at most ``max_page_bytes``;
* its size and mtime did not change since the previous scan (``final=True`` skips this: the task ended) - and
  for a page that was published before, not for ``update_settle_scans`` scans: one change request is often several
  edits, each leaving a closed document, and every one of them would otherwise become a revision;
* the document is closed (``</html>`` or ``</svg>`` at its end).

Half-written files therefore never reach the screen. A missing or broken ``manifest.json`` does not stop
publishing: the last manifest that parsed is kept, and with none at all the page files are listed by name.
"""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import os
import re
import stat
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

PAGE_EXTS = (".html", ".htm", ".svg")
MANIFEST = "manifest.json"
MANIFEST_BYTES = 256_000
# a relative path that every tool reads the same way: plain names, nothing a tool might expand or take for
# something else (``~`` for the user's home, ``$VAR``, ``scheme:``)
_PLAIN_RELATIVE = re.compile(r"^(?:\./)*[A-Za-z0-9._-]+(?:/+[A-Za-z0-9._-]+)*$")
# What an edit tool is given when it writes one file: the file, under one of these names ...
_FILE_KEYS = ("path", "file_path", "filePath", "notebook_path")
# ... its text and how to put it in ...
_TEXT_KEYS = frozenset({
    "content", "contents", "text", "old_text", "new_text", "oldText", "newText", "old_string", "new_string",
    "oldString", "newString", "old_str", "new_str", "replace_all", "replaceAll", "expected_replacements",
    "instruction", "description", "new_source", "cell_id", "cell_type", "edit_mode", "insert_line",
})
# ... and the directory the call runs in (``scoped_write`` says what may stand there)
_CWD_KEYS = ("cwd", "workdir", "working_directory")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")
_TITLE = re.compile(rb"<title[^>]*>(.*?)</title>", re.I | re.S)
_CLOSED = re.compile(rb"</(?:html|svg)\s*>\s*(?:<!--.*?-->\s*)*$", re.I | re.S)

# What the agent is told (appended to the task's instruction). English on purpose: it is read by a coding agent.
CONTRACT = """\
[Canvas rules] You are building pages that are shown live to the user while you work.
- Work only inside the current directory. Write one self-contained file per page: page-1.html, page-2.html, ...
  (HTML, 1280x720 design size, responsive down to 360 px wide; inline CSS and JS only).
- No external URLs of any kind (no CDN scripts, fonts, images or fetch): the page runs in a sandbox with no
  network. Draw with HTML / CSS / inline SVG / canvas. For a chart library write exactly
  <script data-alice-lib="NAME"></script> (available: {libs}) and use its global afterwards.
- Keep manifest.json up to date: {{"title": "...", "pages": [{{"file": "page-1.html", "title": "...",
  "notes": ["what a presenter says first, one or two short sentences", "what comes next", "..."]}}]}}.
  Write the manifest first with every planned page, then write page-1.html at once, before any longer planning,
  and finish the pages one by one, in order. A page appears on the user's screen the moment its file is
  complete, so finish each file in one write instead of leaving it half done.
- The presenter talks through "notes" one entry at a time. Mark the element entry N is about with
  data-step="N" (1-based, one step per entry), and give any element the user may point at a short
  data-alice-id="slug". The canvas marks the element that is being talked about by itself: never dim, fade
  or hide a part that is not being talked about. The page is 16:9 and is not scrolled while it is presented.
- When asked to change something, edit only the pages it affects and keep every other file byte-identical.
  To add, remove or reorder pages, change manifest.json first.
- The user is waiting and watching. Keep every page light: a headline, a few short blocks and at most one
  simple diagram, about 8 KB of HTML and never more than 12 KB. Three light pages soon are worth more than one
  rich page late.
- Only write files. Run no command, script or check of any kind (no python, node, shell, linters): each one
  stops the work until the user has answered a prompt.
- End with one or two spoken-style sentences saying what you made. No paths, no code."""


# added to the rules when the deployment has a theme whose guide says what is in it (theme.py)
THEME_RULES = """- A stylesheet is already on every page: the server puts it in when the page is shown. Do not write it out, do
  not restyle what it styles, and write a <style> of your own only for what it does not have. Build each page
  from these parts; with them a page is 2 to 5 KB of HTML:
{guide}"""


def contract(libs: list[str] | tuple[str, ...] = (), theme_guide: str = "") -> str:
    """The rules sent with a canvas task. ``theme_guide``: the parts of the deployment's stylesheet, if it has one."""
    text = CONTRACT.format(libs=", ".join(libs) if libs else "none")
    return text + ("\n" + THEME_RULES.format(guide=theme_guide) if theme_guide else "")


@dataclass
class PageFile:
    file: str
    data: bytes
    digest: str
    title: str


@dataclass
class Scan:
    title: str = ""
    listed: list[dict[str, Any]] = field(default_factory=list)   # manifest order: {file, title, notes}
    finished: list[PageFile] = field(default_factory=list)       # finished AND different from the last scan's publish
    skipped: dict[str, str] = field(default_factory=dict)        # file -> why it was not considered


def _safe_name(name: Any) -> str | None:
    if not isinstance(name, str) or not _NAME.match(name) or not name.lower().endswith(PAGE_EXTS):
        return None
    return name


def read_plain(path: str, limit: int) -> bytes | None:
    """At most ``limit + 1`` bytes of the plain file at ``path``, or None. What is judged is the file that was
    opened, not the name: a symbolic link put there after an earlier look is not followed, and a pipe or a device
    is neither waited on nor read."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        with open(fd, "rb", closefd=False) as f:
            return f.read(limit + 1)
    except OSError:
        return None
    finally:
        os.close(fd)


class CanvasWatcher:
    def __init__(self, directory: str, *, max_pages: int = 30, max_page_bytes: int = 1_500_000,
                 update_settle_scans: int = 4):
        self.directory = os.path.realpath(directory)
        self.max_pages = max_pages
        self.max_page_bytes = max_page_bytes
        self.update_settle_scans = max(1, int(update_settle_scans))
        self._stat: dict[str, tuple[int, int]] = {}      # file -> (size, mtime_ns) seen by the previous scan
        self._still: dict[str, int] = {}                 # file -> scans in a row with that same stat
        self._read: dict[str, tuple[int, int]] = {}      # file -> the stat whose content was already judged
        self._published: dict[str, str] = {}             # file -> digest handed out in ``finished``
        self._manifest: dict[str, Any] | None = None     # the last manifest that parsed

    def _read_manifest(self) -> dict[str, Any] | None:
        raw = read_plain(os.path.join(self.directory, MANIFEST), MANIFEST_BYTES)
        if raw is None or len(raw) > MANIFEST_BYTES:
            return self._manifest          # absent, too large or not a plain file: keep the last good one
        try:
            d = json.loads(raw.decode("utf-8", "replace"))
        except ValueError:
            return self._manifest          # mid-write: keep the last good one
        if isinstance(d, dict) and isinstance(d.get("pages"), list):
            self._manifest = d
        return self._manifest

    def _listing(self, skipped: dict[str, str]) -> tuple[str, list[dict[str, Any]]]:
        m = self._read_manifest()
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        if m is not None:
            for row in m["pages"]:
                if not isinstance(row, dict):
                    continue
                name = _safe_name(row.get("file"))
                if name is None:
                    if row.get("file"):
                        skipped[str(row.get("file"))[:80]] = "bad_name"
                    continue
                if name in seen:
                    continue
                seen.add(name)
                rows.append({"file": name, "title": str(row.get("title") or ""), "notes": row.get("notes")})
            title = str(m.get("title") or "")
        else:
            title = ""
            try:
                names = sorted(os.listdir(self.directory))
            except OSError:
                names = []
            for n in names:
                name = _safe_name(n)
                if name is not None:
                    rows.append({"file": name, "title": "", "notes": ""})
        if len(rows) > self.max_pages:
            for r in rows[self.max_pages:]:
                skipped[r["file"]] = "too_many_pages"
            rows = rows[: self.max_pages]
        return title, rows

    def scan(self, final: bool = False) -> Scan:
        out = Scan()
        out.title, out.listed = self._listing(out.skipped)
        seen_stat: dict[str, tuple[int, int]] = {}
        still: dict[str, int] = {}
        for row in out.listed:
            name = row["file"]
            path = os.path.join(self.directory, name)
            try:
                st = os.lstat(path)
            except OSError:
                continue                                     # listed, not written yet
            if not stat.S_ISREG(st.st_mode):
                out.skipped[name] = "not_a_regular_file"     # a symlink out of the directory never gets read
                continue
            if st.st_size > self.max_page_bytes:
                out.skipped[name] = "too_large"
                continue
            cur = (st.st_size, st.st_mtime_ns)
            seen_stat[name] = cur
            still[name] = self._still.get(name, 0) + 1 if self._stat.get(name) == cur else 0
            need = self.update_settle_scans if name in self._published else 1
            if st.st_size == 0 or (not final and still[name] < need):
                continue                                     # still being written (or first sight): a later scan
            if not final and self._read.get(name) == cur:
                continue                                     # this exact file state was read already
            data = read_plain(path, self.max_page_bytes)
            if data is None:
                continue                                     # gone, or no plain file any more since the look above
            self._read[name] = cur
            if len(data) > self.max_page_bytes or not _CLOSED.search(data[-4096:]):
                if final:
                    out.skipped[name] = "not_closed"
                continue
            digest = hashlib.sha256(data).hexdigest()
            if self._published.get(name) == digest:
                continue
            self._published[name] = digest
            m = _TITLE.search(data[:65536])
            title = row["title"] or (m.group(1).decode("utf-8", "replace").strip()[:80] if m else "")
            out.finished.append(PageFile(name, data, digest, title))
        self._stat, self._still = seen_stat, still
        # a file the list no longer names is forgotten: listed again later, it is a new page to the board (not
        # finished yet), so it has to be read and handed out again even when not a byte of it changed
        listed = {row["file"] for row in out.listed}
        for memo in (self._read, self._published):
            for name in [n for n in memo if n not in listed]:
                del memo[name]
        return out


def path_part(s: str) -> str:
    """One path component made of ``s``: nothing in it leads out of the directory it is put in. A name of dots
    alone ("." and ".." are the directory itself and the one above it) is none."""
    p = re.sub(r"[^A-Za-z0-9._-]", "_", s or "")[:120]
    return (p if p.strip(".") else p.replace(".", "_")) or "_"


class CanvasStore:
    """Snapshots of finished pages, content-addressed: ``<root>/<owner>/<canvas_id>/<sha256>``. Written once."""

    _seq = itertools.count(1)                 # (``next`` on it is one step: no two writers get the same number)

    def __init__(self, root: str):
        self.root = os.path.realpath(root)

    def _path(self, owner: str, canvas_id: str, digest: str) -> str:
        return os.path.join(self.root, path_part(owner), path_part(canvas_id), path_part(digest))

    def put(self, owner: str, canvas_id: str, digest: str, data: bytes) -> str:
        path = self._path(owner, canvas_id, digest)
        if os.path.isfile(path):
            return path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # (a name of this writer's own: two threads may store the same page at the same time)
        tmp = f"{path}.{os.getpid()}.{next(self._seq)}.tmp"
        try:
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
        finally:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
        return path

    def get(self, owner: str, canvas_id: str, digest: str) -> bytes | None:
        if not digest:
            return None
        try:
            with open(self._path(owner, canvas_id, digest), "rb") as f:
                return f.read()
        except OSError:
            return None


def _one_file(raw: Any) -> bool:
    """Is a tool's input that of a write or an edit of one file: one name for the file, text for it, and no more?
    What is written is in the input, and the input is not read any further than this: a patch (a string, or under
    a key such as ``patch``, ``changes``, ``files``, ``diff``) names its files inside itself, and a key that is
    not known may do the same."""
    def plain(v: Any) -> bool:
        return v is None or isinstance(v, (str, int, float, bool))

    if not isinstance(raw, dict) or sum(k in raw for k in _FILE_KEYS) != 1:
        return False
    for k, v in raw.items():
        if k in _FILE_KEYS:
            ok = isinstance(v, str) and bool(v)      # (a name that is not there is no name: where would it write?)
        elif k == "edits":                           # several replacements, in that one file
            ok = isinstance(v, list) and all(
                isinstance(e, dict) and all(x in _TEXT_KEYS and plain(y) for x, y in e.items()) for e in v)
        else:
            ok = (k in _TEXT_KEYS or k in _CWD_KEYS) and plain(v)
        if not ok:
            return False
    return True


# where ``describe`` looks for the places an input names (all of them are looked at; ``_one_file`` keeps the first four)
_PLACE_KEYS = _FILE_KEYS + ("directory", "source", "destination")


def _whole(details: Any, tool_call: Any) -> Any:
    """The facts ``scoped_write`` goes by, read from the request as it came. ``details`` keeps a bounded copy of
    the input and says it is incomplete past that bound, which a page always is; the question is the same, and
    here it is asked of the whole input: every key, every place, every location. None when the request is not
    one that can be read that way."""
    if details is None or not isinstance(tool_call, dict):
        return None
    raw = tool_call.get("rawInput")
    if raw is None:
        raw = tool_call.get("input", tool_call.get("arguments"))
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return None
    if not isinstance(raw, dict):
        return None
    paths = [raw[k] for k in _PLACE_KEYS if k in raw]
    locations = tool_call.get("locations")
    if locations is not None:
        if not isinstance(locations, list) or not all(isinstance(x, dict) for x in locations):
            return None
        paths += [x.get("path") for x in locations]
    seen: list[Any] = []
    for x in paths:
        if x not in seen:
            seen.append(x)
    command = next((c for c in (tool_call.get("command"), raw.get("command"), raw.get("cmd")) if c is not None), None)
    return SimpleNamespace(incomplete=False, tool_kind=tool_call.get("kind"), command=command, raw_input=raw,
                           paths=tuple(seen), cwd=getattr(details, "cwd", None),
                           cwd_verified=getattr(details, "cwd_verified", False))


def scoped_write(details: Any, directory: str, tool_call: Any = None) -> bool:
    """True when an ACP permission request is a plain file write / edit entirely inside ``directory``.

    Deliberately narrow: the tool kind must be ``edit``, there is no command, nothing about the request was
    truncated or redacted, the tool's input is there and is that of one file's write or edit (``_one_file``: a
    place named beside an input that may write elsewhere proves nothing), at least one path is named, and every
    path resolves (symlinks followed) inside the
    directory. A relative path is the tool's to resolve, against the directory its call runs in, so it is only
    read here when that is known to be this very directory (``cwd_verified``: the session's own, checked on the
    file system), and only when it is made of plain names: ``~/.bashrc`` is no file of the working directory to
    the tool that writes it. A call that names a working directory of its own is asked about, whatever its
    path, unless it names this very directory: once, and in full. That is read from the input itself here
    (several such keys, an empty one, a relative one: which the tool goes by is not ours to know). Anything
    else keeps asking the user. With the request itself at hand (``tool_call``) all of this is read from it
    instead of from the bounded copy in ``details``: see ``_whole``."""
    if tool_call is not None:
        details = _whole(details, tool_call)
    if details is None or getattr(details, "incomplete", True):
        return False
    if getattr(details, "tool_kind", None) != "edit" or getattr(details, "command", None):
        return False
    raw = getattr(details, "raw_input", None)
    if not _one_file(raw):
        return False
    paths = tuple(getattr(details, "paths", ()) or ())
    if next(raw[k] for k in _FILE_KEYS if k in raw) not in paths:
        return False                                 # (the file the input names is among what is looked at below)
    root = os.path.realpath(directory)
    if not os.path.isdir(root):
        return False
    cwd = getattr(details, "cwd", None)
    here = bool(getattr(details, "cwd_verified", False)) and isinstance(cwd, str) and os.path.realpath(cwd) == root
    named = [raw[k] for k in _CWD_KEYS if k in raw]
    if named and not (here and len(named) == 1 and isinstance(named[0], str) and os.path.isabs(named[0])
                      and os.path.realpath(named[0]) == root):
        return False
    for p in paths:
        if not isinstance(p, str) or not p or "\x00" in p:
            return False
        if not os.path.isabs(p) and not (here and _PLAIN_RELATIVE.match(p)):
            return False
        full = os.path.realpath(p if os.path.isabs(p) else os.path.join(root, p))
        try:
            if os.path.commonpath([full, root]) != root or full == root:
                return False
        except ValueError:
            return False
    return True


__all__ = ["CONTRACT", "CanvasStore", "CanvasWatcher", "MANIFEST", "MANIFEST_BYTES", "PAGE_EXTS", "PageFile", "Scan",
           "contract", "path_part", "read_plain", "scoped_write"]
