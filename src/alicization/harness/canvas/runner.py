"""A page builder inside the server: the backend ``canvas_runner``.

A coding agent behind ACP (Claude Code, Codex) takes a while before its first page: it starts a process, plans,
reads, thinks. "Make me a few pages about photosynthesis" needs none of that. This backend asks a chat model
directly: one call for the list of pages, then one call per page, several at a time, with thinking switched off
(``extra_body``: unless the model's own configuration says how, in the form a local vLLM endpoint takes). The
first page's request is the first one sent.

It is a backend like the others to ``AgentTaskHost`` (sessions, ``prompt``, events, ``cancel``) and it produces
what an agent produces: ``manifest.json`` and one file per page in the canvas directory. Whether a page is
finished is still decided by the directory watcher, never by this module's word; every file is written under
another name and renamed, so the watcher can only ever see a whole document.

Change requests do not need the turn to be replaced (``capabilities().steering == "native"``): they are read
between steps. When one has come, no further page is begun; the pages whose requests are out are finished, and
the model is asked what the wish changes: pages not written yet take their new title and notes (or are dropped),
and of the pages already written only the ones the wish is about are written again. The others keep their bytes.
A turn on a canvas that already has pages works the same way: its instruction is the wish.

A page's file name is given once and never to another page: the board remembers by file name which pages the
user removed, and the file of a page that left the deck may still be in the directory.

The model endpoint is OpenAI-compatible (``harness/llm.py``); nothing here imports a model or the controller.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import dataclasses
import itertools
import json
import logging
import os
import re
import secrets
from dataclasses import dataclass, field
from typing import Any

from alicization.harness.backends.types import (BackendCapabilities, BackendEvent, BackendSession, PermissionDetails,
                                                 Receipt)
from alicization.harness.canvas import THINKING_OFF
from alicization.harness.canvas.artifacts import MANIFEST, MANIFEST_BYTES, _safe_name, read_plain
from alicization.harness.canvas.board import normalize_notes
from alicization.harness.llm import ChatClient, LLMConfig, parse_json

log = logging.getLogger(__name__)

NAME = "canvas_runner"
RULES_MARK = "[Canvas rules]"            # where the instructions for a file-writing agent begin (artifacts.CONTRACT)
MAX_PAGES = 12
PAGE_TOKENS = 8000                       # a page is longer than a chat answer (used unless llm.max_tokens is set)
PAGE_TIMEOUT_S = 180.0                   # ... and takes longer (used unless llm.timeout_s is set)
KEEP_CHARS = 60_000                      # how much of a page's present content is shown to the model that changes it
BRIEF_CHARS = 4000                       # how much of the first request is kept with the deck
_PAGE_NO = re.compile(r"^page-(\d+)\.html$")
_OPEN = re.compile(r"<!doctype\s+html|<html[\s>]", re.I)
_CLOSE = re.compile(r"</html\s*>", re.I)

PLAN_SYSTEM = """\
You plan a short deck of pages that a voice assistant shows to its user while talking. Answer with one JSON object
and nothing else:
{{"title": "...", "style": "...", "pages": [{{"title": "...", "notes": ["...", "..."]}}]}}
- 3 to 6 pages unless the request names a number (never more than {max_pages}).
- "notes": 2 to 4 entries per page. Each entry is what a presenter says about one thing on the page, in one or two
  short spoken sentences, in the order it is said.
- "style": one or two sentences every page follows: colours (hex), type, the layout motif.
- Titles and notes in the language of the request."""

REPLAN_SYSTEM = """\
A deck of pages is shown live to a user, who now asks for something. Decide what that changes. Answer with one
JSON object and nothing else:
{{"title": "...", "style": "...", "pages": [{{"file": "page-1.html", "title": "...", "notes": ["..."], "change": false}}]}}
- List every page the deck has afterwards, in order (never more than {max_pages}). Keep "file" for a page that
  is in the deck now; leave "file" out for a new page; leave a page out of the list to remove it. A page the
  user removed is left out.
- "change": true only for a written page that must be written again for this request. A written page the request
  is not about stays exactly as it is: change false. A page not written yet simply gets the title and notes it
  should have now.
- "style": as it is, unless the request changes how every page looks.
- A new page needs a title and 2 to 4 notes like the others, in the deck's language."""

PAGE_SYSTEM = """\
You write ONE page of a deck as a single self-contained HTML document. Answer with the document only: it starts
with <!doctype html> and ends with </html>. No Markdown fence, no commentary.
- Design size 1280x720 (16:9); it is not scrolled while presented; responsive down to 360 px wide. Inline CSS and
  JS only.
- No external URLs of any kind (no CDN scripts, fonts, images or fetch): the page runs in a sandbox with no
  network. Draw with HTML / CSS / inline SVG / canvas. For a chart library write exactly
  <script data-alice-lib="NAME"></script> (available: {libs}) and use its global afterwards.
- The presenter talks through the notes one entry at a time. Mark the element entry N is about with data-step="N"
  (1-based, one step per entry), and give any element the user may point at a short data-alice-id="slug".
- Text on the page in the language of the notes."""


@dataclass
class _Job:
    ref: str
    task: Any = None
    requests: list[str] = field(default_factory=list)   # the change requests this turn has read, oldest first
    planned: int = 0                                     # how many of them the page list reflects
    rewrite: set[str] = field(default_factory=set)       # written pages a request is about: changed, not made anew
    cancelled: bool = False


@dataclass
class _Session:
    info: BackendSession
    events: asyncio.Queue = field(default_factory=asyncio.Queue)
    inbox: list[str] = field(default_factory=list)       # change requests handed over, not read yet
    unread: dict[int, str] = field(default_factory=dict)  # ... by their number on the board, for one taken back
    job: _Job | None = None


def _numbered(items: list[str]) -> str:
    return "\n".join(f"{i}. {t}" for i, t in enumerate(items, 1))


def brief_of(text: str) -> str:
    """The user's part of an instruction: without the rules for an agent that writes the files itself, which the
    host appends to a canvas task (what came after those rules, requests from before the turn began, is kept)."""
    head, mark, rest = text.partition(RULES_MARK)
    if not mark:
        return text.strip()
    _, more, added = rest.partition("\n\n[Canvas] ")
    return (head.strip() + ("\n\n" + added.strip() if more else "")).strip()


def _page_no(name: Any) -> int:
    m = _PAGE_NO.match(name) if isinstance(name, str) else None
    return int(m.group(1)) if m else 0


def next_page_no(directory: str, deck: dict[str, Any] | None = None) -> int:
    """The number for the next new page: above every number a page of this canvas ever had. The deck keeps
    count (``next_page``), because a page can be gone without a trace (taken out of the list before it was
    written); the directory is looked at as well, because a file can be there that the deck does not know of
    (a deck from before the count was kept, a manifest that could not be read)."""
    seen = [0]
    with contextlib.suppress(OSError):
        seen += [_page_no(n) for n in os.listdir(directory)]
    if deck is not None:
        seen += [_page_no(p["file"]) for p in deck["pages"]] + [deck["next_page"] - 1]
    return max(seen) + 1


def read_manifest(directory: str) -> dict[str, Any] | None:
    """The deck as it is on disk: {"title", "style", "brief", "next_page", "pages": [{"file", "title", "notes"}]},
    or None."""
    raw = read_plain(os.path.join(directory, MANIFEST), MANIFEST_BYTES)       # (a plain file, as the watcher reads it)
    if raw is None or len(raw) > MANIFEST_BYTES:
        return None
    try:
        d = json.loads(raw.decode("utf-8", "replace"))
    except ValueError:
        return None
    if not isinstance(d, dict) or not isinstance(d.get("pages"), list):
        return None
    pages = [{"file": p["file"], "title": str(p.get("title") or ""), "notes": normalize_notes(p.get("notes"))}
             for p in d["pages"] if isinstance(p, dict) and _safe_name(p.get("file"))]
    n = d.get("next_page")
    return {"title": str(d.get("title") or ""), "style": str(d.get("style") or ""),
            "brief": str(d.get("brief") or ""),
            "next_page": n if isinstance(n, int) and not isinstance(n, bool) and n > 0 else 1, "pages": pages}


def _page_rows(d: Any) -> list[dict[str, Any]]:
    """The pages in a model's answer; empty when the answer is not what was asked for."""
    return [p for p in (d.get("pages") if isinstance(d, dict) else None) or [] if isinstance(p, dict)]


def page_html(text: str, finish_reason: str | None = None) -> str:
    """The document in a model's answer, without what a model may put around it (a Markdown fence, a remark).
    Raises when there is no whole page in it."""
    text = text or ""
    start = _OPEN.search(text)
    ends = list(_CLOSE.finditer(text))
    if start is None or not ends or ends[-1].start() < start.start():
        why = "it was cut off at max_tokens" if finish_reason == "length" else "no closing </html>"
        raise ValueError(f"the page came back incomplete ({why})")
    return text[start.start():ends[-1].end()] + "\n"


class CanvasRunnerBackend:
    """See the module docstring. ``runner_cfg``: ``controller.harness.canvas.runner`` (validated). ``libs``: the
    chart libraries pages may ask for. ``max_pages``: how many pages a canvas shows (``canvas.max_pages``); a deck
    is never longer than that or than ``MAX_PAGES``. ``transport``: an ``httpx`` transport, for tests."""

    name = NAME
    pid = None
    auth_status = None
    session_mode = None
    canvas_only = True                   # it makes pages and nothing else: the host gives it no other task

    def __init__(self, runner_cfg: dict[str, Any], *, libs: list[str] | tuple[str, ...] = (),
                 max_pages: int = MAX_PAGES, transport: Any = None):
        self.max_pages = max(1, min(MAX_PAGES, int(max_pages)))
        raw = runner_cfg["llm"]
        base = LLMConfig.from_dict(raw)
        more = runner_cfg.get("extra_body")
        if more is None:                 # not set: the model's own way of saying it; the default if it has none
            more = {} if base.extra_body else THINKING_OFF
        cfg = dataclasses.replace(base, extra_body={**(base.extra_body or {}), **more})
        self.client = ChatClient(cfg, transport=transport, background=True)
        self.concurrency = max(1, int(runner_cfg.get("concurrency", 3)))
        given = raw if isinstance(raw, dict) else {}
        self._page_kw: dict[str, Any] = {} if "max_tokens" in given else {"max_tokens": PAGE_TOKENS}
        self._page_timeout = None if "timeout_s" in given else PAGE_TIMEOUT_S
        self.libs = ", ".join(libs) if libs else "none"
        self.permission_policy: Any = None
        self._sessions: dict[str, _Session] = {}
        self._ids = itertools.count(1)
        self._closed = False

    # ------------------------------------------------------------------ what the host asks of a backend
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(steering="native", permission_forwarding=False)

    def is_api_key_billing(self) -> bool:
        return bool(self.client.cfg.api_key_env)     # an endpoint called with a key is billed by use

    async def create_session(self, cwd: str | None = None) -> BackendSession:
        return self._open(f"cr-{secrets.token_hex(6)}", cwd).info   # (never one that a session before a restart had)

    async def resume_session(self, session_id: str, cwd: str | None = None) -> BackendSession:
        """A session holds nothing but its directory (the deck is what is on disk), so one from before a
        restart is simply opened again."""
        s = self._sessions.get(session_id)
        return (s or self._open(session_id, cwd)).info

    def _open(self, sid: str, cwd: str | None) -> _Session:
        if not cwd or not os.path.isdir(cwd):
            raise ValueError("the page builder needs the canvas directory to write into")   # never the server's own
        s = self._sessions[sid] = _Session(BackendSession(id=sid, backend=self.name, cwd=cwd))
        return s

    def _of(self, session: Any) -> _Session | None:
        return self._sessions.get(session.id if isinstance(session, BackendSession) else session)

    def sessions(self) -> list[dict[str, Any]]:
        return [{"id": sid, "state": "busy" if s.job is not None else "idle"} for sid, s in self._sessions.items()]

    def is_busy(self, session: Any) -> bool:
        s = self._of(session)
        return s is not None and s.job is not None

    def events(self, session: Any = None) -> Any:
        s = self._of(session)
        if s is None:
            raise KeyError(f"unknown session {session!r}")
        return _Stream(s.events)

    async def respond_permission(self, request_id: str, decision: str) -> Any:
        return {"status": "not_found"}               # it never asks: it writes only what it is given a directory for

    def enqueue_steer(self, session_id: str, text: str, *, seq: int = 0) -> None:
        """A change request for the turn that is running: read before the next page's request goes out."""
        s = self._sessions.get(session_id)
        if s is not None and text:
            s.inbox.append(text)
            if seq:
                s.unread[seq] = text

    def withdraw_steer(self, session_id: str, seq: int) -> bool:
        """Take back a change request handed over with ``enqueue_steer``. False: it has been read, which makes it
        part of what is being written, or it never was here."""
        s = self._sessions.get(session_id)
        text = s.unread.pop(seq, None) if s is not None else None
        if text is None or text not in s.inbox:
            return False
        s.inbox.remove(text)
        return True

    async def prompt(self, session: Any, text: str, *, replace: bool = False) -> Receipt:
        s = self._of(session)
        if s is None or self._closed:
            return Receipt("rejected", note="unknown session")
        if s.job is not None:
            if not replace:
                return Receipt("rejected", note="a turn is running in this session")
            self._stop(s)
        job = s.job = _Job(f"{self.name}-job-{next(self._ids)}")
        job.task = asyncio.get_running_loop().create_task(self._run(s, job, text))
        return Receipt("accepted", job_ref=job.ref, session_id=s.info.id)

    async def cancel(self, session: Any, job_ref: str | None = None) -> str:
        s = self._of(session)
        if s is None or s.job is None or (job_ref and s.job.ref != job_ref):
            return "not_found"
        self._stop(s)
        return "stopping"

    def _stop(self, s: _Session) -> None:
        job, s.job = s.job, None
        job.cancelled = True
        job.task.cancel()                            # no request is sent after this; the ones in flight are dropped
        s.inbox.clear()                              # ... and what it had not read yet is not kept for a later turn
        s.unread.clear()
        self._emit(s, "turn_error", job, error="cancelled", stop_reason="cancelled")

    async def close(self) -> None:
        self._closed = True
        tasks = []
        for s in self._sessions.values():
            if s.job is not None:
                tasks.append(s.job.task)
                self._stop(s)
            s.events.put_nowait(None)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def _emit(self, s: _Session, typ: str, job: _Job, **kw: Any) -> None:
        s.events.put_nowait(BackendEvent(typ, self.name, s.info.id, job.ref, **kw))

    # ------------------------------------------------------------------ one turn
    async def _run(self, s: _Session, job: _Job, text: str) -> None:
        self._emit(s, "turn_started", job)
        d = s.info.cwd
        brief = brief_of(text)
        try:
            deck = read_manifest(d)
            if deck is None:
                deck = await self._plan(brief, d)
                self._put(job, d, MANIFEST, _manifest_json(deck))
                todo = [p["file"] for p in deck["pages"]]
            else:
                job.requests.append(brief)           # a turn on a deck that exists: its instruction is the wish
                todo = []
            before = [p["file"] for p in deck["pages"]]
            made: list[str] = []
            while True:
                job.requests += s.inbox              # between steps: what the user asked for in the meantime
                s.inbox.clear()
                s.unread.clear()                     # (read: no longer to be taken back)
                if len(job.requests) > job.planned:
                    deck, again, rewrite = await self._replan(deck, job.requests[job.planned:], todo, d)
                    job.planned = len(job.requests)
                    job.rewrite |= rewrite
                    self._put(job, d, MANIFEST, _manifest_json(deck))
                    listed = [p["file"] for p in deck["pages"]]
                    todo = [f for f in listed if f in todo or f in again]
                if not todo:
                    if s.inbox:
                        continue                     # (it came while the model was asked about the one before)
                    break
                left = await self._build(s, job, deck, todo)
                made += [f for f in todo if f not in left and f not in made]
                todo = left                          # not begun: a request came in, the page list is looked at first
            listed = [p["file"] for p in deck["pages"]]
            made = [f for f in made if f in listed]  # (a page written and then taken out of the deck is not one made)
            gone = len([f for f in before if f not in listed])
            titles = [p["title"] for p in deck["pages"] if p["file"] in made and p["title"]]
            moved = [f for f in before if f in listed] != [f for f in listed if f in before]
            summary = f'{len(made)} page(s) of "{deck["title"]}" written: ' + "; ".join(titles[:8]) + "." if made \
                else f'Nothing in "{deck["title"]}" was written.' if gone or moved \
                else f'Nothing in "{deck["title"]}" had to change.'
            if gone:
                summary += f" {gone} taken out of the deck."     # (what the user is told must not say "no change")
            if moved:
                summary += " The pages were put in a new order."
            if s.job is job:
                s.job = None
                self._emit(s, "turn_complete", job, stop_reason="end_turn", summary=summary)
        except asyncio.CancelledError:
            raise                                    # (``_stop`` has said so already)
        except Exception as exc:  # noqa: BLE001 - whatever went wrong ends the turn; the pages written stay
            log.warning("canvas runner turn failed: %s", exc)
            if s.job is job and not job.cancelled:
                s.job = None
                s.inbox.clear()
                s.unread.clear()
                self._emit(s, "turn_error", job, error=f"{type(exc).__name__}: {exc}"[:300])

    async def _plan(self, brief: str, directory: str) -> dict[str, Any]:
        r = await self.client.achat([{"role": "system", "content": PLAN_SYSTEM.format(max_pages=self.max_pages)},
                                     {"role": "user", "content": brief}], json_mode=True)
        d = parse_json(r.text)
        rows = _page_rows(d)[:self.max_pages]
        if not rows:
            raise ValueError("the page list came back empty")
        first = next_page_no(directory)              # (1, unless the directory holds pages no deck tells of)
        pages = [{"file": f"page-{first + i}.html", "title": str(p.get("title") or f"Page {i + 1}")[:80],
                  "notes": normalize_notes(p.get("notes"))} for i, p in enumerate(rows)]
        return {"title": str(d.get("title") or pages[0]["title"])[:80], "style": str(d.get("style") or "")[:400],
                "brief": brief[:BRIEF_CHARS], "next_page": first + len(pages), "pages": pages}

    async def _replan(self, deck: dict[str, Any], requests: list[str], todo: list[str],
                      directory: str) -> tuple[dict[str, Any], list[str], set[str]]:
        """The deck after ``requests``; the files to write that are not in ``todo`` already (written pages the
        requests are about, new pages, listed pages that are not on disk); and which of them are written pages
        to be changed, as opposed to pages made anew."""
        have = {p["file"]: p for p in deck["pages"]}
        fixed = [f for f in have if f not in todo and os.path.isfile(os.path.join(directory, f))]
        shown = {k: deck[k] for k in ("title", "style", "pages")}
        ask = (f"The deck now:\n{json.dumps(shown, ensure_ascii=False)}\n\n"
               f"Written pages (on the user's screen): {json.dumps(fixed)}\n"
               f"Not written yet: {json.dumps([f for f in have if f not in fixed])}\n\n"
               f"The request:\n{_numbered(requests)}")
        r = await self.client.achat([{"role": "system", "content": REPLAN_SYSTEM.format(max_pages=self.max_pages)},
                                     {"role": "user", "content": ask}], json_mode=True)
        d = parse_json(r.text)
        rows = _page_rows(d)
        if not rows:
            raise ValueError("the changed page list came back empty")
        number = next_page_no(directory, deck)       # new pages are numbered from here: no name is given twice
        pages: list[dict[str, Any]] = []
        again: list[str] = []
        rewrite: set[str] = set()
        for p in rows:
            if len(pages) >= self.max_pages:
                break
            f = p.get("file") if isinstance(p.get("file"), str) else None
            if f in have:
                if any(x["file"] == f for x in pages):
                    continue                         # listed twice: one page
                if f in fixed and not p.get("change"):
                    pages.append(have[f])            # written, and not what the request is about: as it was
                    continue
                pages.append({"file": f, "title": str(p.get("title") or have[f]["title"])[:80],
                              "notes": normalize_notes(p.get("notes")) or have[f]["notes"]})
                if f in fixed:
                    rewrite.add(f)
            else:
                # no file given, or one the deck does not have (also the name of a page that was taken out
                # earlier): a new page under a new name
                f, number = f"page-{number}.html", number + 1
                pages.append({"file": f, "title": str(p.get("title") or "")[:80], "notes": normalize_notes(p.get("notes"))})
            again.append(f)
        return ({"title": str(d.get("title") or deck["title"])[:80], "style": str(d.get("style") or deck["style"])[:400],
                 "brief": deck["brief"], "next_page": number, "pages": pages},
                [f for f in again if f not in todo], rewrite)

    async def _build(self, s: _Session, job: _Job, deck: dict[str, Any], todo: list[str]) -> list[str]:
        """Write the pages ``todo``, at most ``concurrency`` at a time; the request for the first of them (in the
        deck's order) is out before any other is begun. When a change request comes in, no further page is
        begun: the ones not begun are returned (the page list is looked at again before they are written)."""
        queue = collections.deque(p for p in deck["pages"] if p["file"] in todo)
        first_out = asyncio.Event()
        loop = asyncio.get_running_loop()

        async def worker(k: int) -> None:
            try:
                if k:
                    await first_out.wait()
                while queue and not s.inbox:
                    page = queue.popleft()
                    msgs = self._page_messages(deck, page, job.requests, s.info.cwd, page["file"] in job.rewrite)
                    loop.call_soon(first_out.set)    # (once this request is on its way)
                    r = await self.client.achat(msgs, timeout_s=self._page_timeout, **self._page_kw)
                    path = self._put(job, s.info.cwd, page["file"], page_html(r.text, r.finish_reason).encode("utf-8"))
                    self._emit(s, "activity", job, kind="tool", tool_status="completed",
                               text=f'page {deck["pages"].index(page) + 1}: {page["title"]}',
                               details=PermissionDetails(tool_kind="edit", paths=(path,)))
            finally:
                first_out.set()

        tasks = [asyncio.create_task(worker(k)) for k in range(min(self.concurrency, len(queue)))]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for t in tasks:                          # one page failed, or the turn was stopped: no request after this
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        return [p["file"] for p in queue]

    def _page_messages(self, deck: dict[str, Any], page: dict[str, Any], requests: list[str], directory: str,
                       rewrite: bool = False) -> list[dict[str, Any]]:
        """What the model is asked for one page. ``rewrite``: the page is written already and is to be changed,
        so it is shown as it is; a page made anew is never shown a file that happens to be there."""
        i = deck["pages"].index(page) + 1
        parts = [f'Deck: {deck["title"]}']
        if deck["style"]:
            parts.append(f'Style of every page: {deck["style"]}')
        parts.append("All pages:\n" + _numbered([p["title"] for p in deck["pages"]]))
        parts.append(f'Write page {i} of {len(deck["pages"])}: "{page["title"]}"')
        if page["notes"]:
            parts.append("Its presenter notes, in order:\n" + _numbered(page["notes"]))
        if deck["brief"]:
            parts.append(f'What the user first asked for:\n{deck["brief"]}')
        if requests:
            parts.append("What the user asked for since (a later line wins over an earlier one):\n" + _numbered(requests))
        if rewrite:
            # (a plain file only: what stands under a page's name is never followed out of the directory)
            raw = read_plain(os.path.join(directory, page["file"]), KEEP_CHARS * 4)
            now = raw.decode("utf-8", "replace") if raw else ""
            if now and len(now) <= KEEP_CHARS:
                parts.append("The page as it is now. Change only what the request is about and keep the rest:\n" + now)
        return [{"role": "system", "content": PAGE_SYSTEM.format(libs=self.libs)},
                {"role": "user", "content": "\n\n".join(parts)}]

    _seq = itertools.count(1)

    def _put(self, job: _Job, directory: str, filename: str, data: bytes) -> str:
        """Write a file of the turn ``job``; of a turn that was stopped, nothing is written any more."""
        if job.cancelled:
            raise asyncio.CancelledError
        return self._write(directory, filename, data)

    def _write(self, directory: str, filename: str, data: bytes) -> str:
        """Write under another name, then rename: a reader sees the old file or the whole new one."""
        if filename != MANIFEST and _safe_name(filename) is None:
            raise ValueError(f"not a page file name: {filename!r}")
        final = os.path.join(directory, filename)
        tmp = f"{final}.{os.getpid()}.{next(self._seq)}.tmp"
        # a file of this write's own making: never through whatever stands under that name already
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o666)
        try:
            with open(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, final)
        finally:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
        return final


def _manifest_json(deck: dict[str, Any]) -> bytes:
    return (json.dumps(deck, ensure_ascii=False, indent=1) + "\n").encode("utf-8")


class _Stream:
    """The events of one session, until the backend closes."""

    def __init__(self, q: asyncio.Queue):
        self._q = q

    def __aiter__(self) -> "_Stream":
        return self

    async def __anext__(self) -> BackendEvent:
        ev = await self._q.get()
        if ev is None:
            self._q.put_nowait(None)                 # (for whoever else reads this session)
            raise StopAsyncIteration
        return ev


__all__ = ["CanvasRunnerBackend", "NAME", "brief_of", "next_page_no", "page_html", "read_manifest"]
