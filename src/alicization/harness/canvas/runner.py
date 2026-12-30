"""A page builder inside the server: the backend ``canvas_runner``.

A coding agent behind ACP (Claude Code, Codex) takes a while before its first page: it starts a process, plans,
reads, thinks. "Make me a few pages about photosynthesis" needs none of that. This backend asks a chat model
directly: one call for the list of pages, then one call per page, several at a time, with thinking switched off
(``extra_body``, default ``enable_thinking: false``). The first page's request is the first one sent.

It is a backend like the others to ``AgentTaskHost`` (sessions, ``prompt``, events, ``cancel``) and it produces
what an agent produces: ``manifest.json`` and one file per page in the canvas directory. Whether a page is
finished is still decided by the directory watcher, never by this module's word; every file is written under
another name and renamed, so the watcher can only ever see a whole document.

Change requests do not need the turn to be replaced (``capabilities().steering == "native"``): they are read
between steps. When one has come, no further page is begun; the pages whose requests are out are finished, and
the model is asked what the wish changes: pages not written yet take their new title and notes (or are dropped),
and of the pages already written only the ones the wish is about are written again. The others keep their bytes.
A turn on a canvas that already has pages works the same way: its instruction is the wish.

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
from alicization.harness.canvas.artifacts import MANIFEST, _safe_name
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
    cancelled: bool = False


@dataclass
class _Session:
    info: BackendSession
    events: asyncio.Queue = field(default_factory=asyncio.Queue)
    inbox: list[str] = field(default_factory=list)       # change requests handed over, not read yet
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


def read_manifest(directory: str) -> dict[str, Any] | None:
    """The deck as it is on disk: {"title", "style", "brief", "pages": [{"file", "title", "notes"}]}, or None."""
    try:
        with open(os.path.join(directory, MANIFEST), encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict) or not isinstance(d.get("pages"), list):
        return None
    pages = [{"file": p["file"], "title": str(p.get("title") or ""), "notes": normalize_notes(p.get("notes"))}
             for p in d["pages"] if isinstance(p, dict) and _safe_name(p.get("file"))]
    return {"title": str(d.get("title") or ""), "style": str(d.get("style") or ""),
            "brief": str(d.get("brief") or ""), "pages": pages}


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
    chart libraries pages may ask for. ``transport``: an ``httpx`` transport, for tests."""

    name = NAME
    pid = None
    auth_status = None
    session_mode = None
    canvas_only = True                   # it makes pages and nothing else: the host gives it no other task

    def __init__(self, runner_cfg: dict[str, Any], *, libs: list[str] | tuple[str, ...] = (), transport: Any = None):
        raw = runner_cfg["llm"]
        base = LLMConfig.from_dict(raw)
        cfg = dataclasses.replace(base, extra_body={**(base.extra_body or {}), **(runner_cfg.get("extra_body") or {})})
        self.client = ChatClient(cfg, transport=transport, background=True)
        self.concurrency = max(1, int(runner_cfg.get("concurrency", 3)))
        given = raw if isinstance(raw, dict) else {}
        self._page_kw: dict[str, Any] = {}
        if "max_tokens" not in given:
            self._page_kw["max_tokens"] = PAGE_TOKENS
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
                deck = await self._plan(brief)
                self._write(d, MANIFEST, _manifest_json(deck))
                todo = [p["file"] for p in deck["pages"]]
            else:
                job.requests.append(brief)           # a turn on a deck that exists: its instruction is the wish
                todo = []
            made: list[str] = []
            while True:
                job.requests += s.inbox              # between steps: what the user asked for in the meantime
                s.inbox.clear()
                if len(job.requests) > job.planned:
                    deck, again = await self._replan(deck, job.requests[job.planned:], todo, d)
                    job.planned = len(job.requests)
                    self._write(d, MANIFEST, _manifest_json(deck))
                    listed = [p["file"] for p in deck["pages"]]
                    todo = [f for f in listed if f in todo or f in again]
                if not todo:
                    break
                left = await self._build(s, job, deck, todo)
                made += [f for f in todo if f not in left and f not in made]
                todo = left                          # not begun: a request came in, the page list is looked at first
            titles = [p["title"] for p in deck["pages"] if p["file"] in made and p["title"]]
            summary = (f'{len(made)} page(s) of "{deck["title"]}" written: ' + "; ".join(titles[:8])) if made \
                else f'Nothing in "{deck["title"]}" had to change.'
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
                self._emit(s, "turn_error", job, error=f"{type(exc).__name__}: {exc}"[:300])

    async def _plan(self, brief: str) -> dict[str, Any]:
        r = await self.client.achat([{"role": "system", "content": PLAN_SYSTEM.format(max_pages=MAX_PAGES)},
                                     {"role": "user", "content": brief}], json_mode=True)
        d = parse_json(r.text)
        rows = [p for p in (d.get("pages") if isinstance(d, dict) else None) or [] if isinstance(p, dict)][:MAX_PAGES]
        if not rows:
            raise ValueError("the page list came back empty")
        pages = [{"file": f"page-{i}.html", "title": str(p.get("title") or f"Page {i}")[:80],
                  "notes": normalize_notes(p.get("notes"))} for i, p in enumerate(rows, 1)]
        return {"title": str(d.get("title") or pages[0]["title"])[:80], "style": str(d.get("style") or "")[:400],
                "brief": brief[:BRIEF_CHARS], "pages": pages}

    async def _replan(self, deck: dict[str, Any], requests: list[str], todo: list[str],
                      directory: str) -> tuple[dict[str, Any], list[str]]:
        """The deck after ``requests``, and the files to write that are not in ``todo`` already: written pages the
        requests are about, new pages, and listed pages that are not on disk."""
        have = {p["file"]: p for p in deck["pages"]}
        fixed = [f for f in have if f not in todo and os.path.isfile(os.path.join(directory, f))]
        shown = {k: deck[k] for k in ("title", "style", "pages")}
        ask = (f"The deck now:\n{json.dumps(shown, ensure_ascii=False)}\n\n"
               f"Written pages (on the user's screen): {json.dumps(fixed)}\n"
               f"Not written yet: {json.dumps([f for f in have if f not in fixed])}\n\n"
               f"The request:\n{_numbered(requests)}")
        r = await self.client.achat([{"role": "system", "content": REPLAN_SYSTEM.format(max_pages=MAX_PAGES)},
                                     {"role": "user", "content": ask}], json_mode=True)
        d = parse_json(r.text)
        rows = [p for p in (d.get("pages") if isinstance(d, dict) else None) or [] if isinstance(p, dict)][:MAX_PAGES]
        if not rows:
            raise ValueError("the changed page list came back empty")
        used: set[str] = set()
        nums = (n for n in itertools.count(1) if f"page-{n}.html" not in have)
        pages: list[dict[str, Any]] = []
        again: list[str] = []
        for p in rows:
            f = p.get("file")
            if f in have and f not in used:
                if f in fixed and not p.get("change"):
                    pages.append(have[f])            # written, and not what the request is about: as it was
                else:
                    pages.append({"file": f, "title": str(p.get("title") or have[f]["title"])[:80],
                                  "notes": normalize_notes(p.get("notes")) or have[f]["notes"]})
                    again.append(f)
            else:
                f = f"page-{next(nums)}.html"
                pages.append({"file": f, "title": str(p.get("title") or "")[:80], "notes": normalize_notes(p.get("notes"))})
                again.append(f)
            used.add(f)
        return {"title": str(d.get("title") or deck["title"])[:80], "style": str(d.get("style") or deck["style"])[:400],
                "brief": deck["brief"], "pages": pages}, [f for f in again if f not in todo]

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
                    msgs = self._page_messages(deck, page, job.requests, s.info.cwd)
                    loop.call_soon(first_out.set)    # (once this request is on its way)
                    r = await self.client.achat(msgs, timeout_s=self._page_timeout, **self._page_kw)
                    path = self._write(s.info.cwd, page["file"], page_html(r.text, r.finish_reason).encode("utf-8"))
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

    def _page_messages(self, deck: dict[str, Any], page: dict[str, Any], requests: list[str],
                       directory: str) -> list[dict[str, Any]]:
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
        with contextlib.suppress(OSError), open(os.path.join(directory, page["file"]), encoding="utf-8") as f:
            now = f.read(KEEP_CHARS + 1)
            if now and len(now) <= KEEP_CHARS:
                parts.append("The page as it is now. Change only what the request is about and keep the rest:\n" + now)
        return [{"role": "system", "content": PAGE_SYSTEM.format(libs=self.libs)},
                {"role": "user", "content": "\n\n".join(parts)}]

    _seq = itertools.count(1)

    def _write(self, directory: str, filename: str, data: bytes) -> str:
        """Write under another name, then rename: a reader sees the old file or the whole new one."""
        if filename != MANIFEST and _safe_name(filename) is None:
            raise ValueError(f"not a page file name: {filename!r}")
        final = os.path.join(directory, filename)
        tmp = f"{final}.{os.getpid()}.{next(self._seq)}.tmp"
        try:
            with open(tmp, "wb") as f:
                f.write(data)
                f.flush()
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


__all__ = ["CanvasRunnerBackend", "NAME", "brief_of", "page_html", "read_manifest"]
