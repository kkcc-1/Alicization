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

A page nobody has seen yet is read from the model while it is written, and what there is of it goes out as a
draft for the user's screen (``runner.stream``, on unless switched off): an event of the turn, never a file, and
never anything that can run (``render.render_draft``). The page itself is still the file, once it is whole.

After the page list was looked at for a request, the turn says which files that request brings (an ``activity``
of kind ``writes``): a screen that is to follow the request there needs to know before the first of them is done.

A page's file name is given once and never to another page: the board remembers by file name which pages the
user removed, and the file of a page that left the deck may still be in the directory.

With a theme (``theme.py``) the pages are written for the deployment's stylesheet: the page prompt lists its parts
and asks for plain HTML that uses them, and the list of pages names no colours of its own.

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
import zlib
from dataclasses import dataclass, field
from typing import Any

from alicization.harness.backends.types import (BackendCapabilities, BackendEvent, BackendSession, PermissionDetails,
                                                 Receipt)
from alicization.harness.canvas import THINKING_OFF, blocks
from alicization.harness.canvas.artifacts import MANIFEST, MANIFEST_BYTES, _safe_name, read_plain
from alicization.harness.canvas.board import normalize_notes
from alicization.harness.canvas.render import render_draft
from alicization.harness.llm import ChatClient, LLMConfig, LLMStreamError, parse_json

log = logging.getLogger(__name__)

NAME = "canvas_runner"
RULES_MARK = "[Canvas rules]"            # where the instructions for a file-writing agent begin (artifacts.CONTRACT)
MAX_PAGES = 12
PAGE_TOKENS = 8000                       # a page is longer than a chat answer (used unless llm.max_tokens is set)
PAGE_TIMEOUT_S = 180.0                   # ... and takes longer (used unless llm.timeout_s is set)
KEEP_CHARS = 60_000                      # how much of a page's present content is shown to the model that changes it
BRIEF_CHARS = 4000                       # how much of the first request is kept with the deck
DRAFT_EVERY_S = 0.25                     # a page that is being written is shown again no sooner than this
_PAGE_NO = re.compile(r"^page-(\d+)\.html$")
_OPEN = re.compile(r"<!doctype\s+html|<html[\s>]", re.I)
# the line an HTML document opens with: the tag at the start of the line and nothing but markup after it. A line
# of a sheet that names the tag goes on in words ("<html> | the root element")
_DOC_LINE = re.compile(r"^[ \t]*(?:<!doctype\s+html[^>\n]*>|<html(?:\s[^>\n]*)?>)[ \t]*(?:<|\r?$)", re.I | re.M)
_CLOSE = re.compile(r"</html\s*>", re.I)
_KANA = re.compile(r"[\u3041-\u3096\u30a1-\u30fa]")   # kana letters; not the middle dot, which Chinese titles use too
_HAN = re.compile(r"[\u4e00-\u9fff]")
# what a turn says it did, in the language of the pages (the task list shows it, the reply model retells it)
SUMMARY = {
    "en": {"made": '{n} page(s) of "{deck}" written: {titles}.', "none": 'Nothing in "{deck}" was written.',
           "same": 'Nothing in "{deck}" had to change.', "gone": " {n} taken out of the deck.",
           "moved": " The pages were put in a new order.", "sep": "; ",
           "unchanged": ' Written again, "{titles}" came out the same as before: nothing on it changed.',
           "failed": "This could not be made (an internal error). Asked again, it is tried again."},
    "zh": {"made": "《{deck}》写好 {n} 页：{titles}。", "none": "《{deck}》没有新写的页。",
           "same": "《{deck}》不需要改动。", "gone": "删掉了 {n} 页。", "moved": "页面顺序已调整。", "sep": "；",
           "unchanged": "「{titles}」重写后和原来一模一样，页面没有任何变化。",
           "failed": "这次没做成（内部出错），再说一遍可以重做。"},
    "ja": {"made": "「{deck}」の {n} ページを書いた：{titles}。", "none": "「{deck}」で新しく書いたページはない。",
           "same": "「{deck}」は変えるところがなかった。", "gone": "{n} ページを外した。", "moved": "ページの順番を入れ替えた。",
           "sep": "、",
           "unchanged": "「{titles}」は書き直しても前と同じで、ページは何も変わっていない。",
           "failed": "今回は作れなかった（内部エラー）。もう一度頼めばやり直す。"},
}

PLAN_SYSTEM = """\
You plan the pages that a voice assistant shows to its user while talking. Answer with one JSON object and nothing
else, with its keys in this order:
{{"count": 1, "title": "...", "style": "...", "pages": [{{"title": "...", "notes": ["...", "..."]}}]}}
- "count": how many pages there will be. Decide it first:
  * the request names a number of pages ("three pages", "a picture", "one diagram"): that number;
  * it names none, but asks in so many words for a deck, slides, a course or a presentation: 3 to 5;
  * anything else: 1. "Tell me about X", "show me X", "explain how X works", "list X" are all 1: ONE page that
    shows the whole thing, its steps or items side by side. The user sees it at once and asks for the next page
    when they want one.
- "pages": exactly "count" entries, never more than {max_pages} pages.
- "notes": 2 to 4 entries per page. Each entry is what a presenter says about one thing on the page, in one or two
  short spoken sentences, in the order it is said.
- "style": {style}
- Titles and notes in the language of the request."""
PLAN_STYLE = "one or two sentences every page follows: colours (hex), type, the layout motif."
PLAN_STYLE_THEMED = ("one sentence on the layout motif every page follows. Colours and type are fixed by a stylesheet "
                     "that is already on every page: name none.")

REPLAN_SYSTEM = """\
A deck of pages is shown live to a user, who now asks for something. Decide what that changes. Answer with one
JSON object and nothing else, with only the keys that apply:
{{"add": [{{"title": "...", "notes": ["...", "..."], "after": "page-2.html"}}],
  "change": [{{"file": "page-2.html", "title": "...", "notes": ["..."]}}],
  "remove": ["page-3.html"], "order": ["page-2.html", "page-1.html"], "title": "...", "style": "..."}}
- "add": one entry for each page the request asks to be added, and for nothing else. "after": the file the new
  page comes after; leave it out to put the page at the end. A new page needs a title and 2 to 4 notes like the
  others, in the deck's language. When the request names no topic ("the next page", "page 3", "go on"), choose
  the topic that carries the deck on from its last page: do not ask, and do not repeat a page the deck has.
- "change": a page that must be written again for this request. "title" and "notes" only if they change. A
  request about what is ON a page ("two more points on page 2", "make the chart bigger", "I cannot see the
  text") is a change of that page and never a new page.
- "remove": pages the user wants gone. "order": every remaining file in its new order, only when the user asks
  for a new order.
- "title" / "style": only when the request changes the deck's title or how every page looks.
- A page the request is not about is not listed anywhere. Never more than {max_pages} pages in the deck."""

PAGE_SYSTEM = """\
You write ONE page of a deck as a single self-contained HTML document. Answer with the document only: it starts
with <!doctype html> and ends with </html>. No Markdown fence, no commentary.
- Design size 1280x720 (16:9); it is not scrolled while presented{fit}. Inline CSS and JS only.
- No external URLs of any kind (no CDN scripts, fonts, images or fetch): the page runs in a sandbox with no
  network. Draw with HTML / CSS / inline SVG / canvas. For a chart library write exactly
  <script data-alice-lib="NAME"></script> (available: {libs}) and use its global afterwards.
- The presenter talks through the notes one entry at a time. Mark the element entry N is about with data-step="N"
  (1-based, one step per entry), and give any element the user may point at a short data-alice-id="slug". The
  canvas marks the element that is being talked about by itself: write no reveal of your own, and never dim,
  fade or hide a part that is not being talked about.
{look}
- Text on the page in the language of the notes."""
# how a page looks and how long it is: written out by the page itself ...
PAGE_FIT = "; responsive down to 360 px wide"
PAGE_LOOK = """\
- Keep the page light: a heading and ONE visual that fills the page (a drawing, a diagram, a chart, a few cards or
  a short list) with few words. About 3 to 6 KB of HTML, never more than 10 KB.
- The user watches the page while it is written: a short <style> first, then the body from top to bottom in the
  order it is read; a script, if the page needs one at all, last in the body."""
# ... or built on the deployment's stylesheet (theme.py), which the server puts into every page it shows
PAGE_LOOK_THEMED = """\
- A stylesheet is already on the page: the server puts it in when the page is shown. Do not write it out and do
  not restyle what it styles; a <style> of your own only for what it does not have. Build the page from its parts:
{guide}
- Keep the page light: a heading and ONE block that takes the rest of the page (cards, a chart, a flow, a table or
  a drawing) with few words. With the stylesheet that is 2 to 5 KB of HTML, never more than 8 KB.
- A background drawing, if the page has one, is ONE element directly inside the page root, marked
  aria-hidden="true", with position: absolute of its own. Write no rule that positions the root's children as a
  group (no ".page > *" rule): such a rule has put a drawing back into the flow and every word off the sheet.
- The user watches the page while it is written: the body from top to bottom in the order it is read; a script,
  if the page needs one at all, last in the body."""


# ... or, with the built-in stylesheet, as a content sheet the canvas lays out (blocks.py): the model writes a few
# lines and no markup, so a page cannot come out half empty, overlapping or with its words off the sheet. A whole
# HTML page is still what a drawing takes.
PAGE_SHEET_SYSTEM = """\
You write ONE page of a deck that a voice assistant shows while talking.
{guide}
- The presenter talks through the notes one entry at a time: tie the block or line that entry N is about to it
  with " @N" (one for each entry).
- Put on the page what a viewer learns from: real names, facts and numbers that you know, not the notes said
  again. Never leave a page with a title and one line.

ONLY when the request is for a picture: a drawing, a diagram, a map, a cross-section, something no block above
can show, answer with a whole HTML document instead, under these rules:
{html}"""
SHEET_LANG = {"zh": "zh-CN", "ja": "ja", "en": "en"}


@dataclass
class _Job:
    ref: str
    task: Any = None
    requests: list[str] = field(default_factory=list)   # the change requests this turn has read, oldest first
    planned: int = 0                                     # how many of them the page list reflects
    rewrite: set[str] = field(default_factory=set)       # written pages a request is about: changed, not made anew
    unchanged: set[str] = field(default_factory=set)     # ... that came back the same, twice: nothing was written
    cancelled: bool = False


@dataclass
class _Session:
    info: BackendSession
    events: asyncio.Queue = field(default_factory=asyncio.Queue)
    # change requests handed over and not read yet, each with its number on the board (0: none was given)
    inbox: list[tuple[int, str]] = field(default_factory=list)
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


def _strings(v: Any) -> list[str]:
    return [x for x in v if isinstance(x, str)] if isinstance(v, list) else []


def _dicts(v: Any) -> list[dict[str, Any]]:
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


# what the host puts around a request for the agent (harness/builtin/agents.py), in Japanese whatever the user speaks
_WRAPPED = re.compile(r"（直近のユーザー発話の文脈：|（ユーザーの発話そのまま・音声認識なので表記ゆれあり：")


def text_lang(text: str) -> str:
    """The language of a request, by the user's own words in it (not by what was put around them)."""
    text = _WRAPPED.sub("", text or "")
    return "ja" if _KANA.search(text) else "zh" if _HAN.search(text) else "en"


def deck_lang(deck: dict[str, Any]) -> str:
    """The language a deck is written in, for the sentence said about it afterwards: "ja" with kana among its
    titles and notes, "zh" with Chinese characters and no kana, else "en"."""
    return text_lang(" ".join([deck.get("title") or ""] + [p.get("title") or "" for p in deck["pages"]]
                              + [n for p in deck["pages"] for n in p.get("notes") or []]))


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
                 max_pages: int = MAX_PAGES, transport: Any = None, theme: Any = None):
        self.max_pages = max(1, min(MAX_PAGES, int(max_pages)))
        raw = runner_cfg["llm"]
        base = LLMConfig.from_dict(raw)
        more = runner_cfg.get("extra_body")
        if more is None:                 # not set: the model's own way of saying it; the default if it has none
            more = {} if base.extra_body else THINKING_OFF
        cfg = dataclasses.replace(base, extra_body={**(base.extra_body or {}), **more})
        self.client = ChatClient(cfg, transport=transport, background=True)
        self.concurrency = max(1, int(runner_cfg.get("concurrency", 3)))
        self.stream = bool(runner_cfg.get("stream", True))
        # the deployment's stylesheet (theme.Theme): put into drafts as it is into pages; pages are written for it
        # when it comes with a guide to its parts
        self.theme_css: str | None = getattr(theme, "css", None) or None
        self.theme_vars: str | None = (getattr(theme, "vars_css", "") or None) if self.theme_css else None
        self.theme_guide: str = (getattr(theme, "guide", "") or "") if self.theme_css else ""
        self.sheets: bool = bool(self.theme_css) and bool(getattr(theme, "sheets", False))
        self._touched: set[Any] = set()     # pages still to be written that the request just read asks to change
        self._drafts = itertools.count(1)            # drafts are numbered across pages and turns: a later one is newer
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
            s.inbox.append((seq, text))

    def withdraw_steer(self, session_id: str, seq: int) -> bool:
        """Take back a change request handed over with ``enqueue_steer``. False: it has been read, which makes it
        part of what is being written, or it never was here. (By its number: two requests may say the same.)"""
        s = self._sessions.get(session_id)
        at = next((i for i, (q, _) in enumerate(s.inbox) if q == seq), None) if (s is not None and seq) else None
        if at is None:
            return False
        del s.inbox[at]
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
                job.requests += [text for _, text in s.inbox]   # between steps: what was asked for in the meantime
                s.inbox.clear()                      # (read: no longer to be taken back)
                if len(job.requests) > job.planned:
                    deck, again, rewrite = await self._replan(deck, job.requests[job.planned:], todo, d)
                    job.planned = len(job.requests)
                    job.rewrite |= rewrite
                    self._put(job, d, MANIFEST, _manifest_json(deck))
                    listed = [p["file"] for p in deck["pages"]]
                    brings = [f for f in listed if f in again or f in self._touched]
                    todo = [f for f in listed if f in todo or f in again]
                    # the pages this request brings (new ones, ones it changes, written or still to be), in the
                    # deck's order
                    self._emit(s, "activity", job, kind="writes", extra={"files": brings})
                if not todo:
                    if s.inbox:
                        continue                     # (it came while the model was asked about the one before)
                    break
                left = await self._build(s, job, deck, todo)
                made += [f for f in todo if f not in left and f not in made]
                todo = left                          # not begun: a request came in, the page list is looked at first
            listed = [p["file"] for p in deck["pages"]]
            same = [f for f in listed if f in job.unchanged]
            # (a page written and then taken out of the deck is not one made; nor is one that came back the same)
            made = [f for f in made if f in listed and f not in same]
            gone = len([f for f in before if f not in listed])
            titles = [p["title"] for p in deck["pages"] if p["file"] in made and p["title"]]
            moved = [f for f in before if f in listed] != [f for f in listed if f in before]
            words = SUMMARY[deck_lang(deck)]
            name = re.sub(r'[《》「」『』"]', "", deck["title"])      # (the sentence puts its own marks around it)
            summary = words["made"].format(n=len(made), deck=name, titles=words["sep"].join(titles[:8])) \
                if made else words["none" if gone or moved else "same"].format(deck=name)
            if same:
                # asked to change a page and nothing on it changed: said in so many words, never as "written"
                names = words["sep"].join(p["title"] for p in deck["pages"] if p["file"] in same)
                summary = ((summary if made else "") + words["unchanged"].format(titles=names)).strip()
            if gone:
                summary += words["gone"].format(n=gone)          # (what the user is told must not say "no change")
            if moved:
                summary += words["moved"]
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
                # what the user reads is a plain sentence in their language; the error itself is the detail
                known = read_manifest(d)             # (a deck that exists says what language its user reads)
                lang = deck_lang(known) if known and known.get("pages") else text_lang(text)
                self._emit(s, "turn_error", job, error=SUMMARY[lang]["failed"],
                           detail=f"{type(exc).__name__}: {exc}"[:300])

    async def _ask_json(self, msgs: list[dict[str, Any]]) -> Any:
        """The model's JSON answer. One that cannot be read (a quote left open, a comma missing: seen once the
        page list had grown long) is asked for once more before the turn fails over it."""
        for last in (False, True):
            r = await self.client.achat(msgs, json_mode=True)
            try:
                return parse_json(r.text)
            except ValueError as exc:
                if last:
                    raise
                log.info("canvas runner: a page list came back unreadable (%s); asked for once more", exc)

    async def _plan(self, brief: str, directory: str) -> dict[str, Any]:
        system = PLAN_SYSTEM.format(max_pages=self.max_pages, style=PLAN_STYLE_THEMED if self.theme_guide else PLAN_STYLE)
        d = await self._ask_json([{"role": "system", "content": system}, {"role": "user", "content": brief}])
        rows = _page_rows(d)[:self.max_pages]
        if not rows:
            raise ValueError("the page list came back empty")
        count = d.get("count") if isinstance(d, dict) else None
        if isinstance(count, int) and not isinstance(count, bool) and 1 <= count < len(rows):
            rows = rows[:count]                      # it said how many, then listed more: what it said holds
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
        d = await self._ask_json([{"role": "system", "content": REPLAN_SYSTEM.format(max_pages=self.max_pages)},
                                  {"role": "user", "content": ask}])
        self._touched = set()
        if isinstance(d, dict) and "pages" not in d:
            self._touched = {c.get("file") for c in _dicts(d.get("change")) if c.get("file") in todo}
            return self._changed(deck, d, fixed, todo, directory)
        # (the whole page list, as this question was first asked: still read)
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

    def _changed(self, deck: dict[str, Any], d: dict[str, Any], fixed: list[str], todo: list[str],
                 directory: str) -> tuple[dict[str, Any], list[str], set[str]]:
        """``_replan``'s answer when it names only what changes: pages added, changed, taken out, reordered. (The
        answer does not grow with the deck, and a page nobody asked about cannot be touched by it.)"""
        pages = list(deck["pages"])
        have = {p["file"] for p in pages}
        gone = {f for f in _strings(d.get("remove")) if f in have}
        pages = [p for p in pages if p["file"] not in gone]
        order = [f for f in _strings(d.get("order")) if f in have and f not in gone]
        if order and len(set(order)) == len(order):
            rank = {f: i for i, f in enumerate(order)}
            pages = (sorted((p for p in pages if p["file"] in rank), key=lambda p: rank[p["file"]])
                     + [p for p in pages if p["file"] not in rank])      # (not named: after the named, as they were)
        again: list[str] = []
        rewrite: set[str] = set()
        for c in _dicts(d.get("change")):
            at = next((i for i, p in enumerate(pages) if p["file"] == c.get("file")), None)
            if at is None:
                continue                             # a page the deck does not have (any more)
            was = pages[at]
            pages[at] = {"file": was["file"], "title": str(c.get("title") or was["title"])[:80],
                         "notes": normalize_notes(c.get("notes")) or was["notes"]}
            if was["file"] in fixed:
                rewrite.add(was["file"])
            if was["file"] not in again:
                again.append(was["file"])
        number = next_page_no(directory, deck)       # new pages are numbered from here: no name is given twice
        last: dict[Any, str] = {}                    # several pages after the same one keep the order they came in
        for a in _dicts(d.get("add")):
            title = str(a.get("title") or "")[:80]
            if len(pages) >= self.max_pages or not title:
                continue
            f, number = f"page-{number}.html", number + 1
            after = a.get("after") if isinstance(a.get("after"), str) else None
            k = next((i for i, p in enumerate(pages) if p["file"] == last.get(after, after)), None)
            pages.insert(len(pages) if k is None else k + 1, {"file": f, "title": title,
                                                              "notes": normalize_notes(a.get("notes"))})
            last[after] = f
            again.append(f)
        if not pages:
            raise ValueError("the change would leave the deck without a page")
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
                    r = await self._ask_page(s, job, page, msgs, deck)
                    data = self._document(r.text, r.finish_reason, deck).encode("utf-8")
                    if page["file"] in job.rewrite and data == read_plain(os.path.join(s.info.cwd, page["file"]),
                                                                           len(data) + 1):
                        # Asked to change a written page, the model gave the page back as it was (its source can
                        # look right while the page on screen does not). Once more, as a page made anew.
                        msgs = self._page_messages(deck, page, job.requests, s.info.cwd, anew=True)
                        r = await self._ask_page(s, job, page, msgs, deck)
                        data = self._document(r.text, r.finish_reason, deck).encode("utf-8")
                        if data == read_plain(os.path.join(s.info.cwd, page["file"]), len(data) + 1):
                            job.unchanged.add(page["file"])
                            continue                 # nothing is written, and nothing is said to have been
                    job.unchanged.discard(page["file"])
                    path = self._put(job, s.info.cwd, page["file"], data)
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

    def _sheet_look(self, deck: dict[str, Any]) -> dict[str, Any]:
        """How this deck's content sheets are rendered: its language, and one decoration for all its pages (by
        what was first asked for, which stays the same while titles change)."""
        return {"lang": SHEET_LANG[deck_lang(deck)],
                "motif": blocks.MOTIFS[zlib.crc32((deck.get("brief") or deck["title"]).encode("utf-8")) % len(blocks.MOTIFS)]}

    def _is_sheet(self, text: str) -> bool:
        """A content sheet, and not an HTML page? An answer in which no line opens an HTML document is a sheet,
        whatever its lines mention (a page about HTML names ``<html>`` in them). One in which a line does is that
        document (a model may put a remark, a label or a fence in front of a drawing), unless it begins as a
        sheet beyond doubt (``blocks.begins``: then the document is a sample the sheet shows)."""
        if not self.sheets or not blocks.is_sheet(text):
            return False
        return not _DOC_LINE.search(text) or blocks.begins(text)

    def _document(self, text: str, finish_reason: str | None, deck: dict[str, Any]) -> str:
        """The page in a model's answer: a content sheet laid out by the canvas, or the HTML document it wrote."""
        if self._is_sheet(text or ""):
            sheet = blocks.parse(text, partial=finish_reason == "length")   # (cut off: without its unfinished line)
            if not (sheet.title or any(b.items for b in sheet.blocks)):
                raise ValueError("the page came back empty")
            return blocks.render(sheet, **self._sheet_look(deck))
        return page_html(text, finish_reason)

    async def _ask_page(self, s: _Session, job: _Job, page: dict[str, Any], msgs: list[dict[str, Any]],
                        deck: dict[str, Any] | None = None) -> Any:
        """The model's answer for one page. A page nobody has seen yet is read while it is written, and what
        there is of it goes out as a draft, no more often than every ``DRAFT_EVERY_S``. A page that has a file
        already is on the user's screen and stays as it is until the new one is whole: it is asked for in one
        piece. So is a page whose stream breaks off (asked for once more; the turn goes on). An error status or
        a timeout ends the turn as it does without a stream."""
        ask = dict(timeout_s=self._page_timeout, **self._page_kw)
        if not self.stream or os.path.lexists(os.path.join(s.info.cwd, page["file"])):
            return await self.client.achat(msgs, **ask)
        loop = asyncio.get_running_loop()
        parts: list[str] = []
        sent = {"at": loop.time() - DRAFT_EVERY_S, "doc": ""}

        def piece(text: str) -> None:
            parts.append(text)
            now = loop.time()
            if now - sent["at"] < DRAFT_EVERY_S or job.cancelled:
                return
            text = "".join(parts)
            try:
                if deck is not None and self._is_sheet(text):
                    if not (blocks.begins(text) or blocks.opens(text)):
                        return                       # (a remark or a label so far: what follows may be a drawing)
                    sheet = blocks.parse(text, partial=True)
                    if not (sheet.title or any(b.items for b in sheet.blocks)):
                        return                       # nothing to show yet (an empty sheet would be an empty page)
                    text = blocks.render(sheet, **self._sheet_look(deck))
                doc = render_draft(text, theme=self.theme_css, palette=self.theme_vars)
            except Exception:  # noqa: BLE001 - a draft is a courtesy: one that cannot be made never costs the page
                log.exception("canvas runner: no draft of %s at %d characters", page["file"], len(text))
                return
            if doc is None or doc == sent["doc"]:
                return
            sent.update(at=now, doc=doc)
            self._emit(s, "activity", job, kind="draft",
                       extra={"file": page["file"], "seq": next(self._drafts), "html": doc})

        try:
            return await self.client.astream(msgs, on_text=piece, **ask)
        except LLMStreamError as exc:
            log.info("canvas runner: %s could not be read while written (%s); asked for in one piece", page["file"], exc)
            return await self.client.achat(msgs, **ask)

    def _page_messages(self, deck: dict[str, Any], page: dict[str, Any], requests: list[str], directory: str,
                       rewrite: bool = False, anew: bool = False) -> list[dict[str, Any]]:
        """What the model is asked for one page. ``rewrite``: the page is written already and is to be changed,
        so it is shown as it is; a page made anew is never shown a file that happens to be there. ``anew``: a
        written page that came back unchanged from a rewrite is asked for from its notes, without being shown."""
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
            was = blocks.source(now) if (now and self.sheets) else None
            if was:
                parts.append("The page as it is now, as the content sheet it was laid out from. Change only what "
                             "the request is about and keep the rest:\n" + was)
            elif now and len(now) <= KEEP_CHARS:
                parts.append("The page as it is now. Change only what the request is about and keep the rest:\n" + now)
        if anew:
            parts.append("This page was written before and the user is not content with what they see of it (the "
                         "requests above). Write the whole page again from its notes, laid out differently from "
                         "a first attempt: plain blocks from top to bottom, every word of it on the sheet.")
        themed = bool(self.theme_guide)
        system = PAGE_SYSTEM.format(libs=self.libs, fit="" if themed else PAGE_FIT,
                                    look=PAGE_LOOK_THEMED.format(guide=self.theme_guide) if themed else PAGE_LOOK)
        if self.sheets:
            system = PAGE_SHEET_SYSTEM.format(guide=blocks.GUIDE, html=system)
        return [{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(parts)}]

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


__all__ = ["CanvasRunnerBackend", "NAME", "brief_of", "deck_lang", "next_page_no", "page_html", "read_manifest"]
