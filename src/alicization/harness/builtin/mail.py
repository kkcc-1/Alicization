"""``mail_recent`` / ``mail_read``: read-only IMAP over TLS (stdlib ``imaplib`` / ``email``).

Read-only by construction:

* the folder is opened with ``EXAMINE`` (``select(readonly=True)``), so the server refuses flag changes;
* messages are fetched with ``BODY.PEEK[]`` (never ``BODY[]`` / ``RFC822``), which does not set ``\\Seen``;
* the client never issues STORE, COPY, MOVE, EXPUNGE, APPEND, DELETE or anything that sends mail.

Credentials come only from ``OFFICE_IMAP_HOST`` / ``OFFICE_IMAP_USER`` / ``OFFICE_IMAP_PASSWORD`` (optional
``OFFICE_IMAP_PORT``, ``OFFICE_IMAP_FOLDER``, ``OFFICE_IMAP_CA_FILE``); without the three required ones the tools
are not registered. The password is never put into a result, an error or a log line.

One connection per conversation is kept open (NOOP before reuse, reconnect on failure) so only the first call
pays for TLS + LOGIN. Both tools are ``sync``: a call that outlives the budget answers ``timeout`` while the
connection attempt finishes in the background, and the next call reuses it. Mail text is untrusted and is quoted
with ``office.untrusted``.
"""

from __future__ import annotations

import asyncio
import email
import email.policy
import email.utils
import imaplib
import os
import re
import ssl
import threading
from datetime import datetime
from html.parser import HTMLParser
from typing import TYPE_CHECKING, Any

from alicization.harness.builtin.agent_sessions import relative
from alicization.harness.builtin.office import (ENV_CA_FILE, ENV_FOLDER, ENV_HOST, ENV_PASSWORD, ENV_PORT,
                                                 ENV_USER, UNTRUSTED_NOTE, clean_text, untrusted)
from alicization.harness.tools import Tool, ToolContext, ToolResult

if TYPE_CHECKING:
    from alicization.harness.runtime import HarnessRuntime

SNIPPET_BYTES = 16384                 # bytes fetched per message for the mail_recent snippet
_UID = re.compile(rb"UID (\d+)")
_SIZE = re.compile(rb"RFC822\.SIZE (\d+)")
_BLOCK_TAGS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "table", "blockquote"}


class _Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in ("script", "style", "head", "title"):
            self._skip += 1
        elif tag in _BLOCK_TAGS:
            self.out.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "head", "title") and self._skip:
            self._skip -= 1
        elif tag in _BLOCK_TAGS:
            self.out.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.out.append(data)


def html_to_text(html: str) -> str:
    p = _Text()
    try:
        p.feed(html)
        p.close()
    except Exception:  # noqa: BLE001 - malformed HTML: whatever was collected
        pass
    return "".join(p.out)


def env_settings(env: dict[str, str] | None = None) -> dict[str, Any] | None:
    """IMAP settings from the environment, or None when the required variables are missing."""
    e = os.environ if env is None else env
    host, user, pw = (e.get(k, "").strip() for k in (ENV_HOST, ENV_USER, ENV_PASSWORD))
    if not (host and user and pw):
        return None
    try:
        port = int(e.get(ENV_PORT) or 993)
    except ValueError:
        raise ValueError(f"{ENV_PORT} must be a number") from None
    return {"host": host, "user": user, "password": pw, "port": port,
            "folder": (e.get(ENV_FOLDER) or "INBOX").strip() or "INBOX",
            "ca_file": (e.get(ENV_CA_FILE) or "").strip() or None}


def parse_message(raw: bytes) -> dict[str, Any]:
    """Headers, plain text (HTML stripped) and attachment names of one (possibly truncated) message."""
    msg = email.message_from_bytes(raw, policy=email.policy.default)

    def header(name: str) -> str:
        try:
            return str(msg.get(name) or "")
        except Exception:  # noqa: BLE001 - broken encoded words
            return ""

    sender = header("From")
    name, addr = email.utils.parseaddr(sender)
    plain: list[str] = []
    html: list[str] = []
    attachments: list[str] = []
    for part in msg.walk():
        if part.is_multipart():
            continue
        fname = part.get_filename()
        disp = (part.get_content_disposition() or "").lower()
        if fname or disp == "attachment":
            attachments.append(fname or "(名前なし)")
            continue
        ctype = part.get_content_type()
        if ctype not in ("text/plain", "text/html"):
            continue
        try:
            text = part.get_content()
        except Exception:  # noqa: BLE001 - unknown charset / truncated part
            payload = part.get_payload(decode=True) or b""
            text = payload.decode("utf-8", "replace")
        (plain if ctype == "text/plain" else html).append(str(text))
    body = "\n".join(plain) if any(t.strip() for t in plain) else html_to_text("\n".join(html))
    when = None
    try:
        when = email.utils.parsedate_to_datetime(header("Date")) if header("Date") else None
    except (TypeError, ValueError):
        when = None
    return {"from": name or addr or sender, "from_addr": addr, "subject": header("Subject"), "date": when,
            "body": body, "attachments": attachments}


class ImapReader:
    """Blocking IMAP client (run in a worker thread); one connection, serialised by a lock."""

    def __init__(self, settings: dict[str, Any], timeout_s: float = 10.0):
        self.s = settings
        self.timeout_s = timeout_s
        self._imap: imaplib.IMAP4 | None = None
        self._lock = threading.Lock()

    def _scrub(self, text: str) -> str:
        pw = self.s.get("password") or ""
        return text.replace(pw, "***") if pw else text

    def _connect(self) -> imaplib.IMAP4:
        if self._imap is not None:
            try:
                self._imap.noop()
                return self._imap
            except Exception:  # noqa: BLE001
                self.close_nolock()
        ctx = ssl.create_default_context(cafile=self.s.get("ca_file")) if self.s.get("ca_file") \
            else ssl.create_default_context()
        im = imaplib.IMAP4_SSL(self.s["host"], int(self.s["port"]), ssl_context=ctx, timeout=self.timeout_s)
        try:
            im.login(self.s["user"], self.s["password"])
            folder = self.s["folder"]
            typ, _ = im.select(f'"{folder}"' if " " in folder else folder, readonly=True)   # EXAMINE
            if typ != "OK":
                raise imaplib.IMAP4.error(f"cannot open folder {folder!r}")
        except Exception:
            try:
                im.shutdown()
            except Exception:  # noqa: BLE001
                pass
            raise
        self._imap = im
        return im

    def close_nolock(self) -> None:
        im, self._imap = self._imap, None
        if im is not None:
            try:
                im.logout()
            except Exception:  # noqa: BLE001
                pass

    def close(self) -> None:
        with self._lock:
            self.close_nolock()

    def _fetch(self, im: imaplib.IMAP4, uids: list[bytes], nbytes: int) -> list[tuple[str, int, bytes]]:
        typ, data = im.uid("FETCH", b",".join(uids).decode(), f"(UID RFC822.SIZE BODY.PEEK[]<0.{nbytes}>)")
        if typ != "OK":
            raise imaplib.IMAP4.error("fetch failed")
        out = []
        for item in data or []:
            if not isinstance(item, tuple) or len(item) < 2:
                continue
            head, raw = item[0], item[1]
            m = _UID.search(head)
            sz = _SIZE.search(head)
            if m:
                out.append((m.group(1).decode(), int(sz.group(1)) if sz else len(raw), raw))
        return out

    def _uids(self, im: imaplib.IMAP4) -> list[bytes]:
        typ, data = im.uid("SEARCH", None, "ALL")
        if typ != "OK":
            raise imaplib.IMAP4.error("search failed")
        return (data[0] or b"").split() if data else []

    def recent(self, n: int) -> list[dict[str, Any]]:
        with self._lock:
            try:
                im = self._connect()
                uids = self._uids(im)[-n:]
                rows = self._fetch(im, uids, SNIPPET_BYTES) if uids else []
            except imaplib.IMAP4.error as e:
                self.close_nolock()
                raise RuntimeError(self._scrub(f"mail server: {e}")) from None
        out = []
        for uid, size, raw in rows:
            d = parse_message(raw)
            d.update(id=uid, size=size)
            out.append(d)
        out.sort(key=lambda d: int(d["id"]), reverse=True)
        return out

    def read(self, uid: str | None, nbytes: int) -> dict[str, Any] | None:
        with self._lock:
            try:
                im = self._connect()
                if not uid:
                    all_uids = self._uids(im)
                    if not all_uids:
                        return None
                    uid = all_uids[-1].decode()
                rows = self._fetch(im, [uid.encode()], nbytes)
            except imaplib.IMAP4.error as e:
                self.close_nolock()
                raise RuntimeError(self._scrub(f"mail server: {e}")) from None
        if not rows:
            return None
        u, size, raw = rows[0]
        d = parse_message(raw)
        d.update(id=u, size=size, truncated=size > len(raw))
        return d


def _sender(d: dict[str, Any]) -> str:
    return d["from"] or d.get("from_addr") or "?"


def mail_tools(rt: "HarnessRuntime", cfg: dict[str, Any], env: dict[str, str] | None = None) -> list[Tool]:
    settings = env_settings(env)
    if settings is None:
        return []
    reader = ImapReader(settings, timeout_s=float(cfg["timeout_s"]))
    rt.office_mail = reader                         # tests and diagnostics
    if hasattr(rt, "add_closer"):
        rt.add_closer(reader.close)                 # LOGOUT when the session's runtime closes
    inflight: set[asyncio.Future[Any]] = set()

    async def run_blocking(fn, *a: Any) -> Any:
        loop = asyncio.get_running_loop()
        fut = loop.run_in_executor(None, fn, *a)
        inflight.add(fut)
        fut.add_done_callback(lambda f: (inflight.discard(f), f.cancelled() or f.exception()))
        remaining = max(0.3, float(rt.cfg.sync_budget_s) - 0.2)
        return await asyncio.wait_for(asyncio.shield(fut), remaining)

    def now_of(ctx: ToolContext) -> datetime:
        return ctx.now

    def when(d: dict[str, Any], ctx: ToolContext) -> str:
        return relative(d["date"], now_of(ctx), ctx.reply_language or "ja") if d.get("date") else "?"

    def slow() -> ToolResult:
        return ToolResult("timeout", {"retry_after_s": 5},
                          error="メールサーバーの応答が遅い。少し待ってからもう一度聞いてもらう。")

    async def mail_recent(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        n = max(1, min(10, int(args.get("limit") or cfg["limit"])))
        try:
            rows = await run_blocking(reader.recent, n)
        except asyncio.TimeoutError:
            return slow()
        except (OSError, RuntimeError, ssl.SSLError) as e:
            return ToolResult("error", error=reader._scrub(clean_text(str(e), 160)) or type(e).__name__)
        if not rows:
            return ToolResult("not_found", {"folder": settings["folder"]}, error="the folder is empty")
        sn = int(cfg["snippet_chars"])
        msgs = []
        for d in rows:
            m = {"id": d["id"], "from": untrusted(_sender(d), 40), "subject": untrusted(d["subject"], 80),
                 "time": when(d, ctx), "snippet": untrusted(d["body"], sn)}
            if d["attachments"]:
                m["attachments"] = len(d["attachments"])
            msgs.append(m)
        return ToolResult("ok", {"note": UNTRUSTED_NOTE, "folder": settings["folder"], "messages": msgs})

    async def mail_read(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        uid = str(args.get("id") or "").strip()
        if uid and not uid.isdigit():
            return ToolResult("error", error="id must be the number from mail_recent")
        try:
            d = await run_blocking(reader.read, uid or None, int(cfg["fetch_max_bytes"]))
        except asyncio.TimeoutError:
            return slow()
        except (OSError, RuntimeError, ssl.SSLError) as e:
            return ToolResult("error", error=reader._scrub(clean_text(str(e), 160)) or type(e).__name__)
        if d is None:
            return ToolResult("not_found", error="no such message")
        cap = int(cfg["body_max_chars"])
        body = clean_text(d["body"], 10 ** 9)
        out = {"note": UNTRUSTED_NOTE, "id": d["id"], "from": untrusted(_sender(d), 60),
               "subject": untrusted(d["subject"], 120), "time": when(d, ctx), "body": untrusted(body, cap)}
        if len(body) > cap or d.get("truncated"):
            out["body_truncated"] = True
        if d["attachments"]:
            out["attachments"] = [untrusted(a, 60) for a in d["attachments"][:10]]
        return ToolResult("ok", out)

    return [
        Tool("mail_recent",
             "ユーザーのメールの受信箱から、新しい順に数通の差出人・件名・時刻・書き出しを見る（読むだけ。既読にも、送信・削除もしない）。"
             "「さっきのメール何て？」「新しいメール来てる？」のときに使う。",
             {"type": "object", "properties": {"limit": {"type": "integer", "description": "何通まで（既定 5、最大 10）"}}},
             "sync", mail_recent),
        Tool("mail_read",
             "メールを一通開いて本文を読む（読むだけ）。id は mail_recent の id。省略するといちばん新しいメール。",
             {"type": "object", "properties": {"id": {"type": "string", "description": "mail_recent の id（省略可）"}}},
             "sync", mail_read),
    ]
