"""The wire to a desktop driver: MCP (JSON-RPC 2.0), one UTF-8 JSON record per line, over a byte stream.

The driver runs on another machine and its stream reaches this process through a carrier (ssh today). Whatever
arrives is input from outside: it is bounded, parsed strictly and type-checked here, so that the code above sees
either a well-formed answer or a :class:`LinkError`, and nothing else.

``McpSession`` speaks the part of MCP a tool client needs: the ``initialize`` exchange of protocol ``2025-06-18``,
``tools/list`` and ``tools/call``.

* One call is on the wire at a time; a second one waits its turn.
* A reply is matched to the waiting call by its id. A reply with any other id is the late answer of a call that
  timed out or was cancelled, and is dropped.
* A record longer than ``MAX_REPLY_BYTES`` is thrown away up to its line end without being kept in memory; the
  waiting call fails and the session goes on.
* A request from the peer is answered with "method not found"; a notification from the peer is ignored.
* When the stream ends, the waiting call and every later one fail at once.

``LinkError.sent`` says whether any byte of the failed request may have reached the peer: a caller that must not do
a thing twice needs to know.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

PROTOCOL = "2025-06-18"
CLIENT_NAME = "alice-cua"
MAX_REQUEST_BYTES = 1_000_000     # the driver reads at most 1 MiB per record
MAX_REPLY_BYTES = 8_000_000       # a screenshot within the frame bounds of types.py as base64, with room to spare
CLOSE_GRACE_S = 2.0               # how long a closing writer is given to hand over what it still holds
CALL_TIMEOUT_S = 30.0
MAX_TOOLS = 500                   # tools kept from a listing
MAX_PAGES = 20                    # pages of a listing followed
NAME_CHARS = 80                   # a tool or server name
TEXT_CHARS = 2000                 # the text parts of one tool result, kept for diagnosis only
ERROR_CHARS = 200                 # a message the peer sent with an error
_CHUNK = 65536
_LINK_CLOSED = "the link to the driver is closed"

# What went wrong, for callers that branch on it.
CLOSED = "closed"                 # the stream has ended
TIMEOUT = "timeout"               # no answer in time
RPC = "rpc"                       # the peer answered with a JSON-RPC error
UNREADABLE = "unreadable"         # the answer was not what the protocol says
TOO_LARGE = "too_large"           # a record over the limit, in either direction
UNSENDABLE = "unsendable"         # the request cannot be put on the wire
WITHHELD = "withheld"             # the caller took the request back before it was written


class LinkError(Exception):
    """A call over the link failed. ``kind`` is one of the constants above; ``sent`` is False when no byte of the
    request was written; ``code`` is the peer's error code for ``RPC``."""

    def __init__(self, message: str, kind: str, *, sent: bool = True, code: int | None = None):
        super().__init__(message)
        self.kind = kind
        self.sent = sent
        self.code = code


@dataclass(frozen=True)
class ToolReply:
    """One tool result. ``text`` is what the driver wrote for a person: diagnosis only, never to be parsed or
    passed on."""

    structured: dict[str, Any]
    images: tuple[tuple[str, bytes], ...] = ()
    text: str = ""
    is_error: bool = False


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate key")
        out[key] = value
    return out


def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("number out of range")
    return value


def _refuse(text: str) -> Any:
    raise ValueError(f"{text} is not JSON")


def parse_record(line: bytes) -> dict[str, Any] | None:
    """One line as a JSON object, or None when it is not one (wrong encoding, not JSON, duplicate keys, numbers
    that are not finite, nesting too deep, not an object)."""
    try:
        value = json.loads(line.decode("utf-8"), object_pairs_hook=_no_duplicates, parse_float=_finite,
                           parse_constant=_refuse)
    except (ValueError, RecursionError):        # (UnicodeDecodeError and JSONDecodeError are ValueErrors)
        return None
    return value if isinstance(value, dict) else None


def _short(value: Any, limit: int) -> str:
    """Text from the peer as one printable line of at most ``limit`` characters."""
    text = value if isinstance(value, str) else ""
    text = "".join(ch if ch.isprintable() else " " for ch in text[:limit * 4])
    return " ".join(text.split())[:limit]


def tool_reply(result: Any) -> ToolReply:
    """The result of ``tools/call`` as a :class:`ToolReply`; ``LinkError`` when it is not the MCP envelope."""
    def bad(what: str) -> LinkError:
        return LinkError(f"the driver's answer could not be read ({what})", UNREADABLE)

    if not isinstance(result, dict):
        raise bad("not an object")
    structured = result.get("structuredContent", {})
    if structured is None:
        structured = {}
    is_error = result.get("isError", False)
    content = result.get("content", [])
    if not isinstance(structured, dict) or not isinstance(is_error, bool) or not isinstance(content, list):
        raise bad("fields of the wrong type")
    images: list[tuple[str, bytes]] = []
    texts: list[str] = []
    kept = 0                                  # characters of text kept so far
    for part in content:
        if not isinstance(part, dict):
            raise bad("a content part that is not an object")
        kind = part.get("type")
        if kind == "text":
            text = part.get("text")
            if not isinstance(text, str):
                raise bad("a text part without text")
            if text and kept < TEXT_CHARS:
                texts.append(text[:TEXT_CHARS - kept])
                kept += len(texts[-1])
        elif kind == "image":
            data, mime = part.get("data"), part.get("mimeType")
            if not isinstance(data, str) or not isinstance(mime, str):
                raise bad("an image part without data")
            try:
                images.append((_short(mime, NAME_CHARS), base64.b64decode(data, validate=True)))
            except (binascii.Error, ValueError):
                raise bad("image data that is not base64") from None
    return ToolReply(structured, tuple(images), "\n".join(texts)[:TEXT_CHARS], is_error)


class _Lines:
    """Lines of a stream, none of them held in memory beyond ``limit`` bytes."""

    TOO_LONG = object()

    def __init__(self, reader: asyncio.StreamReader, limit: int):
        self._reader = reader
        self._limit = limit
        self._buf = bytearray()
        self._seen = 0                # bytes of the buffer already searched for a line end
        self._skipping = False        # inside a line that went over the limit

    async def next(self) -> Any:
        """The next line without its end, ``TOO_LONG`` for one over the limit, or None at the end of the stream
        (an unfinished last line is dropped)."""
        while True:
            end = self._buf.find(b"\n", self._seen)
            if end >= 0:
                line = bytes(self._buf[:end])
                del self._buf[:end + 1]
                self._seen = 0
                if self._skipping or len(line) > self._limit:
                    self._skipping = False
                    return self.TOO_LONG
                return line
            if len(self._buf) > self._limit:
                self._buf.clear()
                self._skipping = True
            self._seen = len(self._buf)
            chunk = await self._reader.read(_CHUNK)
            if not chunk:
                return None
            self._buf += chunk


def _abort(writer: Any) -> bool:
    """Have a writer that was asked to close closed at once, with what the far side has not taken: by its own
    ``abort()`` when it has one, else by its transport's. False when it has neither: nothing was done, and it
    closes as it will."""
    abort = getattr(writer, "abort", None) or getattr(getattr(writer, "transport", None), "abort", None)
    if abort is None:
        return False
    try:
        abort()
    except (OSError, RuntimeError):
        pass
    return True


def _seen(task: asyncio.Future[Any]) -> None:
    """Look at how a task ended, so that a failure nobody awaited is not reported."""
    if not task.cancelled():
        task.exception()


async def _closed(writer: Any) -> None:
    """Wait until a writer that was asked to close has closed. It closes once the far side has taken what was
    still unsent. A far side that takes no more would keep it open for good, so after a moment, or when this
    wait is itself stopped, the unsent part is dropped."""
    waiting = asyncio.ensure_future(writer.wait_closed())
    waiting.add_done_callback(_seen)
    dropped = False
    try:
        await asyncio.wait({waiting}, timeout=CLOSE_GRACE_S)      # (a wait that is given up cancels nothing)
        if not waiting.done():
            dropped = True
            if _abort(writer):                                    # it closes now: a moment for that to be known
                await asyncio.wait({waiting}, timeout=CLOSE_GRACE_S)
    finally:
        if not waiting.done():                                    # stopped, or there is nothing more to wait for
            if not dropped:
                _abort(writer)
            waiting.cancel()


class McpSession:
    """See the module docstring. ``reader`` and ``writer`` are the two directions of the stream; the session owns
    them from ``start()`` on and ``close()`` closes the writer, which is how the peer learns the link is over.
    The writer has ``write``, ``drain``, ``close`` and ``wait_closed``, and to be closed for certain also
    ``abort`` or a ``transport`` that has it."""

    def __init__(self, reader: asyncio.StreamReader, writer: Any, *, max_reply_bytes: int = MAX_REPLY_BYTES,
                 max_request_bytes: int = MAX_REQUEST_BYTES):
        self._lines = _Lines(reader, max_reply_bytes)
        self._writer = writer
        self._max_request = max_request_bytes
        self._call_lock = asyncio.Lock()      # one call on the wire at a time
        self._write_lock = asyncio.Lock()     # one record written at a time (calls, and answers to the peer)
        self._waiting: tuple[int, asyncio.Future[Any]] | None = None
        self._next_id = 0
        self._task: asyncio.Task[None] | None = None
        self._down: str | None = None         # why the link is gone, once it is
        self._gone = asyncio.Event()          # set when the link is gone
        self.server: dict[str, str] = {}      # name, version and protocol as the peer announced them (sanitised)

    # ------------------------------------------------------------------ state
    @property
    def closed(self) -> bool:
        return self._down is not None

    async def wait_closed(self) -> None:
        """Return once the link is gone (the stream ended, or ``close()`` was called)."""
        await self._gone.wait()

    # ------------------------------------------------------------------ the protocol
    async def start(self, *, timeout: float = CALL_TIMEOUT_S) -> None:
        """Begin reading and do the ``initialize`` exchange."""
        if self._task is None and self._down is None:
            self._task = asyncio.get_running_loop().create_task(self._read())
        result = await self._request("initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
                                                    "clientInfo": {"name": CLIENT_NAME, "version": "1"}}, timeout)
        info = result.get("serverInfo")
        info = info if isinstance(info, dict) else {}
        self.server = {"name": _short(info.get("name"), NAME_CHARS), "version": _short(info.get("version"), NAME_CHARS),
                       "protocol": _short(result.get("protocolVersion"), NAME_CHARS)}
        if self.server["protocol"] != PROTOCOL:
            raise LinkError(f"the driver speaks protocol {self.server['protocol'] or 'unknown'}, not {PROTOCOL}",
                            UNREADABLE)
        await self._send({"jsonrpc": "2.0", "method": "notifications/initialized"}, timeout)

    async def tools(self, *, timeout: float = CALL_TIMEOUT_S) -> dict[str, dict[str, Any]]:
        """The tools the peer offers: name -> input schema (an object; empty when the peer gave none)."""
        found: dict[str, dict[str, Any]] = {}
        cursor: str | None = None
        for _ in range(MAX_PAGES):
            result = await self._request("tools/list", {"cursor": cursor} if cursor else {}, timeout)
            listed = result.get("tools")
            if not isinstance(listed, list):
                raise LinkError("the driver's tool list could not be read", UNREADABLE)
            for tool in listed:
                name = tool.get("name") if isinstance(tool, dict) else None
                if not isinstance(name, str) or not name or len(name) > NAME_CHARS or not name.isprintable():
                    continue
                if len(found) >= MAX_TOOLS:
                    return found
                schema = tool.get("inputSchema")
                found[name] = schema if isinstance(schema, dict) else {}
            cursor = result.get("nextCursor")
            if not isinstance(cursor, str) or not cursor:
                break
        return found

    async def call(self, tool: str, arguments: dict[str, Any] | None = None, *,
                   timeout: float = CALL_TIMEOUT_S, unless: Callable[[], object] | None = None) -> ToolReply:
        """Call one tool. The reply may itself report a failure (``is_error``); that is the tool's answer, not a
        :class:`LinkError`.

        Calls go out one at a time, and records are written one at a time, so a call may wait twice before it
        is written. ``unless`` is asked after both waits, directly before the bytes go, with nothing in between:
        when it says yes, the call is not sent (``LinkError`` of kind ``WITHHELD``, ``sent`` false). That is how
        a caller that was told to stop while its call waited keeps it back."""
        return tool_reply(await self._request("tools/call", {"name": tool, "arguments": arguments or {}}, timeout,
                                              unless))

    async def close(self) -> None:
        """End the session: stop reading, fail what waits, close the writer. Safe to call again. The writer is
        closed whatever becomes of this call, and a call that is itself stopped while it waits says so. What the
        far side has not taken by then is given a moment (``CLOSE_GRACE_S``) and then dropped; when this call is
        stopped, at once."""
        self._fail(_LINK_CLOSED)
        task, self._task = self._task, None
        writer, self._writer = self._writer, None
        me = asyncio.current_task()
        asked = me.cancelling() if me is not None else 0
        stopped = True
        try:
            if task is not None and task is not me:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    # The reader's own end, which was asked for. It is this close() that is being stopped when
                    # the reader did not end that way, or when one more request to stop arrived meanwhile (a
                    # close() in the cleanup of a task that was stopped before is not stopped again by that).
                    if not task.cancelled() or (me is not None and me.cancelling() > asked):
                        raise
            stopped = False
        finally:
            if writer is not None:
                try:
                    writer.close()
                except (OSError, RuntimeError):
                    pass
                if stopped:
                    _abort(writer)
        if writer is not None:
            await _closed(writer)

    # ------------------------------------------------------------------ one request
    async def _request(self, method: str, params: dict[str, Any], timeout: float,
                       unless: Callable[[], object] | None = None) -> dict[str, Any]:
        sent = False

        def going() -> None:                          # the first byte is about to be written, not before
            nonlocal sent
            sent = True

        try:
            async with asyncio.timeout(timeout):
                async with self._call_lock:
                    if self._down is not None:
                        raise LinkError(self._down, CLOSED, sent=False)
                    self._next_id += 1
                    rid = self._next_id
                    data = self._encode({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
                    future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
                    self._waiting = (rid, future)
                    try:
                        await self._write(data, unless, going)
                        result = await future
                    finally:
                        self._waiting = None
                        if not future.done():
                            future.cancel()
                        elif not future.cancelled():
                            future.exception()     # looked at, so that a failure nobody awaited is not reported
        except TimeoutError:
            raise LinkError(f"no answer from the driver within {timeout:g} s", TIMEOUT, sent=sent) from None
        if not isinstance(result, dict):
            raise LinkError("the driver's answer could not be read (no result object)", UNREADABLE)
        return result

    async def _send(self, message: dict[str, Any], timeout: float) -> None:
        try:
            async with asyncio.timeout(timeout):
                await self._write(self._encode(message))
        except TimeoutError:
            raise LinkError(f"the driver did not take a message within {timeout:g} s", TIMEOUT) from None

    def _encode(self, message: dict[str, Any]) -> bytes:
        try:
            data = json.dumps(message, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        except (TypeError, ValueError, RecursionError):      # (a lone surrogate is a UnicodeEncodeError)
            raise LinkError("the request cannot be sent as JSON", UNSENDABLE, sent=False) from None
        if len(data) + 1 > self._max_request:
            raise LinkError(f"the request is larger than {self._max_request} bytes", TOO_LARGE, sent=False)
        return data + b"\n"

    async def _write(self, data: bytes, unless: Callable[[], object] | None = None,
                     going: Callable[[], None] | None = None) -> None:
        """Write one record. The wait for the wire is the last wait before the bytes go, so this is where
        ``unless`` is asked (a yes keeps the record back) and where ``going`` is told that they go now."""
        async with self._write_lock:
            writer = self._writer
            if self._down is not None or writer is None:
                raise LinkError(self._down or _LINK_CLOSED, CLOSED, sent=False)
            if unless is not None and unless():
                raise LinkError("the call was withheld by its caller", WITHHELD, sent=False)
            if going is not None:
                going()
            try:
                writer.write(data)
                await writer.drain()
            except (OSError, RuntimeError):
                self._fail(_LINK_CLOSED)
                raise LinkError(self._down or _LINK_CLOSED, CLOSED) from None

    # ------------------------------------------------------------------ reading
    def _fail(self, reason: str) -> None:
        """The link is gone: remember why and fail the waiting call."""
        if self._down is None:
            self._down = reason
        self._gone.set()
        self._settle(error=LinkError(self._down, CLOSED))

    def _settle(self, *, result: Any = None, error: LinkError | None = None, rid: int | None = None) -> None:
        """Give the waiting call its answer. With ``rid``, only when that is the call waiting."""
        if self._waiting is None:
            return
        waiting_id, future = self._waiting
        if future.done() or (rid is not None and rid != waiting_id):
            return
        if error is not None:
            future.set_exception(error)
        else:
            future.set_result(result)

    async def _read(self) -> None:
        reason = _LINK_CLOSED
        try:
            while True:
                line = await self._lines.next()
                if line is None:
                    return
                if line is _Lines.TOO_LONG:
                    self._settle(error=LinkError("the driver's answer was too large", TOO_LARGE))
                    continue
                if not line.strip():
                    continue
                record = parse_record(line)
                if record is None:
                    self._settle(error=LinkError("the driver sent a record that could not be read", UNREADABLE))
                    continue
                await self._take(record)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - whatever the stream does, the session ends in words
            reason = f"the link to the driver failed ({type(exc).__name__})"
        finally:
            self._fail(reason)

    async def _take(self, record: dict[str, Any]) -> None:
        method, rid = record.get("method"), record.get("id")
        if isinstance(method, str):
            if "id" in record and (rid is None or (isinstance(rid, (int, str)) and not isinstance(rid, bool))):
                if isinstance(rid, str) and len(rid) > NAME_CHARS:
                    return
                answer = {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "method not found"}}
                try:
                    await self._write(self._encode(answer))
                except LinkError:
                    pass
            return                                 # a notification, or a request that cannot be answered
        if isinstance(rid, bool) or not isinstance(rid, int):
            self._settle(error=LinkError("the driver sent an answer without a usable id", UNREADABLE))
            return
        error = record.get("error")
        if error is not None:
            code = error.get("code") if isinstance(error, dict) else None
            code = code if isinstance(code, int) and not isinstance(code, bool) else None
            said = _short(error.get("message"), ERROR_CHARS) if isinstance(error, dict) else ""
            self._settle(rid=rid, error=LinkError(f"the driver answered with an error ({code}): {said}", RPC,
                                                  code=code))
        elif "result" in record:
            self._settle(rid=rid, result=record["result"])
        else:
            self._settle(rid=rid, error=LinkError("the driver sent an answer with neither result nor error",
                                                  UNREADABLE))


__all__ = ["CALL_TIMEOUT_S", "CLOSED", "LinkError", "MAX_REPLY_BYTES", "MAX_REQUEST_BYTES", "McpSession", "PROTOCOL",
           "RPC", "TIMEOUT", "TOO_LARGE", "ToolReply", "UNREADABLE", "UNSENDABLE", "WITHHELD", "parse_record",
           "tool_reply"]
