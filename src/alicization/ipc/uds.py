"""Unix-domain-socket request/response helpers shared by the workers and the controller.

A worker exposes one UDS path. Every request is a JSON frame with ``id`` and ``op``; the worker
answers with zero or more JSON frames carrying the same ``id`` (plus PCM frames whose
``audio_handle`` the client assigned to that request) and finally a JSON frame with
``done: true``. The client (``WorkerClient``) multiplexes requests over one connection and
supports out-of-band cancellation (``op: "cancel"``), which the server must honour promptly.
"""

from __future__ import annotations

import asyncio
import errno
import os
import socket
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from .framing import FrameWriter, PcmFrame, decode_frame, read_frame

Handler = Callable[["RequestContext"], Awaitable[None]]

# Set to "1" to let a new UdsServer replace a socket that a live server still listens on.
UDS_TAKEOVER_ENV = "ALICIZATION_UDS_TAKEOVER"

# Desktop hosts all workers on the same event loop. Keep the same framing,
# cancellation and backpressure, without publishing worker ports on Windows.
_embedded: dict[str, "UdsServer"] | None = None


def enable_embedded_workers() -> None:
    global _embedded
    if _embedded is None:
        _embedded = {}


def embedded_ready(path: str) -> bool:
    return _embedded is not None and path in _embedded


async def _connect(path: str) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    if _embedded is None:
        return await asyncio.open_unix_connection(af_unix_path(path))
    server = _embedded.get(path)
    if server is None:
        raise FileNotFoundError(path)
    client, peer = socket.socketpair()
    try:
        upstream = await asyncio.open_connection(sock=client)
        downstream = await asyncio.open_connection(sock=peer)
    except BaseException:
        client.close()
        peer.close()
        raise
    task = asyncio.create_task(server._on_conn(*downstream))
    server._peers.add(task)
    task.add_done_callback(server._peers.discard)
    return upstream


class RequestContext:
    """Passed to a server-side handler for one request."""

    def __init__(self, req: dict[str, Any], writer: FrameWriter, cancel_event: asyncio.Event):
        self.req = req
        self.id: str = req["id"]
        self.audio_handle: int = int(req.get("audio_handle", 0))
        self._writer = writer
        self.cancelled = cancel_event
        self._patch_ev: asyncio.Event | None = None
        self._patch_fields: dict[str, Any] | None = None
        self._playback_cb: Callable[[dict[str, Any]], None] | None = None
        self._last_playback: dict[str, Any] | None = None

    def set_playback_callback(self, cb: Callable[[dict[str, Any]], None] | None) -> None:
        """Register an out-of-band callback for ``op=playback_state`` watermark updates (TWS)."""
        self._playback_cb = cb
        if cb is not None and self._last_playback is not None:
            cb(dict(self._last_playback))

    def offer_playback_state(self, fields: dict[str, Any]) -> bool:
        """Deliver an out-of-band playback watermark update without blocking UDS reads."""
        state = dict(fields or {})
        self._last_playback = state
        if self._playback_cb is not None:
            self._playback_cb(state)
            return True
        return False

    def expect_patch(self) -> None:
        """Arm an out-of-band ``op=patch`` delivery slot for this request (called before emitting early transcript)."""
        self._patch_ev = asyncio.Event()
        self._patch_fields = None

    def offer_patch(self, fields: dict[str, Any]) -> bool:
        """Deliver an out-of-band patch from the UDS reader loop without blocking worker concurrency."""
        if self._patch_ev is None or self._patch_ev.is_set():
            return False
        self._patch_fields = dict(fields or {})
        self._patch_ev.set()
        return True

    async def wait_patch(self, timeout_s: float) -> dict[str, Any] | None:
        """Wait up to ``timeout_s`` for a patch or cancellation; returns patched fields or None on timeout."""
        ev = self._patch_ev
        if ev is None:
            return None
        if ev.is_set():
            return self._patch_fields
        if self.cancelled.is_set() or timeout_s <= 0:
            return self._patch_fields if ev.is_set() else None
        t_patch = asyncio.create_task(ev.wait())
        t_cancel = asyncio.create_task(self.cancelled.wait())
        try:
            await asyncio.wait({t_patch, t_cancel}, timeout=timeout_s, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in (t_patch, t_cancel):
                if not t.done():
                    t.cancel()
        return self._patch_fields if ev.is_set() else None

    async def emit(self, **fields: Any) -> None:
        await self._writer.send_json({"id": self.id, **fields})

    async def emit_pcm(self, frame: PcmFrame) -> None:
        await self._writer.send_pcm(frame)

    async def done(self, **fields: Any) -> None:
        await self._writer.send_json({"id": self.id, "done": True, **fields})

    async def fail(self, error: str, **fields: Any) -> None:
        await self._writer.send_json({"id": self.id, "done": True, "error": error, **fields})


def af_unix_path(path: str) -> str:
    """Return a path within Linux's 108-byte AF_UNIX sun_path limit when possible."""
    if len(path.encode("utf-8")) < 104:
        return path
    try:
        rel = os.path.relpath(path)
        if len(rel.encode("utf-8")) < len(path.encode("utf-8")):
            return rel
    except ValueError:
        pass
    return path


class UdsServer:
    def __init__(self, path: str, handler: Handler, on_activity: Callable[[str], None] | None = None):
        self.path = path
        self.handler = handler
        self._server: asyncio.AbstractServer | None = None
        self._peers: set[asyncio.Task[None]] = set()
        self.connections = 0              # clients attached right now
        # on_activity("connect") when a client connects, on_activity("request") for every request that reaches
        # the handler (not for ``ping`` / ``cancel``): lets a worker tell real use from availability probes
        self.on_activity = on_activity

    async def start(self) -> None:
        if _embedded is not None:
            if self.path in _embedded:
                raise RuntimeError(f"duplicate embedded worker: {self.path}")
            _embedded[self.path] = self
            return
        if os.path.exists(self.path):
            self._clear_stale_path()
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._server = await asyncio.start_unix_server(self._on_conn, path=af_unix_path(self.path))

    def _clear_stale_path(self) -> None:
        """Unlink a leftover socket file, but never steal one a live server still listens on.

        Unlinking a live socket would leave the old worker running (and holding its GPU memory) while
        nothing can reach it any more. ``ALICIZATION_UDS_TAKEOVER=1`` restores the old unconditional takeover.
        """
        if os.environ.get(UDS_TAKEOVER_ENV) != "1":
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            probe.settimeout(0.2)
            try:
                probe.connect(af_unix_path(self.path))
            except (ConnectionRefusedError, FileNotFoundError):
                pass  # stale file: its server is gone (or the file vanished meanwhile)
            except (TimeoutError, BlockingIOError):
                # accept queue full (AF_UNIX reports EAGAIN): a server is bound there but not accepting;
                # still not ours to take
                raise RuntimeError(f"live server already bound at {self.path} (not accepting; "
                                   f"set {UDS_TAKEOVER_ENV}=1 to replace it)") from None
            except OSError as exc:
                if exc.errno in (errno.ENOTSOCK, errno.ECONNREFUSED, errno.ENOENT):
                    pass  # regular file, stale socket, or vanished meanwhile
                else:
                    raise RuntimeError(
                        f"cannot probe existing socket path {self.path}: {exc} "
                        f"(set {UDS_TAKEOVER_ENV}=1 to replace it)"
) from None
            else:
                raise RuntimeError(f"live server already bound at {self.path} "
                                   f"(set {UDS_TAKEOVER_ENV}=1 to replace it)")
            finally:
                probe.close()
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass

    async def serve_forever(self) -> None:
        if _embedded is not None and _embedded.get(self.path) is self:
            try:
                await asyncio.Future()
            finally:
                _embedded.pop(self.path, None)
                for task in self._peers:
                    task.cancel()
            return
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    async def _on_conn(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        fw = FrameWriter(writer)
        tasks: dict[str, asyncio.Task[None]] = {}
        cancels: dict[str, asyncio.Event] = {}
        contexts: dict[str, RequestContext] = {}
        self.connections += 1
        self._active("connect")
        try:
            while True:
                kind, body = await read_frame(reader)
                msg = decode_frame(kind, body)
                if not isinstance(msg, dict):
                    continue
                op = msg.get("op")
                rid = msg.get("id")
                if op == "cancel":
                    target = msg.get("target")
                    ev = cancels.get(target)
                    if ev is not None:
                        ev.set()
                    await fw.send_json({"id": rid, "done": True, "cancelled": target})
                    continue
                if op == "patch":
                    target = msg.get("target")
                    tctx = contexts.get(target)
                    ok = tctx.offer_patch(msg.get("fields") or {}) if tctx is not None else False
                    await fw.send_json({"id": rid, "done": True, "patched": ok})
                    continue
                if op == "playback_state":
                    target = msg.get("target")
                    tctx = contexts.get(target)
                    if tctx is not None:
                        tctx.offer_playback_state(msg.get("fields") or {})
                    continue
                if op == "ping":
                    await fw.send_json({"id": rid, "done": True, "pong": True})
                    continue
                self._active("request")
                ev = asyncio.Event()
                cancels[rid] = ev
                ctx = RequestContext(msg, fw, ev)
                contexts[rid] = ctx

                async def run(ctx: RequestContext = ctx, rid: str = rid) -> None:
                    try:
                        await self.handler(ctx)
                    except asyncio.CancelledError:
                        raise
                    except Exception as e:  # noqa: BLE001 - report to client
                        try:
                            await ctx.fail(f"{type(e).__name__}: {e}")
                        except Exception:  # noqa: BLE001
                            pass
                    finally:
                        tasks.pop(rid, None)
                        cancels.pop(rid, None)
                        contexts.pop(rid, None)

                tasks[rid] = asyncio.create_task(run())
        except (asyncio.IncompleteReadError, ConnectionResetError):
            pass
        finally:
            self.connections -= 1
            for t in tasks.values():
                t.cancel()
            for ev in cancels.values():
                ev.set()
            fw.close()

    def _active(self, kind: str) -> None:
        if self.on_activity is not None:
            try:
                self.on_activity(kind)
            except Exception:  # noqa: BLE001 - a hook must never break the connection
                pass


class WorkerClient:
    """Multiplexed client; ``request()`` yields frames until the ``done`` frame."""

    def __init__(self, path: str):
        self.path = path
        self._reader: asyncio.StreamReader | None = None
        self._writer: FrameWriter | None = None
        self._queues: dict[str, asyncio.Queue[Any]] = {}
        self._handles: dict[int, str] = {}
        self._pump: asyncio.Task[None] | None = None
        self._next_handle = 1

    async def connect(self, retries: int = 50, delay: float = 0.2) -> None:
        last: Exception | None = None
        for _ in range(retries):
            try:
                reader, writer = await _connect(self.path)
                self._reader, self._writer = reader, FrameWriter(writer)
                self._pump = asyncio.create_task(self._pump_loop())
                return
            except (FileNotFoundError, ConnectionRefusedError) as e:
                last = e
                await asyncio.sleep(delay)
        raise ConnectionError(f"cannot connect to {self.path}: {last}")

    def new_handle(self) -> int:
        h = self._next_handle
        self._next_handle = (self._next_handle % 0xFFFFFFFE) + 1
        return h

    async def _pump_loop(self) -> None:
        assert self._reader is not None
        try:
            while True:
                kind, body = await read_frame(self._reader)
                msg = decode_frame(kind, body)
                if isinstance(msg, PcmFrame):
                    rid = self._handles.get(msg.audio_handle)
                    q = self._queues.get(rid) if rid else None
                    if q is not None:
                        q.put_nowait(msg)
                    continue
                q = self._queues.get(msg.get("id"))
                if q is not None:
                    q.put_nowait(msg)
        except (asyncio.IncompleteReadError, ConnectionResetError, asyncio.CancelledError):
            for q in self._queues.values():
                q.put_nowait({"done": True, "error": "connection closed"})

    async def request(self, op: str, *, audio_handle: int | None = None, rid: str | None = None,
                      **fields: Any) -> AsyncIterator[dict[str, Any] | PcmFrame]:
        """``rid`` lets the caller pre-assign the request id so it can ``cancel(rid)`` later."""
        assert self._writer is not None
        rid = rid or uuid.uuid4().hex
        q: asyncio.Queue[Any] = asyncio.Queue()
        self._queues[rid] = q
        if audio_handle is not None:
            self._handles[audio_handle] = rid
            fields["audio_handle"] = audio_handle
        await self._writer.send_json({"id": rid, "op": op, **fields})
        try:
            while True:
                item = await q.get()
                yield item
                if isinstance(item, dict) and item.get("done"):
                    return
        finally:
            self._queues.pop(rid, None)
            # Async generators are finalised lazily: the previous request's cleanup can run *after*
            # the next request re-registered the same handle. Only unmap the handle if it is still ours.
            if audio_handle is not None and self._handles.get(audio_handle) == rid:
                self._handles.pop(audio_handle, None)

    async def cancel(self, target_id: str) -> None:
        assert self._writer is not None
        await self._writer.send_json({"id": uuid.uuid4().hex, "op": "cancel", "target": target_id})

    async def patch(self, target_id: str, **fields: Any) -> None:
        assert self._writer is not None
        await self._writer.send_json({"id": uuid.uuid4().hex, "op": "patch", "target": target_id, "fields": fields})

    async def playback_state(self, target_id: str, **fields: Any) -> None:
        """Fire-and-forget out-of-band playback watermark update for an active TWS request."""
        assert self._writer is not None
        await self._writer.send_json(
            {"id": uuid.uuid4().hex, "op": "playback_state", "target": target_id, "fields": fields}
        )

    async def call(self, op: str, **fields: Any) -> dict[str, Any]:
        """Convenience for single-response ops."""
        last: dict[str, Any] = {}
        async for item in self.request(op, **fields):
            if isinstance(item, dict):
                last = item
        return last

    def close(self) -> None:
        if self._pump:
            self._pump.cancel()
        if self._writer:
            self._writer.close()
