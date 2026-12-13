"""Background calls yield to foreground calls on the same API host (V21, internal architecture "DeepSeek 让路").

The serve process sends several kinds of requests to the same external API (api.deepseek.com): the reply
translation, the web-search API and its fact extraction, the repair escalation, the flash brain's reply (from its
own worker process, marked here from the serve side), and the memory consolidation. The first ones are on, or
close to, the user's path ("foreground"); the memory passes are not ("background": rolling passes, the session-end
pass, the start-up catch-up, the self-check). This module keeps the background ones out of the foreground's way:

* every foreground request is counted per host while it is in flight (``foreground(host)`` / ``fg_enter`` /
  ``fg_exit``). Counting never waits: it takes a process-wide lock only for an integer update, never across a
  wait or an I/O call;
* a background request first takes one of ``max_concurrent`` slots of its host (waiting for one), then, while a
  foreground request of the host is in flight, waits up to ``yield_wait_s`` for it to finish; at the deadline it
  goes anyway (it is never starved);
* a background request that ends in HTTP 429 / 402 / 5xx or a timeout puts the host into a cooldown
  (``cooldown_s``, doubled on each further failure, capped at ``cooldown_max_s``; a success resets it). While the
  host cools down ``background(..., skip_in_cooldown=True)`` raises ``CoolingDown`` without sending anything (the
  rolling passes use it; the session-end pass keeps its own retries and the start-up catch-up).

One process-wide instance, ``GATE``. Background calls run in threads (the memory store), foreground ones in the
asyncio loop or in executor threads: all state is behind a ``threading.Condition``. Without ``gate: true`` in the
memory config nothing waits and nothing is skipped; the foreground counters are kept regardless (they change no
request).
"""

from __future__ import annotations

import contextlib
import itertools
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator
from urllib.parse import urlsplit

log = logging.getLogger("harness.llm_gate")

FAIL_STATUS = re.compile(r"HTTP (429|402|5\d\d)\b")
FAIL_TRANSPORT = re.compile(r"Timeout|timed out|ConnectError|RemoteProtocolError|ReadError", re.I)
LOCAL_GPU_HOST = "__local_gpu__"
_LOOPBACK_NAMES = frozenset({"127.0.0.1", "localhost", "::1"})


def is_local_host(host: str | None) -> bool:
    """True when ``host`` (or URL) resolves to a local loopback interface sharing the single-GPU host."""
    h = host_of(host)
    if not h:
        return False
    if h == LOCAL_GPU_HOST:
        return True
    name = h.split(":", 1)[0] if not h.startswith("[") else h.split("]", 1)[0].lstrip("[")
    return name in _LOOPBACK_NAMES


def host_of(url_or_host: str | None) -> str:
    """``https://api.deepseek.com/chat/completions`` -> ``api.deepseek.com``; a bare host is returned lowered."""
    s = (url_or_host or "").strip()
    if not s:
        return ""
    if "://" not in s:
        s = "//" + s
    try:
        u = urlsplit(s)
        h = (u.hostname or "").lower()
        port = u.port                      # kept on both sides: "h:8443" and "https://h:8443/x" are one host
    except ValueError:
        return ""
    return f"{h}:{port}" if h and port else h


HOST_RE = re.compile(r"^(?=.{1,253}$)[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*(?::\d{1,5})?$")


def valid_host(h: Any) -> bool:
    """A bare host name (optionally :port, 1-65535): no scheme, path, brackets or spaces; normalises to itself."""
    if not isinstance(h, str) or not HOST_RE.match(h):
        return False
    if ":" in h and not (1 <= int(h.rsplit(":", 1)[1]) <= 65535):
        return False
    return host_of(h) == h.lower()


def is_api_failure(exc: BaseException) -> bool:
    """429 / 402 / 5xx or a transport timeout (what puts a host into cooldown). A malformed answer is not."""
    msg = f"{type(exc).__name__}: {exc}"
    cause = exc.__cause__
    if cause is not None:
        msg += f" {type(cause).__name__}"
    return bool(FAIL_STATUS.search(msg) or FAIL_TRANSPORT.search(msg))


class CoolingDown(RuntimeError):
    """The host is in cooldown after background failures; nothing was sent."""

    def __init__(self, host: str, remaining_s: float):
        super().__init__(f"{host} cooling down ({remaining_s:.1f} s left)")
        self.host, self.remaining_s = host, remaining_s


class BusyDeferred(RuntimeError):
    """A low-priority background job (e.g. dreaming) deferred because the host is busy or cooling down."""

    def __init__(self, host: str, reason: str):
        super().__init__(f"{host} deferred ({reason})")
        self.host, self.reason = host, reason


@dataclass
class Ticket:
    """What one background call went through (for the logs): waits in ms, whether a foreground call was seen."""
    host: str
    kind: str = ""
    slot_wait_ms: float = 0.0
    yield_wait_ms: float = 0.0
    yielded: bool = False          # a foreground call was in flight when the slot was taken
    timed_out: bool = False        # yield_wait_s ran out with the foreground call still in flight
    outcome: str = ""              # ok | failed | api_failure | skipped_cooldown
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        d = {"host": self.host, "kind": self.kind, "slot_wait_ms": round(self.slot_wait_ms, 1),
             "yield_wait_ms": round(self.yield_wait_ms, 1), "yielded": self.yielded, "timed_out": self.timed_out,
             "outcome": self.outcome}
        d.update(self.extra)
        return d


class LLMGate:
    """See the module docstring. ``enabled`` stays False (counting is a no-op that never touches the lock) until
    something in this process turns a gate on: ``memory.background.gate`` (MemoryStore) or a brain with
    ``gate_host`` (BrainRegistry) calls ``enable()``."""

    def __init__(self, clock: Callable[[], float] = time.monotonic, fg_ttl_s: float = 30.0):
        self.clock = clock
        self.enabled = False
        self.local_gpu_qos = False
        self.fg_ttl_s = float(fg_ttl_s)    # a foreground count older than this no longer counts as in flight
        self._cond = threading.Condition(threading.Lock())
        self._open: dict[int, tuple[str, float]] = {}      # token -> (host, entered at)
        self._bg: dict[str, int] = {}
        self._cool_until: dict[str, float] = {}
        self._span: dict[str, float] = {}                  # last cooldown set per host (doubled on the next failure)
        self._tok = itertools.count(1)

    def enable(self) -> None:
        self.enabled = True

    def enable_local_gpu_qos(self, enabled: bool = True) -> None:
        """Enable single-GPU QoS: background loopback LLM calls yield whenever ``__local_gpu__`` is busy."""
        self.local_gpu_qos = bool(enabled)
        if self.local_gpu_qos:
            self.enabled = True

    def local_gpu_busy(self) -> bool:
        if not self.local_gpu_qos:
            return False
        with self._cond:
            return self._live_fg(LOCAL_GPU_HOST) > 0

    # ------------------------------------------------------------------ foreground (never waits)
    def fg_enter(self, host: str) -> int:
        """Count one foreground call of ``host``; 0 when no gate is on (nothing touched). Never raises: a failure
        here is logged and the call goes on uncounted."""
        if not self.enabled:
            return 0
        try:
            h = host_of(host)
            with self._cond:
                t = next(self._tok)
                self._open[t] = (h, self.clock())
            return t
        except Exception:  # noqa: BLE001
            log.exception("llm_gate: fg_enter failed (call goes on uncounted)")
            return 0

    def fg_exit(self, token: int | None) -> None:
        if not token:
            return
        try:
            with self._cond:
                if self._open.pop(token, None) is not None:
                    self._cond.notify_all()
        except Exception:  # noqa: BLE001
            log.exception("llm_gate: fg_exit failed")

    @contextlib.contextmanager
    def foreground(self, host: str) -> Iterator[None]:
        t = self.fg_enter(host)
        try:
            yield
        finally:
            self.fg_exit(t)

    def _live_fg(self, h: str) -> int:
        """Foreground calls of ``h`` in flight (lock held); counts past their ``fg_ttl_s`` are dropped."""
        now = self.clock()
        n, stale = 0, []
        for t, (host, t0) in self._open.items():
            if host != h:
                continue
            if now - t0 > self.fg_ttl_s:
                stale.append(t)
            else:
                n += 1
        for t in stale:
            self._open.pop(t, None)
        if stale:
            log.warning("llm_gate: %d foreground count(s) of %s expired after %.0f s", len(stale), h, self.fg_ttl_s)
        return n

    def _fg_busy_for(self, h: str) -> int:
        n = self._live_fg(h)
        if self.local_gpu_qos and h != LOCAL_GPU_HOST and is_local_host(h):
            n += self._live_fg(LOCAL_GPU_HOST)
        return n

    def foreground_in_flight(self, host: str) -> int:
        with self._cond:
            return self._fg_busy_for(host_of(host))

    # ------------------------------------------------------------------ cooldown
    def _left(self, h: str) -> float:
        return max(0.0, self._cool_until.get(h, 0.0) - self.clock())

    def cooldown_left(self, host: str) -> float:
        h = host_of(host)
        with self._cond:
            return self._left(h)

    def note_result(self, host: str, ok: bool, *, cooldown_s: float = 30.0, cooldown_max_s: float = 300.0) -> float:
        """A background call's outcome: a failure (re)starts the cooldown (the last span doubled, capped; the first
        is ``cooldown_s``), a success clears it. Returns the cooldown set (0 on success)."""
        h = host_of(host)
        with self._cond:
            if ok:
                self._span.pop(h, None)
                self._cool_until.pop(h, None)
                return 0.0
            last = self._span.get(h)
            span = float(cooldown_s) if last is None else min(float(cooldown_max_s), last * 2.0)
            span = min(span, float(cooldown_max_s))
            self._span[h] = span
            self._cool_until[h] = self.clock() + span
            return span

    # ------------------------------------------------------------------ background
    @contextlib.contextmanager
    def background(self, host: str, *, max_concurrent: int = 1, yield_wait_s: float = 5.0, kind: str = "",
                   skip_in_cooldown: bool = False, defer_if_busy: bool = False) -> Iterator[Ticket]:
        h = host_of(host)
        tk = Ticket(host=h, kind=kind)
        cap = max(1, int(max_concurrent))
        wait_s = max(0.0, float(yield_wait_s))   # before the slot is taken: a bad value cannot hold a slot
        if skip_in_cooldown or defer_if_busy:
            left = self.cooldown_left(h)
            if left > 0:
                tk.outcome = "deferred_cooldown" if defer_if_busy else "skipped_cooldown"
                if defer_if_busy:
                    raise BusyDeferred(h, "cooldown")
                raise CoolingDown(h, left)
        t0 = self.clock()
        self._cond.acquire()
        held = False
        try:
            if defer_if_busy:
                if self._left(h) > 0:
                    tk.outcome = "deferred_cooldown"
                    raise BusyDeferred(h, "cooldown")
                if self._fg_busy_for(h) > 0:
                    tk.outcome = "deferred_foreground"
                    raise BusyDeferred(h, "foreground_busy")
                if self._bg.get(h, 0) > 0:
                    tk.outcome = "deferred_background"
                    raise BusyDeferred(h, "background_busy")
            while self._bg.get(h, 0) >= cap:
                self._cond.wait(0.5)
            self._bg[h] = self._bg.get(h, 0) + 1
            held = True
            t1 = self.clock()
            tk.slot_wait_ms = (t1 - t0) * 1000
            deadline = t1 + wait_s
            if self._fg_busy_for(h) > 0:
                tk.yielded = True
                while self._fg_busy_for(h) > 0:
                    left = deadline - self.clock()
                    if left <= 0:
                        tk.timed_out = True
                        break
                    self._cond.wait(min(left, 0.5))
            tk.yield_wait_ms = (self.clock() - t1) * 1000
            if skip_in_cooldown and self._left(h) > 0:   # a cooldown set while this call waited
                tk.outcome = "skipped_cooldown"
                raise CoolingDown(h, self._left(h))
        except BaseException:
            if held:
                self._release(h)
            raise
        finally:
            self._cond.release()
        try:
            yield tk
        finally:
            with self._cond:
                self._release(h)

    def _release(self, h: str) -> None:
        n = self._bg.get(h, 0) - 1
        if n > 0:
            self._bg[h] = n
        else:
            self._bg.pop(h, None)
        self._cond.notify_all()

    def reset(self) -> None:
        """Tests: forget every counter and cooldown (``enabled`` back to off)."""
        with self._cond:
            self._open.clear()
            self._bg.clear()
            self._cool_until.clear()
            self._span.clear()
            self.enabled = False
            self.local_gpu_qos = False
            self._cond.notify_all()


GATE = LLMGate()


def safe_enter(host: str, gate: LLMGate | None = None) -> int:
    """``gate.fg_enter`` that can never raise into the caller's request (a broken counter is logged, the call goes
    on uncounted)."""
    try:
        return (gate or GATE).fg_enter(host)
    except Exception:  # noqa: BLE001
        log.exception("llm_gate: fg_enter failed")
        return 0


def safe_exit(token: int | None, gate: LLMGate | None = None) -> None:
    if not token:
        return
    try:
        (gate or GATE).fg_exit(token)
    except Exception:  # noqa: BLE001
        log.exception("llm_gate: fg_exit failed")


class GatedStream:
    """Marks a foreground call on ``host`` from the start of an async stream until its first output event
    (``first_token``, ``tool_call``, ``done``, ``error``), its close (``aclose``), a cancellation while waiting for
    the next item, or the wrapper being dropped; the count's ``fg_ttl_s`` is the last resort. What the flash
    brain's reply looks like from serve."""

    FIRST = frozenset({"first_token", "tool_call", "done", "error"})

    def __init__(self, host: str, gate: LLMGate | None = None):
        self.host, self.gate = host, gate or GATE

    def wrap(self, agen: Any) -> "_Gated":
        return _Gated(agen, self.host, self.gate)


class _Gated:
    def __init__(self, agen: Any, host: str, gate: LLMGate):
        self._agen, self._gate, self._host = agen, gate, host
        self._tok = 0
        self._started = False          # the count is taken when reading starts (a stored, unread stream holds none)

    def _release(self) -> None:
        tok, self._tok = self._tok, 0
        safe_exit(tok, self._gate)

    def __aiter__(self) -> "_Gated":
        return self

    async def __anext__(self) -> Any:
        if not self._started:
            self._started = True
            self._tok = safe_enter(self._host, self._gate)
        try:
            item = await self._agen.__anext__()
        except BaseException:          # end of stream, error or cancellation
            self._release()
            raise
        # first output: a first_token / tool_call / done / error event, or the stream's own end frame (a
        # RespondResult: a reply that ended before any token, e.g. an error)
        if self._tok and (not isinstance(item, dict) or item.get("event") in GatedStream.FIRST):
            self._release()
        return item

    async def aclose(self) -> None:
        self._release()
        close = getattr(self._agen, "aclose", None)
        if close is not None:
            await close()

    def __del__(self) -> None:
        try:
            self._release()
        except Exception:  # noqa: BLE001
            pass
