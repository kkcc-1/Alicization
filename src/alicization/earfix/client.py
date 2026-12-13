"""Client for the earfix worker, used by the brain worker (fix) and the controller (learn).

Imports nothing but the IPC layer, so it works in the main environment, which does not have the reading
libraries. Every failure is reported in the returned dict (``error``) and never raised: the caller then uses the
transcript as heard."""
from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any

from alicization.ipc.uds import WorkerClient


class EarfixClient:
    def __init__(self, path: str):
        self.path = path
        self._c: WorkerClient | None = None
        self._lock = asyncio.Lock()

    async def _client(self, connect_timeout_s: float) -> WorkerClient:
        async with self._lock:
            if self._c is None:
                c = WorkerClient(self.path)
                # few, short retries: a missing worker must not hold the turn
                await asyncio.wait_for(c.connect(retries=2, delay=0.02), timeout=connect_timeout_s)
                self._c = c
            return self._c

    def _drop(self) -> None:
        if self._c is not None:
            try:
                self._c.close()
            except Exception:  # noqa: BLE001 - e.g. the loop that opened it is gone
                pass
            self._c = None

    async def call(self, op: str, timeout_s: float, **fields: Any) -> dict[str, Any]:
        """One request with a hard timeout (connect included). Timeout -> ``{error: "timeout"}`` and the request
        is cancelled on the worker; connection errors -> ``{error: ...}`` and a reconnect next time."""
        t0 = time.monotonic()
        rid = uuid.uuid4().hex
        c = None
        try:
            c = await self._client(timeout_s)
            left = timeout_s - (time.monotonic() - t0)
            if left <= 0:
                raise TimeoutError

            async def run() -> dict[str, Any]:
                last: dict[str, Any] = {}
                async for item in c.request(op, rid=rid, **fields):
                    if isinstance(item, dict):
                        last = item
                return last

            r = await asyncio.wait_for(run(), timeout=left)
            if r.get("error") == "connection closed":
                self._drop()
            return r
        except asyncio.CancelledError:
            # the caller gave up (e.g. a learn cancelled by a new user turn): cancel it on the worker too
            if c is not None:
                try:
                    await asyncio.shield(c.cancel(rid))
                except Exception:  # noqa: BLE001
                    self._drop()
            raise
        except TimeoutError:
            if c is not None:
                try:
                    await c.cancel(rid)
                except Exception:  # noqa: BLE001
                    self._drop()
            return {"error": "timeout", "client_ms": (time.monotonic() - t0) * 1000}
        except Exception as e:  # noqa: BLE001
            self._drop()
            return {"error": f"{type(e).__name__}: {e}", "client_ms": (time.monotonic() - t0) * 1000}

    async def fix(self, timeout_s: float, **fields: Any) -> dict[str, Any]:
        fields.setdefault("deadline_ms", timeout_s * 1000.0 * 0.9)
        r = await self.call("fix", timeout_s, **fields)
        r.setdefault("client_ms", None)
        return r

    def close(self) -> None:
        self._drop()


_CLIENTS: dict[str, EarfixClient] = {}


def client_for(path: str) -> EarfixClient:
    """One client per socket path and event loop user (the brain worker serves many sessions)."""
    c = _CLIENTS.get(path)
    if c is None:
        c = _CLIENTS[path] = EarfixClient(path)
    return c


def reset_clients() -> None:
    """Drop cached clients (tests run several event loops)."""
    for c in _CLIENTS.values():
        c.close()
    _CLIENTS.clear()
