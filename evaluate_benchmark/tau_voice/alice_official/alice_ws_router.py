#!/usr/bin/env python3
"""Transparent 1-to-1 WebSocket slot router for multi-instance isolated ALICE stacks.

Routes each incoming client WebSocket connection to an idle, healthy dedicated
backend URL (strictly max 1 active call per backend stack, zero cross-call
contention), relaying every WebSocket frame byte-for-byte unmodified while
preserving query parameters and the Authorization header.
"""

from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import os
import signal
import sys
from http import HTTPStatus
from typing import Dict, List, Optional
from urllib.parse import urlsplit

import httpx
import websockets
from websockets.datastructures import Headers
from websockets.http11 import Response


def _health_url_for(ws_url: str) -> str:
    parts = urlsplit(ws_url)
    scheme = "https" if parts.scheme == "wss" else "http"
    return f"{scheme}://{parts.netloc}/ready"


class SlotRouter:
    def __init__(
        self,
        backends: List[str],
        acquire_timeout_s: float = 45.0,
        *,
        health_check: bool = True,
        teardown_wait_s: float = 5.0,
        expected_api_key: str = "",
    ) -> None:
        if not backends:
            raise ValueError("At least one backend URL is required")
        self.backends = [b.rstrip("/") for b in backends]
        self.health_urls = [_health_url_for(b) for b in self.backends]
        self.acquire_timeout_s = acquire_timeout_s
        self.health_check = health_check
        self.teardown_wait_s = teardown_wait_s
        self.expected_api_key = expected_api_key
        self._busy: Dict[int, str] = {}
        self._cond = asyncio.Condition()
        self._conn_seq = 0
        self._rr_cursor = 0
        self.total_routed = 0
        self.total_errors = 0
        self._http: Optional[httpx.AsyncClient] = None

    def _client(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=httpx.Timeout(2.0), trust_env=False)
        return self._http

    async def aclose(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    async def _probe_backend(self, idx: int) -> tuple[bool, int]:
        """Return (healthy, active_sessions) for backend slot idx."""
        if not self.health_check:
            return True, 0
        try:
            resp = await self._client().get(self.health_urls[idx])
            if resp.status_code != 200:
                return False, -1
            data = resp.json()
            ok = bool(data.get("ok"))
            sessions = int(data.get("sessions", 0))
            return ok, sessions
        except Exception:
            return False, -1

    async def _wait_backend_idle(self, idx: int) -> None:
        if not self.health_check:
            await asyncio.sleep(0.1)
            return
        deadline = asyncio.get_running_loop().time() + self.teardown_wait_s
        while True:
            ok, sessions = await self._probe_backend(idx)
            if not ok or sessions <= 0:
                return
            if asyncio.get_running_loop().time() >= deadline:
                print(
                    f"[router] WARN slot={idx} still reports sessions={sessions} after {self.teardown_wait_s:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
                return
            await asyncio.sleep(0.1)

    async def _pick_free_slot(self, conn_id: str) -> Optional[tuple[int, str]]:
        n = len(self.backends)
        candidates = [
            (self._rr_cursor + offset) % n
            for offset in range(n)
            if ((self._rr_cursor + offset) % n) not in self._busy
        ]
        for idx in candidates:
            ok, sessions = await self._probe_backend(idx)
            if not ok:
                print(
                    f"[router] skipping unhealthy slot={idx} ({self.health_urls[idx]})",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            if sessions > 0:
                continue
            # Slot still free under lock
            if idx not in self._busy:
                self._busy[idx] = conn_id
                self._rr_cursor = (idx + 1) % n
                self.total_routed += 1
                return idx, self.backends[idx]
        return None

    async def acquire(self) -> tuple[int, str, str]:
        deadline = asyncio.get_running_loop().time() + self.acquire_timeout_s
        async with self._cond:
            self._conn_seq += 1
            conn_id = f"c{self._conn_seq}"
            while True:
                picked = await self._pick_free_slot(conn_id)
                if picked is not None:
                    return picked[0], picked[1], conn_id
                rem = deadline - asyncio.get_running_loop().time()
                if rem <= 0:
                    raise TimeoutError(
                        f"No healthy idle GPU backend slot available for >{self.acquire_timeout_s:.0f}s"
                    )
                try:
                    await asyncio.wait_for(self._cond.wait(), timeout=min(rem, 0.5))
                except asyncio.TimeoutError:
                    # Loop back once more so a slot that became idle/healthy right at timeout is checked
                    if asyncio.get_running_loop().time() >= deadline:
                        picked = await self._pick_free_slot(conn_id)
                        if picked is not None:
                            return picked[0], picked[1], conn_id
                        raise TimeoutError(
                            f"No healthy idle GPU backend slot available for >{self.acquire_timeout_s:.0f}s"
                        ) from None

    async def release(self, idx: int, conn_id: str) -> None:
        async with self._cond:
            if self._busy.get(idx) == conn_id:
                del self._busy[idx]
                self._cond.notify_all()

    def health_payload(self) -> bytes:
        busy_slots = sorted(self._busy.keys())
        free_slots = [i for i in range(len(self.backends)) if i not in self._busy]
        body = {
            "ok": True,
            "slots": len(self.backends),
            "busy": busy_slots,
            "free": free_slots,
            "total_routed": self.total_routed,
            "total_errors": self.total_errors,
        }
        return json.dumps(body).encode("utf-8")

    async def process_request(self, _connection, request) -> Optional[Response]:
        path = request.path.split("?", 1)[0]
        if path == "/health":
            return Response(
                int(HTTPStatus.OK),
                "OK",
                Headers({"Content-Type": "application/json"}),
                self.health_payload(),
            )
        return None

    async def handle_client(self, client_ws) -> None:
        req = client_ws.request
        raw_path = req.path if req is not None else "/v1/realtime"
        query = ""
        if "?" in raw_path:
            _, query = raw_path.split("?", 1)

        headers: Dict[str, str] = {}
        auth = ""
        if req is not None:
            auth = req.headers.get("Authorization") or ""
            if auth:
                headers["Authorization"] = auth

        if not self.expected_api_key:
            self.total_errors += 1
            await client_ws.close(code=4401, reason="Unauthorized")
            return
        parts = auth.split(None, 1)
        token = parts[1].strip() if len(parts) == 2 and parts[0].lower() == "bearer" else ""
        if not token or not hmac.compare_digest(
            token.encode("utf-8"), self.expected_api_key.encode("utf-8")
        ):
            self.total_errors += 1
            await client_ws.close(code=4401, reason="Unauthorized")
            return

        try:
            idx, base_url, conn_id = await self.acquire()
        except TimeoutError as exc:
            self.total_errors += 1
            print(f"[router] reject: {exc}", file=sys.stderr, flush=True)
            await client_ws.close(code=1013, reason="No healthy idle GPU slot")
            return

        target_url = f"{base_url}?{query}" if query else base_url
        print(
            f"[router] {conn_id} -> slot={idx} ({base_url}) busy={len(self._busy)}/{len(self.backends)}",
            flush=True,
        )
        try:
            async with websockets.connect(
                target_url,
                additional_headers=headers or None,
                proxy=None,
                max_size=8 * 1024 * 1024,
                open_timeout=20.0,
                ping_interval=None,
            ) as upstream_ws:
                c2u = asyncio.create_task(self._pipe(client_ws, upstream_ws))
                u2c = asyncio.create_task(self._pipe(upstream_ws, client_ws))
                done, pending = await asyncio.wait(
                    {c2u, u2c}, return_when=asyncio.FIRST_COMPLETED
                )
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
                for task in done:
                    exc = task.exception()
                    if exc is not None and not isinstance(
                        exc, websockets.exceptions.ConnectionClosed
                    ):
                        raise exc
        except Exception as exc:
            self.total_errors += 1
            print(
                f"[router] {conn_id} slot={idx} relay error: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            try:
                await client_ws.close(code=1011, reason="Upstream error")
            except Exception:
                pass
        finally:
            await self._wait_backend_idle(idx)
            await self.release(idx, conn_id)
            print(
                f"[router] {conn_id} released slot={idx} busy={len(self._busy)}/{len(self.backends)}",
                flush=True,
            )

    @staticmethod
    async def _pipe(src, dst) -> None:
        try:
            async for msg in src:
                await dst.send(msg)
        except websockets.exceptions.ConnectionClosed as exc:
            code = exc.rcvd.code if exc.rcvd is not None else 1000
            reason = exc.rcvd.reason if exc.rcvd is not None else ""
            if code in (1005, 1006, 1015):
                code = 1000
            try:
                await dst.close(code=code, reason=reason)
            except Exception:
                pass


async def _serve(
    host: str,
    port: int,
    backends: List[str],
    acquire_timeout: float,
    health_check: bool,
    expected_api_key: str = "",
) -> None:
    router = SlotRouter(
        backends,
        acquire_timeout_s=acquire_timeout,
        health_check=health_check,
        expected_api_key=expected_api_key,
    )
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop_event.set)

    try:
        async with websockets.serve(
            router.handle_client,
            host,
            port,
            process_request=router.process_request,
            max_size=8 * 1024 * 1024,
            ping_interval=None,
        ):
            print(
                f"[router] listening on ws://{host}:{port}/v1/realtime -> {len(backends)} dedicated GPU slots (health_check={health_check})",
                flush=True,
            )
            await stop_event.wait()
    finally:
        await router.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description="1-to-1 WebSocket slot router for ALICE")
    parser.add_argument("--host", choices=["127.0.0.1"], default="127.0.0.1")
    parser.add_argument("--port", type=int, default=19800)
    parser.add_argument("--acquire-timeout", type=float, default=45.0)
    parser.add_argument("--no-health-check", action="store_true")
    parser.add_argument(
        "--api-key-env",
        default="ALICE_API_KEY",
        help="Environment variable holding the expected Bearer token (fail-closed pre-slot gate)",
    )
    parser.add_argument("--backends", nargs="+", required=True)
    args = parser.parse_args()
    for url in args.backends:
        target = urlsplit(url)
        if (target.scheme != "ws" or target.hostname != "127.0.0.1" or target.username is not None
                or target.query or target.fragment or target.path != "/v1/realtime"):
            parser.error("Use a local ws://127.0.0.1:PORT/v1/realtime backend")
    expected_api_key = os.environ.get(args.api_key_env, "").strip() if args.api_key_env else ""
    if not expected_api_key:
        parser.error("Set the router Bearer token in the configured environment variable")
    asyncio.run(
        _serve(
            args.host,
            args.port,
            args.backends,
            args.acquire_timeout,
            health_check=not args.no_health_check,
            expected_api_key=expected_api_key,
        )
    )


if __name__ == "__main__":
    main()
