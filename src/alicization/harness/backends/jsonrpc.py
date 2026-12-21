"""Newline-delimited JSON-RPC 2.0 over a child process's stdin/stdout (the ACP stdio transport).

Pure asyncio. The child is spawned with an explicit argv, an explicit minimal environment, its
own process group (so shutdown can kill grandchildren too) and stderr appended to a log file.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import signal
import time
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

log = logging.getLogger(__name__)

# Variables copied from the parent only when present. Nothing else is inherited: the parent can
# hold API keys (.env is sourced by some launch scripts) and a coding agent must not receive them.
PASSTHROUGH_ENV = ("LANG", "LC_ALL", "LC_CTYPE", "TZ")
DEFAULT_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
MAX_LINE_BYTES = 32 * 1024 * 1024

# JSON-RPC / ACP error codes (schema v1 `ErrorCode`).
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
AUTH_REQUIRED = -32000


# Secret/API-key env variable names forbidden from being injected into subscription-based ACP backends.
_FORBIDDEN_ENV_RE = re.compile(
    r"(?:^|_)(?:(?:API|AI|ACCESS|PRIVATE|SECRET|AUTH|SIGNING|ENCRYPTION)_?KEY|AUTH_?TOKEN|BEARER_?TOKEN|SECRET(?:_?KEY)?|TOKEN|CREDENTIALS?|PASSWORD|PASSWD)(?:$|_)|_KEY$",
    re.IGNORECASE,
)
_FORBIDDEN_ENV_EXACT = frozenset({
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "OPENAI_API_KEY",
    "CODEX_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENROUTER_API_KEY",
    "HF_TOKEN",
    "HF_KEY",
})


def validate_no_secret_env(env: Mapping[str, str] | None) -> None:
    """Refuse configs that pass API keys or secret tokens into background-agent subprocesses."""
    for key in (env or {}):
        if key in _FORBIDDEN_ENV_EXACT or _FORBIDDEN_ENV_RE.search(key):
            raise ValueError(
                f"forbidden secret/API-key environment variable {key!r} in backend env "
                "(background agents must use local subscription logins, never API keys)"
)


def build_child_env(explicit: Mapping[str, str] | None, passthrough: tuple[str, ...] = PASSTHROUGH_ENV,
                    parent: Mapping[str, str] | None = None) -> dict[str, str]:
    """Allowlisted environment: a few locale variables from the parent plus the explicit mapping."""
    parent = os.environ if parent is None else parent
    env = {k: parent[k] for k in passthrough if k in parent}
    env["PATH"] = DEFAULT_PATH
    for k, v in (explicit or {}).items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise TypeError(f"env entries must be str -> str, got {k!r}")
        env[k] = v
    return env


class RpcError(Exception):
    def __init__(self, code: int, message: str, data: Any = None):
        super().__init__(f"{message} (code {code})")
        self.code = code
        self.message = message
        self.data = data


class AgentExited(Exception):
    def __init__(self, returncode: int | None, detail: str = ""):
        super().__init__(detail or f"agent process exited (code {returncode})")
        self.returncode = returncode


RequestHandler = Callable[[str, Any], Awaitable[Any]]
NotificationHandler = Callable[[str, Any], None]
ExitHandler = Callable[[int | None], None]


class JsonRpcProcess:
    def __init__(
        self,
        argv: list[str],
        env: dict[str, str],
        cwd: str | None,
        stderr_log: str,
        on_request: RequestHandler,
        on_notification: NotificationHandler,
        on_exit: ExitHandler | None = None,
        name: str = "agent",
):
        if not argv:
            raise ValueError("argv must not be empty")
        self.argv = list(argv)
        self.env = dict(env)
        self.cwd = cwd
        self.stderr_log = stderr_log
        self.name = name
        self._on_request = on_request
        self._on_notification = on_notification
        self._on_exit = on_exit
        self.proc: asyncio.subprocess.Process | None = None
        self._pending: dict[int, asyncio.Future] = {}
        self._next_id = 0
        self._write_lock = asyncio.Lock()
        self._reader: asyncio.Task | None = None
        self._handlers: set[asyncio.Task] = set()
        self._closed = False
        self.exited = asyncio.Event()
        self.returncode: int | None = None
        self.malformed_lines = 0
        self._stderr_fh = None

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc else None

    async def start(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.stderr_log)), exist_ok=True)
        self._stderr_fh = open(self.stderr_log, "ab", buffering=0)
        self._stderr_fh.write(
            f"\n=== {time.strftime('%Y-%m-%dT%H:%M:%S')} start {self.name}: {self.argv!r} cwd={self.cwd}\n".encode()
)
        try:
            self.proc = await asyncio.create_subprocess_exec(
                *self.argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=self._stderr_fh,
                env=self.env,
                cwd=self.cwd,
                start_new_session=True,  # own process group: close() can kill every descendant
                limit=MAX_LINE_BYTES,
)
        except OSError:
            self._stderr_fh.close()
            raise
        self._reader = asyncio.create_task(self._read_loop(), name=f"acp-read-{self.name}")

    # -- outbound ----------------------------------------------------------------------------

    async def _send(self, message: dict) -> None:
        if self.proc is None or self.proc.stdin is None or self.exited.is_set():
            raise AgentExited(self.returncode, f"{self.name} is not running")
        data = (json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        async with self._write_lock:
            try:
                self.proc.stdin.write(data)
                await self.proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError, RuntimeError) as exc:
                raise AgentExited(self.returncode, f"{self.name} stdin closed: {exc}") from exc

    async def request(self, method: str, params: Any, timeout: float | None = None) -> Any:
        self._next_id += 1
        rid = self._next_id
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        try:
            await self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
            if timeout is None:
                return await fut
            return await asyncio.wait_for(fut, timeout)
        finally:
            self._pending.pop(rid, None)

    async def notify(self, method: str, params: Any) -> None:
        await self._send({"jsonrpc": "2.0", "method": method, "params": params})

    # -- inbound -----------------------------------------------------------------------------

    def _note(self, text: str) -> None:
        if self._stderr_fh and not self._stderr_fh.closed:
            try:
                self._stderr_fh.write(f"[client] {text}\n".encode())
            except OSError:
                pass

    async def _read_loop(self) -> None:
        assert self.proc and self.proc.stdout
        stdout = self.proc.stdout
        try:
            while True:
                try:
                    line = await stdout.readline()
                except ValueError:  # line longer than MAX_LINE_BYTES; the reader dropped it
                    self.malformed_lines += 1
                    self._note("dropped an oversized stdout line")
                    continue
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    self.malformed_lines += 1
                    self._note(f"non-JSON stdout line ignored: {line[:200]!r}")
                    continue
                if not isinstance(msg, dict):
                    self.malformed_lines += 1
                    self._note("non-object JSON-RPC message ignored")
                    continue
                self._dispatch(msg)
        except Exception as exc:  # never let the reader die silently
            self._note(f"reader failed: {exc!r}")
        finally:
            await self._finish()

    def _dispatch(self, msg: dict) -> None:
        method = msg.get("method")
        if isinstance(method, str):
            if "id" in msg and msg["id"] is not None:
                task = asyncio.create_task(self._serve_request(msg["id"], method, msg.get("params")))
                self._handlers.add(task)
                task.add_done_callback(self._handlers.discard)
            else:
                try:
                    # Synchronous on purpose: session/update notifications must be applied in wire
                    # order, before a later prompt response resolves the turn.
                    self._on_notification(method, msg.get("params"))
                except Exception as exc:
                    self._note(f"notification handler failed for {method}: {exc!r}")
            return
        rid = msg.get("id")
        fut = self._pending.get(rid) if isinstance(rid, int) else None
        if fut is None:
            self.malformed_lines += 1
            self._note(f"response to unknown id {rid!r} ignored")
            return
        if fut.done():
            return
        if isinstance(msg.get("error"), dict):
            err = msg["error"]
            fut.set_exception(RpcError(int(err.get("code", INTERNAL_ERROR)) if isinstance(err.get("code"), int)
                                       else INTERNAL_ERROR, str(err.get("message", "error")), err.get("data")))
        elif "result" in msg:
            fut.set_result(msg["result"])
        else:
            self.malformed_lines += 1
            fut.set_exception(RpcError(INVALID_REQUEST, "response without result or error"))

    async def _serve_request(self, rid: Any, method: str, params: Any) -> None:
        try:
            result = await self._on_request(method, params)
            reply = {"jsonrpc": "2.0", "id": rid, "result": result}
        except RpcError as exc:
            reply = {"jsonrpc": "2.0", "id": rid, "error": {"code": exc.code, "message": exc.message}}
        except asyncio.CancelledError:
            return
        except Exception as exc:
            self._note(f"request handler failed for {method}: {exc!r}")
            reply = {"jsonrpc": "2.0", "id": rid, "error": {"code": INTERNAL_ERROR, "message": "internal error"}}
        try:
            await self._send(reply)
        except AgentExited:
            pass

    async def _finish(self) -> None:
        if self.proc is not None:
            try:
                self.returncode = await self.proc.wait()
            except Exception:
                self.returncode = self.proc.returncode
        self.exited.set()
        for fut in list(self._pending.values()):
            if not fut.done():
                fut.set_exception(AgentExited(self.returncode))
        for task in list(self._handlers):
            task.cancel()
        self._note(f"exited with code {self.returncode}")
        if not self._closed and self._on_exit is not None:
            try:
                self._on_exit(self.returncode)
            except Exception as exc:
                self._note(f"exit handler failed: {exc!r}")

    # -- shutdown ----------------------------------------------------------------------------

    def _killpg(self, sig: int) -> bool:
        if self.proc is None:
            return False
        try:
            os.killpg(self.proc.pid, sig)
            return True
        except (ProcessLookupError, PermissionError):
            return False

    async def close(self, grace: float = 2.0) -> None:
        """Close stdin, then SIGTERM and finally SIGKILL the whole process group."""
        self._closed = True
        if self.proc is None:
            return
        if self.proc.stdin is not None and not self.proc.stdin.is_closing():
            try:
                self.proc.stdin.close()
            except Exception:
                pass
        try:
            await asyncio.wait_for(self.exited.wait(), grace / 2)
        except TimeoutError:
            pass
        # Descendants (the agent CLI under its ACP adapter) may outlive the leader: always signal
        # the group, even when the leader already exited.
        if os.name == "nt":
            if self.proc.returncode is None:
                import subprocess
                try:
                    killer = await asyncio.create_subprocess_exec(
                        os.path.join(os.environ["SystemRoot"], "System32", "taskkill.exe"),
                        "/PID", str(self.proc.pid), "/T", "/F", creationflags=subprocess.CREATE_NO_WINDOW,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    await asyncio.wait_for(killer.wait(), grace)
                except (OSError, TimeoutError):
                    self._note("taskkill unavailable")
                if self.proc.returncode is None:
                    try:
                        self.proc.kill()
                    except ProcessLookupError:
                        pass
        elif self._killpg(signal.SIGTERM):
            deadline = time.monotonic() + grace
            while time.monotonic() < deadline and self._killpg(0):
                await asyncio.sleep(0.05)
            self._killpg(signal.SIGKILL)
        try:
            await asyncio.wait_for(self.exited.wait(), grace)
        except TimeoutError:
            self._note("leader did not exit after SIGKILL")
        if self._reader is not None:
            try:
                await asyncio.wait_for(self._reader, grace)
            except (TimeoutError, asyncio.CancelledError):
                self._reader.cancel()
        if self._stderr_fh is not None:
            self._stderr_fh.close()
