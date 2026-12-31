"""Small non-streaming OpenAI-compatible chat client for utility calls (memory consolidation, extraction, judges).

Not for the reply path: the reply model streams through a brain worker. This client sends one request and
returns the whole answer. It is the one utility-LLM client of the harness: memory consolidation uses
``ChatClient``; the web-search fact extraction uses ``PromptChat`` (the same client behind
``brain.delegate.ark_chat``'s call signature).

Config (``LLMConfig`` / ``LLMConfig.from_dict``; the key itself is never part of the config):

  base_url     API root (``https://api.deepseek.com``) or the full ``.../chat/completions`` URL
  model        model id
  api_key_env  NAME of the environment variable holding the key ("" = no Authorization header, e.g. local vLLM)
  extra_body   merged into the request body (e.g. ``{"thinking": {"type": "disabled"}}``)
  timeout_s    whole-request timeout
  temperature, max_tokens, json_mode (``response_format: json_object``)

Presets (``PRESETS``; ``LLMConfig.from_dict({"preset": "deepseek-flash", ...overrides})``):

  deepseek-flash   https://api.deepseek.com, deepseek-flash, DEEPSEEK_API_KEY, thinking disabled
                   (alias of the newest Flash: DeepSeek-V4.1-Flash-1017 since 2026-10-17; the one to use)
  deepseek-pro     https://api.deepseek.com, deepseek-v4-pro, DEEPSEEK_API_KEY, thinking disabled
                   (DeepSeek-V4-Pro, previous generation; comparison only)
  vllm-local       http://127.0.0.1:18882/v1, model must be set to the served name, no key

Connections: ``achat`` posts through a keep-alive ``httpx.AsyncClient`` shared per (running event loop,
scheme://host:port, trust_env) (``pooled_post``; ``aclose_pooled_clients()`` closes the current loop's clients at
shutdown), so calls after the first skip the TCP+TLS handshake and no SSL context is built on the event loop. ``chat``
(also used from daemon threads) keeps a client per call, built on the shared SSL context
(``net_utils.shared_ssl_context``). A ``transport`` (tests) keeps the old per-call client on both paths. Request bodies
and headers are unchanged: the pooled clients keep no cookies, and ``LLMConfig.body`` drops ``safety_identifier`` /
``user`` / ``conversation`` / ``metadata``.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import http.cookiejar
import json
import os
import re
import threading
import time
import weakref
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import httpx

from alicization.harness.llm_gate import host_of, safe_enter, safe_exit
from alicization.net_utils import httpx_trust_env, shared_ssl_context, strip_forbidden_body_keys

THINKING_OFF = {"thinking": {"type": "disabled"}}

PRESETS: dict[str, dict[str, Any]] = {
    "deepseek-flash": {"base_url": "https://api.deepseek.com", "model": "deepseek-flash",
                       "api_key_env": "DEEPSEEK_API_KEY", "extra_body": THINKING_OFF},
    "deepseek-pro": {"base_url": "https://api.deepseek.com", "model": "deepseek-v4-pro",
                     "api_key_env": "DEEPSEEK_API_KEY", "extra_body": THINKING_OFF},
    "vllm-local": {"base_url": "http://127.0.0.1:18882/v1", "model": "", "api_key_env": ""},
}


class LLMError(RuntimeError):
    pass


class LLMStreamError(LLMError):
    """``astream``: the connection failed or the stream broke off. The same request may still be answered when it
    is asked in one piece (``achat``); an HTTP error status or a timeout is a plain ``LLMError``."""


@dataclass
class LLMConfig:
    base_url: str
    model: str
    api_key_env: str = ""
    extra_body: dict[str, Any] = field(default_factory=dict)
    timeout_s: float = 60.0
    temperature: float = 0.0
    max_tokens: int = 2048
    json_mode: bool = False

    @classmethod
    def from_dict(cls, d: dict[str, Any] | str) -> "LLMConfig":
        if isinstance(d, str):
            d = {"preset": d}
        d = dict(d)
        base = dict(PRESETS[d.pop("preset")]) if d.get("preset") else {}
        if "api_key" in d:
            raise ValueError("put the key in an environment variable and pass its name as api_key_env")
        base.update(d)
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(base) - known
        if unknown:
            raise ValueError(f"unknown LLM config keys: {sorted(unknown)}")
        return cls(**base)

    @property
    def url(self) -> str:
        u = self.base_url.rstrip("/")
        return u if u.endswith("/chat/completions") else u + "/chat/completions"

    def headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key_env:
            key = os.environ.get(self.api_key_env)
            if not key:
                raise LLMError(f"environment variable {self.api_key_env} is not set")
            h["Authorization"] = f"Bearer {key}"
        return h

    def body(self, messages: list[dict[str, Any]], **over: Any) -> dict[str, Any]:
        b: dict[str, Any] = {"model": self.model, "messages": messages, "stream": False,
                             "temperature": over.pop("temperature", self.temperature),
                             "max_tokens": over.pop("max_tokens", self.max_tokens)}
        if over.pop("json_mode", self.json_mode):
            b["response_format"] = {"type": "json_object"}
        b.update(self.extra_body or {})
        b.update(over)
        return strip_forbidden_body_keys(b)


@dataclass
class ChatResult:
    text: str
    latency_ms: float
    usage: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None
    model: str = ""

    def json(self) -> Any:
        return parse_json(self.text)


def parse_json(text: str) -> Any:
    """Parse a JSON answer, tolerating a ```json fence or prose around one object."""
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        i, j = t.find("{"), t.rfind("}")
        if i >= 0 and j > i:
            return json.loads(t[i:j + 1])
        raise


def _result(cfg: LLMConfig, resp: httpx.Response, t0: float) -> ChatResult:
    if resp.status_code >= 400:
        # The body may echo the request; keep only the status and a short error string.
        raise LLMError(f"{cfg.model}: HTTP {resp.status_code}: {resp.text[:200]}")
    data = resp.json()
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    return ChatResult(text=msg.get("content") or "", latency_ms=(time.perf_counter() - t0) * 1000,
                      usage=data.get("usage") or {}, finish_reason=choice.get("finish_reason"),
                      model=data.get("model") or cfg.model)


# ------------------------------------------------------------------ pooled keep-alive clients (achat, earfix)
POOL_LIMITS = httpx.Limits(max_keepalive_connections=8, keepalive_expiry=20)
# Transport errors raised before the response status line. A request that failed with one of them is sent once more
# only when the failed attempt went out on a reused (kept-alive) connection, i.e. it opened no new connection: such a
# connection may have been closed by the server while it sat idle, which a per-call client never ran into. A failure
# on a new connection (DNS, connect, TLS, a reset after the request was sent) is raised as before, never resent; so is
# a timeout. ConnectError can only come from a new connection with httpcore; it is listed for transports without one.
RETRY_ERRORS = (httpx.RemoteProtocolError, httpx.ConnectError, httpx.ReadError, httpx.WriteError)
# httpcore trace events (``extensions={"trace": ...}``) emitted when a request opens a new connection.
_CONNECT_EVENTS = (".connect_tcp.started", ".connect_unix_socket.started")
_DEFAULT_PORTS = {"http": 80, "https": 443}

_pool: dict[tuple[int, str, bool], tuple[Any, httpx.AsyncClient]] = {}
_pool_lock = threading.Lock()
_sync_pool: dict[tuple[str, bool], httpx.Client] = {}
_sync_pool_lock = threading.Lock()
_REAL_HTTPX_CLIENT = httpx.Client


def _origin(url: str) -> str:
    try:
        u = urlsplit(url)
        port = u.port
    except ValueError as e:   # e.g. a non-numeric port: the same exception type a per-call client raised
        raise httpx.InvalidURL(f"invalid URL: {e}") from e
    scheme = (u.scheme or "").lower()
    return f"{scheme}://{(u.hostname or '').lower()}:{port or _DEFAULT_PORTS.get(scheme, 0)}"


def _loop_ref(loop: asyncio.AbstractEventLoop) -> Any:
    try:
        return weakref.ref(loop)
    except TypeError:  # pragma: no cover - a loop type without weakref support: hold it (one per process anyway)
        return lambda: loop


def _alive(ref: Any) -> asyncio.AbstractEventLoop | None:
    loop = ref()
    return None if loop is None or loop.is_closed() else loop


def _drop_dead_locked() -> None:
    """Drop the entries of closed (or collected) loops; ``_pool_lock`` held. Such a client can no longer be closed,
    only released: its sockets are closed when it is collected."""
    for k in [k for k, (ref, _) in _pool.items() if _alive(ref) is None]:
        del _pool[k]


def _no_cookie_jar() -> http.cookiejar.CookieJar:
    """A jar that never stores a cookie: a per-call client never sent one back, so a pooled one must not either."""
    return http.cookiejar.CookieJar(policy=http.cookiejar.DefaultCookiePolicy(allowed_domains=[]))


def pooled_async_client(url: str) -> httpx.AsyncClient:
    """The keep-alive ``AsyncClient`` of the running event loop for ``url``'s scheme://host:port and trust_env
    (``net_utils.httpx_trust_env``: loopback URLs ignore proxy variables, as before). Created lazily; an AsyncClient
    must never cross event loops, so each loop gets its own, and entries of closed loops are dropped on every call.

    Code that runs its own event loops (``asyncio.run`` per item, ``new_event_loop``) should ``await
    aclose_pooled_clients()`` at the end of each loop's work: until then that loop's client keeps up to
    ``POOL_LIMITS.max_keepalive_connections`` idle sockets open per origin."""
    loop = asyncio.get_running_loop()
    trust_env = httpx_trust_env(url)
    key = (id(loop), _origin(url), trust_env)
    verify = shared_ssl_context(trust_env)    # built once per process (~6 ms the first time), outside the lock
    with _pool_lock:
        _drop_dead_locked()
        ent = _pool.get(key)
        if ent is not None and ent[0]() is loop and not ent[1].is_closed:
            return ent[1]
        client = httpx.AsyncClient(verify=verify, trust_env=trust_env, limits=POOL_LIMITS, cookies=_no_cookie_jar())
        _pool[key] = (_loop_ref(loop), client)
        return client


async def pooled_post(url: str, *, headers: dict[str, str], json: Any, timeout: float) -> httpx.Response:
    """POST ``json`` on the loop's pooled client and read the whole response (like ``client.post``). ``timeout`` is
    ``httpx.Timeout(timeout)`` for this request, the same as a client built with ``timeout=``. A request that fails
    before the response status line with one of ``RETRY_ERRORS`` on a reused kept-alive connection (it opened no new
    connection) is resent exactly once; any other failure is raised as is."""
    client = pooled_async_client(url)
    opened: list[str] = []

    async def trace(event: str, info: dict[str, Any]) -> None:
        if event.endswith(_CONNECT_EVENTS):
            opened.append(event)

    request = client.build_request("POST", url, headers=headers, json=json, timeout=httpx.Timeout(timeout),
                                   extensions={"trace": trace})
    for attempt in (1, 2):
        opened.clear()
        try:
            response = await client.send(request, stream=True)
        except RETRY_ERRORS:
            if attempt == 2 or opened:
                raise
            continue
        try:
            await response.aread()
        except BaseException:
            await response.aclose()
            raise
        return response
    raise AssertionError("unreachable")  # pragma: no cover


async def aclose_pooled_clients() -> int:
    """Close the pooled clients of the running event loop (app shutdown, or the end of a loop that eval code runs
    itself) and drop those of closed loops. Returns the number closed. Clients of other live loops are left alone (they
    can only be closed from their own loop)."""
    loop = asyncio.get_running_loop()
    with _pool_lock:
        _drop_dead_locked()
        clients = [_pool.pop(k)[1] for k in [k for k, (ref, _) in _pool.items() if ref() is loop]]
    for c in clients:
        with contextlib.suppress(Exception):   # shutdown: a failing close must not stop the others
            await c.aclose()
    return len(clients)


def pooled_sync_client(url: str) -> httpx.Client:
    """Thread-safe keep-alive ``httpx.Client`` shared per (scheme://host:port, trust_env) for sync ``ChatClient.chat``
    calls (memory consolidation, selfcheck, dream, web fact extraction). Uses shared SSL context and no cookies."""
    trust_env = httpx_trust_env(url)
    key = (_origin(url), trust_env)
    verify = shared_ssl_context(trust_env)
    with _sync_pool_lock:
        c = _sync_pool.get(key)
        if c is not None and not c.is_closed:
            return c
        c = httpx.Client(verify=verify, trust_env=trust_env, limits=POOL_LIMITS, cookies=_no_cookie_jar())
        _sync_pool[key] = c
        return c


def pooled_sync_post(url: str, *, headers: dict[str, str], json: Any, timeout: float) -> httpx.Response:
    """Synchronous twin of ``pooled_post``: reuses a keep-alive ``httpx.Client`` and resends at most once ONLY when
    a ``RETRY_ERRORS`` exception occurs before the response status line on a reused kept-alive connection."""
    client = pooled_sync_client(url)
    opened: list[str] = []

    def trace(event: str, info: dict[str, Any]) -> None:
        if event.endswith(_CONNECT_EVENTS):
            opened.append(event)

    request = client.build_request("POST", url, headers=headers, json=json, timeout=httpx.Timeout(timeout),
                                   extensions={"trace": trace})
    for attempt in (1, 2):
        opened.clear()
        try:
            response = client.send(request, stream=True)
        except RETRY_ERRORS:
            if attempt == 2 or opened:
                raise
            continue
        try:
            response.read()
        except BaseException:
            response.close()
            raise
        return response
    raise AssertionError("unreachable")  # pragma: no cover


def close_pooled_sync_clients() -> int:
    """Close all pooled synchronous HTTP clients (app shutdown / process exit)."""
    with _sync_pool_lock:
        clients = list(_sync_pool.values())
        _sync_pool.clear()
    for c in clients:
        with contextlib.suppress(Exception):
            c.close()
    return len(clients)


atexit.register(close_pooled_sync_clients)


class ChatClient:
    """``chat(messages)`` (blocking) and ``achat(messages)`` (asyncio). One instance per config; reusable.
    ``timeout_s=`` on a call overrides the configured whole-request timeout for that call. ``transport`` (an
    ``httpx`` transport) is for tests."""

    def __init__(self, cfg: LLMConfig | dict[str, Any] | str, transport: Any = None, *, background: bool = False):
        self.cfg = cfg if isinstance(cfg, LLMConfig) else LLMConfig.from_dict(cfg)
        self._transport = transport
        # Foreground calls are counted per API host (harness/llm_gate.py) so that background ones (memory
        # consolidation, ``background=True``: the caller does its own gating) can yield to them. Counting changes
        # no request and never waits.
        self.background = background
        self.host = host_of(self.cfg.url)

    def _kw(self, timeout_s: float | None) -> dict[str, Any]:
        trust_env = httpx_trust_env(self.cfg.url)
        kw: dict[str, Any] = {
            "timeout": timeout_s or self.cfg.timeout_s,
            "trust_env": trust_env,
        }
        if self._transport is not None:
            kw["transport"] = self._transport
        else:
            kw["verify"] = shared_ssl_context(trust_env)
        return kw

    def chat(self, messages: list[dict[str, Any]], timeout_s: float | None = None, **over: Any) -> ChatResult:
        t0 = time.perf_counter()
        tok = 0 if self.background else safe_enter(self.host)
        try:
            if self._transport is not None or httpx.Client is not _REAL_HTTPX_CLIENT:
                with httpx.Client(**self._kw(timeout_s)) as c:
                    resp = c.post(self.cfg.url, headers=self.cfg.headers(), json=self.cfg.body(messages, **over))
            else:
                try:
                    resp = pooled_sync_post(self.cfg.url, headers=self.cfg.headers(),
                                            json=self.cfg.body(messages, **over),
                                            timeout=timeout_s or self.cfg.timeout_s)
                except RuntimeError as e:   # e.g. pool closed during shutdown
                    raise LLMError(f"{self.cfg.model}: {type(e).__name__}") from e
        except httpx.HTTPError as e:
            raise LLMError(f"{self.cfg.model}: {type(e).__name__}") from e
        finally:
            safe_exit(tok)
        return _result(self.cfg, resp, t0)

    async def achat(self, messages: list[dict[str, Any]], timeout_s: float | None = None, **over: Any) -> ChatResult:
        t0 = time.perf_counter()
        tok = 0 if self.background else safe_enter(self.host)
        try:
            if self._transport is not None:
                async with httpx.AsyncClient(**self._kw(timeout_s)) as c:
                    resp = await c.post(self.cfg.url, headers=self.cfg.headers(), json=self.cfg.body(messages, **over))
            else:
                try:
                    resp = await pooled_post(self.cfg.url, headers=self.cfg.headers(),
                                             json=self.cfg.body(messages, **over),
                                             timeout=timeout_s or self.cfg.timeout_s)
                except RuntimeError as e:   # e.g. the pool was closed under this call (shutdown): an LLMError too
                    raise LLMError(f"{self.cfg.model}: {type(e).__name__}") from e
        except httpx.HTTPError as e:
            raise LLMError(f"{self.cfg.model}: {type(e).__name__}") from e
        finally:
            safe_exit(tok)
        return _result(self.cfg, resp, t0)

    async def astream(self, messages: list[dict[str, Any]], timeout_s: float | None = None, *,
                      on_text: Any = None, **over: Any) -> ChatResult:
        """``achat`` with the answer read while it is written (``stream: true``, server-sent events):
        ``on_text(piece)`` is called with every piece of text as it arrives, and the result is the whole answer.
        ``timeout_s`` (else the configured timeout) is for the whole answer, as with ``achat``. An endpoint that
        answers in one piece all the same is read as that answer. Raises ``LLMError`` like ``achat`` for an error
        status and for a timeout, and ``LLMStreamError`` when the connection fails or the stream ends before the
        model said it was done. Nothing is sent a second time here."""
        t0 = time.perf_counter()
        total = timeout_s or self.cfg.timeout_s
        body = self.cfg.body(messages, stream=True, **over)
        tok = 0 if self.background else safe_enter(self.host)
        own = httpx.AsyncClient(**self._kw(timeout_s)) if self._transport is not None else None
        try:
            async with asyncio.timeout(total):
                client = own if own is not None else pooled_async_client(self.cfg.url)
                req = client.build_request("POST", self.cfg.url, headers=self.cfg.headers(), json=body,
                                           timeout=httpx.Timeout(total))
                resp = await client.send(req, stream=True)
                try:
                    if resp.status_code >= 400 or "text/event-stream" not in resp.headers.get("content-type", ""):
                        await resp.aread()
                        return _result(self.cfg, resp, t0)
                    parts: list[str] = []
                    finish, usage, model, done = None, {}, self.cfg.model, False
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            done = True
                            break
                        try:
                            d = json.loads(data)
                        except ValueError:
                            continue
                        if not isinstance(d, dict):
                            continue
                        choice = (d.get("choices") or [{}])[0] or {}
                        piece = (choice.get("delta") or {}).get("content")
                        if isinstance(piece, str) and piece:
                            parts.append(piece)
                            if on_text is not None:
                                on_text(piece)
                        finish = choice.get("finish_reason") or finish
                        usage = d.get("usage") or usage
                        model = d.get("model") or model
                    if not done and finish is None:
                        raise LLMStreamError(f"{self.cfg.model}: the stream ended early")
                    return ChatResult(text="".join(parts), latency_ms=(time.perf_counter() - t0) * 1000, usage=usage,
                                      finish_reason=finish, model=model)
                finally:
                    await resp.aclose()
        except LLMError:
            raise
        except TimeoutError as e:
            raise LLMError(f"{self.cfg.model}: no whole answer within {total:g} s") from e
        except httpx.TimeoutException as e:
            raise LLMError(f"{self.cfg.model}: {type(e).__name__}") from e
        except (httpx.HTTPError, RuntimeError) as e:      # (RuntimeError: the pool was closed under this call)
            raise LLMStreamError(f"{self.cfg.model}: {type(e).__name__}") from e
        finally:
            safe_exit(tok)
            if own is not None:
                await own.aclose()


class PromptChat:
    """``ChatClient`` with ``brain.delegate.ark_chat``'s signature, ``(prompt, max_tokens=200, timeout=20) ->
    {"text", "usage"}``: what ``web_lookup(..., chat=...)`` calls for the web-search fact extraction.

    Config (``controller.harness.web_search.llm``): any ``LLMConfig`` mapping or preset name, e.g.
    ``{preset: deepseek-flash}`` or ``{base_url, model, api_key_env, extra_body, temperature, timeout_s}``.
    Errors are ``LLMError`` (HTTP status and a short body, or the transport error's type): never the key."""

    def __init__(self, cfg: LLMConfig | dict[str, Any] | str, transport: Any = None):
        self.client = ChatClient(cfg, transport=transport)

    @property
    def model(self) -> str:
        return self.client.cfg.model

    def __call__(self, prompt: str, max_tokens: int = 200, timeout: float | None = None) -> dict[str, Any]:
        r = self.client.chat([{"role": "user", "content": prompt}], timeout_s=timeout, max_tokens=max_tokens)
        return {"text": r.text.strip(), "usage": r.usage}


def main() -> None:  # python -m alicization.harness.llm PRESET "prompt"
    import sys
    r = ChatClient(sys.argv[1]).chat([{"role": "user", "content": sys.argv[2]}])
    print(r.text)
    print(f"[{r.model}] {r.latency_ms:.0f} ms {r.usage}", file=sys.stderr)


if __name__ == "__main__":
    main()
