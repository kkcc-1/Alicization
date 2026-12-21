"""Small networking helpers shared across loopback workers and judge clients."""

from __future__ import annotations

import functools
import os
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

if TYPE_CHECKING:  # pragma: no cover
    import ssl

# The embedded desktop host supplies its credential in memory. Subprocesses must not inherit it.
desktop_deepseek_key: ContextVar[str | None] = ContextVar("desktop_deepseek_key", default=None)


def provider_key(name: str) -> str | None:
    if name == "DEEPSEEK_API_KEY" and (key := desktop_deepseek_key.get()):
        return key
    return os.environ.get(name)


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

# Workspace rule: never send these top-level fields to OpenAI or OpenAI-compatible APIs (not even empty).
FORBIDDEN_OPENAI_TOP_LEVEL_KEYS = ("safety_identifier", "user", "conversation", "metadata")


def is_loopback_url(url: str | None) -> bool:
    """True when ``url`` targets a local loopback host (127.0.0.1 / localhost / ::1)."""
    s = (url or "").strip()
    if not s:
        return False
    if "://" not in s:
        s = "//" + s
    try:
        host = (urlsplit(s).hostname or "").lower()
    except ValueError:
        return False
    return host in _LOOPBACK_HOSTS


def httpx_trust_env(url: str | None) -> bool:
    """Disable proxy/environment inspection for loopback URLs while preserving it for external cloud endpoints."""
    return not is_loopback_url(url)


def shared_ssl_context(trust_env: bool = True) -> ssl.SSLContext:
    """The process-wide ``httpx.create_ssl_context(trust_env=trust_env)``, built once per ``trust_env`` value.

    Pass it as ``verify=`` when constructing an ``httpx.Client`` / ``AsyncClient``: without it every construction
    loads the CA bundle into a new ``SSLContext`` (about 6 ms of GIL-held CPU, also for plain-http URLs); with it the
    construction takes about 0.02 ms. Verification is unchanged: this is exactly the context httpx would build for
    ``verify=True`` with the same ``trust_env`` (``SSL_CERT_FILE`` / ``SSL_CERT_DIR`` when trusted, else certifi).

    It is shared across threads (event-loop clients and blocking clients in worker threads), so its ALPN list is set
    once, to ``["http/1.1"]``, before it is handed out and can never be set again (see ``_http11_context_class``):
    only for HTTP/1.1 clients (httpx's default), and do not otherwise mutate it."""
    return _ssl_context(bool(trust_env))


HTTP11_ALPN = ("http/1.1",)


@functools.lru_cache(maxsize=2)
def _ssl_context(trust_env: bool) -> ssl.SSLContext:
    import httpx
    ctx = httpx.create_ssl_context(trust_env=trust_env)
    ctx.set_alpn_protocols(list(HTTP11_ALPN))   # the one real (C-level) set, while no other thread can see ctx
    ctx.__class__ = _http11_context_class()     # same object layout; from here on set_alpn_protocols is guarded
    return ctx


@functools.lru_cache(maxsize=1)
def _http11_context_class() -> type[ssl.SSLContext]:
    import ssl

    class Http11SSLContext(ssl.SSLContext):
        """An ``SSLContext`` whose ALPN list was fixed to ``["http/1.1"]`` before it was shared.

        httpcore calls ``ssl_context.set_alpn_protocols(["http/1.1"])`` on the client's context for every TLS
        connection it opens. OpenSSL's ``SSL_CTX_set_alpn_protos`` frees the context's ALPN buffer and allocates a new
        one even when the value is unchanged, while ``SSL_new`` in another thread (``wrap_bio`` / ``wrap_socket``, GIL
        released) copies that buffer: on a context shared across threads that is a use-after-free, seen as a corrupt
        ALPN extension in the ClientHello. Here the list already set is a no-op that never reaches OpenSSL, and any
        other list is an error (this context is HTTP/1.1 only)."""

        __slots__ = ()

        def set_alpn_protocols(self, alpn_protocols: Any) -> None:
            if tuple(alpn_protocols) != HTTP11_ALPN:
                raise ValueError("the shared SSL context is HTTP/1.1 only: its ALPN list cannot be changed")

    return Http11SSLContext


def strip_forbidden_body_keys(body: dict[str, Any]) -> dict[str, Any]:
    """Drop ``FORBIDDEN_OPENAI_TOP_LEVEL_KEYS`` from a request body in place (a config typo in ``extra_body`` must not
    send them); returns ``body``. Bodies without them are left untouched (same keys, same order)."""
    for k in FORBIDDEN_OPENAI_TOP_LEVEL_KEYS:
        body.pop(k, None)
    return body
