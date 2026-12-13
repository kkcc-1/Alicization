"""Minimal OpenAI-compatible chat client (sync + async) shared by choose and curate.

The API key is read from an environment variable named in the config, never stored or logged. ``post_async`` without
a ``client`` (and without a test ``transport``) uses the event loop's pooled keep-alive client of
``harness.llm.pooled_post``; ``post_sync`` builds a client per call on the shared SSL context."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from alicization.net_utils import httpx_trust_env, shared_ssl_context, strip_forbidden_body_keys


@dataclass
class EndpointConfig:
    base_url: str = "http://127.0.0.1:18864/v1"     # e.g. a local vLLM serving Qwen3.8
    model: str = "qwen38"
    api_key_env: str = ""                           # e.g. DEEPSEEK_API_KEY; empty = no auth header
    timeout_s: float = 2.0
    extra_body: dict = field(default_factory=dict)  # e.g. {"thinking": {"type": "disabled"}} for deepseek-flash

    @classmethod
    def from_mapping(cls, m: dict | None) -> EndpointConfig:
        m = dict(m or {})
        unknown = set(m) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown endpoint keys: {sorted(unknown)}")
        return cls(**m)

    def headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        key = os.environ.get(self.api_key_env, "") if self.api_key_env else ""
        if key:
            h["Authorization"] = f"Bearer {key}"
        return h

    def url(self) -> str:
        return self.base_url.rstrip("/") + "/chat/completions"

    def body(self, messages: list[dict], **kw) -> dict:
        b = {"model": self.model, "messages": messages, **kw}
        b.update(self.extra_body)
        return strip_forbidden_body_keys(b)


class LLMError(RuntimeError):
    pass


def post_sync(cfg: EndpointConfig, body: dict, transport=None) -> dict:
    import httpx
    try:
        te = httpx_trust_env(cfg.url())
        with httpx.Client(timeout=cfg.timeout_s, transport=transport, trust_env=te,
                          verify=shared_ssl_context(te) if transport is None else True) as c:
            r = c.post(cfg.url(), json=body, headers=cfg.headers())
            r.raise_for_status()
            return r.json()
    except Exception as e:
        raise LLMError(f"{type(e).__name__}: {e}") from e


async def post_async(cfg: EndpointConfig, body: dict, transport=None, client=None) -> dict:
    import httpx
    try:
        if client is not None:
            r = await client.post(cfg.url(), json=body, headers=cfg.headers(), timeout=cfg.timeout_s)
        elif transport is None:
            from alicization.harness.llm import pooled_post
            r = await pooled_post(cfg.url(), json=body, headers=cfg.headers(), timeout=cfg.timeout_s)
        else:
            async with httpx.AsyncClient(timeout=cfg.timeout_s, transport=transport,
                                         trust_env=httpx_trust_env(cfg.url())) as c:
                r = await c.post(cfg.url(), json=body, headers=cfg.headers())
        r.raise_for_status()
        return r.json()
    except Exception as e:
        raise LLMError(f"{type(e).__name__}: {e}") from e


def message_text(resp: dict) -> str:
    try:
        return resp["choices"][0]["message"].get("content") or ""
    except Exception:
        return ""
