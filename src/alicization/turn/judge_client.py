"""Minimal OpenAI-compatible HTTP chat client (sync + async) for local auxiliary judge endpoints.

The API key is read from an environment variable named in the config, never stored or logged.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class EndpointConfig:
    base_url: str = "http://127.0.0.1:19872/v1"
    model: str = "qwen3.8-27b-bf16"
    api_key_env: str = ""
    timeout_s: float = 2.0
    extra_body: dict = field(default_factory=dict)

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
        return b


class LLMError(RuntimeError):
    pass


def post_sync(cfg: EndpointConfig, body: dict, transport=None) -> dict:
    import httpx

    try:
        with httpx.Client(timeout=cfg.timeout_s, transport=transport) as c:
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
        else:
            async with httpx.AsyncClient(timeout=cfg.timeout_s, transport=transport) as c:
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
