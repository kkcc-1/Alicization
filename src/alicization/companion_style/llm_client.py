"""Unified OpenAI-compatible LLM client with strict field hygiene, retries, and spend ceiling.

- Omits optional tracking fields (``safety_identifier``, ``user``, ``conversation``, ``metadata``).
- Tracks estimated API spend and enforces a configurable ceiling.
- Supports local vLLM, OpenAI-compatible proxy endpoints, and native DeepSeek API.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

FORBIDDEN_TOP_LEVEL_FIELDS = frozenset({"safety_identifier", "user", "conversation", "metadata"})


def load_dotenv_file(path: str | None = None) -> dict[str, str]:
    if path is None:
        ws = os.environ.get("WORKSPACE", "")
        path = os.path.join(ws, ".env") if ws else ".env"
    env: dict[str, str] = {}
    if not os.path.exists(path):
        return env
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def resolve_env(key: str, default: str = "") -> str:
    val = os.environ.get(key)
    if val:
        return val
    return load_dotenv_file().get(key, default)


@dataclass
class EndpointSpec:
    name: str
    base_url: str
    api_key: str
    model: str
    is_paid: bool = False
    usd_per_1m_in: float = 0.0
    usd_per_1m_out: float = 0.0
    extra_body: dict[str, Any] = field(default_factory=dict)
    omit_temperature: bool = False


@dataclass
class ChatResult:
    text: str
    reasoning: str
    model_requested: str
    model_returned: str
    prompt_tokens: int
    completion_tokens: int
    elapsed_ms: float
    estimated_usd: float
    endpoint_name: str


class BudgetExceededError(RuntimeError):
    """Raised before issuing a paid API call that would breach the configured USD ceiling."""


class SpendTracker:
    def __init__(self, max_paid_usd: float = 5.0):
        self.max_paid_usd = float(max_paid_usd)
        self._lock = threading.Lock()
        self.paid_usd: float = 0.0
        self.search_queries: int = 0
        self.calls: int = 0
        self.by_endpoint: dict[str, dict[str, Any]] = {}

    def check_can_spend(self, additional_usd: float = 0.0) -> None:
        with self._lock:
            if self.paid_usd + additional_usd > self.max_paid_usd:
                raise BudgetExceededError(
                    f"Paid API spend would reach ${self.paid_usd + additional_usd:.4f}, "
                    f"exceeding hard cap ${self.max_paid_usd:.2f}"
)

    def record_call(
        self,
        endpoint: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        usd: float,
        elapsed_ms: float,
) -> None:
        with self._lock:
            self.calls += 1
            self.paid_usd += usd
            st = self.by_endpoint.setdefault(
                f"{endpoint}:{model}",
                {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "paid_usd": 0.0, "total_ms": 0.0},
)
            st["calls"] += 1
            st["prompt_tokens"] += prompt_tokens
            st["completion_tokens"] += completion_tokens
            st["paid_usd"] += usd
            st["total_ms"] += elapsed_ms

    def record_search(self, count: int = 1, usd_per_1k: float = 0.75) -> None:
        cost = (count / 1000.0) * usd_per_1k
        self.check_can_spend(cost)
        with self._lock:
            self.search_queries += count
            self.paid_usd += cost

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "total_calls": self.calls,
                "search_queries": self.search_queries,
                "paid_usd": round(self.paid_usd, 6),
                "max_paid_usd": self.max_paid_usd,
                "by_endpoint": dict(self.by_endpoint),
            }


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S)


def strip_think_tags(text: str) -> str:
    return _THINK_BLOCK_RE.sub("", text or "").strip()


class UnifiedLLMClient:
    """Thread-safe OpenAI-compatible chat client with strict payload hygiene."""

    def __init__(self, tracker: SpendTracker | None = None):
        self.tracker = tracker or SpendTracker(max_paid_usd=5.0)

    def chat(
        self,
        endpoint: EndpointSpec,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.7,
        max_tokens: int = 512,
        top_p: float | None = None,
        seed: int | None = None,
        response_format: dict[str, Any] | None = None,
        timeout: float = 90.0,
        max_retries: int = 3,
) -> ChatResult:
        if endpoint.is_paid:
            # Conservative pre-flight check assuming max_tokens output.
            est_in = sum(len(m.get("content", "")) for m in messages) / 2.0
            est_cost = (est_in / 1e6) * endpoint.usd_per_1m_in + (max_tokens / 1e6) * endpoint.usd_per_1m_out
            self.tracker.check_can_spend(est_cost)

        payload: dict[str, Any] = {
            "model": endpoint.model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if not endpoint.omit_temperature and temperature is not None:
            payload["temperature"] = temperature
        if top_p is not None:
            payload["top_p"] = top_p
        if seed is not None:
            payload["seed"] = seed
        if response_format is not None:
            payload["response_format"] = response_format
        if endpoint.extra_body:
            for k, v in endpoint.extra_body.items():
                if k not in FORBIDDEN_TOP_LEVEL_FIELDS:
                    payload[k] = v

        # Hard guard: never transmit forbidden OpenAI top-level fields.
        for bad in FORBIDDEN_TOP_LEVEL_FIELDS:
            payload.pop(bad, None)

        url = endpoint.base_url.rstrip("/") + "/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {endpoint.api_key or 'EMPTY'}",
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        last_err: Exception | None = None
        for attempt in range(max_retries):
            t0 = time.perf_counter()
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                choice = (raw.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                text = strip_think_tags(content)
                usage = raw.get("usage") or {}
                ptok = int(usage.get("prompt_tokens") or 0)
                ctok = int(usage.get("completion_tokens") or 0)
                usd = (
                    (ptok / 1e6) * endpoint.usd_per_1m_in + (ctok / 1e6) * endpoint.usd_per_1m_out
                    if endpoint.is_paid
                    else 0.0
)
                self.tracker.record_call(endpoint.name, endpoint.model, ptok, ctok, usd, elapsed_ms)
                return ChatResult(
                    text=text,
                    reasoning=reasoning,
                    model_requested=endpoint.model,
                    model_returned=str(raw.get("model") or endpoint.model),
                    prompt_tokens=ptok,
                    completion_tokens=ctok,
                    elapsed_ms=elapsed_ms,
                    estimated_usd=usd,
                    endpoint_name=endpoint.name,
)
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "replace")[:300]
                last_err = RuntimeError(f"HTTP {e.code} on {endpoint.name}/{endpoint.model}: {body}")
                if e.code in (400, 401, 403, 404):
                    raise last_err from None
            except Exception as e:  # noqa: BLE001
                last_err = e
            if attempt + 1 < max_retries:
                time.sleep(min(8.0, 1.5 * (2**attempt)))

        assert last_err is not None
        raise last_err


def make_proxy_endpoint(model: str, *, extra_body: dict[str, Any] | None = None) -> EndpointSpec:
    base = resolve_env("OPENAI_COMPAT_BASE_URL") or resolve_env("OPENAI_BASE_URL")
    key = resolve_env("OPENAI_COMPAT_API_KEY") or resolve_env("OPENAI_API_KEY")
    if not base or not key:
        raise RuntimeError("OPENAI_COMPAT_BASE_URL / OPENAI_COMPAT_API_KEY not configured")
    omit_temp = any(tok in model.lower() for tok in ("claude-sonnet-5", "claude-opus-5"))
    return EndpointSpec(
        name="openai_compat",
        base_url=base,
        api_key=key,
        model=model,
        is_paid=False,
        extra_body=extra_body or {},
        omit_temperature=omit_temp,
)


def make_local_vllm_endpoint(
    port: int,
    model: str = "Qwen/Qwen3.8-27B",
    *,
    disable_thinking: bool = True,
) -> EndpointSpec:
    extra: dict[str, Any] = {}
    if disable_thinking:
        extra["chat_template_kwargs"] = {"enable_thinking": False}
    return EndpointSpec(
        name=f"local_vllm_{port}",
        base_url=f"http://127.0.0.1:{port}/v1",
        api_key="EMPTY",
        model=model,
        is_paid=False,
        extra_body=extra,
)


def make_native_deepseek_endpoint(model: str = "deepseek-flash") -> EndpointSpec:
    key = resolve_env("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY not configured")
    return EndpointSpec(
        name="deepseek_native",
        base_url="https://api.deepseek.com/v1",
        api_key=key,
        model=model,
        is_paid=True,
        usd_per_1m_in=0.28,
        usd_per_1m_out=0.42,
)
