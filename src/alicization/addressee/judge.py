"""Content judge of the addressee gate: was this utterance addressed to the assistant?

One single-token question (Y / N) to an OpenAI-compatible endpoint (local Qwen3.8 by default, thinking off),
P(Y) read from the first token's top logprobs and renormalized over Y / N. Input: the utterance transcript,
the assistant's previous line, optionally the last two turns, and whether it arrived while the assistant was
speaking. Any failure (timeout, HTTP error, no usable logprobs) yields ``p = None`` ("no verdict").

The calibrated default prompt templates and few-shot examples are loaded from
``src/alicization/turn/models/calibrated_judge_prompts.json`` to preserve exact threshold calibration."""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any

from alicization.turn import judge_client as llm
from alicization.turn.lexicon import calibrated_prompts

_PROMPTS = calibrated_prompts("addressee_judge")
SYSTEM: str = _PROMPTS["system"]
NAME_PART: str = _PROMPTS["name_part"]
_DEFAULT_NAME: str = _PROMPTS["default_name"]
FEWSHOT: list[tuple[str, bool, str, str]] = [
    (str(prev), bool(during), str(utt), str(ans)) for prev, during, utt, ans in _PROMPTS["fewshot"]
]
LINES: dict[str, str] = dict(_PROMPTS["lines"])


@dataclass
class JudgeConfig:
    endpoint: llm.EndpointConfig = field(default_factory=lambda: llm.EndpointConfig(
        base_url="http://127.0.0.1:19872/v1", model="qwen3.8-27b-bf16", timeout_s=1.0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}}))
    context: str = "prev"            # none | prev | hist2 (prev + the last two turns)
    fewshot: bool = True             # True = the few-shot variant (fs-prev), False = zero-shot (zs-prev)
    top_logprobs: int = 20
    prev_max_chars: int = 0          # previous line cut to this many characters (+ "..."); 0 = whole line
    require_her_prev: bool = True    # no previous assistant line in the session: the content judge may not ignore
    # optional assistant display names by profile id and language
    names: dict[str, dict[str, str]] = field(default_factory=dict)
    system: str | None = None        # templates: None = calibrated defaults from calibrated_judge_prompts.json
    lines: dict[str, str] = field(default_factory=dict)
    examples: list[list[Any]] | None = None   # [[prev, during, utterance, "Y"|"N"], ...]
    # English utterances (Latin script only, >= 3 letters) use these examples instead when configured
    examples_en: list[list[Any]] | None = None

    @classmethod
    def from_mapping(cls, m: dict[str, Any] | None) -> "JudgeConfig":
        m = dict(m or {})
        epm = m.pop("endpoint", None)
        ep = cls().endpoint
        if epm is not None:
            base = {"base_url": ep.base_url, "model": ep.model, "timeout_s": ep.timeout_s, "extra_body": ep.extra_body}
            ep = llm.EndpointConfig.from_mapping({**base, **dict(epm)})
        unknown = set(m) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown addressee.judge keys: {sorted(unknown)}")
        return cls(endpoint=ep, **m)


@dataclass
class JudgeInput:
    text: str
    her_prev: str = ""
    during_her: bool = False
    hist: list[dict[str, str]] = field(default_factory=list)   # [{role: user|assistant, text}]
    name: str = ""


def _user_message(cfg: JudgeConfig, it: JudgeInput, ctx: str) -> str:
    L = {**LINES, **(cfg.lines or {})}
    out: list[str] = []
    if ctx in ("prev", "hist2") and it.her_prev:
        if ctx == "hist2" and it.hist:
            out.append(L["recent"])
            for h in it.hist[-2:]:
                out.append((L["user"] if h.get("role") == "user" else L["assistant"]) + (h.get("text") or ""))
        out.append(L["prev"].format(prev=it.her_prev))
    if ctx != "none":
        out.append(L["during"] if it.during_her else L["after"])
    out.append(L["heard"].format(text=it.text))
    return "\n".join(out)


def cut_prev(text: str, n: int) -> str:
    text = (text or "").strip()
    return text if n <= 0 or len(text) <= n else text[:n] + "…"


def is_english(text: str) -> bool:
    """Latin script only (no kana / CJK ideographs) and at least three letters."""
    t = text or ""
    return not re.search(r"[\u3040-\u30ff\u3400-\u9fff]", t) and len(re.findall(r"[A-Za-z]", t)) >= 3


def build_messages(cfg: JudgeConfig, it: JudgeInput) -> list[dict[str, str]]:
    name_part = NAME_PART.format(name=it.name) if it.name else ""
    msgs = [{"role": "system", "content": (cfg.system or SYSTEM).format(name_part=name_part, name=it.name or _DEFAULT_NAME)}]
    if cfg.fewshot:
        ex_ctx = "prev" if cfg.context != "none" else "none"
        examples = cfg.examples_en if (cfg.examples_en and is_english(it.text)) else (cfg.examples or FEWSHOT)
        for prev, during, utt, ans in examples:
            ex = JudgeInput(text=str(utt).replace("{name}", it.name or _DEFAULT_NAME), her_prev=str(prev), during_her=bool(during))
            msgs.append({"role": "user", "content": _user_message(cfg, ex, ex_ctx)})
            msgs.append({"role": "assistant", "content": str(ans)})
    msgs.append({"role": "user", "content": _user_message(cfg, it, cfg.context)})
    return msgs


def parse_p(resp: dict) -> float | None:
    """P(Y) renormalised over Y / N from the first token's top logprobs; 0.5 when neither is among them (params v2);
    None when the response has no logprobs at all."""
    try:
        first = resp["choices"][0]["logprobs"]["content"][0]
    except Exception:
        return None
    py = pn = 0.0
    for t in first.get("top_logprobs") or [{"token": first.get("token"), "logprob": first.get("logprob")}]:
        tok = (t.get("token") or "").strip().upper()
        if t.get("logprob") is None:
            continue
        if tok == "Y":
            py += math.exp(t["logprob"])
        elif tok == "N":
            pn += math.exp(t["logprob"])
    return py / (py + pn) if py + pn > 0 else 0.5


class ContentJudge:
    def __init__(self, cfg: JudgeConfig, *, transport: Any = None):
        self.cfg = cfg
        self._transport = transport
        self._client: Any = None

    def _http(self) -> Any:
        if self._client is None:
            import httpx
            t = self.cfg.endpoint.timeout_s
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(t, connect=min(1.0, t)), transport=self._transport)
        return self._client

    async def judge(self, it: JudgeInput) -> tuple[float | None, dict[str, Any]]:
        """(P(addressed to her) or None, info {ms, error?})."""
        t0 = time.perf_counter()
        if not (it.text or "").strip():
            return None, {"ms": 0.0, "error": "empty"}
        body = self.cfg.endpoint.body(build_messages(self.cfg, it), max_tokens=1, temperature=0, logprobs=True,
                                      top_logprobs=self.cfg.top_logprobs)
        try:
            r = await llm.post_async(self.cfg.endpoint, body, client=self._http())
        except Exception as e:  # noqa: BLE001 - no verdict
            return None, {"ms": round((time.perf_counter() - t0) * 1000, 1), "error": str(e)[:200]}
        p = parse_p(r)
        info: dict[str, Any] = {"ms": round((time.perf_counter() - t0) * 1000, 1)}
        if p is None:
            info["error"] = "no usable logprobs"
        return p, info

    async def aclose(self) -> None:
        if self._client is not None:
            c, self._client = self._client, None
            try:
                await c.aclose()
            except Exception:  # noqa: BLE001
                pass
