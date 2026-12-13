"""Second opinion on a held turn: is the utterance structurally finished? (``controller.pause_policy.finish_check``)

The end-of-utterance text classifier (turn/textclf.py) scores the last characters of the transcript. For Chinese
that is not enough to tell a finished sentence from a half one: 「帮我查一下冲绳下周的天气。」 scores .998 and
「我想吃羊肉。」 .589, so the release table held 16 % of the finished Chinese utterances of the V22 acceptance runs
for 2.5 s of silence (median 1.7 s later than needed), more often than it held a real mid-utterance pause (9 %).

This check runs only when the release table is about to hold a turn longer than its floor, and only for the
configured languages (Chinese). One single-token question (A = finished / B = unfinished) goes to an
OpenAI-compatible endpoint (the local Qwen3.8, thinking off); P(B) is read from the first token's top logprobs and
renormalised over A / B, as in addressee/judge.py and turn/second_look.py.

* P(unfinished) < ``finished_below``: the hold rows of the table do not apply to this turn; it is released at the
  table's floor (800 ms of silence; a question at once), like a turn the classifier called finished.
* otherwise, on a timeout, an HTTP error or a reply without usable logprobs: nothing changes (the table's hold).

So the check can only shorten a hold, never add one, and a turn the table does not hold never reaches it.

Config ``controller.pause_policy.finish_check`` (unknown keys raise; absent or ``enabled: false`` = off):

  enabled         false
  langs           [zh]    probe languages the check applies to (the built-in prompt is Chinese)
  endpoint        -       {base_url, model, extra_body, api_key_env, timeout_s}; default: the local Qwen3.8
  timeout_ms      400     the verdict's deadline; the probe (ASR, ~150 ms after turn_end, itself 224 ms after the
                          last voiced frame) plus this stays under the 800 ms floor
  finished_below  0.3     P(unfinished) under this = finished (between .3 and .5 the model is unsure: lead-ins
                          that still want an object, 「我想问一下。」 .38, 「我一直想学。」 .41 - they keep the hold)
  release_ms      -       silence before a turn judged finished may be answered; None = the table's floor (800 ms).
                          A larger value (e.g. 1050) keeps her out of a pause of up to ~0.9 s after a clause that is
                          complete by itself (「我想养一只宠物，……」), at the price of that much later a reply to
                          the finished sentences the check released; never below the floor; a question is still
                          released at once (question_ms_zh)
  top_logprobs    20
  system / user   -       prompt templates (``{text}`` in ``user``); None = the built-in ones below

The prompt was chosen on dev text only (calibration notes). The threshold was .5 at first (dev: of 111
finished sentences the table holds, 24 stay held - all bare noun phrases; of 106 unfinished ones, 99 stay held); on
the first held-out set (real speech) .5 let two unfinished lead-ins through, so it is .3 (dev: 32 and 103).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

from alicization.earfix import llm

SYSTEM = (
    "你在帮一个语音助手判断：用户说到这里停了一下，这句话在结构上说完了没有。\n"
    "下面是语音识别到停顿为止写出的文字。句末的标点是识别器自己加的，不能当证据；个别字可能听错，不要因为有错字就判没说完。\n"
    "只回答一个字母：\n"
    "A = 说完了：已经是一句结构完整的话——完整的问题、请求、陈述或应答（「好的。」「对，就是这个。」「我要靠窗的。」也算）。"
    "后面也许还会补充别的，但这一句本身已经成话。\n"
    "B = 没说完：话停在半截，后面一定还有内容才成话——停在连词后面（但是、然后、因为……）、停在「把 / 给 / 跟 / 在……上」这类介词短语后面、"
    "「的」后面缺中心词（「帮我订一张去杭州的」）、数量词或「和」后面、动词后面缺宾语（「帮我查一下」「我明天想去」）、"
    "只有条件或话题没有下文（「如果明天下雨的话」「关于明天的行程」「上次说的那家餐厅」）。")
USER = "用户说到停顿为止的话：「{text}」"


@dataclass
class FinishCheckConfig:
    enabled: bool = False
    langs: tuple[str, ...] = ("zh",)
    endpoint: llm.EndpointConfig = field(default_factory=lambda: llm.EndpointConfig(
        base_url="http://127.0.0.1:18882/v1", model="qwen3.8-27b", timeout_s=0.4,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}}))
    timeout_ms: float = 400.0
    finished_below: float = 0.3
    release_ms: float | None = None      # None = the release table's floor rows, as they are
    top_logprobs: int = 20
    system: str | None = None
    user: str | None = None

    @classmethod
    def from_mapping(cls, m: dict[str, Any] | None) -> "FinishCheckConfig":
        m = dict(m or {})
        unknown = set(m) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown controller.pause_policy.finish_check keys: {sorted(unknown)}")
        timeout_ms = float(m.get("timeout_ms", cls.timeout_ms))
        ep = cls().endpoint
        base = {"base_url": ep.base_url, "model": ep.model, "timeout_s": timeout_ms / 1000.0, "extra_body": ep.extra_body}
        ep = llm.EndpointConfig.from_mapping({**base, **dict(m.pop("endpoint", None) or {})})
        if "langs" in m:
            m["langs"] = tuple(str(x) for x in (m["langs"] or ()))
        for k in ("timeout_ms", "finished_below"):
            if k in m:
                m[k] = float(m[k])
        if m.get("release_ms") is not None:
            m["release_ms"] = float(m["release_ms"])
        cfg = cls(endpoint=ep, **m)
        if cfg.user is not None and "{text}" not in cfg.user:
            raise ValueError("controller.pause_policy.finish_check.user needs a {text} placeholder")
        return cfg


def build_messages(cfg: FinishCheckConfig, text: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": cfg.system or SYSTEM},
            {"role": "user", "content": (cfg.user or USER).format(text=(text or "").strip())}]


def parse_p(resp: dict) -> float | None:
    """P(B = unfinished) renormalised over A / B from the first token's top logprobs; None when the response has no
    logprobs or neither letter is among them (no verdict)."""
    try:
        first = resp["choices"][0]["logprobs"]["content"][0]
    except Exception:  # noqa: BLE001
        return None
    pa = pb = 0.0
    for t in first.get("top_logprobs") or [{"token": first.get("token"), "logprob": first.get("logprob")}]:
        tok = (t.get("token") or "").strip().upper()
        if t.get("logprob") is None:
            continue
        if tok == "A":
            pa += math.exp(t["logprob"])
        elif tok == "B":
            pb += math.exp(t["logprob"])
    return pb / (pa + pb) if pa + pb > 0 else None


class FinishJudge:
    def __init__(self, cfg: FinishCheckConfig, *, transport: Any = None):
        self.cfg = cfg
        self._transport = transport
        self._client: Any = None

    def _http(self) -> Any:
        if self._client is None:
            import httpx
            from alicization.net_utils import httpx_trust_env, shared_ssl_context
            t = self.cfg.endpoint.timeout_s
            te = httpx_trust_env(self.cfg.endpoint.url())
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(t, connect=min(1.0, t)), transport=self._transport,
                                             trust_env=te,
                                             verify=shared_ssl_context(te) if self._transport is None else True)
        return self._client

    async def judge(self, text: str) -> tuple[float | None, dict[str, Any]]:
        """(P(unfinished) or None = no verdict, info {ms, error?})."""
        t0 = time.perf_counter()
        if not (text or "").strip():
            return None, {"ms": 0.0, "error": "empty"}
        body = self.cfg.endpoint.body(build_messages(self.cfg, text), max_tokens=1, temperature=0, logprobs=True,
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
