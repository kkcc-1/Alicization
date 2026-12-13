"""Content judge of the addressee gate: was this utterance said to her?

One single-token question (Y / N) to an OpenAI-compatible endpoint (local Qwen3.8 by default, thinking off),
P(Y) read from the first token's top logprobs and renormalised over Y / N, as in earfix/choose.py. Input: the
utterance as the brain reads it (earfix-corrected when there is a correction), her previous line (what she was
saying when the utterance came in, or her last reply), optionally the last two turns, and whether it came while
she was speaking. Any failure (timeout, HTTP error, no usable logprobs) gives ``p = None`` ("no verdict").

The prompts are the offline experiment's (calibration notes, variants qwen-fs-prev and
qwen-zs-prev, scored in ./deploy); templates, few-shot
examples, endpoint and timeout are all configurable."""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any

from alicization.earfix import llm

SYSTEM = (
    "你在给一个家用语音助手做判断。{name_part}麦克风收到了一句话（语音识别结果，可能有错字）。"
    "判断这句话是不是用户对助手说的：在问她、让她做事、回应她或和她聊天，都算 Y。"
    "如果是对旁边别人说的、在打电话、对宠物或小孩说的、自言自语，或者只是跟别人提到助手（包括提到她的名字但不是在叫她），算 N。"
    "只输出一个字母：Y 或 N。")
NAME_PART = "助手名字叫「{name}」。"

# (her previous line, during her speech, utterance, answer); {name} = her name (or 她)
FEWSHOT: list[tuple[str, bool, str, str]] = [
    ("今日は一日中晴れの予報ですよ。", False, "じゃあ洗濯物外に干しても大丈夫かな", "Y"),
    ("それでは、次の手順ですが…", True, "ちょっとお父さん、テレビの音下げてくれる？", "N"),
    ("お茶の淹れ方は、まずお湯を…", True, "あれ、スマホどこ置いたっけ", "N"),
    ("明日の予定を確認しますね。", False, "で、何時からだっけ", "Y"),
    ("这首歌是九十年代的作品哦。", False, "你刚才说是谁唱的", "Y"),
    ("下一步要把面团揉到光滑…", True, "宝宝别碰那个，烫", "N"),
    ("明天上午有雨，记得带伞。", False, "我跟你说{name}刚说明天下雨，你出门带伞啊", "N"),
    ("我们可以先列一个清单。", True, "等一下，换个话题，帮我查下高铁票", "Y"),
]

LINES = {
    "recent": "最近的对话：", "user": "用户：", "assistant": "助手：", "prev": "助手上一句：{prev}",
    "during": "（这句话是在助手正在说话时插进来的）", "after": "（助手已经说完，这句话是在安静时说的）",
    "heard": "听到的话：{text}",
}


@dataclass
class JudgeConfig:
    endpoint: llm.EndpointConfig = field(default_factory=lambda: llm.EndpointConfig(
        base_url="http://127.0.0.1:18882/v1", model="qwen3.8-27b", timeout_s=1.0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}}))
    context: str = "prev"            # none | prev | hist2 (prev + the last two turns)
    fewshot: bool = True             # True = the few-shot variant (fs-prev), False = zero-shot (zs-prev)
    top_logprobs: int = 20
    prev_max_chars: int = 0          # her previous line cut to this many characters (+ "…"); 0 = whole line
    require_her_prev: bool = True    # no previous line of hers in the session: the content judge may not ignore
    # her name in the prompt, per persona id and language: {alice: {ja: アリス, zh: 爱丽丝}, default: {...}}; a persona
    # without an entry uses its card's character name (the calibration used the short names)
    names: dict[str, dict[str, str]] = field(default_factory=dict)
    system: str | None = None        # templates: None = the built-in ones above
    lines: dict[str, str] = field(default_factory=dict)
    examples: list[list[Any]] | None = None   # [[prev, during, utterance, "Y"|"N"], ...]
    # English utterances (Latin script only, >= 3 letters) use these examples instead (None = the same examples for
    # every language, as before); Japanese / Chinese prompts are unchanged byte for byte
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
    msgs = [{"role": "system", "content": (cfg.system or SYSTEM).format(name_part=name_part, name=it.name or "她")}]
    if cfg.fewshot:
        ex_ctx = "prev" if cfg.context != "none" else "none"
        examples = cfg.examples_en if (cfg.examples_en and is_english(it.text)) else (cfg.examples or FEWSHOT)
        for prev, during, utt, ans in examples:
            ex = JudgeInput(text=str(utt).replace("{name}", it.name or "她"), her_prev=str(prev), during_her=bool(during))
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
            from alicization.net_utils import httpx_trust_env, shared_ssl_context
            t = self.cfg.endpoint.timeout_s
            te = httpx_trust_env(self.cfg.endpoint.url())
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(t, connect=min(1.0, t)), transport=self._transport,
                                             trust_env=te,
                                             verify=shared_ssl_context(te) if self._transport is None else True)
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
