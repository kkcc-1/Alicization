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

# Pure-audio zero-ASR 3-way judge prompt (multilingual EN/ZH/JA): reuses an Audio LLM directly on raw
# input_audio (1-token logprobs, thinking disabled) without any external ASR transcription step.
AUDIO_3WAY_SYSTEM = (
    "You are judging an incoming audio clip for a voice assistant{name_clause}. "
    "Classify the speaker's audio into ONE category and output ONLY a single letter (A, B, or C):\n"
    "A = Backchannel / brief acknowledgement to the assistant (such as 'uh-huh', 'yeah', 'mm-hmm', 'okay', 'right', "
    "'I see', '嗯', '对', 'うん', 'はい', or short laughter) that does NOT ask her to stop speaking.\n"
    "B = Not addressed to the assistant (talking to another person nearby, on a phone call, talking to a child or pet, "
    "background speech/TV/radio/chatter, self-talk, or mentioning the assistant to someone else).\n"
    "C = Directly addressed to the assistant and expects her to stop or respond (a question, request, command, "
    "correction, objection, topic switch, or answer to her question).\n"
    "Output ONLY one letter: A, B, or C."
)
AUDIO_3WAY_TOKENS = ("A", "B", "C")
AUDIO_3WAY_LABELS = ("backchannel", "not_addressed", "interrupt")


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
    # Pure-audio zero-ASR mode: cap audio clip passed to the Audio LLM (seconds) and optional custom system prompt
    audio_max_s: float = 8.0
    audio_system: str | None = None
    audio_format: str = "input_audio"        # "input_audio" (RT1/Qwen) | "audio_url" (Bailing/Ming-3.0)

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
    text: str = ""
    her_prev: str = ""
    during_her: bool = False
    hist: list[dict[str, str]] = field(default_factory=list)   # [{role: user|assistant, text}]
    name: str = ""
    audio: Any = None                                          # optional 16 kHz float32 ndarray for zero-ASR audio judge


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


def build_audio_messages(cfg: JudgeConfig, it: JudgeInput) -> list[dict[str, Any]]:
    """Multimodal 3-way (A=backchannel, B=not_addressed, C=interrupt) prompt directly on raw 16 kHz audio."""
    import numpy as np
    from alicization.brain.chat_messages import audio_part

    arr = np.asarray(it.audio, dtype=np.float32)
    max_n = int(max(0.5, float(cfg.audio_max_s or 8.0)) * 16000)
    if len(arr) > max_n:
        arr = arr[-max_n:]
    name_clause = f" named {it.name}" if it.name else ""
    sys_prompt = (cfg.audio_system or AUDIO_3WAY_SYSTEM).format(name_clause=name_clause, name=it.name or "the assistant")
    lines: list[str] = []
    if cfg.context in ("prev", "hist2") and it.her_prev:
        lines.append(f'Assistant was saying: "{it.her_prev}"')
    lines.append(
        "The assistant was still speaking when this audio occurred."
        if it.during_her
        else "The assistant had finished speaking and was listening when this audio occurred."
    )
    lines.append("Listen to the audio above and classify it as A, B, or C.")
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": [audio_part(arr, audio_format=cfg.audio_format), {"type": "text", "text": "\n".join(lines)}]},
    ]


def parse_audio_3way(resp: dict) -> dict[str, float] | None:
    """{backchannel, not_addressed, interrupt} renormalised over A / B / C from first-token top logprobs."""
    try:
        first = resp["choices"][0]["logprobs"]["content"][0]
    except Exception:
        return None
    acc = dict.fromkeys(AUDIO_3WAY_TOKENS, 0.0)
    for t in first.get("top_logprobs") or [{"token": first.get("token"), "logprob": first.get("logprob")}]:
        tok = (t.get("token") or "").strip().upper()
        if tok in acc and t.get("logprob") is not None:
            acc[tok] += math.exp(t["logprob"])
    s = sum(acc.values())
    if s <= 0:
        return None
    return {lab: acc[tok] / s for lab, tok in zip(AUDIO_3WAY_LABELS, AUDIO_3WAY_TOKENS)}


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
        """(P(addressed to her) or None, info {ms, error?, mode?, audio_probs?})."""
        t0 = time.perf_counter()
        has_text = bool((it.text or "").strip())
        has_audio = it.audio is not None and len(it.audio) > 0
        if not has_text and not has_audio:
            return None, {"ms": 0.0, "error": "empty"}
        use_audio = not has_text and has_audio
        msgs = build_audio_messages(self.cfg, it) if use_audio else build_messages(self.cfg, it)
        body = self.cfg.endpoint.body(msgs, max_tokens=1, temperature=0, logprobs=True,
                                      top_logprobs=self.cfg.top_logprobs)
        try:
            r = await llm.post_async(self.cfg.endpoint, body, client=self._http())
        except Exception as e:  # noqa: BLE001 - no verdict
            return None, {"ms": round((time.perf_counter() - t0) * 1000, 1), "error": str(e)[:200]}
        ms = round((time.perf_counter() - t0) * 1000, 1)
        if use_audio:
            probs = parse_audio_3way(r)
            info: dict[str, Any] = {"ms": ms, "mode": "audio_3way"}
            if probs is None:
                info["error"] = "no usable logprobs"
                return None, info
            info["audio_probs"] = {k: round(v, 5) for k, v in probs.items()}
            return max(0.0, min(1.0, 1.0 - probs["not_addressed"])), info
        p = parse_p(r)
        info = {"ms": ms}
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
