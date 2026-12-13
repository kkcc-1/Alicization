"""Second-look contextual classifier for user speech overlapping the assistant's reply.

Classifies overlapping user speech with conversation context via a single-token logprob call
(A = backchannel, B = content_keep, C = yield) to a local OpenAI-compatible LLM (Qwen3.8,
thinking disabled). Calibrated default prompt templates are loaded from
``src/alicization/turn/models/calibrated_judge_prompts.json``, and multilingual closed-class
backchannel/affirmative lexicons are loaded from ``multilingual_turn_lexicon.json``.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any

from alicization.turn import judge_client as llm
from alicization.turn.lexicon import calibrated_prompts, multilingual_lexicon
from alicization.turn.overlap import (CLOSED_CLASS_DEFAULTS, LISTS_ASR_JA, LISTS_ASR_ZH, OVERLAP_STRIP_RE,
                                       closed_class)

LABELS = ("backchannel", "content_keep", "yield")
TOKENS = ("A", "B", "C")
POSITIONS = ("start", "mid", "end", "after_question", "after_end")

_PROMPTS = calibrated_prompts("second_look")
SYSTEM: str = _PROMPTS["system"]
POSITION_TEXT: dict[str, str] = dict(_PROMPTS["position_text"])
LINES: dict[str, str] = dict(_PROMPTS["lines"])
FEWSHOT: list[tuple[str, str, str, str, str, str]] = [
    (str(a), str(b), str(c), str(d), str(e), str(f)) for a, b, c, d, e, f in _PROMPTS["fewshot"]
]
_UNSPOKEN_PLACEHOLDER: str = _PROMPTS["unspoken_placeholder"]


@dataclass
class SecondLookConfig:
    endpoint: llm.EndpointConfig = field(default_factory=lambda: llm.EndpointConfig(
        base_url="http://127.0.0.1:19872/v1", model="qwen3.8-27b-bf16", timeout_s=1.0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}}))
    fewshot: bool = True
    top_logprobs: int = 20
    # yield when P(C) >= yield_p; else content_keep when P(B) >= keep_p (and > P(A)); else backchannel
    yield_p: float = 0.7
    keep_p: float = 0.5
    spoken_max_chars: int = 120      # played reply tail character cap
    rest_max_chars: int = 60         # remaining reply head character cap
    system: str | None = None
    examples: list[list[Any]] | None = None

    @classmethod
    def from_mapping(cls, m: dict[str, Any] | None) -> "SecondLookConfig":
        m = dict(m or {})
        epm = m.pop("endpoint", None)
        ep = cls().endpoint
        if epm is not None:
            base = {"base_url": ep.base_url, "model": ep.model, "timeout_s": ep.timeout_s, "extra_body": ep.extra_body}
            ep = llm.EndpointConfig.from_mapping({**base, **dict(epm)})
        unknown = set(m) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown controller.overlap2.second_look keys: {sorted(unknown)}")
        return cls(endpoint=ep, **m)


@dataclass
class LookInput:
    text: str                       # user utterance transcript
    spoken: str = ""                # played portion of the current reply
    rest: str = ""                  # unplayed portion of the current reply
    user_prev: str = ""             # user's previous turn
    position: str = "mid"           # POSITIONS


def _cut_tail(s: str, n: int) -> str:
    s = (s or "").strip()
    return s if n <= 0 or len(s) <= n else "\u2026" + s[-n:]


def _cut_head(s: str, n: int) -> str:
    s = (s or "").strip()
    return s if n <= 0 or len(s) <= n else s[:n] + "\u2026"


def user_message(cfg: SecondLookConfig, it: LookInput) -> str:
    out = []
    if it.user_prev:
        out.append(LINES["user_prev"].format(text=_cut_tail(it.user_prev, 80)))
    out.append(LINES["spoken"].format(text=_cut_tail(it.spoken, cfg.spoken_max_chars) or _UNSPOKEN_PLACEHOLDER))
    if it.rest:
        out.append(LINES["rest"].format(text=_cut_head(it.rest, cfg.rest_max_chars)))
    out.append(LINES["position"].format(text=POSITION_TEXT.get(it.position, POSITION_TEXT["mid"])))
    out.append(LINES["heard"].format(text=it.text))
    return "\n".join(out)


def build_messages(cfg: SecondLookConfig, it: LookInput) -> list[dict[str, str]]:
    msgs = [{"role": "system", "content": cfg.system or SYSTEM}]
    if cfg.fewshot:
        for ex in (cfg.examples or FEWSHOT):
            prev, spoken, rest, pos, utt, ans = ex
            msgs.append({"role": "user", "content": user_message(cfg, LookInput(utt, spoken, rest, prev, pos))})
            msgs.append({"role": "assistant", "content": ans})
    msgs.append({"role": "user", "content": user_message(cfg, it)})
    return msgs


def parse_probs(resp: dict) -> dict[str, float] | None:
    """Return ``{backchannel, content_keep, yield}`` renormalized over A/B/C logprobs, or None."""
    try:
        first = resp["choices"][0]["logprobs"]["content"][0]
    except Exception:
        return None
    acc = dict.fromkeys(TOKENS, 0.0)
    for t in first.get("top_logprobs") or [{"token": first.get("token"), "logprob": first.get("logprob")}]:
        tok = (t.get("token") or "").strip().upper()
        if tok in acc and t.get("logprob") is not None:
            acc[tok] += math.exp(t["logprob"])
    s = sum(acc.values())
    if s <= 0:
        return None
    return {lab: acc[tok] / s for lab, tok in zip(LABELS, TOKENS)}


def label_of(probs: dict[str, float], cfg: SecondLookConfig) -> str:
    if probs["yield"] >= cfg.yield_p:
        return "yield"
    if probs["content_keep"] >= cfg.keep_p and probs["content_keep"] > probs["backchannel"]:
        return "content_keep"
    return "backchannel"


class SecondLook:
    def __init__(self, cfg: SecondLookConfig, *, transport: Any = None):
        self.cfg = cfg
        self._transport = transport
        self._client: Any = None

    def _http(self) -> Any:
        if self._client is None:
            import httpx
            t = self.cfg.endpoint.timeout_s
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(t, connect=min(1.0, t)), transport=self._transport)
        return self._client

    async def look(self, it: LookInput) -> tuple[str | None, dict[str, Any]]:
        """Return ``(label or None, info)``."""
        t0 = time.perf_counter()
        if not (it.text or "").strip():
            return None, {"ms": 0.0, "error": "empty"}
        body = self.cfg.endpoint.body(build_messages(self.cfg, it), max_tokens=1, temperature=0, logprobs=True,
                                      top_logprobs=self.cfg.top_logprobs)
        try:
            r = await llm.post_async(self.cfg.endpoint, body, client=self._http())
        except Exception as e:  # noqa: BLE001 - no verdict
            return None, {"ms": round((time.perf_counter() - t0) * 1000, 1), "error": str(e)[:200]}
        probs = parse_probs(r)
        info: dict[str, Any] = {"ms": round((time.perf_counter() - t0) * 1000, 1)}
        if probs is None:
            info["error"] = "no usable logprobs"
            return None, info
        info["probs"] = {k: round(v, 4) for k, v in probs.items()}
        return label_of(probs, self.cfg), info

    async def aclose(self) -> None:
        if self._client is not None:
            c, self._client = self._client, None
            try:
                await c.aclose()
            except Exception:  # noqa: BLE001
                pass


# ---------------------------------------------------------------- closed backchannel class
_LEX = multilingual_lexicon("turn_second_look")
SHORT_BACKCHANNELS: dict[str, set[str]] = {k: set(v) for k, v in _LEX["short_backchannels"].items()}
PHRASE_BACKCHANNELS: dict[str, tuple[str, ...]] = {k: tuple(v) for k, v in _LEX["phrase_backchannels"].items()}
_SHORT_NOT_BACKCHANNEL: set[str] = set(_LEX["short_not_backchannel"])
_LATIN_ONLY = re.compile(r"^[A-Za-z' ]+$")
_PART_SPLIT_RE = re.compile(
    r"[\s\u3002\u3001\uff0c\uff0e,.!\uff01?\uff1f\u2026\u30fb\u300c\u300d\u300e\u300f\uff08\uff09()]+"
)

EN_CORE = frozenset("uh huh uhhuh mm mhm mmhm mmm hmm hm yeah yes yep yup ya right okay ok sure cool wow oh ah aha really "
                    "nice true exactly totally interesting gotcha absolutely definitely seriously neat alright awesome "
                    "great wild crazy indeed".split())
EN_FILL = frozenset("i see got it no way that's thats so fair enough makes sense my gosh god good all go on and then "
                    "of course sounds is that".split())


def in_backchannel_class_en(text: str) -> bool:
    words = re.findall(r"[a-z']+", (text or "").lower().replace("-", ""))
    if not words:
        return True
    if len(words) > 4:
        return False
    return all(w in EN_CORE or w in EN_FILL for w in words) and (any(w in EN_CORE for w in words)
                                                                   or " ".join(words) in ("i see", "got it", "no way", "makes sense", "fair enough", "go on"))


def in_backchannel_class(text: str, lang: str, max_chars: int | None = None, en_class: bool = False) -> bool:
    """True when ``text`` belongs to the closed-class backchannel set for ``lang``."""
    norm = OVERLAP_STRIP_RE.sub("", text or "")
    if not norm:
        return True
    if en_class and lang == "en":
        return in_backchannel_class_en(text)
    lang = "zh" if lang == "zh" else "ja"
    if _LATIN_ONLY.match(norm):
        return norm.lower() in {s.lower() for s in SHORT_BACKCHANNELS["ja"]}
    lists = LISTS_ASR_ZH if lang == "zh" else LISTS_ASR_JA
    if len(norm) <= 2:
        return norm in SHORT_BACKCHANNELS[lang] or (norm in lists.aizuchi and norm not in _SHORT_NOT_BACKCHANNEL)
    if norm in PHRASE_BACKCHANNELS[lang] or norm in SHORT_BACKCHANNELS[lang]:
        return True
    parts = [p for p in _PART_SPLIT_RE.split(text or "") if p]
    if parts and all(p in SHORT_BACKCHANNELS[lang] or p in PHRASE_BACKCHANNELS[lang] for p in parts):
        return True
    lim = max_chars if max_chars is not None else int(CLOSED_CLASS_DEFAULTS[lang]["max_chars"])
    ok, why = closed_class(text, lang, lists, lim, 2)
    return ok and why not in ("short", "no_cjk")


# ---------------------------------------------------------------- yes / no question answer detection
AFFIRMATIVES: dict[str, set[str]] = {k: set(v) for k, v in _LEX["affirmatives"].items()}
_ALL_YES = frozenset().union(*AFFIRMATIVES.values())
_RHETORICAL = re.compile(_LEX["rhetorical_pattern"])
_YN_ZH = re.compile(_LEX["yn_zh_pattern"])
_YN_JA = re.compile(_LEX["yn_ja_pattern"])
_YN_EN = re.compile(r"(?i)\b(do|does|did|is|are|was|were|shall|should|would|will|can|could|may|want|need|have|has)\b[^?]*\?$")
_OR_Q = re.compile(_LEX["or_q_pattern"], re.I)
_Q_SENT_RE = re.compile(r"[^\u3002\uff01!\uff1f?\n]*[\uff1f?]")
_QUOTE_CHARS_RE = re.compile(r"[\u201c\u201d\"\u300c\u300d\u300e\u300f]")
_QUOTED_SPAN_RE = re.compile(r"\u201c[^\u201d]*\u201d|\u300c[^\u300d]*\u300d|\"[^\"]*\"")
_Q_END_TRAIL_RE = re.compile(r"[\uff1f?][\u300d\u300f)\uff09]?$")
_SENT_PUNCT_RE = re.compile(r"[\u3002\uff01!\uff1f?]")
_Q_MARKS = ("\uff1f", "?")


def is_affirmative(text: str, lang: str) -> bool:
    """True when the transcript is a plain affirmative answer (e.g., 'yes', 'yeah', 'right')."""
    words = _ALL_YES
    norm = OVERLAP_STRIP_RE.sub("", text or "").lower()
    if not norm:
        return False
    if norm in words:
        return True
    parts = [p.strip().lower() for p in _PART_SPLIT_RE.split(text or "") if p.strip()]
    return bool(parts) and all(p in words or OVERLAP_STRIP_RE.sub("", p).lower() in words for p in parts)


def asked_yes_no(spoken: str, max_tail_chars: int = 30) -> bool:
    """True when the played reply ended near a yes/no question (not a choice or wh-question)."""
    s = (spoken or "").strip()
    qs = list(_Q_SENT_RE.finditer(s))
    if not qs:
        return False
    q = qs[-1]
    if len(OVERLAP_STRIP_RE.sub("", s[q.end():])) > max_tail_chars:
        return False
    sent = q.group(0).strip().rstrip("\u300d\u300f\uff09)")
    sent_c = _QUOTE_CHARS_RE.sub("", sent)
    if _RHETORICAL.search(sent_c):
        return False
    if _OR_Q.search(_QUOTED_SPAN_RE.sub("", sent)):
        return False
    return bool(_YN_ZH.search(sent_c) or _YN_JA.search(sent_c) or _YN_EN.search(sent_c))


# ---------------------------------------------------------------- position of the utterance in the reply
def position_of(spoken: str, rest: str, finished: bool, start_chars: int = 12, end_chars: int = 12) -> str:
    """Return ``start | mid | end | after_question | after_end`` from played and remaining reply text."""
    s = (spoken or "").strip()
    r = (rest or "").strip()
    if finished and not r:
        return "after_question" if s.endswith(_Q_MARKS) else "after_end"
    if s.endswith(_Q_MARKS) or _Q_END_TRAIL_RE.search(s):
        return "after_question"
    if r.endswith(_Q_MARKS) and len(OVERLAP_STRIP_RE.sub("", r)) <= 20 and not _SENT_PUNCT_RE.search(r[:-1]):
        return "after_question"
    if len(OVERLAP_STRIP_RE.sub("", s)) <= start_chars:
        return "start"
    if len(OVERLAP_STRIP_RE.sub("", r)) <= end_chars:
        return "end"
    return "mid"
