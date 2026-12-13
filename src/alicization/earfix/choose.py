"""R3: a small judge picks which candidate (if any) the user actually said.

`Chooser` is the protocol; `LocalChooser` asks an OpenAI-compatible endpoint (local Qwen3.8 by default) one
multiple-choice question whose answer is a single token "0" / "1" / "2" / "3" and reads the option
probabilities from logprobs. Any failure (timeout, HTTP error, no usable logprobs) returns "no change".
External decision-model choosers live in the evaluation code, not here."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from . import llm
from .match import Candidate


@dataclass
class Choice:
    candidate: Candidate | None       # None = keep the transcript as heard
    prob: float                       # probability of this option
    chosen: bool                      # prob passed the threshold (and candidate is not None)
    probs: dict[str, float] = field(default_factory=dict)   # "0".."3" -> p (renormalised over valid options)
    error: str = ""
    latency_ms: float = 0.0


class Chooser(Protocol):
    def choose(self, text: str, context: Sequence[dict], candidates: Sequence[Candidate]) -> list[Choice]: ...


@dataclass
class ChooserConfig:
    # Qwen3.x thinks first unless told not to; with max_tokens=1 the answer token would never come.
    endpoint: llm.EndpointConfig = field(default_factory=lambda: llm.EndpointConfig(
        extra_body={"chat_template_kwargs": {"enable_thinking": False}}))
    min_prob: float = 0.6
    top_logprobs: int = 10
    context_turns: int = 4
    language: str = "ja"             # wording of the question
    # Prompt templates (str.format): None = the built-in English prompt. Fields: {persona} (one line about the
    # character), {prev} (her previous line), {context} (recent turns), {text} (the transcript), {options}
    # (numbered options, "0" = keep as heard; each candidate with its reading and where it comes from).
    system_template: str | None = None
    user_template: str | None = None

    @classmethod
    def from_mapping(cls, m: dict | None) -> ChooserConfig:
        m = dict(m or {})
        epm = m.pop("endpoint", None)
        ep = llm.EndpointConfig.from_mapping(epm) if epm is not None else cls().endpoint
        unknown = set(m) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown chooser keys: {sorted(unknown)}")
        return cls(endpoint=ep, **m)


DEFAULT_SYSTEM = ("A speech recogniser transcribed what the user said to a voice character. It sometimes mishears "
                  "names and special terms as similar-sounding words. Decide which correction, if any, matches what "
                  "the user most likely said, judging from meaning, the character and the conversation. Keep the "
                  "transcript (option 0) unless a correction clearly fits better. Answer with a single digit only.")
DEFAULT_USER = ("{persona_block}Conversation so far:\n{context}\n\nTranscript of the user's latest turn:\n{text}\n\n"
                "Options:\n{options}\n\nAnswer (one digit):")


def describe(c: Candidate) -> str:
    """Where a candidate comes from, for the judge (entry note, else category / source)."""
    e = c.entry
    return e.note or {"persona_name": "the character's own name", "person": "a person close to the character",
                      "work_or_character": "an anime / game title or character",
                      "curate": "a word this user used before"}.get(e.category or e.source, e.category or "")


def options_text(candidates: Sequence[Candidate], lang: str | None = None) -> str:
    from .note import surface_for
    opts = ["0: none of these - the transcript is right as heard"]
    for k, c in enumerate(candidates[:3], 1):
        rd = (c.entry.readings.get("ja") or c.entry.readings.get("zh") or [""])[0]
        desc = describe(c)
        opts.append(f"{k}: 「{c.heard}」 should be 「{surface_for(c.entry, lang)}」" + (f" ({rd})" if rd else "")
                    + (f" - {desc}" if desc else ""))
    return "\n".join(opts)


def build_messages(text: str, context: Sequence[dict], candidates: Sequence[Candidate], n_ctx: int = 4, *,
                   persona: str = "", prev: str = "", system_template: str | None = None,
                   user_template: str | None = None, lang: str | None = None) -> list[dict]:
    """Messages for the judge. Without persona / prev / templates this is the original context-free prompt."""
    ctx_lines = []
    for t in list(context)[-n_ctx:]:
        role = "User" if t.get("role") == "user" else "Assistant"
        ctx_lines.append(f"{role}: {t.get('text') or t.get('content') or ''}")
    if prev and not any(t.get("role") != "user" and (t.get("text") or t.get("content")) == prev
                        for t in list(context)[-n_ctx:]):
        ctx_lines.append(f"Assistant: {prev}")
    fields = {"persona": persona, "prev": prev, "context": "\n".join(ctx_lines) or "(none)", "text": text,
              "options": options_text(candidates, lang),
              "persona_block": f"The character: {persona}\n\n" if persona else ""}
    if system_template is None and user_template is None and not persona and not prev:
        # original prompt (kept byte-identical for the evaluation that tuned the thresholds on it)
        opts = ["0: none of these - the transcript is right as heard"]
        for k, c in enumerate(candidates[:3], 1):
            rd = (c.entry.readings.get("ja") or c.entry.readings.get("zh") or [""])[0]
            opts.append(f"{k}: 「{c.heard}」 should be 「{c.entry.surface}」" + (f" ({rd})" if rd else ""))
        sys = ("A speech recogniser transcribed what the user said. It sometimes mishears names and special terms as "
               "similar-sounding words. Decide which correction, if any, matches what the user most likely said, "
               "judging from meaning and the conversation. Answer with a single digit only.")
        user = ("Conversation so far:\n" + ("\n".join(ctx_lines) or "(none)") +
                f"\n\nTranscript of the user's latest turn:\n{text}\n\nOptions:\n" + "\n".join(opts) +
                "\n\nAnswer (one digit):")
        return [{"role": "system", "content": sys}, {"role": "user", "content": user}]
    sys = (system_template or DEFAULT_SYSTEM).format(**fields)
    user = (user_template or DEFAULT_USER).format(**fields)
    return [{"role": "system", "content": sys}, {"role": "user", "content": user}]


def parse_probs(resp: dict, n_options: int) -> dict[str, float]:
    """Option -> probability from the first generated token's top logprobs (renormalised over "0".."n")."""
    valid = {str(k) for k in range(n_options + 1)}
    try:
        first = resp["choices"][0]["logprobs"]["content"][0]
    except Exception:
        return {}
    mass: dict[str, float] = {}
    for tl in first.get("top_logprobs") or [{"token": first.get("token"), "logprob": first.get("logprob")}]:
        tok = (tl.get("token") or "").strip()
        if tok in valid and tl.get("logprob") is not None:
            mass[tok] = mass.get(tok, 0.0) + math.exp(tl["logprob"])
    z = sum(mass.values())
    return {k: v / z for k, v in mass.items()} if z > 0 else {}


def to_choices(probs: dict[str, float], candidates: Sequence[Candidate], min_prob: float, *, error: str = "",
               latency_ms: float = 0.0) -> list[Choice]:
    if not probs:
        return [Choice(None, 1.0, False, {}, error or "no usable logprobs", latency_ms)]
    best = max(probs, key=probs.get)
    p = probs[best]
    k = int(best)
    cand = candidates[k - 1] if 1 <= k <= len(candidates) else None
    return [Choice(cand, p, cand is not None and p >= min_prob, probs, error, latency_ms)]


class LocalChooser:
    """Single-token multiple-choice judge on an OpenAI-compatible endpoint (vLLM logprobs)."""

    def __init__(self, cfg: ChooserConfig | None = None, *, transport=None):
        self.cfg = cfg or ChooserConfig()
        self._transport = transport   # httpx transport for tests

    def _body(self, text, context, candidates, persona: str = "", prev: str = "", lang: str | None = None) -> dict:
        msgs = build_messages(text, context, candidates, self.cfg.context_turns, persona=persona, prev=prev,
                              system_template=self.cfg.system_template, user_template=self.cfg.user_template,
                              lang=lang)
        return self.cfg.endpoint.body(msgs, max_tokens=1, temperature=0.0, logprobs=True,
                                      top_logprobs=self.cfg.top_logprobs)

    def choose(self, text: str, context: Sequence[dict], candidates: Sequence[Candidate], *, persona: str = "",
               prev: str = "", lang: str | None = None) -> list[Choice]:
        import time
        cands = list(candidates)[:3]
        if not cands:
            return []
        t0 = time.perf_counter()
        try:
            resp = llm.post_sync(self.cfg.endpoint, self._body(text, context, cands, persona, prev, lang),
                                 self._transport)
        except llm.LLMError as e:
            return [Choice(None, 1.0, False, {}, str(e), (time.perf_counter() - t0) * 1000)]
        return to_choices(parse_probs(resp, len(cands)), cands, self.cfg.min_prob,
                          latency_ms=(time.perf_counter() - t0) * 1000)

    async def aprobs(self, messages: list[dict], n_options: int, client=None) -> tuple[dict[str, float], str]:
        """Any prompt whose answer is one digit 0..n_options -> (option probabilities, error)."""
        body = self.cfg.endpoint.body(messages, max_tokens=1, temperature=0.0, logprobs=True,
                                      top_logprobs=self.cfg.top_logprobs)
        try:
            resp = await llm.post_async(self.cfg.endpoint, body, self._transport, client)
        except llm.LLMError as e:
            return {}, str(e)
        probs = parse_probs(resp, n_options)
        return probs, "" if probs else "no usable logprobs"

    async def achoose(self, text: str, context: Sequence[dict], candidates: Sequence[Candidate],
                      client=None, *, persona: str = "", prev: str = "", lang: str | None = None) -> list[Choice]:
        import time
        cands = list(candidates)[:3]
        if not cands:
            return []
        t0 = time.perf_counter()
        try:
            resp = await llm.post_async(self.cfg.endpoint, self._body(text, context, cands, persona, prev, lang),
                                        self._transport, client)
        except llm.LLMError as e:
            return [Choice(None, 1.0, False, {}, str(e), (time.perf_counter() - t0) * 1000)]
        return to_choices(parse_probs(resp, len(cands)), cands, self.cfg.min_prob,
                          latency_ms=(time.perf_counter() - t0) * 1000)
