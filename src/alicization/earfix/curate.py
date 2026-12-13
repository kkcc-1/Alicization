"""Background curation: grow the lexicon and the alias table from recent turns (off the hot path).

- `extract_terms(turns)`: proper nouns / special terms the user (or she, or a lookup) mentioned, with reading.
- `detect_aliases(turns)`: signs that the ear misheard something -> (heard writing -> correct writing) pairs with
  confidence and a basis: user_correction (「XじゃなくてY」), lookup_correction (a lookup found the right name),
  confirm (she asked back and the user answered), context (the heard word makes no sense here).

`turns` is a list of {"role": "user" | "assistant" | "lookup", "text": str} (user text = the raw transcript).
The model endpoint is configurable (local Qwen3.8 or deepseek-flash). Model output is parsed defensively and
anything that does not validate is dropped: unknown fields, a `heard` that does not occur in a user turn, a
`surface` that occurs nowhere (turns or the given lexicon), identical pairs, confidences outside [0, 1]."""
from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from . import llm
from . import reading as R
from .lexicon import Lexicon, norm_key

BASES = ("user_correction", "lookup_correction", "confirm", "context")
CATEGORIES = ("person", "place", "org", "work", "character", "product", "term", "other")


@dataclass
class TermProposal:
    surface: str
    reading: str = ""
    lang: str = "ja"
    category: str = "other"
    evidence: str = ""


@dataclass
class AliasProposal:
    heard: str
    surface: str
    confidence: float
    basis: str
    evidence: str = ""
    distance: float | None = None     # coarse phone distance heard vs surface (for downstream filters)


@dataclass
class CurateConfig:
    endpoint: llm.EndpointConfig = field(default_factory=lambda: llm.EndpointConfig(
        timeout_s=30.0, extra_body={"chat_template_kwargs": {"enable_thinking": False}}))
    max_turns: int = 12
    max_tokens: int = 600
    min_confidence: float = 0.5
    max_term_chars: int = 24

    @classmethod
    def from_mapping(cls, m: dict | None) -> CurateConfig:
        m = dict(m or {})
        epm = m.pop("endpoint", None)
        unknown = set(m) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown curate keys: {sorted(unknown)}")
        c = cls(**m)
        if epm is not None:
            c.endpoint = llm.EndpointConfig.from_mapping(epm)
        return c


# ------------------------------------------------------------------------------------------- prompts

_TERMS_SYS = """You maintain a vocabulary list for a speech recogniser used in a Japanese/Chinese voice chat.
From the conversation, list the proper nouns and special terms worth remembering: names of people, places,
organisations, products, works (anime, games, novels), characters, and fandom / otaku jargon. Skip common words,
greetings, dates and numbers. Use the correct standard writing; if a user line looks misheard, use the writing
that the other turns (assistant, lookup) confirm. Give the reading in hiragana for Japanese terms and in pinyin
with tone numbers for Chinese terms.
Output JSON only: {"terms": [{"surface": "...", "reading": "...", "lang": "ja|zh|en", "category":
"person|place|org|work|character|product|term|other"}]}. Output {"terms": []} if there is nothing."""

_ALIAS_SYS = """User lines in this conversation are speech-recogniser transcripts and may contain mishearings,
mostly of names and special terms written as similar-sounding words. Find mishearings that the conversation gives
evidence for:
- user_correction: the user corrects it (e.g. "not X, Y" / 「XじゃなくてY」 / “不是X，是Y”);
- lookup_correction: a lookup result shows the intended name;
- confirm: the assistant asked back and the user's answer gives the right term;
- context: the heard word clearly makes no sense and a similar-sounding term fits (only with high certainty).
For each, "heard" must be copied exactly from a user line, "surface" is the correct writing.
Output JSON only: {"aliases": [{"heard": "...", "surface": "...", "basis":
"user_correction|lookup_correction|confirm|context", "confidence": 0.0-1.0, "evidence": "short quote"}]}.
Output {"aliases": []} if there is no evidence of a mishearing. Do not guess."""


def _render(turns: Sequence[dict], n: int) -> str:
    lines = []
    for t in list(turns)[-n:]:
        role = {"user": "User (transcript)", "assistant": "Assistant", "lookup": "Lookup result"}.get(
            t.get("role", ""), t.get("role", "?"))
        lines.append(f"{role}: {t.get('text', '')}")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------- parsing


def parse_json_obj(text: str) -> dict | None:
    """First JSON object in model output (code fences and chatter around it are ignored)."""
    if not text:
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    t = re.sub(r"```(?:json)?", "", text)
    start = t.find("{")
    while start >= 0:
        depth = 0
        for i in range(start, len(t)):
            if t[i] == "{":
                depth += 1
            elif t[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(t[start:i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        break
                    break
        start = t.find("{", start + 1)
    return None


def _all_text(turns: Sequence[dict]) -> str:
    return norm_key(" ".join(t.get("text", "") for t in turns))


def validate_terms(obj: dict | None, turns: Sequence[dict], cfg: CurateConfig) -> list[TermProposal]:
    if not obj or not isinstance(obj.get("terms"), list):
        return []
    hay = _all_text(turns)
    out, seen = [], set()
    for it in obj["terms"]:
        if not isinstance(it, dict):
            continue
        s = str(it.get("surface", "")).strip()
        k = norm_key(s)
        if not s or len(s) > cfg.max_term_chars or k in seen or not k or k not in hay:
            continue   # must be something that was actually said / written in these turns
        lang = it.get("lang") if it.get("lang") in ("ja", "zh", "en") else R.detect_lang(s)
        rd = str(it.get("reading", "")).strip()
        if lang == "ja" and rd and not re.fullmatch(r"[ぁ-ゟ゠-ヿー\s]+", rd):
            rd = ""
        if lang == "zh" and rd and not re.fullmatch(r"[a-zA-Züv:0-9\s]+", rd):
            rd = ""
        cat = it.get("category") if it.get("category") in CATEGORIES else "other"
        seen.add(k)
        out.append(TermProposal(s, rd, lang, cat))
    return out


def validate_aliases(obj: dict | None, turns: Sequence[dict], cfg: CurateConfig,
                     lexicon: Lexicon | None = None) -> list[AliasProposal]:
    if not obj or not isinstance(obj.get("aliases"), list):
        return []
    user_text = norm_key(" ".join(t.get("text", "") for t in turns if t.get("role") == "user"))
    hay = _all_text(turns)
    out, seen = [], set()
    for it in obj["aliases"]:
        if not isinstance(it, dict):
            continue
        heard, surf = str(it.get("heard", "")).strip(), str(it.get("surface", "")).strip()
        hk, sk = norm_key(heard), norm_key(surf)
        if not hk or not sk or hk == sk or (hk, sk) in seen:
            continue
        if hk not in user_text:
            continue                                   # heard must be in what the ear produced
        if sk not in hay and not (lexicon is not None and surf in lexicon):
            continue                                   # surface must be grounded somewhere
        basis = it.get("basis")
        if basis not in BASES:
            continue
        try:
            conf = float(it.get("confidence"))
        except (TypeError, ValueError):
            continue
        if not 0.0 <= conf <= 1.0 or conf < cfg.min_confidence:
            continue
        try:
            d = R.phone_distance(tuple(R.to_phones(heard)), tuple(R.to_phones(surf)))
        except Exception:
            d = None
        seen.add((hk, sk))
        out.append(AliasProposal(heard, surf, conf, basis, str(it.get("evidence", ""))[:200], d))
    return out


# ------------------------------------------------------------------------------------------- calls


def _call(cfg: CurateConfig, system: str, turns: Sequence[dict], transport=None) -> str:
    body = cfg.endpoint.body([{"role": "system", "content": system},
                              {"role": "user", "content": _render(turns, cfg.max_turns)}],
                             temperature=0.0, max_tokens=cfg.max_tokens)
    return llm.message_text(llm.post_sync(cfg.endpoint, body, transport))


def extract_terms(turns: Sequence[dict], cfg: CurateConfig | None = None, *, transport=None) -> list[TermProposal]:
    """Terms mentioned in `turns`. Returns [] on any endpoint error."""
    cfg = cfg or CurateConfig()
    try:
        return validate_terms(parse_json_obj(_call(cfg, _TERMS_SYS, turns, transport)), turns, cfg)
    except llm.LLMError:
        return []


def detect_aliases(turns: Sequence[dict], cfg: CurateConfig | None = None, *, lexicon: Lexicon | None = None,
                   transport=None) -> list[AliasProposal]:
    """Mishearing pairs evidenced in `turns`. Returns [] on any endpoint error."""
    cfg = cfg or CurateConfig()
    try:
        return validate_aliases(parse_json_obj(_call(cfg, _ALIAS_SYS, turns, transport)), turns, cfg, lexicon)
    except llm.LLMError:
        return []


async def _acall(cfg: CurateConfig, system: str, turns: Sequence[dict], transport=None) -> str:
    body = cfg.endpoint.body([{"role": "system", "content": system},
                              {"role": "user", "content": _render(turns, cfg.max_turns)}],
                             temperature=0.0, max_tokens=cfg.max_tokens)
    return llm.message_text(await llm.post_async(cfg.endpoint, body, transport))


async def aextract_terms(turns: Sequence[dict], cfg: CurateConfig | None = None, *,
                         transport=None) -> list[TermProposal]:
    """``extract_terms`` on the event loop: cancelling the caller closes the HTTP request (the model stops)."""
    cfg = cfg or CurateConfig()
    try:
        return validate_terms(parse_json_obj(await _acall(cfg, _TERMS_SYS, turns, transport)), turns, cfg)
    except llm.LLMError:
        return []


async def adetect_aliases(turns: Sequence[dict], cfg: CurateConfig | None = None, *, lexicon: Lexicon | None = None,
                          transport=None) -> list[AliasProposal]:
    cfg = cfg or CurateConfig()
    try:
        return validate_aliases(parse_json_obj(await _acall(cfg, _ALIAS_SYS, turns, transport)), turns, cfg,
                                lexicon)
    except llm.LLMError:
        return []


def apply_proposals(lexicon: Lexicon, terms: Iterable[TermProposal] = (), aliases: Iterable[AliasProposal] = (),
                    *, source: str = "curate", max_alias_distance: float | None = None) -> dict:
    """Write proposals into a (user / session) lexicon. `max_alias_distance` optionally drops pairs whose
    readings are far apart (a correction of content rather than of hearing)."""
    n_t = n_a = 0
    for t in terms:
        lexicon.add(t.surface, lang=t.lang, reading=t.reading or None, category=t.category, source=source)
        n_t += 1
    for a in aliases:
        if max_alias_distance is not None and a.distance is not None and a.distance > max_alias_distance:
            continue
        lexicon.add_alias(a.heard, a.surface, source=a.basis, confidence=a.confidence, evidence=a.evidence)
        n_a += 1
    return {"terms": n_t, "aliases": n_a}
