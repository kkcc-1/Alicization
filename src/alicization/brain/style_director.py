"""Style director: render plain reply text into TTS control text (emotion / event tags).

The language model produces plain dialogue text; delivery controls (emotion tag, intensity,
optional paralinguistic events) live in this separate module so it can be swapped without
modifying the language model or its prompt.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

TAG_RE = re.compile(r"\[[^\]]*\]")
EMOTIONS = ("joy", "anger", "sadness", "surprise")

JOY_WORDS: tuple[str, ...] = ()
SAD_WORDS: tuple[str, ...] = ()
ANGER_WORDS: tuple[str, ...] = ()
SURPRISE_WORDS: tuple[str, ...] = ()
LAUGH_RE = re.compile(r"(?!x)x")
SIGH_RE = re.compile(r"(?!x)x")


@dataclass
class RenderContext:
    user_text: str | None = None          # transcript of the user's turn, if known
    user_emotion: str | None = None       # optional paralinguistic cue
    clause_index: int = 0
    prev_emotion: str | None = None
    persona_default: str | None = None


@dataclass
class RenderedClause:
    text: str
    emotion: str | None
    intensity: str | None = None
    events: list[str] = field(default_factory=list)
    reason: str = ""
    emotion_prob: float | None = None


class StyleDirector:
    def render(self, clause: str, ctx: RenderContext) -> RenderedClause:  # pragma: no cover - interface
        raise NotImplementedError


class RuleStyleDirector(StyleDirector):
    def __init__(self, default_emotion: str | None = None, sticky: bool = True):
        self.default = default_emotion
        self.sticky = sticky

    @staticmethod
    def strip_tags(text: str) -> str:
        return TAG_RE.sub("", text).strip()

    def _score(self, text: str) -> dict[str, int]:
        s = {e: 0 for e in EMOTIONS}
        for w in JOY_WORDS:
            s["joy"] += text.count(w)
        for w in SAD_WORDS:
            s["sadness"] += text.count(w)
        for w in ANGER_WORDS:
            s["anger"] += text.count(w)
        for w in SURPRISE_WORDS:
            s["surprise"] += text.count(w)
        if "\uff01" in text or "!" in text:
            s["joy"] += 1 if s["anger"] == 0 and s["surprise"] == 0 else 0
        if "\uff1f\uff01" in text or "!?" in text:
            s["surprise"] += 2
        if "\u2026" in text or "\u2026\u2026" in text:
            s["sadness"] += 1
        return s

    def render(self, clause: str, ctx: RenderContext) -> RenderedClause:
        text = self.strip_tags(clause)
        events: list[str] = []
        scores = self._score(text)
        best = max(scores, key=lambda k: scores[k])
        emotion: str | None
        reason = "rule"
        if scores[best] >= 2 or (scores[best] == 1 and sum(scores.values()) == 1):
            emotion = best
        elif self.sticky and ctx.prev_emotion:
            emotion, reason = ctx.prev_emotion, "sticky"
        else:
            emotion, reason = (ctx.persona_default or self.default), "default"

        def add_laugh(m: re.Match[str]) -> str:
            events.append("laugh")
            return "[laugh]" + m.group(0)

        text = LAUGH_RE.sub(add_laugh, text, count=1)
        if not events:
            m = SIGH_RE.search(text)
            if m and emotion in (None, "sadness"):
                events.append("sigh")
                text = text[: m.start()] + "[sigh]" + text[m.start():]
        return RenderedClause(text=text, emotion=emotion, intensity=None, events=events, reason=reason)


def alice_emotion_name(e: str | None) -> str | None:
    """Map director emotion names onto the TTS API."""
    return e


INTENSITY_PRESET = {"low": "weak", "medium": None, "high": "strong"}


class ModelStyleDirector(StyleDirector):
    """Style Director backed by an optional learned tagger."""

    def __init__(self, run_dir: str | None = None, device: str = "cpu", threads: int = 4, min_prob: float = 0.45,
                 event_threshold: float = 0.5, use_intensity: bool = False, predictor=None):
        self.min_prob = min_prob
        self.event_threshold = event_threshold
        self.use_intensity = use_intensity
        if predictor is None:
            from alicization.style_tagger.infer import StyleTagger  # heavy import, only when used

            tagger = StyleTagger(run_dir, device=device, threads=threads)
            predictor = lambda text: tagger.predict([text], event_threshold=event_threshold)[0]  # noqa: E731
            for warm in ("Hello.", "Oh, really? That is surprising."):
                predictor(warm)
        self.predict = predictor

    @staticmethod
    def strip_tags(text: str) -> str:
        return TAG_RE.sub("", text).strip()

    def render(self, clause: str, ctx: RenderContext) -> RenderedClause:
        text = self.strip_tags(clause)
        if not text:
            return RenderedClause(text=text, emotion=None, reason="empty")
        p = self.predict(text)
        emotion: str | None = p["emotion"] if p["emotion"] in EMOTIONS else None
        reason = f"model:{p['emotion']}@{p.get('emotion_prob', 0):.2f}"
        if emotion is not None and p.get("emotion_prob", 1.0) < self.min_prob and ctx.prev_emotion:
            emotion, reason = ctx.prev_emotion, reason + ":sticky"
        events: list[str] = []
        for ev in p.get("events", []):
            if ev == "laugh":
                m = LAUGH_RE.search(text)
                text = (text[: m.start()] + "[laugh]" + text[m.start():]) if m else "[laugh]" + text
            elif ev in ("sigh", "cry"):
                text = f"[{ev}]" + text
            else:
                continue
            events.append(ev)
        intensity = None
        if self.use_intensity and emotion is not None and not events:
            intensity = INTENSITY_PRESET.get(p.get("intensity") or "medium")
        prob = p.get("emotion_prob") if emotion is not None and emotion == p["emotion"] else None
        return RenderedClause(text=text, emotion=emotion, intensity=intensity, events=events, reason=reason,
                              emotion_prob=None if prob is None else float(prob))


def build_director(spec: dict | None, default_emotion: str | None = None) -> StyleDirector:
    """Build a StyleDirector from the ``style_director`` config section."""
    spec = spec or {}
    kind = spec.get("type", "rules")
    if kind == "rules":
        return RuleStyleDirector(default_emotion, sticky=bool(spec.get("sticky", True)))
    if kind == "model":
        return ModelStyleDirector(run_dir=spec["run_dir"], device=spec.get("device", "cpu"), threads=int(spec.get("threads", 4)),
                                  min_prob=float(spec.get("min_prob", 0.45)), event_threshold=float(spec.get("event_threshold", 0.5)),
                                  use_intensity=bool(spec.get("use_intensity", False)))
    raise ValueError(f"unknown style_director.type {kind!r}")
