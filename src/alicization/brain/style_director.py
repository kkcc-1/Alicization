"""Style director: render plain reply text into Alice TTS control text (emotion / event tags).

Design principle: the understanding model only produces plain dialogue text; the
decision of *how* to say it (emotion tag, intensity, events like [laugh]) lives in this separate
module, so it can be swapped (rules -> small LLM -> learned tagger -> inside the TTS model) without
touching the understanding model or its prompt.

Interface
    director.render(clause_text, ctx) -> RenderedClause(text, emotion, intensity, events)
  ``text`` is what goes to the TTS worker (clean of any bracket tags the understanding model may
  have leaked), ``emotion`` is one of Alice-TTS's whole-line emotions (joy/anger/sadness/surprise/None),
  ``intensity`` a preset name or None.

Baseline implementation: ``RuleStyleDirector`` (zero latency, deterministic, unit-testable):
  * strips every bracket tag from the input,
  * lexicon + punctuation cues per clause, with a short memory so consecutive clauses keep a stable
    emotion unless a strong cue flips it,
  * inserts [laugh] before laughter onomatopoeia (あはは/ふふ/えへへ), [sigh] for はぁ…/ふぅ,
  * never emits [whisper] (needs CFG guidance; left to experiments).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

TAG_RE = re.compile(r"\[[^\]]*\]")
EMOTIONS = ("joy", "anger", "sadness", "surprise")

JOY_WORDS = ("嬉し", "うれし", "楽し", "たのし", "やった", "最高", "すごい", "すてき", "素敵", "好き", "大好き", "いいね",
             "わーい", "よかった", "やったー", "ありがと", "面白", "おもしろ", "ワクワク", "わくわく", "えへへ", "ふふ", "あはは")
SAD_WORDS = ("悲し", "かなし", "寂し", "さみし", "つらい", "辛い", "ごめん", "残念", "泣", "しょんぼり", "落ち込", "疲れ",
             "だるい", "痛い", "こわい", "怖い", "不安")
ANGER_WORDS = ("怒", "むかつく", "ムカつく", "許さない", "ひどい", "最悪", "うざい", "やめて", "ふざけ", "もう！")
SURPRISE_WORDS = ("えっ", "ええっ", "本当", "ほんと", "マジ", "まじ", "びっくり", "うそ", "嘘", "なんで", "まさか", "信じられない", "すごっ")
LAUGH_RE = re.compile(r"(あはは+|あっはっは|えへへ+|うふふ+|ふふ+っ?|くすくす|にゃはは|わはは+)")
SIGH_RE = re.compile(r"(はぁ+[…。、]?|ふぅ+[…。、]?|やれやれ)")


@dataclass
class RenderContext:
    user_text: str | None = None          # transcript / understanding of the user's turn, if known
    user_emotion: str | None = None       # paralinguistic cue from the understanding model, if any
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
    # the tagger's probability of ``emotion`` for this clause; None when the emotion was not predicted for it
    # (rules, sticky from the previous clause, persona default)
    emotion_prob: float | None = None


class StyleDirector:
    def render(self, clause: str, ctx: RenderContext) -> RenderedClause:  # pragma: no cover - interface
        raise NotImplementedError


class RuleStyleDirector(StyleDirector):
    def __init__(self, default_emotion: str | None = None, sticky: bool = True, events: object = None):
        self.default = default_emotion
        self.sticky = sticky
        self.events = event_names(events)          # the vocal events it may place (None = all it knows)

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
        if "！" in text or "!" in text:
            s["joy"] += 1 if s["anger"] == 0 and s["surprise"] == 0 else 0
        if text.startswith(("えっ", "ええ", "え、", "え？")) or "？！" in text or "!?" in text:
            s["surprise"] += 2
        if "…" in text or "……" in text:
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
        # events: laughter / sigh markers placed where the onomatopoeia occurs
        def add_laugh(m: re.Match[str]) -> str:
            events.append("laugh")
            return "[laugh]" + m.group(0)
        if "laugh" in self.events:
            text = LAUGH_RE.sub(add_laugh, text, count=1)
        if not events and "sigh" in self.events:
            m = SIGH_RE.search(text)
            if m and emotion in (None, "sadness"):
                events.append("sigh")
                text = text[: m.start()] + "[sigh]" + text[m.start():]
        # Alice-TTS rejects intensity together with inline event tags; keep intensity None for now
        return RenderedClause(text=text, emotion=emotion, intensity=None, events=events, reason=reason)


def alice_emotion_name(e: str | None) -> str | None:
    """Map director emotion names onto the emotts API (joy/anger/sadness/surprise are accepted as-is)."""
    return e


# ---------------------------------------------------------------------------------------------------
# v2: learned multilingual style tagger (alicization.style_tagger, kkcc-x/Alice-Live:style-tagger).
# Text in, Alice-TTS controls out; the understanding model is still not involved.
# ---------------------------------------------------------------------------------------------------

INTENSITY_PRESET = {"low": "weak", "medium": None, "high": "strong"}   # Alice-TTS intensity presets
EVENTS = ("laugh", "sigh", "cry")                                      # the vocal events the tagger can call for


def event_names(value: object) -> tuple[str, ...]:
    """``style_director.events``: the vocal events a clause may carry. Not given: all of them. A list names the
    ones kept (``[]`` keeps none); anything else, or a name the tagger does not have, is a configuration error."""
    if value is None:
        return EVENTS
    if not isinstance(value, (list, tuple)) or any(not isinstance(x, str) for x in value):
        raise ValueError(f"style_director.events must be a list of event names {list(EVENTS)}, got {value!r}")
    unknown = sorted(set(value) - set(EVENTS))
    if unknown:
        raise ValueError(f"style_director.events: unknown event name(s) {unknown}; known: {list(EVENTS)}")
    return tuple(e for e in EVENTS if e in value)


class ModelStyleDirector(StyleDirector):
    """Style Director backed by the learned tagger.

    ``predictor(text) -> {"emotion", "emotion_prob", "intensity", "events"}`` is injectable for tests;
    by default it is ``StyleTagger.predict`` on CPU. Decisions:
      * emotion ``neutral`` -> None (untagged line); a low-confidence switch keeps the previous clause's
        emotion within a response (``min_prob``), so a reply does not flicker between emotions;
      * intensity low/high -> Alice-TTS presets weak/strong, medium -> default; dropped when the clause carries an
        event tag or no emotion (both unsupported by Alice-TTS V1). Off by default: with the CUDA-graph compiled
        TTS worker a nonzero steering alpha triggers a ~45 s recompile per (emotion, preset) on first use;
      * events: [laugh] goes before laughter onomatopoeia when present, else at the clause start; [sigh]/[cry]
        at the clause start. ``events`` names the ones that are kept (all by default): one left out is never
        put into the text, so the clause is spoken as plain words.
    """

    def __init__(self, run_dir: str | None = None, device: str = "cpu", threads: int = 4, min_prob: float = 0.45,
                 event_threshold: float = 0.5, use_intensity: bool = False, predictor=None,
                 events: list[str] | tuple[str, ...] | None = None):
        self.events = event_names(events)    # (first: a wrong list is reported before the tagger is loaded)
        self.min_prob = min_prob
        self.event_threshold = event_threshold
        self.use_intensity = use_intensity
        if predictor is None:
            from alicization.style_tagger.infer import StyleTagger  # heavy import, only when used

            tagger = StyleTagger(run_dir, device=device, threads=threads)
            predictor = lambda text: tagger.predict([text], event_threshold=event_threshold)[0]  # noqa: E731
            for warm in ("こんにちは。", "えっ、本当？それはびっくりしたなあ。"):   # first inference pays lazy init (seconds)
                predictor(warm)
        self.predict = predictor

    @staticmethod
    def strip_tags(text: str) -> str:
        return TAG_RE.sub("", text).strip()

    def predict_clean(self, clause: str) -> tuple[str, dict | None]:
        """Pure stateless model inference on tag-stripped clause text (safe to prefetch ahead of ``prev_emotion``)."""
        text = self.strip_tags(clause)
        if not text:
            return "", None
        return text, self.predict(text)

    def render_from_prediction(self, text: str, p: dict | None, ctx: RenderContext) -> RenderedClause:
        """Apply sequential sticky-emotion, inline event placement, and intensity rules to a precomputed prediction."""
        if not text or p is None:
            return RenderedClause(text=text, emotion=None, reason="empty")
        emotion: str | None = p["emotion"] if p["emotion"] in EMOTIONS else None
        reason = f"model:{p['emotion']}@{p.get('emotion_prob', 0):.2f}"
        if emotion is not None and p.get("emotion_prob", 1.0) < self.min_prob and ctx.prev_emotion:
            emotion, reason = ctx.prev_emotion, reason + ":sticky"
        events: list[str] = []
        for ev in p.get("events", []):
            if ev not in self.events:
                continue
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

    def render(self, clause: str, ctx: RenderContext) -> RenderedClause:
        text, p = self.predict_clean(clause)
        return self.render_from_prediction(text, p, ctx)


def build_director(spec: dict | None, default_emotion: str | None = None) -> StyleDirector:
    """``style_director`` config section -> director. ``{type: rules}`` or
    ``{type: model, run_dir: 'kkcc-x/Alice-Live:style-tagger', device: cpu, threads: 4, min_prob: 0.45, use_intensity: false}``.
    ``events: [sigh, cry]`` keeps only those vocal events (see ``event_names``), with either type: a deployment
    that does not want laughter leaves ``laugh`` out."""
    spec = spec or {}
    kind = (spec.get("type") or "rules").strip().lower()
    if kind == "rules":
        return RuleStyleDirector(default_emotion, sticky=bool(spec.get("sticky", True)), events=spec.get("events"))
    if kind == "model":
        run_dir = (spec.get("run_dir") or "").strip() or "kkcc-x/Alice-Live:style-tagger"
        return ModelStyleDirector(run_dir=run_dir, device=spec.get("device", "cpu"), threads=int(spec.get("threads", 4)),
                                  min_prob=float(spec.get("min_prob", 0.45)), event_threshold=float(spec.get("event_threshold", 0.5)),
                                  use_intensity=bool(spec.get("use_intensity", False)), events=spec.get("events"))
    raise ValueError(f"unknown style_director.type {kind!r}")
