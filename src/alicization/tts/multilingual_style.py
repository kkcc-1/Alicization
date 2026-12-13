"""Emotion for the multilingual voice (Fish S2-Pro base, ``alicization_worker --base-only``): tags and per-emotion voices.

Chinese / English clauses go to the base model, which has no Japanese fine-tune. Until 2026-11-12 they were sent as
plain text with one calm reference clip per language. Two independent ways to carry the style director's emotion
there, each switched on per language in ``tts.multilingual_style``:

* **tags** (``tag_languages``): the base reads ``[tag]`` control text of its own (model card: ``[angry]``, ``[sad]``,
  ``[surprised]``, ``[excited]``, ``[laughing]``, ... free-form). The director's emotion goes in front of the line and
  its events stay in place under the configured tag words. Measured 2026-11-12 with the calm references: no effect.
* **emotion voices** (``voice_languages``): the clause is read with a reference clip of the same voice in that
  emotion (``tts.voices.<lang>.emotions.<emotion>``, e.g. a ``voice_dir`` with ref.wav + ref.txt); an emotion without
  its own clip keeps the calm reference. The base model copies the reference's delivery much more than it follows
  a tag.

::

    tts:
      voices:
        zh:
          voice_dir: .../voices/test_voice/zh       # calm reference (as before)
          emotions:
            joy: {voice_dir: .../refs/zh/joy}
            anger: {voice_dir: .../refs/zh/anger}
      multilingual_style:
        tag_languages: [zh, en]   # clauses of these languages get tags ([] = plain text, the default)
        voice_languages: [zh]     # clauses of these languages may switch to an emotion reference ([] = calm only)
        context_languages: [zh]   # clauses of these languages continue their sentence in the multilingual worker
                                  # (controller.tts_sentence_mode: continue; [] = independent requests, the default)
        min_prob: 0.45            # tagger probability below which a clause keeps the calm voice / gets no tag
        tags: {joy: happy, anger: angry, sadness: sad, surprise: surprised}   # emotion -> tag word
        events: {laugh: laugh, sigh: sigh}   # director event -> tag word; events not listed are dropped

``context_languages`` keeps the voice across a reference switch: like the Japanese voice in continue mode, a clause
continues the earlier clauses of its sentence (their text and generated codes), so the base model hears the voice it
used a moment ago; measured 2026-11-12 it also pulls a calm -> emotional switch back toward calm.

Guard (tags, voices): the emotion counts only when the learned tagger predicted it for this very clause with at least
``min_prob`` (``RenderedClause.emotion_prob``); an emotion carried over from the previous clause, a persona default or
the rule director (no probability) changes nothing. With tags on, the text is the director's text (tags the brain may
have leaked are already stripped); with tags off the clause text goes out exactly as before. Measurements and limits:
internal architecture, section 多语言音色的情感.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping

from alicization.brain.style_director import RenderedClause

TAG_RE = re.compile(r"\[([^\]]*)\]")
DEFAULT_TAGS = {"joy": "happy", "anger": "angry", "sadness": "sad", "surprise": "surprised"}   # = the Japanese voice
DEFAULT_EVENTS = {"laugh": "laugh", "sigh": "sigh"}
KEYS = {"tag_languages", "voice_languages", "context_languages", "min_prob", "tags", "events"}


def _langs(v: Any) -> frozenset[str]:
    if isinstance(v, str):
        v = [v]
    return frozenset(str(x) for x in (v or []))


@dataclass
class MultilingualStyle:
    tag_languages: frozenset[str] = frozenset()
    voice_languages: frozenset[str] = frozenset()
    context_languages: frozenset[str] = frozenset()
    min_prob: float = 0.45
    tags: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_TAGS))
    events: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_EVENTS))

    @classmethod
    def from_config(cls, spec: Mapping[str, Any] | None) -> "MultilingualStyle":
        spec = dict(spec or {})
        unknown = set(spec) - KEYS
        if unknown:
            raise ValueError(f"tts.multilingual_style: unknown keys {sorted(unknown)} (known: {sorted(KEYS)})")
        tags = {str(k): str(v) for k, v in (spec.get("tags") or DEFAULT_TAGS).items()}
        events = spec.get("events", DEFAULT_EVENTS)
        if isinstance(events, (list, tuple)):          # [laugh, sigh] = keep these, same tag word
            events = {str(e): str(e) for e in events}
        return cls(tag_languages=_langs(spec.get("tag_languages")), voice_languages=_langs(spec.get("voice_languages")),
                   context_languages=_langs(spec.get("context_languages")),
                   min_prob=float(spec.get("min_prob", 0.45)), tags=tags,
                   events={str(k): str(v) for k, v in (events or {}).items()})

    def tags_on(self, lang: str) -> bool:
        return lang in self.tag_languages

    def voices_on(self, lang: str) -> bool:
        return lang in self.voice_languages

    def context_on(self, lang: str) -> bool:
        return lang in self.context_languages

    def confident(self, rendered: RenderedClause, emotion: str | None) -> str | None:
        """``emotion`` if the director predicted it for this clause with at least ``min_prob``, else None.
        ``emotion`` is what the controller settled on (the director's, possibly rewritten by the sentence tracker)."""
        prob = rendered.emotion_prob
        if emotion is not None and emotion == rendered.emotion and prob is not None and prob >= self.min_prob:
            return emotion
        return None

    def voice(self, voice: Mapping[str, Any], lang: str, rendered: RenderedClause,
              emotion: str | None) -> tuple[Mapping[str, Any], str | None]:
        """(reference entry to use, emotion whose reference it is or None): the language's calm entry unless emotion
        voices are on for ``lang``, the emotion is confident and ``voice['emotions']`` has a clip for it."""
        if not self.voices_on(lang):
            return voice, None
        e = self.confident(rendered, emotion)
        alt = ((voice.get("emotions") or {}).get(e) or {}) if e else {}
        if alt.get("reference_audio") and alt.get("reference_text"):
            return alt, e
        return voice, None

    def render(self, rendered: RenderedClause, emotion: str | None) -> tuple[str, str | None]:
        """(control text for the multilingual voice, emotion that was tagged or None)."""
        def event(m: re.Match[str]) -> str:
            word = self.events.get(m.group(1))
            return f"[{word}]" if word else ""

        text = TAG_RE.sub(event, rendered.text).strip()
        e = self.confident(rendered, emotion)
        if e is not None and e in self.tags and text:
            return f"[{self.tags[e]}]" + text, e
        return text, None
