"""Pronunciation dictionary for the Japanese voice.

The TTS reads kanji by itself and can get rare proper nouns wrong (e.g. an unusual reading for a compound noun). ``tts.readings`` in the pipeline config maps a written form
to the text the voice should be given instead, usually kana for the part it misreads::

    tts:
      readings:
        武蔵小杉: むさしこすぎ

Only the text handed to the Japanese TTS worker changes; the reply text shown on the page, kept in the history and
sent to the memory stays as the model wrote it. Longer keys win over shorter ones (e.g. compound before prefix), and the
replacement is a single pass, so a value is never rewritten by another entry.
"""

from __future__ import annotations

import re
from typing import Mapping


class Readings:
    def __init__(self, table: Mapping[str, str] | None = None):
        self.table = {str(k): str(v) for k, v in (table or {}).items() if str(k) and v is not None}
        keys = sorted(self.table, key=len, reverse=True)
        self._re = re.compile("|".join(re.escape(k) for k in keys)) if keys else None

    def __bool__(self) -> bool:
        return self._re is not None

    def apply(self, text: str) -> tuple[str, list[str]]:
        """(text for the voice, the written forms that were replaced, in order of appearance)."""
        if self._re is None or not text:
            return text, []
        hit: list[str] = []

        def sub(m: re.Match[str]) -> str:
            hit.append(m.group(0))
            return self.table[m.group(0)]

        return self._re.sub(sub, text), hit
