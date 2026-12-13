"""Pronunciation dictionary for TTS text rewriting.

``tts.readings`` in the pipeline config maps written forms to custom pronunciation spellings
sent only to the TTS worker while preserving the original text in conversation history::

    tts:
      readings:
        ACME: ack-me

Longer keys win over shorter ones, and replacement is single-pass so replacement values are
never rewritten by another entry.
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
        """Return ``(rewritten_text, matched_written_forms)`` in order of appearance."""
        if self._re is None or not text:
            return text, []
        hit: list[str] = []

        def sub(m: re.Match[str]) -> str:
            hit.append(m.group(0))
            return self.table[m.group(0)]

        return self._re.sub(sub, text), hit
