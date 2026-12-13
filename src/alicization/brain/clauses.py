"""Streaming clause segmentation for low-latency TTS hand-off.

The language model streams text; we cut it into speakable fragments and hand each to TTS:
  * A fragment ends at a sentence terminator (ASCII or CJK fullwidth sentence-end marks) or at a
    clause comma once the fragment holds at least ``min_chars_at_comma`` characters.
  * The first fragment targets at most ``first_fragment_tokens`` tokens before cutting at the next
    comma/terminator (never mid-word).
  * Bracket tags leaked by the LLM are stripped before hand-off to TTS.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

TERMINATORS = "\u3002\uff01\uff1f!?\u2026\u2025"
COMMAS = "\u3001\uff0c,"
KNOWN_TAGS = {"happy", "sad", "angry", "surprised", "laugh", "sigh", "cry", "whisper"}
TAG_RE = re.compile(r"\[([a-z]+)\]")


@dataclass
class Fragment:
    text: str
    index: int
    token_count: int
    final: bool = False  # last fragment of the response


@dataclass
class ClauseSegmenter:
    first_fragment_tokens: int = 8
    min_chars_at_comma: int = 6
    min_chars_forced: int = 12
    move_leading_tag: bool = True
    _buf: str = ""
    _tokens_in_buf: int = 0
    _index: int = 0
    _carry_tag: str = ""
    _emitted_any: bool = False

    def push(self, piece: str, n_tokens: int = 1) -> list[Fragment]:
        """Feed a streamed piece of text (``n_tokens`` tokens it represents)."""
        self._buf += piece
        self._tokens_in_buf += n_tokens
        out: list[Fragment] = []
        while True:
            cut = self._find_cut()
            if cut is None:
                break
            out.append(self._emit(self._buf[:cut], final=False))
            self._buf = self._buf[cut:]
            self._tokens_in_buf = 0
        return out

    def flush(self) -> list[Fragment]:
        out: list[Fragment] = []
        text = self._buf.strip()
        self._buf = ""
        if text or self._carry_tag:
            out.append(self._emit(text, final=True))
        else:
            # mark the previously emitted fragment as final by emitting an empty final marker
            out.append(Fragment("", self._index, 0, final=True))
        self._tokens_in_buf = 0
        return out

    # -- internals --
    def _find_cut(self) -> int | None:
        buf = self._buf
        first = not self._emitted_any
        for i, ch in enumerate(buf):
            if ch in TERMINATORS or (ch == "." and _dot_terminates(buf, i)):
                # include consecutive terminators (e.g. "!?", "...")
                j = i + 1
                while j < len(buf) and buf[j] in TERMINATORS:
                    j += 1
                if j == len(buf):
                    return None  # wait: more terminators or a tag may follow
                return j
            if ch in COMMAS:
                visible = len(TAG_RE.sub("", buf[: i + 1]))
                if visible >= self.min_chars_at_comma or (first and self._tokens_in_buf >= self.first_fragment_tokens):
                    return i + 1
        return None

    def _emit(self, raw: str, final: bool) -> Fragment:
        text = self._carry_tag + raw
        self._carry_tag = ""
        # The understanding model must not control the TTS: every bracket tag it leaks is removed
        # here; the style director (brain/style_director.py) decides emotion/event tags later.
        text = TAG_RE.sub("", text)
        frag = Fragment(text.strip(), self._index, self._tokens_in_buf, final=final)
        self._index += 1
        self._emitted_any = True
        return frag


def _dot_terminates(buf: str, i: int) -> bool:
    """An ASCII period ends an (English) sentence only when followed by whitespace or the end of the
    text so far (the caller then waits for more); "3.5" and "e.g." never cut."""
    j = i + 1
    return j == len(buf) or buf[j].isspace() or buf[j] in TERMINATORS


def split_tag_prefix(text: str) -> tuple[str | None, str]:
    """Return (emotion_tag or None, text) if ``text`` starts with a known emotion tag."""
    m = TAG_RE.match(text)
    if m and m.group(1) in KNOWN_TAGS:
        return m.group(1), text[m.end():]
    return None, text
