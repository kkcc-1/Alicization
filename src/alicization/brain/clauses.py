"""Streaming clause segmentation for Japanese TTS hand-off.

The understanding model streams text; we cut it into *speakable fragments* and hand each to TTS.
Rules (docs/plan §2, §3.3.2):
  * A fragment ends at a sentence terminator (。！？!?…‥) or at a clause comma (、，) once the
    fragment already holds >= ``min_chars_at_comma`` characters.
  * The first fragment aims at <= ``first_fragment_tokens`` tokens: once that many tokens have
    arrived we cut at the *next* comma/terminator (never mid-word), unless what stands before the
    comma is only an interjection. We never cut a fragment that has no terminator and fewer than
    ``min_chars_forced`` chars unless the stream ends.
  * Alice-TTS tags ``[happy]`` etc. travel with the fragment they precede; a tag at the very start of
    the first fragment is moved to the second fragment (the first fragment uses the default
    emotion), per the latency plan. Unknown bracket tags are stripped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from alicization.tts.length import is_short

TERMINATORS = "。！？!?…‥"
COMMAS = "、，,"
KNOWN_TAGS = {"happy", "sad", "angry", "surprised", "laugh", "sigh", "cry", "whisper"}
TAG_RE = re.compile(r"\[([a-z]+)\]")
_MONTH_NAMES = (
    r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|"
    r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?"
)
_DATE_ORDINAL_TAIL_RE = re.compile(rf"\b(?:{_MONTH_NAMES})\s+\d{{1,2}}(?:st|nd|rd|th)?$")
_YEAR_HEAD_RE = re.compile(r"^\s*(?:19|20)\d{2}\b")
_UNSPACED_DATE_COMMA_RE = re.compile(rf"\b((?:{_MONTH_NAMES})\s+\d{{1,2}}(?:st|nd|rd|th)?),((?:19|20)\d{{2}})\b")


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
                # include consecutive terminators (e.g. "！？", "……")
                j = i + 1
                while j < len(buf) and buf[j] in TERMINATORS:
                    j += 1
                if j == len(buf):
                    return None  # wait: more terminators or a tag may follow
                return j
            if ch in COMMAS and _comma_terminates(buf, i):
                visible = len(TAG_RE.sub("", buf[: i + 1]))
                if visible >= self.min_chars_at_comma:
                    return i + 1
                # The first fragment may be cut earlier, to be heard sooner, but never down to a bare interjection
                # (「好嘞，」): the voice model does not reliably end a clause that short (tts/length.py).
                if first and self._tokens_in_buf >= self.first_fragment_tokens and not is_short(TAG_RE.sub("", buf[:i])):
                    return i + 1
        return None

    def _emit(self, raw: str, final: bool) -> Fragment:
        text = self._carry_tag + raw
        self._carry_tag = ""
        # The understanding model must not control the TTS: every bracket tag it leaks is removed
        # here; the style director (brain/style_director.py) decides emotion/event tags later.
        text = normalize_spoken_punctuation(TAG_RE.sub("", text))
        frag = Fragment(text.strip(), self._index, self._tokens_in_buf, final=final)
        self._index += 1
        self._emitted_any = True
        return frag


def _comma_terminates(buf: str, i: int) -> bool:
    """CJK commas always split; ASCII ',' never splits inside thousand-grouped numbers ($1,800) or
    between a spoken date day and 4-digit year (March 22nd, 2027)."""
    if buf[i] != ",":
        return True
    if i > 0 and buf[i - 1].isdigit():
        if i + 1 == len(buf) or buf[i + 1].isdigit():
            return False
    if _DATE_ORDINAL_TAIL_RE.search(buf[:i]):
        tail = buf[i + 1:]
        if not tail.strip() or _YEAR_HEAD_RE.match(tail):
            return False
    return True


def normalize_spoken_punctuation(text: str) -> str:
    """Insert a space after an unspaced English date comma ('March 22nd,2027' -> 'March 22nd, 2027')
    so TTS does not stutter on merged ordinal-year tokens."""
    if "," not in text:
        return text
    return _UNSPACED_DATE_COMMA_RE.sub(r"\1, \2", text)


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
