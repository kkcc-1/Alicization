"""Spoken-text processor, control/tool-call filter, and safe segment boundary detection.

``SpokenText`` (with ``spoken_v2=True``) is ported from ``fish-realtime/think_while_speaking``:
  * strips paired CommonMark emphasis ``*`` / ``_`` while preserving math operators ``2**3``, ``x*y``
    and ASCII identifiers ``snake_case``;
  * strips headings ``#`` and list markers at line start while preserving standalone numeric answers;
  * strips Markdown tables ONLY after confirming a separator row (``|---|``), preserving literal pipes
    such as ``|x| + |y|`` verbatim, with chunk-split == whole-push invariance;
  * strips inline backticks and turns line breaks into natural pauses.

``SpokenPipeline`` chains:
  ReasoningSpanFilter (suppresses private ``<think>...</think>`` and custom reasoning spans before any
  tool recognition) -> ToolStreamFilter (withholds XML / Hermes ``<tool_call>``) -> ControlFilter
  (strips leaked ``<|im_end|>``, ``</think>``, ``<think>`` etc.) -> optional MathSpeech -> SpokenText
  -> WordSpace.
"""

from __future__ import annotations

import copy
import json
import math
import re
import unicodedata
from typing import Any

from alicization.brain.chat_messages import parse_raw_tool_call
from alicization.brain.tws.config import validate_think_delimiters
from alicization.brain.tws.mathspeech import SPACE, MathSpeech, WordSpace

ASCII_WORD = re.compile(r"[A-Za-z0-9_]")
ASCII_ALNUM = re.compile(r"[A-Za-z0-9]")

LINE_MARKER = re.compile(r"[ \t]*(?:#{1,6}[ \t]+|[-*+][ \t]+|\d{1,3}[.)][ \t]+)")
MARKER_START = re.compile(r"[ \t]*(?:#{1,6}|[-*+]|\d{1,3}[.)]?)?")
NUM2_START_RE = re.compile(r"^[ \t]*2[.)][ \t]+")
NUM2_PREFIX_RE = re.compile(r"^[ \t]*(?:2[.)]?)?$")
TABLE_SEP_RE = re.compile(
    r"^[ \t]*(?:\|[ \t]*:?-{2,}:?[ \t]*\|[ \t]*|\|?[ \t]*:?-{2,}:?[ \t]*(?:\|[ \t]*:?-{2,}:?[ \t]*)+\|?[ \t]*)$"
)
TABLE_SEP_PREFIX_RE = re.compile(r"^[ \t]*\|?[ \t]*[:\-| \t]+$")
TABLE_ROW_RE = re.compile(r"^[ \t]*\|(?:[^|\n]*\|)+[ \t]*$")
TABLE_ROW_START_RE = re.compile(r"^[ \t]*\|(?!>)")
TABLE_HEADER_MAX = 256
NO_PAUSE_AFTER = set("，。！？；：、")
SPACE_AFTER = set(",.!?;:")

SEGMENT_PUNCT = "，。！？；：、,!?;:"     # plus "." when safe (not 3.14 / Dr. / a.com), "," not 3,000, ":" not 12:30 / http://
SENTENCE_END = "。！？!?"
OPENER_CLAUSE_PUNCT = ",，、;；"
_URL_SCHEME_PREFIXES = ("http", "https", "ftp", "file")
_LIST_NUMBER_LINE_RE = re.compile(r"(?:^|\n)[ \t]*\d{1,3}$")


def _in_url_token(prefix: str) -> bool:
    """True when the current non-whitespace token in ``prefix`` starts with a URL scheme (e.g. ``https://example``)."""
    tok = prefix.rsplit(None, 1)[-1].lstrip("(\"'“‘「[") if prefix and not prefix[-1].isspace() else ""
    low = tok.lower()
    return low.startswith(("http://", "https://", "ftp://", "www."))

DEFAULT_CONTROL_SPELLING: tuple[str, ...] = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<think>",
    "</think>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|audio_pad|>",
    "[TWS_PARTIAL]",
    "[TWS_FINAL]",
)

# XML tool calls emitted by Qwen3.5/3.6/3.8 (qwen3_coder) and Realtime1-Mini-Thinker
_TOOL_MARKS = ("<tool_call>", "<function=")
_XML_TOOL_BLOCK = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
_XML_FUNCTION = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.S)
_XML_PARAMETER = re.compile(r"<parameter=([^>]+)>\n?(.*?)\n?</parameter>", re.S)
_XML_WORDS = {"true": ("boolean", True), "false": ("boolean", False), "null": ("null", None), "none": ("null", None)}


def _punct(ch: str) -> bool:
    return unicodedata.category(ch)[0] in "PS"


def speakable(text: str) -> bool:
    """True when ``text`` has at least one alphanumeric / CJK character (not only punctuation or spaces)."""
    return any(ch.isalnum() for ch in text)


def segment_mark_positions(text: str, before: str = "", marks: str = SEGMENT_PUNCT) -> list[int]:
    """Return all indices just after safe punctuation marks in ``text``, in ascending order.

    Protects decimals (``3.14``, ``1.``), domain/version dots (``example.com``), title abbreviations
    (``Dr.``, ``Mr.``), thousands-grouped commas (``3,000``), time colons (``12:30``), and URL scheme
    colons (``http://``, ``https://``).
    """
    out: list[int] = []
    full = before + text
    off = len(before)
    n = len(text)
    for i, ch in enumerate(text):
        if ch not in marks and ch != ".":
            continue
        pos = off + i
        prev_digit = pos > 0 and full[pos - 1].isdigit()
        nxt = text[i + 1] if i + 1 < n else ""
        if ch == ".":
            if prev_digit:
                continue
            if nxt and nxt.isalnum():
                continue
            if not nxt and _in_url_token(full[:pos]):
                continue
            if _OPENER_TITLE_ABBREV_RE.search(full[:pos]):
                continue
        elif ch == ",":
            if prev_digit and (not nxt or nxt.isdigit()):
                continue
        elif ch == ":":
            if prev_digit and (not nxt or nxt.isdigit()):
                continue
            if nxt == "/":
                continue
            if not nxt and full[:pos].lower().endswith(_URL_SCHEME_PREFIXES):
                continue
        out.append(i + 1)
    return out


def last_segment_mark(text: str, before: str = "", marks: str = SEGMENT_PUNCT) -> int:
    """Index just after the last safe punctuation mark in ``text`` (0 if none)."""
    positions = segment_mark_positions(text, before, marks)
    return positions[-1] if positions else 0


# Title/label abbreviations always followed by a name/number (do not end a sentence)
_OPENER_TITLE_ABBREV_RE = re.compile(
    r"(?:^|[\s(\"'“‘])(?:mr|mrs|ms|dr|prof|st|vs|fig|no|vol)$",
    re.IGNORECASE,
)
# Abbreviations that may appear at the end of a clause/sentence (e.g. "etc. The answer is B.")
_OPENER_CLAUSE_ABBREV_RE = re.compile(
    r"(?:^|[\s(\"'“‘])(?:etc|jr|sr|ph\.d|(?:[a-z]\.){1,3}[a-z])$",
    re.IGNORECASE,
)
_OPENER_MULTI_DOT_START_RE = re.compile(r"(?:^|[\s(\"'“‘])(?:[eipau]|ph)$", re.IGNORECASE)
_CLOSING_TRAIL = "\"'”’）)」』】]"


def control_spellings_for_config(cfg: Any) -> tuple[str, ...]:
    """Return deduplicated control spellings derived from ``DEFAULT_CONTROL_SPELLING`` plus custom config tags."""
    items = list(DEFAULT_CONTROL_SPELLING)
    for attr in ("im_start", "im_end", "think_open", "think_close"):
        val = getattr(cfg, attr, "")
        if isinstance(val, str) and val and val not in items:
            items.append(val)
    return tuple(items)


def first_sentence_end(text: str, before: str = "") -> int:
    """Index just after the first sentence-ending mark in ``text`` (-1 if none)."""
    for i, ch in enumerate(text):
        if ch in SENTENCE_END or (ch == "." and not (before + text[:i])[-1:].isdigit()):
            return i + 1
    return -1


def _is_cjk(ch: str) -> bool:
    return ("\u3040" <= ch <= "\u30ff") or ("\u3400" <= ch <= "\u9fff")


def _pair_closed(text: str, opener: str, closer: str) -> bool:
    depth = 0
    for ch in text:
        if ch == opener:
            depth += 1
        elif ch == closer and depth > 0:
            depth -= 1
    return depth == 0


def _quotes_and_md_balanced(cand: str) -> bool:
    """Hold-aware balance check so openers never cut inside unclosed quotes, parens, bold, or code spans."""
    return (
        cand.count('"') % 2 == 0
        and _pair_closed(cand, "“", "”")
        and _pair_closed(cand, "「", "」")
        and _pair_closed(cand, "『", "』")
        and _pair_closed(cand, "（", "）")
        and _pair_closed(cand, "(", ")")
        and cand.count("**") % 2 == 0
        and cand.count("`") % 2 == 0
    )


def _advance_closing_trail(text: str, pos: int) -> int:
    """Advance past trailing closing quotes/brackets and balanced closing Markdown (`**`, `` ` ``)."""
    n = len(text)
    end = pos
    while end < n:
        if text[end] in _CLOSING_TRAIL:
            end += 1
        elif text.startswith("**", end) and text[:end].count("**") % 2 == 1:
            end += 2
        elif text[end] == "`" and text[:end].count("`") % 2 == 1:
            end += 1
        else:
            break
    return end


def find_opener_sentence_end(text: str, *, final: bool = False) -> int:
    """Return index just after the first completed sentence end in ``text``, or -1 while ambiguous.

    Three-state lookahead (boundary / not-boundary / need-more) handling decimals (``3.14``),
    domains/versions (``example.com``, ``v2.0``), list prefixes (``1.``), title vs clause-ending
    abbreviations (``Mr. Smith`` vs ``etc. The answer is B.``), ASCII/Unicode ellipses, trailing
    closing quotes/brackets, and hold-aware quote/Markdown balance.
    """
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        # Ellipsis runs: ASCII (".." / "...") or Unicode ("…" / "……")
        if ch == "\u2026" or (ch == "." and i + 1 < n and text[i + 1] == "."):
            j = i
            while j < n and text[j] in (".", "\u2026"):
                j += 1
            end_trail = _advance_closing_trail(text, j)
            k = end_trail
            while k < n and text[k].isspace():
                k += 1
            if k == n:
                if final and _quotes_and_md_balanced(text[:end_trail]):
                    return end_trail
                return -1
            nxt = text[k]
            # Stop at ellipsis when followed by uppercase/digit/CJK (with or without whitespace)
            if (nxt.isupper() or nxt.isdigit() or _is_cjk(nxt)) and _quotes_and_md_balanced(text[:end_trail]):
                return end_trail
            i = j
            continue
        if ch in SENTENCE_END or ch == ".":
            if ch == ".":
                if i == n - 1 and not final:
                    return -1
                # Decimal point / domain / file extension / version (e.g. "3.14", "example.com", "v2.0")
                if i + 1 < n and text[i + 1].isalnum():
                    i += 1
                    continue
                prefix = text[:i]
                # Numbered list prefix at line start ("1. First")
                if _LIST_NUMBER_LINE_RE.search(prefix):
                    i += 1
                    continue
                # Title abbreviations ("Mr.", "Dr.", ...) continue into the following noun/number
                if _OPENER_TITLE_ABBREV_RE.search(prefix):
                    i += 1
                    continue
                # Hold/skip first dot of multi-period abbreviations ("e.g.", "i.e.", "a.m.", "p.m.", "U.S.", "Ph.D.")
                if _OPENER_MULTI_DOT_START_RE.search(prefix):
                    if i + 1 < n and text[i + 1].isalpha():
                        i += 1
                        continue
                # Clause-ending abbreviations ("etc.", "e.g.", "i.e.", "a.m.", ...): stop if followed by new sentence!
                if _OPENER_CLAUSE_ABBREV_RE.search(prefix):
                    end_trail = _advance_closing_trail(text, i + 1)
                    k = end_trail
                    while k < n and text[k].isspace():
                        k += 1
                    if k == n:
                        if final and _quotes_and_md_balanced(text[:end_trail]):
                            return end_trail
                        return -1
                    # If followed by whitespace + uppercase/digit/CJK new sentence, stop at abbreviation end (R10-P3-03)
                    if (
                        k > end_trail
                        and (text[k].isupper() or text[k].isdigit() or _is_cjk(text[k]))
                        and _quotes_and_md_balanced(text[:end_trail])
                    ):
                        return end_trail
                    i += 1
                    continue
            if i == n - 1 and not final:
                return -1
            end = _advance_closing_trail(text, i + 1)
            if end == n and not final and not _quotes_and_md_balanced(text[:end]):
                return -1
            if _quotes_and_md_balanced(text[:end]):
                return end
            i = end
            continue
        i += 1
    return -1


def find_opener_clause_end(
    text: str,
    *,
    final: bool = False,
    min_chars: int = 4,
    prefer_last: bool = False,
) -> int:
    """Return index just after a safe balanced clause boundary in ``text``, or -1 if none.

    Protects thousands-grouped numbers (``3,000``), abbreviation commas (``e.g.,``), trailing
    unconfirmed characters while streaming, and unclosed quotes/brackets/Markdown spans.
    """
    n = len(text)
    best = -1
    min_len = max(1, int(min_chars))
    for i, ch in enumerate(text):
        if ch not in OPENER_CLAUSE_PUNCT:
            continue
        if i == n - 1 and not final:
            break
        if ch == ",":
            prev_digit = i > 0 and text[i - 1].isdigit()
            if prev_digit and (i + 1 == n or text[i + 1].isdigit()):
                continue
            if text[:i].rstrip().endswith("."):
                continue
        end = _advance_closing_trail(text, i + 1)
        cand = text[:end]
        if len(cand.strip()) < min_len or not speakable(cand) or not _quotes_and_md_balanced(cand):
            continue
        if not prefer_last:
            return end
        best = end
    return best


class SpokenText:
    def __init__(self, hold_chars: int = 48, *, spoken_v2: bool = True) -> None:
        self.hold_chars = hold_chars
        self.spoken_v2 = spoken_v2
        self._dropped_doubles: list[list[Any]] = []
        self.raw = ""
        self.prev = "\n"
        self.line_start = True
        self.in_table = False
        self.in_table_row = False
        self.in_num_list = False
        self._eat_marker_ws = False
        self.held = ""
        self.held_raw = ""
        self.opens: list[list[Any]] = []
        self.last = ""
        self.last_nonspace = ""
        self._out: list[str] = []
        self._pending_cr = False

    @property
    def tail(self) -> str:
        return self.held_raw + self.raw + ("\r" if self._pending_cr else "")

    def push(self, text: str) -> str:
        if not text:
            return ""
        # Incremental CRLF -> LF normalization across arbitrary chunk boundaries (R10-P3-02)
        if self._pending_cr:
            self._pending_cr = False
            text = ("\n" + text[1:]) if text.startswith("\n") else ("\n" + text)
        if text.endswith("\r"):
            self._pending_cr = True
            text = text[:-1]
        if "\r" in text:
            text = text.replace("\r\n", "\n").replace("\r", "\n")
        self.raw += text
        return self._run(final=False)

    def finish(self, *, drop_unclosed_double: bool = False) -> str:
        if self._pending_cr:
            self._pending_cr = False
            self.raw += "\n"
        text = self._run(final=True)
        self._give_up(drop_double=drop_unclosed_double)
        return text + self._drain()

    def _drain(self) -> str:
        text, self._out = "".join(self._out), []
        return text

    def _take(self, raw: str, text: str) -> None:
        if text and text != SPACE:
            self.last = text[-1]
            stripped = text.replace(SPACE, "").rstrip()
            if stripped:
                self.last_nonspace = stripped[-1]
        if self.opens:
            self.held += text
            self.held_raw += raw
        else:
            self._out.append(text)

    def _restore(self, opens: list[list[Any]], drop_double: bool = False) -> None:
        for ch, n, _, _, pos in reversed(opens):
            if drop_double and n >= 2:
                continue
            self.held = self.held[:pos] + ch * n + self.held[pos:]

    def _give_up(self, drop_double: bool = False) -> None:
        if drop_double and self.spoken_v2:
            for ch, n, _, _, _ in self.opens:
                if n >= 2:
                    self._dropped_doubles.append([ch, n])
        self._restore(self.opens, drop_double=drop_double)
        self._out.append(self.held)
        self.opens, self.held, self.held_raw = [], "", ""

    def _separator(self, *, ignore_space: bool = False) -> str:
        ch = self.last_nonspace if ignore_space else self.last
        if not ch or ch.isspace() or ch in NO_PAUSE_AFTER:
            return ""
        if ch in SPACE_AFTER:
            return " "
        return ", " if ch.isascii() else "，"

    def _enter_table_row(self, s: str, i: int) -> int:
        if self.opens:
            self._give_up(drop_double=True)
        self._dropped_doubles.clear()
        j = i
        while j < len(s) and s[j] in " \t":
            j += 1
        j += 1  # consume leading '|'
        while j < len(s) and s[j] in " \t":
            j += 1
        self._take(s[i:j], "")
        self.in_table_row = True
        self.prev, self.line_start = "|", False
        return j

    def _delimiter(self, run: str, after: str) -> None:
        ch, before = run[0], self.prev
        left = not after.isspace() and (not _punct(after) or before.isspace() or _punct(before))
        right = not before.isspace() and (not _punct(before) or after.isspace() or _punct(after))
        operator = ch == "*" and ASCII_ALNUM.match(before) and ASCII_ALNUM.match(after) and (
            len(run) == 1 or after.isdigit()
        )
        if ch == "_":
            left = left and not ASCII_WORD.match(before)
            right = right and not ASCII_WORD.match(after)
        if operator:
            self._take(run, run)
            return
        both, left_over, had_opens = left and right, len(run), bool(self.opens)
        while right and left_over:
            k = next(
                (
                    k
                    for k in range(len(self.opens) - 1, -1, -1)
                    if self.opens[k][0] == ch
                    and not (
                        (both or self.opens[k][3])
                        and (self.opens[k][2] + len(run)) % 3 == 0
                        and not (self.opens[k][2] % 3 == 0 and len(run) % 3 == 0)
                    )
                ),
                None,
            )
            if k is None:
                break
            opener = self.opens[k]
            use = 2 if opener[1] >= 2 and left_over >= 2 else 1
            opener[1] -= use
            left_over -= use
            self._restore(self.opens[k + 1 :])
            del self.opens[k + 1 :]
            if not opener[1]:
                self.opens.pop()
        if self.spoken_v2 and right and left_over and not self.opens:
            while left_over and self._dropped_doubles and self._dropped_doubles[-1][0] == ch:
                use = min(left_over, self._dropped_doubles[-1][1])
                left_over -= use
                self._dropped_doubles[-1][1] -= use
                if self._dropped_doubles[-1][1] == 0:
                    self._dropped_doubles.pop()
        if had_opens or (left and left_over):
            self.held_raw += run
        if left and left_over:
            self.opens.append([ch, left_over, len(run), both, len(self.held)])
        elif left_over:
            self.held += ch * left_over
            self.last = self.last_nonspace = ch
        if not self.opens:
            self._out.append(self.held)
            self.held, self.held_raw = "", ""

    def _run(self, final: bool) -> str:
        s, i = self.raw, 0
        while i < len(s):
            if self._eat_marker_ws:
                if s[i] in " \t":
                    self._take(s[i], "")
                    self.prev, i = s[i], i + 1
                    continue
                self._eat_marker_ws = False
            if s[i] == SPACE:
                self._take(SPACE, SPACE)
                i += 1
                continue
            if self.line_start:
                self.in_table_row = False
                if self.spoken_v2:
                    rem = s[i:]
                    if not final and all(c in " \t" for c in rem):
                        break
                    nl = s.find("\n", i)
                    if nl != -1 or final:
                        line_seg = s[i:] if nl == -1 else s[i:nl]
                        if TABLE_SEP_RE.match(line_seg):
                            if self.opens:
                                self._give_up(drop_double=True)
                            self._dropped_doubles.clear()
                            self.in_table = True
                            end_i = len(s) if nl == -1 else nl + 1
                            self._take(s[i:end_i], "")
                            self.prev, self.line_start, i = "\n", True, end_i
                            continue
                    elif TABLE_SEP_PREFIX_RE.match(rem):
                        break
                    if self.in_table:
                        if TABLE_ROW_START_RE.match(rem):
                            k = i
                            while k < len(s) and s[k] in " \t":
                                k += 1
                            k += 1
                            while k < len(s) and s[k] in " \t":
                                k += 1
                            if k == len(s) and not final:
                                break
                            i = self._enter_table_row(s, i)
                            continue
                        self.in_table = False
                    elif TABLE_ROW_START_RE.match(rem):
                        if nl == -1:
                            if not final and len(rem.lstrip(" \t")) <= TABLE_HEADER_MAX:
                                break
                        else:
                            line_seg = s[i:nl]
                            if len(line_seg.lstrip(" \t")) <= TABLE_HEADER_MAX and TABLE_ROW_RE.match(line_seg):
                                after = s[nl + 1 :]
                                nl2 = s.find("\n", nl + 1)
                                if nl2 == -1 and not final and (not after or TABLE_SEP_PREFIX_RE.match(after)):
                                    break
                                line2 = after if nl2 == -1 else s[nl + 1 : nl2]
                                if TABLE_SEP_RE.match(line2):
                                    self.in_table = True
                                    i = self._enter_table_row(s, i)
                                    continue
                m = LINE_MARKER.match(s, i)
                if m:
                    raw_m = m.group()
                    stripped_m = raw_m.lstrip(" \t")
                    # Preserve standalone numeric answers (including "1. That is the final result." and
                    # "42. That is the result.") unless confirmed as a numbered list ("1. ...\n2. ...").
                    if stripped_m and stripped_m[0].isdigit():
                        num_str = "".join(ch for ch in stripped_m if ch.isdigit())
                        num_val = int(num_str) if num_str else 0
                        is_confirmed_list = self.in_num_list
                        if not is_confirmed_list and num_val == 1:
                            nl_num = s.find("\n", m.end())
                            if nl_num == -1:
                                if not final and (len(s) - i) <= TABLE_HEADER_MAX:
                                    break
                            elif (nl_num - i) <= TABLE_HEADER_MAX:
                                after_num = s[nl_num + 1 :]
                                if not final and NUM2_PREFIX_RE.match(after_num):
                                    break
                                if NUM2_START_RE.match(after_num):
                                    is_confirmed_list = True
                        if is_confirmed_list:
                            self.in_num_list = True
                            if self.opens:
                                self._give_up(drop_double=self.spoken_v2)
                            self._dropped_doubles.clear()
                            self._take(raw_m, "")
                            self._eat_marker_ws = True
                            self.prev, self.line_start, i = raw_m[-1], False, m.end()
                            continue
                        # Non-list numeric start (e.g. "1. ..." or "42. ..."): preserve number cleanly without MD syntax
                        self.in_num_list = False
                        self._take(raw_m, f"{num_str}, ")
                        self._eat_marker_ws = True
                        self.prev, self.line_start, i = " ", False, m.end()
                        continue
                    self.in_num_list = False
                    if self.opens:
                        self._give_up(drop_double=self.spoken_v2)
                    self._dropped_doubles.clear()
                    self._take(raw_m, "")
                    self._eat_marker_ws = True
                    self.prev, self.line_start, i = raw_m[-1], False, m.end()
                    continue
                p = MARKER_START.match(s, i)
                if p and p.end() == len(s) and not final:
                    break
                self.in_num_list = False
                self.line_start = False
            ch = s[i]
            if self.in_table_row:
                if ch in " \t":
                    j = i
                    while j < len(s) and s[j] in " \t":
                        j += 1
                    if j == len(s) and not final:
                        break
                    if j < len(s) and s[j] == "|":
                        k = j + 1
                        while k < len(s) and s[k] in " \t":
                            k += 1
                        if k == len(s) and not final:
                            break
                        is_eol = k == len(s) or s[k] == "\n"
                        self._take(s[i:k], "" if is_eol else self._separator(ignore_space=True))
                        if is_eol:
                            self.in_table_row = False
                        self.prev, i = "|", k
                        continue
                elif ch == "|":
                    k = i + 1
                    while k < len(s) and s[k] in " \t":
                        k += 1
                    if k == len(s) and not final:
                        break
                    is_eol = k == len(s) or s[k] == "\n"
                    self._take(s[i:k], "" if is_eol else self._separator(ignore_space=True))
                    if is_eol:
                        self.in_table_row = False
                    self.prev, i = "|", k
                    continue
            if ch == "\n":
                j = i
                while j < len(s) and s[j] in "\n \t":
                    j += 1
                if j == len(s) and not final and self.opens:
                    break
                if self.opens and s[i:j].count("\n") > 1:
                    self._give_up(drop_double=self.spoken_v2)
                if s[i:j].count("\n") > 1:
                    self._dropped_doubles.clear()
                    self.in_table = False
                    self.in_num_list = False
                self._take(s[i:j], self._separator())
                self.in_table_row = False
                self.prev, self.line_start, i = "\n", True, j
                continue
            if ch == "`":
                self._take(ch, "")
                self.prev, i = ch, i + 1
                continue
            if ch in "*_":
                j = i
                while j < len(s) and s[j] == ch:
                    j += 1
                k = j
                while k < len(s) and s[k] == SPACE:
                    k += 1
                if k == len(s) and not final:
                    break
                self._delimiter(s[i:j], s[k] if k < len(s) else " ")
                self.prev, i = ch, j
                continue
            self._take(ch, ch)
            self.prev, i = ch, i + 1
            if self.opens and len(self.held) - self.held.count(SPACE) > self.hold_chars:
                self._give_up(drop_double=self.spoken_v2)
        self.raw = s[i:]
        return self._drain()

    def finish_completed_delimiters(self) -> str:
        """Resolve buffered trailing emphasis delimiters (e.g. ``**important**``) ONLY if all open spans close cleanly.

        Leaves genuinely unclosed Markdown drafts (e.g. ``**draft``) untouched so callers may discard them.
        """
        if not self.opens or not self.raw:
            return ""
        probe = copy.deepcopy(self)
        probe._run(final=True)
        if probe.opens:
            return ""
        return self._run(final=True)


class ReasoningSpanFilter:
    """Streaming suppressor for unexpected ``<think>...</think>`` and custom reasoning spans.

    Always recognizes default ``("<think>", "</think>")`` in addition to any configured custom
    delimiter pair, tracks nested spans via a stack so inner closes never expose outer private
    reasoning, and resets its stack cleanly on ``flush()`` / ``reset()``.
    """

    def __init__(
        self,
        open_tag: str = "<think>",
        close_tag: str = "</think>",
        *,
        pairs: tuple[tuple[str, str], ...] = (),
    ) -> None:
        self.open_tag = open_tag
        self.close_tag = close_tag
        self.pairs: tuple[tuple[str, str], ...] = validate_think_delimiters(
            open_tag, close_tag, extra_pairs=pairs
        )
        self._stack: list[tuple[str, str]] = []
        self.pending = ""
        self.last_push_entered_think = False

    @property
    def in_think(self) -> bool:
        return bool(self._stack)

    def reset(self) -> None:
        self._stack.clear()
        self.pending = ""
        self.last_push_entered_think = False

    def consume_in_think(self, piece: str) -> str:
        """Consume text while inside a reasoning span; return any unconsumed remainder once exited."""
        if not self._stack:
            return piece
        self.last_push_entered_think = True
        if not piece:
            return ""
        s = self.pending + piece
        self.pending = ""
        i = 0
        n = len(s)
        while i < n and self._stack:
            _cur_open, cur_close = self._stack[-1]
            best_idx = -1
            best_kind = ""
            best_pair: tuple[str, str] | None = None
            best_len = 0
            c_idx = s.find(cur_close, i)
            if c_idx >= 0:
                best_idx = c_idx
                best_kind = "close"
                best_len = len(cur_close)
            for pair in self.pairs:
                op = pair[0]
                o_idx = s.find(op, i)
                if o_idx >= 0 and (
                    best_idx < 0 or o_idx < best_idx or (o_idx == best_idx and len(op) > best_len)
                ):
                    best_idx = o_idx
                    best_kind = "open"
                    best_pair = pair
                    best_len = len(op)
            if best_idx >= 0:
                cands = (cur_close, *(op for op, _cl in self.pairs))
                earliest_partial = -1
                for tag in cands:
                    for k in range(1, len(tag)):
                        if s.endswith(tag[:k]):
                            p_start = n - k
                            if i <= p_start < best_idx and (earliest_partial < 0 or p_start < earliest_partial):
                                earliest_partial = p_start
                if earliest_partial >= 0:
                    self.pending = s[earliest_partial:]
                    return ""
                if best_kind == "close":
                    self._stack.pop()
                elif best_pair is not None:
                    self._stack.append(best_pair)
                i = best_idx + best_len
                continue
            rem = s[i:]
            hold = 0
            cands = (cur_close, *(op for op, _cl in self.pairs))
            for tag in cands:
                for k in range(1, len(tag)):
                    if rem.endswith(tag[:k]):
                        hold = max(hold, k)
            self.pending = rem[-hold:] if hold else ""
            return ""
        return s[i:]

    def push(self, piece: str) -> str:
        self.last_push_entered_think = bool(self._stack)
        if not piece or not self.pairs:
            return piece
        s = self.pending + piece
        self.pending = ""
        out: list[str] = []
        i = 0
        n = len(s)
        while i < n:
            if self._stack:
                self.last_push_entered_think = True
                _cur_open, cur_close = self._stack[-1]
                # Find earliest nested opening tag or matching closing tag
                best_idx = -1
                best_kind = ""
                best_pair: tuple[str, str] | None = None
                best_len = 0
                c_idx = s.find(cur_close, i)
                if c_idx >= 0:
                    best_idx = c_idx
                    best_kind = "close"
                    best_len = len(cur_close)
                for pair in self.pairs:
                    op = pair[0]
                    o_idx = s.find(op, i)
                    if o_idx >= 0 and (
                        best_idx < 0 or o_idx < best_idx or (o_idx == best_idx and len(op) > best_len)
                    ):
                        best_idx = o_idx
                        best_kind = "open"
                        best_pair = pair
                        best_len = len(op)
                if best_idx >= 0:
                    cands = (cur_close, *(op for op, _cl in self.pairs))
                    earliest_partial = -1
                    for tag in cands:
                        for k in range(1, len(tag)):
                            if s.endswith(tag[:k]):
                                p_start = n - k
                                if i <= p_start < best_idx and (earliest_partial < 0 or p_start < earliest_partial):
                                    earliest_partial = p_start
                    if earliest_partial >= 0:
                        self.pending = s[earliest_partial:]
                        break
                    if best_kind == "close":
                        self._stack.pop()
                    elif best_pair is not None:
                        self._stack.append(best_pair)
                    i = best_idx + best_len
                    continue
                # Hold longest suffix of s[i:] matching a strict prefix of cur_close or any open tag
                rem = s[i:]
                hold = 0
                cands = (cur_close, *(op for op, _cl in self.pairs))
                for tag in cands:
                    for k in range(1, len(tag)):
                        if rem.endswith(tag[:k]):
                            hold = max(hold, k)
                self.pending = rem[-hold:] if hold else ""
                break

            best_idx = -1
            best_pair = None
            best_len = 0
            for pair in self.pairs:
                op = pair[0]
                o_idx = s.find(op, i)
                if o_idx >= 0 and (
                    best_idx < 0 or o_idx < best_idx or (o_idx == best_idx and len(op) > best_len)
                ):
                    best_idx = o_idx
                    best_pair = pair
                    best_len = len(op)
            if best_idx >= 0 and best_pair is not None:
                out.append(s[i:best_idx])
                self._stack.append(best_pair)
                self.last_push_entered_think = True
                i = best_idx + best_len
                continue
            rem = s[i:]
            hold = 0
            for op, _cl in self.pairs:
                for k in range(1, len(op)):
                    if rem.endswith(op[:k]):
                        hold = max(hold, k)
            if hold:
                out.append(rem[:-hold])
                self.pending = rem[-hold:]
            else:
                out.append(rem)
            break
        return "".join(out)

    def flush(self, *, drop_partial: bool = False) -> str:
        was_in_think = bool(self._stack)
        p, self.pending = self.pending, ""
        self._stack.clear()
        if was_in_think or drop_partial:
            return ""
        return p


class ControlFilter:
    """Strips literal spellings of special control tokens (including nested reconstructions across chunk splits) while holding partial prefixes."""

    _MAX_NESTED_HOLDBACK = 256

    def __init__(self, tokens: tuple[str, ...] = DEFAULT_CONTROL_SPELLING) -> None:
        self.tokens = tuple(dict.fromkeys(t for t in tokens if t))
        self.max_len = max((len(t) for t in self.tokens), default=0)
        self._prefixes: frozenset[str] = frozenset(
            tok[:k] for tok in self.tokens for k in range(1, len(tok))
        )
        self.pending = ""

    def _holdback_start(self, buf: str) -> int:
        """Return smallest index ``start`` (bounded by ``_MAX_NESTED_HOLDBACK``) such that ``buf[start:]``
        is a concatenation of proper prefixes of ``self.tokens`` (RT-P1-03 chunk-split invariance).
        """
        n = len(buf)
        if not n or not self._prefixes:
            return n
        max_suf = min(self.max_len - 1, n)
        if not any(buf[n - k :] in self._prefixes for k in range(1, max_suf + 1)):
            return n
        floor = max(0, n - self._MAX_NESTED_HOLDBACK)
        dp = [False] * (n - floor + 1)
        dp[n - floor] = True
        earliest = n
        for pos in range(n - 1, floor - 1, -1):
            limit = min(self.max_len - 1, n - pos)
            for L in range(1, limit + 1):
                if buf[pos : pos + L] in self._prefixes and dp[pos + L - floor]:
                    dp[pos - floor] = True
                    earliest = pos
                    break
        return earliest

    def push(self, piece: str) -> str:
        if not piece or not self.tokens:
            return piece
        buf = self.pending + piece
        self.pending = ""
        # Strip complete controls iteratively so nested spellings like `[TWS_[TWS_FINAL]PARTIAL]` never reconstruct.
        while True:
            out: list[str] = []
            removed = False
            i = 0
            n = len(buf)
            while i < n:
                matched = False
                for tok in self.tokens:
                    if buf.startswith(tok, i):
                        i += len(tok)
                        matched = True
                        removed = True
                        break
                if matched:
                    continue
                out.append(buf[i])
                i += 1
            buf = "".join(out)
            if not removed:
                break
        hold_start = self._holdback_start(buf)
        if hold_start < len(buf):
            self.pending = buf[hold_start:]
            return buf[:hold_start]
        return buf

    def flush(self, *, drop_partial: bool = False) -> str:
        s, self.pending = self.pending, ""
        return "" if drop_partial else s


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant not permitted: {token!r}")


def _strict_parse_float(token: str) -> float:
    """Reject JSON numeric overflows that Python parses into +-inf (R10-P1-06)."""
    val = float(token)
    if not math.isfinite(val):
        raise ValueError(f"non-finite JSON float overflow not permitted: {token!r}")
    return val


from decimal import Decimal, InvalidOperation


class _DuplicateKeyError(ValueError):
    """Raised when a JSON object contains duplicate keys."""


def _no_dup_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise _DuplicateKeyError(f"duplicate JSON object key: {k!r}")
        out[k] = v
    return out


def _strict_parse_decimal(token: str) -> Decimal:
    """Parse finite JSON number as exact Decimal (rejecting Inf/NaN and extreme exponents > 300)."""
    val = float(token)
    if not math.isfinite(val):
        raise ValueError(f"non-finite JSON float overflow not permitted: {token!r}")
    try:
        d = Decimal(token)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"invalid JSON decimal: {token!r}") from exc
    if not d.is_finite() or abs(d.adjusted()) > 300:
        raise ValueError(f"extreme JSON decimal exponent not permitted: {token!r}")
    return d


def _to_json_float_copy(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return float(obj)
    if isinstance(obj, dict):
        return {k: _to_json_float_copy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_json_float_copy(x) for x in obj]
    return obj


def _serialize_decimal_json(obj: Any) -> str:
    """Serialize a dict/list preserving exact Decimal numeric lexemes without binary float rounding."""
    if isinstance(obj, Decimal):
        return format(obj, "f") if abs(obj.adjusted()) <= 20 else str(obj)
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, float, str)):
        return json.dumps(obj, ensure_ascii=False)
    if isinstance(obj, list):
        return "[" + ",".join(_serialize_decimal_json(x) for x in obj) + "]"
    if isinstance(obj, dict):
        parts = [f"{json.dumps(str(k), ensure_ascii=False)}:{_serialize_decimal_json(v)}" for k, v in obj.items()]
        return "{" + ",".join(parts) + "}"
    return json.dumps(obj, ensure_ascii=False)


def all_json_values_finite(obj: Any) -> bool:
    """Recursively verify that a JSON-like payload contains no NaN/Inf floats (R10-P1-06)."""
    if isinstance(obj, Decimal):
        return obj.is_finite()
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, dict):
        return all(all_json_values_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(all_json_values_finite(v) for v in obj)
    return True


def _strict_json_loads(s: str) -> Any:
    """RFC-8259 strict JSON loader rejecting non-finite constants, overflows, and duplicate keys."""
    return json.loads(
        s,
        parse_float=_strict_parse_float,
        parse_constant=_reject_non_finite,
        object_pairs_hook=_no_dup_object_pairs,
    )


def _strict_json_loads_exact(s: str) -> Any:
    """RFC-8259 strict JSON loader preserving exact Decimal lexemes and rejecting duplicate keys."""
    return json.loads(
        s,
        parse_float=_strict_parse_decimal,
        parse_constant=_reject_non_finite,
        object_pairs_hook=_no_dup_object_pairs,
    )


_STRICT_JSON_DECODER = json.JSONDecoder(
    parse_float=_strict_parse_float,
    parse_constant=_reject_non_finite,
    object_pairs_hook=_no_dup_object_pairs,
)
_STRICT_DEC_DECODER = json.JSONDecoder(
    parse_float=_strict_parse_decimal,
    parse_constant=_reject_non_finite,
    object_pairs_hook=_no_dup_object_pairs,
)


def _has_lone_surrogate(obj: Any) -> bool:
    if isinstance(obj, str):
        return any(0xD800 <= ord(ch) <= 0xDFFF for ch in obj)
    if isinstance(obj, dict):
        return any(_has_lone_surrogate(k) or _has_lone_surrogate(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return any(_has_lone_surrogate(x) for x in obj)
    return False


def _coerce_xml_value(text: str, schema: dict[str, Any] | None, *, exact_decimal: bool = False) -> Any:
    raw = text
    s = schema or {}
    kinds: set[str] = set()
    t = s.get("type")
    if isinstance(t, str):
        kinds.add(t)
    elif isinstance(t, list):
        kinds.update(str(x) for x in t)
    for sub in ("anyOf", "oneOf"):
        for item in s.get(sub) or ():
            if isinstance(item, dict) and item.get("type"):
                kinds.add(str(item["type"]))
    is_nullable = (
        "null" in kinds
        or bool(s.get("nullable"))
        or ("default" in s and s["default"] is None)
    )
    low = raw.strip().lower()
    if low == "null" and is_nullable:
        return None
    if low in _XML_WORDS:
        k, val = _XML_WORDS[low]
        if k in kinds or not kinds:
            return val
    if "string" in kinds and len(kinds) == 1:
        return raw
    try:
        return _strict_json_loads_exact(raw) if exact_decimal else _strict_json_loads(raw)
    except _DuplicateKeyError:
        raise
    except (json.JSONDecodeError, ValueError):
        return raw


def _validate_hermes_obj(parsed_obj: Any, allowed_names: set[str]) -> dict[str, Any] | None:
    if not isinstance(parsed_obj, dict):
        return None
    name = parsed_obj.get("name")
    args_val = parsed_obj.get("arguments")
    if isinstance(args_val, str):
        if not args_val.strip():
            return None
        try:
            args_val = _strict_json_loads_exact(args_val)
        except (json.JSONDecodeError, ValueError):
            return None
    if not isinstance(name, str) or name.strip() not in allowed_names or not isinstance(args_val, dict):
        return None
    if not all_json_values_finite(args_val) or _has_lone_surrogate(args_val):
        return None
    return {
        "name": name.strip(),
        "arguments": _to_json_float_copy(args_val),
        "arguments_raw": _serialize_decimal_json(args_val),
    }


def _parse_hermes_json_block(inner: str, allowed_names: set[str]) -> dict[str, Any] | None:
    """Strictly parse a single Hermes JSON object preserving exact Decimal lexemes & rejecting duplicate keys."""
    s = inner.strip()
    if not (s.startswith("{") and s.endswith("}")):
        return None
    try:
        parsed_obj = _strict_json_loads_exact(s)
    except (json.JSONDecodeError, ValueError):
        return None
    return _validate_hermes_obj(parsed_obj, allowed_names)


def split_top_level_tool_envelopes(captured: str) -> tuple[list[str], str]:
    """Shared quote-, escape-, and brace-nesting-aware top-level tool envelope splitter (P1-7).

    Recovers unambiguous closed malformed siblings (e.g. `<tool_call>{bad}</tool_call>` followed by a
    valid sibling) while rejecting ambiguous unclosed quotes or embedded `</tool_call>` inside strings.
    """
    envelopes: list[str] = []
    pos = 0
    n = len(captured)
    while pos < n:
        while pos < n and captured[pos].isspace():
            pos += 1
        if pos >= n:
            break
        if captured.startswith("<tool_call>", pos):
            inner_start = pos + len("<tool_call>")
            ws = inner_start
            while ws < n and captured[ws].isspace():
                ws += 1
            if ws >= n:
                return envelopes, captured[pos:]
            if captured[ws] == "{":
                try:
                    _obj, j_end = _STRICT_DEC_DECODER.raw_decode(captured, ws)
                    ws2 = j_end
                    while ws2 < n and captured[ws2].isspace():
                        ws2 += 1
                    if captured.startswith("</tool_call>", ws2):
                        env_end = ws2 + len("</tool_call>")
                        envelopes.append(captured[pos:env_end])
                        pos = env_end
                        continue
                except (json.JSONDecodeError, ValueError):
                    pass
                in_str = False
                esc = False
                depth = 0
                i = ws
                closed_at = -1
                while i < n:
                    ch = captured[i]
                    if in_str:
                        if esc:
                            esc = False
                        elif ch == "\\":
                            esc = True
                        elif ch == '"':
                            in_str = False
                        i += 1
                        continue
                    if captured.startswith("<tool_call>", i):
                        return envelopes, captured[pos:]
                    if ch == '"':
                        in_str = True
                    elif ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            ws2 = i + 1
                            while ws2 < n and captured[ws2].isspace():
                                ws2 += 1
                            if captured.startswith("</tool_call>", ws2):
                                closed_at = ws2 + len("</tool_call>")
                            break
                        if depth < 0:
                            break
                    i += 1
                if closed_at < 0:
                    return envelopes, captured[pos:]
                envelopes.append(captured[pos:closed_at])
                pos = closed_at
                continue
            close_pos = captured.find("</tool_call>", inner_start)
            if close_pos < 0 or "<tool_call>" in captured[inner_start:close_pos]:
                return envelopes, captured[pos:]
            env_end = close_pos + len("</tool_call>")
            envelopes.append(captured[pos:env_end])
            pos = env_end
            continue
        if captured.startswith("<function=", pos):
            close_pos = captured.find("</function>", pos)
            if close_pos < 0 or "<function=" in captured[pos + len("<function=") : close_pos]:
                return envelopes, captured[pos:]
            env_end = close_pos + len("</function>")
            envelopes.append(captured[pos:env_end])
            pos = env_end
            continue
        if captured[pos] == "{":
            try:
                _obj, j_end = _STRICT_DEC_DECODER.raw_decode(captured, pos)
            except (json.JSONDecodeError, ValueError):
                return envelopes, captured[pos:]
            envelopes.append(captured[pos:j_end])
            pos = j_end
            continue
        return envelopes, captured[pos:]
    return envelopes, ""


def _parse_xml_function_block(
    block: str,
    allowed_names: set[str],
    schemas: dict[str, dict[str, Any]],
    *,
    require_complete: bool = True,
    forbidden_tags: tuple[str, ...] = ("<think>", "</think>"),
) -> list[dict[str, Any]]:
    """Linearly parse well-formed non-nested ``<function=...>...</function>`` XML blocks."""
    s = block.strip()
    if not s or "<function=" not in s:
        return []
    open_fn = s.count("<function=")
    close_fn = s.count("</function>")
    if require_complete and open_fn != close_fn:
        return []
    out: list[dict[str, Any]] = []
    pos = 0
    n = len(s)
    while pos < n:
        while pos < n and s[pos].isspace():
            pos += 1
        if pos >= n:
            break
        if not s.startswith("<function=", pos):
            return []
        gt = s.find(">", pos + len("<function="))
        if gt < 0:
            return []
        name = s[pos + len("<function=") : gt].strip()
        if not name or any(ch.isspace() for ch in name) or "<" in name:
            return []
        close_idx = s.find("</function>", gt + 1)
        if close_idx < 0:
            return []
        body = s[gt + 1 : close_idx]
        # Reject any nested <function=...> or stray </function> or raw private reasoning tags inside XML tool block (R8-P1-02)
        if "<function=" in body or "</function>" in body or any(tag and tag in body for tag in forbidden_tags):
            return []
        if require_complete and body.count("<parameter=") != body.count("</parameter>"):
            return []
        args: dict[str, Any] = {}
        prop_map = schemas.get(name) or {}
        ppos = 0
        bn = len(body)
        while ppos < bn:
            while ppos < bn and body[ppos].isspace():
                ppos += 1
            if ppos >= bn:
                break
            if not body.startswith("<parameter=", ppos):
                return []
            pgt = body.find(">", ppos + len("<parameter="))
            if pgt < 0:
                return []
            key = body[ppos + len("<parameter=") : pgt].strip()
            if not key or "<" in key:
                return []
            pclose = body.find("</parameter>", pgt + 1)
            if pclose < 0:
                return []
            val_raw = body[pgt + 1 : pclose]
            if "<parameter=" in val_raw or "</parameter>" in val_raw or any(tag and tag in val_raw for tag in forbidden_tags):
                return []
            if key in args:
                return []
            if val_raw.startswith("\n"):
                val_raw = val_raw[1:]
            if val_raw.endswith("\n"):
                val_raw = val_raw[:-1]
            try:
                args[key] = _coerce_xml_value(val_raw, prop_map.get(key), exact_decimal=True)
            except _DuplicateKeyError:
                return []
            ppos = pclose + len("</parameter>")
        if name in allowed_names and all_json_values_finite(args) and not _has_lone_surrogate(args):
            out.append({
                "name": name,
                "arguments": _to_json_float_copy(args),
                "arguments_raw": _serialize_decimal_json(args),
            })
        pos = close_idx + len("</function>")
    return out


def parse_tool_calls_from_text(
    captured: str,
    tools: list[dict[str, Any]] | None = None,
    *,
    require_complete: bool = True,
    think_open: str = "<think>",
    think_close: str = "</think>",
) -> list[dict[str, Any]]:
    """Parse XML (Qwen3-Coder / Realtime1-Mini) or Hermes JSON ``<tool_call>`` blocks.

    Classifies each complete ``<tool_call>...</tool_call>`` block independently so XML extraction
    NEVER runs on Hermes JSON payloads (preventing argument-string injection), rejects malformed
    nested XML and XML parameters carrying raw private reasoning delimiters (R8-P1-02), and enforces
    the offered ``tools`` allowlist.
    """
    if not captured or not tools:
        return []
    forbidden_tags = tuple(dict.fromkeys(t for t in ("<think>", "</think>", think_open, think_close) if t))
    schemas: dict[str, dict[str, Any]] = {}
    allowed_names: set[str] = set()
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"].strip():
            name = fn["name"].strip()
            allowed_names.add(name)
            props = (fn.get("parameters") or {}).get("properties")
            if isinstance(props, dict):
                schemas[name] = props
    if not allowed_names:
        return []

    out: list[dict[str, Any]] = []
    if captured.lstrip().startswith("<tool_call>"):
        envelopes, tail = split_top_level_tool_envelopes(captured)
        if tail.strip() and require_complete:
            return []
        h_idx = 0
        xml_idx = 0
        for env in envelopes:
            if not (env.startswith("<tool_call>") and env.endswith("</tool_call>")):
                if require_complete:
                    return []
                continue
            inner = env[len("<tool_call>") : -len("</tool_call>")].strip()
            if not inner:
                if require_complete:
                    return []
                continue
            if inner.startswith("{"):
                parsed_h = _parse_hermes_json_block(inner, allowed_names)
                if parsed_h is not None:
                    out.append({
                        "id": f"call_hermes_{h_idx}",
                        "name": parsed_h["name"],
                        "arguments": parsed_h["arguments"],
                        "arguments_raw": parsed_h["arguments_raw"],
                        "source": "text_hermes",
                    })
                    h_idx += 1
            elif inner.startswith("<function="):
                if "<tool_call>" in inner or any(tag in inner for tag in forbidden_tags):
                    if require_complete:
                        return []
                    continue
                xml_items = _parse_xml_function_block(
                    inner, allowed_names, schemas, require_complete=require_complete, forbidden_tags=forbidden_tags
                )
                if not xml_items:
                    if require_complete:
                        return []
                    continue
                for item in xml_items:
                    out.append({
                        "id": f"call_xml_{xml_idx}",
                        "name": item["name"],
                        "arguments": item["arguments"],
                        "arguments_raw": item["arguments_raw"],
                        "source": "text_xml",
                    })
                    xml_idx += 1
        return out

    stripped = captured.strip()
    if stripped.startswith("<function="):
        if require_complete:
            last_close = stripped.rfind("</function>")
            if last_close < 0:
                return []
            tail = stripped[last_close + len("</function>") :]
            if tail.strip():
                return []
        for idx, item in enumerate(
            _parse_xml_function_block(
                stripped, allowed_names, schemas, require_complete=require_complete, forbidden_tags=forbidden_tags
            )
        ):
            out.append({
                "id": f"call_xml_{idx}",
                "name": item["name"],
                "arguments": item["arguments"],
                "arguments_raw": item["arguments_raw"],
                "source": "text_xml",
            })
        return out

    # Fallback bare JSON block without <tool_call> wrapper (strict: never fall back to regex on JSON!)
    if stripped.startswith("{"):
        parsed_j = _parse_hermes_json_block(stripped, allowed_names)
        if parsed_j is not None:
            return [{
                "id": "call_text_0",
                "name": parsed_j["name"],
                "arguments": parsed_j["arguments"],
                "arguments_raw": parsed_j["arguments_raw"],
                "source": "text",
            }]
        return []
    parsed = parse_raw_tool_call(captured)
    if parsed and isinstance(parsed.get("name"), str) and parsed["name"].strip() in allowed_names:
        args_val = parsed.get("arguments")
        if isinstance(args_val, dict):
            out.append({
                "id": "call_text_0",
                "name": parsed["name"].strip(),
                "arguments": args_val,
                "source": "text",
            })
    return out


class ToolStreamFilter:
    """Withholds raw ``<tool_call>`` or ``<function=`` blocks from spoken output.

    Maintains an irreversible ``rejected`` state distinct from executable ``in_call`` / ``captured``
    so malformed, blank-name, oversized, or non-finite bare Hermes envelopes fail closed permanently
    with ZERO speech leak and ZERO tool callback execution (R9-P1-03 / R9-P1-04).
    """

    def __init__(self) -> None:
        self.pending = ""
        self.captured = ""
        self.in_call = False
        self.rejected = False

    def reject(self) -> None:
        """Enter irreversible rejected-tool state (discarding all captured and subsequent text)."""
        self.rejected = True
        self.in_call = False
        self.captured = ""
        self.pending = ""

    def push(self, piece: str) -> str:
        if not piece:
            return ""
        if self.rejected:
            return ""
        if self.in_call:
            self.captured += piece
            return ""
        s = self.pending + piece
        self.pending = ""
        hits = [s.find(m) for m in _TOOL_MARKS if s.find(m) >= 0]
        if hits:
            k = min(hits)
            self.in_call = True
            self.captured = s[k:]
            return s[:k]
        # Hold trailing partial prefix of any tool marker
        hold = 0
        for mark in _TOOL_MARKS:
            for n in range(1, len(mark)):
                if s.endswith(mark[:n]):
                    hold = max(hold, n)
        if hold:
            self.pending = s[-hold:]
            return s[:-hold]
        return s

    def flush(self, *, drop_partial: bool = False) -> str:
        s, self.pending = self.pending, ""
        if self.rejected or self.in_call:
            return ""
        # On speculative paths, drop high-confidence truncated tool syntax (e.g. "<tool_ca", "<funct")
        # while still allowing short benign literal fragments like "<f" when drop_partial=False.
        if drop_partial and len(s) >= 4 and any(m.startswith(s) for m in _TOOL_MARKS):
            return ""
        return s


_JSON_OUTSIDE_STR_CHARS = frozenset(" \t\r\n:,{}[]\"-+0123456789.eEtruefalsn")
_PARTIAL_HERMES_KEY_RE = re.compile(
    r'^\{\s*(?:"(?:n(?:a(?:me?)?)?|a(?:r(?:g(?:u(?:m(?:e(?:n(?:ts?)?)?)?)?)?)?)?|p(?:a(?:r(?:a(?:m(?:e(?:t(?:e(?:rs?)?)?)?)?)?)?)?)?)?|"name"\s*:\s*"[^"]*"\s*,?)$'
)


def _scan_top_level_json_keys(raw_j: str) -> dict[str, str]:
    """Structurally scan top-level ``"key": <val_first_char>`` pairs inside a raw JSON object prefix.

    Handles arbitrary nested objects/arrays (e.g. ``{"name":"lookup","metadata":{},"arguments":{...},}``),
    escaped quotes, arbitrary key order, and truncated/malformed suffixes without regex fragility (R9-P1-03).
    """
    s = raw_j.lstrip()
    if not s.startswith("{"):
        return {}
    keys: dict[str, str] = {}
    i = 1
    n = len(s)
    depth = 1
    in_str = False
    esc = False
    expect_key = True
    while i < n and depth >= 1:
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if depth == 1 and expect_key:
            if ch in " \t\r\n,":
                i += 1
                continue
            if ch == "}":
                break
            if ch != '"':
                # Unexpected/unquoted key token at top level: skip entry until next top-level comma so
                # subsequent `"name"` / `"arguments"` keys in malformed envelopes are still detected (RT-P1-01).
                expect_key = False
                i += 1
                continue
            # Parse top-level key string
            j = i + 1
            k_esc = False
            while j < n:
                kc = s[j]
                if k_esc:
                    k_esc = False
                elif kc == "\\":
                    k_esc = True
                elif kc == '"':
                    break
                j += 1
            if j >= n:
                break
            raw_key = s[i : j + 1]
            try:
                key_name = _strict_json_loads(raw_key)
            except (json.JSONDecodeError, ValueError):
                key_name = s[i + 1 : j]
            k = j + 1
            while k < n and s[k] in " \t\r\n":
                k += 1
            if k >= n or s[k] != ":":
                break
            k += 1
            while k < n and s[k] in " \t\r\n":
                k += 1
            val_ch = s[k] if k < n else ""
            if isinstance(key_name, str):
                keys[key_name] = val_ch
            expect_key = False
            i = k
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                break
        elif ch == "," and depth == 1:
            expect_key = True
        i += 1
    return keys


def _is_strong_hermes_envelope(raw_j: str) -> bool:
    """True when ``raw_j`` shows structural bare Hermes tool-envelope intent regardless of validity/key order (R9-P1-03)."""
    keys = _scan_top_level_json_keys(raw_j)
    if not keys:
        return False
    has_args_key = "arguments" in keys or "parameters" in keys
    if "name" in keys and has_args_key:
        return True
    # Args/parameters-first envelope with object or JSON-string payload (even before "name" arrives or on truncation)
    for ak in ("arguments", "parameters"):
        if ak in keys and keys[ak] in ("{", '"'):
            return True
    return False


def _has_hermes_name_or_args_intent(raw_j: str) -> bool:
    """True when a malformed/oversized/truncated JSON object already exhibits tool-envelope keys (R10-P1-05).

    Used ONLY on malformed/oversized/truncated candidates so valid benign JSON like ``{"name":"Alice","age":30}``
    still passes through as ordinary public text, while malformed envelopes like
    ``{"name":"outer","metadata":NaN,"arguments":{"q":"SECRET"}}`` fail closed irreversibly BEFORE
    releasing nested secrets or re-parsing nested objects as new tool calls!
    """
    if _is_strong_hermes_envelope(raw_j):
        return True
    keys = _scan_top_level_json_keys(raw_j)
    if not keys:
        return False
    if "name" in keys and keys["name"] == '"':
        return True
    if "function" in keys and keys["function"] in ("{", '"'):
        return True
    return False


def _looks_like_partial_hermes_json(raw_j: str) -> bool:
    s = raw_j.strip()
    return _has_hermes_name_or_args_intent(s) or bool(_PARTIAL_HERMES_KEY_RE.match(s))


def _has_nested_hermes_intent(raw_j: str, *, strong_only: bool = False) -> bool:
    """True when top-level or any nested unquoted ``{...}`` inside ``raw_j`` exhibits Hermes tool intent (RT-P1-01)."""
    checker = _is_strong_hermes_envelope if strong_only else _has_hermes_name_or_args_intent
    in_str = False
    esc = False
    for idx, ch in enumerate(raw_j):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if checker(raw_j[idx:]):
                return True
    return False


class PublicTextFilter:
    """Unified streaming filter coordinating pre-control scrubbing, private reasoning, bare Hermes JSON, and XML tool spans.

    Shared across ``SpokenPipeline`` and all speculative/correction engine paths so:
      - Non-reasoning control tokens (including nested spellings across chunks) are stripped OUTSIDE tool
        envelopes BEFORE reasoning/tool recognition, while tool JSON/XML payloads remain verbatim (RT-P1-02/03/04).
      - Private reasoning (``<think>`` or custom delimiters including ``{R}``) suppresses everything inside it.
      - Quoted string arguments inside complete JSON objects never trigger ``<tool_call>`` or ``<think>``.
      - Malformed JSON objects are quarantined until their closing boundary so trailing Hermes keys or nested
        tool envelopes fail closed without leaking secrets or firing stray tool callbacks (RT-P1-01).
      - Benign brace probes (e.g. ``{x}`` or valid non-Hermes JSON) do not suppress valid structured tool calls (RT-P1-07).
    """

    def __init__(
        self,
        *,
        open_tag: str = "<think>",
        close_tag: str = "</think>",
        controls: tuple[str, ...] = DEFAULT_CONTROL_SPELLING,
    ) -> None:
        self.reasoning_filter = ReasoningSpanFilter(open_tag=open_tag, close_tag=close_tag)
        self.tool_filter = ToolStreamFilter()
        reason_tags = {t for pair in self.reasoning_filter.pairs for t in pair}
        pre_controls = tuple(
            t for t in controls
            if t and t not in reason_tags and not any(t in rt or rt in t for rt in reason_tags)
        )
        self.pre_control_filter = ControlFilter(pre_controls)
        self._outside_boundary_chars: frozenset[str] = frozenset(
            {"{", ">", "="}
            | {op[-1] for op, _cl in self.reasoning_filter.pairs if op}
            | {cl[-1] for _op, cl in self.reasoning_filter.pairs if cl}
        )
        self._think_boundary_chars: frozenset[str] = frozenset(
            {cl[-1] for _op, cl in self.reasoning_filter.pairs if cl}
        )
        self.last_push_entered_blocked = False
        self._terminal_blocked = False
        self._reset_json_scan()

    def _reset_json_scan(self) -> None:
        self._json_buf = ""
        self._json_bytes = 0
        self._json_depth = 0
        self._json_in_str = False
        self._json_esc = False
        self._json_await_key = False
        self._json_malformed = False

    @property
    def in_think(self) -> bool:
        return self.reasoning_filter.in_think

    @property
    def in_call(self) -> bool:
        return self.tool_filter.in_call

    @property
    def tool_rejected(self) -> bool:
        return self.tool_filter.rejected

    @property
    def has_unresolved_prefix(self) -> bool:
        """True while a partial control, reasoning delimiter, tool marker, or JSON candidate prefix is unresolved."""
        return (
            bool(self.pre_control_filter.pending)
            or bool(self.reasoning_filter.pending)
            or bool(self.tool_filter.pending)
            or bool(self._json_buf)
        )

    @property
    def definitely_blocks_structured_tools(self) -> bool:
        """True when active private reasoning, XML/Hermes capture, rejected tool, or terminal-flush block definitely blocks tools."""
        return (
            self._terminal_blocked
            or self.reasoning_filter.in_think
            or self.tool_filter.in_call
            or self.tool_filter.rejected
        )

    @property
    def blocks_structured_tools(self) -> bool:
        """True when structured tool deltas must be tainted or deferred (including unresolved prefixes)."""
        return self.definitely_blocks_structured_tools or self.has_unresolved_prefix

    @property
    def pending_text(self) -> str:
        if self.tool_filter.rejected:
            return ""
        parts: list[str] = []
        if not self.tool_filter.in_call:
            parts.append(self.tool_filter.pending)
        if self._json_buf:
            parts.append(self._json_buf)
        if not self.reasoning_filter.in_think:
            parts.append(self.reasoning_filter.pending)
            if not self.tool_filter.in_call and not self._json_buf:
                parts.append(self.pre_control_filter.pending)
        return "".join(parts)

    def _sanitize_unquoted_malformed(self, seg: str) -> str:
        """Run pre-control + reasoning + fail-closed tool-marker check on unquoted malformed-JSON spans (R12-RT-P1-01)."""
        if not seg:
            return ""
        if self.pre_control_filter.tokens:
            cf = ControlFilter(self.pre_control_filter.tokens)
            cleaned = cf.push(seg) + cf.flush(drop_partial=False)
        else:
            cleaned = seg
        if not cleaned:
            return ""
        pub = self.reasoning_filter.push(cleaned)
        if self.reasoning_filter.last_push_entered_think or self.reasoning_filter.in_think:
            self.last_push_entered_blocked = True
        if pub and any(mark in pub for mark in _TOOL_MARKS):
            # Unquoted XML tool block inside malformed JSON fails closed permanently (ZERO speech leak, ZERO tool dispatch).
            self.tool_filter.reject()
            self.last_push_entered_blocked = True
            return ""
        return pub

    def _sanitize_failed_json(self, raw_j: str) -> str:
        """Route unquoted segments of malformed JSON through pre-control + ``reasoning_filter`` while keeping quoted literals opaque."""
        out: list[str] = []
        in_str = False
        esc = False
        seg_start = 0
        i = 0
        n = len(raw_j)
        while i < n:
            ch = raw_j[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                    lit = raw_j[seg_start : i + 1]
                    if not self.reasoning_filter.in_think:
                        out.append(lit)
                    seg_start = i + 1
                i += 1
            else:
                if ch == '"':
                    if i > seg_start:
                        pub = self._sanitize_unquoted_malformed(raw_j[seg_start:i])
                        if self.tool_filter.rejected:
                            return ""
                        if pub:
                            out.append(pub)
                    in_str = True
                    seg_start = i
                i += 1
        if seg_start < n:
            tail = raw_j[seg_start:]
            # Unclosed trailing string in a malformed/truncated JSON object is NOT a valid JSON string literal:
            # always route it through pre-control + reasoning_filter so truncated `{"a":"<think>SECRET` never leaks!
            pub = self._sanitize_unquoted_malformed(tail)
            if self.tool_filter.rejected:
                return ""
            if pub:
                out.append(pub)
        return "".join(out)

    def _consume_json_candidate(self, text: str, out_parts: list[str]) -> str:
        """Advance an active RFC-8259 bare-JSON candidate (quarantining malformed objects to their closing brace); returns unconsumed suffix."""
        _MAX_JSON_BYTES = 32768
        i = 0
        n = len(text)
        while i < n and self._json_depth > 0:
            ch = text[i]
            if 0xD800 <= ord(ch) <= 0xDFFF:
                self._reset_json_scan()
                self.tool_filter.reject()
                self.last_push_entered_blocked = True
                return ""
            ch_bytes = len(ch.encode("utf-8"))
            if self._json_await_key:
                if ch in " \t\r\n":
                    if self._json_bytes + ch_bytes > _MAX_JSON_BYTES:
                        self._reset_json_scan()
                        self.tool_filter.reject()
                        self.last_push_entered_blocked = True
                        return ""
                    self._json_buf += ch
                    self._json_bytes += ch_bytes
                    i += 1
                    continue
                if ch == '"':
                    self._json_await_key = False
                    self._json_in_str = True
                    self._json_buf += ch
                    self._json_bytes += ch_bytes
                    i += 1
                    if self._json_bytes > _MAX_JSON_BYTES:
                        self._reset_json_scan()
                        self.tool_filter.reject()
                        self.last_push_entered_blocked = True
                        return ""
                    continue
                # Non-quote first token after `{` (e.g. `{x}` or `{x:0,"name":"f","arguments":...}`):
                # keep quarantined as malformed JSON until its matching `}` / EOF / cap so malformed
                # outer envelopes can neither leak arguments nor dispatch nested calls (R16-RT-P1-01).
                self._json_await_key = False
                if ch != "}":
                    self._json_malformed = True
            if not self._json_in_str and ch not in _JSON_OUTSIDE_STR_CHARS:
                # Quarantine malformed JSON until its structural boundary (`}` / EOF / byte cap) so trailing Hermes keys
                # or nested tool envelopes (e.g. `{"meta":NaN,"name":"f","arguments":{"q":"SECRET"}}`) fail closed (RT-P1-01).
                self._json_malformed = True
            self._json_buf += ch
            self._json_bytes += ch_bytes
            i += 1
            if self._json_in_str:
                if self._json_esc:
                    self._json_esc = False
                elif ch == "\\":
                    self._json_esc = True
                elif ch == '"':
                    self._json_in_str = False
            else:
                if ch == '"':
                    self._json_in_str = True
                elif ch == "{":
                    self._json_depth += 1
                elif ch == "}":
                    self._json_depth -= 1
            # Enforce exact 32,768 UTF-8 byte cap fail-closed so oversized JSON candidates cannot lose quarantine
            # state and allow embedded objects inside unfinished strings to become executable tool calls (R13-RT-P1-01).
            if self._json_bytes > _MAX_JSON_BYTES:
                self._reset_json_scan()
                self.tool_filter.reject()
                self.last_push_entered_blocked = True
                return ""
        if self._json_depth == 0 and self._json_buf:
            raw_obj = self._json_buf
            was_malformed = self._json_malformed
            self._reset_json_scan()
            if was_malformed:
                if _has_nested_hermes_intent(raw_obj):
                    self.tool_filter.reject()
                    self.last_push_entered_blocked = True
                    return ""
                clean_bad = self._sanitize_failed_json(raw_obj)
                if clean_bad:
                    out_parts.append(clean_bad)
                return text[i:]
            parsed: Any = None
            valid_json = False
            try:
                parsed = _strict_json_loads(raw_obj)
                valid_json = True
            except Exception:
                parsed = None
            has_parsed_hermes_intent = (
                valid_json
                and isinstance(parsed, dict)
                and ("name" in parsed)
                and ("arguments" in parsed or "parameters" in parsed)
            )
            if has_parsed_hermes_intent:
                name_val = parsed.get("name")
                args_raw = parsed.get("arguments")
                args_ok = False
                if isinstance(args_raw, dict):
                    args_ok = all_json_values_finite(args_raw) and not _has_lone_surrogate(args_raw)
                elif isinstance(args_raw, str):
                    if not args_raw.strip():
                        args_ok = False
                    else:
                        try:
                            parsed_args = _strict_json_loads(args_raw)
                            args_ok = isinstance(parsed_args, dict) and all_json_values_finite(parsed_args) and not _has_lone_surrogate(parsed_args)
                        except (json.JSONDecodeError, ValueError):
                            args_ok = False
                if isinstance(name_val, str) and bool(name_val.strip()) and args_ok:
                    self.tool_filter.in_call = True
                    self.last_push_entered_blocked = True
                    self.tool_filter.captured += raw_obj
                    self.tool_filter.pending = ""
                    if i < n:
                        self.tool_filter.push(text[i:])
                    return ""
                # Parsed dict with Hermes tool intent but invalid name/args (e.g. blank name or overflow):
                # fail closed permanently (ZERO speech leak, ZERO tool execution)!
                self.tool_filter.reject()
                self.last_push_entered_blocked = True
                return ""
            if valid_json:
                # Valid non-Hermes JSON object: quoted strings containing example `<tool_call>` are opaque data!
                out_parts.append(raw_obj)
            elif _has_nested_hermes_intent(raw_obj):
                # Malformed bare Hermes envelope (e.g. trailing comma, numeric overflow 1e309): fail closed!
                self.tool_filter.reject()
                self.last_push_entered_blocked = True
                return ""
            else:
                clean_bad = self._sanitize_failed_json(raw_obj)
                if clean_bad:
                    out_parts.append(clean_bad)
            return text[i:]
        return ""

    @staticmethod
    def _slice_to_boundary(text: str, boundary_chars: frozenset[str]) -> tuple[str, str]:
        """Split ``text`` right after the earliest character in ``boundary_chars`` so pre-control scrubbing
        never crosses into a subsequent JSON/tool payload (RT-P1-04).
        """
        best = -1
        for ch in boundary_chars:
            idx = text.find(ch)
            if idx >= 0 and (best < 0 or idx < best):
                best = idx
        if best < 0:
            return text, ""
        return text[: best + 1], text[best + 1 :]

    def push(self, piece: str) -> str:
        self.last_push_entered_blocked = False
        if not piece:
            return ""
        if self.tool_filter.rejected:
            self.last_push_entered_blocked = True
            return ""
        out_parts: list[str] = []
        rem = piece
        while rem:
            if self.tool_filter.rejected:
                self.last_push_entered_blocked = True
                break
            if self.tool_filter.in_call:
                self.last_push_entered_blocked = True
                self.tool_filter.push(rem)
                break
            if self._json_depth > 0:
                rem = self._consume_json_candidate(rem, out_parts)
                continue
            if self.reasoning_filter.in_think:
                self.last_push_entered_blocked = True
                chunk, rest = self._slice_to_boundary(rem, self._think_boundary_chars)
                rem = rest
                pre = self.pre_control_filter.push(chunk) if self.pre_control_filter.tokens else chunk
                if not pre:
                    continue
                after_think = self.reasoning_filter.consume_in_think(pre)
                if after_think:
                    buf = self.tool_filter.pending + self.reasoning_filter.pending + after_think
                    self.tool_filter.pending = ""
                    self.reasoning_filter.pending = ""
                    pub = self._route_public_text(buf)
                    if pub:
                        out_parts.append(pub)
                continue
            # OUTSIDE mode: scrub pre-controls up to the next possible mode-entry char (`{`, `>`, `=`, or tag end)
            chunk, rest = self._slice_to_boundary(rem, self._outside_boundary_chars)
            rem = rest
            pre = self.pre_control_filter.push(chunk) if self.pre_control_filter.tokens else chunk
            if not pre:
                continue
            buf = self.tool_filter.pending + self.reasoning_filter.pending + pre
            self.tool_filter.pending = ""
            self.reasoning_filter.pending = ""
            pub = self._route_public_text(buf)
            if pub:
                out_parts.append(pub)
        return "".join(out_parts)

    def _route_public_text(self, text: str) -> str:
        out_parts: list[str] = []
        s = text
        while s:
            if self.tool_filter.rejected:
                self.last_push_entered_blocked = True
                break
            if self.tool_filter.in_call:
                self.last_push_entered_blocked = True
                self.tool_filter.push(s)
                break
            if self._json_depth > 0:
                s = self._consume_json_candidate(s, out_parts)
                continue
            if self.reasoning_filter.in_think:
                self.last_push_entered_blocked = True
                rem = self.reasoning_filter.consume_in_think(s)
                if not rem:
                    break
                s = self.tool_filter.pending + self.reasoning_filter.pending + rem
                self.tool_filter.pending = ""
                self.reasoning_filter.pending = ""
                continue
            r_pos = -1
            r_pair: tuple[str, str] | None = None
            r_len = 0
            for pair in self.reasoning_filter.pairs:
                op = pair[0]
                idx = s.find(op)
                if idx >= 0 and (r_pos < 0 or idx < r_pos or (idx == r_pos and len(op) > r_len)):
                    r_pos = idx
                    r_pair = pair
                    r_len = len(op)
            t_pos = -1
            for mark in _TOOL_MARKS:
                idx = s.find(mark)
                if idx >= 0 and (t_pos < 0 or idx < t_pos):
                    t_pos = idx
            j_pos = s.find("{")
            # Do NOT claim `{` as a JSON object while ANY reasoning open tag or tool marker has a partial
            # prefix starting at or before `j_pos` and running to the end of `s` (e.g. `{R}` OR `[{R}]`).
            all_marker_prefixes = (*(op for op, _cl in self.reasoning_filter.pairs), *_TOOL_MARKS)
            j_blocked_by_open_prefix = j_pos >= 0 and any(
                s.endswith(tag[:k]) and (len(s) - k) <= j_pos
                for tag in all_marker_prefixes
                for k in range(1, len(tag))
            )
            if (
                j_pos >= 0
                and not j_blocked_by_open_prefix
                and (r_pos < 0 or j_pos < r_pos)
                and (t_pos < 0 or j_pos < t_pos)
            ):
                if j_pos > 0:
                    out_parts.append(s[:j_pos])
                # Benign JSON probe: do NOT set last_push_entered_blocked until confirmed Hermes/think/rejected (RT-P1-07).
                self._json_buf = "{"
                self._json_bytes = 1
                self._json_depth = 1
                self._json_in_str = False
                self._json_esc = False
                self._json_await_key = True
                self._json_malformed = False
                s = self._consume_json_candidate(s[j_pos + 1 :], out_parts)
                continue
            if t_pos >= 0 and (r_pos < 0 or t_pos < r_pos):
                if t_pos > 0:
                    out_parts.append(s[:t_pos])
                self.last_push_entered_blocked = True
                self.tool_filter.in_call = True
                self.tool_filter.captured += s[t_pos:]
                self.tool_filter.pending = ""
                break
            if r_pos >= 0 and r_pair is not None:
                if r_pos > 0:
                    out_parts.append(s[:r_pos])
                self.last_push_entered_blocked = True
                self.reasoning_filter._stack.append(r_pair)
                rem = self.reasoning_filter.consume_in_think(s[r_pos + r_len :])
                if not rem:
                    break
                s = self.tool_filter.pending + self.reasoning_filter.pending + rem
                self.tool_filter.pending = ""
                self.reasoning_filter.pending = ""
                continue
            hold = 0
            all_prefixes = (*(op for op, _cl in self.reasoning_filter.pairs), *_TOOL_MARKS)
            for tag in all_prefixes:
                for k in range(1, len(tag)):
                    if s.endswith(tag[:k]):
                        hold = max(hold, k)
            safe, tail_hold = (s[:-hold], s[-hold:]) if hold else (s, "")
            if safe:
                out_parts.append(safe)
            if tail_hold:
                if any(op.startswith(tail_hold) for op, _cl in self.reasoning_filter.pairs):
                    self.reasoning_filter.pending = tail_hold
                else:
                    self.tool_filter.pending = tail_hold
            break
        return "".join(out_parts)

    def flush(self, *, drop_partial_tool: bool = False) -> str:
        if self.tool_filter.rejected:
            self._terminal_blocked = True
            self._reset_json_scan()
            self.reasoning_filter.reset()
            self.tool_filter.pending = ""
            self.pre_control_filter.flush(drop_partial=True)
            return ""
        parts: list[str] = []
        if not self.tool_filter.in_call and self._json_depth == 0:
            tail_pre = self.pre_control_filter.flush(drop_partial=True)
            if tail_pre:
                if self.reasoning_filter.in_think:
                    self._terminal_blocked = True
                    after = self.reasoning_filter.consume_in_think(tail_pre)
                    if after:
                        pub = self._route_public_text(after)
                        if pub:
                            parts.append(pub)
                else:
                    buf = self.tool_filter.pending + self.reasoning_filter.pending + tail_pre
                    self.tool_filter.pending = ""
                    self.reasoning_filter.pending = ""
                    pub = self._route_public_text(buf)
                    if pub:
                        parts.append(pub)
        else:
            self.pre_control_filter.flush(drop_partial=True)
        if self._json_buf:
            raw_j = self._json_buf
            was_malformed = self._json_malformed
            self._reset_json_scan()
            # Strong truncated Hermes envelopes OR malformed objects containing top-level/nested Hermes intent fail closed!
            if _has_nested_hermes_intent(raw_j, strong_only=not was_malformed):
                self.tool_filter.reject()
                self.last_push_entered_blocked = True
                self._terminal_blocked = True
                return ""
            elif not (drop_partial_tool and _looks_like_partial_hermes_json(raw_j)):
                prev_blocked = self.last_push_entered_blocked
                self.last_push_entered_blocked = False
                clean_j = self._sanitize_failed_json(raw_j)
                if self.last_push_entered_blocked or self.reasoning_filter.in_think or self.tool_filter.rejected:
                    self._terminal_blocked = True
                self.last_push_entered_blocked = prev_blocked or self.last_push_entered_blocked
                if self.tool_filter.rejected:
                    return ""
                if clean_j:
                    parts.append(clean_j)
        # Preserve any blocking state discovered before ReasoningSpanFilter.flush() clears its stack (R12-RT-P1-02).
        if self.reasoning_filter.in_think or self.tool_filter.in_call or self.tool_filter.rejected:
            self._terminal_blocked = True
        tail_reason = self.reasoning_filter.flush(drop_partial=False)
        if tail_reason:
            s_tool = self.tool_filter.push(tail_reason)
            if self.tool_filter.in_call or self.tool_filter.rejected:
                self._terminal_blocked = True
            if s_tool:
                parts.append(s_tool)
        tail_tool = self.tool_filter.flush(drop_partial=drop_partial_tool)
        if tail_tool:
            parts.append(tail_tool)
        return "".join(parts)


class SpokenPipeline:
    """Stateful text-commit pipeline: PublicTextFilter (Reasoning + Bare-JSON + Tool) -> ControlFilter -> optional MathSpeech -> SpokenText -> WordSpace."""

    def __init__(
        self,
        *,
        hold_chars: int = 48,
        spoken_v2: bool = True,
        math_speech: bool = True,
        lang: str = "ja",
        controls: tuple[str, ...] = DEFAULT_CONTROL_SPELLING,
        think_open: str = "<think>",
        think_close: str = "</think>",
    ) -> None:
        self.hold_chars = hold_chars
        self.spoken_v2 = spoken_v2
        self.math_speech_enabled = math_speech
        self.lang = lang
        self.controls = controls
        self.think_open = think_open
        self.think_close = think_close
        self._init_filters()
        self.committed = ""
        self._need_boundary_space = False

    def _init_filters(self) -> None:
        self.public_filter = PublicTextFilter(
            open_tag=self.think_open,
            close_tag=self.think_close,
            controls=self.controls,
        )
        self.reasoning_filter = self.public_filter.reasoning_filter
        self.tool_filter = self.public_filter.tool_filter
        self.pre_control_filter = self.public_filter.pre_control_filter
        self.control_filter = ControlFilter(self.controls)
        drop_re = re.compile("|".join(re.escape(t) for t in self.controls)) if self.controls else None
        # Only run MathSpeech for zh/en (Japanese replies keep native reading without Chinese formula words)
        use_math = self.math_speech_enabled and self.lang in ("zh", "en")
        self.math: MathSpeech | None = MathSpeech(drop=drop_re) if use_math else None
        if self.math is not None and self.lang in ("zh", "en"):
            self.math.lang = self.lang
        self.spoken = SpokenText(hold_chars=self.hold_chars, spoken_v2=self.spoken_v2)
        self.space = WordSpace()

    def adopt_prefix(self, prefix: str) -> None:
        """Reset ALL internal filter states cleanly and adopt an already-sealed spoken prefix."""
        self._init_filters()
        self.committed = prefix
        self.spoken.line_start = False
        stripped = prefix.rstrip()
        if stripped:
            self.spoken.last = prefix[-1]
            self.spoken.last_nonspace = stripped[-1]
            self.space.last = prefix[-1]
        self._need_boundary_space = bool(prefix and prefix[-1].isascii() and not prefix[-1].isspace())

    def _apply_boundary_space(self, out: str) -> str:
        if not out or not self._need_boundary_space:
            return out
        self._need_boundary_space = False
        first = out[0]
        if first.isspace() or first in ",.!?;:)]}'\"”’" or not first.isascii():
            return out
        return " " + out

    @property
    def uncommitted(self) -> str:
        """Chronological tail currently held inside non-suppressed downstream-to-upstream buffers."""
        parts: list[str] = [self.spoken.tail]
        if self.math is not None:
            parts.append(self.math.tail)
        parts.append(self.control_filter.pending)
        parts.append(self.public_filter.pending_text)
        return "".join(parts)

    def copy(self) -> "SpokenPipeline":
        return copy.deepcopy(self)

    def flush_completed_delimiters(self) -> str:
        """Resolve completed trailing emphasis & non-LaTeX numeric lookahead without flushing unclosed drafts."""
        parts: list[str] = []
        if (
            self.math is not None
            and not self.math.opener
            and self.math.raw
            and not self.math.raw.endswith("\\")
            and not self.spoken.tail
        ):
            sm = self.math.finish()
            if sm:
                s_sp = self.spoken.push(sm)
                if s_sp:
                    out_m = self.space.push(s_sp)
                    if out_m:
                        out_m = self._apply_boundary_space(out_m)
                        self.committed += out_m
                        parts.append(out_m)
        s = self.spoken.finish_completed_delimiters()
        if s:
            out = self.space.push(s)
            if out:
                out = self._apply_boundary_space(out)
                self.committed += out
                parts.append(out)
        if not self.spoken.tail:
            s_fin = self.space.finish()
            if s_fin:
                s_fin = self._apply_boundary_space(s_fin)
                self.committed += s_fin
                parts.append(s_fin)
        return "".join(parts)

    def push_downstream(self, piece: str) -> str:
        """Push already reasoning- and tool-sanitized text into ControlFilter -> MathSpeech -> SpokenText -> WordSpace."""
        if not piece:
            return ""
        s = self.control_filter.push(piece)
        if not s:
            return ""
        if self.math is not None:
            s = self.math.push(s)
            if not s:
                return ""
        s = self.spoken.push(s)
        if not s:
            return ""
        out = self.space.push(s)
        if out:
            out = self._apply_boundary_space(out)
            self.committed += out
        return out

    def push(self, piece: str) -> str:
        """Push raw model output through unified PublicTextFilter (pre-control + reasoning + JSON/tool) -> downstream spoken pipeline."""
        if not piece:
            return ""
        clean = self.public_filter.push(piece)
        if not clean:
            return ""
        return self.push_downstream(clean)

    def flush_downstream_speech(self, *, drop_unclosed_double: bool = True) -> str:
        """Finalize buffered downstream speech stages (ControlFilter -> MathSpeech -> SpokenText -> WordSpace)
        at a structured tool-call boundary so pre-tool speech ALWAYS precedes tool callbacks (R12-RT-P1-03).
        """
        parts: list[str] = []
        tail_ctrl = self.control_filter.flush(drop_partial=True)
        if tail_ctrl:
            s = self.math.push(tail_ctrl) if self.math is not None else tail_ctrl
            if s:
                s = self.spoken.push(s)
            if s:
                out = self.space.push(s)
                if out:
                    out = self._apply_boundary_space(out)
                    self.committed += out
                    parts.append(out)
        if self.math is not None:
            sm = self.math.finish()
            if sm:
                s_sp = self.spoken.push(sm)
                if s_sp:
                    out = self.space.push(s_sp)
                    if out:
                        out = self._apply_boundary_space(out)
                        self.committed += out
                        parts.append(out)
        s = self.spoken.finish(drop_unclosed_double=drop_unclosed_double)
        if s:
            out = self.space.push(s)
            if out:
                out = self._apply_boundary_space(out)
                self.committed += out
                parts.append(out)
        s_fin = self.space.finish()
        if s_fin:
            s_fin = self._apply_boundary_space(s_fin)
            self.committed += s_fin
            parts.append(s_fin)
        return "".join(parts)

    def seal(self, *, drop_unclosed_double: bool = True, drop_partial_tool: bool = False) -> str:
        """Flush every buffered stage in strict upstream-to-downstream order."""
        parts: list[str] = []
        tail_pub = self.public_filter.flush(drop_partial_tool=drop_partial_tool)
        if tail_pub:
            out = self.push_downstream(tail_pub)
            if out:
                parts.append(out)
        tail_ctrl = self.control_filter.flush(drop_partial=True)
        if tail_ctrl:
            s = self.math.push(tail_ctrl) if self.math is not None else tail_ctrl
            if s:
                s = self.spoken.push(s)
                if s:
                    out = self.space.push(s)
                    if out:
                        out = self._apply_boundary_space(out)
                        self.committed += out
                        parts.append(out)
        if self.math is not None:
            s = self.math.finish()
            if s:
                s = self.spoken.push(s)
                if s:
                    out = self.space.push(s)
                    if out:
                        out = self._apply_boundary_space(out)
                        self.committed += out
                        parts.append(out)
        s = self.spoken.finish(drop_unclosed_double=drop_unclosed_double)
        if s:
            out = self.space.push(s)
            if out:
                out = self._apply_boundary_space(out)
                self.committed += out
                parts.append(out)
        s = self.space.finish()
        if s:
            s = self._apply_boundary_space(s)
            self.committed += s
            parts.append(s)
        return "".join(parts)
