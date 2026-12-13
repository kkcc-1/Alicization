"""Bare one-line replies (request field ``bare_retry``, brain/openai_worker.py).

an earlier session (V20, Qwen3.8 + polite persona card, Chinese in / Japanese out): after one cut-off reply had entered the
history as 「十一月十八日ですね。」, the model answered more and more turns with only the user's topic plus
「ですね。」 (「羊肉ですね。」, 「「涼」ですね。」) and stopped there; each such reply in the history made the next more
likely. A reply that ends at a comma (「羊肉でしたら、」, a copy of a cut-off fragment) is never a whole reply either,
nor one that trails off in 「……」 (controller.history_interrupted_suffix marks cut-off replies in the history so; the
model sometimes copies the mark: 「“那凉”……」).

``is_bare_reply`` decides on the whole reply text (normalised), after the model ended it on its own; the worker
then asks once more with ``retry_note`` added to the reminder.
"""

from __future__ import annotations

import re

MAX_BARE_CHARS = 14
COMMA_END = ("、", "，", ",")
TRAIL_END = COMMA_END + ("…", "‥")
# optional interjection, then up to 12 characters of anything but a sentence end / comma, then the bare ending
_BARE_JA = re.compile(r"(?:(?:ふふっ|ふふ|まあ|はい|ええ|あら)[、,]\s*)?[^。！？!?、]{1,12}(?:です|なのです|でした|でしょう)ね[。！!]?")

RETRY_NOTES = {
    "ja": ("直前に書きかけた返事は、相手の言葉をなぞって「〜ですね。」と言うだけか、言いかけで終わっていた。"
           "今度はなぞるだけで終わらせず、相手の話に中身のある返事を一、二文で返す。"),
    "zh": "刚才写的回答只是重复了对方的话，或者话没说完。这次不要只重复，用一两句有内容的话回答对方。",
    "en": ("The reply you just drafted only echoed the user's words or stopped mid-sentence. Do not just echo: answer "
           "with one or two sentences that say something."),
}


def is_bare_reply(text: str) -> bool:
    """True for a whole reply that is only 「(ふふっ、)X ですね。」 (at most ``MAX_BARE_CHARS`` characters) or that
    ends at a comma or in 「…」."""
    t = (text or "").strip()
    if not t:
        return False
    if t.endswith(TRAIL_END):
        return True
    return len(t) <= MAX_BARE_CHARS and _BARE_JA.fullmatch(t) is not None


SENTENCE_END = ("。", "！", "？", "!", "?")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")
_LATIN_RE = re.compile(r"[A-Za-z]")
# Common English abbreviations whose trailing period does not end a sentence
_ABBREV = frozenset({
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "rd", "ave", "blvd", "mt", "ft",
    "vs", "etc", "eg", "ie", "us", "uk", "am", "pm", "no", "fig", "vol", "approx",
    "inc", "co", "ltd", "corp", "dept", "gov", "sen", "rep", "gen", "col", "lt", "sgt",
    "jan", "feb", "mar", "apr", "aug", "sep", "sept", "oct", "nov", "dec",
})


def _has_latin_sentence_period(t: str) -> bool:
    """True when a pure-Latin string already contains a completed sentence ending in '.'.

    Excludes ellipses ('...'), decimal numbers ('3.5'), domains ('a.com'), single-letter initials ('J.'),
    and common abbreviations ('Dr.', 'e.g.'). Never matches text containing CJK characters so Japanese
    utterances like '3.5で' remain governed by ``SENTENCE_END`` and ``_BARE_JA``.
    """
    if "." not in t or _CJK_RE.search(t) or not _LATIN_RE.search(t):
        return False
    n = len(t)
    for i, ch in enumerate(t):
        if ch != ".":
            continue
        # Ellipsis or consecutive dots
        if (i > 0 and t[i - 1] == ".") or (i + 1 < n and t[i + 1] == "."):
            continue
        # Must be followed by end-of-string, whitespace, or closing quote/paren
        after = t[i + 1:]
        if after and not (after[0].isspace() or after[0] in "\"')]}»”’"):
            continue
        # Must be preceded by an ASCII letter (not a digit like '3.5')
        if i == 0 or not ("A" <= t[i - 1] <= "Z" or "a" <= t[i - 1] <= "z"):
            continue
        # Extract the token immediately before the period (preserving internal dots like 'e.g' or 'U.S')
        j = i - 1
        while j >= 0 and (t[j].isalpha() or t[j] == "."):
            j -= 1
        tok = t[j + 1:i]
        compact = tok.replace(".", "").lower()
        if len(compact) <= 1 or compact in _ABBREV or "." in tok:
            continue
        return True
    return False


def may_be_bare(text_so_far: str) -> bool:
    """The reply so far could still turn out to be a whole bare reply: the worker sends none of it yet (a few
    tokens at most: past ``MAX_BARE_CHARS`` characters it never holds again).

    A reply so far that already holds a finished sentence and is not itself a bare 「Xですね。」 is let go at once
    (V22): the short pre-tool line 「はい、見てみますね。」 (controller.harness.preamble: short) is under
    ``MAX_BARE_CHARS`` and was held until the tool call's first delta, about 100 ms later (Qwen3.8 on vLLM). What
    could still follow and make the whole bare is only a comma ending inside the same 14 characters
    (「はい。羊肉でしたら、」), which longer replies escape too."""
    t = (text_so_far or "").strip()
    if len(t) > MAX_BARE_CHARS:
        return False
    if (any(ch in t for ch in SENTENCE_END) or _has_latin_sentence_period(t)) and not is_bare_reply(t):
        return False
    return True


def retry_note(lang: str) -> str:
    return RETRY_NOTES.get(lang) or RETRY_NOTES["ja"]
