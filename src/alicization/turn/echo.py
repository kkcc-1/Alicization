"""Is a transcribed piece of "user speech" the assistant's own voice coming back through the microphone?

Used by the controller's echo filter on the overlap path (``overlap_echo_*``, internal architecture and by the D3 echo guard. Text only: the transcript of the overlap phrase is compared with the text the
assistant has played (the caller builds that reference from the clauses that had started playing).

Normalisation before comparing (per character, so positions map back to the original transcript): NFKC, lower case,
katakana -> hiragana, traditional -> simplified Chinese (OpenCC ``t2s``; skipped when OpenCC is missing), and every
space, punctuation mark and symbol dropped. There is no Japanese reading tool in the serving environment, so a kanji
word the ASR writes in kana (中 / なか) does not match: the thresholds are set for character overlap and are lower
than an exact-match rule would need.
"""

from __future__ import annotations

import difflib
import re
import unicodedata

_DROP = re.compile(r"[\s\W_]")
_T2S = None
_T2S_TRIED = False


def _t2s(ch: str) -> str:
    global _T2S, _T2S_TRIED
    if not _T2S_TRIED:
        _T2S_TRIED = True
        try:
            import opencc
            _T2S = opencc.OpenCC("t2s")
        except Exception:  # noqa: BLE001 - normalisation without the Chinese folding
            _T2S = None
    return _T2S.convert(ch) if _T2S is not None else ch


def _norm_char(ch: str) -> str:
    s = unicodedata.normalize("NFKC", ch).lower()
    out = []
    for c in s:
        o = ord(c)
        if 0x30A1 <= o <= 0x30F6:            # katakana -> hiragana
            c = chr(o - 0x60)
        if _DROP.match(c):
            continue
        if "㐀" <= c <= "鿿":
            c = _t2s(c)
        out.append(c)
    return "".join(out)


def normalize(text: str) -> tuple[str, list[int]]:
    """(normalised text, index into ``text`` of every normalised character)."""
    chars: list[str] = []
    index: list[int] = []
    for i, ch in enumerate(text or ""):
        for c in _norm_char(ch):
            chars.append(c)
            index.append(i)
    return "".join(chars), index


def norm(text: str) -> str:
    return normalize(text)[0]


def echo_match(transcript: str, reference: str, min_block: int = 2, short_chars: int = 0) -> tuple[float, str, int]:
    """(share of the transcript's normalised characters that lie in blocks of at least ``min_block`` characters also
    found in ``reference``, the rest of the transcript in its original writing, how many normalised characters the
    rest has). Share 0 for an empty transcript or reference.

    When ``short_chars > 0`` and ``len(t) <= short_chars``, the whole normalised transcript must occur contiguously in
    ``reference`` (mirroring ``echo_match_words`` ``short_words`` for Latin scripts), so short Japanese / Chinese
    interruptions do not match scattered 2-char bigrams across the assistant's reply."""
    t, idx = normalize(transcript)
    r = norm(reference)
    if not t or not r:
        return 0.0, transcript or "", len(t)
    if short_chars > 0 and len(t) <= short_chars:
        if t in r:
            return 1.0, "", 0
        return 0.0, transcript or "", len(t)
    matched = [False] * len(t)
    for b in difflib.SequenceMatcher(None, t, r, autojunk=False).get_matching_blocks():
        if b.size >= min_block:
            for k in range(b.a, b.a + b.size):
                matched[k] = True
    n = sum(matched)
    keep = sorted({idx[k] for k in range(len(t)) if not matched[k]})
    rest = "".join((transcript or "")[i] for i in keep)
    return n / len(t), rest, len(t) - n


def echo_tail(transcript: str, reference: str, min_block: int = 2, short_chars: int = 0) -> tuple[str, int]:
    """The part of the transcript after its last block (``min_block``+ characters) found in ``reference``, in its
    original writing, and its normalised length: what the user said after the echo (their words come at the end of
    an accumulated overlap phrase that started with the reply's own voice). Mismatched characters scattered between
    matched blocks (the ASR wrote a word of the reply in another script) are not part of it."""
    t, idx = normalize(transcript)
    r = norm(reference)
    if not t:
        return "", 0
    if short_chars > 0 and len(t) <= short_chars:
        if r and t in r:
            return "", 0
        return transcript or "", len(t)
    last = 0
    if r:
        for b in difflib.SequenceMatcher(None, t, r, autojunk=False).get_matching_blocks():
            if b.size >= min_block:
                last = max(last, b.a + b.size)
    if last >= len(t):
        return "", 0
    return (transcript or "")[idx[last]:], len(t) - last


def echo_of(transcript: str, reference: str, share: float = 0.6, short_chars: int = 0) -> bool:
    """At least ``share`` of the transcript is the reference's own words (blocks of 2+ characters)."""
    t = norm(transcript)
    if len(t) < 2 or not norm(reference):
        return False
    return echo_match(transcript, reference, short_chars=short_chars)[0] >= share


# ---------------------------------------------------------------- Latin script: words, not letters
# (controller.overlap_echo_latin_words) With letters as units an English transcript matches almost any English reply
# (「Stop.」 -> s, t, o, p all occur; share .75 against a story that never says "stop"): 39 / 120 English
# interruptions were judged echo with no echo present (DuplexAddr-en dev, V19). For a transcript without CJK
# characters the units are lower-cased words; a transcript of at most ``short_words`` words is echo only when the whole
# word sequence occurs in the reference; a longer one counts the words in runs of ``min_block_words`` words also found
# there. Lengths are still reported in normalised characters (the residual thresholds are in characters).
_CJK = re.compile(r"[぀-ヿ㐀-鿿豈-﫿]")
_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def is_latin(text: str) -> bool:
    """No CJK characters and at least one Latin letter."""
    return bool(text) and not _CJK.search(text) and bool(re.search(r"[A-Za-z]", text))


def _words(text: str) -> list[tuple[str, int, int]]:
    s = unicodedata.normalize("NFKC", text or "").lower().replace("-", "")
    return [(m.group(0).replace("'", ""), m.start(), m.end()) for m in _WORD.finditer(s)]


def _word_blocks(t: list[str], r: list[str], short_words: int, min_block_words: int) -> list[bool]:
    matched = [False] * len(t)
    if not t or not r:
        return matched
    if len(t) <= short_words:
        n = len(t)
        if any(r[i:i + n] == t for i in range(len(r) - n + 1)):
            return [True] * n
        return matched
    for b in difflib.SequenceMatcher(None, t, r, autojunk=False).get_matching_blocks():
        if b.size >= min_block_words:
            for k in range(b.a, b.a + b.size):
                matched[k] = True
    return matched


def echo_match_words(transcript: str, reference: str, short_words: int = 3,
                     min_block_words: int = 2) -> tuple[float, str, int]:
    """echo_match for a Latin-script transcript, with words as units: (share of the transcript's letters in matched
    words, the unmatched words in their original writing, their normalised length)."""
    tw = _words(transcript)
    r = [w for w, _, _ in _words(reference)]
    if not tw or not r:
        return 0.0, transcript or "", len(norm(transcript))
    m = _word_blocks([w for w, _, _ in tw], r, short_words, min_block_words)
    tot = sum(len(w) for w, _, _ in tw)
    hit = sum(len(w) for (w, _, _), k in zip(tw, m) if k)
    src = unicodedata.normalize("NFKC", transcript or "")
    rest = " ".join(src[a:b] for (_, a, b), k in zip(tw, m) if not k)
    return (hit / tot if tot else 0.0), rest, tot - hit


def echo_tail_words(transcript: str, reference: str, short_words: int = 3, min_block_words: int = 2) -> tuple[str, int]:
    """echo_tail with words as units: the words after the last matched one, and their normalised length."""
    tw = _words(transcript)
    r = [w for w, _, _ in _words(reference)]
    if not tw:
        return "", 0
    m = _word_blocks([w for w, _, _ in tw], r, short_words, min_block_words)
    last = max((i + 1 for i, k in enumerate(m) if k), default=0)
    if last >= len(tw):
        return "", 0
    src = unicodedata.normalize("NFKC", transcript or "")
    return src[tw[last][1]:], sum(len(w) for w, _, _ in tw[last:])


def echo_of_words(transcript: str, reference: str, share: float = 0.6) -> bool:
    tw = _words(transcript)
    if not tw or not norm(reference):
        return False
    return echo_match_words(transcript, reference)[0] >= share
