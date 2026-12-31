"""How long a clause may take to say.

The voice model decides by itself when a clause is over. On a very short clause it sometimes does not: an
interjection of two or three characters, above all one sent with an emotion, has come out as up to 18.6 s of
non-verbal sound (the worker's own limit of 400 frames) where half a second was due. Two guards follow from the
length of the text, and both are pure functions so that the session and the segmenter agree on what "short" is:

  * ``frame_cap(text)``: the most frames a clause of this length may take. Generous for real speech (about
    twice an unhurried reading), tight enough that a run-away ends within a second or two.
  * ``is_short(text)``: a clause too short to carry an emotion; it is spoken in the plain voice.

``spoken_units`` is a rough count of syllables: a CJK character or kana is one, a digit two (numbers are read
out long), three Latin letters one, and a bracketed tag such as ``[sigh]`` four (a sound of its own).
"""

from __future__ import annotations

import math
import re

FRAMES_PER_S = 44100 / 2048          # the codec's frame rate at the downlink sample rate
BASE_S = 0.7                         # room every clause gets, however short
PER_UNIT_S = 0.45                    # room per unit (an unhurried reading takes 0.2-0.35 s)
MIN_FRAMES = 24
SHORT_UNITS = 4.0                    # below this a clause is an interjection

_TAG_RE = re.compile(r"\[[a-z_]+\]|\([a-z_ ]+\)")


def spoken_units(text: str) -> float:
    tags = len(_TAG_RE.findall(text))
    units = 4.0 * tags
    latin = 0
    for ch in _TAG_RE.sub("", text):
        if ch.isdigit():
            units += 2.0
        elif ch.isascii():
            latin += ch.isalpha()
        elif ch.isalpha():            # CJK ideographs, kana, hangul, other scripts: one unit a character
            units += 1.0
    return units + latin / 3.0


def frame_cap(text: str, limit: int | None = None) -> int:
    """The frame limit to synthesize ``text`` with; never above ``limit`` (the worker's own) when one is given."""
    frames = max(MIN_FRAMES, math.ceil(FRAMES_PER_S * (BASE_S + PER_UNIT_S * spoken_units(text))))
    return min(frames, limit) if limit else frames


def is_short(text: str) -> bool:
    """Whether a clause has too few words to carry an emotion safely. Its tags do not make it longer: 「[sigh]嗯，」
    is as short as 「嗯，」 (a tag takes time to sound, which ``frame_cap`` counts, but gives the model no words)."""
    return spoken_units(_TAG_RE.sub("", text)) < SHORT_UNITS
