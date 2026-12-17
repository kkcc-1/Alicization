"""English verbalization for internal Chinese math tokens (ported from fish-realtime TWS).

``mathspeech`` works formulas out in Chinese structural tokens; for English replies this pass
replaces those structural words with natural spoken English equivalents.
"""

from __future__ import annotations

import re

ENGLISH = {
    "小于等于": "is less than or equal to",
    "大于等于": "is greater than or equal to",
    "不等于": "does not equal",
    "约等于": "is approximately",
    "等于": "equals",
    "小于": "is less than",
    "大于": "is greater than",
    "正负": "plus or minus",
    "无穷大": "infinity",
    "除以": "divided by",
    "乘": "times",
    "加": "plus",
    "减": "minus",
    "正": "positive",
    "负": "negative",
    "分之": "over",
    "的平方": "squared",
    "的立方": "cubed",
    "的次方": "to the power of",
    "摄氏度": "degrees Celsius",
    "度": "degrees",
    "又": "and",
    "根号": "square root of",
    "π": "pi",
}
WORD = re.compile("|".join(map(re.escape, sorted(ENGLISH, key=len, reverse=True))))
LOG = re.compile(r"(?<!除)以(.*?)为底的对数")
ROOT = re.compile(r"([A-Za-z0-9.π]*)次根号")


def ordinal(index: str) -> str:
    """A root's index in English: cube, 4th, 21st, nth."""
    if index == "3":
        return "cube"
    if not index.isdigit():
        return index + "th"
    return index + ("th" if index[-2:-1] == "1" else {"1": "st", "2": "nd", "3": "rd"}.get(index[-1], "th"))


def english(said: str) -> str:
    s = LOG.sub(r" log base \1 ", said)
    s = ROOT.sub(lambda m: f" {ordinal(m.group(1))} root of ", s)
    s = WORD.sub(lambda m: f" {ENGLISH[m.group()]} ", s).replace("（", "(").replace("）", ")")
    s = re.sub(r"\(\s+", "(", re.sub(r"\s+\)", ")", s))
    return re.sub(r"\s+", " ", s).strip()
