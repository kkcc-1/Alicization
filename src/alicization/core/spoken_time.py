"""Spoken Japanese forms of a date and time, written in kanji numerals for the clock line of the system prompt.

Replies are spoken, so a model given only digits ("11月12日 01:30") converts them to spoken numerals itself and
sometimes slips (it said いちがつじゅうに日 on November 12th). The clock line therefore also carries the exact
spoken form for the model to copy: 「二千二十六年十一月十二日、木曜日」「午前一時三十分」.
"""

from __future__ import annotations

from datetime import datetime

_DIGITS = "〇一二三四五六七八九"
_WEEKDAYS_JA = "月火水木金土日"


def kanji_number(n: int) -> str:
    """Standard kanji numeral for 0 <= n <= 9999: 11 -> 十一, 23 -> 二十三, 2026 -> 二千二十六, 0 -> 〇."""
    if not 0 <= n <= 9999:
        raise ValueError(f"kanji_number supports 0..9999, got {n}")
    if n == 0:
        return _DIGITS[0]
    out = []
    for value, unit in ((1000, "千"), (100, "百"), (10, "十")):
        q, n = divmod(n, value)
        if q:
            out.append(("" if q == 1 else _DIGITS[q]) + unit)
    if n:
        out.append(_DIGITS[n])
    return "".join(out)


def spoken_date_ja(now: datetime) -> str:
    """二千二十六年十一月十二日、木曜日"""
    return (f"{kanji_number(now.year)}年{kanji_number(now.month)}月{kanji_number(now.day)}日、"
            f"{_WEEKDAYS_JA[now.weekday()]}曜日")


def spoken_time_ja(now: datetime) -> str:
    """12-hour spoken time: 午前一時三十分, 午後十一時五十九分, 午前九時ちょうど, 午前零時ちょうど, 正午, 午後零時五分."""
    h, m = now.hour, now.minute
    if h == 12 and m == 0:
        return "正午"
    half = "午前" if h < 12 else "午後"
    hour = f"{half}{'零' if h % 12 == 0 else kanji_number(h % 12)}時"
    return hour + ("ちょうど" if m == 0 else f"{kanji_number(m)}分")


def spoken_line_ja(now: datetime) -> str:
    """Tail of the Japanese clock line for brains with ``spoken_time``: the spoken forms and when to use them."""
    return (f"声に出すときの読み方は「{spoken_date_ja(now)}」「{spoken_time_ja(now)}」。"
            "時間や日付を聞かれたら、この読み方をそのまま使ってください。")
