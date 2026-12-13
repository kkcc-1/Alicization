"""``reason.say_check``: does what she says after ``think`` match the solver's conclusion, in the reply language?

The brain relays the solver's ``answer`` in the character's voice (the tool continuation). Seen on the V22 acceptance
set (dev dH02, 2026-11-19): the conclusion said Friday and she said Saturday (she re-derived the weekday), and a
Japanese reply relayed a Chinese conclusion word for word (「下周五是十一月二十七日，星期五。」); the reply-language
guard's forced regeneration came back in Chinese again and was let through.

``check_said`` compares the dates (month / day), weekdays and numbers in the spoken text with those of the conclusion
(answer + reason line), the question and today's date, and checks every clause's script (turn/language.guard_script).
It is deliberately one-sided: something she says that the conclusion does not support is a mismatch; leaving
something out is not (a short reply may say only the weekday). Numbers 0 and 1 are ignored (counters, 一つ, 一度).

Pure functions, no I/O.
"""

from __future__ import annotations

import datetime as dt
import re
import unicodedata
from typing import Iterable

_DIG = {"〇": 0, "零": 0, "一": 1, "二": 2, "两": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8,
        "九": 9}
_UNIT = {"十": 10, "百": 100, "千": 1000}
_KNUM = re.compile(r"[〇零一二两兩三四五六七八九十百千万萬]+")


def _kanji_number(s: str) -> int | None:
    """「二十七」 -> 27, 「二〇二七」 -> 2027, 「三万六千」 -> 36000; None when it is not a number."""
    if not s:
        return None
    if all(c in _DIG for c in s) and len(s) > 1:
        return int("".join(str(_DIG[c]) for c in s))          # digit by digit: 二〇二七
    total, section, cur = 0, 0, None
    for c in s:
        if c in _DIG:
            cur = _DIG[c]
        elif c in _UNIT:
            section += (1 if cur is None else cur) * _UNIT[c]
            cur = None
        elif c in "万萬":
            total += (section + (cur or 0)) * 10000
            section, cur = 0, None
        else:
            return None
    return total + section + (cur or 0)


# a kanji run that is part of a word, not a number: 一緒 / 一番 / 一度 ... are left as they are by requiring the run
# to be followed or preceded by a date / counter character or to be two characters or more
_KEEP_AFTER = "月日号號年時点分秒天周週回個つ人円元度歳才つ倍番"


def normalize_numbers(text: str) -> str:
    """NFKC, then kanji numerals to Arabic digits where they read as numbers (「十一月二十七日」 -> 「11月27日」).
    A single kanji digit is converted only before a date / counter character (so 「一緒」「一番」 stay)."""
    t = unicodedata.normalize("NFKC", text or "")
    t = re.sub(r"(?<=\d)[,，](?=\d{3}(?!\d))", "", t)        # 3,200 -> 3200

    def rep(m: re.Match[str]) -> str:
        s = m.group(0)
        nxt = t[m.end():m.end() + 1]
        if s in ("万", "萬", "千", "百") or (len(s) == 1 and nxt not in _KEEP_AFTER) or (
                s == "一" and nxt in "つ人番度"):
            return s
        n = _kanji_number(s)
        return s if n is None else str(n)

    # the weekday after 星期 / 周 / 礼拜 stays a kanji (星期五 is Friday, not 5)
    out, last = [], 0
    for m in _KNUM.finditer(t):
        before = t[max(0, m.start() - 2):m.start()]
        if before.endswith(("星期", "礼拜", "禮拜")) or before[-1:] in ("周", "週"):
            continue
        out.append(t[last:m.start()])
        out.append(rep(m))
        last = m.end()
    out.append(t[last:])
    return "".join(out)


WEEKDAY_EN = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_JA_WD = "月火水木金土日"
_ZH_WD = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6, "1": 0, "2": 1, "3": 2, "4": 3,
          "5": 4, "6": 5, "7": 6}
_RE_JA_WD = re.compile(r"([月火水木金土日])曜")
_RE_ZH_WD = re.compile(r"(?:星期|礼拜|禮拜|周|週)([一二三四五六日天1-7])")
_RE_EN_WD = re.compile(r"\b(" + "|".join(WEEKDAY_EN) + r")\b", re.I)
_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
           "november", "december")
_MON_RE = "|".join(m[:3] + "(?:" + m[3:] + ")?" for m in _MONTHS)
_RE_YMD = re.compile(r"(\d{4})\s*[年/.-]\s*(\d{1,2})\s*[月/.-]\s*(\d{1,2})\s*[日号號]?")
_RE_MD = re.compile(r"(\d{1,2})\s*月\s*(\d{1,2})\s*[日号號]")
_RE_EN_MD = re.compile(r"\b(" + _MON_RE + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b(?:,?\s*(\d{4}))?", re.I)
_RE_EN_DM = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(" + _MON_RE + r")\b\.?(?:,?\s*(\d{4}))?", re.I)
_RE_NUM = re.compile(r"\d+(?:\.\d+)?")


def _month_no(name: str) -> int:
    n = name.lower()[:3]
    return next(i + 1 for i, m in enumerate(_MONTHS) if m.startswith(n))


class Facts:
    """Dates ((year or None, month, day)), weekdays (0 = Monday) and other numbers found in a text."""

    def __init__(self, dates: list[tuple[int | None, int, int]], weekdays: set[int], numbers: set[float]):
        self.dates, self.weekdays, self.numbers = dates, weekdays, numbers

    def __repr__(self) -> str:   # pragma: no cover - debugging aid
        return f"Facts(dates={self.dates}, weekdays={sorted(self.weekdays)}, numbers={sorted(self.numbers)})"


def facts(text: str) -> Facts:
    t = normalize_numbers(text)
    dates: list[tuple[int | None, int, int]] = []
    spans: list[tuple[int, int]] = []

    def take(m: re.Match[str], y: int | None, mo: int, d: int) -> None:
        if 1 <= mo <= 12 and 1 <= d <= 31:
            dates.append((y, mo, d))
            spans.append(m.span())

    for m in _RE_YMD.finditer(t):
        take(m, int(m.group(1)), int(m.group(2)), int(m.group(3)))
    for m in _RE_MD.finditer(t):
        if not any(a <= m.start() < b for a, b in spans):
            take(m, None, int(m.group(1)), int(m.group(2)))
    for m in _RE_EN_MD.finditer(t):
        take(m, int(m.group(3)) if m.group(3) else None, _month_no(m.group(1)), int(m.group(2)))
    for m in _RE_EN_DM.finditer(t):
        if not any(a <= m.start() < b for a, b in spans):
            take(m, int(m.group(3)) if m.group(3) else None, _month_no(m.group(2)), int(m.group(1)))
    wds = {_JA_WD.index(m.group(1)) for m in _RE_JA_WD.finditer(t)}
    wds |= {_ZH_WD[m.group(1)] for m in _RE_ZH_WD.finditer(t)}
    wds |= {WEEKDAY_EN.index(m.group(1).lower()) for m in _RE_EN_WD.finditer(t)}
    rest = list(t)
    for a, b in spans:
        for i in range(a, b):
            rest[i] = " "
    nums = {float(x) for x in _RE_NUM.findall("".join(rest))}
    return Facts(dates, wds, nums)


def _weekday(y: int, m: int, d: int) -> int | None:
    try:
        return dt.date(y, m, d).weekday()
    except ValueError:
        return None


_ZH_MARK = frozenset("是号號星期礼拜禮还这這么麼们們个吗嗎呢吧")


def check_said(said: str | Iterable[str], answer: str, reason: str = "", *, today: dt.date | None = None,
               question: str = "", language: str | None = None, work: str = "") -> str | None:
    """None when what she said fits the conclusion, else why not: ``language:<script>``, ``date:<m>/<d>``,
    ``weekday:<n>`` or ``number:<x>``. ``said``: the reply text or its clauses (each clause's script is checked
    against ``language`` with turn/language.guard_script when given). ``work``: the solver's tool outputs (date_calc
    and holiday_date lines), part of the conclusion."""
    from alicization.turn.language import guard_script, wrong_language
    clauses = [said] if isinstance(said, str) else list(said)
    if language:
        from alicization.turn.language import zh_evidence
        for c in clauses:
            s = guard_script(c, language)
            if wrong_language(s, language):
                return f"language:{s}"
            if (language != "zh" and s == "unknown" and zh_evidence(c) == "weak"
                    and any(ch in _ZH_MARK for ch in c)):
                return "language:zh"     # a kana-free clause of 8+ ideographs with a word only Chinese uses
    text = "".join(clauses)
    if language and language != "zh":
        # the whole reply, kana-free and Chinese by weak evidence only (8+ ideographs): Chinese when it also has a
        # word of everyday Chinese that Japanese text does not use (「下周五是十一月二十七日，星期五。」)
        from alicization.turn.language import detect_script, has_kana
        if not has_kana(text) and detect_script(text) == "zh" and any(c in _ZH_MARK for c in text):
            return "language:zh"
    sp = facts(text)
    concl = facts(f"{answer}\n{reason}")
    wk = facts(work)        # the solver's tool outputs: dates and numbers it worked with (not its weekdays: today's
    #                         weekday is in nearly every date_calc line)
    q = facts(question)
    # dates: month / day must be the conclusion's (or the question's: she may repeat what was asked)
    ok_md = {(m, d) for _, m, d in concl.dates + q.dates + wk.dates}
    if today is not None:
        ok_md.add((today.month, today.day))
    concl_wd = set(concl.weekdays)
    for y, m, d in sp.dates:
        if (m, d) in ok_md:
            continue
        if not concl.dates and concl_wd and today is not None and any(
                _weekday(yy, m, d) in concl_wd for yy in ((y,) if y else (today.year, today.year + 1))):
            continue        # the conclusion is only a weekday; she named the date it is the weekday of
        return f"date:{m}/{d}"
    # weekdays: the conclusion's own, else those of its dates (its year, or this year and next), today's when she
    # says today
    ok_wd = set(concl.weekdays)
    if not ok_wd and today is not None:
        for y, m, d in concl.dates:
            for yy in ((y,) if y else (today.year, today.year + 1)):
                w = _weekday(yy, m, d)
                if w is not None:
                    ok_wd.add(w)
    if sp.weekdays and ok_wd:
        allowed = set(ok_wd)
        if today is not None and re.search(r"今日|今天|today", text, re.I):
            allowed.add(today.weekday())
        allowed |= q.weekdays
        for w in sp.weekdays:
            if w not in allowed:
                return f"weekday:{w}"
    # numbers: those of the conclusion, the question, the dates involved and today's date; 0 and 1 are ignored
    ok_n = set(concl.numbers) | set(q.numbers) | set(wk.numbers)
    for y, m, d in concl.dates + q.dates + wk.dates + sp.dates:
        ok_n |= {float(m), float(d)} | ({float(y)} if y else set())
    if today is not None:
        ok_n |= {float(today.year), float(today.month), float(today.day)}
    for x in sp.numbers:
        if x in (0.0, 1.0) or x in ok_n:
            continue
        if x < 24 and (x + 12 in ok_n or x - 12 in ok_n):
            continue        # a clock hour said in 12-hour form (4時 for 16:15)
        return f"number:{x:g}"
    return None


# What the brain reads in the retry after a mismatch (a system line next to the continuation; reply language).
SAY_RETRY_NOTES = {
    "ja": "（さっきの言い方は結論と合っていなかった。結論は「{answer}」。日付・曜日・数字を一つも変えず、自分で計算し直さず、"
          "日本語だけで一、二文で伝える。）",
    "zh": "（刚才的说法和结论对不上。结论是「{answer}」。日期、星期、数字一个都不要改，也不要自己重新算，只用简体中文说一两句。）",
    "en": "(What you just said did not match the conclusion. The conclusion is \"{answer}\". Say it in one or two "
          "sentences in English only, without changing any date, weekday or number and without working it out again.)",
}
# The line said when the retry does not match either: the conclusion itself (in the reply language when the solver
# was asked to write it so: reason.answer_language).
SAY_FALLBACK = {"ja": "答えは、{answer}です。", "zh": "答案是{answer}。", "en": "The answer is {answer}."}
# Added to a think result for the brain (reason.say_check): say the conclusion as it is, in the reply language.
SAY_NOTES = {
    "ja": "answer の日付・曜日・数字は変えずにそのまま、日本語で一、二文で伝える。曜日を自分で足したり計算し直したりしない。"
          "ユーザーの中国語や英語の言い回しをそのまま繰り返さない。",
    "zh": "把 answer 里的日期、星期、数字原样用简体中文说一两句，不要自己补算星期或重新计算，不要照搬对方的日语或英语说法。",
    "en": "Say the answer's dates, weekdays and numbers exactly as given, in English, in one or two sentences. Do not "
          "add or recompute a weekday. Do not repeat the user's Japanese or Chinese wording.",
}


def fallback_line(answer: str, language: str) -> str:
    a = (answer or "").strip().rstrip("。.")
    a = re.sub(r"\s*[（(]\s*", "、" if language != "en" else ", ", a)
    a = re.sub(r"\s*[）)]\s*", "", a)
    return SAY_FALLBACK.get(language, SAY_FALLBACK["ja"]).format(answer=a)
