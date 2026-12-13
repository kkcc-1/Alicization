"""Instant local tools for the talker: date/time and weather (JMA forecast JSON).

Both return a short Japanese fact that goes to the talker through the same path as a background web lookup:
an ``input`` turn after the user's turn (see ``brain.delegate.injection_turns``), which the talker restates in
character. No model call is involved; the weather tool is one HTTPS GET (about 50 ms from this host).

Weather data: Japan Meteorological Agency forecast JSON (``https://www.jma.go.jp/bosai/forecast/data/forecast/
<office>.json``; the endpoint is public but undocumented, so the parser is defensive). JMA content is under the
Public Data License 1.0, which requires attribution: every result carries ``attribution`` and the fact text
itself says "気象庁の予報". Do not present the forecast as our own.

``route(transcript, now)`` is the rule that decides whether an utterance is a date/time or weather question.
"""

from __future__ import annotations

import json
import re
import unicodedata
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Callable

JMA_URL = "https://www.jma.go.jp/bosai/forecast/data/forecast/{office}.json"
JMA_ATTRIBUTION = "出典：気象庁ホームページ（https://www.jma.go.jp/bosai/forecast/）"
WEEKDAYS = "月火水木金土日"

# city -> (JMA office code, forecast area code, temperature station name). Verified against the live JSON on
# 2026-11-10; the parser falls back to the first area / station if a code is missing.
CITIES: dict[str, tuple[str, str, str]] = {
    "札幌": ("016000", "016010", "札幌"), "仙台": ("040000", "040010", "仙台"),
    "さいたま": ("110000", "110010", "さいたま"), "千葉": ("120000", "120010", "千葉"),
    "東京": ("130000", "130010", "東京"), "横浜": ("140000", "140010", "横浜"),
    "新潟": ("150000", "150010", "新潟"), "金沢": ("170000", "170010", "金沢"),
    "長野": ("200000", "200010", "長野"), "静岡": ("220000", "220010", "静岡"),
    "名古屋": ("230000", "230010", "名古屋"), "京都": ("260000", "260010", "京都"),
    "大阪": ("270000", "270000", "大阪"), "神戸": ("280000", "280010", "神戸"),
    "広島": ("340000", "340010", "広島"), "高松": ("370000", "370000", "高松"),
    "福岡": ("400000", "400010", "福岡"), "熊本": ("430000", "430010", "熊本"),
    "鹿児島": ("460100", "460010", "鹿児島"), "那覇": ("471000", "471010", "那覇"),
}
CITY_ALIASES = {"沖縄": "那覇", "博多": "福岡", "埼玉": "さいたま", "北海道": "札幌", "愛知": "名古屋", "宮城": "仙台",
                "神奈川": "横浜", "兵庫": "神戸", "石川": "金沢", "香川": "高松"}
DAY_WORDS = (("明後日", 2), ("あさって", 2), ("明日", 1), ("あした", 1), ("あす", 1), ("今日", 0), ("きょう", 0),
             ("今夜", 0), ("今晩", 0), ("今", 0))
WEATHER_RE = re.compile(r"天気|気温|何度|雨|晴れ|曇|くもり|雪|傘|降水|暑い|寒い|暑く|寒く|洗濯")
WEATHER_ASK_RE = re.compile(r"天気|気温|最高気温|最低気温|降水確率|傘|(雨|雪).{0,6}(降|ふ)|晴れ(る|そう|ますか)|(暑|寒)(い|く).{0,4}(かな|なる|ですか|\?|？)")
TIME_RE = re.compile(r"何時|なんじ|何日|なんにち|何曜|なんよう|何月|今日の日付|今日は何の日付|あと何日|何年")
FULLWIDTH = str.maketrans("０１２３４５６７８９．", "0123456789.")


@dataclass
class ToolResult:
    tool: str                      # "datetime" | "weather"
    ok: bool
    fact: str                      # short Japanese text for the talker ("" when not ok)
    as_of: str = ""                # ISO time the fact refers to / was issued
    source_url: str = ""
    attribution: str = ""
    latency_ms: float = 0.0
    data: dict[str, Any] = field(default_factory=dict)
    error: str = ""


def _norm(text: str) -> str:
    return unicodedata.normalize("NFKC", text or "")


# ------------------------------------------------------------------------------------------------ date / time
def _fmt_date(d: date) -> str:
    return f"{d.year}年{d.month}月{d.day}日（{WEEKDAYS[d.weekday()]}曜日）"


NAMED_DAYS = {"クリスマス": (12, 25), "クリスマスイブ": (12, 24), "大晦日": (12, 31), "大みそか": (12, 31), "元日": (1, 1),
              "お正月": (1, 1), "正月": (1, 1), "バレンタイン": (2, 14), "ひな祭り": (3, 3), "こどもの日": (5, 5),
              "七夕": (7, 7), "ハロウィン": (10, 31)}
MD_RE = re.compile(r"(\d{1,2})月(\d{1,2})日")


def days_until(text: str, now: datetime) -> tuple[str, date, int] | None:
    """Target named in ``text`` (a named day or ``M月D日``) -> (label, next occurrence, days from today)."""
    t = _norm(text)
    label, md = None, None
    for name in sorted(NAMED_DAYS, key=len, reverse=True):
        if name in t:
            label, md = name, NAMED_DAYS[name]
            break
    if md is None:
        m = MD_RE.search(t)
        if m:
            md, label = (int(m.group(1)), int(m.group(2))), f"{int(m.group(1))}月{int(m.group(2))}日"
    if md is None:
        return None
    today = now.date()
    try:
        target = date(today.year, md[0], md[1])
    except ValueError:
        return None
    if target < today:
        target = date(today.year + 1, md[0], md[1])
    return label, target, (target - today).days


def datetime_tool(text: str, now: datetime) -> ToolResult:
    """Current date/time fact; adds tomorrow / yesterday and a day count when the utterance asks for one."""
    today = now.date()
    parts = [f"今は{_fmt_date(today)}の{now.hour}時{now.minute}分です。"]
    t = _norm(text)
    if "明日" in t or "あした" in t:
        parts.append(f"明日は{_fmt_date(today + timedelta(days=1))}です。")
    if "明後日" in t or "あさって" in t:
        parts.append(f"明後日は{_fmt_date(today + timedelta(days=2))}です。")
    if "昨日" in t or "きのう" in t:
        parts.append(f"昨日は{_fmt_date(today - timedelta(days=1))}でした。")
    du = days_until(t, now)
    data: dict[str, Any] = {"now": now.isoformat(timespec="minutes")}
    if du and ("あと" in t or "何日" in t or "いつ" in t or "何曜" in t):
        label, target, n = du
        parts.append(f"次の{label}は{_fmt_date(target)}で、" + ("今日です。" if n == 0 else f"今日からあと{n}日です。"))
        data.update(target=target.isoformat(), days=n)
    return ToolResult("datetime", True, "".join(parts), as_of=now.isoformat(timespec="minutes"), data=data)


# ---------------------------------------------------------------------------------------------------- weather
def find_city(text: str) -> str | None:
    t = _norm(text)
    for name in sorted(CITIES, key=len, reverse=True):
        if name in t:
            return name
    for alias, name in CITY_ALIASES.items():
        if alias in t:
            return name
    return None


def find_day(text: str) -> int:
    t = _norm(text)
    for word, off in DAY_WORDS:
        if word in t:
            return off
    return 0


def _clean_weather(s: str) -> str:
    return re.sub(r"\s+", "", _norm(s).translate(FULLWIDTH))


def parse_forecast(data: list[dict[str, Any]], area_code: str, station: str) -> dict[str, Any]:
    """JMA forecast JSON -> {report, area, days: {YYYY-MM-DD: {weather, pops: [(HH, %)], tmin, tmax}}}.

    Short-term block (data[0]): timeSeries[0] = weather text per day, [1] = precipitation probability per 6 h,
    [2] = temperatures (entries timed 00:00 are the day's minimum, 09:00 the maximum; when the two values for
    *today* are identical the minimum is a placeholder and is dropped). The weekly block (data[1]) fills
    min / max for later days."""
    short = data[0]
    ts = short["timeSeries"]
    days: dict[str, dict[str, Any]] = {}

    def pick(areas: list[dict[str, Any]], key: str, value: str) -> dict[str, Any]:
        for a in areas:
            if a["area"].get(key) == value:
                return a
        return areas[0]

    w = pick(ts[0]["areas"], "code", area_code)
    for t, text in zip(ts[0]["timeDefines"], w.get("weathers", [])):
        days.setdefault(t[:10], {})["weather"] = _clean_weather(text)
    if len(ts) > 1:
        p = pick(ts[1]["areas"], "code", area_code)
        for t, pop in zip(ts[1]["timeDefines"], p.get("pops", [])):
            if pop != "":
                days.setdefault(t[:10], {}).setdefault("pops", []).append((int(t[11:13]), int(pop)))
    if len(ts) > 2:
        s = pick(ts[2]["areas"], "name", station)
        raw: dict[str, dict[str, int]] = {}
        for t, v in zip(ts[2]["timeDefines"], s.get("temps", [])):
            if v != "":
                raw.setdefault(t[:10], {})["tmin" if t[11:13] == "00" else "tmax"] = int(v)
        first = ts[2]["timeDefines"][0][:10] if ts[2]["timeDefines"] else ""
        for d, tv in raw.items():
            if d == first and tv.get("tmin") == tv.get("tmax"):
                tv.pop("tmin", None)          # placeholder after the morning minimum has passed
            days.setdefault(d, {}).update(tv)
    if len(data) > 1 and len(data[1].get("timeSeries", [])) > 1:
        wk = data[1]["timeSeries"][1]
        s = pick(wk["areas"], "name", station)
        for i, t in enumerate(wk["timeDefines"]):
            d = days.setdefault(t[:10], {})
            for key, src in (("tmin", "tempsMin"), ("tmax", "tempsMax")):
                v = (s.get(src) or [""] * (i + 1))[i]
                if v != "" and key not in d:
                    d[key] = int(v)
    return {"report": short.get("reportDatetime", ""), "office": short.get("publishingOffice", ""),
            "area": w["area"].get("name", ""), "days": days}


def _http_json(url: str, timeout: float) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "weather-tool/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def weather_tool(text: str, now: datetime, default_city: str = "東京", timeout: float = 3.0,
                 fetch: Callable[[str, float], Any] | None = None) -> ToolResult:
    """Forecast fact for the city and day named in ``text`` (default city when none is named)."""
    import time

    t0 = time.monotonic()
    city = find_city(text) or default_city
    office, area_code, station = CITIES[city]
    url = JMA_URL.format(office=office)
    off = find_day(text)
    day = (now.date() + timedelta(days=off)).isoformat()
    try:
        fc = parse_forecast((fetch or _http_json)(url, timeout), area_code, station)
    except Exception as e:  # noqa: BLE001
        return ToolResult("weather", False, "", source_url=url, attribution=JMA_ATTRIBUTION,
                          latency_ms=(time.monotonic() - t0) * 1000, error=f"{type(e).__name__}: {e}"[:160])
    d = fc["days"].get(day)
    label = {0: "今日", 1: "明日", 2: "明後日"}.get(off, day)
    if not d or "weather" not in d:
        return ToolResult("weather", False, "", as_of=fc["report"], source_url=url, attribution=JMA_ATTRIBUTION,
                          latency_ms=(time.monotonic() - t0) * 1000, data={"city": city, "day": day},
                          error="no forecast for that day")
    month, dom = int(day[5:7]), int(day[8:10])
    parts = [f"気象庁の予報では、{label}（{month}月{dom}日）の{city}の天気は「{d['weather']}」です。"]
    if "tmax" in d:
        parts.append(f"最高気温は{d['tmax']}度" + (f"、最低気温は{d['tmin']}度" if "tmin" in d else "") + "の見込みです。")
    elif "tmin" in d:
        parts.append(f"最低気温は{d['tmin']}度の見込みです。")
    if d.get("pops"):
        parts.append(f"降水確率は最大{max(p for _, p in d['pops'])}パーセントです。")
    rep = fc["report"]
    if rep:
        parts.append(f"（{int(rep[5:7])}月{int(rep[8:10])}日{int(rep[11:13])}時発表）")
    return ToolResult("weather", True, "".join(parts), as_of=rep, source_url=url, attribution=JMA_ATTRIBUTION,
                      latency_ms=(time.monotonic() - t0) * 1000,
                      data={"city": city, "day": day, "area": fc["area"], **{k: v for k, v in d.items()}})


# ---------------------------------------------------------------------------------------------------- routing
def route(transcript: str) -> str | None:
    """"weather" | "datetime" | None for an utterance. Weather needs a forecast-style question (not a remark
    such as 今日はいい天気だね); date/time needs an explicit 何時 / 何日 / 何曜日 / あと何日 question."""
    t = _norm(transcript)
    if WEATHER_ASK_RE.search(t) and not re.search(r"(いい|良い|よい|悪い)天気(だ|です|やね)", t):
        if re.search(r"今日|明日|明後日|あした|あさって|今夜|今晩|今|週末|予報|傘", t) or find_city(t):
            # weekly / typhoon / seasonal outlooks are not covered by this tool
            if not re.search(r"週末|来週|今週|台風|開花|梅雨", t):
                return "weather"
    if TIME_RE.search(t) and re.search(r"今|今日|明日|昨日|あと何日|何曜", t) and not re.search(r"何年(生|前|間|に|ごろ)", t):
        if not re.search(r"日の入り|日の出|満月|祝日|連休|公開|発売|開催|試合|始ま|終わ", t):
            return "datetime"
    return None


def run(transcript: str, now: datetime, default_city: str = "東京", fetch: Callable[[str, float], Any] | None = None
) -> ToolResult | None:
    kind = route(transcript)
    if kind == "weather":
        return weather_tool(transcript, now, default_city=default_city, fetch=fetch)
    if kind == "datetime":
        return datetime_tool(transcript, now)
    return None
