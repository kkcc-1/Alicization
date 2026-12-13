"""``get_datetime`` and ``get_weather``: thin wrappers over ``brain.local_tools`` (no model call)."""

from __future__ import annotations

import asyncio
import re
from typing import TYPE_CHECKING, Any

from alicization.brain import local_tools, place_names, weather_ext
from alicization.harness.tools import Receipt, Tool, ToolContext, ToolResult

if TYPE_CHECKING:
    from alicization.harness.runtime import HarnessRuntime

DAY_WORD = {"today": "今日", "tomorrow": "明日", "day_after_tomorrow": "明後日"}


def basic_tools(rt: "HarnessRuntime") -> list[Tool]:
    async def get_datetime(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        r = local_tools.datetime_tool(args.get("question") or "", ctx.now)
        data = {"fact": r.fact, "as_of": r.as_of}
        rc = getattr(rt, "reason_cfg", None)
        if rc is not None and rc.enabled and rc.date_rules and rt.reason_on():
            # reason.date_rules: other dates are worked out by think (the brain miscounted weekdays from this fact)
            from alicization.harness.reason import DATETIME_THINK_NOTE
            data["note"] = DATETIME_THINK_NOTE
        return ToolResult("ok", data)

    async def get_weather(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        city = (args.get("city") or "").strip()
        if city and local_tools.find_city(city) is None:
            return ToolResult("not_supported", {"supported_cities": list(local_tools.CITIES)},
                              error=f"no forecast for {city!r}; only major Japanese cities are covered")
        text = f"{city or rt.cfg.default_city}の{DAY_WORD.get(args.get('day') or 'today', '今日')}の天気"
        timeout = max(0.3, rt.cfg.sync_budget_s - 0.2)
        r = await asyncio.get_running_loop().run_in_executor(
            None, lambda: local_tools.weather_tool(text, ctx.now, default_city=rt.cfg.default_city, timeout=timeout,
                                                   fetch=rt.weather_fetch))
        if not r.ok:
            return ToolResult("error", error=r.error or "no forecast")
        return ToolResult("ok", {"fact": r.fact, "source": "気象庁"})

    wcfg = weather_ext.weather_config(rt.cfg.weather)
    weather_tool = get_weather
    weather_desc = "日本の主な都市の今日・明日・明後日の天気予報（気象庁）を調べる。答えるときは「気象庁によると」と出典を添える。"
    city_spec: dict[str, Any] = {"type": "string", "description": "都市名（例: 東京、大阪）。省略すると既定の都市"}
    day_spec: dict[str, Any] = {"type": "string", "enum": list(DAY_WORD)}
    if any(wcfg[k] for k in weather_ext.SWITCHES):
        weather_tool = _extended_weather(rt, wcfg, get_weather)
        weather_desc = WEATHER_DESC_EXT if wcfg["web_fallback"] else WEATHER_DESC_EXT_NO_WEB
        if wcfg["aliases"]:
            city_spec = {"type": "string", "description": CITY_DESC_EXT}
        if wcfg["weekly"]:
            day_spec = {"type": "string", "description": DAY_DESC_EXT}
        if wcfg["suggest"] and wcfg["web_fallback"]:
            weather_desc += SUGGEST_DESC
    if wcfg["said_place"]:
        weather_tool = _with_said_place(rt, weather_tool)

    return [
        Tool("get_datetime", "現在の日付・時刻・曜日、または特定の日まであと何日かを調べる。",
             {"type": "object", "properties": {"question": {"type": "string",
                                                            "description": "ユーザーの質問（例: クリスマスまであと何日）"}}},
             "sync", get_datetime, side_effect="pure"),
        Tool("get_weather", weather_desc,
             {"type": "object", "properties": {"city": city_spec, "day": day_spec}},
             "sync", weather_tool, side_effect="read_only"),
    ]


# ------------------------------------------------------------------ controller.harness.weather (weatherfix 2026-11-19)
WEATHER_DESC_EXT = ("天気予報を調べる。日本の主な都市は気象庁の予報（今日から1週間先まで）。国外や小さな町、1週間より先の日は"
                    "このツールが代わりにウェブ検索を始め、結果はあとで [NOTIFICATION] として届く（そのときは web_search を"
                    "重ねて呼ばない）。答えるときは出典（気象庁、または検索結果）を添える。")
WEATHER_DESC_EXT_NO_WEB = "日本の主な都市の天気予報（気象庁、今日から1週間先まで）を調べる。答えるときは「気象庁によると」と出典を添える。"
CITY_DESC_EXT = ("都市名（例: 東京、大阪）。国外の都市や別の表記（洛杉矶、New York など）もユーザーの言ったまま渡してよい。"
                 "省略すると既定の都市")
DAY_DESC_EXT = ("いつの天気か。today / tomorrow / day_after_tomorrow / weekend / this_saturday / this_sunday / next_week / "
                "in_3_days（N日後）/ 2026-11-23 のような日付。省略すると今日")
FALLBACK_NOTE = ("get_weather has no forecast for {what}; a web search for {query!r} was started instead and its answer "
                 "will arrive later as a notification. Do not call web_search for the same thing.")


def _extended_weather(rt: "HarnessRuntime", wcfg: dict[str, bool], legacy: Any) -> Any:
    """get_weather with the switches of ``controller.harness.weather`` (brain/weather_ext.py). A city of the table
    in its own writing with today / tomorrow / day_after_tomorrow goes through ``legacy`` unchanged (same text,
    same result); everything else is mapped first, or handed to a web search (web_fallback)."""

    def search_on() -> bool:
        return wcfg["web_fallback"] and rt.registry.get("web_search") is not None

    def fallback(place: str, when: str, what: str, ctx: ToolContext, after: Any = None) -> Receipt | ToolResult:
        from alicization.harness.builtin.search import launch_search
        query = " ".join(x for x in (place, "天気予報", when) if x)
        if after is None:
            return launch_search(rt, query, ctx, FALLBACK_NOTE.format(what=what, query=query),
                                 extract_prompt=wcfg["fallback_extract"])
        return launch_search(rt, query, ctx, FALLBACK_NOTE.format(what=what, query=query),
                             extract_prompt=wcfg["fallback_extract"], after=after)

    async def get_weather(args: dict[str, Any], ctx: ToolContext) -> ToolResult | Receipt:
        raw = (args.get("city") or "").strip()
        day = args.get("day")
        day_s = day.strip() if isinstance(day, str) else ""
        city = raw
        if raw and local_tools.find_city(raw) is None:
            canon = weather_ext.normalize_city(raw) if wcfg["aliases"] else None
            if canon is None:
                if search_on():
                    days = weather_ext.resolve_days(day_s, ctx.now)
                    when = weather_ext.query_dates(days[0]) if days else day_s
                    if wcfg["suggest"]:
                        known = _not_found_names(rt).get(place_names.key(raw))
                        if known:                # this exact name was searched and not found: ask, do not search it again
                            return ToolResult("not_found", {"city": raw, "suggestion": known,
                                                            "note": SAME_AGAIN_NOTE.format(raw=raw, cand="」か「".join(known))})
                        lang_u = place_names.guess_lang(raw, ctx.user_text or "")
                        sugg = (place_names.suggest(raw, lang_u, prefix=True) if wcfg["suggest_prefix"]
                                else place_names.suggest(raw, lang_u))
                        if sugg:
                            return fallback(raw, when, f"{raw!r} (not a covered city)", ctx,
                                            after=_suggest_after(rt, raw, sugg, prefix=bool(wcfg["suggest_prefix"])))
                    return fallback(raw, when, f"{raw!r} (not a covered city)", ctx)
                return ToolResult("not_supported", {"supported_cities": list(local_tools.CITIES)},
                                  error=f"no forecast for {raw!r}; only major Japanese cities are covered")
            city = canon
        if not day_s or day_s in DAY_WORD:
            res = await legacy({**args, "city": city} if city != raw else args, ctx)
            if not (wcfg["weekly"] and res.status == "error" and res.error == "no forecast for that day"):
                return res
        if not wcfg["weekly"]:
            return await legacy({**args, "city": city} if city != raw else args, ctx)
        days = weather_ext.resolve_days(day_s, ctx.now)
        place = local_tools.find_city(city) if city else rt.cfg.default_city
        place = place or rt.cfg.default_city
        if days is not None and len(days[0]) == 1 and (days[0][0] - ctx.now.date()).days in (0, 1, 2):
            # 「明日」「周六」 within the short-term forecast: the same text and fact as today / tomorrow / ...
            key = list(DAY_WORD)[(days[0][0] - ctx.now.date()).days]
            res = await legacy({**args, "city": city, "day": key}, ctx)
            if res.status != "error" or res.error != "no forecast for that day":
                return res
        if days is None:
            if search_on():
                return fallback(raw or place, day_s, f"the day {day_s!r}", ctx)
            return ToolResult("error", error=f"cannot read the day {day_s!r}")
        dates, label = days
        office, area_code, station = local_tools.CITIES[place]
        url = local_tools.JMA_URL.format(office=office)
        timeout = max(0.3, rt.cfg.sync_budget_s - 0.2)
        fetch = rt.weather_fetch or local_tools._http_json
        try:
            data = await asyncio.get_running_loop().run_in_executor(None, lambda: fetch(url, timeout))
            fc = local_tools.parse_forecast(data, area_code, station)
            weekly = weather_ext.parse_weekly(data, area_code, station)
        except Exception as e:  # noqa: BLE001
            return ToolResult("error", error=f"{type(e).__name__}: {e}"[:160])
        fact, covered, _missing = weather_ext.weekly_fact(place, label, dates, fc["days"], weekly, fc["report"])
        if not covered:
            if search_on():
                return fallback(raw or place, weather_ext.query_dates(dates), f"{label} (beyond the forecast)", ctx)
            return ToolResult("error", error="no forecast for that day")
        return ToolResult("ok", {"fact": fact, "source": "気象庁"})

    return get_weather


# ------------------------------------------------------------------ weather.said_place (V23-N 2026-11-19)
PLACE_NOTE = {
    "ja": ("（ユーザーが言った場所の言葉は「{said}」で、これは「{city}」の予報。答えの最初に「{city}の予報」だと言い、"
           "「{said}」を{city}として調べたことを一言添える。別の場所のつもりなら言い直してもらう。）"),
    "zh": ("（用户说的地方是「{said}」，这是「{city}」的预报。回答一开头先说这是「{city}」的预报，并说一句是把「{said}」"
           "当成「{city}」查的；如果不是这个地方，请对方再说一遍。）"),
    "en": ("(The user said \"{said}\"; this is the forecast for \"{city}\". Start the answer by saying it is the forecast "
           "for {city} and that \"{said}\" was taken as {city}; ask them to say the place again if another was meant.)"),
}


def _with_said_place(rt: "HarnessRuntime", inner: Any) -> Any:
    """``get_weather`` with ``weather.said_place``: a call without a city takes the place word of the user's own
    weather question (``weather_said.said_place``) and goes on as if the model had passed it - never the default
    city for a question that named a place (V22 acceptance uG03: 「…新家明天的天气」, city left out 5/16, Tokyo's
    forecast reported without a word about why). No place word in the user's sentence: ``inner`` with the same
    arguments, exactly as before. A table city passed although the user's place word is another place gets
    ``place_note`` in its result (which place this forecast is for, and that the word was taken as it)."""
    from alicization.brain import weather_said

    async def get_weather(args: dict[str, Any], ctx: ToolContext) -> ToolResult | Receipt:
        raw = (args.get("city") or "").strip() if isinstance(args.get("city"), str) else ""
        said = weather_said.said_place(ctx.user_text)
        if said is None:
            return await inner(args, ctx)
        if not raw:
            return await inner({**args, "city": said}, ctx)
        res = await inner(args, ctx)
        if (isinstance(res, ToolResult) and res.status == "ok" and res.data.get("fact")
                and not weather_said.same_place(said, raw)):
            lang = rt.reply_language if rt.reply_language in PLACE_NOTE else "ja"
            res.data["place_note"] = PLACE_NOTE[lang].format(said=said, city=raw)
        return res

    return get_weather


# ------------------------------------------------------------------ weather.suggest (R2-E 2026-11-19)
SUGGEST_DESC = ("見つからなかった地名に読みの近い候補（suggestion）が付いていて、ユーザーがそれだと認めたら（「对的」「そう」"
                "「うん、〜」など）、city をその候補の名前にして呼び直す。見つからなかった名前のまま呼び直さない。")
SAME_AGAIN_NOTE = ("「{raw}」はさっき調べて見つからなかった。ユーザーが「{cand}」のことだと認めたなら、city を「{cand}」にして"
                   "get_weather を呼び直す。まだ確かめていなければ「{cand}のことですか？」と一言で聞く。")
NF_SUGGEST = {
    "ja": ("「{raw}」の天気は見つからなかった。読みの近い地名に「{cand}」がある。ユーザーは「{cand}」のことを言ったのかもしれない"
           "ので、「{cand}のことですか？」と一言で聞く。「聞き慣れない地名」「珍しい地名」とは言わない。「{raw}」をそのまま"
           "もう一度調べない。そうだと言われたら get_weather を city「{cand}」で呼ぶ。"),
    "zh": ("没查到「{raw}」的天气。读音相近的地名有「{cand}」——用一句话问对方是不是「{cand}」，不要说「不常见的地名」，"
           "也不要原样再查一次「{raw}」。对方说是，就用 city「{cand}」调用 get_weather。"),
    "en": ("No weather was found for \"{raw}\". A place with a similar sound is \"{cand}\": ask in one sentence whether the "
           "user meant \"{cand}\". Do not call the name unusual and do not search \"{raw}\" again. If they say yes, "
           "call get_weather with city \"{cand}\"."),
}
FOUND_AS_SUGGESTED = {
    "ja": "（検索で見つかったのは「{cand}」の天気。ユーザーの「{raw}」は「{cand}」の聞き違いと思われるので、「{cand}」の天気として答え、そう受け取ったことを一言添える。）",
    "zh": "（查到的是「{cand}」的天气。对方说的「{raw}」应该是「{cand}」，按「{cand}」的天气回答，并顺带说一句是按「{cand}」查的。）",
    "en": "(The search found the weather of \"{cand}\"; the user's \"{raw}\" is probably \"{cand}\": answer for it and say so.)",
}
FOUND_LITERAL_LEAD = {
    "ja": "（見つかったのは「{region}」の「{raw}」の天気。答えの最初に「{region}の{raw}」と言ってから天気を伝える。別の場所かと聞き返さない。）",
    "zh": "（查到的是「{region}」的「{raw}」的天气。回答一开头先说「{region}的{raw}」，再说天气；不要反问是不是别的地方。）",
    "en": ("(This is the weather of \"{raw}\" in {region}: start the answer with \"{raw}, {region}\", then the weather; "
           "do not ask whether another place was meant.)"),
}
FOUND_LITERAL_NOREGION = {
    "ja": ("（見つかったのは「{raw}」という名前の場所の天気。answer のとおりに伝え、国や地域を自分で補わない。最後に一言"
           "「{raw}という所の予報です。別の場所でしたら教えてください」と添えてよい。）"),
    "zh": "（查到的是名为「{raw}」的地方的天气。照 answer 说，不要自己补国家或地区。最后可以加一句「这是叫{raw}的地方的预报，如果是别处请告诉我」。）",
    "en": ("(This is the weather of a place named \"{raw}\": report the answer as it is and do not add a country or region "
           "yourself. You may end with one line: this is the forecast for a place called \"{raw}\"; say if another was meant.)"),
}
FOUND_SUGGEST = {
    "ja": "（見つかったのは「{raw}」という名前の場所の天気。どこの「{raw}」か、国や地域を一言添える。）",
    "zh": "（查到的是名为「{raw}」的地方的天气。顺带说一句是哪个国家或地区的「{raw}」。）",
    "en": "(This is the weather of a place named \"{raw}\"; say in passing which country or region it is in.)",
}


# an extracted "answer" that itself says the forecast was not there (「11月19日の予報は検索結果に見つかりません」, dev
# 2026-11-19: the fallback search for 纽克 found only old pages about Nuuk) counts as not found for the suggestion
MISSING_RE = re.compile(r"見つから(ない|ず|な)|見つかりませ|見当たら|情報(は|が)(ない|なく|ありません)|没有找到|未找到|not found|no forecast")


# suggest_prefix (R3-G): more ways an answer says the day's forecast was not there (「洛山の11月19日の予報は検索結果に
# ありません」, G4 replay 2026-11-19: the literal place then counted as found and no candidate was offered)
MISSING_RE_PREFIX = re.compile(r"(予報|天気|情報)は(検索結果に|結果に)?(ありません|ない|なく)|予報はありません|天気は不明")


def _not_found_names(rt: "HarnessRuntime") -> dict[str, list[str]]:
    return rt.__dict__.setdefault("_weather_not_found", {})


def _suggest_after(rt: "HarnessRuntime", raw: str, sugg: list[dict[str, Any]], prefix: bool = False) -> Any:
    """Once the fallback search for ``raw`` has queued its result: not found -> the payload gets ``suggestion`` and
    the instruction asks whether the user meant it; found -> the announcement says which place it was."""
    from alicization.harness.notifications import search_not_found

    def after(task_id: str) -> None:
        n = next((x for x in reversed(list(rt.notifications._items.values()))
                  if x.envelope.get("task_id") == task_id and x.kind == "search_result"), None)
        if n is None:
            return
        lang = rt.reply_language if rt.reply_language in NF_SUGGEST else "ja"
        names = list(dict.fromkeys(place_names.display(c, lang) for c in sugg))
        env = n.envelope
        payload = env.setdefault("payload", {})
        answer = str(payload.get("answer") or "")
        aliases = [a for c in sugg for a in (c["zh"], c["ja"], c["en"]) if a]
        missing = MISSING_RE.search(answer) or (prefix and MISSING_RE_PREFIX.search(answer))
        if prefix and env.get("status") != "failed" and not search_not_found(payload) and not missing:
            # suggest_prefix: the literal name counts only outside the candidate's own names (北海 inside 北海道)
            rest = answer
            for a in sorted(aliases, key=len, reverse=True):
                rest = re.sub(re.escape(a), " ", rest, flags=re.I)
            if place_names.mentions(rest, raw):
                # the literal place itself was found (广西北海): answer for it, its country / region first, no question
                # the region comes from the code, never from the model: the table (北海 = 广西), else a region
                # word in the answer; none -> report the answer as it is, add nothing (乌兰 became 乌兰察布 when told
                # to name one; SMALL2 test, R3-G v2)
                region = place_names.table_region(raw) or place_names.region_in(answer, raw)
                if region:
                    env["instruction"] = (env.get("instruction") or "") + FOUND_LITERAL_LEAD[lang].format(raw=raw, region=region)
                else:
                    env["instruction"] = (env.get("instruction") or "") + FOUND_LITERAL_NOREGION[lang].format(raw=raw)
                return
        if (env.get("status") != "failed" and not search_not_found(payload) and not missing
                and any(a.lower() in answer.lower() for a in aliases)):
            # the search engine already read the name as the suggested place (多论多 -> トロント): say so and answer
            env["instruction"] = (env.get("instruction") or "") + FOUND_AS_SUGGESTED[lang].format(raw=raw, cand=names[0])
            return
        literal = place_names.mentions(answer, raw)
        if (env.get("status") == "failed" or search_not_found(payload) or missing
                or not literal):
            # nothing, "not there", or the weather of some other name (柏零 -> 柏市): ask about the suggestion
            payload["suggestion"] = names
            env["instruction"] = NF_SUGGEST[lang].format(raw=raw, cand="」か「".join(names) if lang != "en"
                                                         else '" or "'.join(names))
            _not_found_names(rt)[place_names.key(raw)] = names
        else:
            env["instruction"] = (env.get("instruction") or "") + FOUND_SUGGEST[lang].format(raw=raw)
    return after
