"""The two small judges of ``controller.harness.askback`` (harness/askback.py): one short JSON request each to an
OpenAI-compatible endpoint (default: the brain's local Qwen3.8, thinking off), the way reason.triage asks THINK / NO.

* ``slot(...)``  -> ``SlotVerdict``: is exactly one answer-deciding condition missing from a web_search request?
* ``supply(...)`` -> ``SupplyVerdict``: is the user's new turn giving / changing the condition of a provisional search?

Prompt versions (``askback.judge.prompt``) are chosen on dev only (calibration notes).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import httpx

from alicization.harness.llm import LLMConfig

LANG_NAME = {"ja": "Japanese", "zh": "Chinese (Simplified)", "en": "English"}
WEEKDAY = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

SLOT_P1 = """You check one web search a voice assistant is about to run. Decide whether its answer depends on exactly ONE condition that the user has not given anywhere (neither in the user's words below nor in the query):
- date: hotel / inn prices or vacancies, train / plane / bus tickets or seats, event / theme park / museum tickets, restaurant reservations, opening hours, waiting times. Default: tomorrow. If the user asks about right now (今, 現在, まだ, 今夜, 现在, 还, 今晚, now, tonight): today.
- people: a reservation or a total price that depends on how many people, when the date is given. Default: two adults.
- origin: a train / plane / bus price or time where the departure place is not given. Default: Tokyo.
- which: a game / match / draw / election result where it is unclear which one. Default: the most recent one.
Answer null ("missing": null) when: the condition was given in ANY wording (一人 = 1名 = 大人1名, 明日 = 明天 = 11月20日, 来月3日 = 下个月三号 = 12月3日, 今週土曜, 两个大人 ...), also when it was given in an earlier user turn; the request is general (news, facts, weather of a named day, how something works, rankings); the thing itself is unclear or looks misheard (then the assistant must ask, not search); more than one condition is missing and the request is vague; the answer does not change with the condition.
Return only JSON: {"missing": "date"|"people"|"origin"|"which"|null, "assumed": "<the default, a few words in the reply language>", "query": "<the assistant's query with the default added; keep its words>", "ask": "<one short sentence in the reply language, polite, that asks for the missing condition and says you are checking the default for now>"}
Examples of ask: ja 「何日のご予定ですか？ひとまず明日の分を見てみますね。」「何名様でしょう？ひとまずお二人で見てみますね。」 zh 「哪天呢？我先按明天查一下。」「几位呢？我先按两位大人查。」 en "Which day is it for? I'll check tomorrow's for now."
With "missing": null the other fields are empty strings."""

SUPPLY_P1 = """A voice assistant ran a web search with a provisional condition the user had not given, and asked the user for it.
Decide whether the user's new words give or change that condition for the SAME request (for example a date: 来月の三日 / 下个月3号 / 12月5日 / 明日じゃなくて土曜 / 不是明天，是后天; a number of people: 三人で / 一个人; a departure place: 大阪から / 从大阪出发; which game: 昨日の試合). Then write the new search query: the earlier query with the provisional condition replaced by the user's one, relative dates resolved against today's date.
Answer false for anything else: a new topic or question, chit-chat, thanks or 「好的 / はい / OK」 alone, a question about the result, a request about a different thing.
Return only JSON: {"supply": true|false, "query": "<new query or empty>", "condition": "<the user's condition, a few words, or empty>"}"""

# p2 (dev 1): p1 judged from the query too, and the brain's queries carry dates it made up (「2026年11月18日」 for a request
# with no date): dev SLOT 37 / 64 missing; its long JSON took a median 600 ms. p2 judges the user's words only and
# answers two short fields; the query and the question are built in code (SLOT_ASK, ``_with_default``).
SLOT_P2 = """A voice assistant is about to search the web for the user. Look ONLY at the user's words (the assistant's query may contain dates it made up; ignore them). Is exactly ONE condition missing that the answer depends on?
- date: prices / vacancies of hotels, inns, flights, trains, buses; tickets; restaurant reservations; opening hours; waiting times. Default 明日 / 明天 (tomorrow); if the user asks about right now (今, 現在, まだ, 今夜, 现在, 还, 今晚): 今日 / 今天.
- people: a reservation or a total price that depends on the number of people, when the date is known. Default 大人2名 / 两位成人.
- origin: a train / plane / bus price or time without a departure place. Default 東京 / 东京.
- which: a game / match / draw result without saying which one. Default 直近の試合 / 最近一场.
"missing": null when the condition was given in ANY wording (一人 = 1名 = 大人1名, 明日 = 明天, 来月3日 = 下个月三号 = 12月3日, 今週土曜, 两个大人, 昨日の試合 ...), also in an earlier user turn; when the request is general (news, facts, weather of a named day, rankings, how something works); when the thing itself is unclear or misheard; or when the answer does not depend on it.
Reply with JSON only, no spaces: {"missing":"date|people|origin|which" or null,"assumed":"<the default in the reply language>"}"""
# p3 (dev 2): p2 found 49 / 64; it let pass "are seats still available" without a day (まだ空いてる / 还有票吗), a trip
# "to Kyoto" without a departure place, and a reservation with a date but no party size
SLOT_P3 = SLOT_P2.replace(
    "if the user asks about right now (今, 現在, まだ, 今夜, 现在, 还, 今晚): 今日 / 今天.",
    "if the user asks about right now (今, 現在, 今夜, 现在, 今晚): 今日 / 今天. Asking whether seats, tickets or rooms are "
    "still available (まだ空いてる, まだ買える, 席ある, 还有票吗, 还有座位吗, 还能买到吗) without a day also misses the date "
    "(default 今日 / 今天).").replace(
    "- people: a reservation or a total price that depends on the number of people, when the date is known.",
    "- people: a reservation (予約できる, 席取れる, 能订到, 还有位子) or a total price (合計, 一共, 全部で) when the date is "
    "known but the number of people is not.").replace(
    "- origin: a train / plane / bus price or time without a departure place.",
    "- origin: a train / plane / bus to a place (京都までの, 大阪へ行く, 去京都的, 飞大阪的) without saying from where, even "
    "when the date is given.")
# p4 : (1) the number of people is no longer a condition to ask for
# (hM01 / hR02 / hR04: 「何名様でしょう？」 on requests that needed no question); (2) a date given in part (来月, 今週末,
# 年末) is still missing, but the default lies inside what the user said and the question asks one level finer
# (``part``; hR04: 「来月…」 was searched for tomorrow); (3) a thing never named (あのホテル / 那个酒店) is not searched.
SLOT_P4 = """A voice assistant is about to search the web for the user. Look ONLY at the user's words (the assistant's query may contain dates it made up; ignore them). Is ONE condition missing that the answer completely depends on?
- date: prices / vacancies of hotels, inns, flights, trains, buses; tickets; restaurant reservations; opening hours; waiting times. Default 明日 / 明天 (tomorrow); if the user asks about right now (今, 現在, 今夜, 现在, 今晚): 今日 / 今天. Asking whether seats, tickets or rooms are still available (まだ空いてる, まだ買える, 席ある, 还有票吗, 还有座位吗, 还能买到吗) without a day also misses the date (default 今日 / 今天).
  PART of a date: when the user gave only a month, a week, a weekend or a season (来月, 12月, 来週, 再来週, 今週末, 年末, 下个月, 十二月份, 下周, 下下周, 这周末, 年底) and no day, the date is still missing. Then "part" = that part in the reply language, and the default must lie INSIDE it, never tomorrow: 来月 / 下个月 -> the next month's 上旬 (12月上旬), 12月 -> 12月上旬, 今週末 / 这周末 -> 今週の土曜日 / 这周六, 来週 / 下周 -> 来週の月曜日 / 下周一, 再来週 / 下下周 -> 再来週の月曜日 / 下下周一, 年末 / 年底 -> 12月29日.
- origin: a train / plane / bus to a place (京都までの, 大阪へ行く, 去京都的, 飞大阪的) without saying from where, even when the date is given. Default 東京 / 东京.
- which: a game / match / draw result without saying which one. Default 直近の試合 / 最近一场.
The number of people is NEVER a missing condition: do not ask for it.
"missing": null when: the condition was given in ANY wording (明日 = 明天, 来月3日 = 下个月三号 = 12月3日, 今週土曜, 大晦日, 昨日の試合 ...), also in an earlier user turn; only the number of people is not given; the request is general (news, facts, weather of a named day, rankings, how something works); the thing itself is unclear - the user points at something that is never named in the words below (あのホテル, さっきの店, 例のチケット, そこまで, 那个酒店, 那家店, 上次说的, 去那儿) - or looks misheard (then the assistant must ask what it is, not search); or the answer does not depend on it.
Reply with JSON only, no spaces: {"missing":"date|origin|which" or null,"assumed":"<the default in the reply language>","part":"<the part of the date the user gave, in the reply language, else empty>"}"""
# p5 (dev 1 of round 3): p4 still searched a thing that was only pointed at (那个乐园, この前の旅館: 4 of 8 dev items)
# and took a median 359 ms (p3 240 ms): the thing is checked first, and nothing missing is answered as {"missing":null}
SLOT_P5 = """A voice assistant is about to search the web for the user. Look ONLY at the user's words (the assistant's query may contain dates it made up; ignore them).
STEP 1 - the thing. If the hotel, inn, shop, restaurant, park, ticket or destination is only pointed at and its name or place is nowhere in the user's words (あのホテル, あそこのホテル, さっきの店, この前の旅館, 例のチケット, そこまで, 那个酒店, 那家店, 那个乐园, 上次说的那个, 去那儿), or the name looks misheard: answer {"missing":null}. The assistant must ask which one it is, not search.
STEP 2 - is ONE condition missing that the answer completely depends on?
- date: prices / vacancies of hotels, inns, flights, trains, buses; tickets; restaurant reservations; opening hours; waiting times. Default 明日 / 明天 (tomorrow); if the user asks about right now (今, 現在, 今夜, 现在, 今晚): 今日 / 今天. Asking whether seats, tickets or rooms are still available (まだ空いてる, まだ買える, 席ある, 空席ある, 还有票吗, 还有座位吗, 还能买到吗, 还能订到吗) without a day also misses the date (default 今日 / 今天).
  PART of a date: when the user gave only a month, a week, a weekend or the year-end (来月, 12月, 来週, 再来週, 今週末, 年末, 下个月, 十二月份, 下周, 下下周, 这周末, 年底) and no day, the date is still missing. Then "part" = that part in the reply language, and the default must lie INSIDE it, never tomorrow: 来月 / 下个月 -> 12月上旬 (the next month), 12月 -> 12月上旬, 今週末 / 这周末 -> 今週の土曜日 / 这周六, 来週 / 下周 -> 来週の月曜日 / 下周一, 再来週 / 下下周 -> 再来週の月曜日 / 下下周一, 年末 / 年底 -> 12月29日.
- origin: a train / plane / bus to a place (京都までの, 大阪へ行く, 軽井沢行きの, 去京都的, 飞大阪的, 去羽田机场的) without saying from where, even when the date is given. Default 東京 / 东京.
- which: a game / match / draw result without saying which one. Default 直近の試合 / 最近一场.
The number of people is NEVER a missing condition: do not ask for it.
Nothing is missing when the condition was given in ANY wording (明日 = 明天, 来月3日 = 下个月三号 = 12月3日, 今週土曜, 大晦日, 昨日の試合 ...), also in an earlier user turn; when only the number of people is not given; when the request is general (news, facts, weather of a named day, rankings, how something works); or when the answer does not depend on it.
Reply with JSON only, no spaces. Nothing missing: {"missing":null}. Else: {"missing":"date|origin|which","assumed":"<the default in the reply language>","part":"<only for a date given in part: that part in the reply language>"}"""
# p6 (dev 2 of round 3): p5 no longer asked for the day of a theme-park ticket nor which lottery draw (SLOT2, now dev:
# 86 of 104 without the people items; p4 96): both are named again; the question for "which" no longer says 試合
SLOT_P6 = SLOT_P5.replace(
    "- date: prices / vacancies of hotels, inns, flights, trains, buses; tickets; restaurant reservations;",
    "- date: prices / vacancies of hotels, inns, flights, trains, buses; tickets of theme parks, events, concerts "
    "(入場券, チケット, 门票: the price and the vacancy change with the day); restaurant reservations;").replace(
    "- which: a game / match / draw result without saying which one. Default 直近の試合 / 最近一场.",
    "- which: the result of a game / match (試合, 比赛) or of a lottery draw (宝くじの当選番号, 开奖号码) without saying "
    "which one. Default 直近の試合 / 最近一场 (a draw: 直近の回 / 最近一期).")
assert SLOT_P6 != SLOT_P5 and SLOT_P6.count("开奖号码") == 1 and SLOT_P6.count("门票") == 1
# p7 (after the voice run on test3, a dev set): p6 answered "nothing missing" for 「別府の温泉旅館って、一泊いくらぐらい？」
# when the brain's query was 「別府 温泉旅館 一泊 料金 平均 2026」 (with a neutral query it asked; p3 asked): the judge read
# the query's 平均 / 2026 as a general question or a given date. p7 is not shown the query at all (``NO_QUERY``) - the
# user's words decide - and "completely depends" (p4) is gone. A first p7 that kept the query and named 平均 / 相場
# was worse on dev (it lost 「岡山のホテル、一泊いくら？」 too) and was dropped.
SLOT_P7 = SLOT_P6.replace(
    "Look ONLY at the user's words (the assistant's query may contain dates it made up; ignore them).",
    "Look at the user's words.").replace(
    "STEP 2 - is ONE condition missing that the answer completely depends on?",
    "STEP 2 - is ONE condition missing that the answer depends on?")
assert "completely" not in SLOT_P7 and "assistant's query" not in SLOT_P7
SLOT_PROMPTS = {"p1": SLOT_P1, "p2": SLOT_P2, "p3": SLOT_P3, "p4": SLOT_P4, "p5": SLOT_P5, "p6": SLOT_P6, "p7": SLOT_P7}
TEMPLATED = {"p2", "p3", "p4", "p5", "p6", "p7"}
NO_PEOPLE = {"p4", "p5", "p6", "p7"}
NO_QUERY = {"p7"}              # prompts that are not shown the brain's query (it is only used to build the new query)
# p7 also drops a "date" verdict when the user's words name one day: without the query the judge sometimes resolved a
# day the user did say (后天 -> 11月20日, 平安夜 -> 12月24日, 下周日) and called it missing (COMPLETE2, a dev set: 5 of
# 128). A part of a date (来月, 来週, 今週末, 年末) is not one day.
DAY_GUARD = {"p7"}
_KN = "一二三四五六七八九十"
_ONE_DAY = re.compile(
    r"\d{1,2}\s*月\s*\d{1,2}\s*[日号號]?|\d{1,2}\s*/\s*\d{1,2}"
    r"|(?<![泊\d])\d{1,2}\s*[日号號](?![券間目中以乗パチ分游遊票帰])"
    rf"|[{_KN}]{{1,3}}月[{_KN}]{{1,3}}[日号號]|(?<![泊{_KN}])[{_KN}]{{1,3}}[日号號](?![券間目中以乗パチ分游遊票帰])"
    r"|今日|今天|本日|今晩|今夜|今晚|明日|明天|あした|明後日|あさって|后天|後天|大后天"
    r"|[月火水木金土日]曜|(?:周|週|星期|礼拜|禮拜)[一二三四五六日天1-6]"
    r"|大晦日|元旦|元日|クリスマス|平安夜|圣诞|聖誕|除夕")


_WHICH_GIVEN = re.compile(r"最新|直近|最近の|最近一|前回|上一期|上一场|昨日|きのう|昨天|今日の|今天的|先週|上周|上个?星期|今週|这周|第\s*\d+\s*[回期场]")


def names_which(words: list[str]) -> bool:
    """One of the user's lines says which game / draw (最新の, 昨日の試合, 第123回 ...)."""
    return any(_WHICH_GIVEN.search(w or "") for w in words)


def names_one_day(words: list[str]) -> bool:
    """One of the user's lines names one day (12月5日, 3号, 明日, 后天, 来週の土曜, 下周日, 平安夜 ...)."""
    return any(_ONE_DAY.search(w or "") for w in words)             # prompts for which "people" is not a slot (a stray "people" answer = nothing missing)
# the question after the receipt (prompts in TEMPLATED): {a} = the judge's assumed value
SLOT_ASK = {
    "date": {"ja": "何日のご予定ですか？ひとまず{a}の分を見てみますね。", "zh": "哪天呢？我先按{a}的查一下。",
             "en": "Which day is it for? I'll check {a} for now."},
    "people": {"ja": "何名様でしょう？ひとまず{a}で見てみますね。", "zh": "几位呢？我先按{a}查一下。",
               "en": "How many people? I'll check for {a} for now."},
    "origin": {"ja": "どちらからのご出発ですか？ひとまず{a}発で見てみますね。", "zh": "从哪里出发呢？我先按从{a}出发查一下。",
               "en": "Where are you leaving from? I'll check from {a} for now."},
    "which": {"ja": "どの試合でしょう？ひとまず{a}を見てみますね。", "zh": "哪一场呢？我先查{a}的。",
              "en": "Which one? I'll check {a} for now."},
}
# p6: "which" may be a lottery draw, so its question does not say 試合 / 一场
SLOT_ASK_WHICH_P6 = {"ja": "いつの分でしょう？ひとまず{a}を見てみますね。", "zh": "哪一次的呢？我先查{a}的。",
                     "en": "Which one? I'll check {a} for now."}
# a date given in part (p4): {p} = the part the user said, {a} = the default inside it
SLOT_ASK_PART = {"ja": "{p}の何日ごろですか？ひとまず{a}で見てみますね。", "zh": "{p}的哪一天呢？我先按{a}查一下。",
                 "en": "Which day of {p}? I'll check {a} for now."}
_MADE_UP_DATE = re.compile(r"\s*(?:\d{4}年\d{1,2}月(?:\d{1,2}日)?|\d{4}-\d{1,2}(?:-\d{1,2})?|\d{4}/\d{1,2}(?:/\d{1,2})?)")


def _with_default(query: str, slot: str, assumed: str) -> str:
    """The brain's query with the default added (for ``date`` its made-up dates removed first)."""
    q = _MADE_UP_DATE.sub("", query) if slot == "date" else query
    q = " ".join(q.split())
    return q if assumed in q else f"{q} {assumed}".strip()
# supply p2 (dev 1): p1 was right on the dev items but wrote the whole query (median 403 ms); p2 answers the condition
# only, written out (relative dates resolved), and the query is built in code (``_with_condition``)
SUPPLY_P2 = """A voice assistant ran a web search with a provisional condition the user had not given, and asked the user for it.
Decide whether the user's new words give or change that condition for the SAME request (a date: 来月の三日 / 下个月3号 / 12月5日 / 明日じゃなくて土曜 / 不是明天，是后天; a number of people: 三人で / 一个人; a departure place: 大阪から / 从大阪出发; which game: 昨日の試合). Answer false for anything else: a new topic or question, chit-chat, thanks or 「好的 / はい / OK」 alone, a question about the result, a request about a different thing.
Reply with JSON only, no spaces: {"supply":true|false,"condition":"<the user's condition written out in the language of the query: a date as M月D日 (resolve 来月 / 下个月 / 今週 / 这周 / 明後日 / 后天 against today), people as N名 / N人, a place name, or which game; empty when false>"}"""
# supply p4 (round 3; test3 = dev): several conditions in one go were cut to one (hK01 「十二月十九号，两个人」 ->
# 「2人」), and a question about the result must stay false (the provisional result is then still told)
SUPPLY_P4 = """A voice assistant ran a web search with a provisional condition the user had not given, and asked the user for it.
Decide whether the user's new words give or change the conditions of the SAME request: a date (来月の三日 / 下个月3号 / 12月5日 / 明日じゃなくて土曜 / 不是明天，是后天), a number of people (三人で / 一个人), a departure place (大阪から / 从大阪出发), which game (昨日の試合), and anything said together with them (nights, meals, time of day: 二泊で, 朝食付きで, 朝の便, 住两晚, 早上的航班).
Answer false for anything else: a new topic or question, chit-chat, thanks or 「好的 / はい / OK」 alone, a question about the result or about a kind of it with no new date, people or place (朝食付きだといくら？ 温泉付きはある？ 子ども料金は？ LCCだと？ 一番安いのは？ 含早餐吗？ 最便宜的多少？ 可以取消吗？), a correction of the thing or the place itself (長崎じゃなくて長野 / ホテルじゃなくて旅館 / 不是酒店是民宿 / 不坐飞机坐高铁), a request about a different thing.
Reply with JSON only, no spaces: {"supply":true|false,"condition":"<EVERY condition the user gave, in the language of the query, separated by single spaces: a date as M月D日 (resolve 来月 / 下个月 / 今週 / 这周 / 来週 / 下周 / 明後日 / 后天 against today), people as N名 / N人 (大人2名 子ども1名), nights as N泊 / N晚, a place name, other words as said (朝食付き, 朝の便); empty when false>"}"""
# supply p5 (dev 1 of round 3): p4 wrote every condition but got weekdays of another week wrong (来週の土曜日 -> this
# week's Saturday, 下周日 -> 11月22日) and dropped who the people are (大人2名 子ども1名 -> 2名 1名). The code now resolves
# week-relative weekdays (harness/memory/text.weekday_dates) and gives them in the request (``_weekday_hint``).
SUPPLY_P5 = SUPPLY_P4.replace(
    "a date as M月D日 (resolve 来月 / 下个月 / 今週 / 这周 / 来週 / 下周 / 明後日 / 后天 against today)",
    "a date as M月D日 (resolve 来月 / 下个月 / 明後日 / 后天 against today; for a weekday of a named week use the date "
    "given under \"Weekdays resolved\")").replace(
    "people as N名 / N人 (大人2名 子ども1名)",
    "people with who they are as said (2名, 大人2名 子ども1名, 2个大人 1个小孩)")
SUPPLY_PROMPTS = {"p1": SUPPLY_P1, "p2": SUPPLY_P2, "p3": SUPPLY_P2, "p4": SUPPLY_P4, "p5": SUPPLY_P5}
SUPPLY_TEMPLATED = {"p2", "p3", "p4", "p5"}
WEEKDAY_HINT = {"p5"}          # supply prompts that get the code's resolution of 来週の土曜日 / 下周六 ...


def _weekday_hint(text: str, now: datetime) -> str:
    """「来週の土曜日」「下周六」 in the user's words, resolved by the code (the judge got other weeks wrong)."""
    from alicization.harness.memory.text import weekday_dates
    try:
        ds = weekday_dates(text, now.date())
    except Exception:  # noqa: BLE001
        ds = []
    return "".join(f"\nWeekdays resolved: {d.month}月{d.day}日" for d in ds[:2])


def _with_condition(query: str, assumed: str, condition: str) -> str:
    """The provisional query with its assumed value replaced by the user's condition."""
    q = query
    if assumed and assumed in q:
        q = q.replace(assumed, condition)
    else:
        q = f"{_MADE_UP_DATE.sub('', q)} {condition}"
    return " ".join(q.split())
SLOTS = ("date", "people", "origin", "which")
# basis judge (round 3): is a found price the price for exactly the asked / provisional condition, or a going rate?
# Asked of the local model after the lookup, not of the search model: a mark asked of the search model itself
# (grounded prompt g5) made it search less (D1 test queries: answers without a search 15 -> 34 of 48).
BASIS_J1 = """A voice assistant searched the web for a price under a condition (a date; sometimes a number of people or a room type). Read the search answer and say what its price is.
"exact" = a price for exactly that condition: the price of a named hotel, flight or ticket for that day; an official price for that date; or a fixed price that does not change with the day (an admission fee, a train fare).
"guide" = an area-wide going rate, an average, a range of prices or a guide price (相場, 目安, 平均, 约…到…, 起步); a price as of some month or for another period; an estimate or an expectation - also when the day is mentioned in the sentence.
"none" = the answer has no price.
Reply with JSON only, no spaces: {"basis":"exact|guide|none"}"""
# j2 (dev 1): j1 called a named hotel's price for that day a guide because it was a lowest price (「ウエストは大人2名1室で
# 約26,560円から」); a lowest price of ONE named thing on that day is that day's price
BASIS_J2 = """A voice assistant searched the web for a price under a condition (a date; sometimes a number of people or a room type). Read the search answer and say what its price is.
"exact" = the price of ONE named thing for exactly that condition: a named hotel, a named airline's flight or a named ticket on that day (its lowest price counts too: ◯円から, ◯元起, from ◯); an official price for that date; or a fixed price that does not change with the day (an admission fee, a train fare).
"guide" = the prices of a whole area or of kinds of places (ホテル一般, ビジネスホテルなら…, 4つ星ホテルで…, LCCなら…, 舒适型酒店…, also with hotel names given as examples of a kind); a going rate, an average, a guide or reference price (相場, 目安, 平均, 参考价); a price as of some month or for another period; an estimate or an expectation - also when the day is mentioned in the sentence.
"none" = the answer has no price.
Reply with JSON only, no spaces: {"basis":"exact|guide|none"}"""
# j3 (after the first D1 test run, which is a dev set from here on): j2 called three answers a guide that did give that
# day's price - a route's lowest fare for the day with no airline named (明天单程约从38,130日元起), a fare 「香港航空の経由便
# などで約30,270円から」, and two named hotels each with its price for the day. What decides is whether a price is tied to
# the day for one named thing or one route, not whether a name is there.
BASIS_J3 = """A voice assistant searched the web for a price under a condition (a date; sometimes a number of people or a room type). Read the search answer and say what its price is.
"exact" = a price found for exactly that condition: a named hotel's price for that day (also two or three named hotels, each with its price for that day); the price or the lowest fare of a flight / train on that route for that day (◯月◯日の便は約◯円から, 明天单程约从◯起), with or without the airline's name; a named ticket's price for that date; an official price for that date; or a fixed price that does not change with the day (an admission fee, a train fare).
"guide" = no price tied to that day for one thing: the prices of a whole area by kind of place (ビジネスホテルなら◯円から、温泉旅館では◯円から…, 4つ星ホテルで…, 舒适型酒店约…豪华型…) - also when the day is mentioned in the sentence and also with hotel names given only as examples of a kind (◯◯などの4つ星ホテルで); a going rate, an average, a guide or reference price (相場, 目安, 平均, 参考价); a price as of some month or for another period; an estimate or an expectation.
"none" = the answer has no price.
Reply with JSON only, no spaces: {"basis":"exact|guide|none"}"""
BASIS_PROMPTS = {"j1": BASIS_J1, "j2": BASIS_J2, "j3": BASIS_J3}


@dataclass
class SlotVerdict:
    missing: str | None = None
    assumed: str = ""
    query: str = ""
    ask: str = ""
    raw: str = ""
    ms: float = 0.0
    error: str | None = None
    part: str = ""               # p4: the part of the date the user gave (来月, 今週末 ...), else ""

    def to_dict(self) -> dict[str, Any]:
        d = {"missing": self.missing, "assumed": self.assumed, "query": self.query, "ask": self.ask,
             "ms": self.ms, "error": self.error}
        if self.part:
            d["part"] = self.part
        return d


@dataclass
class SupplyVerdict:
    supply: bool = False
    query: str = ""
    condition: str = ""
    raw: str = ""
    ms: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"supply": self.supply, "query": self.query, "condition": self.condition, "ms": self.ms,
                "error": self.error}


def _json(text: str) -> dict[str, Any]:
    t = (text or "").strip()
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        raise ValueError("no JSON object")
    d = json.loads(m.group(0))
    if not isinstance(d, dict):
        raise ValueError("not an object")
    return d


def today_line(now: datetime) -> str:
    return f"Today: {now.strftime('%Y-%m-%d')} ({WEEKDAY[now.weekday()]}), {now.strftime('%H:%M')}"


class AskbackJudge:
    def __init__(self, llm: LLMConfig, timeout_ms: float = 1500.0, prompt: str = "p1", transport: Any = None,
                 supply_prompt: str = "p1", basis_prompt: str = "j1"):
        self.llm, self.timeout_ms, self.prompt, self._transport = llm, timeout_ms, prompt, transport
        self.supply_prompt, self.basis_prompt = supply_prompt, basis_prompt
        self._http: httpx.AsyncClient | None = None
        self._http_loop: Any = None

    def _get_client(self) -> httpx.AsyncClient:
        import asyncio
        from alicization.net_utils import httpx_trust_env, shared_ssl_context
        loop = asyncio.get_running_loop()
        if self._http is None or self._http.is_closed or self._http_loop is not loop:
            t = self.timeout_ms / 1000.0
            trust_env = httpx_trust_env(self.llm.url)
            kw: dict[str, Any] = {
                "timeout": httpx.Timeout(t, connect=min(1.0, t)),
                "trust_env": trust_env,
            }
            if self._transport is not None:
                kw["transport"] = self._transport
            else:
                kw["verify"] = shared_ssl_context(trust_env)
            self._http = httpx.AsyncClient(**kw)
            self._http_loop = loop
        return self._http

    async def aclose(self) -> None:
        c, self._http, self._http_loop = self._http, None, None
        if c is not None and not c.is_closed:
            await c.aclose()

    async def basis(self, *, query: str, answer: str, condition: str = "") -> tuple[str | None, float, str | None]:
        """(``exact`` | ``guide`` | None, ms, error): what the found price is a price of (``askback.basis_judge``).
        None: no price, an error or a timeout - then the announcement's own notes apply."""
        t0 = time.monotonic()
        basis, err = None, None
        user = f"Search query: {query}\nCondition: {condition or '(see the query)'}\nSearch answer: {answer}"
        try:
            b = str(_json(await self._ask(BASIS_PROMPTS[self.basis_prompt], user, 12)).get("basis") or "").strip().lower()
            basis = b if b in ("exact", "guide") else None
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"[:160]
        return basis, round((time.monotonic() - t0) * 1000, 1), err

    async def _ask(self, system: str, user: str, max_tokens: int) -> str:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        c = self._get_client()
        r = await c.post(self.llm.url, headers=self.llm.headers(),
                         json=self.llm.body(msgs, temperature=0, max_tokens=max_tokens))
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}")
        return (((r.json().get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()

    async def slot(self, *, query: str, user_words: list[str], lang: str, now: datetime) -> SlotVerdict:
        t0 = time.monotonic()
        v = SlotVerdict()
        words = "\n".join(f"- {w}" for w in user_words if w) or "- (none)"
        user = (f"{today_line(now)}\nReply language: {LANG_NAME.get(lang, lang)}\nUser's words (oldest first, the "
                f"last is this turn):\n{words}")
        if self.prompt not in NO_QUERY:
            user += f"\nThe assistant's search query: {query}"
        try:
            templ = self.prompt in TEMPLATED
            v.raw = await self._ask(SLOT_PROMPTS[self.prompt], user, (60 if self.prompt in NO_PEOPLE else 40) if templ else 160)
            d = _json(v.raw)
            m = d.get("missing")
            m = m.strip().lower() if isinstance(m, str) else None
            if m == "people" and self.prompt in NO_PEOPLE:
                m = None
            if self.prompt in DAY_GUARD and ((m == "date" and names_one_day(user_words))
                                             or (m == "which" and names_which(user_words))):
                m, v.error = None, "given"            # not an error of the request: the guard's note for the ledger
            if m in SLOTS:
                v.missing = m
                v.assumed = str(d.get("assumed") or "").strip()[:40]
                if templ:
                    lg = lang if lang in ("ja", "zh", "en") else "ja"
                    v.query = _with_default(query, m, v.assumed)[:200]
                    v.part = str(d.get("part") or "").strip()[:20] if m == "date" else ""
                    if v.part and v.part != v.assumed:
                        v.ask = SLOT_ASK_PART[lg].format(p=v.part, a=v.assumed)
                    else:
                        v.part = ""
                        ask = SLOT_ASK_WHICH_P6 if (m == "which" and self.prompt in ("p6", "p7")) else SLOT_ASK[m]
                        v.ask = ask[lg].format(a=v.assumed)
                else:
                    v.query = str(d.get("query") or "").strip()[:200] or query
                    v.ask = str(d.get("ask") or "").strip()[:80]
                if not v.assumed or not v.ask:
                    v.missing, v.error = None, "incomplete"
        except Exception as e:  # noqa: BLE001
            v.missing, v.error = None, f"{type(e).__name__}: {e}"[:160]
        v.ms = round((time.monotonic() - t0) * 1000, 1)
        return v

    async def supply(self, *, text: str, query: str, assumed: str, asked: str, lang: str,
                     now: datetime) -> SupplyVerdict:
        t0 = time.monotonic()
        v = SupplyVerdict()
        user = (f"{today_line(now)}\nThe earlier search query: {query}\nThe provisional condition: {assumed}\n"
                f"What the user had asked for: {asked}\nThe user's new words: {text}")
        if self.supply_prompt in WEEKDAY_HINT:
            user += _weekday_hint(text, now)
        try:
            templ = self.supply_prompt in SUPPLY_TEMPLATED
            v.raw = await self._ask(SUPPLY_PROMPTS[self.supply_prompt], user,
                                    (60 if self.supply_prompt in ("p4", "p5") else 40) if templ else 100)
            d = _json(v.raw)
            v.supply = d.get("supply") is True
            v.condition = " ".join(str(d.get("condition") or "").split())[:60]
            if templ:
                v.query = _with_condition(query, assumed, v.condition)[:200] if (v.supply and v.condition) else ""
            else:
                v.query = str(d.get("query") or "").strip()[:200]
            if v.supply and not v.query:
                v.supply, v.error = False, "no query"
        except Exception as e:  # noqa: BLE001
            v.supply, v.error = False, f"{type(e).__name__}: {e}"[:160]
        v.ms = round((time.monotonic() - t0) * 1000, 1)
        return v


@dataclass
class _Cfg:
    backend: str = "askback"


class SupplyClassifier:
    """reason.triage's ``Triage`` interface (``classify(text, history) -> (bool, raw)``, ``cfg.backend``) over the
    supply judge, so ``TriageGate`` holds the brain's first round while it decides (harness/askback.py)."""

    def __init__(self, judge: AskbackJudge, task: Any, lang: str, now: datetime):
        self.judge, self.task, self.lang, self.now = judge, task, lang, now
        self.cfg = _Cfg()
        self.verdict: SupplyVerdict | None = None
        self.on_verdict: Any = None          # called with the verdict as soon as it comes (late ones too)
        self.keep_confirmed = False          # askback.supply_confirm keep
        self.confirmed = False               # the user only confirmed the provisional condition

    async def classify(self, text: str, history: list[str] | None = None) -> tuple[bool, str]:
        t = self.task
        self.verdict = await self.judge.supply(text=text, query=t.title, assumed=str(t.meta.get("assumed") or ""),
                                               asked=str(t.meta.get("asked") or ""), lang=self.lang, now=self.now)
        if self.keep_confirmed and self.verdict.supply:
            from alicization.harness.askback import confirms_default
            if confirms_default(str(t.meta.get("assumed") or ""), self.verdict.condition, self.now):
                # askback.supply_confirm keep: 「明日でいいよ」 only confirms the provisional condition - no new search
                self.verdict.supply, self.verdict.query, self.confirmed = False, "", True
        if self.on_verdict is not None:
            self.on_verdict(self.verdict)
        if self.verdict.error:
            raise RuntimeError(self.verdict.error)
        return self.verdict.supply, json.dumps(self.verdict.to_dict(), ensure_ascii=False)[:120]


from alicization.harness.reason.triage import TriageGate  # noqa: E402


class SupplyGate(TriageGate):
    """reason.triage's gate over the supply judge. Unlike the triage it is not void when the brain's first output is
    a ``think`` (or any other non-search) call: 「明日じゃなくて十二月五日の。」 went to think, which cannot search (B6
    round 1, b6-07 x 2); only a ``web_search`` of the brain's own ends the hold."""

    keep_judge = False       # askback.supersede_rule robust: the judge is not cancelled when the gate closes
    pending = ""             # askback.judge.supply_pending: the user's unanswered earlier pieces of this utterance

    def start(self, text: str, skip: bool = False, prefiltered: bool = False) -> None:
        if self.pending and (text or "").strip() and not skip:
            from alicization.harness.reason.solver import join_question
            text = join_question(self.pending, text)     # 「我是说，十二月十九号。」 + 「两个人。」 (cut by a pause)
        super().start(text, skip=skip, prefiltered=prefiltered)

    def on_tool_call(self, name: str | None) -> None:
        if self.first is None:
            self.first, self.first_tool = "tool", name or ""
        if self.action is None and name == "web_search":
            self._decide("brain_tool")

    def close(self, log: Any) -> None:
        """``keep_judge``: a judge request still in flight is left to finish whatever closed the gate (the repair gate
        took the turn, the reply was cut, the brain searched by itself): its verdict reaches ``on_verdict`` and
        supersedes the provisional result then (runtime.askback_supply_verdict). The record is logged when it ends."""
        if not self.keep_judge:
            super().close(log)
            return
        if self._watch is not None and not self._watch.done():
            self._watch.cancel()
        t = self._task
        if t is not None and not t.done():
            t.add_done_callback(lambda _t: log(self.record()))
            return
        log(self.record())

    def search_call(self) -> dict[str, Any]:
        import uuid
        v = self.triage.verdict
        return {"id": "call_" + uuid.uuid4().hex[:24], "name": "web_search", "arguments": {"query": v.query}}


def build_judge(cfg: dict[str, Any], fallback_llm: LLMConfig | None) -> AskbackJudge | None:
    j = cfg["judge"]
    llm = j.get("llm")
    if llm is not None and not isinstance(llm, LLMConfig):
        llm = LLMConfig.from_dict(llm)
    llm = llm or fallback_llm
    if llm is None:
        return None
    return AskbackJudge(llm, float(j["timeout_ms"]), j["prompt"], supply_prompt=j["supply_prompt"],
                        basis_prompt=j["basis_prompt"])


__all__ = ["AskbackJudge", "SlotVerdict", "SupplyVerdict", "SupplyClassifier", "build_judge", "SLOT_PROMPTS",
           "SUPPLY_PROMPTS", "field"]
