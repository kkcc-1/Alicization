"""Ask back for a missing condition and search with a provisional one meanwhile (``controller.harness.askback``).

User request (2026-11-19, ./deploy): asked for the hotel prices in Long
Beach without a date, she asks which day *and* searches tomorrow's in the same reply; tomorrow's result is told
(saying it is tomorrow's) if it arrives first; when the user then says "the 3rd of next month" she searches the 3rd,
and tomorrow's result, if not told yet, is never told on its own.

Round 2 : the brain's prompt and tools are those of V22, byte for byte. The decision is a
small judge (``harness/askback_judge.py``, the local Qwen3.8, one short request), not a rule line of the brain
(round 1: with rule lines the short-preamble rule won - 12.9 % asked - and a stronger line made complete requests
ask too):

* **slot judge** - runs only when the brain calls ``web_search``: does the answer hang on exactly one condition the
  user has not given (date, party size, departure place, which game)? If so it gives the provisional value
  (``assumed``), the query with it and one short line that asks for the condition and says what is searched
  meanwhile (``ask``). The search starts at once with the brain's query; the verdict replaces it by the query with
  the default (builtin/search.py). After the receipt the controller says ``ask`` (core/harness_hooks.py); with no
  missing condition nothing changes. Timeout / error = nothing missing (V22).
* **ledger / announcement** (round 1): the search's row keeps ``meta["assumed"]``; its result's envelope carries
  ``assumed`` and ``ASSUMED_NOTE`` (say it is the provisional condition's result).
* **supersession** (round 1): a later user turn that starts another search holds an untold provisional result.
* **supply judge** - only while a provisional search is untold or was told within ``window_s``: is the user's next
  turn giving / changing that condition? If so the controller runs ``web_search`` with the new query in place of the
  brain's first round (the way reason.triage runs ``think``), so 「明日じゃなくて十二月五日の。」 is searched and not
  handed to ``think``.

Round 3 :

* ``judge.prompt: p6`` / ``judge.supply_prompt: p5`` (askback_judge.py): the number of people is not asked for; a
  date given in part (来月, 今週末) gets a default inside it and a finer question; a thing only pointed at is not
  searched; a supply with several conditions keeps all of them (week-relative weekdays resolved by the code);
  ``judge.supply_pending``: the user's unanswered earlier pieces of the same utterance go to the supply judge too.
* ``supersede_rule: robust``: the supply judge is never cancelled with its gate (the repair gate taking the turn, a
  late verdict): its verdict supersedes the provisional result whenever it comes; and the queries are compared
  (``same_request_new_condition``) so that a search of the same thing with another date supersedes it even
  without a verdict. A question about the result (supply false, no new date) leaves it to be told (V22's merge).
* ``supply_first``: with both the supply gate and the repair gate on a turn, a supply (「不是明天，是下个月三号」) is a
  supply, not a repair of a misheard word.
* ``supply_ack: fixed``: the receipt of a supply search the system started is one short fixed line (the model's
  own was 6 - 9 s of speech; the result waits for the reply to end).
* ``late_slot: drop``: a slot verdict that comes after ``ask_wait_ms`` (the question was not asked) is not applied
  to the search either: never the default searched without having asked.
* ``note: n2``: the announcement note of a provisional result tells a going rate apart from that day's price.
"""

from __future__ import annotations

import re
from typing import Any

JUDGE_DEFAULTS: dict[str, Any] = {
    "llm": None,             # LLMConfig mapping (default: reason.llm = the brain's local Qwen3.8)
    "timeout_ms": 1500,      # the judges' own limit; after it: nothing missing / not a supply (V22)
    "prompt": "p1",          # askback_judge.SLOT_PROMPTS version
    "supply_prompt": "p1",   # askback_judge.SUPPLY_PROMPTS version
    "history_turns": 2,      # earlier user turns given to the slot judge (a condition said before is not missing)
    "supply_pending": False, # the supply judge also gets the user's unanswered earlier pieces of this utterance
    "basis_prompt": "j1",    # askback_judge.BASIS_PROMPTS version (used with basis_judge)
}
ASKBACK_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "judge": {},
    "supersede": True,       # a later turn's search holds an untold provisional result
    "ask_wait_ms": 1200,     # after the receipt, how long the controller waits for the slot verdict to say ``ask``
    "supply": True,          # the supply judge on the next turn
    "supply_hold_ms": 800,   # how long the brain's first round may be held for the supply verdict (from the words)
    "window_s": 90.0,        # a provisional search told at most this long ago still counts for the supply judge
    "supersede_rule": "judge",   # judge: only a supply verdict that came in time (round 2) | robust: late verdicts
                                 # too, and the comparison of the two queries (same_request_new_condition)
    "supply_first": False,   # the supply gate decides before the repair gate when a turn has both
    "supply_ack": "model",   # the receipt of a system-started supply search: model (a continuation) | fixed
                             # (SUPPLY_ACK: the condition echoed) | brief (SUPPLY_ACK_BRIEF: 「はい。」)
    "supply_confirm": "search",  # the user only confirms the provisional condition (「明日でいいよ」): search (again, round 2)
                                 # | keep (no new search: the provisional result is the answer)
    "late_slot": "apply",    # a slot verdict after ask_wait_ms: apply (search the default without the question) | drop
    "note": "n1",            # ASSUMED_NOTES version of the provisional result's announcement note
    "condition_note": None,  # CONDITION_NOTES version: the same kind of note for a search whose query carries a day
                             # (or a price for a number of people) the user gave; None = no note (round 2)
    "basis_note": None,      # BASIS_NOTES version: a result with ``basis: guide`` (basis_judge, or the search
                             # model's own mark with grounded prompt g5) gets its opening words spelled out, in
                             # place of note / condition_note
    "basis_judge": False,    # after a lookup that found something for a price query with a day (or with a provisional
                             # condition): the judge says whether the price is that condition's own or a going rate
}
SUPERSEDE_RULES = ("judge", "robust")
SUPPLY_ACKS = ("model", "fixed", "brief")
LATE_SLOTS = ("apply", "drop")
SUPPLY_CONFIRMS = ("search", "keep")

ASSUMED_NOTE = {
    "ja": "この検索は、相手が条件を言わなかったので仮の条件（payload の assumed）で調べたもの。「明日の分でしたら」のように、"
          "その仮の条件での結果だと分かる言い方で伝え、相手がその条件を指定したようには言わない。",
    "zh": "这次是对方没说条件、按假定的条件（payload 里的 assumed）先查的。说的时候要让人听出是按这个条件查的结果"
          "（例如「先按明天看的话，」），不要说成是对方指定的条件。",
    "en": "This search used a provisional condition the user did not give (the payload's assumed). Say it as the result "
          "for that condition (for example \"For tomorrow, ...\"), never as if the user had asked for it.",
}
# n2 (round 3): n1 had her say 「明日の分でしたら、一泊一万三千円から」 for an answer that was a going rate, not that
# day's price (test3 hW01, hS01 ...: the search model seldom finds a price for one day)
ASSUMED_NOTE_N2 = {
    "ja": "この検索は、相手が条件を言わなかったので仮の条件（payload の assumed）で調べたもの。answer がその条件そのものの料金（その日の"
          "料金だと分かるもの）なら「明日の分でしたら」のように仮の条件での結果として伝える。answer が一般的な相場・目安・◯月時点の料金で、"
          "その条件の料金だとは言えないときは、「明日の具体的な料金は見つかりませんでしたが、目安としては…」のように、まずその条件の料金は"
          "見つからなかったと言ってから相場を伝え、その日の料金としては言わない。相手がその条件を指定したようにも言わない。",
    "zh": "这次是对方没说条件、按假定的条件（payload 里的 assumed）先查的。answer 确实是这个条件下的价格（看得出是那一天的价格）时，"
          "说成按这个条件查到的结果（例如「先按明天看的话，」）。answer 只是一般行情、参考价或某个月的大致价格、不能说是这个条件下的价格时，"
          "先说「明天的具体价格没查到」，再说一般行情，不要说成那一天的价格。也不要说成是对方指定的条件。",
    "en": "This search used a provisional condition the user did not give (the payload's assumed). When the answer is the "
          "price for exactly that condition (clearly that day's price), say it as the result for it (\"For tomorrow, ...\"). "
          "When the answer is a going rate, a guide price or a price as of some month, first say that the exact price for "
          "that condition was not found, then give the going rate; never present it as that day's price, and never as if "
          "the user had asked for that condition.",
}
# n3 (dev 1 of round 3): with n2 an area-wide range that names the day (「11月20日に宿泊する場合、熱海のホテルは約4,000円
# から…が目安」) was still told as 「明日の分でしたら」. n3 says what counts as that day's price and what does not.
_GENERAL = {
    "ja": "「その条件そのものの料金」とは、特定のホテル・便・チケットのその日の料金や、日によって変わらない定価のこと。地域全体の相場・平均・"
          "目安、幅のある金額（「約◯円から◯円」）、◯月時点の料金は、日付が書いてあっても、その日の具体的な料金ではない。",
    "zh": "「这个条件下的价格」是指某一家酒店、某个航班、某种票在那一天的价格，或者不随日期变化的定价。一个地区的大致行情、平均价、参考价、"
          "一个价格区间（「大约◯到◯」）、某个月的价格，即使写了日期，也不是那一天的具体价格。",
    "en": "\"The price for exactly that condition\" means a named hotel's / flight's / ticket's price for that day, or a "
          "fixed price that does not change by day. An area-wide going rate, an average, a guide price, a price range or a "
          "price as of some month is not that day's price, even when the day is mentioned.",
}
ASSUMED_NOTE_N3 = {
    "ja": "この検索は、相手が条件を言わなかったので仮の条件（payload の assumed）で調べたもの。" + _GENERAL["ja"] +
          "answer がその条件そのものの料金なら「明日の分でしたら」のように仮の条件での結果として伝える。そうでないとき、または answer が"
          "「見つかりませんでした」「確認できません」と言っているときは、「明日の具体的な料金は見つかりませんでしたが、目安としては…」のように、"
          "まずその条件の具体的な料金は見つからなかったと言ってから目安を伝え、その日の料金としては言わない。相手がその条件を指定したようにも言わない。",
    "zh": "这次是对方没说条件、按假定的条件（payload 里的 assumed）先查的。" + _GENERAL["zh"] +
          "answer 确实是这个条件下的价格时，说成按这个条件查到的结果（例如「先按明天看的话，」）。不是的时候，或者 answer 里说了「没找到」"
          "「无法确认」时，先说「明天的具体价格没查到」，再把行情当作参考说出来，不要说成那一天的价格。也不要说成是对方指定的条件。",
    "en": "This search used a provisional condition the user did not give (the payload's assumed). " + _GENERAL["en"] +
          " When the answer is the price for exactly that condition, say it as the result for it (\"For tomorrow, ...\"). "
          "Otherwise, or when the answer says it was not found, first say that the exact price for that condition was not "
          "found, then give the going rate as a guide; never present it as that day's price, and never as if the user had "
          "asked for that condition.",
}
ASSUMED_NOTES = {"n1": ASSUMED_NOTE, "n2": ASSUMED_NOTE_N2, "n3": ASSUMED_NOTE_N3}
# condition_note (round 3): the same for a search whose query carries a day the USER gave (no ``assumed``): the search
# model's 「12月5日の具体的な料金は見つかりませんでした。相場は…」 was shortened to the going rate alone (dev: 2 of 5)
CONDITION_NOTE_C1 = {
    "ja": "この質問には日付などの条件がある。" + _GENERAL["ja"] + "answer がその条件そのものの料金なら、そのまま伝える。そうでないとき、"
          "または answer が「見つかりませんでした」「確認できません」と言っているときは、「◯月◯日の具体的な料金は見つかりませんでしたが、"
          "目安としては…」のように、まずその条件の具体的な料金は見つからなかったと言ってから目安を伝え、その日の料金としては言わない。",
    "zh": "这个问题带了日期之类的条件。" + _GENERAL["zh"] + "answer 确实是这个条件下的价格时，照常说。不是的时候，或者 answer 里说了"
          "「没找到」「无法确认」时，先说「◯月◯日的具体价格没查到」，再把行情当作参考说出来，不要说成那一天的价格。",
    "en": "This question has a condition such as a date. " + _GENERAL["en"] + " When the answer is the price for exactly "
          "that condition, say it as it is. Otherwise, or when the answer says it was not found, first say that the exact "
          "price for that condition was not found, then give the going rate as a guide; never present it as that day's price.",
}
CONDITION_NOTES = {"c1": CONDITION_NOTE_C1}
# basis_note b1 (dev 2 of round 3): the search model marked the answer as a going rate (payload ``basis: guide``, grounded
# prompt g5) -> the opening words are given outright ({c} = the provisional condition, or the day in the query). With
# c1 / n3 alone the brain still shortened 2 of 11 such answers to the going rate, or told it as that day's price.
BASIS_GUIDE = {
    "ja": "payload の basis は guide：answer は{c}そのものの料金ではなく、相場・目安。最初に必ず「{c}の具体的な料金は見つかりませんでしたが、"
          "目安としては、」と言ってから answer の金額を伝える。{c}の料金としては言わない。",
    "zh": "payload 的 basis 是 guide：answer 不是{c}的具体价格，只是一般行情。开头必须先说「{c}的具体价格没查到，一般行情的话，」，"
          "再说 answer 里的金额，不要说成{c}的价格。",
    "en": "The payload's basis is guide: the answer is a going rate, not the price for {c}. Begin with \"I couldn't find the "
          "exact price for {c}, but as a guide, \" and then give the answer's amounts; never present them as the price for {c}.",
}
BASIS_GUIDE_ASSUMED = {"ja": "{c}は相手が指定した条件ではなく、仮に調べた条件。", "zh": "{c}不是对方指定的，是先按它查的。",
                       "en": "{c} is a provisional condition the user did not give."}
BASIS_NOTES = {"b1": BASIS_GUIDE}
_MD = re.compile(r"(\d{1,2})\s*月\s*(\d{1,2})\s*[日号號]?|(\d{1,2})\s*/\s*(\d{1,2})")
_THAT = {"ja": "ご指定の条件", "zh": "您说的那个条件", "en": "that condition"}


def _condition_words(payload: dict[str, Any], lang: str) -> str:
    """How the announcement names the condition: the provisional value, else the day in the query (M月D日)."""
    a = str(payload.get("assumed") or "").strip()
    if a:
        return a
    m = _MD.search(str(payload.get("query") or ""))
    if m:
        mo, d = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        return f"{int(mo)}月{int(d)}日" if lang != "en" else f"{int(mo)}/{int(d)}"
    return _THAT[lang]


def basis_note(lang: str | None, version: str | None, payload: dict[str, Any] | None) -> str:
    """``askback.basis_note``: the note for a result the search model marked as a going rate (``basis: guide``): the
    opening words, with the condition named. Any other result: "" (the assumed / condition note applies)."""
    if not version or not isinstance(payload, dict) or payload.get("basis") != "guide" or not str(payload.get("answer") or "").strip():
        return ""
    lg = lang if lang in BASIS_GUIDE else "ja"
    c = _condition_words(payload, lg)
    note = BASIS_NOTES[version][lg].format(c=c)
    if payload.get("assumed"):
        note += BASIS_GUIDE_ASSUMED[lg].format(c=c)
    return note
# supply_ack: fixed - the receipt of a supply search the system started ({c} = the user's condition, as spoken)
# Short on purpose: the result is only announced once this line has been played (「十二月十九日、二名ですね、見てみますね。」
# was 5.1 s of speech: the result came 7 - 8 s after the user's words, an ordinary lookup's after 4 - 5 s).
SUPPLY_ACK = {"ja": "{c}ですね。", "zh": "好的，{c}。", "en": "{c}, got it."}
# supply_ack: brief - no echo of the condition (the result's announcement names it). A supply is often a fragment
# (「十二月五日の土曜日で。」) whose reply the turn-taking holds for about 2.2 s; with the echo (1.9 - 2.9 s of speech) the
# result came 5.1 - 6.5 s after the user's words, an ordinary lookup's after about 4.5 s (private stack, one session).
SUPPLY_ACK_BRIEF = {"ja": "はい。", "zh": "好的。", "en": "OK."}
QMARKS = ("？", "?")


def asked_in(text: str | None) -> bool:
    """The text already asked something (a question mark)."""
    return any(q in (text or "") for q in QMARKS)


def askback_config(d: dict[str, Any] | None) -> dict[str, Any]:
    cfg = dict(ASKBACK_DEFAULTS)
    cfg.update(dict(d or {}))
    unknown = sorted(set(cfg) - set(ASKBACK_DEFAULTS))
    if unknown:
        raise ValueError(f"unknown controller.harness.askback keys: {unknown}")
    j = {**JUDGE_DEFAULTS, **dict(cfg["judge"] or {})}
    bad = sorted(set(j) - set(JUDGE_DEFAULTS))
    if bad:
        raise ValueError(f"unknown controller.harness.askback.judge keys: {bad}")
    from alicization.harness.askback_judge import SLOT_PROMPTS
    if j["prompt"] not in SLOT_PROMPTS:
        raise ValueError(f"askback.judge.prompt must be one of {sorted(SLOT_PROMPTS)}, got {j['prompt']!r}")
    from alicization.harness.askback_judge import SUPPLY_PROMPTS
    if j["supply_prompt"] not in SUPPLY_PROMPTS:
        raise ValueError(f"askback.judge.supply_prompt must be one of {sorted(SUPPLY_PROMPTS)}, got {j['supply_prompt']!r}")
    cfg["judge"] = j
    j["supply_pending"] = bool(j["supply_pending"])
    from alicization.harness.askback_judge import BASIS_PROMPTS
    if j["basis_prompt"] not in BASIS_PROMPTS:
        raise ValueError(f"askback.judge.basis_prompt must be one of {sorted(BASIS_PROMPTS)}, got {j['basis_prompt']!r}")
    for k in ("enabled", "supersede", "supply", "supply_first", "basis_judge"):
        cfg[k] = bool(cfg[k])
    for k in ("ask_wait_ms", "supply_hold_ms", "window_s"):
        cfg[k] = float(cfg[k])
    for k, allowed in (("supersede_rule", SUPERSEDE_RULES), ("supply_ack", SUPPLY_ACKS), ("late_slot", LATE_SLOTS),
                       ("supply_confirm", SUPPLY_CONFIRMS),
                       ("note", tuple(ASSUMED_NOTES))):
        if cfg[k] not in allowed:
            raise ValueError(f"controller.harness.askback.{k} must be one of {list(allowed)}, got {cfg[k]!r}")
    if cfg["basis_note"] is not None and cfg["basis_note"] not in BASIS_NOTES:
        raise ValueError(f"controller.harness.askback.basis_note must be one of {sorted(BASIS_NOTES)} or null, "
                         f"got {cfg['basis_note']!r}")
    if cfg["condition_note"] is not None and cfg["condition_note"] not in CONDITION_NOTES:
        raise ValueError(f"controller.harness.askback.condition_note must be one of {sorted(CONDITION_NOTES)} or null, "
                         f"got {cfg['condition_note']!r}")
    return cfg


_PRICE_Q = re.compile(r"料金|価格|値段|運賃|いくら|宿泊費|代金|チケット|入場料|入園料|入館料|拝観料|観覧料|价格|票价|门票|門票|多少钱|房价|费用"
                      r"|price|fare|cost|ticket", re.I)


def conditioned_price_query(query: str) -> bool:
    """A price question that carries a day (the brain's or the judge's query)."""
    return bool(_DAY.search(query or "") and _PRICE_Q.search(query or ""))


def condition_note(lang: str | None, version: str | None, payload: dict[str, Any] | None) -> str:
    """``askback.condition_note``: the note for a found search result whose query asks for a price and carries a day
    (``_DAY``) - and that was not searched with a provisional condition (those get ``assumed_note``). Else ""."""
    if not version or not isinstance(payload, dict) or payload.get("assumed") or not str(payload.get("answer") or "").strip():
        return ""
    if payload.get("basis") == "exact":          # the search model found that condition's own price: told as it is
        return ""
    if not conditioned_price_query(str(payload.get("query") or "")):
        return ""
    notes = CONDITION_NOTES[version]
    return notes[lang if lang in notes else "ja"]


def assumed_note(lang: str | None, version: str = "n1") -> str:
    notes = ASSUMED_NOTES.get(version, ASSUMED_NOTE)
    return notes[lang if lang in notes else "ja"]


# ------------------------------------------------------------------ supply_confirm: keep
_TODAY_WORDS = ("今日", "今天", "本日", "today")
_TOMORROW_WORDS = ("明日", "明天", "あした", "tomorrow")


def confirms_default(assumed: str, condition: str, now: Any) -> bool:
    """``supply_confirm: keep``: the user's condition (the supply judge's ``condition``: dates as M月D日) is nothing
    but the provisional one - the same day and no other condition (「明日でいいよ」 -> 11月20日 while the search ran for
    明日). Anything more (another day, people, nights) is a real supply."""
    a, c = (assumed or "").strip(), " ".join((condition or "").split())
    if not a or not c:
        return False
    if c == a:
        return True
    from datetime import timedelta
    day = None
    if any(w in a for w in _TOMORROW_WORDS):
        day = now.date() + timedelta(days=1)
    elif any(w in a for w in _TODAY_WORDS):
        day = now.date()
    else:
        m = _MD.fullmatch(a)
        if m and m.group(1):
            day = (int(m.group(1)), int(m.group(2)))
    if day is None:
        return False
    md = day if isinstance(day, tuple) else (day.month, day.day)
    if c in _TOMORROW_WORDS + _TODAY_WORDS:
        return (c in _TOMORROW_WORDS) == any(w in a for w in _TOMORROW_WORDS)
    m = _MD.fullmatch(c)
    return bool(m and m.group(1) and (int(m.group(1)), int(m.group(2))) == md)


# ------------------------------------------------------------------ supply_ack: fixed
_NUM = re.compile(r"\d+")


def supply_ack(lang: str | None, condition: str, brief: bool = False) -> str:
    """The fixed receipt of a supply search: ``supply_ack: fixed`` - the user's condition, numbers as spoken
    (12月5日 2名 -> 十二月五日、二名ですね。); ``brief`` - 「はい。」."""
    lg = lang if lang in SUPPLY_ACK else "ja"
    if brief:
        return SUPPLY_ACK_BRIEF[lg]
    c = " ".join((condition or "").split())
    if lg != "en":
        from alicization.harness.number_check import spoken_integer
        if lg == "zh":                      # the judge writes people the query's way (2名): 两位, not 二名
            c = re.sub(r"(\d+)\s*名", r"\1位", c)
        c = _NUM.sub(lambda m: spoken_integer(int(m.group(0)), lg) if len(m.group(0)) <= 4 else m.group(0), c)
        if lg == "zh":
            c = re.sub(r"(?<![十百千万])二(?=[位人个])", "两", c)
        c = c.replace(" ", "、")
    return SUPPLY_ACK[lg].format(c=c) if c else {"ja": "はい、見てみますね。", "zh": "好的，我查一下。",
                                                 "en": "Sure, let me check."}[lg]


# ------------------------------------------------------------------ supersede_rule: robust (the two queries)
# a day, said any way a query has it (the judge's 12月5日, the brain's 2026年12月3日 / 来週土曜 / 下周六 / 周末)
_DAY = re.compile(
    r"\d{1,2}\s*月\s*\d{1,2}\s*[日号號]?|\d{1,2}\s*/\s*\d{1,2}|\d{4}-\d{1,2}-\d{1,2}"
    r"|\d{1,2}\s*[日号號](?![券間目中以乗パチ分游遊票])"          # 3日 / 3号, not 1日券 / 2日間 / 1日乗車券 / 一日游
    r"|[一二三四五六七八九十]{1,3}月[一二三四五六七八九十]{1,3}[日号號]"
    r"|今日|今天|明日|明天|あした|明後日|あさって|后天|後天|大后天|今夜|今晚"
    r"|再来週|来週|今週|下下周|下周|这周|這週|本周|週末|周末"
    r"|[月火水木金土日]曜|(?:周|週|星期|礼拜|禮拜)[一二三四五六日天1-6]"
    r"|来月|下个月|下個月|月末|月底|年末|年底|大晦日|元旦|元日|クリスマス|圣诞|聖誕|上旬|中旬|下旬")
_YEAR = re.compile(r"^(?:\d{4}年?|令和\d+年?)$")
_FROM = re.compile(r"(?:発|出発|出发|から|起飞)$")
_SPLIT = re.compile(r"[\s　、，,。・/|]+")


def _tokens(q: str) -> list[str]:
    return [t for t in _SPLIT.split(q or "") if t]


def same_request_new_condition(old_query: str, assumed: str, slot: str | None, new_query: str) -> bool:
    """``supersede_rule: robust``: is ``new_query`` the provisional search (``old_query`` = the brain's query before
    the default was added, ``assumed`` = the default, ``slot`` = date | origin | which) asked again with another
    value of that condition? True when the new query (1) names a day (slot date) / a departure place (slot origin)
    that is not the default, (2) keeps most of the old query's words (>= 60 %) and (3) adds at most one other word.
    Then the provisional result answers a question the user has replaced. A narrower question about the result
    (「露天風呂付き」, no new day) is not one: False."""
    if slot not in ("date", "origin") or not (old_query or "").strip() or not (new_query or "").strip():
        return False
    cond = _DAY if slot == "date" else _FROM
    a = (assumed or "").strip()

    def is_cond(t: str) -> bool:
        return bool(cond.search(t))

    def is_default(t: str) -> bool:
        return bool(a) and (t == a or a in t) or (slot == "date" and t in ("明日", "明天", "あした") and a in ("明日", "明天"))
    old = [t for t in _tokens(old_query) if not _YEAR.match(t) and not is_cond(t) and not is_default(t)]
    new_all = [t for t in _tokens(new_query) if is_cond(t) or not _YEAR.match(t)]
    new_cond = [t for t in new_all if is_cond(t) and not is_default(t)]
    if not new_cond or not old:
        return False
    new_rest = [t for t in new_all if not is_cond(t) and not is_default(t)]
    joined = " ".join(new_all)
    kept = sum(1 for t in old if t in joined)
    extra = sum(1 for t in new_rest if not any(t in o or o in t for o in old))
    return kept / len(old) >= 0.6 and extra <= 1
