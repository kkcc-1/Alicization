"""Deterministic write-admission gates, bi-temporal calendar reference, checklist arithmetic, and adaptive retrieval
gating for Persona & Memory System v2 (internal architecture).

All functions here are pure Python, deterministic, and sub-millisecond so they add negligible overhead to both
the real-time reply path and background consolidation.
"""

from __future__ import annotations

import json
import re
from datetime import date, timedelta
from typing import Any, Iterable

from alicization.harness.memory import text as T

# ------------------------------------------------------------------ 1. Write-admission gates (v2.1 speech-act based)

# Transient world-query nouns paired with lookup verbs (never bare "在找"/"在查" which match job search / medical checks).
_WORLD_NOUN_ZH = r"(?:酒店|宾馆|民宿|房态|机票|航班|车票|票价|股价|股票|行情|天气|降水|气温|汇率|比分|热搜|新闻|时事|门票|营业时间|价格|多少钱|餐厅|拉面馆|饭店|评分|路线)"
_WORLD_NOUN_JA = r"(?:ホテル|旅館|航空券|フライト|株価|天気|降水確率|ニュース|為替|営業時間|チケット|値段|価格)"
_WORLD_NOUN_EN = r"(?:hotel|hotels|flight|flights|ticket|tickets|stock|stocks|weather|news|exchange rate|score|opening hours|price)"

_LOOKUP_ACTION = re.compile(
    rf"(?:(?:在找|正在找|在查|正在查|想查|帮我?查|查一下|查一查|查询|搜一下|搜索|了解|问了?|会问|比较)"
    rf".{{0,24}}{_WORLD_NOUN_ZH}"
    rf"|{_WORLD_NOUN_ZH}.{{0,12}}(?:的价格|多少钱|怎么样|在哪查|を探している|を調べている|を調べて|を聞いている|について質問)"
    rf"|(?:価格を調べ|ニュースを聞|株価を|天気を調べ|ホテルを探)"
    rf"|\b(?:looking for|searching for|checking|asking about|inquired about|look up)\b.{{0,28}}\b{_WORLD_NOUN_EN}\b)",
    re.I,
)
# Meta-summary phrasing that turns a one-off search into a fake profile trait ("有出行/订酒店的需求", "关注四星酒店").
_LOOKUP_META_FACT = re.compile(
    r"(?:有(?:出行|订酒店|查酒店|查机票|查天气|查股价|出行/订酒店)的需求|"
    r"(?:会问|问了|查询过).{0,16}(?:股价|价格|天气|新闻|酒店|机票|汇率)|"
    r"关注.{0,12}(?:新闻时事|四星.{0,8}酒店|酒店价格|股价动态))",
    re.I,
)
# Explicit personal commitment / confirmed booking / completed purchase that overrides transient-lookup filtering.
_CONFIRMED_BOOKING = re.compile(
    r"(?:已经订|已订|订好了|预订了|预约了|约好了|报名了|买了票|买了|花了\s*\d|机票已|酒店已|"
    r"予約した|予約済み|申し込んだ|買った|"
    r"\b(?:booked|reserved|confirmed|scheduled|bought|purchased|spent)\b)",
    re.I,
)
_COMMITTED_PLAN = re.compile(
    r"(?:已经订|已订|订好了|预订了|预约了|约好了|报名了|买了票|机票已|酒店已|买了|花了\s*\d|"
    r"要去|打算去|准备去|计划去|参加|面试|看牙|复诊|出差|搬家|考试|体检|过敏原|找.{0,6}(?:工作|兼职|实习|房子|租房)|"
    r"予約した|予約済み|申し込んだ|行く予定|参加する|面接|歯医者|出張|引っ越し|試験|"
    r"\b(?:booked|reserved|confirmed|scheduled|appointment|interview|dentist|exam|flight booked|moving to|job search)\b)",
    re.I,
)
# Unbooked hotel/flight search phrased as a near-term plan (e.g. "在找长滩的酒店，打算这两天入住").
_TRANSIENT_SEARCH_PLAN = re.compile(
    r"(?:(?:在找|正在找|在查|正在查).{0,24}(?:酒店|宾馆|民宿|机票|航班)|"
    r"(?:酒店|宾馆|民宿|机票|航班|航空券|ホテル).{0,16}(?:を探している|を調べている|的价格|多少钱)|"
    r"\b(?:looking for|checking|searching for)\b.{0,24}\b(?:hotel|hotels|flight|flights)\b)",
    re.I,
)
# Pure user-turn world lookup request speech-act (used when checking cited USER evidence lines).
_USER_WORLD_LOOKUP_ACT = re.compile(
    rf"(?:(?:帮我?查|帮我找|查一下|查一查|搜一下|看看|告诉我).{{0,24}}{_WORLD_NOUN_ZH}"
    rf"|{_WORLD_NOUN_JA}.{{0,10}}(?:調べて|探して|教えて|見て)"
    rf"|\b(?:check|look up|search|find|what's the|what is the)\b.{{0,24}}\b{_WORLD_NOUN_EN}\b)",
    re.I,
)
# General public calendar / holiday statements stored as user plans (e.g. "11月21日から23日までの三連休").
_PUBLIC_HOLIDAY_ONLY = re.compile(
    r"^[\d年月日号からまでの\-～~\s]*(?:三連休|連休|祝日|勤労感謝の日|法定节假日|国庆节|春节|元旦)(?:[（(][^）)]*[）)])?$"
)


def is_transient_lookup(text: str, *, kind: str = "near", user_lines: Iterable[str] = ()) -> bool:
    """True when ``text`` (or its cited USER speech acts) describes a one-off information lookup rather than a
    durable user fact, completed purchase, or committed personal plan.
    """
    t = T.normalize(text)
    if not t:
        return False
    ulines = [u for u in (user_lines or ()) if u and u.strip()]
    if kind == "near":
        if _PUBLIC_HOLIDAY_ONLY.match(text.strip()):
            return True
        if _TRANSIENT_SEARCH_PLAN.search(text) or _TRANSIENT_SEARCH_PLAN.search(t):
            if not _CONFIRMED_BOOKING.search(text):
                return True
        if _LOOKUP_ACTION.search(text) or _LOOKUP_ACTION.search(t):
            if not _COMMITTED_PLAN.search(text):
                return True
    else:
        if _LOOKUP_META_FACT.search(text) or _LOOKUP_META_FACT.search(t):
            return True
        if _LOOKUP_ACTION.search(text) or _LOOKUP_ACTION.search(t):
            if not _COMMITTED_PLAN.search(text):
                return True
    # Speech-act check on cited USER lines: if every cited USER line is a pure world lookup request with no
    # personal commitment / biographical self-claim, reject even if the consolidator paraphrased the verb away.
    if ulines and not _CONFIRMED_BOOKING.search(text):
        if all(_USER_WORLD_LOOKUP_ACT.search(u) and not _COMMITTED_PLAN.search(u) for u in ulines):
            return True
    return False


# Strip quoted titles before checking speculation hedges (so "《Maybe Tomorrow》" is never flagged).
_QUOTED_TITLE = re.compile(r"《[^》]{1,60}》|「[^」]{1,60}」|『[^』]{1,60}』|\"[^\"]{1,60}\"|“[^”]{1,60}”")

# Speculative / hedged inferences that the consolidator guessed rather than heard directly.
_SPECULATIVE = re.compile(
    r"(可能性がある|かもしれない|かも知れない|と思われる|と推測|本人は明言せず|明言していない|示唆|"
    r"可能是|可能住在|可能喜欢|可能会|大概是|似乎|好像是|疑似|推测|本人未明言|没有明确说明|不确定是否|还没确定|"
    r"（[^）]{0,8}[?？]）|\([^)]{0,8}\?\)|"
    r"\b(?:might be|might live|might move|may be|maybe|probably|possibly|presumably|not explicitly stated|uncertain)\b)",
    re.I,
)
# Explicit user-side hedging / undecided phrasing (catches cases where the LLM dropped the hedge in extraction).
_USER_UNDECIDED_HEDGE = re.compile(
    r"(?:可能(?:会|要|去|住|是|搬)|大概(?:会|要|是)|不确定|还没(?:定|确定|决定)|说不定|也许会|或许会|"
    r"かもしれない|かも知れない|未定|たぶん|"
    r"\b(?:might|maybe|probably|not sure yet|haven't decided)\b)",
    re.I,
)


_SPEC_CLAUSE_SPLIT = re.compile(
    r"[，,。；;！？!?\n]+|\b(?:and|but|however|though|although|yet|while)\b",
    re.I,
)
# Pure uncertainty/hedge words that carry no standalone topic of their own (B3: sentence-level scope).
_PURE_HEDGE_TERMS = frozenset({
    "might", "maybe", "probably", "possibly", "uncertain", "unsure", "sure", "yet",
    "decide", "decided", "decid", "haven", "not", "still", "thinking", "think",
    "可能", "大概", "不确定", "确定", "决定", "还没", "还没定", "说不定", "也许", "或许",
    "未定", "たぶん", "かも", "わから", "迷って",
})


def _is_pure_hedge_clause(clause: str) -> bool:
    """True when ``clause`` is an undecided/hedging preamble without its own independent factual content
    (e.g. '还没确定', 'I haven't decided', 'maybe'), so its uncertainty governs the entire sentence (B3)."""
    if not _USER_UNDECIDED_HEDGE.search(clause):
        return False
    rem = _USER_UNDECIDED_HEDGE.sub(" ", clause)
    rem_ct = T.content_terms(rem, en_stop=True)
    if not rem_ct:
        return True
    return all(t in _PURE_HEDGE_TERMS or len(t) <= 1 for t in rem_ct)


def is_speculative(text: str, *, user_lines: Iterable[str] = ()) -> bool:
    """True when the extracted note carries explicit hedging/speculation or drops uncertainty present in every
    relevant clause of the cited USER lines (ignoring quoted book/show titles like ``《Maybe Tomorrow》``).

    Clause-scoped ONLY when a hedge clause carries its own independent content (so ``"I own a bicycle, and I
    might buy a helmet."`` keeps ``"owns a bicycle"`` while rejecting ``"will buy a helmet"``), while pure
    undecided preambles (``"还没确定，下个月搬去大阪"``, ``"I haven't decided, but moving to Osaka"``) still
    govern the entire line (B3)."""
    stripped = _QUOTED_TITLE.sub("", text or "")
    if _SPECULATIVE.search(stripped):
        return True
    ulines = [u for u in (user_lines or ()) if u and u.strip()]
    if ulines:
        ct = T.content_terms(stripped, en_stop=True) or T.content_terms(stripped)
        rel_clauses: list[str] = []
        for u in ulines:
            u_clean = _QUOTED_TITLE.sub("", u)
            clauses = [cl.strip() for cl in _SPEC_CLAUSE_SPLIT.split(u_clean) if cl.strip()] or [u_clean]
            # B3: If ANY clause is a pure undecided/hedge preamble, treat the whole line as hedged!
            if any(_is_pure_hedge_clause(cl) for cl in clauses):
                rel_clauses.append(u_clean)
                continue
            if ct:
                matched = [cl for cl in clauses if ct & (T.content_terms(cl, en_stop=True) or T.content_terms(cl))]
                if matched:
                    rel_clauses.extend(matched)
            else:
                rel_clauses.append(u_clean)
        if not rel_clauses:
            rel_clauses = [_QUOTED_TITLE.sub("", u) for u in ulines]
        if rel_clauses and all(_USER_UNDECIDED_HEDGE.search(cl) for cl in rel_clauses):
            return True
    return False


# Control-plane preferences aimed at the ASSISTANT (reply language, politeness, tone).
# Deliberately excludes biographical facts like "工作要用英语开会" or "和父母用日语交流".
_LANG_ZH = r"(?:中文|汉语|普通话|日语|日文|英语|英文)"
_LANG_JA = r"(?:日本語|中国語|英語)"
_LANG_EN = r"(?:chinese|japanese|english|mandarin)"
_CONTROL_CONFLICT = re.compile(
    rf"(?:希望用{_LANG_ZH}(?:交流|聊天|对话|回复|回答|说话)|"
    rf"想用{_LANG_ZH}(?:聊天|交流|对话|说话|回复|回答)|"
    rf"(?:请|麻烦|改用|换成)(?:用|说)?{_LANG_ZH}(?:回复|回答|交流|聊天|说话|和我聊)?|"
    rf"以后(?:请|都)?(?:用|说){_LANG_ZH}(?:回复|回答|交流|聊天|和我聊|跟我聊)|"
    rf"用{_LANG_ZH}(?:回复|回答)(?:我)?|"
    rf"{_LANG_JA}で(?:話して|答えて|返信して|交流|会話したい|お願いします|お願い)|"
    rf"(?:不要用|别用|不用)(?:敬语|敬語)|タメ口で話して|敬語を使わないで|"
    rf"\b(?:please\s+)?(?:answer|reply|respond|speak|talk|chat|communicate)\s+in\s+{_LANG_EN}\b|"
    rf"\b(?:prefers?\s+to\s+(?:speak|talk|communicate|chat)|wants?\s+replies?)\s+in\s+{_LANG_EN}\b)",
    re.I,
)


def is_control_conflict(text: str, *, key: str | None = None, user_lines: Iterable[str] = ()) -> bool:
    """True when the extracted note encodes a session control setting (e.g. reply language) as a user fact."""
    if _CONTROL_CONFLICT.search(text or ""):
        return True
    ulines = [u for u in (user_lines or ()) if u and u.strip()]
    if ulines and re.search(rf"{_LANG_ZH}|{_LANG_JA}|\b{_LANG_EN}\b|敬语|敬語|タメ口", text or "", re.I):
        if all(_CONTROL_CONFLICT.search(u) for u in ulines):
            return True
    return False


# Question / second-person patterns indicating the user was asking/talking about the CHARACTER, not themselves.
_QUESTION_CUE = re.compile(
    r"[?？]|(吗|呢|么|啥|什么|谁|哪位|哪里|是不是|对不对|有没有)[。！!？?]?$|"
    r"(ですか|ますか|なの|かな|だろう|でしょうか|誰|だれ|何|なに|どこ)[。！!？?]?$|"
    r"^\s*(?:who|what|where|when|why|how|do you|are you|did you|have you|is your)\b",
    re.I,
)
_SECOND_PERSON = re.compile(
    r"(你|你的|您|您的|あなた|きみ|君|お前|そちら|\byou\b|\byour\b|\byourself\b)",
    re.I,
)
_FIRST_PERSON_SELF = re.compile(
    r"(我也|我自己|我也是|我喜欢|我讨厌|我叫|我是|我住|我家|我的|"
    r"私も|私は|わたしは|わたしも|わたくしは|僕は|僕も|俺は|俺も|"
    r"\bi\s+(?:also|too|am|'m|have|'ve|had|did|do|joined|started|went|take|took|practice|enjoy|like|love|live|prefer|want|play|read|eat|make|cook|bake|study|studied|learned)\b|"
    r"\bmy\s+(?:name|friend|hobby|hobbies|favorite|favourite|family|class|teacher)\b|\band\s+i\b)",
    re.I,
)
_SENTENCE_SPLIT = re.compile(r"[。！？!?；;\n]+")


def is_persona_leak(
    text: str,
    user_lines: Iterable[str],
    persona_entities: Iterable[str],
    *,
    character_names: Iterable[str] = (),
) -> bool:
    """True when an extracted 'user fact' echoes the character's own identity/relations/likes from a user turn
    that was asking about or addressing the character rather than stating a self-fact.

    Evaluated at clause/sentence level so ``"私も茶道が好き。あなたは？"`` and ``"I joined a tea ceremony class
    because Alice got me into it"`` keep the user's self-claim while ``"爱丽丝你喜欢茶道吗？"`` and
    ``"アリスはお茶漬けが好きなんだよね"`` (third-person name addressing of the character) are rejected.
    """
    ents = [T.normalize(e).strip() for e in (persona_entities or ()) if e and len(T.normalize(e).strip()) >= 2]
    cnames = [T.normalize(n).strip() for n in (character_names or ()) if n and len(T.normalize(n).strip()) >= 2]
    if not ents:
        return False
    nt = T.normalize(text)
    hit_ents = [e for e in ents if e in nt]
    if not hit_ents:
        return False
    ulines = [u for u in (user_lines or ()) if u and u.strip()]
    if not ulines:
        return False
    relevant_clauses: list[str] = []
    for u in ulines:
        for cl in _SENTENCE_SPLIT.split(u):
            cl = cl.strip()
            if cl and any(e in T.normalize(cl) for e in hit_ents):
                relevant_clauses.append(cl)
    if not relevant_clauses:
        relevant_clauses = ulines
    for cl in relevant_clauses:
        if _FIRST_PERSON_SELF.search(cl):
            return False
        cl_norm = T.normalize(cl)
        addressed_by_name = bool(cnames and any(cn in cl_norm for cn in cnames))
        if not (_QUESTION_CUE.search(cl) or _SECOND_PERSON.search(cl) or addressed_by_name):
            return False
    return True


# Explicit cross-persona confidentiality cues ("keep this secret from other personas" -> scope='persona').
_PRIVATE_SECRET_CUE = re.compile(
    r"(?:内緒|秘密(?:なんだけど|にして|だよ)|他の?(?:人|子)には言わないで|には言わないで|誰にも言わないで|"
    r"(?:请|帮我|务必|一定|记得)?保密|别外传|不要外传|别说出去|不要说出去|"
    r"(?:别|不要|千万别)(?:告诉|跟)(?:别人|其他人|谁|她|他|アリス|爱丽丝|小晴)|谁都别(?:说|告诉)|"
    r"只告诉你(?:一个人)?|偷偷告诉你|这是(?:我俩|我们俩)的秘密|"
    r"\b(?:don'?t tell (?:anyone|anybody|others|alice)|"
    r"(?:can you |please )?keep (?:this |a )?(?:secret|private|confidential)|"
    r"keep (?:this|it) (?:a )?(?:secret|private|confidential) (?:between|from|for)|"
    r"(?:just )?between (?:us|you and me)|only telling you|off the record)\b)",
    re.I,
)


def is_persona_private_secret(text: str) -> bool:
    """True when the user explicitly confides a secret meant only for the current persona."""
    return bool(_PRIVATE_SECRET_CUE.search(text or ""))


# Explicit remember / forget user-intent cues for voice tool gating.
_REMEMBER_INTENT = re.compile(
    r"(?:记住|帮我记|记一下|记下来|别忘了|不要忘|给我记|替我记|存一下|"
    r"覚えて|メモして|忘れないで|記録して|"
    r"\b(?:remember|note that|don't forget|save this|keep in mind)\b)",
    re.I,
)
_FORGET_INTENT = re.compile(
    r"(?:忘掉|忘了|忘记|别记|不要记|删掉|删除|清掉|清除|去掉|移除|取消了?|不算了|没这回事|作废|"
    r"忘れて|消して|削除|取り消|やめた|"
    r"\b(?:forget|delete|remove|erase|clear|drop|cancel|never mind)\b)",
    re.I,
)


def has_explicit_remember_intent(text: str) -> bool:
    return bool(_REMEMBER_INTENT.search(text or ""))


def has_explicit_forget_intent(text: str) -> bool:
    return bool(_FORGET_INTENT.search(text or ""))


def ground_checklist(parsed: dict[str, Any] | None, user_lines: Iterable[str]) -> dict[str, Any] | None:
    """Keep only checklist items whose name shares at least one term/char with the cited USER lines."""
    if not parsed or not isinstance(parsed.get("items"), list):
        return parsed
    ulines = [u for u in (user_lines or ()) if u and u.strip()]
    if not ulines:
        return parsed
    src_norm = " ".join(T.normalize(u) for u in ulines)
    src_terms: set[str] = set()
    for u in ulines:
        src_terms |= T.content_terms(u)
    kept = []
    for it in parsed["items"]:
        name = str(it.get("name") or "")
        nn = T.normalize(name)
        ct = T.content_terms(name)
        if (nn and nn in src_norm) or (ct and (ct & src_terms)):
            kept.append(it)
    if not kept:
        return None
    return {"title": parsed.get("title", ""), "items": kept}


# ------------------------------------------------------------------ 2. Bi-temporal calendar reference

_WD_ZH = "一二三四五六日"
_WD_JA = "月火水木金土日"
_WD_EN = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def calendar_reference(session_day: date, today: date | None = None, *, lang: str = "multi") -> str:
    """A compact 3-week date-to-weekday reference anchored on ``session_day`` (Mon..Sun of prev/this/next week).

    Given to the consolidation model as reference data so it resolves "next Saturday" / "来週の金曜" accurately
    without fragile post-hoc regex date overwriting. When ``lang='en'`` emits pure English (zero CJK leakage)."""
    monday = session_day - timedelta(days=session_day.weekday())
    lines = ["## Calendar reference (anchor: session date)"]
    if lang == "en":
        labels = ((-1, "Last week"), (0, "This week"), (1, "Next week"))
    elif lang == "ja":
        labels = ((-1, "Last week / 先週"), (0, "This week / 今週"), (1, "Next week / 来週"))
    elif lang == "zh":
        labels = ((-1, "Last week / 上周"), (0, "This week / 这周"), (1, "Next week / 下周"))
    else:
        labels = ((-1, "Last week / 上周 / 先週"), (0, "This week / 这周 / 今週"), (1, "Next week / 下周 / 来週"))
    for wk, title in labels:
        start = monday + timedelta(weeks=wk)
        cells = []
        for off in range(7):
            d = start + timedelta(days=off)
            mark = "*" if d == session_day else ""
            if lang == "en":
                cells.append(f"{_WD_EN[off]}={d.isoformat()}{mark}")
            elif lang == "ja":
                cells.append(f"{_WD_EN[off]}/{_WD_JA[off]}={d.isoformat()}{mark}")
            elif lang == "zh":
                cells.append(f"{_WD_EN[off]}/周{_WD_ZH[off]}={d.isoformat()}{mark}")
            else:
                cells.append(f"{_WD_EN[off]}/周{_WD_ZH[off]}/{_WD_JA[off]}={d.isoformat()}{mark}")
        lines.append(f"- {title}: " + ", ".join(cells))
    if today is not None and today != session_day:
        lines.append(f"- Today: {today.isoformat()} ({_WD_EN[today.weekday()]})")
    return "\n".join(lines)


# Deterministic trilingual cue router for unlocking firewalled assistant-advice recall (v2.3/v3.0, B7/R10-hardened).
# Strictly matches PAST-TENSE / PRIOR-SESSION recall framing so present-tense user requests like
# "Can you recommend a dinner recipe?", "你推荐一家餐厅吧", or "おすすめある？" NEVER unlock old assistant turns!
_ASSISTANT_RECALL_CUE = re.compile(
    r"(?:"
    r"\b(?:(?:did|have|had)\s+you\s+(?:\w+\s+)?(?:recommend|suggest|mention|say|tell|give|share|advise|propose|"
    r"list|offer|explain|write|send|provide|help|pick|choose|name|bring\s+up|talk\s+about|point)|"
    r"you\s+(?:previously\s+|earlier\s+|once\s+|also\s+)?(?:recommended|suggested|mentioned|said|told|gave|shared|"
    r"advised|proposed|listed|offered|explained|wrote|sent|provided|helped|picked|chose|named|brought\s+up|"
    r"talked\s+about|pointed)|"
    r"your\s+(?:previous\s+|earlier\s+|last\s+)?(?:recommendations?|suggestions?|advice|tips?|list|recipe|recipes|"
    r"plan|ideas?|previous|earlier|last)|"
    r"(?:in\s+)?our\s+(?:previous|earlier|last)\s+(?:conversation|chat|discussion|session)|"
    r"we\s+(?:discussed|talked\s+about|went\s+over|chatted\s+about)|"
    r"can\s+you\s+remind\s+me|remind\s+me\s+(?:of|about|what)|"
    r"earlier\s+(?:conversation|chat|discussion)|"
    r"previous\s+(?:conversation|chat|discussion|response|answer|reply))\b"
    r"|(?:你(?:之前|上次|先前|刚才|前面|不是)(?:说过|说的|提到|提过|推荐过?|推荐的|建议过?|建议的|告诉过|给过|给我的|讲过|列过|介绍过|写过|发过|教过?|教我的)|"
    r"(?:上次|之前|先前|刚才)你(?:说的|推荐的|建议的|教我的|给我的|提到的|讲的|聊的)|"
    r"你(?:说过|提过|推荐过|建议过|告诉过|给过|讲过|列过|介绍过|写过|发过|教过)|"
    r"你(?:之前|上次)的(?:推荐|建议|清单|方法|方案|食谱|攻略)|我们(?:之前|上次)(?:聊过|讨论过))"
    r"|(?:(?:この前|先週|前回|以前|さっき|こないだ|あのとき|あの時|前|前に).{0,10}"
    r"(?:言ってた|言っていた|教えてくれた|教えてもらった|おすすめしてくれた|おすすめしてもらった|勧めてくれた|すすめてくれた|提案してくれた|紹介してくれた|話した))"
    r")",
    re.I,
)

# N7: Multi-character CJK cues only so single chars like 前/後/先/后 never match 名前!
_TEMPORAL_QUERY_CUE = re.compile(
    r"(?:\b(?:when|date|day|week|month|year|before|after|first|last|earlier|later|recent|ago|"
    r"how\s+long|how\s+many\s+(?:days|weeks|months|years)|timeline|order|chronolog\w*|schedule)\b|"
    r"什么时候|哪天|哪一天|几号|几月|多久|之前|之后|以前|以后|先前|后来|时间|日期|"
    r"いつ|何日|何月|どれくらい|以前|以後|前に|後に|スケジュール)",
    re.I,
)

# v3.0 deterministic trilingual query-intent router (<0.15 ms, zero LLM).
_PREF_ADVICE_CUE = re.compile(
    r"(?:\b(?:any\s+(?:\w+\s+){0,2}(?:tips|ideas|suggestions|recommendations|advice)|what\s+(?:should|could|can)\s+i|"
    r"what\s+do\s+you\s+(?:think|recommend|suggest)|tips\s+on|ideas\s+for|should\s+i\s+(?:buy|get|try|make|bake|choose|wait)|"
    r"help\s+me\s+(?:decide|choose|pick|plan)|recommend\s+(?:a|an|some|me)|suggest\s+(?:a|an|some|me)|"
    r"looking\s+for\s+(?:ideas|suggestions|recommendations)|what\s+to\s+(?:bake|cook|make|read|watch|wear|buy|bring))\b|"
    r"(?:做点什么好|买什么好|有什么建议|给我推荐|推荐一下|你觉得.*(?:好不好|买不买|要不要|选哪个)|帮我选|帮我挑|什么比较合适)|"
    r"(?:おすすめ|何を作ろう|何がいいかな|アドバイス|どれがいい|提案して))",
    re.I,
)

# v4.1 A6 (N4 fix): Case-sensitive dual-proper-noun clause compiled WITHOUT re.I so "coffee or tea" never triggers!
_DUAL_PROPER_RE = re.compile(r"\b[A-Z][a-z]{2,}\s+(?:and|or|with|vs\.?|versus)\s+[A-Z][a-z]{2,}\b")
_SINGULAR_S_WORDS = frozenset({"is", "was", "does", "has", "this", "his", "address", "class", "status", "business", "dress", "glass", "grass", "news", "series", "species", "lens", "campus", "focus", "basis", "thesis", "crisis", "axis", "process", "progress", "success", "access", "stress"})
_WH_PLURAL_RE = re.compile(r"\b(?:what|which)\s+(?:[a-z]+(?:-[a-z]+)?\s+){0,2}([a-z]{3,}s)\b", re.I)
_STRUCTURAL_LIST_CORE_RE = re.compile(
    r"(?:\bhow\s+many\b"
    r"|\bwhere\s+(?:has|have|did)\b"
    r"|\b(?:all|every|both|list)\b"
    r"|(?:哪些|一共|多少|都(?:去过|做过|买过|看过|吃过|玩过)|共同|全部|いくつ|どれくらい|共通))",
    re.I,
)
_WHAT_HAS_DONE_RE = re.compile(r"\bwhat\s+(?:has|have)\s+[A-Z][a-z]+\s+[a-z]+(?:ed|en|ought|ade|one|un|aid|ept|ent)\b")


def is_structural_list_or_complex(query: str) -> bool:
    """True when query syntax signals a list, count, multi-location, or dual-entity question (v4.1 A6 / N4)."""
    q = (query or "").strip()
    if not q:
        return False
    if _DUAL_PROPER_RE.search(q) or _STRUCTURAL_LIST_CORE_RE.search(q) or _WHAT_HAS_DONE_RE.search(q):
        return True
    m = _WH_PLURAL_RE.search(q)
    if m and m.group(1).lower() not in _SINGULAR_S_WORDS:
        return True
    return False
_MULTI_LIST_CUE = re.compile(
    r"(?:\b(?:what\s+(?:activities|hobbies|interests|books|movies|places|events|games|foods|sports|things|items|goals|pets|music|songs|shows|projects|classes|trips)|"
    r"which\s+(?:activities|hobbies|places|books|movies|events|things|items)|"
    r"what\s+(?:has|have)\s+\w+\s+(?:done|visited|attended|bought|made|collected|played|joined|tried|shared|talked|both)|"
    r"both\b.*\b(?:enjoy|like|love|share|have|do|play|visit|interested)|"
    r"in\s+common|share\s+(?:in\s+common|any|the\s+same)|"
    r"how\s+many\s+(?:times|trips|books|pets|kids|children|jobs|events|items|places)|"
    r"list\s+(?:all|the)|all\s+the)\b|"
    r"(?:都有哪些|有哪些|共同(?:点|爱好|兴趣)|一共(?:几次|多少个)|都(?:去过|做过|买过|看过))|"
    r"(?:共通の|全部で何|どんな.*(?:した|行った|見た)))",
    re.I,
)
_INFER_OPEN_CUE = re.compile(
    r"(?:\b(?:would\s+\w+\s+(?:likely|probably|enjoy|prefer|like|consider|be\s+interested|support|agree)|"
    r"what\s+(?:kind|type)\s+of\s+(?:music|career|gift|movie|book|place|activity)\s+would|"
    r"how\s+would\s+\w+\s+(?:feel|react|respond)|"
    r"is\s+\w+\s+(?:likely\s+to|more\s+likely\s+to|inclined\s+to))\b|"
    r"(?:可能会喜欢|大概会选|更倾向于|可能会怎么反应)|"
    r"(?:気に入りそう|どう反応しそう|どちらを選びそう))",
    re.I,
)


def classify_query_intent(query: str) -> str:
    """Deterministic trilingual query-intent classifier for v3.0 budgeted slate construction (<0.15 ms).

    Returns one of: ``assistant_recall``, ``temporal``, ``pref_advice``, ``multi_list``, ``infer_open``, ``fact_detail``.
    """
    q = (query or "").strip()
    if not q:
        return "fact_detail"
    if has_assistant_recall_cue(q):
        return "assistant_recall"
    if _PREF_ADVICE_CUE.search(q):
        return "pref_advice"
    if _INFER_OPEN_CUE.search(q):
        return "infer_open"
    if _MULTI_LIST_CUE.search(q):
        return "multi_list"
    if has_temporal_cue(q):
        return "temporal"
    return "fact_detail"


def has_assistant_recall_cue(query: str) -> bool:
    """True when the query explicitly asks about prior assistant recommendations, explanations, or shared discussions."""
    return bool(_ASSISTANT_RECALL_CUE.search(query or ""))


def has_temporal_cue(query: str) -> bool:
    """True when the query asks about timing, dates, durations, or chronological order."""
    return bool(_TEMPORAL_QUERY_CUE.search(query or ""))


# ------------------------------------------------------------------ 3. Adaptive retrieval gate (MemTrapBench defense)

# Explicit memory / personal-history / self-reference / anaphoric cues that SHOULD trigger memory retrieval.
_MEMORY_CUE = re.compile(
    r"(上次|之前|以前|前几天|上回|那次|那天|那件事|那家|那个|那本|那部|那首|那位|刚才|来着|记得|还记|忘了吗|忘记|说过|提到|告诉过|"
    r"叫什么|多少钱来着|几点来着|在哪来着|谁来着|"
    r"我叫|我的|我家|我住|我养|我的猫|我的狗|"
    r"我妹妹|我弟弟|我哥哥|我姐姐|我女朋友|我男朋友|我老婆|我老公|清单|待办|计划|安排|行程|预约|"
    r"この前|前回|以前|前に|あの店|あの本|あの件|覚えて|忘れた|話した|言った|だっけ|なんだっけ|わたしの|私の|僕の|俺の|うちの|予定|スケジュール|リスト|"
    r"\b(?:remember|last time|earlier|before|previously|my |mine|i told you|what did i|what was|that hotel|that restaurant|checklist|schedule|plan)\b)",
    re.I,
)
# Fresh real-time world lookups where injecting past unrelated memories causes MemTrapBench Reasoning Fixation.
_FRESH_WORLD_LOOKUP = re.compile(
    r"(帮我?查|查一下|查一查|搜一下|搜索|看看.{0,12}(天气|股价|价格|新闻|酒店|机票|航班|汇率|门票|营业时间)|"
    r"(今天|明天|现在|最新|这周).{0,10}(天气|下雨|降雨|气温|温度|股价|新闻|汇率|热搜|比分)|"
    r"(天気|株価|ニュース|ホテル|航空券|営業時間|為替|降水確率).{0,8}(調べ|教えて|見て|は[?？]?$)|"
    r"(の天気|天気はどう|雨が降)|"
    r"\b(?:search|look up|check the|what is the|what's the)\b.{0,24}"
    r"\b(?:weather|rain|stock|price|news|hotel|flight|exchange rate|score)\b|"
    r"\b(?:weather in|rain today|stock price of)\b)",
    re.I,
)
# Ultra-short greetings / acknowledgements / backchannels that need no memory search.
_TRIVIAL_TURN = re.compile(
    r"^[\s。，、！？!?.,~～…]*(?:你好|您好|嗨|哈喽|早|早上好|早安|晚上好|晚安|嗯|嗯嗯|哦|哦哦|好|好的|行|可以|对|对的|是的|"
    r"谢谢|谢谢你|拜拜|再见|没事|没关系|嘿嘿|哈哈|呵呵|"
    r"こんにちは|こんばんは|おはよう|おはようございます|うん|はい|ええ|そう|なるほど|へえ|ありがとう|おやすみ|またね|"
    r"hi|hello|hey|ok|okay|yes|yeah|yep|no|nope|thanks|thank you|bye|good night|good morning)"
    r"[\s。，、！？!?.,~～…]*$",
    re.I,
)


def should_auto_retrieve(query_text: str) -> bool:
    """Adaptive per-turn retrieval gate (MemTrapBench defense).

    Returns False for trivial greetings/backchannels and pure fresh world-lookup requests that contain no
    memory/personal-history cue, preventing stale memories from hijacking current intent.
    Note: the model still retains the explicit ``memory_search`` tool on every turn.
    """
    q = (query_text or "").strip()
    if not q or len(q) <= 1:
        return False
    if _MEMORY_CUE.search(q):
        return True
    if _TRIVIAL_TURN.match(q):
        return False
    if _FRESH_WORLD_LOOKUP.search(q):
        return False
    return True


# ------------------------------------------------------------------ 4. Structured checklist / plan arithmetic

def parse_checklist(raw: Any) -> dict[str, Any] | None:
    """Validate and normalize a structured checklist payload:
    ``{"title": str, "items": [{"name": str, "qty": float|int|None, "unit": str, "done_qty": float|int, "status": str}]}``.
    Remaining quantity is always computed deterministically by code, never trusted from the model.
    """
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw, dict):
        return None
    items_in = raw.get("items")
    if not isinstance(items_in, list) or not items_in:
        return None
    norm_items: list[dict[str, Any]] = []
    for it in items_in:
        if not isinstance(it, dict):
            continue
        name = T.clean(str(it.get("name") or ""), 80)
        if not name:
            continue
        qty = _num(it.get("qty"))
        done_qty = _num(it.get("done_qty")) or 0
        if qty is not None and done_qty < 0:
            done_qty = 0
        unit = T.clean(str(it.get("unit") or ""), 16)
        status = str(it.get("status") or "open").strip().lower()
        if status not in ("open", "partial", "done", "cancelled"):
            status = "open"
        remaining: int | float | None = None
        if status == "cancelled":
            remaining = 0
        elif status == "done":
            remaining = 0
            if qty is not None and done_qty < qty:
                done_qty = qty
        elif qty is not None:
            rem = max(0.0, float(qty) - float(done_qty))
            remaining = int(rem) if rem.is_integer() else round(rem, 3)
            if remaining == 0 and qty > 0:
                status = "done"
            elif done_qty > 0 and remaining > 0:
                status = "partial"
        norm_items.append({
            "name": name,
            "qty": qty,
            "unit": unit,
            "done_qty": done_qty,
            "remaining": remaining,
            "status": status,
        })
    if not norm_items:
        return None
    title = T.clean(str(raw.get("title") or ""), 80)
    return {"title": title, "items": norm_items}


def _num(v: Any) -> int | float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if f < 0 or f != f:
        return None
    return int(f) if f.is_integer() else round(f, 3)


def format_checklist(checklist: dict[str, Any], lang: str = "zh") -> str:
    """Compact spoken-friendly rendering of a structured checklist with code-computed remaining quantities."""
    parsed = parse_checklist(checklist)
    if not parsed:
        return ""
    parts: list[str] = []
    for it in parsed["items"]:
        st = it["status"]
        unit = it["unit"]
        if st == "cancelled":
            tag = "已取消" if lang == "zh" else ("中止" if lang == "ja" else "cancelled")
            parts.append(f"{it['name']}({tag})")
        elif st == "done":
            tag = "已完成" if lang == "zh" else ("完了" if lang == "ja" else "done")
            parts.append(f"{it['name']}({tag})")
        elif it["qty"] is not None:
            if it["done_qty"] > 0:
                if lang == "zh":
                    parts.append(f"{it['name']} 还剩{it['remaining']}{unit}(原{it['qty']}{unit})")
                elif lang == "ja":
                    parts.append(f"{it['name']} 残り{it['remaining']}{unit}(元{it['qty']}{unit})")
                else:
                    parts.append(f"{it['name']} {it['remaining']}{unit} left (of {it['qty']}{unit})")
            else:
                parts.append(f"{it['name']} {it['qty']}{unit}")
        else:
            parts.append(it["name"])
    sep = ", " if lang == "en" else "、"
    head = f"{parsed['title']}: " if parsed["title"] and lang == "en" else (f"{parsed['title']}：" if parsed["title"] else "")
    return head + sep.join(parts)
