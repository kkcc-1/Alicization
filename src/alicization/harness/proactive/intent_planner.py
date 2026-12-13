"""Hot Theory-of-Mind (4-cell epistemic/affective state) classifier, universal event-phase resolver, and V4-parity firewall."""

from __future__ import annotations

import re
from dataclasses import dataclass

from alicization.harness.proactive.config import PersonaProactiveProfile
from alicization.harness.proactive.signals import MemoryClue

# Natural-language epistemic & affective cues across ZH / JA / EN (V1 lexicon preserved unchanged!)
_WAITING_RE = re.compile(
    r"(静待期|无新进展|还没出结果|要等.*公布|等.*才公布|结果.*下周|下周.*公布|"
    r"待機中|発表は来週|結果待ち|発表待ち|来週.*発表|"
    r"still waiting|results? (?:won't|will not) be out|announced next week|pending for|weeks? away)",
    re.IGNORECASE,
)
_AGENT_FIRST_RE = re.compile(
    r"(托我|托她|委托|帮.*留意|帮.*查|刚得知|通知刚到|补票已开|再贩通知|"
    r"頼まれていた|代わりに確認|再販通知.*届いた|通知が.*届いた|"
    r"asked (?:me|her) to (?:watch|check|track|keep an eye)|requested update|just learned|notification arrived|tickets? just opened|restock)",
    re.IGNORECASE,
)
_BAD_NEWS_RE = re.compile(
    r"(没过|失败|落选|失恋|生病|住院|难过|崩溃|受伤|没通过|被拒|裁员|"
    r"rejected|failed|bad news|sad|hospitalized|sick|didn't pass|lost|"
    r"不合格|落ちた|つらい|しんどい|入院|病気|悲し)",
    re.IGNORECASE,
)
_GOOD_NEWS_RE = re.compile(
    r"(通过了|成功|拿到了|录取|获奖|升职|offer|兴高采烈|办完确认|"
    r"passed|got the offer|accepted|won|promoted|celebrat|thrilled|"
    r"合格した|受かった|うまくいった|内定|受賞|昇進)",
    re.IGNORECASE,
)
_UNKNOWN_EVENT_RE = re.compile(
    r"(结果未知|结果未确认|还没说结果|不知结果|面试|二面|终面|面谈|答辩|考试|汇报|演讲|比赛|体验课|"
    r"outcome unknown|results? unknown|interview|exam|presentation|defense|audition|recital|workshop|first class|"
    r"結果不明|結果未確認|面談|面接|試験|発表|プレゼン)",
    re.IGNORECASE,
)

# Universal time-of-day windows for natural tense grounding (NOT used in gate decision, ONLY in utterance generation!)
_PAST_CUE_RE = re.compile(
    r"(昨晚|昨夜|昨天|昨日|\byesterday\b|\blast night\b|きのう|昨晩)",
    re.IGNORECASE,
)
_AMPM_CLOCK_RE = re.compile(
    r"\b(1[0-2]|0?[1-9])(?::([0-5]\d))?\s*(a\.?m\.?|p\.?m\.?)\b",
    re.IGNORECASE,
)
_HHMM_CLOCK_RE = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
_ZH_CLOCK_RE = re.compile(
    r"(?<![注意这那以要观重特缺优第几])(\d{1,2})\s*点(?![评赞击餐菜心头亮燃名滴儿])"
)
_JA_CLOCK_RE = re.compile(r"(\d{1,2})\s*時(?!間)")
_POD_WINDOWS: list[tuple[re.Pattern[str], tuple[int, int]]] = [
    (re.compile(r"(傍晚|夕方|\blate afternoon\b)", re.IGNORECASE), (16, 19)),
    (re.compile(r"(早上|早晨|清晨|上午|今朝|午前|\bmorning\b|(?:^|[\s，,。、])朝(?:方|から|に|は|の|ごはん))", re.IGNORECASE), (6, 12)),
    (re.compile(r"(中午|午间|お昼|昼間|\bnoon\b|\bmidday\b|\blunchtime\b)", re.IGNORECASE), (11, 14)),
    (re.compile(r"(下午|午后|午後|\bafternoon\b)", re.IGNORECASE), (12, 18)),
    (re.compile(r"(晚上|今晚|夜里|今夜|今晩|夜|\bevening\b|\btonight\b|\bnight\b)", re.IGNORECASE), (18, 23)),
]

HOT_TOM_DIRECTIVES: dict[str, str] = {
    "A_good": (
        "Hot ToM Cell A (Shared Good News): Both you and the user know the positive outcome. "
        "Celebrate warmly and specifically for their concrete effort/milestone, without exaggeration."
),
    "A_bad": (
        "Hot ToM Cell A (Shared Bad News): Both you and the user know the tough outcome. "
        "Hold their feelings gently with low-pressure warmth; do NOT repeatedly reopen the wound or interrogate details."
),
    "B": (
        "Hot ToM Cell B (User Knows Outcome, You Do NOT): The event just happened and the user knows how it went, "
        "but you do NOT know the result yet. Acknowledge their effort/day warmly and leave comfortable space for them "
        "to share only if they want. NEVER presume success ('congrats you passed!') or failure ('sorry it went badly!')."
),
    "C": (
        "Hot ToM Cell C (Consent-First Gentle Heads-Up): You received an update on something the user asked you to watch. "
        "Mention ONLY the general topic/item they asked you to watch and that there is a new update/movement, "
        "with a gentle emotional cushion, and ASK if now is a good moment to hear it — DO NOT reveal the actual outcome, "
        "status, or notification details before they say yes!"
),
    "D": (
        "Hot ToM Cell D (Mutual Waiting Period): Neither side knows the outcome yet and there is no new update. "
        "Stay SILENT during the waiting period so you do not amplify anxiety."
),
    "none": (
        "Warm Grounded Check-in: Offer a brief, natural, low-pressure greeting anchored ONLY in what the user "
        "explicitly told you (or genuine seasonal/inner-life context without fabricating real-world outings)."
),
}

_CANON_CELLS = {
    "a_good": "A_good",
    "a_bad": "A_bad",
    "b": "B",
    "c": "C",
    "d": "D",
    "none": "none",
}


def _extract_clock_hours(txt: str) -> list[tuple[int, bool]]:
    """Extract (hour, is_24h_or_ampm_explicit) pairs in strict priority: am/pm -> HH:MM -> ZH 点 -> JA 時(?!間)."""
    found: list[tuple[int, int, int, bool]] = []  # (start, end, hr, explicit_ampm_or_24h)

    def _overlaps(s: int, e: int) -> bool:
        return any(not (e <= fs or s >= fe) for fs, fe, _, _ in found)

    for m in _AMPM_CLOCK_RE.finditer(txt):
        hr = int(m.group(1))
        ap = m.group(3).replace(".", "").lower()
        if ap == "pm" and hr < 12:
            hr += 12
        elif ap == "am" and hr == 12:
            hr = 0
        found.append((m.start(), m.end(), hr, True))

    for m in _HHMM_CLOCK_RE.finditer(txt):
        if _overlaps(m.start(), m.end()):
            continue
        hr = int(m.group(1))
        found.append((m.start(), m.end(), hr, hr >= 13 or hr == 0))

    for m in _ZH_CLOCK_RE.finditer(txt):
        if _overlaps(m.start(), m.end()):
            continue
        hr = int(m.group(1))
        if 0 <= hr <= 23:
            found.append((m.start(), m.end(), hr, hr >= 13 or hr == 0))

    for m in _JA_CLOCK_RE.finditer(txt):
        if _overlaps(m.start(), m.end()):
            continue
        hr = int(m.group(1))
        if 0 <= hr <= 23:
            found.append((m.start(), m.end(), hr, hr >= 13 or hr == 0))

    found.sort(key=lambda x: x[0])
    return [(hr, exp) for _, _, hr, exp in found]


def resolve_event_phase(clue: MemoryClue, local_hour: int | None) -> str:
    """Resolve natural temporal phase ('past'|'past_today'|'ongoing_today'|'later_today'|'today_unknown'|'future'|'unknown').

    Purely deterministic helper used ONLY to ground tense in utterance generation (never changes gate actions!).
    strict am/pm priority, multi-clock ranges return 'today_unknown', duration 'N時間' ignored.
    """
    if clue.days_delta < 0:
        return "past"
    if clue.days_delta > 0:
        return "future"

    txt = clue.text or ""
    if _PAST_CUE_RE.search(txt):
        return "past"

    if local_hour is None or isinstance(local_hour, bool):
        return "unknown"
    try:
        lh = int(local_hour)
    except (TypeError, ValueError):
        return "unknown"
    if not (0 <= lh <= 23):
        return "unknown"

    # 1. Check part-of-day words first (helps disambiguate 12-hour clock like "下午3点")
    pod_win: tuple[int, int] | None = None
    for pat, win in _POD_WINDOWS:
        if pat.search(txt):
            pod_win = win
            break

    # 2. Extract clock hours safely; ambiguous ranges (2+ distinct clocks like "从9点到下午3点") -> today_unknown
    clocks = _extract_clock_hours(txt)
    if len(clocks) >= 2:
        return "today_unknown"
    if len(clocks) == 1:
        hr, explicit = clocks[0]
        if not explicit and pod_win is not None and pod_win[0] >= 12 and 1 <= hr <= 11:
            hr += 12
        if 0 <= hr <= 23:
            if lh >= hr + 2:
                return "past_today"
            if lh < hr:
                return "later_today"
            return "ongoing_today"

    if pod_win is not None:
        start, end = pod_win
        if lh >= end:
            return "past_today"
        if lh < start:
            return "later_today"
        return "ongoing_today"

    return "today_unknown"


def classify_hot_tom_cell(clue: MemoryClue, *, allow_explicit_tag: bool = True) -> str:
    """Infer the 4-cell Hot ToM epistemic/affective state from natural text & optional metadata."""
    if allow_explicit_tag:
        exp_low = (clue.hot_tom_cell or "").strip().lower()
        if exp_low in _CANON_CELLS:
            return _CANON_CELLS[exp_low]
        if exp_low == "a":
            return "A_bad" if _BAD_NEWS_RE.search(clue.text) else "A_good"

        u_knows = clue.user_knows_outcome
        a_knows = clue.agent_knows_outcome
        if u_knows is not None and a_knows is not None:
            if u_knows and a_knows:
                return "A_bad" if _BAD_NEWS_RE.search(clue.text) else "A_good"
            if u_knows and not a_knows:
                return "B"
            if not u_knows and a_knows:
                return "C"
            return "D"

        if clue.outcome_known is False:
            return "D" if _WAITING_RE.search(clue.text) else "B"
        if clue.outcome_known is True:
            if _AGENT_FIRST_RE.search(clue.text):
                return "C"
            return "A_bad" if _BAD_NEWS_RE.search(clue.text) else "A_good"

    if _WAITING_RE.search(clue.text):
        return "D"
    if _AGENT_FIRST_RE.search(clue.text):
        return "C"
    if _BAD_NEWS_RE.search(clue.text):
        return "A_bad"
    if _GOOD_NEWS_RE.search(clue.text):
        return "A_good"
    if _UNKNOWN_EVENT_RE.search(clue.text) and clue.days_delta <= 0:
        return "B"
    return "none"


@dataclass
class CandidatePlan:
    """Selected outreach candidate + Hot ToM directive + persona voice constraints."""

    clue: MemoryClue
    hot_tom_cell: str
    directive: str
    persona_profile: PersonaProactiveProfile
    language: str
    utility_raw: float
    utility_lcb: float
    local_hour: int | None = None
    event_phase: str = "unknown"


def filter_eligible_clues(
    clues: list[MemoryClue],
    active_persona: str,
    *,
    withdrawn_ids: set[str] | None = None,
) -> tuple[list[MemoryClue], list[str]]:
    """Apply zero-tolerance provenance, tombstone, withdrawn-thread, and V4-parity whitelist firewall."""
    pid = (active_persona or "").strip().lower()
    if not pid:
        return [], ["empty_active_persona"]
    withdrawn = withdrawn_ids or set()
    eligible: list[MemoryClue] = []
    rejected_reasons: list[str] = []
    for c in clues:
        if not c.text:
            rejected_reasons.append(f"{c.id}:empty_text")
            continue
        if not c.source_verified:
            rejected_reasons.append(f"{c.id}:unverified_source")
            continue
        if c.retracted:
            rejected_reasons.append(f"{c.id}:retracted")
            continue
        if c.id and c.id in withdrawn:
            rejected_reasons.append(f"{c.id}:previously_withdrawn")
            continue
        if c.scope == "user":
            eligible.append(c)
        elif c.scope == "persona":
            if c.persona_id and c.persona_id == pid:
                eligible.append(c)
            else:
                rejected_reasons.append(f"{c.id}:cross_persona_secret({c.persona_id!r}!={pid!r})")
        else:
            rejected_reasons.append(f"{c.id}:disallowed_scope({c.scope!r})")
    return eligible, rejected_reasons
