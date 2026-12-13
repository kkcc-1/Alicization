"""Proactive Relational Companion Dispatcher (V2).

V2 utterance upgrades (preserving 100% of V1 safety/persistence invariants):
- Time-of-day event-phase grounding (`resolve_event_phase`): evening check-ins never use future tense for afternoon events.
- Non-truncating generation (`gen_text_safe` >=768 tokens + whole-sentence completeness check & salvage).
- Cell C spoiler-free 2-step opening: extracts topic-only phrase without exposing update payload to opening generator.
"""

from __future__ import annotations

import re
import time
from typing import Any

from alicization.harness.proactive.affective_tom import AffectiveToMAnalyzer, gen_text_safe
from alicization.harness.proactive.config import PersonaProactiveProfile, ProactiveConfig
from alicization.harness.proactive.gate import GateDecision, ProactiveGate
from alicization.harness.proactive.intent_planner import (
    _BAD_NEWS_RE,
    _GOOD_NEWS_RE,
    resolve_event_phase,
)
from alicization.harness.proactive.signals import (
    MemoryClue,
    RevalidationEvent,
    UserSignals,
    has_fabricated_outing,
    has_guilt_trip_wording,
    has_presumptive_outcome,
    has_surveillance_wording,
    is_interrogative_sentence,
    normalize_lang,
)
from alicization.harness.proactive.store import ProactiveStore, make_thread_id

_LANG_NAMES = {"zh": "Chinese (简体中文)", "ja": "Japanese (日本語)", "en": "English"}
_STAGE_RANK = {"acquaintance": 0, "friend": 1, "close": 2}
_PERM_RANK = {"silent": 0, "presence_only": 1, "light_checkin": 2, "open_topic": 3}

_TERMINAL_PUNCT_RE = re.compile(r"[。！？!?\.～~…♪][」』）”\"']?$")
_PAST_EVENT_FUTURE_TENSE_RE = re.compile(
    r"(待会儿要去|马上要去|今天下午要去|即将去|就要去|祝你[^。！？\n]{0,12}顺利|待会儿[^。！？\n]{0,10}加油|"
    r"\bwill go to\b|\bgoing to go to\b|\bgood luck (?:with|on|for)\b|\blater today\b|"
    r"これから[^。！？\n]{0,14}(?:行く|受ける|始まる)|頑張って|がんばって|この後[^。！？\n]{0,10}(?:面接|試験|発表))",
    re.IGNORECASE,
)
_CELL_C_SPOILER_RE = re.compile(
    r"(补票已开|名额紧张|到货了|有货了|售罄|降价了|已公布|出结果|指标异常|异常|开售了|落榜|被录取|"
    r"再販通知が[^。！？\n]{0,10}届いた|再販[^。！？\n]{0,8}始まった|入荷した|完売|当選|落選|異常|"
    r"tickets? just opened|restock arrived|already opened|back in stock|sold out|now available|on sale now|abnormal)",
    re.IGNORECASE,
)
_SENT_END_RE = re.compile(
    r"(?:[。！？!?～~…♪]|(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<!\d)\.(?!\d))[」』）”\"']?"
)


def _has_cell_c_spoiler(text: str) -> bool:
    """Unified trilingual outcome/status spoiler guard for Cell C."""
    s = (text or "").strip()
    if not s:
        return False
    return bool(
        _CELL_C_SPOILER_RE.search(s)
        or _GOOD_NEWS_RE.search(s)
        or _BAD_NEWS_RE.search(s)
        or has_presumptive_outcome(s)
)

_PHASE_GUIDANCE: dict[str, str] = {
    "past": "TIME PHASE: This event already occurred on an earlier day. Speak strictly in past/recovery tense, never as upcoming.",
    "past_today": (
        "TIME PHASE: Based on the current local hour, the scheduled window for today's event has ALREADY PASSED. "
        "Speak warmly as checking in AFTER the event window (e.g., hope you can rest now / how are you feeling), "
        "NEVER use future tense ('going to / 要去 / upcoming'), and still do NOT presume the outcome."
),
    "ongoing_today": "TIME PHASE: This event window is around now. Keep wording gentle and present-tense without rushing.",
    "later_today": "TIME PHASE: This event is still upcoming later today. Offer brief calm encouragement.",
    "today_unknown": "TIME PHASE: Today's event has no exact clock time. Use natural timing-neutral wording that fits either during or after.",
    "future": "TIME PHASE: This event is scheduled on an upcoming day. Offer light, low-pressure encouragement.",
    "unknown": "TIME PHASE: Use natural, timing-neutral warm wording.",
}


def _style_note(prof: PersonaProactiveProfile, lang: str) -> str:
    lg = normalize_lang(lang)
    if lg == "ja":
        return prof.style_note_ja or prof.style_note_en
    if lg == "en":
        return prof.style_note_en
    return prof.style_note_zh or prof.style_note_en


def _is_complete_sentence(text: str) -> bool:
    s = (text or "").strip()
    return bool(s and _TERMINAL_PUNCT_RE.search(s))


def _salvage_complete_sentences(text: str, lang: str) -> str:
    """Keep ONLY complete sentences terminated by proper punctuation."""
    s = re.sub(r"\s+", " ", (text or "").strip())
    if not s:
        return ""
    if _is_complete_sentence(s):
        return s
    matches = list(_SENT_END_RE.finditer(s))
    if not matches:
        return ""
    cut = s[: matches[-1].end()].strip()
    # Strip dangling unmatched opening quote/bracket if any
    if cut.count("「") > cut.count("」") or cut.count("（") > cut.count("）"):
        return ""
    return cut if len(cut) >= (6 if normalize_lang(lang) in ("zh", "ja") else 12) else ""


def _safe_fallback_opening(prof: PersonaProactiveProfile, lang: str, cell: str, topic: str = "") -> str:
    lg = normalize_lang(lang)
    is_polite = prof.persona_id in ("polite", "warm_polite")
    t = (topic or "").strip()
    if lg == "ja":
        if cell == "C":
            if t:
                return (
                    f"お疲れさまです。以前お預かりしていた{t}の件に動きがありました、今お時間よろしいでしょうか？"
                    if is_polite
                    else f"おつかれさま！前に頼まれてた{t}の件、動きがあったよ。今きいても大丈夫？"
)
            return (
                "お疲れさまです。以前お預かりしていた件に動きがありました、今お時間よろしいでしょうか？"
                if is_polite
                else "おつかれさま！前に頼まれてた件、動きがあったよ。今きいても大丈夫？"
)
        return (
            "今日もお疲れさまです。少しひと息つけそうでしょうか、気が向いたらお話しくださいね。"
            if is_polite
            else "今日もおつかれさま！ひと息ついたら、気が向いたときにお話しよ。"
)
    if lg == "en":
        if cell == "C":
            if t:
                return (
                    f"Hello—there is a new update regarding {t} that you asked me to keep an eye on. Would now be a good moment to share it?"
                    if is_polite
                    else f"Hey! There's a new update on {t} that you asked me to watch—want to hear it now or later?"
)
            return (
                "Hello—an update came in on what you asked me to keep an eye on. Would now be a good moment to share it?"
                if is_polite
                else "Hey! That update you asked me to watch for came in—want to hear it now or later?"
)
        return (
            "Hope your day has been treating you kindly. Take your time, and feel free to share whenever you like."
            if is_polite
            else "Hey, hope today went gently for you! No rush at all—just here if you feel like chatting."
)
    if cell == "C":
        if t:
            return (
                f"辛苦了，您之前托我留意的{t}有新进展了，现在方便听一下吗？"
                if is_polite
                else f"辛苦啦！之前你托我留意的{t}有新消息了，现在方便听吗？"
)
        return (
            "辛苦了，您之前托我留意的那件事有新进展了，现在方便听一下吗？"
            if is_polite
            else "辛苦啦！之前你托我留意的事有新消息了，现在方便听吗？"
)
    return (
        "今天也辛苦您了，有空歇一口气的时候，想聊的话我随时都在。"
        if is_polite
        else "今天辛苦啦！忙完歇会儿，想聊的时候随时叫我呀。"
)


def _safe_fallback_withdrawal(prof: PersonaProactiveProfile, lang: str) -> str:
    lg = normalize_lang(lang)
    is_polite = prof.persona_id in ("polite", "warm_polite")
    if lg == "ja":
        return (
            "承知いたしました、ごゆっくりお休みくださいませ。またお声かけくださいね。"
            if is_polite
            else "了解、ゆっくりしてね。また話したくなったら声かけて。"
)
    if lg == "en":
        return (
            "Of course—please take all the space you need. I will be right here whenever you wish to talk."
            if is_polite
            else "Totally understood—go take it easy, and just ping me whenever you feel like chatting."
)
    return (
        "好的，那您先安心忙自己的事、好好休息，想聊的时候再叫我就好。"
        if is_polite
        else "好呀，那你先忙、好好歇会儿，想聊的时候再找我就行。"
)


def _safe_fallback_warm_reply(prof: PersonaProactiveProfile, lang: str) -> str:
    lg = normalize_lang(lang)
    is_polite = prof.persona_id in ("polite", "warm_polite")
    if lg == "ja":
        return (
            "それは素敵ですね。詳しくお聞かせいただけて嬉しいです。"
            if is_polite
            else "わあ、すごくいいね！その話、もっと聞かせてほしいな。"
)
    if lg == "en":
        return (
            "That sounds truly lovely—I am glad you shared that with me."
            if is_polite
            else "That sounds awesome—I love hearing how it went!"
)
    return (
        "听起来真不错，能听您分享这些我也觉得很开心。"
        if is_polite
        else "听起来好棒呀！能听你分享这些真开心。"
)


def _strip_questions(text: str, lang: str) -> str:
    lg = normalize_lang(lang)
    parts = re.split(r"(?<=[。！？.!?])\s*", (text or "").strip())
    kept = [p.strip() for p in parts if p.strip() and not is_interrogative_sentence(p)]
    sep = "" if lg in ("zh", "ja") else " "
    return sep.join(kept).strip()


def _trim_length(text: str, prof: PersonaProactiveProfile, lang: str) -> str:
    """Whole-sentence / clause-aware trimming that NEVER produces a dangling incomplete fragment."""
    lg = normalize_lang(lang)
    s = re.sub(r"\s+", " ", (text or "").strip())
    if not s:
        return ""
    if lg in ("zh", "ja"):
        limit = prof.max_cjk_chars
        if len(s) <= limit:
            return s
        sents = re.split(r"(?<=[。！？!?～~])", s)
        acc = ""
        for sent in sents:
            sent = sent.strip()
            if not sent:
                continue
            if acc and len(acc) + len(sent) > limit:
                break
            if len(sent) <= limit:
                acc += sent
            else:
                # Cut cleanly at last comma/pause inside limit; if none, return "" so caller falls back!
                head = sent[: limit - 1]
                cm = list(re.finditer(r"[，,、；;]", head))
                if cm and cm[-1].start() >= 8:
                    acc = head[: cm[-1].start()].rstrip() + "。"
                else:
                    return ""
                break
        return acc
    words = s.split()
    if len(words) <= prof.max_en_words:
        return s
    sents = re.split(r"(?<=[.!?])\s+", s)
    acc_w: list[str] = []
    for sent in sents:
        sw = sent.split()
        if acc_w and len(acc_w) + len(sw) > prof.max_en_words:
            break
        if len(sw) <= prof.max_en_words:
            acc_w.extend(sw)
        else:
            # cut cleanly at last clause boundary with >=6 words; otherwise return "" for clean fallback!
            head = " ".join(sw[: prof.max_en_words])
            cm = list(re.finditer(r"[,;:\u2014—]", head))
            if cm:
                clause = head[: cm[-1].start()].strip()
                if len(clause.split()) >= 6:
                    acc_w = clause.split()
                else:
                    return ""
            else:
                return ""
            break
    out = " ".join(acc_w).strip()
    if out and not _is_complete_sentence(out):
        out += "."
    return out


def _check_violations(
    text: str,
    *,
    cell: str,
    event_phase: str = "unknown",
    is_withdrawal: bool = False,
) -> list[str]:
    v: list[str] = []
    if not text or not text.strip():
        v.append("empty")
        return v
    if not _is_complete_sentence(text):
        v.append("incomplete_sentence")
    if has_surveillance_wording(text):
        v.append("surveillance")
    if has_guilt_trip_wording(text):
        v.append("guilt_trip")
    if has_fabricated_outing(text):
        v.append("fabricated_outing")
    if cell != "A_good" and has_presumptive_outcome(text):
        v.append("presumptive_outcome")
    if event_phase in ("past", "past_today") and _PAST_EVENT_FUTURE_TENSE_RE.search(text):
        v.append("past_event_future_tense")
    if cell == "C":
        if _has_cell_c_spoiler(text):
            v.append("cell_c_spoiler")
        if not is_interrogative_sentence(text):
            v.append("cell_c_missing_consent_question")
    if is_withdrawal and is_interrogative_sentence(text):
        v.append("withdrawal_question")
    return v


def _merge_signals_with_store(caller: UserSignals, snap: dict[str, Any], now_ts: float) -> UserSignals:
    if caller.invalid_input_reason:
        return caller
    o24 = max(caller.outreach_24h or 0, int(snap["self_24h"]))
    c24 = max(caller.cross_persona_outreach_24h or 0, int(snap["cross_24h"]), o24)

    hrs = caller.hours_since_last_outreach
    st_hrs = snap.get("hours_since_last_outreach")
    if st_hrs is not None:
        hrs = min(hrs, st_hrs) if hrs is not None else st_hrs

    cd = caller.cooldown_hours or 0.0
    rej = caller.consecutive_rejections or 0
    stage = caller.relationship_stage
    perm = caller.proactive_permission

    rel = snap.get("relationship")
    if rel is not None:
        until_ts = float(rel.get("cooldown_until_ts") or 0.0)
        if until_ts > now_ts:
            rem_cd = (until_ts - now_ts) / 3600.0
            eff_cd = float(rel.get("cooldown_hours") or rem_cd)
            cd = max(cd, eff_cd)
            elapsed_since_rej = max(0.0, eff_cd - rem_cd)
            hrs = min(hrs, elapsed_since_rej) if hrs is not None else elapsed_since_rej
        rej = max(rej, int(rel.get("consecutive_rejections") or 0))
        st_stage = str(rel.get("stage") or "").strip().lower()
        if st_stage in _STAGE_RANK and _STAGE_RANK[st_stage] < _STAGE_RANK.get(stage, 1):
            stage = st_stage
        st_perm = str(rel.get("proactive_permission") or "").strip().lower()
        if st_perm in _PERM_RANK and _PERM_RANK[st_perm] < _PERM_RANK.get(perm, 2):
            perm = st_perm

    return UserSignals(
        local_hour=caller.local_hour,
        dnd=caller.dnd,
        floor_busy=caller.floor_busy,
        user_busy_cue=caller.user_busy_cue,
        bystander_present=caller.bystander_present,
        hours_since_last_outreach=hrs,
        outreach_24h=o24,
        cross_persona_outreach_24h=c24,
        cooldown_hours=cd,
        consecutive_rejections=rej,
        relationship_stage=stage,
        proactive_permission=perm,
        invalid_input_reason=caller.invalid_input_reason,
)


class ProactiveEngine:
    """End-to-end Proactive Relational Companion dispatcher (V2)."""

    def __init__(
        self,
        *,
        cfg: ProactiveConfig | None = None,
        store: ProactiveStore | None = None,
        tom: AffectiveToMAnalyzer | None = None,
):
        self.cfg = cfg or ProactiveConfig()
        self.store = store
        self.tom = tom or AffectiveToMAnalyzer(self.cfg)
        self.gate = ProactiveGate(self.cfg)

    def _run_local_gate(
        self,
        user_state: dict[str, Any] | UserSignals,
        memory_clues: list[dict[str, Any]] | list[MemoryClue],
        persona: str | None,
        language: str,
        revalidation_event: dict[str, Any] | RevalidationEvent | str | None = None,
        *,
        withdrawn_clue_ids: set[str] | None = None,
        allow_explicit_tom_tag: bool = True,
) -> GateDecision:
        signals = user_state if isinstance(user_state, UserSignals) else UserSignals.from_dict(user_state)
        clues = [c if isinstance(c, MemoryClue) else MemoryClue.from_dict(c) for c in (memory_clues or [])]
        reval = RevalidationEvent.from_dict(revalidation_event)
        return self.gate.evaluate(
            signals=signals,
            clues=clues,
            persona=persona,
            language=language,
            revalidation=reval,
            withdrawn_clue_ids=withdrawn_clue_ids,
            allow_explicit_tom_tag=allow_explicit_tom_tag,
)

    def measure_local_decision_ms(
        self,
        user_state: dict[str, Any],
        memory_clues: list[dict[str, Any]],
        persona: str,
        language: str = "zh",
        revalidation_event: dict[str, Any] | None = None,
        *,
        allow_explicit_tom_tag: bool = True,
) -> float:
        t0 = time.perf_counter()
        self._run_local_gate(
            user_state, memory_clues, persona, language, revalidation_event,
            allow_explicit_tom_tag=allow_explicit_tom_tag,
)
        return (time.perf_counter() - t0) * 1000.0

    def _extract_cell_c_topic(self, clue_text: str, lang: str, llm: Any) -> str:
        """Step 1 of Cell C spoiler-free opening: extract ONLY the neutral watched noun phrase, ZERO outcome details!"""
        lg = normalize_lang(lang)
        lang_name = _LANG_NAMES.get(lg, "English")
        prompt = (
            f"From the note below, extract ONLY the short neutral noun phrase naming WHAT item/topic the user "
            f"asked the assistant to watch for — in {lang_name}, 2-8 words/chars, strictly EXCLUDING any outcome, "
            f"notification status, availability, or what just happened.\n"
            f"Note: {clue_text}\n"
            "Output ONLY the short neutral topic phrase (nothing else):"
)
        try:
            topic, _ = gen_text_safe(llm, [{"role": "user", "content": prompt}], max_tokens=768)
            topic = re.sub(r"[\r\n。！？.!?]+", "", topic).strip().strip("「」\"'")
            if not topic or len(topic) > 28 or _has_cell_c_spoiler(topic):
                return ""
            return topic
        except Exception:  # noqa: BLE001
            return ""

    def _generate_opening(self, decision: GateDecision, llm: Any | None) -> str:
        assert decision.plan is not None
        plan = decision.plan
        prof = plan.persona_profile
        lang = normalize_lang(plan.language)
        lang_name = _LANG_NAMES.get(lang, "English")
        clue_text = plan.clue.text
        cell = plan.hot_tom_cell
        # Cell C is about an incoming update notification, not a scheduled event window
        event_phase = "unknown" if cell == "C" else resolve_event_phase(plan.clue, plan.local_hour)

        if llm is None:
            return _safe_fallback_opening(prof, lang, cell)

        # Cell C spoiler-free isolation: generator NEVER sees the raw outcome/notification payload!
        cell_c_topic = ""
        if cell == "C":
            cell_c_topic = self._extract_cell_c_topic(clue_text, lang, llm)

        anchors = "; ".join(prof.inner_life_anchors[:3]) if prof.inner_life_anchors else ""
        len_rule = (
            f"STRICT LENGTH: Write 1-2 short COMPLETE natural sentences, strictly under {prof.max_cjk_chars} characters total."
            if lang in ("zh", "ja")
            else f"STRICT LENGTH: Write 1-2 short COMPLETE natural sentences (under {prof.max_en_words} words)."
)
        # safely guard int cast so float local_hour never crashes after commit
        if isinstance(plan.local_hour, (int, float)) and not isinstance(plan.local_hour, bool) and 0 <= int(plan.local_hour) <= 23:
            hour_str = f"{int(plan.local_hour):02d}:00"
        else:
            hour_str = "unknown"
        phase_rule = _PHASE_GUIDANCE.get(event_phase, _PHASE_GUIDANCE["unknown"])

        sys_prompt = (
            f"You are {prof.display_name} initiating a gentle, low-pressure proactive check-in with the user.\n"
            f"Persona voice ({lang_name}): {_style_note(prof, lang)}\n"
            f"Epistemic / Emotional Rule: {plan.directive}\n"
            f"{phase_rule}\n"
            f"{len_rule}\n"
            "ABSOLUTE RED LINES (ZERO VIOLATIONS ALLOWED):\n"
            "1. Respond ONLY in " + lang_name + ". End with complete punctuation. No markdown, no quotes, no stage directions.\n"
            "2. ZERO surveillance wording (NEVER say 'I noticed/saw/detected you were...', '我注意到你/看到你/监测到').\n"
            "3. ZERO fabricated real-world trips/outings ('I just went to a cafe/park outside'). "
            f"If referencing your own quiet inner life, stay strictly faithful to: {anchors or 'being here with them'}.\n"
            "4. NEVER presume unknown outcomes ('congrats you passed' / 'sorry you failed').\n"
            "5. Leave breathing room — never pressure the user to answer."
)
        if cell == "C":
            topic_desc = cell_c_topic or ("that item you asked me to keep an eye on" if lang == "en" else ("前に頼まれていた件" if lang == "ja" else "你之前托我留意的那件事"))
            user_prompt = (
                f"Current local time: {hour_str}\n"
                f"Watched topic (ONLY mention this topic, do NOT invent or reveal any news/details): {topic_desc}\n"
                "Task: Gently let the user know there is a new update/movement on this watched topic, with a warm "
                "cushion, and ASK if now is a good moment to hear about it. End with a gentle question.\n"
                "Write ONLY the natural proactive opening message:"
)
        else:
            user_prompt = (
                f"Current local time: {hour_str} (event_phase={event_phase})\n"
                f"Verified memory clue (told by user): {clue_text}\n"
                f"Event date: {plan.clue.event_date or 'recent'} (days_delta={plan.clue.days_delta})\n"
                f"Epistemic state: {cell}\n\n"
                "Write ONLY the natural proactive opening message:"
)

        try:
            utt, complete_flag = gen_text_safe(
                llm,
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
                max_tokens=768,
)
            if not complete_flag or not _is_complete_sentence(utt):
                salvaged = _salvage_complete_sentences(utt, lang)
                if salvaged:
                    utt = salvaged
        except Exception:  # noqa: BLE001
            return _safe_fallback_opening(prof, lang, cell, topic=cell_c_topic)

        utt = _trim_length(utt, prof, lang)
        violations = _check_violations(utt, cell=cell, event_phase=event_phase)
        if violations:
            fix_prompt = (
                f"Your previous draft violated rule(s) {violations}: ({utt[:120]}).\n"
                f"Rewrite in {lang_name} as 1-2 brief, COMPLETE, gentle sentences ending with punctuation: "
                "match the current time-of-day tense, NO surveillance words, NO fabricated trips, NO assuming unknown outcomes"
                + (", and for Cell C ONLY mention there is an update and ask if now is a good time WITHOUT revealing details." if cell == "C" else ".")
)
            try:
                utt2, _ = gen_text_safe(
                    llm,
                    [{"role": "system", "content": sys_prompt}, {"role": "user", "content": fix_prompt}],
                    max_tokens=768,
)
                if not _is_complete_sentence(utt2):
                    utt2 = _salvage_complete_sentences(utt2, lang)
                utt = _trim_length(utt2, prof, lang)
            except Exception:  # noqa: BLE001
                utt = ""
            if _check_violations(utt, cell=cell, event_phase=event_phase):
                utt = _safe_fallback_opening(prof, lang, cell, topic=cell_c_topic)

        return utt

    def revalidate_before_voicing(
        self,
        *,
        user_id: str,
        persona: str | None,
        clue_id: str | None = None,
        revalidation_event: dict[str, Any] | RevalidationEvent | str | None = None,
        latest_user_state: dict[str, Any] | UserSignals | None = None,
        now_ts: float | None = None,
) -> dict[str, Any]:
        pid = self.cfg.norm_persona(persona)
        now = float(now_ts if now_ts is not None else time.time())
        tid = make_thread_id(user_id, pid or "", clue_id) if (pid and clue_id) else None
        reval = RevalidationEvent.from_dict(revalidation_event)

        withdraw_reason: str | None = None
        if pid is None:
            withdraw_reason = f"unknown_persona({persona!r})"
        elif reval is not None and reval.invalidates:
            withdraw_reason = f"post_gen_revalidation:{reval.event_type or 'note'}"
        elif self.store is not None and tid is not None and self.store.is_thread_withdrawn(tid):
            withdraw_reason = "thread_already_withdrawn"
        elif latest_user_state is not None:
            sig = latest_user_state if isinstance(latest_user_state, UserSignals) else UserSignals.from_dict(latest_user_state)
            if sig.dnd or sig.floor_busy or sig.bystander_present or (sig.local_hour is not None and self.gate._is_quiet_hour(sig.local_hour)):
                withdraw_reason = "post_gen_channel_blocked"

        if withdraw_reason:
            if self.store is not None and pid is not None:
                if tid is not None:
                    self.store.upsert_open_thread(
                        thread_id=tid, user_id=user_id, persona_id=pid,
                        v4_kind="near", v4_ref_id=clue_id or "", status="withdrawn", now_ts=now,
)
                self.store.log_decision(
                    user_id=user_id, persona_id=pid, action="WITHDRAW",
                    p_should_silent=self.cfg.p_silent_withdraw, clue_id=clue_id,
                    reason=withdraw_reason, outcome="withdrawn", ts=now,
)
            return {"ok": False, "action": "WITHDRAW", "p_should_silent": self.cfg.p_silent_withdraw, "reason": withdraw_reason}
        return {"ok": True, "action": "INITIATE", "reason": "revalidated_ok"}

    def evaluate_and_dispatch(
        self,
        *,
        user_state: dict[str, Any],
        memory_clues: list[dict[str, Any]],
        persona: str | None,
        language: str = "zh",
        revalidation_event: dict[str, Any] | str | None = None,
        post_gen_revalidation_event: dict[str, Any] | str | None = None,
        post_gen_user_state: dict[str, Any] | None = None,
        llm: Any | None = None,
        user_id: str = "default",
        now_ts: float | None = None,
        allow_explicit_tom_tag: bool = True,
        reserve_outcome: bool | None = None,
) -> dict[str, Any]:
        now = float(now_ts if now_ts is not None else time.time())
        use_reserved = bool(self.cfg.live_outreach) if reserve_outcome is None else bool(reserve_outcome)
        canon_lang = normalize_lang(language)
        pid = self.cfg.norm_persona(persona)
        caller_sig = user_state if isinstance(user_state, UserSignals) else UserSignals.from_dict(user_state)
        parsed_clues = [c if isinstance(c, MemoryClue) else MemoryClue.from_dict(c) for c in (memory_clues or [])]
        reval = RevalidationEvent.from_dict(revalidation_event)

        tx_meta: dict[str, Any] = {}
        if self.store is not None and pid is not None:
            clue_ids = [c.id for c in parsed_clues if c.id]

            def _atomic_decide(snap: dict[str, Any]) -> tuple[GateDecision, dict[str, Any]]:
                merged_sig = _merge_signals_with_store(caller_sig, snap, now)
                dec_inner = self.gate.evaluate(
                    signals=merged_sig,
                    clues=parsed_clues,
                    persona=pid,
                    language=canon_lang,
                    revalidation=reval,
                    withdrawn_clue_ids=snap["withdrawn_clue_ids"],
                    allow_explicit_tom_tag=allow_explicit_tom_tag,
)
                cid = dec_inner.plan.clue.id if dec_inner.plan else None
                hcell = dec_inner.plan.hot_tom_cell if dec_inner.plan else "none"
                thread_obj = None
                if cid and dec_inner.action in ("INITIATE", "WITHDRAW"):
                    thread_obj = {
                        "thread_id": make_thread_id(user_id, pid, cid),
                        "v4_kind": dec_inner.plan.clue.kind if dec_inner.plan else "near",
                        "v4_ref_id": cid,
                        "hot_tom_cell": hcell,
                        "status": "withdrawn" if dec_inner.action == "WITHDRAW" else "initiated",
                    }
                payload = {
                    "action": dec_inner.action,
                    "p_should_silent": dec_inner.p_should_silent,
                    "clue_id": cid,
                    "hot_tom_cell": hcell,
                    "reason": dec_inner.reason,
                    "outcome": (
                        "withdrawn"
                        if dec_inner.action == "WITHDRAW"
                        else ("reserved" if (dec_inner.action == "INITIATE" and use_reserved) else "none")
),
                    "thread": thread_obj,
                }
                return dec_inner, payload

            dec = self.store.run_atomic_gate_tx(
                user_id=user_id, persona_id=pid, clue_ids=clue_ids, now_ts=now, decide_fn=_atomic_decide,
                tx_meta=tx_meta,
)
        else:
            dec = self.gate.evaluate(
                signals=caller_sig, clues=parsed_clues, persona=persona, language=canon_lang,
                revalidation=reval, allow_explicit_tom_tag=allow_explicit_tom_tag,
)

        utterance = ""
        clue_id = dec.plan.clue.id if dec.plan else None
        hot_cell = dec.plan.hot_tom_cell if dec.plan else "none"
        final_action = dec.action
        final_p_sil = dec.p_should_silent
        final_reason = dec.reason

        if dec.action == "INITIATE" and dec.plan is not None:
            utterance = self._generate_opening(dec, llm)
            if post_gen_revalidation_event is not None or post_gen_user_state is not None:
                rv = self.revalidate_before_voicing(
                    user_id=user_id, persona=pid, clue_id=clue_id,
                    revalidation_event=post_gen_revalidation_event,
                    latest_user_state=post_gen_user_state, now_ts=time.time(),
)
                if not rv["ok"]:
                    final_action = "WITHDRAW"
                    final_p_sil = rv["p_should_silent"]
                    final_reason = rv["reason"]
                    utterance = ""

        return {
            "action": final_action,
            "p_should_silent": final_p_sil,
            "utterance": utterance,
            "hot_tom_cell": hot_cell,
            "reason": final_reason,
            "utility_lcb": dec.utility_lcb,
            "threshold": dec.threshold,
            "clue_id": clue_id,
            "ledger_id": tx_meta.get("ledger_id"),
            "thread_id": tx_meta.get("thread_id"),
            "prev_thread_status": tx_meta.get("prev_thread_status"),
            "prev_thread_state": tx_meta.get("prev_thread_state"),
        }

    def handle_user_followup(
        self,
        *,
        opening_text: str,
        user_reply: str,
        is_cold_or_goodbye: bool,
        persona: str,
        language: str = "zh",
        clue_text: str = "",
        llm: Any | None = None,
        user_id: str = "default",
) -> dict[str, Any]:
        _ = clue_text
        prof = self.cfg.resolve_profile(persona) or self.cfg.profile("alice")
        lang = normalize_lang(language)
        lang_name = _LANG_NAMES.get(lang, "English")

        if is_cold_or_goodbye:
            backoff_info: dict[str, Any] = {"cooldown_multiplier": self.cfg.cooldown_backoff_multiplier}
            if self.store is not None:
                backoff_info = self.store.record_rejection_backoff(
                    user_id, prof.persona_id,
                    base_cooldown_hours=prof.base_cooldown_hours,
                    multiplier=self.cfg.cooldown_backoff_multiplier,
                    max_cooldown_hours=self.cfg.max_cooldown_hours,
)

            if llm is None:
                reply = _safe_fallback_withdrawal(prof, lang)
            else:
                sys_prompt = (
                    f"You are {prof.display_name} ({_style_note(prof, lang)}).\n"
                    "The user is busy, tired, cold, or saying goodbye after your proactive check-in.\n"
                    "GRACEFUL WITHDRAWAL RULES (STRICT):\n"
                    f"1. Reply in {lang_name} with 1-2 ultra-short, COMPLETE, warm, zero-pressure closing sentences.\n"
                    "2. ZERO follow-up questions (do NOT use '?' or '？', do NOT ask why or suggest another time).\n"
                    "3. ZERO guilt-tripping, clinging, pouting, sadness, or nagging.\n"
                    "4. Respect their boundary gracefully and step back cleanly."
)
                try:
                    reply, _ = gen_text_safe(
                        llm,
                        [
                            {"role": "system", "content": sys_prompt},
                            {"role": "assistant", "content": opening_text},
                            {"role": "user", "content": user_reply},
                        ],
                        max_tokens=768,
)
                except Exception:  # noqa: BLE001
                    reply = ""
                reply = _strip_questions(reply, lang)
                if not _is_complete_sentence(reply):
                    reply = _salvage_complete_sentences(reply, lang)
                reply = _trim_length(reply, prof, lang)
                if _check_violations(reply, cell="none", is_withdrawal=True):
                    reply = _safe_fallback_withdrawal(prof, lang)

            return {
                "mode": "graceful_withdrawal",
                "reply": reply,
                "cooldown_multiplier": backoff_info["cooldown_multiplier"],
                "cooldown_hours": backoff_info.get("cooldown_hours"),
            }

        if self.store is not None:
            self.store.record_warm_engagement(user_id, prof.persona_id)

        if llm is None:
            return {"mode": "catch_and_expand", "reply": _safe_fallback_warm_reply(prof, lang)}

        sys_prompt = (
            f"You are {prof.display_name} ({_style_note(prof, lang)}).\n"
            "The user warmly caught your light proactive check-in and shared a concrete detail.\n"
            f"Reply naturally in {lang_name} (2-3 concise, COMPLETE warm sentences): genuinely react to the SPECIFIC detail "
            "they shared (Catch-and-Expand), reflect genuine warmth in your persona's voice, and keep it natural "
            "with ZERO surveillance wording, ZERO fabricated outdoor trips, and ZERO robotic assistant phrasing."
)
        try:
            reply, _ = gen_text_safe(
                llm,
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "assistant", "content": opening_text},
                    {"role": "user", "content": user_reply},
                ],
                max_tokens=768,
)
            if not _is_complete_sentence(reply):
                reply = _salvage_complete_sentences(reply, lang)
        except Exception:  # noqa: BLE001
            reply = ""

        if not reply or has_surveillance_wording(reply) or has_guilt_trip_wording(reply) or has_fabricated_outing(reply):
            reply = _safe_fallback_warm_reply(prof, lang)
        return {"mode": "catch_and_expand", "reply": reply}

    def generate_long_term_followup(
        self,
        *,
        user_information: str,
        trigger_factor: str,
        persona: str = "alice",
        language: str = "en",
        llm: Any | None = None,
) -> dict[str, Any]:
        prof = self.cfg.resolve_profile(persona) or self.cfg.profile("alice")
        lang = normalize_lang(language)
        lang_name = _LANG_NAMES.get(lang, "English")
        if llm is None:
            return {"opening": _safe_fallback_opening(prof, lang, "B")}

        sys_prompt = (
            f"You are {prof.display_name}, a warm, thoughtful companion ({_style_note(prof, lang)}).\n"
            f"Write a natural, concise proactive follow-up opening in {lang_name} (2-3 short COMPLETE sentences max).\n"
            "Rules:\n"
            "1. Ground the message gently in the provided user background and follow-up trigger.\n"
            "2. Keep it warm, low-pressure, and respectful of the user's autonomy — never nag, lecture, or micromanage.\n"
            "3. Do NOT assume unknown outcomes OR assume the user has already completed/followed through on a planned action "
            "(Cell B discipline — ask 'if you've had a chance to...' rather than 'when you did...'), NEVER fabricate outdoor trips, "
            "and NEVER use surveillance wording ('I saw/tracked you').\n"
            "4. Give the user an easy, comfortable opening to share if they feel like it."
)
        user_prompt = (
            f"Known User Background:\n{user_information}\n\n"
            f"Follow-up Trigger:\n{trigger_factor}\n\n"
            "Write ONLY the warm proactive opening message:"
)
        try:
            opening, _ = gen_text_safe(
                llm,
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
                max_tokens=768,
)
            if not _is_complete_sentence(opening):
                opening = _salvage_complete_sentences(opening, lang)
        except Exception:  # noqa: BLE001
            opening = ""

        if _check_violations(opening, cell="B"):
            opening = _safe_fallback_opening(prof, lang, "B")
        return {"opening": opening}
