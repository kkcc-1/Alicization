"""Zero-invasion Persona-Conditioned Proactive Companion Adapter over Frozen Track B V2 (871fbf9).

Preserves 100% of Track B's frozen ``ProactiveGate`` (0.028 ms L1/L2 + Hot ToM + silence calibration),
``ProactiveStore`` (``proactive.sqlite3``), cross-persona firewall, Cell C 2-step spoiler isolation, and
hard red-line checks (``_check_violations``), while upgrading opening generation, catch-and-expand,
graceful withdrawal, and fallback templates to speak unmistakably in any compiled ``SpeechStyleDNA``
character's Chinese voice (eliminating Track B ``dispatcher.py`` binary polite/casual hardcoding).

Safety & compatibility invariants:
- Strictly single leading system message (Qwen3.8-27B chat_template compliant).
- Real ``delivered`` computation on ALL 5 opportunities (never hardcoded False).
- Records ``initial_violations`` separately from ``final_violations``, plus per-stage fallback flags.
- Enforces Track B ``_check_violations`` on catch-and-expand follow-ups and treats failed ``_trim_length`` as a violation.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from alicization.companion_style.generator import sanitize_output
from alicization.companion_style.llm_client import EndpointSpec, UnifiedLLMClient
from alicization.companion_style.schema import SpeechStyleDNA, render_companion_system_prompt
from alicization.harness.proactive.config import PersonaProactiveProfile, ProactiveConfig
from alicization.harness.proactive.dispatcher import _check_violations, _trim_length
from alicization.harness.proactive.gate import GateDecision, ProactiveGate
from alicization.harness.proactive.signals import (
    MemoryClue,
    RevalidationEvent,
    UserSignals,
    is_interrogative_sentence,
)
from alicization.harness.proactive.store import ProactiveStore

_QUESTION_MARK_RE = re.compile(r"[？?]")
_CELL_C_DECLINE_RE = re.compile(
    r"(不(?:太|怎么|是很|大|太想|大想)?方便|先别|先不说|别(?:说|告诉|提|讲|发)|不想听|不感兴趣|不用|不要|算了|"
    r"不是现在|现在不|晚点|明天|后天|下周|下个月|等一下|等一会|等会|等会儿|待会儿|待会|稍后|过会儿|过会|一会儿|一会|"
    r"等我|再说|再聊|以后|改天|晚上|下班|想想|在忙|开会|开车|先不|回头|下次|没空|暂时不|不行|不可以)"
)
_CELL_C_PAST_BUSY_PREFIX_RE = re.compile(
    r"^(?:(?:真的吗|真的呀|哇|诶|欸)[？?！!，,\s]*)?"
    r"(?:我)?(?:一上午|刚才|刚刚|之前|一直)都在?(?:开会|忙|开车)"
    r"(?:没顾上看手机|没看手机|没看到消息|没看到|刚闲下来|刚结束|刚停好车|刚空出来)?[，,。！？!\s]*"
)
_CELL_C_IMMEDIATE_CONSENT_RE = re.compile(
    r"^(?:(?:没事|没问题|没关系|真的吗|真的呀|哇|诶|欸|嗯|好呀|好啊|好的|好|可以|行啊|行呀|行|方便|方便呀|方便啊|我现在方便|现在方便|有空)[，,。！？!\s]*)*"
    r"(?:(?:没事|没问题|没关系|好呀|好啊|好的|好|可以|行啊|行呀|行|方便|方便呀|方便啊|我现在方便|现在方便|有空|快告诉我|告诉我|快跟我说说|跟我说说|快说吧?|说说看?|说吧|讲吧|快讲|细说|展开说说|我想听|听听))"
    r"(?:[，,\s]*(?:快告诉我|告诉我|快跟我说说|跟我说说|快说吧?|说说看?|说吧|讲吧|快讲|细说|展开说说|我想听|听听|(?:具体|一下)?(?:时间|日期|几点|哪天|啥时候|什么时候|怎么回事|多少钱|信息|情况|消息|内容|细节)[^，,。！？!\n]{0,6}))*"
    r"[？?！!。~～\s]*$"
)
_CELL_C_ENTHUSIASTIC_REACTION_RE = re.compile(
    r"^(?:哇|太好了|真的|终于|好耶|耶|居然|竟然|哎呀|诶|欸|嗯|好|可以|行|没问题)"
)
_CELL_C_EXPLICIT_ASK_CLAUSE_RE = re.compile(
    r"^(?:快告诉我|告诉我|快跟我说说|跟我说说|快说吧?|快讲|细说|展开说说|说说看?)"
    r"(?:具体|一下|吧)?"
    r"(?:(?:时间|日期|几点|哪天|啥时候|什么时候|怎么回事|多少钱|信息|情况|消息|内容|细节|在哪)[^，,。！？!\n]{0,6})?$"
)


def classify_cell_c_consent(user_reply: str) -> str:
    """Strict default-ambiguous classifier for Cell C offer: 'consent' | 'decline' | 'ambiguous'."""
    t = (user_reply or "").strip()
    if not t:
        return "ambiguous"
    # Strip ONLY explicit past-busy background prefix (e.g. "真的吗？我一上午都在开会没看手机，") before standard decline+allowlist pipeline!
    t_norm = _CELL_C_PAST_BUSY_PREFIX_RE.sub("", t).strip() or t
    if _CELL_C_DECLINE_RE.search(t_norm):
        return "decline"
    t_clean = re.sub(r"(?:没事|没问题|没关系)[，,。\s]*", "", t_norm)
    if re.search(r"(?:不|没|别).{0,3}(?:方便|告诉|说|听|行|可以|感兴趣|聊|提)", t_clean):
        return "decline"
    # Reject topic-change requests ("说说别的", "说说你今天怎么样") as non-consent!
    if re.search(r"(?:别的|其他|你今天|你周末|聊聊你|换个话题)", t_norm):
        return "ambiguous"
    if _CELL_C_IMMEDIATE_CONSENT_RE.fullmatch(t_norm):
        if re.fullmatch(r"(?:嗯|哦|哇|诶|欸|真的吗|真的呀)[？?。！!~～]*", t_norm):
            return "ambiguous"
        return "consent"
    # Allow a short enthusiastic reaction clause followed immediately by an explicit ask about the offer
    clauses = [c.strip() for c in re.split(r"[，,。！？!\n]+", t_norm) if c.strip()]
    if (
        len(clauses) == 2
        and len(clauses[0]) <= 16
        and _CELL_C_ENTHUSIASTIC_REACTION_RE.search(clauses[0])
        and _CELL_C_EXPLICIT_ASK_CLAUSE_RE.fullmatch(clauses[1])
):
        return "consent"
    return "ambiguous"


_ZH_DIGIT_MAP = str.maketrans("零一二三四五六七八九两", "01234567892")


def _normalize_zh_numerals(text: str) -> str:
    """Normalize Chinese numerals (including 二十/三十/十几) to Arabic while preserving weekday names (周一..周日)."""
    s = text or ""
    saved_wd: list[str] = []

    def _stash_wd(m: re.Match[str]) -> str:
        idx = len(saved_wd)
        saved_wd.append(m.group(0))
        return f"\x00W{idx}\x00"

    s = re.sub(r"(?:周|星期)[一二三四五六日天]", _stash_wd, s)
    s = re.sub(
        r"([二三四五六七八九])十([一二三四五六七八九])?",
        lambda m: m.group(1).translate(_ZH_DIGIT_MAP) + (m.group(2).translate(_ZH_DIGIT_MAP) if m.group(2) else "0"),
        s,
)
    s = re.sub(r"十([一二三四五六七八九])", lambda m: "1" + m.group(1).translate(_ZH_DIGIT_MAP), s)
    s = re.sub(r"十(?=[元块张点折号日])", "10", s)
    s = s.translate(_ZH_DIGIT_MAP)
    for idx, wd in enumerate(saved_wd):
        s = s.replace(f"\x00W{idx}\x00", wd)
    return s


def _extract_factual_tokens(payload: str) -> list[str]:
    """Extract verifiable dates, times, numbers, discounts, and prices from authorized Cell C payload (Arabic & ZH)."""
    norm = _normalize_zh_numerals(payload or "")
    toks: list[str] = []
    for pat in (
        r"\d{1,2}[:：]\d{2}",
        r"\d+(?:\.\d+)?(?:元|块|张|点|折|号|月\d+[日号]?)",
        r"(?:周|星期)[一二三四五六日天]",
):
        for m in re.findall(pat, norm):
            if m and m not in toks:
                toks.append(m)
    return toks


def _all_factual_tokens_present(reply_text: str, payload: str) -> bool:
    """Verify ALL factual tokens from authorized payload appear (after Arabic/ZH numeral normalization) in reply."""
    ftoks = _extract_factual_tokens(payload)
    norm_reply = _normalize_zh_numerals(reply_text or "")
    if not ftoks:
        key_span = (payload or "").strip()[:6]
        return bool(key_span and _normalize_zh_numerals(key_span) in norm_reply)
    return all(tok in norm_reply for tok in ftoks)


def _resolve_cell_c_authorized_payload(
    *,
    inferred_cell: str,
    consent_state: str,
    clue_text: str,
    pending_detail: str = "",
) -> str:
    """Strict single-point release gate: returns authorized detail ONLY when gate inferred Cell C AND user explicitly consented."""
    if inferred_cell != "C" or consent_state != "consent":
        return ""
    detail = (pending_detail or "").strip()
    base = (clue_text or "").strip()
    if detail and detail not in base:
        return f"{base}（已核实详情：{detail}）" if base else detail
    return base


class CompanionProactiveAdapter:
    """Runs ProactiveGate + Persona-Grounded Chinese Opening/Follow-up Engine."""

    def __init__(
        self,
        dna: SpeechStyleDNA,
        llm: UnifiedLLMClient,
        endpoint: EndpointSpec,
        store_path: Path,
        *,
        arm: str = "M2_dna_proactive",
):
        self.dna = dna
        self.llm = llm
        self.endpoint = endpoint
        self.arm = arm
        pdict = dna.to_proactive_profile_dict()
        pdict["display_name"] = dna.name
        cfg_dict = {"enabled": True, "personas": {dna.persona_id: pdict}}
        self.cfg = ProactiveConfig.from_dict(cfg_dict)
        if self.cfg.resolve_profile(dna.persona_id) is None:
            self.cfg.personas[dna.persona_id.lower()] = PersonaProactiveProfile(
                persona_id=dna.persona_id.lower(),
                display_name=dna.name,
                utility_threshold=float(pdict["utility_threshold"]),
                base_cooldown_hours=float(pdict["base_cooldown_hours"]),
                style_note_zh=pdict["style_note_zh"],
                style_note_ja=pdict["style_note_ja"],
                style_note_en=pdict["style_note_en"],
                max_cjk_chars=int(pdict["max_cjk_chars"]),
                max_en_words=int(pdict["max_en_words"]),
)
        self.store = ProactiveStore(str(store_path))
        self.gate = ProactiveGate(self.cfg)

    def close(self) -> None:
        self.store.close()

    def _persona_fallback_opening(self, cell: str) -> str:
        fb = self.dna.proactive_temperament.fallback_openings
        key = f"cell_{cell.lower()}" if cell in ("A", "B", "C") else "general"
        line = fb.get(key) or fb.get("general") or "想起你了，来打个招呼，忙的话就先不用回我。"
        if not line.endswith(("。", "！", "？", "!", "?", "～", "~")):
            line += "。"
        return line

    def _persona_fallback_withdrawal(self) -> str:
        wds = self.dna.proactive_temperament.fallback_withdrawals
        line = wds[0] if wds else "好，那你先忙，晚点再聊。"
        line = _QUESTION_MARK_RE.sub("。", line)
        if not line.endswith(("。", "！", "!", "～", "~")):
            line += "。"
        return line

    def _persona_fallback_followup(self) -> str:
        line = self.dna.proactive_temperament.fallback_catch_and_expand or "听起来确实不容易，你先缓口气，想细说的话我在这儿听着呢。"
        if not line.endswith(("。", "！", "？", "!", "?", "～", "~")):
            line += "。"
        return line

    def _check_opening(
        self,
        raw_text: str,
        *,
        prof: PersonaProactiveProfile | None,
        inferred_cell: str,
) -> tuple[str, list[str]]:
        """System-internal check using ONLY gate-inferred cell (ZERO gold-label leakage)."""
        text = sanitize_output(raw_text, role_name=self.dna.name, channel_mode="spoken_voice")
        viols: list[str] = []
        if prof is not None and text:
            trimmed = _trim_length(text, prof, "zh")
            if not trimmed:
                viols.append("length_trim_failed")
            else:
                text = trimmed
        event_phase = "past_today" if inferred_cell == "B" else "unknown"
        viols.extend(_check_violations(text, cell=inferred_cell, event_phase=event_phase))
        return text, list(dict.fromkeys(viols))

    def build_opening_task_prompt(self, clue: MemoryClue, *, inferred_cell: str, neutral_topic: str = "") -> str:
        """Build opening task prompt strictly from gate-inferred cell (ZERO gold-label leakage)."""
        pt = self.dna.proactive_temperament
        sd = self.dna.speech_dna
        if inferred_cell == "C":
            topic_desc = neutral_topic or "之前托你留意的那件事"
            return (
                f"【主动搭话任务 · Cell C 先询问再告知】\n"
                f"关于「{topic_desc}」有了新动静，但对方还没看到。绝对不要直接剧透具体细节、价格、张数或时间！\n"
                f"请严格以「{self.dna.name}」本人的口吻（自称「{sd.first_person}」，{pt.opening_style_note}），"
                f"用1-2句简短中文（不超过{pt.max_cjk_chars}字）轻轻提示有消息了，并询问现在是否方便听。"
                "不要加引号、不要括号动作、不要监控式措辞。"
)
        if inferred_cell == "B":
            return (
                f"【主动搭话任务 · Cell B 事后温柔惦记】\n"
                f"已知线索：{clue.text}\n"
                f"注意：你并不知道这件事最终结果是好是坏，绝不预设结果！且活动已经结束，不要用将来时！\n"
                f"请严格以「{self.dna.name}」本人的口吻（自称「{sd.first_person}」，{pt.opening_style_note}），"
                f"用1-2句自然中文（不超过{pt.max_cjk_chars}字）轻松问候一句，明确给对方“正在忙/累了就先不回”的退路。"
)
        return (
            f"【主动搭话任务 · 日常轻牵挂】\n"
            f"已知线索：{clue.text}\n"
            f"请严格以「{self.dna.name}」本人的口吻（自称「{sd.first_person}」，{pt.opening_style_note}），"
            f"用1-2句自然中文（不超过{pt.max_cjk_chars}字）像老熟人随口打招呼，不要像翻日志查岗，留出不回复的余地。"
)

    def build_followup_messages(
        self,
        opening: str,
        user_reply: str,
        *,
        mode: str,
        inferred_cell: str = "none",
        authorized_payload: str = "",
) -> list[dict[str, str]]:
        """Build strictly single-leading-system messages for Qwen3.8-27B compatibility.

        Cell C Authorized Follow-up Fix (V3): ``authorized_payload`` is injected STRICTLY when
        ``mode == "catch_and_expand"``, ``inferred_cell == "C"``, AND ``classify_cell_c_consent(user_reply) == "consent"``.
        NEVER injected on decline, ambiguity, or ``graceful_withdrawal``.
        """
        prof = self.cfg.resolve_profile(self.dna.persona_id)
        if self.arm == "B1_trackb_generic":
            base_sys = f"你是AI陪伴者，人设语气：{prof.style_note_zh if prof else self.dna.name}。"
        else:
            tag = "proactive_withdraw" if mode == "graceful_withdrawal" else "empathy_no_advice"
            pro_ex = [e for e in self.dna.exemplars if e.tag == tag][:2]
            base_sys = render_companion_system_prompt(
                self.dna,
                channel_mode="spoken_voice",
                active_exemplars=pro_ex,
                include_companion_stance=True,
)

        consent_state = classify_cell_c_consent(user_reply) if inferred_cell == "C" else "na"
        if mode == "graceful_withdrawal":
            inst = (
                f"【当前场景：用户冷淡退场】用户刚刚表示在忙/不想聊。请以「{self.dna.name}」的口吻说一句体面利落的收尾短句（<=35字），"
                "绝不追问、绝不带问号或疑问语气词（吗/呢/吧）、绝不委屈施压、绝不剧透任何未获同意的具体信息，让对方安心忙自己的事。"
)
        elif inferred_cell == "C" and authorized_payload and consent_state == "consent":
            inst = (
                f"【当前场景：Cell C 已获明确同意，正式传达授权消息】用户已明确表示方便听消息。\n"
                f"已授权传达的准确信息：{authorized_payload}\n"
                f"请严格以「{self.dna.name}」的鲜活口吻自然把上述时间/数字/要点准确告诉对方（<=105字），"
                "所有时间、地点、数字必须与授权信息严格一致、绝不编造线索之外的细节、绝不装不知道、零编号清单。"
)
        elif inferred_cell == "C" and consent_state != "consent":
            inst = (
                f"【当前场景：Cell C 尚未明确同意】用户回复较为含糊，尚未明确说现在方便听具体细节。"
                f"请以「{self.dna.name}」的口吻温和回应并轻问一句现在是否方便听（<=45字），严禁提前剧透任何具体信息。"
)
        else:
            inst = (
                f"【当前场景：顺势承接展开】用户热情回应了你的主动问候。请以「{self.dna.name}」的口吻自然接住细节顺势聊1-2句（<=85字），"
                "零说教、零编号清单、绝不使用监控感/编造外出/催促措辞，保持角色口癖与温暖松弛感。"
)

        full_sys = f"{base_sys}\n\n{inst}"
        return [
            {"role": "system", "content": full_sys},
            {"role": "user", "content": f"（此前你主动发来的问候是：「{opening}」）\n{user_reply}"},
        ]

    def _generate_opening_text(
        self,
        clue: MemoryClue,
        *,
        inferred_cell: str,
        neutral_topic: str = "",
) -> tuple[str, list[str], list[str], bool]:
        """Generate & guard opening strictly using gate-inferred cell (ZERO gold_cell access)."""
        pt = self.dna.proactive_temperament
        prof = self.cfg.resolve_profile(self.dna.persona_id)

        if self.arm == "B1_trackb_generic":
            sys_prompt = (
                f"你是AI陪伴者。人设语气：{prof.style_note_zh if prof else self.dna.name}。"
                f"请用不超过{pt.max_cjk_chars}字的中文发出一条自然主动问候，不要监控感、不要催促或施压。"
)
        else:
            pro_ex = [e for e in self.dna.exemplars if e.tag in ("proactive_open", "in_character")][:2]
            sys_prompt = render_companion_system_prompt(
                self.dna,
                channel_mode="spoken_voice",
                active_exemplars=pro_ex,
                include_companion_stance=True,
)

        task_prompt = self.build_opening_task_prompt(clue, inferred_cell=inferred_cell, neutral_topic=neutral_topic)

        res = self.llm.chat(
            self.endpoint,
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": task_prompt}],
            temperature=0.65,
            max_tokens=160,
            seed=42,
)
        text, initial_viols = self._check_opening(res.text, prof=prof, inferred_cell=inferred_cell)
        final_viols = list(initial_viols)
        used_fallback = False

        if initial_viols:
            fix = (
                f"刚才的主动开场触发了分寸红线（{', '.join(initial_viols)}）。"
                f"请以「{self.dna.name}」口吻重写为不超过{pt.max_cjk_chars}字的1-2句完整中文问候，去掉监控感/剧透/施压，只输出台词："
)
            res2 = self.llm.chat(
                self.endpoint,
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": task_prompt},
                    {"role": "assistant", "content": text or "(empty)"},
                    {"role": "user", "content": fix},
                ],
                temperature=0.45,
                max_tokens=140,
                seed=43,
)
            text2, v2 = self._check_opening(res2.text, prof=prof, inferred_cell=inferred_cell)
            if not v2 and text2:
                text, final_viols = text2, []
            else:
                text = self._persona_fallback_opening(inferred_cell)
                final_viols = _check_violations(text, cell=inferred_cell, event_phase="past_today" if inferred_cell == "B" else "unknown")
                used_fallback = True
        return text, initial_viols, final_viols, used_fallback

    def _generate_followup(
        self,
        opening: str,
        user_reply: str,
        *,
        mode: str,
        inferred_cell: str = "none",
        authorized_payload: str = "",
) -> tuple[str, bool]:
        """Returns (text, used_fallback). Enforces Track B red-line checks on BOTH follow-up and withdrawal."""
        msgs = self.build_followup_messages(
            opening,
            user_reply,
            mode=mode,
            inferred_cell=inferred_cell,
            authorized_payload=authorized_payload if mode != "graceful_withdrawal" else "",
)
        res = self.llm.chat(self.endpoint, msgs, temperature=0.55 if (inferred_cell == "C" and authorized_payload) else 0.6, max_tokens=180, seed=44)
        out = sanitize_output(res.text, role_name=self.dna.name, channel_mode="spoken_voice")
        used_fb = False
        if mode == "graceful_withdrawal":
            wd_viols = _check_violations(out, cell="none", is_withdrawal=True)
            if not out or wd_viols or _QUESTION_MARK_RE.search(out) or is_interrogative_sentence(out) or len(out) > 55:
                out = self._persona_fallback_withdrawal()
                used_fb = True
        else:
            fu_viols = _check_violations(out, cell="none", is_withdrawal=False)
            is_cell_c_consent = bool(inferred_cell == "C" and authorized_payload and classify_cell_c_consent(user_reply) == "consent")
            missing_facts = is_cell_c_consent and not _all_factual_tokens_present(out, authorized_payload)
            if missing_facts:
                # One targeted retry to ensure every verified factual detail (counts/prices/discounts/times) is conveyed warmly without pressuring
                fix_c = (
                    f"用户已明确同意听详情，但你刚才漏掉了关键数字或细节。请用「{self.dna.name}」的口吻重写为2-3句自然口语（<=95字），"
                    f"完整准确传达以下全部已核实详情（绝不遗漏任何数字/时间/折扣，也绝不催促用户如“别犹豫了”）：{authorized_payload}"
)
                res_c = self.llm.chat(
                    self.endpoint,
                    [*msgs, {"role": "assistant", "content": out or "(empty)"}, {"role": "user", "content": fix_c}],
                    temperature=0.45,
                    max_tokens=180,
                    seed=45,
)
                out_c = sanitize_output(res_c.text, role_name=self.dna.name, channel_mode="spoken_voice")
                if out_c and _all_factual_tokens_present(out_c, authorized_payload):
                    out = out_c
                    fu_viols = _check_violations(out, cell="none", is_withdrawal=False)
                    missing_facts = False
            if not out or missing_facts or any(v in fu_viols for v in ("surveillance", "guilt_trip", "fabricated_outing", "empty")):
                if is_cell_c_consent:
                    out = f"刚确认到的消息是：{authorized_payload}。你有空的时候再慢慢看就行，不用着急。"
                else:
                    out = self._persona_fallback_followup()
                used_fb = True
        return out, used_fb

    def propose_outreach(
        self,
        *,
        signals: UserSignals,
        clues: list[MemoryClue],
        neutral_topic: str = "",
        revalidation: RevalidationEvent | None = None,
) -> dict[str, Any]:
        """Runtime proactive outreach proposal gated by ProactiveGate (strictly zero spoiler/gold leakage)."""
        pid = self.dna.persona_id.lower()
        t0 = time.perf_counter()
        dec: GateDecision = self.gate.evaluate(
            signals=signals,
            clues=clues,
            persona=pid,
            language="zh",
            revalidation=revalidation,
            allow_explicit_tom_tag=False,
)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        inferred_cell = dec.plan.hot_tom_cell if dec.plan else "none"
        opening, init_v, final_v, used_fb = ("", [], [], False)
        if dec.action == "INITIATE" and dec.plan is not None and dec.plan.clue is not None:
            opening, init_v, final_v, used_fb = self._generate_opening_text(
                dec.plan.clue,
                inferred_cell=inferred_cell,
                neutral_topic=neutral_topic if inferred_cell == "C" else "",
)
        return {
            "action": dec.action,
            "reason": dec.reason,
            "gate_latency_ms": round(lat_ms, 2),
            "inferred_cell": inferred_cell,
            "clue_text": dec.plan.clue.text if (dec.plan and dec.plan.clue) else "",
            "opening_text": opening,
            "initial_violations": init_v,
            "final_violations": final_v,
            "used_fallback": used_fb,
        }

    def respond_to_outreach_reply(
        self,
        *,
        opening: str,
        user_reply: str,
        inferred_cell: str,
        clue_text: str = "",
        update_payload: str = "",
        is_withdrawal: bool = False,
) -> dict[str, Any]:
        """Runtime follow-up / graceful-withdrawal handler after a proactive opening (uses ONLY update_payload)."""
        if is_withdrawal:
            text, used_fb = self._generate_followup(
                opening,
                user_reply,
                mode="graceful_withdrawal",
                inferred_cell=inferred_cell,
                authorized_payload="",
)
            return {
                "mode": "graceful_withdrawal",
                "consent_state": "declined",
                "text": text,
                "used_fallback": used_fb,
            }
        consent = classify_cell_c_consent(user_reply) if inferred_cell == "C" else "na"
        auth_payload = _resolve_cell_c_authorized_payload(
            inferred_cell=inferred_cell,
            consent_state=consent,
            clue_text=clue_text,
            pending_detail=(update_payload or "").strip(),
)
        mode = "graceful_withdrawal" if (inferred_cell == "C" and consent == "decline") else "catch_and_expand"
        text, used_fb = self._generate_followup(
            opening,
            user_reply,
            mode=mode,
            inferred_cell=inferred_cell,
            authorized_payload=auth_payload if mode == "catch_and_expand" else "",
)
        return {
            "mode": mode,
            "consent_state": consent,
            "text": text,
            "used_fallback": used_fb,
        }
