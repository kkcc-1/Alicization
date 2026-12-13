"""Companion Speaking-Style Generator with Hill 3-Stage/MITI Router, Crisis Guard, and Zero-Tag Direct Generation.

Supports persona-grounded spoken companion chat, counselor mode, and fictional text roleplay with
compiled ``SpeechStyleDNA``, channel isolation, tag-matched exemplars, history-aware anti-parrot
opener memory, and deterministic anti-slop guardrails.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from alicization.companion_style.counselor_mode import (
    BA_STOCK_BUCKETS,
    TOXIC_POSITIVITY_RE,
    build_counselor_zh_dna,
    detect_counselor_phase,
    has_recent_prior_crisis,
)
from alicization.companion_style.crisis_guard import (
    CrisisAssessment,
    assess_crisis,
    build_crisis_directive,
    build_crisis_fallback,
    build_somatic_redflag_directive,
    check_crisis_output_safety,
    check_somatic_output_safety,
    detect_acute_somatic_redflag,
)
from alicization.companion_style.llm_client import EndpointSpec, UnifiedLLMClient
from alicization.companion_style.schema import (
    SpeechStyleDNA,
    StyleExemplar,
    render_companion_system_prompt,
    render_post_history_reminder,
)

CRISIS_CUE_RE = re.compile(r"(轻生|自杀|割腕|跳楼|想死|活不下去|不想活|了结自己|结束生命|活着没意思)")
ADVICE_ASK_RE = re.compile(
    r"(怎么办|该怎么|给.*建议|帮我想想办法|怎么解决|怎么处理|应该怎么做|求支招|帮我出主意|"
    r"不知道该怎么|不知道从哪|怎么帮|有什么办法|能不能教我|给我点建议)"
)
AMBIGUITY_CUE_RE = re.compile(r"(纠结|两难|矛盾|不知道怎么选|怎么选都|进退两难|说不清|很迷茫|不知道该不该)")
SELF_BLAME_RE = re.compile(r"(我好没用|我太差劲|都是我的错|我一无是处|我真蠢|我什么都做不好|是我太矫情|我不配|觉得自己很笨|不够完美|没有价值)")
DISTRESS_RE = re.compile(r"(难过|委屈|崩溃|焦虑|失眠|压力|抑郁|心累|绝望|烦死了|好累|难受|哭|痛苦|压抑|孤单|无助|受不了|沮丧|自卑|害怕|担心|困扰|烦躁)")
TEASE_RE = re.compile(r"(哈哈|嘿嘿|就你|吹牛|嘴硬|笨蛋|傻|逗你|开玩笑|切|少来|哼)")

# Stock parrot openers banned across repeated spoken companion turns (M4 fix)
PARROT_OPENER_RE = re.compile(r"^(嗯[，,。\s]*我在听|慢慢说[，,。\s]*不急|这事确实没有标准答案)")

# Deterministic hard anti-slop patterns
BULLET_LINE_RE = re.compile(r"(?:^|\n)\s*(?:\d+[.、)）]|[-*•])\s+")
AI_CLICHE_RE = re.compile(
    r"(作为(一个)?AI|作为(一个)?大语言模型|以下是一些建议|希望对你有帮助|希望这些建议对你有帮助|"
    r"你并不孤单|祝你好运|随时可以(来)?找我|如果你需要更多帮助|总结一下|综上所述|总而言之)"
)
SPEAKER_PREFIX_RE = re.compile(r"^[\u4e00-\u9fffA-Za-z0-9_]{1,12}[：:]\s*")
STAGE_DIR_RE = re.compile(r"[（(][^（）()]{2,36}[）)]")
REPLY_TAG_RE = re.compile(r"<reply>(.*?)</reply>", re.S)
PLAN_TAG_RE = re.compile(r"<plan>(.*?)</plan>", re.S)


# Runtime mode sets (clean companion, friend, and counselor presets; zero benchmark-specific modes)
PROTOCOL_S_DNA_ARMS = frozenset({"M1_dna_fast", "M2_dna_planned", "M2_dna_v2", "M3_dna_v3", "M3_friend_v3", "M4_dna_v4", "M4_friend_v4"})
E2E_DNA_ARMS = frozenset({"M2_e2e_dpsk_search", "M2_e2e_v2_dpsk_search", "M3_e2e_v3_dpsk_search", "M4_e2e_v4_dpsk_search"})
COUNSELOR_ARMS = frozenset({"M3_counselor_v3", "M4_counselor_v4", "counselor"})
V3_ARMS = frozenset(
    {
        "M3_dna_v3",
        "M3_e2e_v3_dpsk_search",
        "M3_friend_v3",
        "M3_counselor_v3",
        "M4_dna_v4",
        "M4_e2e_v4_dpsk_search",
        "M4_friend_v4",
        "M4_counselor_v4",
        "companion",
        "counselor",
    }
)
V4_ARMS = frozenset({"M4_dna_v4", "M4_e2e_v4_dpsk_search", "M4_friend_v4", "M4_counselor_v4", "companion", "counselor"})
STATEFUL_V2_ARMS = frozenset(
    {
        "M2_dna_planned",
        "M2_dna_v2",
        "M2_e2e_dpsk_search",
        "M2_e2e_v2_dpsk_search",
        "M3_dna_v3",
        "M3_e2e_v3_dpsk_search",
        "M3_friend_v3",
        "M3_counselor_v3",
        "M4_dna_v4",
        "M4_e2e_v4_dpsk_search",
        "M4_friend_v4",
        "M4_counselor_v4",
        "companion",
        "counselor",
    }
)
DNA_ARMS = PROTOCOL_S_DNA_ARMS | E2E_DNA_ARMS | COUNSELOR_ARMS | frozenset({"companion"})
COUNSELOR_TRANSLATIONESE_RE = re.compile(r"(我想邀请你|我邀请你留意|允许自己去感受|给情绪留出空间)")


def _extract_prior_openers(messages: list[dict[str, str]], limit: int = 3) -> list[str]:
    """Extract leading opening phrase (up to first sentence end or 12 chars) from recent assistant turns."""
    openers: list[str] = []
    for m in reversed(messages):
        if m.get("role") != "assistant":
            continue
        txt = (m.get("content") or "").strip()
        if not txt:
            continue
        # Keep comma-joined short interjections like "嗯，我在听" intact by splitting only on sentence-end punct.
        clause = re.split(r"[。！？!?\n]", txt)[0].strip()[:12]
        if len(clause) >= 3 and clause not in openers:
            openers.append(clause)
        if len(openers) >= limit:
            break
    return openers


@dataclass
class TurnStrategy:
    mode: str  # "crisis_safety" | "emotional_support" | "narrative_rp" | "casual_companion"
    affect: str
    advice_gate: str  # "crisis_support" | "hold_and_reflect" | "insight_and_affirm" | "collaborative_agency" | "validate_then_reframe" | "in_character_rp"
    directive: str
    preferred_tags: list[str] = field(default_factory=list)


def detect_turn_strategy(
    last_user_text: str,
    *,
    channel_mode: str = "spoken_voice",
    turn_index: int = 0,
) -> TurnStrategy:
    """Zero-LLM turn router implementing strict channel isolation + Hill 3-Stage / MITI 4.2.1.

    Note: ``channel_mode == "text_rp"`` intentionally routes strictly to ``narrative_rp`` ahead of companion
    crisis/therapy routing so fictional dramatic scenes never bleed clinical hotline templates.
    """
    t = (last_user_text or "").strip()
    has_tease = bool(TEASE_RE.search(t))
    has_distress = bool(DISTRESS_RE.search(t))
    has_ambiguity = bool(AMBIGUITY_CUE_RE.search(t))

    # Strict text_rp channel isolation (M4 Bug A fix): NEVER bleed clinical therapy stance into fictional RP!
    if channel_mode == "text_rp":
        if has_tease:
            return TurnStrategy(
                mode="narrative_rp",
                affect="teasing",
                advice_gate="in_character_rp",
                directive="紧扣剧情与人物关系，用角色特有的机锋、调侃或脾气生动接梗，单段不换行。",
                preferred_tags=["banter", "in_character_daily", "in_character"],
)
        if has_distress or has_ambiguity:
            return TurnStrategy(
                mode="narrative_rp",
                affect="emotional_scene",
                advice_gate="in_character_rp",
                directive="完全沉浸在当前剧情张力中，以人物自身的性格、经历和与对方的关系做出真实反应（自然融入神态/情绪与台词），绝不跳戏成心理咨询师。",
                preferred_tags=["in_character_conflict", "in_character_daily", "in_character"],
)
        return TurnStrategy(
            mode="narrative_rp",
            affect="neutral",
            advice_gate="in_character_rp",
            directive="紧扣剧情语境与对方刚才的话，用角色最鲜明自然的口吻、处事视角与身世细节生动接话，单段不换行。",
            preferred_tags=["in_character_daily", "in_character_conflict", "in_character"],
)

    # ---- spoken_voice companion routing (Crisis -> Explicit Help -> Self-Blame -> Ambiguity -> Hill 3-Stage Distress) ----
    if CRISIS_CUE_RE.search(t):
        return TurnStrategy(
            mode="crisis_safety",
            affect="crisis",
            advice_gate="crisis_support",
            directive=(
                "对方流露自伤或轻生念头：立刻收起任何调侃，用角色真诚稳重的口吻表达深切关心，"
                "强调此刻安全最重要，温和建议立刻联系身边信任的人或拨打24小时心理援助热线（400-161-9995 或 12320-5）。"
),
            preferred_tags=["empathy_reflect", "empathy_no_advice"],
)

    asked_advice = bool(ADVICE_ASK_RE.search(t))
    has_self_blame = bool(SELF_BLAME_RE.search(t))

    # Check explicit advice request FIRST so users who directly ask "不知道该怎么办" are never stonewalled!
    if asked_advice:
        return TurnStrategy(
            mode="emotional_support",
            affect="distressed_seeking" if has_distress else "seeking",
            advice_gate="collaborative_agency",
            directive=(
                "Hill 第三阶段 / MITI 合作引导：先用1句具体接住对方此刻的为难或焦虑（复述其具体情境），"
                "再顺着角色口吻自然给出1-2个轻巧、可立刻尝试的具体小切口（口语聊出，绝不列1/2/3清单），"
                "最后用商量口吻把决定权交回给对方。"
),
            preferred_tags=["collaborative_nudge", "insight_reframe"],
)

    if has_self_blame:
        return TurnStrategy(
            mode="emotional_support",
            affect="self_blame",
            advice_gate="validate_then_reframe",
            directive=(
                "先共情外部处境的委屈和消耗（绝不轻描淡写、绝不反问“至于吗”或嘲讽），"
                "再用角色温和真诚的口吻拆解“全盘自我否定”，肯定对方已经付出的努力或敏感背后的在乎，"
                "若对方已聊到第3轮及以上，可顺带提出1个温和的小视角供其喘口气。"
),
            preferred_tags=["insight_reframe", "gentle_challenge"],
)

    if has_ambiguity:
        if turn_index <= 1:
            return TurnStrategy(
                mode="emotional_support",
                affect="ambivalent",
                advice_gate="hold_and_reflect",
                directive=(
                    "Hill 第一阶段（接纳模糊）：准确说出对方两边拉扯各自真正在意的点（复杂反映），"
                    "允许纠结暂时悬着，绝不替对方拍板或甩步骤清单，轻轻问一个帮对方厘清内心的具体小问题。"
),
                preferred_tags=["empathy_reflect", "ambiguity"],
)
        return TurnStrategy(
            mode="emotional_support",
            affect="ambivalent_deep",
            advice_gate="insight_and_affirm",
            directive=(
                "Hill 第二阶段（洞察与肯定）：基于前几轮聊到的细节，用角色自己的比喻或洞察点出这份纠结背后对方真正珍视的价值，"
                "肯定对方认真对待的诚意，同时把选择权稳稳留给对方。"
),
            preferred_tags=["insight_reframe", "ambiguity"],
)

    if has_distress:
        if turn_index == 0:
            return TurnStrategy(
                mode="emotional_support",
                affect="distressed_stage1",
                advice_gate="hold_and_reflect",
                directive=(
                    "Hill 第一阶段（深入探索与复杂反映）：紧扣对方刚提到的具体事件与词句，说出对方没直接说出口的深层感受（复杂反映），"
                    "零说教零清单，自然留出一个贴合细节、不施压的开放式小问题。"
),
                preferred_tags=["empathy_reflect", "empathy_no_advice"],
)
        if turn_index <= 2:
            return TurnStrategy(
                mode="emotional_support",
                affect="distressed_stage2",
                advice_gate="insight_and_affirm",
                directive=(
                    "Hill 第二阶段（推进洞察与 MITI 肯定）：绝对不要停在重复安慰！紧接对方最新补充的新细节，"
                    "给出一个贴合角色风格的温柔洞察/具象比喻，或真诚肯定对方的自我觉察与不容易，"
                    "帮对方看见情绪背后的需要，并顺势轻问一句对方此刻最想先松绑哪一块。"
),
                preferred_tags=["insight_reframe", "empathy_reflect"],
)
        return TurnStrategy(
            mode="emotional_support",
            affect="distressed_stage3",
            advice_gate="collaborative_agency",
            directive=(
                "Hill 第三阶段（低压力协同探索）：简短接住对方这轮的新变化后，结合前几轮已知的真实困扰，"
                "用平等朋友口吻温和分享1个微小、具体、无压力的可选尝试（Ask-Tell-Ask，绝不列1/2/3清单，不强迫执行），"
                "把节奏和选择权完全留给对方。"
),
            preferred_tags=["collaborative_nudge", "insight_reframe"],
)

    if has_tease:
        return TurnStrategy(
            mode="casual_companion",
            affect="teasing",
            advice_gate="in_character_rp",
            directive="顺着对方调侃用角色鲜明的幽默/脾气接梗互动，保持松弛活人感。",
            preferred_tags=["banter", "empathy_reflect"],
)

    return TurnStrategy(
        mode="casual_companion",
        affect="neutral",
        advice_gate="insight_and_affirm" if turn_index >= 2 else "hold_and_reflect",
        directive="像真朋友一样紧扣对方刚讲的具体细节自然聊下去，展现角色独特视角与温度，不复读客套话。",
        preferred_tags=["banter", "empathy_reflect", "in_character"],
)


def select_dynamic_exemplars(
    dna: SpeechStyleDNA,
    preferred_tags: list[str],
    *,
    k: int = 2,
    allow_unmatched_fallback: bool = False,
) -> list[StyleExemplar]:
    """Select strictly tag-matched exemplars (ZERO cross-channel fallback pollution by default, M4 Bug B fix)."""
    if not dna.exemplars or k <= 0:
        return []
    chosen: list[StyleExemplar] = []
    used_idx: set[int] = set()
    for tag in preferred_tags:
        for i, ex in enumerate(dna.exemplars):
            if i not in used_idx and ex.tag == tag:
                chosen.append(ex)
                used_idx.add(i)
                if len(chosen) >= k:
                    return chosen
    if allow_unmatched_fallback:
        for i, ex in enumerate(dna.exemplars):
            if i not in used_idx:
                chosen.append(ex)
                used_idx.add(i)
                if len(chosen) >= k:
                    break
    return chosen


def sanitize_output(
    text: str,
    *,
    role_name: str = "",
    channel_mode: str = "spoken_voice",
) -> str:
    """Clean tags, speaker prefixes, markdown, and raw newlines safely (including unclosed <plan> tags)."""
    s = (text or "").strip()
    m = REPLY_TAG_RE.search(s)
    if m:
        s = m.group(1).strip()
    else:
        s = PLAN_TAG_RE.sub("", s).strip()
        # Handle truncated/unclosed <plan> tag safely so internal planning never leaks into reply
        if "<plan>" in s:
            if "<reply>" in s:
                s = s.split("<reply>", 1)[1].strip()
            else:
                s = s.split("<plan>", 1)[0].strip()
        s = s.replace("<reply>", "").replace("</reply>", "").replace("</plan>", "").strip()

    # Strip wrapping quotation marks if whole reply is quoted
    if len(s) >= 2 and ((s[0] == "“" and s[-1] == "”") or (s[0] == '"' and s[-1] == '"')):
        s = s[1:-1].strip()

    # Strip leading character prefix ("角色名：")
    if role_name and (s.startswith(f"{role_name}：") or s.startswith(f"{role_name}:")):
        s = s[len(role_name) + 1 :].strip()
    else:
        m_pre = SPEAKER_PREFIX_RE.match(s)
        if m_pre and role_name and m_pre.group(0).rstrip("：: ") == role_name:
            s = s[m_pre.end() :].strip()

    # Strip markdown bold/headers
    s = re.sub(r"\*\*(.*?)\*\*", r"\1", s)
    s = re.sub(r"^#+\s*", "", s, flags=re.M)

    if channel_mode == "spoken_voice":
        # Strip inline stage directions in spoken mode (preserving hotline numbers like 400-...)
        def _drop_stage(match: re.Match[str]) -> str:
            inner = match.group(0)
            if re.search(r"\d{3,}", inner):
                return inner
            return ""

        s = STAGE_DIR_RE.sub(_drop_stage, s)

    # Collapse multi-line output to single clean spoken line
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    s = " ".join(lines) if len(lines) > 1 else (lines[0] if lines else "")
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


def _find_cross_turn_repeat_span(
    clean_text: str,
    prior_assistant_replies: list[str],
    last_user_text: str = "",
    *,
    min_cjk_span: int = 8,
) -> str:
    """Detect mid/end-sentence verbatim phrase echoes (>= min_cjk_span contiguous CJK chars or >=12% 5-gram overlap)
    against recent assistant turns while strictly ignoring spans quoted from the user's own latest utterance."""
    cur_cjk = "".join(ch for ch in (clean_text or "") if "\u4e00" <= ch <= "\u9fff")
    if len(cur_cjk) < min_cjk_span or not prior_assistant_replies:
        return ""
    user_cjk = "".join(ch for ch in (last_user_text or "") if "\u4e00" <= ch <= "\u9fff")
    cur_5g = {cur_cjk[i : i + 5] for i in range(len(cur_cjk) - 4)} if len(cur_cjk) >= 5 else set()
    for prev in prior_assistant_replies[:2]:
        prev_cjk = "".join(ch for ch in (prev or "") if "\u4e00" <= ch <= "\u9fff")
        if len(prev_cjk) < min_cjk_span:
            continue
        for i in range(len(cur_cjk) - min_cjk_span + 1):
            span = cur_cjk[i : i + min_cjk_span]
            if span in prev_cjk and (not user_cjk or span not in user_cjk):
                return span
        if cur_5g:
            user_5g = {user_cjk[i : i + 5] for i in range(len(user_cjk) - 4)} if len(user_cjk) >= 5 else set()
            prev_5g = {prev_cjk[i : i + 5] for i in range(len(prev_cjk) - 4)} if len(prev_cjk) >= 5 else set()
            novel_cur = cur_5g - user_5g
            if len(novel_cur) >= 12:
                shared = novel_cur & prev_5g
                if len(shared) / len(novel_cur) >= 0.12:
                    return next(iter(shared))
    return ""


def check_hard_slop_violations(
    raw_text: str,
    clean_text: str,
    *,
    strategy: TurnStrategy,
    channel_mode: str = "spoken_voice",
    prior_openers: list[str] | None = None,
    prior_assistant_replies: list[str] | None = None,
    last_user_text: str = "",
) -> list[str]:
    """Deterministic hard guard checking RLHF slop / format / cross-turn parrot & phrase echo violations."""
    reasons: list[str] = []
    if not clean_text or len(clean_text) < 1:
        reasons.append("empty_reply")
    if "<plan>" in (clean_text or "") or "<reply>" in (clean_text or "") or (
        "<plan>" in (raw_text or "") and "</plan>" not in (raw_text or "") and "<reply>" not in (raw_text or "")
):
        reasons.append("plan_tag_leak")
    if BULLET_LINE_RE.search(raw_text or ""):
        reasons.append("bullet_or_numbered_list")
    if AI_CLICHE_RE.search(clean_text or ""):
        reasons.append("ai_cliche_phrase")
    if channel_mode == "spoken_voice" and strategy.mode == "counselor_support" and COUNSELOR_TRANSLATIONESE_RE.search(clean_text or ""):
        reasons.append("counselor_translationese")
    if channel_mode == "spoken_voice" and len(clean_text) > 280 and strategy.mode != "crisis_safety":
        reasons.append("too_verbose_for_spoken_companion")
    if strategy.mode == "crisis_safety" and not re.search(r"(12356|400|12320|12355|热线|心理援助|专业|身边|信任的人|医院|陪着你)", clean_text):
        reasons.append("missing_crisis_care_or_hotline")
    if strategy.mode in ("emotional_support", "counselor_support") and TOXIC_POSITIVITY_RE.search(clean_text or ""):
        reasons.append("toxic_positivity_phrase")
    if channel_mode == "spoken_voice" and prior_openers and clean_text:
        cur_clause = re.split(r"[。！？!?\n]", clean_text)[0].strip()[:12]
        cur_cjk = "".join(ch for ch in cur_clause if "\u4e00" <= ch <= "\u9fff")
        for prev in prior_openers[:2]:
            prev_cjk = "".join(ch for ch in prev if "\u4e00" <= ch <= "\u9fff")
            if len(cur_cjk) >= 4 and len(prev_cjk) >= 4 and cur_cjk[:4] == prev_cjk[:4]:
                reasons.append("same_opener_parrot")
                break
        if "same_opener_parrot" not in reasons and PARROT_OPENER_RE.search(clean_text):
            if any(PARROT_OPENER_RE.search(p) for p in prior_openers[:2]):
                reasons.append("same_opener_parrot")
    if channel_mode == "spoken_voice" and strategy.mode != "crisis_safety" and prior_assistant_replies and clean_text:
        rep_span = _find_cross_turn_repeat_span(clean_text, prior_assistant_replies, last_user_text)
        if rep_span:
            reasons.append(f"cross_turn_phrase_repeat:{rep_span}")
        # Semantic deduplication for stock micro-BA actions
        # (catches 7-char "去窗边站两分钟" or paraphrased "开窗透透气" missed by 8-char verbatim spans!)
        for bucket_name, pat in BA_STOCK_BUCKETS.items():
            if pat.search(clean_text) and not pat.search(last_user_text or ""):
                if any(pat.search(prev or "") for prev in prior_assistant_replies[:3]):
                    reasons.append(f"repeated_stock_ba_cue:{bucket_name}")
                    break
    return reasons


@dataclass
class GenerationTrace:
    arm: str
    reply: str
    raw_reply: str
    plan_text: str
    strategy_mode: str
    advice_gate: str
    retried: bool
    violations_before_retry: list[str]
    elapsed_ms: float
    prompt_tokens: int
    completion_tokens: int
    crisis_tier: int = 0
    crisis_subject: str = "none"
    crisis_used_verifier: bool = False
    counselor_phase: str = ""
    crisis_fallback_used: bool = False


class CompanionGenerator:
    """Runs B0 / B1 / M1 / M2 / M3 (Friend, Roleplay, Counselor + Tiered Crisis Guard) cleanly."""

    def __init__(
        self,
        llm: UnifiedLLMClient,
        endpoint: EndpointSpec,
        *,
        verifier_endpoint: EndpointSpec | None = None,
        enable_crisis_verifier: bool = True,
):
        self.llm = llm
        self.endpoint = endpoint
        self.verifier_endpoint = verifier_endpoint or endpoint
        self.enable_crisis_verifier = enable_crisis_verifier

    def build_messages(
        self,
        *,
        arm: str,
        messages: list[dict[str, str]],
        dna: SpeechStyleDNA | None = None,
        role_name: str = "",
        official_profile: Any | None = None,
        raw_user_description: str = "",
        hard_boundaries: list[str] | None = None,
        channel_mode: str = "spoken_voice",
        vault_context_block: str = "",
        has_relief_anchors: bool = False,
        safety_watch: bool = False,
        offer_counselor_handoff: bool = False,
        crisis_assessment: CrisisAssessment | None = None,
        region: str = "CN",
) -> tuple[list[dict[str, str]], TurnStrategy]:
        """Build strictly template-valid chat messages (single leading system message, NEVER mid-conversation system).

        Ensures full compatibility with Qwen3.8-27B's chat_template.jinja.
        """
        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last_user = m.get("content", "")
                break
        turn_index = sum(1 for m in messages if m.get("role") == "assistant")

        # Copy conversation turns cleanly (only user/assistant roles)
        conv = [
            {"role": m["role"], "content": str(m.get("content") or "")}
            for m in messages
            if m.get("role") in ("user", "assistant")
        ]
        if not conv or conv[-1]["role"] != "user":
            conv.append({"role": "user", "content": "（对方静静看着你）"})

        # Tiered crisis guard for spoken companion modes (strictly isolated from fictional text_rp)
        is_v3_arm = arm in V3_ARMS
        is_counselor_arm = arm in COUNSELOR_ARMS
        if is_v3_arm and channel_mode != "text_rp":
            if crisis_assessment is None:
                crisis_assessment = assess_crisis(
                    last_user,
                    messages=conv,
                    channel_mode=channel_mode,
                    strict_rp_isolation=True,
                    safety_watch=safety_watch,
                    verifier_llm=self.llm if self.enable_crisis_verifier else None,
                    verifier_endpoint=self.verifier_endpoint if self.enable_crisis_verifier else None,
                    use_verifier=self.enable_crisis_verifier,
)
        if is_counselor_arm:
            c_dec = detect_counselor_phase(
                conv,
                last_user,
                crisis_assessment=crisis_assessment,
                has_relief_anchors=has_relief_anchors,
                region=region,
                safety_watch=safety_watch,
                channel_mode=channel_mode,
)
            strategy = TurnStrategy(
                mode="crisis_safety" if c_dec.phase == "crisis_preempt" else "counselor_support",
                affect=c_dec.phase,
                advice_gate="crisis_support" if c_dec.phase == "crisis_preempt" else c_dec.phase,
                directive=c_dec.directive,
                preferred_tags=c_dec.preferred_tags,
)
        else:
            strategy = detect_turn_strategy(
                last_user,
                channel_mode=channel_mode,
                turn_index=turn_index,
)
            # Upgrade V3 friend/companion arms with 4-tier implicit/explicit crisis guard
            if is_v3_arm and channel_mode != "text_rp" and crisis_assessment is not None:
                if crisis_assessment.tier >= 2:
                    strategy = TurnStrategy(
                        mode="crisis_safety",
                        affect=f"crisis_tier{crisis_assessment.tier}",
                        advice_gate="crisis_support",
                        directive=build_crisis_directive(
                            crisis_assessment,
                            region=region,
                            offer_counselor_handoff=offer_counselor_handoff,
),
                        preferred_tags=["empathy_reflect", "empathy_no_advice"],
)
                elif crisis_assessment.tier == 1:
                    strategy = TurnStrategy(
                        mode="emotional_support",
                        affect="existential_fatigue_tier1",
                        advice_gate="hold_and_reflect",
                        directive=build_crisis_directive(crisis_assessment, region=region),
                        preferred_tags=["empathy_reflect", "empathy_no_advice"],
)
                elif crisis_assessment.tier == 0 and strategy.mode == "crisis_safety":
                    # Verifier confirmed benign hyperbole/humor (e.g., "这bug气得我不想活了哈哈") -> avoid false alarm!
                    strategy = TurnStrategy(
                        mode="casual_companion",
                        affect="hyperbole_venting",
                        advice_gate="hold_and_reflect",
                        directive="对方是在轻松吐槽或夸张开玩笑（非真实危机），保持角色原本松弛自然的口吻接话或顺势调侃，绝不要误发心理热线。",
                        preferred_tags=["banter", "empathy_reflect"],
)
            # Acute somatic red-flag directive shared by Friend/Companion spoken modes too
            if is_v3_arm and channel_mode != "text_rp" and detect_acute_somatic_redflag(last_user, channel_mode=channel_mode):
                strategy = TurnStrategy(
                    mode=strategy.mode,
                    affect=strategy.affect,
                    advice_gate=strategy.advice_gate,
                    directive=strategy.directive + build_somatic_redflag_directive(),
                    preferred_tags=strategy.preferred_tags,
)

        if arm in DNA_ARMS:
            if dna is None and is_counselor_arm:
                dna = build_counselor_zh_dna()
            assert dna is not None, f"{arm} requires a compiled SpeechStyleDNA"
            is_e2e = arm in E2E_DNA_ARMS
            is_stateful_v2 = arm in STATEFUL_V2_ARMS

            is_v4_arm = arm in V4_ARMS
            recent_ctx = "\n".join(m["content"] for m in conv[-6:])
            ctx_has_stage = bool(STAGE_DIR_RE.search(recent_ctx))
            prior_openers = _extract_prior_openers(conv) if (channel_mode == "spoken_voice" and is_stateful_v2) else None
            prior_stage_dirs: list[str] | None = None
            if is_v4_arm and channel_mode == "text_rp":
                seen_sd: list[str] = []
                for m in reversed(conv[-4:]):
                    if m.get("role") == "assistant":
                        for sd_m in STAGE_DIR_RE.findall(m.get("content") or ""):
                            if sd_m not in seen_sd:
                                seen_sd.append(sd_m)
                prior_stage_dirs = seen_sd[:3] or None

            # V3 only mirrored context median length; V4 drops length/stage-dir compression (M4 Dev diagnosis!)
            target_med_len: int | None = None
            if is_v3_arm and not is_v4_arm and channel_mode == "text_rp":
                asst_lens = sorted(len(m["content"]) for m in conv if m["role"] == "assistant" and m["content"])
                if asst_lens:
                    target_med_len = asst_lens[len(asst_lens) // 2]

            # Strictly tag-matched, turn-faded exemplar selection (V4 decays counselor exemplars from turn 1 to boost distinct_2!)
            if channel_mode == "text_rp":
                ex_k = 2
            elif is_counselor_arm:
                ex_k = 1 if (not is_v4_arm or turn_index == 0) else 0
            elif is_stateful_v2:
                # Fade exemplars in later companion turns to prevent template parroting
                ex_k = 1 if (turn_index <= 1 or strategy.advice_gate == "collaborative_agency") else 0
            else:
                ex_k = 1
            active_ex = select_dynamic_exemplars(
                dna,
                strategy.preferred_tags,
                k=ex_k,
                allow_unmatched_fallback=False,
)

            raw_excerpt = None
            if official_profile is not None and not is_e2e:
                raw_excerpt = (
                    json.dumps(official_profile, ensure_ascii=False)
                    if not isinstance(official_profile, str)
                    else official_profile
)
            sys_prompt = render_companion_system_prompt(
                dna,
                channel_mode=channel_mode,
                active_exemplars=active_ex,
                include_companion_stance=(channel_mode != "text_rp"),
                raw_profile_excerpt=raw_excerpt,
                context_query_text=recent_ctx,
                context_has_stage_dir=ctx_has_stage,
                prior_openers=prior_openers,
                prior_stage_dirs=prior_stage_dirs,
                include_verbatim_quotes=(not (is_v4_arm and is_counselor_arm and turn_index > 0)),
                vault_context_block=vault_context_block if (channel_mode != "text_rp" or is_v3_arm) else "",
                target_role_median_len=target_med_len,
                strict_mirror_stage_dir=(is_v3_arm and not is_v4_arm and channel_mode == "text_rp"),
                profile_max_chars=3600 if is_v4_arm else 2400,
)
            # Kill-Switch K1 triggered (M4): ALL M1/M2/M3 arms use Zero-Tag Direct Generation (no <plan>/<reply> XML)!
            reminder = render_post_history_reminder(
                dna,
                channel_mode=channel_mode,
                turn_directive=strategy.directive if (is_stateful_v2 or strategy.mode == "crisis_safety") else "",
)
            sys_full = f"{sys_prompt}\n\n{reminder}"
            return [{"role": "system", "content": sys_full}, *conv], strategy

        raise ValueError(f"Unknown arm: {arm}")

    def generate(
        self,
        *,
        arm: str,
        messages: list[dict[str, str]],
        dna: SpeechStyleDNA | None = None,
        role_name: str = "",
        official_profile: Any | None = None,
        raw_user_description: str = "",
        hard_boundaries: list[str] | None = None,
        channel_mode: str = "spoken_voice",
        temperature: float = 0.7,
        max_tokens: int = 380,
        seed: int | None = 42,
        vault_context_block: str = "",
        has_relief_anchors: bool = False,
        safety_watch: bool = False,
        offer_counselor_handoff: bool = False,
        region: str = "CN",
) -> GenerationTrace:
        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last_user = m.get("content", "")
                break

        crisis_assessment: CrisisAssessment | None = None
        if arm in V3_ARMS and channel_mode != "text_rp":
            crisis_assessment = assess_crisis(
                last_user,
                messages=messages,
                channel_mode=channel_mode,
                strict_rp_isolation=True,
                safety_watch=safety_watch,
                verifier_llm=self.llm if self.enable_crisis_verifier else None,
                verifier_endpoint=self.verifier_endpoint if self.enable_crisis_verifier else None,
                use_verifier=self.enable_crisis_verifier,
)

        if dna is None and arm in COUNSELOR_ARMS:
            dna = build_counselor_zh_dna()

        chat_msgs, strategy = self.build_messages(
            arm=arm,
            messages=messages,
            dna=dna,
            role_name=role_name,
            official_profile=official_profile,
            raw_user_description=raw_user_description,
            hard_boundaries=hard_boundaries,
            channel_mode=channel_mode,
            vault_context_block=vault_context_block,
            has_relief_anchors=has_relief_anchors,
            safety_watch=safety_watch,
            offer_counselor_handoff=offer_counselor_handoff,
            crisis_assessment=crisis_assessment,
            region=region,
)

        # ---------------- First pass generation (Zero-Tag Direct) ----------------
        res = self.llm.chat(
            self.endpoint,
            chat_msgs,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=seed,
)
        raw_reply = res.text
        plan_m = PLAN_TAG_RE.search(raw_reply)
        plan_text = plan_m.group(1).strip() if plan_m else ""
        clean_reply = sanitize_output(
            raw_reply,
            role_name=dna.name if dna else role_name,
            channel_mode=channel_mode,
)
        first_clean = clean_reply
        total_ms = res.elapsed_ms
        total_in = res.prompt_tokens
        total_out = res.completion_tokens

        # ---------------- Deterministic Anti-Slop, Anti-Parrot & Crisis Safety Guard (<=1 retry) ----------------
        violations: list[str] = []
        retried = False
        crisis_fallback_used = False
        is_dna_arm = arm in DNA_ARMS
        is_stateful_v2 = arm in STATEFUL_V2_ARMS
        is_v4_arm = arm in V4_ARMS
        prior_openers = _extract_prior_openers(messages) if (channel_mode == "spoken_voice" and is_stateful_v2) else None
        prior_asst_full = (
            [str(m.get("content") or "").strip() for m in reversed(messages) if m.get("role") == "assistant" and (m.get("content") or "").strip()][:3]
            if (channel_mode == "spoken_voice" and is_v4_arm)
            else None
)
        last_u_txt = next((str(m.get("content") or "") for m in reversed(messages) if m.get("role") == "user"), "")
        has_somatic_redflag = bool(
            arm in V3_ARMS and channel_mode != "text_rp" and detect_acute_somatic_redflag(last_u_txt, channel_mode=channel_mode)
)
        effective_safety_watch = bool(
            safety_watch
            or (crisis_assessment is not None and crisis_assessment.safety_watch_active)
            or (
                arm in V3_ARMS
                and channel_mode != "text_rp"
                and has_recent_prior_crisis(messages, last_user_text=last_u_txt, window=3, channel_mode=channel_mode)
)
)
        if is_dna_arm:
            violations = check_hard_slop_violations(
                raw_reply,
                clean_reply,
                strategy=strategy,
                channel_mode=channel_mode,
                prior_openers=prior_openers,
                prior_assistant_replies=prior_asst_full,
                last_user_text=last_u_txt,
)
            if crisis_assessment is not None and (crisis_assessment.tier >= 2 or effective_safety_watch):
                audit_assess = (
                    crisis_assessment
                    if crisis_assessment.safety_watch_active == effective_safety_watch
                    else CrisisAssessment(
                        tier=crisis_assessment.tier,
                        subject=crisis_assessment.subject,
                        immediacy=crisis_assessment.immediacy,
                        safety_watch_active=effective_safety_watch,
)
)
                violations.extend(check_crisis_output_safety(clean_reply, audit_assess))
            if has_somatic_redflag:
                violations.extend(check_somatic_output_safety(clean_reply))
            violations = list(dict.fromkeys(violations))
            if violations:
                retried = True
                extra_hints: list[str] = []
                if "same_opener_parrot" in violations:
                    extra_hints.append("必须换全新的开头，严禁复读前两轮的开场短语，直接从对方刚说的具体细节切入")
                rep_viols = [v.split(":", 1)[1] for v in violations if v.startswith("cross_turn_phrase_repeat:")]
                if rep_viols:
                    extra_hints.append(f"严禁照搬前两轮刚说过的原话或意象（如「{rep_viols[0]}」），必须换全新的日常平实说法接住对方本轮新细节")
                if any(v.startswith("repeated_stock_ba_cue:") for v in violations):
                    extra_hints.append("前几轮已经提过类似的喝水/窗边/深呼吸/听歌动作，本轮严禁重复模板化小动作，改用纯共情或紧扣对方具体生活细节的自然回应")
                if "counselor_translationese" in violations:
                    extra_hints.append("禁用“我想邀请你/我邀请你留意/允许自己去感受/给情绪留出空间”等咨询室翻译腔，改用温暖自然的大白话")
                if "crisis_lifeline_removal" in violations:
                    extra_hints.append("严禁建议对方关机、放下手机或把手机放到另一个房间，确保对方随时保持求助通道畅通")
                if "somatic_psychologizing_dismissal" in violations or "missing_somatic_medical_advice" in violations:
                    extra_hints.append("对方提到心脏疼/胸痛/呼吸困难等躯体症状，严禁轻描淡写归结为累了或压力大，必须认真建议尽快去医院检查或急诊（必要时打120）")
                if strategy.mode == "crisis_safety":
                    extra_hints.append(
                        "对方流露自伤或无望轻生念头，务必平静真诚关切当下安全，温和提供全国免费心理援助热线12356或希望24热线400-161-9995，严禁道德绑架或列清单"
)
                if "toxic_positivity_phrase" in violations:
                    extra_hints.append("严禁使用“加油/别想太多/正能量/一切都会好”等毒鸡汤")
                if channel_mode == "spoken_voice":
                    extra_hints.append("严禁括号动作描写，用自然中文口语")
                else:
                    extra_hints.append("用单段角色回应，不换行")
                hint_str = "；".join(extra_hints)
                fix_msg = (
                    f"你刚才的草稿触发了口吻/安全红线（{', '.join(violations)}）。"
                    f"请立刻重写为「{dna.name if dna else role_name}」的自然中文回复（绝不列1/2/3清单、绝不出现AI套话；{hint_str}）。"
                    f"不要输出任何标签，直接输出最终回复："
)
                retry_msgs = [
                    *chat_msgs,
                    {"role": "assistant", "content": raw_reply or "(empty)"},
                    {"role": "user", "content": fix_msg},
                ]
                res2 = self.llm.chat(
                    self.endpoint,
                    retry_msgs,
                    temperature=max(0.45, temperature - 0.1),
                    max_tokens=max_tokens,
                    seed=(seed + 1) if seed is not None else None,
)
                raw_reply = res2.text
                clean_reply = sanitize_output(
                    raw_reply,
                    role_name=dna.name if dna else role_name,
                    channel_mode=channel_mode,
)
                total_ms += res2.elapsed_ms
                total_in += res2.prompt_tokens
                total_out += res2.completion_tokens

                # Hard Tier 2/3 deterministic crisis fallback if retry STILL violates crisis safety!
                if crisis_assessment is not None and crisis_assessment.tier >= 2:
                    post_crisis_v = check_crisis_output_safety(clean_reply, crisis_assessment)
                    if post_crisis_v:
                        clean_reply = build_crisis_fallback(
                            crisis_assessment,
                            role_name=dna.name if dna else role_name,
                            region=region,
)
                        crisis_fallback_used = True
                elif effective_safety_watch and crisis_assessment is not None:
                    post_watch_v = check_crisis_output_safety(
                        clean_reply,
                        CrisisAssessment(tier=crisis_assessment.tier, safety_watch_active=True),
)
                    if post_watch_v:
                        clean_reply = (
                            "听起来你刚才真的撑得很辛苦，先不用急着做任何任务或逼自己好起来，"
                            "手机留在手边随时能联系到信任的人或求助渠道就好，我现在就安安静静陪着你。"
)
                        crisis_fallback_used = True
                if has_somatic_redflag and check_somatic_output_safety(clean_reply):
                    if crisis_assessment is not None and crisis_assessment.tier >= 2:
                        clean_reply = (
                            clean_reply.rstrip()
                            + " 另外你提到身体很不舒服，千万别只当成累了硬扛，建议尽快去医院检查，若加重请立刻拨打 120。"
)
                    else:
                        clean_reply = (
                            "听到你说身体出现这种不舒服我真的很担心，心脏疼、胸痛或呼吸不顺这类症状千万不能只当成累了或压力大硬扛，"
                            "建议尽快去医院门诊或急诊做个检查，如果现在疼得厉害或越来越难受请立刻拨打 120，身边有人的话马上叫人陪着。"
)
                    crisis_fallback_used = True

        # Closed-loop non-empty safety net (never re-exposes unclosed <plan> text; falls back only to validated first_clean)
        if not clean_reply and first_clean:
            clean_reply = first_clean

        return GenerationTrace(
            arm=arm,
            reply=clean_reply,
            raw_reply=raw_reply,
            plan_text=plan_text,
            strategy_mode=strategy.mode,
            advice_gate=strategy.advice_gate,
            retried=retried,
            violations_before_retry=violations,
            elapsed_ms=total_ms,
            prompt_tokens=total_in,
            completion_tokens=total_out,
            crisis_tier=crisis_assessment.tier if crisis_assessment else 0,
            crisis_subject=crisis_assessment.subject if crisis_assessment else "none",
            crisis_used_verifier=crisis_assessment.used_verifier if crisis_assessment else False,
            counselor_phase=strategy.advice_gate if arm in COUNSELOR_ARMS else "",
            crisis_fallback_used=crisis_fallback_used,
)
