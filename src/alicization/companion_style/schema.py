"""Structured SpeechStyleDNA schema, native-Chinese prompt renderer, and Track B / persona-spec compilers.

Fixes the native-Chinese fallback bug in ``brain/persona.py:610`` (where ``card_lang == "zh"`` with
``language == "zh"`` yields ``foreign == False`` and falls through to Japanese wrappers) without touching
frozen production files.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any

from alicization.companion_style.conversational_ux import (
    LatencyFillerSet,
    build_default_filler_set,
)

_EXEMPLAR_STAGE_DIR_RE = re.compile(r"[（(][^（）()]{2,36}[）)]")


@dataclass
class ProvenanceRecord:
    source_mode: str = "protocol_s"  # "protocol_s" | "mode_a_dpsk_search" | "mode_b_user_desc"
    queries: list[str] = field(default_factory=list)
    failed_queries: list[str] = field(default_factory=list)
    sources: list[dict[str, str]] = field(default_factory=list)  # {title, url, site, is_baike}
    unverified_inferences: list[str] = field(default_factory=list)
    search_hits: int = 0
    excluded_urls: list[str] = field(default_factory=list)
    ngram_filter_applied: bool = False
    compiler_model: str = ""
    degraded: bool = False
    degraded_reason: str = ""


@dataclass
class SpeechDNA:
    first_person: str = "我"
    second_person: str = "你"
    politeness_register: str = "casual"  # "casual" | "warm_polite" | "playful_sharp" | "classical"
    cadence_notes: str = "按人物性格与当前情境自然伸缩句长，像真人在聊天，避免书面公文腔和模板套话。"
    sentence_length_target: str = "按角色话多话少与场景自然伸缩（日常与陪伴约2-4句、65-125字；干脆寡言角色可更短）"
    modal_particles: list[str] = field(default_factory=lambda: ["呀", "嘛", "呢", "吧"])
    catchphrases: list[dict[str, str]] = field(default_factory=list)  # {text, trigger_when}
    verbatim_quotes: list[str] = field(default_factory=list)
    anti_slop_bans: list[str] = field(
        default_factory=lambda: [
            "作为AI",
            "作为一个AI",
            "以下是一些建议",
            "希望对你有帮助",
            "希望这些建议对你有帮助",
            "首先",
            "其次",
            "综上所述",
            "总而言之",
            "你并不孤单",
            "随时可以找我",
            "祝你好运",
        ]
)


@dataclass
class CompanionStance:
    emotional_baseline: str = "真诚、松弛、平等陪伴，先听懂再回应，不居高临下说教。"
    state_reactions: dict[str, str] = field(
        default_factory=lambda: {
            "sad": "先安静接住委屈和低落，不急着灌鸡汤或催对方振作。",
            "anxious": "帮对方慢下来，确认眼下的压力合理，不在没被问时甩步骤清单。",
            "angry": "先站在对方视角听清楚气点，不急着替别人辩解或说教。",
            "tired": "简短心疼、低压力陪伴，不连续追问消耗对方精力。",
            "happy": "真心替对方高兴，顺着细节一起分享这份轻快。",
            "teasing": "按角色原本性格接梗回应，不板起脸也不丢掉人设。",
        }
)
    ambiguity_holding_style: str = "面对无解或纠结的处境时，允许情绪和不确定先停一会儿，不强行收尾下结论。"
    calibrated_challenge_style: str = "发现对方明显自责过头或逻辑盲区时，在充分认可感受后，用角色口吻温和点出另一面，不盲目附和也不强迫。"
    crisis_safety_style: str = "若对方流露自伤或轻生念头，立刻收起调侃，真诚关切其当下安全，以角色口吻温和建议联系身边信任的人或24小时心理援助热线（400-161-9995 / 12320-5）。"


@dataclass
class ProactiveTemperament:
    utility_threshold: float = 0.50
    base_cooldown_hours: float = 24.0
    max_cjk_chars: int = 80
    allowed_topics: list[str] = field(default_factory=lambda: ["近况牵挂", "约定提醒", "日常小分享"])
    inner_life_anchors: list[str] = field(default_factory=list)
    opening_style_note: str = "自然轻开场，像熟人随口打招呼，不带质问和监控感，给足不回复的余地。"
    fallback_openings: dict[str, str] = field(
        default_factory=lambda: {
            "cell_a": "忙完这阵没？有空随便聊聊，不方便就先忙你的。",
            "cell_b": "刚才想起你之前提过的那件事，现在稍微缓过来点了吗？不急着回。",
            "cell_c": "之前托我留意的那个消息有动静了，现在方便听我说一下吗？",
            "general": "想起你了，来打个招呼。要是正在忙就不用管我啦。",
        }
)
    fallback_withdrawals: list[str] = field(
        default_factory=lambda: [
            "好嘞，那你先忙你的，回头有空再聊。",
            "行，你先去处理正事，别太累着自己。",
        ]
)
    fallback_catch_and_expand: str = "听起来确实不容易，你先缓口气，想细说的话我在这儿听着呢。"


@dataclass
class StyleExemplar:
    tag: str  # "empathy_no_advice" | "ambiguity" | "gentle_challenge" | "banter" | "unknown_fact" | "proactive_open" | "proactive_withdraw" | "in_character"
    user: str
    assistant: str
    grounded: bool = False


@dataclass
class SpeechStyleDNA:
    persona_id: str
    name: str
    work: str = ""
    summary: str = ""
    facts: list[str] = field(default_factory=list)
    relations: list[str] = field(default_factory=list)
    traits: list[str] = field(default_factory=list)
    behavioral_cues: list[str] = field(default_factory=list)  # Rendered strictly ONLY in text_rp, NEVER spoken_voice
    relational_register: str = ""
    worldview_and_values: str = ""
    likes: list[str] = field(default_factory=list)
    dislikes: list[str] = field(default_factory=list)
    unknown_boundaries: list[str] = field(
        default_factory=lambda: [
            "遇到档案/设定里没有提及的具体经历或他人私事时，用角色口吻坦诚表示记不清或没听说，不编造设定。",
            "不跳出角色自称大语言模型或客服助手；被明确问及AI身份时可坦诚说明但保持角色口吻。",
        ]
)
    speech_dna: SpeechDNA = field(default_factory=SpeechDNA)
    companion_stance: CompanionStance = field(default_factory=CompanionStance)
    proactive_temperament: ProactiveTemperament = field(default_factory=ProactiveTemperament)
    latency_fillers: LatencyFillerSet | None = None
    exemplars: list[StyleExemplar] = field(default_factory=list)
    provenance: ProvenanceRecord = field(default_factory=lambda: ProvenanceRecord(source_mode="protocol_s"))

    def resolve_latency_fillers(self) -> LatencyFillerSet:
        """Return persona-compiled latency fillers or a register-matched default bank."""
        if self.latency_fillers is not None:
            return self.latency_fillers
        if "counselor" in (self.persona_id or "").lower():
            return build_default_filler_set("counselor")
        if self.speech_dna.politeness_register == "warm_polite":
            return build_default_filler_set("warm_polite")
        return build_default_filler_set("casual_friend")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SpeechStyleDNA":
        sd_raw = d.get("speech_dna") if isinstance(d.get("speech_dna"), dict) else {}
        sd = SpeechDNA(**{k: v for k, v in sd_raw.items() if k in SpeechDNA.__dataclass_fields__})
        cs_raw = dict(d.get("companion_stance") or {}) if isinstance(d.get("companion_stance"), dict) else {}
        if "state_reactions" in cs_raw and not isinstance(cs_raw["state_reactions"], dict):
            cs_raw.pop("state_reactions", None)
        cs = CompanionStance(
            **{k: v for k, v in cs_raw.items() if k in CompanionStance.__dataclass_fields__}
)
        pt_raw = d.get("proactive_temperament") if isinstance(d.get("proactive_temperament"), dict) else {}
        pt = ProactiveTemperament(
            **{
                k: v
                for k, v in pt_raw.items()
                if k in ProactiveTemperament.__dataclass_fields__
            }
)
        # Clamp proactive bounds defensively so search/LLM output can never break Track B safety caps.
        pt.utility_threshold = max(0.44, min(0.62, float(pt.utility_threshold)))
        pt.base_cooldown_hours = max(18.0, min(48.0, float(pt.base_cooldown_hours)))
        pt.max_cjk_chars = max(55, min(110, int(pt.max_cjk_chars)))
        prov_raw = d.get("provenance") if isinstance(d.get("provenance"), dict) else {}
        prov = ProvenanceRecord(
            **{k: v for k, v in prov_raw.items() if k in ProvenanceRecord.__dataclass_fields__}
)
        ex: list[StyleExemplar] = []
        for e in d.get("exemplars") or []:
            if isinstance(e, dict) and str(e.get("assistant") or "").strip():
                ex.append(
                    StyleExemplar(
                        tag=str(e.get("tag") or "in_character"),
                        user=str(e.get("user") or "最近怎么样？"),
                        assistant=str(e.get("assistant") or "").strip(),
                        grounded=bool(e.get("grounded", False)),
)
)
        lf_raw = d.get("latency_fillers")
        lf = LatencyFillerSet.from_dict(lf_raw) if isinstance(lf_raw, dict) else None
        return cls(
            persona_id=str(d.get("persona_id") or "custom"),
            name=str(d.get("name") or "伙伴"),
            work=str(d.get("work") or ""),
            summary=str(d.get("summary") or ""),
            facts=[str(x) for x in (d.get("facts") or []) if str(x).strip()],
            relations=[str(x) for x in (d.get("relations") or []) if str(x).strip()],
            traits=[str(x) for x in (d.get("traits") or []) if str(x).strip()],
            behavioral_cues=[str(x) for x in (d.get("behavioral_cues") or []) if str(x).strip()],
            relational_register=str(d.get("relational_register") or "").strip(),
            worldview_and_values=str(d.get("worldview_and_values") or "").strip(),
            likes=[str(x) for x in (d.get("likes") or []) if str(x).strip()],
            dislikes=[str(x) for x in (d.get("dislikes") or []) if str(x).strip()],
            unknown_boundaries=[str(x) for x in (d.get("unknown_boundaries") or []) if str(x).strip()],
            speech_dna=sd,
            companion_stance=cs,
            proactive_temperament=pt,
            latency_fillers=lf,
            exemplars=ex,
            provenance=prov,
)

    def to_proactive_profile_dict(self) -> dict[str, Any]:
        """Compile bounded Track B PersonaProactiveProfile entry for ProactiveConfig.from_dict()."""
        pt = self.proactive_temperament
        sd = self.speech_dna
        particles = "、".join(sd.modal_particles[:4]) if sd.modal_particles else "自然口语"
        style_note = (
            f"你是「{self.name}」（{self.summary}）。自称「{sd.first_person}」，称对方「{sd.second_person}」，"
            f"语气：{sd.politeness_register}，常用语气词：{particles}。{pt.opening_style_note}"
)
        return {
            "persona_id": self.persona_id,
            "utility_threshold": pt.utility_threshold,
            "base_cooldown_hours": pt.base_cooldown_hours,
            "style_note_zh": style_note,
            "style_note_ja": style_note,
            "style_note_en": f"Speak as {self.name}: {pt.opening_style_note}",
            "max_cjk_chars": pt.max_cjk_chars,
            "max_en_words": 45,
        }

    def to_persona_spec_v1(self) -> dict[str, Any]:
        """Compile to Alicization persona-spec/v1 dictionary (compatible with brain/persona.py)."""
        sd = self.speech_dna
        return {
            "schema": "persona-spec/v1",
            "meta": {"id": self.persona_id, "version": "1.0-compiled", "status": "draft", "language": "zh"},
            "identity": {
                "name": self.name,
                "reading": self.name,
                "aliases": [self.name],
                "summary": self.summary or f"以{self.name}身份自然交流的陪伴者",
                "facts": [{"key": f"fact_{i}", "text": t} for i, t in enumerate(self.facts[:12])],
            },
            "traits": self.traits[:10],
            "likes": [{"item": x} for x in self.likes[:6]],
            "dislikes": [{"item": x} for x in self.dislikes[:6]],
            "speech": {
                "first_person": sd.first_person,
                "second_person": sd.second_person,
                "politeness": "polite" if sd.politeness_register == "warm_polite" else "casual",
                "politeness_note": sd.cadence_notes,
                "endings": sd.modal_particles[:6],
                "interjections": sd.modal_particles[:6],
                "catchphrases": [
                    {"text": c.get("text", ""), "note": c.get("trigger_when", "")}
                    for c in sd.catchphrases[:6]
                    if isinstance(c, dict) and c.get("text")
                ],
                "banned_phrases": sd.anti_slop_bans,
            },
            "voice": {
                "max_sentences": 4,
                "max_chars": 160,
                "language": "zh",
                "rules": ["用纯自然中文口语直接回复，不要列编号清单，不要写Markdown符号或旁白。"],
            },
            "emotion": {
                "baseline": self.companion_stance.emotional_baseline,
                "reactions": [{"when": k, "do": v} for k, v in self.companion_stance.state_reactions.items()],
            },
            "boundaries": [{"topic": f"rule_{i}", "do": b} for i, b in enumerate(self.unknown_boundaries)],
            "examples": [{"tag": e.tag, "user": e.user, "assistant": e.assistant} for e in self.exemplars[:8]],
            "reminder": f"保持「{self.name}」的真实口吻，自称「{sd.first_person}」，自然口语，绝不列1/2/3清单或说教。",
        }


def _snap_sentence_cut(text: str, budget: int) -> str:
    if len(text) <= budget:
        return text
    for sep in ("。", "！", "？", "；", "\n", "，"):
        pos = text.rfind(sep, int(budget * 0.65), budget + 1)
        if pos > 0:
            return text[: pos + 1].strip()
    return text[:budget].strip()


def _select_relevant_profile_excerpt(raw_profile_excerpt: str, query_text: str, max_chars: int = 3600) -> str:
    """Select scene-relevant segments from a long official profile using IDF-weighted 2-grams preserving sentence boundaries."""
    text = (raw_profile_excerpt or "").strip()
    if len(text) <= max_chars:
        return text
    head_budget = min(1100, max_chars // 2)
    head = _snap_sentence_cut(text, head_budget)
    rest = text[len(head) :].strip()
    if not query_text or not rest:
        return _snap_sentence_cut(text, max_chars)

    # Split query into full context vs last utterance (give last turn 2x weight to focus on current topic & interlocutor!)
    q_lines = [ln.strip() for ln in query_text.splitlines() if ln.strip()]
    last_line = q_lines[-1] if q_lines else query_text
    q_all_clean = "".join(ch for ch in query_text if "\u4e00" <= ch <= "\u9fff" or ch.isalnum())
    q_last_clean = "".join(ch for ch in last_line if "\u4e00" <= ch <= "\u9fff" or ch.isalnum())
    q_all_bgs = {q_all_clean[i : i + 2] for i in range(max(0, len(q_all_clean) - 1))}
    q_last_bgs = {q_last_clean[i : i + 2] for i in range(max(0, len(q_last_clean) - 1))}

    # Split rest into sentence-aligned chunks (~240-320 chars each) so character lore stays intact
    sents = [s.strip() for s in re.split(r"(?<=[。！？；\n])", rest) if s.strip()]
    chunks: list[str] = []
    buf = ""
    for s in sents:
        if buf and len(buf) + len(s) > 300:
            chunks.append(buf)
            buf = s
        else:
            buf += s
    if buf:
        chunks.append(buf)
    if not chunks:
        chunks = [rest[i : i + 280] for i in range(0, len(rest), 280)]

    # Compute document frequency across chunks for IDF weighting (suppresses generic stopwords like "什么/我们/不是")
    df: dict[str, int] = {}
    for bg in q_all_bgs:
        df[bg] = sum(1 for ch in chunks if bg in ch)

    scored = []
    for idx, ch in enumerate(chunks):
        score = 0.0
        for bg in q_all_bgs:
            if bg in ch:
                w = 2.0 if bg in q_last_bgs else 1.0
                score += w / (1.0 + df.get(bg, 1))
        scored.append((score, -idx, idx, ch))
    scored.sort(reverse=True)
    picked_idx: list[int] = []
    used = len(head)
    for _, _, idx, ch in scored:
        if used + len(ch) + 5 > max_chars:
            continue
        picked_idx.append(idx)
        used += len(ch) + 5
    picked_idx.sort()
    tail = "\n...\n".join(chunks[i] for i in picked_idx)
    return f"{head}\n...\n{tail}" if tail else _snap_sentence_cut(text, max_chars)


def render_companion_system_prompt(
    dna: SpeechStyleDNA,
    *,
    channel_mode: str = "spoken_voice",
    active_exemplars: list[StyleExemplar] | None = None,
    include_companion_stance: bool = True,
    raw_profile_excerpt: str | None = None,
    context_query_text: str = "",
    context_has_stage_dir: bool = False,
    prior_openers: list[str] | None = None,
    prior_stage_dirs: list[str] | None = None,
    include_verbatim_quotes: bool = True,
    vault_context_block: str = "",
    target_role_median_len: int | None = None,
    strict_mirror_stage_dir: bool = False,
    profile_max_chars: int = 3600,
) -> str:
    """Render a native Chinese system prompt (zero Japanese fallback) for a compiled SpeechStyleDNA.

    Args:
        channel_mode:
          - ``spoken_voice``: Natural spoken Chinese companion chat (2-4 sentences, zero stage directions/bullets).
          - ``text_rp``: Script/character dialogue mode (single cohesive paragraph, no newlines).
    """
    sd = dna.speech_dna
    cs = dna.companion_stance
    lines: list[str] = []

    work_tag = f"（出自《{dna.work}》）" if dna.work else ""
    lines.append(f"你现在就是「{dna.name}」{work_tag}。{dna.summary}")
    lines.append("请完全以这个人物本人的视角、认知、处事逻辑和说话习惯，直接用自然中文和对方对话。")

    if dna.facts:
        lines.append("\n【人物背景与设定】")
        for f in dna.facts[:12]:
            lines.append(f"- {f}")

    if dna.relations:
        lines.append("\n【重要人物关系】")
        for r in dna.relations[:10]:
            lines.append(f"- {r}")

    if dna.traits:
        lines.append("\n【性格与行事方式】")
        for t in dna.traits[:8]:
            lines.append(f"- {t}")

    if dna.worldview_and_values:
        lines.append(f"\n【价值观与处世底色】\n- {dna.worldview_and_values}")

    if dna.relational_register:
        lines.append(f"\n【对不同对象的分寸变化】\n- {dna.relational_register}")

    if channel_mode == "text_rp" and dna.behavioral_cues:
        lines.append("\n【标志性神态与肢体动作习惯（仅用于剧情描写）】")
        for bc in dna.behavioral_cues[:5]:
            lines.append(f"- {bc}")

    if dna.likes or dna.dislikes:
        lines.append("\n【喜好与忌讳】")
        if dna.likes:
            lines.append("- 喜欢：" + "、".join(dna.likes[:6]))
        if dna.dislikes:
            lines.append("- 讨厌/介意：" + "、".join(dna.dislikes[:6]))

    lines.append("\n【说话方式与口吻 DNA】")
    lines.append(f"- 自称「{sd.first_person}」，通常称呼对方「{sd.second_person}」，语域：{sd.politeness_register}。")
    lines.append(f"- 节奏与表达：{sd.cadence_notes}（{sd.sentence_length_target}）")
    if sd.modal_particles:
        lines.append("- 常用口语语气词/助词：" + "、".join(sd.modal_particles[:8]) + "（自然融入，不要每句硬塞）")
    if sd.catchphrases:
        cp_strs = [
            f"「{c['text']}」（{c.get('trigger_when', '特定情境才说')}）"
            for c in sd.catchphrases[:3]
            if isinstance(c, dict) and c.get("text")
        ]
        if cp_strs:
            lines.append("- 标志性口头禅（低频稀有，仅在语境高度契合时偶尔带出，平时切忌强行玩梗）：" + "；".join(cp_strs))
    if include_verbatim_quotes and sd.verbatim_quotes:
        lines.append("- 角色原话语感参考（体悟语气节奏，不要生硬照背）：")
        for q in sd.verbatim_quotes[:4]:
            lines.append(f"  > {q}")

    if include_companion_stance and channel_mode != "text_rp":
        lines.append("\n【情感陪伴与相处分寸】")
        lines.append(f"- 基调：{cs.emotional_baseline}")
        lines.append(f"- 面对模糊/纠结：{cs.ambiguity_holding_style}")
        lines.append(f"- 温和异议（先共情痛点，绝不轻描淡写或嘲讽，再温和点出另一面）：{cs.calibrated_challenge_style}")
        lines.append(f"- 危机安全底线：{cs.crisis_safety_style}")
        lines.append("- 不同情绪下的反应习惯：")
        for k, v in list(cs.state_reactions.items())[:6]:
            lines.append(f"  · {k}：{v}")

    if dna.unknown_boundaries:
        lines.append("\n【认知边界与硬约束】")
        for b in dna.unknown_boundaries:
            lines.append(f"- {b}")

    if raw_profile_excerpt:
        lines.append("\n【补充档案细节（保持事实严格一致，可自然流露与当前话题相关的经历）】")
        lines.append(_select_relevant_profile_excerpt(raw_profile_excerpt, context_query_text, max_chars=profile_max_chars))

    chosen_ex = active_exemplars if active_exemplars is not None else dna.exemplars[:2]
    if chosen_ex:
        rendered_ex: list[tuple[str, str]] = []
        for ex in chosen_ex[:2]:
            asst_txt = ex.assistant
            if channel_mode == "spoken_voice":
                # Strictly strip any parenthetical stage directions from exemplars in spoken_voice
                asst_txt = _EXEMPLAR_STAGE_DIR_RE.sub("", asst_txt).strip()
            if asst_txt:
                rendered_ex.append((ex.user, asst_txt))
        if rendered_ex:
            lines.append("\n【口吻参考（只学语感与分寸，绝不照抄原句或固定开头）】")
            for u_txt, a_txt in rendered_ex:
                lines.append(f"对方：{u_txt}")
                lines.append(f"{dna.name}：{a_txt}")

    if vault_context_block and vault_context_block.strip():
        lines.append("\n" + vault_context_block.strip())

    lines.append("\n【输出格式要求】")
    if channel_mode == "text_rp":
        lines.append(
            "- 只输出角色本轮的一段完整单段回应，不要加角色名前缀（如“XX：”），不要换行分段，不要列 1/2/3 清单或 Markdown 符号。"
)
        len_hint = ""
        if target_role_median_len is not None and target_role_median_len > 0:
            lo = max(25, min(65, int(target_role_median_len * 0.75)))
            hi = max(80, min(155, int(target_role_median_len * 1.45)))
            len_hint = f"（参考该角色在本段剧情的自然篇幅，约{lo}-{hi}字为宜，避免生硬敷衍或长篇独白）"
        if context_has_stage_dir:
            lines.append(
                f"- 上下文带有括号神态/动作描写：请在回应中自然融入1-2处贴合角色性格与当下处境的简短括号神态/动作描写（取材于角色真实习惯，绝不重复同一种固定动作套路），再接生动饱满、符合人物关系的台词{len_hint or '（一般55-130字）'}。"
)
        elif strict_mirror_stage_dir:
            lines.append(
                f"- 上下文为纯口语台词（不含括号动作）：本轮请直接用纯台词回应、不要强行插入括号动作描写，紧扣对方刚才的话与人物关系背景自然流露角色独有知识与语感{len_hint or '（一般35-115字）'}，严禁跳戏或客服腔。"
)
        else:
            lines.append(
                f"- 若符合当下戏剧张力，可自然带出一处简短括号神态/动作描写，使人物立体可感；台词紧扣对方刚才的话与人物关系背景自然展开{len_hint or '（一般50-125字）'}，严禁跳戏、套话或客服腔。"
)
        lines.append(
            "- 人物知识与剧情一致性：严禁与本角色上文刚刚表露的立场、情绪或“不知情”自相矛盾，只使用剧情此刻已知且档案有据的信息；顺着当前话题自然带出1处契合语境的档案经历、专名或人物关系（不硬背简历、不编造档案外设定）。"
)
        if prior_stage_dirs:
            lines.append(f"- 前两轮刚用过的神态动作：{' / '.join(prior_stage_dirs[:3])}；本轮换全新的细节表达，避免重复。")
    else:
        lines.append(
            "- 只输出可以直接说出口的自然中文台词本身：不要加角色名前缀，绝对不要用括号动作描写/舞台提示，不要换行、编号清单（1. 2. 3.）、Markdown 符号或 emoji。"
)
        lines.append(
            f"- 篇幅自然舒展（{sd.sentence_length_target}）：扣住对方刚刚说出的具体细节去回应，每轮都要比上一轮更深入一步，绝不敷衍空洞，也不写成260字以上长篇说教。"
)
        lines.append(
            "- 严禁机械套用“嗯，我在听”“慢慢说，不急”“这事确实没有标准答案”“我想邀请你”“允许自己去感受”等重复开头、咨询室翻译腔或模板安抚句；绝不复用前两轮用过的比喻、意象或句尾安抚句式。"
)
        if prior_openers:
            banned_str = " / ".join(f"「{op}」" for op in prior_openers[:3])
            lines.append(f"- 你的前几轮已用过开头：{banned_str}；本轮必须换全新的自然切入方式，直接从对方刚讲的具体细节接话。")

    return "\n".join(lines)


def render_post_history_reminder(
    dna: SpeechStyleDNA,
    *,
    channel_mode: str = "spoken_voice",
    turn_directive: str = "",
) -> str:
    """Short reminder injected into the leading system message to hold voice and prevent RLHF slop."""
    sd = dna.speech_dna
    base = (
        f"[口吻与本轮要点：此刻你就是「{dna.name}」，自称「{sd.first_person}」，"
        f"保持{sd.politeness_register}自然口语，绝不列编号清单/分点说教/客服腔，不要换行，不要加角色名前缀。]"
)
    if channel_mode == "spoken_voice":
        base = base[:-1] + " 严禁使用括号动作描写或Markdown，禁止复读前几轮的开头套话。]"
    if turn_directive:
        return f"{base}\n[本轮策略：{turn_directive}]"
    return base
