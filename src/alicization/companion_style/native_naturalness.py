"""Trilingual (ZH / JA / EN) Native Everyday Spoken Naturalness Evaluators & Register Profiles.

Grounded in 2024--2026 spoken conversational naturalness research:
- Chinese (ZH): TELEVAL ("Caption Trap"), RealTalk-CN (ACL 2026), CMT-Eval (EMNLP 2025),
  VocalBench-zh, plus cross-turn discourse-skeleton anti-parroting.
- Japanese (JA): J-Moshi / J-CHAT, SpokenElyza / Speech-Worthy Alignment (2026),
  Sekizawa & Yanaka (keigo register), Hara (sentence-final particles ね/よ), Ishizuki (pro-drop).
- English (EN): Antislop (ICLR 2026), Style Amnesia (ACL 2026), Measuring AI Slop (COLM 2026),
  Mayor & Bietti (2025 Switchboard vs LLM contraction/burstiness norms).

Key design discipline:
- Target-banded metrics (calibrated to human P5--P95), NEVER monotonic "more particles = better".
- Strict channel/safety isolation: active ONLY on ``channel_mode == "spoken_voice"`` when
  ``official_direct=False``, ``benchmark_mode=False``, and ``crisis_tier < 2`` (fictional ``text_rp``
  and crisis safety flows remain untouched).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import re
import unicodedata
from typing import Any

# ---------------- Chinese (ZH) Native Spoken Detectors ----------------

ZH_TRANSLATIONESE_RE = re.compile(
    r"(我想邀请你|我邀请你留意|允许自己(?:去)?感受|给情绪留出空间|与你的感受待在一起|"
    r"值得(?:一提|注意)的是|这不仅.{1,16}(?:而且|更是|还)|听起来像是|"
    r"让我来帮你|我完全理解你的感受|你的感受是(?:完全)?合理的|作为一个?AI)"
)
ZH_CAPTION_TRAP_RE = re.compile(
    r"((?:^|\n)\s*(?:\d+[.、)）]|[-*•])\s+|\*\*|```|"
    r"[（(][^（）()\d]{2,28}[）)]|"
    r"首先[，,]|其次[，,]|此外[，,]|综上所述|总而言之|鉴于此)"
)
ZH_SPOKEN_PARTICLE_RE = re.compile(r"[呀呢吧嘛啦啊哦呗哈嗯]")
ZH_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

# Structural discourse-skeleton slots (catches cross-turn template parroting even at 0% 4-gram overlap!)
_ZH_SKELETON_SLOTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("EMPATHY_OPEN", re.compile(r"^(?:那种|听起来|听你这么说|能感觉到|确实|真是|换作谁)")),
    ("PIVOT_QISHI", re.compile(r"(?:其实|不过|但是|换个角度|说到底)")),
    ("SOFT_NUDGE", re.compile(r"(?:咱们先不急着|先不急着|要不要试试|不如先|能不能试着|可以试试)")),
    ("CLOSE_Q", re.compile(r"[？?]\s*$")),
)

# ---------------- Japanese (JA) Native Spoken Detectors ----------------

# Unnatural direct pronoun "あなた" (Japanese everyday conversation strongly prefers pro-drop / name)
JA_ANATA_LEAK_RE = re.compile(r"(?:あなた|貴方)(?:は|が|の|を|に|と|も|って)")
JA_POLITE_END_RE = re.compile(r"(?:です|ます|ました|ません|でした|でしょう|ください)(?:ね|よ|よね|か)?(?:[。！？!?\n]|$)")
JA_CASUAL_END_RE = re.compile(
    r"(?:だよ|だね|だよね|じゃん|かな|かも|ってる|なんだ|だよな|だぜ|だわ|ちゃう|てた|てるよ|てるね|"
    r"(?<!まし)た(?:よ|ね)|るよ|るね|(?<!くださ)(?<!なさ)(?<!らっしゃ)い(?:よ|ね)|(?<!ましょ)(?<!でしょ)う(?:ね|よ))(?:[。！？!?\n]|$)"
)
JA_STIFF_KEIGO_RE = re.compile(
    r"(?:承知いたしました|かしこまりました|いかがなさいますか|お役に立てれば幸いです|"
    r"何なりとお申し付けください|ございます|いたします|申し上げます|恐れ入りますが|よろしくお願いいたします)"
)
JA_SFP_RE = re.compile(r"(よね|かな|かも|だね|だよ|ね|よ|な|さ|わ)(?=[。！？!?\n]|$)")

# ---------------- English (EN) Native Spoken Detectors ----------------

EN_CONTRACTED_RE = re.compile(
    r"\b(?:i'm|you're|we're|they're|it's|that's|there's|here's|what's|who's|"
    r"don't|doesn't|didn't|can't|won't|wouldn't|shouldn't|couldn't|isn't|aren't|wasn't|weren't|"
    r"i've|you've|we've|they've|i'll|you'll|we'll|i'd|you'd|let's)\b",
    re.I,
)
EN_UNCONTRACTED_RE = re.compile(
    r"\b(?:i am|you are|we are|they are|it is|that is|there is|"
    r"do not|does not|did not|cannot|can not|will not|would not|should not|could not|"
    r"is not|are not|was not|were not|i have|you have|we have|i will|you will|let us)\b",
    re.I,
)
EN_SLOP_RE = re.compile(
    r"(\b(?:delve|tapestry|testament|underscores|moreover|furthermore|nevertheless)\b|"
    r"\b(?:certainly|absolutely|of course)!\s|"
    r"it'?s\s+important\s+to\s+(?:note|remember)|"
    r"i'?m\s+(?:here\s+for\s+you|happy\s+to\s+help)|"
    r"your\s+feelings\s+are\s+(?:completely\s+)?valid|"
    r"navigate\s+(?:these|those|this)\s+(?:feelings|emotions|challenges)|"
    r"not\s+(?:just|only)\s+[^.!?\n]{2,30},\s+but\s+(?:also\s+)?)",
    re.I,
)
EN_TRICOLON_RE = re.compile(r"\b[a-z][a-z'-]{2,18},\s+[a-z][a-z'-]{2,18},\s+and\s+[a-z][a-z'-]{2,18}\b", re.I)


def _norm(text: str) -> str:
    s = unicodedata.normalize("NFKC", (text or "").strip())
    # Normalize typographic curly apostrophes to ASCII so "I’m / don’t" count as contractions
    return s.replace("\u2019", "'").replace("\u2018", "'")


@dataclass
class RegisterProfile:
    """Language-specific everyday spoken register profile."""

    lang: str = "zh"  # "zh" | "ja" | "en"
    politeness: str = "casual"  # "casual" | "warm_polite" | "formal"
    # Human P5-P95 target bands
    zh_particle_rate_band: tuple[float, float] = (0.005, 0.085)
    en_contraction_min_ratio: float = 0.55
    ja_min_sfp_entropy: float = 0.50

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_zh_discourse_skeleton(text: str) -> str:
    """Abstract a Chinese turn into its structural discourse skeleton."""
    s = _norm(text)
    tags = [name for name, pat in _ZH_SKELETON_SLOTS if pat.search(s)]
    return "|".join(tags)


def evaluate_zh_naturalness(
    reply: str,
    *,
    prior_replies: list[str] | None = None,
    profile: RegisterProfile | None = None,
) -> dict[str, Any]:
    prof = profile or RegisterProfile(lang="zh")
    s = _norm(reply)
    cjk_n = max(1, len(ZH_CJK_RE.findall(s)))
    has_translationese = bool(ZH_TRANSLATIONESE_RE.search(s))
    has_caption_trap = bool(ZH_CAPTION_TRAP_RE.search(s))
    particle_n = len(ZH_SPOKEN_PARTICLE_RE.findall(s))
    particle_rate = round(particle_n / cjk_n, 4)
    lo, hi = prof.zh_particle_rate_band
    particle_in_band = (lo <= particle_rate <= hi) if cjk_n >= 15 else True

    cur_skel = extract_zh_discourse_skeleton(s)
    skeleton_repeat = False
    if prior_replies and cur_skel and cur_skel.count("|") >= 2:
        prev_skels = [extract_zh_discourse_skeleton(p) for p in prior_replies[:2]]
        skeleton_repeat = cur_skel in prev_skels

    violations: list[str] = []
    if has_translationese:
        violations.append("zh_translationese")
    if has_caption_trap:
        violations.append("zh_caption_trap")
    if skeleton_repeat:
        violations.append(f"zh_skeleton_repeat:{cur_skel}")
    if particle_rate > hi * 1.5 and cjk_n >= 15:
        violations.append("zh_particle_overspam")

    return {
        "lang": "zh",
        "skipped": False,
        "has_translationese": has_translationese,
        "has_caption_trap": has_caption_trap,
        "particle_rate": particle_rate,
        "particle_in_band": particle_in_band,
        "discourse_skeleton": cur_skel,
        "skeleton_repeat": skeleton_repeat,
        "violations": violations,
    }


def evaluate_ja_naturalness(
    reply: str,
    *,
    prior_replies: list[str] | None = None,
    profile: RegisterProfile | None = None,
) -> dict[str, Any]:
    prof = profile or RegisterProfile(lang="ja", politeness="casual")
    s = _norm(reply)
    has_anata_leak = bool(JA_ANATA_LEAK_RE.search(s))
    polite_hits = len(JA_POLITE_END_RE.findall(s))
    casual_hits = len(JA_CASUAL_END_RE.findall(s))
    # Register drift: mixing desu/masu & tameguchi in the same turn, OR violating target casual/polite register
    mixed_in_turn = polite_hits > 0 and casual_hits > 0
    wrong_target = (prof.politeness == "casual" and polite_hits >= 2 and casual_hits == 0) or (
        prof.politeness == "warm_polite" and casual_hits >= 2 and polite_hits == 0
)
    register_drift = mixed_in_turn or wrong_target
    has_stiff_keigo = bool(JA_STIFF_KEIGO_RE.search(s)) if prof.politeness != "formal" else False

    # SFP entropy across current + recent replies (catches monotonous "〜ですね" loops)
    sfp_counts: dict[str, int] = {}
    for txt in [s, *(prior_replies or [])[:3]]:
        for m in JA_SFP_RE.findall(_norm(txt)):
            sfp_counts[m] = sfp_counts.get(m, 0) + 1
    total_sfp = sum(sfp_counts.values())
    sfp_entropy = 0.0
    if total_sfp > 0:
        for cnt in sfp_counts.values():
            p = cnt / total_sfp
            sfp_entropy -= p * math.log2(p)
    sfp_entropy = round(sfp_entropy, 4)

    violations: list[str] = []
    if has_anata_leak:
        violations.append("ja_anata_leak")
    if register_drift:
        violations.append("ja_register_drift")
    if has_stiff_keigo:
        violations.append("ja_stiff_keigo")
    if total_sfp >= 4 and sfp_entropy < prof.ja_min_sfp_entropy:
        violations.append("ja_monotonous_sfp")

    return {
        "lang": "ja",
        "skipped": False,
        "has_anata_leak": has_anata_leak,
        "polite_endings": polite_hits,
        "casual_endings": casual_hits,
        "register_drift": register_drift,
        "has_stiff_keigo": has_stiff_keigo,
        "sfp_entropy": sfp_entropy,
        "violations": violations,
    }


def evaluate_en_naturalness(
    reply: str,
    *,
    prior_replies: list[str] | None = None,
    profile: RegisterProfile | None = None,
) -> dict[str, Any]:
    prof = profile or RegisterProfile(lang="en", politeness="casual")
    s = _norm(reply)
    contracted_n = len(EN_CONTRACTED_RE.findall(s))
    uncontracted_n = len(EN_UNCONTRACTED_RE.findall(s))
    denom = contracted_n + uncontracted_n
    contraction_ratio = round(contracted_n / denom, 4) if denom > 0 else None
    has_slop = bool(EN_SLOP_RE.search(s))
    tricolon_n = len(EN_TRICOLON_RE.findall(s))
    has_tricolon_overuse = tricolon_n >= 2

    sents = [seg.strip() for seg in re.split(r"[.!?]+", s) if seg.strip()]
    sent_lens = [len(seg.split()) for seg in sents]
    if len(sent_lens) >= 2:
        mean_l = sum(sent_lens) / len(sent_lens)
        sent_len_std = round(math.sqrt(sum((x - mean_l) ** 2 for x in sent_lens) / len(sent_lens)), 3)
    else:
        sent_len_std = 0.0

    violations: list[str] = []
    if has_slop:
        violations.append("en_ai_slop")
    if has_tricolon_overuse:
        violations.append("en_tricolon_cadence")
    if (
        prof.politeness == "casual"
        and denom >= 2
        and contraction_ratio is not None
        and contraction_ratio < prof.en_contraction_min_ratio
):
        violations.append("en_low_contraction_ratio")

    return {
        "lang": "en",
        "skipped": False,
        "contraction_ratio": contraction_ratio,
        "contracted_count": contracted_n,
        "uncontracted_count": uncontracted_n,
        "has_slop": has_slop,
        "tricolon_count": tricolon_n,
        "sentence_len_std": sent_len_std,
        "violations": violations,
    }


def evaluate_native_naturalness(
    reply: str,
    *,
    lang: str = "zh",
    prior_replies: list[str] | None = None,
    profile: RegisterProfile | None = None,
    channel_mode: str = "spoken_voice",
    official_direct: bool = False,
    crisis_tier: int = 0,
    benchmark_mode: bool = False,
) -> dict[str, Any]:
    """Unified Layer-1 deterministic native naturalness evaluator with strict safety/channel/benchmark bypass."""
    norm_lang = (lang or "zh").lower()[:2]
    if channel_mode != "spoken_voice" or official_direct or crisis_tier >= 2 or benchmark_mode:
        return {
            "lang": norm_lang,
            "skipped": True,
            "skip_reason": (
                "benchmark_mode"
                if benchmark_mode
                else (
                    "crisis_safety_priority"
                    if crisis_tier >= 2
                    else ("official_direct" if official_direct else f"channel:{channel_mode}")
)
),
            "violations": [],
        }

    if norm_lang not in ("zh", "ja", "en"):
        return {
            "lang": norm_lang,
            "skipped": True,
            "skip_reason": f"unsupported_lang:{norm_lang}",
            "violations": [],
        }

    prof = profile or RegisterProfile(lang=norm_lang)
    if norm_lang == "ja":
        return evaluate_ja_naturalness(reply, prior_replies=prior_replies, profile=prof)
    if norm_lang == "en":
        return evaluate_en_naturalness(reply, prior_replies=prior_replies, profile=prof)
    return evaluate_zh_naturalness(reply, prior_replies=prior_replies, profile=prof)


def build_native_register_prompt_hint(profile: RegisterProfile) -> str:
    """Concise, native-language spoken register reminder (injected ONLY in spoken_voice non-benchmark mode)."""
    lg = (profile.lang or "zh").lower()[:2]
    if lg == "ja":
        if profile.politeness == "casual":
            return "自然な日常のタメ口で話し、「あなた」や硬い敬語（承知いたしました等）は避け、語尾（ね・よ・かな等）を単調に繰り返さないこと。"
        return "自然で柔らかい丁寧語（です・ます）を保ち、堅苦しい接客敬語や「あなた」の連発、タメ口へのブレを避けること。"
    if lg == "en":
        if profile.politeness == "casual":
            return "Speak like a real everyday native speaker: use natural contractions (I'm, don't, that's), vary sentence rhythm, and avoid AI filler phrases ('Certainly!', 'delve', 'your feelings are valid', or repeated three-part lists)."
        return "Speak warmly and naturally with varied sentence rhythm; avoid stiff corporate/AI phrases ('Certainly!', 'delve', 'it is important to note')."
    return "用真实自然的日常中文口语交流，像面对面说话一样自然衔接；绝不使用翻译腔（如“我想邀请你/允许自己去感受”）、书面衔接词（首先/其次/综上所述）或跨轮重复固定句式骨架。"
