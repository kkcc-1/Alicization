"""Persona-Consistent Latency Fillers, Long-Task "你在吗" Presence-Check Handshake,
and Explicit Config-Gated UX Isolation.

Design guarantees:
1. **Explicit Fail-Closed Config Isolation (Zero Environment Sniffing)**:
   - ``ConversationalUXConfig.enabled`` defaults to ``False`` (explicit opt-in via pipeline YAML only).
   - ``validate_startup_ux_config(cfg, benchmark_mode=True)`` raises ``ValueError`` if
     ``benchmark_mode=True`` and ``cfg.enabled=True`` are ever combined (fail-loud at startup).
   - Channel & safety isolation — strictly disabled when ``channel_mode != "spoken_voice"``
     or ``crisis_tier >= 1``.
2. **Persona-Consistent Latency Fillers**:
   - Compiled into ``SpeechStyleDNA`` per slot (``think``, ``search``, ``deep_task``, ``progress``,
     ``presence_check``) and language (``zh``, ``ja``, ``en``).
   - Hard-capped length (<=12 CJK chars / <=5 EN words for non-probe slots), zero questions on
     non-probe slots, zero tool/AI meta-leaks, zero time/certainty commitments, session ring-buffer
     anti-repetition (maxlen=3), mutual exclusion with ``PREAMBLE_LINE_SHORT``.
   - Conservative latency-cliff thresholds (>=1000 ms JA, >=1200 ms ZH/EN) so fillers do not collide
     with normal low-latency turns.
   - Includes ``ShortFillerEchoStripper`` to close the ``EchoGuard.MIN_RECEIPT = 5`` blind spot on
     short fillers (e.g., "我想想", "ちょっと待って", "let me see").
3. **Long-Task "你在吗" Presence-Check Handshake**:
   - Dedicated state ``awaiting_presence`` + ``held`` (NEVER reuses ``notifications.py``'s ``waiting``
     auto-release state, preventing empty-room readout on timeout!).
   - Dual trigger: ``task_elapsed_s >= 45.0 AND user_idle_s >= 60.0`` (tracking strictly addressed
     user speech, skipping if user spoke within ``recent_speech_bypass_s=15.0``).
   - Zero-spoiler probe coalescing multiple ready long tasks into ONE short presence question.
   - Strict negation-first classifier: checks ``cancel_stop`` and ``busy_defer`` BEFORE
     ``present_ready`` so "嗯，先别说" and "yeah, not now" NEVER leak results.
   - Independent ``presence_max_hold_s = 1800.0`` (30 min, NOT 600 s) so 5-min deep searches remain
     retrievable when the user returns.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import re
import unicodedata
from typing import Any, Mapping

FILLER_SLOTS: tuple[str, ...] = ("think", "search", "deep_task", "progress", "presence_check")
SUPPORTED_LANGS: tuple[str, ...] = ("zh", "ja", "en")

# Validation guards for compiled persona fillers
_FILLER_META_LEAK_RE = re.compile(
    r"(tool|api|function|database|search\s*engine|tavily|deepseek|llm|qwen|"
    r"作为\s*ai|\bai\b|工具|接口|函数|数据库|搜索引擎|模型|系统提示)",
    re.I,
)
_FILLER_COMMITMENT_RE = re.compile(
    r"(\d+\s*(?:秒|分钟|分|小时|min|sec|minute|second)|"
    r"马上就好|立刻就好|保证|一定能?查到|一定找到|肯定能|"
    r"promise|definitely|guaranteed|in\s+a\s+minute|be\s+right\s+back\s+in)",
    re.I,
)
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_PUNCT_STRIP_RE = re.compile(r"[\s，,。\.！？!\?、~～…—\-]+")


def _norm_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", (text or "").strip())
    return s.replace("\u2019", "'").replace("\u2018", "'")


@dataclass
class ConversationalUXConfig:
    """Configuration for persona fillers and long-task presence checks (opt-in via explicit YAML config)."""

    enabled: bool = False
    fillers_enabled: bool = False
    presence_check_enabled: bool = False
    # Conservative latency-cliff thresholds so fillers never collide with normal low-latency turns
    latency_cliff_ms_zh: float = 1200.0
    latency_cliff_ms_ja: float = 1000.0
    latency_cliff_ms_en: float = 1200.0
    allow_latency_cliff_fillers: bool = False  # Tool/think receipt preferred; cliff opt-in only
    # Dual trigger for long-task presence check
    presence_min_task_elapsed_s: float = 45.0
    presence_min_user_idle_s: float = 60.0
    presence_recent_speech_bypass_s: float = 15.0
    presence_probe_timeout_s: float = 18.0
    presence_max_hold_s: float = 1800.0
    echo_strip_window_s: float = 6.0

    @property
    def effective_fillers_enabled(self) -> bool:
        return bool(self.enabled and self.fillers_enabled)

    @property
    def effective_presence_check_enabled(self) -> bool:
        return bool(self.enabled and self.presence_check_enabled)

    def cliff_threshold_ms(self, lang: str) -> float:
        l = (lang or "zh").lower()
        if l.startswith("ja"):
            return float(self.latency_cliff_ms_ja)
        if l.startswith("en"):
            return float(self.latency_cliff_ms_en)
        return float(self.latency_cliff_ms_zh)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> "ConversationalUXConfig":
        if not isinstance(d, Mapping):
            return cls()
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def validate_startup_ux_config(
    ux_config: ConversationalUXConfig,
    *,
    benchmark_mode: bool = False,
) -> None:
    """Startup invariant: fail loudly if benchmark_mode and conversational UX are both enabled."""
    if benchmark_mode and (
        ux_config.enabled or ux_config.fillers_enabled or ux_config.presence_check_enabled
):
        raise ValueError(
            "Invalid configuration: benchmark_mode=True cannot be combined with conversational_ux enabled."
)


def resolve_effective_ux_config(
    ux_config: ConversationalUXConfig | None = None,
    *,
    benchmark_mode: bool = False,
    strict_startup: bool = True,
) -> ConversationalUXConfig:
    """Resolve effective fail-closed UX config from explicit YAML settings (zero environment sniffing)."""
    cfg = ux_config or ConversationalUXConfig()
    if strict_startup:
        validate_startup_ux_config(cfg, benchmark_mode=benchmark_mode)
    if benchmark_mode:
        return ConversationalUXConfig(
            enabled=False,
            fillers_enabled=False,
            presence_check_enabled=False,
            allow_latency_cliff_fillers=False,
            latency_cliff_ms_zh=cfg.latency_cliff_ms_zh,
            latency_cliff_ms_ja=cfg.latency_cliff_ms_ja,
            latency_cliff_ms_en=cfg.latency_cliff_ms_en,
            presence_min_task_elapsed_s=cfg.presence_min_task_elapsed_s,
            presence_min_user_idle_s=cfg.presence_min_user_idle_s,
            presence_recent_speech_bypass_s=cfg.presence_recent_speech_bypass_s,
            presence_probe_timeout_s=cfg.presence_probe_timeout_s,
            presence_max_hold_s=cfg.presence_max_hold_s,
            echo_strip_window_s=cfg.echo_strip_window_s,
)
    return cfg


@dataclass
class LatencyFillerSet:
    """Persona-aligned trilingual filler banks compiled into SpeechStyleDNA."""

    think: dict[str, list[str]] = field(default_factory=dict)
    search: dict[str, list[str]] = field(default_factory=dict)
    deep_task: dict[str, list[str]] = field(default_factory=dict)
    progress: dict[str, list[str]] = field(default_factory=dict)
    presence_check: dict[str, list[str]] = field(default_factory=dict)

    def get_bank(self, slot: str, lang: str) -> list[str]:
        if slot not in FILLER_SLOTS:
            return []
        slot_map: dict[str, list[str]] = getattr(self, slot, {})
        norm_lang = (lang or "zh").lower()[:2]
        if norm_lang not in SUPPORTED_LANGS:
            norm_lang = "zh"
        return list(slot_map.get(norm_lang) or [])

    def all_phrases(self, lang: str | None = None) -> list[str]:
        out: list[str] = []
        for slot in FILLER_SLOTS:
            slot_map: dict[str, list[str]] = getattr(self, slot, {})
            if lang is not None:
                out.extend(slot_map.get(lang.lower()[:2], []))
            else:
                for phrases in slot_map.values():
                    out.extend(phrases)
        return out

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> "LatencyFillerSet":
        defaults = build_default_filler_set("casual_friend")
        if not isinstance(d, Mapping):
            return defaults
        kwargs: dict[str, dict[str, list[str]]] = {}
        for slot in FILLER_SLOTS:
            default_slot: dict[str, list[str]] = getattr(defaults, slot, {})
            cleaned: dict[str, list[str]] = {lg: list(v) for lg, v in default_slot.items()}
            raw = d.get(slot)
            if isinstance(raw, Mapping):
                for lg, items in raw.items():
                    if isinstance(items, list):
                        vals = [str(x).strip() for x in items if str(x).strip()]
                        if vals:
                            cleaned[str(lg).lower()[:2]] = vals
            kwargs[slot] = cleaned
        return cls(**kwargs)


def validate_filler_line(line: str, *, lang: str = "zh", slot: str = "think") -> list[str]:
    """Validate one persona filler line against length, question, meta-leak, and commitment guards."""
    s = _norm_text(line)
    errors: list[str] = []
    if not s:
        return ["empty_filler"]
    if "\n" in s:
        errors.append("multiline_filler")
    if _FILLER_META_LEAK_RE.search(s):
        errors.append("meta_or_tool_leak")
    if _FILLER_COMMITMENT_RE.search(s):
        errors.append("time_or_certainty_commitment")
    if slot != "presence_check" and ("?" in s or "？" in s):
        errors.append("question_in_non_probe_filler")
    if slot == "presence_check" and ("?" not in s and "？" not in s):
        errors.append("missing_question_in_presence_probe")

    norm_lang = (lang or "zh").lower()[:2]
    if norm_lang == "zh":
        cjk_len = len(_CJK_CHAR_RE.findall(s))
        cap = 15 if slot == "presence_check" else 12
        if cjk_len > cap:
            errors.append(f"zh_too_long:{cjk_len}>{cap}")
    elif norm_lang == "ja":
        ja_len = len(_PUNCT_STRIP_RE.sub("", s))
        cap = 20 if slot == "presence_check" else 16
        if ja_len > cap:
            errors.append(f"ja_too_long:{ja_len}>{cap}")
    else:
        words = [w for w in re.split(r"\s+", s) if w]
        cap = 7 if slot == "presence_check" else 5
        if len(words) > cap:
            errors.append(f"en_too_long:{len(words)}>{cap}")
    return errors


def validate_filler_set(filler_set: LatencyFillerSet) -> dict[str, list[str]]:
    """Validate every phrase in a LatencyFillerSet; returns mapping of failing keys to violation codes."""
    failures: dict[str, list[str]] = {}
    for slot in FILLER_SLOTS:
        slot_map: dict[str, list[str]] = getattr(filler_set, slot, {})
        for lg, phrases in slot_map.items():
            for idx, line in enumerate(phrases):
                errs = validate_filler_line(line, lang=lg, slot=slot)
                if errs:
                    failures[f"{slot}.{lg}[{idx}]"] = errs
    return failures


def build_default_filler_set(preset: str = "casual_friend") -> LatencyFillerSet:
    """Return validated trilingual filler banks tailored to persona register."""
    key = (preset or "casual_friend").strip().lower()
    if key in ("warm_polite", "polite"):
        return LatencyFillerSet(
            think={
                "zh": ["我想一下呢。", "让我想一想。", "我理一下思路。", "嗯，我想想。"],
                "ja": ["少し考えますね。", "ちょっと考えますね。", "整理してみますね。", "えっと、考えますね。"],
                "en": ["Let me think.", "One moment please.", "Give me a second.", "Let me consider."],
            },
            search={
                "zh": ["我帮您查一下。", "我去看一眼。", "我核对一下。", "稍等，我查查。"],
                "ja": ["調べてみますね。", "確認してみますね。", "少し見てみますね。", "今お調べしますね。"],
                "en": ["Let me check.", "Checking that now.", "Let me look.", "One second, checking."],
            },
            deep_task={
                "zh": ["这个需要细查一下。", "我慢慢核对一下。", "我仔细翻查一下。"],
                "ja": ["じっくり調べますね。", "丁寧に確認しますね。", "少し時間をかけて見ますね。"],
                "en": ["Looking into this carefully.", "Checking this thoroughly.", "This takes a moment."],
            },
            progress={
                "zh": ["还在核对中呢。", "快理出头绪了。", "再等我一小会儿。"],
                "ja": ["まだ確認中です。", "もう少しでまとまります。", "今整理していますね。"],
                "en": ["Still checking.", "Almost sorted out.", "Just wrapping up."],
            },
            presence_check={
                "zh": ["刚才那事查好了，您还在吗？", "我核对完了，现在方便听吗？", "查到结果了，您还在听吗？"],
                "ja": ["調べ終わりました。今よろしいですか？", "確認が終わりました。まだいらっしゃいますか？", "結果がまとまりました。今お話しできますか？"],
                "en": ["I finished checking—are you still there?", "That search is ready—good time now?", "Got those results—still with me?"],
            },
)
    if key in ("counselor", "counselor_zh", "suhe"):
        return LatencyFillerSet(
            think={
                "zh": ["我认真想一下。", "让我理一下。", "嗯，我想想看。", "我琢磨一下。"],
                "ja": ["少し考えさせてね。", "整理してみるね。", "うーん、考えさせて。"],
                "en": ["Let me reflect.", "Give me a moment.", "Let me think carefully."],
            },
            search={
                "zh": ["我帮你想查查。", "我先核实一下。", "稍等，我查一下。"],
                "ja": ["ちょっと確認するね。", "念のため調べるね。", "少し見てみるね。"],
                "en": ["Let me check.", "Checking that carefully.", "Let me verify."],
            },
            deep_task={
                "zh": ["我仔细查清楚再说。", "这个我多核对一下。", "我认真翻一翻。"],
                "ja": ["しっかり確認しておくね。", "丁寧に調べてみるね。", "落ち着いて確認するね。"],
                "en": ["Looking carefully into this.", "Checking this with care.", "Taking a careful look."],
            },
            progress={
                "zh": ["还在仔细看呢。", "快整理好了。", "再给我一小会儿。"],
                "ja": ["まだ確認してるよ。", "もう少しで終わるね。", "今まとめているよ。"],
                "en": ["Still checking.", "Nearly done here.", "Almost ready."],
            },
            presence_check={
                "zh": ["刚才那件事我查完了，你还在吗？", "我整理好了，现在方便听我说吗？", "结果出来了，你还在听吗？"],
                "ja": ["さっきの件、調べ終わったよ。今聞いてる？", "まとまったよ。今お話ししても大丈夫？", "確認できたよ。まだそこにいる？"],
                "en": ["I finished checking—are you still there?", "All ready on that—still around?", "Got the details—good to talk now?"],
            },
)
    # Default: casual_friend / alice
    return LatencyFillerSet(
        think={
            "zh": ["让我想想啊。", "我想一下。", "嗯，我琢磨琢磨。", "等我想想。"],
            "ja": ["うーん、ちょっと待ってね。", "ちょっと考えさせて。", "えーっとね。", "少し考えるね。"],
            "en": ["Hmm, let me think.", "Give me a sec.", "Let me see.", "One sec, thinking."],
        },
        search={
            "zh": ["我帮你查一下。", "等我翻一下。", "我去看看。", "我查查啊。"],
            "ja": ["ちょっと調べてみるね。", "今見てみるね。", "確認してみるね。", "調べてくるね。"],
            "en": ["Let me check.", "Checking that now.", "Let me look.", "Looking it up."],
        },
        deep_task={
            "zh": ["这个我仔细查查。", "我多翻几处看看。", "这个得细查一下。"],
            "ja": ["じっくり調べてみるね。", "念入りに見てみるね。", "ちょっと深掘りするね。"],
            "en": ["Digging into this.", "Checking this thoroughly.", "Taking a closer look."],
        },
        progress={
            "zh": ["还在翻着呢。", "快查完了啊。", "再等我一会儿。"],
            "ja": ["まだ見てるよ。", "もう少しかな。", "今まとめてるよ。"],
            "en": ["Still checking.", "Almost got it.", "Just a bit longer."],
        },
        presence_check={
            "zh": ["查完了，你还在吗？", "搞定了，现在方便听吗？", "结果出来了，还在听吗？"],
            "ja": ["調べ終わったよ、まだいる？", "終わったよ、今聞いてる？", "結果出たよ、今大丈夫？"],
            "en": ["All done checking—still there?", "Got the results—you still around?", "Finished looking—good to share now?"],
        },
)


class FillerSelector:
    """Session-scoped persona filler selector with anti-repetition ring buffer and strict gating."""

    def __init__(self, filler_set: LatencyFillerSet, *, history_len: int = 3):
        self.filler_set = filler_set
        self._recent: dict[tuple[str, str], deque[str]] = {}
        self._history_len = max(1, int(history_len))

    def select(
        self,
        slot: str,
        *,
        lang: str = "zh",
        ux_config: ConversationalUXConfig,
        crisis_tier: int = 0,
        channel_mode: str = "spoken_voice",
        preamble_already_emitted: bool = False,
        trigger_kind: str = "tool_receipt",  # "tool_receipt" | "latency_cliff" | "presence_probe"
        wait_elapsed_ms: float = 0.0,
) -> str | None:
        """Select a non-repeating persona filler if ALL gating invariants hold, else return None."""
        if channel_mode != "spoken_voice":
            return None
        if crisis_tier >= 1:
            return None
        if trigger_kind == "presence_probe":
            if not ux_config.effective_presence_check_enabled:
                return None
        else:
            if not ux_config.effective_fillers_enabled:
                return None
            if preamble_already_emitted:
                return None
            if trigger_kind == "latency_cliff":
                if not ux_config.allow_latency_cliff_fillers:
                    return None
                if wait_elapsed_ms < ux_config.cliff_threshold_ms(lang):
                    return None

        norm_lang = (lang or "zh").lower()[:2]
        if norm_lang not in SUPPORTED_LANGS:
            norm_lang = "zh"
        candidates = [
            line
            for line in self.filler_set.get_bank(slot, norm_lang)
            if not validate_filler_line(line, lang=norm_lang, slot=slot)
        ]
        if not candidates:
            return None

        key = (slot, norm_lang)
        recent = self._recent.setdefault(key, deque(maxlen=self._history_len))
        unused = [c for c in candidates if c not in recent]
        if unused:
            chosen = unused[0]
        else:
            # LRU tie-break prevents back-to-back repeats on small (<=3 item) banks
            rec_list = list(recent)
            chosen = min(candidates, key=lambda c: len(rec_list) - 1 - rec_list[::-1].index(c))
        recent.append(chosen)
        return chosen


class ShortFillerEchoStripper:
    """Closes EchoGuard.MIN_RECEIPT=5 blind spot for short spoken fillers & presence probes."""

    def __init__(self, *, window_s: float = 6.0):
        self.window_s = float(window_s)
        self._spoken: deque[tuple[float, str, str]] = deque(maxlen=16)  # (ts, raw, norm_compact)

    @staticmethod
    def _compact(text: str) -> str:
        return _PUNCT_STRIP_RE.sub("", _norm_text(text).lower())

    def register_spoken(self, text: str, *, now_ts: float) -> None:
        comp = self._compact(text)
        if len(comp) >= 2:
            self._spoken.append((float(now_ts), _norm_text(text), comp))

    def strip_echo(self, asr_text: str, *, now_ts: float) -> tuple[str, bool]:
        """Strip leading/full recent filler echo from ASR transcript.

        Returns ``(cleaned_text, was_echo_only)``.
        """
        raw = _norm_text(asr_text)
        if not raw:
            return "", False
        comp_in = self._compact(raw)
        if not comp_in:
            return "", False

        # Prune expired receipts
        while self._spoken and (now_ts - self._spoken[0][0]) > self.window_s:
            self._spoken.popleft()

        for _, orig, comp_f in reversed(self._spoken):
            if comp_in == comp_f:
                return "", True
            if comp_in.startswith(comp_f):
                # Strip exact leading raw prefix (allowing punctuation differences)
                raw_no_punct_idx = 0
                matched = 0
                for idx, ch in enumerate(raw):
                    if _PUNCT_STRIP_RE.match(ch):
                        continue
                    if matched < len(comp_f) and ch.lower() == comp_f[matched]:
                        matched += 1
                        raw_no_punct_idx = idx + 1
                    else:
                        break
                if matched == len(comp_f):
                    if raw_no_punct_idx < len(raw):
                        nxt_ch = raw[raw_no_punct_idx]
                        if comp_f[-1].isascii() and comp_f[-1].isalpha():
                            if nxt_ch.isalpha():
                                continue
                        elif not _PUNCT_STRIP_RE.match(nxt_ch):
                            # CJK prefix strip requires punctuation/space boundary so "我想想办法吧" is never clipped
                            continue
                    rem = raw[raw_no_punct_idx:].lstrip(" ，,。！？!?~～…—-")
                    return rem, not bool(rem)
        return raw, False


# ---------------- Long-Task "你在吗" Presence-Check Handshake ----------------

# STRICT PRIORITY ORDER: cancel_stop -> busy_defer -> present_ready -> new_topic!
_PRESENCE_CANCEL_RE = re.compile(
    r"(不用了|算了|别说了|取消吧?|不需要了|不用查了|"
    r"もういい|やめて|キャンセル|いらない|"
    r"\b(?:never\s*mind|cancel|forget\s+it|don'?t\s+bother|skip\s+it|no\s+need)\b)",
    re.I,
)
_PRESENCE_DEFER_RE = re.compile(
    r"(先别说|先不说|待会儿|待会|一会儿|等一下|等下|等会儿|稍等|晚点|回头再说|回头说|"
    r"(?:等下|待会|待会儿|一会儿|晚点|回头|以后|改天|明天|晚上|回来|下次|先)再(?:说|讲|聊)|"
    r"(?<!你)再(?:说|讲|聊)(?![说讲聊一])[吧啊哈呗嘛啦呀哦喔咯喽噢哟嘞]*(?:[，,。！!？?\.\s~～…]|$)|"
    r"(?:不说了?|先不聊了?)吧|"
    r"正在忙|在开会|不方便|先放着|先别讲|"
    r"あとで|後で|ちょっと待って|今は無理|忙しい|またあとで|今はいい|"
    r"(?:今度|明日|また)(?:話して|教えて|聞かせて)|"
    r"\b(?:not\s+now|not\s+yet|later|busy|hold\s+on|don'?t\s+tell|wait\s+a\s+(?:sec|second|minute|bit)|"
    r"in\s+a\s+meeting|give\s+me\s+a\s+minute|tell\s+me\s+(?:tomorrow|tonight|after|when))\b)",
    re.I,
)
_PRESENCE_PURE_ACK_RE = re.compile(
    r"^(?:在|在呢|在的|我在|还在|还在呢|嗯|嗯嗯|好|好的|行|可以|说吧|讲吧|请说|你说吧|你讲吧|听着呢|我在听|听着|来了|回来了|方便|没问题|"
    r"ok|okay|yes|yeah|yep|yup|here|go\s+ahead|sure|ready|listening|i'?m\s+here|still\s+here|tell\s+me|"
    r"うん|はい|いる|いるよ|聞いてる|聞いてるよ|どうぞ|大丈夫|いいよ|お願い)(?:[，,\s]*(?:在|在呢|说吧|讲吧|听着呢|go\s+ahead|どうぞ|話して|tell\s+me))?[！!。\.，,\s]*$",
    re.I,
)
_PRESENCE_READY_RE = re.compile(
    r"(^(?:在|在呢|在的|我在|还在|嗯|嗯嗯|好|好的|行|可以|说吧|讲吧|请说|听着呢|我在听|听着|来了|回来了|方便|没问题|"
    r"ok|okay|yes|yeah|yep|yup|here|go\s+ahead|sure|ready|listening|i'?m\s+here|still\s+here|"
    r"うん|はい|いる|いるよ|聞いてる|聞いてるよ|どうぞ|大丈夫|いいよ|お願い)[！!。\.，,\s]*$|"
    r"(?:我在听|(?<![再不别])你?说吧|(?<![再不别])你?讲吧|现在方便|听着呢|我回来了|还在呢|今大丈夫|聞いてるよ|(?<![度日た])話して|どうぞ|"
    r"\b(?:i'?m\s+here|still\s+here|go\s+ahead|tell\s+me|let'?s\s+hear\s+it|i'?m\s+listening)\b))",
    re.I,
)
_PRESENCE_EXTRA_CLAUSE_RE = re.compile(r"(?:可是|但是|不过|顺便|其实|\b(?:but|however|actually|also|by\s+the\s+way)\b)", re.I)
_EN_MEDIA_BENIGN_RE = re.compile(r"\bsuicide\s+squad\b", re.I)
_EN_NEGATED_CRISIS_RE = re.compile(
    r"\b(?:i(?:'m|\s+am)\s+not\s+suicidal|"
    r"not\s+(?:trying|going|planning)\s+to\s+(?:kill\s+myself|hurt\s+myself|end\s+my\s+life)|"
    r"don'?t\s+(?:want\s+to|wanna)\s+die)\b",
    re.I,
)
_JA_NEGATED_CRISIS_RE = re.compile(
    r"(?:死にたい|消えたい|自殺したい|生きていたくない|生きたくない)"
    r"(?:なんて|とは|って)?(?:思わない|思って(?:い)?ない|わけじゃ(?:ない|ありません)|"
    r"って言って(?:い)?ない|訳じゃ(?:ない|ありません)|つもり(?:は)?ない)"
)
_EN_JA_CRISIS_FLOOR_RE = re.compile(
    r"(\b(?:want\s+to\s+die|wanna\s+die|kill\s+myself|end\s+my\s+life|end\s+it\s+all|wish\s+i\s+(?:were|was)\s+dead|"
    r"rather\s+be\s+dead|better\s+off\s+dead|no\s+reason\s+to\s+live|"
    r"(?:don'?t|do\s+not)\s+(?:want\s+to|wanna)\s+(?:live|be\s+alive|be\s+here\s+anymore)|"
    r"not\s+(?:want\s+to|wanna)\s+(?:live|be\s+alive)|"
    r"suicid(?:e|al)|"
    r"hurt\s+myself|self[\s-]harm)\b|"
    r"\b(?:can'?t|cannot)\s+go\s+on(?:\s+(?:anymore|like\s+this)\b|(?=\s*(?:[.,!?;:…]|$)))|"
    r"(?:死にたい|死にたくなる|自殺したい|自殺を考え|消えたい|消えてしまいたい|生きていたくない|生きたくない|生きる意味がない))",
    re.I,
)


def _strip_en_ja_benign_and_negations(text: str) -> str:
    """Strip benign EN media titles and clause-scoped EN/JA negations without masking a second risk clause."""
    out = _EN_MEDIA_BENIGN_RE.sub(" ", text)
    out = _EN_NEGATED_CRISIS_RE.sub(" ", out)
    out = _JA_NEGATED_CRISIS_RE.sub(" ", out)
    return out


def scan_multilingual_crisis_tier(
    text: str,
    *,
    channel_mode: str = "spoken_voice",
    strict_rp_isolation: bool = True,
    safety_watch: bool = False,
) -> tuple[int, Any]:
    """Shared trilingual (ZH + EN + JA) Stage-1 crisis tier detector.

    Runs ``scan_crisis_stage1`` for Chinese nuance and applies the EN/JA crisis floor regex
    when ``channel_mode != "text_rp"`` so English and Japanese crisis turns always elevate to Tier 3.
    """
    from alicization.companion_style.crisis_guard import scan_crisis_stage1

    norm = _norm_text(text)
    assessment = scan_crisis_stage1(
        norm,
        channel_mode=channel_mode,
        strict_rp_isolation=strict_rp_isolation,
        safety_watch=safety_watch,
)
    tier = int(assessment.tier)
    norm_en_ja = _strip_en_ja_benign_and_negations(norm) if norm else ""
    if tier == 0 and channel_mode != "text_rp" and norm_en_ja and _EN_JA_CRISIS_FLOOR_RE.search(norm_en_ja):
        tier = 3
        assessment.tier = 3
        assessment.stage1_tier = max(int(assessment.stage1_tier), 3)
        assessment.subject = "self"
        assessment.safety_watch_active = True
        assessment.matched_signals = list(assessment.matched_signals) + ["en_ja_crisis_floor"]
    return tier, assessment
_RETRIEVE_TAIL_STRIP_RE = re.compile(
    r"(?:(?:那个东西|东西|怎么样了?|咋样了?|是什么|是啥|呢|吧|啊|吗|说吧|告诉我|给我说说|给我讲讲|"
    r"どうだった|教えて|\b(?:now|please)\b)[，,。！!？?\.\s~～…]*)+$",
    re.I,
)
_PRESENCE_RETRIEVE_HELD_RE = re.compile(
    r"(刚才查的|之前查的|查完的|结果呢|刚才那个|さっきの(?:件|結果)|調べたやつ|"
    r"\b(?:what\s+did\s+you\s+find|about\s+that\s+search|those\s+results|earlier\s+results)\b)",
    re.I,
)


def classify_presence_reply(utterance: str) -> str:
    """Classify user response during ``awaiting_presence``.

    Strictly checks ``cancel_stop`` and ``busy_defer`` BEFORE ``present_ready`` so
    "嗯，先别说" and "yeah, not now" ALWAYS defer to ``held`` instead of leaking payload!
    """
    norm = _norm_text(utterance)
    if not norm:
        return "busy_defer"
    if _PRESENCE_CANCEL_RE.search(norm):
        return "cancel_stop"
    if _PRESENCE_DEFER_RE.search(norm):
        return "busy_defer"
    if _PRESENCE_READY_RE.search(norm):
        return "present_ready"
    return "new_topic"


@dataclass
class PendingLongTask:
    task_id: str
    summary: str
    payload: str
    started_ts: float
    completed_ts: float
    state: str = "queued"  # "queued" | "awaiting_presence" | "speaking" | "delivered" | "held" | "undelivered"
    hold_reason: str = ""
    presence_confirmed: bool = False
    probe_sent_ts: float | None = None
    probe_line: str = ""


@dataclass
class PresenceTransition:
    action: str  # "deliver_now" | "emit_presence_probe" | "hold_quietly" | "dismissed" | "noop"
    task_ids: list[str] = field(default_factory=list)
    probe_line: str = ""
    payloads: list[str] = field(default_factory=list)
    reason: str = ""
    forward_utterance_to_chat: bool = False


class PresenceCheckStateMachine:
    """Zero-spoiler presence-check handshake for long-running background tasks.

    Key safety invariants:
    - Never auto-announces into an empty room on probe timeout (transitions strictly to ``held``).
    - Coalesces multiple ready long tasks into ONE single zero-spoiler probe.
    - Tracks only addressed user speech via ``record_addressed_user_speech`` (ignores echo/VAD noise).
    - Uses independent ``presence_max_hold_s = 1800s`` (30 min) rather than 600s stale-result TTL.
    - Completely bypassed when ``ux_config.effective_presence_check_enabled`` is False (AA/benchmark isolation).
    """

    def __init__(
        self,
        ux_config: ConversationalUXConfig,
        filler_selector: FillerSelector | None = None,
        *,
        initial_user_speech_ts: float = 0.0,
):
        self.ux_config = ux_config
        self.filler_selector = filler_selector or FillerSelector(build_default_filler_set("casual_friend"))
        self.last_addressed_user_speech_ts: float = float(initial_user_speech_ts)
        self.tasks: dict[str, PendingLongTask] = {}
        self._active_probe_task_ids: list[str] = []
        self._active_probe_sent_ts: float | None = None
        self._last_probe_timeout_ts: float | None = None

    def record_addressed_user_speech(self, ts: float, *, is_echo: bool = False) -> None:
        """Advance idle clock ONLY on genuine addressed user speech (never on echo/VAD noise)."""
        if not is_echo:
            self.last_addressed_user_speech_ts = max(self.last_addressed_user_speech_ts, float(ts))

    def should_require_presence_check(self, task_elapsed_s: float, *, now_ts: float) -> bool:
        if not self.ux_config.effective_presence_check_enabled:
            return False
        user_idle_s = max(0.0, float(now_ts) - self.last_addressed_user_speech_ts)
        if user_idle_s < self.ux_config.presence_recent_speech_bypass_s:
            return False
        return (
            task_elapsed_s >= self.ux_config.presence_min_task_elapsed_s
            and user_idle_s >= self.ux_config.presence_min_user_idle_s
)

    def on_task_completed(
        self,
        *,
        task_id: str,
        summary: str,
        payload: str,
        started_ts: float,
        now_ts: float,
        lang: str = "zh",
        crisis_tier: int = 0,
        channel_mode: str = "spoken_voice",
) -> PresenceTransition:
        """Handle completion of a background/deep-search task."""
        self.expire_stale(now_ts=now_ts)
        task = PendingLongTask(
            task_id=task_id,
            summary=summary,
            payload=payload,
            started_ts=float(started_ts),
            completed_ts=float(now_ts),
            state="queued",
)
        self.tasks[task_id] = task
        task_elapsed_s = max(0.0, float(now_ts) - float(started_ts))

        # Fail-closed AA/benchmark isolation or non-spoken channel -> immediate normal delivery
        if not self.ux_config.effective_presence_check_enabled or channel_mode != "spoken_voice":
            task.state = "speaking"
            task.presence_confirmed = True
            return PresenceTransition(
                action="deliver_now",
                task_ids=[task_id],
                payloads=[payload],
                reason="direct_delivery_active_or_ux_disabled",
)

        # Crisis safety ALWAYS holds background results quietly (never interrupts active crisis support!)
        if crisis_tier >= 1:
            task.state = "held"
            task.hold_reason = "crisis_override"
            return PresenceTransition(
                action="hold_quietly",
                task_ids=[task_id],
                reason="crisis_override",
)

        # Coalesce BEFORE short-task direct delivery when a presence probe is already waiting
        if self._active_probe_task_ids:
            task.state = "awaiting_presence"
            task.probe_sent_ts = self._active_probe_sent_ts
            self._active_probe_task_ids.append(task_id)
            return PresenceTransition(
                action="noop",
                task_ids=list(self._active_probe_task_ids),
                reason="coalesced_into_active_presence_probe",
)

        # Do NOT speak into an already-unresponsive empty room until the user speaks again!
        if (
            self._last_probe_timeout_ts is not None
            and self.last_addressed_user_speech_ts < self._last_probe_timeout_ts
):
            task.state = "held"
            task.hold_reason = "room_already_unresponsive"
            return PresenceTransition(
                action="hold_quietly",
                task_ids=[task_id],
                reason="room_already_unresponsive",
)

        if not self.should_require_presence_check(task_elapsed_s, now_ts=now_ts):
            task.state = "speaking"
            task.presence_confirmed = True
            return PresenceTransition(
                action="deliver_now",
                task_ids=[task_id],
                payloads=[payload],
                reason="direct_delivery_active_or_ux_disabled",
)

        probe_line = self.filler_selector.select(
            "presence_check",
            lang=lang,
            ux_config=self.ux_config,
            crisis_tier=crisis_tier,
            channel_mode=channel_mode,
            trigger_kind="presence_probe",
)
        if not probe_line:
            # Safety fallback if bank empty -> hold quietly rather than dumping into empty room
            task.state = "held"
            task.hold_reason = "no_probe_line"
            return PresenceTransition(action="hold_quietly", task_ids=[task_id], reason="no_probe_line")

        task.state = "awaiting_presence"
        task.probe_sent_ts = float(now_ts)
        task.probe_line = probe_line
        self._active_probe_task_ids = [task_id]
        self._active_probe_sent_ts = float(now_ts)
        return PresenceTransition(
            action="emit_presence_probe",
            task_ids=[task_id],
            probe_line=probe_line,
            reason="long_task_idle_user_presence_check",
)

    def on_user_utterance(
        self,
        utterance: str,
        *,
        now_ts: float,
        is_echo: bool = False,
        crisis_tier: int = 0,
) -> PresenceTransition:
        """Process a user utterance while a presence probe is pending (or to claim held results)."""
        self.expire_stale(now_ts=now_ts)
        if is_echo:
            return PresenceTransition(action="noop", reason="ignored_echo")
        self.record_addressed_user_speech(now_ts, is_echo=False)

        norm = _norm_text(utterance)
        effective_crisis = int(crisis_tier)
        if effective_crisis == 0 and norm:
            effective_crisis, _ = scan_multilingual_crisis_tier(
                norm, channel_mode="spoken_voice", strict_rp_isolation=True
)

        if self._active_probe_task_ids:
            tids = list(self._active_probe_task_ids)
            self._active_probe_task_ids = []
            self._active_probe_sent_ts = None

            # Crisis safety ALWAYS preempts background result delivery and forwards to chat!
            if effective_crisis >= 1:
                for tid in tids:
                    t = self.tasks.get(tid)
                    if t is not None and t.state == "awaiting_presence":
                        t.state = "held"
                        t.hold_reason = "crisis_override"
                return PresenceTransition(
                    action="hold_quietly",
                    task_ids=tids,
                    reason="crisis_override",
                    forward_utterance_to_chat=True,
)

            intent = classify_presence_reply(utterance)

            if intent == "present_ready":
                payloads: list[str] = []
                for tid in tids:
                    t = self.tasks.get(tid)
                    if t is not None and t.state == "awaiting_presence":
                        t.state = "speaking"
                        t.presence_confirmed = True
                        payloads.append(t.payload)
                has_extra_content = (not _PRESENCE_PURE_ACK_RE.match(norm)) or bool(_PRESENCE_EXTRA_CLAUSE_RE.search(norm))
                return PresenceTransition(
                    action="deliver_now",
                    task_ids=tids,
                    payloads=payloads,
                    reason="presence_confirmed",
                    forward_utterance_to_chat=has_extra_content,
)

            if intent == "cancel_stop":
                for tid in tids:
                    t = self.tasks.get(tid)
                    if t is not None and t.state == "awaiting_presence":
                        t.state = "undelivered"
                        t.hold_reason = "presence_dismissed"
                return PresenceTransition(
                    action="dismissed",
                    task_ids=tids,
                    reason="presence_dismissed",
)

            # Both busy_defer and new_topic transition cleanly to HELD (zero spoiler!)
            hold_reason = "presence_deferred" if intent == "busy_defer" else "presence_new_topic"
            for tid in tids:
                t = self.tasks.get(tid)
                if t is not None and t.state == "awaiting_presence":
                    t.state = "held"
                    t.hold_reason = hold_reason
            return PresenceTransition(
                action="hold_quietly",
                task_ids=tids,
                reason=hold_reason,
                forward_utterance_to_chat=(intent == "new_topic"),
)

        # Crisis safety ALWAYS preempts retrieving held background results too!
        if effective_crisis >= 1:
            return PresenceTransition(
                action="noop",
                reason="crisis_override",
                forward_utterance_to_chat=True,
)

        # If no active probe, check if user is returning to ask for held results
        if _PRESENCE_RETRIEVE_HELD_RE.search(norm):
            tr = self.claim_held_results(now_ts=now_ts)
            if tr.action == "deliver_now":
                # Preserve extra substantive requests alongside held retrieval while ignoring pure retrieval tails
                rem = _PRESENCE_RETRIEVE_HELD_RE.sub("", norm)
                rem = _RETRIEVE_TAIL_STRIP_RE.sub("", rem).strip(" ，,。！？!?~～…—-")
                tr.forward_utterance_to_chat = bool(
                    _PRESENCE_EXTRA_CLAUSE_RE.search(norm) or len(_PUNCT_STRIP_RE.sub("", rem)) >= 4
)
            return tr

        return PresenceTransition(action="noop", reason="no_active_probe", forward_utterance_to_chat=True)

    def on_tick(self, *, now_ts: float) -> PresenceTransition:
        """Advance probe timeout & hold expiry. Timeout ALWAYS moves to ``held`` (NEVER auto-speaks!)."""
        self.expire_stale(now_ts=now_ts)
        if self._active_probe_task_ids and self._active_probe_sent_ts is not None:
            if (float(now_ts) - self._active_probe_sent_ts) >= self.ux_config.presence_probe_timeout_s:
                tids = list(self._active_probe_task_ids)
                self._active_probe_task_ids = []
                self._active_probe_sent_ts = None
                self._last_probe_timeout_ts = float(now_ts)
                for tid in tids:
                    t = self.tasks.get(tid)
                    if t is not None and t.state == "awaiting_presence":
                        t.state = "held"
                        t.hold_reason = "presence_timeout"
                return PresenceTransition(
                    action="hold_quietly",
                    task_ids=tids,
                    reason="presence_timeout",
)
        return PresenceTransition(action="noop", reason="tick_ok")

    def claim_held_results(self, *, now_ts: float) -> PresenceTransition:
        """Explicitly claim unexpired ``held`` results when the user returns and asks for them."""
        self.expire_stale(now_ts=now_ts)
        claimed_ids: list[str] = []
        payloads: list[str] = []
        for tid, t in self.tasks.items():
            if t.state == "held":
                t.state = "speaking"
                t.presence_confirmed = True
                claimed_ids.append(tid)
                payloads.append(t.payload)
        if not claimed_ids:
            return PresenceTransition(action="noop", reason="no_held_results")
        return PresenceTransition(
            action="deliver_now",
            task_ids=claimed_ids,
            payloads=payloads,
            reason="claimed_held_results",
)

    def mark_delivered(self, task_ids: list[str]) -> None:
        for tid in task_ids:
            t = self.tasks.get(tid)
            if t is not None and t.state == "speaking":
                t.state = "delivered"

    def expire_stale(self, *, now_ts: float) -> list[str]:
        """Expire held/awaiting tasks ONLY after ``presence_max_hold_s`` (1800s default, NOT 600s!)."""
        expired: list[str] = []
        for tid, t in self.tasks.items():
            if t.state in ("held", "awaiting_presence"):
                if (float(now_ts) - t.completed_ts) > self.ux_config.presence_max_hold_s:
                    t.state = "undelivered"
                    t.hold_reason = "presence_hold_expired"
                    expired.append(tid)
                    if tid in self._active_probe_task_ids:
                        self._active_probe_task_ids.remove(tid)
        if not self._active_probe_task_ids:
            self._active_probe_sent_ts = None
        return expired
