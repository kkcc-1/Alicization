"""Configuration for Training-Free Think-While-Speaking (TWS) brain mode.

Supports Alicization's two native open-source local serving protocols with zero weight modifications:
  * ``vllm_completions``  - Local vLLM ``/v1/completions`` for text cascade reasoning models
                            (e.g. Qwen3.8-27B / Qwen3.6-35B), reusing automatic prefix caching.
  * ``vllm_omni_chat``    - Local vLLM-Omni ``/v1/chat/completions`` for native audio reasoning
                            models (e.g. ``fishaudio/realtime1-mini-thinker``) using
                            ``input_audio`` + ``continue_final_message``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

PROTOCOLS = frozenset({"vllm_completions", "vllm_omni_chat"})
THINK_MODES = frozenset({"auto", "always", "never"})
FIRST_SEGMENTS = frozenset({"think_first", "speak_first"})
PACING_MODES = frozenset({"mind_paced", "fixed_stride"})
MID_STYLES = frozenset({"inline_think", "user_turn"})
TOOL_FORMATS = frozenset({"qwen3_coder", "hermes"})
THINK_TEMPLATE_STYLES = frozenset({"qwen", "compact"})

DEFAULT_THINK_OPEN = "<think>"
DEFAULT_THINK_CLOSE = "</think>"


def validate_think_delimiters(
    open_tag: str,
    close_tag: str,
    *,
    extra_pairs: tuple[tuple[str, str], ...] = (),
) -> tuple[tuple[str, str], ...]:
    """Canonically validate reasoning delimiter pairs shared across config, splitters, and filters.

    Returns deduplicated active pairs including default ``("<think>", "</think>")``.
    Rejects:
      - empty/non-string tags or open == close,
      - half-custom or cross-role collisions with default ``<think>``/``</think>``,
      - duplicate open tags mapped to differing close tags,
      - any open tag colliding with any close tag across active pairs,
      - prefix-overlapping distinct tags (which break chunk-split vs whole-push invariance).
    """
    if not isinstance(open_tag, str) or not open_tag.strip():
        raise ValueError(f"think_open must be a non-empty string, got {open_tag!r}")
    if not isinstance(close_tag, str) or not close_tag.strip():
        raise ValueError(f"think_close must be a non-empty string, got {close_tag!r}")
    if open_tag == close_tag:
        raise ValueError(f"think_open and think_close must be distinct, got {open_tag!r}")
    if (open_tag, close_tag) != (DEFAULT_THINK_OPEN, DEFAULT_THINK_CLOSE):
        if open_tag in (DEFAULT_THINK_OPEN, DEFAULT_THINK_CLOSE) or close_tag in (
            DEFAULT_THINK_OPEN,
            DEFAULT_THINK_CLOSE,
        ):
            raise ValueError(
                f"custom think delimiters ({open_tag!r}, {close_tag!r}) cannot collide with default "
                f"({DEFAULT_THINK_OPEN!r}, {DEFAULT_THINK_CLOSE!r})"
            )

    resolved: list[tuple[str, str]] = []
    seen_opens: dict[str, str] = {}
    for pair in ((open_tag, close_tag), *extra_pairs, (DEFAULT_THINK_OPEN, DEFAULT_THINK_CLOSE)):
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError(f"reasoning delimiter pair must be a 2-tuple, got {pair!r}")
        op, cl = pair
        if not isinstance(op, str) or not op.strip() or not isinstance(cl, str) or not cl.strip():
            raise ValueError(f"reasoning delimiters must be non-empty strings, got ({op!r}, {cl!r})")
        if op == cl:
            raise ValueError(f"reasoning open and close delimiters must be distinct, got {op!r}")
        if op in seen_opens:
            if seen_opens[op] != cl:
                raise ValueError(
                    f"ambiguous reasoning delimiters for open_tag {op!r}: {seen_opens[op]!r} vs {cl!r}"
                )
            continue
        seen_opens[op] = cl
        resolved.append((op, cl))

    opens = {op for op, _cl in resolved}
    closes = {cl for _op, cl in resolved}
    cross = opens & closes
    if cross:
        raise ValueError(f"reasoning delimiter cross-role collision (open == close): {sorted(cross)!r}")

    all_tags = sorted(opens | closes)
    _TOOL_MARKERS = (
        "<tool_call>", "</tool_call>", "<function=", "</function>", "<parameter=", "</parameter>",
    )
    for t in all_tags:
        if t.startswith("{") or t.startswith("}"):
            raise ValueError(
                f"reasoning delimiter {t!r} must not start with '{{' or '}}' (ambiguous with JSON envelopes)"
            )
        for tm in _TOOL_MARKERS:
            if t in tm or tm in t:
                raise ValueError(
                    f"reasoning delimiter {t!r} conflicts with tool marker {tm!r}"
                )
    for i, a in enumerate(all_tags):
        for b in all_tags[i + 1 :]:
            if a in b or b in a:
                raise ValueError(
                    f"ambiguous substring-overlapping reasoning delimiters: {a!r} vs {b!r}"
                )
    return tuple(resolved)

DEFAULT_SIMPLE_TURNS: tuple[str, ...] = (
    # Chinese
    "你好", "您好", "谢谢", "多谢", "再见", "拜拜", "好的", "好", "好吧", "可以", "行", "行吧", "没问题",
    "没事", "没事儿", "算了", "嗯", "嗯嗯", "嗯哼", "哦", "哦哦", "噢", "对", "是的", "明白", "收到",
    "喂", "喂喂", "喂喂喂", "在吗", "能听到吗", "听得到吗", "怎么了", "怎么回事", "怎么回事啊", "啥情况", "稍等", "等一下", "等等",
    # Japanese
    "こんにちは", "おはよう", "おはようございます", "こんばんは", "ありがとう", "ありがとうございます",
    "さようなら", "バイバイ", "はい", "うん", "了解", "わかりました", "オッケー", "大丈夫", "いいよ", "いいですよ",
    "もしもし", "ちょっと待って", "どうしたの", "なるほど", "そうだね",
    # English
    "hi", "hello", "hey", "thanks", "thank you", "bye", "goodbye", "ok", "okay", "yes", "yeah", "got it",
    "sure", "alright", "all right", "gotcha", "no problem", "never mind", "wait", "hold on", "what happened", "can you hear me",
)


@dataclass(frozen=True)
class TwsConfig:
    enabled: bool = False
    protocol: str = "vllm_completions"          # vllm_completions | vllm_omni_chat
    mid_style: str = "auto"                     # auto -> user_turn (vllm_completions) | inline_think (vllm_omni_chat)
    tool_format: str = "qwen3_coder"            # qwen3_coder | hermes (vllm_completions ChatML tool rendering)

    # Think routing & MPS-style dynamic speak_first
    think_mode: str = "auto"                    # auto | always | never
    simple_turns: tuple[str, ...] = DEFAULT_SIMPLE_TURNS
    first_segment: str = "think_first"          # think_first | speak_first
    opener_max_tokens: int = 20                 # soft token target (~MPS 20 text tokens) for dynamic speak_first opener
    opener_grace_tokens: int = 12               # extra grace window after soft target to finish a safe sentence/clause boundary

    # Mind pacing (Formulation progress gate)
    pacing_mode: str = "mind_paced"             # mind_paced | fixed_stride (uniform stride ablation)
    fixed_stride_tokens: int | None = None      # uniform token stride across all segments under fixed_stride (None -> first_think_tokens)
    disable_boundary_align: bool = False        # pure single-variable ablation: keep two-stage (first_think_tokens -> pace_tokens) but ignore sentence boundaries
    first_think_tokens: int = 120               # first A call waits for sentence end after this many F tokens
    think_first_tokens: int = 180               # hard cap for first A call without sentence end
    pace_tokens: int = 64                       # subsequent A calls: new F tokens + sentence end
    pace_max_tokens: int = 112                  # hard cap for subsequent A calls
    max_think_tokens: int = 1536                # Formulation budget before forced close (LIMIT_NOTE)

    # Playback watermark gate (driven by Controller AudioWorklet playback_state + local estimates)
    disable_watermark: bool = False             # internal scheduling ablation: bypass playback watermark & max_pending_segments gating
    tau_seconds: float = 1.2                    # start next A call once buffered audio <= tau
    tau_auto: bool = True                       # adapt tau to measured A lead + TTS lead + tau_margin
    tau_margin: float = 0.3
    max_pending_segments: int = 2               # max emitted segments not yet fully rendered/synthesized
    seconds_per_char: float = 0.18              # fallback duration estimate per CJK char before playback ack

    # Articulation segment sizing & spoken pipeline
    first_min_segment_tokens: int = 4           # shortest first substantive segment before punctuation cut
    min_segment_tokens: int = 12                # shortest subsequent segment before punctuation cut
    max_segment_tokens: int = 28                # hard token cap per mid-thought A call
    max_continuation_tokens: int = 512          # token cap for final continuation after F closes (offline Suite v2 overrides to 4096)
    emit_min_chars: int = 4                     # minimum committed chars before emitting a mid-call clause
    comma_min_chars: int = 0                    # post-first-segment min chars before splitting on commas (0 => emit_min_chars)
    hold_chars: int = 48                        # SpokenText emphasis hold cap
    spoken_v2: bool = True                      # table-safe & unmatched-emphasis-safe SpokenText
    math_speech: bool = True                    # spoken LaTeX / arithmetic conversion
    relax_brevity_prompt: bool = False          # strip short/concise directives from system/reminder so <think> depth does not collapse

    # Sampling overrides (None -> inherit request sampling / safe defaults)
    f_temperature: float | None = None          # Formulation sampling temperature (default 0.6)
    a_temperature: float | None = None          # Articulation sampling temperature (default 0.3)

    # Optional quality guards (default OFF per latency/accuracy trade-off)
    content_gate: bool = False                  # verify mid-thought candidates before emitting
    gate_checks: int = 2                        # 1 = no-early-answer only, 2 = + faithfulness check

    # Transport & lifecycle bounds
    stream_read_timeout_s: float = 120.0
    abort_timeout_s: float = 3.0
    poll_interval_s: float = 0.015              # scheduler wakeup fallback when waiting on F or playback

    # Optional special-token strings for raw ChatML rendering
    im_start: str = "<|im_start|>"
    im_end: str = "<|im_end|>"
    think_open: str = "<think>"
    think_close: str = "</think>"
    # Explicit framing contract: True when the serving prompt/chat template prefills `<think>\n` (R10-P1-03).
    prompt_prefills_think_open: bool = True
    # Explicit server-side reasoning parser contract (vllm_omni_chat): True when vLLM-Omni runs with
    # `--reasoning-parser` (e.g. `qwen3`), so empty-reasoning completions without `delta.reasoning` are
    # recognized immediately as post-think content / tool calls rather than falling back to raw-tag parsing.
    server_reasoning_parser: bool = False
    # Inline assistant `<think>...</think>` formatting for `continue_final_message=True` chat templates:
    #   "qwen"    -> `<think>\n{inner}\n</think>\n\n{spoken}` (Qwen3.x, fishaudio/realtime1-mini-thinker)
    #   "compact" -> `<think>{inner}</think>{spoken}`         (Bailing V3 / Ming-3.0-audio)
    think_template_style: str = "qwen"

    def __post_init__(self) -> None:
        if self.mid_style == "auto":
            resolved = "inline_think" if self.protocol == "vllm_omni_chat" else "user_turn"
            object.__setattr__(self, "mid_style", resolved)

    def validate(self) -> "TwsConfig":
        if self.protocol not in PROTOCOLS:
            raise ValueError(f"tws.protocol must be one of {sorted(PROTOCOLS)}, got {self.protocol!r}")
        if self.mid_style not in MID_STYLES:
            raise ValueError(f"tws.mid_style must be one of {sorted(MID_STYLES)}, got {self.mid_style!r}")
        if self.protocol == "vllm_omni_chat" and self.mid_style != "inline_think":
            raise ValueError(
                "tws.protocol='vllm_omni_chat' requires tws.mid_style='inline_think' "
                "(chat templates strip historical <think> blocks on user_turn)"
            )
        if self.tool_format not in TOOL_FORMATS:
            raise ValueError(f"tws.tool_format must be one of {sorted(TOOL_FORMATS)}, got {self.tool_format!r}")
        if self.think_mode not in THINK_MODES:
            raise ValueError(f"tws.think_mode must be one of {sorted(THINK_MODES)}, got {self.think_mode!r}")
        if self.first_segment not in FIRST_SEGMENTS:
            raise ValueError(f"tws.first_segment must be one of {sorted(FIRST_SEGMENTS)}, got {self.first_segment!r}")
        if self.pacing_mode not in PACING_MODES:
            raise ValueError(f"tws.pacing_mode must be one of {sorted(PACING_MODES)}, got {self.pacing_mode!r}")
        if self.think_template_style not in THINK_TEMPLATE_STYLES:
            raise ValueError(
                f"tws.think_template_style must be one of {sorted(THINK_TEMPLATE_STYLES)}, got {self.think_template_style!r}"
            )
        for name in (
            "enabled", "disable_boundary_align", "disable_watermark", "tau_auto", "spoken_v2", "math_speech", "content_gate",
            "prompt_prefills_think_open", "server_reasoning_parser", "relax_brevity_prompt",
        ):
            val = getattr(self, name)
            if not isinstance(val, bool):
                raise ValueError(f"tws.{name} must be a boolean, got {val!r}")
        if self.server_reasoning_parser and self.protocol != "vllm_omni_chat":
            raise ValueError("tws.server_reasoning_parser=True is only supported for tws.protocol='vllm_omni_chat'")
        tag_vals: list[str] = []
        for name in ("im_start", "im_end", "think_open", "think_close"):
            val = getattr(self, name)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"tws.{name} must be a non-empty control tag string, got {val!r}")
            tag_vals.append(val)
        if len(set(tag_vals)) != len(tag_vals):
            raise ValueError(f"tws control tags (im_start, im_end, think_open, think_close) must all be distinct, got {tag_vals!r}")
        validate_think_delimiters(self.think_open, self.think_close)
        for name in (
            "first_think_tokens", "think_first_tokens", "pace_tokens", "pace_max_tokens", "max_think_tokens",
            "max_pending_segments", "first_min_segment_tokens", "min_segment_tokens", "max_segment_tokens",
            "opener_max_tokens", "max_continuation_tokens", "emit_min_chars", "hold_chars", "gate_checks",
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"tws.{name} must be a positive integer, got {val!r}")
        if self.fixed_stride_tokens is not None and (
            isinstance(self.fixed_stride_tokens, bool)
            or not isinstance(self.fixed_stride_tokens, int)
            or self.fixed_stride_tokens <= 0
        ):
            raise ValueError(f"tws.fixed_stride_tokens must be None or a positive integer, got {self.fixed_stride_tokens!r}")
        if isinstance(self.comma_min_chars, bool) or not isinstance(self.comma_min_chars, int) or self.comma_min_chars < 0:
            raise ValueError(f"tws.comma_min_chars must be a non-negative integer, got {self.comma_min_chars!r}")
        if isinstance(self.opener_grace_tokens, bool) or not isinstance(self.opener_grace_tokens, int) or self.opener_grace_tokens < 0:
            raise ValueError(f"tws.opener_grace_tokens must be a non-negative integer, got {self.opener_grace_tokens!r}")
        for name in ("tau_seconds", "tau_margin", "seconds_per_char", "stream_read_timeout_s", "abort_timeout_s", "poll_interval_s"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"tws.{name} must be a finite number, got {val!r}")
        for name in ("seconds_per_char", "stream_read_timeout_s", "abort_timeout_s", "poll_interval_s"):
            if getattr(self, name) <= 0:
                raise ValueError(f"tws.{name} must be > 0, got {getattr(self, name)!r}")
        for name in ("f_temperature", "a_temperature"):
            val = getattr(self, name)
            if val is not None and (isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0):
                raise ValueError(f"tws.{name} must be None or a finite non-negative number, got {val!r}")
        if self.first_think_tokens > self.think_first_tokens:
            raise ValueError("tws.first_think_tokens must not exceed tws.think_first_tokens")
        if self.pace_tokens > self.pace_max_tokens:
            raise ValueError("tws.pace_tokens must not exceed tws.pace_max_tokens")
        if self.tau_seconds < 0 or self.tau_margin < 0:
            raise ValueError("tws.tau_seconds and tws.tau_margin must be >= 0")
        if self.gate_checks > 2:
            raise ValueError("tws.gate_checks must be 1 or 2")
        if not isinstance(self.simple_turns, tuple) or any(not isinstance(x, str) for x in self.simple_turns):
            raise ValueError("tws.simple_turns must be a tuple of strings")
        return self

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> "TwsConfig":
        if not raw:
            return cls(enabled=False)
        data = dict(raw)
        valid_keys = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - valid_keys)
        if unknown:
            raise ValueError(f"unknown tws config keys: {unknown}")
        # Default mid_style to inline_think for vllm_omni_chat so chat templates never strip history <think>.
        proto = str(data.get("protocol") or "vllm_completions")
        if "mid_style" not in data and proto == "vllm_omni_chat":
            data["mid_style"] = "inline_think"
        if "simple_turns" in data:
            raw_st = data["simple_turns"]
            if raw_st is None:
                data["simple_turns"] = DEFAULT_SIMPLE_TURNS
            elif isinstance(raw_st, (str, bytes)) or not isinstance(raw_st, (list, tuple)):
                raise ValueError(f"tws.simple_turns must be a sequence of strings, got {type(raw_st).__name__}")
            else:
                if any(not isinstance(x, str) for x in raw_st):
                    raise ValueError("tws.simple_turns entries must all be strings")
                data["simple_turns"] = tuple(raw_st)
        cfg = cls(**data)
        return cfg.validate()
