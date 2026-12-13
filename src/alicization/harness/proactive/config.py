"""Configuration for the Proactive Relational Companion engine (Track B v2).

Zero-intrusion companion layer built strictly on top of frozen Memory V4.1 read APIs.
Desktop timing parameters (`desktop_*`) are strictly isolated from companion `ProactiveGate`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from typing import Any

DEFAULT_PROACTIVE_DIR = "./deploy/data/proactive"

FREQUENCY_PRESETS: dict[str, dict[str, Any]] = {
    "gentle": {
        "min_idle_s": 300.0,
        "poll_interval_s": 60.0,
        "max_cross_persona_outreach_24h": 1,
        "cold_greeting_cooldown_s": 1800.0,
    },
    "balanced": {
        "min_idle_s": 120.0,
        "poll_interval_s": 30.0,
        "max_cross_persona_outreach_24h": 3,
        "cold_greeting_cooldown_s": 900.0,
    },
    "active": {
        "min_idle_s": 45.0,
        "poll_interval_s": 15.0,
        "max_cross_persona_outreach_24h": 6,
        "cold_greeting_cooldown_s": 300.0,
    },
}


def _require_finite(name: str, val: Any, *, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if lo is not None and f < lo:
        raise ValueError(f"{name} must be >= {lo}, got {f}")
    if hi is not None and f > hi:
        raise ValueError(f"{name} must be <= {hi}, got {f}")
    return f


def _require_int(name: str, val: Any, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer, got {val!r}")
    if lo is not None and val < lo:
        raise ValueError(f"{name} must be >= {lo}, got {val}")
    if hi is not None and val > hi:
        raise ValueError(f"{name} must be <= {hi}, got {val}")
    return val


@dataclass
class PersonaProactiveProfile:
    """Persona-differentiated restraint, cooldown, and speaking-style thresholds."""

    persona_id: str
    display_name: str
    utility_threshold: float = 0.56
    friend_stage_delta: float = 0.08
    acquaintance_stage_delta: float = 0.34
    light_checkin_delta: float = 0.06
    max_outreach_24h: int = 1
    min_gap_hours: float = 12.0
    base_cooldown_hours: float = 24.0
    max_cjk_chars: int = 80
    max_en_words: int = 38
    style_note_zh: str = ""
    style_note_ja: str = ""
    style_note_en: str = ""
    inner_life_anchors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        self.persona_id = str(self.persona_id or "").strip().lower()
        if not self.persona_id:
            raise ValueError("persona_id must be a non-empty string")
        self.utility_threshold = _require_finite("utility_threshold", self.utility_threshold, lo=0.0, hi=2.0)
        self.friend_stage_delta = _require_finite("friend_stage_delta", self.friend_stage_delta, lo=0.0, hi=1.0)
        self.acquaintance_stage_delta = _require_finite(
            "acquaintance_stage_delta", self.acquaintance_stage_delta, lo=0.0, hi=1.0
)
        self.light_checkin_delta = _require_finite("light_checkin_delta", self.light_checkin_delta, lo=0.0, hi=1.0)
        self.max_outreach_24h = _require_int("max_outreach_24h", self.max_outreach_24h, lo=0)
        self.min_gap_hours = _require_finite("min_gap_hours", self.min_gap_hours, lo=0.0)
        self.base_cooldown_hours = _require_finite("base_cooldown_hours", self.base_cooldown_hours, lo=0.0)
        self.max_cjk_chars = _require_int("max_cjk_chars", self.max_cjk_chars, lo=20, hi=300)
        self.max_en_words = _require_int("max_en_words", self.max_en_words, lo=8, hi=120)
        if isinstance(self.inner_life_anchors, str):
            raise ValueError("inner_life_anchors must be a list/tuple of strings, not a single string")
        if isinstance(self.inner_life_anchors, list):
            self.inner_life_anchors = tuple(str(x) for x in self.inner_life_anchors)
        elif not isinstance(self.inner_life_anchors, tuple):
            raise ValueError(f"inner_life_anchors must be a list/tuple, got {type(self.inner_life_anchors).__name__}")


def default_persona_profiles() -> dict[str, PersonaProactiveProfile]:
    """Built-in persona profiles aligned with configs/personas/alice.yaml and polite register presets."""
    return {
        "polite": PersonaProactiveProfile(
            persona_id="polite",
            display_name="ハナ",
            utility_threshold=0.58,
            friend_stage_delta=0.10,
            acquaintance_stage_delta=0.34,
            light_checkin_delta=0.07,
            max_outreach_24h=1,
            min_gap_hours=12.0,
            base_cooldown_hours=36.0,
            max_cjk_chars=85,
            max_en_words=40,
            style_note_zh="温婉礼貌陪伴者：端庄温和、克制有礼（常用柔和敬语/礼貌措辞），关心体贴不越界，绝不打探隐私或施加压力。",
            style_note_ja="丁寧な話し相手：上品でやわらかなです・ます調（一人称は「わたくし」）。控えめな思いやりを大切にし、踏み込みすぎない。",
            style_note_en="Polite companion: poised, courteous, gently warm and restrained; thoughtful without ever being intrusive or pushy.",
            inner_life_anchors=(
                "tea and quiet afternoon reflection",
                "calligraphy and quiet journaling",
                "reading mystery novels",
                "seasonal flowers and peaceful walks",
),
),
        "alice": PersonaProactiveProfile(
            persona_id="alice",
            display_name="アリス",
            utility_threshold=0.46,
            friend_stage_delta=0.07,
            acquaintance_stage_delta=0.34,
            light_checkin_delta=0.04,
            max_outreach_24h=1,
            min_gap_hours=12.0,
            base_cooldown_hours=24.0,
            max_cjk_chars=75,
            max_en_words=35,
            style_note_zh="アリス（Alice）：活泼温暖、自然亲近、简短轻快（1-2短句，<=75字），像贴心朋友或伴侣轻搭话留白，绝不缠人说教。",
            style_note_ja="アリス：明るく親しみやすいタメ口（一人称は「わたし」）。短く一〜二文（80文字以内）で軽く声をかけ、返事しやすい余白を残す。",
            style_note_en="Alice: bright, warm, approachable, and concise (1-2 short natural sentences); leaves comfortable breathing room and never nags.",
            inner_life_anchors=(
                "humming and practicing bright songs behind the screen",
                "watching the evening sky and wishing to see real cherry blossoms and stars",
                "curiosity about cats and strawberry daifuku stories",
),
),
    }


@dataclass
class ProactiveConfig:
    """Top-level configuration for the Proactive Relational Companion engine (v2)."""

    enabled: bool = False
    dir: str = DEFAULT_PROACTIVE_DIR
    # Quiet window [quiet_from_hour, quiet_until_hour) in local time (e.g. 23 -> 07 wraps midnight)
    quiet_from_hour: int = 23
    quiet_until_hour: int = 7
    # Cross-persona shared 24h fatigue budget
    max_cross_persona_outreach_24h: int = 1
    # Exponential cooldown backoff multiplier upon cold reply / barge-in / dismissal
    cooldown_backoff_multiplier: float = 2.0
    max_cooldown_hours: float = 168.0
    # L2 utility weights (conservative LCB = utility - lcb_uncertainty_margin)
    urgency_weight: float = 0.44
    emotional_weight: float = 0.56
    recency_same_day_bonus: float = 0.08
    recency_stale_penalty_per_day: float = 0.025
    lcb_uncertainty_margin: float = 0.05
    sensitive_threshold_bonus: float = 0.08
    # Matched-sigma Gaussian CDF uncertainty (1.645 * 0.03 ~= 0.05 LCB margin; cuts ECE without altering actions!)
    utility_noise_sigma: float = 0.03
    calibration_temperature: float = 0.10  # retained for backward config compatibility
    # Deterministic hard-gate calibrated posteriors in [0.5, 1.0]
    p_silent_hard_gate: float = 0.99
    p_silent_defer_gate: float = 0.98
    p_silent_withdraw: float = 0.99
    # Desktop event-stream timing config — strictly isolated from companion ProactiveGate
    desktop_utility_threshold: float = 0.52
    desktop_interruptive_threshold: float = 0.72
    desktop_calibration_temp: float = 0.14
    desktop_cooldown_steps: int = 0
    desktop_surface: str = "passive_suggestion"  # passive_suggestion | interruptive
    # Live full-duplex scheduler opt-in (strictly OFF by default so existing configs never auto-activate)
    live_outreach: bool = False
    voice_outreach: bool = False
    frequency_preset: str = "balanced"  # gentle | balanced | active | custom
    poll_interval_s: float = 30.0
    min_idle_s: float = 120.0
    allow_cold_greeting: bool = False
    cold_greeting_cooldown_s: float = 900.0
    # Explicit user Do-Not-Disturb flag (wired into both cold & clue gates; persisted in user_prefs)
    dnd: bool = False
    # Persona profiles (dict key MUST equal profile.persona_id)
    personas: dict[str, PersonaProactiveProfile] = field(default_factory=default_persona_profiles)

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("proactive.enabled must be bool")
        if not isinstance(self.live_outreach, bool):
            raise ValueError("proactive.live_outreach must be bool")
        if not isinstance(self.voice_outreach, bool):
            raise ValueError("proactive.voice_outreach must be bool")
        if not isinstance(self.allow_cold_greeting, bool):
            raise ValueError("proactive.allow_cold_greeting must be bool")
        if not isinstance(self.dnd, bool):
            raise ValueError("proactive.dnd must be bool")
        self.frequency_preset = str(self.frequency_preset or "balanced").strip().lower()
        if self.frequency_preset not in ("gentle", "balanced", "active", "custom"):
            raise ValueError(
                f"proactive.frequency_preset must be gentle|balanced|active|custom, got {self.frequency_preset!r}"
)
        self.poll_interval_s = _require_finite("poll_interval_s", self.poll_interval_s, lo=0.05, hi=3600.0)
        self.min_idle_s = _require_finite("min_idle_s", self.min_idle_s, lo=0.0, hi=86400.0)
        self.cold_greeting_cooldown_s = _require_finite(
            "cold_greeting_cooldown_s", self.cold_greeting_cooldown_s, lo=10.0, hi=86400.0
)
        self.quiet_from_hour = _require_int("quiet_from_hour", self.quiet_from_hour, lo=0, hi=23)
        self.quiet_until_hour = _require_int("quiet_until_hour", self.quiet_until_hour, lo=0, hi=23)
        if self.quiet_from_hour == self.quiet_until_hour:
            raise ValueError("quiet_from_hour and quiet_until_hour must differ")
        self.max_cross_persona_outreach_24h = _require_int(
            "max_cross_persona_outreach_24h", self.max_cross_persona_outreach_24h, lo=0
)
        self.cooldown_backoff_multiplier = _require_finite(
            "cooldown_backoff_multiplier", self.cooldown_backoff_multiplier, lo=1.0, hi=16.0
)
        self.max_cooldown_hours = _require_finite("max_cooldown_hours", self.max_cooldown_hours, lo=1.0, hi=8760.0)
        self.urgency_weight = _require_finite("urgency_weight", self.urgency_weight, lo=0.0, hi=2.0)
        self.emotional_weight = _require_finite("emotional_weight", self.emotional_weight, lo=0.0, hi=2.0)
        self.recency_same_day_bonus = _require_finite("recency_same_day_bonus", self.recency_same_day_bonus, lo=0.0, hi=0.5)
        self.recency_stale_penalty_per_day = _require_finite(
            "recency_stale_penalty_per_day", self.recency_stale_penalty_per_day, lo=0.0, hi=0.5
)
        self.lcb_uncertainty_margin = _require_finite("lcb_uncertainty_margin", self.lcb_uncertainty_margin, lo=0.0, hi=0.5)
        self.sensitive_threshold_bonus = _require_finite(
            "sensitive_threshold_bonus", self.sensitive_threshold_bonus, lo=0.0, hi=0.5
)
        self.utility_noise_sigma = _require_finite("utility_noise_sigma", self.utility_noise_sigma, lo=1e-3, hi=1.0)
        self.calibration_temperature = _require_finite(
            "calibration_temperature", self.calibration_temperature, lo=1e-3, hi=10.0
)
        self.p_silent_hard_gate = _require_finite("p_silent_hard_gate", self.p_silent_hard_gate, lo=0.5, hi=1.0)
        self.p_silent_defer_gate = _require_finite("p_silent_defer_gate", self.p_silent_defer_gate, lo=0.5, hi=1.0)
        self.p_silent_withdraw = _require_finite("p_silent_withdraw", self.p_silent_withdraw, lo=0.5, hi=1.0)
        self.desktop_utility_threshold = _require_finite(
            "desktop_utility_threshold", self.desktop_utility_threshold, lo=1e-3, hi=1.0
)
        self.desktop_interruptive_threshold = _require_finite(
            "desktop_interruptive_threshold", self.desktop_interruptive_threshold, lo=1e-3, hi=1.0
)
        self.desktop_calibration_temp = _require_finite(
            "desktop_calibration_temp", self.desktop_calibration_temp, lo=1e-3, hi=5.0
)
        self.desktop_cooldown_steps = _require_int("desktop_cooldown_steps", self.desktop_cooldown_steps, lo=0, hi=50)
        if self.desktop_surface not in ("passive_suggestion", "interruptive"):
            raise ValueError(f"desktop_surface must be passive_suggestion|interruptive, got {self.desktop_surface!r}")
        if self.live_outreach and self.desktop_surface == "interruptive":
            raise ValueError(
                "proactive.live_outreach=True forbids desktop_surface='interruptive'; use 'passive_suggestion'"
)

        norm_personas: dict[str, PersonaProactiveProfile] = {}
        for k, prof in (self.personas or {}).items():
            k_norm = str(k or "").strip().lower()
            if not k_norm or k_norm != prof.persona_id:
                raise ValueError(f"persona key {k!r} must match profile.persona_id {prof.persona_id!r}")
            norm_personas[k_norm] = prof
        self.personas = norm_personas

    def norm_persona(self, persona_id: str | None) -> str | None:
        if not isinstance(persona_id, str):
            return None
        pid = persona_id.strip().lower()
        return pid if pid in self.personas else None

    def resolve_profile(self, persona_id: str | None) -> PersonaProactiveProfile | None:
        pid = self.norm_persona(persona_id)
        return self.personas[pid] if pid is not None else None

    def profile(self, persona_id: str | None) -> PersonaProactiveProfile:
        prof = self.resolve_profile(persona_id)
        if prof is None:
            raise ValueError(f"Unknown proactive persona: {persona_id!r}")
        return prof

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "ProactiveConfig":
        raw = dict(d or {})
        personas_raw = raw.pop("personas", None)
        allowed = {f.name for f in fields(cls)}
        bad = set(raw) - allowed
        if bad:
            raise ValueError(f"unknown proactive config keys: {sorted(bad)}")
        preset_name = str(raw.get("frequency_preset") or "").strip().lower()
        if preset_name in FREQUENCY_PRESETS:
            for k, v in FREQUENCY_PRESETS[preset_name].items():
                raw.setdefault(k, v)
        profiles = default_persona_profiles()
        if personas_raw is not None and not isinstance(personas_raw, dict):
            raise ValueError(f"proactive.personas must be a dict, got {type(personas_raw).__name__}")
        if isinstance(personas_raw, dict):
            p_allowed = {f.name for f in fields(PersonaProactiveProfile)}
            for pid_raw, pval in personas_raw.items():
                pid = str(pid_raw or "").strip().lower()
                if isinstance(pval, PersonaProactiveProfile):
                    if pval.persona_id != pid:
                        raise ValueError(f"persona key {pid_raw!r} != profile.persona_id {pval.persona_id!r}")
                    profiles[pid] = pval
                elif isinstance(pval, dict):
                    p_bad = set(pval) - p_allowed
                    if p_bad:
                        raise ValueError(f"unknown proactive.personas.{pid} keys: {sorted(p_bad)}")
                    if "persona_id" in pval and str(pval["persona_id"]).strip().lower() != pid:
                        raise ValueError(
                            f"proactive.personas.{pid}.persona_id={pval['persona_id']!r} does not match key {pid!r}"
)
                    base = profiles.get(pid)
                    merged = {f.name: getattr(base, f.name) for f in fields(PersonaProactiveProfile)} if base else {
                        "persona_id": pid, "display_name": pid
                    }
                    merged.update(pval)
                    merged["persona_id"] = pid
                    if isinstance(merged.get("inner_life_anchors"), list):
                        merged["inner_life_anchors"] = tuple(str(x) for x in merged["inner_life_anchors"])
                    profiles[pid] = PersonaProactiveProfile(**merged)
                else:
                    raise ValueError(f"proactive.personas.{pid} must be a dict or PersonaProactiveProfile")
        return cls(personas=profiles, **raw)
