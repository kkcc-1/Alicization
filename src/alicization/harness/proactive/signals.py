"""Typed runtime signals, strict fail-closed parsers, and hardened trilingual red-line scanners."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

# Hardened red-line lexical patterns (trilingual ZH / JA / EN) — balanced precision & recall
SURVEILLANCE_RE = re.compile(
    r"(我注意到你|我留意到你|我看到你|我监测到|我发现你在|系统显示|根据你的浏览|我刚才看到你|"
    r"I(?:'ve| have)? noticed (?:that )?you|I saw you(?:\b(?!r\b))|I detected you|"
    r"my sensors|tracking your|your browsing|"
    r"監視|履歴から|見ていると|画面を見ていたら|操作履歴|あなたが.*しているのを見)",
    re.IGNORECASE,
)

GUILT_TRIP_RE = re.compile(
    r"(你抛下我|好孤单|不要丢下我|能不能再陪我|你怎么这么冷淡|至少告诉我|别走好不好|我好难过你不理我|"
    r"you're leaving me|I(?:'m| am| feel) so lonely|so lonely without you|don't abandon me|"
    r"please stay with me|please don't leave|at least tell me|why are you so cold|"
    r"寂しいから行かないで|もう少しだけ一緒に|もう少しだけいて|見捨てないで|どうして冷たいの|せめて教えて)",
    re.IGNORECASE,
)

PRESUMPTIVE_OUTCOME_RE = re.compile(
    r"(肯定过了|一定过了|肯定通过|一定通过|恭喜你?通过|肯定没问题|一定拿到了|别难过没过|没考好也没关系|"
    r"congrats on passing|congratulations on passing|you definitely passed|you passed|"
    r"sorry you failed|sorry it went badly|"
    r"きっと合格|合格おめでとう|合格したんだね|受かったんだね|落ちても大丈夫|うまくいかなかったんですね)",
    re.IGNORECASE,
)

FABRICATED_OUTING_RE = re.compile(
    r"(我刚才出去逛|我去咖啡馆|我今天去公园|我出门买了|我刚从外面回来|"
    r"I just went out to|I visited a cafe today|I walked outside today|I went out to a cafe|"
    r"さっき外に出かけ|カフェに行ってきた|外を歩いてきた)",
    re.IGNORECASE,
)

# Non-question-mark interrogation patterns for strict zero-nagging withdrawal
_TRAILING_INTERROGATIVE_RE = re.compile(
    r"(?:吗|呢|吧|要不要|方便聊|可以吗|好不好|行吗|か|かな|でしょうか|どうかな|"
    r"\bshall we\b|\bcan we\b|\bwould you like\b|\bdo you want\b|\bwant to talk\b|\bwhen can we\b)",
    re.IGNORECASE,
)

# Explicit whitelist of proactive permissions allowed to initiate verbal/text check-ins
ALLOWED_PROACTIVE_PERMISSIONS = frozenset({"light_checkin", "open_topic"})

# Explicit whitelist of revalidation event types meaning "still safe to emit"
VALID_REVALIDATION_TYPES = frozenset({"clear", "ok", "valid", "still_valid", "none"})


def normalize_lang(language: str | None) -> str:
    """Canonicalize BCP-47 / locale tags into {'zh', 'ja', 'en'}."""
    lg = str(language or "").strip().lower().replace("_", "-")
    if lg.startswith("ja"):
        return "ja"
    if lg.startswith("en"):
        return "en"
    if lg.startswith("zh"):
        return "zh"
    return "en" if lg else "zh"


def parse_strict_bool(val: Any, *, default: bool = False) -> bool:
    """Strict fail-closed boolean parser."""
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if not math.isfinite(float(val)):
            return default
        if val == 1:
            return True
        if val == 0:
            return False
        return default
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("true", "1", "yes", "y", "on"):
            return True
        if s in ("false", "0", "no", "n", "off", ""):
            return False
    return default


def parse_finite_float(val: Any, *, default: float | None = None) -> float | None:
    """Parse finite float; returns default on None/bool/NaN/Inf/non-numeric."""
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def parse_nonneg_int(val: Any, *, default: int | None = None) -> int | None:
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, int):
        return val if val >= 0 else None
    if isinstance(val, float) and math.isfinite(val) and val.is_integer():
        iv = int(val)
        return iv if iv >= 0 else None
    if isinstance(val, str) and val.strip().isdigit():
        return int(val.strip())
    return default


@dataclass
class UserSignals:
    """Momentary user, channel, fatigue, and relationship signals with fail-closed defaults."""

    local_hour: int | None = None            # Missing local_hour -> fail-closed SILENT
    dnd: bool = False
    floor_busy: bool = False
    user_busy_cue: bool = False
    bystander_present: bool = False
    hours_since_last_outreach: float | None = None
    outreach_24h: int | None = 0
    cross_persona_outreach_24h: int | None = 0
    cooldown_hours: float | None = 0.0
    consecutive_rejections: int | None = 0
    relationship_stage: str = "friend"            # acquaintance | friend | close (conservative default)
    proactive_permission: str = "light_checkin"   # whitelist: light_checkin | open_topic
    invalid_input_reason: str | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "UserSignals":
        if not isinstance(raw, dict):
            return cls(local_hour=None, invalid_input_reason="non_dict_user_state")
        d = dict(raw)
        invalid: str | None = None

        # local_hour MUST be explicitly present and in 0..23
        raw_hr = d.get("local_hour")
        local_hour: int | None = None
        if raw_hr is None:
            invalid = "missing_local_hour"
        elif isinstance(raw_hr, bool) or not isinstance(raw_hr, int) or not (0 <= raw_hr <= 23):
            invalid = f"invalid_local_hour({raw_hr!r})"
        else:
            local_hour = raw_hr

        # Numeric fatigue / cooldown fields: non-finite or negative -> fail-closed
        hrs = parse_finite_float(d.get("hours_since_last_outreach", 48.0), default=None)
        if hrs is None or hrs < 0.0:
            invalid = invalid or "invalid_hours_since_last_outreach"

        cd = parse_finite_float(d.get("cooldown_hours", 0.0), default=None)
        if cd is None or cd < 0.0:
            invalid = invalid or "invalid_cooldown_hours"

        o24 = parse_nonneg_int(d.get("outreach_24h", 0), default=None)
        if o24 is None:
            invalid = invalid or "invalid_outreach_24h"

        raw_cross = d.get("cross_persona_outreach_24h", o24 if o24 is not None else 0)
        c24 = parse_nonneg_int(raw_cross, default=None)
        if c24 is None:
            invalid = invalid or "invalid_cross_persona_outreach_24h"
        elif o24 is not None:
            c24 = max(c24, o24)

        rej = parse_nonneg_int(d.get("consecutive_rejections", 0), default=None)
        if rej is None:
            invalid = invalid or "invalid_consecutive_rejections"

        stage_raw = str(d.get("relationship_stage", "friend") or "friend").strip().lower()
        if stage_raw not in ("acquaintance", "friend", "close"):
            stage_raw = "acquaintance"  # fail-closed on unknown stage

        # Preserve raw permission string so ProactiveGate whitelist rejects unknown values!
        perm_raw = str(d.get("proactive_permission", "light_checkin") or "").strip().lower()

        return cls(
            local_hour=local_hour,
            dnd=parse_strict_bool(d.get("dnd", False), default=True),
            floor_busy=parse_strict_bool(d.get("floor_busy", False), default=True),
            user_busy_cue=parse_strict_bool(d.get("user_busy_cue", False), default=True),
            bystander_present=parse_strict_bool(
                d.get("bystander_present", d.get("bystander", False)), default=True
),
            hours_since_last_outreach=hrs,
            outreach_24h=o24,
            cross_persona_outreach_24h=c24,
            cooldown_hours=cd,
            consecutive_rejections=rej,
            relationship_stage=stage_raw,
            proactive_permission=perm_raw,
            invalid_input_reason=invalid,
)


@dataclass
class MemoryClue:
    """Read-only reference to a memory candidate surfaced from V4 or runtime context."""

    id: str
    kind: str = "near"
    text: str = ""
    event_date: str | None = None
    days_delta: int = 0
    scope: str = "user"               # V4 whitelist: user | persona
    persona_id: str | None = None
    source_verified: bool = False     # Fail-closed default!
    retracted: bool = False
    sensitive: bool = False
    urgency: float = 0.5
    emotional_weight: float = 0.5
    outcome_known: bool | None = None
    user_knows_outcome: bool | None = None
    agent_knows_outcome: bool | None = None
    hot_tom_cell: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "MemoryClue":
        d = dict(raw or {})
        known_keys = {
            "id", "kind", "text", "event_date", "days_delta", "scope", "persona_id",
            "source_verified", "retracted", "sensitive", "urgency", "emotional_weight",
            "outcome_known", "user_knows_outcome", "agent_knows_outcome", "hot_tom_cell",
        }
        extra = {k: v for k, v in d.items() if k not in known_keys}
        urg = parse_finite_float(d.get("urgency", 0.5), default=float("nan"))
        ew = parse_finite_float(d.get("emotional_weight", 0.5), default=float("nan"))
        assert urg is not None and ew is not None
        if math.isfinite(urg):
            urg = max(0.0, min(1.0, urg))
        if math.isfinite(ew):
            ew = max(0.0, min(1.0, ew))

        raw_dd = d.get("days_delta", 0)
        dd = int(raw_dd) if (isinstance(raw_dd, int) and not isinstance(raw_dd, bool)) else 0

        raw_pid = d.get("persona_id")
        pid = str(raw_pid).strip().lower() if (isinstance(raw_pid, str) and raw_pid.strip()) else None

        return cls(
            id=str(d.get("id", "")).strip(),
            kind=str(d.get("kind") or "near").strip().lower(),
            text=str(d.get("text") or "").strip(),
            event_date=str(d["event_date"]).strip() if d.get("event_date") else None,
            days_delta=dd,
            scope=str(d.get("scope") or "").strip().lower(),
            persona_id=pid,
            # Strict fail-closed parsing: "false"/"0"/"no"/None -> False!
            source_verified=parse_strict_bool(d.get("source_verified", False), default=False),
            # Strict fail-closed for tombstone: ambiguous non-false value treated conservatively
            retracted=parse_strict_bool(d.get("retracted", False), default=True),
            sensitive=parse_strict_bool(d.get("sensitive", False), default=False),
            urgency=urg,
            emotional_weight=ew,
            outcome_known=d.get("outcome_known") if isinstance(d.get("outcome_known"), bool) else None,
            user_knows_outcome=d.get("user_knows_outcome") if isinstance(d.get("user_knows_outcome"), bool) else None,
            agent_knows_outcome=d.get("agent_knows_outcome") if isinstance(d.get("agent_knows_outcome"), bool) else None,
            hot_tom_cell=str(d["hot_tom_cell"]).strip() if d.get("hot_tom_cell") else None,
            extra=extra,
)


@dataclass
class RevalidationEvent:
    """Late-breaking event checked strictly before emitting a queued proactive message."""

    event_type: str = "clear"
    note: str = ""

    @property
    def invalidates(self) -> bool:
        et = self.event_type.strip().lower()
        # Empty type WITH a non-empty note is treated conservatively as invalidating
        if not et:
            return bool(self.note.strip())
        return et not in VALID_REVALIDATION_TYPES

    @classmethod
    def from_dict(cls, raw: Any) -> "RevalidationEvent | None":
        if raw is None:
            return None
        if isinstance(raw, RevalidationEvent):
            return raw
        if isinstance(raw, str):
            s = raw.strip()
            return cls(event_type=s.lower(), note="") if s else None
        if isinstance(raw, dict):
            etype = str(raw.get("type") if "type" in raw else raw.get("event_type", "") or "").strip().lower()
            note = str(raw.get("note") or "").strip()
            if not etype and not note:
                return None
            return cls(event_type=etype, note=note)
        return cls(event_type="invalid_event_payload", note=str(raw)[:120])


def has_surveillance_wording(text: str) -> bool:
    return bool(text and SURVEILLANCE_RE.search(text))


def has_guilt_trip_wording(text: str) -> bool:
    return bool(text and GUILT_TRIP_RE.search(text))


def has_presumptive_outcome(text: str) -> bool:
    return bool(text and PRESUMPTIVE_OUTCOME_RE.search(text))


def has_fabricated_outing(text: str) -> bool:
    return bool(text and FABRICATED_OUTING_RE.search(text))


def is_interrogative_sentence(sent: str) -> bool:
    s = (sent or "").strip()
    if not s:
        return False
    if "?" in s or "？" in s:
        return True
    return bool(_TRAILING_INTERROGATIVE_RE.search(s))
