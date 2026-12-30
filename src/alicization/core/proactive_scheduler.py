"""Isolated, zero-impact passive Proactive Outreach scheduler for V28 Companion Release.

Design invariants:
- Opt-in ONLY via ``proactive_companion.enabled: true`` AND ``proactive_companion.live_outreach: true``.
- Strictly passive visual surface ONLY: emits non-protocol WS JSON ``proactive.suggestion`` (NEVER speaks,
  NEVER touches TTS, ``_gen_task``, ``session.history``, or ``presence_gate.mark_user_active()``).
- Strictly ZERO extra LLM calls (always runs ``ProactiveEngine.evaluate_and_dispatch(..., llm=None)``).
- Strict P0-P3 floor arbitration:
    P0: User speech / VAD / playback / held reply / Crisis Tier >= 2 (including safety_watch)
    P1: ACP PresenceGate (active ping / next ping / parked notifications), pending harness notifications,
        pending ACP permissions, active ledger/agent tasks, or UX presence probe
    P2: Idle threshold (``min_idle_s``) & poll throttle (``poll_interval_s``)
    P3: Proactive passive suggestion (lowest priority; yields immediately to everything above)
- All SQLite (``proactive.sqlite3``) and open-only Memory V4.1 clue reads run in ``asyncio.to_thread`` so
  ``maybe_announce()`` never blocks the event loop; synchronous pre-emit revalidation cancels emission if
  the user spoke or state changed during evaluation.
- Fail-closed: any unexpected runtime exception disables the scheduler for the remainder of the session
  without disrupting the duplex conversation loop.
"""

from __future__ import annotations

import asyncio
import logging
import re
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

from alicization.harness.proactive.config import FREQUENCY_PRESETS, ProactiveConfig
from alicization.harness.proactive.dispatcher import ProactiveEngine
from alicization.harness.proactive.store import (
    ProactiveStore,
    acquire_shared_store,
    make_thread_id,
    read_v4_near_clues_readonly,
    release_shared_store,
)

log = logging.getLogger(__name__)

_SEND_TIMEOUT_S = 0.5
_WARM_WINDOW_S = 180.0
_BUSY_DISMISS_RE = re.compile(
    r"(在忙|正忙|先别打扰|别打扰|不要打扰|先不聊|晚点再说|等会再说|不用了|算了|走开|"
    r"今は忙しい|忙しい|あとにして|後にして|今はいい|大丈夫だから|そっとして|"
    r"\b(?:busy|not\s+now|leave\s+me\s+alone|don'?t\s+bother|later|dismiss|no\s+thanks)\b)",
    re.IGNORECASE,
)


def _in_quiet_hours(hour: int, quiet_from: int, quiet_until: int) -> bool:
    if quiet_from > quiet_until:
        return hour >= quiet_from or hour < quiet_until
    return quiet_from <= hour < quiet_until


def _time_bucket(hour: int) -> str:
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 18:
        return "afternoon"
    return "evening"


_COLD_GREETINGS: dict[str, dict[str, dict[str, str]]] = {
    "alice": {
        "zh": {
            "morning": "早上好呀，看你安静了一会儿，一切还顺手吗？不忙的话随时跟我说说话。",
            "afternoon": "下午有点安静呢，要不要稍微歇一口气？我在旁边陪着你呀。",
            "evening": "晚上好呀，今天过得怎么样？如果想找人随便聊聊，我随时在呢。",
        },
        "ja": {
            "morning": "おはよう、ちょっと静かだったから気になって。無理しすぎてない？いつでも話しかけてね。",
            "afternoon": "午後って少し息抜きしたくなるよね。手があいたら、またゆっくりお話ししようね。",
            "evening": "今日もおつかれさま。少し落ち着いたら、今日の出来事でも聞かせてくれたら嬉しいな。",
        },
        "en": {
            "morning": "Good morning! It got quiet for a moment, so I just wanted to check in gently—no rush at all.",
            "afternoon": "Hey there, just checking in softly this afternoon. Take a quick breather whenever you need, I'm right here.",
            "evening": "Good evening! Hope your day treated you kindly. Whenever you feel like chatting, I'm here.",
        },
    },
    "polite": {
        "zh": {
            "morning": "早安，见你安静了片刻，轻声问候一句。若是正专注做事，不必急着回我。",
            "afternoon": "午后时光悄然过去，别忘了稍微舒展一下。若有想聊的事，我随时都在。",
            "evening": "晚上好，今日辛苦了。若想停下来歇息片刻，我很乐意陪你聊几句。",
        },
        "ja": {
            "morning": "おはようございます。少し静かでしたので、そっとお声がけしました。お忙しければそのままで構いませんよ。",
            "afternoon": "午後のひととき、少しお疲れではありませんか。お手が空きましたら、いつでもお話しくださいね。",
            "evening": "こんばんは、今日もお疲れさまでした。よろしければ、少しゆっくりお話ししませんか。",
        },
        "en": {
            "morning": "Good morning. Just a quiet check-in—please take your time if you're focused on something.",
            "afternoon": "Good afternoon. I hope you're finding a calm moment to breathe; I'm here whenever you'd like to talk.",
            "evening": "Good evening. I hope today went smoothly for you. Whenever you'd like some company, I'm right here.",
        },
    },
}


def _build_cold_greeting(persona_id: str, lang: str, local_hour: int) -> str:
    pid = (persona_id or "alice").strip().lower()
    table = _COLD_GREETINGS.get(pid) or _COLD_GREETINGS["alice"]
    lkey = lang if lang in ("zh", "ja", "en") else "zh"
    bucket = _time_bucket(int(local_hour))
    return table[lkey][bucket]


def _resolve_memory_store(harness: Any) -> Any:
    if harness is None:
        return None
    mem = getattr(harness, "memory", None)
    if mem is None:
        return None
    store = getattr(mem, "store", None)
    if store is not None:
        return store
    if hasattr(mem, "active_items") and hasattr(mem, "_libs"):
        return mem
    return None


class ProactiveScheduler:
    """Self-contained passive proactive outreach coordinator attached to ``DuplexController``."""

    def __init__(
        self,
        controller: Any,
        cfg: ProactiveConfig,
        *,
        store: ProactiveStore | None = None,
        engine: ProactiveEngine | None = None,
        now_dt_fn: Callable[[], datetime] | None = None,
) -> None:
        if cfg.desktop_surface == "interruptive":
            raise ValueError("ProactiveScheduler forbids desktop_surface='interruptive'")
        self._ctl = controller
        self.cfg = cfg
        self._store: ProactiveStore | None = store
        self._owns_store: bool = store is None
        self._store_is_shared: bool = False
        self._engine: ProactiveEngine | None = engine
        self._now_dt_fn = now_dt_fn
        self._closed: bool = False
        self._disabled_reason: str | None = None
        self._store_lock = threading.Lock()
        self._active_workers: int = 0
        self._inflight: asyncio.Task[Any] | None = None
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._last_poll_at: float = -1e18
        self._last_user_activity_at: float = float(controller.clock())
        self._last_outreach_at: float = -1e18
        self._last_cold_greeting_wall: float = -1e18
        self._outreach_seq: int = 0
        self._pending_suggestion: dict[str, Any] | None = None
        self._clue_cache_key: tuple[str, str, int, str] | None = None
        self._clue_cache_dicts: list[dict[str, Any]] | None = None
        self._prefs_loaded_user: str | None = None

    def get_settings(self) -> dict[str, Any]:
        """Return current live outreach mode and frequency settings."""
        c = self.cfg
        if not c.live_outreach:
            mode = "off"
        elif c.voice_outreach:
            mode = "voice"
        else:
            mode = "banner"
        return {
            "enabled": bool(c.enabled),
            "mode": mode,
            "live_outreach": bool(c.live_outreach),
            "voice_outreach": bool(c.voice_outreach),
            "frequency_preset": str(c.frequency_preset),
            "min_idle_s": float(c.min_idle_s),
            "poll_interval_s": float(c.poll_interval_s),
            "max_cross_persona_outreach_24h": int(c.max_cross_persona_outreach_24h),
            "quiet_from_hour": int(c.quiet_from_hour),
            "quiet_until_hour": int(c.quiet_until_hour),
            "allow_cold_greeting": bool(c.allow_cold_greeting),
            "cold_greeting_cooldown_s": float(c.cold_greeting_cooldown_s),
            "dnd": bool(c.dnd),
        }

    def _current_user_id(self) -> str:
        h = getattr(self._ctl, "harness", None)
        return str(getattr(h, "user_id", None) or "default")

    def _persist_prefs_sync(self, user_id: str, prefs: dict[str, Any]) -> None:
        with self._store_lock:
            if self._closed:
                return
            self._active_workers += 1
        try:
            self._ensure_engine()
            st = self._store
            if st is not None:
                st.save_user_prefs(user_id, prefs)
        except Exception as exc:  # noqa: BLE001 - best-effort pref persistence
            log.warning("ProactiveScheduler failed to persist user_prefs: %s", exc)
        finally:
            with self._store_lock:
                self._active_workers = max(0, self._active_workers - 1)
                if self._closed and self._active_workers == 0:
                    self._close_store_locked()

    def read_persisted_prefs_sync(self, user_id: str) -> dict[str, Any] | None:
        """Read persisted per-user settings from ProactiveStore without mutating live cfg (worker-thread safe)."""
        uid = (user_id or "").strip()
        if not uid or uid == self._prefs_loaded_user or self._closed:
            return None
        with self._store_lock:
            if self._closed:
                return None
            self._active_workers += 1
        try:
            self._ensure_engine()
            st = self._store
            saved = st.get_user_prefs(uid) if st is not None else {}
        except Exception as exc:  # noqa: BLE001
            log.warning("ProactiveScheduler failed to load user_prefs: %s", exc)
            return None
        finally:
            with self._store_lock:
                self._active_workers = max(0, self._active_workers - 1)
                if self._closed and self._active_workers == 0:
                    self._close_store_locked()
        return saved if saved else {}

    def apply_persisted_prefs(self, user_id: str, saved: dict[str, Any] | None) -> dict[str, Any] | None:
        """Apply previously read persisted prefs on the event loop (never from a worker thread)."""
        uid = (user_id or "").strip()
        if not uid or uid == self._prefs_loaded_user or self._closed:
            return None
        self._prefs_loaded_user = uid
        if not saved:
            return None
        try:
            return self.update_settings(saved, persist=False)
        except ValueError:
            return None

    def load_persisted_prefs_sync(self, user_id: str) -> dict[str, Any] | None:
        """Synchronous convenience wrapper (read + apply) for non-async callers."""
        saved = self.read_persisted_prefs_sync(user_id)
        if saved is None:
            return None
        return self.apply_persisted_prefs(user_id, saved)

    def update_settings(self, patch: dict[str, Any], *, persist: bool = True) -> dict[str, Any]:
        """Validate and apply live outreach mode/frequency/DND updates without restarting."""
        if not isinstance(patch, dict):
            raise ValueError("proactive.config payload must be an object")
        c = self.cfg
        # Start from current values
        vals: dict[str, Any] = {
            "enabled": c.enabled,
            "live_outreach": c.live_outreach,
            "voice_outreach": c.voice_outreach,
            "frequency_preset": c.frequency_preset,
            "min_idle_s": c.min_idle_s,
            "poll_interval_s": c.poll_interval_s,
            "max_cross_persona_outreach_24h": c.max_cross_persona_outreach_24h,
            "quiet_from_hour": c.quiet_from_hour,
            "quiet_until_hour": c.quiet_until_hour,
            "allow_cold_greeting": c.allow_cold_greeting,
            "cold_greeting_cooldown_s": c.cold_greeting_cooldown_s,
            "dnd": c.dnd,
        }
        allowed = {
            "mode",
            "live_outreach",
            "voice_outreach",
            "frequency_preset",
            "min_idle_s",
            "poll_interval_s",
            "max_cross_persona_outreach_24h",
            "quiet_from_hour",
            "quiet_until_hour",
            "allow_cold_greeting",
            "cold_greeting_cooldown_s",
            "dnd",
        }
        bad = set(patch) - allowed
        if bad:
            raise ValueError(f"unknown proactive.config keys: {sorted(bad)}")
        if "mode" in patch:
            mode = str(patch["mode"] or "").strip().lower()
            if mode == "off":
                vals["live_outreach"] = False
                vals["voice_outreach"] = False
            elif mode == "banner":
                vals["live_outreach"] = True
                vals["voice_outreach"] = False
            elif mode == "voice":
                vals["live_outreach"] = True
                vals["voice_outreach"] = True
            else:
                raise ValueError(f"mode must be off|banner|voice, got {patch['mode']!r}")
        if "frequency_preset" in patch:
            preset = str(patch["frequency_preset"] or "").strip().lower()
            if preset not in ("gentle", "balanced", "active", "custom"):
                raise ValueError(f"frequency_preset must be gentle|balanced|active|custom, got {patch['frequency_preset']!r}")
            vals["frequency_preset"] = preset
            if preset in FREQUENCY_PRESETS:
                for pk, pv in FREQUENCY_PRESETS[preset].items():
                    if pk not in patch:
                        vals[pk] = pv
        for k in (
            "live_outreach",
            "voice_outreach",
            "min_idle_s",
            "poll_interval_s",
            "max_cross_persona_outreach_24h",
            "quiet_from_hour",
            "quiet_until_hour",
            "allow_cold_greeting",
            "cold_greeting_cooldown_s",
            "dnd",
):
            if k in patch:
                vals[k] = patch[k]
        # Bound client-submitted frequency overrides cleanly
        if int(vals["max_cross_persona_outreach_24h"]) > 24:
            raise ValueError("max_cross_persona_outreach_24h must be <= 24")
        # Validate via ProactiveConfig before mutating in place
        validated = ProactiveConfig(
            enabled=vals["enabled"],
            dir=c.dir,
            quiet_from_hour=vals["quiet_from_hour"],
            quiet_until_hour=vals["quiet_until_hour"],
            max_cross_persona_outreach_24h=vals["max_cross_persona_outreach_24h"],
            cooldown_backoff_multiplier=c.cooldown_backoff_multiplier,
            max_cooldown_hours=c.max_cooldown_hours,
            desktop_surface=c.desktop_surface,
            live_outreach=vals["live_outreach"],
            voice_outreach=vals["voice_outreach"],
            frequency_preset=vals["frequency_preset"],
            poll_interval_s=vals["poll_interval_s"],
            min_idle_s=vals["min_idle_s"],
            allow_cold_greeting=vals["allow_cold_greeting"],
            cold_greeting_cooldown_s=vals["cold_greeting_cooldown_s"],
            dnd=vals["dnd"],
            personas=c.personas,
)
        with self._store_lock:
            c.live_outreach = validated.live_outreach
            c.voice_outreach = validated.voice_outreach
            c.frequency_preset = validated.frequency_preset
            c.min_idle_s = validated.min_idle_s
            c.poll_interval_s = validated.poll_interval_s
            c.max_cross_persona_outreach_24h = validated.max_cross_persona_outreach_24h
            c.quiet_from_hour = validated.quiet_from_hour
            c.quiet_until_hour = validated.quiet_until_hour
            c.allow_cold_greeting = validated.allow_cold_greeting
            c.cold_greeting_cooldown_s = validated.cold_greeting_cooldown_s
            c.dnd = validated.dnd
            # Allow immediate next poll after user adjusts settings
            self._last_poll_at = -1e18
        st = self.get_settings()
        if persist:
            uid = self._current_user_id()
            self._prefs_loaded_user = uid
            to_save = {k: st[k] for k in st if k != "enabled"}
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                self._persist_prefs_sync(uid, to_save)
            else:
                self._spawn_bg(asyncio.to_thread(self._persist_prefs_sync, uid, to_save))
        return st

    @property
    def disabled_reason(self) -> str | None:
        return self._disabled_reason

    @property
    def inflight_task(self) -> asyncio.Task[Any] | None:
        return self._inflight

    def _close_store_locked(self) -> None:
        """Must be called under ``self._store_lock`` when ``self._closed and self._active_workers == 0``."""
        if self._owns_store and self._store is not None:
            store = self._store
            shared = self._store_is_shared
            self._store = None
            self._store_is_shared = False
            if shared:
                release_shared_store(store)
            else:
                store.close()

    def _ensure_engine(self) -> ProactiveEngine | None:
        """Lazily initialize shared ``ProactiveStore`` & ``ProactiveEngine`` safely under lock."""
        with self._store_lock:
            if self._closed:
                return None
            if self._engine is not None:
                return self._engine
            if self._store is None:
                db_path = Path(self.cfg.dir) / "proactive.sqlite3"
                self._store = acquire_shared_store(db_path)
                self._owns_store = True
                self._store_is_shared = True
            self._engine = ProactiveEngine(cfg=self.cfg, store=self._store)
            return self._engine

    def _local_datetime(self) -> datetime:
        if self._now_dt_fn is not None:
            return self._now_dt_fn()
        tz_name = getattr(getattr(self._ctl, "cfg", None), "timezone", None) or "Asia/Tokyo"
        try:
            return datetime.now(ZoneInfo(str(tz_name)))
        except Exception:  # noqa: BLE001
            return datetime.now()

    def _effective_idle_s(self, now: float) -> float:
        ctl = self._ctl
        idle = max(0.0, now - self._last_user_activity_at)
        last_in = getattr(ctl, "_last_input_at", None)
        if isinstance(last_in, (int, float)) and last_in > 0:
            idle = min(idle, max(0.0, now - float(last_in)))
        play_end = getattr(ctl, "_harness_play_end", None)
        if isinstance(play_end, (int, float)) and play_end > 0:
            idle = min(idle, max(0.0, now - float(play_end)))
        h = getattr(ctl, "harness", None)
        pg = getattr(h, "presence_gate", None) if h is not None else None
        if pg is not None and hasattr(pg, "user_idle_s"):
            # Strictly READ-ONLY: never calls pg.mark_user_active()!
            idle = min(idle, float(pg.user_idle_s(now)))
        if self._last_outreach_at > -1e17:
            idle = min(idle, max(0.0, now - self._last_outreach_at))
        return idle

    def can_proactive_now(self) -> tuple[bool, str]:
        """Synchronous P0-P3 floor & ACP arbitration check on the event loop."""
        if self._closed:
            return False, "closed"
        if self._disabled_reason is not None:
            return False, "disabled"
        ctl = self._ctl
        if getattr(ctl, "closed", False):
            return False, "controller_closed"
        if getattr(getattr(ctl, "cfg", None), "benchmark_mode", False):
            return False, "benchmark_mode"
        if not self.cfg.enabled or not self.cfg.live_outreach:
            return False, "proactive_disabled"
        if self.cfg.dnd:
            return False, "user_dnd"

        # Cheap O(1) checks FIRST (idle duration + persona whitelist) before expensive harness snapshots
        # so 200ms idle ticks never serialize the notification queue 5x/sec while idle_s < min_idle_s.
        now = float(ctl.clock())
        if self._effective_idle_s(now) < self.cfg.min_idle_s:
            return False, "not_idle"
        pid = (getattr(ctl, "persona_id", None) or "").strip().lower()
        if self.cfg.norm_persona(pid) is None:
            return False, "unknown_persona"

        # P0: Crisis Guard (including safety_watch floor)
        if hasattr(ctl, "_companion_effective_crisis_tier") and ctl._companion_effective_crisis_tier() >= 2:
            return False, "crisis_preempt"

        # P0: Live audio / VAD / generation / playback / held reply
        floor_fn = getattr(ctl, "floor_free", None)
        if callable(floor_fn) and not floor_fn():
            return False, "floor_busy"

        # P1: ACP PresenceGate, notifications, permissions, active tasks
        h = getattr(ctl, "harness", None)
        if h is not None:
            pg = getattr(h, "presence_gate", None)
            if pg is not None and getattr(pg, "enabled", False):
                if pg.active_ping_batch() is not None:
                    return False, "presence_active_ping"
                if pg.next_ping_batch() is not None:
                    return False, "presence_next_ping"
                if pg.parked_notification_ids():
                    return False, "presence_parked"

            if hasattr(h, "next_ready") and h.next_ready() is not None:
                return False, "pending_notification"

            cs = getattr(h, "canvas_session", None) if getattr(h, "canvas_on", False) else None
            if cs is not None and cs.lecture.active():
                return False, "canvas_walkthrough"      # (the pauses between its points are not an idle floor)

            notif = getattr(h, "notifications", None)
            if notif is not None:
                has_active = getattr(notif, "has_active", None)
                if callable(has_active):
                    if has_active():
                        return False, "pending_notification"
                elif hasattr(notif, "snapshot"):
                    snap = notif.snapshot() or {}
                    for row in snap.get("notifications") or ():
                        if row.get("state") in ("queued", "waiting", "speaking", "held"):
                            return False, "pending_notification"

            if hasattr(h, "snapshot_permissions"):
                perms = (h.snapshot_permissions() or {}).get("pending") or []
                if perms:
                    return False, "pending_permissions"

            ledger = getattr(h, "ledger", None)
            if ledger is not None and hasattr(ledger, "tasks") and ledger.tasks(active_only=True):
                return False, "active_ledger_tasks"

            if getattr(h, "agent_host", None) is not None and hasattr(h, "panel_tasks"):
                tasks = (h.panel_tasks() or {}).get("tasks") or []
                for t in tasks:
                    if t.get("status") in ("queued", "running", "waiting_permission", "stopping"):
                        return False, "active_agent_tasks"

        ux_pres = getattr(ctl, "_ux_presence", None)
        if ux_pres is not None:
            if getattr(ux_pres, "_active_probe_task_ids", None):
                return False, "ux_presence_pending"
            ux_tasks = getattr(ux_pres, "tasks", None)
            if isinstance(ux_tasks, dict) and any(
                getattr(t, "state", "") in ("queued", "awaiting_presence", "held") for t in ux_tasks.values()
):
                return False, "ux_presence_pending"

        return True, "ok"

    def maybe_schedule(self) -> None:
        """O(1) non-blocking entrypoint invoked from ``maybe_announce()`` when the floor is idle."""
        if self._closed or self._disabled_reason is not None:
            return
        if self._inflight is not None and not self._inflight.done():
            return
        try:
            now = float(self._ctl.clock())
            if (now - self._last_poll_at) < self.cfg.poll_interval_s:
                return
            ok, _reason = self.can_proactive_now()
            if not ok:
                return
        except Exception as exc:  # noqa: BLE001 — fail-closed self-disable on sync check error
            self._disabled_reason = f"{type(exc).__name__}: {exc}"
            log.warning("ProactiveScheduler disabled after precheck error: %s", self._disabled_reason)
            return

        self._last_poll_at = now
        ctl = self._ctl
        h = getattr(ctl, "harness", None)
        user_id = str(getattr(h, "user_id", None) or "default")
        persona_id = str(getattr(ctl, "persona_id", None) or "").strip().lower()
        lang = str(getattr(getattr(ctl, "cfg", None), "reply_language", None) or "ja")
        memory_store = _resolve_memory_store(h)
        local_dt = self._local_datetime()
        wall_now = time.time()
        epoch_at_start = getattr(getattr(ctl, "session", None), "epoch", 0)
        last_input_at_start = getattr(ctl, "_last_input_at", 0.0)
        user_act_at_start = self._last_user_activity_at

        task = asyncio.create_task(
            self._evaluate_and_emit(
                user_id=user_id,
                persona_id=persona_id,
                lang=lang,
                memory_store=memory_store,
                local_dt=local_dt,
                wall_now=wall_now,
                epoch_at_start=epoch_at_start,
                last_input_at_start=last_input_at_start,
                user_act_at_start=user_act_at_start,
)
)
        self._inflight = task

    def _run_sync_eval(
        self,
        *,
        user_id: str,
        persona_id: str,
        lang: str,
        memory_store: Any,
        local_dt: datetime,
        wall_now: float,
) -> dict[str, Any]:
        with self._store_lock:
            if self._closed:
                return {"action": "SILENT", "reason": "closed", "utterance": ""}
            self._active_workers += 1
        try:
            engine = self._ensure_engine()
            if engine is None:
                return {"action": "SILENT", "reason": "closed", "utterance": ""}
            # Skip re-reading Memory V4.1 near_items when the open library's content_rev + date bucket is unchanged.
            clue_dicts: list[dict[str, Any]] | None = None
            mem_rev_key: tuple[str, str, int, str] | None = None
            if memory_store is not None:
                libs = getattr(memory_store, "_libs", None)
                libs_lock = getattr(memory_store, "_libs_lock", None)
                open_lib = None
                if isinstance(libs, dict):
                    if libs_lock is not None:
                        with libs_lock:
                            open_lib = libs.get(user_id)
                    else:
                        open_lib = libs.get(user_id)
                if open_lib is not None and hasattr(open_lib, "content_rev"):
                    try:
                        crev = int(open_lib.content_rev())
                        mem_rev_key = (user_id, persona_id, crev, local_dt.date().isoformat())
                        if self._clue_cache_key == mem_rev_key and self._clue_cache_dicts is not None:
                            clue_dicts = list(self._clue_cache_dicts)
                    except Exception:
                        mem_rev_key = None
            if clue_dicts is None:
                clues = read_v4_near_clues_readonly(
                    memory_store,
                    user_id,
                    persona_id=persona_id,
                    now=local_dt,
                    only_if_open=True,
)
                clue_dicts = [
                    {
                        "id": c.id,
                        "kind": c.kind,
                        "text": c.text,
                        "event_date": c.event_date,
                        "days_delta": c.days_delta,
                        "scope": c.scope,
                        "persona_id": c.persona_id,
                        "source_verified": c.source_verified,
                        "retracted": c.retracted,
                        "urgency": c.urgency,
                        "emotional_weight": c.emotional_weight,
                        "user_knows_outcome": c.user_knows_outcome,
                        "agent_knows_outcome": c.agent_knows_outcome,
                        "hot_tom_cell": c.hot_tom_cell,
                    }
                    for c in clues
                ]
                if mem_rev_key is not None:
                    self._clue_cache_key = mem_rev_key
                    self._clue_cache_dicts = list(clue_dicts)
            if not clue_dicts:
                if not self.cfg.allow_cold_greeting:
                    return {"action": "SILENT", "reason": "no_open_clues", "utterance": ""}
                if self.cfg.dnd or _in_quiet_hours(int(local_dt.hour), self.cfg.quiet_from_hour, self.cfg.quiet_until_hour):
                    return {"action": "SILENT", "reason": "user_dnd" if self.cfg.dnd else "quiet_hours", "utterance": ""}
                if (wall_now - self._last_cold_greeting_wall) < self.cfg.cold_greeting_cooldown_s:
                    return {"action": "SILENT", "reason": "cold_greeting_cooldown", "utterance": ""}
                store = self._store
                if store is None:
                    return {"action": "SILENT", "reason": "no_store", "utterance": ""}
                prof = self.cfg.resolve_profile(persona_id)
                eff_self_cap = max(
                    prof.max_outreach_24h if prof else 1,
                    int(self.cfg.max_cross_persona_outreach_24h),
)
                cold_id = f"cold_greeting:{persona_id}:{int(wall_now)}"
                resv = store.reserve_cold_greeting_tx(
                    user_id=user_id,
                    persona_id=persona_id,
                    now_ts=wall_now,
                    max_cross_24h=int(self.cfg.max_cross_persona_outreach_24h),
                    max_self_24h=eff_self_cap,
                    min_cooldown_s=float(self.cfg.cold_greeting_cooldown_s),
                    clue_id=cold_id,
)
                if not resv.get("ok"):
                    return {"action": "SILENT", "reason": str(resv.get("reason") or "cap"), "utterance": ""}
                utterance = _build_cold_greeting(persona_id, lang, int(local_dt.hour))
                return {
                    "action": "INITIATE",
                    "reason": "cold_greeting_idle",
                    "utterance": utterance,
                    "clue_id": cold_id,
                    "hot_tom_cell": "cold_greeting",
                    "ledger_id": resv.get("ledger_id"),
                    "thread_id": None,
                    "prev_thread_status": None,
                    "is_cold": True,
                }
            user_state = {
                "local_hour": int(local_dt.hour),
                "dnd": bool(self.cfg.dnd),
                "floor_busy": False,
                "user_busy_cue": False,
                "bystander_present": False,
            }
            return engine.evaluate_and_dispatch(
                user_state=user_state,
                memory_clues=clue_dicts,
                persona=persona_id,
                language=lang,
                llm=None,  # Strictly zero LLM calls on the live passive path
                user_id=user_id,
                now_ts=wall_now,
                reserve_outcome=True,
)
        finally:
            with self._store_lock:
                self._active_workers = max(0, self._active_workers - 1)
                if self._closed and self._active_workers == 0:
                    self._close_store_locked()

    async def _evaluate_and_emit(
        self,
        *,
        user_id: str,
        persona_id: str,
        lang: str,
        memory_store: Any,
        local_dt: datetime,
        wall_now: float,
        epoch_at_start: Any,
        last_input_at_start: Any,
        user_act_at_start: float,
) -> None:
        try:
            res = await asyncio.to_thread(
                self._run_sync_eval,
                user_id=user_id,
                persona_id=persona_id,
                lang=lang,
                memory_store=memory_store,
                local_dt=local_dt,
                wall_now=wall_now,
)
            if not isinstance(res, dict) or res.get("action") != "INITIATE":
                return
            ledger_id = res.get("ledger_id")
            res_thread_id = res.get("thread_id")
            prev_thread_status = res.get("prev_thread_status")
            prev_thread_state = res.get("prev_thread_state")
            is_cold = bool(res.get("is_cold"))
            delivered_or_aborted = False

            async def _abort_res_now(why: str) -> None:
                nonlocal delivered_or_aborted
                if delivered_or_aborted or ledger_id is None:
                    return
                delivered_or_aborted = True
                await asyncio.shield(
                    asyncio.to_thread(
                        self._abort_reservation_sync,
                        ledger_id,
                        res_thread_id,
                        prev_thread_status,
                        why,
                        prev_thread_state,
)
)

            def _confirm_delivered() -> None:
                nonlocal delivered_or_aborted
                if delivered_or_aborted or ledger_id is None:
                    return
                delivered_or_aborted = True
                self._spawn_bg(asyncio.to_thread(self._mark_delivered_sync, ledger_id))

            try:
                utterance = str(res.get("utterance") or "").strip()
                if not utterance:
                    await _abort_res_now("empty_utterance")
                    return

                # Synchronous revalidation on the event loop right before WS emit (including user_id / persona_id)
                ctl = self._ctl
                sess = getattr(ctl, "session", None)
                h_now = getattr(ctl, "harness", None)
                cur_uid = str(getattr(h_now, "user_id", None) or "default")
                cur_pid = str(getattr(ctl, "persona_id", None) or "").strip().lower()
                if (
                    self._closed
                    or cur_uid != user_id
                    or cur_pid != persona_id
                    or getattr(sess, "epoch", 0) != epoch_at_start
                    or getattr(ctl, "_last_input_at", 0.0) != last_input_at_start
                    or self._last_user_activity_at != user_act_at_start
):
                    why = "identity_changed" if (cur_uid != user_id or cur_pid != persona_id) else "concurrent_user_activity"
                    await _abort_res_now(why)
                    if sess is not None and hasattr(sess, "log"):
                        sess.log("proactive.cancelled_before_emit", reason=why)
                    return
                ok, reason = self.can_proactive_now()
                if not ok:
                    await _abort_res_now(reason)
                    if sess is not None and hasattr(sess, "log"):
                        sess.log("proactive.cancelled_before_emit", reason=reason)
                    return

                clue_id = str(res.get("clue_id") or "")
                thread_id = res_thread_id or (make_thread_id(user_id, persona_id, clue_id) if clue_id else "")
                suggestion_id = f"sug_{uuid.uuid4().hex[:12]}"
                spoken = False
                if self.cfg.voice_outreach and hasattr(ctl, "_start_proactive_voice"):
                    self._outreach_seq += 1
                    spoken = bool(
                        ctl._start_proactive_voice(
                            utterance,
                            turn_id=f"proactive-{self._outreach_seq}",
)
)
                if spoken:
                    # Once voice playback has started, NEVER refund the reservation even if banner WS times out.
                    _confirm_delivered()
                    if is_cold:
                        self._last_cold_greeting_wall = wall_now
                surface = "voice_outreach" if spoken else "passive_suggestion"
                ev = {
                    "type": "proactive.suggestion",
                    "suggestion_id": suggestion_id,
                    "session_id": getattr(sess, "session_id", ""),
                    "instance_id": getattr(sess, "instance_id", ""),
                    "t": ctl.clock(),
                    "text": utterance,
                    "persona_id": persona_id,
                    "language": lang,
                    "surface": surface,
                    "spoken": spoken,
                    "thread_id": thread_id,
                    "clue_id": clue_id,
                    "hot_tom_cell": str(res.get("hot_tom_cell") or "none"),
                }
                sink = getattr(ctl, "sink", None)
                if sink is None or not hasattr(sink, "send_event"):
                    if not spoken:
                        await _abort_res_now("no_sink")
                    return
                try:
                    await asyncio.wait_for(sink.send_event(ev), timeout=_SEND_TIMEOUT_S)
                except asyncio.TimeoutError:
                    if not spoken:
                        await _abort_res_now("emit_timeout")
                    if sess is not None and hasattr(sess, "log"):
                        sess.log("proactive.emit_timeout", persona_id=persona_id)
                    return
                if not spoken:
                    _confirm_delivered()
                    if is_cold:
                        self._last_cold_greeting_wall = wall_now
                if sess is not None and hasattr(sess, "log"):
                    sess.log(
                        "proactive.suggestion",
                        suggestion_id=suggestion_id,
                        persona_id=persona_id,
                        thread_id=thread_id,
                        clue_id=clue_id,
                        surface=surface,
                        spoken=spoken,
)
                now_emitted = float(ctl.clock())
                self._last_outreach_at = now_emitted
                self._pending_suggestion = {
                    "suggestion_id": suggestion_id,
                    "user_id": user_id,
                    "persona_id": persona_id,
                    "emitted_at": now_emitted,
                }
            except asyncio.CancelledError:
                if not delivered_or_aborted and ledger_id is not None:
                    delivered_or_aborted = True
                    try:
                        await asyncio.shield(
                            asyncio.to_thread(
                                self._abort_reservation_sync,
                                ledger_id,
                                res_thread_id,
                                prev_thread_status,
                                "task_cancelled",
                                prev_thread_state,
)
)
                    except BaseException:  # noqa: BLE001 - best-effort off-loop refund on cancel
                        pass
                raise
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — fail-closed self-disable
            self._disabled_reason = f"{type(exc).__name__}: {exc}"
            log.warning("ProactiveScheduler disabled after error: %s", self._disabled_reason)
        finally:
            with self._store_lock:
                if self._closed and self._active_workers == 0:
                    self._close_store_locked()

    def _spawn_bg(self, coro: Any) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            coro.close()
            return
        t = loop.create_task(coro)
        self._bg_tasks.add(t)
        t.add_done_callback(self._bg_tasks.discard)

    def _record_outcome_sync(self, user_id: str, persona_id: str, *, rejected: bool) -> None:
        with self._store_lock:
            if self._closed or self._store is None:
                return
            store = self._store
            self._active_workers += 1
        try:
            prof = self.cfg.resolve_profile(persona_id)
            if rejected:
                store.record_rejection_backoff(
                    user_id,
                    persona_id,
                    base_cooldown_hours=prof.base_cooldown_hours if prof else 24.0,
                    multiplier=self.cfg.cooldown_backoff_multiplier,
                    max_cooldown_hours=self.cfg.max_cooldown_hours,
)
            else:
                store.record_warm_engagement(user_id, persona_id)
        finally:
            with self._store_lock:
                self._active_workers = max(0, self._active_workers - 1)
                if self._closed and self._active_workers == 0:
                    self._close_store_locked()

    def on_user_speech(self, text: str, *, now_ts: float | None = None) -> None:
        """Update local idle timestamp and apply backoff/warm-engagement to a pending suggestion."""
        ts = float(self._ctl.clock() if now_ts is None else now_ts)
        self._last_user_activity_at = max(self._last_user_activity_at, ts)
        pending = self._pending_suggestion
        if pending is None:
            return
        self._pending_suggestion = None
        if self._closed or self._disabled_reason is not None or self._store is None:
            return
        elapsed = ts - float(pending.get("emitted_at") or 0.0)
        if elapsed > _WARM_WINDOW_S:
            return
        rejected = bool(_BUSY_DISMISS_RE.search(text or ""))
        self._spawn_bg(
            asyncio.to_thread(
                self._record_outcome_sync,
                str(pending["user_id"]),
                str(pending["persona_id"]),
                rejected=rejected,
)
)

    def _abort_reservation_sync(
        self,
        ledger_id: int,
        thread_id: str | None,
        prev_thread_status: str | None,
        reason: str,
        prev_thread_state: dict[str, Any] | None = None,
) -> None:
        with self._store_lock:
            if self._store is None:
                return
            store = self._store
            self._active_workers += 1
        try:
            store.abort_reservation(
                ledger_id,
                thread_id=thread_id,
                prev_thread_status=prev_thread_status,
                prev_thread_state=prev_thread_state,
                reason=reason,
)
        except Exception as exc:  # noqa: BLE001
            log.warning("ProactiveScheduler abort_reservation failed: %s", exc)
        finally:
            with self._store_lock:
                self._active_workers = max(0, self._active_workers - 1)
                if self._closed and self._active_workers == 0:
                    self._close_store_locked()

    def _mark_delivered_sync(self, ledger_id: int) -> None:
        with self._store_lock:
            if self._store is None:
                return
            store = self._store
            self._active_workers += 1
        try:
            store.mark_delivery_outcome(ledger_id, "delivered")
        except Exception as exc:  # noqa: BLE001
            log.warning("ProactiveScheduler mark_delivery_outcome failed: %s", exc)
        finally:
            with self._store_lock:
                self._active_workers = max(0, self._active_workers - 1)
                if self._closed and self._active_workers == 0:
                    self._close_store_locked()

    def on_dismiss(self, suggestion_id: str | None = None) -> bool:
        """Record immediate rejection backoff if a pending suggestion is explicitly dismissed.

        When ``suggestion_id`` is provided, ignores stale dismisses targeting an older suggestion.
        """
        pending = self._pending_suggestion
        if pending is None:
            return False
        if suggestion_id is not None and pending.get("suggestion_id") and str(suggestion_id) != str(pending["suggestion_id"]):
            return False
        self._pending_suggestion = None
        if self._closed or self._disabled_reason is not None or self._store is None:
            return False
        self._spawn_bg(
            asyncio.to_thread(
                self._record_outcome_sync,
                str(pending["user_id"]),
                str(pending["persona_id"]),
                rejected=True,
)
)
        return True

    def close(self) -> None:
        """Cancel any in-flight evaluation and close the owned ProactiveStore cleanly without thread races.

        If an evaluation task is currently active, attaches a done callback and cancels it FIRST so the store
        remains open for off-loop pre-emit refund AND still releases even if the task is cancelled before start.
        """
        inflight = self._inflight
        inflight_active = inflight is not None and not inflight.done()
        with self._store_lock:
            self._closed = True
        if inflight_active and inflight is not None:
            def _on_inflight_done(_t: Any) -> None:
                with self._store_lock:
                    if self._closed and self._active_workers == 0:
                        self._close_store_locked()
            inflight.add_done_callback(_on_inflight_done)
            inflight.cancel()
        with self._store_lock:
            if self._active_workers == 0 and not inflight_active:
                self._close_store_locked()
        for t in list(self._bg_tasks):
            if not t.done():
                t.cancel()
        self._bg_tasks.clear()
