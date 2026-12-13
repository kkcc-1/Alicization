"""Runtime wiring mixin connecting Proactive Relational Companion, Crisis Guard,
Persona Fillers, Short-Filler Echo Stripping, and Long-Task Presence-Check Handshake
into ``DuplexController`` (strictly opt-in via explicit pipeline YAML config).

When ``controller.conversational_ux`` and ``controller.proactive_companion`` are omitted
or disabled (the default), every method is an O(1) no-op preserving byte-identical
duplex benchmark behavior.
"""

from __future__ import annotations

from typing import Any

from alicization.companion_style.conversational_ux import (
    ConversationalUXConfig,
    FillerSelector,
    PresenceCheckStateMachine,
    PresenceTransition,
    ShortFillerEchoStripper,
    build_default_filler_set,
    resolve_effective_ux_config,
    scan_multilingual_crisis_tier,
)
from alicization.companion_style.crisis_guard import CrisisAssessment
from alicization.harness.proactive.config import ProactiveConfig
from alicization.harness.proactive.dispatcher import ProactiveEngine


class CompanionHooks:
    """Mixin for ``DuplexController`` providing opt-in Proactive Companion & Conversational UX."""

    # Class-level defaults for controllers constructed via __new__ in unit tests
    _ux_cfg: ConversationalUXConfig | None = None
    _ux_fillers: FillerSelector | None = None
    _ux_filler_preset: str = "casual_friend"
    _ux_echo: ShortFillerEchoStripper | None = None
    _ux_presence: PresenceCheckStateMachine | None = None
    _proactive_cfg: ProactiveConfig | None = None
    _proactive_engine: ProactiveEngine | None = None
    _proactive_scheduler: Any = None
    _companion_crisis_tier: int = 0
    _companion_safety_watch: bool = False
    _companion_safety_watch_set_at: float = 0.0
    _companion_safety_clean_turns: int = 0
    _companion_last_crisis: CrisisAssessment | None = None
    _SAFETY_WATCH_DECAY_TURNS: int = 5
    _SAFETY_WATCH_DECAY_S: float = 300.0

    def _companion_resolve_filler_preset(self, persona_id: str | None = None, spec: Any = None) -> str:
        """Resolve persona-aligned filler preset.

        Precedence:
        1. Explicit ``controller.conversational_ux.filler_preset`` override in YAML config.
        2. Persona card ``companion.filler_preset`` field.
        3. Built-in persona mapping (``polite``/``warm_polite`` -> ``polite``, ``suhe``/``counselor`` -> ``counselor``) or
           card ``speech.politeness == "polite"`` -> ``polite``.
        4. Default ``"casual_friend"``.
        """
        raw_ux = getattr(self.cfg, "conversational_ux", None)
        if isinstance(raw_ux, dict):
            explicit = str(raw_ux.get("filler_preset") or "").strip()
            if explicit:
                return explicit
        if spec is None:
            prov = getattr(self, "persona_provider", None)
            spec = getattr(prov, "spec", None) or getattr(getattr(prov, "provider", None), "spec", None)
        if spec is not None:
            comp = getattr(spec, "companion", None)
            if isinstance(comp, dict):
                card_preset = str(comp.get("filler_preset") or "").strip()
                if card_preset:
                    return card_preset
        pid = (persona_id if persona_id is not None else getattr(self, "persona_id", None)) or ""
        pid_norm = str(pid).strip().lower()
        if pid_norm in ("polite", "warm_polite"):
            return "polite"
        if pid_norm in ("suhe", "counselor", "counselor_zh"):
            return "counselor"
        if spec is not None:
            sp = getattr(spec, "speech", None)
            if isinstance(sp, dict) and str(sp.get("politeness") or "").strip().lower() == "polite":
                return "polite"
        return "casual_friend"

    def _companion_on_persona_changed(self, persona_id: str | None, provider: Any = None) -> None:
        """Hot-switch filler register when the session persona changes while preserving echo history."""
        if self._ux_cfg is None or not self._ux_cfg.enabled:
            return
        spec = (
            (getattr(provider, "spec", None) or getattr(getattr(provider, "provider", None), "spec", None))
            if provider is not None
            else None
)
        preset = self._companion_resolve_filler_preset(persona_id=persona_id, spec=spec)
        if preset == self._ux_filler_preset and self._ux_fillers is not None:
            return
        self._ux_filler_preset = preset
        self._ux_fillers = FillerSelector(build_default_filler_set(preset))
        if self._ux_presence is not None:
            self._ux_presence.filler_selector = self._ux_fillers

    def _companion_init(self) -> None:
        bench_mode = bool(getattr(self.cfg, "benchmark_mode", False))
        raw_ux = getattr(self.cfg, "conversational_ux", None) or {}
        ux_raw = ConversationalUXConfig.from_dict(raw_ux if isinstance(raw_ux, dict) else None)
        self._ux_cfg = resolve_effective_ux_config(
            ux_raw,
            benchmark_mode=bench_mode,
            strict_startup=True,
)
        self._ux_fillers = None
        self._ux_filler_preset = "casual_friend"
        self._ux_echo = None
        self._ux_presence = None
        if self._ux_cfg.enabled:
            preset = self._companion_resolve_filler_preset()
            self._ux_filler_preset = preset
            self._ux_fillers = FillerSelector(build_default_filler_set(preset))
            self._ux_echo = ShortFillerEchoStripper(window_s=self._ux_cfg.echo_strip_window_s)
            self._ux_presence = PresenceCheckStateMachine(
                self._ux_cfg,
                self._ux_fillers,
                initial_user_speech_ts=float(self.clock()),
)

        raw_pro = getattr(self.cfg, "proactive_companion", None) or {}
        self._proactive_cfg = ProactiveConfig.from_dict(
            raw_pro if isinstance(raw_pro, dict) else None
)
        if bench_mode:
            self._proactive_cfg.enabled = False
            self._proactive_cfg.live_outreach = False
            self._proactive_cfg.voice_outreach = False
            self._proactive_cfg.allow_cold_greeting = False
        self._proactive_engine = (
            ProactiveEngine(cfg=self._proactive_cfg) if self._proactive_cfg.enabled else None
)
        self._proactive_scheduler = None
        if self._proactive_cfg.enabled and self._proactive_cfg.live_outreach and not bench_mode:
            from alicization.core.proactive_scheduler import ProactiveScheduler

            self._proactive_scheduler = ProactiveScheduler(self, self._proactive_cfg)
        self._companion_crisis_tier = 0
        self._companion_safety_watch = False
        self._companion_safety_watch_set_at = 0.0
        self._companion_safety_clean_turns = 0
        self._companion_last_crisis = None

    def _companion_active(self) -> bool:
        return bool(
            (self._ux_cfg is not None and self._ux_cfg.enabled)
            or (self._proactive_cfg is not None and self._proactive_cfg.enabled)
)

    def _companion_scan_crisis_only(
        self,
        text: str,
        *,
        channel_mode: str = "spoken_voice",
        now_ts: float | None = None,
) -> int:
        """Update multilingual (ZH/EN/JA) Stage-1 crisis tier on any user transcript write path.

        ``safety_watch`` stays active after any Tier>=2 turn and decays cleanly only after
        ``_SAFETY_WATCH_DECAY_TURNS`` consecutive Tier-0 turns AND ``_SAFETY_WATCH_DECAY_S`` elapsed.
        """
        if not self._companion_active() or not (text or "").strip():
            return 0
        ts = float(self.clock() if now_ts is None else now_ts)
        tier, assessment = scan_multilingual_crisis_tier(
            text,
            channel_mode=channel_mode,
            strict_rp_isolation=True,
            safety_watch=self._companion_safety_watch,
)
        self._companion_last_crisis = assessment
        self._companion_crisis_tier = tier
        if tier >= 2:
            self._companion_safety_watch = True
            self._companion_safety_watch_set_at = ts
            self._companion_safety_clean_turns = 0
        elif self._companion_safety_watch:
            if tier == 0:
                self._companion_safety_clean_turns += 1
                if (
                    self._companion_safety_clean_turns >= self._SAFETY_WATCH_DECAY_TURNS
                    and (ts - self._companion_safety_watch_set_at) >= self._SAFETY_WATCH_DECAY_S
):
                    self._companion_safety_watch = False
                    self._companion_safety_clean_turns = 0
            else:
                self._companion_safety_clean_turns = 0
        return tier

    def _companion_effective_crisis_tier(self) -> int:
        """Sticky safety floor: while safety_watch is active after a Tier>=2 turn, keep fillers/proactive suppressed."""
        base = int(self._companion_crisis_tier)
        if self._companion_safety_watch and base < 2:
            return 2
        return base

    def _companion_select_filler(
        self,
        slot: str,
        *,
        lang: str,
        preamble_already_emitted: bool = False,
        trigger_kind: str = "tool_receipt",
        wait_elapsed_ms: float = 0.0,
        channel_mode: str = "spoken_voice",
) -> str | None:
        """Select a non-repeating persona filler and register it in ``ShortFillerEchoStripper``."""
        if self._ux_fillers is None or self._ux_cfg is None or not self._ux_cfg.effective_fillers_enabled:
            return None
        line = self._ux_fillers.select(
            slot,
            lang=lang,
            ux_config=self._ux_cfg,
            crisis_tier=self._companion_effective_crisis_tier(),
            channel_mode=channel_mode,
            preamble_already_emitted=preamble_already_emitted,
            trigger_kind=trigger_kind,
            wait_elapsed_ms=wait_elapsed_ms,
)
        if line and self._ux_echo is not None:
            self._ux_echo.register_spoken(line, now_ts=float(self.clock()))
        return line

    def _companion_on_user_transcript(
        self,
        text: str,
        *,
        now_ts: float | None = None,
        channel_mode: str = "spoken_voice",
) -> tuple[str, bool, PresenceTransition | None]:
        """Process an incoming user transcript through short-filler echo stripping, multilingual
        Stage-1 crisis scanning (ZH/EN/JA), and the long-task presence-check state machine.

        Returns ``(cleaned_text, was_echo_only, presence_transition)``.
        """
        if not self._companion_active():
            return text, False, None
        ts = float(self.clock() if now_ts is None else now_ts)
        cleaned = text or ""
        if self._ux_echo is not None and cleaned.strip():
            cleaned, was_echo_only = self._ux_echo.strip_echo(cleaned, now_ts=ts)
            if was_echo_only:
                # Strictly do NOT advance PresenceCheckStateMachine idle clock on echo!
                return "", True, None

        tier = self._companion_scan_crisis_only(cleaned, channel_mode=channel_mode, now_ts=ts)
        if self._proactive_scheduler is not None and cleaned.strip():
            self._proactive_scheduler.on_user_speech(cleaned, now_ts=ts)

        transition: PresenceTransition | None = None
        if self._ux_presence is not None and cleaned.strip():
            transition = self._ux_presence.on_user_utterance(
                cleaned,
                now_ts=ts,
                is_echo=False,
                crisis_tier=tier,
)
        return cleaned, False, transition

    def companion_on_long_task_completed(
        self,
        *,
        task_id: str,
        summary: str,
        payload: str,
        started_ts: float,
        now_ts: float | None = None,
        lang: str | None = None,
        channel_mode: str = "spoken_voice",
) -> PresenceTransition | None:
        """Handle completion of a long-running background task through ``PresenceCheckStateMachine``."""
        if self._ux_presence is None:
            return None
        ts = float(self.clock() if now_ts is None else now_ts)
        use_lang = lang or getattr(self.cfg, "reply_language", None) or "ja"
        tr = self._ux_presence.on_task_completed(
            task_id=task_id,
            summary=summary,
            payload=payload,
            started_ts=started_ts,
            now_ts=ts,
            lang=use_lang,
            crisis_tier=self._companion_effective_crisis_tier(),
            channel_mode=channel_mode,
)
        if tr.action == "emit_presence_probe" and tr.probe_line and self._ux_echo is not None:
            self._ux_echo.register_spoken(tr.probe_line, now_ts=ts)
        return tr

    def companion_tick_presence(self, *, now_ts: float | None = None) -> PresenceTransition | None:
        """Advance presence-probe timeout watchdog (timed-out probes transition strictly to ``held``)."""
        if self._ux_presence is None:
            return None
        ts = float(self.clock() if now_ts is None else now_ts)
        return self._ux_presence.on_tick(now_ts=ts)

    def _companion_maybe_proactive(self) -> None:
        """O(1) non-blocking idle hook for proactive outreach (no-op when live_outreach is off)."""
        sched = self._proactive_scheduler
        if sched is not None:
            sched.maybe_schedule()

    def _companion_proactive_state(self) -> dict[str, Any] | None:
        """Return live proactive settings snapshot, or None when proactive companion is disabled."""
        if self._proactive_cfg is None or not self._proactive_cfg.enabled or getattr(self.cfg, "benchmark_mode", False):
            return None
        sched = self._proactive_scheduler
        if sched is not None:
            return sched.get_settings()
        c = self._proactive_cfg
        return {
            "enabled": bool(c.enabled),
            "mode": "off",
            "live_outreach": False,
            "voice_outreach": False,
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

    async def _companion_proactive_load_prefs_async(self, user_id: str) -> dict[str, Any] | None:
        """Read persisted per-user proactive prefs in a worker thread and apply them safely on the event loop."""
        import asyncio

        if self._proactive_cfg is None or not self._proactive_cfg.enabled or getattr(self.cfg, "benchmark_mode", False):
            return None
        if self._proactive_scheduler is None:
            from alicization.core.proactive_scheduler import ProactiveScheduler

            self._proactive_scheduler = ProactiveScheduler(self, self._proactive_cfg)
        sched = self._proactive_scheduler
        saved = await asyncio.to_thread(sched.read_persisted_prefs_sync, user_id)
        if saved is None:
            return None
        return sched.apply_persisted_prefs(user_id, saved)

    def _companion_proactive_update(self, patch: dict[str, Any]) -> dict[str, Any]:
        """Validate and apply live proactive frequency/surface settings for this session."""
        if self._proactive_cfg is None or not self._proactive_cfg.enabled or getattr(self.cfg, "benchmark_mode", False):
            raise ValueError("proactive_companion is disabled for this session")
        if self._proactive_scheduler is None:
            from alicization.core.proactive_scheduler import ProactiveScheduler

            self._proactive_scheduler = ProactiveScheduler(self, self._proactive_cfg)
        return self._proactive_scheduler.update_settings(patch)

    def _companion_proactive_dismiss(self, suggestion_id: str | None = None) -> bool:
        """Record explicit user dismissal of a proactive banner/outreach."""
        sched = self._proactive_scheduler
        if sched is None:
            return False
        return bool(sched.on_dismiss(suggestion_id=suggestion_id))

    def _companion_close(self) -> None:
        """Close optional proactive scheduler resources cleanly on controller shutdown."""
        sched = self._proactive_scheduler
        if sched is not None:
            sched.close()

    def companion_evaluate_proactive(
        self,
        *,
        user_state: dict[str, Any],
        memory_clues: list[dict[str, Any]],
        persona: str | None = None,
        language: str | None = None,
        revalidation_event: dict[str, Any] | str | None = None,
        llm: Any = None,
        user_id: str = "default",
        now_ts: float | None = None,
) -> dict[str, Any]:
        """Run the Proactive Relational Companion gate & dispatcher with multilingual crisis preemption."""
        if self._proactive_engine is None or self._proactive_cfg is None or not self._proactive_cfg.enabled:
            return {"action": "SILENT", "reason": "proactive_disabled"}
        if self._companion_effective_crisis_tier() >= 2:
            return {"action": "SILENT", "reason": "crisis_preempt"}
        use_persona = persona or getattr(self, "persona_id", None) or "alice"
        use_lang = language or getattr(self.cfg, "reply_language", None) or "ja"
        return self._proactive_engine.evaluate_and_dispatch(
            user_state=user_state,
            memory_clues=memory_clues,
            persona=use_persona,
            language=use_lang,
            revalidation_event=revalidation_event,
            llm=llm,
            user_id=user_id,
            now_ts=now_ts,
)
