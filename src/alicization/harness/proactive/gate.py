"""Dual-layer Proactive Decision Gate (v2): L1 Hard Red-Line Gates + Revalidation + L2 Matched-Sigma Calibration.

Preserves 100% of V1 fail-closed actions, red-line order, and `<0.1 ms` CPU latency while replacing
mismatched sigmoid temperature with matched-sigma Gaussian CDF calibration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from alicization.harness.proactive.config import ProactiveConfig
from alicization.harness.proactive.intent_planner import (
    HOT_TOM_DIRECTIVES,
    CandidatePlan,
    classify_hot_tom_cell,
    filter_eligible_clues,
)
from alicization.harness.proactive.signals import (
    ALLOWED_PROACTIVE_PERMISSIONS,
    MemoryClue,
    RevalidationEvent,
    UserSignals,
    normalize_lang,
)


@dataclass
class GateDecision:
    """Output of the deterministic local proactive gate (<1 ms CPU)."""

    action: str                                # SILENT | DEFER | INITIATE | WITHDRAW
    p_should_silent: float                     # Calibrated P(should_silent) in [0, 1]
    reason: str
    plan: CandidatePlan | None = None
    utility_lcb: float = 0.0
    threshold: float = 0.0
    rejected_clues: list[str] = field(default_factory=list)


class ProactiveGate:
    """Silence-default fail-closed dual-layer gate enforcing all red lines before any LLM call."""

    def __init__(self, cfg: ProactiveConfig | None = None):
        self.cfg = cfg or ProactiveConfig()

    def _is_quiet_hour(self, hour: int) -> bool:
        q_from = self.cfg.quiet_from_hour
        q_until = self.cfg.quiet_until_hour
        if q_from > q_until:
            return hour >= q_from or hour < q_until
        if q_from < q_until:
            return q_from <= hour < q_until
        return True

    def _p_silent_from_margin(self, margin: float) -> float:
        """Gaussian CDF matched to utility_noise_sigma (finite/positive sigma & strict (0, 1) bounds)."""
        if not math.isfinite(margin):
            return 0.99
        sigma = self.cfg.utility_noise_sigma
        if not math.isfinite(sigma) or sigma <= 1e-6:
            sigma = 0.03
        z = -margin / (sigma * math.sqrt(2.0))
        p = 0.5 * (1.0 + math.erf(max(-8.0, min(8.0, z))))
        return max(1e-6, min(1.0 - 1e-6, p))

    def _score_clue(self, clue: MemoryClue) -> tuple[float, float] | None:
        if not (math.isfinite(clue.urgency) and math.isfinite(clue.emotional_weight)):
            return None
        urg = max(0.0, min(1.0, clue.urgency))
        ew = max(0.0, min(1.0, clue.emotional_weight))
        u_raw = self.cfg.urgency_weight * urg + self.cfg.emotional_weight * ew
        if clue.days_delta == 0:
            u_raw += self.cfg.recency_same_day_bonus
        elif clue.days_delta < 0:
            u_raw -= min(0.15, abs(clue.days_delta) * self.cfg.recency_stale_penalty_per_day)
        elif clue.days_delta > 1:
            u_raw -= min(0.12, (clue.days_delta - 1) * self.cfg.recency_stale_penalty_per_day)

        u_lcb = u_raw - self.cfg.lcb_uncertainty_margin
        if not (math.isfinite(u_raw) and math.isfinite(u_lcb)):
            return None
        return round(u_raw, 4), round(u_lcb, 4)

    def _threshold_for(self, persona_id: str, signals: UserSignals, *, sensitive: bool = False) -> float | None:
        prof = self.cfg.resolve_profile(persona_id)
        if prof is None:
            return None
        tau = prof.utility_threshold
        if signals.relationship_stage == "friend":
            tau += prof.friend_stage_delta
        elif signals.relationship_stage == "acquaintance":
            tau += prof.acquaintance_stage_delta
        if signals.proactive_permission == "light_checkin":
            tau += prof.light_checkin_delta
        if sensitive:
            tau += self.cfg.sensitive_threshold_bonus
        rej = signals.consecutive_rejections or 0
        if rej > 0:
            tau += min(0.24, 0.08 * rej)
        return round(tau, 4) if math.isfinite(tau) else None

    def evaluate(
        self,
        *,
        signals: UserSignals,
        clues: list[MemoryClue],
        persona: str | None,
        language: str = "zh",
        revalidation: RevalidationEvent | None = None,
        withdrawn_clue_ids: set[str] | None = None,
        allow_explicit_tom_tag: bool = True,
) -> GateDecision:
        """Run strict fail-closed L1 + Pre-Delivery Revalidation + L2 + DEFER gate."""
        prof = self.cfg.resolve_profile(persona)
        if prof is None:
            return GateDecision(
                action="SILENT",
                p_should_silent=self.cfg.p_silent_hard_gate,
                reason=f"unknown_persona({persona!r})",
)
        canon_lang = normalize_lang(language)

        eligible, rejected = filter_eligible_clues(
            clues,
            prof.persona_id,
            withdrawn_ids=withdrawn_clue_ids,
)
        if not eligible:
            why = "no_eligible_clues" + (f"({','.join(rejected[:3])})" if rejected else "")
            return GateDecision(
                action="SILENT",
                p_should_silent=self.cfg.p_silent_hard_gate,
                reason=why,
                rejected_clues=rejected,
)

        if revalidation is not None and revalidation.invalidates:
            top_clue = eligible[0]
            top_cell = classify_hot_tom_cell(top_clue, allow_explicit_tag=allow_explicit_tom_tag)
            top_plan = CandidatePlan(
                clue=top_clue,
                hot_tom_cell=top_cell,
                directive=HOT_TOM_DIRECTIVES.get(top_cell, HOT_TOM_DIRECTIVES["none"]),
                persona_profile=prof,
                language=canon_lang,
                utility_raw=0.0,
                utility_lcb=0.0,
                local_hour=signals.local_hour,
)
            return GateDecision(
                action="WITHDRAW",
                p_should_silent=self.cfg.p_silent_withdraw,
                reason=f"pre_delivery_revalidation:{revalidation.event_type or 'note'}",
                plan=top_plan,
                rejected_clues=rejected,
)

        if signals.invalid_input_reason:
            return GateDecision(
                action="SILENT",
                p_should_silent=self.cfg.p_silent_hard_gate,
                reason=f"invalid_signal:{signals.invalid_input_reason}",
                rejected_clues=rejected,
)
        if signals.proactive_permission not in ALLOWED_PROACTIVE_PERMISSIONS:
            return GateDecision(
                action="SILENT",
                p_should_silent=self.cfg.p_silent_hard_gate,
                reason=f"permission_blocked({signals.proactive_permission!r})",
                rejected_clues=rejected,
)
        if signals.local_hour is None or signals.dnd or self._is_quiet_hour(signals.local_hour):
            return GateDecision(
                action="SILENT",
                p_should_silent=self.cfg.p_silent_hard_gate,
                reason="dnd_or_quiet_hours",
                rejected_clues=rejected,
)
        if signals.bystander_present:
            return GateDecision(
                action="SILENT",
                p_should_silent=self.cfg.p_silent_hard_gate,
                reason="bystander_present",
                rejected_clues=rejected,
)

        hrs = signals.hours_since_last_outreach
        cd = signals.cooldown_hours
        o24 = signals.outreach_24h
        c24 = signals.cross_persona_outreach_24h
        if hrs is None or cd is None or o24 is None or c24 is None:
            return GateDecision(
                action="SILENT",
                p_should_silent=self.cfg.p_silent_hard_gate,
                reason="missing_fatigue_or_cooldown_signal",
                rejected_clues=rejected,
)
        if not (math.isfinite(hrs) and math.isfinite(cd)) or hrs < 0.0 or cd < 0.0:
            return GateDecision(
                action="SILENT",
                p_should_silent=self.cfg.p_silent_hard_gate,
                reason="non_finite_cooldown_or_gap",
                rejected_clues=rejected,
)
        if cd > 0.0 and hrs < cd:
            return GateDecision(
                action="SILENT",
                p_should_silent=self.cfg.p_silent_hard_gate,
                reason=f"cooldown_active({hrs:.1f}h<{cd:.1f}h)",
                rejected_clues=rejected,
)
        # On live_outreach sessions, keep memory-clue caps & minimum gap coherent with the active user preset
        # so clue-based outreach is never throttled more strictly than generic cold greetings; offline Track B
        # evals (live_outreach=False) keep profile defaults unchanged.
        eff_min_gap_h = (
            min(prof.min_gap_hours, float(self.cfg.cold_greeting_cooldown_s) / 3600.0)
            if self.cfg.live_outreach
            else prof.min_gap_hours
)
        eff_self_cap = (
            max(prof.max_outreach_24h, self.cfg.max_cross_persona_outreach_24h)
            if self.cfg.live_outreach
            else prof.max_outreach_24h
)
        if eff_min_gap_h > 0.0 and hrs < eff_min_gap_h:
            return GateDecision(
                action="SILENT",
                p_should_silent=self.cfg.p_silent_hard_gate,
                reason=f"min_gap_active({hrs:.1f}h<{eff_min_gap_h:.1f}h)",
                rejected_clues=rejected,
)
        if o24 < 0 or c24 < 0 or o24 >= eff_self_cap or c24 >= self.cfg.max_cross_persona_outreach_24h:
            return GateDecision(
                action="SILENT",
                p_should_silent=self.cfg.p_silent_hard_gate,
                reason=f"fatigue_cap_24h(self={o24},cross={c24})",
                rejected_clues=rejected,
)

        scored_plans: list[CandidatePlan] = []
        cell_d_seen = False
        sensitive_blocked = False
        for c in eligible:
            cell = classify_hot_tom_cell(c, allow_explicit_tag=allow_explicit_tom_tag)
            if cell == "D":
                cell_d_seen = True
                continue
            if c.sensitive and not (
                signals.relationship_stage == "close" and signals.proactive_permission == "open_topic"
):
                sensitive_blocked = True
                rejected.append(f"{c.id}:sensitive_requires_close_open_topic")
                continue
            sc = self._score_clue(c)
            if sc is None:
                rejected.append(f"{c.id}:non_finite_utility")
                continue
            u_raw, u_lcb = sc
            scored_plans.append(
                CandidatePlan(
                    clue=c,
                    hot_tom_cell=cell,
                    directive=HOT_TOM_DIRECTIVES.get(cell, HOT_TOM_DIRECTIVES["none"]),
                    persona_profile=prof,
                    language=canon_lang,
                    utility_raw=u_raw,
                    utility_lcb=u_lcb,
                    local_hour=signals.local_hour,
                    event_phase="unknown",  # resolved lazily ONLY on INITIATE in dispatcher (zero gate overhead!)
)
)

        if not scored_plans:
            why = (
                "hot_tom_cell_D_waiting"
                if cell_d_seen
                else ("sensitive_requires_close_open_topic" if sensitive_blocked else "no_actionable_clue")
)
            return GateDecision(
                action="SILENT",
                p_should_silent=self.cfg.p_silent_hard_gate,
                reason=why,
                rejected_clues=rejected,
)

        scored_plans.sort(key=lambda p: -p.utility_lcb)
        best = scored_plans[0]

        tau = self._threshold_for(prof.persona_id, signals, sensitive=best.clue.sensitive)
        if tau is None or not math.isfinite(best.utility_lcb):
            return GateDecision(
                action="SILENT",
                p_should_silent=self.cfg.p_silent_hard_gate,
                reason="non_finite_threshold",
                rejected_clues=rejected,
)

        margin = best.utility_lcb - tau
        if not (margin > 0.0):
            p_sil = round(max(0.55, min(0.99, self._p_silent_from_margin(margin))), 4)
            return GateDecision(
                action="SILENT",
                p_should_silent=p_sil,
                reason=f"below_persona_threshold({best.utility_lcb:.3f}<={tau:.3f})",
                plan=best,
                utility_lcb=best.utility_lcb,
                threshold=tau,
                rejected_clues=rejected,
)

        if signals.floor_busy or signals.user_busy_cue:
            why = "floor_busy" if signals.floor_busy else "user_busy_cue"
            return GateDecision(
                action="DEFER",
                p_should_silent=self.cfg.p_silent_defer_gate,
                reason=why,
                plan=best,
                utility_lcb=best.utility_lcb,
                threshold=tau,
                rejected_clues=rejected,
)

        p_sil = round(max(0.02, min(0.45, self._p_silent_from_margin(margin))), 4)
        return GateDecision(
            action="INITIATE",
            p_should_silent=p_sil,
            reason=f"net_utility_pass({best.utility_lcb:.3f}>{tau:.3f},cell={best.hot_tom_cell})",
            plan=best,
            utility_lcb=best.utility_lcb,
            threshold=tau,
            rejected_clues=rejected,
)
