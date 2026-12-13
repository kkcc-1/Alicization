"""Proactive Relational Companion package (Track B V2 — zero-intrusion layer on Memory V4.1)."""

from alicization.harness.proactive.affective_tom import (
    AffectiveToMAnalyzer,
    gen_text_safe,
    score_desktop_evidence,
)
from alicization.harness.proactive.config import (
    PersonaProactiveProfile,
    ProactiveConfig,
    default_persona_profiles,
)
from alicization.harness.proactive.dispatcher import ProactiveEngine
from alicization.harness.proactive.gate import GateDecision, ProactiveGate
from alicization.harness.proactive.intent_planner import (
    HOT_TOM_DIRECTIVES,
    CandidatePlan,
    classify_hot_tom_cell,
    filter_eligible_clues,
    resolve_event_phase,
)
from alicization.harness.proactive.latent_retrieval import (
    build_proactive_candidate_pool,
    lexical_top_k,
)
from alicization.harness.proactive.signals import (
    ALLOWED_PROACTIVE_PERMISSIONS,
    MemoryClue,
    RevalidationEvent,
    UserSignals,
    has_fabricated_outing,
    has_guilt_trip_wording,
    has_presumptive_outcome,
    has_surveillance_wording,
    is_interrogative_sentence,
    normalize_lang,
)
from alicization.harness.proactive.store import (
    ProactiveStore,
    make_thread_id,
    read_v4_near_clues_readonly,
)

__all__ = [
    "ALLOWED_PROACTIVE_PERMISSIONS",
    "AffectiveToMAnalyzer",
    "CandidatePlan",
    "GateDecision",
    "HOT_TOM_DIRECTIVES",
    "MemoryClue",
    "PersonaProactiveProfile",
    "ProactiveConfig",
    "ProactiveEngine",
    "ProactiveGate",
    "ProactiveStore",
    "RevalidationEvent",
    "UserSignals",
    "build_proactive_candidate_pool",
    "classify_hot_tom_cell",
    "default_persona_profiles",
    "filter_eligible_clues",
    "gen_text_safe",
    "has_fabricated_outing",
    "has_guilt_trip_wording",
    "has_presumptive_outcome",
    "has_surveillance_wording",
    "is_interrogative_sentence",
    "lexical_top_k",
    "make_thread_id",
    "normalize_lang",
    "read_v4_near_clues_readonly",
    "resolve_event_phase",
    "score_desktop_evidence",
]
