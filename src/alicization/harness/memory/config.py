"""Memory configuration (pipeline YAML key ``memory:``; every field optional).

```yaml
memory:
  enabled: true
  dir: ./deploy/data/memory   # one sub-directory per user id
  default_user: default
  character_name: アリス            # fallback label of the character (search hits, consolidator transcripts) when the
                                    # conversation's persona has no name; the harness passes the persona's name
                                    # (built-in card identity.name, custom card 名前 line) and it wins
  embed:   {model: intfloat/multilingual-e5-small, device: cpu, threads: 2}   # model: none = keyword only; hash = tests
  retrieve: {k: 3, budget_ms: 100, min_sim: 0.84, rrf_k: 60, time_boost: 2.0, time_edge_days: 2, include_turns: true}
  preload: {profile_max_chars: 800, upcoming_max_items: 6, upcoming_max_chars: 500, summaries: 2, summary_max_chars: 500}
  consolidate: {llm: {preset: deepseek-flash}, max_turns: 160, min_user_turns: 1}
  session: {rolling: false, rolling_every: 6, window_items: 12, refresh_preload: true}   # internal architecture
  selfcheck: {enabled: false, max_probes: 8, opening: 6, opening_max_chars: 300}          # same document
  background: {gate: false, max_concurrent: 1, yield_wait_s: 5, cooldown_s: 30}           # harness/llm_gate.py
```
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from typing import Any

# ``or``: an exported but empty WORKSPACE must not turn this into a cwd-relative path.
DEFAULT_DIR = os.path.join(os.environ.get("WORKSPACE") or ".",
                           "deploy", "data", "memory")


@dataclass
class RetrieveConfig:
    k: int = 3
    budget_ms: float = 100.0         # hard wall-clock budget of one search; vector part is skipped when it would overrun
    min_sim: float = 0.84            # cosine floor for vector candidates (e5 cosines sit in 0.7-0.95)
    rrf_k: float = 60.0
    fts_limit: int = 50
    vec_limit: int = 50
    time_boost: float = 2.0          # multiplier for items whose date lies in the date range the query names
    time_edge_days: int = 2
    include_turns: bool = True       # raw turns of earlier sessions are searchable too
    kind_weights: dict[str, float] = field(default_factory=lambda: {
        "fact": 1.0, "near": 1.0, "episode": 0.9, "turn": 0.6})
    min_fts_terms: int = 2           # a keyword-only candidate needs at least this many matching query terms
    max_chars: int = 600             # rendered retrieved block
    # v2.1: independent retrieval channels & attribution filter (all off by default for backward compatibility)
    date_channel: bool = False       # direct SQL date-range channel over d0/d1/said_date
    phonetic_channel: bool = False   # zero-dep pinyin/kana phonetic channel for ASR homophones
    exclude_assistant_turns: bool = False  # keep raw character replies out of user-memory retrieval
    # v2.2: cold raw-turn archival, server-side SQLite topic expansion, and hit observability (all off by default)
    archive_turns_after_days: int | None = None   # demote consolidated raw turns older than N days to tier='archive'
    expand_topics: bool = False      # expand hit kind='topic' rows into active core member facts server-side
    record_hits: bool = False        # record per-doc retrieval hit counts for observability & heat ranking
    # v2.3: trilingual lexical hygiene, adaptive capped vector floor, local entity graph, firewalled assistant recall,
    # bounded cold-archive fallback, and full ISO date rendering (all off/legacy by default)
    en_lexical: bool = False         # English stopwords + lightweight stemming in FTS indexing & matching
    adaptive_vec: bool = False       # per-query calibrated cosine floor max(vec_abs_floor, mean + vec_z * std)
    vec_z: float = 1.5
    vec_abs_floor: float = 0.75
    hot_vec_cap: int = 0             # 0 = unlimited; >0 caps hot numpy matrix rows prioritizing structured/core docs
    full_dates: bool = False         # render full YYYY-MM-DD (+ dual event/said dates on atoms) in MemoryHit.line()
    assistant_history: str = "off"   # off | explicit_recall | always (strictly persona_id-scoped)
    assistant_limit: int = 3         # cap assistant-attributed hits when unlocked
    entity_channel: bool = False     # SQLite entity_alias + atom_entities IDF-weighted retrieval channel
    entity_hops: int = 0             # bounded 1-hop rare-entity neighbor expansion over atoms (0 = off)
    entity_max_neighbors: int = 4
    entity_hub_cap: int = 16         # ignore hub entities linked to more than N atoms during expansion
    date_adjacent_days: int = 0      # expand +/-N-day dated atom neighbors on temporal queries (0 = off)
    archive_fallback: bool = False   # bounded FTS + cosine rescore on archived turns/chunks when hot hits are sparse
    archive_min_strong_hits: int = 3
    archive_limit: int = 24
    # v3.0: evidence cards, intent-routed budgeted slate, bounded Ripple-PPR, perspective normalization,
    # smart hot-matrix backfill, read-time temporal reconciliation, and zero-LLM MemScenes (all off by default)
    evidence_cards: bool = False     # bundle sibling atoms sharing (session_id, evidence_turn_id) + verbatim snippet
    intent_router: bool = False      # deterministic trilingual intent router + relevance-ranked dates + cross-signal rerank
    max_episodes: int = 0            # 0 = uncapped (legacy); >0 caps episode summaries in final hits (0 when k<=3)
    ripple_ppr: bool = False         # rev-cached bounded 2-step associative ripple over (atom <-> rare entity <-> sem kNN)
    smart_hot_fill: bool = False     # fill remaining hot_vec_cap headroom with active archived turns (keeps cap at 50k!)
    perspective_norm: bool = False   # normalize user_display_name self-refs on query & render explicit subject names
    v3_time_reconcile: bool = False  # read-time EN "last <weekday>" reconciliation & explicit event/said (weekday) tags
    memscenes: bool = False          # search & expand zero-LLM derived Entity/Theme MemScenes rollups
    # v4.0: unified dual-mode recollection (Fast <40 ms zero-LLM + SOTA deliberative recollection on identical substrate)
    v4_fast: bool = False            # wired intent router, submodular set coverage, expanded temporal join, anti-double-date render
    topic_hub_cap: int = 48          # relaxed hub cap for non-person topic entities under v4_fast multi_list queries
    neighbor_turns: bool = False     # attach visible +/-1 adjacent turn verbatim detail on top evidence cards
    v4_sota: bool = False            # enable bounded deliberative recollection (Stage 0-2 planner + FP32 cross-encoder + verify)
    sota_rerank_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"  # non-quantized FP32 multilingual cross-encoder
    sota_max_llm_calls: int = 2      # hard upper bound on online retrieval LLM calls per query in SOTA mode
    sota_early_exit: bool = True     # zero-LLM early exit on unambiguous high-margin single-hop hits in SOTA mode
    # v4.1: zero-reingest Fast precision/coverage + Fast-anchored additive SOTA (all opt-in / backward-compatible)
    v41_fast: bool = False           # F1 time-render, F2 query-snippet gate, F3 reaction filter/perspective, F5 corpus-DF FTS
    coverage_select: bool = False    # F4 freeze top coverage_head + greedy unseen-entity tail selection with cosine dedup
    coverage_head: int = 6
    coverage_alpha: float = 0.15
    coverage_dup_cos: float = 0.985  # B2: calibrated on FP32 multilingual-e5-small + guarded by new entity/date/num
    coverage_pool: int = 48
    sota_fast_anchor_head: int = 6   # A1 freeze Stage-0 top-N slots verbatim in V4.1-SOTA
    sota_max_splice: int = 5         # A1 max verified additive new cards spliced after Stage-0 anchor head
    sota_entity_inventory_max: int = 250  # A2 max firewall-filtered entities exposed to Stage-1 planner
    # v28 hot-path engineering (lossless: search results are identical with these on or off; kill switches only)
    matrix_prewarm: bool = True      # rebuild the hot vector-matrix cache in the embed thread after each backfill
    no_eligible_fast_path: bool = True  # skip the query embed + all channels when no doc can pass the row filter

    def __post_init__(self) -> None:
        for name in ("date_channel", "phonetic_channel", "exclude_assistant_turns", "expand_topics", "record_hits",
                     "en_lexical", "adaptive_vec", "full_dates", "entity_channel", "archive_fallback",
                     "evidence_cards", "intent_router", "ripple_ppr", "smart_hot_fill", "perspective_norm",
                     "v3_time_reconcile", "memscenes", "v4_fast", "neighbor_turns", "v4_sota", "sota_early_exit",
                     "v41_fast", "coverage_select", "matrix_prewarm", "no_eligible_fast_path"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"memory.retrieve.{name} must be true or false")
        if self.archive_turns_after_days is not None and (
            isinstance(self.archive_turns_after_days, bool)
            or not isinstance(self.archive_turns_after_days, int)
            or self.archive_turns_after_days < 1
):
            raise ValueError(f"memory.retrieve.archive_turns_after_days must be int >= 1 or null, got {self.archive_turns_after_days!r}")
        if self.assistant_history not in ("off", "explicit_recall", "always"):
            raise ValueError(f"memory.retrieve.assistant_history must be off|explicit_recall|always, got {self.assistant_history!r}")
        for name in ("hot_vec_cap", "assistant_limit", "entity_hops", "entity_max_neighbors",
                     "entity_hub_cap", "topic_hub_cap", "date_adjacent_days", "archive_min_strong_hits",
                     "archive_limit", "max_episodes", "sota_max_llm_calls", "coverage_head",
                     "coverage_pool", "sota_fast_anchor_head", "sota_max_splice", "sota_entity_inventory_max"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(f"memory.retrieve.{name} must be int >= 0, got {v!r}")
        import math
        if isinstance(self.vec_z, bool) or not isinstance(self.vec_z, (int, float)) or not math.isfinite(self.vec_z) or self.vec_z < 0:
            raise ValueError(f"memory.retrieve.vec_z must be finite >= 0, got {self.vec_z!r}")
        if (isinstance(self.vec_abs_floor, bool) or not isinstance(self.vec_abs_floor, (int, float))
                or not math.isfinite(self.vec_abs_floor) or not (0.0 <= self.vec_abs_floor <= 1.0)):
            raise ValueError(f"memory.retrieve.vec_abs_floor must be in [0, 1], got {self.vec_abs_floor!r}")
        if isinstance(self.coverage_alpha, bool) or not isinstance(self.coverage_alpha, (int, float)) or not math.isfinite(self.coverage_alpha) or self.coverage_alpha < 0:
            raise ValueError(f"memory.retrieve.coverage_alpha must be finite >= 0, got {self.coverage_alpha!r}")
        if (isinstance(self.coverage_dup_cos, bool) or not isinstance(self.coverage_dup_cos, (int, float))
                or not math.isfinite(self.coverage_dup_cos) or not (0.0 <= self.coverage_dup_cos <= 1.0)):
            raise ValueError(f"memory.retrieve.coverage_dup_cos must be in [0, 1], got {self.coverage_dup_cos!r}")


@dataclass
class PreloadConfig:
    profile_max_chars: int = 800
    upcoming_max_items: int = 6
    upcoming_max_chars: int = 500
    summaries: int = 2
    summary_max_chars: int = 500
    upcoming_grace_days: int = 1     # an item with an event date but no expiry stays this many days after it
    # v2 (internal architecture): off/None by default for backward compatibility
    include_summaries: bool = True   # false: keep episode summaries searchable on demand instead of preloading them
    default_upcoming_ttl_days: int | None = None   # fallback TTL for undated upcoming items
    default_ongoing_ttl_days: int | None = None    # fallback TTL for undated ongoing items
    show_weekday: bool = False       # v2.1: display weekday alongside dates in upcoming & summaries
    # v2.2: 3-zone priority budget (identity / care+health pinned / heat-ranked rest) & optional 1-line topic index
    priority_zones: bool = False     # reserve budget for identity and care+health before heat-ranked remaining facts
    topic_index: bool = False        # opt-in 1-line archived-topic hint in preload (off by default per membleed guard)
    topic_index_max_chars: int = 160
    # v2.3: include full ISO YYYY-MM-DD dates in upcoming & summaries
    iso_dates: bool = False
    # v3.0: language token-parity budget, category round-robin, expanded medical safety, recent-event follow-up
    token_parity: bool = False
    recent_followup_days: int = 0    # keep recently-passed dated near_items N extra days for natural companion follow-up

    def __post_init__(self) -> None:
        for name in ("include_summaries", "show_weekday", "priority_zones", "topic_index", "iso_dates",
                     "token_parity"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"memory.preload.{name} must be true or false")
        if isinstance(self.recent_followup_days, bool) or not isinstance(self.recent_followup_days, int) or self.recent_followup_days < 0:
            raise ValueError(f"memory.preload.recent_followup_days must be int >= 0, got {self.recent_followup_days!r}")
        for name in ("default_upcoming_ttl_days", "default_ongoing_ttl_days"):
            v = getattr(self, name)
            if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 1):
                raise ValueError(f"memory.preload.{name} must be an integer >= 1 or null, got {v!r}")


@dataclass
class ConsolidateConfig:
    llm: dict[str, Any] | str | None = field(default_factory=lambda: {"preset": "deepseek-flash"})
    max_turns: int = 160             # most recent unconsolidated turns of one session sent in one request
    max_turn_chars: int = 300
    min_user_turns: int = 1          # sessions with fewer user turns are marked done without a request
    retries: int = 1
    # Replaces consolidate.SYSTEM_PROMPT (same placeholders: {name}; JSON braces doubled). None = the built-in one.
    system_prompt: str | None = None
    # A named built-in prompt (consolidate.PROMPTS): "f1" = arm F of the MemZH runs (./deploy
    # 20261117/arms/F.overlay.json, written for session.rolling + final_pass independent); "v2" = Persona & Memory v2.
    # An explicit system_prompt wins over it. None = the built-in default prompt.
    prompt: str | None = None
    # 下周六 / 来週の土曜日 in the cited USER line: when it names exactly one date (text.weekday_dates, from the day the
    # line was said) and the model's event_date differs, the computed date is used. Off = the model's date.
    resolve_weekdays: bool = False
    # Keys of which a user has one value at a time: a new value supersedes the old one.
    single_keys: tuple[str, ...] = ("name", "address", "residence")
    # memory_save stores its fact under the key "other", so a single-valued fact saved that way was never superseded
    # (old and new home both stayed active). With this the key of such a fact is inferred from its wording
    # (consolidate.infer_key) when it is saved and when a later value of the same key arrives.
    infer_keys: bool = False
    # v2 write-admission & lifecycle guards (internal architecture): all off by default
    write_gate: bool = False            # reject transient lookups, speculative hedges, control conflicts, persona leaks
    tombstones: bool = False            # persist retraction tombstones so consolidator never resurrects deleted items
    cascade_evidence: bool = False      # deactivate cited turn retrieval docs on supersede/retract (anti-zombie turns)
    anti_stale_overwrite: bool = False  # block delayed consolidation from overwriting newer web/explicit/session edits
    calendar_reference: bool = False    # provide a 3-week date-to-weekday reference in the consolidation prompt
    # v2.1 extensions (off by default)
    date_glosses: bool = False          # annotate USER transcript lines inline with resolved relative dates
    transient_tier: bool = False        # isolate gated transient lookups in 72h transient tier instead of core
    # v2.2 extensions (off by default)
    confirm_on_duplicate: bool = False  # bump confirmed_ts and link USER evidence when re-mentioned
    scoped_prompt: bool = False         # cap existing facts sent to consolidator/SessionNotes via local retrieval
    scoped_max_facts: int = 40          # max existing facts included when scoped_prompt is true
    audit_ops: bool = False             # record rejections, consolidation summaries, and web edits in mem_ops
    strict_summary_guard: bool = False  # discard summary if batch had retracted turns; never clobber web-retracted ep
    # v2.3: language-matched prompting & stopword/quote-aware grounding (off/legacy by default)
    output_language: str = "auto"       # auto | en | zh | ja
    quote_grounding: bool = False       # exclude English stopwords from grounding & accept verbatim quotes

    def __post_init__(self) -> None:
        for name in ("resolve_weekdays", "infer_keys", "write_gate", "tombstones",
                     "cascade_evidence", "anti_stale_overwrite", "calendar_reference",
                     "date_glosses", "transient_tier", "confirm_on_duplicate",
                     "scoped_prompt", "audit_ops", "strict_summary_guard", "quote_grounding"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"memory.consolidate.{name} must be true or false")
        if self.output_language not in ("auto", "en", "zh", "ja"):
            raise ValueError(f"memory.consolidate.output_language must be auto|en|zh|ja, got {self.output_language!r}")
        if isinstance(self.scoped_max_facts, bool) or not isinstance(self.scoped_max_facts, int) or self.scoped_max_facts < 5:
            raise ValueError(f"memory.consolidate.scoped_max_facts must be int >= 5, got {self.scoped_max_facts!r}")


@dataclass
class SessionConfig:
    """Memory inside one long conversation (the model's history is only the last few items)."""
    rolling: bool = False            # consolidate, in the background, the turns that have left the history window
    rolling_every: int = 6           # user turns between two rolling passes
    window_items: int = 12           # turns kept out of a rolling pass (= controller.history_max_items)
    refresh_preload: bool = True     # after a rolling pass the preloaded block is read again (one prefix-cache miss)
    # What the passes over slices lose (found by the Harness2 runs, experience entries zh01 / zh03 / zh05): a fact
    # stated across a slice boundary (a guess, then the user's correction) and whatever only the summary held (each
    # pass rewrites it). slice_overlap: a rolling pass re-reads this many turns before its slice as context.
    # final_pass "whole": the session-end pass reads the whole session again, as a session without rolling does
    # (stored items are skipped as duplicates, the summary is written from the whole conversation); "slice" = only
    # the turns after the last rolling pass. "independent": the two jobs are kept apart. What the rolling passes
    # write is this session's scratch (rows with source "rolling:…", used by retrieval and the preloaded block while
    # the conversation goes on); at session end the scratch is voided, what it superseded or removed is restored,
    # and the session is consolidated once, whole, against the memory as it was when the session began, exactly as
    # a session without rolling is. (With "whole" the final pass sees the rolling passes' items, takes the session
    # for already digested and adds nothing: what a slice missed stays missed.)
    slice_overlap: int = 0
    final_pass: str = "slice"


@dataclass
class SelfcheckConfig:
    """Background self-check (harness/memory/selfcheck.py): is what the user said reachable from memory alone?"""
    enabled: bool = False
    llm: dict[str, Any] | str | None = None   # the model that writes the probes; None = consolidate.llm
    max_probes: int = 8              # probes written per session
    max_kept: int = 200              # probes that passed kept per user (failed ones are capped by max_failed)
    max_failed: int = 100            # cap failed probes per user when align_v2 is on
    opening: int = 6                 # session start: this many recently failed probes are checked again ...
    opening_budget_ms: float = 300.0  # ... within this time ...
    opening_max_chars: int = 300     # ... and the user's own words for those still unreachable join the preload
    align_v2: bool = False           # v2.2: align probes with gate.py, mem_ops rejections, persona scope, visible turns


@dataclass
class DreamConfig:
    """Offline cross-session memory dreaming (harness/memory/dream.py): verify, reconcile, derived SQLite topics.

    All actions carry lowest authority (AUTH['dream'] = 0), never physically delete rows, obey tombstones & visible
    evidence, record reversible mem_ops with run_id, and defer immediately when foreground/background host is busy.
    """
    enabled: bool = False
    llm: dict[str, Any] | str | None = None   # None = reuse consolidate.llm
    shadow: bool = True              # shadow mode: log proposed verify/reconcile actions to mem_ops without mutating
    verify_on_session_end: bool = True        # D1: evidence-anchored verification of newly added/updated items
    reconcile_enabled: bool = False           # D2: cross-session duplicate/contradiction audit
    reconcile_min_sessions: int = 5           # run D2 when >= N sessions added since last reconcile (or forced)
    reconcile_min_sim: float = 0.78           # cosine threshold for semantic duplicate/conflict candidate pairs
    reconcile_max_pairs: int = 12             # cap candidate pairs per D2 pass
    topics_enabled: bool = False              # D3: rebuild derived read-only SQLite topic projections
    topics_min_members: int = 2               # minimum active items per derived topic cluster
    topics_use_llm: bool = False              # false = zero-LLM deterministic topic summaries; true = grounded LLM
    max_calls_per_user_day: int = 4           # hard daily cap on dream LLM calls per user
    policy_version: str = "dream-v1"          # idempotency key version for dream_jobs
    v2_guards: bool = False                   # v2.3: chronology-aware verify prompt, EN correction guard, specific SAME merge
    memscenes_enabled: bool = False           # v3.0: D3 also builds zero-LLM derived Entity/Theme MemScenes over atoms

    def __post_init__(self) -> None:
        for name in ("enabled", "shadow", "verify_on_session_end", "reconcile_enabled",
                     "topics_enabled", "topics_use_llm", "v2_guards", "memscenes_enabled"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"memory.dream.{name} must be true or false")
        for name in ("reconcile_min_sessions", "reconcile_max_pairs", "topics_min_members", "max_calls_per_user_day"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"memory.dream.{name} must be an integer >= 1, got {v!r}")


@dataclass
class LedgerConfig:
    """Lossless typed atomic ledger & long-turn chunking (Persona & Memory v2.3; off by default).

    Runs offline after session consolidation to extract coreference-resolved, date-anchored, quote-verified
    episodic/user atoms and (optionally) firewalled assistant-advice atoms into ``atoms`` / ``entities`` /
    ``atom_entities``. Assistant atoms NEVER touch ``facts``, ``near_items``, or ``preload``.
    """
    enabled: bool = False
    assistant_bank: bool = True         # extract concrete assistant advice/recommendations into isolated assistant bank
    chunk_chars: int = 480              # chunk raw turns longer than this into searchable turn_chunks
    chunk_overlap: int = 60
    max_turn_chars: int = 2400          # per-turn text cap passed to offline ledger extractor
    max_atoms_per_chunk: int = 24       # bounded per 16-turn window so JSON never truncates under 4096 output tokens
    prompt_pack: str = "auto"           # auto | en | zh | ja
    private_secret_scope: bool = False  # v3.0: scope explicit cross-persona secret turns/atoms to current persona_id
    llm: dict[str, Any] | str | None = None

    def __post_init__(self) -> None:
        for name in ("enabled", "assistant_bank", "private_secret_scope"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"memory.ledger.{name} must be true or false")
        if self.prompt_pack not in ("auto", "en", "zh", "ja"):
            raise ValueError(f"memory.ledger.prompt_pack must be auto|en|zh|ja, got {self.prompt_pack!r}")
        for name, lo in (("chunk_chars", 120), ("chunk_overlap", 0), ("max_turn_chars", 200), ("max_atoms_per_chunk", 4)):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < lo:
                raise ValueError(f"memory.ledger.{name} must be int >= {lo}, got {v!r}")
        if self.chunk_overlap >= self.chunk_chars:
            raise ValueError("memory.ledger.chunk_overlap must be < chunk_chars")


@dataclass
class BackgroundConfig:
    """How the memory's own model calls (rolling passes, session-end pass, start-up catch-up, self-check) share the
    API host with the foreground calls of the serve process (translation, web search, repair escalation, the flash
    brain): harness/llm_gate.py. Off by default (= every call goes out at once, as before)."""
    gate: bool = False
    max_concurrent: int = 1          # background calls in flight per API host
    yield_wait_s: float = 5.0        # while a foreground call of the host is in flight, wait at most this long
    cooldown_s: float = 30.0         # after a 429 / 402 / 5xx / timeout: rolling passes are skipped this long ...
    cooldown_max_s: float = 300.0    # ... doubled per consecutive failure, capped here
    fg_ttl_s: float = 30.0           # a foreground count older than this no longer holds background calls back

    def __post_init__(self) -> None:
        import math
        if not isinstance(self.gate, bool):
            raise ValueError("memory.background.gate must be true or false")
        if isinstance(self.max_concurrent, bool) or not isinstance(self.max_concurrent, int) or self.max_concurrent < 1:
            raise ValueError("memory.background.max_concurrent must be an integer >= 1")
        for name in ("yield_wait_s", "cooldown_s", "cooldown_max_s", "fg_ttl_s"):
            v = getattr(self, name)
            ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            ok = ok and (v >= 0 if name == "yield_wait_s" else v > 0)
            if not ok:
                raise ValueError(f"memory.background.{name} must be a finite "
                                 f"{'number >= 0' if name == 'yield_wait_s' else 'positive number'}, got {v!r}")
        if self.cooldown_max_s < self.cooldown_s:
            raise ValueError("memory.background.cooldown_max_s must be >= cooldown_s")


@dataclass
class MemoryConfig:
    enabled: bool = True
    dir: str = DEFAULT_DIR
    default_user: str = "default"
    character_name: str = "アリス"
    timezone: str = "Asia/Tokyo"
    embed: dict[str, Any] = field(default_factory=lambda: {"model": "intfloat/multilingual-e5-small",
                                                          "device": "cpu", "threads": 2})
    retrieve: RetrieveConfig = field(default_factory=RetrieveConfig)
    preload: PreloadConfig = field(default_factory=PreloadConfig)
    consolidate: ConsolidateConfig = field(default_factory=ConsolidateConfig)
    session: SessionConfig = field(default_factory=SessionConfig)
    selfcheck: SelfcheckConfig = field(default_factory=SelfcheckConfig)
    dream: DreamConfig = field(default_factory=DreamConfig)
    ledger: LedgerConfig = field(default_factory=LedgerConfig)
    background: BackgroundConfig = field(default_factory=BackgroundConfig)
    max_turn_chars: int = 400        # stored turn text is cut to this length
    lazy_create: bool = False        # v2: defer SQLite file creation until first turn or explicit write
    user_display_name: str | None = None       # v3.0: optional known display name for perspective rendering
    persona_aliases: tuple[str, ...] = ()      # v3.0: character name aliases for Persona Firewall 2.0 leak guard

    def __post_init__(self) -> None:
        if not isinstance(self.lazy_create, bool):
            raise ValueError("memory.lazy_create must be true or false")
        if isinstance(self.persona_aliases, str):
            raise ValueError("memory.persona_aliases must be a list/tuple of strings, not str")
        if isinstance(self.persona_aliases, list):
            self.persona_aliases = tuple(str(x) for x in self.persona_aliases if x)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "MemoryConfig":
        d = dict(d or {})
        sub = {"retrieve": RetrieveConfig, "preload": PreloadConfig, "consolidate": ConsolidateConfig,
               "session": SessionConfig, "selfcheck": SelfcheckConfig, "dream": DreamConfig,
               "ledger": LedgerConfig, "background": BackgroundConfig}
        kw: dict[str, Any] = {}
        names = {f.name for f in fields(cls)}
        for k, v in d.items():
            if k not in names:
                raise ValueError(f"unknown memory config key: {k}")
            if k in sub:
                if isinstance(v, sub[k]):
                    kw[k] = v
                    continue
                allowed = {f.name for f in fields(sub[k])}
                bad = set(v or {}) - allowed
                if bad:
                    raise ValueError(f"unknown memory.{k} keys: {sorted(bad)}")
                kw[k] = sub[k](**(v or {}))
            else:
                kw[k] = v
        return cls(**kw)
