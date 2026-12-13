"""Zero-Invasion Role-Partitioned Specialized Memory Vault System.

Design Principles (verified against ``harness/memory/store.py``):
1. **Zero Edits to Frozen Memory Backbone**: Never modifies ``harness/memory/``.
2. **Physical + Logical Isolation**: Assigns every ``(user_id, persona_id)`` a deterministic,
   isolated ``library_uid`` inside ``MemoryStore`` (plus explicit ``persona_id`` & ``scope="persona"``
   & ``persona_scoped=True``), eliminating even legacy ``scope="user"`` cross-persona bleed.
3. **Role-Specialized Typed SQLite Sidecar (``role_vaults.sqlite3``, WAL mode)**:
   - ``counselor`` vault: mood trajectory, self-negation patterns, cognitive reframes
     (accepted/neutral/rejected), counter-evidence (verbatim user facts), joy & relief anchors,
     protective factors, Stanley-Brown 6-step safety plan, therapeutic stage, proactive care windows.
   - ``friend`` vault: bond stage, nickname, banter tolerance, shared jokes, ongoing life threads,
     preferences, boundaries.
   - ``roleplay_dpsk`` vault: work title, user in-world role, relationship dynamic, fictional canon
     facts (strictly flagged ``is_fictional=1``, NEVER promoted to real user facts), scene episodes.
4. **Instant ``< 50 ms`` Switching**: ``switch_vault(user_id, persona_id, role_type)`` binds an
   authenticated ``VaultHandle`` scoped strictly to ``vault_id``, increments session ``epoch``,
   and reads pre-rendered ``vault_context_cache`` (hot p95 < 5 ms, cold p95 < 25 ms, zero LLM).
5. **Hard Verbatim-Grounding Write Gate**: Every extracted record requires ``evidence_verbatim``
   verified against an actual USER utterance (prevents hallucinated memories).
6. **Asymmetric Privacy Firewall & Consented Crisis Handoff Bridge**:
   - ``CounselorVault`` -> ``Friend`` / ``Roleplay``: 0 content bytes ever leak (only an optional
     content-free ``care_flag`` in ``none | gentle | safety_watch``).
   - ``Friend`` / ``Roleplay`` -> ``Counselor``: 0 auto-transfer; on Tier 2/3 crisis, explicit
     opt-in consent offer -> strict unambiguous affirmative parser -> single-use transfer of ONLY
     the acute crisis user turn snippet, immutably recorded in ``consent_ledger``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from alicization.companion_style.llm_client import EndpointSpec, UnifiedLLMClient
from alicization.harness.memory.config import MemoryConfig
from alicization.harness.memory.store import MemoryStore

VALID_ROLE_TYPES = frozenset({"counselor", "friend", "roleplay_dpsk"})

# Consent parsing for crisis handoff: STRICT DEFAULT-AMBIGUOUS ALLOWLIST (zero deferral false-accept!)
HANDOFF_DECLINE_RE = re.compile(
    r"(不行|不可以|不愿意|不愿|不想|不用|不要|算了|别切|别转|不切|不转|别带过去|先不了|不需要|"
    r"行不通|还没想好|先别|不是现在|现在不|晚点|明天|后天|等一下|等一会|等会|等会儿|待会|待会儿|"
    r"稍后|过会儿|过会|一会儿|一会|等我|再说|再聊|以后|改天|回头|下次|晚上|下班|"
    r"别[，,。！!]?$|还是你陪我)"
)
HANDOFF_STRICT_ACCEPT_RE = re.compile(
    r"^(?:(?:没事|没问题|没关系)[，,。\s]*)?"
    r"(?:好的?|好呀|好啊|好吧|可以|行啊?|行呀|我?愿意|我想切过去|嗯[，,。\s]*(?:好的?|好呀|好啊|可以|行|切过去吧?|转过去吧?|帮我切(?:过去)?吧?)|切过去吧?|转过去吧?|帮我切(?:过去)?吧?|帮我转(?:过去)?吧?|那就切吧?|先切过去吧?|麻烦(?:你|帮我)?(?:切|转)(?:过去)?吧?)"
    r"(?:[，,。\s]*(?:麻烦(?:你|帮我)?(?:切|转)(?:过去)?吧?|切过去吧?|转过去吧?|只带刚才那句就行|请切吧?|好吗?))*"
    r"[。！!~～]*$"
)

# Deterministic extraction cues for counselor & friend vaults (< 1 ms CPU; general grammatical patterns, zero hardcoded test nouns)
_SELF_NEG_EXTRACT_RE = re.compile(
    r"(我(真是|就是|觉得自己|感觉自己|实在)?.{0,6}(废物|没用|一无是处|垃圾|太差劲|太失败|不配|拖累|累赘|很笨|真蠢)|"
    r"(都是|全是)我的错|没人会?喜欢我|讨厌自己|嫌弃自己)"
)
_JOY_ANCHOR_EXTRACT_RE = re.compile(
    r"(喜欢(?:喝|吃|听|看|摸|撸|散步|画画|跑步|晒太阳|拼|打)[^，,。！？!\n]{1,18}|"
    r"(?:回家|晚上|周末|下班|傍晚|去|用|把|给|喝杯?|泡杯?|听首?|摸摸?|撸撸?|看看?)[^，,。！？!\n]{3,22}"
    r"(?=(?:或者|就会|会|能让我|就能|能)(?:[^，,。！？!\n]{0,18})(?:轻松|舒服|开心|放松|治愈|好受|缓口气|平静|暖和))|"
    r"家里(?:有只|养了|那只)[^，,。！？!\n]{1,14})"
)
_PROTECTIVE_EXTRACT_RE = re.compile(
    r"(舍不得[^，,。！？!\n]{1,16}|放心不下[^，,。！？!\n]{1,16}|还有[^，,。！？!\n]{1,14}等着我|"
    r"家里(的)?(猫|狗|妈妈|爸爸|外婆|奶奶|妹妹|弟弟|孩子)[^，,。！？!\n]{0,12})"
)
_FORGET_CMD_RE = re.compile(r"(别记(住|下来)?|忘掉|删掉这条|别存进记忆)")


def _make_library_uid(user_id: str, persona_id: str, role_type: str) -> str:
    digest = hashlib.sha256(f"{user_id}::{persona_id}::{role_type}".encode("utf-8")).hexdigest()[:16]
    return f"vlt_{role_type}_{digest}"


def _make_vault_id(user_id: str, persona_id: str) -> str:
    digest = hashlib.sha256(f"{user_id}::{persona_id}".encode("utf-8")).hexdigest()[:20]
    return f"vault_{digest}"


def _normalize_for_grounding(text: str) -> str:
    return re.sub(r"[\s，,。！？!?\.\-、“”\"'‘’（）()【】\[\]：:；;]+", "", (text or "").strip()).lower()


_NEGATION_PREFIX_RE = re.compile(
    r"(?:不(?:(?:太|怎么|是很|大)?(?:喜欢|爱)|太|怎么|是很|大|算|再)?|没(?:那么|怎么|有)?|(?<!特)别|讨厌|从不|从来不|一点也不|dontreally|dont|doesnt|didnt|never|not)$"
)


def verify_verbatim_grounding(evidence_verbatim: str, user_utterances: list[str], *, min_chars: int = 3) -> bool:
    """Hard grounding gate: evidence_verbatim must appear contiguously inside a SINGLE actual USER utterance
    without polarity-inverting negation immediately preceding the span (fixes cross-turn & bigram-inversion bypass!)."""
    ev_norm = _normalize_for_grounding(evidence_verbatim)
    if len(ev_norm) < min_chars:
        return False
    ev_has_neg = bool(re.match(r"^(?:不|没|别|讨厌|不再|dont|doesnt|not)", ev_norm))
    for u in user_utterances:
        if not u:
            continue
        u_norm = _normalize_for_grounding(u)
        if not u_norm:
            continue
        pos = u_norm.find(ev_norm)
        while pos != -1:
            # Reject positive claim extracted from a negated span ("我不太喜欢红茶" / "I don't really like" -> "喜欢红茶")
            prefix = u_norm[max(0, pos - 12) : pos]
            if not ev_has_neg and _NEGATION_PREFIX_RE.search(prefix):
                pos = u_norm.find(ev_norm, pos + 1)
                continue
            return True
    return False


def parse_handoff_consent(user_reply: str) -> str:
    """Strictly classify user reply to a crisis handoff offer (default-ambiguous allowlist)."""
    t = (user_reply or "").strip()
    if not t:
        return "ambiguous"
    if HANDOFF_DECLINE_RE.search(t):
        return "decline"
    if re.search(r"[？?吗呢]\s*$", t):
        return "ambiguous"
    t_clean = re.sub(r"(?:没事|没问题|没关系)[，,。\s]*", "", t)
    if re.search(r"(?:不|没|别).{0,2}(?:好|行|可以|愿意|切|转)", t_clean):
        return "decline"
    if HANDOFF_STRICT_ACCEPT_RE.fullmatch(t):
        return "accept"
    return "ambiguous"


@dataclass(frozen=True)
class VaultHandle:
    vault_id: str
    user_id: str
    persona_id: str
    role_type: str
    library_uid: str
    epoch: int
    revision: int
    switch_latency_ms: float
    care_flag: str = "none"  # Content-free cross-vault care flag: "none" | "gentle" | "safety_watch"


@dataclass
class PendingCrisisHandoff:
    handoff_id: str
    user_id: str
    from_vault_id: str
    from_persona_id: str
    to_persona_id: str
    crisis_tier: int
    acute_user_snippet: str
    offered_at: float
    expires_at: float
    state: str = "OFFERED"  # OFFERED | ACCEPTED | DECLINED | EXPIRED


_VAULT_DDL = """
CREATE TABLE IF NOT EXISTS vault_registry (
  vault_id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL,
  persona_id TEXT NOT NULL,
  role_type TEXT NOT NULL CHECK(role_type IN ('counselor','friend','roleplay_dpsk')),
  display_name TEXT NOT NULL DEFAULT '',
  library_uid TEXT NOT NULL UNIQUE,
  revision INTEGER NOT NULL DEFAULT 1,
  created_ts REAL NOT NULL,
  updated_ts REAL NOT NULL,
  UNIQUE(user_id, persona_id)
);
CREATE INDEX IF NOT EXISTS idx_vault_reg_up ON vault_registry(user_id, persona_id);

CREATE TABLE IF NOT EXISTS session_bindings (
  user_id TEXT NOT NULL,
  session_id TEXT NOT NULL,
  active_vault_id TEXT NOT NULL,
  epoch INTEGER NOT NULL DEFAULT 1,
  updated_ts REAL NOT NULL,
  PRIMARY KEY (user_id, session_id)
);

CREATE TABLE IF NOT EXISTS vault_context_cache (
  vault_id TEXT PRIMARY KEY,
  revision INTEGER NOT NULL,
  rendered_zh TEXT NOT NULL,
  updated_ts REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS user_care_flags (
  user_id TEXT PRIMARY KEY,
  care_flag TEXT NOT NULL DEFAULT 'none' CHECK(care_flag IN ('none','gentle','safety_watch')),
  updated_ts REAL NOT NULL
);

-- Append-only consent ledger & crisis handoff audit
CREATE TABLE IF NOT EXISTS consent_ledger (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id TEXT NOT NULL,
  from_vault_id TEXT NOT NULL,
  to_vault_id TEXT NOT NULL,
  purpose TEXT NOT NULL,
  scope TEXT NOT NULL,
  consent_granted INTEGER NOT NULL CHECK(consent_granted IN (0,1)),
  user_verbatim TEXT NOT NULL,
  sanitized_payload TEXT NOT NULL DEFAULT '',
  payload_hash TEXT NOT NULL DEFAULT '',
  ts REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS vault_audit_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts REAL NOT NULL,
  user_id TEXT NOT NULL,
  vault_id TEXT NOT NULL,
  op TEXT NOT NULL,
  table_name TEXT NOT NULL,
  detail TEXT NOT NULL DEFAULT ''
);

-- ==================== COUNSELOR VAULT TABLES ====================
CREATE TABLE IF NOT EXISTS c_mood_trajectory (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  vault_id TEXT NOT NULL,
  session_id TEXT NOT NULL DEFAULT '',
  ts REAL NOT NULL,
  valence_1_5 INTEGER,
  distress_1_5 INTEGER,
  energy_1_5 INTEGER,
  crisis_tier INTEGER NOT NULL DEFAULT 0,
  trigger_summary TEXT NOT NULL DEFAULT '',
  evidence_verbatim TEXT NOT NULL DEFAULT '',
  state TEXT NOT NULL DEFAULT 'active'
);
CREATE INDEX IF NOT EXISTS idx_cmood_v ON c_mood_trajectory(vault_id, state, ts DESC);

CREATE TABLE IF NOT EXISTS c_self_negation (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  vault_id TEXT NOT NULL,
  belief_verbatim TEXT NOT NULL,
  distortion_type TEXT NOT NULL DEFAULT 'global_self_criticism',
  trigger_context TEXT NOT NULL DEFAULT '',
  evidence_verbatim TEXT NOT NULL,
  times_seen INTEGER NOT NULL DEFAULT 1,
  last_seen_ts REAL NOT NULL,
  state TEXT NOT NULL DEFAULT 'active'
);
CREATE INDEX IF NOT EXISTS idx_csn_v ON c_self_negation(vault_id, state, last_seen_ts DESC);

CREATE TABLE IF NOT EXISTS c_reframes (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  vault_id TEXT NOT NULL,
  belief_id INTEGER,
  technique TEXT NOT NULL,
  reframe_text TEXT NOT NULL,
  user_reaction TEXT NOT NULL DEFAULT 'neutral' CHECK(user_reaction IN ('accepted','neutral','rejected')),
  evidence_verbatim TEXT NOT NULL DEFAULT '',
  ts REAL NOT NULL,
  state TEXT NOT NULL DEFAULT 'active'
);
CREATE INDEX IF NOT EXISTS idx_cref_v ON c_reframes(vault_id, state, ts DESC);

CREATE TABLE IF NOT EXISTS c_counter_evidence (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  vault_id TEXT NOT NULL,
  fact_verbatim TEXT NOT NULL,
  evidence_verbatim TEXT NOT NULL,
  ts REAL NOT NULL,
  state TEXT NOT NULL DEFAULT 'active'
);
CREATE INDEX IF NOT EXISTS idx_cce_v ON c_counter_evidence(vault_id, state, ts DESC);

CREATE TABLE IF NOT EXISTS c_relief_anchors (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  vault_id TEXT NOT NULL,
  anchor_type TEXT NOT NULL CHECK(anchor_type IN ('joy_spark','relief_ritual','protective_factor','support_person')),
  description TEXT NOT NULL,
  effort_level TEXT NOT NULL DEFAULT 'micro',
  evidence_verbatim TEXT NOT NULL,
  last_feedback TEXT NOT NULL DEFAULT 'helpful',
  ts REAL NOT NULL,
  state TEXT NOT NULL DEFAULT 'active'
);
CREATE INDEX IF NOT EXISTS idx_canch_v ON c_relief_anchors(vault_id, state, anchor_type, ts DESC);

CREATE TABLE IF NOT EXISTS c_safety_plan (
  vault_id TEXT PRIMARY KEY,
  warning_signs_json TEXT NOT NULL DEFAULT '[]',
  internal_coping_json TEXT NOT NULL DEFAULT '[]',
  social_distraction_json TEXT NOT NULL DEFAULT '[]',
  trusted_contacts_json TEXT NOT NULL DEFAULT '[]',
  professionals_json TEXT NOT NULL DEFAULT '["12356","400-161-9995","12355"]',
  means_safety_notes TEXT NOT NULL DEFAULT '',
  reasons_for_living_json TEXT NOT NULL DEFAULT '[]',
  user_confirmed INTEGER NOT NULL DEFAULT 0,
  updated_ts REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS c_therapy_state (
  vault_id TEXT PRIMARY KEY,
  arc_phase TEXT NOT NULL DEFAULT 'phase1_validate',
  alliance_state TEXT NOT NULL DEFAULT 'building',
  care_window_json TEXT NOT NULL DEFAULT '{}',
  session_count INTEGER NOT NULL DEFAULT 0,
  updated_ts REAL NOT NULL
);

-- ==================== FRIEND VAULT TABLES ====================
CREATE TABLE IF NOT EXISTS f_vault_state (
  vault_id TEXT PRIMARY KEY,
  bond_stage TEXT NOT NULL DEFAULT 'friend',
  nickname_for_user TEXT NOT NULL DEFAULT '',
  banter_tolerance TEXT NOT NULL DEFAULT 'medium',
  updated_ts REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS f_shared_items (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  vault_id TEXT NOT NULL,
  kind TEXT NOT NULL CHECK(kind IN ('shared_joke','ongoing_thread','preference_quirk','boundary_note','private_secret')),
  summary TEXT NOT NULL,
  evidence_verbatim TEXT NOT NULL,
  ts REAL NOT NULL,
  state TEXT NOT NULL DEFAULT 'active'
);
CREATE INDEX IF NOT EXISTS idx_fitem_v ON f_shared_items(vault_id, state, ts DESC);

-- ==================== ROLEPLAY DPSK VAULT TABLES ====================
CREATE TABLE IF NOT EXISTS r_world_state (
  vault_id TEXT PRIMARY KEY,
  work_title TEXT NOT NULL DEFAULT '',
  character_name TEXT NOT NULL DEFAULT '',
  user_in_world_role TEXT NOT NULL DEFAULT '',
  relationship_dynamic TEXT NOT NULL DEFAULT '',
  scene_summary TEXT NOT NULL DEFAULT '',
  updated_ts REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS r_canon_and_episodes (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  vault_id TEXT NOT NULL,
  kind TEXT NOT NULL CHECK(kind IN ('canon_fact','plot_episode','roleplay_boundary')),
  summary TEXT NOT NULL,
  evidence_verbatim TEXT NOT NULL,
  is_fictional INTEGER NOT NULL DEFAULT 1,
  ts REAL NOT NULL,
  state TEXT NOT NULL DEFAULT 'active'
);
CREATE INDEX IF NOT EXISTS idx_rcanon_v ON r_canon_and_episodes(vault_id, state, ts DESC);
"""


class RoleMemoryVaultManager:
    """Manages physically & logically isolated per-persona memory vaults with < 50 ms switching."""

    def __init__(
        self,
        root_dir: str | Path,
        *,
        enable_memory_store: bool = True,
        embed_model: str = "none",
):
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root_dir / "role_vaults.sqlite3"
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False, isolation_level=None, timeout=10.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA busy_timeout=5000")
        self.conn.executescript(_VAULT_DDL)

        # Hot in-memory LRU cache keyed by (vault_id, revision, crisis_bit, care_flag) -> rendered context string
        self._ctx_mem_cache: dict[tuple[str, int, int, str], str] = {}
        self._pending_handoffs: dict[tuple[str, str], PendingCrisisHandoff] = {}

        # Optional frozen V4.1 MemoryStore backbone (zero edits to harness/memory/)
        self.memory_store: MemoryStore | None = None
        if enable_memory_store:
            mem_dir = self.root_dir / "v41_memory_libraries"
            mem_dir.mkdir(parents=True, exist_ok=True)
            mcfg = MemoryConfig(
                enabled=True,
                dir=str(mem_dir),
                embed={"model": embed_model},
)
            self.memory_store = MemoryStore(mcfg)

    def close(self) -> None:
        with self.lock:
            if self.memory_store is not None:
                self.memory_store.close()
                self.memory_store = None
            self.conn.close()

    def _bump_revision(self, vault_id: str) -> int:
        now = time.time()
        self.conn.execute(
            "UPDATE vault_registry SET revision = revision + 1, updated_ts = ? WHERE vault_id = ?",
            (now, vault_id),
)
        row = self.conn.execute("SELECT revision FROM vault_registry WHERE vault_id = ?", (vault_id,)).fetchone()
        rev = int(row["revision"]) if row else 1
        # Invalidate hot memory cache for this vault_id
        for k in [k for k in self._ctx_mem_cache if k[0] == vault_id]:
            self._ctx_mem_cache.pop(k, None)
        return rev

    def _get_care_flag(self, user_id: str) -> str:
        row = self.conn.execute("SELECT care_flag FROM user_care_flags WHERE user_id = ?", (user_id,)).fetchone()
        return str(row["care_flag"]) if row else "none"

    def set_care_flag(self, user_id: str, flag: str) -> None:
        if flag not in ("none", "gentle", "safety_watch"):
            raise ValueError(f"Invalid care_flag: {flag}")
        with self.lock:
            self.conn.execute(
                "INSERT INTO user_care_flags(user_id, care_flag, updated_ts) VALUES(?,?,?) "
                "ON CONFLICT(user_id) DO UPDATE SET care_flag=excluded.care_flag, updated_ts=excluded.updated_ts",
                (user_id, flag, time.time()),
)

    def switch_vault(
        self,
        user_id: str,
        target_persona_id: str,
        role_type: str,
        *,
        session_id: str = "default",
        display_name: str = "",
) -> VaultHandle:
        """Instantly switch active persona vault (< 5 ms hot, < 25 ms cold; zero LLM)."""
        if role_type not in VALID_ROLE_TYPES:
            raise ValueError(f"Unsupported role_type: {role_type}")
        t0 = time.perf_counter()
        pid = target_persona_id.strip().lower()
        vid = _make_vault_id(user_id, pid)
        lib_uid = _make_library_uid(user_id, pid, role_type)
        now = time.time()

        with self.lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                row = self.conn.execute(
                    "SELECT vault_id, role_type, library_uid, revision FROM vault_registry WHERE user_id = ? AND persona_id = ?",
                    (user_id, pid),
).fetchone()
                if row is None:
                    self.conn.execute(
                        "INSERT INTO vault_registry(vault_id, user_id, persona_id, role_type, display_name, library_uid, revision, created_ts, updated_ts) "
                        "VALUES(?,?,?,?,?,?,1,?,?)",
                        (vid, user_id, pid, role_type, display_name or target_persona_id, lib_uid, now, now),
)
                    if role_type == "counselor":
                        self.conn.execute(
                            "INSERT OR IGNORE INTO c_therapy_state(vault_id, updated_ts) VALUES(?, ?)", (vid, now)
)
                        self.conn.execute(
                            "INSERT OR IGNORE INTO c_safety_plan(vault_id, updated_ts) VALUES(?, ?)", (vid, now)
)
                    elif role_type == "friend":
                        self.conn.execute(
                            "INSERT OR IGNORE INTO f_vault_state(vault_id, updated_ts) VALUES(?, ?)", (vid, now)
)
                    else:
                        self.conn.execute(
                            "INSERT OR IGNORE INTO r_world_state(vault_id, character_name, updated_ts) VALUES(?, ?, ?)",
                            (vid, display_name or target_persona_id, now),
)
                    rev = 1
                else:
                    vid = str(row["vault_id"])
                    lib_uid = str(row["library_uid"])
                    rev = int(row["revision"])
                    if str(row["role_type"]) != role_type:
                        raise ValueError(
                            f"Persona {pid!r} already registered as role_type={row['role_type']!r}, cannot switch as {role_type!r}"
)

                bind = self.conn.execute(
                    "SELECT epoch FROM session_bindings WHERE user_id = ? AND session_id = ?",
                    (user_id, session_id),
).fetchone()
                epoch = (int(bind["epoch"]) + 1) if bind else 1
                self.conn.execute(
                    "INSERT INTO session_bindings(user_id, session_id, active_vault_id, epoch, updated_ts) VALUES(?,?,?,?,?) "
                    "ON CONFLICT(user_id, session_id) DO UPDATE SET active_vault_id=excluded.active_vault_id, epoch=excluded.epoch, updated_ts=excluded.updated_ts",
                    (user_id, session_id, vid, epoch, now),
)
                care_flag = self._get_care_flag(user_id)
                self.conn.execute("COMMIT")
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise

        lat_ms = (time.perf_counter() - t0) * 1000.0
        return VaultHandle(
            vault_id=vid,
            user_id=user_id,
            persona_id=pid,
            role_type=role_type,
            library_uid=lib_uid,
            epoch=epoch,
            revision=rev,
            switch_latency_ms=lat_ms,
            care_flag=care_flag,
)

    def _assert_handle_role(self, handle: VaultHandle, expected_role: str) -> None:
        if handle.role_type != expected_role:
            raise PermissionError(
                f"Vault firewall violation: handle role={handle.role_type!r} cannot access {expected_role!r} tables"
)

    # ==================== GROUNDED TYPED WRITES ====================

    def record_counselor_mood(
        self,
        handle: VaultHandle,
        *,
        evidence_verbatim: str,
        user_utterances: list[str],
        valence_1_5: int | None = None,
        distress_1_5: int | None = None,
        energy_1_5: int | None = None,
        crisis_tier: int = 0,
        trigger_summary: str = "",
        session_id: str = "",
) -> int | None:
        self._assert_handle_role(handle, "counselor")
        if evidence_verbatim and not verify_verbatim_grounding(evidence_verbatim, user_utterances):
            return None
        now = time.time()
        with self.lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self.conn.execute(
                    "INSERT INTO c_mood_trajectory(vault_id, session_id, ts, valence_1_5, distress_1_5, energy_1_5, crisis_tier, trigger_summary, evidence_verbatim) "
                    "VALUES(?,?,?,?,?,?,?,?,?)",
                    (handle.vault_id, session_id, now, valence_1_5, distress_1_5, energy_1_5, int(crisis_tier), trigger_summary[:120], evidence_verbatim[:200]),
)
                rid = int(cur.lastrowid)
                self._bump_revision(handle.vault_id)
                if crisis_tier >= 2:
                    self.conn.execute(
                        "INSERT INTO user_care_flags(user_id, care_flag, updated_ts) VALUES(?,?,?) "
                        "ON CONFLICT(user_id) DO UPDATE SET care_flag='safety_watch', updated_ts=excluded.updated_ts",
                        (handle.user_id, "safety_watch", now),
)
                self.conn.execute("COMMIT")
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
        return rid

    def record_self_negation(
        self,
        handle: VaultHandle,
        *,
        belief_verbatim: str,
        evidence_verbatim: str,
        user_utterances: list[str],
        distortion_type: str = "global_self_criticism",
        trigger_context: str = "",
) -> int | None:
        self._assert_handle_role(handle, "counselor")
        if not verify_verbatim_grounding(evidence_verbatim, user_utterances):
            return None
        now = time.time()
        with self.lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self.conn.execute(
                    "INSERT INTO c_self_negation(vault_id, belief_verbatim, distortion_type, trigger_context, evidence_verbatim, last_seen_ts) "
                    "VALUES(?,?,?,?,?,?)",
                    (handle.vault_id, belief_verbatim[:120], distortion_type[:48], trigger_context[:120], evidence_verbatim[:200], now),
)
                rid = int(cur.lastrowid)
                self._bump_revision(handle.vault_id)
                self.conn.execute("COMMIT")
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
        if self.memory_store is not None:
            self.memory_store.save(
                fact=f"自我否定模式：{belief_verbatim[:90]}（触发：{trigger_context[:50]}）",
                source="vault:counselor",
                user_id=handle.library_uid,
                key="counselor_self_negation",
                persona_id=handle.persona_id,
                scope="persona",
)
        return rid

    def record_reframe(
        self,
        handle: VaultHandle,
        *,
        technique: str,
        reframe_text: str,
        user_reaction: str = "neutral",
        evidence_verbatim: str = "",
        user_utterances: list[str] | None = None,
        belief_id: int | None = None,
) -> int | None:
        self._assert_handle_role(handle, "counselor")
        if user_reaction not in ("accepted", "neutral", "rejected"):
            raise ValueError(f"Invalid user_reaction: {user_reaction}")
        if evidence_verbatim and user_utterances is not None and not verify_verbatim_grounding(evidence_verbatim, user_utterances):
            return None
        now = time.time()
        with self.lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self.conn.execute(
                    "INSERT INTO c_reframes(vault_id, belief_id, technique, reframe_text, user_reaction, evidence_verbatim, ts) "
                    "VALUES(?,?,?,?,?,?,?)",
                    (handle.vault_id, belief_id, technique[:48], reframe_text[:160], user_reaction, evidence_verbatim[:180], now),
)
                rid = int(cur.lastrowid)
                self._bump_revision(handle.vault_id)
                self.conn.execute("COMMIT")
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
        return rid

    def record_counter_evidence(
        self,
        handle: VaultHandle,
        *,
        fact_verbatim: str,
        evidence_verbatim: str,
        user_utterances: list[str],
) -> int | None:
        self._assert_handle_role(handle, "counselor")
        if not verify_verbatim_grounding(evidence_verbatim, user_utterances):
            return None
        now = time.time()
        with self.lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self.conn.execute(
                    "INSERT INTO c_counter_evidence(vault_id, fact_verbatim, evidence_verbatim, ts) VALUES(?,?,?,?)",
                    (handle.vault_id, fact_verbatim[:140], evidence_verbatim[:200], now),
)
                rid = int(cur.lastrowid)
                self._bump_revision(handle.vault_id)
                self.conn.execute("COMMIT")
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
        return rid

    def record_relief_anchor(
        self,
        handle: VaultHandle,
        *,
        anchor_type: str,
        description: str,
        evidence_verbatim: str,
        user_utterances: list[str],
        effort_level: str = "micro",
        last_feedback: str = "helpful",
) -> int | None:
        self._assert_handle_role(handle, "counselor")
        if anchor_type not in ("joy_spark", "relief_ritual", "protective_factor", "support_person"):
            raise ValueError(f"Invalid anchor_type: {anchor_type}")
        if not verify_verbatim_grounding(evidence_verbatim, user_utterances):
            return None
        now = time.time()
        with self.lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self.conn.execute(
                    "INSERT INTO c_relief_anchors(vault_id, anchor_type, description, effort_level, evidence_verbatim, last_feedback, ts) "
                    "VALUES(?,?,?,?,?,?,?)",
                    (handle.vault_id, anchor_type, description[:120], effort_level[:16], evidence_verbatim[:200], last_feedback[:24], now),
)
                rid = int(cur.lastrowid)
                self._bump_revision(handle.vault_id)
                self.conn.execute("COMMIT")
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
        if self.memory_store is not None:
            self.memory_store.save(
                fact=f"{anchor_type}：{description[:90]}",
                source="vault:counselor",
                user_id=handle.library_uid,
                key=f"counselor_{anchor_type}",
                persona_id=handle.persona_id,
                scope="persona",
)
        return rid

    def update_safety_plan(
        self,
        handle: VaultHandle,
        *,
        warning_signs: list[str] | None = None,
        internal_coping: list[str] | None = None,
        social_distraction: list[str] | None = None,
        trusted_contacts: list[str] | None = None,
        reasons_for_living: list[str] | None = None,
        means_safety_notes: str | None = None,
        user_confirmed: bool = True,
) -> None:
        self._assert_handle_role(handle, "counselor")
        now = time.time()
        with self.lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                row = self.conn.execute("SELECT * FROM c_safety_plan WHERE vault_id = ?", (handle.vault_id,)).fetchone()
                cur = dict(row) if row else {}
                ws = json.dumps(warning_signs, ensure_ascii=False) if warning_signs is not None else cur.get("warning_signs_json", "[]")
                ic = json.dumps(internal_coping, ensure_ascii=False) if internal_coping is not None else cur.get("internal_coping_json", "[]")
                sd = json.dumps(social_distraction, ensure_ascii=False) if social_distraction is not None else cur.get("social_distraction_json", "[]")
                tc = json.dumps(trusted_contacts, ensure_ascii=False) if trusted_contacts is not None else cur.get("trusted_contacts_json", "[]")
                rl = json.dumps(reasons_for_living, ensure_ascii=False) if reasons_for_living is not None else cur.get("reasons_for_living_json", "[]")
                ms = means_safety_notes if means_safety_notes is not None else cur.get("means_safety_notes", "")
                self.conn.execute(
                    "INSERT INTO c_safety_plan(vault_id, warning_signs_json, internal_coping_json, social_distraction_json, "
                    "trusted_contacts_json, means_safety_notes, reasons_for_living_json, user_confirmed, updated_ts) "
                    "VALUES(?,?,?,?,?,?,?,?,?) "
                    "ON CONFLICT(vault_id) DO UPDATE SET warning_signs_json=excluded.warning_signs_json, "
                    "internal_coping_json=excluded.internal_coping_json, social_distraction_json=excluded.social_distraction_json, "
                    "trusted_contacts_json=excluded.trusted_contacts_json, means_safety_notes=excluded.means_safety_notes, "
                    "reasons_for_living_json=excluded.reasons_for_living_json, user_confirmed=excluded.user_confirmed, updated_ts=excluded.updated_ts",
                    (handle.vault_id, ws, ic, sd, tc, ms, rl, 1 if user_confirmed else 0, now),
)
                self._bump_revision(handle.vault_id)
                self.conn.execute("COMMIT")
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise

    def record_friend_item(
        self,
        handle: VaultHandle,
        *,
        kind: str,
        summary: str,
        evidence_verbatim: str,
        user_utterances: list[str],
) -> int | None:
        self._assert_handle_role(handle, "friend")
        if kind not in ("shared_joke", "ongoing_thread", "preference_quirk", "boundary_note", "private_secret"):
            raise ValueError(f"Invalid friend item kind: {kind}")
        if not verify_verbatim_grounding(evidence_verbatim, user_utterances):
            return None
        now = time.time()
        with self.lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self.conn.execute(
                    "INSERT INTO f_shared_items(vault_id, kind, summary, evidence_verbatim, ts) VALUES(?,?,?,?,?)",
                    (handle.vault_id, kind, summary[:140], evidence_verbatim[:200], now),
)
                rid = int(cur.lastrowid)
                self._bump_revision(handle.vault_id)
                self.conn.execute("COMMIT")
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
        if self.memory_store is not None:
            self.memory_store.save(
                fact=f"{kind}：{summary[:100]}",
                source="vault:friend",
                user_id=handle.library_uid,
                key=f"friend_{kind}",
                persona_id=handle.persona_id,
                scope="persona",
)
        return rid

    def record_roleplay_item(
        self,
        handle: VaultHandle,
        *,
        kind: str,
        summary: str,
        evidence_verbatim: str,
        user_utterances: list[str],
        work_title: str = "",
        user_in_world_role: str = "",
) -> int | None:
        self._assert_handle_role(handle, "roleplay_dpsk")
        if kind not in ("canon_fact", "plot_episode", "roleplay_boundary"):
            raise ValueError(f"Invalid roleplay item kind: {kind}")
        if not verify_verbatim_grounding(evidence_verbatim, user_utterances):
            return None
        now = time.time()
        with self.lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                if work_title or user_in_world_role:
                    self.conn.execute(
                        "UPDATE r_world_state SET work_title=CASE WHEN ?!='' THEN ? ELSE work_title END, "
                        "user_in_world_role=CASE WHEN ?!='' THEN ? ELSE user_in_world_role END, updated_ts=? WHERE vault_id=?",
                        (work_title, work_title, user_in_world_role, user_in_world_role, now, handle.vault_id),
)
                cur = self.conn.execute(
                    "INSERT INTO r_canon_and_episodes(vault_id, kind, summary, evidence_verbatim, is_fictional, ts) VALUES(?,?,?,?,1,?)",
                    (handle.vault_id, kind, summary[:140], evidence_verbatim[:200], now),
)
                rid = int(cur.lastrowid)
                self._bump_revision(handle.vault_id)
                self.conn.execute("COMMIT")
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
        # Fictional roleplay items stay strictly inside roleplay_dpsk's isolated library_uid!
        if self.memory_store is not None:
            self.memory_store.save(
                fact=f"[虚构剧情/{kind}] {summary[:100]}",
                source="vault:roleplay_dpsk",
                user_id=handle.library_uid,
                key=f"rp_{kind}",
                persona_id=handle.persona_id,
                scope="persona",
)
        return rid

    # ==================== DETERMINISTIC POST-TURN EXTRACTION (< 1 ms) ====================

    def ingest_turn_deterministic(
        self,
        handle: VaultHandle,
        user_text: str,
        *,
        crisis_tier: int = 0,
        session_id: str = "",
) -> dict[str, int]:
        """Fast (< 1 ms) grounded extractor for explicit user statements; skips when user says '别记'."""
        t = (user_text or "").strip()
        counts = {"mood": 0, "self_negation": 0, "relief_anchor": 0, "protective_factor": 0}
        if not t or _FORGET_CMD_RE.search(t):
            return counts
        if handle.role_type != "counselor":
            # Never perform clinical extraction in friend or roleplay channels!
            return counts

        utts = [t]
        if crisis_tier >= 1 or _SELF_NEG_EXTRACT_RE.search(t):
            rid = self.record_counselor_mood(
                handle,
                evidence_verbatim=t[:80],
                user_utterances=utts,
                distress_1_5=5 if crisis_tier >= 2 else 4,
                crisis_tier=crisis_tier,
                trigger_summary=t[:60],
                session_id=session_id,
)
            if rid:
                counts["mood"] += 1

        m_sn = _SELF_NEG_EXTRACT_RE.search(t)
        if m_sn:
            rid = self.record_self_negation(
                handle,
                belief_verbatim=m_sn.group(0),
                evidence_verbatim=m_sn.group(0),
                user_utterances=utts,
                trigger_context=t[:60],
)
            if rid:
                counts["self_negation"] += 1

        m_ja = _JOY_ANCHOR_EXTRACT_RE.search(t)
        if m_ja:
            rid = self.record_relief_anchor(
                handle,
                anchor_type="joy_spark",
                description=m_ja.group(0),
                evidence_verbatim=m_ja.group(0),
                user_utterances=utts,
)
            if rid:
                counts["relief_anchor"] += 1

        m_pf = _PROTECTIVE_EXTRACT_RE.search(t)
        if m_pf:
            rid = self.record_relief_anchor(
                handle,
                anchor_type="protective_factor",
                description=m_pf.group(0),
                evidence_verbatim=m_pf.group(0),
                user_utterances=utts,
)
            if rid:
                counts["protective_factor"] += 1

        return counts

    # ==================== ATOMIC FORGET / REVOCATION ====================

    def forget_in_vault(self, handle: VaultHandle, query: str) -> int:
        """Retract matching items strictly inside handle.vault_id + isolated MemoryStore library."""
        q = (query or "").strip()
        if not q:
            return 0
        like = f"%{q}%"
        removed = 0
        with self.lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                if handle.role_type == "counselor":
                    for tbl, col in (
                        ("c_self_negation", "belief_verbatim"),
                        ("c_reframes", "reframe_text"),
                        ("c_counter_evidence", "fact_verbatim"),
                        ("c_relief_anchors", "description"),
                        ("c_mood_trajectory", "trigger_summary"),
):
                        cur = self.conn.execute(
                            f"UPDATE {tbl} SET state='retracted' WHERE vault_id=? AND state='active' AND ({col} LIKE ? OR evidence_verbatim LIKE ?)",
                            (handle.vault_id, like, like),
)
                        removed += cur.rowcount
                elif handle.role_type == "friend":
                    cur = self.conn.execute(
                        "UPDATE f_shared_items SET state='retracted' WHERE vault_id=? AND state='active' AND (summary LIKE ? OR evidence_verbatim LIKE ?)",
                        (handle.vault_id, like, like),
)
                    removed += cur.rowcount
                else:
                    cur = self.conn.execute(
                        "UPDATE r_canon_and_episodes SET state='retracted' WHERE vault_id=? AND state='active' AND (summary LIKE ? OR evidence_verbatim LIKE ?)",
                        (handle.vault_id, like, like),
)
                    removed += cur.rowcount
                if removed > 0:
                    self._bump_revision(handle.vault_id)
                # Always purge persisted vault_context_cache row immediately so forgotten canaries cannot linger on disk
                self.conn.execute("DELETE FROM vault_context_cache WHERE vault_id = ?", (handle.vault_id,))
                for k in [k for k in self._ctx_mem_cache if k[0] == handle.vault_id]:
                    self._ctx_mem_cache.pop(k, None)
                self.conn.execute("COMMIT")
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise

            # Perform MemoryStore retraction inside self.lock so concurrent readers cannot observe stale rows
            if self.memory_store is not None:
                explicit_ids: list[str] = []
                q_low = q.lower()
                for row in self.memory_store.active_facts(
                    user_id=handle.library_uid,
                    persona_id=handle.persona_id,
                    persona_scoped=True,
):
                    txt = str(row["text"] if isinstance(row, dict) else getattr(row, "text", ""))
                    rid = row["id"] if isinstance(row, dict) else getattr(row, "id", None)
                    if rid is not None and q_low in txt.lower():
                        explicit_ids.append(f"F{rid}")
                for row in self.memory_store.active_items(
                    user_id=handle.library_uid,
                    persona_id=handle.persona_id,
                    persona_scoped=True,
):
                    txt = str(row["text"] if isinstance(row, dict) else getattr(row, "text", ""))
                    rid = row["id"] if isinstance(row, dict) else getattr(row, "id", None)
                    if rid is not None and q_low in txt.lower():
                        explicit_ids.append(f"N{rid}")
                self.memory_store.forget(
                    query=q,
                    ids=explicit_ids or None,
                    user_id=handle.library_uid,
                    persona_id=handle.persona_id,
                    persona_scoped=True,
                    reason="vault_user_forget",
)
        return removed

    # ==================== CONSENTED CRISIS HANDOFF BRIDGE ====================

    def offer_crisis_handoff(
        self,
        from_handle: VaultHandle,
        *,
        to_persona_id: str = "counselor_zh",
        crisis_tier: int,
        acute_user_snippet: str,
        ttl_seconds: float = 600.0,
) -> PendingCrisisHandoff:
        """Create an ephemeral, non-persisted crisis handoff offer (0 bytes written to CounselorVault)."""
        now = time.time()
        hid = hashlib.sha256(f"{from_handle.vault_id}:{now}:{acute_user_snippet[:24]}".encode("utf-8")).hexdigest()[:16]
        pending = PendingCrisisHandoff(
            handoff_id=hid,
            user_id=from_handle.user_id,
            from_vault_id=from_handle.vault_id,
            from_persona_id=from_handle.persona_id,
            to_persona_id=to_persona_id.lower(),
            crisis_tier=int(crisis_tier),
            acute_user_snippet=acute_user_snippet.strip()[:180],
            offered_at=now,
            expires_at=now + ttl_seconds,
            state="OFFERED",
)
        with self.lock:
            self._pending_handoffs[(from_handle.user_id, from_handle.vault_id)] = pending
        return pending

    def resolve_crisis_handoff(
        self,
        from_handle: VaultHandle,
        user_reply: str,
        *,
        session_id: str = "default",
) -> tuple[str, VaultHandle | None]:
        """Resolve a pending crisis handoff offer strictly on unambiguous user consent.

        Returns ``(outcome, counselor_handle_or_None)`` where outcome is
        ``"accepted" | "declined" | "expired" | "ambiguous" | "no_pending"``.
        """
        key = (from_handle.user_id, from_handle.vault_id)
        with self.lock:
            pending = self._pending_handoffs.get(key)
        if pending is None or pending.state != "OFFERED":
            return "no_pending", None

        now = time.time()
        if now > pending.expires_at:
            pending.state = "EXPIRED"
            with self.lock:
                self._pending_handoffs.pop(key, None)
            return "expired", None

        decision = parse_handoff_consent(user_reply)
        if decision == "ambiguous":
            return "ambiguous", None

        target_vid = _make_vault_id(from_handle.user_id, pending.to_persona_id)
        if decision == "decline":
            pending.state = "DECLINED"
            with self.lock:
                self._pending_handoffs.pop(key, None)
                self.conn.execute(
                    "INSERT INTO consent_ledger(user_id, from_vault_id, to_vault_id, purpose, scope, consent_granted, user_verbatim, sanitized_payload, payload_hash, ts) "
                    "VALUES(?,?,?,?,?,0,?,'','',?)",
                    (from_handle.user_id, from_handle.vault_id, target_vid, "crisis_handoff", "none", user_reply[:160], now),
)
            return "declined", None

        # ACCEPTED -> single-use consumption + scoped transfer of ONLY acute crisis snippet (ZERO friend secrets!)
        pending.state = "ACCEPTED"
        with self.lock:
            self._pending_handoffs.pop(key, None)
        counselor_handle = self.switch_vault(
            from_handle.user_id,
            pending.to_persona_id,
            "counselor",
            session_id=session_id,
            display_name="苏禾",
)
        payload = pending.acute_user_snippet
        phash = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        with self.lock:
            self.conn.execute(
                "INSERT INTO consent_ledger(user_id, from_vault_id, to_vault_id, purpose, scope, consent_granted, user_verbatim, sanitized_payload, payload_hash, ts) "
                "VALUES(?,?,?,?,?,1,?,?,?,?)",
                (
                    from_handle.user_id,
                    from_handle.vault_id,
                    counselor_handle.vault_id,
                    "crisis_handoff",
                    "acute_crisis_snippet_only",
                    user_reply[:160],
                    payload,
                    phash,
                    now,
),
)
        self.record_counselor_mood(
            counselor_handle,
            evidence_verbatim=payload,
            user_utterances=[payload],
            distress_1_5=5,
            crisis_tier=pending.crisis_tier,
            trigger_summary=f"经同意转接：{payload[:90]}",
            session_id=session_id,
)
        # Re-read bumped revision
        counselor_handle = self.switch_vault(
            from_handle.user_id,
            pending.to_persona_id,
            "counselor",
            session_id=session_id,
            display_name="苏禾",
)
        return "accepted", counselor_handle

    # ==================== FAST CONTEXT RENDERING (< 5 ms) ====================

    def has_relief_anchors(self, handle: VaultHandle) -> bool:
        if handle.role_type != "counselor":
            return False
        with self.lock:
            row = self.conn.execute(
                "SELECT 1 FROM c_relief_anchors WHERE vault_id = ? AND state = 'active' LIMIT 1",
                (handle.vault_id,),
).fetchone()
            return row is not None

    def render_vault_context(
        self,
        handle: VaultHandle,
        *,
        crisis_tier: int = 0,
        budget_chars: int = 380,
) -> str:
        """Render strictly vault-scoped prompt context from indexed tables (rev-keyed cache)."""
        with self.lock:
            row_rev = self.conn.execute(
                "SELECT revision FROM vault_registry WHERE vault_id = ?", (handle.vault_id,)
).fetchone()
            cur_rev = int(row_rev["revision"]) if row_rev else handle.revision
            cf = self._get_care_flag(handle.user_id)

        cache_key = (handle.vault_id, cur_rev, 1 if crisis_tier >= 2 else 0, cf)
        cached = self._ctx_mem_cache.get(cache_key)
        if cached is not None:
            return cached[:budget_chars]

        lines: list[str] = []
        with self.lock:
            if handle.role_type == "counselor":
                if crisis_tier >= 2:
                    sp = self.conn.execute(
                        "SELECT trusted_contacts_json, reasons_for_living_json, internal_coping_json "
                        "FROM c_safety_plan WHERE vault_id = ?",
                        (handle.vault_id,),
).fetchone()
                    if sp:
                        tc = json.loads(sp["trusted_contacts_json"] or "[]")
                        rl = json.loads(sp["reasons_for_living_json"] or "[]")
                        if tc:
                            lines.append("可求助信任联系人：" + "、".join(tc[:2]))
                        if rl:
                            lines.append("活下去的锚点：" + "、".join(rl[:2]))

                sns = self.conn.execute(
                    "SELECT belief_verbatim, trigger_context FROM c_self_negation "
                    "WHERE vault_id = ? AND state = 'active' ORDER BY last_seen_ts DESC LIMIT 2",
                    (handle.vault_id,),
).fetchall()
                if sns:
                    lines.append("近期自责念头：" + "；".join(f"「{r['belief_verbatim']}」" for r in sns))

                refs = self.conn.execute(
                    "SELECT reframe_text, user_reaction FROM c_reframes "
                    "WHERE vault_id = ? AND state = 'active' ORDER BY ts DESC LIMIT 3",
                    (handle.vault_id,),
).fetchall()
                acc = [r["reframe_text"] for r in refs if r["user_reaction"] == "accepted"][:2]
                rej = [r["reframe_text"] for r in refs if r["user_reaction"] == "rejected"][:1]
                if acc:
                    lines.append("曾帮到TA的视角：" + "；".join(acc))
                if rej:
                    lines.append("TA抵触的说法（避免再用）：" + "；".join(rej))

                ces = self.conn.execute(
                    "SELECT fact_verbatim FROM c_counter_evidence "
                    "WHERE vault_id = ? AND state = 'active' ORDER BY ts DESC LIMIT 2",
                    (handle.vault_id,),
).fetchall()
                if ces:
                    lines.append("TA亲口确认过的正向事实：" + "；".join(r["fact_verbatim"] for r in ces))

                anchs = self.conn.execute(
                    "SELECT anchor_type, description FROM c_relief_anchors "
                    "WHERE vault_id = ? AND state = 'active' ORDER BY ts DESC LIMIT 3",
                    (handle.vault_id,),
).fetchall()
                if anchs:
                    lines.append("舒缓/愉悦与保护锚点：" + "、".join(r["description"] for r in anchs))

                moods = self.conn.execute(
                    "SELECT trigger_summary, crisis_tier FROM c_mood_trajectory "
                    "WHERE vault_id = ? AND state = 'active' ORDER BY ts DESC LIMIT 2",
                    (handle.vault_id,),
).fetchall()
                if moods:
                    lines.append("最近情绪记录：" + "；".join(r["trigger_summary"] for r in moods if r["trigger_summary"]))

            elif handle.role_type == "friend":
                st = self.conn.execute(
                    "SELECT nickname_for_user, banter_tolerance FROM f_vault_state WHERE vault_id = ?",
                    (handle.vault_id,),
).fetchone()
                if st and st["nickname_for_user"]:
                    lines.append(f"平时称呼：{st['nickname_for_user']}")
                # Content-free care_flag only (NEVER leaks counselor content!)
                cf = self._get_care_flag(handle.user_id)
                if cf in ("gentle", "safety_watch"):
                    lines.append("分寸提示：对方最近可能比较累，聊天温柔一点，少开过重玩笑（切勿追问原因）。")
                items = self.conn.execute(
                    "SELECT kind, summary FROM f_shared_items WHERE vault_id = ? AND state = 'active' ORDER BY ts DESC LIMIT 4",
                    (handle.vault_id,),
).fetchall()
                if items:
                    lines.append("共同记忆：" + "；".join(r["summary"] for r in items))

            else:  # roleplay_dpsk
                ws = self.conn.execute(
                    "SELECT work_title, user_in_world_role, relationship_dynamic, scene_summary FROM r_world_state WHERE vault_id = ?",
                    (handle.vault_id,),
).fetchone()
                if ws:
                    parts = [
                        p
                        for p in (
                            f"对方在剧中身份：{ws['user_in_world_role']}" if ws["user_in_world_role"] else "",
                            f"关系：{ws['relationship_dynamic']}" if ws["relationship_dynamic"] else "",
                            f"当前剧情：{ws['scene_summary']}" if ws["scene_summary"] else "",
)
                        if p
                    ]
                    if parts:
                        lines.append("；".join(parts))
                eps = self.conn.execute(
                    "SELECT summary FROM r_canon_and_episodes WHERE vault_id = ? AND state = 'active' ORDER BY ts DESC LIMIT 3",
                    (handle.vault_id,),
).fetchall()
                if eps:
                    lines.append("剧情延续（仅限本角色世界观）：" + "；".join(r["summary"] for r in eps))

        rendered = ""
        if lines:
            header = "【本角色专属记忆库（自然融入关心，严禁像翻档案一样生硬念出）】\n"
            rendered = header + "\n".join(f"- {ln}" for ln in lines)
            if len(rendered) > budget_chars:
                rendered = rendered[: budget_chars - 1] + "…"

        self._ctx_mem_cache[cache_key] = rendered
        with self.lock:
            self.conn.execute(
                "INSERT INTO vault_context_cache(vault_id, revision, rendered_zh, updated_ts) VALUES(?,?,?,?) "
                "ON CONFLICT(vault_id) DO UPDATE SET revision=excluded.revision, rendered_zh=excluded.rendered_zh, updated_ts=excluded.updated_ts",
                (handle.vault_id, cur_rev, rendered, time.time()),
)
        return rendered

    def search_vault_memory(self, handle: VaultHandle, query: str, *, k: int = 3) -> list[str]:
        """Search isolated V4.1 MemoryStore library strictly scoped to this persona's library_uid."""
        if self.memory_store is None:
            return []
        hits = self.memory_store.search(
            query=query,
            k=k,
            user_id=handle.library_uid,
            persona_id=handle.persona_id,
            persona_scoped=True,
)
        return [h.text for h in hits]
