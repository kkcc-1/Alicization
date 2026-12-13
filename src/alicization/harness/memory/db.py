"""One SQLite library per user id: schema, migrations and the low-level row operations.

Tables (schema version 1):

  sessions    id, started_ts, ended_ts, language, consolidated_turn_id (watermark), status, meta
  turns       working log: every transcribed user turn and every played assistant turn (role user | assistant)
  facts       long-term profile facts about the user: key, text, state (active | superseded | retracted),
              speaker (who said it: user | user-explicit), source, session_id, evidence (turn ids), superseded_by
  near_items  near-term items: text, status (upcoming | ongoing), event_date, expires, state
              (active | done | superseded | retracted), same provenance columns as facts
  episodes    one summary per session: session_id, date, text, state (active | retracted; column added in place)
  docs        the retrieval view of all of the above: kind (fact | near | episode | turn), ref_id, active,
              date range d0..d1 (for time boosts), display text, speaker, embedding (float32 blob + model id)
  docs_fts    FTS5 over docs (rowid = docs.id), column ``terms`` = keyword terms (text.index_text)

Access: one connection per library opened with ``check_same_thread=False``, WAL journal, and a re-entrant
lock around every statement group, so the sessions of one server process (asyncio tasks, the embedding
thread, the consolidation thread) can share it. Writes run in ``BEGIN IMMEDIATE`` transactions.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from contextlib import contextmanager, nullcontext
from typing import Any, Iterator

import numpy as np

from alicization.harness.memory import text as T

SCHEMA_VERSION = 1

_V1 = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS sessions(
  id TEXT PRIMARY KEY, started_ts REAL, ended_ts REAL, language TEXT,
  consolidated_turn_id INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL DEFAULT 'open', meta TEXT);
CREATE TABLE IF NOT EXISTS turns(
  id INTEGER PRIMARY KEY, session_id TEXT NOT NULL, ts REAL NOT NULL, role TEXT NOT NULL, text TEXT NOT NULL, meta TEXT);
CREATE INDEX IF NOT EXISTS turns_session ON turns(session_id, id);
CREATE TABLE IF NOT EXISTS facts(
  id INTEGER PRIMARY KEY, key TEXT NOT NULL, text TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'active',
  speaker TEXT NOT NULL, source TEXT NOT NULL, session_id TEXT, evidence TEXT,
  created_ts REAL NOT NULL, updated_ts REAL NOT NULL, superseded_by INTEGER);
CREATE INDEX IF NOT EXISTS facts_state ON facts(state, key);
CREATE TABLE IF NOT EXISTS near_items(
  id INTEGER PRIMARY KEY, text TEXT NOT NULL, status TEXT NOT NULL, event_date TEXT, expires TEXT,
  state TEXT NOT NULL DEFAULT 'active', speaker TEXT NOT NULL, source TEXT NOT NULL, session_id TEXT, evidence TEXT,
  created_ts REAL NOT NULL, updated_ts REAL NOT NULL, superseded_by INTEGER);
CREATE INDEX IF NOT EXISTS near_state ON near_items(state);
CREATE TABLE IF NOT EXISTS episodes(
  id INTEGER PRIMARY KEY, session_id TEXT UNIQUE, date TEXT NOT NULL, text TEXT NOT NULL, created_ts REAL NOT NULL);
CREATE TABLE IF NOT EXISTS docs(
  id INTEGER PRIMARY KEY, kind TEXT NOT NULL, ref_id INTEGER NOT NULL, active INTEGER NOT NULL DEFAULT 1,
  ts REAL NOT NULL, d0 TEXT, d1 TEXT, text TEXT NOT NULL, session_id TEXT, speaker TEXT,
  vec BLOB, vec_model TEXT);
CREATE INDEX IF NOT EXISTS docs_ref ON docs(kind, ref_id);
CREATE INDEX IF NOT EXISTS docs_vec ON docs(active, vec_model);
CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(terms, tokenize='unicode61 remove_diacritics 0');
"""

MIGRATIONS = {1: _V1}   # version -> script that brings version-1 to version


def user_dir_name(user_id: str) -> str:
    """Filesystem-safe, collision-free directory name for a user id."""
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", user_id)[:48].strip(".") or "_"
    if safe != user_id:
        safe += "-" + hashlib.sha1(user_id.encode()).hexdigest()[:8]
    return safe


class Library:
    def __init__(self, path: str, user_id: str):
        self.path = path
        self.user_id = user_id
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=10.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA busy_timeout=10000")
        self.version = 0                 # bumps on every change that affects the vector matrix
        self.docs_version = 0            # bumps ONLY on doc/FTS/active/tier mutations, NEVER on set_vectors()
        self._vec_cache: dict[tuple[bool, int, bool], tuple[int, int, str, np.ndarray, np.ndarray]] = {}
        self._ripple_cache: dict[tuple[str, int], tuple[int, int, int, dict[str, Any]]] = {}
        self._alias_cache: tuple[int, int, list[tuple[str, int]]] | None = None
        self._doc_cnt_cache: tuple[int, int, int] | None = None
        self._term_df_cache: dict[tuple[int, int, str], int] = {}
        self._inv_cache: dict[tuple[Any, ...], tuple[tuple[str, int], list[tuple[int, str, int]]]] = {}
        self._ro_lock = threading.RLock()
        self._ro_conn: sqlite3.Connection | None = None
        # Second WAL read-only connection reserved for tiny meta/fingerprint reads that run synchronously on the
        # asyncio event loop (live_fingerprint / content_rev / vec_rev), so they never queue behind a cache rebuild
        # (vector_matrix, ripple_graph, ...) holding ``_ro_lock`` in a search or embed thread. Audit (V28): those
        # are the ONLY event-loop readers; the other ``_ro_lock`` cache builders (vector_matrix, entity_alias_index,
        # corpus_doc_count, term_fts_df, visible_entity_inventory, ripple_graph) are reached only from search(),
        # preload() or SOTA, which BoundMemory / the admin API always run via asyncio.to_thread.
        # Opened lazily by the first ``q_fp`` call, so libraries that never serve the event loop keep two fds.
        self._fp_lock = threading.Lock()
        self._fp_conn: sqlite3.Connection | None = None
        self._fp_closed = False
        # Guards ``_vec_cache`` / ``_vm_inflight``; the matrix itself is built outside ``_ro_lock``.
        self._vm_lock = threading.Lock()
        # ckey -> ((version, vec_rev, model_id), Event) of the build currently assembling that snapshot: a concurrent
        # miss on the SAME snapshot waits for it instead of repeating the SELECTs.
        self._vm_inflight: dict[tuple[bool, int, bool], tuple[tuple[int, int, str], threading.Event]] = {}
        self._migrate()
        self._open_ro_conn()

    def _ro_connect(self) -> sqlite3.Connection:
        import urllib.parse
        uri = "file:" + urllib.parse.quote(os.path.abspath(self.path)) + "?mode=ro"
        ro = sqlite3.connect(uri, uri=True, check_same_thread=False, isolation_level=None, timeout=0.05)
        ro.row_factory = sqlite3.Row
        ro.execute("PRAGMA busy_timeout=50")
        return ro

    def _open_ro_conn(self) -> None:
        if not self.path or self.path == ":memory:" or not os.path.exists(self.path):
            return
        self._ro_conn = self._ro_connect()

    # ---------------------------------------------------------------- schema
    def _migrate(self) -> None:
        with self.lock:
            cur = self.conn.execute("PRAGMA user_version").fetchone()[0]
            if cur > SCHEMA_VERSION:
                raise RuntimeError(f"{self.path}: schema version {cur} is newer than this code ({SCHEMA_VERSION})")
            for v in range(cur + 1, SCHEMA_VERSION + 1):
                self.conn.executescript("BEGIN IMMEDIATE;" + MIGRATIONS[v] + f"PRAGMA user_version={v};COMMIT;")
            self._ensure_episode_state()
            self._ensure_v2_schema()
            self._ensure_v23_ledger_schema()
            self.conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES('user_id', ?)", (self.user_id,))
            row = self.conn.execute("SELECT value FROM meta WHERE key='user_id'").fetchone()
            if row and row[0] != self.user_id:
                raise RuntimeError(f"{self.path} belongs to another user id")

    def _ensure_episode_state(self) -> None:
        """``episodes.state`` (active | retracted; the owner can retract a summary from the desk page). Added in
        place, without a schema version bump, so an older build can still open the library (it ignores the
        column and would show a retracted summary again, nothing worse)."""
        if "state" in {r[1] for r in self.conn.execute("PRAGMA table_info(episodes)")}:
            return
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            if "state" not in {r[1] for r in self.conn.execute("PRAGMA table_info(episodes)")}:
                self.conn.execute("ALTER TABLE episodes ADD COLUMN state TEXT NOT NULL DEFAULT 'active'")
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        self.conn.execute("COMMIT")

    def _ensure_v2_schema(self) -> None:
        """Additive in-place schema extensions for Persona & Memory v2 / v2.1 (keeps SCHEMA_VERSION = 1 so older
        builds can still open the SQLite library cleanly). All checks and DDL execute under BEGIN IMMEDIATE."""
        want: dict[str, tuple[tuple[str, str], ...]] = {
            "facts": (
                ("persona_id", "TEXT"),
                ("scope", "TEXT NOT NULL DEFAULT 'user'"),
                ("confidence", "REAL NOT NULL DEFAULT 1.0"),
                ("valid_from", "TEXT"),
                ("valid_until", "TEXT"),
                ("asserted_ts", "REAL"),
                ("invalid_ts", "REAL"),
                ("confirmed_ts", "REAL"),
                ("commit_ts", "REAL"),
                ("origin", "TEXT NOT NULL DEFAULT 'consolidate'"),
                ("tier", "TEXT NOT NULL DEFAULT 'core'"),
),
            "near_items": (
                ("persona_id", "TEXT"),
                ("scope", "TEXT NOT NULL DEFAULT 'user'"),
                ("kind", "TEXT NOT NULL DEFAULT 'plan'"),
                ("ttl_days", "INTEGER"),
                ("structured_json", "TEXT"),
                ("asserted_ts", "REAL"),
                ("invalid_ts", "REAL"),
                ("confirmed_ts", "REAL"),
                ("commit_ts", "REAL"),
                ("origin", "TEXT NOT NULL DEFAULT 'consolidate'"),
                ("tier", "TEXT NOT NULL DEFAULT 'core'"),
),
            "episodes": (
                ("persona_id", "TEXT"),
),
            "sessions": (
                ("lease_owner", "TEXT"),
                ("lease_until", "REAL"),
),
            "turns": (
                ("turn_key", "TEXT"),
),
            "docs": (
                ("persona_id", "TEXT"),
                ("scope", "TEXT NOT NULL DEFAULT 'user'"),
                ("said_date", "TEXT"),
                ("tier", "TEXT NOT NULL DEFAULT 'core'"),
                ("hit_count", "INTEGER NOT NULL DEFAULT 0"),
                ("last_hit_ts", "REAL"),
),
        }
        tomb_cols: tuple[tuple[str, str], ...] = (
            ("scope", "TEXT NOT NULL DEFAULT 'forget'"),
            ("asserted_ts", "REAL"),
            ("until_ts", "REAL"),
            ("event_date", "TEXT"),
            ("item_scope", "TEXT NOT NULL DEFAULT 'user'"),
            ("persona_id", "TEXT"),
)
        tm_cols: tuple[tuple[str, str], ...] = (
            ("rank_order", "INTEGER NOT NULL DEFAULT 0"),
)

        def _missing() -> tuple[list[str], set[str]]:
            alters: list[str] = []
            for table, cols in want.items():
                existing = {r[1] for r in self.conn.execute(f"PRAGMA table_info({table})")}
                for col, decl in cols:
                    if col not in existing:
                        alters.append(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
            tables = {r[0] for r in self.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "tombstones" in tables:
                texist = {r[1] for r in self.conn.execute("PRAGMA table_info(tombstones)")}
                for col, decl in tomb_cols:
                    if col not in texist:
                        alters.append(f"ALTER TABLE tombstones ADD COLUMN {col} {decl}")
            if "topic_members" in tables:
                tmexist = {r[1] for r in self.conn.execute("PRAGMA table_info(topic_members)")}
                for col, decl in tm_cols:
                    if col not in tmexist:
                        alters.append(f"ALTER TABLE topic_members ADD COLUMN {col} {decl}")
            return alters, tables

        req_tables = {"tombstones", "evidence_links", "mem_ops", "docs_fts_phonetic",
                      "memory_conflicts", "topics", "topic_members", "dream_jobs"}
        alters, tables = _missing()
        has_r5_bf = bool(self.conn.execute("SELECT 1 FROM meta WHERE key='v22_r5_backfilled'").fetchone())
        if not alters and req_tables.issubset(tables) and has_r5_bf:
            return

        self.conn.execute("BEGIN IMMEDIATE")
        try:
            # Re-check under the write lock so two processes opening the same DB concurrently never race on ALTER.
            alters, tables = _missing()
            has_tomb = "tombstones" in tables
            has_ev = "evidence_links" in tables
            has_ops = "mem_ops" in tables
            has_phon = "docs_fts_phonetic" in tables
            for stmt in alters:
                self.conn.execute(stmt)
            if not has_tomb:
                self.conn.execute(
                    "CREATE TABLE IF NOT EXISTS tombstones("
                    "id INTEGER PRIMARY KEY, kind TEXT NOT NULL, norm_text TEXT NOT NULL, raw_text TEXT NOT NULL, "
                    "fact_key TEXT, reason TEXT, created_ts REAL NOT NULL, active INTEGER NOT NULL DEFAULT 1, "
                    "scope TEXT NOT NULL DEFAULT 'forget', asserted_ts REAL, until_ts REAL, event_date TEXT, "
                    "item_scope TEXT NOT NULL DEFAULT 'user', persona_id TEXT)"
)
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS tombstones_kind_norm ON tombstones(active, kind, norm_text)"
)
            if not has_ev:
                self.conn.execute(
                    "CREATE TABLE IF NOT EXISTS evidence_links("
                    "item_kind TEXT NOT NULL, item_id INTEGER NOT NULL, turn_id INTEGER NOT NULL, "
                    "PRIMARY KEY(item_kind, item_id, turn_id))"
)
                self.conn.execute("CREATE INDEX IF NOT EXISTS evidence_links_turn ON evidence_links(turn_id)")
            if not has_ops:
                self.conn.execute(
                    "CREATE TABLE IF NOT EXISTS mem_ops("
                    "id INTEGER PRIMARY KEY, ts REAL NOT NULL, op TEXT NOT NULL, actor TEXT NOT NULL, "
                    "target_kind TEXT, target_id INTEGER, detail TEXT)"
)
            if not has_phon:
                self.conn.execute(
                    "CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts_phonetic "
                    "USING fts5(terms, tokenize='unicode61 remove_diacritics 0')"
)
            if "memory_conflicts" not in tables:
                self.conn.execute(
                    "CREATE TABLE IF NOT EXISTS memory_conflicts("
                    "id INTEGER PRIMARY KEY, item_kind TEXT NOT NULL, item_a_id INTEGER NOT NULL, "
                    "item_b_id INTEGER NOT NULL, reason TEXT, detail TEXT, state TEXT NOT NULL DEFAULT 'open', "
                    "created_ts REAL NOT NULL, resolved_ts REAL, run_id TEXT)"
)
                self.conn.execute("CREATE INDEX IF NOT EXISTS memory_conflicts_open ON memory_conflicts(state, item_kind)")
            if "topics" not in tables:
                self.conn.execute(
                    "CREATE TABLE IF NOT EXISTS topics("
                    "id INTEGER PRIMARY KEY, slug TEXT NOT NULL UNIQUE, title TEXT NOT NULL, summary TEXT NOT NULL, "
                    "scope TEXT NOT NULL DEFAULT 'user', persona_id TEXT, state TEXT NOT NULL DEFAULT 'active', "
                    "source_rev INTEGER NOT NULL DEFAULT 0, updated_ts REAL NOT NULL, run_id TEXT)"
)
            if "topic_members" not in tables:
                self.conn.execute(
                    "CREATE TABLE IF NOT EXISTS topic_members("
                    "topic_id INTEGER NOT NULL, item_kind TEXT NOT NULL, item_id INTEGER NOT NULL, "
                    "rank_order INTEGER NOT NULL DEFAULT 0, "
                    "PRIMARY KEY(topic_id, item_kind, item_id))"
)
            self.conn.execute("CREATE INDEX IF NOT EXISTS topic_members_item ON topic_members(item_kind, item_id)")
            self.conn.execute("CREATE INDEX IF NOT EXISTS topic_members_rank ON topic_members(topic_id, rank_order)")
            if "dream_jobs" not in tables:
                self.conn.execute(
                    "CREATE TABLE IF NOT EXISTS dream_jobs("
                    "id INTEGER PRIMARY KEY, job_key TEXT NOT NULL UNIQUE, kind TEXT NOT NULL, "
                    "scope TEXT NOT NULL DEFAULT 'user', input_rev INTEGER NOT NULL, policy_ver TEXT NOT NULL, "
                    "state TEXT NOT NULL DEFAULT 'pending', lease_owner TEXT, lease_until REAL, "
                    "attempt INTEGER NOT NULL DEFAULT 0, created_ts REAL NOT NULL, updated_ts REAL NOT NULL, detail TEXT)"
)
                self.conn.execute("CREATE INDEX IF NOT EXISTS dream_jobs_state ON dream_jobs(state, kind)")
            # Idempotent backfills for legacy rows.
            self.conn.execute(
                "UPDATE facts SET asserted_ts=COALESCE(asserted_ts, updated_ts), "
                "commit_ts=COALESCE(commit_ts, updated_ts), "
                "origin=CASE WHEN source='web' THEN 'web' WHEN source LIKE 'save:%' THEN 'explicit' "
                "WHEN source LIKE 'import%' THEN 'import' ELSE origin END "
                "WHERE asserted_ts IS NULL"
)
            self.conn.execute(
                "UPDATE near_items SET asserted_ts=COALESCE(asserted_ts, updated_ts), "
                "commit_ts=COALESCE(commit_ts, updated_ts), "
                "origin=CASE WHEN source='web' THEN 'web' WHEN source LIKE 'save:%' THEN 'explicit' "
                "WHEN source LIKE 'import%' THEN 'import' ELSE origin END "
                "WHERE asserted_ts IS NULL"
)
            self.conn.execute(
                "UPDATE tombstones SET asserted_ts=COALESCE(asserted_ts, created_ts), "
                "scope=CASE WHEN reason='consolidate_remove' THEN 'done' ELSE scope END "
                "WHERE asserted_ts IS NULL"
)
            # Backfill docs.scope & docs.persona_id from facts / near_items so legacy V25 persona rows never leak.
            self.conn.execute(
                "UPDATE docs SET scope=COALESCE((SELECT f.scope FROM facts f WHERE f.id=docs.ref_id), 'user'), "
                "persona_id=(SELECT f.persona_id FROM facts f WHERE f.id=docs.ref_id) "
                "WHERE docs.kind='fact' AND EXISTS ("
                "SELECT 1 FROM facts f WHERE f.id=docs.ref_id AND ("
                "COALESCE(f.scope,'user') != COALESCE(docs.scope,'user') "
                "OR COALESCE(f.persona_id,'') != COALESCE(docs.persona_id,'')))"
)
            self.conn.execute(
                "UPDATE docs SET scope=COALESCE((SELECT n.scope FROM near_items n WHERE n.id=docs.ref_id), 'user'), "
                "persona_id=(SELECT n.persona_id FROM near_items n WHERE n.id=docs.ref_id) "
                "WHERE docs.kind='near' AND EXISTS ("
                "SELECT 1 FROM near_items n WHERE n.id=docs.ref_id AND ("
                "COALESCE(n.scope,'user') != COALESCE(docs.scope,'user') "
                "OR COALESCE(n.persona_id,'') != COALESCE(docs.persona_id,'')))"
)
            # Upgrade legacy R1 quarantined rows so older V25 processes never return them in search or export.
            self.conn.execute("UPDATE facts SET state='quarantined' WHERE state='active' AND tier='quarantine'")
            self.conn.execute("UPDATE near_items SET state='quarantined' WHERE state='active' AND tier='quarantine'")
            self.conn.execute(
                "UPDATE docs SET active=0, tier='quarantine' WHERE active=1 AND ("
                "tier='quarantine' "
                "OR (kind='fact' AND EXISTS (SELECT 1 FROM facts f WHERE f.id=docs.ref_id AND (f.tier='quarantine' OR f.state='quarantined'))) "
                "OR (kind='near' AND EXISTS (SELECT 1 FROM near_items n WHERE n.id=docs.ref_id AND (n.tier='quarantine' OR n.state='quarantined'))))"
)
            # Recover persona scope on legacy R1 tombstones from retracted persona-scoped rows (including multi-persona!).
            for tbl, tk in (("facts", "fact"), ("near_items", "near")):
                retracted_rows = self.conn.execute(
                    f"SELECT text, COALESCE(scope,'user') AS scope, persona_id FROM {tbl} WHERE state='retracted'"
).fetchall()
                for tr in self.conn.execute(
                    "SELECT * FROM tombstones WHERE active=1 AND kind=? "
                    "AND COALESCE(item_scope,'user')='user' AND persona_id IS NULL",
                    (tk,),
).fetchall():
                    matches = [r for r in retracted_rows if T.normalize(r["text"]) == tr["norm_text"]]
                    has_user_ret = any(r["scope"] == "user" for r in matches)
                    pids = sorted({str(r["persona_id"]) for r in matches if r["scope"] == "persona" and r["persona_id"]})
                    if not pids:
                        continue
                    extra_pids = pids
                    if not has_user_ret:
                        self.conn.execute(
                            "UPDATE tombstones SET item_scope='persona', persona_id=? WHERE id=?",
                            (pids[0], int(tr["id"])),
)
                        extra_pids = pids[1:]
                    for pid_x in extra_pids:
                        exists_p = self.conn.execute(
                            "SELECT 1 FROM tombstones WHERE active=1 AND kind=? AND norm_text=? AND scope=? "
                            "AND COALESCE(event_date,'')=COALESCE(?,'') AND COALESCE(item_scope,'user')='persona' "
                            "AND persona_id=?",
                            (tk, tr["norm_text"], tr["scope"], tr["event_date"], pid_x),
).fetchone()
                        if exists_p is None:
                            self.conn.execute(
                                "INSERT INTO tombstones(kind, norm_text, raw_text, fact_key, reason, created_ts, active, "
                                "scope, asserted_ts, until_ts, event_date, item_scope, persona_id) "
                                "VALUES(?,?,?,?,?,?,1,?,?,?,?,'persona',?)",
                                (tk, tr["norm_text"], tr["raw_text"], tr["fact_key"], tr["reason"], tr["created_ts"],
                                 tr["scope"], tr["asserted_ts"], tr["until_ts"], tr["event_date"], pid_x),
)
            # Clean legacy R3 probes with persona_id IS NULL whose evidence turns span personas (B7 upgrade safety).
            if "probes" in tables:
                pcols = {r[1] for r in self.conn.execute("PRAGMA table_info(probes)")}
                if "persona_id" not in pcols:
                    self.conn.execute("ALTER TABLE probes ADD COLUMN persona_id TEXT")
                for pr in self.conn.execute(
                    "SELECT id, evidence FROM probes WHERE state='active' AND persona_id IS NULL"
).fetchall():
                    eids = self._parse_evidence_ids(pr["evidence"])
                    if not eids:
                        continue
                    marks = ",".join("?" * len(eids))
                    ev_pids: set[str] = set()
                    for tr_m in self.conn.execute(
                        f"SELECT meta FROM turns WHERE id IN ({marks}) AND meta IS NOT NULL", tuple(eids)
).fetchall():
                        try:
                            md = loads(tr_m["meta"])
                            if isinstance(md, dict) and md.get("persona_id"):
                                ev_pids.add(str(md["persona_id"]))
                        except (TypeError, ValueError):
                            pass
                    if len(ev_pids) > 1:
                        self.conn.execute("UPDATE probes SET state='void' WHERE id=?", (int(pr["id"]),))
                    elif len(ev_pids) == 1:
                        self.conn.execute(
                            "UPDATE probes SET persona_id=? WHERE id=?", (next(iter(ev_pids)), int(pr["id"]))
)
            self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('docs_scope_backfilled', '1')")
            self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('v22_r2_backfilled', '1')")
            self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('v22_r4_backfilled', '1')")
            self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('v22_r5_backfilled', '1')")
            if not has_ev:
                for tbl, ik in (("facts", "fact"), ("near_items", "near")):
                    for r in self.conn.execute(
                        f"SELECT id, evidence FROM {tbl} WHERE state='active' AND evidence IS NOT NULL"
).fetchall():
                        self.record_evidence_links(self.conn, ik, int(r["id"]), r["evidence"])
            if not has_phon:
                for r in self.conn.execute("SELECT id, text FROM docs WHERE active=1").fetchall():
                    pt = T.phonetic_index_text(r["text"])
                    if pt:
                        self.conn.execute("INSERT INTO docs_fts_phonetic(rowid, terms) VALUES(?, ?)", (r["id"], pt))
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        self.conn.execute("COMMIT")

    def _ensure_v23_ledger_schema(self) -> None:
        """Additive in-place schema extensions for Persona & Memory v2.3 (atoms, entities, turn_chunks).
        Keeps SCHEMA_VERSION = 1 so older builds can still open the SQLite library cleanly."""
        req = {"atoms", "entities", "entity_alias", "atom_entities", "turn_chunks"}
        tables = {r[0] for r in self.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        has_flag = bool(self.conn.execute("SELECT 1 FROM meta WHERE key='v23_ledger_migrated'").fetchone())
        has_v3_idx = bool(self.conn.execute("SELECT 1 FROM meta WHERE key='v30_idx_migrated'").fetchone())
        if req.issubset(tables) and has_flag and has_v3_idx:
            return
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            if not (req.issubset(tables) and has_flag):
                self.conn.execute(
                    "CREATE TABLE IF NOT EXISTS atoms("
                    "id INTEGER PRIMARY KEY, session_id TEXT NOT NULL, src TEXT NOT NULL, "
                    "subject TEXT NOT NULL DEFAULT 'user', atype TEXT NOT NULL DEFAULT 'event', "
                    "text TEXT NOT NULL, payload TEXT, said_date TEXT NOT NULL, "
                    "event_d0 TEXT, event_d1 TEXT, time_text TEXT, certainty TEXT NOT NULL DEFAULT 'certain', "
                    "evidence_turn_id INTEGER, evidence TEXT, quote TEXT, "
                    "state TEXT NOT NULL DEFAULT 'active', tier TEXT NOT NULL DEFAULT 'core', "
                    "scope TEXT NOT NULL DEFAULT 'user', persona_id TEXT, "
                    "created_ts REAL NOT NULL, updated_ts REAL NOT NULL)"
)
                self.conn.execute("CREATE INDEX IF NOT EXISTS atoms_session ON atoms(session_id, state)")
                self.conn.execute("CREATE INDEX IF NOT EXISTS atoms_src_state ON atoms(state, src, persona_id)")
                self.conn.execute("CREATE INDEX IF NOT EXISTS atoms_dates ON atoms(state, event_d0, said_date)")
                self.conn.execute("CREATE INDEX IF NOT EXISTS atoms_ev_turn ON atoms(evidence_turn_id)")
                self.conn.execute(
                    "CREATE TABLE IF NOT EXISTS entities("
                    "id INTEGER PRIMARY KEY, canonical TEXT NOT NULL, norm_name TEXT NOT NULL UNIQUE, "
                    "etype TEXT NOT NULL DEFAULT 'entity', created_ts REAL NOT NULL)"
)
                self.conn.execute(
                    "CREATE TABLE IF NOT EXISTS entity_alias("
                    "entity_id INTEGER NOT NULL, alias_norm TEXT NOT NULL, "
                    "PRIMARY KEY(entity_id, alias_norm))"
)
                self.conn.execute("CREATE INDEX IF NOT EXISTS entity_alias_norm ON entity_alias(alias_norm)")
                self.conn.execute(
                    "CREATE TABLE IF NOT EXISTS atom_entities("
                    "atom_id INTEGER NOT NULL, entity_id INTEGER NOT NULL, "
                    "PRIMARY KEY(atom_id, entity_id))"
)
                self.conn.execute("CREATE INDEX IF NOT EXISTS atom_entities_eid ON atom_entities(entity_id, atom_id)")
                self.conn.execute(
                    "CREATE TABLE IF NOT EXISTS turn_chunks("
                    "id INTEGER PRIMARY KEY, turn_id INTEGER NOT NULL, session_id TEXT NOT NULL, "
                    "chunk_idx INTEGER NOT NULL, role TEXT NOT NULL, text TEXT NOT NULL, "
                    "ts REAL NOT NULL, said_date TEXT, persona_id TEXT, state TEXT NOT NULL DEFAULT 'active')"
)
                self.conn.execute("CREATE INDEX IF NOT EXISTS turn_chunks_turn ON turn_chunks(turn_id, state)")
                self.conn.execute("CREATE INDEX IF NOT EXISTS docs_d0 ON docs(active, d0)")
                self.conn.execute("CREATE INDEX IF NOT EXISTS docs_said ON docs(active, said_date)")
                self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('v23_ledger_migrated', '1')")
            # v3.0 covering index for zero-BLOB-sort 2-step vector_matrix hot-fill at 50k+ turns (B3 fix)
            self.conn.execute(
                "CREATE INDEX IF NOT EXISTS docs_vec_hot ON docs(active, vec_model, tier, kind, ts DESC, id DESC)"
)
            self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('v30_idx_migrated', '1')")
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        self.conn.execute("COMMIT")

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self.lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield self.conn
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
            self.conn.execute("COMMIT")

    def q(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self.lock:
            return self.conn.execute(sql, args).fetchall()

    def q_read(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        """WAL read-only query path that NEVER contends with ``self.lock`` / ``BEGIN IMMEDIATE`` writers."""
        ro = getattr(self, "_ro_conn", None)
        if ro is None:
            return self.q(sql, args)
        with self._ro_lock:
            return ro.execute(sql, args).fetchall()

    def q_fp(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        """Small read-only query on the dedicated fingerprint connection (never waits on ``_ro_lock`` or ``lock``).
        Only for cheap meta/count reads issued from the event loop; heavy reads belong on ``q_read``.
        Libraries without a read-only connection (in-memory, closed) fall back to ``q_read``."""
        if getattr(self, "_ro_conn", None) is not None:
            with self._fp_lock:
                fc = self._fp_conn
                if fc is None and not self._fp_closed:
                    try:
                        fc = self._fp_conn = self._ro_connect()
                    except sqlite3.Error:
                        fc = None
                if fc is not None:
                    return fc.execute(sql, args).fetchall()
        return self.q_read(sql, args)

    def live_fingerprint(self) -> tuple[str, str]:
        """Fast read-only ``(full_fp, destructive_fp)`` catching BOTH v2.2 mutations (including open conflicts)
        AND legacy V25 SQL edits/deletes.

        ``full_fp`` tracks any mutation to facts/near_items/episodes/open-conflicts (invalidating preload blocks);
        ``destructive_fp`` tracks retractions, supersessions, web edits, and open conflicts (also disabling stale
        session notes without falsely tripping on in-conversation ``memory_save`` or ``retract_turn``)."""
        r = self.q_fp(
            "SELECT "
            "(SELECT COUNT(*)||':'||COALESCE(SUM(state='active'),0)||':'||COALESCE(MAX(updated_ts),0) FROM facts), "
            "(SELECT COUNT(*)||':'||COALESCE(SUM(state='active'),0)||':'||COALESCE(MAX(updated_ts),0) FROM near_items), "
            "(SELECT COUNT(*)||':'||COALESCE(SUM(state='active'),0)||':'||COALESCE(MAX(created_ts),0) FROM episodes), "
            "(SELECT COUNT(*)||':'||COALESCE(MAX(updated_ts),0) FROM facts WHERE state!='active' OR origin='web'), "
            "(SELECT COUNT(*)||':'||COALESCE(MAX(updated_ts),0) FROM near_items WHERE state!='active' OR origin='web'), "
            "(SELECT COUNT(*)||':'||COALESCE(MAX(created_ts),0) FROM episodes WHERE state!='active'), "
            "(SELECT COUNT(*)||':'||COALESCE(MAX(created_ts),0) FROM memory_conflicts WHERE state='open'), "
            "(SELECT COUNT(*) FROM facts WHERE state='retracted')||':'||(SELECT COUNT(*) FROM tombstones WHERE active=1)"
)[0]
        full_fp = f"{r[0]}|{r[1]}|{r[2]}|{r[6]}"
        dest_fp = f"{r[3]}|{r[4]}|{r[5]}|{r[6]}|{r[7]}"
        return full_fp, dest_fp

    def close(self) -> None:
        ro = getattr(self, "_ro_conn", None)
        if ro is not None:
            with self._ro_lock:
                try:
                    ro.close()
                except sqlite3.Error:
                    pass
                self._ro_conn = None
        if getattr(self, "_fp_lock", None) is not None:
            with self._fp_lock:
                self._fp_closed = True      # q_fp must not lazily reopen it after close()
                fc, self._fp_conn = self._fp_conn, None
                if fc is not None:
                    try:
                        fc.close()
                    except sqlite3.Error:
                        pass
        with self.lock:
            try:
                self.conn.execute("PRAGMA optimize")
            except sqlite3.Error:
                pass
            self.conn.close()

    # ---------------------------------------------------------------- revisions, leases, visible evidence (v2.2)
    def content_rev(self, c: sqlite3.Connection | None = None) -> int:
        if c is not None:
            r = c.execute("SELECT value FROM meta WHERE key='content_rev'").fetchone()
            return int(r[0]) if r and str(r[0]).isdigit() else 0
        rows = self.q_fp("SELECT value FROM meta WHERE key='content_rev'")
        return int(rows[0][0]) if rows and str(rows[0][0]).isdigit() else 0

    def bump_rev(self, c: sqlite3.Connection) -> int:
        rev = self.content_rev(c) + 1
        c.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('content_rev', ?)", (str(rev),))
        return rev

    def vec_rev(self, c: sqlite3.Connection | None = None) -> int:
        if c is not None:
            r = c.execute("SELECT value FROM meta WHERE key='vec_rev'").fetchone()
            return int(r[0]) if r and str(r[0]).isdigit() else 0
        rows = self.q_fp("SELECT value FROM meta WHERE key='vec_rev'")
        return int(rows[0][0]) if rows and str(rows[0][0]).isdigit() else 0

    def bump_vec_rev(self, c: sqlite3.Connection) -> int:
        """Monotonic vector-content revision (bumped ONLY by doc/vector/tier changes, NEVER hit_count)."""
        rev = self.vec_rev(c) + 1
        c.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('vec_rev', ?)", (str(rev),))
        self.version += 1
        return rev

    def docs_rev(self, c: sqlite3.Connection | None = None) -> int:
        if c is not None:
            r = c.execute("SELECT value FROM meta WHERE key='docs_rev'").fetchone()
            return int(r[0]) if r and str(r[0]).isdigit() else 0
        rows = self.q_fp("SELECT value FROM meta WHERE key='docs_rev'")
        return int(rows[0][0]) if rows and str(rows[0][0]).isdigit() else 0

    def bump_docs_rev(self, c: sqlite3.Connection) -> int:
        """Monotonic docs/FTS revision (bumped by doc insert/text/active/tier changes, NEVER by set_vectors)."""
        rev = self.docs_rev(c) + 1
        c.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('docs_rev', ?)", (str(rev),))
        self.docs_version = getattr(self, "docs_version", 0) + 1
        self.bump_vec_rev(c)
        return rev

    def all_evidence_turn_ids(self, c: sqlite3.Connection, item_kind: str | None, item_id: int | None,
                              raw_evidence: Any = None) -> list[int]:
        """Union of turn IDs in ``evidence_links`` and the row's legacy ``evidence`` JSON."""
        ids: list[int] = list(self._parse_evidence_ids(raw_evidence))
        if item_kind and item_id is not None:
            for r in c.execute(
                "SELECT turn_id FROM evidence_links WHERE item_kind=? AND item_id=? ORDER BY turn_id",
                (item_kind, int(item_id)),
).fetchall():
                ids.append(int(r[0]))
        return sorted(set(ids))

    def try_acquire_session_lease(self, session_id: str, owner: str, ttl_s: float = 180.0,
                                  now_ts: float | None = None) -> bool:
        """Cross-process atomic lease on a session row so two processes never consolidate it concurrently."""
        nt = now_ts if now_ts is not None else time.time()
        until = nt + max(1.0, float(ttl_s))
        with self.tx() as c:
            cur = c.execute(
                "UPDATE sessions SET lease_owner=?, lease_until=? "
                "WHERE id=? AND (lease_owner IS NULL OR lease_owner=? OR lease_until IS NULL OR lease_until < ?)",
                (owner, until, session_id, owner, nt),
)
            return cur.rowcount > 0

    def release_session_lease(self, session_id: str, owner: str) -> None:
        with self.tx() as c:
            c.execute(
                "UPDATE sessions SET lease_owner=NULL, lease_until=NULL WHERE id=? AND lease_owner=?",
                (session_id, owner),
)

    def visible_turn_text(
        self,
        c: sqlite3.Connection,
        turn_id: int,
        *,
        turn_before_ts: float | None = None,
        exclude_session: str | None = None,
) -> dict[str, Any] | None:
        """Unified currently-visible view of a turn: excludes retracted turns, deactivated turn docs,
        and turns at/after ``turn_before_ts`` (for other sessions), and returns clause-masked ``docs.text``
        when a multi-fact turn had a sibling clause redacted."""
        t = c.execute("SELECT id, session_id, ts, role, text, meta FROM turns WHERE id=?", (turn_id,)).fetchone()
        if t is None:
            return None
        if turn_before_ts is not None and str(t["session_id"] or "") != str(exclude_session or ""):
            if float(t["ts"] or 0.0) >= float(turn_before_ts):
                return None
        meta = loads(t["meta"]) if t["meta"] else {}
        if isinstance(meta, dict) and meta.get("retracted"):
            return None
        doc = c.execute(
            "SELECT active, text, persona_id, COALESCE(scope,'user') AS scope FROM docs "
            "WHERE kind='turn' AND ref_id=? ORDER BY id DESC LIMIT 1",
            (turn_id,),
).fetchone()
        doc_pid = None
        doc_scope = "user"
        full_text = str(t["text"] or "")
        is_redacted_meta = isinstance(meta, dict) and bool(meta.get("redacted"))
        if doc is not None:
            if not doc["active"]:
                return None
            doc_text = str(doc["text"] or "")
            if not is_redacted_meta and len(full_text) > len(doc_text) and full_text.startswith(doc_text):
                vis_text = full_text
            else:
                vis_text = doc_text
            masked = vis_text != full_text
            doc_pid = doc["persona_id"]
            doc_scope = str(doc["scope"] or "user")
        else:
            vis_text = full_text
            masked = False
        if not vis_text.strip():
            return None
        redacted = masked or is_redacted_meta
        pid = (meta.get("persona_id") if isinstance(meta, dict) else None) or doc_pid
        eff_scope = (
            "persona"
            if (doc_scope == "persona" or (isinstance(meta, dict) and meta.get("scope") == "persona"))
            else "user"
)
        out: dict[str, Any] = {
            "id": int(t["id"]),
            "session_id": t["session_id"],
            "ts": float(t["ts"]),
            "role": t["role"],
            "text": vis_text,
            "masked": redacted,
            "persona_id": pid,
            "scope": eff_scope,
        }
        # Never expose raw ASR text once any part of the turn was redacted or masked.
        if not redacted and isinstance(meta, dict) and meta.get("asr_raw"):
            out["asr_raw"] = str(meta["asr_raw"])
        return out

    def visible_evidence_for_item(self, c: sqlite3.Connection, item_kind: str, item_id: int) -> list[dict[str, Any]]:
        """Resolve an item's cited evidence turn IDs (union of evidence_links and evidence JSON)
        strictly through ``visible_turn_text``."""
        raw_ev = None
        tbl = "facts" if item_kind == "fact" else ("near_items" if item_kind == "near" else None)
        if tbl:
            r = c.execute(f"SELECT evidence FROM {tbl} WHERE id=?", (item_id,)).fetchone()
            if r:
                raw_ev = r["evidence"]
        tids = self.all_evidence_turn_ids(c, item_kind, item_id, raw_ev)
        out: list[dict[str, Any]] = []
        for tid in tids:
            vt = self.visible_turn_text(c, tid)
            if vt is not None:
                out.append(vt)
        return out

    def open_conflict_refs(self, c: sqlite3.Connection) -> set[tuple[str, int]]:
        """Item (kind, id) pairs participating in any open memory_conflicts row."""
        out: set[tuple[str, int]] = set()
        for r in c.execute(
            "SELECT item_kind, item_a_id, item_b_id FROM memory_conflicts WHERE state='open'"
).fetchall():
            k = str(r["item_kind"])
            out.add((k, int(r["item_a_id"])))
            out.add((k, int(r["item_b_id"])))
        return out

    def resolve_conflicts_for_item(self, c: sqlite3.Connection, item_kind: str, item_id: int,
                                   ts: float | None = None) -> list[int]:
        nt = ts if ts is not None else time.time()
        ids = [int(r[0]) for r in c.execute(
            "SELECT id FROM memory_conflicts WHERE state='open' AND item_kind=? AND (item_a_id=? OR item_b_id=?)",
            (item_kind, item_id, item_id),
).fetchall()]
        if ids:
            marks = ",".join("?" * len(ids))
            c.execute(f"UPDATE memory_conflicts SET state='resolved', resolved_ts=? WHERE id IN ({marks})",
                      (nt, *ids))
        return ids

    def invalidate_topics_for_item(self, c: sqlite3.Connection, item_kind: str, item_id: int) -> int:
        """Immediately deactivate derived topic views referencing a mutated/retracted item (same tx)."""
        tids = [int(r[0]) for r in c.execute(
            "SELECT DISTINCT topic_id FROM topic_members WHERE item_kind=? AND item_id=?",
            (item_kind, item_id),
).fetchall()]
        if not tids:
            return 0
        for tid in tids:
            c.execute("UPDATE topics SET state='stale' WHERE id=? AND state='active'", (tid,))
            self.deactivate_doc(c, "topic", tid)
        return len(tids)

    def set_doc_tier(self, c: sqlite3.Connection, kind: str, ref_id: int, tier: str) -> int:
        # Quarantine ALSO sets docs.active=0 so even older V25 processes never return quarantined docs.
        if tier == "quarantine":
            cur = c.execute("UPDATE docs SET tier='quarantine', active=0 WHERE kind=? AND ref_id=?", (kind, ref_id))
        else:
            cur = c.execute(
                "UPDATE docs SET tier=?, active=CASE WHEN tier='quarantine' THEN 1 ELSE active END "
                "WHERE kind=? AND ref_id=?",
                (tier, kind, ref_id),
)
        if cur.rowcount:
            self.bump_docs_rev(c)
        return int(cur.rowcount)

    def record_doc_hits(self, doc_ids: list[int], ts: float | None = None, *, counts: dict[int, int] | None = None,
                        non_blocking: bool = False) -> None:
        """Batch-increment docs.hit_count without bumping ``self.version`` or ``vec_rev``.

        When ``non_blocking=True`` (used by the async hit thread), opens an independent short-timeout SQLite
        connection instead of acquiring ``self.lock`` so an external writer can NEVER stall hot-path ``search()``."""
        nt = ts if ts is not None else time.time()
        if counts is not None:
            pairs = [(int(cnt), nt, int(did)) for did, cnt in counts.items() if did and cnt > 0]
        else:
            uniq = list(dict.fromkeys(int(i) for i in doc_ids if i))
            pairs = [(1, nt, did) for did in uniq]
        if not pairs:
            return
        if non_blocking and self.path != ":memory:":
            c = sqlite3.connect(self.path, isolation_level=None, timeout=0.01)
            try:
                c.execute("PRAGMA busy_timeout=10")
                c.execute("BEGIN IMMEDIATE")
                try:
                    c.executemany(
                        "UPDATE docs SET hit_count=COALESCE(hit_count, 0)+?, last_hit_ts=? WHERE id=?",
                        pairs,
)
                    c.execute("COMMIT")
                except BaseException:
                    try:
                        c.execute("ROLLBACK")
                    except sqlite3.Error:
                        pass
                    raise
            except sqlite3.OperationalError:
                return  # Writer busy: drop non-essential hit telemetry immediately without blocking.
            finally:
                c.close()
            return
        with self.tx() as c:
            c.executemany(
                "UPDATE docs SET hit_count=COALESCE(hit_count, 0)+?, last_hit_ts=? WHERE id=?",
                pairs,
)

    # ---------------------------------------------------------------- docs
    def add_doc(self, c: sqlite3.Connection, kind: str, ref_id: int, text: str, ts: float, *, d0: str | None = None,
                d1: str | None = None, session_id: str | None = None, speaker: str | None = None,
                persona_id: str | None = None, scope: str = "user", said_date: str | None = None,
                tier: str = "core", en_lexical: bool = False) -> int:
        active = 0 if tier == "quarantine" else 1
        cur = c.execute(
            "INSERT INTO docs(kind, ref_id, active, ts, d0, d1, text, session_id, speaker, persona_id, scope, said_date, tier) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (kind, ref_id, active, ts, d0, d1, text, session_id, speaker, persona_id, scope, said_date, tier),
)
        did = cur.lastrowid
        c.execute("INSERT INTO docs_fts(rowid, terms) VALUES(?, ?)", (did, T.index_text(text, en_lexical=en_lexical)))
        pt = T.phonetic_index_text(text)
        if pt:
            c.execute("INSERT INTO docs_fts_phonetic(rowid, terms) VALUES(?, ?)", (did, pt))
        self.bump_docs_rev(c)
        return did

    def update_doc_text(self, c: sqlite3.Connection, doc_id: int, new_text: str, *, en_lexical: bool = False) -> None:
        """Replace a doc's text and refresh its FTS5 + phonetic indexes (clears vector for re-embedding)."""
        c.execute("UPDATE docs SET text=?, vec=NULL, vec_model=NULL WHERE id=?", (new_text, doc_id))
        c.execute("DELETE FROM docs_fts WHERE rowid=?", (doc_id,))
        c.execute("INSERT INTO docs_fts(rowid, terms) VALUES(?, ?)", (doc_id, T.index_text(new_text, en_lexical=en_lexical)))
        c.execute("DELETE FROM docs_fts_phonetic WHERE rowid=?", (doc_id,))
        pt = T.phonetic_index_text(new_text)
        if pt:
            c.execute("INSERT INTO docs_fts_phonetic(rowid, terms) VALUES(?, ?)", (doc_id, pt))
        self.bump_docs_rev(c)

    # ---------------------------------------------------------------- v2.3 ledger entities & turn cascade helpers
    _GENERIC_ENTITY = frozenset({
        "user", "the user", "assistant", "character", "speaker", "person", "someone", "people",
        "friend", "thing", "things", "place", "time", "day", "today", "yesterday", "tomorrow",
        "用户", "助手", "角色", "自己", "别人", "ユーザー", "アシスタント",
    })

    def upsert_entity(self, c: sqlite3.Connection, canonical: str, etype: str = "entity",
                      ts: float | None = None) -> int | None:
        """Normalize and upsert an entity plus safe lookup aliases into ``entities`` and ``entity_alias``."""
        raw = T.clean(canonical, 80)
        norm = re.sub(r"\s+", " ", T.normalize(raw)).strip(" .,!?;:'\"()[]{}")
        if len(norm) < 2 or norm in self._GENERIC_ENTITY or norm in T.EN_STOP:
            return None
        row = c.execute("SELECT id FROM entities WHERE norm_name=?", (norm,)).fetchone()
        if row is not None:
            eid = int(row["id"])
        else:
            nt = ts if ts is not None else time.time()
            eid = int(c.execute(
                "INSERT INTO entities(canonical, norm_name, etype, created_ts) VALUES(?,?,?,?)",
                (raw, norm, T.clean(etype or "entity", 24) or "entity", nt),
).lastrowid)
        aliases: set[str] = {norm}
        # Strip leading English articles for alias matching ("the grand canyon" -> "grand canyon").
        if norm.startswith(("the ", "a ", "an ")):
            trimmed = norm.split(" ", 1)[1].strip()
            if len(trimmed) >= 3 and trimmed not in T.EN_STOP and trimmed not in self._GENERIC_ENTITY:
                aliases.add(trimmed)
        # Add stemmed single-word English alias when meaningful (e.g. "paintings" -> "paint").
        if " " not in norm and norm.isascii() and norm.isalpha() and len(norm) >= 4:
            st = T.en_stem(norm)
            if len(st) >= 3 and st not in T.EN_STOP and st not in self._GENERIC_ENTITY:
                aliases.add(st)
        c.executemany(
            "INSERT OR IGNORE INTO entity_alias(entity_id, alias_norm) VALUES(?,?)",
            [(eid, al) for al in aliases],
)
        return eid

    def link_atom_entity(self, c: sqlite3.Connection, atom_id: int, entity_id: int) -> None:
        c.execute("INSERT OR IGNORE INTO atom_entities(atom_id, entity_id) VALUES(?,?)", (int(atom_id), int(entity_id)))

    def deactivate_chunks_for_turn(self, c: sqlite3.Connection, turn_id: int) -> int:
        """Retract all ``turn_chunks`` and their ``docs(kind='chunk')`` for a redacted/retracted turn."""
        cids = [int(r[0]) for r in c.execute(
            "SELECT id FROM turn_chunks WHERE turn_id=? AND state='active'", (int(turn_id),)
).fetchall()]
        if not cids:
            return 0
        marks = ",".join("?" * len(cids))
        c.execute(f"UPDATE turn_chunks SET state='retracted' WHERE id IN ({marks})", tuple(cids))
        for cid in cids:
            self.deactivate_doc(c, "chunk", cid)
        return len(cids)

    def retract_atoms_for_turn(self, c: sqlite3.Connection, turn_id: int, *, ts: float | None = None) -> int:
        """Deactivate any active atoms whose ONLY visible evidence turn was ``turn_id``."""
        nt = ts if ts is not None else time.time()
        rows = c.execute(
            "SELECT id, evidence_turn_id, evidence FROM atoms WHERE state='active' "
            "AND (evidence_turn_id=? OR evidence LIKE ?)",
            (int(turn_id), f"%{int(turn_id)}%"),
).fetchall()
        count = 0
        for r in rows:
            aid = int(r["id"])
            ev_ids = set(self._parse_evidence_ids(r["evidence"]))
            if r["evidence_turn_id"] is not None:
                ev_ids.add(int(r["evidence_turn_id"]))
            if int(turn_id) not in ev_ids:
                continue
            other_vis = any(
                oid != int(turn_id) and self.visible_turn_text(c, oid) is not None
                for oid in ev_ids
)
            if not other_vis:
                c.execute("UPDATE atoms SET state='retracted', updated_ts=? WHERE id=?", (nt, aid))
                self.deactivate_doc(c, "atom", aid)
                self.invalidate_topics_for_item(c, "atom", aid)
                count += 1
        return count

    def deactivate_doc(self, c: sqlite3.Connection, kind: str, ref_id: int) -> None:
        c.execute("UPDATE docs SET active=0 WHERE kind=? AND ref_id=?", (kind, ref_id))
        self.bump_docs_rev(c)

    def activate_doc(self, c: sqlite3.Connection, kind: str, ref_id: int) -> None:
        """Undo ``deactivate_doc`` (the row, its terms and its vector were kept)."""
        c.execute("UPDATE docs SET active=1 WHERE kind=? AND ref_id=?", (kind, ref_id))
        self.bump_docs_rev(c)

    @staticmethod
    def _parse_evidence_ids(evidence: Any) -> list[int]:
        if isinstance(evidence, str):
            try:
                evidence = json.loads(evidence)
            except ValueError:
                return []
        if not isinstance(evidence, list):
            return []
        return list(dict.fromkeys(
            int(x) for x in evidence if isinstance(x, int) or (isinstance(x, str) and x.isdigit())
))

    def record_evidence_links(self, c: sqlite3.Connection, item_kind: str, item_id: int, evidence: Any) -> None:
        ids = self._parse_evidence_ids(evidence)
        if not ids:
            return
        c.executemany(
            "INSERT OR IGNORE INTO evidence_links(item_kind, item_id, turn_id) VALUES(?,?,?)",
            [(item_kind, item_id, tid) for tid in ids],
)

    def log_op(self, c: sqlite3.Connection, op: str, actor: str, *, target_kind: str | None = None,
               target_id: int | None = None, detail: Any = None, ts: float | None = None) -> None:
        c.execute(
            "INSERT INTO mem_ops(ts, op, actor, target_kind, target_id, detail) VALUES(?,?,?,?,?,?)",
            (ts if ts is not None else time.time(), op, actor, target_kind, target_id,
             dumps(detail) if detail is not None and not isinstance(detail, str) else detail),
)

    def _other_active_texts_citing_turn(self, c: sqlite3.Connection, turn_id: int, *,
                                        exclude_kind: str | None = None, exclude_id: int | None = None) -> list[str]:
        texts: list[str] = []
        seen: set[tuple[str, int]] = set()
        for r in c.execute(
            "SELECT e.item_kind, e.item_id, f.text FROM evidence_links e "
            "JOIN facts f ON e.item_kind='fact' AND f.id=e.item_id "
            "WHERE e.turn_id=? AND f.state='active' AND COALESCE(f.tier,'core')='core'",
            (turn_id,),
).fetchall():
            if exclude_kind == "fact" and int(r["item_id"]) == exclude_id:
                continue
            seen.add(("fact", int(r["item_id"])))
            texts.append(r["text"])
        for r in c.execute(
            "SELECT e.item_kind, e.item_id, n.text FROM evidence_links e "
            "JOIN near_items n ON e.item_kind='near' AND n.id=e.item_id "
            "WHERE e.turn_id=? AND n.state='active' AND COALESCE(n.tier,'core')='core'",
            (turn_id,),
).fetchall():
            if exclude_kind == "near" and int(r["item_id"]) == exclude_id:
                continue
            seen.add(("near", int(r["item_id"])))
            texts.append(r["text"])
        # Fallback for rows inserted without evidence_links (e.g. direct SQL in tests)
        for tbl, ik in (("facts", "fact"), ("near_items", "near")):
            for r in c.execute(
                f"SELECT id, text, evidence FROM {tbl} WHERE state='active' AND COALESCE(tier,'core')='core' AND evidence IS NOT NULL"
).fetchall():
                key = (ik, int(r["id"]))
                if key in seen or (exclude_kind == ik and int(r["id"]) == exclude_id):
                    continue
                if turn_id in self._parse_evidence_ids(r["evidence"]):
                    seen.add(key)
                    texts.append(r["text"])
        return texts

    def _mark_turn_redacted(self, c: sqlite3.Connection, turn_id: int) -> None:
        r = c.execute("SELECT meta FROM turns WHERE id=?", (turn_id,)).fetchone()
        if r is None:
            return
        m = loads(r["meta"]) if r["meta"] else {}
        if not isinstance(m, dict):
            m = {}
        if not m.get("redacted"):
            m["redacted"] = True
            c.execute("UPDATE turns SET meta=? WHERE id=?", (dumps(m), turn_id))

    def deactivate_evidence_turns(self, c: sqlite3.Connection, evidence: Any, *,
                                  retracted_text: str | None = None,
                                  retracted_kind: str | None = None,
                                  retracted_id: int | None = None,
                                  extra_retracted_texts: list[str] | None = None) -> int:
        """Deactivate raw turn retrieval docs cited as evidence (union of ``evidence_links`` and ``evidence`` JSON)
        of a superseded or retracted item so hybrid/archive search cannot resurrect the stale wording.

        When another active core item still cites the same turn (multi-fact turn), preserve the turn doc ONLY if
        the retracted clause(s) (including merged aliases) can be cleanly split and stripped; otherwise hide the
        full turn doc so retracted secrets never leak, and always mark ``meta.redacted = True``."""
        ids = self.all_evidence_turn_ids(c, retracted_kind, retracted_id, evidence)
        if not ids:
            return 0
        all_retracted: list[str] = []
        if retracted_text:
            all_retracted.append(retracted_text)
        for et in extra_retracted_texts or ():
            if et and et not in all_retracted:
                all_retracted.append(et)
        affected = 0
        for tid in ids:
            others = self._other_active_texts_citing_turn(
                c, tid, exclude_kind=retracted_kind, exclude_id=retracted_id
)
            if not others:
                cur = c.execute("UPDATE docs SET active=0 WHERE kind='turn' AND active=1 AND ref_id=?", (tid,))
                self._mark_turn_redacted(c, tid)
                self.deactivate_chunks_for_turn(c, tid)
                if cur.rowcount:
                    self.bump_docs_rev(c)
                    affected += int(cur.rowcount)
                continue
            doc = c.execute("SELECT id, text FROM docs WHERE kind='turn' AND active=1 AND ref_id=?", (tid,)).fetchone()
            if doc is None:
                self.deactivate_chunks_for_turn(c, tid)
                continue
            masked: str | None = None
            if all_retracted:
                masked = _mask_retracted_clauses(doc["text"], all_retracted, others)
            # Always deactivate raw chunks on a redacted/masked turn so forgotten secrets never linger in chunks.
            self.deactivate_chunks_for_turn(c, tid)
            if masked is not None and masked != doc["text"]:
                self.update_doc_text(c, int(doc["id"]), masked)
                self._mark_turn_redacted(c, tid)
                affected += 1
            else:
                # Cannot safely isolate the retracted clause (e.g. unpunctuated turn or alias leak): hide whole turn.
                cur = c.execute("UPDATE docs SET active=0 WHERE id=?", (int(doc["id"]),))
                self._mark_turn_redacted(c, tid)
                if cur.rowcount:
                    self.bump_docs_rev(c)
                    affected += int(cur.rowcount)
        return affected

    # ---------------------------------------------------------------- tombstones (v2 / v2.1 / v2.2)
    def add_tombstone(self, c: sqlite3.Connection, kind: str, text: str, *, fact_key: str | None = None,
                      reason: str = "retracted", ts: float | None = None, scope: str = "forget",
                      asserted_ts: float | None = None, until_ts: float | None = None,
                      event_date: str | None = None, item_scope: str = "user",
                      persona_id: str | None = None) -> int | None:
        norm = T.normalize(text)
        if not norm:
            return None
        eff_isc = item_scope if item_scope in ("user", "persona") else "user"
        eff_pid = persona_id if eff_isc == "persona" else None
        now_t = ts if ts is not None else time.time()
        ats = asserted_ts if asserted_ts is not None else now_t
        row = c.execute(
            "SELECT id FROM tombstones WHERE active=1 AND kind=? AND norm_text=? AND scope=? "
            "AND COALESCE(event_date, '')=COALESCE(?, '') AND COALESCE(item_scope,'user')=? "
            "AND COALESCE(persona_id,'')=COALESCE(?, '')",
            (kind, norm, scope, event_date, eff_isc, eff_pid),
).fetchone()
        if row is not None:
            c.execute(
                "UPDATE tombstones SET created_ts=?, asserted_ts=MAX(COALESCE(asserted_ts, 0), ?), until_ts=? WHERE id=?",
                (now_t, ats, until_ts, row["id"]),
)
            return int(row["id"])
        cur = c.execute(
            "INSERT INTO tombstones(kind, norm_text, raw_text, fact_key, reason, created_ts, active, "
            "scope, asserted_ts, until_ts, event_date, item_scope, persona_id) VALUES(?,?,?,?,?,?,1,?,?,?,?,?,?)",
            (kind, norm, text, fact_key, reason, now_t, scope, ats, until_ts, event_date, eff_isc, eff_pid),
)
        return int(cur.lastrowid)

    def active_tombstones(self, c: sqlite3.Connection, kind: str | None = None, *,
                          now_ts: float | None = None, item_scope: str | None = None,
                          persona_id: str | None = None) -> list[sqlite3.Row]:
        nt = now_ts if now_ts is not None else time.time()
        sql = "SELECT * FROM tombstones WHERE active=1 AND (until_ts IS NULL OR until_ts >= ?) "
        args: list[Any] = [nt]
        if kind is not None:
            sql += "AND kind=? "
            args.append(kind)
        if item_scope == "persona" and persona_id:
            sql += "AND COALESCE(item_scope,'user')='persona' AND persona_id=? "
            args.append(persona_id)
        elif item_scope == "user":
            sql += "AND COALESCE(item_scope,'user')='user' "
        sql += "ORDER BY id"
        return c.execute(sql, tuple(args)).fetchall()

    def clear_tombstone(self, c: sqlite3.Connection, kind: str, text: str, *, dup_overlap: float = 0.75,
                        item_scope: str = "user", persona_id: str | None = None) -> int:
        """Lift matching tombstones in the same scope when the user explicitly re-adds a fact or plan."""
        norm = T.normalize(text)
        if not norm:
            return 0
        eff_isc = item_scope if item_scope in ("user", "persona") else "user"
        eff_pid = persona_id if eff_isc == "persona" else None
        if eff_isc == "persona" and eff_pid:
            rows = c.execute(
                "SELECT * FROM tombstones WHERE active=1 AND kind=? AND COALESCE(item_scope,'user')='persona' AND persona_id=? ORDER BY id",
                (kind, eff_pid),
).fetchall()
        else:
            rows = c.execute(
                "SELECT * FROM tombstones WHERE active=1 AND kind=? AND COALESCE(item_scope,'user')='user' ORDER BY id",
                (kind,),
).fetchall()
        cleared = 0
        for r in rows:
            if r["norm_text"] == norm or T.overlap(r["raw_text"], text) >= dup_overlap:
                c.execute("UPDATE tombstones SET active=0 WHERE id=?", (r["id"],))
                cleared += 1
        return cleared

    _PENDING_WHERE = "WHERE active=1 AND (vec_model IS NULL OR vec_model != ?) "

    def pending_vectors(self, model_id: str, limit: int) -> list[sqlite3.Row]:
        # ``INDEXED BY docs_vec`` keeps the (unchanged) vec_model predicate inside the index so only pending rows
        # are fetched from the table; without the hint SQLite walks every active row via docs_said and sorts.
        try:
            return self.q("SELECT id, text FROM docs INDEXED BY docs_vec " + self._PENDING_WHERE +
                          "ORDER BY id DESC LIMIT ?", (model_id, limit))
        except sqlite3.OperationalError as e:
            if not _missing_index_error(e):
                raise
            return self.q("SELECT id, text FROM docs " + self._PENDING_WHERE + "ORDER BY id DESC LIMIT ?",
                          (model_id, limit))

    def has_pending_vectors(self, model_id: str) -> bool:
        """Emptiness-only check of ``pending_vectors`` (same predicate and connection, LIMIT 1, no ORDER BY/text)."""
        try:
            return bool(self.q("SELECT 1 FROM docs INDEXED BY docs_vec " + self._PENDING_WHERE + "LIMIT 1",
                               (model_id,)))
        except sqlite3.OperationalError as e:
            if not _missing_index_error(e):
                raise
            return bool(self.q("SELECT 1 FROM docs " + self._PENDING_WHERE + "LIMIT 1", (model_id,)))

    def set_vectors(self, model_id: str, ids: list[int], vecs: np.ndarray) -> None:
        with self.tx() as c:
            c.executemany("UPDATE docs SET vec=?, vec_model=? WHERE id=?",
                          [(vecs[i].astype(np.float32).tobytes(), model_id, ids[i]) for i in range(len(ids))])
            self.bump_vec_rev(c)

    def vector_matrix(self, model_id: str, *, include_non_core: bool = False,
                      hot_cap: int = 0, smart_hot_fill: bool = False,
                      wait_timeout_s: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(doc ids, unit vectors) of active docs embedded with ``model_id``; cached until ``vec_rev`` changes.

        When ``hot_cap > 0`` (and ``include_non_core=False``), ALWAYS loads ALL structured core docs
        (fact/near/atom/episode/topic) unconditionally and caps ONLY raw turns/chunks at ``hot_cap``.
        When ``smart_hot_fill=True`` (v3.0), fills up to ``hot_cap`` raw turn/chunk slots prioritizing core turns
        first and then recent archived turns, keeping 50k-turn users strictly bounded while preserving full dense
        recall over smaller histories.
        Uses the dedicated WAL read-only connection (``_ro_conn`` / ``_ro_lock``) when available so foreground
        search NEVER blocks on ``self.lock`` while background writers wait on SQLite.
        Only the SELECTs run under that lock; the matrix is assembled afterwards (one ``b"".join`` +
        ``np.frombuffer``, so the returned array is READ-ONLY) and swapped into the cache under ``_vm_lock``. A
        concurrent miss on the same ``(version, vec_rev, model_id)`` snapshot waits for the build already in
        flight, and an older snapshot never overwrites a newer cache entry."""
        ro = getattr(self, "_ro_conn", None)
        conn = ro if ro is not None else self.conn
        lk = self._ro_lock if ro is not None else self.lock
        eff_cap = max(0, int(hot_cap)) if not include_non_core else 0
        eff_smart = bool(smart_hot_fill) and eff_cap > 0 and not include_non_core
        ckey = (bool(include_non_core), eff_cap, eff_smart)
        # (``Library.__new__``-built in-memory libraries, e.g. session_notes.memory_library, have no _vm_lock and no
        # in-flight table: they keep the plain build-and-cache behaviour)
        vm_lock = getattr(self, "_vm_lock", None) or nullcontext()
        inflight = getattr(self, "_vm_inflight", None)
        wait_deadline = (time.monotonic() + max(0.0, float(wait_timeout_s))) if wait_timeout_s is not None else None
        for attempt in range(3):
            wait_ev: threading.Event | None = None
            mine: tuple[tuple[int, int, str], threading.Event] | None = None
            with lk:
                r_vr = conn.execute("SELECT value FROM meta WHERE key='vec_rev'").fetchone()
                vr = int(r_vr[0]) if r_vr and str(r_vr[0]).isdigit() else 0
                # Snapshot the in-process version BEFORE reading rows: any write landing during the SELECTs bumps
                # ``version`` and/or ``vec_rev`` so the entry stored below can only miss later, never serve stale rows.
                ver = self.version
                snap = (ver, vr, model_id)
                with vm_lock:
                    vc = self._vec_cache.get(ckey)
                    if vc and vc[0] == ver and vc[1] == vr and vc[2] == model_id:
                        return vc[3], vc[4]
                    if inflight is not None:
                        cur = inflight.get(ckey)
                        if cur is not None and cur[0] == snap and attempt < 2:
                            # Its SELECTs already ran on this very snapshot (it released ``lk`` before we got it),
                            # so its arrays are exactly what we would build: wait for them outside ``lk``.
                            wait_ev = cur[1]
                        else:
                            mine = (snap, threading.Event())
                            inflight[ckey] = mine
                if wait_ev is None:
                    try:
                        rows = self._vector_rows(conn, model_id, include_non_core, eff_cap, eff_smart)
                    except BaseException:
                        self._vm_inflight_done(ckey, mine, vm_lock)
                        raise
            if wait_ev is not None:
                budget = 30.0 if wait_deadline is None else max(0.0, wait_deadline - time.monotonic())
                done = wait_ev.wait(budget)
                with vm_lock:
                    vc = self._vec_cache.get(ckey)
                if vc and vc[0] == ver and vc[1] == vr and vc[2] == model_id:
                    return vc[3], vc[4]
                if not done and wait_deadline is not None:
                    raise TimeoutError(f"vector_matrix wait exceeded {wait_timeout_s:.3f}s")
                continue        # that build failed or a newer one replaced it: re-check (the last attempt builds)
            # Outside ``_ro_lock``: event-loop fingerprint reads and other searches are never stalled by the assembly.
            try:
                if rows:
                    ids = np.array([r[0] for r in rows], dtype=np.int64)
                    mat = _stack_vec_blobs([r[1] for r in rows])
                else:
                    ids, mat = np.zeros(0, dtype=np.int64), np.zeros((0, 1), dtype=np.float32)
                with vm_lock:
                    old = self._vec_cache.get(ckey)
                    # Both counters only grow and snapshots are taken in ``lk`` order, so a slower builder holding an
                    # older snapshot must not evict a newer entry another caller stored meanwhile.
                    if old is None or old[2] != model_id or old[0] < ver or old[1] < vr:
                        self._vec_cache[ckey] = (ver, vr, model_id, ids, mat)
            finally:
                self._vm_inflight_done(ckey, mine, vm_lock)
            return ids, mat
        raise AssertionError("unreachable: the last attempt always builds")   # pragma: no cover

    def _vm_inflight_done(self, ckey: tuple[bool, int, bool],
                          mine: tuple[tuple[int, int, str], threading.Event] | None, vm_lock: Any) -> None:
        if mine is None:
            return
        with vm_lock:
            if self._vm_inflight.get(ckey) is mine:
                del self._vm_inflight[ckey]
        mine[1].set()

    @staticmethod
    def _vector_rows(conn: sqlite3.Connection, model_id: str, include_non_core: bool, eff_cap: int,
                     eff_smart: bool) -> list[Any]:
        """The ``(id, vec)`` rows ``vector_matrix`` stacks, in matrix order (caller holds the connection's lock)."""
        if include_non_core:
            return conn.execute(
                "SELECT id, vec FROM docs WHERE active=1 AND COALESCE(tier,'core') != 'quarantine' AND vec_model=?",
                (model_id,),
).fetchall()
        if eff_cap > 0:
            rows_struct = conn.execute(
                "SELECT id, vec FROM docs WHERE active=1 AND COALESCE(tier,'core') = 'core' AND vec_model=? "
                "AND kind NOT IN ('turn', 'chunk')",
                (model_id,),
).fetchall()
            if eff_smart:
                # B3 fix: 2-step index-covered ID selection (zero BLOB sorting over 50k+ archived turns!).
                # Prefer active core turns/chunks first; only touch archive tier if headroom remains.
                raw_id_rows = conn.execute(
                    "SELECT id FROM docs WHERE active=1 AND vec_model=? AND tier='core' "
                    "AND kind IN ('turn', 'chunk') ORDER BY ts DESC, id DESC LIMIT ?",
                    (model_id, eff_cap),
).fetchall()
                raw_ids = [int(r[0]) for r in raw_id_rows]
                if len(raw_ids) < eff_cap:
                    rem = eff_cap - len(raw_ids)
                    arch_id_rows = conn.execute(
                        "SELECT id FROM docs WHERE active=1 AND vec_model=? AND tier='archive' "
                        "AND kind IN ('turn', 'chunk') ORDER BY ts DESC, id DESC LIMIT ?",
                        (model_id, rem),
).fetchall()
                    raw_ids.extend(int(r[0]) for r in arch_id_rows)
                rows_raw = []
                # Batch PK lookups (<=900 IDs per SQL IN clause so SQLite max-vars limit is never exceeded)
                for i0 in range(0, len(raw_ids), 800):
                    chunk_ids = raw_ids[i0:i0 + 800]
                    marks = ",".join("?" * len(chunk_ids))
                    rows_raw.extend(conn.execute(
                        f"SELECT id, vec FROM docs WHERE id IN ({marks})",
                        tuple(chunk_ids),
).fetchall())
            else:
                rows_raw = conn.execute(
                    "SELECT id, vec FROM docs WHERE active=1 AND COALESCE(tier,'core') = 'core' AND vec_model=? "
                    "AND kind IN ('turn', 'chunk') ORDER BY ts DESC, id DESC LIMIT ?",
                    (model_id, eff_cap),
).fetchall()
            return list(rows_struct) + list(rows_raw)
        return conn.execute(
            "SELECT id, vec FROM docs WHERE active=1 AND COALESCE(tier,'core') = 'core' AND vec_model=?",
            (model_id,),
).fetchall()

    def entity_alias_index(self) -> list[tuple[str, int]]:
        """Cached list of ``(alias_norm, entity_id)`` for CJK substring entity matching (v3.0 R9/N10 fix).
        Keyed on entity_alias table cardinality so raw turn appends never invalidate the cache."""
        ro = getattr(self, "_ro_conn", None)
        conn = ro if ro is not None else self.conn
        lk = self._ro_lock if ro is not None else self.lock
        with lk:
            r_fp = conn.execute("SELECT COUNT(*), COALESCE(MAX(entity_id),0) FROM entity_alias").fetchone()
            fp = (int(r_fp[0]), int(r_fp[1])) if r_fp else (0, 0)
            ac = self._alias_cache
            if ac is not None and ac[0] == fp:
                return ac[1]
            out: list[tuple[str, int]] = []
            for r in conn.execute("SELECT alias_norm, entity_id FROM entity_alias").fetchall():
                an = str(r[0] or "")
                if len(an) >= 2 and T.has_cjk(an):
                    out.append((an, int(r[1])))
            self._alias_cache = (fp, out)
            return out

    def corpus_doc_count(self) -> int:
        """Multi-process-safe cached active non-quarantine doc count keyed on (docs_version, meta.docs_rev).
        Immune to background ``set_vectors()`` churn (which only bumps ``vec_rev``)."""
        ro = getattr(self, "_ro_conn", None)
        conn = ro if ro is not None else self.conn
        lk = self._ro_lock if ro is not None else self.lock
        with lk:
            r_dr = conn.execute("SELECT value FROM meta WHERE key='docs_rev'").fetchone()
            dr = int(r_dr[0]) if r_dr and str(r_dr[0]).isdigit() else 0
            v = getattr(self, "docs_version", 0)
            cc = self._doc_cnt_cache
            if cc is not None and cc[0] == v and cc[1] == dr:
                return cc[2]
            r = conn.execute(
                "SELECT COUNT(*) FROM docs WHERE active=1 AND COALESCE(tier,'core') != 'quarantine'"
).fetchone()
            cnt = int(r[0]) if r else 0
            self._doc_cnt_cache = (v, dr, cnt)
            return cnt

    def term_fts_df(self, term: str) -> int:
        """True corpus document frequency of a single FTS token, cached by (docs_version, meta.docs_rev, term).
        Immune to background ``set_vectors()`` churn (which only bumps ``vec_rev``)."""
        tok = (term or "").strip().lower()
        if not tok:
            return 0
        safe_tok = tok.replace('"', "")
        if not safe_tok:
            return 0
        ro = getattr(self, "_ro_conn", None)
        conn = ro if ro is not None else self.conn
        lk = self._ro_lock if ro is not None else self.lock
        with lk:
            r_dr = conn.execute("SELECT value FROM meta WHERE key='docs_rev'").fetchone()
            dr = int(r_dr[0]) if r_dr and str(r_dr[0]).isdigit() else 0
            v = getattr(self, "docs_version", 0)
            key = (v, dr, safe_tok)
            cached = self._term_df_cache.get(key)
            if cached is not None:
                return cached
            try:
                r = conn.execute("SELECT COUNT(*) FROM docs_fts WHERE docs_fts MATCH ?", (f'"{safe_tok}"',)).fetchone()
                df = int(r[0]) if r else 0
            except Exception:
                df = 0
            if len(self._term_df_cache) > 4096:
                self._term_df_cache.clear()
            self._term_df_cache[key] = df
            return df

    def doc_entities_for_ids(self, doc_ids: list[int]) -> dict[int, frozenset[int]]:
        """O(|doc_ids|) indexed lookup of ``doc_id -> frozenset[entity_id]`` strictly for candidate pool (B5 fix).
        Zero full-table scans and zero write-time cache rebuild stalls!"""
        if not doc_ids:
            return {}
        uniq = list(dict.fromkeys(int(x) for x in doc_ids))
        marks = ",".join("?" * len(uniq))
        tmp: dict[int, set[int]] = {}
        for r in self.q_read(
            f"SELECT d.id AS did, ae.entity_id AS eid "
            f"FROM docs d JOIN atom_entities ae ON ae.atom_id = d.ref_id "
            f"WHERE d.kind='atom' AND d.id IN ({marks})",
            tuple(uniq),
):
            tmp.setdefault(int(r[0]), set()).add(int(r[1]))
        return {did: frozenset(eids) for did, eids in tmp.items()}

    def visible_entity_inventory(
        self,
        *,
        persona_id: str | None = None,
        persona_scoped: bool = False,
        include_assistant: bool = False,
        include_transient: bool = False,
        include_archive: bool = False,
        exclude_session: str | None = None,
        turn_before_ts: float | None = None,
        seed_atom_ids: tuple[int, ...] = (),
        max_entities: int = 250,
) -> list[tuple[int, str, int]]:
        """Firewall-filtered ``[(entity_id, canonical, df)]`` derived ONLY from visible active atom docs (A2/N7).

        Prioritizes Stage-0 co-occurring entities and non-hub concrete entities (df <= 40) before high-DF hubs,
        and caches by ``(atoms_fp, firewall_key)`` so repeated queries avoid re-scanning!
        """
        if max_entities <= 0:
            return []
        tiers = ["core"]
        if include_transient:
            tiers.append("transient")
        if include_archive:
            tiers.append("archive")
        t_marks = ",".join("?" * len(tiers))
        clauses = [
            "d.kind='atom'",
            "d.active=1",
            "a.state='active'",
            f"COALESCE(d.tier,'core') IN ({t_marks})",
        ]
        args: list[Any] = list(tiers)
        if persona_scoped and persona_id:
            clauses.append("(COALESCE(d.scope,'user') != 'persona' OR d.persona_id = ?)")
            args.append(persona_id)
        else:
            clauses.append("COALESCE(d.scope,'user') != 'persona'")
        if include_assistant:
            clauses.append("(d.speaker != 'assistant' OR COALESCE(d.persona_id,'') = ?)")
            args.append(persona_id or "")
        else:
            clauses.append("COALESCE(d.speaker,'user') != 'assistant'")
        if turn_before_ts is not None:
            if exclude_session:
                clauses.append("(d.session_id = ? OR d.ts < ?)")
                args.extend([exclude_session, float(turn_before_ts)])
            else:
                clauses.append("d.ts < ?")
                args.append(float(turn_before_ts))

        fw_key = (
            persona_id, bool(persona_scoped), bool(include_assistant),
            bool(include_transient), bool(include_archive), exclude_session,
            turn_before_ts, tuple(sorted(set(seed_atom_ids)))[:16], int(max_entities),
)
        ro = getattr(self, "_ro_conn", None)
        conn = ro if ro is not None else self.conn
        lk = self._ro_lock if ro is not None else self.lock
        with lk:
            r_fp = conn.execute(
                "SELECT "
                "(SELECT COUNT(*)||':'||COALESCE(MAX(id),0)||':'||COALESCE(SUM(state='active'),0) FROM atoms), "
                "(SELECT COUNT(*) FROM atom_entities)"
).fetchone()
            fp = (str(r_fp[0]), int(r_fp[1])) if r_fp else ("0", 0)
            cached = self._inv_cache.get(fw_key)
            if cached is not None and cached[0] == fp:
                return list(cached[1])

            where_sql = " AND ".join(clauses)
            out_map: dict[int, tuple[int, str, int]] = {}
            # 1) Stage-0 co-occurring session/entity neighborhood (strictly inside same firewall WHERE!)
            if seed_atom_ids:
                s_ids = list(dict.fromkeys(int(x) for x in seed_atom_ids[:16]))
                s_marks = ",".join("?" * len(s_ids))
                co_rows = conn.execute(
                    "SELECT e.id, e.canonical, COUNT(DISTINCT a.id) AS df "
                    "FROM entities e "
                    "JOIN atom_entities ae ON ae.entity_id = e.id "
                    "JOIN atoms a ON a.id = ae.atom_id "
                    "JOIN docs d ON d.kind='atom' AND d.ref_id = a.id "
                    f"WHERE {where_sql} AND a.session_id IN ("
                    f"SELECT DISTINCT session_id FROM atoms WHERE id IN ({s_marks})"
                    ") GROUP BY e.id, e.canonical ORDER BY df DESC, e.id ASC LIMIT ?",
                    (*args, *s_ids, min(120, int(max_entities))),
).fetchall()
                for r in co_rows:
                    cn = str(r[1] or "").strip()
                    if cn:
                        out_map[int(r[0])] = (int(r[0]), cn, int(r[2]))

            # 2) Fill remaining slots prioritizing non-hub concrete entities (df <= 40) first, then top entities!
            rem = int(max_entities) - len(out_map)
            if rem > 0:
                rows_all = conn.execute(
                    "SELECT e.id, e.canonical, COUNT(DISTINCT a.id) AS df "
                    "FROM entities e "
                    "JOIN atom_entities ae ON ae.entity_id = e.id "
                    "JOIN atoms a ON a.id = ae.atom_id "
                    "JOIN docs d ON d.kind='atom' AND d.ref_id = a.id "
                    f"WHERE {where_sql} "
                    "GROUP BY e.id, e.canonical "
                    "ORDER BY CASE WHEN COUNT(DISTINCT a.id) <= 40 THEN 0 ELSE 1 END, df DESC, e.id ASC LIMIT ?",
                    (*args, int(max_entities) + len(out_map)),
).fetchall()
                for r in rows_all:
                    eid = int(r[0])
                    if eid in out_map:
                        continue
                    cn = str(r[1] or "").strip()
                    if cn:
                        out_map[eid] = (eid, cn, int(r[2]))
                        if len(out_map) >= int(max_entities):
                            break
            res = list(out_map.values())
            if len(self._inv_cache) > 64:
                self._inv_cache.clear()
            self._inv_cache[fw_key] = (fp, res)
            return list(res)

    def ripple_graph(self, model_id: str | None = None, *, hub_cap: int = 16) -> dict[str, Any]:
        """O(N) atom-fingerprint-cached sparse associative graph over active ``src='user'`` core atoms (v3.0 R2).

        Edges combine:
          1. Exact non-hub entity incidence (``atom <-> entity`` with exact DF in [2, ``hub_cap``], no self-join double-count).
          2. Same-session turn-ordered index (``session_id -> [(evidence_turn_id, atom_id, doc_id), ...]``) enabling
             sub-ms adjacent-turn & session-anchor rescue with ZERO O(N^2) dense matrix multiplication!
        Keyed strictly on the atoms + atom_entities fingerprint so raw turn appends NEVER trigger cache rebuilds (B3 fix).
        Stores ``(scope, persona_id)`` per atom so every query enforces full persona firewall isolation.
        """
        ro = getattr(self, "_ro_conn", None)
        conn = ro if ro is not None else self.conn
        lk = self._ro_lock if ro is not None else self.lock
        hc = max(2, int(hub_cap))
        ckey = ("v3r2", hc)
        with lk:
            r_afp = conn.execute(
                "SELECT "
                "(SELECT COUNT(*)||':'||COALESCE(MAX(id),0)||':'||COALESCE(SUM(state='active'),0)||':'||COALESCE(MAX(updated_ts),0) FROM atoms), "
                "(SELECT COUNT(*) FROM atom_entities)"
).fetchone()
            afp = (str(r_afp[0]), int(r_afp[1])) if r_afp else ("0", 0)
            gc = self._ripple_cache.get(ckey)
            if gc is not None and gc[0] == afp:
                return gc[1]
            # Load active src='user' core atoms and their doc ids (zero vector BLOBs touched!)
            a_rows = conn.execute(
                "SELECT a.id AS aid, d.id AS did, a.session_id, a.evidence_turn_id, "
                "COALESCE(a.scope,'user') AS scope, a.persona_id "
                "FROM atoms a JOIN docs d ON d.kind='atom' AND d.ref_id=a.id AND +d.active=1 "
                "WHERE a.state='active' AND a.src='user' AND COALESCE(d.tier,'core')='core'"
).fetchall()
            atom_meta: dict[int, tuple[int, str, str, str | None, int | None]] = {}
            doc_to_aid: dict[int, int] = {}
            session_atoms: dict[str, list[tuple[int, int, int]]] = {}
            for r in a_rows:
                aid = int(r["aid"])
                did = int(r["did"])
                sid = str(r["session_id"] or "")
                sc = str(r["scope"] or "user")
                pid = r["persona_id"]
                tid = int(r["evidence_turn_id"]) if r["evidence_turn_id"] is not None else None
                atom_meta[aid] = (did, sid, sc, pid, tid)
                doc_to_aid[did] = aid
                if sid:
                    session_atoms.setdefault(sid, []).append((tid if tid is not None else -1, aid, did))
            for slist in session_atoms.values():
                slist.sort()

            # Exact entity DF over active user atoms (fixes V2 self-join double-count bug!)
            ent_to_atoms: dict[int, list[int]] = {}
            atom_to_ents: dict[int, list[int]] = {}
            ent_df: dict[int, int] = {}
            if atom_meta:
                raw_e2a: dict[int, list[int]] = {}
                for er in conn.execute("SELECT atom_id, entity_id FROM atom_entities").fetchall():
                    aid = int(er[0])
                    if aid not in atom_meta:
                        continue
                    eid = int(er[1])
                    raw_e2a.setdefault(eid, []).append(aid)
                for eid, aids in raw_e2a.items():
                    df = len(aids)
                    if 2 <= df <= hc:
                        ent_df[eid] = df
                        ent_to_atoms[eid] = aids
                        for aid in aids:
                            atom_to_ents.setdefault(aid, []).append(eid)

            graph = {
                "atom_meta": atom_meta,
                "doc_to_aid": doc_to_aid,
                "ent_to_atoms": ent_to_atoms,
                "atom_to_ents": atom_to_ents,
                "ent_df": ent_df,
                "session_atoms": session_atoms,
                "sem_nbrs": {},
            }
            self._ripple_cache[ckey] = (afp, graph)
            return graph

    def docs_vectors_by_ids(self, model_id: str, doc_ids: list[int]) -> dict[int, np.ndarray]:
        """Bounded PK lookup of embeddings for a small set of candidate docs (e.g. cold-archive cosine rescore)."""
        uniq = [int(i) for i in dict.fromkeys(doc_ids) if i]
        if not uniq:
            return {}
        marks = ",".join("?" * len(uniq))
        out: dict[int, np.ndarray] = {}
        for r in self.q_read(
            f"SELECT id, vec FROM docs WHERE id IN ({marks}) AND active=1 AND vec IS NOT NULL AND vec_model=?",
            (*uniq, model_id),
):
            out[int(r["id"])] = np.frombuffer(r["vec"], dtype=np.float32)
        return out


def _missing_index_error(e: sqlite3.OperationalError) -> bool:
    msg = str(e)
    return "no such index" in msg or "no query solution" in msg


def _stack_vec_blobs(blobs: list[Any]) -> np.ndarray:
    """``np.stack`` of float32 blobs as ONE ``b"".join`` + ``np.frombuffer`` (bit-identical values, about half the
    time, read-only result). Ragged, empty or non-bytes blobs fall back to ``np.stack`` (same errors as before)."""
    try:
        lens = set(map(len, blobs))
    except TypeError:
        lens = set()
    if len(lens) == 1:
        ln = next(iter(lens))
        if ln > 0 and ln % 4 == 0 and all(type(b) is bytes for b in blobs):
            return np.frombuffer(b"".join(blobs), dtype=np.float32).reshape(len(blobs), ln // 4)
    return np.stack([np.frombuffer(b, dtype=np.float32) for b in blobs])


_CLAUSE_SPLIT = re.compile(r"(?<=[，,。；;！？!?])\s*")
_HIRA_PARTICLE_SPLIT = re.compile(r"[はがをにでとのへもや、，。！？!?:：\s]+")
_HIRA_RUN_RE = re.compile(r"[ぁ-ん]{2,}")
_HIRA_EDGE_PARTICLES = frozenset("はがをにでとのへもや")
_DISTINCTIVE_HIRA = re.compile(r"^[ぁ-ん]{2,}$")
_DISTINCTIVE_SPAN = re.compile(r"[ァ-ヶー]{2,}|[一-龯]{2,}|[a-z0-9]{2,}")
_MASK_HIRA_STOP = frozenset({
    "こと", "もの", "ところ", "ている", "ていた", "ました", "ません", "でした", "です", "ます",
    "から", "まで", "けど", "けれど", "ので", "のに", "ように", "みたい", "について", "という",
    "これ", "それ", "あれ", "どれ", "ここ", "そこ", "あそこ", "わたし", "あなた", "いる", "ある",
    "する", "なる", "できる", "ない", "だった", "てる", "てた", "てい", "して", "した",
    "ため", "よう", "とき", "ひと", "いま", "また", "でも", "ただ", "もう", "まだ", "よく", "すぐ",
    "すき", "きらい", "ほしい",
})


def _mask_tokens(text: str) -> set[str]:
    """Content terms PLUS distinctive Hiragana (>=2 chars, including words containing particle chars like 'かに'
    or 'たけのこ'), Katakana, Kanji, and ASCII spans so secrets and aliases are never missed during redaction."""
    norm = T.normalize(text or "")
    toks = set(T.content_terms(text or ""))
    for m in _DISTINCTIVE_SPAN.findall(norm):
        toks.add(m)
    for seg in _HIRA_PARTICLE_SPLIT.split(norm):
        if _DISTINCTIVE_HIRA.match(seg) and seg not in _MASK_HIRA_STOP:
            toks.add(seg)
    # Preserve contiguous Hiragana runs and copula/edge-particle-stripped stems so 2-char secrets containing
    # a particle char (e.g. '合言葉はかにです' / 'かにと入力して猫の写真を開いた') stay intact!
    _hira_copula = re.compile(r"(?:でした|ました|です|ます|だよ|だね|ですよ|ですね)$")
    for run in _HIRA_RUN_RE.findall(norm):
        bases = [run]
        stripped = _hira_copula.sub("", run)
        if stripped and stripped != run:
            bases.append(stripped)
        cands: list[str] = []
        for b in bases:
            cands.append(b)
            if len(b) >= 3 and b[0] in _HIRA_EDGE_PARTICLES:
                cands.append(b[1:])
            if len(b) >= 3 and b[-1] in _HIRA_EDGE_PARTICLES:
                cands.append(b[:-1])
            if len(b) >= 4 and b[0] in _HIRA_EDGE_PARTICLES and b[-1] in _HIRA_EDGE_PARTICLES:
                cands.append(b[1:-1])
        for cand in cands:
            if _DISTINCTIVE_HIRA.match(cand) and cand not in _MASK_HIRA_STOP:
                toks.add(cand)
    return toks


_STOP_3GRAMS = frozenset({
    "ている", "ていた", "ました", "ません", "でした", "という", "ように", "につい", "ついて",
    "けれど", "だけど", "なので", "のです", "ですね", "ですよ", "ますね", "ますが", "してい",
    "なった", "できた", "だった", "ところ", "わたし", "あなた",
})


def _char_3grams(text: str) -> set[str]:
    s = re.sub(r"[\s，,。；;！？!?、・:：\"'「」『』（）()]+", "", T.normalize(text or ""))
    if len(s) < 3:
        return set()
    return {s[i:i + 3] for i in range(len(s) - 2) if s[i:i + 3] not in _STOP_3GRAMS}


def _mask_retracted_clauses(turn_text: str, retracted_texts: list[str], keep_texts: list[str]) -> str | None:
    """Drop only clauses of ``turn_text`` matching any text in ``retracted_texts`` and not any active sibling.
    Returns None if any distinctive retracted token or unique character 3-gram (including pure-Hiragana words
    containing particle chars like 'たけのこ' or merged aliases) survives in the kept clauses."""
    parts = [p.strip() for p in _CLAUSE_SPLIT.split(turn_text or "") if p.strip()]
    if len(parts) <= 1:
        return None
    r_terms: set[str] = set()
    r_3grams: set[str] = set()
    for rt in retracted_texts:
        r_terms |= _mask_tokens(rt)
        r_3grams |= _char_3grams(rt)
    if not r_terms and not r_3grams:
        return None
    k_terms: set[str] = set()
    k_3grams: set[str] = set()
    for kt in keep_texts:
        k_terms |= _mask_tokens(kt)
        k_3grams |= _char_3grams(kt)
    kept: list[str] = []
    dropped = 0
    for p in parts:
        p_terms = _mask_tokens(p)
        p_3g = _char_3grams(p)
        hit_r = len(p_terms & r_terms) + len(p_3g & (r_3grams - k_3grams))
        hit_k = len(p_terms & k_terms)
        if hit_r > 0 and hit_k == 0:
            dropped += 1
            continue
        kept.append(p)
    if not dropped or not kept:
        return None
    result = " ".join(kept)
    rem_terms = _mask_tokens(result)
    unique_r = r_terms - k_terms
    leaked_long = [t for t in (rem_terms & unique_r) if len(t) >= 2]
    if leaked_long or (unique_r and (len(rem_terms & unique_r) / len(unique_r)) >= 0.4):
        return None
    # Character 3-gram residual guard: catches ANY Hiragana/Kanji/ASCII secret regardless of internal particles (e.g. たけのこ).
    unique_r3 = r_3grams - k_3grams
    if unique_r3 & _char_3grams(result):
        return None
    res_norm = T.normalize(result)
    for tok in unique_r:
        if (len(tok) >= 3 or _DISTINCTIVE_HIRA.match(tok)) and tok in res_norm:
            return None
    return result


def _mask_retracted_clause(turn_text: str, retracted_text: str, keep_texts: list[str]) -> str | None:
    return _mask_retracted_clauses(turn_text, [retracted_text], keep_texts)


def dumps(x: Any) -> str | None:
    return None if x is None else json.dumps(x, ensure_ascii=False)


def loads(s: str | None) -> Any:
    return None if not s else json.loads(s)
