"""Independent SQLite store (`proactive.sqlite3`) for Track B Proactive Relational Companion.

Physical isolation invariants:
- REFUSES to open `memory.sqlite3` or any DB containing V4 tables (`near_items`, `facts`, `atoms`).
- NEVER creates a V4 `memory.sqlite3` file (checks `existing_library()` before reading via V4's official `active_items()`).
- Stores ONLY read-only evidence pointers `(v4_kind, v4_ref_id)` for open threads; `withdrawn` status is irreversible.
- Uses `BEGIN IMMEDIATE` transactions + `RLock` so cross-persona 24h budget and backoff checks are atomic.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any

from alicization.harness.proactive.signals import MemoryClue

# Keep PRAGMA user_version = 1 so rollbacks to earlier V28 releases never fail with "schema version 2 > 1";
# additive tables (user_prefs) are created idempotently via CREATE TABLE IF NOT EXISTS under BEGIN IMMEDIATE.
PROACTIVE_SCHEMA_VERSION = 1

_SCHEMA_V2_SQL = """
CREATE TABLE IF NOT EXISTS user_prefs (
    user_id TEXT PRIMARY KEY,
    prefs_json TEXT NOT NULL,
    updated_ts REAL NOT NULL
);
"""

_SHARED_LOCK = threading.Lock()
_SHARED_STORES: dict[str, tuple[ProactiveStore, int]] = {}


def acquire_shared_store(path: str | Path) -> ProactiveStore:
    """Acquire a process-wide ref-counted ProactiveStore for ``path`` so concurrent sessions avoid repeated WAL/migrate."""
    key = str(Path(path).resolve())
    with _SHARED_LOCK:
        entry = _SHARED_STORES.get(key)
        if entry is not None:
            st, refcnt = entry
            _SHARED_STORES[key] = (st, refcnt + 1)
            return st
        st = ProactiveStore(path)
        _SHARED_STORES[key] = (st, 1)
        return st


def release_shared_store(store: ProactiveStore) -> None:
    """Decrement refcount for a shared ProactiveStore and close SQLite when the last owner releases it."""
    key = getattr(store, "_resolved_key", None) or str(store.path.resolve())
    to_close: ProactiveStore | None = None
    with _SHARED_LOCK:
        entry = _SHARED_STORES.get(key)
        if entry is None or entry[0] is not store:
            return
        st, refcnt = entry
        if refcnt <= 1:
            del _SHARED_STORES[key]
            to_close = st
        else:
            _SHARED_STORES[key] = (st, refcnt - 1)
    if to_close is not None:
        to_close.close()

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS relationship_state (
    user_id TEXT NOT NULL,
    persona_id TEXT NOT NULL,
    stage TEXT NOT NULL DEFAULT 'friend',
    proactive_permission TEXT NOT NULL DEFAULT 'light_checkin',
    relationship_frame TEXT NOT NULL DEFAULT 'friend',
    consecutive_rejections INTEGER NOT NULL DEFAULT 0,
    cooldown_until_ts REAL NOT NULL DEFAULT 0.0,
    cooldown_hours REAL NOT NULL DEFAULT 0.0,
    updated_ts REAL NOT NULL,
    PRIMARY KEY (user_id, persona_id)
);

CREATE TABLE IF NOT EXISTS contact_ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    persona_id TEXT NOT NULL,
    ts REAL NOT NULL,
    action TEXT NOT NULL,
    p_should_silent REAL NOT NULL,
    clue_id TEXT,
    hot_tom_cell TEXT,
    reason TEXT,
    outcome TEXT
);
CREATE INDEX IF NOT EXISTS idx_contact_user_ts ON contact_ledger (user_id, ts);
CREATE INDEX IF NOT EXISTS idx_contact_user_persona_ts ON contact_ledger (user_id, persona_id, ts);

CREATE TABLE IF NOT EXISTS open_threads (
    thread_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    persona_id TEXT NOT NULL,
    v4_kind TEXT NOT NULL,
    v4_ref_id TEXT NOT NULL,
    hot_tom_cell TEXT NOT NULL DEFAULT 'none',
    status TEXT NOT NULL DEFAULT 'open',
    expires_ts REAL NOT NULL,
    updated_ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_threads_user_persona_status ON open_threads (user_id, persona_id, status, expires_ts);

CREATE TABLE IF NOT EXISTS inner_life_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    persona_id TEXT NOT NULL,
    topic_key TEXT NOT NULL,
    summary TEXT NOT NULL,
    created_ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_inner_user_persona ON inner_life_log (user_id, persona_id, created_ts);
"""

_HIGH_EMOTION_RE = re.compile(
    r"(面试|考试|答辩|生病|住院|手术|失恋|离职|辞职|搬家|晋升|汇报|求职|offer|婚礼|生日|纪念日|"
    r"interview|exam|defense|hospital|surgery|breakup|resign|promotion|presentation|wedding|birthday|anniversary|"
    r"面接|面談|試験|入院|病気|昇進|誕生日|記念日|発表)",
    re.IGNORECASE,
)
_LOW_EMOTION_CHORE_RE = re.compile(
    r"(买牛奶|买菜|取快递|倒垃圾|缴水电|buy milk|groceries|laundry|pay bill|errand|牛乳を買|買い物)",
    re.IGNORECASE,
)


def make_thread_id(user_id: str, persona_id: str, clue_id: str) -> str:
    """Collision-free canonical thread ID regardless of colons or case."""
    key = json.dumps(
        [str(user_id or ""), str(persona_id or "").strip().lower(), str(clue_id or "").strip()],
        ensure_ascii=False,
        separators=(",", ":"),
)
    return "thr_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]


class ProactiveStore:
    """Thread-safe WAL SQLite state store strictly isolated in `proactive.sqlite3`."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._resolved_key = str(self.path.resolve())
        if self.path.name.lower() == "memory.sqlite3":
            raise ValueError("Refusing to open V4 memory.sqlite3 as ProactiveStore")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.path),
            check_same_thread=False,
            isolation_level=None,
            timeout=10.0,
)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=10000")
        self._guard_not_v4_db()
        self._migrate()

    def _guard_not_v4_db(self) -> None:
        with self._lock:
            existing = {
                r[0]
                for r in self._conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            if existing & {"near_items", "facts", "atoms", "docs_fts"}:
                self._conn.close()
                raise ValueError(f"Refusing to mutate V4 memory database at {self.path}")

    def _migrate(self) -> None:
        with self._lock:
            ver = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
            if ver > PROACTIVE_SCHEMA_VERSION:
                raise RuntimeError(
                    f"{self.path}: proactive schema version {ver} is newer than code ({PROACTIVE_SCHEMA_VERSION})"
)
            if ver < 1:
                self._conn.executescript(
                    "BEGIN IMMEDIATE;\n"
                    + _SCHEMA_SQL
                    + "\n"
                    + _SCHEMA_V2_SQL
                    + f"\nPRAGMA user_version={PROACTIVE_SCHEMA_VERSION};\nCOMMIT;"
)
            else:
                has_prefs = self._conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='user_prefs'"
).fetchone()
                if has_prefs is None:
                    self._conn.executescript("BEGIN IMMEDIATE;\n" + _SCHEMA_V2_SQL + "\nCOMMIT;")

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass

    # ------------------------------------------------------------------ relationship & backoff
    def _ensure_relationship_in_tx(self, user_id: str, persona_id: str, now: float) -> dict[str, Any]:
        pid = persona_id.strip().lower()
        row = self._conn.execute(
            "SELECT * FROM relationship_state WHERE user_id=? AND persona_id=?",
            (user_id, pid),
).fetchone()
        if row is not None:
            return dict(row)
        self._conn.execute(
            "INSERT OR IGNORE INTO relationship_state "
            "(user_id, persona_id, stage, proactive_permission, relationship_frame, "
            "consecutive_rejections, cooldown_until_ts, cooldown_hours, updated_ts) "
            "VALUES (?, ?, 'friend', 'light_checkin', 'friend', 0, 0.0, 0.0, ?)",
            (user_id, pid, now),
)
        row = self._conn.execute(
            "SELECT * FROM relationship_state WHERE user_id=? AND persona_id=?",
            (user_id, pid),
).fetchone()
        return dict(row)

    def get_relationship(self, user_id: str, persona_id: str) -> dict[str, Any]:
        pid = persona_id.strip().lower()
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM relationship_state WHERE user_id=? AND persona_id=?",
                (user_id, pid),
).fetchone()
            if row is not None:
                return dict(row)
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                res = self._ensure_relationship_in_tx(user_id, pid, now)
                self._conn.execute("COMMIT")
                return res
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def peek_relationship(self, user_id: str, persona_id: str) -> dict[str, Any] | None:
        """Read relationship row without creating a default row if none exists yet."""
        pid = persona_id.strip().lower()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM relationship_state WHERE user_id=? AND persona_id=?",
                (user_id, pid),
).fetchone()
            return dict(row) if row is not None else None

    def set_relationship(
        self,
        user_id: str,
        persona_id: str,
        *,
        stage: str | None = None,
        proactive_permission: str | None = None,
        relationship_frame: str | None = None,
) -> dict[str, Any]:
        pid = persona_id.strip().lower()
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._ensure_relationship_in_tx(user_id, pid, now)
                st = stage if stage in ("acquaintance", "friend", "close") else cur["stage"]
                pm = (
                    proactive_permission
                    if proactive_permission in ("silent", "presence_only", "light_checkin", "open_topic")
                    else cur["proactive_permission"]
)
                fr = relationship_frame if relationship_frame in ("friend", "companion") else cur["relationship_frame"]
                self._conn.execute(
                    "UPDATE relationship_state SET stage=?, proactive_permission=?, relationship_frame=?, updated_ts=? "
                    "WHERE user_id=? AND persona_id=?",
                    (st, pm, fr, now, user_id, pid),
)
                row = self._conn.execute(
                    "SELECT * FROM relationship_state WHERE user_id=? AND persona_id=?",
                    (user_id, pid),
).fetchone()
                self._conn.execute("COMMIT")
                return dict(row)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def record_rejection_backoff(
        self,
        user_id: str,
        persona_id: str,
        *,
        base_cooldown_hours: float = 24.0,
        multiplier: float = 2.0,
        max_cooldown_hours: float = 168.0,
        now_ts: float | None = None,
) -> dict[str, Any]:
        """Slow-gain / fast-decay atomic backoff: double cooldown immediately upon rejection."""
        pid = persona_id.strip().lower()
        now = float(now_ts if now_ts is not None else time.time())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._ensure_relationship_in_tx(user_id, pid, now)
                rej = int(cur["consecutive_rejections"]) + 1
                prev_cd = float(cur["cooldown_hours"] or 0.0)
                if prev_cd <= 0.0:
                    new_cd = min(max_cooldown_hours, float(base_cooldown_hours))
                else:
                    new_cd = min(max_cooldown_hours, prev_cd * float(multiplier))
                until_ts = now + new_cd * 3600.0
                self._conn.execute(
                    "UPDATE relationship_state SET consecutive_rejections=?, cooldown_hours=?, cooldown_until_ts=?, updated_ts=? "
                    "WHERE user_id=? AND persona_id=?",
                    (rej, new_cd, until_ts, now, user_id, pid),
)
                self._conn.execute("COMMIT")
                return {
                    "consecutive_rejections": rej,
                    "cooldown_hours": new_cd,
                    "cooldown_until_ts": until_ts,
                    "cooldown_multiplier": float(multiplier),
                }
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def record_warm_engagement(
        self,
        user_id: str,
        persona_id: str,
        *,
        now_ts: float | None = None,
) -> dict[str, Any]:
        """True slow trust recovery: step rejections down by 1 and halve cooldown (never instant 7d wipe"""
        pid = persona_id.strip().lower()
        now = float(now_ts if now_ts is not None else time.time())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._ensure_relationship_in_tx(user_id, pid, now)
                rej = max(0, int(cur["consecutive_rejections"]) - 1)
                prev_cd = float(cur["cooldown_hours"] or 0.0)
                new_cd = 0.0 if rej == 0 else max(0.0, prev_cd * 0.5)
                until_ts = 0.0 if rej == 0 else min(float(cur["cooldown_until_ts"] or 0.0), now + new_cd * 3600.0)
                self._conn.execute(
                    "UPDATE relationship_state SET consecutive_rejections=?, cooldown_hours=?, cooldown_until_ts=?, updated_ts=? "
                    "WHERE user_id=? AND persona_id=?",
                    (rej, new_cd, until_ts, now, user_id, pid),
)
                row = self._conn.execute(
                    "SELECT * FROM relationship_state WHERE user_id=? AND persona_id=?",
                    (user_id, pid),
).fetchone()
                self._conn.execute("COMMIT")
                return dict(row)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    # ------------------------------------------------------------------ atomic ledger & snapshot
    def snapshot_user_state_in_tx(
        self,
        user_id: str,
        persona_id: str,
        clue_ids: list[str],
        *,
        now_ts: float,
) -> dict[str, Any]:
        """Must be called inside an active lock/transaction to read authoritative persistent limits."""
        pid = persona_id.strip().lower()
        cutoff = now_ts - 86400.0
        self_24h = int(
            self._conn.execute(
                "SELECT COUNT(*) FROM contact_ledger "
                "WHERE user_id=? AND persona_id=? AND action='INITIATE' "
                "AND COALESCE(outcome,'') != 'aborted_before_emit' AND ts >= ?",
                (user_id, pid, cutoff),
).fetchone()[0]
)
        cross_24h = int(
            self._conn.execute(
                "SELECT COUNT(*) FROM contact_ledger "
                "WHERE user_id=? AND action='INITIATE' "
                "AND COALESCE(outcome,'') != 'aborted_before_emit' AND ts >= ?",
                (user_id, cutoff),
).fetchone()[0]
)
        last_row = self._conn.execute(
            "SELECT MAX(ts) FROM contact_ledger "
            "WHERE user_id=? AND action='INITIATE' AND COALESCE(outcome,'') != 'aborted_before_emit'",
            (user_id,),
).fetchone()
        last_ts = float(last_row[0]) if (last_row and last_row[0] is not None) else None
        hours_since = ((now_ts - last_ts) / 3600.0) if last_ts is not None else None
        if hours_since is not None and hours_since < 0.0:
            hours_since = 0.0

        rel_row = self._conn.execute(
            "SELECT * FROM relationship_state WHERE user_id=? AND persona_id=?",
            (user_id, pid),
).fetchone()
        rel = dict(rel_row) if rel_row is not None else None

        withdrawn_clue_ids: set[str] = set()
        for cid in clue_ids:
            if not cid:
                continue
            tid = make_thread_id(user_id, pid, cid)
            trow = self._conn.execute(
                "SELECT status FROM open_threads WHERE thread_id=?",
                (tid,),
).fetchone()
            if trow is not None and str(trow[0]).lower() == "withdrawn":
                withdrawn_clue_ids.add(cid)

        return {
            "self_24h": self_24h,
            "cross_24h": cross_24h,
            "hours_since_last_outreach": hours_since,
            "relationship": rel,
            "withdrawn_clue_ids": withdrawn_clue_ids,
        }

    def run_atomic_gate_tx(
        self,
        *,
        user_id: str,
        persona_id: str,
        clue_ids: list[str],
        now_ts: float,
        decide_fn: Any,
        tx_meta: dict[str, Any] | None = None,
) -> Any:
        """Atomically read store limits -> run gate -> persist decision/INITIATE reservation."""
        pid = persona_id.strip().lower()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                snap = self.snapshot_user_state_in_tx(user_id, pid, clue_ids, now_ts=now_ts)
                dec, persist_payload = decide_fn(snap)
                ledger_id: int | None = None
                prev_thread_status: str | None = None
                prev_thread_state: dict[str, Any] | None = None
                thread_id_used: str | None = None
                if persist_payload is not None:
                    cur = self._conn.execute(
                        "INSERT INTO contact_ledger "
                        "(user_id, persona_id, ts, action, p_should_silent, clue_id, hot_tom_cell, reason, outcome) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            user_id,
                            pid,
                            now_ts,
                            persist_payload["action"],
                            float(persist_payload["p_should_silent"]),
                            persist_payload.get("clue_id"),
                            persist_payload.get("hot_tom_cell"),
                            str(persist_payload.get("reason") or "")[:240],
                            str(persist_payload.get("outcome") or "none"),
),
)
                    ledger_id = int(cur.lastrowid) if cur.lastrowid is not None else None
                    thr = persist_payload.get("thread")
                    if thr is not None:
                        thread_id_used = thr["thread_id"]
                        prev_row = self._conn.execute(
                            "SELECT status, hot_tom_cell, expires_ts FROM open_threads WHERE thread_id=?",
                            (thread_id_used,),
).fetchone()
                        prev_thread_status = str(prev_row[0]) if prev_row is not None else None
                        prev_thread_state = (
                            {
                                "status": str(prev_row[0]),
                                "hot_tom_cell": str(prev_row[1]),
                                "expires_ts": float(prev_row[2]),
                            }
                            if prev_row is not None
                            else None
)
                        self._upsert_thread_in_tx(
                            thread_id=thread_id_used,
                            user_id=user_id,
                            persona_id=pid,
                            v4_kind=thr["v4_kind"],
                            v4_ref_id=thr["v4_ref_id"],
                            hot_tom_cell=thr["hot_tom_cell"],
                            status=thr["status"],
                            ttl_hours=thr.get("ttl_hours", 72.0),
                            now_ts=now_ts,
)
                self._conn.execute("COMMIT")
                if tx_meta is not None:
                    tx_meta["ledger_id"] = ledger_id
                    tx_meta["thread_id"] = thread_id_used
                    tx_meta["prev_thread_status"] = prev_thread_status
                    tx_meta["prev_thread_state"] = prev_thread_state if thread_id_used else None
                return dec
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def reserve_cold_greeting_tx(
        self,
        *,
        user_id: str,
        persona_id: str,
        now_ts: float,
        max_cross_24h: int,
        max_self_24h: int,
        min_cooldown_s: float,
        clue_id: str,
) -> dict[str, Any]:
        """Atomically verify 24h caps, persisted cooldown, and backoff, then insert a 'reserved' cold greeting."""
        pid = (persona_id or "").strip().lower()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                snap = self.snapshot_user_state_in_tx(user_id, pid, [], now_ts=now_ts)
                if snap["cross_24h"] >= int(max_cross_24h) or snap["self_24h"] >= int(max_self_24h):
                    self._conn.execute("COMMIT")
                    return {"ok": False, "reason": "daily_cap_reached"}
                rel = snap["relationship"] or {}
                if float(rel.get("cooldown_until_ts") or 0.0) > now_ts:
                    self._conn.execute("COMMIT")
                    return {"ok": False, "reason": "rejection_cooldown"}
                hrs = snap["hours_since_last_outreach"]
                if hrs is not None and (hrs * 3600.0) < float(min_cooldown_s):
                    self._conn.execute("COMMIT")
                    return {"ok": False, "reason": "cold_greeting_cooldown"}
                cur = self._conn.execute(
                    "INSERT INTO contact_ledger "
                    "(user_id, persona_id, ts, action, p_should_silent, clue_id, hot_tom_cell, reason, outcome) "
                    "VALUES (?, ?, ?, 'INITIATE', 0.1, ?, 'cold_greeting', 'cold_greeting_idle', 'reserved')",
                    (user_id, pid, now_ts, clue_id),
)
                ledger_id = int(cur.lastrowid) if cur.lastrowid is not None else None
                self._conn.execute("COMMIT")
                return {"ok": True, "ledger_id": ledger_id}
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def mark_delivery_outcome(self, ledger_id: int | None, outcome: str) -> bool:
        """Transition a contact_ledger row (e.g. 'reserved' -> 'delivered')."""
        if ledger_id is None:
            return False
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.execute(
                    "UPDATE contact_ledger SET outcome=? WHERE id=? AND COALESCE(outcome,'') != 'aborted_before_emit'",
                    (str(outcome), int(ledger_id)),
)
                self._conn.execute("COMMIT")
                return cur.rowcount > 0
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def abort_reservation(
        self,
        ledger_id: int | None,
        *,
        thread_id: str | None = None,
        prev_thread_status: str | None = None,
        prev_thread_state: dict[str, Any] | None = None,
        reason: str = "cancelled_before_emit",
) -> bool:
        """Release a still-reserved INITIATE row if cancelled before any voice/event reached the user."""
        if ledger_id is None:
            return False
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.execute(
                    "UPDATE contact_ledger SET outcome='aborted_before_emit', reason=? "
                    "WHERE id=? AND outcome='reserved'",
                    (str(reason)[:240], int(ledger_id)),
)
                aborted = cur.rowcount > 0
                if aborted and thread_id:
                    eff_status = (
                        prev_thread_state.get("status")
                        if isinstance(prev_thread_state, dict)
                        else prev_thread_status
)
                    if eff_status is None:
                        self._conn.execute(
                            "DELETE FROM open_threads WHERE thread_id=? AND status='initiated'",
                            (thread_id,),
)
                    elif eff_status != "withdrawn":
                        if isinstance(prev_thread_state, dict) and "hot_tom_cell" in prev_thread_state and "expires_ts" in prev_thread_state:
                            self._conn.execute(
                                "UPDATE open_threads SET status=?, hot_tom_cell=?, expires_ts=? "
                                "WHERE thread_id=? AND status='initiated'",
                                (
                                    str(eff_status),
                                    str(prev_thread_state["hot_tom_cell"]),
                                    float(prev_thread_state["expires_ts"]),
                                    thread_id,
),
)
                        else:
                            self._conn.execute(
                                "UPDATE open_threads SET status=? WHERE thread_id=? AND status='initiated'",
                                (str(eff_status), thread_id),
)
                self._conn.execute("COMMIT")
                return aborted
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_user_prefs(self, user_id: str) -> dict[str, Any]:
        """Read persisted per-user proactive settings (e.g. mode='off', dnd=True), or {} if unset."""
        uid = (user_id or "").strip()
        if not uid:
            return {}
        with self._lock:
            row = self._conn.execute(
                "SELECT prefs_json FROM user_prefs WHERE user_id=?",
                (uid,),
).fetchone()
            if row is None:
                return {}
            try:
                obj = json.loads(str(row[0]))
                return obj if isinstance(obj, dict) else {}
            except Exception:
                return {}

    def save_user_prefs(self, user_id: str, prefs: dict[str, Any], *, now_ts: float | None = None) -> None:
        """Persist per-user proactive settings atomically so 'off'/DND survives reconnects and restarts."""
        uid = (user_id or "").strip()
        if not uid or not isinstance(prefs, dict):
            return
        now = float(now_ts if now_ts is not None else time.time())
        blob = json.dumps(prefs, ensure_ascii=False, sort_keys=True)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "INSERT INTO user_prefs (user_id, prefs_json, updated_ts) VALUES (?, ?, ?) "
                    "ON CONFLICT(user_id) DO UPDATE SET prefs_json=excluded.prefs_json, updated_ts=excluded.updated_ts",
                    (uid, blob, now),
)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def log_decision(
        self,
        *,
        user_id: str,
        persona_id: str,
        action: str,
        p_should_silent: float,
        clue_id: str | None = None,
        hot_tom_cell: str | None = None,
        reason: str | None = "",
        outcome: str = "none",
        ts: float | None = None,
) -> int:
        pid = (persona_id or "").strip().lower()
        now = float(ts if ts is not None else time.time())
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO contact_ledger (user_id, persona_id, ts, action, p_should_silent, clue_id, hot_tom_cell, reason, outcome) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (user_id, pid, now, action, float(p_should_silent), clue_id, hot_tom_cell, str(reason or "")[:240], outcome),
)
            return int(cur.lastrowid)

    def count_initiations_24h(
        self,
        user_id: str,
        *,
        persona_id: str | None = None,
        now_ts: float | None = None,
) -> int:
        now = float(now_ts if now_ts is not None else time.time())
        cutoff = now - 86400.0
        with self._lock:
            if persona_id is None:
                row = self._conn.execute(
                    "SELECT COUNT(*) FROM contact_ledger WHERE user_id=? AND action='INITIATE' "
                    "AND COALESCE(outcome,'') != 'aborted_before_emit' AND ts >= ?",
                    (user_id, cutoff),
).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT COUNT(*) FROM contact_ledger WHERE user_id=? AND persona_id=? AND action='INITIATE' "
                    "AND COALESCE(outcome,'') != 'aborted_before_emit' AND ts >= ?",
                    (user_id, persona_id.strip().lower(), cutoff),
).fetchone()
            return int(row[0])

    # ------------------------------------------------------------------ open threads (irreversible withdrawn)
    def _upsert_thread_in_tx(
        self,
        *,
        thread_id: str,
        user_id: str,
        persona_id: str,
        v4_kind: str,
        v4_ref_id: str,
        hot_tom_cell: str = "none",
        status: str = "open",
        ttl_hours: float = 72.0,
        now_ts: float,
) -> None:
        # Once withdrawn, status can NEVER be resurrected back to open/initiated!
        self._conn.execute(
            "INSERT INTO open_threads "
            "(thread_id, user_id, persona_id, v4_kind, v4_ref_id, hot_tom_cell, status, expires_ts, updated_ts) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(thread_id) DO UPDATE SET "
            "hot_tom_cell=excluded.hot_tom_cell, "
            "status=CASE WHEN open_threads.status='withdrawn' THEN 'withdrawn' ELSE excluded.status END, "
            "expires_ts=excluded.expires_ts, updated_ts=excluded.updated_ts",
            (
                thread_id,
                user_id,
                persona_id.strip().lower(),
                v4_kind,
                str(v4_ref_id),
                hot_tom_cell,
                status,
                now_ts + ttl_hours * 3600.0,
                now_ts,
),
)

    def upsert_open_thread(
        self,
        *,
        thread_id: str,
        user_id: str,
        persona_id: str,
        v4_kind: str,
        v4_ref_id: str,
        hot_tom_cell: str = "none",
        status: str = "open",
        ttl_hours: float = 72.0,
        now_ts: float | None = None,
) -> None:
        now = float(now_ts if now_ts is not None else time.time())
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._upsert_thread_in_tx(
                    thread_id=thread_id,
                    user_id=user_id,
                    persona_id=persona_id,
                    v4_kind=v4_kind,
                    v4_ref_id=v4_ref_id,
                    hot_tom_cell=hot_tom_cell,
                    status=status,
                    ttl_hours=ttl_hours,
                    now_ts=now,
)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def mark_thread_withdrawn(self, thread_id: str, *, now_ts: float | None = None) -> None:
        now = float(now_ts if now_ts is not None else time.time())
        with self._lock:
            self._conn.execute(
                "UPDATE open_threads SET status='withdrawn', updated_ts=? WHERE thread_id=?",
                (now, thread_id),
)

    def is_thread_withdrawn(self, thread_id: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT status FROM open_threads WHERE thread_id=?",
                (thread_id,),
).fetchone()
            return bool(row is not None and str(row[0]).lower() == "withdrawn")

    def list_open_threads(
        self,
        user_id: str,
        *,
        persona_id: str,
        now_ts: float | None = None,
) -> list[dict[str, Any]]:
        """List open threads strictly scoped to (user_id, persona_id)."""
        pid = (persona_id or "").strip().lower()
        if not pid:
            return []
        now = float(now_ts if now_ts is not None else time.time())
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM open_threads WHERE user_id=? AND persona_id=? AND status='open' AND expires_ts > ? "
                "ORDER BY updated_ts DESC",
                (user_id, pid, now),
).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------ inner-life consistency log
    def log_inner_life(
        self,
        user_id: str,
        persona_id: str,
        topic_key: str,
        summary: str,
        *,
        now_ts: float | None = None,
) -> None:
        now = float(now_ts if now_ts is not None else time.time())
        with self._lock:
            self._conn.execute(
                "INSERT INTO inner_life_log (user_id, persona_id, topic_key, summary, created_ts) VALUES (?, ?, ?, ?, ?)",
                (user_id, persona_id.strip().lower(), topic_key[:64], summary[:240], now),
)

    def recent_inner_life(self, user_id: str, persona_id: str, limit: int = 5) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM inner_life_log WHERE user_id=? AND persona_id=? ORDER BY created_ts DESC LIMIT ?",
                (user_id, persona_id.strip().lower(), int(limit)),
).fetchall()
            return [dict(r) for r in rows]


def _estimate_clue_scores(text: str, status: str, days_delta: int) -> tuple[float, float]:
    """Compute realistic non-constant (urgency, emotional_weight) from event proximity & content."""
    st = (status or "").strip().lower()
    if abs(days_delta) == 0:
        urg = 0.72 if st == "upcoming" else 0.62
    elif abs(days_delta) == 1:
        urg = 0.64 if st == "upcoming" else 0.54
    elif abs(days_delta) <= 3:
        urg = 0.50
    elif abs(days_delta) <= 7:
        urg = 0.35
    else:
        urg = 0.20

    if _LOW_EMOTION_CHORE_RE.search(text):
        ew = 0.28
        urg = min(urg, 0.35)
    elif _HIGH_EMOTION_RE.search(text):
        ew = 0.82
    else:
        ew = 0.52
    return round(urg, 3), round(ew, 3)


def read_v4_near_clues_readonly(
    memory_store: Any,
    user_id: str,
    *,
    persona_id: str,
    now: datetime | None = None,
    limit: int = 8,
    only_if_open: bool = False,
) -> list[MemoryClue]:
    """Strictly read-only bridge from frozen Memory V4.1 `active_items()` into proactive clues.

    Guarantees:
    - ZERO DB creation for new users (`existing_library()` checked first; returns `[]` if absent).
    - When ``only_if_open=True`` (used by live ``ProactiveScheduler``), inspects ONLY libraries already open
      in ``memory_store._libs`` under ``_libs_lock`` so cold disk DBs are NEVER opened and ``_kick()``
      embedding backfill NEVER fires.
    - Delegates to V4's official `active_items(..., include_transient=False, persona_id=pid, persona_scoped=True)`,
      honoring tier='core', expiration cutoff, and V4's persona-scope whitelist.
    - Catches `sqlite3.OperationalError` fail-closed -> `[]`.
    """
    pid = (persona_id or "").strip().lower()
    if memory_store is None or not pid:
        return []
    try:
        if only_if_open:
            uid = user_id or getattr(getattr(memory_store, "cfg", None), "default_user", "default")
            libs = getattr(memory_store, "_libs", None)
            lock = getattr(memory_store, "_libs_lock", None)
            if not isinstance(libs, dict):
                return []
            if lock is not None:
                with lock:
                    lib = libs.get(uid)
            else:
                lib = libs.get(uid)
            if lib is None:
                return []
        else:
            lib = memory_store.existing_library(user_id)
            if lib is None:
                return []
        rows = memory_store.active_items(
            user_id,
            now=now,
            include_transient=False,
            persona_id=pid,
            persona_scoped=True,
            limit=max(32, int(limit) * 4),
)
    except (sqlite3.OperationalError, OSError):
        return []

    today = memory_store._now(now).date() if hasattr(memory_store, "_now") else (now.date() if now else date.today())
    clues: list[MemoryClue] = []
    for rd in rows:
        scope = str(rd.get("scope") or "user").strip().lower()
        r_pid = str(rd.get("persona_id") or "").strip().lower() or None
        # Double-enforce V4 whitelist: reject scope=='persona' with empty persona_id or mismatched persona
        if scope == "persona" and r_pid != pid:
            continue
        if scope not in ("user", "persona"):
            continue
        speaker = str(rd.get("speaker") or "").strip().lower()
        verified = speaker.startswith("user")
        retracted = str(rd.get("state") or "active").strip().lower() != "active"
        text = str(rd.get("text") or "").strip()
        if not text:
            continue

        ev_date_str = str(rd["event_date"]).strip() if rd.get("event_date") else None
        days_delta = 0
        if ev_date_str:
            try:
                ev_d = date.fromisoformat(ev_date_str[:10])
                days_delta = (ev_d - today).days
            except ValueError:
                days_delta = 0

        urg, ew = _estimate_clue_scores(text, str(rd.get("status") or ""), days_delta)
        clues.append(
            MemoryClue(
                id=f"near:{rd['id']}",
                kind="near",
                text=text,
                event_date=ev_date_str,
                days_delta=days_delta,
                scope=scope,
                persona_id=r_pid,
                source_verified=verified,
                retracted=retracted,
                urgency=urg,
                emotional_weight=ew,
)
)
        if len(clues) >= limit:
            break
    return clues
