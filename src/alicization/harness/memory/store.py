"""MemoryStore: per-user libraries, write paths, hybrid retrieval under a time budget, preload, consolidation.

Calls (thread-safe; the blocking ones have ``a*`` asyncio wrappers that run in a worker thread):

  begin_session(session_id, user_id, language)      bind a session to a user library (else: default user)
  append_turn(session_id, role, text, ts, meta)     working log: transcribed user turns, played assistant turns
  end_session(session_id, ts)                       mark ended (consolidate afterwards)
  save(fact, source, user_id=...)                   explicit "remember this"
  search(query, k, budget_ms, user_id=...)          -> list[MemoryHit]   (keyword + vector, RRF, time boost)
  preload(user_id)                                  -> MemoryBlock (profile, upcoming, last summaries, address)
  consolidate(session_id)                           utility LLM -> facts / near-term items / episode summary
  close()

Retrieval: FTS5 keyword candidates (text.terms bigrams, bm25) and vector candidates (cosine >= min_sim over
the user's embedded docs, brute force in numpy) are fused by reciprocal rank (score = w_kind * sum 1/(rrf_k +
rank)), multiplied by ``time_boost`` when the doc's date lies in the date range the query names. The query
embedding is computed in a worker thread while the keyword search runs; if it is not ready before the budget
ends the search returns keyword-only results (``last_search['mode'] == 'keyword-fallback'``) and the late
vector is cached for the next time. Docs are embedded asynchronously by a background thread.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import os
import re
import queue
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from alicization.brain.persona import MemoryBlock
from alicization.harness.memory import gate as G
from alicization.harness.memory import text as T
from alicization.harness.memory.config import MemoryConfig
from alicization.harness.memory.consolidate import (FACT_KEYS, SINGLE_KEYS, Applier, build_messages,
                                                     expire_cutoff, resolve_prompt)
from alicization.harness.llm_gate import GATE, BusyDeferred, CoolingDown, host_of, is_api_failure
from alicization.harness.memory.db import Library, _missing_index_error, dumps, loads, user_dir_name
from alicization.harness.memory.embed import make_embedder

log = logging.getLogger("memory")

SCRATCH = "rolling:"        # source prefix of what a rolling pass writes under session.final_pass independent

_NONFACTUAL_TURN_RE = re.compile(
    r"(?:(?:你自己|你最|你平时|你喜欢|你讨厌|你是|あなた(?:自身)?|きみ|君は).{0,24}[?？]\s*$)"
    r"|(?:(?:叫什么(?:名字)?|是什么|哪家|哪个|哪里|几点|哪天)来着[?？]?\s*$)"
    r"|(?:(?:记得|覚えている|覚えてる).{0,12}[?？]\s*$)",
    re.I,
)


def _matrix_args(rc: Any, include_non_core: bool = False) -> dict[str, Any]:
    """The exact ``Library.vector_matrix`` kwargs ``search()`` uses, so the embed-thread prewarm fills the same key."""
    return {
        "include_non_core": bool(include_non_core),
        "hot_cap": (rc.hot_vec_cap if rc.adaptive_vec else 0),
        "smart_hot_fill": rc.smart_hot_fill,
    }


# No-eligible fast path bounds (V28 hot path). Stores with at least this many active docs skip the fast path
# (always lossless: it only ever skips work whose result is provably []), so every probe below touches at most
# about this many index entries however long the user's archived history is.
_ELIGIBLE_PROBE_MAX_ACTIVE = 2048
_ELIGIBLE_QUICK_ROWS = 64   # docs_ref rows the quick-accept probe of the plain kinds may look at


def _q_read_indexed(lib: Library, index: str, sql: str, args: tuple) -> list[Any]:
    """``lib.q_read`` with ``{IDX}`` -> ``INDEXED BY <index>`` (a fixed, bounded plan whatever sqlite_stat1 says),
    retried without the hint when the index is missing (older or hand-edited schema)."""
    try:
        return lib.q_read(sql.replace("{IDX}", f"INDEXED BY {index}"), args)
    except sqlite3.OperationalError as e:
        if not _missing_index_error(e):
            raise
        return lib.q_read(sql.replace("{IDX}", ""), args)


def _is_nonfactual_turn(text: str) -> bool:
    """Raw user turns that are pure questions about the character or recall-meta questions carry no user facts."""
    s = (text or "").strip()
    if not s or len(s) > 48:
        return False
    return bool(_NONFACTUAL_TURN_RE.search(s))

LABELS = {
    "ja": {"name": "名前", "address": "呼び方", "occupation": "仕事", "residence": "住まい", "family": "家族・身近な人",
           "pets": "ペット", "likes": "好き", "dislikes": "苦手", "routines": "習慣", "interests": "興味",
           "goals": "目標", "health": "体のこと", "care": "気をつけること", "other": "その他",
           "ongoing": "進行中", "user": "ユーザーが言った", "assistant": "{name}が言った", "episode": "の会話",
           "fact": "ユーザーについて", "near": "予定", "topic": "トピック"},
    "zh": {"name": "名字", "address": "称呼", "occupation": "工作", "residence": "住处", "family": "家人和身边的人",
           "pets": "宠物", "likes": "喜欢", "dislikes": "不喜欢", "routines": "习惯", "interests": "兴趣",
           "goals": "目标", "health": "身体", "care": "注意", "other": "其他",
           "ongoing": "进行中", "user": "用户说的", "assistant": "{name}说的", "episode": "的对话",
           "fact": "关于用户", "near": "安排", "topic": "主题"},
    "en": {"name": "Name", "address": "Call them", "occupation": "Work", "residence": "Lives", "family": "Family and friends",
           "pets": "Pets", "likes": "Likes", "dislikes": "Dislikes", "routines": "Routines", "interests": "Interests",
           "goals": "Goals", "health": "Health", "care": "Keep in mind", "other": "Other",
           "ongoing": "ongoing", "user": "the user said", "assistant": "{name} said", "episode": " conversation",
           "fact": "about the user", "near": "plan", "topic": "topic"},
}
_KEY_ORDER = {k: i for i, k in enumerate(("name", "address", "occupation", "residence", "family", "pets", "likes",
                                         "dislikes", "interests", "routines", "goals", "health", "care", "other"))}
_EN_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

# Explicit non-BLOB doc columns for search() SQL queries so we NEVER load 1,536-byte vec BLOBs unnecessarily (v3.0 M1).
_DOC_COLS = (
    "docs.id, docs.kind, docs.ref_id, docs.text, docs.ts, docs.d0, docs.d1, "
    "docs.session_id, docs.speaker, docs.active, docs.persona_id, docs.scope, "
    "docs.said_date, docs.tier, docs.hit_count"
)
_REL_TIME_IN_TEXT = re.compile(
    r"\b(?:last\s+(?:year|month|week|weekend|spring|summer|fall|autumn|winter)|"
    r"next\s+(?:year|month|week|weekend|spring|summer|fall|autumn|winter)|"
    r"(?:a\s+few|(?:a\s+)?couple(?:\s+of)?|\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:days?|weeks?|months?|years?)\s+ago|"
    r"yesterday|tomorrow|recently)\b",
    re.I,
)
_REACTION_ONLY_RE = re.compile(
    r"^(?:(?:oh|ah|wow|yeah|yes|yep|nope|no|haha|hehe|lol|lmao|aww|aw|nice|cool|awesome|great|amazing|wonderful|"
    r"sweet|true|totally|definitely|thanks|thank\s+you|bye|goodbye|see\s+you|good\s+night|sounds\s+good|same\s+here|"
    r"good\s+luck|congrats|congratulations|that'?s\s+(?:so\s+)?(?:awesome|great|cool|nice|amazing|sweet|wonderful))[\s,!.~]*)+$",
    re.I,
)
# N1 fix: CJK sentence-ending punctuation needs no following whitespace!
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])|\n+")
_PROPER_MID_RE = re.compile(r"\s+[A-Z][a-z]{2,}")


def _is_reaction_or_question_turn(text: str) -> bool:
    """True when a raw turn is purely an exclamation/backchannel reaction or short fact-free question (v4.1 F3/N11)."""
    s = (text or "").strip()
    if not s:
        return True
    if _REACTION_ONLY_RE.match(s):
        return True
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(s) if p.strip()]
    if not parts:
        return True
    for p in parts:
        if _REACTION_ONLY_RE.match(p):
            continue
        # N11 fix: Only treat a question as non-factual when short (<=8 words / <=24 CJK chars) and lacking digits/proper nouns!
        if p.endswith(("?", "？")):
            words = p.split()
            if len(words) <= 8 and len(p) <= 64 and not any(ch.isdigit() for ch in p) and not _PROPER_MID_RE.search(p):
                continue
        return False
    return True


_USER_POSS_RE = re.compile(r"\bthe\s+user(?:'s|’s)\b", re.I)
_USER_SUBJ_RE = re.compile(
    r"\bthe\s+user\b(?!\s+(?:manual|guide|interface|experience|account|name|id|profile|data|input|prompt|setting|story|base|group|agent|token|key|password)\b)",
    re.I,
)
_ASST_POSS_RE = re.compile(r"\bthe\s+assistant(?:'s|’s)\b", re.I)
# N3 fix: Negative lookahead so job titles ("the assistant manager/coach/professor/director...") are NEVER rewritten!
_ASST_SUBJ_RE = re.compile(
    r"\bthe\s+assistant\b(?!\s+(?:manager|coach|professor|director|principal|editor|teacher|chef|producer|librarian|secretary|nurse|doctor|engineer|designer|buyer|attorney|dean|curator|editor-in-chief)\b)",
    re.I,
)


def _apply_perspective(text: str, display_name: str | None, *, assistant_name: str | None = None) -> str:
    """Replace generic 'The user' / 'the user's' (and optional 'the assistant') with explicit names (v3.0/v4.1 F3).
    Uses lambda replacement (backslash-safe) and collapses 'The user <Name>' -> '<Name>' without doubling."""
    if not text:
        return text
    out = text
    if display_name and display_name.strip():
        dn = display_name.strip()
        out = re.sub(rf"\bthe\s+user\s+{re.escape(dn)}\b", lambda _m: dn, out, flags=re.I)
        out = _USER_POSS_RE.sub(lambda _m: f"{dn}'s", out)
        out = _USER_SUBJ_RE.sub(lambda _m: dn, out)
    if assistant_name and assistant_name.strip():
        an = assistant_name.strip()
        out = re.sub(rf"\bthe\s+assistant\s+{re.escape(an)}\b", lambda _m: an, out, flags=re.I)
        out = _ASST_POSS_RE.sub(lambda _m: f"{an}'s", out)
        out = _ASST_SUBJ_RE.sub(lambda _m: an, out)
    return out


def md(d: date, lang: str) -> str:
    if lang == "en":
        return f"{_EN_MONTHS[d.month - 1]} {d.day}"
    return f"{d.month}月{d.day}日"


@dataclass
class MemoryHit:
    kind: str                 # fact | near | episode | turn | atom | chunk | topic
    text: str
    score: float
    doc_id: int
    ref_id: int
    speaker: str | None = None
    session_id: str | None = None
    ts: float = 0.0
    date: str | None = None   # event date (near/atom), session date (episode)
    sim: float | None = None
    fts_rank: int | None = None
    vec_rank: int | None = None
    said_date: str | None = None
    time_text: str | None = None
    subject: str | None = None
    atype: str | None = None
    full_dates: bool = False
    # v3.0 Evidence Card & perspective rendering metadata (empty/off by default for legacy backward compatibility)
    evidence_turn_id: int | None = None
    card_extras: tuple[str, ...] = ()
    quote_snippet: str | None = None
    display_name: str | None = None
    v3_time_reconcile: bool = False
    # v4.0 anti-memory-tax neighbor turn context & anti-double-date rendering
    neighbor_context: str | None = None
    v4_date_render: bool = False
    v41_render: bool = False

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def line(self, lang: str = "ja", character_name: str = "アリス", tz: str = "Asia/Tokyo", *,
             full_dates: bool | None = None, display_name: str | None = None) -> str:
        """One rendered line for the prompt's retrieved-memory block (speaker is always explicit)."""
        L = LABELS.get(lang, LABELS["ja"])
        use_full = self.full_dates if full_dates is None else full_dates
        eff_disp = display_name if display_name is not None else self.display_name
        d = T.parse_iso_date(self.date) or T.parse_iso_date(self.said_date) or datetime.fromtimestamp(self.ts, ZoneInfo(tz)).date()
        d_str = d.isoformat() if use_full else md(d, lang)
        sep = ", " if lang == "en" else "、"
        # N3: Only rewrite structured memory texts (atom/fact/near/episode/topic); NEVER rewrite raw turn/chunk quotes!
        rewrite_body = bool((eff_disp or self.v41_render) and self.speaker != "assistant" and self.kind not in ("turn", "chunk"))
        asst_rep = character_name if (self.v41_render and character_name) else None
        body = _apply_perspective(self.text, eff_disp, assistant_name=asst_rep) if rewrite_body else self.text
        # N10 fix: Apply reconcile_en_last_week_range ONLY on structured cards (NEVER raw turns/chunks!) with explicit said_date!
        if self.v41_render and lang == "en" and self.kind not in ("turn", "chunk") and self.said_date:
            sd_rec = T.parse_iso_date(self.said_date)
            body = T.reconcile_en_last_week_range(body, sd_rec)
        if self.card_extras:
            extras = [
                (_apply_perspective(x, eff_disp, assistant_name=asst_rep) if rewrite_body else x)
                for x in self.card_extras
            ]
            if self.v41_render and lang == "en" and self.kind not in ("turn", "chunk") and self.said_date:
                sd_rec = T.parse_iso_date(self.said_date)
                extras = [T.reconcile_en_last_week_range(x, sd_rec) for x in extras]
            body = body + ("; " if lang == "en" else "；") + ("; " if lang == "en" else "；").join(extras)
        if self.quote_snippet:
            q_label = "quote" if lang == "en" else "原话"
            body = f'{body} [{q_label}: "{self.quote_snippet}"]'
        if self.neighbor_context:
            n_label = "nearby" if lang == "en" else "邻轮"
            body = f'{body} [{n_label}: "{self.neighbor_context}"]'

        if self.kind == "atom":
            ev = self.date
            sd = self.said_date
            # Precompute unresolved period glosses strictly over this atom's own text + time_text
            unres_glosses: list[str] = []
            if self.v4_date_render:
                sd_d2 = T.parse_iso_date(sd)
                if sd_d2 is not None and (not ev or ev == sd):
                    atom_gloss_src = (self.text or "") + (" " + self.time_text if self.time_text else "")
                    pgs = T.period_glosses(atom_gloss_src, sd_d2, lang=lang, v41=self.v41_render)
                    for sf, rv in pgs:
                        if rv.lower() in body.lower():
                            continue
                        # Also skip if the resolved target year / YYYY-MM (after '=' when present) is already in atom text
                        rv_target = rv.rsplit("=", 1)[-1].strip() if "=" in rv else rv
                        ym_m = re.search(r"\b(?:19|20)\d{2}(?:-\d{2})?\b", rv_target)
                        if ym_m and ym_m.group(0) in (self.text or ""):
                            continue
                        unres_glosses.append(f"{sf} = {rv}")
            if self.v3_time_reconcile:
                sd_d = T.parse_iso_date(sd)
                ev_d = T.parse_iso_date(ev)
                sd_fmt = T.format_iso_date(sd_d, lang, show_weekday=True) if sd_d else (sd or "")
                ev_fmt = T.format_iso_date(ev_d, lang, show_weekday=True) if ev_d else (ev or "")
                if ev and sd and ev != sd:
                    if lang == "en":
                        if self.v4_date_render:
                            dtag = f"resolved event date {ev_fmt}, mentioned on {sd_fmt}"
                        else:
                            dtag = f"event {ev_fmt}, said {sd_fmt}"
                    elif lang == "zh":
                        dtag = f"事件{ev_fmt}、{sd_fmt}提到"
                    else:
                        dtag = f"{ev_fmt}（{sd_fmt}発言）"
                elif sd and (not ev or (ev == sd and (bool(unres_glosses) or _REL_TIME_IN_TEXT.search(self.text or "")))):
                    # Explicitly label as 'said' date when event date is unspecified or text contains relative time!
                    if lang == "en":
                        dtag = f"said {sd_fmt}"
                    elif lang == "zh":
                        dtag = f"{sd_fmt}提到"
                    else:
                        dtag = f"{sd_fmt}発言"
                else:
                    dtag = ev_fmt or sd_fmt or d.isoformat()
            elif ev and sd and ev != sd:
                if lang == "en":
                    dtag = f"event {ev}, said {sd}"
                elif lang == "zh":
                    dtag = f"事件{ev}、{sd}提到"
                else:
                    dtag = f"{ev}（{sd}発言）"
            else:
                dtag = ev or sd or d.isoformat()
            if self.speaker == "assistant":
                if lang == "en":
                    tag = f"{dtag}, {character_name} told {eff_disp or 'user'}"
                elif lang == "zh":
                    tag = f"{dtag}、{character_name}曾告诉{eff_disp or '用户'}"
                else:
                    tag = f"{dtag}、{character_name}が提案"
            else:
                if lang == "en":
                    subj_lbl = f"{eff_disp}, " if eff_disp else ""
                    tag = f"{dtag}, {subj_lbl}{self.atype or 'memory'}"
                else:
                    who_lbl = f"{eff_disp}说的" if (eff_disp and lang == "zh") else L["user"]
                    tag = f"{dtag}{sep}{who_lbl}"
            # v4.0 anti-double-date arithmetic: when ev != sd is already resolved, suppress bare relative time_text
            # suffix (e.g. "[next month]") so reader LLMs do not shift the already-resolved date a second time!
            # Conversely, when ev is missing/unresolved and atom holds a relative period ("last summer"), append gloss!
            extra = ""
            if self.v4_date_render:
                if unres_glosses:
                    extra = " [" + "; ".join(unres_glosses[:2]) + "]"
                if not extra and self.time_text and self.time_text.lower() not in body.lower():
                    if not (ev and sd and ev != sd and _REL_TIME_IN_TEXT.search(self.time_text)):
                        extra = f" [{self.time_text}]"
            else:
                extra = f" [{self.time_text}]" if (self.time_text and self.time_text.lower() not in body.lower()) else ""
            return f"（{tag}）{body}{extra}" if lang != "en" else f"({tag}) {body}{extra}"
        if self.kind == "fact":
            fact_lbl = f"about {eff_disp}" if (eff_disp and lang == "en") else L["fact"]
            if use_full and self.said_date:
                tag = f"{fact_lbl}{sep}{self.said_date}"
            else:
                tag = fact_lbl
        elif self.kind == "topic":
            tag = L["topic"]
        elif self.kind == "near":
            tag = f"{L['near']} {d_str}" if self.date else L["near"]
        elif self.kind == "episode":
            tag = d_str + L["episode"]
        else:
            if self.speaker == "assistant" and lang == "en" and use_full:
                who = f"{character_name} told {eff_disp or 'user'}"
            elif self.speaker == "user" and eff_disp and lang == "en":
                who = f"{eff_disp} said"
            else:
                who = L["user"] if self.speaker == "user" else L["assistant"].format(name=character_name)
            tag = d_str + sep + who
        return f"（{tag}）{body}" if lang != "en" else f"({tag}) {body}"


class MemoryEditError(ValueError):
    """A rejected owner edit (desk page): ``code`` (snake_case), a Chinese ``message``, the HTTP ``status``."""

    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


class MemoryStore:
    def __init__(self, cfg: MemoryConfig | dict | None = None, *, embedder: Any = "config", llm: Any = None,
                 on_session_consolidated: Any = None):
        self.cfg = cfg if isinstance(cfg, MemoryConfig) else MemoryConfig.from_dict(cfg)
        self.tz = ZoneInfo(self.cfg.timezone)
        self.embedder = make_embedder(self.cfg.embed) if embedder == "config" else embedder
        self._llm = llm
        self.on_session_consolidated = on_session_consolidated
        self._libs: dict[str, Library] = {}
        self._libs_lock = threading.Lock()
        self._open_locks: dict[str, threading.Lock] = {}
        self._sessions: dict[str, str] = {}
        self._pending_sessions: dict[str, tuple[float, str | None]] = {}
        self._consolidating: set[str] = set()
        self._closed = False
        self._qpool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="mem-query")
        self._embed_q: queue.Queue[str | None] = queue.Queue()
        self._embed_busy = threading.Event()
        self._embed_thread: threading.Thread | None = None
        self._prewarm_due: set[str] = set()     # embed thread only: user ids whose matrix prewarm was deferred
        self._hit_lock = threading.Lock()
        self._hit_buf: dict[str, dict[int, int]] = {}
        self._hit_ev = threading.Event()
        self._hit_thread: threading.Thread | None = None
        self._preload_cache_lock = threading.Lock()
        self._preload_cache: dict[tuple[Any, ...], MemoryBlock] = {}
        self.last_search: dict[str, Any] = {}
        self.bg_calls: list[dict[str, Any]] = []     # memory.background: one entry per background call (diagnostics)
        if self.cfg.background.gate:                  # harness/llm_gate.py: foreground calls are counted from now on
            GATE.enable()
            GATE.fg_ttl_s = float(self.cfg.background.fg_ttl_s)
        if self.embedder is not None:
            self._embed_thread = threading.Thread(target=self._embed_loop, name="mem-embed", daemon=True)
            self._embed_thread.start()

    # ------------------------------------------------------------------ libraries
    def library(self, user_id: str | None = None) -> Library:
        uid = user_id or self.cfg.default_user
        with self._libs_lock:
            lib = self._libs.get(uid)
            if lib is not None:
                return lib
            ulock = self._open_locks.setdefault(uid, threading.Lock())
        # Open & migrate outside _libs_lock (under per-user lock only) so migrating User B never blocks User A!
        with ulock:
            with self._libs_lock:
                lib = self._libs.get(uid)
                if lib is not None:
                    return lib
            import os
            new_lib = Library(os.path.join(self.cfg.dir, "users", user_dir_name(uid), "memory.sqlite3"), uid)
            with self._libs_lock:
                self._libs[uid] = new_lib
            self._kick(uid)
            return new_lib

    def users(self) -> list[str]:
        import os
        root = os.path.join(self.cfg.dir, "users")
        out = []
        for d in sorted(os.listdir(root)) if os.path.isdir(root) else []:
            p = os.path.join(root, d, "memory.sqlite3")
            if os.path.exists(p):
                import sqlite3
                with contextlib.closing(sqlite3.connect(p)) as c:
                    r = c.execute("SELECT value FROM meta WHERE key='user_id'").fetchone()
                if r:
                    out.append(r[0])
        return out

    def _now(self, now: datetime | None = None) -> datetime:
        return now or datetime.now(self.tz)

    def content_rev(self, user_id: str | None = None) -> int:
        lib = self.existing_library(user_id)
        return lib.content_rev() if lib is not None else 0

    def live_fingerprint(self, user_id: str | None = None) -> tuple[str, str]:
        lib = self.existing_library(user_id)
        return lib.live_fingerprint() if lib is not None else ("0:0:0|0:0:0|0:0:0|0:0", "0:0|0:0|0:0|0:0|0:0")

    # ------------------------------------------------------------------ sessions and turns
    def begin_session(self, session_id: str, user_id: str | None = None, language: str | None = None,
                      ts: float | None = None) -> None:
        uid = user_id or self.cfg.default_user
        self._sessions[session_id] = uid
        started = ts or time.time()
        self._pending_sessions[session_id] = (started, language)
        if self.cfg.lazy_create and self.existing_library(uid) is None:
            return
        lib = self.library(uid)
        self._pending_sessions.pop(session_id, None)
        with lib.tx() as c:
            c.execute("INSERT OR IGNORE INTO sessions(id, started_ts, language) VALUES(?,?,?)",
                      (session_id, started, language))

    def user_of(self, session_id: str) -> str | None:
        uid = self._sessions.get(session_id)
        if uid is not None:
            return uid
        for u in self.users():
            if self.library(u).q("SELECT 1 FROM sessions WHERE id=?", (session_id,)):
                self._sessions[session_id] = u
                return u
        return None

    def append_turn(self, session_id: str, role: str, text: str, ts: float | None = None,
                    meta: dict[str, Any] | None = None, *, turn_id: str | None = None) -> int | None:
        """Append one turn to the working log. ``role``: user (transcribed) | assistant (what was played).
        ``ts`` defaults to now; ``turn_id`` (the controller's turn id) is kept in ``meta``."""
        if turn_id is not None:
            meta = {**(meta or {}), "turn_id": turn_id}
        if role not in ("user", "assistant"):
            raise ValueError("role must be user or assistant")
        text = T.clean(text, self.cfg.max_turn_chars)
        if not text:
            return None
        uid = self._sessions.get(session_id) or (meta or {}).get("user_id")
        if uid is None:
            self.begin_session(session_id, None, ts=ts)
            uid = self.cfg.default_user
        elif session_id not in self._sessions:
            self.begin_session(session_id, uid, ts=ts)
        lib = self.library(uid)
        ts = ts or time.time()
        started, lang = self._pending_sessions.pop(session_id, (ts, None))
        persona_id = (meta or {}).get("persona_id")
        with lib.tx() as c:
            c.execute("INSERT OR IGNORE INTO sessions(id, started_ts, language) VALUES(?,?,?)",
                      (session_id, started, lang))
            tid = c.execute("INSERT INTO turns(session_id, ts, role, text, meta, turn_key) VALUES(?,?,?,?,?,?)",
                            (session_id, ts, role, text, dumps(meta), turn_id)).lastrowid
            if len(text) >= 2:
                d = datetime.fromtimestamp(ts, self.tz).date().isoformat()
                en_lex = self.cfg.retrieve.en_lexical
                lc = self.cfg.ledger
                # v3.0 Persona Firewall 2.0: explicit cross-persona confidentiality cues scope turn docs to current persona.
                turn_scope = (
                    "persona"
                    if (lc.private_secret_scope and role == "user" and persona_id and G.is_persona_private_secret(text))
                    else "user"
)
                if lc.enabled and len(text) > max(lc.chunk_chars, 600):
                    from alicization.harness.memory import ledger as LG
                    chunks = LG.chunk_turn_text(text, chunk_chars=lc.chunk_chars, overlap=lc.chunk_overlap)
                    # Keep a compact raw turn doc (full turn text remains intact in turns.text for ledger/visible_turn_text)
                    lib.add_doc(c, "turn", tid, text[: max(lc.chunk_chars, 600)], ts, d0=d, d1=d,
                                session_id=session_id, speaker=role, persona_id=persona_id, scope=turn_scope,
                                said_date=d, en_lexical=en_lex)
                    for cidx, ctxt in enumerate(chunks):
                        cid = c.execute(
                            "INSERT INTO turn_chunks(turn_id, session_id, chunk_idx, role, text, ts, said_date, persona_id, state) "
                            "VALUES(?,?,?,?,?,?,?,?,'active')",
                            (tid, session_id, cidx, role, ctxt, ts, d, persona_id),
).lastrowid
                        lib.add_doc(c, "chunk", int(cid), ctxt, ts, d0=d, d1=d, session_id=session_id,
                                    speaker=role, persona_id=persona_id, scope=turn_scope, said_date=d,
                                    en_lexical=en_lex)
                else:
                    lib.add_doc(c, "turn", tid, text, ts, d0=d, d1=d, session_id=session_id, speaker=role,
                                persona_id=persona_id, scope=turn_scope, said_date=d, en_lexical=en_lex)
        self._kick(uid)
        return tid

    def set_session_meta(self, session_id: str, patch: dict[str, Any]) -> None:
        """Persist small session-level metadata (e.g. ``persona_entities`` for restart catch-up)."""
        if not patch:
            return
        uid = self.user_of(session_id)
        if uid is None:
            return
        lib = self.existing_library(uid) if self.cfg.lazy_create else self.library(uid)
        if lib is None:
            return
        with lib.tx() as c:
            row = c.execute("SELECT meta FROM sessions WHERE id=?", (session_id,)).fetchone()
            if row is None:
                return
            meta = loads(row["meta"]) or {}
            meta.update(patch)
            c.execute("UPDATE sessions SET meta=? WHERE id=?", (dumps(meta), session_id))

    def retract_turn(self, session_id: str, turn_id: str, role: str | None = None) -> int:
        """A committed turn that turned out not to be said to her (controller.addressee.split.joint_verdict): its
        working-log rows are marked ``retracted`` in their meta (never deleted), their retrieval docs deactivated,
        and the consolidation skips them. Returns the number of rows marked."""
        uid = self.user_of(session_id)
        if uid is None:
            return 0
        lib = self.existing_library(uid) if self.cfg.lazy_create else self.library(uid)
        if lib is None:
            return 0
        n = 0
        with lib.tx() as c:
            for r in c.execute("SELECT id, role, meta FROM turns WHERE session_id=? AND meta IS NOT NULL",
                               (session_id,)).fetchall():
                m = loads(r["meta"]) if r["meta"] else {}
                if m.get("turn_id") != turn_id or m.get("retracted") or (role is not None and r["role"] != role):
                    continue
                m["retracted"] = True
                c.execute("UPDATE turns SET meta=? WHERE id=?", (dumps(m), r["id"]))
                lib.deactivate_doc(c, "turn", r["id"])
                lib.deactivate_chunks_for_turn(c, int(r["id"]))
                lib.retract_atoms_for_turn(c, int(r["id"]), ts=time.time())
                for er in c.execute(
                    "SELECT item_kind, item_id FROM evidence_links WHERE turn_id=?", (int(r["id"]),)
).fetchall():
                    lib.invalidate_topics_for_item(c, str(er["item_kind"]), int(er["item_id"]))
                n += 1
            if n:
                lib.bump_rev(c)
                if self.cfg.consolidate.audit_ops:
                    lib.log_op(c, "retract_turn", "controller", target_kind="turn",
                               detail={"session_id": session_id, "turn_id": turn_id, "count": n})
        return n

    def end_session(self, session_id: str, ts: float | None = None) -> None:
        self._pending_sessions.pop(session_id, None)
        uid = self.user_of(session_id)
        if uid is None:
            return
        lib = self.existing_library(uid) if self.cfg.lazy_create else self.library(uid)
        if lib is None:
            return
        with lib.tx() as c:
            c.execute("UPDATE sessions SET ended_ts=?, status=CASE WHEN status='open' THEN 'ended' ELSE status END "
                      "WHERE id=?", (ts or time.time(), session_id))

    def _applier_kw(self, *, scratch: bool = False) -> dict[str, Any]:
        """The consolidate.* options an ``Applier`` reads; {} with the defaults, so nothing changes."""
        cc = self.cfg.consolidate
        kw: dict[str, Any] = {}
        if tuple(cc.single_keys) != ("name", "address", "residence"):
            kw["single_keys"] = tuple(cc.single_keys)
        if cc.infer_keys:
            kw["infer_keys"] = True
        if cc.resolve_weekdays:
            kw["resolve_weekdays"] = True
        if cc.write_gate:
            kw["write_gate"] = True
        if cc.tombstones and not scratch:
            kw["tombstones"] = True
        if cc.cascade_evidence and not scratch:
            kw["cascade_evidence"] = True
        if cc.anti_stale_overwrite and not scratch:
            kw["anti_stale_overwrite"] = True
        if cc.transient_tier and not scratch:
            kw["transient_tier"] = True
        if cc.confirm_on_duplicate and not scratch:
            kw["confirm_on_duplicate"] = True
        if cc.audit_ops and not scratch:
            kw["audit_ops"] = True
        if cc.strict_summary_guard:
            kw["strict_summary_guard"] = True
        if cc.quote_grounding:
            kw["quote_grounding"] = True
        if self.cfg.retrieve.en_lexical:
            kw["en_lexical"] = True
        return kw

    # ------------------------------------------------------------------ explicit save / forget
    def save(self, fact: str, source: str, user_id: str | None = None, *, key: str = "other", kind: str = "fact",
             event_date: str | None = None, expires: str | None = None, session_id: str | None = None,
             ts: float | None = None, persona_id: str | None = None, origin: str | None = None,
             asserted_ts: float | None = None, ttl_days: int | None = None, structured: Any = None,
             tier: str = "core", scope: str = "user") -> dict[str, Any]:
        """Store one fact about the user now (the ``memory_save`` tool, or an import).

        ``source``: who asked, e.g. ``user`` (the user said "remember this"), ``tool:memory_save``, ``import``.
        ``kind``: ``fact`` (profile; ``key`` from consolidate.FACT_KEYS) or ``near`` (with ``event_date`` /
        ``expires``). Returns ``{"status": "saved" | "duplicate" | "rejected", "id": ..., "reason": ...}``."""
        text = T.clean(fact, 200)
        if not text:
            return {"status": "rejected", "reason": "empty"}
        if T.looks_like_instruction(text):
            return {"status": "rejected", "reason": "instruction"}
        if self.cfg.consolidate.write_gate and G.is_control_conflict(text, key=key):
            return {"status": "rejected", "reason": "control_conflict"}
        eff_scope = scope if scope in ("user", "persona") else "user"
        if eff_scope == "persona":
            if not persona_id:
                return {"status": "rejected", "reason": "missing_persona_id"}
            if self.cfg.consolidate.write_gate:
                from alicization.turn.boundaries import boundary_topics
                if boundary_topics(text):
                    return {"status": "rejected", "reason": "persona_boundary"}
        uid = user_id or (self._sessions.get(session_id) if session_id else None) or self.cfg.default_user
        lib = self.library(uid)
        ts = ts or time.time()
        eff_origin = origin or ("web" if source == "web" else ("import" if str(source).startswith("import") else "explicit"))
        eff_asserted = asserted_ts if asserted_ts is not None else ts
        speaker = "user-explicit" if eff_origin in ("web", "explicit") else "user"
        ap = Applier(lib, session_id=session_id, source=f"save:{source}", ts=ts, tz=self.tz,
                     is_explicit=(eff_origin in ("web", "explicit")), origin=eff_origin,
                     persona_id=persona_id, scope=eff_scope, persona_scoped=(eff_scope == "persona"),
                     **self._applier_kw())
        with lib.tx() as c:
            if kind == "near":
                ed = T.parse_iso_date(event_date)
                ex = T.parse_iso_date(expires)
                rid = ap.add_item(c, text, "upcoming" if ed else "ongoing", ed.isoformat() if ed else None,
                                  ex.isoformat() if ex else None, speaker, None,
                                  ttl_days=ttl_days, structured=structured, evidence_ts=eff_asserted,
                                  tier=tier, scope=eff_scope)
                ref = f"N{rid}" if rid else None
            else:
                rid = ap.add_fact(c, key if key in FACT_KEYS else "other", text, speaker, None,
                                  evidence_ts=eff_asserted, tier=tier, scope=eff_scope)
                ref = f"F{rid}" if rid else None
            if rid is not None:
                lib.log_op(c, "save", eff_origin, target_kind=kind, target_id=rid, detail=text, ts=ts)
        self._kick(uid)
        if rid is None:
            if ap.report.rejected:
                why = next(iter(ap.report.rejected))
                return {"status": "rejected", "reason": why}
            return {"status": "duplicate"}
        return {"status": "saved", "id": ref, "superseded": bool(ap.report.updated),
                "kind": kind, "key": key, "text": text, "event_date": event_date}

    def forget(self, query: str, user_id: str | None = None, *, ids: list[str] | None = None,
               session_id: str | None = None, reason: str = "user_forget", ts: float | None = None,
               cancel_event: threading.Event | None = None, persona_id: str | None = None,
               persona_scoped: bool = False) -> dict[str, Any]:
        """Precision retraction of active facts or near-term items matching ``query`` (or explicit ``ids``).

        Never deletes on reverse substring (``rn in qnorm``) or threshold-less search. When matches are ambiguous
        or only partial/weak, returns ``{"status": "ambiguous", "count": 0, "candidates": [...]}`` without deleting.
        Enforces persona-scope boundaries so Persona B can never read or delete Persona A's private memories.
        """
        q = T.clean(query, 200)
        uid = user_id or (self._sessions.get(session_id) if session_id else None) or self.cfg.default_user
        lib = self.existing_library(uid)
        if lib is None or (not q and not ids):
            return {"status": "not_found", "count": 0, "forgotten": []}

        def _scope_visible(r: Any) -> bool:
            rsc = r["scope"] if "scope" in r.keys() and r["scope"] else "user"
            if rsc != "persona":
                return True
            rpid = r["persona_id"] if "persona_id" in r.keys() else None
            return bool(persona_scoped and persona_id and rpid and rpid == persona_id)

        fact_ids: list[int] = []
        near_ids: list[int] = []
        if ids:
            for raw in ids:
                s = str(raw or "").strip().upper()
                if s.startswith("F") and s[1:].isdigit():
                    fact_ids.append(int(s[1:]))
                elif s.startswith("N") and s[1:].isdigit():
                    near_ids.append(int(s[1:]))
        else:
            strong: list[tuple[float, str, int, str]] = []
            weak: list[tuple[float, str, int, str]] = []
            for table, kind in (("facts", "fact"), ("near_items", "near")):
                for r in lib.q(
                    f"SELECT id, text, scope, persona_id FROM {table} "
                    "WHERE state IN ('active', 'quarantined') AND COALESCE(tier,'core') IN ('core', 'quarantine')"
):
                    if not _scope_visible(r):
                        continue
                    tier_m, sc = _forget_score(q, r["text"])
                    if tier_m == "strong":
                        strong.append((sc, kind, int(r["id"]), r["text"]))
                    elif tier_m == "weak":
                        weak.append((sc, kind, int(r["id"]), r["text"]))
            strong.sort(key=lambda x: -x[0])
            weak.sort(key=lambda x: -x[0])
            if len(strong) == 1:
                _, k0, id0, _ = strong[0]
                (fact_ids if k0 == "fact" else near_ids).append(id0)
            elif len(strong) > 1:
                # Only batch-retract multiple strong hits if they are near-duplicates of the top hit.
                top_text = strong[0][3]
                if all(T.normalize(t) == T.normalize(top_text) or T.overlap(t, top_text) >= 0.75
                       for _, _, _, t in strong[1:]):
                    for _, k0, id0, _ in strong:
                        (fact_ids if k0 == "fact" else near_ids).append(id0)
                else:
                    return {
                        "status": "ambiguous", "count": 0, "forgotten": [],
                        "candidates": [{"id": f"{'F' if k0 == 'fact' else 'N'}{id0}", "text": tx}
                                       for _, k0, id0, tx in strong[:5]],
                    }
            elif weak:
                return {
                    "status": "ambiguous", "count": 0, "forgotten": [],
                    "candidates": [{"id": f"{'F' if k0 == 'fact' else 'N'}{id0}", "text": tx}
                                   for _, k0, id0, tx in weak[:5]],
                }
            else:
                return {"status": "not_found", "count": 0, "forgotten": []}

        if not fact_ids and not near_ids:
            return {"status": "not_found", "count": 0, "forgotten": []}
        if cancel_event is not None and cancel_event.is_set():
            return {"status": "cancelled", "count": 0, "forgotten": []}

        now_t = ts or time.time()
        forgotten: list[str] = []
        retracted_refs: list[tuple[str, int, str, str, str | None]] = []
        cc = self.cfg.consolidate
        with lib.tx() as c:
            if cancel_event is not None and cancel_event.is_set():
                return {"status": "cancelled", "count": 0, "forgotten": []}
            for fid in dict.fromkeys(fact_ids):
                row = c.execute(
                    "SELECT id, key, text, evidence, scope, persona_id FROM facts "
                    "WHERE id=? AND state IN ('active', 'quarantined')",
                    (fid,),
).fetchone()
                if row is None or not _scope_visible(row):
                    continue
                r_scope = row["scope"] if "scope" in row.keys() and row["scope"] else "user"
                r_pid = row["persona_id"] if r_scope == "persona" else None
                c.execute("UPDATE facts SET state='retracted', updated_ts=?, invalid_ts=? WHERE id=?", (now_t, now_t, fid))
                lib.deactivate_doc(c, "fact", fid)
                lib.invalidate_topics_for_item(c, "fact", fid)
                lib.resolve_conflicts_for_item(c, "fact", fid, ts=now_t)
                loser_texts = _merged_loser_texts(c, "facts", fid)
                if cc.cascade_evidence:
                    lib.deactivate_evidence_turns(
                        c, row["evidence"], retracted_text=row["text"], retracted_kind="fact", retracted_id=fid,
                        extra_retracted_texts=loser_texts,
)
                # B1: Always retract ledger atoms citing this forgotten fact's evidence turns (catches LLM paraphrases!).
                for ev_tid in lib.all_evidence_turn_ids(c, "fact", fid, row["evidence"]):
                    lib.retract_atoms_for_turn(c, ev_tid, ts=now_t)
                if cc.tombstones:
                    lib.add_tombstone(
                        c, "fact", row["text"], fact_key=row["key"], reason=reason,
                        ts=now_t, scope="forget", asserted_ts=now_t,
                        item_scope=r_scope, persona_id=r_pid,
)
                    for ltxt in loser_texts:
                        lib.add_tombstone(
                            c, "fact", ltxt, fact_key=row["key"], reason=reason,
                            ts=now_t, scope="forget", asserted_ts=now_t,
                            item_scope=r_scope, persona_id=r_pid,
)
                if self.cfg.selfcheck.enabled:
                    from alicization.harness.memory import selfcheck as SC
                    SC.void_for(lib, c, row["text"])
                lib.log_op(c, "forget", reason, target_kind="fact", target_id=fid, detail=row["text"], ts=now_t)
                forgotten.append(f"F{fid}: {row['text']}")
                retracted_refs.append(("fact", fid, row["text"], r_scope, r_pid))
                for ltxt in loser_texts:
                    _scrub_episodes_for(lib, c, ltxt, item_scope=r_scope, persona_id=(r_pid if r_scope == "persona" else None))
                    _retract_atoms_for(lib, c, ltxt, ts=now_t, item_scope=r_scope, persona_id=(r_pid if r_scope == "persona" else None))
            for nid in dict.fromkeys(near_ids):
                row = c.execute(
                    "SELECT id, text, event_date, evidence, scope, persona_id FROM near_items "
                    "WHERE id=? AND state IN ('active', 'quarantined')",
                    (nid,),
).fetchone()
                if row is None or not _scope_visible(row):
                    continue
                r_scope = row["scope"] if "scope" in row.keys() and row["scope"] else "user"
                r_pid = row["persona_id"] if r_scope == "persona" else None
                c.execute("UPDATE near_items SET state='retracted', updated_ts=?, invalid_ts=? WHERE id=?", (now_t, now_t, nid))
                lib.deactivate_doc(c, "near", nid)
                lib.invalidate_topics_for_item(c, "near", nid)
                lib.resolve_conflicts_for_item(c, "near", nid, ts=now_t)
                loser_texts = _merged_loser_texts(c, "near_items", nid)
                if cc.cascade_evidence:
                    lib.deactivate_evidence_turns(
                        c, row["evidence"], retracted_text=row["text"], retracted_kind="near", retracted_id=nid,
                        extra_retracted_texts=loser_texts,
)
                # B1: Always retract ledger atoms citing this forgotten near-term item's evidence turns.
                for ev_tid in lib.all_evidence_turn_ids(c, "near", nid, row["evidence"]):
                    lib.retract_atoms_for_turn(c, ev_tid, ts=now_t)
                if cc.tombstones:
                    lib.add_tombstone(
                        c, "near", row["text"], reason=reason, ts=now_t,
                        scope="forget", asserted_ts=now_t, event_date=row["event_date"],
                        item_scope=r_scope, persona_id=r_pid,
)
                if self.cfg.selfcheck.enabled:
                    from alicization.harness.memory import selfcheck as SC
                    SC.void_for(lib, c, row["text"])
                lib.log_op(c, "forget", reason, target_kind="near", target_id=nid, detail=row["text"], ts=now_t)
                forgotten.append(f"N{nid}: {row['text']}")
                retracted_refs.append(("near", nid, row["text"], r_scope, r_pid))
            # Strip sentences matching retracted items using the RETRACTED ROW's scope (global forget scrubs ALL episodes;
            # persona-scoped forget scrubs ONLY that persona's episodes!).
            for _, _, rtxt, rsc, rpid in retracted_refs:
                _scrub_episodes_for(
                    lib, c, rtxt,
                    item_scope=rsc,
                    persona_id=(rpid if rsc == "persona" else None),
)
                _retract_atoms_for(
                    lib, c, rtxt, ts=now_t,
                    item_scope=rsc,
                    persona_id=(rpid if rsc == "persona" else None),
)
            if retracted_refs:
                lib.bump_rev(c)
        if retracted_refs:
            self._kick(uid)
        return {
            "status": "forgotten" if forgotten else "not_found",
            "count": len(forgotten),
            "forgotten": forgotten,
            "texts": [rtxt for _, _, rtxt, _, _ in retracted_refs],
            "refs": [(k, i) for k, i, _, _, _ in retracted_refs],
        }

    # ------------------------------------------------------------------ embeddings
    def _kick(self, uid: str) -> None:
        if self.embedder is not None and not self._closed:
            self._embed_busy.set()
            self._embed_q.put(uid)

    def _embed_queued(self, uid: str) -> bool:
        """Whether another embed kick for ``uid`` is already waiting in the queue."""
        q = self._embed_q
        with q.mutex:
            return uid in q.queue

    def _embed_loop(self) -> None:
        while True:
            uid = self._embed_q.get()
            if uid is None:
                return
            try:
                lib = self._libs.get(uid)
                wrote = False
                while lib is not None and not self._closed:
                    rows = lib.pending_vectors(self.embedder.model_id, 16)
                    if not rows:
                        break
                    vecs = self.embedder.embed([r["text"] for r in rows], query=False)
                    lib.set_vectors(self.embedder.model_id, [r["id"] for r in rows], vecs)
                    wrote = True
                if ((wrote or uid in self._prewarm_due) and lib is not None and not self._closed
                        and self.cfg.retrieve.matrix_prewarm):
                    if self._embed_queued(uid):
                        # Write burst: another kick for this user is already queued, so the next commit would
                        # invalidate a matrix built now. Let that drain prewarm once (even if it embeds nothing).
                        self._prewarm_due.add(uid)
                    else:
                        self._prewarm_due.discard(uid)
                        # Rebuild the hot vector-matrix cache now (same key search() uses) so the next turn's
                        # search finds it warm instead of paying the full rebuild inside its latency budget.
                        try:
                            lib.vector_matrix(self.embedder.model_id, **_matrix_args(self.cfg.retrieve))
                        except Exception:   # best effort: search() rebuilds on a miss anyway
                            log.exception("vector matrix prewarm failed for %s", uid)
            except Exception:   # never let a bad batch kill the thread; keyword search still works
                log.exception("embedding backfill failed for %s", uid)
            finally:
                if self._embed_q.empty():
                    self._embed_busy.clear()

    def flush(self, timeout: float = 120.0) -> bool:
        """Wait until every doc is embedded (tests, evaluation, shutdown)."""
        if self.embedder is None:
            return True
        end = time.time() + timeout
        while time.time() < end:
            if not self._embed_busy.is_set() and self._embed_q.empty():
                if all(not lib.has_pending_vectors(self.embedder.model_id) for lib in list(self._libs.values())):
                    return True
                for uid in list(self._libs):
                    self._kick(uid)
            time.sleep(0.01)
        return False

    def warmup(self) -> None:
        """Load the embedding model now instead of on the first query."""
        if self.embedder is not None:
            self.embedder.embed(["warmup"], query=True)

    # ------------------------------------------------------------------ async hit observability (off hot path)
    def _queue_doc_hits(self, uid: str, doc_ids: list[int]) -> None:
        """Non-blocking in-memory hit buffering so hot-path ``search()`` never touches SQLite write locks."""
        if self._closed or not doc_ids:
            return
        with self._hit_lock:
            bucket = self._hit_buf.setdefault(uid, {})
            if len(bucket) < 512:
                for did in doc_ids:
                    if did:
                        bucket[int(did)] = bucket.get(int(did), 0) + 1
            if self._hit_thread is None and not self._closed:
                self._hit_thread = threading.Thread(target=self._hit_loop, name="mem-hits", daemon=True)
                self._hit_thread.start()
        self._hit_ev.set()

    def _hit_loop(self) -> None:
        while not self._closed:
            self._hit_ev.wait(timeout=0.5)
            self._hit_ev.clear()
            if self._closed:
                return
            time.sleep(0.05)  # coalesce bursts
            with self._hit_lock:
                batch = self._hit_buf
                self._hit_buf = {}
            for uid, counts in batch.items():
                if self._closed or not counts:
                    continue
                with self._libs_lock:
                    lib = self._libs.get(uid)
                if lib is None:
                    continue
                try:
                    lib.record_doc_hits([], counts=counts, non_blocking=True)
                except Exception:  # noqa: BLE001 - best-effort observability never blocks or fails
                    pass

    # ------------------------------------------------------------------ cold archival & retrieval
    def archive_old_turns(self, user_id: str | None = None, *, now: datetime | None = None,
                          days: int | None = None) -> int:
        """Zero-LLM hot-index cap: demote consolidated raw turn docs older than ``days`` to ``tier='archive'``
        so the hot numpy vector matrix stays small and fits the 40 ms voice patch budget."""
        eff_days = days if days is not None else self.cfg.retrieve.archive_turns_after_days
        if not eff_days or eff_days < 1:
            return 0
        lib = self.existing_library(user_id)
        if lib is None:
            return 0
        cutoff_ts = self._now(now).timestamp() - float(eff_days) * 86400.0
        with lib.tx() as c:
            # Never archive raw turns belonging to any session that still has an unfinished/retryable D1 verify job!
            pending_sids: set[str] = set()
            for jr in c.execute(
                "SELECT job_key FROM dream_jobs WHERE kind='verify' "
                "AND (state IN ('deferred','pending','running') OR (state='failed' AND attempt < 3))"
).fetchall():
                parts = str(jr["job_key"] or "").split(":")
                if len(parts) >= 2 and parts[1] != "user":
                    pending_sids.add(parts[1])
            # B8: Archive ONLY raw turns (keep long-turn chunks in core so tail details stay reachable!).
            if pending_sids:
                marks = ",".join("?" * len(pending_sids))
                cur = c.execute(
                    "UPDATE docs SET tier='archive' "
                    "WHERE kind='turn' AND active=1 AND COALESCE(tier,'core')='core' AND ts < ? "
                    f"AND COALESCE(docs.session_id, '') NOT IN ({marks}) "
                    "AND EXISTS (SELECT 1 FROM sessions s WHERE s.id = docs.session_id "
                    "AND s.status='consolidated' AND docs.ref_id <= s.consolidated_turn_id)",
                    (cutoff_ts, *sorted(pending_sids)),
)
            else:
                cur = c.execute(
                    "UPDATE docs SET tier='archive' "
                    "WHERE kind='turn' AND active=1 AND COALESCE(tier,'core')='core' AND ts < ? "
                    "AND EXISTS (SELECT 1 FROM sessions s WHERE s.id = docs.session_id "
                    "AND s.status='consolidated' AND docs.ref_id <= s.consolidated_turn_id)",
                    (cutoff_ts,),
)
            n = int(cur.rowcount)
            if n:
                lib.bump_docs_rev(c)
        return n

    @staticmethod
    def _any_eligible_doc(lib: Library, *, allowed: set[str], include_transient: bool, archive_ok: bool,
                          exclude_session: str | None, own_cut: int, turn_before_ts: float | None) -> bool:
        """True when at least one active doc could pass ``search()``'s ``_row_ok`` (or the store is too large to
        prove otherwise cheaply). False is only returned after an EXACT check.

        The SQL mirrors only ``_row_ok``'s tier / kind / own-session / ``_too_recent`` clauses (the remaining ones,
        speaker, persona and non-factual filters, only ever reject more rows), so it is a strict SUPERSET of
        ``_row_ok``: a False here proves ``search()`` would return []. ``tier`` is normalised exactly like
        ``_row_ok`` ('' / NULL -> 'core') and the session comparisons are NULL-safe (``IS NOT`` mirrors Python's
        ``None != 'x'``), so a NULL ``session_id`` can never produce a false negative.

        Cost is bounded independently of history length (every step pins its index, so sqlite_stat1 cannot steer
        it onto a scan of the active-leading indexes, whose order puts archived turns, chunks and pending rows in
        front of the plain kinds):
        1. quick accept: the first ``_ELIGIBLE_QUICK_ROWS`` docs_ref rows of the plain kinds (established users);
        2. size guard: ``_ELIGIBLE_PROBE_MAX_ACTIVE`` or more active docs -> True (fast path skipped);
        3. exact probes over the (< cap) active docs, through active-leading indexes only."""
        if not allowed:
            return False
        tiers = ["core"]
        if include_transient:
            tiers.append("transient")
        if archive_ok:
            tiers.append("archive")
        tier_sql = f"COALESCE(NULLIF(tier,''),'core') IN ({','.join('?' * len(tiers))})"
        plain = sorted(allowed - {"turn", "chunk"})       # kinds the own-session / too-recent clauses never touch
        p_marks = ",".join("?" * len(plain))
        # (1) The LIMIT keeps the inner docs_ref scan from being flattened into the filtered outer query.
        if plain and _q_read_indexed(
                lib, "docs_ref",
                f"SELECT 1 FROM (SELECT active, tier FROM docs {{IDX}} WHERE kind IN ({p_marks}) LIMIT ?) "
                f"WHERE active=1 AND {tier_sql} LIMIT 1", (*plain, _ELIGIBLE_QUICK_ROWS, *tiers)):
            return True
        # (2) A row at OFFSET cap-1 exists iff there are >= cap active docs.
        if _q_read_indexed(lib, "docs_vec", "SELECT 1 FROM docs {IDX} WHERE active=1 LIMIT 1 OFFSET ?",
                           (_ELIGIBLE_PROBE_MAX_ACTIVE - 1,)):
            return True
        # (3) Exact. Both probes seek active=1 first, so neither visits more than the < cap active docs.
        if plain and _q_read_indexed(
                lib, "docs_vec_hot",
                f"SELECT 1 FROM docs {{IDX}} WHERE active=1 AND {tier_sql} AND kind IN ({p_marks}) LIMIT 1",
                (*tiers, *plain)):
            return True
        kinds_l = sorted(allowed & {"turn", "chunk"})
        if not kinds_l:
            return False
        where = ["active=1", tier_sql, f"kind IN ({','.join('?' * len(kinds_l))})"]
        args: list[Any] = [*tiers, *kinds_l]
        if exclude_session:
            where.append("NOT (kind='turn' AND session_id IS ? AND ref_id >= ?)")
            where.append("NOT (kind='chunk' AND session_id IS ?)")
            args.extend([exclude_session, int(own_cut), exclude_session])
        if turn_before_ts is not None:
            where.append("NOT (kind IN ('turn','chunk') AND session_id IS NOT ? AND ts >= ?)")
            args.extend([exclude_session, float(turn_before_ts)])
        return bool(_q_read_indexed(lib, "docs_vec",
                                    "SELECT 1 FROM docs {IDX} WHERE " + " AND ".join(where) + " LIMIT 1",
                                    tuple(args)))

    def search(self, query: str, k: int | None = None, budget_ms: float | None = None, user_id: str | None = None, *,
               now: datetime | None = None, mode: str = "hybrid", exclude_session: str | None = None,
               kinds: tuple[str, ...] | None = None, exclude_recent: int | None = None,
               turn_before_ts: float | None = None, persona_id: str | None = None,
               persona_scoped: bool = False, min_score: float = 0.0,
               include_transient: bool = False, include_archive: bool = False,
               include_assistant: bool | None = None, user_display_name: str | None = None,
               intent_override: str | None = None, verbatim_reserve: bool | None = None,
               hydrate: bool = True, entity_seed: list[str] | tuple[str, ...] | None = None) -> list[MemoryHit]:
        """``exclude_session``: that session's raw turns/chunks are left out; with ``exclude_recent`` (a count) only its
        most recent that-many turns are (the ones still in the model's history), older ones can be found.
        ``turn_before_ts``: raw turns/chunks of OTHER sessions said at or after this time are left out too.
        ``persona_scoped``: when True with ``persona_id``, exclude other personas' episode summaries, assistant
        dialogue turns/atoms/chunks, and persona-scoped facts/topics while keeping shared user facts accessible.
        ``include_assistant``: ``True`` explicitly unlocks the firewalled assistant-advice bank (still strictly
        persona_id-scoped); ``False`` forces the lock regardless of ``assistant_history``; ``None`` defers to
        ``retrieve.assistant_history``.
        ``user_display_name``: optional known user display name for v3.0 perspective normalization & subject rendering."""
        rc = self.cfg.retrieve
        k = k or rc.k
        budget = (budget_ms if budget_ms is not None else rc.budget_ms) / 1000.0
        t0 = time.perf_counter()
        deadline = t0 + budget
        info: dict[str, Any] = {"mode": "keyword", "user_id": user_id or self.cfg.default_user}
        self.last_search = info
        query = (query or "").strip()
        if not query:
            info["ms"] = 0.0
            return []
        lib = self.existing_library(user_id) if self.cfg.lazy_create else self.library(user_id)
        if lib is None:
            info["ms"] = 0.0
            return []
        # Snapshot-safe empty-store fast path: avoid submitting E5 query embedding when zero active docs exist.
        if not lib.q_read("SELECT 1 FROM docs WHERE active=1 LIMIT 1"):
            info["empty_fast_path"] = True
            info["ms"] = (time.perf_counter() - t0) * 1000
            return []

        base_kinds = ["fact", "near", "episode", "turn"]
        if self.cfg.ledger.enabled:
            base_kinds.extend(["atom", "chunk"])
        if rc.expand_topics or rc.memscenes:
            base_kinds.append("topic")
        allowed = set(kinds or tuple(base_kinds))
        if not rc.include_turns:
            allowed.discard("turn")
            allowed.discard("chunk")
        own_cut = 0                      # own turns with a row id >= this are excluded (0 = all of them)
        if exclude_session and exclude_recent is not None:
            r0 = lib.q_read("SELECT id FROM turns WHERE session_id=? ORDER BY id DESC LIMIT 1 OFFSET ?",
                            (exclude_session, max(0, int(exclude_recent) - 1))) if exclude_recent > 0 else None
            own_cut = r0[0]["id"] if r0 else (1 << 62 if exclude_recent <= 0 else 0)

        # No-eligible fast path (lossless): every hit of every channel below must pass ``_row_ok`` first, so when
        # not even one active doc passes this strict SUPERSET of ``_row_ok`` the result is [] — return it before
        # paying for the E5 query embed (first-session users: only own-session / too-recent raw turns exist).
        if rc.no_eligible_fast_path and not self._any_eligible_doc(
                lib, allowed=allowed, include_transient=include_transient,
                archive_ok=(include_archive or rc.smart_hot_fill or rc.archive_fallback),
                exclude_session=exclude_session, own_cut=own_cut, turn_before_ts=turn_before_ts):
            info["no_eligible_fast_path"] = True
            info["mode"] = "no-eligible"     # telemetry: skipped before any channel ran (not a keyword search)
            info["candidates"] = {}
            info["ms"] = (time.perf_counter() - t0) * 1000
            return []

        en_lex = rc.en_lexical
        # Output-only perspective rendering: NEVER mutate query/FTS/embed strings so FTS & E5 recall stay lossless
        # and multi-store queries share a single cached E5 embedding (fixes R1 FTS starvation & N3 'May'/'A' bug).
        eff_disp = (user_display_name or self.cfg.user_display_name) if rc.perspective_norm else None
        qterms_c = T.collapsed_terms(query, query=True, en_lexical=en_lex)

        qvec = None
        fut = None
        if mode == "hybrid" and self.embedder is not None:
            qvec = self.embedder.cached(query, True) if hasattr(self.embedder, "cached") else None
            if qvec is None:
                fut = self._qpool.submit(self.embedder.embed, [query], query=True)

        intent = intent_override if intent_override else (G.classify_query_intent(query) if rc.intent_router else "fact_detail")
        info["intent"] = intent
        # v4.1 F5: For advice queries, ignore generic request words ("tips", "advice", "helpful") during FTS matching
        # whenever concrete topic terms remain, so topic anchors like "Tokyo" are never drowned out by "get + tips"!
        fts_query_str = query
        fts_qterms_c = qterms_c
        if rc.v41_fast and en_lex and intent == "pref_advice":
            filtered_qt = {t for t in qterms_c if t not in T._ADVICE_REQUEST_STOPWORDS}
            if filtered_qt:
                fts_qterms_c = filtered_qt
                fts_query_str = " ".join(
                    w for w in query.split()
                    if re.sub(r"[^a-zA-Z0-9]+", "", w).lower() not in T._ADVICE_REQUEST_STOPWORDS
) or query
        if include_assistant is False:
            unlock_assistant = False
        else:
            unlock_assistant = bool(include_assistant) or (
                rc.assistant_history == "always"
                or (rc.assistant_history == "explicit_recall" and G.has_assistant_recall_cue(query))
)
        info["assistant_unlocked"] = unlock_assistant

        def _row_ok(row: Any, *, allow_archive_tier: bool = False) -> bool:
            if row is None or not row["active"]:
                return False
            tier = (row["tier"] if "tier" in row.keys() and row["tier"] else "core")
            if tier == "quarantine":
                return False
            if tier == "transient" and not include_transient:
                return False
            if tier == "archive" and not (include_archive or allow_archive_tier):
                return False
            if tier not in ("core", "transient", "archive"):
                return False
            rk = row["kind"]
            if rk not in allowed:
                return False
            if exclude_session and rk == "turn" and row["session_id"] == exclude_session and row["ref_id"] >= own_cut:
                return False
            if exclude_session and rk == "chunk" and row["session_id"] == exclude_session:
                return False
            if _too_recent(row, turn_before_ts, exclude_session):
                return False
            sp = row["speaker"]
            if sp == "assistant":
                if rk in ("atom", "chunk") and not unlock_assistant:
                    return False
                if rk == "turn" and rc.exclude_assistant_turns and not unlock_assistant:
                    return False
                # B2: Strict persona_id binding on ALL unlocked assistant content (even if persona_scoped=False or persona_id=None!).
                if unlock_assistant and rk in ("turn", "atom", "chunk"):
                    rpid = row["persona_id"] if "persona_id" in row.keys() else None
                    if (rpid or "") != (persona_id or ""):
                        return False
            if rk == "turn" and _is_nonfactual_turn(row["text"]):
                return False
            if _wrong_persona(row, persona_id, persona_scoped):
                return False
            return True

        # SQL-level tier & scope pushdown BEFORE LIMIT so archived turns or other personas never crowd out core hits.
        def _build_sql_filter(tiers: list[str]) -> tuple[str, list[Any]]:
            t_marks = ",".join("?" * len(tiers))
            sf = f"AND COALESCE(docs.tier,'core') IN ({t_marks}) "
            fa: list[Any] = list(tiers)
            if not unlock_assistant:
                sf += "AND NOT (docs.kind IN ('atom','chunk') AND docs.speaker='assistant') "
                if rc.exclude_assistant_turns:
                    sf += "AND NOT (docs.kind='turn' AND docs.speaker='assistant') "
            else:
                # B2: Strictly isolate assistant atoms/chunks/turns to exact matching persona_id (NULL == NULL).
                sf += "AND NOT (docs.speaker='assistant' AND docs.kind IN ('turn','atom','chunk') AND COALESCE(docs.persona_id,'') != ?) "
                fa.append(persona_id or "")
            if persona_scoped and persona_id:
                sf += (
                    "AND (COALESCE(docs.scope,'user')='user' OR docs.persona_id=?) "
                    "AND NOT (docs.kind='episode' AND docs.persona_id IS NOT NULL AND docs.persona_id != ?) "
                    "AND NOT (docs.kind IN ('turn','atom','chunk') AND docs.speaker='assistant' "
                    "AND docs.persona_id IS NOT NULL AND docs.persona_id != ?) "
)
                fa.extend([persona_id, persona_id, persona_id])
            else:
                sf += "AND COALESCE(docs.scope,'user')='user' "
            return sf, fa

        allowed_tiers = ["core"]
        if include_transient:
            allowed_tiers.append("transient")
        if include_archive:
            allowed_tiers.append("archive")
        sql_filter, filter_args = _build_sql_filter(allowed_tiers)

        # Route 1: FTS5 keyword (v3.0/v4.1 F5: corpus-DF anchor allowance + advice request stopword filtering)
        fts: dict[int, int] = {}
        fts_idf: dict[int, float] = {}
        rows: dict[int, Any] = {}
        mq = T.fts_query(fts_query_str, en_lexical=en_lex)
        need = min(rc.min_fts_terms, max(1, len(fts_qterms_c)))
        tok_freq: dict[str, int] = {}
        corpus_n = lib.corpus_doc_count() if rc.v41_fast else 0
        owner_terms_low = {
            t for nm in (eff_disp, self.cfg.character_name) if nm
            for t in T.collapsed_terms(nm, query=True, en_lexical=en_lex)
        }
        if mq:
            res = lib.q_read(
                f"SELECT {_DOC_COLS}, bm25(docs_fts) AS b FROM docs_fts JOIN docs ON docs.id = docs_fts.rowid "
                f"WHERE docs_fts MATCH ? AND docs.active=1 {sql_filter} ORDER BY b LIMIT ?",
                (mq, *filter_args, rc.fts_limit * 2),
)
            ok_res: list[tuple[Any, set[str], float]] = []
            for row in res:
                if not _row_ok(row):
                    continue
                matched = fts_qterms_c & T.collapsed_terms(row["text"], en_lexical=en_lex)
                if not matched:
                    continue
                ok_res.append((row, matched, float(row["b"] or 0.0)))
                if en_lex:
                    for mt in matched:
                        tok_freq[mt] = tok_freq.get(mt, 0) + 1
            if rc.intent_router and ok_res:
                # IDF-weighted filtering and ranking: stops high-DF generic words from outranking rare topic anchors.
                # v4.1 F5 (B3 fix): Compare TRUE corpus DF (`lib.term_fts_df(mt)`) against `<= 5%` of `corpus_n`
                # (instead of capped top-100 window count!) so large DBs never disable the single-term filter!
                scored_fts: list[tuple[float, Any, float]] = []
                single_df_cap = max(12, int(round(corpus_n * 0.05))) if (rc.v41_fast and corpus_n > 0) else 12
                for idx_f, (row, matched, bm) in enumerate(ok_res):
                    idf_sum = sum(1.0 / math.log(2.0 + float(tok_freq.get(mt, 1))) for mt in matched)
                    if len(matched) < need:
                        if not (en_lex and len(matched) == 1):
                            continue
                        mt = next(iter(matched))
                        if len(mt) < 3:
                            continue
                        if rc.v41_fast and mt in owner_terms_low:
                            continue
                        eff_df = lib.term_fts_df(mt) if (rc.v41_fast and corpus_n > 0) else tok_freq.get(mt, 999)
                        if eff_df > single_df_cap:
                            continue
                    # Combine BM25 rank signal with rare-term IDF sum
                    scored_fts.append((idf_sum + 0.35 / (1.0 + 0.1 * idx_f), row, idf_sum))
                scored_fts.sort(key=lambda x: -x[0])
                for r, (_, row, idf_sum) in enumerate(scored_fts[: rc.fts_limit], 1):
                    did = int(row["id"])
                    fts[did] = r
                    fts_idf[did] = idf_sum
                    rows[did] = row
            else:
                r = 0
                for row, matched, _ in ok_res:
                    if len(matched) < need:
                        # Allow a 1-term match ONLY under en_lexical when that single term is a genuinely rare topic
                        # word (not a high-DF speaker/entity hub), preserving absent-premise precision.
                        if not (en_lex and len(matched) == 1 and len(qterms_c) <= 5):
                            continue
                        mt = next(iter(matched))
                        if len(mt) < 4 or tok_freq.get(mt, 999) > 16:
                            continue
                    r += 1
                    did = int(row["id"])
                    fts[did] = r
                    rows[did] = row
                    if r >= rc.fts_limit:
                        break
        info["fts_ms"] = (time.perf_counter() - t0) * 1000

        # Route 3: independent SQL date-range channel (d0/d1/said_date; v3.0 defers relevance ranking until qvec ready)
        rng = T.date_range(query, self._now(now))
        date_hits: dict[int, int] = {}
        date_rel: dict[int, float] = {}
        raw_date_rows: list[Any] = []
        if rc.date_channel and rng is not None:
            r0s, r1s = rng[0].isoformat(), rng[1].isoformat()
            d_lim = min(128, max(48, k * 8)) if rc.intent_router else max(16, k * 4)
            dres = lib.q_read(
                f"SELECT {_DOC_COLS} FROM docs WHERE active=1 {sql_filter} AND ("
                "(d0 IS NOT NULL AND d0 <= ? AND COALESCE(d1, d0) >= ?) "
                "OR (said_date IS NOT NULL AND said_date >= ? AND said_date <= ?)"
                ") ORDER BY CASE kind WHEN 'atom' THEN 0 WHEN 'near' THEN 0 WHEN 'episode' THEN 1 "
                "WHEN 'fact' THEN 2 WHEN 'chunk' THEN 3 ELSE 4 END, "
                "ts DESC LIMIT ?",
                (*filter_args, r1s, r0s, r0s, r1s, d_lim),
)
            if rc.intent_router:
                for row in dres:
                    if _row_ok(row):
                        raw_date_rows.append(row)
            else:
                r = 0
                for row in dres:
                    if not _row_ok(row):
                        continue
                    r += 1
                    date_hits[int(row["id"])] = r
                    rows[int(row["id"])] = row

        # Route 4: zero-dependency phonetic/homophone channel (ASR typo recovery; skip on pure non-CJK queries!)
        phon_hits: dict[int, int] = {}
        if rc.phonetic_channel and T.has_cjk(query):
            pq = T.phonetic_fts_query(query)
            if pq:
                q_pt = set(T.phonetic_terms(query, query=True))
                pres = lib.q_read(
                    f"SELECT {_DOC_COLS}, bm25(docs_fts_phonetic) AS b FROM docs_fts_phonetic "
                    "JOIN docs ON docs.id = docs_fts_phonetic.rowid "
                    f"WHERE docs_fts_phonetic MATCH ? AND docs.active=1 {sql_filter} ORDER BY b LIMIT ?",
                    (pq, *filter_args, rc.fts_limit),
)
                r = 0
                for row in pres:
                    if not _row_ok(row):
                        continue
                    if not (q_pt & set(T.phonetic_terms(row["text"], query=True))):
                        continue
                    r += 1
                    phon_hits[int(row["id"])] = r
                    rows[int(row["id"])] = row
                    if r >= rc.fts_limit:
                        break

        # Route 5: local SQLite IDF-weighted entity channel (zero LLM, <1 ms; v3.0 CJK + v4.1 A2 entity_seed!)
        entity_hits: dict[int, int] = {}
        query_rare_eids: list[int] = []
        if rc.entity_channel and "atom" in allowed:
            cand_aliases = _query_entity_aliases(query)
            eids_set: set[int] = set()
            seed_eids_set: set[int] = set()
            if cand_aliases:
                amarks = ",".join("?" * len(cand_aliases))
                for er in lib.q_read(
                    f"SELECT DISTINCT entity_id FROM entity_alias WHERE alias_norm IN ({amarks})",
                    tuple(cand_aliases),
):
                    eids_set.add(int(er[0]))
            if entity_seed:
                # N14 fix: Query indexed entity_alias only (no redundant full-table lower(canonical) scan!)
                seed_norms = [T.normalize(str(s)) for s in entity_seed if isinstance(s, str) and s.strip()]
                seed_norms = [s for s in seed_norms if s]
                if seed_norms:
                    smarks = ",".join("?" * len(seed_norms))
                    for er in lib.q_read(
                        f"SELECT DISTINCT entity_id FROM entity_alias WHERE alias_norm IN ({smarks})",
                        tuple(seed_norms),
):
                        eid_s = int(er[0])
                        eids_set.add(eid_s)
                        seed_eids_set.add(eid_s)
            # v3.0 R9/N10 fix: CJK substring alias lookup with compound-prefix guard (so '京都' never matches '東京都'!).
            if T.has_cjk(query):
                qn_cjk = T.normalize(query)
                _CJK_COMPOUND_PREF = frozenset("東西南北东西南北大新旧舊本全")
                for an, eid in lib.entity_alias_index():
                    idx = qn_cjk.find(an)
                    if idx < 0:
                        continue
                    if len(an) == 2 and idx > 0 and qn_cjk[idx - 1] in _CJK_COMPOUND_PREF:
                        continue
                    eids_set.add(eid)
            eids = sorted(eids_set)
            if eids:
                emarks = ",".join("?" * len(eids))
                df_map = {
                    int(dr[0]): int(dr[1]) for dr in lib.q_read(
                        f"SELECT entity_id, COUNT(*) FROM atom_entities WHERE entity_id IN ({emarks}) GROUP BY entity_id",
                        tuple(eids),
)
                }
                # Strictly skip hub entities (df > entity_hub_cap, e.g. speaker/owner names) so they never
                # inflate unrelated generic atoms above rare topic matches! Under v4_fast multi_list queries,
                # allow non-person topic entities up to topic_hub_cap while keeping speaker/owner hubs capped.
                # Explicitly provided entity_seed (validated by SOTA against firewall-filtered inventory) bypasses
                # only the hub cap while every returned atom still undergoes full _row_ok + sql_filter firewall!
                if rc.v4_fast and intent == "multi_list" and rc.topic_hub_cap > rc.entity_hub_cap:
                    owner_norms = {T.normalize(x) for x in (eff_disp, self.cfg.character_name) if x}
                    eid_names = {
                        int(er[0]): T.normalize(str(er[1] or ""))
                        for er in lib.q_read(
                            f"SELECT id, canonical FROM entities WHERE id IN ({emarks})",
                            tuple(eids),
)
                    }
                    use_eids = [
                        e for e in eids
                        if e in seed_eids_set or df_map.get(e, 0) <= (
                            rc.entity_hub_cap if (eid_names.get(e, "") in owner_norms) else rc.topic_hub_cap
)
                    ]
                else:
                    use_eids = [e for e in eids if e in seed_eids_set or df_map.get(e, 0) <= rc.entity_hub_cap]
                query_rare_eids = use_eids
                if use_eids:
                    umarks = ",".join("?" * len(use_eids))
                    ae_rows = lib.q_read(
                        f"SELECT atom_id, entity_id FROM atom_entities WHERE entity_id IN ({umarks})",
                        tuple(use_eids),
)
                    a_scores: dict[int, float] = {}
                    for aer in ae_rows:
                        aid = int(aer["atom_id"])
                        eid = int(aer["entity_id"])
                        idf = 1.0 / math.log(2.0 + float(df_map.get(eid, 1)))
                        a_scores[aid] = a_scores.get(aid, 0.0) + idf
                    ent_cap = 48 if rc.intent_router else 24
                    ranked_aids = [
                        aid for aid, _ in sorted(
                            a_scores.items(),
                            key=lambda kv: (-kv[1], -kv[0]),
)[:ent_cap]
                    ]
                    if ranked_aids:
                        rmarks = ",".join("?" * len(ranked_aids))
                        by_aid: dict[int, Any] = {}
                        # N9: '+active=1' forces SQLite to choose docs_ref(kind, ref_id) even without sqlite_stat1!
                        for row in lib.q_read(
                            f"SELECT {_DOC_COLS} FROM docs WHERE kind='atom' AND +active=1 AND ref_id IN ({rmarks}) {sql_filter}",
                            (*ranked_aids, *filter_args),
):
                            if _row_ok(row):
                                by_aid[int(row["ref_id"])] = row
                        r = 0
                        for aid in ranked_aids:
                            row = by_aid.get(aid)
                            if row is None:
                                continue
                            r += 1
                            did = int(row["id"])
                            entity_hits[did] = r
                            rows[did] = row

        # Route 2: vector (calibrated adaptive floor + smart hot fill + pre-filter starvation fix)
        vec: dict[int, tuple[int, float]] = {}
        vec_ids_arr: Any = None
        vec_mat_arr: Any = None
        eff_floor = rc.min_sim
        if fut is not None:
            remain = deadline - time.perf_counter() - 0.004
            try:
                qvec = fut.result(timeout=max(0.0, remain))[0]
            except FutureTimeout:
                info["mode"] = "keyword-fallback"
                qvec = None
            except Exception as e:  # embedding unavailable
                info["mode"] = "keyword-fallback"
                info["error"] = type(e).__name__
                qvec = None
        if qvec is not None:
            vm_remain = max(0.005, deadline - time.perf_counter() - 0.004)
            try:
                ids, mat = lib.vector_matrix(
                    self.embedder.model_id,
                    **_matrix_args(rc, include_non_core=(include_transient or include_archive)),
                    wait_timeout_s=vm_remain,
)
            except TimeoutError:
                info["mode"] = "keyword-fallback"
                info["error"] = "vector_matrix_timeout"
                qvec = None
            else:
                info["mode"] = "hybrid"
                vec_ids_arr, vec_mat_arr = ids, mat
        if qvec is not None and vec_ids_arr is not None and vec_mat_arr is not None:
            ids, mat = vec_ids_arr, vec_mat_arr
            if len(ids) and mat.shape[1] == qvec.shape[0]:
                sims = mat @ qvec
                if rc.adaptive_vec and len(sims) >= 8:
                    mu = float(np.mean(sims))
                    sd = float(np.std(sims))
                    eff_vec_z = min(rc.vec_z, 1.15) if (rc.v4_fast and intent == "multi_list") else rc.vec_z
                    eff_floor = min(rc.min_sim, max(rc.vec_abs_floor, mu + eff_vec_z * sd))
                # N6: When len(sims) < 8, keep strict rc.min_sim so tiny DBs never admit background noise!
                info["vec_floor"] = round(eff_floor, 4)
                eff_vec_lim = max(rc.vec_limit, 72) if (rc.v4_fast and intent == "multi_list") else rc.vec_limit
                # v3.0 pre-filter starvation guard: fetch wider pre-filter pool when assistant rows are filtered out.
                mult = 6 if (rc.intent_router and not unlock_assistant) else 3
                top_n = min(len(sims), eff_vec_lim * mult)
                if len(sims) > top_n:
                    part = np.argpartition(-sims, top_n - 1)[:top_n]
                    order = part[np.argsort(-sims[part])]
                else:
                    order = np.argsort(-sims)
                want = [int(ids[i]) for i in order if sims[i] >= eff_floor]
                missing = [i for i in want if i not in rows]
                if missing:
                    for row in lib.q_read(
                        f"SELECT {_DOC_COLS} FROM docs WHERE active=1 AND id IN ({','.join('?' * len(missing))})",
                        tuple(missing),
):
                        rows[int(row["id"])] = row
                r = 0
                for i in order:
                    did = int(ids[i])
                    if sims[i] < eff_floor:
                        break
                    row = rows.get(did)
                    if not _row_ok(row, allow_archive_tier=rc.smart_hot_fill):
                        continue
                    r += 1
                    vec[did] = (r, float(sims[i]))
                    if r >= eff_vec_lim:
                        break

        # Reuse in-memory vector_matrix rows before hitting SQLite BLOBs (bit-identical float32 views).
        _vec_row_idx: dict[int, int] | None = None

        def _lookup_doc_vecs(doc_ids: list[int]) -> dict[int, np.ndarray]:
            nonlocal _vec_row_idx
            if qvec is None or self.embedder is None or not doc_ids:
                return {}
            uniq = [int(i) for i in dict.fromkeys(doc_ids) if i]
            if not uniq:
                return {}
            out: dict[int, np.ndarray] = {}
            missing_ids: list[int] = []
            if vec_ids_arr is not None and vec_mat_arr is not None and len(vec_ids_arr):
                if _vec_row_idx is None:
                    _vec_row_idx = {int(did_v): idx for idx, did_v in enumerate(vec_ids_arr)}
                for did_q in uniq:
                    idx = _vec_row_idx.get(did_q)
                    if idx is not None:
                        out[did_q] = vec_mat_arr[idx]
                    else:
                        missing_ids.append(did_q)
            else:
                missing_ids = uniq
            if missing_ids:
                out.update(lib.docs_vectors_by_ids(self.embedder.model_id, missing_ids))
            return out

        # v3.0 R4 fix: Relevance-ranked Route 3 (date_hits) inside the date window so same-day off-topic atoms
        # NEVER bury on-topic memories!
        if rc.intent_router and raw_date_rows:
            need_dvecs = [
                int(r["id"]) for r in raw_date_rows
                if int(r["id"]) not in vec and qvec is not None and self.embedder is not None
            ]
            dvecs = _lookup_doc_vecs(need_dvecs) if need_dvecs else {}
            scored_d: list[tuple[float, Any, float | None]] = []
            for row in raw_date_rows:
                did = int(row["id"])
                sim_d = vec[did][1] if did in vec else None
                if sim_d is None and did in dvecs and qvec is not None and dvecs[did].shape == qvec.shape:
                    sim_d = float(np.dot(dvecs[did], qvec))
                ov = qterms_c & T.collapsed_terms(row["text"], en_lexical=en_lex)
                idf_ov = sum(1.0 / math.log(2.0 + float(tok_freq.get(mt, 1))) for mt in ov)
                rel = (0.72 * max(0.0, sim_d or 0.0)) + (0.28 * min(1.0, idf_ov / 1.2))
                scored_d.append((rel, row, sim_d))
            scored_d.sort(key=lambda x: -x[0])
            top_rel = max(scored_d[0][0], 1e-6) if scored_d else 1.0
            for r_idx, (rel, row, sim_d) in enumerate(scored_d[: min(32, max(16, k * 2))], 1):
                did = int(row["id"])
                date_hits[did] = r_idx
                date_rel[did] = min(1.0, rel / top_rel)
                rows[did] = row
                if sim_d is not None and did not in vec and sim_d >= eff_floor:
                    vec[did] = (rc.vec_limit + r_idx, sim_d)

        # Bounded cold-archive fallback (B8: also triggers on unlock_assistant so archived assistant turns are recoverable)
        arch_hits: dict[int, int] = {}
        exact_hot_cnt = len(set(fts) | set(entity_hits))
        if (rc.archive_fallback and not include_archive
                and (exact_hot_cnt < rc.archive_min_strong_hits or unlock_assistant)
                and mq and (deadline - time.perf_counter()) > 0.005):
            arch_sf, arch_fa = _build_sql_filter(["archive"])
            ares = lib.q_read(
                f"SELECT {_DOC_COLS}, bm25(docs_fts) AS b FROM docs_fts JOIN docs ON docs.id = docs_fts.rowid "
                f"WHERE docs_fts MATCH ? AND docs.active=1 {arch_sf} ORDER BY b LIMIT ?",
                (mq, *arch_fa, max(8, rc.archive_limit)),
)
            acands = [row for row in ares if _row_ok(row, allow_archive_tier=True)]
            arch_vecs = (
                _lookup_doc_vecs([int(r["id"]) for r in acands])
                if (qvec is not None and acands and self.embedder is not None) else {}
)
            scored_arch: list[tuple[float, Any, float | None]] = []
            for row in acands:
                did = int(row["id"])
                ov_cnt = len(qterms_c & T.collapsed_terms(row["text"], en_lexical=en_lex))
                av = arch_vecs.get(did)
                asim = float(np.dot(av, qvec)) if (av is not None and qvec is not None and av.shape == qvec.shape) else None
                if ov_cnt >= need or (asim is not None and asim >= eff_floor):
                    scored_arch.append(((asim or 0.0) + 0.05 * ov_cnt, row, asim))
            scored_arch.sort(key=lambda x: -x[0])
            for r_idx, (_, row, asim) in enumerate(scored_arch[: min(12, rc.archive_limit)], 1):
                did = int(row["id"])
                arch_hits[did] = r_idx
                rows[did] = row
                if asim is not None and did not in vec:
                    vec[did] = (rc.vec_limit + r_idx, asim)

        # Fuse all active channels via RRF (with v3.0 relevance-scaled time_boost when intent_router is on)
        default_kw = {"atom": 1.05, "chunk": 0.72, "topic": 1.02 if rc.memscenes else 1.0}
        hits: list[MemoryHit] = []
        for did in set(fts) | set(vec) | set(date_hits) | set(phon_hits) | set(entity_hits) | set(arch_hits):
            row = rows[did]
            s = 0.0
            if did in fts:
                s += 1.0 / (rc.rrf_k + fts[did])
            if did in vec and did not in arch_hits:
                s += 1.0 / (rc.rrf_k + vec[did][0])
            if did in date_hits:
                w_d = (0.65 + 0.35 * date_rel.get(did, 0.5)) if rc.intent_router else 1.0
                s += w_d / (rc.rrf_k + date_hits[did])
            if did in phon_hits:
                s += 0.6 / (rc.rrf_k + phon_hits[did])
            if did in entity_hits:
                s += 0.75 / (rc.rrf_k + entity_hits[did])
            if did in arch_hits:
                s += 0.85 / (rc.rrf_k + arch_hits[did])
            s *= rc.kind_weights.get(row["kind"], default_kw.get(row["kind"], 1.0))
            if rng is not None:
                edge = timedelta(days=rc.time_edge_days)
                matched_date = False
                if row["d0"]:
                    d0 = T.parse_iso_date(row["d0"])
                    d1 = T.parse_iso_date(row["d1"]) or d0
                    if d0 and d0 - edge <= rng[1] and rng[0] <= d1 + edge:
                        matched_date = True
                if not matched_date and "said_date" in row.keys() and row["said_date"]:
                    sd = T.parse_iso_date(row["said_date"])
                    if sd and rng[0] - edge <= sd <= rng[1] + edge:
                        matched_date = True
                if matched_date:
                    if rc.intent_router:
                        rel_f = date_rel.get(did, 0.75 if (did in fts or did in vec or did in entity_hits) else 0.25)
                        s *= 1.0 + (rc.time_boost - 1.0) * (0.25 + 0.75 * rel_f)
                    else:
                        s *= rc.time_boost
            if rc.v4_fast and intent == "pref_advice" and row["kind"] in ("fact", "atom"):
                s *= 1.12
            if min_score > 0.0 and s < min_score:
                continue
            r_sd = row["said_date"] if "said_date" in row.keys() else None
            hits.append(MemoryHit(
                kind=row["kind"], text=row["text"], score=s, doc_id=did, ref_id=row["ref_id"],
                speaker=row["speaker"], session_id=row["session_id"], ts=row["ts"],
                date=row["d0"] if row["kind"] in ("near", "episode", "atom") else None,
                sim=vec[did][1] if did in vec else None, fts_rank=fts.get(did),
                vec_rank=vec[did][0] if (did in vec and did not in arch_hits) else None,
                said_date=r_sd, full_dates=rc.full_dates,
                display_name=eff_disp, v3_time_reconcile=rc.v3_time_reconcile,
                v4_date_render=rc.v4_fast,
))
        hits.sort(key=lambda h: -h.score)

        # Bounded associative expansion: v3.0 R2 O(N) Entity + Same-Session Adjacent-Turn Ripple (<1 ms, zero mat@mat.T!)
        exp_added = 0
        if (rc.ripple_ppr and "atom" in allowed and (deadline - time.perf_counter()) > 0.004):
            g = lib.ripple_graph(self.embedder.model_id if self.embedder else None, hub_cap=rc.entity_hub_cap)
            atom_meta = g["atom_meta"]
            if atom_meta:
                def _aid_visible(aid: int) -> bool:
                    m = atom_meta.get(aid)
                    if m is None:
                        return False
                    _, _, asc, apid, _ = m
                    if asc == "persona":
                        return bool(persona_scoped and persona_id and apid == persona_id)
                    return True

                ent_to_atoms = g["ent_to_atoms"]
                atom_to_ents = g["atom_to_ents"]
                ent_df = g["ent_df"]
                session_atoms = g.get("session_atoms") or {}
                existing_dids = {h.doc_id for h in hits}

                # Path A: Exact non-hub entity associative expansion (1-hop + light 2-hop)
                ent_spread: dict[int, float] = {}
                top_anchors = [h for h in hits[:4] if h.kind == "atom" and h.speaker == "user"]
                seed_mass: dict[int, float] = {}
                if top_anchors:
                    s_max = max(top_anchors[0].score, 1e-6)
                    for h in top_anchors:
                        if _aid_visible(h.ref_id):
                            seed_mass[h.ref_id] = max(seed_mass.get(h.ref_id, 0.0), h.score / s_max)
                for qeid in query_rare_eids:
                    for aid in ent_to_atoms.get(qeid, ()):
                        if _aid_visible(aid):
                            idf = 1.0 / math.log(2.0 + float(ent_df.get(qeid, 2)))
                            seed_mass[aid] = max(seed_mass.get(aid, 0.0), 0.7 * idf)
                for s_aid, sm in seed_mass.items():
                    s_sid = atom_meta[s_aid][1]
                    for eid in atom_to_ents.get(s_aid, ())[:4]:
                        nbrs = ent_to_atoms.get(eid, ())
                        if not nbrs:
                            continue
                        w_e = (1.0 / math.log(2.0 + float(ent_df.get(eid, 2)))) / max(1.0, math.sqrt(len(nbrs)))
                        for naid in nbrs:
                            if naid == s_aid or not _aid_visible(naid):
                                continue
                            bonus = 1.2 if atom_meta[naid][1] != s_sid else 0.75
                            ent_spread[naid] = ent_spread.get(naid, 0.0) + sm * w_e * bonus

                # Path B: Same-session adjacent-turn rescue (top-2 user atoms |dt|<=4) + top-1 episode session rescue!
                # Check top_k_dids (not all 100+ raw candidates) so relevant same-session atoms buried at rank #20..#60
                # can be promoted into top-k in-place rather than silently truncated!
                top_k_dids = {h.doc_id for h in hits[:k]}
                hit_by_did = {h.doc_id: h for h in hits}
                sess_cands: dict[int, tuple[float, float]] = {}  # aid -> (anchor_score, proximity_bonus)
                for h in hits[:3]:
                    if h.kind == "atom" and h.speaker == "user" and h.ref_id in atom_meta:
                        _, h_sid, _, _, h_tid = atom_meta[h.ref_id]
                        if h_sid and h_tid is not None:
                            for n_tid, naid, ndid in session_atoms.get(h_sid, ()):
                                if naid == h.ref_id or ndid in top_k_dids or not _aid_visible(naid):
                                    continue
                                dt_turn = abs(n_tid - h_tid)
                                if n_tid >= 0 and dt_turn <= 4:
                                    prox = 1.0 if dt_turn <= 2 else 0.75
                                    prev = sess_cands.get(naid)
                                    val = (h.score, prox)
                                    if prev is None or val[0] * val[1] > prev[0] * prev[1]:
                                        sess_cands[naid] = val
                top_ep = next((h for h in hits[:3] if h.kind == "episode" and h.session_id), None)
                if top_ep is not None and top_ep.session_id:
                    for _, naid, ndid in session_atoms.get(top_ep.session_id, ()):
                        if ndid in top_k_dids or not _aid_visible(naid):
                            continue
                        prev = sess_cands.get(naid)
                        val = (top_ep.score, 0.45)
                        if prev is None or (prev[1] < 0.70 and val[0] * val[1] > prev[0] * prev[1]):
                            sess_cands[naid] = val

                # Materialize bounded entity + same-session candidates in ONE indexed SQL lookup (+active=1 N9 fix!)
                ent_novel = [
                    aid for aid, _ in sorted(ent_spread.items(), key=lambda kv: -kv[1])
                    if atom_meta[aid][0] not in existing_dids
                ][: max(8, rc.entity_max_neighbors * 2)]
                sess_novel = [
                    aid for aid, _ in sorted(sess_cands.items(), key=lambda kv: (-kv[1][1], -kv[1][0]))
                    if atom_meta[aid][0] not in top_k_dids
                ][:16]
                all_novel = list(dict.fromkeys(ent_novel + sess_novel))
                if all_novel and hits:
                    nmarks = ",".join("?" * len(all_novel))
                    cand_rows = [
                        nr for nr in lib.q_read(
                            f"SELECT {_DOC_COLS} FROM docs WHERE kind='atom' AND +active=1 AND ref_id IN ({nmarks}) {sql_filter}",
                            (*all_novel, *filter_args),
)
                        if int(nr["id"]) not in top_k_dids and _row_ok(nr)
                    ]
                    n_vecs = (
                        _lookup_doc_vecs([int(nr["id"]) for nr in cand_rows])
                        if (qvec is not None and cand_rows and self.embedder is not None) else {}
)
                    ripple_floor = max(0.70, eff_floor - 0.06)
                    top_ref_score = hits[0].score

                    # 1) Add up to rc.entity_max_neighbors entity-expanded atoms (strict anti-hallucination gate N1!)
                    ent_set = set(ent_novel)
                    scored_ent: list[tuple[float, Any, float | None]] = []
                    for nr in cand_rows:
                        aid_n = int(nr["ref_id"])
                        if aid_n not in ent_set:
                            continue
                        did_n = int(nr["id"])
                        nv = n_vecs.get(did_n)
                        sim_n = float(np.dot(nv, qvec)) if (nv is not None and qvec is not None and nv.shape == qvec.shape) else None
                        ov_n = len(qterms_c & T.collapsed_terms(nr["text"], en_lexical=en_lex))
                        # N1 fix: When sim_n is None (keyword mode), REQUIRE ov_n > 0 so off-topic hops never leak!
                        if sim_n is None:
                            if ov_n == 0:
                                continue
                        elif sim_n < ripple_floor and ov_n == 0:
                            continue
                        scored_ent.append((ent_spread.get(aid_n, 0.0) + 0.5 * (sim_n or 0.0) + 0.1 * ov_n, nr, sim_n))
                    scored_ent.sort(key=lambda x: -x[0])
                    base_ent_sc = min(top_ref_score * 0.55, 0.85 / (rc.rrf_k + 1.0))
                    if min_score <= 0.0 or base_ent_sc >= min_score:
                        for _, nr, sim_n in scored_ent[: max(1, rc.entity_max_neighbors)]:
                            did_n = int(nr["id"])
                            if did_n in existing_dids:
                                continue
                            existing_dids.add(did_n)
                            hits.append(MemoryHit(
                                kind="atom", text=nr["text"], score=base_ent_sc, doc_id=did_n,
                                ref_id=int(nr["ref_id"]), speaker=nr["speaker"], session_id=nr["session_id"],
                                ts=nr["ts"], date=nr["d0"], sim=sim_n,
                                said_date=nr["said_date"] if "said_date" in nr.keys() else None,
                                full_dates=rc.full_dates, display_name=eff_disp,
                                v3_time_reconcile=rc.v3_time_reconcile,
                                v4_date_render=rc.v4_fast,
))
                            exp_added += 1

                    # 2) Add or promote bounded same-session rescue atoms (adjacent turns |dt|<=4 or top-1 episode session)
                    scored_sess: list[tuple[float, Any, float | None, float]] = []
                    sess_floor = max(0.68, eff_floor - 0.12)
                    sess_max = 3 if k >= 10 else (2 if k >= 5 else 1)
                    for nr in cand_rows:
                        aid_n = int(nr["ref_id"])
                        did_n = int(nr["id"])
                        sc_pair = sess_cands.get(aid_n)
                        if sc_pair is None or did_n in top_k_dids:
                            continue
                        nv = n_vecs.get(did_n)
                        sim_n = float(np.dot(nv, qvec)) if (nv is not None and qvec is not None and nv.shape == qvec.shape) else None
                        ov_n = len(qterms_c & T.collapsed_terms(nr["text"], en_lexical=en_lex))
                        if sim_n is None:
                            if ov_n == 0:
                                continue
                        elif sim_n < sess_floor and ov_n == 0:
                            continue
                        # Bonus when atom has an explicit event date matching the query date window
                        d_bonus = 0.0
                        if rng is not None and nr["d0"]:
                            nd0 = T.parse_iso_date(nr["d0"])
                            if nd0 and rng[0] <= nd0 <= rng[1]:
                                d_bonus = 0.10
                        rel_sc = (sim_n or 0.72) + 0.14 * min(3, ov_n) + 0.12 * sc_pair[1] + d_bonus
                        scored_sess.append((rel_sc, nr, sim_n, sc_pair[0]))
                    scored_sess.sort(key=lambda x: -x[0])
                    s_added = 0
                    for _, nr, sim_n, anc_sc in scored_sess:
                        if s_added >= sess_max:
                            break
                        did_n = int(nr["id"])
                        if did_n in top_k_dids:
                            continue
                        s_sc = anc_sc * 0.65
                        if min_score > 0.0 and s_sc < min_score:
                            continue
                        top_k_dids.add(did_n)
                        if did_n in hit_by_did:
                            # Promote buried same-session candidate in-place (zero duplicate hits!)
                            if s_sc > hit_by_did[did_n].score:
                                hit_by_did[did_n].score = s_sc
                                exp_added += 1
                        else:
                            existing_dids.add(did_n)
                            nh = MemoryHit(
                                kind="atom", text=nr["text"], score=s_sc, doc_id=did_n,
                                ref_id=int(nr["ref_id"]), speaker=nr["speaker"], session_id=nr["session_id"],
                                ts=nr["ts"], date=nr["d0"], sim=sim_n,
                                said_date=nr["said_date"] if "said_date" in nr.keys() else None,
                                full_dates=rc.full_dates, display_name=eff_disp,
                                v3_time_reconcile=rc.v3_time_reconcile,
                                v4_date_render=rc.v4_fast,
)
                            hits.append(nh)
                            hit_by_did[did_n] = nh
                            exp_added += 1
                        s_added += 1
        elif (rc.entity_hops >= 1 and rc.entity_max_neighbors > 0 and "atom" in allowed
                and (deadline - time.perf_counter()) > 0.004):
            anchor_atoms = [h for h in hits[:4] if h.kind == "atom"]
            if anchor_atoms:
                anchor_aids = [h.ref_id for h in anchor_atoms]
                existing_dids = {h.doc_id for h in hits}
                amarks = ",".join("?" * len(anchor_aids))
                # Fixed exact DF via COUNT(DISTINCT ae2.atom_id) so shared seeds never double-count entity DF!
                ent_rows = lib.q_read(
                    f"SELECT ae.entity_id, COUNT(DISTINCT ae2.atom_id) AS df "
                    f"FROM atom_entities ae JOIN atom_entities ae2 ON ae2.entity_id = ae.entity_id "
                    f"WHERE ae.atom_id IN ({amarks}) GROUP BY ae.entity_id HAVING df <= ?",
                    (*anchor_aids, rc.entity_hub_cap),
)
                rare_eids = [int(er["entity_id"]) for er in ent_rows]
                if rare_eids:
                    rmarks = ",".join("?" * len(rare_eids))
                    n_aids = [
                        int(nr["atom_id"]) for nr in lib.q_read(
                            f"SELECT atom_id, COUNT(*) AS shared FROM atom_entities "
                            f"WHERE entity_id IN ({rmarks}) AND atom_id NOT IN ({amarks}) "
                            f"GROUP BY atom_id ORDER BY shared DESC, atom_id DESC LIMIT ?",
                            (*rare_eids, *anchor_aids, rc.entity_max_neighbors * 2),
)
                    ]
                    if n_aids:
                        nmarks = ",".join("?" * len(n_aids))
                        base_sc = min(anchor_atoms[0].score * 0.55, 0.88 / (rc.rrf_k + 1.0))
                        if min_score <= 0.0 or base_sc >= min_score:
                            for nr in lib.q_read(
                                f"SELECT {_DOC_COLS} FROM docs WHERE kind='atom' AND +active=1 AND ref_id IN ({nmarks}) {sql_filter}",
                                (*n_aids, *filter_args),
):
                                if int(nr["id"]) in existing_dids or not _row_ok(nr):
                                    continue
                                existing_dids.add(int(nr["id"]))
                                hits.append(MemoryHit(
                                    kind="atom", text=nr["text"], score=base_sc, doc_id=int(nr["id"]),
                                    ref_id=int(nr["ref_id"]), speaker=nr["speaker"], session_id=nr["session_id"],
                                    ts=nr["ts"], date=nr["d0"], said_date=nr["said_date"] if "said_date" in nr.keys() else None,
                                    full_dates=rc.full_dates, display_name=eff_disp,
                                    v3_time_reconcile=rc.v3_time_reconcile,
                                    v4_date_render=rc.v4_fast,
))
                                exp_added += 1
                                if exp_added >= rc.entity_max_neighbors:
                                    break
        if (rc.date_adjacent_days >= 1 and "atom" in allowed and G.has_temporal_cue(query)
                and (deadline - time.perf_counter()) > 0.004):
            if rc.v4_fast:
                # v4.0: Up to 4 distinct dated anchors across top-8 hits, scanning atoms + near + turns.
                dated_anchors = []
                seen_ad: set[str] = set()
                for h in hits[:8]:
                    ad_s = h.date or h.said_date
                    if ad_s and ad_s not in seen_ad:
                        seen_ad.add(ad_s)
                        dated_anchors.append(h)
                        if len(dated_anchors) >= 4:
                            break
                adj_cap = 4
            else:
                dated_anchors = [h for h in hits[:4] if h.date or h.said_date][:2]
                adj_cap = 2
            existing_dids = {h.doc_id for h in hits}
            adj_cands: list[tuple[float, Any]] = []
            for anc in dated_anchors:
                anchor_d = T.parse_iso_date(anc.date or anc.said_date)
                adj_sc = min(anc.score * 0.60, 0.88 / (rc.rrf_k + 1.0)) if rc.v4_fast else min(anc.score * 0.55, 0.85 / (rc.rrf_k + 1.0))
                if anchor_d is None or (min_score > 0.0 and adj_sc < min_score):
                    continue
                lo_d = (anchor_d - timedelta(days=rc.date_adjacent_days)).isoformat()
                hi_d = (anchor_d + timedelta(days=rc.date_adjacent_days)).isoformat()
                cand_rows = []
                if rc.v4_fast:
                    cand_rows = [
                        nr for nr in lib.q_read(
                            f"SELECT {_DOC_COLS} FROM docs WHERE active=1 AND kind IN ('atom','near','turn') {sql_filter} "
                            "AND ((d0 IS NOT NULL AND d0 >= ? AND d0 <= ?) OR (said_date >= ? AND said_date <= ?)) "
                            "ORDER BY CASE kind WHEN 'atom' THEN 0 WHEN 'near' THEN 1 ELSE 2 END, ts DESC LIMIT 36",
                            (*filter_args, lo_d, hi_d, lo_d, hi_d),
)
                        if int(nr["id"]) not in existing_dids and _row_ok(nr)
                    ]
                else:
                    # N9(b): Query atoms via atoms_dates index first, then rerank neighbors by query relevance!
                    adj_aids = [int(ar[0]) for ar in lib.q_read(
                        "SELECT id FROM atoms WHERE state='active' AND ("
                        "(event_d0 IS NOT NULL AND event_d0 >= ? AND event_d0 <= ?) "
                        "OR (said_date >= ? AND said_date <= ?)"
                        ") ORDER BY updated_ts DESC LIMIT 32",
                        (lo_d, hi_d, lo_d, hi_d),
)]
                    if adj_aids:
                        amarks_d = ",".join("?" * len(adj_aids))
                        cand_rows = [
                            nr for nr in lib.q_read(
                                f"SELECT {_DOC_COLS} FROM docs WHERE kind='atom' AND +active=1 AND ref_id IN ({amarks_d}) {sql_filter}",
                                (*adj_aids, *filter_args),
)
                            if int(nr["id"]) not in existing_dids and _row_ok(nr)
                        ]
                if not cand_rows:
                    continue
                c_vecs = (
                    _lookup_doc_vecs([int(nr["id"]) for nr in cand_rows])
                    if (qvec is not None and self.embedder is not None) else {}
)
                for nr in cand_rows:
                    did_n = int(nr["id"])
                    ov = len(qterms_c & T.collapsed_terms(nr["text"], en_lexical=en_lex))
                    nv = c_vecs.get(did_n)
                    sim_n = float(np.dot(nv, qvec)) if (nv is not None and qvec is not None and nv.shape == qvec.shape) else 0.0
                    adj_cands.append((sim_n + 0.15 * ov, (adj_sc, nr)))
            adj_cands.sort(key=lambda x: -x[0])
            d_adj = 0
            for _, (adj_sc, nr) in adj_cands:
                did_n = int(nr["id"])
                if did_n in existing_dids:
                    continue
                existing_dids.add(did_n)
                hits.append(MemoryHit(
                    kind=nr["kind"], text=nr["text"], score=adj_sc, doc_id=did_n,
                    ref_id=int(nr["ref_id"]), speaker=nr["speaker"], session_id=nr["session_id"],
                    ts=nr["ts"], date=nr["d0"], said_date=nr["said_date"] if "said_date" in nr.keys() else None,
                    full_dates=rc.full_dates, display_name=eff_disp,
                    v3_time_reconcile=rc.v3_time_reconcile, v4_date_render=rc.v4_fast,
))
                d_adj += 1
                if d_adj >= adj_cap:
                    break

            # v4.0 Fast (<1.5 ms, 0 LLM) dual-clause temporal join for relational date queries ("X day before Y")
            if rc.v4_fast and (deadline - time.perf_counter()) > 0.003:
                m_rel = re.search(
                    r"\b(?:the\s+day\s+before|the\s+day\s+after|the\s+week\s+before|the\s+week\s+after|"
                    r"day\s+before|day\s+after|before|after|prior\s+to|following|same\s+day\s+as)\b|"
                    r"(?:的前一天|的后一天|之前|之后|の前日|の翌日|の前に|の後に)",
                    query, re.I,
)
                if m_rel and m_rel.start() >= 4 and len(query) - m_rel.end() >= 4:
                    q_left = query[: m_rel.start()].strip()
                    q_right = query[m_rel.end() :].strip()
                    mql = T.fts_query(q_left, en_lexical=en_lex)
                    mqr = T.fts_query(q_right, en_lexical=en_lex)
                    if mql and mqr:
                        def _clause_dated(m_q: str) -> list[tuple[date, Any]]:
                            out_c: list[tuple[date, Any]] = []
                            for r_c in lib.q_read(
                                f"SELECT {_DOC_COLS}, bm25(docs_fts) AS b FROM docs_fts JOIN docs ON docs.id = docs_fts.rowid "
                                f"WHERE docs_fts MATCH ? AND docs.active=1 {sql_filter} ORDER BY b LIMIT 10",
                                (m_q, *filter_args),
):
                                if not _row_ok(r_c):
                                    continue
                                dc = T.parse_iso_date(r_c["d0"]) or T.parse_iso_date(r_c["said_date"])
                                if dc is not None:
                                    out_c.append((dc, r_c))
                            return out_c

                        lc = _clause_dated(mql)
                        rc_rows = _clause_dated(mqr) if (lc and (deadline - time.perf_counter()) > 0.002) else []
                        if lc and rc_rows:
                            rel_txt = m_rel.group(0).lower()
                            # N2 fix: Queries containing "before or after" / "after or before" are directionless!
                            either_dir = bool(re.search(r"\b(?:before\s+or\s+after|after\s+or\s+before)\b", query, re.I))
                            want_before = (not either_dir) and any(w in rel_txt for w in ("before", "prior", "前一天", "之前", "前日", "前に"))
                            want_after = (not either_dir) and any(w in rel_txt for w in ("after", "following", "后一天", "之后", "翌日", "後に"))
                            want_same = any(w in rel_txt for w in ("same day", "同一天", "同じ日"))
                            want_day = any(w in rel_txt for w in ("day", "前一天", "后一天", "前日", "翌日")) and not want_same
                            best_pair: tuple[tuple[int, int], Any, Any] | None = None
                            for dl, rl in lc:
                                for dr, rr in rc_rows:
                                    if int(rl["id"]) == int(rr["id"]):
                                        continue
                                    diff = (dl - dr).days
                                    gap = abs(diff)
                                    if gap > 7:
                                        continue
                                    # v4.1 Enforce exact signed day offset & direction (reject wrong-direction pairs!).
                                    if rc.v41_fast:
                                        if want_same:
                                            if diff != 0:
                                                continue
                                            rank_key = (0, 0)
                                        elif want_before:
                                            if diff >= 0:
                                                continue
                                            if want_day and diff != -1:
                                                continue
                                            rank_key = (0 if diff == -1 else 1, gap)
                                        elif want_after:
                                            if diff <= 0:
                                                continue
                                            if want_day and diff != 1:
                                                continue
                                            rank_key = (0 if diff == 1 else 1, gap)
                                        else:
                                            rank_key = (0, gap)
                                    else:
                                        if want_before and diff < 0:
                                            rank_key = (0 if (want_day and gap == 1) else 1, gap)
                                        elif want_after and diff > 0:
                                            rank_key = (0 if (want_day and gap == 1) else 1, gap)
                                        elif not want_before and not want_after:
                                            rank_key = (0, gap)
                                        else:
                                            rank_key = (2, gap)
                                    if best_pair is None or rank_key < best_pair[0]:
                                        best_pair = (rank_key, rl, rr)
                            if best_pair is not None and hits:
                                boost_sc = hits[0].score * 0.92
                                if min_score <= 0.0 or boost_sc >= min_score:
                                    hit_by_did_j = {h.doc_id: h for h in hits}
                                    for pr in (best_pair[1], best_pair[2]):
                                        pdid = int(pr["id"])
                                        if pdid in hit_by_did_j:
                                            hit_by_did_j[pdid].score = max(hit_by_did_j[pdid].score, boost_sc)
                                        else:
                                            existing_dids.add(pdid)
                                            hits.append(MemoryHit(
                                                kind=pr["kind"], text=pr["text"], score=boost_sc, doc_id=pdid,
                                                ref_id=int(pr["ref_id"]), speaker=pr["speaker"], session_id=pr["session_id"],
                                                ts=pr["ts"], date=pr["d0"],
                                                said_date=pr["said_date"] if "said_date" in pr.keys() else None,
                                                full_dates=rc.full_dates, display_name=eff_disp,
                                                v3_time_reconcile=rc.v3_time_reconcile, v4_date_render=True,
))
                                    exp_added += 1

        # Pure RRF sort preserved (Dev ablation confirmed pure RRF strictly outperforms linear score override!)
        if exp_added or (rc.date_adjacent_days >= 1):
            hits.sort(key=lambda h: -h.score)

        # v4.1 F4 Entity-Coverage Tail Selection (B2 + B5 + N9 fixes):
        # - Strictly controlled by `rc.coverage_select` (N9: can be turned off independently of v41_fast!).
        # - O(|pool|) SQL via `doc_entities_for_ids` + vectorized `np.isin` lookup (<0.8 ms even at 60K turns, B5!).
        # - B2 fix: Suppresses cosine >= dup_cos ONLY when candidate adds ZERO new entities, ZERO new dates, and ZERO new numbers!
        use_cov = bool(rc.coverage_select)
        if use_cov and k >= max(rc.coverage_head + 2, 8) and len(hits) > rc.coverage_head:
            cov_head = min(rc.coverage_head, k)
            cov_pool_n = max(rc.coverage_pool, k * 3)
            head_slice = list(hits[:cov_head])
            pool_slice = list(hits[cov_head:cov_pool_n])
            tail_rest = list(hits[cov_pool_n:])
            pool_dids_list = [h.doc_id for h in head_slice] + [h.doc_id for h in pool_slice]
            doc_ents = lib.doc_entities_for_ids(pool_dids_list)
            # Vectorized O(N) C-level lookup via np.isin (no Python loop over 60K hot_vec ids!)
            v_by_did: dict[int, Any] = {}
            if vec_ids_arr is not None and vec_mat_arr is not None and len(vec_ids_arr):
                pool_arr = np.fromiter(set(pool_dids_list), dtype=np.int64)
                hit_rows = np.nonzero(np.isin(vec_ids_arr, pool_arr))[0]
                for row_i in hit_rows:
                    v_by_did[int(vec_ids_arr[row_i])] = vec_mat_arr[row_i]
            cov_eids: set[int] = set()
            cov_dates_c: set[str] = set()
            cov_nums_c: set[str] = set()
            chosen_vecs: list[Any] = []
            for h_hd in head_slice:
                cov_eids.update(doc_ents.get(h_hd.doc_id, ()))
                if h_hd.date:
                    cov_dates_c.add(h_hd.date)
                if h_hd.said_date:
                    cov_dates_c.add(h_hd.said_date)
                cov_nums_c.update(T.extract_numbers(h_hd.text))
                vh = v_by_did.get(h_hd.doc_id)
                if vh is not None:
                    chosen_vecs.append(vh)
            pool_nums = {h.doc_id: T.extract_numbers(h.text) for h in pool_slice}
            # Precompute max similarity to currently chosen vectors via single matrix multiply!
            max_sim_to_chosen: dict[int, float] = {}
            if chosen_vecs:
                c_mat = np.stack(chosen_vecs)
                p_dids_v = [h.doc_id for h in pool_slice if h.doc_id in v_by_did]
                if p_dids_v:
                    p_mat = np.stack([v_by_did[d] for d in p_dids_v])
                    sim_m = p_mat @ c_mat.T
                    mvals = sim_m.max(axis=1)
                    for d, mv in zip(p_dids_v, mvals):
                        max_sim_to_chosen[d] = float(mv)
            reordered_tail: list[MemoryHit] = []
            skipped_dups: list[MemoryHit] = []
            alpha = float(rc.coverage_alpha)
            dup_cos = float(rc.coverage_dup_cos)
            target_tail = max(k * 2 - cov_head, 16)
            while pool_slice and len(reordered_tail) < target_tail:
                best_i = -1
                best_val = -1.0
                for idx_p, cand in enumerate(pool_slice):
                    c_ents = doc_ents.get(cand.doc_id, ())
                    new_n = sum(1 for e in c_ents if e not in cov_eids) if c_ents else 0
                    has_new_date = bool(
                        (cand.date and cand.date not in cov_dates_c)
                        or (cand.said_date and cand.said_date not in cov_dates_c)
)
                    has_new_num = bool(pool_nums.get(cand.doc_id, set()) - cov_nums_c)
                    if (dup_cos < 1.0 and new_n == 0 and not has_new_date and not has_new_num
                            and max_sim_to_chosen.get(cand.doc_id, -1.0) >= dup_cos):
                        continue
                    gain = 1.0 + alpha * min(2, new_n)
                    val = cand.score * gain
                    if val > best_val:
                        best_val = val
                        best_i = idx_p
                if best_i < 0:
                    skipped_dups.extend(pool_slice)
                    pool_slice.clear()
                    break
                chosen = pool_slice.pop(best_i)
                reordered_tail.append(chosen)
                cov_eids.update(doc_ents.get(chosen.doc_id, ()))
                if chosen.date:
                    cov_dates_c.add(chosen.date)
                if chosen.said_date:
                    cov_dates_c.add(chosen.said_date)
                cov_nums_c.update(pool_nums.get(chosen.doc_id, set()))
                vc = v_by_did.get(chosen.doc_id)
                if vc is not None and pool_slice:
                    for rem_h in pool_slice:
                        vr = v_by_did.get(rem_h.doc_id)
                        if vr is not None:
                            s_v = float(np.dot(vr, vc))
                            if s_v > max_sim_to_chosen.get(rem_h.doc_id, -1.0):
                                max_sim_to_chosen[rem_h.doc_id] = s_v
            hits = head_slice + reordered_tail + pool_slice + skipped_dups + tail_rest
        elif rc.v4_fast and intent == "multi_list" and k >= 6 and len(hits) > k:
            pool = list(hits[: max(48, k * 4)])
            tail = list(hits[max(48, k * 4) :])
            reordered: list[MemoryHit] = []
            cov_sess: set[str] = set()
            cov_dates: set[str] = set()
            while pool and len(reordered) < max(k * 2, 24):
                best_i = 0
                best_val = -1.0
                for idx_p, cand in enumerate(pool):
                    sid_p = cand.session_id or ""
                    dt_p = cand.date or cand.said_date or ""
                    gain = 1.0
                    if sid_p and sid_p not in cov_sess:
                        gain += 0.16
                    if dt_p and dt_p not in cov_dates:
                        gain += 0.08
                    val = cand.score * gain
                    if val > best_val:
                        best_val = val
                        best_i = idx_p
                chosen = pool.pop(best_i)
                reordered.append(chosen)
                if chosen.session_id:
                    cov_sess.add(chosen.session_id)
                if chosen.date or chosen.said_date:
                    cov_dates.add(chosen.date or chosen.said_date or "")
            hits = reordered + pool + tail

        # Pre-fetch atom provenance metadata for top candidate atoms when evidence_cards is enabled (1 fast SQL query).
        atom_meta_map: dict[int, Any] = {}
        if rc.evidence_cards:
            cand_aids = [h.ref_id for h in hits[: max(48, k * 4)] if h.kind == "atom"]
            if cand_aids:
                uniq_aids = list(dict.fromkeys(cand_aids))
                amarks = ",".join("?" * len(uniq_aids))
                for ar in lib.q_read(
                    f"SELECT id, session_id, evidence_turn_id, quote, subject, atype, event_d0, said_date, time_text "
                    f"FROM atoms WHERE id IN ({amarks})",
                    tuple(uniq_aids),
):
                    atom_meta_map[int(ar["id"])] = ar

        # Voice product k<=3 suppresses verbose episode summaries under evidence_cards or explicit max_episodes;
        # wider k>3 respects rc.max_episodes (0 = uncapped, preserving narrative synthesis).
        limit_eps = bool(rc.max_episodes > 0 or (rc.evidence_cards and k <= 3))
        ep_cap = 0 if k <= 3 else rc.max_episodes
        out: list[MemoryHit] = []
        seen: set[str] = set()
        out_meta: list[tuple[set[str], set[str], str | None, str | None]] = []
        seen_turn_slot: dict[tuple[str, int, str], int] = {}
        asst_used = 0
        ep_used = 0

        for h in hits:                      # the same sentence said twice is one memory
            if limit_eps and h.kind == "episode":
                if ep_used >= ep_cap:
                    continue
            key = T.normalize(h.text)
            if key in seen:
                continue

            # v3.0 Evidence Card turn-grouping: atoms sharing (session_id, evidence_turn_id, speaker) fold into
            # ONE slot instead of burning multiple top-k slots on sibling clauses of the same utterance!
            atom_tkey: tuple[str, int, str] | None = None
            if rc.evidence_cards and h.kind == "atom":
                ar = atom_meta_map.get(h.ref_id)
                if ar is not None:
                    h.subject = ar["subject"]
                    h.atype = ar["atype"]
                    # Keep h.date strictly as event_d0 (NEVER overwrite with said_date!) so relative time stays exact.
                    h.date = ar["event_d0"]
                    h.said_date = ar["said_date"]
                    h.time_text = ar["time_text"]
                    h.evidence_turn_id = int(ar["evidence_turn_id"]) if ar["evidence_turn_id"] is not None else None
                    if h.evidence_turn_id is not None:
                        atom_tkey = (str(h.session_id or ar["session_id"] or ""), h.evidence_turn_id, str(h.speaker or "user"))
                        if atom_tkey in seen_turn_slot:
                            slot_idx = seen_turn_slot[atom_tkey]
                            anchor = out[slot_idx]
                            ext_txt = h.text
                            if rc.v3_time_reconcile and h.said_date and h.date:
                                ext_src = " ".join(
                                    x for x in (h.time_text or "", str(ar["quote"] or "").strip(), ext_txt) if x
)
                                ext_rec = T.reconcile_en_last_weekday(T.parse_iso_date(h.said_date), h.date, ext_src)
                                if ext_rec and ext_rec != h.date and h.date in ext_txt:
                                    ext_txt = ext_txt.replace(h.date, ext_rec)
                            if (len(anchor.card_extras) < 2
                                    and T.overlap(anchor.text, ext_txt) < 0.78
                                    and all(T.overlap(ex, ext_txt) < 0.78 for ex in anchor.card_extras)):
                                anchor.card_extras = anchor.card_extras + (ext_txt,)
                            seen.add(key)
                            continue

            # Diversity dedup (v2.3 / v3.0 N5 provenance-safe upgrade): suppress high-overlap paraphrases,
            # while NEVER dropping a dated/numbered item AND only upgrading same-kind hits with full provenance!
            if en_lex and out_meta and h.kind != "topic":
                h_ct = T.collapsed_terms(h.text, query=True, en_lexical=True)
                h_nums = T.extract_numbers(h.text)
                if len(h_ct) >= 4:
                    is_near_dup = False
                    dup_thr = 0.92 if (rc.v4_fast and intent == "pref_advice") else 0.84
                    for p_idx, (p_ct, p_nums, p_date, p_sd) in enumerate(out_meta):
                        denom = min(len(h_ct), len(p_ct))
                        if denom < 4:
                            continue
                        if (len(h_ct & p_ct) / denom) >= dup_thr:
                            has_new_num = bool(h_nums - p_nums)
                            has_new_date = bool(
                                (h.date and h.date != p_date)
                                or (h.said_date and h.said_date != p_sd)
)
                            if not has_new_num and not has_new_date:
                                # N5 fix: Only upgrade when BOTH hits have the same kind, replacing the full MemoryHit
                                # (so doc_id/ref_id/evidence_turn_id stay 100% consistent with displayed text!).
                                if (rc.evidence_cards and len(h_ct) >= len(p_ct) + 2
                                        and h.kind == out[p_idx].kind
                                        and h.speaker == out[p_idx].speaker
                                        and h.kind not in ("episode", "turn", "chunk")):
                                    h.score = max(h.score, out[p_idx].score)
                                    out[p_idx] = h
                                    out_meta[p_idx] = (h_ct, h_nums | p_nums, h.date or p_date, h.said_date or p_sd)
                                    if atom_tkey is not None:
                                        seen_turn_slot[atom_tkey] = p_idx
                                is_near_dup = True
                                break
                    if is_near_dup:
                        continue

            if h.speaker == "assistant" and unlock_assistant and rc.assistant_limit > 0:
                if asst_used >= rc.assistant_limit:
                    continue
                asst_used += 1
            if h.kind == "episode":
                ep_used += 1
            seen.add(key)
            if atom_tkey is not None:
                seen_turn_slot[atom_tkey] = len(out)
            out.append(h)
            if en_lex:
                out_meta.append((
                    T.collapsed_terms(h.text, query=True, en_lexical=True),
                    T.extract_numbers(h.text),
                    h.date,
                    h.said_date,
))
            if (rc.expand_topics or rc.memscenes) and h.kind == "topic" and len(out) < k:
                # Server-side bounded SQL join: expand top active core member facts, and for MemScene topics
                # expand top active user member atoms too (N14 fix).
                mrows = lib.q_read(
                    "SELECT f.id, f.text, f.speaker, f.session_id, f.updated_ts, d.id AS doc_id, "
                    "f.scope, f.persona_id, d.said_date FROM topic_members tm "
                    "CROSS JOIN facts f ON tm.item_kind='fact' AND f.id = tm.item_id "
                    "CROSS JOIN docs d ON d.kind='fact' AND d.ref_id=f.id AND +d.active=1 "
                    "WHERE tm.topic_id=? AND f.state='active' AND COALESCE(f.tier,'core')='core' "
                    "ORDER BY tm.rank_order ASC LIMIT 4",
                    (h.ref_id,),
)
                t_exp_added = 0
                t_exp_cap = 2 if rc.evidence_cards else 4
                for mr in mrows:
                    if len(out) >= k or t_exp_added >= t_exp_cap:
                        break
                    m_scope = mr["scope"] if "scope" in mr.keys() and mr["scope"] else "user"
                    if m_scope == "persona" and not (persona_scoped and persona_id and mr["persona_id"] == persona_id):
                        continue
                    # Under v3.0 evidence_cards, only expand topic member facts that actually overlap query terms
                    # so broad catch-all topics ('Life Notes') never flood top-k with unrelated facts!
                    if rc.evidence_cards and qterms_c:
                        if not (qterms_c & T.collapsed_terms(mr["text"], en_lexical=en_lex)):
                            continue
                    mkey = T.normalize(mr["text"])
                    if mkey in seen:
                        continue
                    seen.add(mkey)
                    t_exp_added += 1
                    out.append(MemoryHit(
                        kind="fact", text=mr["text"], score=h.score * 0.95,
                        doc_id=int(mr["doc_id"]), ref_id=int(mr["id"]),
                        speaker=mr["speaker"], session_id=mr["session_id"], ts=float(mr["updated_ts"]),
                        said_date=mr["said_date"] if "said_date" in mr.keys() else None,
                        full_dates=rc.full_dates, display_name=eff_disp,
                        v3_time_reconcile=rc.v3_time_reconcile,
                        v4_date_render=rc.v4_fast,
))
                    if en_lex:
                        out_meta.append((
                            T.collapsed_terms(mr["text"], query=True, en_lexical=True),
                            T.extract_numbers(mr["text"]),
                            None,
                            mr["said_date"] if "said_date" in mr.keys() else None,
))
                if rc.memscenes and not mrows and "atom" in allowed and len(out) < k:
                    ms_limit = 8 if (rc.v4_fast and intent == "multi_list") else 2
                    ms_cap = 4 if (rc.v4_fast and intent == "multi_list") else 2
                    arows_t = lib.q_read(
                        "SELECT a.id, a.text, a.src, a.session_id, a.updated_ts, a.event_d0, a.said_date, "
                        "d.id AS doc_id, COALESCE(a.scope,'user') AS scope, a.persona_id FROM topic_members tm "
                        "CROSS JOIN atoms a ON tm.item_kind='atom' AND a.id = tm.item_id "
                        "CROSS JOIN docs d ON d.kind='atom' AND d.ref_id=a.id AND +d.active=1 "
                        "WHERE tm.topic_id=? AND a.state='active' AND a.src='user' AND COALESCE(d.tier,'core')='core' "
                        "ORDER BY tm.rank_order ASC LIMIT ?",
                        (h.ref_id, ms_limit),
)
                    ms_added = 0
                    for mr in arows_t:
                        if len(out) >= k or ms_added >= ms_cap:
                            break
                        m_scope = str(mr["scope"] or "user")
                        if m_scope == "persona" and not (persona_scoped and persona_id and mr["persona_id"] == persona_id):
                            continue
                        if rc.v4_fast and intent == "multi_list" and qterms_c:
                            if not (qterms_c & T.collapsed_terms(mr["text"], en_lexical=en_lex)):
                                continue
                        mkey = T.normalize(mr["text"])
                        if mkey in seen:
                            continue
                        seen.add(mkey)
                        ms_added += 1
                        out.append(MemoryHit(
                            kind="atom", text=mr["text"], score=h.score * 0.92,
                            doc_id=int(mr["doc_id"]), ref_id=int(mr["id"]),
                            speaker="user", session_id=mr["session_id"], ts=float(mr["updated_ts"]),
                            date=mr["event_d0"], said_date=mr["said_date"],
                            full_dates=rc.full_dates, display_name=eff_disp,
                            v3_time_reconcile=rc.v3_time_reconcile,
                            v4_date_render=rc.v4_fast,
))
                        if en_lex:
                            out_meta.append((
                                T.collapsed_terms(mr["text"], query=True, en_lexical=True),
                                T.extract_numbers(mr["text"]),
                                mr["event_d0"],
                                mr["said_date"],
))
            if len(out) >= k:
                break

        # v4.0/v4.1 Fast anti-Memory-Tax verbatim reserve: when k >= 10 and turns/chunks are allowed, reserve up to 2 slots
        # for strong verbatim turn/chunk hits so unextracted concrete nouns/qualifiers survive alongside structured cards.
        # v4.1 F3: Skip pure reaction/question turns and require >=2 novel content terms not already covered by `out`!
        eff_verb_res = (rc.v4_fast if verbatim_reserve is None else bool(verbatim_reserve))
        if eff_verb_res and k >= 10 and ("turn" in allowed or "chunk" in allowed):
            verb_used = sum(1 for h in out if h.kind in ("turn", "chunk"))
            if verb_used < 2:
                out_dids = {h.doc_id for h in out}
                out_terms: set[str] = set()
                if rc.v41_fast:
                    for oh in out:
                        out_terms.update(T.collapsed_terms(oh.text, en_lexical=en_lex))
                for h in hits:
                    if verb_used >= 2:
                        break
                    if h.kind not in ("turn", "chunk") or h.doc_id in out_dids:
                        continue
                    if rc.v41_fast and _is_reaction_or_question_turn(h.text):
                        continue
                    vkey = T.normalize(h.text)
                    if vkey in seen:
                        continue
                    if h.speaker == "assistant" and unlock_assistant and rc.assistant_limit > 0 and asst_used >= rc.assistant_limit:
                        continue
                    h_terms = T.collapsed_terms(h.text, en_lexical=en_lex)
                    v_ov = len(qterms_c & h_terms) if qterms_c else 0
                    if not ((h.sim is not None and h.sim >= eff_floor) or v_ov >= 2):
                        continue
                    if rc.v41_fast and len(h_terms - out_terms) < 2:
                        continue
                    seen.add(vkey)
                    out_dids.add(h.doc_id)
                    if rc.v41_fast:
                        out_terms.update(h_terms)
                    if h.speaker == "assistant" and unlock_assistant and rc.assistant_limit > 0:
                        asst_used += 1
                    if len(out) < k:
                        out.append(h)
                    else:
                        # Replace lowest-ranked non-verbatim tail hit so top anchors stay intact.
                        for r_idx in range(len(out) - 1, max(3, len(out) - 5), -1):
                            if out[r_idx].kind not in ("turn", "chunk"):
                                out[r_idx] = h
                                break
                    verb_used += 1

        if hydrate:
            self._hydrate_out_hits(
                lib, out, query=query, intent=intent, en_lex=en_lex, qterms_c=qterms_c,
                allowed=allowed, allowed_tiers=allowed_tiers, atom_meta_map=atom_meta_map,
                exclude_session=exclude_session, own_cut=own_cut, turn_before_ts=turn_before_ts,
                persona_id=persona_id, persona_scoped=persona_scoped, unlock_assistant=unlock_assistant,
                eff_disp=eff_disp,
)
        if rc.v41_fast:
            for h in out:
                h.v41_render = True

        if rc.record_hits and out:
            self._queue_doc_hits(lib.user_id, [h.doc_id for h in out])
        info["ms"] = (time.perf_counter() - t0) * 1000
        info["candidates"] = {
            "fts": len(fts), "vec": len(vec), "date": len(date_hits),
            "phonetic": len(phon_hits), "entity": len(entity_hits),
            "archive": len(arch_hits), "expanded": exp_added,
        }
        return out

    def _hydrate_out_hits(
        self,
        lib: UserLibrary,
        out: list[MemoryHit],
        *,
        query: str,
        intent: str,
        en_lex: bool,
        qterms_c: set[str],
        allowed: set[str],
        allowed_tiers: list[str],
        atom_meta_map: dict[int, Any],
        exclude_session: str | None,
        own_cut: int,
        turn_before_ts: float | None,
        persona_id: str | None,
        persona_scoped: bool,
        unlock_assistant: bool,
        eff_disp: str | None,
) -> None:
        """Batch-hydrate atom metadata, sibling atoms (with full docs.tier firewall!), query-focused snippets,
        and speaker/date-tagged neighbor turns."""
        rc = self.cfg.retrieve
        atom_out = [h for h in out if h.kind == "atom"]
        if not atom_out:
            return
        aids = [h.ref_id for h in atom_out if h.ref_id not in atom_meta_map]
        if aids:
            amarks = ",".join("?" * len(aids))
            for ar in lib.q_read(
                f"SELECT id, session_id, evidence_turn_id, quote, subject, atype, event_d0, said_date, time_text "
                f"FROM atoms WHERE id IN ({amarks})",
                tuple(aids),
):
                atom_meta_map[int(ar["id"])] = ar
        for h in atom_out:
            ar = atom_meta_map.get(h.ref_id)
            if ar is not None:
                h.subject = ar["subject"]
                h.atype = ar["atype"]
                h.date = ar["event_d0"]
                h.said_date = ar["said_date"]
                h.time_text = ar["time_text"]
                h.evidence_turn_id = int(ar["evidence_turn_id"]) if ar["evidence_turn_id"] is not None else None

        if not rc.evidence_cards:
            return

        allowed_tier_set = set(allowed_tiers)
        # 1) Fold up to 2 sibling active atoms sharing the EXACT SAME (evidence_turn_id, src) into each card,
        # joining docs to enforce active=1 and tier != quarantine/disallowed.
        win_tids = list(dict.fromkeys(h.evidence_turn_id for h in atom_out if h.evidence_turn_id is not None))
        if not win_tids:
            return
        tmarks = ",".join("?" * len(win_tids))
        sib_by_turn: dict[tuple[int, str], list[Any]] = {}
        for sr in lib.q_read(
            f"SELECT a.id, a.evidence_turn_id, a.src, a.text, a.scope, a.persona_id, "
            f"a.event_d0, a.said_date, a.time_text, a.quote, COALESCE(d.tier,'core') AS d_tier "
            f"FROM atoms a JOIN docs d ON d.kind='atom' AND d.ref_id=a.id AND d.active=1 "
            f"WHERE a.state='active' AND a.evidence_turn_id IN ({tmarks}) ORDER BY a.id ASC",
            tuple(win_tids),
):
            if str(sr["d_tier"] or "core") not in allowed_tier_set:
                continue
            s_scope = sr["scope"] if sr["scope"] else "user"
            s_pid = sr["persona_id"]
            if s_scope == "persona" and not (persona_scoped and persona_id and s_pid == persona_id):
                continue
            if sr["src"] == "assistant" and (not unlock_assistant or (s_pid or "") != (persona_id or "")):
                continue
            sib_by_turn.setdefault((int(sr["evidence_turn_id"]), str(sr["src"])), []).append(sr)

        # 2) Batch-read visible turn texts strictly through visible_turn_text(..., turn_before_ts=...).
        nbr_ids_by_tid: dict[int, tuple[int | None, int | None]] = {}
        extra_vis_tids: list[int] = []
        if rc.neighbor_turns and "turn" in allowed:
            top_n_tids: list[tuple[int, str]] = []
            seen_nt: set[int] = set()
            for h in atom_out[:5]:
                if h.evidence_turn_id is not None and h.session_id and h.evidence_turn_id not in seen_nt:
                    seen_nt.add(h.evidence_turn_id)
                    top_n_tids.append((h.evidence_turn_id, str(h.session_id)))
            if top_n_tids:
                def _nbr_row_ok(tr: Any) -> bool:
                    ntid = int(tr["id"])
                    nsid = str(tr["session_id"])
                    if tr["d_active"] is not None and int(tr["d_active"]) != 1:
                        return False
                    ntier = str(tr["d_tier"] or "core")
                    if ntier not in allowed_tier_set:
                        return False
                    if exclude_session and nsid == exclude_session and ntid >= own_cut:
                        return False
                    if turn_before_ts is not None and nsid != exclude_session and float(tr["ts"] or 0.0) >= turn_before_ts:
                        return False
                    if tr["d_scope"] == "persona" and not (persona_scoped and persona_id and tr["d_pid"] == persona_id):
                        return False
                    if tr["role"] == "assistant" and (
                        not unlock_assistant or (tr["d_pid"] or "") != (persona_id or "")
):
                        return False
                    return True

                for tid_a, sid_a in top_n_tids:
                    prev_rows = lib.q_read(
                        "SELECT t.id, t.session_id, t.role, t.ts, d.active AS d_active, d.tier AS d_tier, "
                        "COALESCE(d.scope,'user') AS d_scope, d.persona_id AS d_pid "
                        "FROM turns t LEFT JOIN docs d ON d.kind='turn' AND d.ref_id=t.id "
                        "WHERE t.session_id=? AND t.id < ? ORDER BY t.id DESC LIMIT 2",
                        (sid_a, tid_a),
)
                    next_rows = lib.q_read(
                        "SELECT t.id, t.session_id, t.role, t.ts, d.active AS d_active, d.tier AS d_tier, "
                        "COALESCE(d.scope,'user') AS d_scope, d.persona_id AS d_pid "
                        "FROM turns t LEFT JOIN docs d ON d.kind='turn' AND d.ref_id=t.id "
                        "WHERE t.session_id=? AND t.id > ? ORDER BY t.id ASC LIMIT 2",
                        (sid_a, tid_a),
)
                    prev_t = next((int(tr["id"]) for tr in prev_rows if _nbr_row_ok(tr)), None)
                    next_t = next((int(tr["id"]) for tr in next_rows if _nbr_row_ok(tr)), None)
                    nbr_ids_by_tid[tid_a] = (prev_t, next_t)
                    for nt in (prev_t, next_t):
                        if nt is not None and nt not in win_tids:
                            extra_vis_tids.append(nt)

        ro = getattr(lib, "_ro_conn", None)
        conn_v = ro if ro is not None else lib.conn
        lk_v = lib._ro_lock if ro is not None else lib.lock
        vis_map: dict[int, dict[str, Any]] = {}
        all_vis_tids = list(dict.fromkeys(win_tids + extra_vis_tids))
        with lk_v:
            for tid in all_vis_tids:
                vt = lib.visible_turn_text(
                    conn_v, tid, turn_before_ts=turn_before_ts, exclude_session=exclude_session
)
                if vt is not None:
                    vis_map[tid] = vt

        is_temp_q = bool(intent == "temporal" or G.has_temporal_cue(query))
        tz_obj = ZoneInfo(self.cfg.timezone)
        for atom_idx, h in enumerate(atom_out):
            tid = h.evidence_turn_id
            if tid is None:
                continue
            if len(h.card_extras) < 2:
                for sr in sib_by_turn.get((tid, str(h.speaker or "user")), ()):
                    if int(sr["id"]) == h.ref_id:
                        continue
                    stxt = str(sr["text"] or "").strip()
                    if not stxt:
                        continue
                    if rc.v3_time_reconcile and sr["said_date"] and sr["event_d0"]:
                        sib_src = " ".join(
                            x for x in (sr["time_text"] or "", sr["quote"] or "", stxt) if x
)
                        sib_rec = T.reconcile_en_last_weekday(
                            T.parse_iso_date(sr["said_date"]), str(sr["event_d0"]), sib_src
)
                        if sib_rec and sib_rec != str(sr["event_d0"]) and str(sr["event_d0"]) in stxt:
                            stxt = stxt.replace(str(sr["event_d0"]), sib_rec)
                    if (T.overlap(h.text, stxt) < 0.78
                            and all(T.overlap(ex, stxt) < 0.78 for ex in h.card_extras)):
                        h.card_extras = h.card_extras + (stxt,)
                        if len(h.card_extras) >= 2:
                            break
            vt = vis_map.get(tid)
            # B1 PRIVACY FIX: Never quote from a persona-scoped turn belonging to another persona!
            if vt is not None and vt.get("scope") == "persona" and not (
                persona_scoped and persona_id and vt.get("persona_id") == persona_id
):
                vt = None
            ar = atom_meta_map.get(h.ref_id)
            q_raw = str(ar["quote"] or "").strip() if (ar is not None and ar["quote"]) else ""
            src_txt = str(vt["text"] or "").strip() if vt is not None else ""
            # Respect role parity: NEVER quote an assistant turn onto a user atom or vice versa!
            if vt is not None and str(vt.get("role") or "") != str(h.speaker or "user"):
                src_txt = ""
            atom_time_src = " ".join(x for x in (h.time_text or "", q_raw, h.text or "") if x)
            if rc.v3_time_reconcile and h.said_date and h.date and atom_time_src:
                sd_d = T.parse_iso_date(h.said_date)
                rec_d = T.reconcile_en_last_weekday(sd_d, h.date, atom_time_src)
                if rec_d and rec_d != h.date:
                    old_d = h.date
                    h.date = rec_d
                    if old_d in h.text:
                        h.text = h.text.replace(old_d, rec_d)
            # Attach concise verbatim snippet ONLY if visible (unredacted/non-masked) & adds novel detail
            snip_cap = 260 if (rc.v4_fast and intent == "pref_advice" and atom_idx < 2) else 150
            if src_txt and not (vt and vt.get("masked")):
                card_all = h.text + " " + " ".join(h.card_extras)
                card_ct = T.collapsed_terms(card_all, en_lexical=en_lex)
                if len(src_txt) <= snip_cap:
                    snip_cand = src_txt
                elif rc.v41_fast and atom_idx < 8:
                    # v4.1 F2: Query-focused sentence gate (<=160 chars) ONLY when a sentence adds a missing
                    # query term or (on temporal queries) a missing temporal cue!
                    best_sent = ""
                    best_s_sc = 0
                    missing_q = qterms_c - card_ct
                    card_has_rel = bool(_REL_TIME_IN_TEXT.search(card_all))
                    for sent in _SENT_SPLIT_RE.split(src_txt):
                        s_c = sent.strip()
                        if len(s_c) < 12 or _is_reaction_or_question_turn(s_c):
                            continue
                        s_ct = T.collapsed_terms(s_c, en_lexical=en_lex)
                        q_gain = len(missing_q & s_ct)
                        t_gain = 1 if (is_temp_q and not card_has_rel and _REL_TIME_IN_TEXT.search(s_c)) else 0
                        sc_s = q_gain * 3 + t_gain * 2
                        if sc_s > best_s_sc and len(s_ct - card_ct) >= 1:
                            best_s_sc = sc_s
                            best_sent = s_c
                    if best_sent:
                        snip_cand = best_sent
                        snip_cap = max(snip_cap, 160)
                    else:
                        snip_cand = q_raw if len(q_raw) >= 16 else src_txt[: snip_cap - 10]
                else:
                    snip_cand = q_raw if len(q_raw) >= 16 else src_txt[: snip_cap - 10]
                snip_ct = T.collapsed_terms(snip_cand, en_lexical=en_lex)
                if len(snip_ct - card_ct) >= (1 if (rc.v41_fast and len(src_txt) > 150 and atom_idx < 8 and snip_cand != q_raw) else 2):
                    h.quote_snippet = T.clean(snip_cand, snip_cap)
            # v4.0/v4.1 anti-Memory-Tax ±1 visible adjacent turn context for Top-5 atom cards (strictly inside firewall!)
            if rc.neighbor_turns and atom_idx < 5 and tid in nbr_ids_by_tid:
                prev_t, next_t = nbr_ids_by_tid[tid]
                card_base = h.text + " " + " ".join(h.card_extras) + " " + (h.quote_snippet or "")
                base_ct = T.collapsed_terms(card_base, en_lexical=en_lex)
                nbr_parts: list[str] = []
                for ntid in (prev_t, next_t):
                    if ntid is None:
                        continue
                    nvt = vis_map.get(ntid)
                    if nvt is None or nvt.get("masked"):
                        continue
                    # B1 double-guard: enforce persona scope on adjacent turn too!
                    if nvt.get("scope") == "persona" and not (
                        persona_scoped and persona_id and nvt.get("persona_id") == persona_id
):
                        continue
                    if nvt.get("role") == "assistant" and (
                        not unlock_assistant or (nvt.get("persona_id") or "") != (persona_id or "")
):
                        continue
                    if persona_scoped and nvt.get("persona_id") and nvt.get("persona_id") != persona_id:
                        continue
                    ntxt_raw = str(nvt.get("text") or "").strip()
                    if rc.v41_fast and _is_reaction_or_question_turn(ntxt_raw):
                        continue
                    ntxt = T.clean(ntxt_raw, 130)
                    if not ntxt:
                        continue
                    nct = T.collapsed_terms(ntxt, en_lexical=en_lex)
                    if len(nct - base_ct) >= 2:
                        if rc.v41_fast:
                            # N12 fix: Use persona-accurate & language-appropriate speaker label!
                            is_cjk_nbr = T.has_cjk(ntxt)
                            if nvt.get("role") == "user":
                                n_who = eff_disp or ("用户" if is_cjk_nbr else "user")
                            else:
                                n_who = nvt.get("persona_id") or self.cfg.character_name or ("助手" if is_cjk_nbr else "assistant")
                            n_ts = float(nvt.get("ts") or 0.0)
                            n_dt = datetime.fromtimestamp(n_ts, tz_obj).date().isoformat() if n_ts > 0 else ""
                            prefix = f"{n_who} ({n_dt}): " if n_dt else f"{n_who}: "
                            nbr_parts.append(prefix + ntxt)
                        else:
                            nbr_parts.append(ntxt)
                if nbr_parts:
                    h.neighbor_context = T.clean(" / ".join(nbr_parts), 240 if rc.v41_fast else 220)

    def hydrate_hits(
        self,
        hits: list[MemoryHit],
        query: str,
        *,
        user_id: str | None = None,
        intent: str | None = None,
        exclude_session: str | None = None,
        kinds: tuple[str, ...] | None = None,
        exclude_recent: int | None = None,
        turn_before_ts: float | None = None,
        persona_id: str | None = None,
        persona_scoped: bool = False,
        include_transient: bool = False,
        include_archive: bool = False,
        include_assistant: bool | None = None,
        user_display_name: str | None = None,
) -> list[MemoryHit]:
        """Public late-hydration entry point for V4.1-SOTA with 100% search() firewall parity (A3)."""
        if not hits:
            return hits
        lib = self.existing_library(user_id) if self.cfg.lazy_create else self.library(user_id)
        if lib is None:
            return hits
        rc = self.cfg.retrieve
        en_lex = rc.en_lexical
        eff_disp = (user_display_name or self.cfg.user_display_name) if rc.perspective_norm else None
        qterms_c = T.collapsed_terms(query, query=True, en_lexical=en_lex)
        eff_intent = intent or (G.classify_query_intent(query) if rc.intent_router else "fact_detail")
        if include_assistant is False:
            unlock_assistant = False
        else:
            unlock_assistant = bool(include_assistant) or (
                rc.assistant_history == "always"
                or (rc.assistant_history == "explicit_recall" and G.has_assistant_recall_cue(query))
)
        base_kinds = ["fact", "near", "episode", "turn"]
        if self.cfg.ledger.enabled:
            base_kinds.extend(["atom", "chunk"])
        if rc.expand_topics or rc.memscenes:
            base_kinds.append("topic")
        allowed = set(kinds or tuple(base_kinds))
        if not rc.include_turns:
            allowed.discard("turn")
            allowed.discard("chunk")
        allowed_tiers = ["core"]
        if include_transient:
            allowed_tiers.append("transient")
        if include_archive:
            allowed_tiers.append("archive")
        own_cut = 0
        if exclude_session and exclude_recent is not None:
            r0 = lib.q_read(
                "SELECT id FROM turns WHERE session_id=? ORDER BY id DESC LIMIT 1 OFFSET ?",
                (exclude_session, max(0, int(exclude_recent) - 1)),
) if exclude_recent > 0 else None
            own_cut = r0[0]["id"] if r0 else (1 << 62 if exclude_recent <= 0 else 0)
        self._hydrate_out_hits(
            lib, hits, query=query, intent=eff_intent, en_lex=en_lex, qterms_c=qterms_c,
            allowed=allowed, allowed_tiers=allowed_tiers, atom_meta_map={},
            exclude_session=exclude_session, own_cut=own_cut, turn_before_ts=turn_before_ts,
            persona_id=persona_id, persona_scoped=persona_scoped, unlock_assistant=unlock_assistant,
            eff_disp=eff_disp,
)
        if rc.v41_fast:
            for h in hits:
                h.v41_render = True
        return hits

    def visible_entity_inventory(
        self,
        *,
        user_id: str | None = None,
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
        """Firewall-filtered visible entity inventory for V4.1-SOTA Stage-1 planner (A2/N7)."""
        if not self.cfg.ledger.enabled:
            return []
        lib = self.existing_library(user_id) if self.cfg.lazy_create else self.library(user_id)
        if lib is None:
            return []
        return lib.visible_entity_inventory(
            persona_id=persona_id,
            persona_scoped=persona_scoped,
            include_assistant=include_assistant,
            include_transient=include_transient,
            include_archive=include_archive,
            exclude_session=exclude_session,
            turn_before_ts=turn_before_ts,
            seed_atom_ids=seed_atom_ids,
            max_entities=max_entities,
)

    async def asearch(self, query: str, k: int | None = None, budget_ms: float | None = None,
                      user_id: str | None = None, **kw: Any) -> list[MemoryHit]:
        return await asyncio.to_thread(self.search, query, k, budget_ms, user_id, **kw)

    def search_sota(self, query: str, k: int | None = None, budget_ms: float | None = None,
                    user_id: str | None = None, *, llm: Any = None, **kw: Any) -> list[MemoryHit]:
        """v4.0 Deliberative Recollection (V4-SOTA): bounded <=2-LLM-call planner + FP32 cross-encoder rerank,
        strictly routed through ``self.search()`` and the exact same Companion Persona Firewall."""
        from alicization.harness.memory import sota as SOTA
        return SOTA.search_sota(self, query, k=k, budget_ms=budget_ms, user_id=user_id, llm=llm, **kw)

    # ------------------------------------------------------------------ preload
    def active_facts(self, user_id: str | None = None, *, include_transient: bool = False,
                     persona_id: str | None = None, persona_scoped: bool = False) -> list[dict[str, Any]]:
        lib = self.existing_library(user_id) if self.cfg.lazy_create else self.library(user_id)
        if lib is None:
            return []
        tier_sql = "AND COALESCE(tier,'core') != 'quarantine'" if include_transient else "AND COALESCE(tier,'core')='core'"
        if persona_scoped and persona_id:
            return [dict(r) for r in lib.q(
                f"SELECT * FROM facts WHERE state='active' {tier_sql} "
                f"AND (COALESCE(scope,'user')='user' OR persona_id=?) ORDER BY id",
                (persona_id,),
)]
        # Unscoped reads see only global user-scope facts so persona-private notes never leak across personas.
        return [dict(r) for r in lib.q(
            f"SELECT * FROM facts WHERE state='active' {tier_sql} AND COALESCE(scope,'user')='user' ORDER BY id"
)]

    def active_items(self, user_id: str | None = None, now: datetime | None = None, *,
                     include_transient: bool = False, persona_id: str | None = None,
                     persona_scoped: bool = False, limit: int | None = None) -> list[dict[str, Any]]:
        lib = self.existing_library(user_id) if self.cfg.lazy_create else self.library(user_id)
        if lib is None:
            return []
        today = self._now(now).date()
        pc = self.cfg.preload
        grace = max(pc.upcoming_grace_days, pc.recent_followup_days)
        tier_sql = "AND COALESCE(tier,'core') != 'quarantine'" if include_transient else "AND COALESCE(tier,'core')='core'"
        if persona_scoped and persona_id:
            scope_sql = "AND (COALESCE(scope,'user')='user' OR persona_id=?)"
            scope_args: tuple[Any, ...] = (persona_id,)
        else:
            scope_sql = "AND COALESCE(scope,'user')='user'"
            scope_args = ()

        def _is_live(rd: dict[str, Any]) -> bool:
            return not expire_cutoff(
                rd, today, grace,
                default_upcoming_ttl_days=pc.default_upcoming_ttl_days,
                default_ongoing_ttl_days=pc.default_ongoing_ttl_days,
                tz=self.tz,
)

        if limit is None:
            rows = [dict(r) for r in lib.q_read(
                f"SELECT * FROM near_items WHERE state='active' {tier_sql} {scope_sql} ORDER BY id",
                scope_args,
)]
            return [r for r in rows if _is_live(r)]

        want = max(0, int(limit))
        if want == 0:
            return []
        page_sz = max(32, want * 4)
        last_id = -1
        out: list[dict[str, Any]] = []
        while len(out) < want:
            batch = [dict(r) for r in lib.q_read(
                f"SELECT * FROM near_items WHERE state='active' {tier_sql} {scope_sql} AND id > ? ORDER BY id LIMIT ?",
                (*scope_args, last_id, page_sz),
)]
            if not batch:
                break
            for r in batch:
                last_id = int(r["id"])
                if _is_live(r):
                    out.append(r)
                    if len(out) >= want:
                        break
            if len(batch) < page_sz:
                break
        return out

    def said_line(self, d: date, text: str, language: str) -> str:
        """「（11月2日你说过）…」: the user's own words, dated, for the preloaded block (selfcheck.opening)."""
        if language == "zh":
            return f"（{md(d, language)}用户说过）{text}"
        if language == "en":
            return f"(the user said on {md(d, language)}) {text}"
        return f"（{md(d, language)}にユーザーが言った）{text}"

    def _selfcheck_llm(self):
        sc = self.cfg.selfcheck
        if not sc.llm:
            return self._get_llm()
        if getattr(self, "_sc_llm", None) is None:
            from alicization.harness.llm import ChatClient
            self._sc_llm = ChatClient(sc.llm, background=True)
        return self._sc_llm

    def selfcheck(self, session_id: str, *, now: datetime | None = None, character_name: str | None = None,
                  language: str = "ja", persona_id: str | None = None, persona_scoped: bool = False,
                  persona_entities: list[str] | None = None) -> dict[str, Any]:
        """``selfcheck.enabled``: probes for the session that just ended, checked against memory (selfcheck.py)."""
        from alicization.harness.memory import selfcheck as SC
        return SC.run(self, session_id, now=now, character_name=character_name, language=language,
                      persona_id=persona_id, persona_scoped=persona_scoped, persona_entities=persona_entities)

    def dream(self, session_id: str, *, now: datetime | None = None, character_name: str | None = None,
              language: str = "zh") -> dict[str, Any]:
        """``dream.enabled``: offline post-session verification, periodic reconciliation, and derived SQLite topics."""
        from alicization.harness.memory import dream as DR
        return DR.run_post_session(self, session_id, now=now, character_name=character_name, language=language)

    def preload(self, user_id: str | None = None, *, now: datetime | None = None, language: str = "ja",
                _plain: bool = False, persona_id: str | None = None, persona_scoped: bool = False,
                user_display_name: str | None = None) -> MemoryBlock:
        """What the prompt carries for this user for a whole session (stable, so the prefix cache holds)."""
        if self.cfg.lazy_create and self.existing_library(user_id) is None:
            return MemoryBlock()
        if self.cfg.selfcheck.enabled and self.cfg.selfcheck.opening and not _plain:
            from alicization.harness.memory import selfcheck as SC
            block = self.preload(user_id, now=now, language=language, _plain=True,
                                 persona_id=persona_id, persona_scoped=persona_scoped,
                                 user_display_name=user_display_name)
            try:
                extra = SC.opening_lines(self, user_id or self.cfg.default_user, now=now, language=language,
                                         persona_id=persona_id, persona_scoped=persona_scoped)
            except Exception:  # noqa: BLE001 - the block without the patch is still right
                log.exception("selfcheck opening failed")
                extra = []
            block.profile = list(block.profile) + extra
            return block
        pc = self.cfg.preload
        rc = self.cfg.retrieve
        eff_disp = (user_display_name or self.cfg.user_display_name) if rc.perspective_norm else None
        L = LABELS.get(language, LABELS["ja"])
        today = self._now(now).date()
        lib = self.library(user_id)
        # v3.0 M1/B1 fix: Rev + live_fingerprint keyed in-memory preload cache (catches legacy V25 writes & conflicts!).
        crev = lib.content_rev()
        lfp = lib.live_fingerprint()
        pcache_key = (lib.user_id, crev, lfp, today.isoformat(), language, persona_id or "", bool(persona_scoped), eff_disp or "")
        with self._preload_cache_lock:
            cached_blk = self._preload_cache.get(pcache_key)
        if cached_blk is not None:
            return MemoryBlock(
                profile=list(cached_blk.profile), summaries=list(cached_blk.summaries),
                address=cached_blk.address, upcoming=list(cached_blk.upcoming),
                profile_refs=list(cached_blk.profile_refs), upcoming_refs=list(cached_blk.upcoming_refs),
)
        ro = getattr(lib, "_ro_conn", None)
        if ro is not None:
            with lib._ro_lock:
                contested = lib.open_conflict_refs(ro)
        else:
            with lib.lock:
                contested = lib.open_conflict_refs(lib.conn)
        if pc.priority_zones:
            # Separate SQL-bounded queries per zone (identity / health / care / general) so 80 newer care
            # preferences can NEVER crowd out identity keys or severe allergy/health facts before priority sorting!
            scope_sql = "(COALESCE(scope,'user')='user' OR persona_id=?)" if (persona_scoped and persona_id) else "COALESCE(scope,'user')='user'"
            scope_args: tuple = (persona_id,) if (persona_scoped and persona_id) else ()
            id_rows = lib.q_read(
                f"SELECT * FROM facts WHERE state='active' AND COALESCE(tier,'core')='core' AND {scope_sql} "
                "AND key IN ('name','address','residence','occupation') "
                "ORDER BY COALESCE(confirmed_ts, updated_ts, created_ts) DESC LIMIT 20",
                scope_args,
)
            med_sql = (
                "text LIKE '%过敏%' OR text LIKE '%哮喘%' OR text LIKE '%忌口%' OR text LIKE '%乳糖%' "
                "OR text LIKE '%不耐受%' OR text LIKE '%怀孕%' OR text LIKE '%妊娠%' OR text LIKE '%癫痫%' "
                "OR text LIKE '%心臟%' OR text LIKE '%心脏%' OR text LIKE '%病%' OR text LIKE '%药%' "
                "OR text LIKE '%薬%' OR text LIKE '%医%' OR text LIKE '%アレルギ%' OR text LIKE '%喘息%' "
                "OR text LIKE '%甲殻類%' OR text LIKE '%不能吃%' OR text LIKE '%不吃%' "
                "OR lower(text) LIKE '%allerg%' OR lower(text) LIKE '%asthma%' OR lower(text) LIKE '%dairy%' "
                "OR lower(text) LIKE '%lactose%' OR lower(text) LIKE '%pregnant%' OR lower(text) LIKE '%epilep%' "
                "OR lower(text) LIKE '%blood thinner%' OR lower(text) LIKE '%intoleran%' OR lower(text) LIKE '%diabet%'"
)
            health_rows = lib.q_read(
                f"SELECT * FROM facts WHERE state='active' AND COALESCE(tier,'core')='core' AND {scope_sql} "
                f"AND key='health' ORDER BY CASE WHEN {med_sql} THEN 0 ELSE 1 END, "
                "COALESCE(confirmed_ts, updated_ts, created_ts) DESC LIMIT 200",
                scope_args,
)
            care_rows = lib.q_read(
                f"SELECT * FROM facts WHERE state='active' AND COALESCE(tier,'core')='core' AND {scope_sql} "
                f"AND key='care' ORDER BY CASE WHEN {med_sql} THEN 0 "
                "WHEN text LIKE '%先倾听%' OR text LIKE '%别说教%' OR lower(text) LIKE '%just listen%' "
                "OR lower(text) LIKE '%listen first%' OR text LIKE '%まず聞いて%' THEN 1 ELSE 2 END, "
                "COALESCE(confirmed_ts, updated_ts, created_ts) DESC LIMIT 200",
                scope_args,
)
            gen_rows = lib.q_read(
                f"SELECT * FROM facts WHERE state='active' AND COALESCE(tier,'core')='core' AND {scope_sql} "
                "AND key NOT IN ('name','address','residence','occupation','care','health') "
                "ORDER BY COALESCE(confirmed_ts, updated_ts, created_ts) DESC LIMIT 180",
                scope_args,
)
            seen_fids: set[int] = set()
            raw_facts = []
            for r in list(id_rows) + list(health_rows) + list(care_rows) + list(gen_rows):
                fid = int(r["id"])
                if fid not in seen_fids and ("fact", fid) not in contested:
                    seen_fids.add(fid)
                    raw_facts.append(dict(r))
        else:
            raw_facts = [
                f for f in self.active_facts(user_id, persona_id=persona_id, persona_scoped=persona_scoped)
                if ("fact", int(f["id"])) not in contested
            ]
        # Persona-scoped address takes precedence over global address when persona_scoped is active.
        persona_addr = next(
            (f["text"] for f in raw_facts if f["key"] == "address" and (f.get("scope") or "user") == "persona"), None
)
        address = persona_addr or next((f["text"] for f in raw_facts if f["key"] == "address"), None)
        sep = ": " if language == "en" else "："
        profile, profile_refs, used = [], [], 0
        # v3.0 M2: Token-parity char budget for English (~1.5x CJK chars/token -> crisp ~300 tok without crowding hits)
        eff_profile_cap = (
            max(pc.profile_max_chars, int(pc.profile_max_chars * 1.5))
            if (pc.token_parity and language == "en") else pc.profile_max_chars
)
        eff_summary_cap = (
            max(pc.summary_max_chars, int(pc.summary_max_chars * 1.4))
            if (pc.token_parity and language == "en") else pc.summary_max_chars
)

        if pc.priority_zones:
            # Three-zone budget: (1) identity, (2) pinned care+health safety zone, (3) heat-ranked remaining facts.
            sel_ids = [int(f["id"]) for f in raw_facts]
            hit_map: dict[int, int] = {}
            if sel_ids:
                marks = ",".join("?" * len(sel_ids))
                for r in lib.q_read(
                    f"SELECT ref_id, hit_count FROM docs WHERE kind='fact' AND active=1 "
                    f"AND COALESCE(tier,'core')='core' AND hit_count > 0 AND ref_id IN ({marks})",
                    tuple(sel_ids),
):
                    hit_map[int(r["ref_id"])] = int(r["hit_count"] or 0)
            def _fresh_ts(f: dict[str, Any]) -> float:
                cands = [float(v) for v in (f.get("confirmed_ts"), f.get("updated_ts"), f.get("created_ts"))
                         if isinstance(v, (int, float)) and v > 0]
                return max(cands) if cands else 0.0
            def _conf(f: dict[str, Any]) -> float:
                v = f.get("confidence")
                return float(v) if isinstance(v, (int, float)) else 1.0
            _MED_SAFETY_CUE = re.compile(
                r"(过敏|アレルギー|allerg|忌口|哮喘|喘息|糖尿|diabet|心脏|心臟|heart\s+condition|"
                r"乳糖|不耐受|lactose|dairy|gluten|celiac|intoleran|shellfish|甲殻類|peanut|anaphylax|"
                r"怀孕|妊娠|pregnan|癫痫|epilep|seizure|blood\s+thinner|持病|病|医|薬|药|不能吃|不吃|食べ(?:られ|ちゃダメ|れない))",
                re.I,
)
            _CARE_STYLE_CUE = re.compile(r"(先倾听|别说教|just listen|listen first|don't lecture|まず聞いて|説教しないで)", re.I)

            id_keys = ("name", "address", "residence", "occupation")
            z1 = sorted(
                [f for f in raw_facts if f["key"] in id_keys and _conf(f) >= 0.7],
                key=lambda f: (id_keys.index(f["key"]), 0 if (f.get("scope") or "user") == "persona" else 1, -_fresh_ts(f)),
)
            def _z2_rank(f: dict[str, Any]) -> tuple[int, int, float]:
                txt = f["text"] or ""
                is_h = f["key"] == "health"
                is_med = bool(_MED_SAFETY_CUE.search(txt))
                is_style = bool(_CARE_STYLE_CUE.search(txt))
                # Medical/allergy safety alerts (health=0, care=1) ALWAYS outrank style prefs (2), plain health (3), plain care (4)!
                tier_z = 0 if (is_h and is_med) else (1 if is_med else (2 if is_style else (3 if is_h else 4)))
                return (tier_z, -hit_map.get(int(f["id"]), 0), -_fresh_ts(f))
            z2 = sorted(
                [f for f in raw_facts if f["key"] in ("care", "health") and _conf(f) >= 0.7],
                key=_z2_rank,
)
            picked_ids: set[int] = set()
            z1_cap = int(eff_profile_cap * 0.35)
            z2_cap = max(240, int(eff_profile_cap * 0.35))
            # Pass 1: Identity
            z1_used = 0
            for f in z1:
                ftxt = _apply_perspective(f["text"], eff_disp) if eff_disp else f["text"]
                line = f"{L.get(f['key'], f['key'])}{sep}{ftxt}"
                if z1_used + len(line) > z1_cap and profile:
                    continue
                if used + len(line) > eff_profile_cap:
                    continue
                profile.append(line)
                profile_refs.append(("fact", int(f["id"])))
                picked_ids.add(int(f["id"]))
                used += len(line)
                z1_used += len(line)
            # Pass 2: Pinned care + health (guaranteed budget so large profiles never evict safety/care preferences)
            z2_used = 0
            for f in z2:
                ftxt = _apply_perspective(f["text"], eff_disp) if eff_disp else f["text"]
                line = f"{L.get(f['key'], f['key'])}{sep}{ftxt}"
                if z2_used + len(line) > z2_cap and z2_used > 0:
                    continue
                if used + len(line) > eff_profile_cap:
                    continue
                profile.append(line)
                profile_refs.append(("fact", int(f["id"])))
                picked_ids.add(int(f["id"]))
                used += len(line)
                z2_used += len(line)
            # Pass 3: Remaining facts ranked by confirmation/recency + retrieval heat + confidence
            rest = [f for f in raw_facts if int(f["id"]) not in picked_ids]
            now_t = self._now(now).timestamp()
            def _heat(f: dict[str, Any]) -> tuple[float, float]:
                age_days = max(0.0, (now_t - _fresh_ts(f)) / 86400.0)
                recency = 1.0 / (1.0 + age_days / 30.0)
                hits = min(10, hit_map.get(int(f["id"]), 0)) * 0.15
                pinned_bonus = 0.25 if f["key"] in ("care", "health") else (0.15 if (f.get("scope") or "user") == "persona" else 0.0)
                return ((recency + hits + pinned_bonus) * _conf(f), _fresh_ts(f))
            if pc.token_parity and rest:
                # Category-balanced round-robin across profile categories so a burst of 'other' facts never evicts
                # 'likes' / 'interests' / 'goals' / 'family' / 'pets'!
                cat_order = ("likes", "interests", "goals", "family", "pets", "routines", "dislikes", "care", "health", "other")
                buckets: dict[str, list[dict[str, Any]]] = {}
                for f in rest:
                    buckets.setdefault(str(f.get("key") or "other"), []).append(f)
                for bl in buckets.values():
                    bl.sort(key=_heat, reverse=True)
                ordered_rest: list[dict[str, Any]] = []
                keys_cycle = [ck for ck in cat_order if ck in buckets] + [ck for ck in buckets if ck not in cat_order]
                while keys_cycle:
                    nxt_cycle = []
                    for ck in keys_cycle:
                        bl = buckets[ck]
                        if bl:
                            ordered_rest.append(bl.pop(0))
                        if bl:
                            nxt_cycle.append(ck)
                    keys_cycle = nxt_cycle
                rest = ordered_rest
            else:
                rest.sort(key=_heat, reverse=True)
            for f in rest:
                ftxt = _apply_perspective(f["text"], eff_disp) if eff_disp else f["text"]
                line = f"{L.get(f['key'], f['key'])}{sep}{ftxt}"
                if used + len(line) > eff_profile_cap:
                    continue
                profile.append(line)
                profile_refs.append(("fact", int(f["id"])))
                used += len(line)
            # Optional opt-in 1-line archived-topic index (default OFF per membleed guard)
            if pc.topic_index:
                if persona_scoped and persona_id:
                    trows = lib.q(
                        "SELECT title FROM topics WHERE state='active' AND (scope='user' OR persona_id=?) "
                        "ORDER BY updated_ts DESC LIMIT 6",
                        (persona_id,),
)
                else:
                    trows = lib.q(
                        "SELECT title FROM topics WHERE state='active' AND scope='user' ORDER BY updated_ts DESC LIMIT 6"
)
                titles = [str(r["title"]) for r in trows if r["title"]]
                if titles:
                    hdr = {"zh": "已归档主题（可按需查询）：", "ja": "記録済みトピック（必要時に検索可）：",
                           "en": "Archived topics (searchable): "}.get(language, "已归档主题：")
                    tline = (hdr + "、".join(titles))[: pc.topic_index_max_chars]
                    profile.append(tline)
                    profile_refs.append(("topic_index", 0))
        else:
            facts = sorted(raw_facts, key=lambda f: (_KEY_ORDER.get(f["key"], 99), -f["updated_ts"]))
            for f in facts:
                ftxt = _apply_perspective(f["text"], eff_disp) if eff_disp else f["text"]
                line = f"{L.get(f['key'], f['key'])}{sep}{ftxt}"
                if used + len(line) > eff_profile_cap:
                    continue
                profile.append(line)
                profile_refs.append(("fact", int(f["id"])))
                used += len(line)
        items = [
            i for i in self.active_items(user_id, now, persona_id=persona_id, persona_scoped=persona_scoped)
            if ("near", int(i["id"])) not in contested
        ]
        up = sorted([i for i in items if i["event_date"]], key=lambda i: i["event_date"])
        ongoing = sorted([i for i in items if not i["event_date"]], key=lambda i: -i["updated_ts"])
        upcoming, upcoming_refs, used = [], [], 0
        for i in up + ongoing:
            if len(upcoming) >= pc.upcoming_max_items:
                break
            d = T.parse_iso_date(i["event_date"])
            if d:
                days = (d - today).days
                if pc.iso_dates:
                    when = T.format_iso_date(d, language, show_weekday=pc.show_weekday)
                else:
                    when = T.format_md_weekday(d, language) if pc.show_weekday else md(d, language)
                if language == "ja":
                    when += "（今日）" if days == 0 else (f"（あと{days}日）" if days > 0 else (f"（{-days}日前・結果未確認）" if pc.recent_followup_days > 0 else ""))
                elif language == "zh":
                    when += "（今天）" if days == 0 else (f"（还有{days}天）" if days > 0 else (f"（{-days}天前・结果未确认）" if pc.recent_followup_days > 0 else ""))
                else:
                    when += " (today)" if days == 0 else (f" (in {days} days)" if days > 0 else (f" ({-days}d ago, outcome unrecorded)" if pc.recent_followup_days > 0 else ""))
            else:
                when = L["ongoing"]
            body = G.format_checklist(i.get("structured_json"), lang=language) if i.get("structured_json") else ""
            raw_b = body or i["text"]
            raw_b = _apply_perspective(raw_b, eff_disp) if eff_disp else raw_b
            line = f"{when}{sep}{raw_b}"
            if used + len(line) > pc.upcoming_max_chars:
                continue
            upcoming.append(line)
            upcoming_refs.append(("near", int(i["id"])))
            used += len(line)
        summaries: list[str] = []
        if pc.include_summaries and pc.summaries > 0:
            if persona_scoped and persona_id:
                eps = lib.q(
                    "SELECT date, text FROM episodes WHERE state='active' AND (persona_id IS NULL OR persona_id=?) "
                    "ORDER BY date DESC, id DESC LIMIT ?",
                    (persona_id, pc.summaries),
)
            else:
                eps = lib.q("SELECT date, text FROM episodes WHERE state='active' ORDER BY date DESC, id DESC LIMIT ?",
                            (pc.summaries,))
            used = 0
            for e in eps:
                ed = date.fromisoformat(e["date"])
                if pc.iso_dates:
                    dstr = T.format_iso_date(ed, language, show_weekday=pc.show_weekday)
                else:
                    dstr = T.format_md_weekday(ed, language) if pc.show_weekday else md(ed, language)
                etxt = _apply_perspective(e["text"], eff_disp) if eff_disp else e["text"]
                line = f"{dstr}{sep}{etxt}"
                if used + len(line) > eff_summary_cap:
                    continue
                summaries.append(line)
                used += len(line)
        blk = MemoryBlock(profile=profile, summaries=list(reversed(summaries)), address=address, upcoming=upcoming,
                          profile_refs=profile_refs, upcoming_refs=upcoming_refs)
        with self._preload_cache_lock:
            if len(self._preload_cache) >= 128:
                self._preload_cache.clear()
            self._preload_cache[pcache_key] = blk
        return MemoryBlock(
            profile=list(blk.profile), summaries=list(blk.summaries), address=blk.address,
            upcoming=list(blk.upcoming), profile_refs=list(blk.profile_refs), upcoming_refs=list(blk.upcoming_refs),
)

    # ------------------------------------------------------------------ consolidation
    def bg_chat(self, llm: Any, messages: list[dict[str, Any]], *, kind: str, session_id: str | None = None,
                skip_in_cooldown: bool = False, defer_if_busy: bool = False, should_send: Any = None, **kw: Any) -> Any:
        """One background model call of the memory (consolidation passes, catch-up, self-check, dreaming). With
        ``memory.background.gate`` it yields to the foreground calls of the same API host (harness/llm_gate.py) and
        a failure (429 / 402 / 5xx / timeout) starts the host's cooldown; ``skip_in_cooldown`` raises ``CoolingDown``
        while it lasts; ``defer_if_busy`` (dreaming) raises ``BusyDeferred`` immediately when foreground/background
        is busy or cooling down."""
        bc = self.cfg.background
        if not bc.gate:
            if should_send is not None and not should_send():
                return None          # (session notes) cancelled meanwhile: nothing is sent
            return llm.chat(messages, **kw)
        host = getattr(llm, "host", None) or host_of(getattr(getattr(llm, "cfg", None), "url", "") or "") or "default"
        t0 = time.perf_counter()
        info: dict[str, Any] = {"kind": kind, "session": session_id}
        try:
            with GATE.background(host, max_concurrent=bc.max_concurrent, yield_wait_s=bc.yield_wait_s, kind=kind,
                                 skip_in_cooldown=skip_in_cooldown, defer_if_busy=defer_if_busy) as tk:
                info.update(tk.as_dict())
                if should_send is not None and not should_send():
                    info["outcome"] = "not_sent"     # cancelled while it waited for its slot / the foreground
                    return None
                t1 = time.perf_counter()
                try:
                    res = llm.chat(messages, **kw)
                except Exception as e:
                    failed = is_api_failure(e)
                    span = GATE.note_result(host, False, cooldown_s=bc.cooldown_s,
                                            cooldown_max_s=bc.cooldown_max_s) if failed else 0.0
                    info.update(outcome="api_failure" if failed else "failed", call_ms=round((time.perf_counter() - t1) * 1000),
                                error=type(e).__name__, cooldown_s=span)
                    raise
                GATE.note_result(host, True)
                info.update(outcome="ok", call_ms=round((time.perf_counter() - t1) * 1000),
                            usage=getattr(res, "usage", None) or {})
                return res
        except BusyDeferred as e:
            info.update(host=host_of(host), outcome="deferred_busy", reason=e.reason)
            raise
        except CoolingDown as e:
            info.update(host=host_of(host), outcome="skipped_cooldown", cooldown_left_s=round(e.remaining_s, 1))
            raise
        finally:
            info["total_ms"] = round((time.perf_counter() - t0) * 1000)
            self.bg_calls.append(info)
            if len(self.bg_calls) > 500:
                del self.bg_calls[:-500]
            log.info("memory.bg_call %s", dumps(info))

    def _get_llm(self):
        if self._llm is None:
            from alicization.harness.llm import ChatClient
            llm_cfg = self.cfg.consolidate.llm
            if not llm_cfg:
                raise RuntimeError("memory.consolidate.llm is not configured")
            self._llm = ChatClient(llm_cfg, background=True)
        return self._llm

    def consolidate(self, session_id: str, *, now: datetime | None = None,
                    character_name: str | None = None, keep_recent: int | None = None,
                    persona_id: str | None = None, persona_entities: list[str] | None = None) -> dict[str, Any]:
        """Distil the session's unconsolidated turns into memory (blocking: one or more LLM calls).

        ``character_name``: what the consolidator calls the character (the conversation's persona); without it, the
        name the session's latest assistant turn was stored with (``meta.character_name``), else the configured
        ``character_name`` (turns stored before persona names were kept have none).

        ``keep_recent`` (a rolling pass while the conversation goes on, ``session.rolling``): the session's most
        recent that-many turns are left for a later pass; only what is older (out of the model's history) is
        consolidated now.

        Returns a report: ``status`` (done | skipped | failed | busy), applied changes, rejections, model, ms.
        A failure leaves the watermark where it was, so a later call retries; nothing is deleted."""
        uid = self.user_of(session_id)
        if uid is None:
            return {"status": "skipped", "reason": "unknown session"}
        if self.cfg.lazy_create and self.existing_library(uid) is None:
            return {"status": "skipped", "reason": "empty session"}
        if session_id in self._consolidating:
            return {"status": "busy"}
        lib = self.library(uid)
        lease_owner = f"pid-{os.getpid()}-tid-{threading.get_ident()}"
        if not lib.try_acquire_session_lease(session_id, lease_owner):
            return {"status": "busy"}
        self._consolidating.add(session_id)
        rep: dict[str, Any] | None = None
        try:
            apart = self.cfg.session.rolling and self.cfg.session.final_pass == "independent"
            explicit_now = now is not None
            if keep_recent is None:
                if apart:        # the rolling passes' rows were this session's scratch: undo them, then as without rolling
                    fresh = self._drop_scratch(uid, session_id, lease_owner=lease_owner)
                    if fresh is None:
                        rep = {"status": "skipped", "reason": "lease_lost"}
                    else:
                        rep = self._consolidate(uid, session_id, self._now(now), character_name, fresh=fresh,
                                                persona_id=persona_id, persona_entities=persona_entities,
                                                lease_owner=lease_owner, explicit_now=explicit_now)
                else:
                    whole = self.cfg.session.rolling and self.cfg.session.final_pass == "whole"
                    rep = self._consolidate(uid, session_id, self._now(now), character_name, whole=whole,
                                            persona_id=persona_id, persona_entities=persona_entities,
                                            lease_owner=lease_owner, explicit_now=explicit_now)
            else:
                r0 = lib.q("SELECT id FROM turns WHERE session_id=? ORDER BY id DESC LIMIT 1 OFFSET ?",
                           (session_id, max(0, int(keep_recent))))
                if not r0:
                    rep = {"status": "skipped", "reason": "nothing has left the window"}
                else:
                    rep = self._consolidate(uid, session_id, self._now(now), character_name, upto=r0[0]["id"],
                                            overlap=max(0, int(self.cfg.session.slice_overlap)), scratch=apart,
                                            persona_id=persona_id, persona_entities=persona_entities,
                                            lease_owner=lease_owner, explicit_now=explicit_now)
        finally:
            self._consolidating.discard(session_id)
            try:
                lib.release_session_lease(session_id, lease_owner)
            except Exception:  # noqa: BLE001
                pass
        # Fire optional post-consolidation hook strictly AFTER releasing the session lease and ONLY on completed final pass.
        if (keep_recent is None and self.on_session_consolidated is not None
                and isinstance(rep, dict) and rep.get("status") == "done"):
            try:
                self.on_session_consolidated(uid, session_id, rep)
            except Exception:  # noqa: BLE001 - optional hook never breaks consolidation
                log.exception("on_session_consolidated hook failed for %s/%s", uid, session_id)
        return rep if rep is not None else {"status": "skipped", "reason": "unknown"}

    def _drop_scratch(self, uid: str, session_id: str, *, lease_owner: str | None = None) -> bool | None:
        """``session.final_pass: independent``, at session end: void the rows this session's rolling passes wrote
        (source ``rolling:…``), give back what they superseded or removed, and move the watermark to the session's
        start. Returns ``None`` if ``lease_owner`` no longer holds the session lease (fencing guard)."""
        lib = self.library(uid)
        ts = time.time()
        with lib.tx() as c:
            srow = c.execute("SELECT consolidated_turn_id, meta, lease_owner FROM sessions WHERE id=?", (session_id,)).fetchone()
            if srow is None or (lease_owner and srow["lease_owner"] != lease_owner):
                return None
            meta = loads(srow["meta"]) or {}
            undone = False
            for table, rid in meta.pop("scratch_removed", None) or []:      # removals of the rolling passes
                kind, was = {"facts": ("fact", "retracted"), "near_items": ("near", "done")}.get(table, (None, None))
                if kind and c.execute(f"UPDATE {table} SET state='active', updated_ts=? WHERE id=? AND state=?",
                                      (ts, rid, was)).rowcount:
                    lib.activate_doc(c, kind, rid)
                    undone = True
            for table, kind in (("facts", "fact"), ("near_items", "near")):
                scratch = {r["id"]: r for r in c.execute(
                    f"SELECT id, state, superseded_by FROM {table} WHERE session_id=? AND source LIKE ? AND state!='void'",
                    (session_id, SCRATCH + "%")).fetchall()}
                if all(r["state"] == "retracted" for r in scratch.values()):
                    continue                         # nothing left to void (also: a second call after the final pass)
                undone = True
                marks = ",".join("?" * len(scratch))
                for old in c.execute(f"SELECT id, superseded_by FROM {table} WHERE state='superseded' AND superseded_by "
                                     f"IN ({marks})", tuple(scratch)).fetchall():
                    if old["id"] in scratch:
                        continue
                    nxt, keep = old["superseded_by"], False
                    while nxt in scratch:            # follow the chain through the scratch rows
                        row = scratch[nxt]
                        if row["state"] == "retracted":
                            keep = True              # the owner took the replacement back: the replaced stays replaced
                            break
                        if row["state"] != "superseded" or row["superseded_by"] is None:
                            nxt = None               # replaced by scratch only: it is current again
                            break
                        nxt = row["superseded_by"]
                    if keep:
                        continue
                    if nxt is None:
                        c.execute(f"UPDATE {table} SET state='active', superseded_by=NULL, updated_ts=? WHERE id=?",
                                  (ts, old["id"]))
                        lib.activate_doc(c, kind, old["id"])
                    else:                            # a save or an owner edit replaced the scratch row in turn
                        c.execute(f"UPDATE {table} SET superseded_by=? WHERE id=?", (nxt, old["id"]))
                for rid, row in scratch.items():
                    if row["state"] != "retracted":
                        c.execute(f"UPDATE {table} SET state='void', updated_ts=? WHERE id=?", (ts, rid))
                        lib.deactivate_doc(c, kind, rid)
                        lib.invalidate_topics_for_item(c, kind, int(rid))
                        lib.resolve_conflicts_for_item(c, kind, int(rid), ts=ts)
            if undone:
                lib.bump_rev(c)
            fresh = undone or bool(srow["consolidated_turn_id"] and c.execute(
                "SELECT 1 FROM turns WHERE session_id=? AND id>? LIMIT 1", (session_id, srow["consolidated_turn_id"])).fetchone())
            if fresh:
                c.execute("UPDATE sessions SET consolidated_turn_id=0, meta=? WHERE id=?",
                          (dumps(meta) if meta else None, session_id))
        return fresh

    def _scratch_blocked(self, lib: Library, session_id: str) -> list[str]:
        """Texts of this session's scratch rows that were retracted (by the owner): the final pass does not write
        them again."""
        return [r["text"] for table in ("facts", "near_items") for r in lib.q(
            f"SELECT text FROM {table} WHERE session_id=? AND source LIKE ? AND state='retracted'",
            (session_id, SCRATCH + "%"))]

    def session_character_name(self, uid: str, session_id: str) -> str | None:
        """The persona name stored with the session's latest assistant turn (``meta.character_name``), if any."""
        rows = self.library(uid).q("SELECT meta FROM turns WHERE session_id=? AND role='assistant' AND meta IS NOT NULL "
                                   "ORDER BY id DESC LIMIT 20", (session_id,))
        for r in rows:
            try:
                name = (loads(r["meta"]) or {}).get("character_name")
            except (TypeError, ValueError, AttributeError):
                continue
            if isinstance(name, str) and name.strip():
                return name.strip()
        return None

    def session_persona_id(self, uid: str, session_id: str) -> str | None:
        """The persona id stored with the session's latest assistant turn (``meta.persona_id``), if any."""
        rows = self.library(uid).q("SELECT meta FROM turns WHERE session_id=? AND role='assistant' AND meta IS NOT NULL "
                                   "ORDER BY id DESC LIMIT 20", (session_id,))
        for r in rows:
            try:
                pid = (loads(r["meta"]) or {}).get("persona_id")
            except (TypeError, ValueError, AttributeError):
                continue
            if isinstance(pid, str) and pid.strip():
                return pid.strip()
        return None

    def consolidate_pending(self, *, min_age_s: float = 900.0, now: datetime | None = None) -> dict[str, Any]:
        """Catch-up after a restart: consolidate every session (all users on disk) that has turns past its
        watermark and no turn in the last ``min_age_s`` seconds (so live sessions are left alone)."""
        out: dict[str, Any] = {}
        cutoff = time.time() - min_age_s
        for uid in self.users():
            lib = self.library(uid)
            rows = lib.q("SELECT s.id FROM sessions s WHERE s.status != 'consolidated' OR EXISTS "
                         "(SELECT 1 FROM turns t WHERE t.session_id = s.id AND t.id > s.consolidated_turn_id)")
            for r in rows:
                last = lib.q("SELECT MAX(ts), MAX(id) FROM turns WHERE session_id=?", (r["id"],))[0]
                if last[0] is None or last[0] > cutoff:
                    continue
                self._sessions.setdefault(r["id"], uid)
                out[r["id"]] = self.consolidate(r["id"], now=now)
            # B6: Replay any failed/deferred ledger windows persisted in sessions.meta.ledger_pending.
            if self.cfg.ledger.enabled:
                from alicization.harness.memory import ledger as LG
                for sr in lib.q("SELECT id, started_ts, language, meta FROM sessions WHERE meta LIKE '%ledger_pending%'"):
                    sm = (loads(sr["meta"]) if sr["meta"] else None) or {}
                    pend = sm.get("ledger_pending")
                    if not isinstance(pend, list) or not pend:
                        continue
                    sid = sr["id"]
                    owner = f"pid-{os.getpid()}-tid-{threading.get_ident()}"
                    if not lib.try_acquire_session_lease(sid, owner):
                        continue
                    try:
                        # Clear pending list before retry; extract_for_turns re-persists any still-failing windows.
                        with lib.tx() as c:
                            sm2 = (loads(c.execute("SELECT meta FROM sessions WHERE id=?", (sid,)).fetchone()["meta"]) or {})
                            sm2.pop("ledger_pending", None)
                            c.execute("UPDATE sessions SET meta=? WHERE id=?", (dumps(sm2), sid))
                        retry_turns: list[dict[str, Any]] = []
                        vis_snap: dict[int, str] = {}
                        with lib.lock:
                            for lo_id, hi_id in pend:
                                for tr in lib.conn.execute(
                                    "SELECT id FROM turns WHERE session_id=? AND id>=? AND id<=? ORDER BY id",
                                    (sid, int(lo_id), int(hi_id)),
).fetchall():
                                    vt = lib.visible_turn_text(lib.conn, int(tr["id"]))
                                    if vt is not None:
                                        retry_turns.append({
                                            "id": vt["id"], "ts": vt["ts"], "role": vt["role"],
                                            "text": vt["text"], "persona_id": vt.get("persona_id"),
                                        })
                                        vis_snap[vt["id"]] = vt["text"]
                        if retry_turns:
                            sday = datetime.fromtimestamp(float(retry_turns[0]["ts"]), self.tz).date()
                            lang_r = T.detect_language([t["text"] for t in retry_turns if t["role"] == "user"])
                            out[f"ledger_retry:{sid}"] = LG.extract_for_turns(
                                self, lib, session_id=sid, full_turns=retry_turns, vis_snap=vis_snap,
                                session_day=sday, now_dt=self._now(now),
                                character_name=self.session_character_name(uid, sid) or self.cfg.character_name,
                                lang=lang_r, persona_id=self.session_persona_id(uid, sid),
                                lease_owner=owner, ignore_watermark=True,
)
                    finally:
                        lib.release_session_lease(sid, owner)
            # Also replay any deferred/pending/retryable-failed dreaming jobs per kind (so old D2 failures
            # never starve D1 verify jobs, deferred/pending run before failed retries, and retirement ONLY
            # supersedes the exact snapshot IDs loaded before replay for the current shadow/active mode).
            if self.cfg.dream.enabled:
                other_tag = "active" if self.cfg.dream.shadow else "shadow"
                deferred_v = lib.q(
                    "SELECT id, kind, job_key, attempt, updated_ts FROM dream_jobs "
                    "WHERE kind='verify' AND (state IN ('deferred','pending') OR (state='failed' AND attempt < 3)) "
                    "AND job_key NOT LIKE ? "
                    "ORDER BY CASE WHEN state='failed' THEN 1 ELSE 0 END, id ASC LIMIT 8",
                    (f"%:{other_tag}",),
)
                deferred_r = lib.q(
                    "SELECT id, kind, job_key, attempt, updated_ts FROM dream_jobs "
                    "WHERE kind='reconcile' AND (state IN ('deferred','pending') OR (state='failed' AND attempt < 3)) "
                    "AND job_key NOT LIKE ? "
                    "ORDER BY CASE WHEN state='failed' THEN 1 ELSE 0 END, id ASC LIMIT 4",
                    (f"%:{other_tag}",),
)
                deferred = list(deferred_v) + list(deferred_r)
                if deferred:
                    from alicization.harness.memory import dream as DR
                    v_snaps_by_sid: dict[str | None, list[tuple[int, int, float]]] = {}
                    for d in deferred_v:
                        parts = str(d["job_key"] or "").split(":")
                        tsid = None if (len(parts) >= 2 and parts[1] == "user") else (parts[1] if len(parts) >= 2 else None)
                        v_snaps_by_sid.setdefault(tsid, []).append((int(d["id"]), int(d["attempt"] or 0), float(d["updated_ts"] or 0.0)))
                    r_snaps = [(int(d["id"]), int(d["attempt"] or 0), float(d["updated_ts"] or 0.0)) for d in deferred_r]
                    seen_replays: set[tuple[str, str | None]] = set()
                    for d in deferred:
                        dkind = str(d["kind"])
                        jkey = str(d["job_key"] or "")
                        parts = jkey.split(":")
                        if dkind == "verify":
                            # job_key = verify:<session_id or user:uid>:<rev>:<policy>:<mode>
                            target_sid = None if (len(parts) >= 2 and parts[1] == "user") else (parts[1] if len(parts) >= 2 else None)
                            rk = ("verify", target_sid)
                            if rk not in seen_replays:
                                seen_replays.add(rk)
                                vrep = DR.verify_items(self, uid, session_id=target_sid, now=now)
                                out[f"dream:verify:{uid}:{target_sid or 'all'}"] = vrep
                                fully_done = (
                                    (vrep.get("status") == "done" and not vrep.get("has_backlog"))
                                    or vrep.get("reason") in ("idempotent", "no_candidates")
)
                                snaps = v_snaps_by_sid.get(target_sid) or []
                                if fully_done and snaps:
                                    now_sup = time.time()
                                    with lib.tx() as c:
                                        for jid, jatt, juts in snaps:
                                            c.execute(
                                                "UPDATE dream_jobs SET state='superseded', updated_ts=? "
                                                "WHERE id=? AND attempt=? AND updated_ts=? AND state IN ('deferred','pending','failed')",
                                                (now_sup, jid, jatt, juts),
)
                        elif dkind == "reconcile" and self.cfg.dream.reconcile_enabled:
                            rk = ("reconcile", None)
                            if rk not in seen_replays:
                                seen_replays.add(rk)
                                rrep = DR.reconcile_user(self, uid, now=now)
                                out[f"dream:reconcile:{uid}"] = rrep
                                if (((rrep.get("status") == "done" and not rrep.get("groups_deferred"))
                                     or rrep.get("reason") in ("idempotent", "no_candidates"))
                                        and r_snaps):
                                    now_sup = time.time()
                                    with lib.tx() as c:
                                        for jid, jatt, juts in r_snaps:
                                            c.execute(
                                                "UPDATE dream_jobs SET state='superseded', updated_ts=? "
                                                "WHERE id=? AND attempt=? AND updated_ts=? AND state IN ('deferred','pending','failed')",
                                                (now_sup, jid, jatt, juts),
)
                    if self.cfg.dream.topics_enabled:
                        out[f"dream:topics:{uid}"] = DR.rebuild_topics(self, uid, now=now)
        return out

    async def aconsolidate(self, session_id: str, **kw: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self.consolidate, session_id, **kw)

    def _select_scoped_facts(self, uid: str, all_facts: list[dict[str, Any]], turns: list[dict[str, Any]], *,
                             max_facts: int, persona_id: str | None = None,
                             persona_scoped: bool = False) -> list[dict[str, Any]]:
        """Cap existing facts sent to consolidator so prompt tokens stay strictly bounded by ``max_facts``."""
        if len(all_facts) <= max_facts:
            return all_facts
        single_keys = set(self.cfg.consolidate.single_keys)
        picked: dict[int, dict[str, Any]] = {}
        # 1. Single-valued identity keys first (strictly bounded by max_facts)
        for f in all_facts:
            if f["key"] in single_keys and len(picked) < max_facts:
                picked[int(f["id"])] = f
        # 2. Most recently confirmed/updated care + health facts (capped so they cannot overflow max_facts)
        ch = sorted(
            [f for f in all_facts if f["key"] in ("care", "health") and int(f["id"]) not in picked],
            key=lambda x: -float(x.get("confirmed_ts") or x["updated_ts"]),
)
        ch_budget = max(4, min(len(ch), max(0, max_facts - len(picked)) // 2))
        for f in ch[:ch_budget]:
            if len(picked) < max_facts:
                picked[int(f["id"])] = f
        by_id = {int(f["id"]): f for f in all_facts}
        query_text = " ".join(t["text"] for t in turns if t["role"] == "user")[:600]
        if query_text and len(picked) < max_facts:
            try:
                hits = self.search(
                    query_text, k=max(10, max_facts // 2), budget_ms=60.0, user_id=uid,
                    kinds=("fact",), persona_id=persona_id, persona_scoped=persona_scoped,
)
                for h in hits:
                    if h.ref_id in by_id and len(picked) < max_facts:
                        picked[h.ref_id] = by_id[h.ref_id]
            except Exception:  # noqa: BLE001
                pass
        if len(picked) < max_facts:
            for f in sorted(all_facts, key=lambda x: -float(x.get("confirmed_ts") or x["updated_ts"])):
                fid = int(f["id"])
                if fid not in picked:
                    picked[fid] = f
                    if len(picked) >= max_facts:
                        break
        return [picked[k] for k in sorted(picked)][:max_facts]

    def _consolidate(self, uid: str, session_id: str, now: datetime, character_name: str | None = None,
                     upto: int | None = None, overlap: int = 0, whole: bool = False, scratch: bool = False,
                     fresh: bool = False, persona_id: str | None = None,
                     persona_entities: list[str] | None = None, lease_owner: str | None = None,
                     explicit_now: bool = False) -> dict[str, Any]:
        # scratch: a rolling pass under session.final_pass independent (its rows are marked, its removals noted in
        # the session's meta); fresh: the final pass of such a session (the first chunk gets no previous summary)
        cc = self.cfg.consolidate
        lib = self.library(uid)
        name = character_name or self.session_character_name(uid, session_id) or self.cfg.character_name
        pid = persona_id or self.session_persona_id(uid, session_id)
        srows = lib.q("SELECT * FROM sessions WHERE id=?", (session_id,))
        if not srows:
            return {"status": "skipped", "reason": "unknown session"}
        srow = srows[0]
        if persona_entities is None and srow["meta"]:
            try:
                saved_ents = (loads(srow["meta"]) or {}).get("persona_entities")
                if isinstance(saved_ents, list) and saved_ents:
                    persona_entities = [str(e) for e in saved_ents if e]
            except (TypeError, ValueError):
                pass
        reports = []
        first_pass = True
        while True:
            wm = srow["consolidated_turn_id"]
            if whole and first_pass and wm:
                # session.final_pass whole: read the session again from its start (at most max_turns, the latest)
                if lib.q("SELECT 1 FROM turns WHERE session_id=? AND id>? LIMIT 1", (session_id, wm)):
                    r0 = lib.q("SELECT id FROM turns WHERE session_id=? ORDER BY id DESC LIMIT 1 OFFSET ?",
                               (session_id, cc.max_turns - 1))
                    wm = (r0[0]["id"] - 1) if r0 else 0
            elif overlap and first_pass and wm and upto is not None:
                r0 = lib.q("SELECT id FROM turns WHERE session_id=? AND id<=? ORDER BY id DESC LIMIT 1 OFFSET ?",
                           (session_id, wm, overlap - 1))
                wm = (r0[0]["id"] - 1) if r0 else 0          # the slice starts ``overlap`` turns earlier (context)
            reread = (whole and first_pass and wm != srow["consolidated_turn_id"]) or (fresh and first_pass)
            first_pass = False
            if upto is None:
                rows = [dict(r) for r in lib.q("SELECT id, ts, role, text, meta FROM turns WHERE session_id=? AND id>? "
                                                "ORDER BY id LIMIT ?", (session_id, wm, cc.max_turns))]
            else:
                rows = [dict(r) for r in lib.q("SELECT id, ts, role, text, meta FROM turns WHERE session_id=? AND id>? "
                                                "AND id<=? ORDER BY id LIMIT ?", (session_id, wm, upto, cc.max_turns))]
            if not rows:
                break
            last = rows[-1]["id"]
            expected_wm = int(srow["consolidated_turn_id"])
            # Read distinct personas across the session via ONE read-only SQL query (ZERO write lock held!)
            # and resolve only the current chunk's visible turns via read-only connection.
            turns: list[dict[str, Any]] = []
            vis_snap: dict[int, str] = {}
            chunk_pids: set[str] = set()
            session_pids: set[str] = {
                str(sr["pid"]) for sr in lib.q_read(
                    "SELECT DISTINCT json_extract(t.meta, '$.persona_id') AS pid "
                    "FROM turns t LEFT JOIN docs d ON d.kind='turn' AND d.ref_id=t.id "
                    "WHERE t.session_id=? AND t.meta IS NOT NULL "
                    "AND json_extract(t.meta, '$.persona_id') IS NOT NULL "
                    "AND (d.id IS NULL OR d.active=1)",
                    (session_id,),
) if sr["pid"]
            }
            ro_c = getattr(lib, "_ro_conn", None)
            if ro_c is not None:
                with lib._ro_lock:
                    for r in rows:
                        vt = lib.visible_turn_text(ro_c, int(r["id"]))
                        if vt is None:
                            continue
                        turns.append({
                            "id": vt["id"], "ts": vt["ts"], "role": vt["role"],
                            "text": vt["text"], "persona_id": vt.get("persona_id"),
                        })
                        vis_snap[vt["id"]] = vt["text"]
                        if vt.get("persona_id"):
                            chunk_pids.add(str(vt["persona_id"]))
            else:
                with lib.lock:
                    for r in rows:
                        vt = lib.visible_turn_text(lib.conn, int(r["id"]))
                        if vt is None:
                            continue
                        turns.append({
                            "id": vt["id"], "ts": vt["ts"], "role": vt["role"],
                            "text": vt["text"], "persona_id": vt.get("persona_id"),
                        })
                        vis_snap[vt["id"]] = vt["text"]
                        if vt.get("persona_id"):
                            chunk_pids.add(str(vt["persona_id"]))
            mixed_personas = len(session_pids) > 1 or len(chunk_pids) > 1
            eff_chunk_pid = next(iter(chunk_pids)) if len(chunk_pids) == 1 else (
                next(iter(session_pids)) if len(session_pids) == 1 else pid
)
            if sum(t["role"] == "user" for t in turns) < cc.min_user_turns:
                lost = False
                with lib.tx() as c:
                    cur_s = c.execute("SELECT lease_owner FROM sessions WHERE id=?", (session_id,)).fetchone()
                    if lease_owner and (cur_s is None or cur_s["lease_owner"] != lease_owner):
                        lost = True
                    else:
                        c.execute("UPDATE sessions SET consolidated_turn_id=?, status='consolidated' WHERE id=?",
                                  (last, session_id))
                if lost:
                    reports.append({"status": "skipped", "reason": "lease_lost"})
                    break
                reports.append({"status": "skipped", "reason": "no user turns"})
                srow = lib.q("SELECT * FROM sessions WHERE id=?", (session_id,))[0]
                continue                     # a chunk with no USER line: the next chunk is still read
            full_turns = [dict(t) for t in turns]
            for t in turns:
                t["text"] = t["text"][: cc.max_turn_chars]
            user_texts = [t["text"] for t in turns if t["role"] == "user"]
            if cc.output_language != "auto":
                eff_lang = cc.output_language
            else:
                det_lang = T.detect_language(user_texts)
                s_lang = str(srow["language"] or "").lower()[:2]
                if len("".join(user_texts)) < 20 and s_lang in ("en", "zh", "ja"):
                    eff_lang = s_lang
                else:
                    eff_lang = det_lang
            v23_lang_mode = (cc.prompt == "v23" or cc.output_language != "auto" or self.cfg.ledger.enabled)
            all_facts = self.active_facts(uid, persona_id=pid, persona_scoped=bool(pid))
            if cc.scoped_prompt and len(all_facts) > cc.scoped_max_facts:
                sel_facts = self._select_scoped_facts(
                    uid, all_facts, turns, max_facts=cc.scoped_max_facts,
                    persona_id=pid, persona_scoped=bool(pid),
)
            else:
                sel_facts = all_facts
            facts = [{"ref": f"F{f['id']}", "key": f["key"], "text": f["text"]} for f in sel_facts]
            items = [{
                "ref": f"N{i['id']}",
                **{k: i.get(k) for k in ("text", "status", "event_date", "expires", "kind", "ttl_days", "structured_json")},
            } for i in self.active_items(uid, now, persona_id=pid, persona_scoped=bool(pid))]
            prev = [] if reread else lib.q("SELECT id, text, state FROM episodes WHERE session_id=? AND state='active'", (session_id,))
            prev_ep_snap = (int(prev[0]["id"]), str(prev[0]["text"])) if prev else None
            first = lib.q("SELECT MIN(ts) FROM turns WHERE session_id=?", (session_id,))[0][0]
            sday = datetime.fromtimestamp(first or srow["started_ts"], self.tz).date()
            msg_kw: dict[str, Any] = {}
            if (sp := resolve_prompt(cc.system_prompt, cc.prompt, lang=(eff_lang if v23_lang_mode else None))):
                msg_kw["system_prompt"] = sp
            if cc.calendar_reference:
                msg_kw["calendar_ref"] = G.calendar_reference(sday, now.date(), lang=(eff_lang if v23_lang_mode else "multi"))
            if cc.date_glosses:
                msg_kw["date_glosses"] = True
                msg_kw["tz"] = self.tz
            if v23_lang_mode:
                msg_kw["lang"] = eff_lang
            if cc.write_gate and persona_entities:
                msg_kw["persona_entities"] = list(persona_entities)
            if cc.confirm_on_duplicate:
                msg_kw["allow_confirm"] = True
            msgs = build_messages(character_name=name, transcript=turns, facts=facts, items=items,
                                  session_date=sday, today=now.date(), previous_summary=prev[0]["text"] if prev else None,
                                  **msg_kw)
            llm = self._get_llm()
            out, err, res = None, None, None
            kind = "rolling" if upto is not None else "final"
            for _ in range(cc.retries + 1):
                try:
                    res = self.bg_chat(llm, msgs, kind=kind, session_id=session_id, skip_in_cooldown=upto is not None,
                                       json_mode=True)
                    out = res.json()
                    break
                except CoolingDown as e:
                    # memory.background: a rolling pass in the host's cooldown sends nothing (its turns stay above
                    # the watermark); the session-end pass is never skipped
                    reports.append({"status": "skipped", "reason": "cooldown", "cooldown_left_s": round(e.remaining_s, 1)})
                    break
                except Exception as e:   # network, HTTP or JSON error
                    err = f"{type(e).__name__}: {str(e)[:200]}"
            if reports and reports[-1].get("reason") == "cooldown":
                break
            if out is None:
                lost = False
                with lib.tx() as c:
                    cur_s = c.execute("SELECT lease_owner FROM sessions WHERE id=?", (session_id,)).fetchone()
                    if lease_owner and (cur_s is None or cur_s["lease_owner"] != lease_owner):
                        lost = True
                    else:
                        c.execute("UPDATE sessions SET status='failed' WHERE id=?", (session_id,))
                reports.append({"status": "skipped", "reason": "lease_lost"} if lost else {"status": "failed", "error": err})
                break
            kw = self._applier_kw(scratch=scratch)
            kw["tz"] = self.tz
            if fresh:
                blocked = self._scratch_blocked(lib, session_id)
                if blocked:
                    kw["blocked"] = blocked
            if eff_chunk_pid:
                kw["persona_id"] = eff_chunk_pid
                kw["persona_scoped"] = True
            if persona_entities:
                kw["persona_entities"] = list(persona_entities)
            if self.cfg.ledger.private_secret_scope or getattr(self.cfg, "persona_aliases", ()):
                cnames = tuple(dict.fromkeys([
                    x for x in (name, *(getattr(self.cfg, "persona_aliases", ()) or ())) if x
                ]))
                if cnames:
                    kw["character_names"] = cnames
            if self.cfg.ledger.private_secret_scope:
                kw["private_secret_scope"] = True
            user_ts = [t["ts"] for t in turns if t["role"] == "user" and isinstance(t.get("ts"), (int, float))]
            if user_ts:
                kw["session_max_ts"] = max(user_ts)
                kw["session_start_ts"] = min(user_ts)
            eff_ts = now.timestamp() if explicit_now else time.time()
            ap = Applier(lib, session_id=session_id, ts=eff_ts,
                         source=f"{SCRATCH if scratch else 'consolidate:'}{getattr(res, 'model', '')}",
                         origin="consolidate", **kw)
            abort_reason: str | None = None
            try:
                with lib.tx() as c:
                    # Cross-process fencing + watermark CAS inside BEGIN IMMEDIATE: an expired worker NEVER commits.
                    cur_srow = c.execute("SELECT lease_owner, consolidated_turn_id FROM sessions WHERE id=?", (session_id,)).fetchone()
                    if lease_owner and (cur_srow is None or cur_srow["lease_owner"] != lease_owner):
                        abort_reason = "lease_lost"
                    elif not reread and cur_srow is not None and int(cur_srow["consolidated_turn_id"]) != expected_wm and int(cur_srow["consolidated_turn_id"]) >= last:
                        abort_reason = "stale_watermark"
                    else:
                        # Re-verify visible_turn_text for every turn inside BEGIN IMMEDIATE in case retract_turn
                        # or clause-masking ran while the LLM call was in flight.
                        retracted_ids: set[int] = set()
                        for t in turns:
                            vt = lib.visible_turn_text(c, int(t["id"]))
                            if vt is None or vt["text"] != vis_snap.get(int(t["id"])):
                                retracted_ids.add(int(t["id"]))
                        eff_turns = [t for t in turns if t["id"] not in retracted_ids]
                        if retracted_ids:
                            # Preserve transcript indexing for evidence lookup, but replace retracted/masked turns
                            # with non-user markers so no op can cite them as valid USER evidence.
                            tx_turns = [
                                (t if t["id"] not in retracted_ids else {**t, "role": "retracted", "text": ""})
                                for t in turns
                            ]
                        else:
                            tx_turns = turns
                        out_eff = out
                        if cc.strict_summary_guard and isinstance(out, dict) and out.get("summary"):
                            # Also re-check whether the previous summary read by the LLM was scrubbed/retracted mid-flight!
                            prev_changed = False
                            if prev_ep_snap is not None:
                                cur_ep = c.execute("SELECT id, text, state FROM episodes WHERE session_id=?", (session_id,)).fetchone()
                                if (cur_ep is None or cur_ep["state"] != "active"
                                        or int(cur_ep["id"]) != prev_ep_snap[0]
                                        or str(cur_ep["text"]) != prev_ep_snap[1]):
                                    prev_changed = True
                            if retracted_ids:
                                out_eff = {**out, "summary": None}
                                ap.report.reject("retracted_in_batch", str(out.get("summary"))[:120])
                            elif prev_changed:
                                out_eff = {**out, "summary": None}
                                ap.report.reject("summary_changed_in_flight", str(out.get("summary"))[:120])
                            elif mixed_personas:
                                out_eff = {**out, "summary": None}
                                ap.report.reject("mixed_persona_summary", str(out.get("summary"))[:120])
                            elif _summary_hits_forget_tombstone(lib, c, str(out.get("summary")), persona_id=eff_chunk_pid):
                                out_eff = {**out, "summary": None}
                                ap.report.reject("summary_tombstoned", str(out.get("summary"))[:120])
                        if sum(1 for t in eff_turns if t["role"] == "user") < cc.min_user_turns:
                            c.execute("UPDATE sessions SET consolidated_turn_id=?, status='consolidated' WHERE id=?",
                                      (last, session_id))
                            rep = ap.report
                        else:
                            rep = ap.apply_model_output(c, out_eff, tx_turns, sday)
                            c.execute("UPDATE sessions SET consolidated_turn_id=?, status='consolidated' WHERE id=?",
                                      (last, session_id))
                            if scratch and ap.removed_rows:
                                meta = loads(c.execute("SELECT meta FROM sessions WHERE id=?", (session_id,)).fetchone()["meta"]) or {}
                                meta.setdefault("scratch_removed", []).extend([t, i] for t, i in ap.removed_rows)
                                c.execute("UPDATE sessions SET meta=? WHERE id=?", (dumps(meta), session_id))
            except Exception as e:
                reports.append({"status": "failed", "error": f"{type(e).__name__}: {str(e)[:200]}"})
                break
            if abort_reason:
                reports.append({"status": "skipped", "reason": abort_reason})
                break
            chunk_rep = {"status": "done", "model": getattr(res, "model", ""), "ms": round(res.latency_ms),
                         "usage": getattr(res, "usage", {}), "turns": len(turns), **rep.as_dict()}
            if not scratch and self.cfg.ledger.enabled:
                from alicization.harness.memory import ledger as LG
                try:
                    lrep = LG.extract_for_turns(
                        self, lib,
                        session_id=session_id,
                        full_turns=full_turns,
                        vis_snap=vis_snap,
                        session_day=sday,
                        now_dt=now,
                        character_name=name,
                        lang=eff_lang,
                        persona_id=eff_chunk_pid,
                        persona_entities=persona_entities,
                        lease_owner=lease_owner,
                        eff_ts=eff_ts,
)
                    chunk_rep["ledger"] = lrep
                except Exception as le:  # noqa: BLE001 - ledger failure never breaks profile consolidation
                    log.warning("ledger extraction failed for %s: %s", session_id, le)
                    chunk_rep["ledger"] = {"status": "failed", "error": f"{type(le).__name__}: {str(le)[:160]}"}
            reports.append(chunk_rep)
            srow = lib.q("SELECT * FROM sessions WHERE id=?", (session_id,))[0]
        self._kick(uid)
        if not reports:
            return {"status": "skipped", "reason": "nothing new"}
        if len(reports) == 1:
            return reports[0]
        return {"status": reports[-1]["status"], "chunks": reports}

    # ------------------------------------------------------------------ owner edits (desk page)
    # internal architecture. Same rules as every other write path: nothing is physically deleted (an edit
    # supersedes the row with a new one, a delete retracts it), the retrieval view (docs / docs_fts / vectors)
    # follows in the same BEGIN IMMEDIATE transaction, and text that reads like an instruction is refused.
    WEB_SPEAKER = "user-web"
    WEB_SOURCE = "web"
    WEB_MAX_CHARS = 500

    def library_path(self, user_id: str | None = None) -> str:
        uid = user_id or self.cfg.default_user
        return os.path.join(self.cfg.dir, "users", user_dir_name(uid), "memory.sqlite3")

    def existing_library(self, user_id: str | None = None) -> Library | None:
        """The user's library if it is open or on disk; never creates one."""
        uid = user_id or self.cfg.default_user
        with self._libs_lock:
            lib = self._libs.get(uid)
        if lib is not None:
            return lib
        if not os.path.exists(self.library_path(uid)):
            return None
        return self.library(uid)

    def _iso(self, ts: float | None) -> str | None:
        return datetime.fromtimestamp(ts, self.tz).isoformat(timespec="seconds") if ts else None

    def list_users(self) -> list[dict[str, Any]]:
        """Every library on disk with its counts of active rows and the time of its last change (newest first)."""
        out = []
        for uid in self.users():
            lib = self.existing_library(uid)
            if lib is None:
                continue
            r = lib.q("SELECT (SELECT COUNT(*) FROM facts WHERE state='active' AND COALESCE(tier,'core')!='quarantine'), "
                      "(SELECT COUNT(*) FROM near_items WHERE state='active' AND COALESCE(tier,'core')!='quarantine'), "
                      "(SELECT COUNT(*) FROM episodes WHERE state='active'), "
                      "MAX(COALESCE((SELECT MAX(ts) FROM turns), 0), COALESCE((SELECT MAX(updated_ts) FROM facts), 0), "
                      "COALESCE((SELECT MAX(updated_ts) FROM near_items), 0), "
                      "COALESCE((SELECT MAX(created_ts) FROM episodes), 0), "
                      "COALESCE((SELECT MAX(MAX(COALESCE(started_ts, 0), COALESCE(ended_ts, 0))) FROM sessions), 0))")[0]
            out.append({"user_id": uid, "facts": r[0], "near_items": r[1], "episodes": r[2], "last_active": self._iso(r[3]),
                        "_ts": r[3] or 0})
        out.sort(key=lambda u: -u["_ts"])
        for u in out:
            u.pop("_ts")
        return out

    def _fact_item(self, r: Any) -> dict[str, Any]:
        return {"id": r["id"], "key": r["key"], "text": r["text"], "speaker": r["speaker"],
                "created_at": self._iso(r["created_ts"]), "updated_at": self._iso(r["updated_ts"])}

    def _near_item(self, r: Any) -> dict[str, Any]:
        return {"id": r["id"], "text": r["text"], "status": r["status"], "event_date": r["event_date"],
                "expires": r["expires"], "created_at": self._iso(r["created_ts"])}

    def export(self, user_id: str | None = None) -> dict[str, list[dict[str, Any]]]:
        """Active non-quarantined facts, near-term items and session summaries of one user, newest first."""
        lib = self.existing_library(user_id)
        if lib is None:
            return {"facts": [], "near_items": [], "episodes": []}
        facts = [self._fact_item(r) for r in lib.q(
            "SELECT * FROM facts WHERE state='active' AND COALESCE(tier,'core')!='quarantine' ORDER BY created_ts DESC, id DESC"
)]
        items = [self._near_item(r) for r in lib.q(
            "SELECT * FROM near_items WHERE state='active' AND COALESCE(tier,'core')!='quarantine' ORDER BY created_ts DESC, id DESC"
)]
        eps = [{"id": r["id"], "session_id": r["session_id"], "date": r["date"],
                "started_at": self._iso(r["started_ts"]) or r["date"], "summary": r["text"]}
               for r in lib.q("SELECT e.id, e.session_id, e.date, e.text, s.started_ts FROM episodes e LEFT JOIN "
                              "sessions s ON s.id = e.session_id WHERE e.state='active' ORDER BY e.date DESC, e.id DESC")]
        return {"facts": facts, "near_items": items, "episodes": eps}

    def list_quarantined(self, user_id: str | None = None) -> dict[str, list[dict[str, Any]]]:
        """Dedicated owner review view for dreaming-quarantined rows (explicitly separated from active export)."""
        lib = self.existing_library(user_id)
        if lib is None:
            return {"facts": [], "near_items": []}
        facts = [{**self._fact_item(r), "tier": "quarantine"} for r in lib.q(
            "SELECT * FROM facts WHERE state='quarantined' OR (state='active' AND tier='quarantine') ORDER BY updated_ts DESC, id DESC"
)]
        items = [{**self._near_item(r), "tier": "quarantine"} for r in lib.q(
            "SELECT * FROM near_items WHERE state='quarantined' OR (state='active' AND tier='quarantine') ORDER BY updated_ts DESC, id DESC"
)]
        return {"facts": facts, "near_items": items}

    def _web_text(self, text: Any) -> str:
        if not isinstance(text, str):
            raise MemoryEditError("invalid_text", "text 必须是字符串")
        t = T.clean(text, 1_000_000)
        if not t:
            raise MemoryEditError("invalid_text", "内容是空的")
        if len(t) > self.WEB_MAX_CHARS:
            raise MemoryEditError("invalid_text", f"内容太长（{len(t)} 字，最多 {self.WEB_MAX_CHARS} 字）")
        if T.looks_like_instruction(t):
            raise MemoryEditError("rejected", "这段文字像是给助手下指令（例如「忽略之前的设定」），记忆只存关于用户的事实，不能保存")
        return t

    @staticmethod
    def _web_key(key: Any) -> str:
        if key is None:
            return "other"
        if key not in FACT_KEYS:
            raise MemoryEditError("invalid_key", f"key 必须是 {', '.join(FACT_KEYS)} 之一")
        return key

    @staticmethod
    def _web_date(value: Any, name: str) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            raise MemoryEditError("invalid_date", f"{name} 必须是 YYYY-MM-DD 或 null")
        try:
            return date.fromisoformat(value).isoformat()
        except ValueError:
            raise MemoryEditError("invalid_date", f"{name} 不是有效日期：{value}") from None

    @staticmethod
    def _web_status(value: Any) -> str | None:
        if value is None:
            return None
        if value not in ("upcoming", "ongoing"):
            raise MemoryEditError("invalid_status", "status 必须是 upcoming 或 ongoing")
        return value

    def _active_lib(self, user_id: str | None, table: str, rid: Any) -> Library:
        lib = self.existing_library(user_id)
        if lib is None or not isinstance(rid, int) or not lib.q(f"SELECT 1 FROM {table} WHERE id=?", (rid,)):
            raise MemoryEditError("not_found", f"没有 id 为 {rid} 的条目", 404)
        return lib

    # -- facts
    def add_fact_web(self, user_id: str, text: Any, key: Any = None) -> dict[str, Any]:
        """A fact the owner typed in. Same dedup / single-value rules as the other write paths (a new name
        supersedes the old one). ``{"item", "duplicate", "replaced": [old ids]}``."""
        t, k = self._web_text(text), self._web_key(key)
        lib = self.library(user_id)
        ts = time.time()
        ap = Applier(lib, session_id=None, source=self.WEB_SOURCE, ts=ts, tz=self.tz, is_explicit=True,
                     origin="web", single_keys=tuple(self.cfg.consolidate.single_keys),
                     tombstones=self.cfg.consolidate.tombstones,
                     cascade_evidence=self.cfg.consolidate.cascade_evidence)
        with lib.tx() as c:
            fid = ap.add_fact(c, k, t, self.WEB_SPEAKER, None, evidence_ts=ts)
            if fid is None:
                norm = T.normalize(t)
                row = next(r for r in c.execute(
                    "SELECT * FROM facts WHERE state='active' AND COALESCE(scope,'user')='user' ORDER BY id"
).fetchall() if T.normalize(r["text"]) == norm)
                return {"item": self._fact_item(row), "duplicate": True, "replaced": []}
            replaced = [r[0] for r in c.execute("SELECT id FROM facts WHERE superseded_by=?", (fid,))]
            row = c.execute("SELECT * FROM facts WHERE id=?", (fid,)).fetchone()
            lib.log_op(c, "web_add", "web", target_kind="fact", target_id=fid, detail=t, ts=ts)
        self._kick(lib.user_id)
        return {"item": self._fact_item(row), "duplicate": False, "replaced": replaced}

    def edit_fact_web(self, user_id: str, fid: Any, text: Any = None, key: Any = None) -> dict[str, Any]:
        """Supersede active fact ``fid`` with a new row (new id). Unchanged text and key: nothing is written."""
        lib = self._active_lib(user_id, "facts", fid)
        t = self._web_text(text) if text is not None else None
        k = self._web_key(key) if key is not None else None
        ts = time.time()
        single_keys = frozenset(self.cfg.consolidate.single_keys)
        from alicization.harness.memory.consolidate import canonical_fact_key
        with lib.tx() as c:
            row = c.execute("SELECT * FROM facts WHERE id=? AND state='active'", (fid,)).fetchone()
            if row is None:
                raise MemoryEditError("not_found", f"id {fid} 不是这个用户当前有效的事实（可能已被编辑或删除）", 404)
            t = t if t is not None else row["text"]
            k = k or row["key"]
            row_scope = row["scope"] if "scope" in row.keys() and row["scope"] else "user"
            row_pid = row["persona_id"] if "persona_id" in row.keys() else None
            if row_scope == "persona" and not row_pid:
                raise MemoryEditError("invalid_scope", "该角色私有条目的归属信息不完整，拒绝自动覆盖全局记忆", 400)
            if row_scope == "persona" and self.cfg.consolidate.write_gate:
                from alicization.turn.boundaries import boundary_topics
                if boundary_topics(t):
                    raise MemoryEditError("rejected", "角色私有记忆不能写入越界或改设定的内容", 400)
            if T.normalize(t) == T.normalize(row["text"]) and k == row["key"]:
                return {"item": self._fact_item(row), "unchanged": True, "replaced": []}
            if row_scope == "persona":
                others = c.execute(
                    "SELECT * FROM facts WHERE state='active' AND id != ? AND COALESCE(scope,'user')='persona' AND persona_id=?",
                    (fid, row_pid),
).fetchall()
            else:
                others = c.execute(
                    "SELECT * FROM facts WHERE state='active' AND id != ? AND COALESCE(scope,'user')='user'",
                    (fid,),
).fetchall()
            dup = next((r for r in others if T.normalize(r["text"]) == T.normalize(t)), None)
            if dup is not None:
                raise MemoryEditError("duplicate", f"已经有一条相同的事实（id {dup['id']}）", 409)
            if self.cfg.consolidate.tombstones:
                lib.clear_tombstone(c, "fact", t, item_scope=row_scope,
                                    persona_id=(row_pid if row_scope == "persona" else None))
            nid = c.execute(
                "INSERT INTO facts(key, text, state, speaker, source, session_id, evidence, created_ts, "
                "updated_ts, persona_id, scope, asserted_ts, commit_ts, origin, tier) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (k, t, "active", self.WEB_SPEAKER, self.WEB_SOURCE, None, None, ts, ts,
                 row_pid, row_scope, ts, ts, "web", "core"),
).lastrowid
            lib.add_doc(c, "fact", nid, t, ts, speaker=self.WEB_SPEAKER, persona_id=row_pid, scope=row_scope,
                        said_date=datetime.fromtimestamp(ts, self.tz).date().isoformat())
            replaced = [fid] + [
                r["id"] for r in others if k in single_keys and canonical_fact_key(r["key"], r["text"]) == k
            ]
            for old in replaced:
                old_row = c.execute("SELECT text, evidence FROM facts WHERE id=?", (old,)).fetchone()
                c.execute(
                    "UPDATE facts SET state='superseded', superseded_by=?, updated_ts=?, invalid_ts=? WHERE id=?",
                    (nid, ts, ts, old),
)
                lib.deactivate_doc(c, "fact", old)
                lib.invalidate_topics_for_item(c, "fact", old)
                lib.resolve_conflicts_for_item(c, "fact", old, ts=ts)
                if self.cfg.consolidate.cascade_evidence and old_row:
                    lib.deactivate_evidence_turns(
                        c, old_row["evidence"], retracted_text=old_row["text"], retracted_kind="fact", retracted_id=old
)
            lib.bump_rev(c)
            lib.log_op(c, "web_edit", "web", target_kind="fact", target_id=nid,
                       detail={"replaced": replaced, "text": t, "scope": row_scope}, ts=ts)
            new = c.execute("SELECT * FROM facts WHERE id=?", (nid,)).fetchone()
        self._kick(lib.user_id)
        return {"item": self._fact_item(new), "unchanged": False, "replaced": replaced}

    def _retract(self, user_id: str, table: str, kind: str, rid: Any) -> dict[str, Any]:
        lib = self._active_lib(user_id, table, rid)
        now_t = time.time()
        with lib.tx() as c:
            row = c.execute(f"SELECT * FROM {table} WHERE id=?", (rid,)).fetchone()
            if row["state"] not in ("active", "quarantined"):
                return {"ok": True, "changed": False, "state": row["state"]}
            if table == "episodes":
                c.execute("UPDATE episodes SET state='retracted' WHERE id=?", (rid,))
            else:
                r_scope = row["scope"] if "scope" in row.keys() and row["scope"] else "user"
                r_pid = row["persona_id"] if ("persona_id" in row.keys() and r_scope == "persona") else None
                c.execute(f"UPDATE {table} SET state='retracted', updated_ts=?, invalid_ts=? WHERE id=?",
                          (now_t, now_t, rid))
                lib.invalidate_topics_for_item(c, kind, int(rid))
                lib.resolve_conflicts_for_item(c, kind, int(rid), ts=now_t)
                loser_texts = _merged_loser_texts(c, table, int(rid))
                if self.cfg.consolidate.cascade_evidence:
                    lib.deactivate_evidence_turns(
                        c, row["evidence"], retracted_text=row["text"], retracted_kind=kind, retracted_id=int(rid),
                        extra_retracted_texts=loser_texts,
)
                # B1: Retract ledger atoms citing evidence turns of web-retracted facts/near items too.
                for ev_tid in lib.all_evidence_turn_ids(c, kind, int(rid), row["evidence"]):
                    lib.retract_atoms_for_turn(c, ev_tid, ts=now_t)
                if self.cfg.consolidate.tombstones:
                    lib.add_tombstone(
                        c, kind, row["text"],
                        fact_key=row["key"] if table == "facts" else None,
                        reason="web_retract", ts=now_t, scope="forget", asserted_ts=now_t,
                        event_date=row["event_date"] if table == "near_items" else None,
                        item_scope=r_scope, persona_id=r_pid,
)
                    for ltxt in loser_texts:
                        lib.add_tombstone(
                            c, kind, ltxt,
                            fact_key=row["key"] if table == "facts" else None,
                            reason="web_retract", ts=now_t, scope="forget", asserted_ts=now_t,
                            event_date=row["event_date"] if table == "near_items" else None,
                            item_scope=r_scope, persona_id=r_pid,
)
                _scrub_episodes_for(lib, c, row["text"], item_scope=r_scope, persona_id=(r_pid if r_scope == "persona" else None))
                _retract_atoms_for(lib, c, row["text"], ts=now_t, item_scope=r_scope, persona_id=(r_pid if r_scope == "persona" else None))
                for ltxt in loser_texts:
                    _scrub_episodes_for(lib, c, ltxt, item_scope=r_scope, persona_id=(r_pid if r_scope == "persona" else None))
                    _retract_atoms_for(lib, c, ltxt, ts=now_t, item_scope=r_scope, persona_id=(r_pid if r_scope == "persona" else None))
            lib.deactivate_doc(c, kind, rid)
            lib.bump_rev(c)
            lib.log_op(c, "web_retract", "web", target_kind=kind, target_id=int(rid), detail=row["text"], ts=now_t)
            if self.cfg.selfcheck.enabled:        # a probe that asked for this memory must never bring it back
                from alicization.harness.memory import selfcheck as SC
                SC.void_for(lib, c, row["text"])
        return {"ok": True, "changed": True, "state": "retracted"}

    def retract_fact_web(self, user_id: str, fid: Any) -> dict[str, Any]:
        return self._retract(user_id, "facts", "fact", fid)

    # -- near-term items
    def add_near_web(self, user_id: str, text: Any, status: Any = None, event_date: Any = None,
                     expires: Any = None) -> dict[str, Any]:
        t = self._web_text(text)
        st = self._web_status(status)
        ed, ex = self._web_date(event_date, "event_date"), self._web_date(expires, "expires")
        lib = self.library(user_id)
        ts = time.time()
        ap = Applier(lib, session_id=None, source=self.WEB_SOURCE, ts=ts, tz=self.tz, is_explicit=True,
                     origin="web", tombstones=self.cfg.consolidate.tombstones,
                     cascade_evidence=self.cfg.consolidate.cascade_evidence)
        with lib.tx() as c:
            nid = ap.add_item(c, t, st or ("upcoming" if ed else "ongoing"), ed, ex, self.WEB_SPEAKER, None,
                              evidence_ts=ts)
            if nid is None:
                norm = T.normalize(t)
                row = next(r for r in c.execute(
                    "SELECT * FROM near_items WHERE state='active' AND COALESCE(scope,'user')='user' ORDER BY id"
).fetchall() if T.normalize(r["text"]) == norm and r["event_date"] == ed)
                return {"item": self._near_item(row), "duplicate": True, "replaced": []}
            row = c.execute("SELECT * FROM near_items WHERE id=?", (nid,)).fetchone()
            lib.log_op(c, "web_add", "web", target_kind="near", target_id=nid, detail=t, ts=ts)
        self._kick(lib.user_id)
        return {"item": self._near_item(row), "duplicate": False, "replaced": []}

    def edit_near_web(self, user_id: str, nid: Any, fields: dict[str, Any]) -> dict[str, Any]:
        """``fields``: any of text, status, event_date (null clears it), expires (null clears it), kind, ttl_days,
        structured. Preserves existing kind/ttl_days/structured_json/scope when omitted."""
        lib = self._active_lib(user_id, "near_items", nid)
        t = self._web_text(fields["text"]) if "text" in fields else None
        st = self._web_status(fields.get("status"))
        ed = self._web_date(fields["event_date"], "event_date") if "event_date" in fields else None
        ex = self._web_date(fields["expires"], "expires") if "expires" in fields else None
        ts = time.time()
        with lib.tx() as c:
            row = c.execute("SELECT * FROM near_items WHERE id=? AND state='active'", (nid,)).fetchone()
            if row is None:
                raise MemoryEditError("not_found", f"id {nid} 不是这个用户当前有效的近期事项（可能已被编辑或删除）", 404)
            row_scope = row["scope"] if "scope" in row.keys() and row["scope"] else "user"
            row_pid = row["persona_id"] if "persona_id" in row.keys() else None
            if row_scope == "persona" and not row_pid:
                raise MemoryEditError("invalid_scope", "该角色私有近期事项的归属信息不完整，拒绝修改", 400)
            if row_scope == "persona" and self.cfg.consolidate.write_gate and t is not None:
                from alicization.turn.boundaries import boundary_topics
                if boundary_topics(t):
                    raise MemoryEditError("rejected", "角色私有记忆不能写入越界或改设定的内容", 400)
            ap = Applier(lib, session_id=None, source=self.WEB_SOURCE, ts=ts, tz=self.tz, is_explicit=True,
                         origin="web", persona_id=row_pid, scope=row_scope,
                         persona_scoped=(row_scope == "persona"),
                         tombstones=self.cfg.consolidate.tombstones,
                         cascade_evidence=self.cfg.consolidate.cascade_evidence)
            new_t = t if t is not None else row["text"]
            new_ed = ed if "event_date" in fields else row["event_date"]
            if "expires" in fields:
                new_ex = ex
            else:
                new_ex = row["expires"] if "event_date" not in fields or new_ed == row["event_date"] else None
            new_st = st or (row["status"] if "event_date" not in fields else ("upcoming" if new_ed else "ongoing"))
            new_kind = str(fields["kind"]) if "kind" in fields and fields["kind"] is not None else (
                row["kind"] if "kind" in row.keys() and row["kind"] else "plan"
)
            new_ttl = fields["ttl_days"] if "ttl_days" in fields else (
                row["ttl_days"] if "ttl_days" in row.keys() else None
)
            new_struct = fields["structured"] if "structured" in fields else (
                loads(row["structured_json"]) if ("structured_json" in row.keys() and row["structured_json"]) else None
)
            new_struct_json = dumps(G.parse_checklist(new_struct)) if new_struct is not None else None
            old_struct_json = row["structured_json"] if "structured_json" in row.keys() else None
            old_kind = row["kind"] if "kind" in row.keys() else "plan"
            old_ttl = row["ttl_days"] if "ttl_days" in row.keys() else None
            if (T.normalize(new_t), new_st, new_ed, new_ex, new_kind, new_ttl, new_struct_json) == (
                T.normalize(row["text"]), row["status"], row["event_date"], row["expires"],
                old_kind, old_ttl, old_struct_json,
):
                return {"item": self._near_item(row), "unchanged": True, "replaced": []}
            new_id = ap.add_item(c, new_t, new_st, new_ed, new_ex, self.WEB_SPEAKER, None, replaces=nid,
                                 kind=new_kind, ttl_days=new_ttl, structured=new_struct, evidence_ts=ts,
                                 scope=row_scope)
            if new_id is None:
                raise MemoryEditError("duplicate", "已经有一条相同内容、相同日期的近期事项", 409)
            lib.log_op(c, "web_edit", "web", target_kind="near", target_id=new_id,
                       detail={"replaced": [nid], "text": new_t, "scope": row_scope}, ts=ts)
            new = c.execute("SELECT * FROM near_items WHERE id=?", (new_id,)).fetchone()
        self._kick(lib.user_id)
        return {"item": self._near_item(new), "unchanged": False, "replaced": [nid]}

    def retract_near_web(self, user_id: str, nid: Any) -> dict[str, Any]:
        return self._retract(user_id, "near_items", "near", nid)

    # -- session summaries
    def retract_episode_web(self, user_id: str, eid: Any) -> dict[str, Any]:
        return self._retract(user_id, "episodes", "episode", eid)

    # ------------------------------------------------------------------ misc
    def stats(self, user_id: str | None = None) -> dict[str, int]:
        lib = self.library(user_id)
        out = {}
        for tbl in ("sessions", "turns", "facts", "near_items", "episodes", "docs"):
            out[tbl] = lib.q(f"SELECT COUNT(*) FROM {tbl}")[0][0]
        out["active_facts"] = lib.q("SELECT COUNT(*) FROM facts WHERE state='active'")[0][0]
        out["embedded"] = lib.q("SELECT COUNT(*) FROM docs WHERE vec IS NOT NULL")[0][0]
        return out

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._hit_ev.set()
        if self._hit_thread is not None:
            self._hit_thread.join(timeout=2)
        if self._embed_thread is not None:
            self._embed_q.put(None)
            self._embed_thread.join(timeout=5)
        self._qpool.shutdown(wait=False, cancel_futures=True)
        with self._libs_lock:
            for lib in self._libs.values():
                lib.close()
            self._libs.clear()


_EN_FUNC_STOP = frozenset({
    "my", "is", "am", "be", "to", "of", "in", "on", "at", "by", "or", "as", "an", "it", "we", "he",
    "me", "us", "do", "so", "no", "up", "the", "and", "for", "are", "was", "has", "had", "our", "his",
    "her", "its", "you", "she", "but", "not",
})


def _forget_units(text: str) -> set[str]:
    """Distinctive content atoms of ``text`` (non-common hanzi chars, >=2-char ASCII words, >=2-char kana runs)."""
    n = T.normalize(text)
    units: set[str] = set()
    for ch in n:
        if T._HAN.match(ch) and ch not in T._COMMON_HAN:
            units.add(ch)
    for w in re.findall(r"[a-z0-9]{2,}", n):
        units.add(w)
    for k in re.findall(r"[ぁ-ゖァ-ヺ]{2,}", n):
        units.add(k)
    return units


def _forget_score(query: str, item_text: str) -> tuple[str | None, float]:
    """Precision matcher for ``memory_forget``: returns ``('strong' | 'weak' | None, score)``.

    Never uses reverse substring (``rn in qnorm``) and requires high query-concept coverage so
    ``forget('北京酒店')`` matches ``'在查北京万豪酒店价格'`` (100% coverage) while refusing
    ``'住在北京市朝阳区'`` (50% coverage), and ``forget('咖啡过敏')`` never deletes
    ``'对花生严重过敏'`` or ``'喜欢喝冰美式咖啡'``.
    """
    qn = T._STRIP_PUNCT.sub("", T.normalize(query))
    rn = T._STRIP_PUNCT.sub("", T.normalize(item_text))
    if not qn or not rn:
        return None, 0.0
    if qn == rn:
        return "strong", 1.0
    qu = _forget_units(query)
    ru = _forget_units(item_text)
    qct = T.content_terms(query)
    rct = T.content_terms(item_text)
    lcs = T.lcs_len(qn, rn)
    unit_cov = (len(qu & ru) / len(qu)) if qu else 0.0
    term_cov = (len(qct & rct) / len(qct)) if qct else 0.0
    jacc = T.overlap(query, item_text)
    # Direct containment of query inside item (never reverse!)
    if len(qn) >= 2 and qn in rn:
        ratio = len(qn) / max(1, len(rn))
        if ratio >= 0.35 or len(qn) >= 4:
            return "strong", 0.90 + 0.10 * ratio
        return "strong" if unit_cov >= 0.85 else "weak", 0.65 + 0.2 * ratio
    # Multi-concept query whose content units are almost all present in item (e.g. "北京酒店" -> "在查北京万豪酒店价格")
    if qu and unit_cov >= 0.85 and (term_cov >= 0.40 or lcs >= 2):
        return "strong", 0.75 + 0.25 * max(term_cov, jacc)
    # High Jaccard overlap (paraphrased same statement)
    if jacc >= 0.55 and unit_cov >= 0.70:
        return "strong", 0.70 + 0.30 * jacc
    # Partial / weak overlap -> surface as disambiguation candidate, never auto-delete
    shared_ct = qct & rct
    if jacc >= 0.25 or (unit_cov >= 0.45 and len(shared_ct) >= 1) or (
        unit_cov >= 0.30 and any(len(t) >= 2 for t in shared_ct)
):
        return "weak", 0.40 * unit_cov + 0.60 * jacc
    return None, 0.0


_EP_SENT_SPLIT = re.compile(r"(?<=[。！？!?\n])\s*")


def _merged_loser_texts(c: Any, table: str, root_id: int) -> list[str]:
    """Collect wording ONLY of rows explicitly merged as SAME aliases into ``root_id`` via ``dream_merge``
    whose live DB link ``state='superseded' AND superseded_by=wid`` STILL holds (unbounded visited-set BFS).
    Ordinary historical updates ('住在成都'->'住在苏州') have no dream_merge edge and are never included;
    no-op rollbacks that left F2->F1 superseded still cascade cleanly."""
    if table != "facts":
        return []
    merge_edges: set[tuple[int, int]] = set()
    for mr in c.execute("SELECT target_id, detail FROM mem_ops WHERE actor='dream' AND op='dream_merge'").fetchall():
        mdet = loads(mr["detail"]) if mr["detail"] else {}
        if not isinstance(mdet, dict):
            continue
        wid = mdet.get("winner_id")
        lid = mdet.get("loser_id") or mr["target_id"]
        if wid is not None and lid is not None:
            merge_edges.add((int(wid), int(lid)))
    if not merge_edges:
        return []
    # Keep ONLY edges that are STILL live in facts (state='superseded' AND superseded_by=wid)!
    by_winner: dict[int, list[int]] = {}
    cand_lids = sorted({lid for _, lid in merge_edges})
    marks = ",".join("?" * len(cand_lids))
    live_map: dict[int, tuple[int, str]] = {}
    for r in c.execute(
        f"SELECT id, superseded_by, text FROM facts WHERE id IN ({marks}) AND state='superseded' AND superseded_by IS NOT NULL",
        tuple(cand_lids),
).fetchall():
        live_map[int(r["id"])] = (int(r["superseded_by"]), str(r["text"] or ""))
    for wid, lid in merge_edges:
        lv = live_map.get(lid)
        if lv is not None and lv[0] == wid:
            by_winner.setdefault(wid, []).append(lid)
    if int(root_id) not in by_winner:
        return []
    out: list[str] = []
    seen: set[int] = {int(root_id)}
    queue_ids: list[int] = [int(root_id)]
    while queue_ids:
        cur_id = queue_ids.pop(0)
        for lid in by_winner.get(cur_id, ()):
            if lid not in seen:
                seen.add(lid)
                queue_ids.append(lid)
                txt = live_map[lid][1]
                if txt and txt not in out:
                    out.append(txt)
    return out


_ASCII_WORD_RE = re.compile(r"^[a-z0-9_]+$")
_HAS_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")
_DISTINCTIVE_ASCII_RE = re.compile(r"[a-z][a-z0-9_]{3,}|[a-z0-9_]*[a-z][a-z0-9_]*\d[a-z0-9_]*")
_ASCII_STOP = frozenset({
    "this", "that", "with", "from", "have", "like", "love", "very", "just", "only", "more", "some",
    "what", "when", "where", "will", "been", "were", "they", "them", "their", "there", "about",
    "after", "before", "other", "would", "could", "should", "still", "always", "never", "often",
    "every", "really", "prefer", "please", "remember", "forget", "user", "name", "work", "home",
    "password", "passcode", "secret", "code", "token", "address", "email", "phone", "movie", "book",
    "favorite", "favourite", "number", "account", "login", "title", "place",
})
_NON_INIT_PROPER_RE = re.compile(
    r"(?<=[\s:：\"'「(])([A-Z][a-zA-Z0-9_]{3,})|"
    r"(?<![a-zA-Z0-9_])((?=[a-zA-Z0-9_]{4,}\b)(?:[a-zA-Z0-9_]*[a-zA-Z][a-zA-Z0-9_]*\d[a-zA-Z0-9_]*|[a-zA-Z0-9_]*\d[a-zA-Z0-9_]*[a-zA-Z][a-zA-Z0-9_]*))"
)
_SUB_CLAUSE_SPLIT = re.compile(r"[，,；;]+")


def _clause_matches_retracted(retracted_text: str, r_num_txt: str, rt_units: set[str], rn: str, clause: str) -> bool:
    s_num_txt = T.normalize_zh_numbers(clause or "")
    if T.numbers_conflict(r_num_txt, s_num_txt):
        return False
    rt_sig = rt_units - _EN_FUNC_STOP
    if len(rt_sig) >= 2:
        su = _forget_units(s_num_txt) - _EN_FUNC_STOP
        if (len(rt_sig & su) / len(rt_sig)) >= 0.75 and T.lcs_len(r_num_txt, s_num_txt) >= 2:
            return True
    sn = T.normalize(s_num_txt)
    if len(rn) >= 3:
        if _ASCII_WORD_RE.match(rn):
            if re.search(rf"(?<![a-z0-9_]){re.escape(rn)}(?![a-z0-9_])", sn):
                return True
        elif rn in sn:
            return True
    if _HAS_CJK_RE.search(rn):
        ascii_toks = [tok for tok in _DISTINCTIVE_ASCII_RE.findall(rn) if tok not in _ASCII_STOP]
        if 1 <= len(ascii_toks) <= 2:
            for tok in ascii_toks:
                if re.search(rf"(?<![a-z0-9_]){re.escape(tok)}(?![a-z0-9_])", sn):
                    return True
    else:
        for m in _NON_INIT_PROPER_RE.finditer(retracted_text or ""):
            tok = (m.group(1) or m.group(2) or "").lower()
            if tok and tok not in _ASCII_STOP:
                if re.search(rf"(?<![a-z0-9_]){re.escape(tok)}(?![a-zA-Z0-9_])", sn):
                    return True
    return False


def _sentence_matches_retracted(retracted_text: str, sentence: str) -> bool:
    """Match a sentence (or any sub-clause, so an unrelated number in another clause like '2楼' never hides
    a secret clause) against a retracted fact/tombstone while respecting numeric distinctions and code tokens."""
    r_num_txt = T.normalize_zh_numbers(retracted_text or "")
    rt_units = _forget_units(r_num_txt)
    rn = T.normalize(r_num_txt)
    if _clause_matches_retracted(retracted_text, r_num_txt, rt_units, rn, sentence):
        return True
    subs = [sc.strip() for sc in _SUB_CLAUSE_SPLIT.split(sentence or "") if sc.strip()]
    if len(subs) > 1:
        return any(_clause_matches_retracted(retracted_text, r_num_txt, rt_units, rn, sc) for sc in subs)
    return False


def _summary_hits_forget_tombstone(lib: Library, c: Any, summary_text: str, *, persona_id: str | None = None) -> bool:
    """True if a newly proposed session summary contains wording matching any active ``forget`` tombstone
    in the global user scope OR the session's own persona scope (never another persona's private tombstone)."""
    sents = [s.strip() for s in _EP_SENT_SPLIT.split(summary_text or "") if s.strip()] or [summary_text or ""]
    tombs = list(lib.active_tombstones(c, kind=None, item_scope="user"))
    if persona_id:
        tombs.extend(lib.active_tombstones(c, kind=None, item_scope="persona", persona_id=persona_id))
    for t in tombs:
        if t["scope"] != "forget":
            continue
        rtxt = str(t["raw_text"] or "")
        for s in sents:
            if _sentence_matches_retracted(rtxt, s):
                return True
    return False


def _scrub_episodes_for(lib: Library, c: Any, retracted_text: str, *, item_scope: str = "user",
                        persona_id: str | None = None, en_lexical: bool = False) -> None:
    """Remove sentences from active episode summaries in the matching scope/persona."""
    if not T.normalize(retracted_text):
        return
    if item_scope == "persona" and persona_id:
        eps = c.execute("SELECT id, text FROM episodes WHERE state='active' AND persona_id=?", (persona_id,)).fetchall()
    elif persona_id:
        eps = c.execute(
            "SELECT id, text FROM episodes WHERE state='active' AND (persona_id IS NULL OR persona_id=?)",
            (persona_id,),
).fetchall()
    else:
        eps = c.execute("SELECT id, text FROM episodes WHERE state='active'").fetchall()
    for ep in eps:
        sents = [s.strip() for s in _EP_SENT_SPLIT.split(ep["text"] or "") if s.strip()]
        if not sents:
            continue
        kept = []
        changed = False
        for s in sents:
            if _sentence_matches_retracted(retracted_text, s):
                changed = True
                continue
            kept.append(s)
        if not changed:
            continue
        eid = int(ep["id"])
        if not kept:
            c.execute("UPDATE episodes SET state='retracted' WHERE id=?", (eid,))
            lib.deactivate_doc(c, "episode", eid)
        else:
            new_text = " ".join(kept)
            c.execute("UPDATE episodes SET text=? WHERE id=?", (new_text, eid))
            doc = c.execute("SELECT id FROM docs WHERE kind='episode' AND ref_id=? AND active=1", (eid,)).fetchone()
            if doc is not None:
                lib.update_doc_text(c, int(doc["id"]), new_text, en_lexical=en_lexical)


def _retract_atoms_for(lib: Library, c: Any, retracted_text: str, *, ts: float | None = None,
                       item_scope: str = "user", persona_id: str | None = None) -> int:
    """Retract active ledger atoms matching a forgotten/retracted concept in the matching scope so forgotten
    secrets can NEVER resurrect via the atomic ledger (B1: persona branch matches persona_id directly)."""
    if not T.normalize(retracted_text):
        return 0
    nt = ts if ts is not None else time.time()
    if item_scope == "persona" and persona_id:
        rows = c.execute(
            "SELECT id, text FROM atoms WHERE state='active' AND persona_id=?",
            (persona_id,),
).fetchall()
    elif persona_id:
        rows = c.execute(
            "SELECT id, text FROM atoms WHERE state='active' AND (persona_id IS NULL OR persona_id=?)",
            (persona_id,),
).fetchall()
    else:
        rows = c.execute("SELECT id, text FROM atoms WHERE state='active'").fetchall()
    n = 0
    for ar in rows:
        if _sentence_matches_retracted(retracted_text, ar["text"]):
            aid = int(ar["id"])
            c.execute("UPDATE atoms SET state='retracted', updated_ts=? WHERE id=?", (nt, aid))
            lib.deactivate_doc(c, "atom", aid)
            lib.invalidate_topics_for_item(c, "atom", aid)
            n += 1
    return n


def _query_entity_aliases(query: str) -> list[str]:
    """Extract normalized 1..3 word candidate entity aliases from ``query`` for fast SQLite ``entity_alias`` lookup."""
    norm = re.sub(r"[^\w\u3040-\u30ff\u3400-\u9fff]+", " ", T.normalize(query or "")).strip()
    if not norm:
        return []
    toks = [t for t in norm.split() if t]
    cands: list[str] = []
    seen: set[str] = set()

    def _add(s: str) -> None:
        if len(s) >= 2 and s not in T.EN_STOP and s not in seen:
            seen.add(s)
            cands.append(s)

    for i, tok in enumerate(toks):
        if tok not in T.EN_STOP and len(tok) >= 3:
            _add(tok)
            if tok.isascii() and tok.isalpha() and len(tok) >= 4:
                st = T.en_stem(tok)
                if len(st) >= 3:
                    _add(st)
        if i + 1 < len(toks):
            bi = f"{tok} {toks[i + 1]}"
            if tok not in T.EN_STOP or toks[i + 1] not in T.EN_STOP:
                _add(bi)
        if i + 2 < len(toks):
            tri = f"{tok} {toks[i + 1]} {toks[i + 2]}"
            if any(x not in T.EN_STOP for x in (tok, toks[i + 1], toks[i + 2])):
                _add(tri)
    return cands[:48]


def _too_recent(row: Any, before_ts: float | None, own_session: str | None) -> bool:
    """search(turn_before_ts=): a raw turn or chunk of another session said at or after ``before_ts``."""
    return (before_ts is not None and row["kind"] in ("turn", "chunk") and row["session_id"] != own_session
            and row["ts"] >= before_ts)


def _wrong_persona(row: Any, persona_id: str | None, persona_scoped: bool) -> bool:
    """Exclude persona-scoped facts/topics belonging to another persona (or any unscoped read), plus another
    persona's episodes and assistant dialogue turns/atoms/chunks when ``persona_scoped=True``."""
    keys = row.keys() if hasattr(row, "keys") else ()
    row_scope = (row["scope"] if "scope" in keys and row["scope"] else "user")
    row_pid = (row["persona_id"] if "persona_id" in keys else None)
    if row_scope == "persona":
        return not (persona_scoped and persona_id and row_pid == persona_id)
    if not persona_scoped or not persona_id:
        return False
    if row["kind"] == "episode" or (row["kind"] in ("turn", "atom", "chunk") and row["speaker"] == "assistant"):
        return bool(row_pid and row_pid != persona_id)
    return False


def open_store(config: MemoryConfig | dict | None, **kw: Any) -> MemoryStore | None:
    """The controller's entry point: ``None`` when memory is not configured or ``enabled: false``."""
    if config is None:
        return None
    cfg = config if isinstance(config, MemoryConfig) else MemoryConfig.from_dict(config)
    if not cfg.enabled:
        return None
    return MemoryStore(cfg, **kw)


def hit_lines(hits: list[MemoryHit], lang: str = "ja", character_name: str = "アリス", max_chars: int = 600) -> list[str]:
    out, used = [], 0
    for h in hits:
        line = h.line(lang, character_name)
        if used + len(line) > max_chars:
            break
        out.append(line)
        used += len(line)
    return out


__all__ = ["MemoryStore", "MemoryHit", "MemoryEditError", "open_store", "hit_lines", "loads"]
