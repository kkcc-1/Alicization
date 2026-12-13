"""Backbone-preserving additive candidate pool builder for Latent-Need Proactive Memory Retrieval (V2).

Pure text/vector retrieval module with ZERO benchmark label awareness and ZERO Memory V4.1 writes:
- Guarantees the raw-dialogue dense E5 backbone (top-24) is NEVER evicted by abstract query expansion.
- Adds concrete anchor-grounded dense & whole-bank CJK bigram lexical matches via round-robin union.
"""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np


def _is_cjk_or_kana(ch: str) -> bool:
    return ("\u4e00" <= ch <= "\u9fff") or ("\u3040" <= ch <= "\u30ff") or ("\u3400" <= ch <= "\u4dbf")


def _cjk_ngrams(text: str) -> tuple[set[str], set[str]]:
    s = (text or "").lower()
    unis = set(re.findall(r"[\u4e00-\u9fff\u3040-\u30ff\u3400-\u4dbf]|[a-z0-9]{2,}", s))
    bis = {
        s[i : i + 2]
        for i in range(len(s) - 1)
        if _is_cjk_or_kana(s[i]) and _is_cjk_or_kana(s[i + 1])
    }
    return unis, bis


def lexical_top_k(query: str, texts: Sequence[str], k: int = 4) -> list[int]:
    """Whole-bank CJK/Kana bigram + word-bounded ASCII lexical retrieval (pure CPU, no top-40 truncation!)."""
    q = (query or "").strip()
    if not q or not texts or k <= 0:
        return []
    q_low = q.lower()
    is_ascii_q = bool(re.fullmatch(r"[a-z0-9 _-]+", q_low))
    ascii_pat = re.compile(r"\b" + re.escape(q_low) + r"\b") if (is_ascii_q and len(q_low) >= 2) else None
    q_uni, q_bi = _cjk_ngrams(q)
    if not q_uni and not q_bi:
        return []
    scored: list[tuple[float, int]] = []
    for idx, doc in enumerate(texts):
        if not doc:
            continue
        d_low = doc.lower()
        if ascii_pat is not None:
            exact = 0.65 if ascii_pat.search(d_low) else 0.0
        else:
            exact = 0.65 if (len(q_low) >= 2 and q_low in d_low) else 0.0
        d_uni, d_bi = _cjk_ngrams(doc)
        u_sc = len(q_uni & d_uni) / max(1, len(q_uni)) if q_uni else 0.0
        b_sc = len(q_bi & d_bi) / max(1, len(q_bi)) if q_bi else 0.0
        sc = exact + 0.35 * u_sc + 0.65 * b_sc
        if sc >= 0.30:
            scored.append((sc, idx))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [idx for _, idx in scored[:k]]


def _dense_top_k(sims: Any, k: int, max_len: int | None = None) -> list[int]:
    if sims is None or k <= 0:
        return []
    arr = np.asarray(sims, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        return []
    if max_len is not None and arr.size != max_len:
        return []
    n = min(k, int(arr.size))
    return [int(i) for i in np.argsort(-arr)[:n]]


def build_proactive_candidate_pool(
    *,
    raw_sims: Any,
    texts: Sequence[str],
    last_turn_sims: Any = None,
    anchor_sims_list: Sequence[Any] = (),
    resource_sims_list: Sequence[Any] = (),
    anchors: Sequence[str] = (),
    raw_backbone_k: int = 24,
    last_turn_k: int = 10,
    anchor_dense_k: int = 4,
    anchor_lex_k: int = 4,
    resource_dense_k: int = 6,
    cap: int = 45,
) -> list[int]:
    """Construct an additive candidate pool where raw-dialogue backbone is NEVER evicted."""
    n_texts = len(texts)
    if n_texts == 0 or cap <= 0:
        return []
    eff_cap = min(int(cap), n_texts)
    eff_backbone = min(max(0, int(raw_backbone_k)), eff_cap)

    pool: list[int] = []
    seen: set[int] = set()

    def _add(cid: int) -> None:
        if 0 <= cid < n_texts and cid not in seen and len(pool) < eff_cap:
            seen.add(cid)
            pool.append(cid)

    # 1. Backbone guarantee: raw dialogue E5 top-k always preserved first (length-checked against texts)!
    for cid in _dense_top_k(raw_sims, eff_backbone, max_len=n_texts):
        _add(cid)

    # 2. Additive candidate queues (round-robin union so no single expansion dominates)
    queues: list[list[int]] = []
    if last_turn_sims is not None:
        lt = _dense_top_k(last_turn_sims, last_turn_k, max_len=n_texts)
        if lt:
            queues.append(lt)
    for a_sims in anchor_sims_list:
        ah = _dense_top_k(a_sims, anchor_dense_k, max_len=n_texts)
        if ah:
            queues.append(ah)
    for anc in anchors:
        lex_hits = lexical_top_k(anc, texts, k=anchor_lex_k)
        if lex_hits:
            queues.append(lex_hits)
    for r_sims in resource_sims_list:
        rh = _dense_top_k(r_sims, resource_dense_k, max_len=n_texts)
        if rh:
            queues.append(rh)

    # Round-robin drain additive queues until pool reaches eff_cap
    pos = [0] * len(queues)
    while len(pool) < eff_cap and any(pos[i] < len(queues[i]) for i in range(len(queues))):
        for qi, q in enumerate(queues):
            while pos[qi] < len(q):
                cid = q[pos[qi]]
                pos[qi] += 1
                if cid not in seen:
                    _add(cid)
                    break
            if len(pool) >= eff_cap:
                break

    # 3. If still below eff_cap, backfill cleanly from raw_sims continuation
    if len(pool) < eff_cap:
        for cid in _dense_top_k(raw_sims, eff_cap + 10, max_len=n_texts):
            _add(cid)
            if len(pool) >= eff_cap:
                break

    return pool
