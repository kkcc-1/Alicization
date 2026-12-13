"""find_candidates: which lexicon terms might the user have said where the ear wrote something else.

Two passes over one transcript:
1. alias hits: a known mishearing (Entry.aliases) occurs as a substring of the normalised text;
2. phonetic: the text is cut into readable units (reading.segment), every run of up to `max_window_units`
   units is a window, and windows are compared with every entry reading by weighted, normalised edit distance
   over coarse phones (reading.phone_distance). A class-level prefilter (rapidfuzz when installed, otherwise a
   bigram index) keeps this in the millisecond range for thousands of entries; it is exact, i.e. it never drops
   a pair the full distance would accept.

Guards against "correcting" what was heard right: windows and readings shorter than `min_phones` are not
compared; a window that is itself a lexicon writing is skipped; windows that start or end with a particle /
auxiliary are skipped; a window that is a common dictionary word (Sudachi non-proper noun for ja, jieba word with
frequency >= `zh_common_min_freq` and not a name tag for zh) is only accepted below `common_max_distance`
(policy `strict`), never (`skip`) or like any other window (`allow`); `protect` lists writings never matched.
"""
from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

from . import reading as R
from .lexicon import Alias, Entry, Lexicon, norm_key

try:  # optional accelerator (MIT)
    from rapidfuzz import process as _rf_process  # type: ignore
    from rapidfuzz.distance import Levenshtein as _rf_lev  # type: ignore
except Exception:  # pragma: no cover
    _rf_process = None
    _rf_lev = None

_EDGE_POS = {"助詞", "助動詞", "補助記号", "接尾辞"}
# Chinese function words / pronouns that should not start or end a window (no POS tagging on the hot path).
_ZH_EDGE = frozenset("是的了吗呢在和吧啊呀我你他她它这那有不也都就很去说要会能个把被给对从跟与及或还又才吗嘛么们")
_ZH_NAME_FLAGS = {"nr", "ns", "nt", "nz", "nrt", "nrfg"}


@dataclass
class MatchConfig:
    max_distance: float = 0.3          # hard cut on the normalised phone distance
    rel_factor: float = 1.2            # keep candidates within rel_factor x best ...
    abs_accept: float = 0.2            # ... or below this absolute distance
    min_phones: int = 3                # shorter windows / readings are never compared
    max_window_units: int = 6
    len_ratio: tuple[float, float] = (0.6, 1.6)   # window phones / reading phones
    common_word_policy: str = "strict"  # strict | skip | allow
    common_max_distance: float = 0.05
    zh_common_min_freq: int = 50
    min_alias_chars: int = 2
    min_alias_confidence: float = 0.0
    protect: tuple[str, ...] = ()
    edge_particles: bool = True        # skip windows that start or end with a particle / auxiliary (ja)
    try_both_for_han: bool = True      # han-only text: read windows as zh and as ja
    use_rapidfuzz: bool = True
    prefilter_top_k: int = 48          # per window, exact distances for the k best lower bounds (0 = all; exact)
    same_lang_readings: bool = False   # a window read as ja is compared with ja readings only (zh with zh; en always)

    @classmethod
    def from_mapping(cls, m: dict | None) -> MatchConfig:
        m = dict(m or {})
        unknown = set(m) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown earfix.match keys: {sorted(unknown)}")
        if "len_ratio" in m:
            m["len_ratio"] = tuple(m["len_ratio"])
        if "protect" in m:
            m["protect"] = tuple(m["protect"])
        return cls(**m)


@dataclass
class Candidate:
    span: tuple[int, int]
    heard: str
    entry: Entry
    distance: float
    kind: str                           # "alias" | "phonetic"
    reading_lang: str = ""
    alias: Alias | None = None
    common_word: bool = False

    @property
    def surface(self) -> str:
        return self.entry.surface

    def to_dict(self) -> dict:
        return {"span": list(self.span), "heard": self.heard, "surface": self.entry.surface,
                "distance": round(self.distance, 4), "kind": self.kind, "reading_lang": self.reading_lang,
                "common_word": self.common_word}


# ------------------------------------------------------------------------------------------- index


class _Index:
    """Per lexicon version: (entry, lang, phones, class string) items, writing keys, rapidfuzz choice lists."""

    def __init__(self, lex: Lexicon, cfg: MatchConfig):
        self.items: list[tuple[Entry, str, tuple[str, ...], str]] = []
        self.pstr: list[str] = []
        self.writing_keys: set[str] = set()
        for e in lex:
            for w in e.all_writings():
                self.writing_keys.add(norm_key(w))
            for lang, ph in e.phone_readings():
                if len(ph) >= cfg.min_phones:
                    self.items.append((e, lang, ph, R.class_string(ph)))
                    self.pstr.append(R.dual_string(ph))
        self.ids_by_len: dict[int, list[int]] = {}
        self.cls_by_len: dict[int, list[str]] = {}
        self.cnt_by_len: dict[int, list[tuple[int, ...]]] = {}
        self.pstr_by_len: dict[int, list[str]] = {}
        for k, it in enumerate(self.items):
            L = len(it[2])
            self.ids_by_len.setdefault(L, []).append(k)
            self.cls_by_len.setdefault(L, []).append(it[3])
            self.cnt_by_len.setdefault(L, []).append(_counts(it[3]))
            self.pstr_by_len.setdefault(L, []).append(self.pstr[k])
        self.writings: dict[str, list[str]] = {e.key: [norm_key(w) for w in e.all_writings()] for e in lex}
        self.aliases: list[tuple[str, Entry, Alias]] = []
        for e in lex:
            for a in e.aliases:
                k = norm_key(a.text)
                if k:
                    self.aliases.append((k, e, a))

    def shortlist(self, wcls: str, wlen: int, cfg: MatchConfig, wdual: str = "") -> list[int]:
        """Items that can be within `max_distance` of the window, best lower bound first. The bounds are exact
        (never above phone_distance); with `prefilter_top_k` > 0 only that many are returned (approximate)."""
        lo, hi = cfg.len_ratio
        scored: list[tuple[float, int]] = []
        wcnt = None
        for L in range(max(cfg.min_phones, int(wlen / hi)), int(wlen / lo) + 1):
            ids = self.ids_by_len.get(L)
            if not ids:
                continue
            m = max(wlen, L)
            budget = cfg.max_distance * m          # in phone_distance numerator units
            if cfg.use_rapidfuzz and _rf_process is not None and wdual:
                # stage 1: uniform Levenshtein (bit-parallel) x .25 is a looser bound; stage 2: weighted bound
                cut = int(budget * 100 + 1e-6)
                plist = self.pstr_by_len[L]
                for _, _, j in _rf_process.extract(wdual, plist, scorer=_rf_lev.distance,
                                                   score_cutoff=int(budget / 0.25 + 1e-6), limit=None):
                    sc = _rf_lev.distance(wdual, plist[j], weights=(25, 25, 30), score_cutoff=cut)
                    if sc <= cut:
                        scored.append((sc / 100.0 / m, ids[j]))
                continue
            if wcnt is None:
                wcnt = _counts(wcls)
            cls_list, cnt_list = self.cls_by_len[L], self.cnt_by_len[L]
            for j, k in enumerate(ids):
                # each indel moves one count (>= .5), each cross-class substitution two (>= .6): cost >= .3 * L1
                if 0.3 * sum(abs(x - y) for x, y in zip(wcnt, cnt_list[j])) > budget + 1e-9:
                    continue
                c = _class_cost(wcls, cls_list[j], budget)
                if c <= budget + 1e-9:
                    scored.append((c / m, k))
        scored.sort()
        if cfg.prefilter_top_k > 0:
            scored = scored[:cfg.prefilter_top_k]
        return [k for _, k in scored]


def _counts(cs: str) -> tuple[int, ...]:
    c = [0] * 11
    for ch in cs:
        c[min(ord(ch) - 0x41, 10)] += 1
    return tuple(c)


def _class_cost(a: str, b: str, budget: float) -> float:
    """Weighted class-level edit distance (in-class 0, cross .6, indel .5), early exit above budget."""
    prev = [0.5 * j for j in range(len(b) + 1)]
    for i, ca in enumerate(a, 1):
        cur = [0.5 * i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j - 1] + (0.0 if ca == cb else 0.6), prev[j] + 0.5, cur[j - 1] + 0.5))
        if min(cur) > budget + 1e-9:
            return float("inf")
        prev = cur
    return prev[-1]


def _index(lex: Lexicon, cfg: MatchConfig) -> _Index:
    key = ("idx", cfg.min_phones)
    idx = lex._index_cache.get(key)
    if idx is None:
        idx = _Index(lex, cfg)
        lex._index_cache[key] = idx
    return idx


# ------------------------------------------------------------------------------------------- helpers


def _norm_with_map(text: str) -> tuple[str, list[int]]:
    out, src = [], []
    for i, ch in enumerate(text):
        for c in norm_key(ch):
            out.append(c)
            src.append(i)
    return "".join(out), src


def _alias_hits(text: str, idx: _Index, cfg: MatchConfig) -> list[Candidate]:
    if not idx.aliases:
        return []
    ntext, src = _norm_with_map(text)
    hits = []
    for k, e, a in idx.aliases:
        if len(k) < cfg.min_alias_chars or a.confidence < cfg.min_alias_confidence:
            continue
        start = ntext.find(k)
        while start >= 0:
            s, t = src[start], src[start + len(k) - 1] + 1
            hits.append(Candidate((s, t), text[s:t], e, 0.0, "alias", alias=a))
            start = ntext.find(k, start + 1)
    hits.sort(key=lambda c: (-c.alias.confidence, -c.alias.count))
    return hits


def _is_common_ja(units: list[R.Unit]) -> bool:
    content = [u for u in units if not u.pos or u.pos[0] not in _EDGE_POS]
    if not content:
        return True
    # units without a POS (Hangul, Latin, unread) are not dictionary words: the window is not common
    return all(u.pos and not u.oov and u.pos[1] != "固有名詞" for u in content)


def _is_common_zh(surface: str, cfg: MatchConfig) -> bool:
    if len(surface) <= 1:
        return True
    jb = R._jieba()
    if isinstance(jb, Exception):
        return False
    if jb.dt.FREQ.get(surface, 0) < cfg.zh_common_min_freq:
        return False
    import jieba.posseg as ps  # type: ignore
    flags = {p.flag for p in ps.cut(surface)}
    return not (flags & _ZH_NAME_FLAGS)


# ------------------------------------------------------------------------------------------- main entry


def find_candidates(text: str, lexicon: Lexicon | Sequence[Lexicon], max_candidates: int = 3, *,
                    cfg: MatchConfig | None = None, lang: str | None = None,
                    stats: dict | None = None) -> list[Candidate]:
    """Candidates for misheard terms in `text`, best first, at most `max_candidates`.

    `lexicon` is one Lexicon or a sequence of layers (e.g. domain, persona, user, session): every layer keeps its
    own cached index, and a writing of any layer counts as "already a word" for all of them. On equal distance
    the earlier layer wins. Alias hits come first (distance 0). Phonetic candidates are the best window per entry,
    filtered by `max_distance` and then kept if within `rel_factor` x the best distance or below `abs_accept`.
    Overlapping windows for the same entry collapse to the best; an entry already written correctly in the text
    (surface or variant) is not proposed. `stats` (optional dict) receives timing and counters."""
    cfg = cfg or MatchConfig()
    t0 = time.perf_counter()
    layers = [lexicon] if isinstance(lexicon, Lexicon) else [x for x in lexicon if x is not None]
    layers = [x for x in layers if len(x)]
    if not text or not layers:
        if stats is not None:
            stats.update(ms=(time.perf_counter() - t0) * 1000, windows=0, dp=0, lexicon=0)
        return []
    idxs = [_index(x, cfg) for x in layers]
    writing_keys: set[str] = set().union(*(i.writing_keys for i in idxs))
    ntext = norm_key(text)
    _present: dict[str, bool] = {}

    def present(e: Entry, idx: _Index) -> bool:
        v = _present.get(e.key)
        if v is None:
            ws = idx.writings.get(e.key) or [norm_key(w) for w in e.all_writings()]
            v = _present[e.key] = any(w and w in ntext for w in ws)
        return v

    protect = {norm_key(p) for p in cfg.protect}

    out: list[Candidate] = []
    for idx in idxs:
        for c in _alias_hits(text, idx, cfg):
            if present(c.entry, idx) or norm_key(c.heard) in protect:
                continue
            if all(o.entry.key != c.entry.key for o in out):
                out.append(c)

    lang = lang or R.detect_lang(text)
    langs = [lang]
    if cfg.try_both_for_han and lang == "zh":
        langs.append("ja")
    best: dict[str, Candidate] = {}
    n_windows = n_dp = 0
    for L in langs:
        units = [u for u in R.segment(text, L) if u.phones]
        for i in range(len(units)):
            for j in range(i + 1, min(len(units), i + cfg.max_window_units) + 1):
                win = units[i:j]
                if L == "ja" and cfg.edge_particles and (
                        (win[0].pos and win[0].pos[0] in _EDGE_POS) or (win[-1].pos and win[-1].pos[0] in _EDGE_POS
                                                                         and win[-1].pos[0] != "接尾辞")):
                    continue
                if L == "zh" and cfg.edge_particles and (win[0].surface in _ZH_EDGE or win[-1].surface in _ZH_EDGE):
                    continue
                ph = []
                for u in win:
                    ph.extend(u.phones)
                ph = tuple(R.normalize_phones(ph))
                if len(ph) < cfg.min_phones:
                    continue
                s, t = win[0].start, win[-1].end
                surf = text[s:t]
                nk = norm_key(surf)
                if nk in writing_keys or nk in protect:
                    continue
                n_windows += 1
                common = None
                cls, dual = R.class_string(ph), R.dual_string(ph)
                for idx in idxs:
                    for k in idx.shortlist(cls, len(ph), cfg, dual):
                        e, rlang, rph, _ = idx.items[k]
                        if cfg.same_lang_readings and rlang not in (L, "en"):
                            continue      # 仙台 heard in Japanese must not match 千代's Chinese reading
                        if present(e, idx):
                            continue
                        n_dp += 1
                        d = R.phone_distance(ph, rph)
                        if d > cfg.max_distance:
                            continue
                        if common is None:
                            common = _is_common_ja(win) if L == "ja" else (_is_common_zh(surf, cfg) if L == "zh"
                                                                           else False)
                        if common:
                            if cfg.common_word_policy == "skip":
                                continue
                            if cfg.common_word_policy == "strict" and d > cfg.common_max_distance:
                                continue
                        prev = best.get(e.key)
                        if prev is None or d < prev.distance or (d == prev.distance and (t - s) > (prev.span[1] -
                                                                                                 prev.span[0])):
                            best[e.key] = Candidate((s, t), surf, e, d, "phonetic", reading_lang=rlang,
                                                    common_word=bool(common))
    phon = sorted(best.values(), key=lambda c: (c.distance, -(c.span[1] - c.span[0])))
    if phon:
        b = phon[0].distance
        phon = [c for c in phon if c.distance <= b * cfg.rel_factor or c.distance < cfg.abs_accept]
    for c in phon:
        if len(out) >= max_candidates:
            break
        if all(o.entry.key != c.entry.key for o in out):
            out.append(c)
    if stats is not None:
        stats.update(ms=(time.perf_counter() - t0) * 1000, windows=n_windows, dp=n_dp,
                     lexicon=sum(len(x) for x in layers))
    return out[:max_candidates]
