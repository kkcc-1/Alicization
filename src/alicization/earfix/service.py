"""The recovery service behind the earfix worker: lexicon layers, `fix` and `learn`.

Layers searched for one turn, in precedence order: persona (built from the persona card at start), user (JSON per
user id under `user_dir`), session (in memory), domain (data files). A user's view never contains another user's
or another session's words: the user layer is picked by the (sanitised) user id of the request, the session
layer by its session id.

fix:   transcript -> phonetic retrieval -> local judge (persona line, her previous line, recent turns, where each
       candidate comes from) -> p >= rewrite_min_prob: rewrite; note_min_prob <= p < rewrite_min_prob: a note for
       the brain, text unchanged; else nothing.
learn: recent turns -> curate.extract_terms (local model) -> correct terms into the user layer (terms seen only in
       lookup results into the session layer, when enabled); alias pairs only when `learn.aliases` is on.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import choose as CH
from . import curate as CU
from . import judge as JG
from . import reading as R
from .lexicon import Lexicon, from_persona, norm_key, persona_line
from .match import Candidate, MatchConfig, _is_common_ja, _is_common_zh, find_candidates
from .note import render_note, surface_for

log = logging.getLogger("earfix")

_UID_BAD = re.compile(r"[^A-Za-z0-9_.-]+")

LAYER_NOTES = {"user": "このユーザーが以前の会話で話した言葉", "session": "この会話で出てきた言葉（調べた結果など）"}
DOMAIN_NOTES = {"work_or_character": "アニメ・ゲームの作品名やキャラクター名", "work": "作品名", "character": "キャラクター名",
                "term": "アニメ・ゲームの用語", "jargon": "アニメ・ゲームの用語"}


_NEG_RX = re.compile(r"(?:不是|并不是)(?P<a>[^，,、。！？\s]{1,12}?)(?=[，,、\s]*(?:而)?是|[，,、。]|$)|"
                     r"(?P<b>[^、。，,！？\s]{1,12}?)(?:じゃなくて|じゃなく|ではなくて|ではなく)")


def _shared(heard: str, entry: Any) -> int:
    """Characters (simplified, kanji / hanzi only) the heard window shares with any writing of the entry."""
    h = {R.to_simplified(c) for c in heard if R.char_script(c) == "han"}
    return max((len(h & {R.to_simplified(c) for c in w if R.char_script(c) == "han"}) for w in entry.all_writings()),
               default=0)


def negated_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of A in 「不是A」 / 「AじゃなくてB」 (protect_negated)."""
    out = []
    for m in _NEG_RX.finditer(text or ""):
        g = "a" if m.group("a") else "b"
        if m.group(g):
            out.append((m.start(g), m.end(g)))
    return out


def safe_user_id(uid: Any) -> str:
    s = _UID_BAD.sub("_", str(uid or "")).strip("._")[:64]
    return s or "default"


@dataclass
class LearnConfig:
    enabled: bool = True
    aliases: bool = False                 # also record mishearing pairs (default off: precision .50-.64 on Q)
    lookups_to_session: bool = True       # terms seen only in lookup results -> session layer
    max_turns: int = 8
    min_confidence: float = 0.7           # alias pairs only
    skip_close_to_existing: bool = True   # a new term that reads like a known one is likely the misheard form
    endpoint: dict = field(default_factory=dict)   # curate endpoint (default: the chooser's)


@dataclass
class ServiceConfig:
    # relative paths (persona_dirs, domain_files, user_dir) are resolved against base_dir; "" = the repository
    # root this package was loaded from (so configs/personas and configs/earfix/... work from any cwd)
    base_dir: str = ""
    persona_dirs: list[str] = field(default_factory=list)
    domain_files: list[str] = field(default_factory=list)
    user_dir: str = ""                     # "" = user layers in memory only
    # Defaults = configs/earfix/params-v3.json (the evaluation's final params, PLAN revision 3): retrieval
    # {min_phones 5, max_distance .25}; judge without context, rewrite only, p >= .5 and above option 0.
    match: dict = field(default_factory=lambda: {"min_phones": 5, "max_distance": 0.25})
    # per sentence language overrides, optionally per layer (persona / user / session / domain), e.g.
    # {"zh": {"max_distance": .15, "layers": {"domain": {"max_distance": .1}}}}: with "layers", each layer is
    # searched with its own config and the results merged (alias hits first, then distance; 3 distinct entries)
    match_lang: dict = field(default_factory=dict)
    chooser: dict = field(default_factory=dict)
    rewrite_min_prob: float = 0.5
    note_min_prob: float | None = None     # None = no note band (rewrite only)
    judge_context: bool = False            # persona line, her previous line, recent turns, candidate sources
    context_persona_line: str = ""         # judge_context: overrides the line built from the persona card
    context_prev_default: str = ""         # judge_context: her "previous line" when she has not spoken yet
    max_candidates: int = 3
    context_turns: int = 4
    judge_timeout_s: float = 0.5           # upper bound; the request's deadline cuts it shorter
    sessions_max: int = 64
    learn: LearnConfig = field(default_factory=LearnConfig)
    persona_judge: dict = field(default_factory=dict)   # judge.PersonaJudgeConfig (mode off | switch | union)
    warm_judge: bool = True
    # controller.repair (internal architecture). gazetteer_files: real place names (configs/earfix/gazetteer-jp.json),
    # searched as their own layer with gazetteer_match (near-exact readings only); [] = no such layer (as before).
    gazetteer_files: list[str] = field(default_factory=list)
    gazetteer_match: dict = field(default_factory=lambda: {"max_distance": 0.1, "min_phones": 6, "abs_accept": 0.1,
                                                           "rel_factor": 1.0, "max_window_units": 4,
                                                           "common_word_policy": "skip"})
    # a gazetteer candidate must share at least this many characters with the heard window (区域所 / 区役所,
    # 高伟山 / 高尾山; not 今天 / 津田, which only read alike)
    gazetteer_min_shared: int = 1
    # in fix: windows that read the same as two or more gazetteer entries of different writing (zh 武藏小山 =
    # 武蔵小山 / 武蔵小杉) are returned as ``ambiguous`` with ways to tell them apart (the controller may ask first)
    ambiguous: bool = False
    # user corrections (op learn_correction): a later transcript that reads exactly like a corrected word is rewritten
    # without the judge (in the session that learned it)
    corrected_direct: bool = True
    # controller.repair: in 「不是A，是B」 / 「AじゃなくてB」 the A is the word as misheard, said on purpose; rewriting it
    # (「不是爱丽思」 -> 「不是爱丽丝」) reverses the sentence. False = as before.
    protect_negated: bool = False
    # Write-back and comparison in the sentence's own language (V18 issue: Chinese writings of domain terms written
    # into Japanese sentences, 「宝钟玛琳」「特拉法尔加·罗」): a window read as ja is compared with ja readings only
    # (zh with zh), and a Japanese sentence gets the entry's Japanese writing, never its Chinese variant. False = as before.
    lang_strict: bool = False

    @classmethod
    def from_mapping(cls, m: dict | None) -> ServiceConfig:
        m = dict(m or {})
        lm = m.pop("learn", None)
        unknown = set(m) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown earfix service keys: {sorted(unknown)}")
        c = cls(**m)
        if lm is not None:
            unknown = set(lm) - set(LearnConfig.__dataclass_fields__)
            if unknown:
                raise ValueError(f"unknown earfix learn keys: {sorted(unknown)}")
            c.learn = LearnConfig(**lm)
        if c.note_min_prob is not None and c.note_min_prob > c.rewrite_min_prob:
            raise ValueError("note_min_prob must not exceed rewrite_min_prob")
        MatchConfig.from_mapping(c.match)   # validate early
        for lang, over in (c.match_lang or {}).items():
            over = dict(over or {})
            layers = over.pop("layers", None) or {}
            MatchConfig.from_mapping({**c.match, **over})
            for name, lo in layers.items():
                if name not in LAYERS:
                    raise ValueError(f"match_lang.{lang}.layers: unknown layer {name!r}")
                MatchConfig.from_mapping({**c.match, **over, **(lo or {})})
        JG.PersonaJudgeConfig.from_mapping(c.persona_judge)
        MatchConfig.from_mapping({**c.match, **(c.gazetteer_match or {})})
        return c

    @classmethod
    def from_params_file(cls, path: str, **overrides: Any) -> "ServiceConfig":
        """The defaults of an earfix-final-params/v1 file (experiments/.../final/earfix-params.json): retrieval
        (ja / default and the Chinese per-layer tightening), the no-context rewrite threshold, the domain lexicon,
        and the context judge (as persona_judge, mode off). ``overrides`` are ServiceConfig keys on top."""
        import json
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if not str(d.get("schema", "")).startswith("earfix-final-params/v"):
            raise ValueError(f"{path}: not an earfix-final-params file")
        dflt = d.get("defaults") or {}
        m = dflt.get("match") or {}
        out: dict[str, Any] = {"match": dict(m.get("ja_and_default") or d.get("match") or {})}
        zh = m.get("zh") or {}
        if zh:
            pu = dict(zh.get("persona_and_user_layers") or {})
            dom = dict(zh.get("domain_L1") or {})
            out["match_lang"] = {"zh": {**pu, "layers": {"domain": dom}}} if dom else {"zh": pu}
        if "rewrite_threshold" in dflt:
            out["rewrite_min_prob"] = float(dflt["rewrite_threshold"])
        if dflt.get("note") is False:
            out["note_min_prob"] = None
        dom_file = (d.get("lexicon") or {}).get("domain_L1c")
        if dom_file:
            out["domain_files"] = [dom_file]
        p3 = (d.get("judges") or {}).get("context_p3") or {}
        if p3:
            out["persona_judge"] = {"mode": "off", "system": p3.get("system", JG.P3_SYSTEM),
                                    "persona_line": p3.get("persona_line", JG.P3_PERSONA_LINE),
                                    "prev_default": p3.get("previous_line_when_none", JG.P3_PREV_DEFAULT),
                                    "source_notes": p3.get("source_notes") or {},
                                    "rewrite_min_prob": float((p3.get("rewrite_only") or {}).get("hi", 0.8))}
        pj = d.get("persona_judge") or {}          # v3: the product's choice among N (off) / S (switch) / U (union)
        if pj.get("default") in ("N", "S", "U") and "persona_judge" in out:
            mode = {"N": "off", "S": "switch", "U": "union"}[pj["default"]]
            spec = (pj.get("modes") or {}).get(pj["default"]) or {}
            out["persona_judge"]["mode"] = mode
            if "context_threshold" in spec:
                out["persona_judge"]["rewrite_min_prob"] = float(spec["context_threshold"])
            if "no_context_threshold" in spec:
                out["rewrite_min_prob"] = float(spec["no_context_threshold"])
        out.update(overrides)
        return cls.from_mapping(out)


LAYERS = ("persona", "user", "session", "domain", "gazetteer")
REPO_ROOT = Path(__file__).resolve().parents[3]


def resolve_path(p: str, base_dir: str = "") -> Path:
    q = Path(p)
    return q if q.is_absolute() else Path(base_dir or REPO_ROOT) / q


def reading_for(cand: Candidate, write: str, lang: str) -> str:
    """The reading shown to the context judge: the stored one for the sentence language, else (zh) the pinyin of
    the writing, else the entry's own-language reading (as the evaluation's cand_dict)."""
    e = cand.entry
    rs = e.readings.get(lang)
    if rs:
        return rs[0]
    if lang == "zh" and any(R.char_script(ch) == "han" for ch in write):
        pp = R._pypinyin()
        if not isinstance(pp, Exception):
            return " ".join(pp.lazy_pinyin(R.to_simplified(write), style=pp.Style.TONE3, neutral_tone_with_five=True))
    return (e.readings.get(e.lang) or [""])[0]


def writing_for(cand: Candidate, lang: str, strict: bool = False) -> str:
    """The entry's writing to put into a sentence in `lang`: among the writings whose script fits, the one that
    reads closest to what was heard (爱丽思 -> 爱丽丝, not full title); for zh a writing already in simplified form wins a
    tie, for ja the surface."""
    e = cand.entry
    ws = e.all_writings()
    if lang == "zh":
        fit = [w for w in ws if any(R.char_script(c) == "han" for c in w) and not any(R.char_script(c) == "kana"
                                                                                      for c in w)]
    else:
        fit = [w for w in ws if any(R.char_script(c) in ("kana", "han") for c in w)]
        if strict and e.lang == "ja":
            # lang_strict: a Chinese variant of a Japanese entry (宝钟玛琳 of 宝鐘マリン) is never written into Japanese
            fit = [w for w in fit if w == e.surface or any(R.char_script(c) == "kana" for c in w)
                   or R.to_simplified(w) != w] or [e.surface]
    if not fit:
        return surface_for(e, lang)
    heard = tuple(R.to_phones(cand.heard, lang))

    def key(w: str):
        d = R.phone_distance(heard, tuple(R.to_phones(R.to_simplified(w) if lang == "zh" else w, lang)))
        pref = (R.to_simplified(w) != w) if lang == "zh" else (w != e.surface)
        return (round(d, 6), pref, len(w))
    best = min(fit, key=key)
    if lang == "zh" and R.to_simplified(best) != best and not any(R.to_simplified(w) == w for w in fit if w != best):
        return R.to_simplified(best)          # traditional kanji in a Chinese sentence -> simplified
    return best


class EarfixService:
    def __init__(self, cfg: ServiceConfig, *, chooser: Any = None, curate_transport: Any = None):
        self.cfg = cfg
        self.mcfg = MatchConfig.from_mapping({**cfg.match, **({"same_lang_readings": True} if cfg.lang_strict else {})})
        self.mcfg_lang: dict[str, MatchConfig] = {}
        self.mcfg_layer: dict[tuple[str, str], MatchConfig] = {}
        for lang, over in (cfg.match_lang or {}).items():
            over = dict(over or {})
            layers = over.pop("layers", None) or {}
            self.mcfg_lang[lang] = MatchConfig.from_mapping({**cfg.match, **over, **self._strict()})
            if layers:
                for name in LAYERS:
                    self.mcfg_layer[(lang, name)] = MatchConfig.from_mapping({**cfg.match, **over,
                                                                              **(layers.get(name) or {}),
                                                                              **self._strict()})
        self.mcfg_gaz = MatchConfig.from_mapping({**cfg.match, **(cfg.gazetteer_match or {}), **self._strict()})
        self.pjcfg = JG.PersonaJudgeConfig.from_mapping(cfg.persona_judge)
        ccfg = CH.ChooserConfig.from_mapping(cfg.chooser)
        ccfg.min_prob = cfg.rewrite_min_prob
        ccfg.context_turns = cfg.context_turns
        self.chooser = chooser or CH.LocalChooser(ccfg)
        ep = cfg.learn.endpoint or {**(cfg.chooser.get("endpoint") or {})}
        cucfg = CU.CurateConfig.from_mapping({"endpoint": {**ep, "timeout_s": max(10.0, float(ep.get("timeout_s", 0)))}}
                                             if ep else None)
        cucfg.min_confidence = cfg.learn.min_confidence
        self.curate_cfg = cucfg
        self._curate_transport = curate_transport
        self.personas: dict[str, tuple[Lexicon, str]] = {}
        self.persona_names: dict[str, str] = {}
        self.domain: Lexicon = Lexicon(name="domain")
        self.gazetteer: Lexicon | None = None
        self._views: dict = {}
        self.users: dict[str, Lexicon] = {}
        self.sessions: OrderedDict[str, Lexicon] = OrderedDict()
        self._learn_lock = asyncio.Lock()
        self._http = None
        self.stats = {"fix": 0, "candidates": 0, "rewrite": 0, "note": 0, "learn": 0, "errors": 0}

    def _strict(self) -> dict:
        return {"same_lang_readings": True} if self.cfg.lang_strict else {}

    # ------------------------------------------------------------------ layers
    def load(self) -> dict:
        t = time.perf_counter()
        personas: dict[str, tuple[Lexicon, str]] = {}
        for d in self.cfg.persona_dirs:
            p = resolve_path(d, self.cfg.base_dir)
            if not p.is_dir():
                log.warning("persona dir %s missing", d)
                continue
            for f in sorted(p.glob("*.yaml")):
                try:
                    import yaml  # type: ignore
                    card = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
                    pid = (card.get("meta") or {}).get("id") or f.stem
                    personas[pid] = (from_persona(card), persona_line(card))
                    self.persona_names[pid] = str((card.get("identity") or {}).get("name") or pid)
                except Exception as e:  # noqa: BLE001
                    log.warning("persona %s: %s", f, e)
        layers = []
        for f in self.cfg.domain_files:
            f = resolve_path(f, self.cfg.base_dir)
            if not f.exists():
                log.warning("domain lexicon %s missing (skipped)", f)
                continue
            lx = Lexicon.load(f)
            for e in lx:
                if not e.note:
                    e.note = DOMAIN_NOTES.get(e.category, "")
            layers.append(lx)
        gaz = []
        for f in self.cfg.gazetteer_files:
            f = resolve_path(f, self.cfg.base_dir)
            if not f.exists():
                log.warning("gazetteer %s missing (skipped)", f)
                continue
            gaz.append(Lexicon.load(f))
        self.gazetteer = (Lexicon.merged(gaz, name="gazetteer") if len(gaz) > 1 else gaz[0]) if gaz else None
        self._views.clear()
        self.personas = personas
        self.domain = Lexicon.merged(layers, name="domain") if len(layers) > 1 else (layers[0] if layers else
                                                                                       Lexicon(name="domain"))
        self.users.clear()
        return {"personas": {k: len(v[0]) for k, v in personas.items()}, "domain": len(self.domain),
                "gazetteer": len(self.gazetteer) if self.gazetteer is not None else 0,
                "ms": (time.perf_counter() - t) * 1000}

    def user_layer(self, uid: Any) -> Lexicon:
        u = safe_user_id(uid)
        lx = self.users.get(u)
        if lx is None:
            lx = Lexicon.load(self._user_path(u)) if self.cfg.user_dir else Lexicon(name=u)
            lx.name = u
            self.users[u] = lx
        return lx

    def _user_path(self, u: str) -> Path:
        return resolve_path(self.cfg.user_dir, self.cfg.base_dir) / f"{u}.json"

    def save_user(self, uid: Any) -> None:
        u = safe_user_id(uid)
        if self.cfg.user_dir and u in self.users:
            self.users[u].save(self._user_path(u))

    def session_layer(self, sid: Any, create: bool = True) -> Lexicon | None:
        if not sid:
            return None
        s = str(sid)
        lx = self.sessions.get(s)
        if lx is None and create:
            lx = self.sessions[s] = Lexicon(name=f"session:{s}")
            while len(self.sessions) > self.cfg.sessions_max:
                self.sessions.popitem(last=False)
        if lx is not None:
            self.sessions.move_to_end(s)
        return lx

    def named_layers(self, persona: str | None, user: Any, session: Any) -> list[tuple[str, Lexicon]]:
        out = []
        if persona and persona in self.personas:
            out.append(("persona", self.personas[persona][0]))
        out.append(("user", self.user_layer(user)))
        sl = self.session_layer(session, create=False)
        if sl is not None:
            out.append(("session", sl))
        out.append(("domain", self.domain))
        if self.gazetteer is not None:
            out.append(("gazetteer", self.gazetteer))
        return out

    def layers(self, persona: str | None, user: Any, session: Any) -> list[Lexicon]:
        return [lx for _, lx in self.named_layers(persona, user, session)]

    def candidates(self, text: str, named: list[tuple[str, Lexicon]], lang: str | None,
                   stats: dict | None = None) -> tuple[list[Candidate], list[str]]:
        """Retrieval for one transcript -> (candidates, the layer each came from). ``lang`` = the request's
        language hint; the sentence language picks match_lang (and its per-layer configs, if any)."""
        wl = lang or R.detect_lang(text)
        n = self.cfg.max_candidates
        gz = [(name, lx) for name, lx in named if name == "gazetteer"]
        if gz:
            # the gazetteer layer: near-exact readings only (gazetteer_match), merged after the other layers' hits
            rest = [(name, lx) for name, lx in named if name != "gazetteer"]
            cands, layer_of = self.candidates(text, rest, lang, stats) if rest else ([], [])
            g = self.gazetteer_candidates(text, lang or wl, n)
            have = {c.entry.key for c in cands}
            g = [c for c in g if c.entry.key not in have]
            merged = sorted(list(zip(cands, layer_of)) + [(c, "gazetteer") for c in g],
                            key=lambda x: (x[0].kind != "alias", x[0].distance))[:n]
            return [c for c, _ in merged], [ly for _, ly in merged]
        if any((wl, name) in self.mcfg_layer for name, _ in named):
            found: list[Candidate] = []
            for name, lx in named:
                found += find_candidates(text, lx, n, cfg=self.mcfg_layer.get((wl, name), self.mcfg), lang=lang)
            found.sort(key=lambda c: (c.kind != "alias", c.distance))
            cands, seen = [], set()
            for c in found:
                if c.entry.key not in seen:
                    seen.add(c.entry.key)
                    cands.append(c)
            cands = cands[:n]
        else:
            cands = find_candidates(text, [lx for _, lx in named], n, cfg=self.mcfg_lang.get(wl, self.mcfg),
                                    lang=lang, stats=stats)
        layer_of = [next((name for name, lx in named if lx.get(c.entry.surface) is c.entry), "domain") for c in cands]
        return cands, layer_of

    def gazetteer_candidates(self, text: str, lang: str, n: int = 3) -> list[Candidate]:
        """Gazetteer retrieval: windows of the sentence (<= max_window_units units, >= min_phones phones, not a
        common word) against the entries that share a character with the window (gazetteer_min_shared), by reading
        in the sentence's language only. A character index keeps this to a few milliseconds over ~9k names."""
        from .match import _is_common_ja, _is_common_zh
        view = self._static_view("gazetteer", self.gazetteer)
        cfg = self.mcfg_gaz
        best: dict[str, Candidate] = {}
        units = [u for u in R.segment(text, lang) if u.phones]
        for i in range(len(units)):
            for j in range(i + 1, min(len(units), i + cfg.max_window_units) + 1):
                win = units[i:j]
                if lang == "ja" and ((win[0].pos and win[0].pos[0] in ("助詞", "助動詞"))
                                     or (win[-1].pos and win[-1].pos[0] in ("助詞", "助動詞"))):
                    continue
                s0, t0 = win[0].start, win[-1].end
                surf = text[s0:t0]
                hans = {R.to_simplified(c) for c in surf if R.char_script(c) == "han"}
                if len(hans) < max(1, self.cfg.gazetteer_min_shared) or R.to_simplified(surf) in view.writings:
                    continue          # 东京 is itself a place: never "corrected" into 東金
                ph = tuple(R.normalize_phones([p for u in win for p in u.phones]))
                if len(ph) < cfg.min_phones:
                    continue
                if _is_common_ja(win) if lang == "ja" else _is_common_zh(surf, cfg):
                    continue
                need = max(self.cfg.gazetteer_min_shared, 1 if len(hans) <= 2 else 2)
                count: dict[int, int] = {}
                for c in hans:
                    for k in view.by_char.get(c, ()):
                        count[k] = count.get(k, 0) + 1
                for k, m in count.items():
                    if m < need:
                        continue
                    p = view.places[k]
                    rph = p.ja if lang == "ja" else p.zh
                    if p.entry is None or not rph or abs(len(rph) - len(ph)) > 2:
                        continue
                    if R.to_simplified(p.write(lang)) == R.to_simplified(surf):
                        continue
                    d = R.phone_distance(ph, tuple(R.normalize_phones(list(rph))))
                    if d > cfg.max_distance:
                        continue
                    prev = best.get(p.entry.key)
                    if prev is None or d < prev.distance:
                        best[p.entry.key] = Candidate((s0, t0), surf, p.entry, d, "phonetic", reading_lang=lang)
        return sorted(best.values(), key=lambda c: (c.distance, -(c.span[1] - c.span[0])))[:n]

    # ------------------------------------------------------------------ warm-up
    async def warmup(self) -> dict:
        t = time.perf_counter()
        st = R.warmup()
        for pid in list(self.personas) or [None]:
            find_candidates("林华今天在干嘛", self.layers(pid, "default", None), cfg=self.mcfg_lang.get("zh", self.mcfg))
            find_candidates("十二秒って何？", self.layers(pid, "default", None), cfg=self.mcfg_lang.get("ja", self.mcfg))
        out = {"libraries": st, "match_ms": (time.perf_counter() - t) * 1000}
        if self.gazetteer is not None or self.cfg.ambiguous:
            # controller.repair: the resolver's tables (reverse pinyin, jieba words by character, gazetteer views)
            t3 = time.perf_counter()
            self.repair({"request": "帮我查一下五藏小山的区域所几点开门", "text": "杉树的杉", "lang": "zh"})
            self.repair({"request": "武蔵小山の区役所を調べて", "text": "小山じゃなくて杉の木の杉", "lang": "ja"})
            if self.gazetteer is not None:
                from alicization.repair.hint import _zh_words_by_char
                _zh_words_by_char()
                self.ambiguous("帮我查一下武藏小山的区役所几点开门", "zh")
            out["repair_ms"] = (time.perf_counter() - t3) * 1000
        if self.cfg.warm_judge and isinstance(self.chooser, CH.LocalChooser):
            t2 = time.perf_counter()
            lx = Lexicon()
            lx.add("アリス", reading="ありす")
            cands = find_candidates("ありすは今日どう", lx, cfg=MatchConfig())
            ch = await self.chooser.achoose("ありすは今日どう", [], cands, self._client())
            out["judge_ms"] = (time.perf_counter() - t2) * 1000
            out["judge_error"] = ch[0].error if ch else "no candidates"
        return out

    def _client(self):
        if self._http is None:
            import httpx
            from alicization.net_utils import httpx_trust_env
            ep = getattr(getattr(self.chooser, "cfg", None), "endpoint", None)
            url = ep.url() if ep is not None and callable(getattr(ep, "url", None)) else (
                (self.cfg.chooser.get("endpoint") or {}).get("base_url") if isinstance(self.cfg.chooser, dict) else None
)
            self._http = httpx.AsyncClient(timeout=self.cfg.judge_timeout_s, trust_env=httpx_trust_env(url))
        return self._http

    # ------------------------------------------------------------------ fix
    async def fix(self, req: dict) -> dict:
        """One transcript -> {text, note, action, candidates, probs, probs_persona?, judge, chosen?, error, timing}.
        ``action``: none (no candidate) | keep (judged: no change) | rewrite | note | timeout | error (the judge
        timed out / failed: no change)."""
        t0 = time.perf_counter()
        text = str(req.get("text") or "")
        deadline_ms = float(req.get("deadline_ms") or 0)   # budget from the request's start (0 = none)
        lang = req.get("lang") if req.get("lang") in ("ja", "zh") else None
        self.stats["fix"] += 1
        res: dict[str, Any] = {"text": text, "note": "", "action": "none", "candidates": [], "probs": {},
                               "error": "", "timing": {}}
        if not text.strip():
            res["timing"] = {"total_ms": 0.0}
            return res
        amb = []
        if self.cfg.ambiguous and self.gazetteer is not None:
            amb = self.ambiguous(text, lang or R.detect_lang(text))
            if amb:
                res["ambiguous"] = amb
        direct = self.direct_rewrite(text, lang or R.detect_lang(text), req.get("session"), req.get("user"))
        if direct is not None:
            # a word the user corrected in this session (or before): rewritten without the judge
            res.update(text=direct[0], action="rewrite", candidates=[direct[1]], chosen=1, chosen_by="corrected")
            self.stats["rewrite"] += 1
            res["timing"] = {"total_ms": (time.perf_counter() - t0) * 1000}
            return res
        named = self.named_layers(req.get("persona"), req.get("user"), req.get("session"))
        cands, layer_of = self.candidates(text, named, lang)
        if amb and cands:
            # a name that reads like two real places is not rewritten into either (a coin flip): she asks instead
            spans = [tuple(a["span"]) for a in amb]
            keep = [k for k, c in enumerate(cands) if not any(c.span[0] < b and a < c.span[1] for a, b in spans)]
            cands, layer_of = [cands[k] for k in keep], [layer_of[k] for k in keep]
        if self.cfg.protect_negated and cands:
            spans = negated_spans(text)
            if spans:
                keep = [k for k, c in enumerate(cands) if not any(c.span[0] < b and a < c.span[1] for a, b in spans)]
                if len(keep) < len(cands):
                    res["protected"] = [cands[k].heard for k in range(len(cands)) if k not in keep]
                cands, layer_of = [cands[k] for k in keep], [layer_of[k] for k in keep]
        t_match = time.perf_counter()
        res["timing"]["match_ms"] = (t_match - t0) * 1000
        wl = lang or R.detect_lang(text)
        res["candidates"] = [{**c.to_dict(), "write": writing_for(c, wl, self.cfg.lang_strict), "layer": ly, "note": c.entry.note}
                             for c, ly in zip(cands, layer_of)]
        if not cands:
            res["timing"]["total_ms"] = res["timing"]["match_ms"]
            return res
        self.stats["candidates"] += 1
        timeout = self.cfg.judge_timeout_s
        if deadline_ms > 0:
            timeout = min(timeout, max(0.0, deadline_ms / 1000.0 - (t_match - t0)))
        d = await self.decide(text, cands, layer_of=layer_of, persona=req.get("persona"),
                              prev=str(req.get("prev") or ""), context=req.get("context") or [], lang=wl,
                              timeout_s=timeout)
        res.update({k: v for k, v in d.items() if k != "timing"})
        res["timing"].update(d["timing"])
        res["timing"]["total_ms"] = (time.perf_counter() - t0) * 1000
        return res

    async def _default_judge(self, text, cands, *, persona, prev, context, lang, timeout_s) -> tuple[dict, str, float]:
        t = time.perf_counter()
        if self.cfg.judge_context:
            pline = self.cfg.context_persona_line or (self.personas[persona][1] if persona in self.personas else "")
            prev = prev or self.cfg.context_prev_default
            context = [x for x in context if isinstance(x, dict)]
        else:
            # the library's context-free prompt (the one the thresholds were tuned on)
            pline, prev, context = "", "", []
        try:
            ch = await asyncio.wait_for(self.chooser.achoose(text, context, cands, self._client(), persona=pline,
                                                             prev=prev, lang=lang), timeout=max(timeout_s, 0.001))
            c0 = ch[0] if ch else CH.Choice(None, 1.0, False, {}, "no choice")
            err = c0.error
            probs = c0.probs
        except TimeoutError:
            probs, err = {}, "judge timeout"
        return probs, err, (time.perf_counter() - t) * 1000

    async def _persona_judge(self, text, cands, layer_of, *, persona, prev, lang, timeout_s) -> tuple[dict, str, float]:
        pj = self.pjcfg
        t = time.perf_counter()
        name = self.persona_names.get(persona or "", "") or (persona or "")
        pline = pj.persona_line or (self.personas[persona][1] if persona in self.personas else "")
        writes = [writing_for(c, lang, self.cfg.lang_strict) for c in cands]
        readings = [reading_for(c, w, lang) for c, w in zip(cands, writes)]
        notes = [JG.source_note(c, ly, name, pj) for c, ly in zip(cands, layer_of)]
        msgs = JG.persona_messages(text, cands, writes=writes, readings=readings, notes=notes, persona_line=pline,
                                   prev=prev or pj.prev_default, name=name, system=pj.system)
        if not hasattr(self.chooser, "aprobs"):
            return {}, "chooser has no aprobs", 0.0
        try:
            probs, err = await asyncio.wait_for(self.chooser.aprobs(msgs, len(cands[:3]), self._client()),
                                                timeout=max(timeout_s, 0.001))
        except TimeoutError:
            probs, err = {}, "judge timeout"
        return probs, err, (time.perf_counter() - t) * 1000

    async def decide(self, text: str, cands: list[Candidate], *, layer_of: list[str] | None = None,
                     persona: str | None = None, prev: str = "", context: list | None = None,
                     lang: str | None = None, timeout_s: float | None = None) -> dict:
        """Judge given candidates (no retrieval): the default judge and, per ``persona_judge.mode``, the context
        judge for persona candidates. Returns {text, note, action, probs, probs_persona?, judge, chosen?, error,
        timing{judge_ms, judge_default_ms?, judge_persona_ms?}}. Usable without the socket (evaluation)."""
        cands = list(cands)[:3]
        lang = lang or R.detect_lang(text)
        layer_of = list(layer_of or ["domain"] * len(cands))
        timeout_s = self.cfg.judge_timeout_s if timeout_s is None else timeout_s
        mode = self.pjcfg.mode
        has_persona = "persona" in layer_of
        use_persona = mode == "union" or (mode == "switch" and has_persona)
        use_default = mode != "switch" or not has_persona
        jobs = {}
        if use_default:
            jobs["default"] = self._default_judge(text, cands, persona=persona, prev=prev, context=context or [],
                                                  lang=lang, timeout_s=timeout_s)
        if use_persona:
            jobs["persona"] = self._persona_judge(text, cands, layer_of, persona=persona, prev=prev, lang=lang,
                                                  timeout_s=timeout_s)
        outs = dict(zip(jobs, await asyncio.gather(*jobs.values())))
        out: dict[str, Any] = {"text": text, "note": "", "action": "keep", "probs": {}, "error": "",
                               "judge": "+".join(outs), "timing": {}}
        out["timing"]["judge_ms"] = max(o[2] for o in outs.values())
        picks = []
        if "default" in outs:
            probs, err, ms = outs["default"]
            out["probs"] = {k: round(v, 4) for k, v in probs.items()}
            out["timing"]["judge_default_ms"] = ms
            k, p = JG.pick(probs, len(cands), self.cfg.rewrite_min_prob)
            if k is not None:
                picks.append((p, k, "default"))
        if "persona" in outs:
            probs, err_p, ms = outs["persona"]
            out["probs_persona"] = {k: round(v, 4) for k, v in probs.items()}
            out["timing"]["judge_persona_ms"] = ms
            k, p = JG.pick(probs, len(cands), self.pjcfg.rewrite_min_prob)
            if k is not None:
                picks.append((p, k, "persona"))
        errs = [o[1] for o in outs.values() if o[1]]
        if picks:
            p, k, who = max(picks)
            cand = cands[k - 1]
            s0, t0_ = cand.span
            new = text[:s0] + writing_for(cand, lang, self.cfg.lang_strict) + text[t0_:]
            if new != text:
                out.update(text=new, action="rewrite", chosen=k, chosen_by=who)
                self.stats["rewrite"] += 1
        elif len(errs) == len(outs):
            # every judge that ran failed: the transcript as heard, but say why
            out["action"] = "timeout" if all("timeout" in e for e in errs) else "error"
            out["error"] = errs[0]
            self.stats["errors"] += 1
        elif self.cfg.note_min_prob is not None and "default" in outs and not outs["default"][1]:
            k, p = JG.pick(outs["default"][0], len(cands), 0.0)
            if k is None:   # p <= p("0"): the best non-zero option all the same
                probs = outs["default"][0]
                k = max((int(x) for x in probs if x != "0" and x.isdigit() and int(x) <= len(cands)),
                        key=lambda x: probs[str(x)], default=None)
                p = probs.get(str(k), 0.0) if k else 0.0
            if k is not None and p >= self.cfg.note_min_prob:
                out["note"] = render_note([cands[k - 1]], lang if lang in ("ja", "zh") else "ja", localize=True)
                out.update(action="note", chosen=k)
                self.stats["note"] += 1
        if errs and not out["error"]:
            out["error"] = errs[0]
        return out

    # ------------------------------------------------------------------ learn
    def _known(self, surface: str, layers: list[Lexicon]) -> bool:
        return any(surface in lx for lx in layers)

    def _library_reads(self, surface: str) -> bool:
        """Sudachi knows every piece of a Japanese writing (no OOV unit, kanji present)."""
        if not any(R.char_script(c) == "han" for c in surface):
            return False
        units = R.segment(surface, "ja")
        return bool(units) and all(u.phones and u.pos and not u.oov for u in units)

    def _is_common(self, surface: str, lang: str) -> bool:
        if lang == "ja":
            units = [u for u in R.segment(surface, "ja") if u.phones]
            return bool(units) and len(units) == 1 and _is_common_ja(units)
        if lang == "zh":
            return _is_common_zh(surface, self.mcfg)
        return False

    async def learn(self, req: dict) -> dict:
        lc = self.cfg.learn
        if not lc.enabled:
            return {"skipped": "learn disabled"}
        turns = [t for t in (req.get("turns") or []) if isinstance(t, dict) and t.get("text")][-lc.max_turns:]
        if not any(t.get("role") == "user" for t in turns):
            return {"skipped": "no user turn"}
        async with self._learn_lock:
            t0 = time.perf_counter()
            # async HTTP: a cancelled learn (new user turn) closes the request, so the model stops generating
            terms = await CU.aextract_terms(turns, self.curate_cfg, transport=self._curate_transport)
            aliases = []
            if lc.aliases:
                aliases = await CU.adetect_aliases(turns, self.curate_cfg, transport=self._curate_transport)
            uid = req.get("user")
            layers = self.layers(req.get("persona"), uid, req.get("session"))
            user_lx = self.user_layer(uid)
            sess_lx = self.session_layer(req.get("session")) if lc.lookups_to_session else None
            said = norm_key(" ".join(t["text"] for t in turns if t.get("role") in ("user", "assistant")))
            added, skipped = [], []
            for tp in terms:
                why = ""
                model_reading = tp.reading
                if tp.reading and tp.lang == "ja" and self._library_reads(tp.surface):
                    # PLAN revision 1: the library's reading wins; a model reading only where the library cannot
                    # read the writing (it gave 大涌谷 as おおわに). The close-to-known check still sees both.
                    tp.reading = ""
                ph = R.to_phones(tp.reading, tp.lang) if tp.reading else R.to_phones(tp.surface, tp.lang)
                if self._known(tp.surface, layers):
                    why = "known"
                elif len(R.normalize_phones(ph)) < self.mcfg.min_phones:
                    why = "short"
                elif self._is_common(tp.surface, tp.lang):
                    why = "common"
                elif lc.skip_close_to_existing and any(find_candidates(x, layers, 1, cfg=self.mcfg)
                                                       for x in {tp.surface, model_reading} if x):
                    why = "close_to_known"
                if why:
                    skipped.append({"surface": tp.surface, "why": why})
                    continue
                target = user_lx if norm_key(tp.surface) in said else sess_lx
                if target is None:
                    skipped.append({"surface": tp.surface, "why": "lookup_only"})
                    continue
                target.add(tp.surface, lang=tp.lang, reading=tp.reading or None, category=tp.category,
                           source="curate", note=LAYER_NOTES["user" if target is user_lx else "session"])
                added.append({"surface": tp.surface, "reading": tp.reading,
                              "layer": "user" if target is user_lx else "session"})
            n_alias = 0
            if aliases:
                n_alias = CU.apply_proposals(user_lx, (), aliases, source="curate")["aliases"]
            if added or n_alias:
                self.save_user(uid)
            self.stats["learn"] += 1
            return {"added": added, "skipped": skipped, "aliases": n_alias,
                    "ms": (time.perf_counter() - t0) * 1000}

    def info(self) -> dict:
        return {"personas": {k: len(v[0]) for k, v in self.personas.items()}, "domain": len(self.domain),
                "users_loaded": len(self.users), "sessions": len(self.sessions), "stats": dict(self.stats),
                "rewrite_min_prob": self.cfg.rewrite_min_prob, "note_min_prob": self.cfg.note_min_prob,
                "judge_context": self.cfg.judge_context, "match": self.cfg.match, "match_lang": self.cfg.match_lang, "libraries": R.available()}

    async def close(self) -> None:
        if self._http is not None:
            await self._http.aclose()

    # ------------------------------------------------------------------ repair (controller.repair)
    def _static_view(self, name: str, lx: Lexicon):
        from alicization.repair.hint import LexView
        key = (name, id(lx), lx.version)
        v = self._views.get(key)
        if v is None:
            for k in [k for k in self._views if k[0] == name and k[1] == id(lx)]:
                self._views.pop(k)
            v = self._views[key] = LexView([(name, lx)])
        return v

    def repair_views(self, persona: Any, user: Any, session: Any):
        """Resolver view over every layer of this request; persona / domain / gazetteer views are cached per
        lexicon version, user / session ones rebuilt only when they changed."""
        from alicization.repair.hint import Views
        return Views(self._static_view(name if name not in ("user", "session") else f"{name}:{lx.name}", lx)
                     for name, lx in self.named_layers(persona, user, session))

    def repair(self, req: dict) -> dict:
        """op repair {request, text, lang?, persona?, user?, session?, ask?, settled?, fresh?} -> the resolution of a spelled-out
        correction against the pending request (repair/hint.py): {ok, fixed, old, new, how, unique, alternatives,
        hint, hint_pattern, reason, ms}. No model call; a few milliseconds."""
        from alicization.repair.hint import parse
        t0 = time.perf_counter()
        text, request = str(req.get("text") or ""), str(req.get("request") or "")
        lang = req.get("lang") if req.get("lang") in ("ja", "zh") else (R.detect_lang(text or request))
        if lang not in ("ja", "zh"):
            lang = "ja"
        hints = parse(text, lang)
        from alicization.repair.policy import pure_kind
        pk = pure_kind(text, lang) if text else ""
        out: dict[str, Any] = {"ok": False, "hint_pattern": hints[0].pattern if hints else None,
                               "hints": [h.to_dict() for h in hints[:4]],
                               # (5d / r6) the whole utterance is one correction form: it counts without the judge
                               # ('char': an unmarked 「W的C」 - only right after her question, the gate decides)
                               "pure": bool(pk), "pure_kind": pk}
        ask = req.get("ask") if isinstance(req.get("ask"), dict) else None
        if request and ask and ask.get("options"):
            # the user answers her "which one?" (「杉树的杉」「第二个」「杉のほう」「小杉」)
            from alicization.repair.hint import match_answer
            # (「不是小山，是小山」 to her "小山 or 小杉?": never the option 「不是A」 rules out - match_answer)
            k = match_answer(text, ask["options"], lang)
            heard = str(ask.get("heard") or "")
            # the span to replace: as heard, or (the request was recovered meanwhile) one of the options' writings
            span = heard if heard and heard in request else next(
                (o["write"] for o in ask["options"] if o["write"] in request), "")
            if k is not None and span:
                from alicization.repair.hint import Resolution, verify
                wr = ask["options"][k]["write"]
                hd = {"kind": "answer", "pattern": "ask_answer"}
                if R.to_simplified(wr) == R.to_simplified(span):
                    # she asked 「武藏小杉还是武藏小山？」 and the answer names the word the request has: a confirmation
                    cand = Resolution(confirm=span, how="ask_answer", hint=hd, reason="the answer names the request's word")
                else:
                    cand = Resolution(ok=True, fixed=request.replace(span, wr, 1), old=span, new=wr, how="ask_answer",
                                      unique=True, hint=hd)
                # (fifth round) the answer is a candidate like any other: the one check decides (「对，不是张先生，是
                # 张先生」 to 「是『张先生』吗？」 brings the negated 张先生: nothing changes, nothing is learnt)
                r = verify(request, cand, hints, text, lang, self._repair_resolver(req), answering=True)
                if r.ok or r.confirm:
                    out.update(r.to_dict())
                    out["choice"] = k
                    out["pure"] = True               # (an answer to her question is no form to judge)
                    out["ms"] = round((time.perf_counter() - t0) * 1000, 2)
                    return out
                out.update(reason=r.reason, checks=r.checks, choice_voided=k)
                out["ms"] = round((time.perf_counter() - t0) * 1000, 2)
                return out
        if request and hints:
            r = self._repair_resolver(req).resolve(request, text, lang, hints)
            out.update(r.to_dict())
            out["hint_pattern"] = next((t["pattern"] for t in r.hint.get("tried", []) if t["ok"]),
                                       out["hint_pattern"])
        out["ms"] = round((time.perf_counter() - t0) * 1000, 2)
        self.stats["repair"] = self.stats.get("repair", 0) + 1
        return out

    def _repair_resolver(self, req: dict):
        from alicization.repair.hint import Resolver
        settled = [str(x) for x in (req.get("settled") or []) if x][:8]
        fresh = [str(x) for x in (req.get("fresh") or []) if x][:2]
        return Resolver(self.repair_views(req.get("persona"), req.get("user"), req.get("session")),
                        settled=settled, fresh=fresh)

    def repair_verify(self, req: dict) -> dict:
        """op repair_verify {request, text, lang?, fixed, old?, new?, how?, persona?, user?, session?, settled?} -> the
        one check (repair/policy.py ``verify``) on a rewrite proposed outside the resolver (the upgrade tier's
        answer): {ok, fixed, old, new, reason, checks}. No model call."""
        from alicization.repair.hint import Resolution, parse, verify
        t0 = time.perf_counter()
        text, request = str(req.get("text") or ""), str(req.get("request") or "")
        lang = req.get("lang") if req.get("lang") in ("ja", "zh") else (R.detect_lang(text or request))
        if lang not in ("ja", "zh"):
            lang = "ja"
        fixed = str(req.get("fixed") or "")
        hints = parse(text, lang)
        # (5c) old / new are rebuilt from the actual difference (what the tier says it changed is not trusted: new=
        # 武藏小杉 with a garbled fixed passed before); a claimed new that is not in the result voids it. The turn's own
        # hint goes along, so the homophone family and the no-flip rule judge the tier's answer too
        from alicization.repair.policy import _diff
        claimed = str(req.get("new") or "")
        p, e_old, e_new = _diff(request, fixed)
        h0 = next((h.to_dict() for h in hints if h.kind in ("replace", "phrase")), {"kind": "", "pattern": "escalate"})
        cand = Resolution(ok=bool(fixed) and fixed != request, fixed=fixed, old=request[p:e_old], new=fixed[p:e_new],
                          how=str(req.get("how") or "escalate"), hint={**h0, "source": "escalate"})
        if claimed and R.to_simplified(claimed) not in R.to_simplified(fixed):
            cand = Resolution(hint=cand.hint, reason="the answer's words are not in its request")
        r = verify(request, cand, hints, text, lang, self._repair_resolver(req))
        out = {k: v for k, v in r.to_dict().items() if k in ("ok", "fixed", "old", "new", "how", "reason", "checks",
                                                              "ask", "confirm", "veto", "hint")}
        out["ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return out

    def ambiguous(self, text: str, lang: str, persona: Any = None, user: Any = None, session: Any = None) -> list[dict]:
        """Windows of ``text`` that read like two or more real places of different writing (ambiguous: on)."""
        if self.gazetteer is None:
            return []
        from alicization.repair.hint import ambiguous_terms
        return ambiguous_terms(text, lang, self._static_view("gazetteer", self.gazetteer))

    def learn_correction(self, req: dict) -> dict:
        """op learn_correction {surface, lang, reading?, heard?, user?, session?}: the word the user corrected to
        goes into the session layer (and the user layer when ``user`` is given), source user_correction. Only the
        right word and its reading are kept, not the misheard writing (PLAN revision 1.5)."""
        surface = str(req.get("surface") or "").strip()
        if not surface:
            return {"added": False, "error": "no surface"}
        lang = req.get("lang") if req.get("lang") in ("ja", "zh") else R.detect_lang(surface)
        # (5c) a word learnt earlier that the user now rejected (the correction's old word) is no longer applied
        old = str(req.get("old") or "").strip()
        forgot = []
        if old and R.to_simplified(old) != R.to_simplified(surface):
            for name, lx in (("session", self.session_layer(req.get("session"), create=False)),
                             ("user", self.user_layer(req.get("user")) if req.get("user") else None)):
                if lx is None:
                    continue
                for e in [e for e in lx if e.source == "user_correction"
                          and R.to_simplified(e.surface) == R.to_simplified(old)]:
                    if lx.remove(e.surface):
                        forgot.append(name)
        added = []
        for name, lx in (("session", self.session_layer(req.get("session"))),
                         ("user", self.user_layer(req.get("user")) if req.get("user") else None)):
            if lx is None:
                continue
            e = lx.add(surface, lang=lang, reading=req.get("reading") or None, category=req.get("category") or "",
                       source="user_correction", note="ユーザーが言い直して教えた言葉")
            e.source = "user_correction"
            added.append(name)
        if "user" in added or "user" in forgot:
            self.save_user(req.get("user"))
        return {"added": bool(added), "layers": added, "forgot": forgot}

    def direct_rewrite(self, text: str, lang: str, session: Any, user: Any) -> tuple[str, dict] | None:
        """corrected_direct: a window that reads exactly like a word this user corrected (session layer first) is
        rewritten without the judge. None when nothing applies."""
        if not self.cfg.corrected_direct:
            return None
        lxs = [lx for lx in (self.session_layer(session, create=False), self.user_layer(user) if user else None)
               if lx is not None and any(e.source == "user_correction" for e in lx)]
        if not lxs:
            return None
        sub = Lexicon([e for lx in lxs for e in lx if e.source == "user_correction"], name="corrected")
        cands = find_candidates(text, sub, 1, cfg=MatchConfig.from_mapping({**self.cfg.match, "max_distance": 0.0,
                                                                           "abs_accept": 0.0, "min_phones": 4}),
                                lang=lang)
        if not cands or cands[0].distance > 0:
            return None
        c = cands[0]
        s0, t0 = c.span
        wr = writing_for(c, lang)
        new = text[:s0] + wr + text[t0:]
        if new == text:
            return None
        # (5c) the learnt word is applied only through the checks: never inside a negated span (「不是武藏小杉」), never
        # bringing a negated word, and in Chinese only for a writing of exactly its sound with the tones
        if any(s0 < b and a < t0 for a, b in negated_spans(text)):
            return None
        from alicization.repair.hint import brings_negated, zh_same_tones
        if brings_negated(text, new, text, lang):
            return None
        if lang == "zh" and not zh_same_tones(text[s0:t0], wr):
            return None
        return new, {**c.to_dict(), "write": wr, "layer": "corrected"}
