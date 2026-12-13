"""Candidate resolutions of a correction against the pending request: the lexicon view and the resolver paths
(char, char_lexicon, phrase, replace, restate). Split out of repair/hint.py."""
from __future__ import annotations

import functools
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

from alicization.earfix import reading as R
from .parse import *  # noqa: F401,F403 - the parse names and reading helpers (all of them)

# ------------------------------------------------------------------------------------------- lexicon view


@dataclass
class Place:
    """One lexicon entry seen by the resolver: its writings and readings per language."""
    surface: str
    writings: tuple[str, ...]
    ja: tuple[str, ...]          # phones of the Japanese reading
    zh: tuple[str, ...]          # phones of the Chinese reading (simplified writing)
    layer: str = ""
    category: str = ""
    entry: Any = None            # the lexicon Entry (gazetteer retrieval builds earfix Candidates from it)

    def write(self, lang: str) -> str:
        if lang == "zh":
            fit = [w for w in self.writings if not _has_kana(w) and _han(w)]
            if fit:
                return R.to_simplified(fit[0])
        return self.surface


class LexView:
    """Indexes over lexicon layers for the resolver: by character and by exact reading (per language)."""

    def __init__(self, layers: Iterable[tuple[str, Any]] = ()):
        self.places: list[Place] = []
        self.by_char: dict[str, list[int]] = {}
        self.by_reading: dict[tuple[str, tuple[str, ...]], list[int]] = {}
        self.writings: set[str] = set()      # every writing, simplified (a window already written as a name is left)
        for name, lx in layers:
            for e in lx:
                self.add_entry(e, name)

    def add_entry(self, e: Any, layer: str = "") -> None:
        writings = tuple(e.all_writings())
        ja = ()
        rs = (e.readings or {}).get("ja") or []
        if rs:
            ja = tuple(R.reading_phones(rs[0], "ja"))
        elif any(R.char_script(c) in ("kana", "han") for c in e.surface):
            ja = ja_reading_phones(e.surface)
        zr = (e.readings or {}).get("zh") or []
        zh = tuple(R.reading_phones(zr[0], "zh")) if zr else (zh_phones(e.surface) if _han(e.surface) and not
                                                             _has_kana(e.surface) else ())
        self.add(Place(e.surface, writings, ja, zh, layer, getattr(e, "category", "") or "", e))

    def add(self, p: Place) -> None:
        k = len(self.places)
        self.places.append(p)
        chars = set()
        for w in p.writings:
            for c in w:
                if R.char_script(c) == "han":
                    chars.add(c)
                    chars.add(R.to_simplified(c))
        for c in chars:
            self.by_char.setdefault(c, []).append(k)
        for w in p.writings:
            self.writings.add(R.to_simplified(w))
        for lang, ph in (("ja", p.ja), ("zh", p.zh)):
            if ph:
                self.by_reading.setdefault((lang, tuple(R.normalize_phones(list(ph)))), []).append(k)

    def writings_all(self) -> set[str]:
        return self.writings

    def same_reading(self, text: str, lang: str) -> list[Place]:
        ph = tuple(R.normalize_phones(list(phones(text, lang))))
        seen, out = set(), []
        py = zh_pinyin(text) if lang == "zh" else ()
        for k in self.by_reading.get((lang, ph), []):
            p = self.places[k]
            if lang == "zh" and (not py or not zh_same_word(text, p.write("zh"))):
                continue          # the same coarse phones is not the same reading (苏式 / 四辻)
            key = R.to_simplified(p.surface) if lang == "zh" else p.surface
            if key not in seen:
                seen.add(key)
                out.append(p)
        return out

    def with_char(self, ch: str) -> list[Place]:
        ks = set(self.by_char.get(ch, [])) | set(self.by_char.get(R.to_simplified(ch), []))
        return [self.places[k] for k in sorted(ks)]


class Views:
    """Several LexViews read as one (static layers cached, user / session layers built per request)."""

    def __init__(self, views: Iterable[LexView]):
        self.views = [v for v in views if v is not None]

    def writings_all(self) -> set[str]:
        out: set[str] = set()
        for v in self.views:
            out |= v.writings
        return out

    @property
    def places(self) -> list[Place]:
        return [p for v in self.views for p in v.places]

    def same_reading(self, text: str, lang: str) -> list[Place]:
        seen, out = set(), []
        for v in self.views:
            for p in v.same_reading(text, lang):
                key = R.to_simplified(p.surface) if lang == "zh" else p.surface
                if key not in seen:
                    seen.add(key)
                    out.append(p)
        return out

    def with_char(self, ch: str) -> list[Place]:
        return [p for v in self.views for p in v.with_char(ch)]


def not_negated(writes: list[str], a: str) -> list[str]:
    """「不是A」: the writings the user did not rule out. One that holds A is out; when none does (the ear wrote A in
    yet another way: 「五脏小山」 for 武藏小山 / 武藏小杉), the one whose own characters - those no other writing has - are
    all in A is out, if there is exactly one such."""
    sa = R.to_simplified(a or "")
    if not sa:
        return list(writes)
    keep = [w for w in writes if sa not in R.to_simplified(w)]
    if len(keep) < len(writes) or len(writes) < 2:
        return keep
    own = []
    for w in writes:
        others = [R.to_simplified(o) for o in writes if o != w]
        own.append({c for c in R.to_simplified(w) if all(c not in o for o in others)})
    hit = [k for k, m in enumerate(own) if m and m <= set(sa)]
    if len(hit) == 1:
        return [w for k, w in enumerate(writes) if k != hit[0]]
    return list(writes)


def _overlap(a: str, b: str) -> int:
    sa, sb = R.to_simplified(a), R.to_simplified(b)
    return sum(1 for c in set(sa) if c in sb)


# ------------------------------------------------------------------------------------------- resolve


@dataclass
class Resolution:
    ok: bool = False
    fixed: str = ""               # the corrected request
    old: str = ""                 # the request's words that changed
    new: str = ""                 # what they became
    how: str = ""                 # char | char_lexicon | phrase | phrase_same_reading | replace | restate | none
    unique: bool = True           # False: several equally good answers (the first was taken)
    hint: dict = field(default_factory=dict)
    alternatives: list[str] = field(default_factory=list)
    reason: str = ""
    ms: float = 0.0
    # not a change: the request already says what the user means (「不是高伟山，是高伟山」 for 高尾山, 「尾巴的尾」 for
    # 高尾山): the word the user confirmed
    confirm: str = ""
    # not resolvable without asking: {"heard": the request's word, "options": [{write, char, describe}]} ([] = ask
    # which character)
    ask: dict = field(default_factory=dict)
    # set by the one check every result passes (policy.verify): ``veto`` = leave the turn alone altogether (no
    # rewrite, no takeover, no upgrade tier: the user only said words the request already has); ``needs_judge`` = a
    # character description without a marker whose result is no real entry (taken only if the judge says so);
    # ``checks`` = what the check did
    veto: str = ""
    needs_judge: bool = False
    checks: list = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ms"] = round(self.ms, 2)
        return d


_EDGE = ("助詞", "助動詞", "接続詞", "感動詞")


def _windows(text: str, lang: str, max_units: int = 8):
    """Unit windows that could hold a name: they never start or end with a particle / auxiliary (ja) and hold a
    kanji or katakana."""
    units = [u for u in R.segment(text, lang) if u.phones]
    for i in range(len(units)):
        if lang == "ja" and units[i].pos and units[i].pos[0] in _EDGE:
            continue
        for j in range(i + 1, min(len(units), i + max_units) + 1):
            if lang == "ja" and units[j - 1].pos and units[j - 1].pos[0] in _EDGE:
                continue
            s, e = units[i].start, units[j - 1].end
            w = text[s:e]
            if not any(R.char_script(c) == "han" or "\u30a0" <= c <= "\u30ff" for c in w):
                continue
            yield s, e, w


def _char_windows(text: str, max_len: int = 8):
    """Character windows of han / kana runs (for zh, where jieba words may cut a place name)."""
    for i in range(len(text)):
        if R.char_script(text[i]) not in ("han", "kana"):
            continue
        for j in range(i + 1, min(len(text), i + max_len) + 1):
            if R.char_script(text[j - 1]) not in ("han", "kana"):
                break
            yield i, j, text[i:j]


class Resolver:
    def __init__(self, view: LexView | Views | None = None, settled: Iterable[str] = (), fresh: Iterable[str] = ()):
        self.view = view or LexView()
        # words of the pending request the user has corrected to or confirmed: a form the ear cannot tell from them
        # (the name said again, a description of a character they already have) does not change them again
        self.settled = [R.to_simplified(w) for w in settled if w]
        # the word the first piece of this very utterance put into the request (a correction cut in two by a pause:
        # 「不是小山。」 chose 武藏小杉, 「是小山。」 follows): the joined words are that correction, not a new one
        self.fresh = [R.to_simplified(w) for w in fresh if w]

    def _settled_at(self, request: str, i: int) -> str:
        """The settled word of the request that holds position ``i`` ("" when none)."""
        rs = R.to_simplified(request)
        if len(rs) != len(request):
            return ""
        for w in self.settled:
            k = rs.find(w)
            while k >= 0:
                if k <= i < k + len(w):
                    return request[k:k + len(w)]
                k = rs.find(w, k + 1)
        return ""

    # -- helpers
    def _normalise(self, text: str, s: int, e: int, lang: str, keep: str = "") -> tuple[str, int, int, list[str]]:
        """The window [s, e) of ``text`` after a change, normalised against the lexicons: an entry that reads the
        same (or a wider window around it) and shares most characters replaces it. Returns (text, s, e, alts)."""
        best = None
        for a in range(max(0, s - 4), s + 1):
            for b in range(e, min(len(text), e + 4) + 1):
                w = text[a:b]
                if len(_han(w)) < 2 and lang == "zh":
                    continue
                if R.char_script(w[0]) not in ("han", "kana") or R.char_script(w[-1]) not in ("han", "kana"):
                    continue        # (5c: punctuation reads as nothing - 「，鬼灭之人」 must not swallow its comma)
                cands = self.view.same_reading(w, lang)
                if not cands:
                    continue
                if keep:
                    cands = [p for p in cands if R.to_simplified(keep) in R.to_simplified(p.write(lang))]
                    if not cands:
                        continue
                ranked = sorted(cands, key=lambda p: -_overlap(w, p.write(lang)))
                top = ranked[0]
                if R.to_simplified(w) in self._known():
                    # already written as a real entry: kept as it is (呪術廻戦 is not made into 「呪術廻戦 0」), and
                    # it is the changed word (大守 -> 大森 is reported as that, not as 守 -> 森)
                    score = (b - a, len(set(R.to_simplified(w))))
                    if best is None or score > best[0]:
                        best = (score, a, b, w, [])
                    continue
                ov = _overlap(w, top.write(lang))
                if ov * 2 <= len(set(R.to_simplified(w))):
                    continue
                tie = [p.write(lang) for p in ranked[1:] if _overlap(w, p.write(lang)) == ov]
                score = (b - a, ov)
                if best is None or score > best[0]:
                    best = (score, a, b, top.write(lang), tie)
        if best is None:
            return text, s, e, []
        _, a, b, wr, tie = best
        return text[:a] + wr + text[b:], a, a + len(wr), tie

    def _finish(self, res: Resolution, request: str, new_req: str, s: int, e: int, lang: str,
                keep: str = "") -> Resolution:
        fixed, a, b, tie = self._normalise(new_req, s, e, lang, keep=keep)
        if fixed == request and new_req != request:
            # the normalisation undid the change (相模小野 -> 相模大野: long vowels fold, so they "read the same")
            fixed, a, b, tie = new_req, s, e, []
        if fixed == request:
            res.reason = "no change"
            return res
        res.ok, res.fixed = True, fixed
        # the changed words: the smallest differing span, widened to the normalised window
        res.new = fixed[a:b]
        # old: the same region in the request (by common prefix / suffix)
        p = 0
        while p < min(len(request), len(fixed)) and request[p] == fixed[p]:
            p += 1
        q = 0
        while q < min(len(request), len(fixed)) - p and request[-1 - q] == fixed[-1 - q]:
            q += 1
        lo = min(p, a)
        hi_new = max(len(fixed) - q, b)
        res.new = fixed[lo:hi_new]
        res.old = request[lo:len(request) - (len(fixed) - hi_new)]
        if tie:
            res.unique = False
            res.alternatives = tie
        return res

    # -- char hints
    def _zh_target_char(self, h: Hint) -> tuple[str, bool]:
        """The character the user means, fixing a same-pinyin miswriting of the carrier word (prototype rule:
        diag/align.py). Returns (char, carrier_fixed)."""
        c, w = h.char, h.word
        if not w:
            return c, False
        pos = w.find(c)
        if pos < 0:
            pos = next((i for i, x in enumerate(w) if _same_zh(x, c)), -1)
            if pos >= 0 and zh_freq(w) >= 50:
                # 「仁慈的人」: the carrier is a real word and holds a same-reading character: that one is meant
                return w[pos], True
        if pos < 0:
            return c, False
        f0 = zh_freq(w)
        cands = []
        for x in same_pinyin_chars(c):
            ww = w[:pos] + x + w[pos + 1:]
            cands.append((zh_freq(ww), x))
        cands.sort(reverse=True)
        if cands and cands[0][1] != c and ((f0 == 0 and cands[0][0] >= 5) or cands[0][0] >= max(10 * f0, 50)):
            return cands[0][1], True
        return c, False

    def _resolve_char_zh(self, request: str, h: Hint, res: Resolution) -> Resolution:
        if h.pattern == "neg_char":
            # 「不是山峰的山」: the request's 山 (same reading) is wrong -> the entry that reads the same, written otherwise
            res.hint = h.to_dict()
            for i, ch in enumerate(request):
                if R.to_simplified(ch) == R.to_simplified(h.old_char):
                    r2 = self._same_reading_window(request, i, "zh", Resolution(hint=res.hint), avoid=h.old_char)
                    if r2.ok:
                        return r2
            res.reason = "the wrong character is not in the request"
            return res
        t, fixed_carrier = self._zh_target_char(h)
        res.hint = {**h.to_dict(), "target": t, "carrier_fixed": fixed_carrier}
        tr = _reading_in(h.word, t) if h.word else zh_readings(t)
        if not tr:
            res.reason = "no reading"
            return res
        if fixed_carrier and any(R.to_simplified(ch) == R.to_simplified(t) for ch in request):
            # the request already has the character the user means (the ear wrote 「山树的山」, the request 武藏小杉)
            res.reason = "already written so"
            res.confirm = self._word_at(request, next(i for i, ch in enumerate(request)
                                                       if R.to_simplified(ch) == R.to_simplified(t)), lang="zh")
            return res
        hits = [i for i, ch in enumerate(request) if R.char_script(ch) == "han"
                and R.to_simplified(ch) != R.to_simplified(t) and zh_readings(ch) & tr]
        if h.old_char:
            hits = [i for i in hits if request[i] == h.old_char or zh_readings(request[i]) & zh_readings(h.old_char)] or hits
        if not hits:
            same = [i for i, ch in enumerate(request) if R.to_simplified(ch) == R.to_simplified(t)]
            if same and not fixed_carrier and not h.old_char:
                # the character as heard is already in the request. Described with a carrier word (「杉树的杉」 for
                # 武藏小杉, 「山峰的山」 for 武藏小山) and the request's word is a real name as written: a confirmation.
                # Otherwise it may be the ear's same-reading stand-in (「山岗的岗」 for 福岗, 「木字旁的那个山」): a real
                # entry that reads like the request's word with another character there
                done = next((w for w in (self._settled_at(request, i) for i in same) if w), "")
                if done:
                    res.reason = "already written so (a word the user settled)"
                    res.confirm = done
                    return res
                if h.word and t in h.word:
                    kn = next((k for k in (self._known_around(request, i, i + 1, "zh") for i in same) if k), None)
                    if kn is not None:
                        res.reason = "already written so"
                        res.confirm = request[kn[0]:kn[1]]
                        return res
                for i in same:
                    r2 = self._same_reading_window(request, i, "zh", Resolution(hint=res.hint), avoid=t)
                    if r2.ok:
                        r2.unique = False
                        return r2
                res.reason = "already written so"
                if h.word and t in h.word:
                    res.confirm = self._word_at(request, same[0], lang="zh")
                return res          # (a radical description has no carrier word to check: left to the brain)
            for i in same:
                # the request already has the character as heard (the ear wrote 山 for 杉 both times): a lexicon entry
                # that reads the same as a window around it but is written differently (武藏小山 -> 武藏小杉)
                r2 = self._same_reading_window(request, i, "zh", Resolution(hint=res.hint))
                if r2.ok:
                    return r2
            r2 = self._resolve_char_lexicon(request, t, "zh", Resolution(hint=res.hint))
            if r2.ok:
                return r2
            # only a near reading (can / cang, chen / cheng) is no correction: nothing is replaced; the brain answers the
            # turn as usual (an exact pinyin match or a lexicon entry is required)
            near = [request[i] for i, ch in enumerate(request) if R.char_script(ch) == "han"
                    and R.to_simplified(ch) != R.to_simplified(t) and _near_zh(ch, t) <= 0.35]
            res.reason = (r2.reason or "no same-reading character") + (f"; near only: {''.join(near[:3])}" if near else "")
            res.alternatives = near[:3]
            return res
        if len(hits) > 1:
            # prefer a position whose replacement makes a lexicon entry (a real place), else the last one
            good = []
            for i in hits:
                nr = request[:i] + t + request[i + 1:]
                if self._normalise(nr, i, i + 1, "zh")[0] != nr or any(
                        self.view.same_reading(nr[a:b], "zh") for a in range(max(0, i - 4), i + 1)
                        for b in range(i + 1, min(len(nr), i + 4) + 1) if len(_han(nr[a:b])) >= 2):
                    good.append(i)
            if len(good) == 1:
                hits = good
            else:
                res.unique = False
                res.alternatives = [request[:i] + t + request[i + 1:] for i in hits[1:]]
        i = min(hits, key=lambda k: (_word_freq_at(request, k), k)) if len(hits) > 1 else hits[0]
        nr = request[:i] + t + request[i + 1:]
        res.how = "char"
        return self._finish(res, request, nr, i, i + 1, "zh", keep=t)

    def _resolve_char_lexicon(self, request: str, ch: str, lang: str, res: Resolution, reading_of: str = "") -> Resolution:
        """Entries containing ``ch`` (or, when ``reading_of`` is given, whose reading contains it) that read close to
        a window of the request: 「武蔵小山」 + 杉 -> 「武蔵小杉」."""
        places = self.view.with_char(ch) if ch and R.char_script(ch) == "han" else []
        rd = tuple(R.normalize_phones(list(phones(reading_of or ch, lang if lang == "zh" else "ja"))))
        if not places and rd and len(rd) >= 3:
            places = [p for p in self.view.places if _contains(p.ja if lang == "ja" else p.zh, rd)]
        best: list[tuple[float, int, int, Place]] = []
        wins = list(_windows(request, lang)) + (list(_char_windows(request)) if lang == "zh" else [])
        for p in places[:5000]:
            pp_ = p.ja if lang == "ja" else p.zh
            if not pp_ or len(pp_) < 4:
                continue
            pw = R.to_simplified(p.write(lang))
            for s, e, w in wins:
                ws = R.to_simplified(w)
                if ws == pw or len(ws) != len(pw):
                    continue
                diff = [k for k in range(len(ws)) if ws[k] != pw[k]]
                if len(diff) != 1 or (ch and R.to_simplified(ch) != pw[diff[0]]):
                    continue          # the entry is the window with one character changed (into the explained one)
                wp = phones(w, lang)
                if not wp or abs(len(wp) - len(pp_)) > max(3, len(pp_) // 2):
                    continue
                d = R.phone_distance(tuple(R.normalize_phones(list(wp))), tuple(R.normalize_phones(list(pp_))))
                if d <= 0.45:
                    best.append((d, s, e, p))
        if not best:
            res.reason = "no lexicon entry"
            return res
        best.sort(key=lambda x: (x[0], -(x[2] - x[1])))
        d, s, e, p = best[0]
        others = [b for b in best[1:] if b[3].surface != p.surface and b[0] - d < 0.05]
        if others:
            res.unique = False
            res.alternatives = [request[:b[1]] + b[3].write(lang) + request[b[2]:] for b in others[:2]]
        wr = p.write(lang)
        res.how = "char_lexicon"
        res.hint = {**res.hint, "entry": p.surface, "distance": round(d, 3)}
        fixed = request[:s] + wr + request[e:]
        return self._finish(res, request, fixed, s, s + len(wr), lang)

    def _resolve_char_ja(self, request: str, h: Hint, res: Resolution) -> Resolution:
        c = h.char
        res.hint = h.to_dict()
        if len(c) != 1 or R.char_script(c) != "han":
            # kana (the ear wrote the character's reading): the kanji of the carrier word that is read so (「しっぽのお」
            # -> 尾, 「杉の木のすぎ」 -> 杉) is the character; else only its reading is known
            k = self._ja_kanji_of(h.word, c) if h.word else ""
            if k:
                h2 = Hint(h.kind, h.pattern, word=h.word, char=k, old=h.old, old_char=h.old_char)
                r2 = self._resolve_char_ja(request, h2, Resolution(hint={**h.to_dict(), "kanji": k}))
                if r2.ok or r2.confirm:
                    r2.hint = {**r2.hint, "kana": c, "kanji": k}
                    return r2
            return self._resolve_char_lexicon(request, "", "ja", res, reading_of=c)
        if c in request and not (h.old and any(x in request for x in h.old if R.char_script(x) == "han" and x != c)):
            # 「しっぽの尾」 when the request already says 高尾山: a confirmation (a radical description - 「さんずいの住」 -
            # may hold the ear's stand-in for the character and has no carrier word to check: left to the brain).
            # Not when the user says it is not that character (「恐竜の竜ではなく、ウーロン茶の竜」「安いじゃなくて、健康の安」:
            # the ear wrote the same character on both sides), nor when the carrier word does not have it
            # (「お弁当のお箸の橋」): then the carrier word decides - its kanji that reads like C (川遊び -> 川 for 河,
            # お箸 -> 箸 for 橋) or that makes the request's word a real name (森林 -> 森: 大守 -> 大森). None (ウーロン茶:
            # its kanji writing 烏龍茶 is not derivable here) -> nothing is changed or confirmed (the brain / the
            # upgrade tier get the turn)
            negated = bool(h.old) and c in h.old
            carried = not h.word or any(c in f for f in self._ja_forms(h.word))
            if h.pattern != "radical" and (negated or not carried):
                k = self._ja_other_char(request, h.word, c)
                if k:
                    i = request.find(c)
                    res.how = "char_carrier"
                    res.hint = {**res.hint, "target": k}
                    return self._finish(res, request, request[:i] + k + request[i + 1:], i, i + 1, "ja", keep=k)
                res.reason = ("the same character in both descriptions" if negated
                              else "the carrier word does not have that character") + ": not a confirmation"
                return res
            res.reason = "already written so"
            if h.pattern != "radical":
                res.confirm = self._settled_at(request, request.index(c)) or self._word_at(request, request.index(c), lang="ja")
            return res
        if h.old:
            # 「歯じゃなくて刃物の刃」「安いじゃなくて健康の康」: the named wrong character becomes C
            olds = [x for x in h.old if R.char_script(x) == "han" and x != c and x in request]
            if len(set(olds)) == 1:
                i = request.find(olds[0])
                res.how = "char_old"
                return self._finish(res, request, request[:i] + c + request[i + 1:], i, i + 1, "ja", keep=c)
        r2 = self._resolve_char_lexicon(request, c, "ja", Resolution(hint=res.hint))
        if r2.ok:
            return r2
        # a kanji of the request with the same Chinese reading (on'yomi kin: 正 / 政, 竜 / 龍, 高 / 髙)
        hits = [i for i, x in enumerate(request) if R.char_script(x) == "han" and x != c
                and zh_readings(x) & zh_readings(c)]
        if len({request[i] for i in hits}) != 1:
            res.reason = r2.reason if not hits else "several same-reading kanji"
            return res
        i = hits[0]
        res.how = "char_onyomi"
        return self._finish(res, request, request[:i] + c + request[i + 1:], i, i + 1, "ja", keep=c)

    def _ja_forms(self, word: str) -> list[str]:
        """``word`` and its dictionary writing (しっぽ -> 尻尾)."""
        forms = [word]
        tok = R._sudachi()
        if not isinstance(tok, Exception):
            try:
                forms.append("".join(m.normalized_form() for m in tok[0].tokenize(word, tok[1])))
            except Exception:  # noqa: BLE001
                pass
        return forms

    def _ja_other_char(self, request: str, word: str, c: str) -> str:
        """The kanji of the carrier word (or of its dictionary writing) other than ``c`` that the user means by
        「<word>のC」 when the ear wrote C: it reads like C by itself (Japanese or Chinese reading), or it makes the
        request's word a lexicon writing in C's place. "" when there is none or more than one."""
        i = request.find(c)
        want = tuple(R.normalize_phones(list(ja_reading_phones(c))))
        hits: list[str] = []
        for f in self._ja_forms(word or ""):
            for k in f:
                if R.char_script(k) != "han" or k == c or k in hits:
                    continue
                if (tuple(R.normalize_phones(list(ja_reading_phones(k)))) == want or (zh_readings(k) & zh_readings(c))
                        or (i >= 0 and self._makes_known(request, i, i + 1, k, "ja"))):
                    hits.append(k)
        return hits[0] if len(hits) == 1 else ""

    def _ja_kanji_of(self, word: str, kana: str) -> str:
        """The kanji of ``word`` (or of its dictionary writing: しっぽ -> 尻尾) that by itself is read ``kana``; ""
        when there is none or more than one."""
        want = tuple(R.normalize_phones(list(ja_reading_phones(kana))))
        hits: list[str] = []
        for f in self._ja_forms(word):
            for ch in f:
                if (R.char_script(ch) == "han" and ch not in hits
                        and tuple(R.normalize_phones(list(ja_reading_phones(ch)))) == want):
                    hits.append(ch)
        return hits[0] if len(hits) == 1 and want else ""

    def _word_at(self, request: str, i: int, lang: str) -> str:
        """The word of the request holding position ``i``: a lexicon writing around it, else the reading unit."""
        best = ""
        for a in range(max(0, i - 5), i + 1):
            for b in range(i + 1, min(len(request), i + 6) + 1):
                w = request[a:b]
                if R.to_simplified(w) in getattr(self.view, "writings_all", lambda: set())() and len(w) > len(best):
                    best = w
        if best:
            return best
        for s0, e0, w in _windows(request, lang, max_units=1):
            if s0 <= i < e0:
                return w
        return request[i]

    def _same_reading_window(self, request: str, i: int, lang: str, res: Resolution, avoid: str = "") -> Resolution:
        """A window holding position ``i`` that reads exactly like a lexicon entry of another writing (with
        ``avoid``: one whose character at that position is not ``avoid``)."""
        best = None
        for a in range(max(0, i - 5), i + 1):
            for b in range(i + 1, min(len(request), i + 6) + 1):
                w = request[a:b]
                if len(_han(w)) < 2:
                    continue
                others = [p for p in self.view.same_reading(w, lang)
                          if R.to_simplified(p.write(lang)) != R.to_simplified(w)
                          and (not avoid or len(p.write(lang)) != len(w)
                               or R.to_simplified(p.write(lang)[i - a]) != R.to_simplified(avoid))]
                if others and (best is None or (b - a) > best[1] - best[0]):
                    best = (a, b, others)
        if best is None:
            res.reason = "no same-reading entry"
            return res
        a, b, others = best
        others.sort(key=lambda p: -_overlap(request[a:b], p.write(lang)))
        if len(others) > 1:
            res.unique = False
            res.alternatives = [request[:a] + p.write(lang) + request[b:] for p in others[1:3]]
        wr = others[0].write(lang)
        res.how = "char_same_reading"
        return self._finish(res, request, request[:a] + wr + request[b:], a, a + len(wr), lang)

    # -- phrase hints
    def _resolve_phrase(self, request: str, new: str, lang: str, res: Resolution, old: str = "",
                        negated: bool = False) -> Resolution:
        new = strip_phrase(new, lang)
        if not new:
            res.reason = "empty phrase"
            return res
        kana_only = all(R.char_script(c) == "kana" and not ("\u30a0" <= c <= "\u30ff") for c in new)
        if not old and not any(R.char_script(c) == "han" or "\u30a0" <= c <= "\u30ff" for c in new) and not kana_only:
            res.reason = "phrase is no name"
            return res
        nph = tuple(R.normalize_phones(list(phones(new, lang))))
        if len(nph) < 3:
            res.reason = "phrase too short"
            return res
        if old:
            i = request.find(old)
            if i >= 0:
                return self._apply(request, i, i + len(old), new, lang, res, negated=negated)
        best = None
        wins = list(_windows(request, lang)) + (list(_char_windows(request)) if lang == "zh" else [])
        for s, e, w in wins:
            wp = tuple(R.normalize_phones(list(phones(w, lang))))
            if not wp:
                continue
            d = R.phone_distance(wp, nph)
            key = (d, -abs(len(w) - len(new)))
            if best is None or key < best[0]:
                best = (key, s, e, w)
        if best is None or best[0][0] > 0.35:
            # 「川野さん」 for 「河野さん」, 「化学館」 for 「科学館」: a window of the same length that shares most of the
            # phrase's kanji (the reading may differ: the ear wrote another word)
            nh = _han(new)
            alt = None
            for s2, e2, w2 in wins:
                if abs(len(w2) - len(new)) > 0 or len(nh) < 2 or w2 == new:
                    continue
                sh = sum(1 for k in range(len(w2)) if w2[k] == new[k])
                if sh * 2 >= len(new) and sh < len(new):
                    d = R.phone_distance(tuple(R.normalize_phones(list(phones(w2, lang)))), nph)
                    if d <= 0.6 and (alt is None or (sh, -d) > alt[0]):
                        alt = ((sh, -d), s2, e2, w2)
            if alt is None:
                res.reason = "no window reads like the phrase"
                return res
            best = ((0.0, 0), alt[1], alt[2], alt[3])
        _, s, e, w = best
        nn, nw = R.to_simplified(new), R.to_simplified(w)
        if nn != nw and (nn in nw or nw in nn):
            res.reason = "phrase is part of the window (nothing changes)"
            return res
        if kana_only and best[0][0] == 0:
            res.reason = "kana phrase reads the same (nothing new)"
            return res
        return self._apply(request, s, e, new, lang, res, negated=negated)

    def _apply(self, request: str, s: int, e: int, new: str, lang: str, res: Resolution,
               negated: bool = False) -> Resolution:
        w = request[s:e]
        if R.to_simplified(w) == R.to_simplified(new) or (lang == "ja" and w == new):
            # the same writing: the ear cannot tell; another lexicon entry with this reading, if exactly one
            others = [p for p in self.view.same_reading(w, lang)
                      if R.to_simplified(p.write(lang)) != R.to_simplified(w)]
            if not others:
                res.reason = "same writing, no other entry"
                return res
            if len(others) > 1:
                res.unique = False
                res.alternatives = [request[:s] + p.write(lang) + request[e:] for p in others[1:3]]
            res.how = "phrase_same_reading"
            wr = others[0].write(lang)
            return self._finish(res, request, request[:s] + wr + request[e:], s, s + len(wr), lang)
        d0 = R.phone_distance(tuple(R.normalize_phones(list(phones(w, lang)))),
                              tuple(R.normalize_phones(list(phones(new, lang))))) == 0
        known_new = any(R.to_simplified(p.write(lang)) == R.to_simplified(new) for p in self.view.same_reading(new, lang))
        if (d0 and not known_new and not negated
                and R.to_simplified(w) in getattr(self.view, "writings_all", lambda: set())()):
            # 「高尾さんだよ」 for a request that already says 高尾山: the same sound, and the request's word is a real name
            res.reason = "the request already has a known writing of that reading"
            return res
        if d0 and not known_new and any(R.to_simplified(p.write(lang)) != R.to_simplified(w)
                                        for p in self.view.same_reading(w, lang)):
            # B reads exactly like the window and is no known writing (「不是五脏小山，是五脏小山」 for 武藏小山): the ear
            # wrote both the same; the lexicon entry of that reading other than the window's writing
            return self._apply(request, s, e, w, lang, res)
        res.how = res.how or "phrase"
        # (5b) B often carries the words around the misheard part (「伊達政宗」 for 正宗 after 伊達, 「品川水族館」 for 品河
        # before 水族館): the window takes them in, so they are not written twice
        for k in range(min(len(new), s), 1, -1):
            if request[s - k:s] == new[:k]:
                s -= k
                break
        for k in range(min(len(new), len(request) - e), 1, -1):
            if request[e:e + k] == new[-k:]:
                e += k
                break
        return self._finish(res, request, request[:s] + new + request[e:], s, s + len(new), lang)

    def _same_sound(self, a: str, b: str, lang: str) -> bool:
        pa, pb = phones(a, lang), phones(b, lang)
        if not pa or not pb:
            return False
        if lang == "zh" and _han(a) and _han(b):
            return zh_same_word(a, b)
        return R.normalize_phones(list(pa)) == R.normalize_phones(list(pb))

    def _homophones(self, word: str, lang: str, exclude: list[str]) -> list[Place]:
        """Lexicon entries that read exactly like ``word`` and are written neither as ``word`` nor as ``exclude``."""
        ex = {R.to_simplified(x) for x in [word, *exclude] if x}
        out, seen = [], set()
        for p in self.view.same_reading(word, lang):
            w = R.to_simplified(p.write(lang))
            if w not in ex and w not in seen:
                seen.add(w)
                out.append(p)
        return out

    def _known(self) -> set[str]:
        return getattr(self.view, "writings_all", lambda: set())()

    def _word_span(self, request: str, s: int, e: int, lang: str, pad: int = 4) -> tuple[int, int, bool]:
        """The request's word holding [s, e): (start, end, it is a lexicon writing). The widest window around the span
        that reads exactly like a lexicon entry (五藏小山 -> 武藏小山 / 武藏小杉: the word is 五藏小山, not the 小山 inside
        it, and it is not a known writing); else the widest window written as an entry; else the span itself."""
        known = self._known()
        best = None
        for x in range(max(0, s - pad), s + 1):
            for y in range(e, min(len(request), e + pad) + 1):
                w = request[x:y]
                if len(_han(w)) < 2 and lang == "zh":
                    continue
                if R.char_script(w[0]) not in ("han", "kana") or R.char_script(w[-1]) not in ("han", "kana"):
                    continue        # (5c: a word never starts or ends with punctuation - 「，鬼灭之人」 lost its comma)
                if (best is None or y - x > best[1] - best[0]) and (
                        R.to_simplified(w) in known or self.view.same_reading(w, lang)):
                    best = (x, y)
        if best is None:
            return s, e, False
        return best[0], best[1], R.to_simplified(request[best[0]:best[1]]) in known

    def _known_around(self, request: str, s: int, e: int, lang: str, pad: int = 4) -> tuple[int, int] | None:
        """The request's word holding [s, e) when it is written as a lexicon entry, else None."""
        x, y, known = self._word_span(request, s, e, lang, pad)
        return (x, y) if known else None

    def _makes_known(self, request: str, s: int, e: int, new: str, lang: str) -> bool:
        """``new`` is a lexicon writing, or putting it at [s, e) makes one (小杉 in 武藏小山 -> 武藏小杉)."""
        if R.to_simplified(new) in self._known():
            return True
        nr = request[:s] + new + request[e:]
        return self._known_around(nr, s, s + len(new), lang) is not None

    def _family(self, request: str, s: int, e: int, lang: str) -> tuple[int, int, bool, list[str]]:
        """The request's word at [s, e) and the other lexicon writings of its sound: (start, end, the word is a
        known writing, the others). The word is the known name around the span; else the widest window around it
        that has homophones (五藏小山 -> 武藏小山 / 武藏小杉, not 小山 alone)."""
        x, y, known = self._word_span(request, s, e, lang)
        ws = list(dict.fromkeys(p.write(lang) for p in self._homophones(request[x:y], lang, [])))
        return x, y, known, ws

    def _put(self, res: Resolution, request: str, x: int, y: int, write: str, lang: str) -> Resolution:
        res.how = "replace_homophone"
        return self._finish(res, request, request[:x] + write + request[y:], x, x + len(write), lang)

    def _ask(self, res: Resolution, heard: str, writes: list[str], lang: str) -> Resolution:
        if len(writes) > 1:
            res.ask = {"heard": heard, "options": self._options(heard, writes, lang)}
            res.reason = "several words read like it: ask"
        elif writes:
            res.ask = {"heard": heard, "options": [{"write": writes[0], "char": "", "describe": ""}]}
            res.reason = "one candidate, and it is the word as heard in 「不是A」: ask whether it is that one"
        else:
            res.ask = {"heard": heard, "options": []}
            res.reason = "no other writing of that sound: ask which character"
        return res

    def _resolve_replace(self, request: str, h: Hint, lang: str, res: Resolution) -> Resolution:
        """「不是A，是B」 / 「AじゃなくてB」 (2026-11-16 rules). A is the word as misheard: it is never what the request
        becomes, and a request that is already right is not changed.

        * A in the request, B another sound: A becomes B.
        * A in the request, B the same sound: B as written is (or makes) a known name -> A becomes B. Otherwise the
          user means another writing of that sound: the other lexicon words that read like the request's word, minus
          those holding A; exactly one -> it; several -> ask which; none -> B if it is written unlike A, else ask
          which character.
        * A not in the request: the request's word is B as written -> a confirmation. It reads like B and is a known
          name: a confirmation, unless B is written like A (the ear wrote both alike) and the name has homophones
          that 「不是A」 does not rule out while it rules the name itself out - then exactly one -> it, several -> ask.
          It reads like B and is no known name: B written unlike A replaces it; B written like A -> ask (the known
          words of that sound as options)."""
        a = strip_phrase(h.old, lang)
        b = strip_phrase(h.new, lang) if h.new else ""
        if b and len(b) > 8 and lang == "ja":
            mh = _JA_NAME_HEAD.search(b)
            b = mh.group("n") if mh else b
        if b and not re.search(r"の|的", b):
            if a and self._a_in_request(request, a, lang):
                # (r6) A names a span of the request (as written, or a window reading exactly like it): B is the
                # whole word the user said - up to the clause end or a particle / title, never cut by part of speech
                # (「不是李有才，是李有财」 keeps 李有财; 「…是小杉更好玩」 keeps the predicate and is left to the checks /
                # the judge, who see what the request would become)
                b = _cut_particle(b, lang, keep=a) or b
                b = self._b_prefix_like_a(a, b, lang)
            else:
                from .policy import name_head
                b = name_head(b, lang) or b      # (5d) 「是小杉更好玩」: only the word goes into the request
        if not b:
            # 「不是武藏小山」 alone: the word of the request with exactly one other writing of its sound becomes that
            # one (several: ask); otherwise nothing (the 「是B」 may follow; character descriptions may still resolve)
            rs0 = R.to_simplified(request)
            i0 = rs0.find(R.to_simplified(a)) if a and len(rs0) == len(request) else -1
            if i0 >= 0 and len(_han(a)) >= 2:
                x, y, _, others = self._family(request, i0, i0 + len(a), lang)
                left = not_negated(others, a)
                if len(left) == 1:
                    return self._put(res, request, x, y, left[0], lang)
                if len(left) > 1:
                    return self._ask(res, request[x:y], left, lang)
            res.reason = "no B"
            return res
        tail = re.split(r"の|的那个|的", b)[-1] if re.search(r"の|的", b) else b       # 「山の高尾さん」
        if a and tail != b and len(tail) >= 2 and self._same_sound(tail, a, lang):
            # 「高尾さんじゃなくて、山の高尾山」: the name, not its description. The description is still the user's
            # answer to "which one?": it picks among the candidates, and with it there she is not made to ask
            desc = b[:len(b) - len(tail)]
            r = self._resolve_replace_ab(request, a, tail, lang, res)
            if r.ask:
                marks = set(_han(desc))
                hit = [o["write"] for o in r.ask.get("options") or [] if marks & set(R.to_simplified(o["write"]))
                       or marks & set(o["write"])]
                if len(hit) == 1 and r.ask.get("heard") and r.ask["heard"] in request:
                    i = request.find(r.ask["heard"])
                    return self._put(Resolution(hint=res.hint), request, i, i + len(r.ask["heard"]), hit[0], lang)
                return Resolution(hint=res.hint, reason="a description the resolver cannot use: left to the brain")
            return r
        return self._resolve_replace_ab(request, a, b, lang, res)

    def _resolve_replace_ab(self, request: str, a: str, b: str, lang: str, res: Resolution) -> Resolution:
        same_w = R.to_simplified(a) == R.to_simplified(b)          # the ear wrote both the same
        same_ab = same_w or (bool(a) and self._same_sound(a, b, lang))
        rs = R.to_simplified(request)
        if len(rs) != len(request):
            rs = request

        def find(x: str) -> int:
            return rs.find(R.to_simplified(x)) if x else -1

        def replace_with_b(s0: int | None = None, e0: int | None = None) -> Resolution:
            r = (self._apply(request, s0, e0, b, lang, res, negated=True) if s0 is not None
                 else self._resolve_phrase(request, b, lang, res, negated=True))
            if r.ok:
                r.how = "replace" if r.how == "phrase" else r.how
            return r

        if not a:
            # 「そうじゃなくて、B」: no word is named as wrong; B replaces what reads like it - when B is a writing
            # (never the ear's kana for the request's kanji: 徳川家安 did not become 「徳がワイエヤス」)
            return self._writing_checked(request, replace_with_b(), lang)
        i = find(a)
        if i >= 0:
            e = i + len(a)
            if not same_ab or (not same_w and self._makes_known(request, i, e, b, lang)):
                return replace_with_b(i, e)
            x, y, _, others = self._family(request, i, e, lang)
            left = not_negated(others, a)
            if len(left) == 1:
                return self._put(res, request, x, y, left[0], lang)
            if len(left) > 1:
                return self._ask(res, request[x:y], left, lang)
            if not same_w:
                return replace_with_b(i, e)       # 「不是章先生，是张先生」: no lexicon word, the ear's other writing
            return self._ask(res, request[x:y], [], lang)
        # A is not in the request: the window that is B as written, or reads like B (its name part) / like A
        win, via = None, ""
        for via, cand in (("b", b), ("a", a)):
            j = find(cand)
            win = (j, j + len(cand)) if j >= 0 else self._window_like(request, cand, lang)
            if win is not None:
                break
        if win is None and same_w:
            res.reason = "B is written like A and nothing in the request reads like it"
            return res              # (高雄山 + 「高尾さんではなく高尾さん」 became 高尾さん山: a near sound is no match)
        if win is None or (via == "a" and not same_ab):
            return replace_with_b()
        s0, e0 = win
        w = request[s0:e0]
        x, y, known, others = self._family(request, s0, e0, lang)
        if R.to_simplified(w) == R.to_simplified(b):
            res.confirm = request[x:y] if known else w
            res.reason = "the request already has it: a confirmation"
            return res
        if known:
            word = request[x:y]
            left = not_negated([word] + others, a) if same_w else [word]
            if same_w and len(left) == len(others) + 1:
                left = others                    # nothing told apart by 「不是A」: it is the request's word that is wrong
            if word in left and same_w and len(left) <= len(others) and R.to_simplified(word) not in self.fresh:
                # 「不是小山，是小山」 for 武藏小杉: what the ear wrote is the other real name of that sound (武藏小山).
                # The ear writes it for either order of the two (「不是小杉，是小山」 too), and both are real: ask
                # which, the request's word first (2026-11-16: this was taken as a confirmation of 武藏小杉).
                # Not when the first half of this utterance just made it 武藏小杉 (fresh): then it is that correction
                out_ = [w for w in others if w not in left]
                return self._ask(res, word, [word] + out_, lang)
            if word in left or not others:
                # the request says a real name of that sound and what the ear wrote is none
                # (「不是高伟山，是高伟山」 for 高尾山): a confirmation, nothing changes
                res.confirm = word
                res.reason = "the request already has it: a confirmation"
                return res
            if len(left) == 1:
                return self._put(res, request, x, y, left[0], lang)
            return self._ask(res, word, left, lang)
        if same_w:
            heard = request[x:y] if others else w
            sa = R.to_simplified(a)
            if any(sa in R.to_simplified(o) for o in others):
                # 「不是大阪，是大阪」 for 大板: A as heard is itself a word of that sound (the ear writes the common one
                # both times), so it tells nothing apart, and the request is never changed into A: ask
                return self._ask(res, heard, others, lang)
            if len(others) == 1:
                return self._put(res, request, x, y, others[0], lang)     # e.g. homophone self-correction fallback
            if not others:
                # no lexicon word of that sound (「章先生」 for 「不是张先生，是张先生」): the word as heard is what she
                # asks about (「是『张先生』吗？」); an agreement then takes it (match_answer)
                return self._ask(res, w, [b], lang)
            return self._ask(res, heard, others, lang)
        return replace_with_b()

    def _entry_like(self, text: str, lang: str) -> str:
        """The one lexicon writing that reads exactly like ``text`` ("" when none or several, or when ``text`` is a
        short piece: 康 reads like 野洲)."""
        if not text or len(phones(text, lang)) < 6:
            return ""
        ws = list(dict.fromkeys(p.write(lang) for p in self.view.same_reading(text, lang)))
        return ws[0] if len(ws) == 1 else ""

    def _writing_checked(self, request: str, r: Resolution, lang: str) -> Resolution:
        """The result of words given by themselves (「そうじゃなくて、B」, a name said alone): B must be a writing.
        The ear's mix of kanji and kana where the request had kanji (徳川家安 -> 「徳がワイエヤス」, 武蔵小山 ->
        「無さしこすぎ」) is none, unless it is a lexicon writing (千駄ケ谷) or one dictionary word (変える): it is
        written as the one lexicon entry that reads exactly like it (「無さしこすぎ」 -> 武蔵小杉), else nothing
        changes (the turn goes on as an unresolved correction). Kana alone is a reading said clearly: written as
        the entry of that reading when there is one other than the request's word (むさしこすぎ -> 武蔵小杉), else it
        stays (にっぽんばし for 日本橋). Japanese only; forms that come with a description (「…と書いてB」「…のほうのB」)
        are left as they were."""
        if lang != "ja" or not (r.ok and r.old and r.new and _han(r.old) == r.old and _has_kana(r.new)):
            return r
        i = r.fixed.find(r.new)
        if i < 0:
            return r
        x, y, known = self._word_span(r.fixed, i, i + len(r.new), lang)
        units = [u for u in R.segment(r.fixed, lang) if u.start < i + len(r.new) and i < u.end]
        if known or (_han(r.new) and len(units) == 1 and not units[0].oov and units[0].pos
                     and units[0].pos[0] not in _EDGE):
            return r              # a lexicon writing / one dictionary word (a kanji stem with its okurigana)
        wr = self._entry_like(r.fixed[x:y], lang)
        if wr and wr != r.old:
            r2 = self._finish(Resolution(hint=r.hint, how=r.how), request, r.fixed[:x] + wr + r.fixed[y:],
                              x, x + len(wr), lang)
            if r2.ok:
                return r2
        # (fifth round) only a normalisation: whether the words are a writing is policy.verify's to say, on the
        # segment actually replaced (「そうじゃなくて、宮崎あおい」 is a reading of 葵; 「徳がワイエヤス」 is no writing)
        return r

    def _b_prefix_like_a(self, a: str, b: str, lang: str) -> str:
        """(r6) B ran on past the word (no punctuation in the transcript: 「是榆林我想住那边」): when a prefix of B as long
        as A (or one longer / shorter) is written unlike A and reads like A, that prefix is the word. B itself
        otherwise (「不是东京，是东京塔」 keeps 东京塔: its prefix is A as written)."""
        if not a or len(b) < len(a) + 2:
            return b
        try:
            ends = {u.end for u in R.segment(b, lang)}
            if lang == "zh":
                import jieba  # type: ignore
                k = 0
                for w in jieba.cut(b):
                    k += len(w)
                    ends.add(k)
        except Exception:  # noqa: BLE001
            return b
        for n in (len(a), len(a) + 1, len(a) - 1):
            if n < 1 or n >= len(b) - 1 or n not in ends:
                continue
            pre = b[:n]
            if R.to_simplified(pre) != R.to_simplified(a) and self._same_sound(pre, a, lang) and _runs_on(b[n:], lang):
                return pre
        return b

    def _a_in_request(self, request: str, a: str, lang: str) -> bool:
        """(r6) The named A is a span of the request as written (simplified), or a window that reads exactly like it."""
        rs = R.to_simplified(request)
        if len(rs) == len(request) and R.to_simplified(a) in rs:
            return True
        return self._window_like(request, a, lang) is not None

    def _window_like(self, request: str, word: str, lang: str) -> tuple[int, int] | None:
        """The request window that reads exactly like ``word`` (longest), or None. Japanese: unit windows and runs
        of kanji inside a unit (小杉 in 武蔵小杉)."""
        best = None
        wins = list(_windows(request, lang)) + (list(_char_windows(request)) if lang == "zh" else
                                                [x for x in _char_windows(request) if len(x[2]) >= 2 and _han(x[2]) == x[2]])
        for s0, e0, w in wins:
            if self._same_sound(w, word, lang) and (best is None or e0 - s0 > best[1] - best[0]):
                best = (s0, e0)
        return best

    def _options(self, heard: str, writes: list[str], lang: str) -> list[dict]:
        out = []
        for wr in writes[:3]:
            diff = [c for c in wr if all(c not in o for o in writes if o != wr)]
            dch = diff[-1] if diff else wr[-1]
            out.append({"write": wr, "char": dch, "describe": describe_char(dch, lang, avoid=[o for o in writes if o != wr])})
        return out

    def _resolve_restate(self, request: str, h: Hint, lang: str, res: Resolution) -> Resolution:
        u = h.text
        a, b = phones(u, lang), phones(request, lang)
        if not a or not b:
            res.reason = "no reading"
            return res
        d = R.phone_distance(tuple(R.normalize_phones(list(a))), tuple(R.normalize_phones(list(b))))
        if d > 0.3 or R.to_simplified(u) == R.to_simplified(strip_phrase(request, lang)):
            res.reason = f"not a restatement (d={d:.2f})"
            return res
        import difflib
        rq = strip_phrase(request, lang)
        sm = difflib.SequenceMatcher(a=rq, b=u, autojunk=False)
        ops = [o for o in sm.get_opcodes() if o[0] != "equal"]
        if not ops or len(ops) > 2:
            res.reason = "too many differences"
            return res
        i1, i2 = ops[0][1], ops[-1][2]
        j1, j2 = ops[0][3], ops[-1][4]
        if (i2 - i1) > 6 or (j2 - j1) > 6:
            res.reason = "difference too long"
            return res
        res.how = "restate"
        fixed = rq[:i1] + u[j1:j2] + rq[i2:]
        old_seg, new_seg = rq[i1:i2], u[j1:j2]
        # the changed words must be a real writing (lexicon), or a dictionary word / the same sound as what they
        # replace without turning kanji into kana (the ear's 「徳がワイエヤス」 for 徳川家安, 「し立と所管」 for 市立図書館,
        # reads the same). Failing that, words that read exactly like one lexicon entry are written as that entry
        # (「無さしこすぎ」 -> 武蔵小杉); anything else is not a restatement to act on
        span = (i1, i1 + (j2 - j1))
        x, y, known = self._word_span(fixed, span[0], span[1], lang)
        same = (tuple(R.normalize_phones(list(phones(fixed, lang)))) == tuple(R.normalize_phones(list(phones(rq, lang)))))
        script_ok = not (old_seg and _han(old_seg) == old_seg and _han(new_seg) != new_seg)
        if not known and not (script_ok and new_seg and (same or _dictionary_word(fixed, span[0], span[1], lang))):
            wr = self._entry_like(fixed[x:y], lang) if new_seg else ""
            if not wr:
                res.how = ""
                res.reason = "restated words are no known writing" + ("" if same else " and read otherwise") + (
                    "" if script_ok else " (kana for kanji)")
                return res
            fixed = fixed[:x] + wr + fixed[y:]
            span = (x, x + len(wr))
        return self._finish(res, rq, fixed, span[0], span[1], lang)

    # -- entry point
    def resolve(self, request: str, text: str, lang: str | None = None, hints: list[Hint] | None = None) -> Resolution:
        """The resolution of ``text`` against ``request``: the first hint whose candidate passes ``policy.verify``
        (the one check of every exit). A candidate the check voids ends the search (a stronger form was understood
        and is wrong: no weaker form may change the request instead)."""
        from .policy import is_echo, verify
        t0 = time.perf_counter()
        lang = lang if lang in ("ja", "zh") else R.detect_lang(text or request)
        if lang not in ("ja", "zh"):
            lang = "ja"
        hints = parse(text, lang) if hints is None else hints
        res = Resolution(reason="no hint")
        fallback: Resolution | None = None
        tried = []

        def done(r: Resolution) -> Resolution:
            r.ms = (time.perf_counter() - t0) * 1000
            r.hint = {**r.hint, "tried": tried, "lang": lang}
            return r

        if is_echo(request, text, lang):
            # invariant 1, before any path runs: words the request already has are no correction
            h0 = hints[0].to_dict() if hints else {}
            return done(verify(request, Resolution(hint=h0, ok=True, fixed=request), hints, text, lang, self))
        for h in hints:
            r = Resolution(hint=h.to_dict())
            try:
                if h.kind == "char":
                    r = (self._resolve_char_zh(request, h, r) if lang == "zh" else self._resolve_char_ja(request, h, r))
                elif h.kind == "replace":
                    r = self._resolve_replace(request, h, lang, r)
                elif h.kind == "phrase":
                    r = self._resolve_phrase(request, h.new, lang, r)
                    if h.pattern == "only_word":
                        r = self._writing_checked(request, r, lang)     # (a name said by itself must be a writing)
                elif h.kind == "restate":
                    r = self._resolve_restate(request, h, lang, r)
            except Exception as e:  # noqa: BLE001 - a resolver bug must not break the turn
                r = Resolution(hint=h.to_dict(), reason=f"{type(e).__name__}: {e}"[:120])
            if r.ok and h.kind == "char":
                # further character hints of the same utterance (「神仙的仙，台湾的台」) apply on top
                from .policy import dead_chars
                for h2 in hints[hints.index(h) + 1:]:
                    if h2.kind != "char" or h2.char == h.char or dead_chars([h2], lang, self, {}):
                        continue        # (a description that determines nothing is not chained on)
                    r2 = (self._resolve_char_zh(r.fixed, h2, Resolution(hint=h2.to_dict())) if lang == "zh"
                          else self._resolve_char_ja(r.fixed, h2, Resolution(hint=h2.to_dict())))
                    tried.append({"pattern": h2.pattern, "ok": r2.ok, "reason": r2.reason, "chained": True})
                    if r2.ok:
                        r = _merge(request, r, r2)
            proposed = bool(r.ok or r.confirm or r.ask)
            r = verify(request, r, hints, text, lang, self)
            tried.append({"pattern": h.pattern, "kind": h.kind, "ok": r.ok, "reason": r.reason,
                          "settled": bool(r.confirm or r.ask)})
            if proposed and not (r.ok or r.confirm or r.ask):
                return done(r)        # voided by the check: nothing weaker gets a say
            if r.ok:
                res = r
                fallback = None
                break
            res = r
            if r.confirm or r.ask:
                if h.kind == "replace" or r.reason.startswith("two real names"):
                    fallback = None
                    break   # 「不是A，是B」 decided "already right" / "ask": no weaker form may change the request
                if fallback is None:
                    fallback = r          # a character already right: kept unless another form resolves
        if fallback is not None and not res.ok:
            # (「吉凶の吉に、野原の野に、家族の家」 for 吉の家: 吉 and 家 are there, 野 is not - no confirmation)
            chars_failed = any(t.get("kind") == "char" and not t["ok"] and not t.get("settled") for t in tried)
            if lang == "ja" and (any(m.group("c") not in request and m.group("c") not in "字漢"
                                     for m in _JA_CHAR_ANY.finditer(text or ""))
                                 or _JA_SPELL_SEVERAL.search(text or "")):
                chars_failed = True          # (several characters joined by に: all would have to be there)
            if not chars_failed:
                res = fallback
        return done(res)


def _dictionary_word(text: str, s: int, e: int, lang: str) -> bool:
    """The words of ``text`` over [s, e) are dictionary words (Sudachi: no unknown word, no particle; jieba: a
    listed word): 「徳川家康」 for 徳川家安 is one, 「徳がワイエヤス」 is not."""
    if lang == "zh":
        jb = _jieba_freq()
        if jb is None:
            return False
        k = 0
        for w in jb.lcut(text, HMM=False):
            if k < e and s < k + len(w) and not (len(w) >= 2 and zh_freq(w) > 0):
                return False
            k += len(w)
        return True
    units = [u for u in R.segment(text, "ja") if u.start < e and s < u.end]
    if not units:
        return False
    return all(not u.oov and u.pos and u.pos[0] not in _EDGE and u.pos[0] != "補助記号" for u in units) and any(
        len(u.surface) >= 2 for u in units)


def _merge(request: str, r1: Resolution, r2: Resolution) -> Resolution:
    """r2 was resolved on r1.fixed: one resolution from the original request."""
    fixed = r2.fixed
    p = 0
    while p < min(len(request), len(fixed)) and request[p] == fixed[p]:
        p += 1
    q = 0
    while q < min(len(request), len(fixed)) - p and request[-1 - q] == fixed[-1 - q]:
        q += 1
    return Resolution(ok=True, fixed=fixed, old=request[p:len(request) - q], new=fixed[p:len(fixed) - q],
                      how=r1.how + "+" + r2.how, unique=r1.unique and r2.unique, hint=r1.hint,
                      alternatives=r1.alternatives + r2.alternatives)


def _word_freq_at(text: str, i: int) -> int:
    """jieba frequency of the word of ``text`` that holds position ``i`` (a misheard name is rarely a common word)."""
    jb = _jieba_freq()
    if jb is None:
        return 0
    k = 0
    for w in jb.lcut(text, HMM=False):
        if k <= i < k + len(w):
            return zh_freq(w)
        k += len(w)
    return 0


def _contains(hay: tuple[str, ...], needle: tuple[str, ...]) -> bool:
    if not hay or not needle or len(needle) > len(hay):
        return False
    n = len(needle)
    return any(hay[i:i + n] == needle for i in range(len(hay) - n + 1))

# (r6) where the B of a 「不是A，是B」 ends when A names a span of the request: a particle / title / sentence-final
# word after at least two characters (no part-of-speech cut: a name like 李有财 holds a verb-like character)
_CUT_ZH = re.compile(r"^(?P<b>.{2,}?)(?:先生|女士|小姐|老师|同学|阿姨|叔叔|的话|了|吧|呢|啊|呀|吗|嘛|啦)+$")
_CUT_JA = re.compile(r"^(?P<b>.{{2,}}?)(?:さん|さま|様|くん|君|ちゃん|先生|について|のこと|のほう|の方|です|でした|だよ|だね|だってば|だって)+$|"
                     r"^(?P<b2>.+?[{h}ァ-ヶー])(?:って|が|を|に|で|へ|は|も|と|だ|よ|ね)+$".format(h=HAN))


def _runs_on(rest: str, lang: str) -> bool:
    """(r6) What follows a name in B is the next clause run on (a pronoun / verb / adverb ...: 「…我想住那边」), not more
    of the name (「玉林火车站」 keeps 火车站)."""
    try:
        if lang == "zh":
            import jieba.posseg as ps  # type: ignore
            t = next(iter(ps.cut(rest)), None)
            return t is not None and t.flag[:1] in ("r", "v", "d", "c", "p", "u", "y", "a")
        us = R.segment(rest, "ja")
        return bool(us) and bool(us[0].pos) and us[0].pos[0] not in ("名詞", "接尾辞", "接頭辞")
    except Exception:  # noqa: BLE001
        return False


def _cut_particle(b: str, lang: str, keep: str = "") -> str:
    """``b`` without the particles / titles after it; a title the named A ends with too stays (「高尾さんじゃなくて高尾
    さんです」: B is 高尾さん, like A). A B that reads like the A it replaces is a whole name: kept (「藤田にこじゃなくて
    藤田にこる」 - に is no particle there)."""
    if keep and abs(len(b) - len(keep)) <= 1 and b != keep:
        from .policy import _near
        if _near(keep, b, lang):
            return b
    b = re.split(r"[、，,。！!？?\s]", b or "")[0] or b
    if lang == "ja":
        # (ja) up to the first particle / auxiliary unit: 「川端康成だった」「機構なんだけど」 -> the noun; の inside a name
        # (鬼滅の刃) stays
        try:
            units = R.segment(b, "ja")
        except Exception:  # noqa: BLE001
            units = []
        for k, u in enumerate(units):
            if k and u.pos and (u.pos[0] == "助動詞" or (u.pos[0] == "助詞" and b[u.start:u.end] != "の")):
                b = b[:u.start]
                break
    m = (_CUT_ZH if lang == "zh" else _CUT_JA).match(b or "")
    if not m:
        return b
    out = m.group("b") or m.groupdict().get("b2") or b
    rest = b[len(out):]
    if keep and rest:
        for k in range(len(rest), 0, -1):
            if keep.endswith(rest[:k]):
                return out + rest[:k]
    return out


# every top-level name (private ones too): repair/hint.py re-exports this module unchanged
__all__ = [k for k in list(globals()) if not k.startswith('__')]

