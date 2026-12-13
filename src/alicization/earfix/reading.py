"""Text -> coarse phones, comparable across Japanese, Chinese, English (and Hangul the ear sometimes emits).

The alphabet is deliberately coarse (romaji-like): vowels a i u e o; consonants
k g s z sh j ch ts t d n m h f b p r y w. Japanese kana map directly, kanji go through SudachiPy readings,
Chinese hanzi through pypinyin (initial/final tables below), English through letter names (acronyms) or a
crude spelling rule, Hangul by jamo decomposition. Length and gemination are dropped and a few diphthongs are
folded (ou -> o, ei -> e) so that 「しょう」 and "xiao", 「チュウニ」 and "zhong er" line up as well as a
coarse alphabet allows.

Optional libraries (all permissive): sudachipy + sudachidict_core (Apache-2.0), pypinyin (MIT), opencc (Apache-2.0),
jieba (MIT). Missing libraries degrade: the affected script yields no phones and `available()` says why; nothing
raises at import time.
"""
from __future__ import annotations

import functools
import re
import unicodedata
from dataclasses import dataclass, field

VOWELS = frozenset("aiueo")
PHONES = frozenset(["a", "i", "u", "e", "o", "k", "g", "s", "z", "sh", "j", "ch", "ts", "t", "d", "n", "m", "h", "f", "b", "p", "r", "y", "w"])

# --------------------------------------------------------------------------------------------- optional libraries


@functools.cache
def _sudachi():
    try:
        from sudachipy import Dictionary, SplitMode  # type: ignore
        return Dictionary(dict="core").create(), SplitMode.C
    except Exception as e:  # pragma: no cover - depends on the environment
        return e


@functools.cache
def _pypinyin():
    try:
        import pypinyin  # type: ignore
        return pypinyin
    except Exception as e:  # pragma: no cover
        return e


@functools.cache
def _opencc(conf: str):
    try:
        import opencc  # type: ignore
        return opencc.OpenCC(conf)
    except Exception as e:  # pragma: no cover
        return e


@functools.cache
def _jieba():
    try:
        import logging

        import jieba  # type: ignore
        import jieba.posseg  # type: ignore
        jieba.setLogLevel(logging.ERROR)
        jieba.dt.initialize()
        return jieba
    except Exception as e:  # pragma: no cover
        return e


def available() -> dict[str, str | None]:
    """Library -> None if usable, else the error text. Calling this loads the libraries."""
    out = {}
    for name, obj in (("sudachi", _sudachi()), ("pypinyin", _pypinyin()), ("opencc", _opencc("jp2t")),
                      ("jieba", _jieba())):
        out[name] = f"{type(obj).__name__}: {obj}" if isinstance(obj, Exception) else None
    return out


def to_simplified(text: str) -> str:
    """Japanese shinjitai / traditional -> simplified Chinese characters (identity when opencc is missing)."""
    a, b = _opencc("jp2t"), _opencc("t2s")
    if isinstance(a, Exception) or isinstance(b, Exception):
        return text
    return b.convert(a.convert(text))


# --------------------------------------------------------------------------------------------- scripts


def char_script(ch: str) -> str:
    o = ord(ch)
    if 0x3041 <= o <= 0x309F:
        return "kana"
    if 0x30A0 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF or 0xFF66 <= o <= 0xFF9D:
        return "kana"
    if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0xF900 <= o <= 0xFAFF or ch in "々〆ヶ":
        return "han"
    if 0xAC00 <= o <= 0xD7A3:
        return "hangul"
    if ch.isascii() and ch.isalpha():
        return "latin"
    if ch.isdigit():
        return "digit"
    return "other"


def detect_lang(text: str) -> str:
    """'ja' if any kana, else 'zh' if any hanzi, else 'ko' for Hangul, else 'en'."""
    scripts = {char_script(c) for c in text}
    if "kana" in scripts:
        return "ja"
    if "han" in scripts:
        return "zh"
    if "hangul" in scripts:
        return "ko"
    return "en"


# --------------------------------------------------------------------------------------------- kana

_KANA_ROWS = {
    "": "アイウエオ", "k": "カキクケコ", "s": "サシスセソ", "t": "タチツテト", "n": "ナニヌネノ", "h": "ハヒフヘホ",
    "m": "マミムメモ", "r": "ラリルレロ", "g": "ガギグゲゴ", "z": "ザジズゼゾ", "d": "ダヂヅデド", "b": "バビブベボ",
    "p": "パピプペポ",
}
_KANA: dict[str, list[str]] = {}
for _c, _row in _KANA_ROWS.items():
    for _v, _k in zip("aiueo", _row):
        _KANA[_k] = ([_c] if _c else []) + [_v]
_KANA.update({
    "シ": ["sh", "i"], "チ": ["ch", "i"], "ツ": ["ts", "u"], "フ": ["f", "u"], "ジ": ["j", "i"], "ヂ": ["j", "i"],
    "ヅ": ["z", "u"], "ヤ": ["y", "a"], "ユ": ["y", "u"], "ヨ": ["y", "o"], "ワ": ["w", "a"], "ヰ": ["i"], "ヱ": ["e"],
    "ヲ": ["o"], "ン": ["n"], "ヴ": ["b", "u"], "ヵ": ["k", "a"], "ヶ": ["k", "e"],
})
_SMALL_V = {"ァ": "a", "ィ": "i", "ゥ": "u", "ェ": "e", "ォ": "o"}
_SMALL_Y = {"ャ": "a", "ュ": "u", "ョ": "o"}


def _hira2kata(s: str) -> str:
    return "".join(chr(ord(c) + 0x60) if 0x3041 <= ord(c) <= 0x3096 else c for c in s)


def kana_phones(kana: str) -> list[str]:
    """Kana (either script) -> phones. Unknown characters are skipped."""
    out: list[str] = []
    for ch in unicodedata.normalize("NFKC", _hira2kata(kana)):
        if ch in _KANA:
            out.extend(_KANA[ch])
        elif ch in _SMALL_V:
            v = _SMALL_V[ch]
            if out and out[-1] in VOWELS:
                prev = out.pop()
                if not out or out[-1] in VOWELS:   # ウィ / イェ: the bare vowel turns into a glide
                    out.append("w" if prev == "u" else "y" if prev == "i" else prev)
            out.append(v)
        elif ch in _SMALL_Y:
            if out and out[-1] == "i":
                out.pop()
                if not (out and out[-1] in ("sh", "ch", "j")):
                    out.append("y")
            else:
                out.append("y")
            out.append(_SMALL_Y[ch])
        elif ch == "ヮ":
            if out and out[-1] in VOWELS:
                out.pop()
            out.extend(["w", "a"])
        elif ch == "ー":
            for p in reversed(out):
                if p in VOWELS:
                    out.append(p)
                    break
        # ッ (gemination) and anything else: dropped
    return out


# --------------------------------------------------------------------------------------------- pinyin

_PY_INITIALS = ["zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "r", "z",
                "c", "s", "y", "w"]
_PY_INIT_MAP = {"zh": "j", "ch": "ch", "sh": "sh", "l": "r", "j": "j", "q": "ch", "x": "sh", "z": "ts", "c": "ts",
                "r": "r", "y": "y", "w": "w"}
_PY_FINALS = {
    "a": "a", "o": "o", "e": "e", "ai": "a i", "ei": "e i", "ao": "a o", "ou": "o u", "an": "a n", "en": "e n",
    "ang": "a n", "eng": "e n", "ong": "o n", "er": "a", "i": "i", "ia": "i a", "ie": "i e", "iao": "i a o",
    "iu": "y u", "ian": "i e n", "in": "i n", "iang": "i a n", "ing": "i n", "iong": "y o n", "u": "u", "ua": "u a",
    "uo": "u o", "uai": "u a i", "ui": "u e i", "uan": "u a n", "un": "u n", "uang": "u a n", "ueng": "u e n",
    "v": "u", "ve": "u e", "van": "u e n", "vn": "u n", "ue": "u e", "n": "n", "ng": "n", "m": "m",
}
_PALATAL_MEDIAL = {"ia", "ie", "iao", "ian", "iang", "iong", "iu"}


def pinyin_syllable_phones(syl: str, tones: bool = False) -> list[str]:
    """One pinyin syllable in TONE3 form ('xiao1', 'lv4', 'er2') -> phones (+ a tone token 'T1'..'T5')."""
    syl = syl.lower().replace("ü", "v").replace("u:", "v")
    tone = ""
    if syl and syl[-1].isdigit():
        tone, syl = syl[-1], syl[:-1]
    init = next((i for i in _PY_INITIALS if syl.startswith(i) and len(syl) > len(i)), "")
    fin = syl[len(init):]
    out: list[str] = []
    if init in ("y", "w"):
        # y/w spellings: yi, ya, you, yu, yuan, wu, wo, wei ...
        if init == "y":
            if fin.startswith("i"):
                fin = fin  # yi, yin, ying -> i...
            elif fin.startswith("u"):
                fin = "v" + fin[1:]
                out.append("y")
            else:
                out.append("y")
        else:
            if not fin.startswith("u"):
                out.append("w")
    elif init:
        out.append(_PY_INIT_MAP.get(init, init))
    if init in ("j", "q", "x") and fin.startswith("u"):
        fin = "v" + fin[1:]
    if init in ("j", "q", "x") and fin in _PALATAL_MEDIAL:
        rest = _PY_FINALS[fin].split()
        out.extend(rest[1:] if rest[0] in ("i", "y") else rest)   # xiao -> sh a o (like しょう)
    elif fin == "i" and init in ("z", "c", "s"):
        out.append("u")                                          # zi/ci/si ~ ず/つ/す
    else:
        mapped = _PY_FINALS.get(fin)
        if mapped is None:
            out.extend(c for c in fin if c in VOWELS)
        else:
            out.extend(mapped.split())
    if tones and tone:
        out.append("T" + tone)
    return out


# --------------------------------------------------------------------------------------------- hangul

_HG_INIT = ["k", "k", "n", "t", "t", "r", "m", "p", "p", "s", "s", "", "j", "j", "ch", "k", "t", "p", "h"]
_HG_INIT[0], _HG_INIT[3], _HG_INIT[7] = "g", "d", "b"
_HG_VOW = ["a", "e", "ya", "ye", "o", "e", "yo", "ye", "o", "wa", "we", "we", "yo", "u", "wo", "we", "wi", "yu", "u",
           "ui", "i"]
_HG_FIN = ["", "k", "k", "k", "n", "n", "n", "t", "r", "r", "r", "r", "r", "r", "r", "r", "n", "p", "p", "t", "t",
           "n", "t", "t", "k", "t", "p", "t"]


def hangul_phones(text: str) -> list[str]:
    out: list[str] = []
    for ch in text:
        o = ord(ch) - 0xAC00
        if not 0 <= o < 11172:
            continue
        i, v, f = o // 588, (o % 588) // 28, o % 28
        ini, vow = _HG_INIT[i], _HG_VOW[v]
        if ini == "s" and vow.startswith("i"):
            ini = "sh"
        if ini:
            out.append(ini)
        out.extend(_split_roman(vow))
        if _HG_FIN[f]:
            out.append(_HG_FIN[f])
    return out


# --------------------------------------------------------------------------------------------- english

_LETTER_KANA = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", [
    "エー", "ビー", "シー", "ディー", "イー", "エフ", "ジー", "エイチ", "アイ", "ジェー", "ケー", "エル", "エム", "エヌ", "オー",
    "ピー", "キュー", "アール", "エス", "ティー", "ユー", "ブイ", "ダブリュー", "エックス", "ワイ", "ゼット"]))


def _split_roman(s: str) -> list[str]:
    out, i = [], 0
    while i < len(s):
        two = s[i:i + 2]
        if two in ("sh", "ch", "ts"):
            out.append(two)
            i += 2
            continue
        c = s[i]
        if c in PHONES:
            out.append(c)
        i += 1
    return out


_EN_RULES = [("tion", "shon"), ("sion", "shon"), ("ph", "f"), ("th", "s"), ("ck", "k"), ("qu", "kw"), ("x", "ks"),
             ("ee", "i"), ("oo", "u"), ("ea", "i"), ("ou", "au"), ("wh", "w"), ("gh", ""), ("v", "b"), ("l", "r"),
             ("c(?=[eiy])", "s"), ("c", "k"), ("q", "k"), ("y$", "i"), ("y(?=[^aeiou])", "i"), ("e$", "")]


def english_phones(word: str) -> list[str]:
    """Acronyms (all caps, <= 5 letters) as Japanese letter names; other words by a crude spelling rule."""
    if word.isupper() and len(word) <= 5:
        return kana_phones("".join(_LETTER_KANA.get(c, "") for c in word))
    w = word.lower()
    for pat, rep in _EN_RULES:
        w = re.sub(pat, rep, w)
    w = re.sub(r"(.)\1", r"\1", w)
    return _split_roman(w)


# --------------------------------------------------------------------------------------------- normalisation


def normalize_phones(phones: list[str]) -> list[str]:
    """Coarse folding shared by every language: drop repeats (long vowels), ou -> o, ei -> e."""
    out: list[str] = []
    for p in phones:
        if out and p == out[-1] and p in VOWELS:
            continue
        if out and p == "u" and out[-1] == "o":
            continue
        if out and p == "i" and out[-1] == "e":
            continue
        out.append(p)
    return out


# --------------------------------------------------------------------------------------------- segmentation


@dataclass
class Unit:
    """A piece of the input with its own reading. `start`/`end` are character offsets into the input text."""
    surface: str
    start: int
    end: int
    phones: list[str]
    lang: str
    pos: tuple[str, ...] = ()
    oov: bool = False
    meta: dict = field(default_factory=dict)


def _runs(text: str):
    """Split into runs of the same script group: 'jp' (kana + han + ー), 'hangul', 'latin', 'digit', 'other'."""
    i, n = 0, len(text)
    while i < n:
        s = char_script(text[i])
        g = "jp" if s in ("kana", "han") or text[i] == "ー" else s
        j = i + 1
        while j < n:
            s2 = char_script(text[j])
            g2 = "jp" if s2 in ("kana", "han") or text[j] == "ー" else s2
            if g2 != g:
                break
            j += 1
        yield g, i, j
        i = j


def _ja_units(run: str, base: int) -> list[Unit]:
    tok = _sudachi()
    if isinstance(tok, Exception):
        # Without Sudachi, kana still reads; kanji does not.
        units = []
        for k, ch in enumerate(run):
            ph = kana_phones(ch) if char_script(ch) == "kana" or ch == "ー" else []
            units.append(Unit(ch, base + k, base + k + 1, ph, "ja", meta={"unread": not ph}))
        return units
    tokenizer, mode = tok
    units = []
    for m in tokenizer.tokenize(run, mode):
        surf = m.surface()
        reading = m.reading_form()
        if not reading or reading == "キゴウ":
            reading = surf
        units.append(Unit(surf, base + m.begin(), base + m.end(), kana_phones(reading), "ja",
                          pos=tuple(m.part_of_speech()[:3]), oov=m.is_oov()))
    return units


def _zh_units(run: str, base: int, tones: bool) -> list[Unit]:
    pp = _pypinyin()
    units = []
    if isinstance(pp, Exception):
        for k, ch in enumerate(run):
            units.append(Unit(ch, base + k, base + k + 1, [], "zh", meta={"unread": True}))
        return units
    simp = to_simplified(run)
    if len(simp) != len(run):
        simp = run
    # pypinyin returns one item per hanzi; kana inside a zh run (rare) is read as kana.
    chars = _zh_char_units(run, simp, base, tones, pp)
    jb = _jieba()
    if isinstance(jb, Exception) or len(chars) != len(run):
        return chars
    # group characters into jieba words so windows start and end on word boundaries
    out, k = [], 0
    for w in jb.lcut(run, HMM=False):
        part = chars[k:k + len(w)]
        k += len(w)
        if not part:
            continue
        ph = [p for u in part for p in u.phones]
        out.append(Unit(w, part[0].start, part[-1].end, ph, "zh",
                        meta={"pinyin": " ".join(u.meta.get("pinyin", "") for u in part)}))
    return out


def _zh_char_units(run: str, simp: str, base: int, tones: bool, pp) -> list[Unit]:
    units = []
    k = 0
    while k < len(run):
        ch = run[k]
        if char_script(ch) == "han":
            j = k
            while j < len(run) and char_script(run[j]) == "han":
                j += 1
            sy = pp.lazy_pinyin(simp[k:j], style=pp.Style.TONE3, neutral_tone_with_five=True, errors="ignore")
            if len(sy) != j - k:   # should not happen; fall back to per-char
                sy = [(pp.lazy_pinyin(c, style=pp.Style.TONE3, neutral_tone_with_five=True) or [""])[0]
                      for c in simp[k:j]]
            for off, s in enumerate(sy):
                units.append(Unit(run[k + off], base + k + off, base + k + off + 1,
                                  pinyin_syllable_phones(s, tones=tones), "zh", meta={"pinyin": s}))
            k = j
        else:
            units.append(Unit(ch, base + k, base + k + 1, kana_phones(ch), "zh"))
            k += 1
    return units


def warmup() -> dict[str, str | None]:
    """Load the optional libraries and dictionaries now (the first call otherwise takes ~2 s)."""
    st = available()
    segment("アリスは東京にいる", "ja")
    segment("爱丽丝在东京", "zh")
    return st


def segment(text: str, lang: str | None = None, *, tones: bool = False) -> list[Unit]:
    """Text -> readable units. `lang` decides how hanzi runs are read ('ja' via Sudachi, 'zh' via pypinyin);
    None picks by `detect_lang`. Punctuation and spaces produce no unit."""
    lang = lang or detect_lang(text)
    text = unicodedata.normalize("NFKC", text) if lang != "ja" else text
    units: list[Unit] = []
    for g, i, j in _runs(text):
        run = text[i:j]
        if g == "jp":
            if lang == "zh" and not any(char_script(c) == "kana" for c in run):
                units.extend(_zh_units(run, i, tones))
            elif lang == "zh":
                # a run mixing kana and hanzi inside zh text: read the hanzi as Chinese, kana as kana
                units.extend(_zh_units(run, i, tones))
            else:
                units.extend(_ja_units(run, i))
        elif g == "hangul":
            for k, ch in enumerate(run):
                units.append(Unit(ch, i + k, i + k + 1, hangul_phones(ch), "ko"))
        elif g == "latin":
            units.append(Unit(run, i, j, english_phones(run), "en"))
        elif g == "digit":
            units.append(Unit(run, i, j, [], lang, meta={"unread": True}))
    return units


def to_phones(text: str, lang: str | None = None, *, tones: bool = False, normalize: bool = True) -> list[str]:
    """Text -> coarse phones. Kana is read as kana in every language; hanzi by `lang` (default: detected)."""
    ph: list[str] = []
    for u in segment(text, lang, tones=tones):
        ph.extend(u.phones)
    if not normalize:
        return ph
    if tones:
        # keep tone tokens out of the folding
        out: list[str] = []
        for p in ph:
            if p.startswith("T"):
                out.append(p)
            else:
                prev = next((q for q in reversed(out) if not q.startswith("T")), None)
                if prev is not None and ((p == prev and p in VOWELS) or (p == "u" and prev == "o")
                                         or (p == "i" and prev == "e")):
                    continue
                out.append(p)
        return out
    return normalize_phones(ph)


def reading_phones(reading: str, lang: str) -> list[str]:
    """A stored reading -> phones: kana for ja, space-separated pinyin (TONE3 or plain) for zh, else spelling."""
    if lang == "zh" and re.fullmatch(r"[a-zA-Züv:0-9 ]+", reading.strip()):
        ph = []
        for s in reading.split():
            ph.extend(pinyin_syllable_phones(s))
        return normalize_phones(ph)
    return to_phones(reading, lang)


# --------------------------------------------------------------------------------------------- distance

# Prefilter classes: every _CLOSE pair (cost .4) is inside one class, so a cross-class substitution costs >= .6
# and an insertion / deletion >= .5. Class-level weighted distance (in-class 0, cross 0.6, indel 0.5) is then a
# lower bound of phone_distance's numerator, which makes the prefilter exact.
_CLASSES = [("a",), ("i", "e", "y"), ("u", "o", "w"), ("s", "sh", "z", "j", "ch", "ts"), ("k", "g"), ("t", "d"),
            ("p", "b"), ("n", "m"), ("r",), ("h", "f")]
CLASS_SUB, CLASS_INDEL = 0.6, 0.5
PHONE_CLASS = {p: k for k, grp in enumerate(_CLASSES) for p in grp}
_CLOSE = {frozenset(x) for x in [("o", "u"), ("e", "i"), ("k", "g"), ("t", "d"), ("p", "b"), ("n", "m"), ("h", "f"),
                                 ("s", "sh"), ("s", "z"), ("sh", "j"), ("sh", "ch"), ("j", "ch"), ("z", "j"),
                                 ("ts", "ch"), ("ts", "s"), ("ts", "z"), ("y", "i"), ("w", "u")]}
_MID = {frozenset(x) for x in [("a", "e"), ("a", "o"), ("e", "o"), ("i", "u"), ("r", "d"), ("r", "n"), ("sh", "z"),
                               ("ch", "z"), ("s", "j"), ("s", "ch"), ("ts", "j"), ("ts", "sh"), ("h", "k"), ("b", "m"),
                               ("t", "ts"), ("d", "z"), ("w", "b"), ("y", "j")]}
_SOFT_INDEL = {"y": 0.5, "w": 0.5, "h": 0.6, "n": 0.6, "u": 0.6, "i": 0.7}


def sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    k = frozenset((a, b))
    if k in _CLOSE:
        return 0.4
    if k in _MID:
        return 0.6
    if (a in VOWELS) == (b in VOWELS):
        return 0.8
    return 1.0


def indel_cost(p: str) -> float:
    return _SOFT_INDEL.get(p, 1.0)


_TONES = ("T1", "T2", "T3", "T4", "T5")
_PHONE_LIST = sorted(PHONES) + list(_TONES)
PHONE_ID = {p: k for k, p in enumerate(_PHONE_LIST)}


def _sub_any(a: str, b: str) -> float:
    ta, tb = a.startswith("T"), b.startswith("T")
    if ta or tb:
        return 0.0 if a == b else (0.3 if ta and tb else 1.0)
    return sub_cost(a, b)


_SUB = [[_sub_any(a, b) for b in _PHONE_LIST] for a in _PHONE_LIST]
_INDEL = [0.3 if p.startswith("T") else indel_cost(p) for p in _PHONE_LIST]
MIN_SUB, MIN_INDEL = 0.4, 0.5   # lower bounds (without tones) used by the prefilter in match._Index


def phone_string(phones) -> str:
    """Phones -> one character per phone (for C-level prefilters). Tone tokens are dropped."""
    return "".join(chr(0x61 + PHONE_ID[p]) for p in phones if p in PHONE_ID and not p.startswith("T"))


@functools.lru_cache(maxsize=200_000)
def phone_distance(a: tuple[str, ...], b: tuple[str, ...]) -> float:
    """Weighted edit distance normalised by the longer length (0 = same reading, ~1 = unrelated).
    Tone tokens ('T1'..'T5') cost .3 to substitute / insert / delete."""
    if not a and not b:
        return 0.0
    if not a or not b:
        return 1.0
    ia = [PHONE_ID[p] for p in a]
    ib = [PHONE_ID[q] for q in b]
    ind_b = [_INDEL[j] for j in ib]
    prev = [0.0]
    for c in ind_b:
        prev.append(prev[-1] + c)
    for i in ia:
        dp = _INDEL[i]
        row = _SUB[i]
        cur = [prev[0] + dp]
        for j, jj in enumerate(ib):
            x = prev[j] + row[jj]
            y = prev[j + 1] + dp
            z = cur[j] + ind_b[j]
            cur.append(x if x <= y and x <= z else (min(y, z)))
        prev = cur
    return prev[-1] / max(len(a), len(b))


def dual_string(phones) -> str:
    """Two characters per phone: its class, then the phone itself. Levenshtein over these strings with insertion /
    deletion .25 and substitution .3 per character costs <= .3 for an in-class substitution, .6 for a cross-class
    one and .5 for a phone insertion / deletion, so it is a lower bound of phone_distance's numerator that
    rapidfuzz computes in C (used by match._Index)."""
    return "".join(chr(0x41 + PHONE_CLASS.get(p, 25)) + chr(0x61 + PHONE_ID[p]) for p in phones
                   if p in PHONE_ID and not p.startswith("T"))


def class_string(phones) -> str:
    """Phones -> one character per phone class (used to prefilter candidates quickly)."""
    return "".join(chr(0x41 + PHONE_CLASS.get(p, 25)) for p in phones if not p.startswith("T"))
