"""Place names that sound like a misheard one (``controller.harness.weather.suggest``, R2-E 2026-11-19).

The ear writes 纽约 (niǔyuē) as 纽克 and 洛杉矶 as 洛山; asked to "think of a similar-sounding name", the model looks
by Japanese on'yomi or by the shape of the characters (纽克 -> オークランド), not by the Chinese sound. So the code
does it: the misheard name is read in the language of the user's sentence and compared with the readings of a
fixed table of places, and only a close and unique match (or two equally exact ones) is offered.

* Table: ``data/places_v1.json`` (Japanese prefectures and major / tourist places, world cities, countries; zh /
  ja / en names; compiled by hand, see its ``source``).
* Chinese: hanzi -> toneless pinyin through ``data/hanzi_pinyin.txt`` (generated once with pypinyin, MIT: the serve
  environment does not have pypinyin). Syllables are compared after folding zh/z, ch/c, sh/s, l/n and the front /
  back nasals (an/ang, en/eng, in/ing); a syllable costs 0 (same), 0.5 (same initial or same final) or 1. Same
  syllable count only (北海 is not 北海道: a different real place); at most one syllable off in all (or two half
  off), the first syllable weighted 1.1, and a near (not same) sound must share a character with the misheard one.
* Japanese: kana only (katakana / hiragana against the table's katakana names), edit distance.
* English: letters, edit distance.

Pure functions; nothing here calls a model or the network.
"""

from __future__ import annotations

import functools
import json
import os
import re
import unicodedata
from typing import Any

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
INITIALS = ("zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "r", "z", "c", "s",
            "y", "w")
FOLD_INITIAL = {"zh": "z", "ch": "c", "sh": "s", "l": "n"}
FOLD_FINAL = {"ang": "an", "eng": "en", "ing": "in", "iang": "ian", "uang": "uan", "ong": "on"}
FIRST_WEIGHT = 1.1
SUFFIX_ZH = re.compile(r"(市|县|縣|州|省|区|區|都|府|県)$")
_HAN = re.compile(r"[㐀-䶿一-鿿]")
_KANA = re.compile(r"[ぁ-ゖァ-ヺー]")


@functools.cache
def _pinyin_table() -> dict[str, str]:
    out: dict[str, str] = {}
    with open(os.path.join(DATA, "hanzi_pinyin.txt"), encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            syl, chars = line.rstrip("\n").split(" ", 1)
            for ch in chars:
                out.setdefault(ch, syl)
    return out


@functools.cache
def places() -> tuple[dict[str, Any], ...]:
    with open(os.path.join(DATA, "places_v1.json"), encoding="utf-8") as f:
        rows = json.load(f)["places"]
    out = []
    for r in rows:
        zhs = r["zh"].split("/")
        out.append({**r, "zh": zhs[0], "zh_all": zhs})
    return tuple(out)


def pinyin(text: str) -> list[str] | None:
    """Hanzi string -> toneless syllables (None when a character has no reading in the table)."""
    t = _pinyin_table()
    out = []
    for ch in text:
        if ch not in t:
            return None
        out.append(t[ch])
    return out


def _split(syl: str) -> tuple[str, str]:
    for ini in INITIALS:
        if syl.startswith(ini) and len(syl) > len(ini):
            return ini, syl[len(ini):]
    return "", syl


def _fold(syl: str) -> tuple[str, str]:
    i, f = _split(syl)
    return FOLD_INITIAL.get(i, i), FOLD_FINAL.get(f, f)


def syllable_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    (ia, fa), (ib, fb) = _fold(a), _fold(b)
    if ia == ib and fa == fb:
        return 0.0
    if ia == ib or fa == fb:
        return 0.5
    return 1.0


def _lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _hira(s: str) -> str:
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


def key(s: str) -> str:
    """Comparison key of a name (NFKC, case-folded, spaces and dots removed)."""
    return _key(s)


def _key(s: str) -> str:
    return re.sub(r"[\s\-'.·・]", "", unicodedata.normalize("NFKC", s or "").casefold())


@functools.cache
def _exact_keys() -> frozenset[str]:
    ks = set()
    for p in places():
        for n in (*p["zh_all"], p["ja"], p["en"]):
            ks.add(_key(n))
    return frozenset(ks)


def in_table(name: str) -> bool:
    k = _key(name)
    return k in _exact_keys() or _key(SUFFIX_ZH.sub("", name or "")) in _exact_keys()


def mentions(text: str, name: str) -> bool:
    """``name`` occurs in ``text``: as written, or (hanzi) with the same pinyin in another script form (济宁 / 済寧)."""
    if key(name) and key(name) in key(text):
        return True
    sy = pinyin(name) if _HAN.search(name or "") else None
    if not sy:
        return False
    for run in re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]+", text or ""):
        py = [pinyin(ch)[0] if pinyin(ch) else "?" for ch in run]
        for i in range(len(py) - len(sy) + 1):
            if py[i:i + len(sy)] == sy:
                return True
    return False


def guess_lang(name: str, user_text: str = "") -> str:
    """The language to read ``name`` in: kana anywhere in the name or the user's sentence -> ja; hanzi -> zh;
    letters -> en."""
    if _KANA.search(name or "") or _KANA.search(user_text or ""):
        return "ja"
    if _HAN.search(name or ""):
        return "zh"
    return "en"


def _cands_zh(name: str, strict: bool) -> list[tuple[float, dict[str, Any]]]:
    name = SUFFIX_ZH.sub("", name) if len(name) > 2 else name
    sy = pinyin(name)
    if not sy or len(sy) < 2:
        return []
    out = []
    for p in places():
        best = None
        for zh in p["zh_all"]:
            if len(zh) != len(sy):
                continue
            py = pinyin(zh)
            if py is None:
                continue
            # the first syllable weighs a little more: on a tie the name that starts the same wins (纽克 -> 纽约,
            # not 捷克)
            cost = sum(syllable_cost(a, b) * (FIRST_WEIGHT if i == 0 else 1.0) for i, (a, b) in enumerate(zip(sy, py)))
            if strict and cost > 0:
                continue
            limit = 1.0
            if cost > limit:
                continue
            if cost > 0 and not (set(name) & set(zh)):
                continue                      # a near (not same) sound must share a character: 纽克 / 纽约
            best = cost if best is None else min(best, cost)
        if best is not None:
            out.append((best, p))
    return out


def _cands_edit(name: str, field: str, norm) -> list[tuple[float, dict[str, Any]]]:
    k = norm(name)
    if len(k) < 3:
        return []
    out = []
    for p in places():
        t = norm(p[field])
        if not t or abs(len(t) - len(k)) > 2:
            continue
        d = _lev(k, t)
        if d <= max(1, len(k) // 5):
            out.append((float(d), p))
    return out


PREFIX_COST = 0.3
# a longer name that only adds an administrative suffix is the same place, not a cut-off one (冈山 / 冈山市)
_ADMIN_TAIL = re.compile(r"^(市|县|縣|州|省|区|區|都|府|県|城)$|^(city|prefecture)$")


def _prefix_zh(name: str) -> list[tuple[float, dict[str, Any]]]:
    """Longer places whose first N syllables read the same as ``name`` (N >= 2 syllables; the place has N+1 or N+2,
    N+3 when N >= 4):
    the ear dropped the end (洛山 -> 洛杉矶, 北海 -> 北海道, 新加 -> 新加坡)."""
    sy = pinyin(name)
    if not sy or len(sy) < 2:
        return []
    out = []
    for p in places():
        for zh in p["zh_all"]:
            # N+1 or N+2 syllables; N+3 for a name of 4 or more (布宜诺斯 -> 布宜诺斯艾利斯)
            if not (len(sy) + 1 <= len(zh) <= len(sy) + (3 if len(sy) >= 4 else 2)) or _ADMIN_TAIL.match(zh[len(sy):]):
                continue
            py = pinyin(zh)
            if py is not None and all(syllable_cost(a, b) == 0 for a, b in zip(sy, py)):
                out.append((PREFIX_COST, p))
                break
    return out


def _prefix_edit(name: str, field: str, norm, min_len: int, max_extra: int) -> list[tuple[float, dict[str, Any]]]:
    k = norm(name)
    if len(k) < min_len:
        return []
    out = []
    for p in places():
        t = norm(p[field])
        if t and t != k and t.startswith(k) and len(t) - len(k) <= max_extra and not _ADMIN_TAIL.match(t[len(k):]):
            out.append((PREFIX_COST, p))
    return out


def suggest(name: str, lang: str, prefix: bool = False) -> list[dict[str, Any]]:
    """Places whose reading in ``lang`` is close to ``name``: [] when ``name`` itself is in the table, when nothing
    is close, or when the closest is not unique (two exact readings, 纽约 / 富山 for a 斧山, are both kept).

    ``prefix`` (weather.suggest_prefix, R3-G): a longer place whose beginning reads the same is a candidate too (cost
    0.3: after an exact same-length reading, before a near one); with one, near same-length readings (>= 0.5) are not
    offered (洛山 -> 洛杉矶, not 岚山). A name in the table itself (北海) gets prefix candidates only."""
    name = (name or "").strip()
    if not name:
        return []
    zh_path = lang == "zh" or (lang == "ja" and _HAN.search(name) and not _KANA.search(name))
    pre: list[tuple[float, dict[str, Any]]] = []
    if prefix:
        if zh_path:
            pre = _prefix_zh(SUFFIX_ZH.sub("", name) if len(name) > 2 else name)
        elif lang == "ja":
            pre = _prefix_edit(name, "ja", lambda s: _hira(_key(s)), 3, 4)
        else:
            pre = _prefix_edit(name, "en", lambda s: re.sub(r"[^a-z]", "", _key(s)), 4, 6)
    if in_table(name):
        cands = pre
    else:
        if zh_path:
            cands = _cands_zh(name, strict=(lang != "zh"))
        elif lang == "ja":
            cands = _cands_edit(name, "ja", lambda s: _hira(_key(s)))
        else:
            cands = _cands_edit(name, "en", lambda s: re.sub(r"[^a-z]", "", _key(s)))
        if pre:
            cands = [c for c in cands if c[0] < 0.5] + pre
    if not cands:
        return []
    cands.sort(key=lambda x: x[0])
    best = cands[0][0]
    top = [p for c, p in cands if c == best]
    if len(top) == 1 or (best == 0 and len(top) == 2):
        return [{"zh": p["zh"], "ja": p["ja"], "en": p["en"], "kind": p["kind"], "cost": best} for p in top]
    return []


def display(p: dict[str, Any], lang: str) -> str:
    """The name to say in the reply language (ja / zh / en)."""
    return p["ja"] if lang == "ja" else p["en"] if lang == "en" else p["zh"]


# ------------------------------------------------------------------ regions (weather.suggest_prefix, R3-G v3)
# Chinese provinces / regions (zh, ja); the table's countries and Japanese prefectures are added at first use
PROVINCES_ZH = ("北京", "天津", "上海", "重庆", "河北", "山西", "辽宁", "吉林", "黑龙江", "江苏", "浙江", "安徽", "福建", "江西",
                "山东", "河南", "湖北", "湖南", "广东", "海南", "四川", "贵州", "云南", "陕西", "甘肃", "青海", "台湾", "内蒙古",
                "广西", "西藏", "宁夏", "新疆", "香港", "澳门", "黒竜江", "遼寧", "江蘇", "広東", "陝西", "甘粛", "広西", "寧夏",
                "新疆ウイグル", "内モンゴル", "チベット")
# the region of some table places (北海 = 广西): used when the literal name is in the table itself
TABLE_REGION = {"北海": "广西", "大理": "云南", "丽江": "云南", "桂林": "广西", "三亚": "海南", "海口": "海南", "珠海": "广东",
                "东莞": "广东", "佛山": "广东", "深圳": "广东", "广州": "广东", "厦门": "福建", "福州": "福建", "青岛": "山东",
                "济南": "山东", "大连": "辽宁", "沈阳": "辽宁", "宁波": "浙江", "杭州": "浙江", "苏州": "江苏", "无锡": "江苏",
                "南京": "江苏", "成都": "四川", "昆明": "云南", "贵阳": "贵州", "南宁": "广西", "拉萨": "西藏", "台中": "台湾",
                "台南": "台湾", "高雄": "台湾", "台北": "台湾"}
_REGION_SUFFIX = re.compile(r"[\u3400-\u9fff\u30a0-\u30ffA-Za-z]{1,6}?(省|州|県|县|自治区|自治區|島|岛|都|府|道)")


@functools.cache
def _region_words() -> tuple[str, ...]:
    words = set(PROVINCES_ZH)
    for p in places():
        if p["kind"] in ("country", "pref"):
            words.update(x for x in (*p["zh_all"], p["ja"], p["en"]) if x)
    return tuple(sorted(words, key=len, reverse=True))


def region_in(text: str, name: str) -> str | None:
    """A country / region / province / prefecture word in ``text`` that is not ``name`` itself (nor contains it):
    the first one in the text, or None."""
    t = text or ""
    found: list[tuple[int, str]] = []
    for w in _region_words():
        i = t.find(w)
        if i >= 0 and not mentions(w, name) and not mentions(name, w):
            found.append((i, w))
    for m in _REGION_SUFFIX.finditer(t):
        w = m.group(0)
        if not mentions(w, name) and not mentions(name, w):
            found.append((m.start(), w))
    return min(found)[1] if found else None


def table_region(name: str) -> str | None:
    return TABLE_REGION.get(SUFFIX_ZH.sub("", name or "") or name)
