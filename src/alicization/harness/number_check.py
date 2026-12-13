"""Numbers said in an announcement, checked against the search result they announce (stale_results.number_check).

The model rewrites the result's Arabic numerals as spoken words and sometimes gets them wrong (286.14 Singapore
dollars said as 「两千八百多新币」, 213.12 as 一百一十三点一二, 79% as 「七九」) or adds a number the result does not have.
``extract`` turns what a reply says (Arabic, Chinese / Japanese numerals, English number words, 「两千八百多」-style round
figures) back into values; ``judge`` compares them with the result's numbers; ``NumberGuard`` applies it clause by
clause while a reply streams. Measured on NUMREAD-v1 (experiment notes: calibration notes).

Rules: a number equal to a result number rounded, floored or ceiled to >= 2 significant digits is fine (12,485 ->
一万二千多); the 12-hour clock, 割 / 成 / N折 and a rate 0.672 said as a percentage are fine; CJK digits read one by one
(「七九」) are a misreading except before 年; integers <= 2, ordinals and 「一两个」-style vague counts are not checked.
A number not in the result is allowed when the query, the original question or the clock line has it.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

FW = str.maketrans("０１２３４５６７８９．，％：", "0123456789.,%:")
DIG = {"〇": 0, "零": 0, "一": 1, "二": 2, "两": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8,
       "九": 9, "壱": 1, "弐": 2, "参": 3}
SMALL_UNIT = {"十": 10, "拾": 10, "百": 100, "千": 1000, "仟": 1000}
BIG_UNIT = {"万": 10_000, "萬": 10_000, "亿": 100_000_000, "億": 100_000_000, "兆": 10**12}
NUMCH = "0123456789" + "".join(DIG) + "".join(SMALL_UNIT) + "".join(BIG_UNIT)
APPROX_AFTER = ("多", "余", "餘", "左右", "上下", "前後", "ほど", "くらい", "ぐらい", "強", "弱", "近く", "以上", "超")
APPROX_BEFORE = ("约", "約", "大约", "大概", "近", "超过", "およそ", "ほぼ", "about", "around", "roughly", "nearly",
                 "almost", "over", "more than", "some", "approximately")
# single-character CJK numerals that are words, not quantities
CJK_WORDS = re.compile(
    r"(?<![0-9〇零一二两三四五六七八九十百千万萬亿億点點.])(?:一下|一点(?![半\d〇一二三四五六七八九十]|钟|分)|一起|一般|一定|一些|一直|一样|一句|一番|一緒|一度|一応|一旦|一面|一切|一方|一部|"
    r"一时|一時的|一瞬|一层|一口|一边|一路|一向|一共|一律|一致|一体|一生|一体|一流|一言|一人で|一つ|一会|一眼|一份|一趟|"
    r"统一|唯一|万一|万全|万能|万事|千万(?=别|不|要)|一刻|一手|一心|一气|一片|一阵|一套|一家人|一下子|一看|一查|一搜|"
    r"三星级?|四星级?|五星级?|三連休|四季|七夕|十分|百货|百貨|千葉|八王子|九州|四国|三重|万博|千代田|六本木|"
    r"一歩|一応|一番|一回り|一つ一つ|一つずつ|一点一点|一言|七七八八|三三两两|一模一样|十全十美|一石二鳥|一举两得|乱七八糟|"
    r"不三不四|五花八门|五颜六色|千差万別|千变万化|万万|一長一短|二度と|一言二言|再三|三言两语|千载难逢)")
VAGUE = re.compile(r"(?:一两|两三|二三|三四|四五|五六|六七|七八|八九|一二|数|几|幾)(?=[个個家位种種次回件条條天日年人台本枚つ十百千万])")
ORDINAL = re.compile(r"第\s*[0-9〇一二三四五六七八九十百]+|[0-9〇一二三四五六七八九十]+\s*(?:番目|つ目|位(?=に|で|の|は))")
TIME_CJK = re.compile(
    r"(上午|下午|中午|晚上|早上|凌晨|午前|午後|夕方|夜)?\s*"
    r"([0-9〇一二三四五六七八九十两]{1,3})\s*[点點時时]"
    r"(?:\s*(半)|\s*([0-9〇一二三四五六七八九十]{1,3})\s*分)?")
TIME_COLON = re.compile(r"(?<![\d.])(\d{1,2}):(\d{2})(?:\s*([ap]\.?m\.?))?", re.I)
PCT_PREFIX = re.compile(r"百分之")
_N = r"[0-9〇零一二两三四五六七八九十百千万]+"
COMPOUND = re.compile(rf"(?P<a>{_N})(?P<u1>[割成])(?P<b>[0-9〇零一二三四五六七八九十]{{1,3}})(?P<u2>分|パーセント)?(?![0-9〇零一二三四五六七八九十百千万])"
                      rf"|(?P<a2>{_N})(?:[ァ-ヶー]{{0,8}}?)(?P<u3>円|ドル|美元)(?P<b2>[0-9〇零一二三四五六七八九十]{{1,3}})(?P<u4>銭|セント|美分)")
ZHE = re.compile(r"([0-9〇一二三四五六七八九]{1,2})折")
MALFORMED = re.compile(r"[一二三四五六七八九][十百千][一二三四五六七八九]{2,}")

EN_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())}
EN_TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
EN_SCALES = {"hundred": 100, "thousand": 1000, "million": 10**6, "billion": 10**9, "trillion": 10**12}
EN_WORD = re.compile(r"[A-Za-z]+")


@dataclass
class Num:
    value: float
    raw: str
    pos: int
    approx: bool = False
    digitseq: bool = False          # CJK digits read one by one, no 十百千 ("七九")
    tag: str = ""                   # "pct10" (割 / 成), "time_h", "time_m", "year", ...
    extra: dict = field(default_factory=dict)


def _small(s: str) -> float | None:
    """< 10000 part: CJK with 千百十 units, Arabic digits, or a mix like 2千."""
    if not s:
        return 0
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return float(s)
    total, cur = 0.0, None
    i = 0
    while i < len(s):
        ch = s[i]
        m = re.match(r"\d+(?:\.\d+)?", s[i:])
        if m:
            cur = float(m.group(0))
            i += len(m.group(0))
            continue
        if ch in DIG:
            cur = DIG[ch]
        elif ch in SMALL_UNIT:
            total += (1 if cur is None else cur) * SMALL_UNIT[ch]
            cur = None
        else:
            return None
        i += 1
    if cur is not None:
        total += cur
    return total


def cjk_value(s: str) -> tuple[float | None, bool]:
    """Value of a numeral run (CJK, Arabic or mixed, 点 / . decimals). Returns (value, digitseq)."""
    s = s.replace(",", "")
    if not s:
        return None, False
    if s.startswith(".") and s[1:].isdigit():
        return float("0" + s), False
    if s[-1] in BIG_UNIT and any(c in s for c in "点點."):
        v, _ = cjk_value(s[:-1])
        return (None if v is None else v * BIG_UNIT[s[-1]]), False
    if len(s) == 2 and s[0] in "零〇" and s[1] in DIG:
        return float(DIG[s[1]]), False
    dec = ""
    for sep in ("点", "點"):
        if sep in s:
            s, dec = s.split(sep, 1)
            break
    if all(c in DIG for c in s) and len(s) >= 2 and not dec:
        return float("".join(str(DIG[c]) for c in s)), True
    if re.fullmatch(r"\d+\.\d+.*", s) and not any(c in BIG_UNIT for c in s):
        pass
    total = 0.0
    rest = s
    for unit, mult in (("兆", 10**12), ("亿", 10**8), ("億", 10**8), ("万", 10**4), ("萬", 10**4)):
        if unit in rest:
            head, rest = rest.split(unit, 1)
            v = (cjk_value(head)[0] if any(c in BIG_UNIT for c in head) else _small(head)) if head else 1
            if v is None:
                return None, False
            total += v * mult
    if rest:
        # "2万8" style: a bare digit after a big unit means the next lower unit (两万八 = 28000)
        v = _small(rest)
        if v is None:
            return None, False
        if total and len(rest) == 1 and rest in DIG and total >= 10_000:
            unit = 10**int(math.log10(total) - 1)
            v = v * unit
        total += v
    if dec:
        if all(c in DIG for c in dec):
            total += float("0." + "".join(str(DIG[c]) for c in dec))
        elif re.fullmatch(r"\d+", dec):
            total += float("0." + dec)
        else:
            return None, False
    return total, False


RUN = re.compile(
    r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[万萬亿億兆千](?:[0-9〇一二三四五六七八九十百千]+)?)*"
    r"|[〇零一二两兩三四五六七八九十百千万萬亿億兆0-9]+(?:[点點][〇零一二三四五六七八九0-9]+[万萬亿億兆]?)?"
    r"|(?<![\d.])\.\d+")


# stale_results.number_decimal_forms: 「三点二万亿」 (two big units after a 点 decimal: 3.2 x 万 x 亿) is one number
RUN_WIDE = re.compile(RUN.pattern.replace("[点點][〇零一二三四五六七八九0-9]+[万萬亿億兆]?", "[点點][〇零一二三四五六七八九0-9]+[万萬亿億兆]{0,2}"))
assert RUN_WIDE.pattern != RUN.pattern


def _approx_near(text: str, a: int, b: int) -> bool:
    before = text[max(0, a - 8):a].lower()
    after = text[b:b + 3]
    return any(before.rstrip().endswith(w) for w in APPROX_BEFORE) or any(after.startswith(w) for w in APPROX_AFTER)


def _en_numbers(text: str, out: list[Num]) -> None:
    toks = [(m.group(0).lower(), m.start(), m.end()) for m in EN_WORD.finditer(text)]
    i = 0
    while i < len(toks):
        w, a, _ = toks[i]
        if w not in EN_UNITS and w not in EN_TENS and w != "a" and not (
                w == "point" and i + 1 < len(toks) and toks[i + 1][0] in EN_UNITS):
            i += 1
            continue
        if w == "a" and not (i + 1 < len(toks) and toks[i + 1][0] in ("hundred", "thousand", "million", "billion")):
            i += 1
            continue
        total, cur, j, dec, end = 0, 0, i, "", toks[i][2]
        seen = False
        while j < len(toks):
            t, _, e = toks[j]
            gap = text[toks[j - 1][2]:toks[j][1]] if j > i else ""
            if j > i and gap.strip() not in ("", "-", "and", ","):
                break
            if t in EN_UNITS:
                if cur % 10 or (cur and cur < 20):
                    break                      # "five six": two numbers
                cur += EN_UNITS[t]; seen = True
            elif t in EN_TENS:
                if cur % 100:
                    break                      # "eleven thirty" (a clock time): two numbers
                cur += EN_TENS[t]; seen = True
            elif t == "a" and j == i:
                cur = 1
            elif t == "hundred":
                cur = (cur or 1) * 100; seen = True
            elif t in ("thousand", "million", "billion", "trillion"):
                total += (cur or 1) * EN_SCALES[t]; cur = 0; seen = True
            elif t == "and" and j > i:
                pass
            elif t == "point" and (seen or j == i):
                k = j + 1
                while k < len(toks) and toks[k][0] in EN_UNITS and EN_UNITS[toks[k][0]] < 10:
                    dec += str(EN_UNITS[toks[k][0]]); k += 1
                if dec:
                    e = toks[k - 1][2]; j = k - 1
                else:
                    break
            else:
                break
            end = e
            j += 1
        if seen or dec:
            v = total + cur + (float("0." + dec) if dec else 0)
            raw = text[a:end]
            after = text[end:end + 12].lower()
            if re.match(r"\s*(percent|per cent)", after):
                tag = "pct"
            else:
                tag = ""
            out.append(Num(v, raw, a, approx=_approx_near(text, a, end), tag=tag))
            i = j
        else:
            i += 1
    # "1.2 million" etc. handled in Arabic pass; "twenty-nine" handled above


_KANA = sorted([("きゅう", "九"), ("じゅう", "十"), ("ひゃく", "百"), ("びゃく", "百"), ("ぴゃく", "百"), ("せん", "千"),
                ("ぜん", "千"), ("まん", "万"), ("おく", "億"), ("いち", "一"), ("いっ", "一"), ("さん", "三"), ("よん", "四"),
                ("ろく", "六"), ("ろっ", "六"), ("なな", "七"), ("しち", "七"), ("はち", "八"), ("はっ", "八"),
                ("れい", "〇"), ("ぜろ", "〇"), ("てん", "点"), ("に", "二"), ("ご", "五"), ("し", "四"), ("く", "九")],
               key=lambda x: -len(x[0]))


def kana_numerals(t: str) -> str:
    """Hiragana number readings (ななじゅうごパーセント) -> kanji (七十五パーセント): a run of >= 2 reading tokens with a
    unit (十百千万億) or 点 in it; single kana (に, ご, し) are particles too often to be read alone."""
    out, i = [], 0
    while i < len(t):
        j, toks = i, []
        while j < len(t):
            for k, v in _KANA:
                if t.startswith(k, j):
                    toks.append(v)
                    j += len(k)
                    break
            else:
                break
        if len(toks) >= 2 and any(x in "十百千万億点" for x in toks) and not toks[0] in "十百千万億点" + "" or (
                len(toks) >= 2 and toks[0] in "十百千" and any(x in "一二三四五六七八九" for x in toks)):
            out.append("".join(toks))
            i = j
        else:
            out.append(t[i])
            i += 1
    return "".join(out)


# stale_results.number_decimal_forms: a 「・」 between numerals is a decimal point (「三・二兆円」, 「一・五倍」,
# 「〇・五パーセント」, 「3・2兆」) when one or two digits and a unit of measure follow it. Never a list or a date:
# 「東京・大阪」, 「三日・四日」, 「三・四人」 (people, days, months, items are counted in whole numbers), 「三・一一」 (no unit),
# 「一・二・三倍」 (more than one 「・」).
_DOT_UNIT = (r"兆|億|亿|万|萬|倍|割|パーセント|%|ポイント|度|円|ドル|ユーロ|ポンド|ウォン|元|キロ|メートル|センチ|ミリ|グラム|トン|"
             r"リットル|秒|時間|点|インチ|ヘクタール|ギガ|テラ|メガ|ワット|ヘルツ")
_DOT_DECIMAL = re.compile(
    r"(?<![0-9〇零一二三四五六七八九十百千.・･])(?P<a>[0-9]+|[〇零一二三四五六七八九十百千]+)[・･]"
    r"(?P<b>[0-9]{1,2}|[〇零一二三四五六七八九]{1,2})(?=\s?(?:" + _DOT_UNIT + r"))")


def dot_decimals(t: str) -> tuple[str, list[int]]:
    """「三・二兆」 -> 「三点二兆」, 「3・2兆」 -> 「3.2兆」: the same length, and the positions that were changed."""
    if "・" not in t and "･" not in t:
        return t, []
    out, idx = list(t), []
    for m in _DOT_DECIMAL.finditer(t):
        k = m.end("a")
        idx.append(k)
        if m.group("a")[0] in "0123456789":
            out[k] = "."
            for j in range(m.start("b"), m.end("b")):
                if out[j] in DIG:                     # 「3・二兆」: the digits after an Arabic number, as Arabic
                    out[j] = str(DIG[out[j]])
                    idx.append(j)
        else:
            out[k] = "点"
    return "".join(out), idx


def extract(text: str, dot: bool = False) -> list[Num]:
    """All countable numbers said in ``text`` (see plan-numbers.md for what is skipped). ``dot``
    (stale_results.number_decimal_forms): 「三・二兆」 is 3.2兆 (``dot_decimals``; ``raw`` keeps the text as written)
    and 「三点二万亿」 is 3.2万亿 (``RUN_WIDE``)."""
    t = kana_numerals(text.translate(FW)).replace("千米", "公里")
    written, dotted = t, []
    run = RUN_WIDE if dot else RUN
    if dot:
        t, dotted = dot_decimals(t)
    out: list[Num] = []
    # compound forms read as one value: 6割3分 / 三成三 (percent), 6円69銭 / 103ドル66セント, 七五折 (zh discount)
    for m in COMPOUND.finditer(t):
        pct_form = m.group("a") is not None
        a_ = cjk_value(m.group("a") if pct_form else m.group("a2"))[0]
        b_ = cjk_value(m.group("b") if pct_form else m.group("b2"))[0]
        if a_ is None or b_ is None:
            continue
        if pct_form:
            v = a_ * 10 + b_
            tag = "pct"
        else:
            v = a_ + b_ / 100
            tag = "money"
        out.append(Num(v, m.group(0), m.start(), tag=tag, approx=_approx_near(t, m.start(), m.end())))
        t = t[:m.start()] + " " * (m.end() - m.start()) + t[m.end():]
    for m in ZHE.finditer(t):
        d = m.group(1)
        vals = [DIG.get(c, None) if not c.isdigit() else int(c) for c in d]
        if None in vals:
            continue
        v = vals[0] * 10 + (vals[1] if len(vals) > 1 else 0)
        out.append(Num(100 - v, m.group(0), m.start(), tag="pct"))
        t = t[:m.start()] + " " * (m.end() - m.start()) + t[m.end():]
    mask = list(t)

    def blank(a: int, b: int) -> None:
        for k in range(a, b):
            mask[k] = " "

    for rx in (ORDINAL, VAGUE, CJK_WORDS):
        for m in rx.finditer(t):
            blank(m.start(), m.end())
    s1 = "".join(mask)
    # clock times
    for m in TIME_COLON.finditer(s1):
        h, mi, ap = int(m.group(1)), int(m.group(2)), (m.group(3) or "").lower()
        if ap.startswith("p") and h < 12:
            h += 12
        out.append(Num(h, m.group(0), m.start(), tag="time_h"))
        if mi:
            out.append(Num(mi, m.group(0), m.start(), tag="time_m"))
        blank(m.start(), m.end())
    s1 = "".join(mask)
    for m in TIME_CJK.finditer(s1):
        hv, ds = cjk_value(m.group(2))
        if hv is None or hv > 24:
            continue
        pre = m.group(1) or ""
        if pre in ("下午", "晚上", "午後", "夕方", "夜") and hv < 12:
            hv += 12
        # a 点 decimal ("二点五") is not a clock time unless 分 / 半 / a period word follows or precedes
        full = m.group(0)
        if not (m.group(3) or m.group(4) or pre or re.match(r"\s*(?:钟|ちょうど|頃|ごろ|から|まで|に|开|開|到|至|～|~|〜)",
                                                             s1[m.end():m.end() + 3]) or "時" in full or "时" in full):
            continue
        out.append(Num(hv, full, m.start(), tag="time_h"))
        if m.group(3):
            out.append(Num(30, full, m.start(), tag="time_m"))
        elif m.group(4):
            mv, _ = cjk_value(m.group(4))
            if mv:
                out.append(Num(mv, full, m.start(), tag="time_m"))
        blank(m.start(), m.end())
    s1 = "".join(mask)
    # percent prefix 百分之
    for m in PCT_PREFIX.finditer(s1):
        blank(m.start(), m.end())
        mm = run.match(s1, m.end())
        if mm:
            v, _ = cjk_value(mm.group(0))
            if v is not None:
                out.append(Num(v, "百分之" + mm.group(0), m.start(), tag="pct", approx=_approx_near(s1, m.start(), mm.end())))
            blank(mm.start(), mm.end())
    s1 = "".join(mask)
    for m in run.finditer(s1):
        raw = m.group(0)
        a, b = m.start(), m.end()
        # a lone CJK numeral needs a following counter / unit to count as a quantity
        if len(raw) == 1 and raw in DIG and not re.match(
                r"\s*(?:[个個家位种種次回件条條天日年月号號人台本枚度元円角分秒歳岁%％成割倍点時时周週晩晚泊名座site]|美元|ドル|ユーロ|欧元|英镑|ポンド|公里|キロ|千米|米|メートル|パーセント|万|億|亿|小时|時間|分钟|分間|场|場|試合|勝|胜|敗|败|号|ヶ月|か月|个月|週間|周)",
                s1[b:b + 4]):
            continue
        v, ds = cjk_value(raw)
        if v is None:
            continue
        after = s1[b:b + 6]
        tag = ""
        if re.match(r"\s*[割成](?!功|绩|績|为|為|長|长|本|员|員|田|立|分|熟|果)", after):
            tag = "pct10"
        elif re.match(r"\s*(?:%|パーセント|percent)", after):
            tag = "pct"
        elif re.match(r"\s*年", after):
            tag = "year"
        # English scale words after Arabic digits ("1.2 million")
        sm = re.match(r"\s*(million|billion|thousand|trillion)\b", s1[b:b + 12], re.I)
        if sm and not any(c in raw for c in "万萬亿億"):
            v *= EN_SCALES[sm.group(1).lower()]
            b += sm.end()
        out.append(Num(v, raw, a, approx=_approx_near(s1, a, b), digitseq=ds, tag=tag))
        blank(a, b)
    s1 = "".join(mask)
    _en_numbers(s1, out)
    out.sort(key=lambda n: n.pos)
    for n in out if dotted else ():                   # raw as it was written (「三・二兆」), for repair_clause
        if any(n.pos <= k < n.pos + len(n.raw) for k in dotted):
            n.raw = written[n.pos:n.pos + len(n.raw)]
    return out


# ------------------------------------------------------------------------------------------ judging
def _sig_variants(t: float, kmin: int = 2) -> set[float]:
    """t rounded / floored / ceiled to k >= kmin significant digits, and t itself."""
    out = {round(t, 6)}
    if t == 0:
        return out
    mag = math.floor(math.log10(abs(t)))
    for k in range(kmin, 8):
        q = 10 ** (mag - k + 1)
        for f in (round, math.floor, math.ceil):
            out.add(round(f(t / q) * q, 6))
    return out


def equal(v: float, t: float) -> bool:
    if abs(v - t) < 1e-6:
        return True
    return any(abs(v - x) < 1e-6 * max(1, abs(x)) for x in _sig_variants(t))


def _digits(x: float) -> str:
    s = ("%.6f" % abs(x)).rstrip("0").rstrip(".").replace(".", "").lstrip("0")
    return s or "0"


def related(v: float, t: float) -> bool:
    """v looks like a (mis)reading of t: same 2 leading significant digits, a power-of-ten shift, or the same digit
    count with one digit different."""
    if v <= 0 or t <= 0:
        return False
    dv, dt = _digits(v), _digits(t)
    if len(dv) >= 2 and len(dt) >= 2 and dv[:2] == dt[:2]:
        return True
    r = math.log10(v / t)
    if abs(r - round(r)) < 1e-6:
        return True
    if len(dv) == len(dt) and len(dv) >= 2 and sum(a != b for a, b in zip(dv, dt)) == 1:
        return True
    if sorted(dv) == sorted(dt) and len(dv) >= 2:
        return True
    return False


def variants_of(n: Num) -> set[float]:
    """Values an envelope number may legitimately be said as (beyond rounding): 12-hour clock, 割/成, fraction."""
    vs = {n.value}
    if n.tag == "time_h" and 13 <= n.value <= 23:
        vs.add(n.value - 12)
    if 0 < n.value < 1:
        vs.add(n.value * 100)      # a rate 0.672 said as 67.2 percent
    return vs


# stale_results.number_context: numbers that are part of a name (W27, Galaxy S26, Fold8, GPT-5, 5G, iPhone 17,
# Switch 2) are not quantities: the result's are not checked, the reply may say them in any reading.
_STOP = {"in", "on", "at", "the", "of", "to", "by", "for", "about", "out", "up", "down", "from", "over", "under",
         "since", "until", "with", "and", "or", "it", "is", "are", "was", "be", "as", "than", "after", "before",
         "around", "nearly", "almost", "some", "top", "only", "just", "page", "day", "days", "year", "years",
         "january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
         "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
         "usd", "sgd", "eur", "hkd", "jpy", "cny", "gbp", "aud", "cad", "krw", "twd", "rmb", "us", "no", "vol",
         "chapter", "season", "episode", "level", "room", "gate", "platform", "line", "route", "step", "phase"}
_NAME_ADJ = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]{1,12})(-?)(\d+(?:\.\d+)?)([A-Za-z]*)")
_NAME_SUFFIX = re.compile(r"(?<![\d.,A-Za-z])(\d{1,4})([A-Z])(?![A-Za-z])")
_NAME_SPACE = re.compile(r"(?<![A-Za-z])([A-Za-z][A-Za-z]+)\s(\d{1,4})(?!\d|[,.:]\d|\s*%)")


def mask_names(text: str, ref: str | None = None) -> tuple[str, list[float]]:
    """Digits that belong to a name replaced by '#' (so ``extract`` skips them), and the values they had.
    ``ref`` (the result text when masking a reply): a "Word N" with a space counts only when ``ref`` has it too."""
    t = (text or "").translate(FW)
    out = list(t)
    vals: list[float] = []

    def mask(a: int, b: int, v: str) -> None:
        for k in range(a, b):
            if out[k].isdigit():
                out[k] = "#"
        try:
            vals.append(float(v))
        except ValueError:
            pass
    for m in _NAME_ADJ.finditer(t):
        if m.group(1).lower() in ("no", "vol", "page", "pp", "p"):
            continue                  # "No5" style numbering is a number
        mask(m.start(3), m.end(3), m.group(3))
    for m in _NAME_SUFFIX.finditer(t):
        mask(m.start(1), m.end(1), m.group(1))
    reflow = (ref or "").translate(FW).lower()
    for m in _NAME_SPACE.finditer(t):
        w = m.group(1)
        if w.lower() in _STOP:
            continue
        if ref is None:
            if not any(c.isupper() for c in w):
                continue
        elif (w.lower() + " " + m.group(2)) not in reflow:
            continue
        mask(m.start(2), m.end(2), m.group(2))
    return "".join(out), vals


# number_context: a number she works out from the result / the conversation (差 / 倍 / % ...) is not an extra
_CALC_WORDS = re.compile(r"差|相差|高出|低了|多了|少了|贵|便宜了|倍|百分|%|％|パーセント|割|上が|下が|上昇|下落|高い|安い|違い|"
                         r"涨|跌|增|减|升|降|times|percent|difference|more|less|higher|lower|cheaper|up|down|rose|fell|"
                         r"increase|decrease|drop|gain", re.I)


def _calc_context(reply: str, n: "Num") -> bool:
    if n.tag in ("pct", "pct10"):
        return True
    t = reply.translate(FW)
    i = t.find(n.raw)
    if i < 0:
        return False
    return bool(_CALC_WORDS.search(t[max(0, i - 12): i + len(n.raw) + 12]))


def _derived_ok(v: float, nums: list["Num"]) -> bool:
    """``v`` is a difference, ratio or percentage change of two of ``nums`` (years, days / months and small counts
    left out)."""
    base = sorted({n.value for n in nums if n.tag != "year" and n.value > 2
                   and not (n.value == int(n.value) and n.value <= 31)})
    for a in base:
        for b in base:
            if a == b:
                continue
            for d in (a - b, a / b, (a - b) / b * 100):
                if d > 0 and equal(v, d):
                    return True
    return False


def judge(reply: str, envelope_text: str, allowed_texts: list[str], names: bool = False, dot: bool = False) -> dict:
    """Return {'nums': [...], 'misread': [...], 'extra': [...]} for one reply. ``names`` (number_context): numbers
    that are part of a name are skipped on both sides; a reply number equal to one of the result's name numbers
    is fine in any reading (「二十七」 for W27). ``dot`` (number_decimal_forms): 「三・二兆」 is read as 3.2兆, 「三点二万亿」 as 3.2万亿."""
    name_vals: list[float] = []
    if names:
        envelope_text, name_vals = mask_names(envelope_text)
        reply, _ = mask_names(reply, ref=envelope_text)
        allowed_texts = [mask_names(x)[0] for x in allowed_texts]
    env = extract(envelope_text, dot)
    allowed = [x for s in allowed_texts for x in extract(s, dot)]
    rep = extract(reply, dot)
    malformed = [m.group(0) for m in MALFORMED.finditer(reply)]
    truth: list[float] = []
    for n in env:
        truth.extend(variants_of(n))
        if n.tag == "time_h" and n.value < 12:
            truth.append(n.value + 12)
    allow_vals: list[float] = []
    for n in allowed:
        allow_vals.extend(variants_of(n))
    mis, ext, nums = [], [], []
    for n in rep:
        v = n.value * 10 if n.tag == "pct10" else n.value
        rec = {"raw": n.raw, "value": v, "approx": n.approx, "digitseq": n.digitseq, "tag": n.tag}
        nums.append(rec)
        if v == int(v) and v <= 2 and not n.digitseq:
            rec["status"] = "skip_small"
            continue
        if name_vals and any(abs(v - x) < 1e-9 for x in name_vals):
            rec["status"] = "ok_name"
            continue
        ok_env = any(equal(v, t) for t in truth)
        if n.digitseq and n.tag != "year":
            if ok_env or any(related(v, t) for t in truth):
                rec["status"] = "misread_digitseq"
                mis.append(rec)
                continue
        if ok_env:
            rec["status"] = "ok"
            continue
        if any(equal(v, t) for t in allow_vals):
            rec["status"] = "ok_allowed"
            continue
        if names and _calc_context(reply, n) and _derived_ok(v, env + allowed):
            rec["status"] = "ok_derived"      # a difference / ratio / percentage she worked out
            continue
        if n.tag == "pct10" and any(equal(n.value, t) for t in truth + allow_vals):
            rec["status"] = "ok"         # "3成" for a count of 3? keep lenient
            continue
        if any(related(v, t) for t in truth):
            rec["status"] = "misread"
            mis.append(rec)
        else:
            rec["status"] = "extra"
            ext.append(rec)
    for m_ in malformed:
        mis.append({"raw": m_, "value": None, "status": "misread_malformed"})
    return {"nums": nums, "misread": mis, "extra": ext,
            "env_nums": [n.value for n in env]}


# ------------------------------------------------------------------------------------------ the guard
def envelope_answers(env: dict[str, Any]) -> list[str]:
    """The result texts of a search-result envelope: payload.answer and each merged earlier[].payload.answer."""
    out = []
    p = env.get("payload") or {}
    if isinstance(p, dict) and p.get("answer"):
        out.append(str(p["answer"]))
    for e in env.get("earlier") or []:
        ep = (e or {}).get("payload") or {}
        if isinstance(ep, dict) and ep.get("answer"):
            out.append(str(ep["answer"]))
    return out


def envelope_allowed(env: dict[str, Any]) -> list[str]:
    """Texts whose numbers may be said although they are not results: queries and the requests' wording."""
    out = []
    p = env.get("payload") or {}
    if isinstance(p, dict) and p.get("query"):
        out.append(str(p["query"]))
    req = env.get("request") or {}
    if isinstance(req, dict) and req.get("asked"):
        out.append(str(req["asked"]))
    for e in env.get("earlier") or []:
        ep = (e or {}).get("payload") or {}
        if isinstance(ep, dict) and ep.get("query"):
            out.append(str(ep["query"]))
        er = (e or {}).get("request") or {}
        if isinstance(er, dict) and er.get("asked"):
            out.append(str(er["asked"]))
    return out


def parse_envelope(text: str) -> dict[str, Any] | None:
    """``[NOTIFICATION] {...}`` -> the envelope dict (None when it cannot be parsed)."""
    s = (text or "").strip()
    if s.startswith("[NOTIFICATION]"):
        s = s[len("[NOTIFICATION]"):].strip()
    try:
        env = json.loads(s)
    except (ValueError, TypeError):
        return None
    return env if isinstance(env, dict) else None


_UNIT_TAIL = re.compile(r"[^\d\s、。，,；;：:！？!?（）()ぁ-ゖ]{0,8}")


def result_numbers(answers: list[str]) -> list[str]:
    """The result's numbers as written, each with the few characters of unit after it (for the reminder)."""
    out: list[str] = []
    for a in answers:
        for m in re.finditer(r"\d[\d,]*(?:\.\d+)?%?", a.translate(FW)):
            s = m.group(0).rstrip(",")
            try:
                if float(s.rstrip("%").replace(",", "")) <= 2 and "." not in s and "%" not in s:
                    continue
            except ValueError:
                continue
            tail = _UNIT_TAIL.match(a, m.end())
            item = s + (tail.group(0) if tail else "")
            if item not in out:
                out.append(item)
    return out


_HOLD_END = re.compile(r"\d,\s*$")


class NumberGuard:
    """Clause-by-clause check of one announcement. ``feed(clause)`` -> ("ok" | "hold" | "fail", issues):
    "hold" = the clause ends in a digit and a comma (a number cut by the clause segmenter, 12,|485): keep it
    and feed the next clause (the two are judged together); "fail" = the text said so far has a misread or extra
    number that the text before this clause did not have."""

    def __init__(self, answers: list[str], allowed: list[str], names: bool = False, dot: bool = False):
        self.names = names
        self.dot = dot
        self.answers = answers
        self.truth_text = "\n".join(answers)
        self.allowed = list(allowed)
        self.said = ""
        self.pending = ""
        self.last_chunk = ""
        self._prev = 0

    @property
    def active(self) -> bool:
        return bool(self.truth_text) and any(not (n.value == int(n.value) and n.value <= 2)
                                             for n in extract(self.truth_text))

    def _count(self, text: str) -> tuple[int, list[dict]]:
        j = judge(text, self.truth_text, self.allowed, names=self.names, dot=self.dot)
        issues = j["misread"] + j["extra"]
        return len(issues), issues

    @staticmethod
    def _join(a: str, b: str) -> str:
        """Clauses arrive stripped: put back a space between them, except inside a number cut at a thousands comma
        (「12,」 + 「485円」: three digits and no more after the comma). 「November 26,」 + 「2027.」 is two numbers."""
        if not a:
            return b
        if re.search(r"\d,$", a) and re.match(r"\d{3}(?!\d)", b):
            return a + b
        return a + " " + b

    def feed(self, clause: str, final: bool = False) -> tuple[str, list[dict]]:
        chunk = self._join(self.pending, clause)
        if not final and _HOLD_END.search(chunk):
            self.pending = chunk
            return "hold", []
        self.pending = ""
        self.last_chunk = chunk
        n, issues = self._count(self._join(self.said, chunk))
        if n > self._prev:
            return "fail", issues
        self.said = self._join(self.said, chunk)
        self._prev = n
        return "ok", []

    def fallback(self, issues: list[dict], lang: str) -> str | None:
        """Second failure of the failed chunk (``last_chunk``): its misread numbers replaced by the way to say the
        result's numbers (``repair_clause``) when that passes; None = drop the chunk (nothing wrong is said)."""
        fixed = repair_clause(self.last_chunk, issues, self.answers, lang, names=self.names, dot=self.dot)
        if fixed is None:
            return None
        n, _ = self._count(self._join(self.said, fixed))
        if n > self._prev:
            return None
        self.said = self._join(self.said, fixed)
        return fixed

    def accept_anyway(self, clause: str) -> None:
        """A failed clause spoken anyway (the second try also failed): later clauses are judged after it."""
        self.said = self._join(self.said, self._join(self.pending, clause))
        self.pending = ""
        self._prev, _ = self._count(self.said)


def same_clause(a: str, b: str) -> bool:
    """The redo repeating a clause that was already spoken (punctuation and spaces aside)."""
    norm = lambda x: re.sub(r"[\s、。，,.！？!?]", "", x or "")
    return bool(norm(a)) and norm(a) == norm(b)


NUMBER_NOTE = {
    "ja": "（数字の確認：知らせの answer にある数字は {nums} だけ。数字はこの値のとおりに言い、ほかの数字を足さない。"
          "数字を一桁ずつ並べて読まない（75% は「七十五パーセント」で、「七五」ではない）。"
          "読み方に自信がなければ answer の書き方のまま言う。）",
    "zh": "（数字核对：通知 answer 里的数字只有 {nums}。数字一定照这些值说，不要加别的数字。"
          "不要把数字一位一位地念（75% 说「百分之七十五」，不说「七五」）；说「打几折」时要换算对（便宜 25% 是七五折）。"
          "拿不准怎么读时，就照 answer 里的写法说。）",
    "en": "(Number check: the only numbers in the notification's answer are {nums}. Say each number with exactly this "
          "value and add no other numbers. If unsure how to say one, say it as written in the answer.)",
}
SAID_NOTE = {
    "ja": "（すでに「{said}」と言った。同じことを繰り返さず、その続きだけを話す。）",
    "zh": "（你已经说了「{said}」。不要重复，只接着往下说。）",
    "en": "(You already said \"{said}\". Do not repeat it; continue from there.)",
}


_DIGIT_ZH = "零一二三四五六七八九"
_DIGIT_JA = "〇一二三四五六七八九"


def _below_10000(n: int, lang: str, inner: bool) -> str:
    """0 < n < 10000 in zh (两千八百, 一千零五) or ja (二千八百, 千五)."""
    out, zero = [], False
    for value, unit in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
        q, n = divmod(n, value)
        if q:
            if lang == "zh":
                if zero and out:
                    out.append("零")
                d = "两" if q == 2 and unit == "千" else _DIGIT_ZH[q]
                if unit == "十" and q == 1 and not out and not inner:
                    d = ""
                out.append(d + unit)
            else:
                out.append(("" if q == 1 and unit else _DIGIT_JA[q]) + unit)
            zero = False
        elif out:
            zero = True
    return "".join(out)


def spoken_integer(n: int, lang: str) -> str:
    """3102700 -> zh 三百一十万两千七百 / ja 三百十万二千七百; 0 -> 零 / ゼロ."""
    if n == 0:
        return "零" if lang == "zh" else "〇"
    parts, first = [], True
    for unit_v, unit in ((10**8, "亿" if lang == "zh" else "億"), (10**4, "万"), (1, "")):
        q, n = divmod(n, unit_v)
        if q:
            if lang == "zh" and parts and q < 1000:
                parts.append("零")
            parts.append(_below_10000(q, lang, inner=not first) + unit)
            first = False
        elif parts and lang == "zh" and n:
            pass
    return "".join(parts)


def spoken_number(s: str, lang: str) -> str:
    """A written number (12,485 / 286.14 / 0.724) as said in ``lang``; English keeps the digits."""
    s = s.replace(",", "")
    if lang == "en":
        return s
    whole, _, frac = s.partition(".")
    try:
        out = spoken_integer(int(whole or "0"), lang)
    except ValueError:
        return s
    if frac:
        digits = _DIGIT_ZH if lang == "zh" else _DIGIT_JA
        out += "点" + "".join(digits[int(c)] for c in frac if c.isdigit())
    return out


_DISCOUNT = re.compile(r"(\d+(?:\.\d+)?)\s*%\s*(?:off|OFF|オフ|引き|割引)|(?:打折|便宜|降价|折扣)\s*(\d+(?:\.\d+)?)\s*%")
_WRITTEN = re.compile(r"[$€£¥]?\d[\d,]*(?:\.\d+)?\s*%?")


def _other_language(text: str, lang: str) -> bool:
    """``text`` (a result) is written in a language other than ``lang`` (by script; unknown = the same). Text
    without kana that has 円 is Japanese (「営業利益3.2兆円、売上高45.1兆円。」; Chinese writes 日元)."""
    from alicization.turn.language import detect_script
    src = detect_script(text)
    if src == "zh" and "円" in text:
        src = "ja"
    return src in ("ja", "zh", "en") and src != lang


_BIG_RUN = re.compile(r"[万萬亿億兆]+")
_BIG_SAY = {"ja": {10**4: "万", 10**8: "億", 10**12: "兆"}, "zh": {10**4: "万", 10**8: "亿", 10**12: "万亿"}}


def _big_unit(unit: str, lang: str) -> str:
    """The 万 / 億 / 兆 the result writes right after a number, as the reply language says it (it is part of the
    number: 「1.5万亿」 is 「一点五兆」 in Japanese, 「3.2兆」 is 「三点二万亿」 in Chinese); English keeps it as written."""
    m = _BIG_RUN.match(unit)
    if not m:
        return ""
    mult = 1
    for c in m.group(0):
        mult *= BIG_UNIT[c]
    return _BIG_SAY.get(lang, {}).get(mult, m.group(0))


def number_forms(answers: list[str], lang: str, units: str = "always") -> list[tuple[str, str]]:
    """(as written in the result, how to say it) for each number of the result worth checking. ``units``
    (stale_results.number_note_units) ``same_lang``: for a result written in another language than the reply the
    way to say it is the number only (with its 万 / 億 / 兆 in the reply language) - the unit copied from the result
    (「20,270日元」 -> 「二万二百七十日元」) put Chinese units into Japanese announcements (and katakana ones into
    Chinese)."""
    out: list[tuple[str, str]] = []
    seen = set()
    for a in answers:
        a = a.translate(FW)
        bare = units == "same_lang" and _other_language(a, lang)
        disc = {m.start(): float(m.group(1) or m.group(2)) for m in _DISCOUNT.finditer(a)}
        disc_spans = [(m.start(), m.end(), float(m.group(1) or m.group(2))) for m in _DISCOUNT.finditer(a)]
        for m in _WRITTEN.finditer(a):
            raw = m.group(0).strip().rstrip(",")
            num = re.sub(r"[^\d.,]", "", raw).rstrip(",.")
            try:
                v = float(num.replace(",", ""))
            except ValueError:
                continue
            if v == int(v) and v <= 2 and "." not in num and "%" not in raw:
                continue
            end = m.start() + len(m.group(0).rstrip())
            tail = None if end < len(a) and a[end].isspace() else _UNIT_TAIL.match(a, end)
            unit = (tail.group(0) if tail else "").rstrip(".") if "%" not in raw else ""
            written = raw + unit
            if written in seen:
                continue
            seen.add(written)
            d = next((x for x in disc_spans if x[0] <= m.start() < x[1]), None)
            if "%" in raw:
                if lang == "zh":
                    say = "百分之" + spoken_number(num, lang)
                    if d is not None:
                        rest = 100 - d[2]
                        zhe = spoken_number(f"{rest / 10:g}", "zh").replace("点", "") if rest % 10 else _DIGIT_ZH[int(rest // 10)]
                        say = f"打{zhe}折，也就是便宜{say}"
                elif lang == "ja":
                    say = spoken_number(num, lang) + "パーセント"
                    if d is not None:
                        say += ("オフ" if d[2] % 10 else f"オフ（{_DIGIT_JA[int(d[2] // 10)]}割引）")
                else:
                    say = raw + (" off" if d is not None else "")
            elif lang == "zh" and re.fullmatch(r"(19|20)\d\d", num):
                say = "".join(_DIGIT_JA[int(c)] for c in num) + ("" if bare else unit)      # a year: 二〇二七
            elif bare:                                   # the number; the unit is hers to say in her language
                say = (spoken_number(num, lang) if lang != "en" else raw) + _big_unit(unit, lang)
            else:
                say = spoken_number(num, lang) + unit if lang != "en" else written
            out.append((written, say))
    return out


NUMBER_NOTE2 = {
    "ja": "（数字の確認：知らせの数字は次のとおりに言う。{forms}。ほかの数字は足さない。数字を一桁ずつ並べて読まない。）",
    "zh": "（数字核对：通知里的数字要照下面的说法说：{forms}。不要加别的数字，不要把数字一位一位地念。）",
    "en": "(Number check: say the notification's numbers exactly as {forms}. Add no other numbers.)",
}
FORM_SEP = {"ja": ("「{w}」は「{s}」", "、"), "zh": ("「{w}」说成「{s}」", "；"), "en": ("{s}", ", ")}


CONTEXT_NOTE = {
    "ja": "（これまでの会話に出てきた数字や、名前・型番に含まれる数字は、そのまま使ってよい。）",
    "zh": "（之前对话里出现过的数字，以及名称、型号里的数字，照原样说就行。）",
    "en": "(Numbers from earlier in this conversation, and numbers that are part of a name or model, can be said as they are.)",
}


def number_note(lang: str, answers: list[str], said: str = "", context: bool = False, units: str = "always") -> str:
    """The redo's reminder: every result number with the way to say it (worked out here, not by the model).
    ``units``: see ``number_forms``."""
    lg = lang if lang in NUMBER_NOTE2 else "ja"
    pat, sep = FORM_SEP[lg]
    if context:
        answers = [mask_names(a)[0] for a in answers]      # a model number is not a quantity to read out
    forms = sep.join(pat.format(w=w, s=sp) for w, sp in number_forms(answers, lg, units))
    note = NUMBER_NOTE2[lg].format(forms=forms)
    if context:
        note += CONTEXT_NOTE[lg]
    said = (said or "").strip()
    if said:
        said = said if len(said) <= 80 else "…" + said[-80:]
        note += SAID_NOTE[lg].format(said=said)
    return note


def repair_clause(clause: str, issues: list[dict], answers: list[str], lang: str, names: bool = False,
                  dot: bool = False) -> str | None:
    """Second failure: each misread number of ``clause`` is replaced by the way to say the result number it misreads
    (the number only: the unit around it stays; a 折 / 成 / 割 discount by the converted discount); None when that is
    not possible (a number the result does not have, an unparsable reading, or no single match) - the caller then
    drops the clause."""
    if names:
        answers = [mask_names(a)[0] for a in answers]      # name numbers are never a replacement
    forms = number_forms(answers, lang)
    vals = []
    for w, sp in forms:
        for n in extract(w):
            num = re.search(r"\d[\d,]*(?:\.\d+)?", w)
            vals.append((n.value, w, sp, num.group(0) if num else w))
    out = clause
    for i in issues:
        raw, v = i.get("raw"), i.get("value")
        if not raw or raw not in out or i.get("status") == "extra" or v is None:
            return None
        if any(c in raw for c in "折成割"):
            cand = [x for x in vals if "%" in x[1]]
            cand = [x for x in cand if related(v, x[0]) or related(v, 100 - x[0])] or cand
            if len(cand) != 1:
                return None
            sp = cand[0][2]
            if lang == "zh" and "折" in raw and sp.startswith("打"):
                sp = sp.split("，")[0]
                if out[max(0, out.index(raw) - 1)] == "打":
                    sp = sp[1:]
            elif lang == "zh":
                sp = sp.split("，")[-1].replace("也就是", "")
        else:
            cand = [x for x in vals if related(v, x[0])]
            if len({x[3] for x in cand}) != 1:
                return None
            sp = spoken_number(cand[0][3], lang)
            big = re.search(r"[万萬亿億兆]+$", raw) if dot else None
            if big and cand[0][1].split(cand[0][3], 1)[-1].startswith(big.group(0)):
                sp += big.group(0)        # number_decimal_forms: 「三十二兆」 for 3.2兆円 -> 「三点二兆」, the unit stays
        out = out.replace(raw, sp, 1)
    return out if not judge(out, "\n".join(answers), [], names=names, dot=dot)["misread"] else None
