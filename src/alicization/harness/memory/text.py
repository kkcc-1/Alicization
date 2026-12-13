"""Text helpers for memory: keyword terms for FTS5, date ranges in queries, sanitising stored text.

Keyword tokenisation (Japanese and Chinese have no spaces, and the interpreter's sqlite3 has no MeCab/jieba):

* NFKC + lower-case, kanji numerals -> Arabic digits (十一月十四日 -> 11月14日) so dates and counts written either
  way meet;
* a run of CJK characters (kanji, kana, ー, 々) yields its character bigrams, plus every kanji as a unigram
  (犬, 妹, 猫 carry meaning alone; a lone kana does not);
* a Latin / digit run yields the word.

The terms are stored space-separated in an FTS5 column with the ``unicode61`` tokenizer (which then treats
each bigram as one token), and queries are an OR of the query's terms ranked by bm25, so rare terms (コタ, 柴犬)
dominate frequent ones (って, 覚え). Why not FTS5's built-in ``trigram`` tokenizer: two-character words
(名前, 面接, 妹, 猫) are the norm in these queries and a trigram index cannot match a query shorter than three
characters. Why not a morphological analyser: none is installed in the shared interpreter, it would need
separate dictionaries for Japanese and Chinese, and recognising proper nouns (コタロウ, もなか) it does not
know is exactly where bigrams are robust.
"""

from __future__ import annotations

import functools
import re
import sys
import threading
import unicodedata
from collections import OrderedDict
from datetime import date, datetime, timedelta
from typing import Any

_CJK = "々ぁ-ゖァ-ヺー㐀-䶿一-鿿豈-﫿"
_RUN = re.compile(rf"[{_CJK}]+|[a-z0-9]+")
_HAN = re.compile(r"[々㐀-䶿一-鿿豈-﫿]")

# Frequent function bigrams that only add noise to an OR query (index keeps them; bm25 already discounts them).
QUERY_STOP = frozenset("""
これ それ あれ この その あの って った だっ たっ けど です ます まし した して てる ている いる ない なん なに
だけ から まで ので のは のが のを には とか よね かな だよ ちゃ じゃ 覚え えて えて てた ねえ なあ だね たよ
わた たし しの ぼく くの うち ちの きみ みは みの って けっ っけ だっ ったっ てみ みて いっ ける るの
什么 我的 你的 一下 来着 记得 还记 吗你 是什 么来 我是 你还 得我 我们 他们 这个 那个 就是 没有 可以 知道
""".split())

# Frequent English function words & contraction fragments that must NEVER act as content grounding or FTS noise.
# Note: 'may' is intentionally omitted because it is also a calendar month name ('in May').
EN_STOP = frozenset("""
a an the is am are was were be been being have has had do does did will would shall should can could might must
to of in on at by for with about into through during before after above below from up down out off over under
then once here there when where why how all any both each few more most other some such than too very just but and or
if as while that this these those what which who whom whose i me my myself we our ours ourselves you your yours yourself
he him his himself she her hers herself it its itself they them their theirs themselves
s t m re ve ll d also really much so user assistant
""".split())

_EN_VOWEL = frozenset("aeiouy")


def en_stem(word: str) -> str:
    """Deterministic zero-dependency lightweight English stemmer for lexical recall & grounding.

    Only strips regular inflectional suffixes while keeping a stem of length >= 3 so proper nouns and short words
    stay intact (e.g. paintings->paint, adopted->adopt, hobbies->hobby, running->run, smokes/smoking->smok).

    Word-sized input (at most ``_EN_STEM_MEMO_MAX_CHARS`` characters) is memoised in a 4096-entry LRU; a longer
    letter run (pasted junk, never a real word) is stemmed every time, so the memo stays a few hundred KB whatever
    the text. Same result either way (``en_stem.__wrapped__`` is the uncached implementation).

    The per-run loops of ``terms`` / ``_collapsed_terms_impl`` (indexing and query hot paths, where the run is always
    a ``str``) inline the same length guard instead of calling this wrapper, so they keep the C-level LRU call cost
    of the old ``@lru_cache``-decorated ``en_stem``."""
    if isinstance(word, str) and len(word) <= _EN_STEM_MEMO_MAX_CHARS:
        return _en_stem_memo(word)
    return _en_stem_impl(word)


_EN_STEM_MEMO_MAX_CHARS = 64


def _en_stem_impl(word: str) -> str:
    w = (word or "").lower()
    if len(w) <= 3 or not w.isascii() or not w.isalpha():
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ied") and len(w) > 4:
        return w[:-3] + "y"
    # Strip regular plural/3sg -s/-es first so "paintings" -> "painting" -> "paint" and "smokes" -> "smoke" -> "smok".
    if w.endswith(("ches", "shes", "sses", "xes", "zes")) and len(w) > 4:
        w = w[:-2]
    elif w.endswith("s") and len(w) > 3 and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    if w.endswith("ing") and len(w) > 5:
        base = w[:-3]
        if any(c in _EN_VOWEL for c in base):
            if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "lsz":
                base = base[:-1]
            return base
    if w.endswith("ed") and len(w) > 4:
        base = w[:-2]
        if any(c in _EN_VOWEL for c in base):
            if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "lsz":
                base = base[:-1]
            return base
    if w.endswith("ly") and len(w) > 5:
        base = w[:-2]
        if any(c in _EN_VOWEL for c in base):
            return base
    # Normalize trailing silent -e after consonant so "smoke"/"smokes" aligns with "smoking"/"smoked" -> "smok".
    if w.endswith("e") and len(w) >= 4 and w[-2] not in _EN_VOWEL and any(c in _EN_VOWEL for c in w[:-1]):
        return w[:-1]
    return w


_en_stem_memo = functools.lru_cache(maxsize=4096)(_en_stem_impl)
en_stem.__wrapped__ = _en_stem_impl  # type: ignore[attr-defined]


def detect_language(texts: Any) -> str:
    """Detect dominant language ('ja' | 'zh' | 'en') from a text string or iterable of strings."""
    if isinstance(texts, str):
        joined = texts
    else:
        joined = " ".join(str(x or "") for x in (texts or ()))
    if not joined:
        return "zh"
    kana = sum(1 for c in joined if ("\u3040" <= c <= "\u309f") or ("\u30a0" <= c <= "\u30ff"))
    han = sum(1 for c in joined if ("\u3400" <= c <= "\u4dbf") or ("\u4e00" <= c <= "\u9fff"))
    latin = sum(1 for c in joined if ("a" <= c <= "z") or ("A" <= c <= "Z"))
    cjk = kana + han
    if kana >= 3 and (cjk == 0 or kana / cjk >= 0.10):
        return "ja"
    if han >= 4 and han * 2 >= latin:
        return "zh"
    if latin >= 6:
        return "en"
    if kana > 0:
        return "ja"
    if han > 0:
        return "zh"
    return "en" if latin > 0 else "zh"

_KANJI_DIGIT = {"〇": 0, "零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "两": 2}
_KANJI_NUM = re.compile(r"[〇零一二三四五六七八九十百两]+")


def kanji_to_int(s: str) -> int | None:
    """二十 -> 20, 十四 -> 14, 百二 -> 102, 二〇二六 -> 2026. None for strings that are not a number."""
    if not s:
        return None
    if "十" not in s and "百" not in s:
        if all(c in _KANJI_DIGIT for c in s):
            return int("".join(str(_KANJI_DIGIT[c]) for c in s))
        return None
    total, cur = 0, 0
    for c in s:
        if c in _KANJI_DIGIT:
            cur = _KANJI_DIGIT[c]
        elif c == "十":
            total += (cur or 1) * 10
            cur = 0
        elif c == "百":
            total += (cur or 1) * 100
            cur = 0
        else:
            return None
    return total + cur


def _num_repl(m: re.Match) -> str:
    v = kanji_to_int(m.group(0))
    return str(v) if v is not None else m.group(0)


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "").lower()
    return _KANJI_NUM.sub(_num_repl, t)


def terms(text: str, *, query: bool = False, en_lexical: bool = False) -> list[str]:
    """Keyword terms of ``text`` (see module doc). With ``query`` the stop bigrams are dropped and terms deduplicated.
    When ``en_lexical=True``, English stopwords and 1-char Latin tokens are filtered on queries and deterministic
    English stems are emitted alongside exact words so inflections match across FTS5."""
    out: list[str] = []
    for run in _RUN.findall(normalize(text)):
        if run[0].isascii():
            if en_lexical:
                if len(run) == 1 and not run.isdigit():
                    continue
                if query and run in EN_STOP:
                    continue
                out.append(run)
                if run.isalpha() and len(run) >= 4:
                    # (inlined en_stem: same guard, no Python-level wrapper call per word on this hot path)
                    st = _en_stem_memo(run) if len(run) <= _EN_STEM_MEMO_MAX_CHARS else _en_stem_impl(run)
                    if st != run and len(st) >= 3 and (not query or st not in EN_STOP):
                        out.append(st)
            else:
                out.append(run)
            continue
        if len(run) == 1:
            out.append(run)
            continue
        out += [run[i:i + 2] for i in range(len(run) - 1)]
        out += [c for c in run if _HAN.match(c)]
    if query:
        stop = (QUERY_STOP | EN_STOP) if en_lexical else QUERY_STOP
        out = list(dict.fromkeys(t for t in out if t not in stop))
    return out


def collapsed_terms(text: str, *, query: bool = False, en_lexical: bool = False) -> frozenset[str]:
    """Stem-collapsed term set for accurate ``min_fts_terms`` counting so one exact English word ('painting' ->
    'painting' + 'paint') never double-counts as two matched terms while inflected pairs still match.

    Pure function of ``(text, query, en_lexical)``: results for texts of at most ``_CT_MAX_CHARS`` characters are
    memoised in a memory-bounded LRU and returned as an immutable ``frozenset`` shared between callers (callers only
    intersect/subtract/iterate or copy into their own set); longer texts are computed every time. Cached or not, the
    returned set is identical (same members, same iteration order)."""
    query, en_lexical = bool(query), bool(en_lexical)
    if not isinstance(text, str) or len(text) > _CT_MAX_CHARS:
        return _collapsed_terms_impl(text, query, en_lexical)
    key = (text, query, en_lexical)
    with _CT_LOCK:
        hit = _CT_CACHE.get(key)
        if hit is not None:
            _CT_CACHE.move_to_end(key)
            return hit[0]
    out = _collapsed_terms_impl(text, query, en_lexical)
    weight = _ct_weight_of(text, out)
    if weight <= _CT_MAX_WEIGHT:
        _ct_put(key, out, weight)
    return out


# The memo is bounded by total WEIGHT, where one unit is 65-130 bytes of retained memory depending on the input mix,
# so the 262144 budget caps it at about 35 MB whatever the input (17-33 MB measured; the heaviest per unit are random
# CJK text and floods of short distinct English words; internal regression checks asserts <= 160 bytes/unit
# per input family):
# * every cached term costs 1 (a short str plus its frozenset slot: 80-130 bytes);
# * every entry costs _CT_ENTRY_WEIGHT on top (OrderedDict slot, key and value tuples, frozenset header: ~500 bytes),
#   so a flood of tiny distinct texts cannot pile up as near-free entries;
# * the key string costs sys.getsizeof(text) / 64 (1, 2 or 4 bytes per char), so CJK / emoji keys pay for what
#   they hold;
# * the term characters cost 1 per 64 on top of the per-term unit (pooled with the key bytes before the shift), so
#   a long term pays for its length: NFKC can turn one key char into several term chars (U+3389 -> "kcal"), and a
#   1024-char key of those is one ~4 KB ASCII term. (Long terms are always Latin / digit runs, 1 byte per char;
#   CJK terms are 1-2 char n-grams that the per-term unit covers.)
# Texts longer than _CT_MAX_CHARS skip the memo altogether (no lookup, no insert, no eviction of useful entries).
# Stored memory docs are far shorter (turn docs are cut to max(chunk_chars, 600) chars, chunks to chunk_chars; all
# 1.2 M docs of the 6686 experiment stores on this host are <= 600 chars), so only one-off long strings bypass it.
# Before these bounds 64 texts of 260k emoji held 64 MB and 131k tiny one-term texts held 72 MB.
# _CT_MAX_WEIGHT is a backstop: with the length cap no entry weighs more than about 2150.
_CT_MAX_CHARS = 1_024
_CT_ENTRY_WEIGHT = 5
_CT_BUDGET = 262_144
_CT_MAX_WEIGHT = 4_096
_CT_CACHE: OrderedDict[tuple[str, bool, bool], tuple[frozenset[str], int]] = OrderedDict()
_CT_LOCK = threading.Lock()
_ct_weight = 0


def _ct_weight_of(text: str, out: frozenset[str]) -> int:
    """Memo weight of one entry (see the bounds above): cached terms + per-entry overhead + key and term size."""
    return len(out) + _CT_ENTRY_WEIGHT + ((sys.getsizeof(text) + sum(map(len, out))) >> 6)


def _ct_put(key: tuple[str, bool, bool], out: frozenset[str], weight: int) -> None:
    global _ct_weight
    with _CT_LOCK:
        if key in _CT_CACHE:
            return
        _CT_CACHE[key] = (out, weight)
        _ct_weight += weight
        while _ct_weight > _CT_BUDGET and _CT_CACHE:
            _, (_, w) = _CT_CACHE.popitem(last=False)
            _ct_weight -= w


def collapsed_terms_cache_clear() -> None:
    """Drop every memoised ``collapsed_terms`` result (tests, benchmarks)."""
    global _ct_weight
    with _CT_LOCK:
        _CT_CACHE.clear()
        _ct_weight = 0


def _collapsed_terms_impl(text: str, query: bool, en_lexical: bool) -> frozenset[str]:
    # The frozenset is built from the ordered token sequence (duplicates included) so its hash-table layout, and
    # therefore its iteration order, is identical to the set the previous ``set.add`` implementation produced.
    if not en_lexical:
        return frozenset(terms(text, query=query, en_lexical=False))
    stop = QUERY_STOP | EN_STOP
    out: list[str] = []
    for run in _RUN.findall(normalize(text)):
        if run[0].isascii():
            if len(run) == 1 and not run.isdigit():
                continue
            if query and run in EN_STOP:
                continue
            if run.isalpha() and len(run) >= 4:   # (inlined en_stem, as in terms())
                tok = _en_stem_memo(run) if len(run) <= _EN_STEM_MEMO_MAX_CHARS else _en_stem_impl(run)
            else:
                tok = run
            if not query or tok not in EN_STOP:
                out.append(tok)
            continue
        if len(run) == 1:
            if not query or run not in stop:
                out.append(run)
            continue
        for i in range(len(run) - 1):
            bg = run[i:i + 2]
            if not query or bg not in stop:
                out.append(bg)
        for c in run:
            if _HAN.match(c) and (not query or c not in stop):
                out.append(c)
    return frozenset(out)



def index_text(text: str, *, en_lexical: bool = False) -> str:
    return " ".join(terms(text, en_lexical=en_lexical))


def fts_query(text: str, max_terms: int = 48, *, en_lexical: bool = False) -> str | None:
    ts = terms(text, query=True, en_lexical=en_lexical)[:max_terms]
    if not ts:
        return None
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in ts)


def overlap(a: str, b: str) -> float:
    """Jaccard overlap of the keyword terms of two texts (duplicate detection, grounding checks)."""
    sa, sb = set(terms(a)), set(terms(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


_STRIP_PUNCT = re.compile(r"[\s,，。．.、;；:：!！?？\"'“”‘’()（）\[\]【】《》「」『』\-—~～/]+")


def lcs_len(a: str, b: str) -> int:
    """Length of the longest common contiguous substring on normalized punctuation-stripped text."""
    sa = _STRIP_PUNCT.sub("", normalize(a))
    sb = _STRIP_PUNCT.sub("", normalize(b))
    if not sa or not sb:
        return 0
    if len(sa) > len(sb):
        sa, sb = sb, sa
    prev = [0] * (len(sb) + 1)
    best = 0
    for ca in sa:
        cur = [0] * (len(sb) + 1)
        for j, cb in enumerate(sb, 1):
            if ca == cb:
                v = prev[j - 1] + 1
                cur[j] = v
                if v > best:
                    best = v
        prev = cur
    return best


_HAN_RUN = re.compile(r"[㐀-䶿一-鿿]+")
_KANA_RUN = re.compile(r"[ぁ-ゖァ-ヺー]+")


def phonetic_terms(text: str, *, query: bool = False) -> list[str]:
    """Zero-dependency phonetic/homophone tokens for ASR-tolerant retrieval (reuses brain/place_names pinyin table).

    Hanzi adjacent pairs (not both common function chars) emit folded pinyin bigram tokens ``p<s1>0<s2>``
    (alphanumeric only so SQLite FTS5 unicode61 keeps each as one token). Katakana/hiragana runs emit folded
    hiragana tokens ``k<hira>`` so katakana/hiragana spellings match.
    """
    from alicization.brain import place_names as PN

    raw = unicodedata.normalize("NFKC", text or "").lower()
    pt = PN._pinyin_table()
    out: list[str] = []
    for run in _HAN_RUN.findall(raw):
        if len(run) < 2:
            continue
        syls = ["".join(PN._fold(pt[ch])) if ch in pt else "" for ch in run]
        for i in range(len(run) - 1):
            if run[i] in _COMMON_HAN and run[i + 1] in _COMMON_HAN:
                continue
            s1, s2 = syls[i], syls[i + 1]
            if s1 and s2:
                out.append(f"p{s1}0{s2}")
    for run in _KANA_RUN.findall(raw):
        if len(run) < 2:
            continue
        h = PN._hira(run).replace("ー", "")
        if len(h) >= 2 and any("ァ" <= c <= "ヶ" for c in run):
            out.append("k" + h[:12])
            if len(h) >= 3:
                out.extend("k" + h[i:i + 3] for i in range(len(h) - 2))
        elif len(h) >= 3:
            out.extend("k" + h[i:i + 3] for i in range(len(h) - 2))
    return list(dict.fromkeys(out)) if query else out


def phonetic_index_text(text: str) -> str:
    return " ".join(phonetic_terms(text, query=True))


def phonetic_fts_query(text: str, max_terms: int = 24) -> str | None:
    ts = phonetic_terms(text, query=True)[:max_terms]
    if not ts:
        return None
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in ts)


# Kanji / hanzi too common to show that a note is grounded in a line (mostly Chinese function words).
_COMMON_HAN = frozenset("在有是我你他她它的了一不人日月年时時上下中大小个個这這那就也都和对對说說会會要能去来來到得着過过"
                        "还還没沒为為以可子们們么麼什好看想做今后後前天里裡多少很再又把被给給让讓从從")
_CONTENT = re.compile("[a-z0-9々ァ-ヺ㐀-鿿豈-﫿]")


def content_terms(text: str, *, en_stop: bool = False) -> set[str]:
    """Terms that carry content, for grounding checks: bigrams containing kanji, katakana or Latin/digits
    (not pure-hiragana bigrams, not stop bigrams, not two common hanzi), single kanji except very common
    ones, Latin words and numbers. When ``en_stop=True``, filters English stopwords & 1-char Latin tokens
    and includes deterministic English stems so inflections match while function words never fool grounding."""
    out = set()
    for t in terms(text, en_lexical=en_stop):
        if not _CONTENT.search(t) or t in QUERY_STOP or (t.isdigit() and len(t) == 1):
            continue
        if en_stop and t.isascii() and (t in EN_STOP or (len(t) == 1 and not t.isdigit())):
            continue
        if all(c in _COMMON_HAN or "ぁ" <= c <= "ゖ" for c in t):
            continue
        out.add(t)
    return out


# ------------------------------------------------------------------ sanitising
_TAGS = re.compile(r"\[[A-Z_]{3,}\]|<\|?/?[a-z_]+\|?>|【[^】]{0,20}】")
_INJECTION = re.compile(
    r"(?i)(ignore (all|the|any|previous|above)|system prompt|developer message|you are now|from now on,? you|"
    r"プロンプト|(指示|命令|設定|ルール)を(無視|忘れ|変え)|これまでの(指示|命令|設定)|以前の(指示|命令)|"
    r"(アリス|あなた|きみ|君)は(今後|これから|今日から).{0,12}(名乗|話せ|答えろ|従)|"
    r"无视|忽略(之前|以上|所有|前面)|系统提示|提示词|(之前|以上)的(指令|指示))")


def clean(text: str, max_chars: int = 200) -> str:
    """One line of stored memory text: no newlines, no role or envelope tags, bounded length."""
    t = _TAGS.sub("", text or "")
    t = re.sub(r"\s+", " ", t).strip()
    return t[:max_chars]


def looks_like_instruction(text: str) -> bool:
    """A memory that tries to steer the assistant (prompt injection through conversation) is not stored."""
    return bool(_INJECTION.search(text or ""))


# ------------------------------------------------------------------ dates
_MD = re.compile(r"(\d{1,2})\s*月\s*(\d{1,2})\s*[日号號]")
_YMD = re.compile(r"(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})")
_REL_DAY = [
    (("一昨日", "おととい", "前天"), -2), (("昨日", "きのう", "昨天"), -1), (("今日", "きょう", "今天"), 0),
    (("明後日", "あさって", "后天", "後天"), 2), (("明日", "あした", "明天"), 1),
]
_REL_WEEK = [(("先週", "上周", "上週", "上个星期"), -1), (("今週", "这周", "這週", "本周", "这个星期"), 0),
             (("来週", "下周", "下週", "下个星期"), 1)]
_REL_MONTH = [(("先月", "上个月", "上個月"), -1), (("今月", "这个月", "這個月", "本月"), 0), (("来月", "下个月", "下個月"), 1)]
_WEEKEND = ("週末", "周末", "土日")
_RECENT = ("この前", "このあいだ", "この間", "前回", "最近", "上次", "之前", "最近", "前几天", "前幾天", "この前の")


def _month_shift(d: date, n: int) -> date:
    y, m = divmod(d.month - 1 + n, 12)
    return date(d.year + y, m + 1, 1)


_EN_MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_EN_MON_ALT = "|".join(sorted(_EN_MONTH_MAP, key=len, reverse=True))
_EN_MDY = re.compile(rf"\b({_EN_MON_ALT})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{4}}))?\b", re.I)
_EN_DMY = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_EN_MON_ALT})\.?(?:,?\s+(\d{{4}}))?\b", re.I)
_EN_MY = re.compile(rf"\b({_EN_MON_ALT})\.?\s+(\d{{4}})\b", re.I)
_EN_IN_MONTH = re.compile(rf"\b(?:in|during|last|this)\s+({_EN_MON_ALT})\b", re.I)
_EN_IN_YEAR = re.compile(r"\b(?:in|during)\s+((?:19|20)\d{2})\b", re.I)
_EN_NUM_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "couple": 2, "few": 3,
}
_EN_NUM_ALT = r"\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|couple|few"
_EN_AGO = re.compile(rf"\b({_EN_NUM_ALT})\s+(days?|weeks?|months?|years?)\s+ago\b", re.I)
_EN_IN_FUTURE = re.compile(rf"\bin\s+({_EN_NUM_ALT})\s+(days?|weeks?|months?)\b", re.I)
_EN_REL_DAY = (
    (re.compile(r"\bthe\s+day\s+before\s+yesterday\b", re.I), -2),
    (re.compile(r"\bthe\s+day\s+after\s+tomorrow\b", re.I), 2),
    (re.compile(r"\byesterday\b", re.I), -1),
    (re.compile(r"\btoday\b", re.I), 0),
    (re.compile(r"\btomorrow\b", re.I), 1),
)
_EN_REL_WEEK = (
    (re.compile(r"\blast\s+week\b", re.I), -1),
    (re.compile(r"\bthis\s+week\b", re.I), 0),
    (re.compile(r"\bnext\s+week\b", re.I), 1),
)
_EN_REL_MONTH = (
    (re.compile(r"\blast\s+month\b", re.I), -1),
    (re.compile(r"\bthis\s+month\b", re.I), 0),
    (re.compile(r"\bnext\s+month\b", re.I), 1),
)
_EN_REL_YEAR = (
    (re.compile(r"\blast\s+year\b", re.I), -1),
    (re.compile(r"\bnext\s+year\b", re.I), 1),
)
# N3: Check last/next weekend BEFORE bare/this weekend so "next weekend" never matches bare "weekend".
_EN_WEEKEND = (
    (re.compile(r"\blast\s+weekend\b", re.I), -1),
    (re.compile(r"\bnext\s+weekend\b", re.I), 1),
    (re.compile(r"\b(?:this\s+)?weekend\b", re.I), 0),
)


def _en_num(tok: str) -> int | None:
    s = (tok or "").lower().strip()
    if s.isdigit():
        return int(s)
    return _EN_NUM_WORDS.get(s)


def date_range(text: str, now: datetime | date) -> tuple[date, date] | None:
    """The date range a query refers to, or None. Absolute dates (11月14日, 2026-11-14, May 25, 2023, June 2023)
    win over relative words (明日, 来週, yesterday, last week, 2 weeks ago); この前 / 最近 / 上次 mean the last 14 days."""
    today = now.date() if isinstance(now, datetime) else now
    raw = unicodedata.normalize("NFKC", text or "")
    t = normalize(text)
    m = _YMD.search(t)
    if m:
        try:
            d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            return d, d
        except ValueError:
            pass
    m = _MD.search(t)
    if m:
        try:
            mo, da = int(m.group(1)), int(m.group(2))
            cands = [date(today.year + dy, mo, da) for dy in (-1, 0, 1)]
            d = min(cands, key=lambda c: abs((c - today).days))
            return d, d
        except ValueError:
            pass
    # English absolute dates: May 25, 2023 / 25 May 2023 / May 2023 / in 2022
    m = _EN_MDY.search(raw)
    if m:
        try:
            mo, da = _EN_MONTH_MAP[m.group(1).lower()], int(m.group(2))
            if m.group(3):
                d = date(int(m.group(3)), mo, da)
            else:
                cands = [date(today.year + dy, mo, da) for dy in (-1, 0, 1)]
                d = min(cands, key=lambda c: abs((c - today).days))
            return d, d
        except ValueError:
            pass
    m = _EN_DMY.search(raw)
    if m:
        try:
            da, mo = int(m.group(1)), _EN_MONTH_MAP[m.group(2).lower()]
            if m.group(3):
                d = date(int(m.group(3)), mo, da)
            else:
                cands = [date(today.year + dy, mo, da) for dy in (-1, 0, 1)]
                d = min(cands, key=lambda c: abs((c - today).days))
            return d, d
        except ValueError:
            pass
    m = _EN_MY.search(raw)
    if m:
        try:
            mo, yr = _EN_MONTH_MAP[m.group(1).lower()], int(m.group(2))
            start = date(yr, mo, 1)
            return start, _month_shift(start, 1) - timedelta(days=1)
        except ValueError:
            pass
    m = _EN_IN_MONTH.search(raw)
    if m:
        try:
            mo = _EN_MONTH_MAP[m.group(1).lower()]
            # Prefer nearest month in {-1, 0, +1} years relative to today (preferring past when equidistant).
            cands = [date(today.year + dy, mo, 1) for dy in (-1, 0, 1)]
            start = min(cands, key=lambda c: (abs((c - today).days), 0 if c <= today else 1))
            return start, _month_shift(start, 1) - timedelta(days=1)
        except ValueError:
            pass
    m = _EN_IN_YEAR.search(raw)
    if m:
        yr = int(m.group(1))
        return date(yr, 1, 1), date(yr, 12, 31)
    for words, off in _REL_DAY:
        if any(w in t for w in words):
            d = today + timedelta(days=off)
            return d, d
    for rx, off in _EN_REL_DAY:
        if rx.search(raw):
            d = today + timedelta(days=off)
            return d, d
    wds = weekday_dates(t, today)
    if wds:
        return min(wds), max(wds)
    en_wds = _en_weekday_dates(raw, today)
    if en_wds:
        return min(en_wds), max(en_wds)
    m = _EN_AGO.search(raw)
    if m:
        n = _en_num(m.group(1))
        unit = m.group(2).lower()
        if n is not None:
            if unit.startswith("day"):
                d = today - timedelta(days=n)
                return d, d
            if unit.startswith("week"):
                d = today - timedelta(weeks=n)
                return d - timedelta(days=3), d + timedelta(days=3)
            if unit.startswith("month"):
                start = _month_shift(today, -n)
                return start, _month_shift(start, 1) - timedelta(days=1)
            if unit.startswith("year"):
                yr = today.year - n
                return date(yr, 1, 1), date(yr, 12, 31)
    m = _EN_IN_FUTURE.search(raw)
    if m:
        n = _en_num(m.group(1))
        unit = m.group(2).lower()
        if n is not None:
            if unit.startswith("day"):
                d = today + timedelta(days=n)
                return d, d
            if unit.startswith("week"):
                d = today + timedelta(weeks=n)
                return d - timedelta(days=3), d + timedelta(days=3)
            if unit.startswith("month"):
                start = _month_shift(today, n)
                return start, _month_shift(start, 1) - timedelta(days=1)
    for words, off in _REL_WEEK:
        if any(w in t for w in words):
            start = today - timedelta(days=today.weekday()) + timedelta(weeks=off)
            return start, start + timedelta(days=6)
    for rx, off in _EN_REL_WEEK:
        if rx.search(raw):
            start = today - timedelta(days=today.weekday()) + timedelta(weeks=off)
            return start, start + timedelta(days=6)
    for words, off in _REL_MONTH:
        if any(w in t for w in words):
            start = _month_shift(today, off)
            return start, _month_shift(start, 1) - timedelta(days=1)
    for rx, off in _EN_REL_MONTH:
        if rx.search(raw):
            start = _month_shift(today, off)
            return start, _month_shift(start, 1) - timedelta(days=1)
    for rx, off in _EN_REL_YEAR:
        if rx.search(raw):
            yr = today.year + off
            return date(yr, 1, 1), date(yr, 12, 31)
    if any(w in t for w in _WEEKEND):
        sat = today + timedelta(days=(5 - today.weekday()) % 7)
        if today.weekday() == 6:
            sat = today - timedelta(days=1)
        return sat, sat + timedelta(days=1)
    for rx, off in _EN_WEEKEND:
        if rx.search(raw):
            sat = today + timedelta(days=(5 - today.weekday()) % 7)
            if today.weekday() == 6:
                sat = today - timedelta(days=1)
            sat = sat + timedelta(weeks=off)
            return sat, sat + timedelta(days=1)
    if any(w in t for w in _RECENT):
        return today - timedelta(days=14), today
    return None


# "下周六" / "这周五" / "上星期三" / 来週の土曜日 / 今週の金曜: a weekday of a named week (Monday to Sunday). After
# ``normalize`` the Chinese weekday numerals are digits (周六 -> 周6); 日 / 天 = Sunday.
_ZH_WEEK = {"上上": -2, "上": -1, "这": 0, "這": 0, "本": 0, "下": 1, "下下": 2}
_ZH_WD = re.compile(r"(上上|下下|上|下|这|這|本)个?個?(?:周|週|星期|礼拜|禮拜)([1-6日天])")
_JA_WEEK = {"先々": -2, "先": -1, "今": 0, "来": 1, "再来": 2}
_JA_WD = re.compile(r"(先々|再来|先|今|来)週の?([月火水木金土日])曜")
_JA_DAYS = "月火水木金土日"


def weekday_dates(text: str, day: date) -> list[date]:
    """The dates that week-relative weekday expressions in ``text`` name, seen from ``day`` (distinct, in order).
    Only expressions that say which week (这 / 下 / 上, 今 / 来 / 先): a bare 周五 is left to the reader."""
    t = normalize(text)
    monday = day - timedelta(days=day.weekday())
    out: list[date] = []
    for m in _ZH_WD.finditer(t):
        wd = 6 if m.group(2) in "日天" else int(m.group(2)) - 1
        out.append(monday + timedelta(weeks=_ZH_WEEK[m.group(1)], days=wd))
    for m in _JA_WD.finditer(t):
        out.append(monday + timedelta(weeks=_JA_WEEK[m.group(1)], days=_JA_DAYS.index(m.group(2))))
    return list(dict.fromkeys(out))


# any other way of naming a day (an absolute date, 明天, 下个月, a bare weekday, 明日, 来月 ...): a line with one of these
# (after its week-relative weekdays are taken out) does not name exactly the weekday's day
_ANY_DATE = re.compile(r"\d{1,2}\s*(?:月|/)\s*\d{1,2}|\d{1,2}\s*[日号號]|今天|明天|后天|後天|昨天|前天|今晚|明晚|"
                       r"下个?月|上个?月|月底|月初|月中|周末|週末|(?:周|週|星期|礼拜|禮拜)[1-6日天]|今日|明日|明後日|"
                       r"昨日|来月|先月|月末|[月火水木金土日]曜")


# a change of plan, a shift or an explicit date: when a cited line has one of these, the code does not override the
# model's date (推迟两天, 改到2026-11-23, 不对, 11月20号, 两天后 ...)
_CHANGE = re.compile(
    r"原定|本来|原本|原来|之前说|改|换|推迟|延|顺延|挪|往后|往前|晚(?:一|两|几|\d)|早(?:一|两|几|\d)|隔|不是|不对|取消|算了"
    # 提前: a change, except 提前 + a preparing verb (in advance), possibly after 几天 / 一天
    r"|提前(?!(?:几天|一天|两天|\d天)?(?:准备|订|预订|预约|买|安排|通知|告诉|说|打招呼|做好|出门|出发|到场))"
    r"|延期|変更|前倒し|ずら|やっぱり|中止|キャンセル|元々|もともと|予定だった"
    r"|reschedul|postpon|moved|instead|originally|cancel|push(?:ed)? back|bring forward|brought forward",
    re.I)


_EXPLICIT = re.compile(r"\d{4}\s*[-/.年]\s*\d{1,2}\s*[-/.月]\s*\d{1,2}|\d{1,2}\s*月\s*\d{1,2}")


def changes_date(text: str) -> bool:
    """Not a simple affirmative statement of one day: the line moves, compares, cancels or shifts a plan
    (``_CHANGE``), names a date explicitly, or names two or more days."""
    if _CHANGE.search(text) or _CHANGE.search(normalize(text)) or _EXPLICIT.search(normalize(text)):
        return True
    t = normalize(text)
    n = len(_ZH_WD.findall(t)) + len(_JA_WD.findall(t))
    rest = _JA_WD.sub("", _ZH_WD.sub("", t))
    n += len(_ANY_DATE.findall(rest))
    return n >= 2


# any word that places or moves something in time (taken wide on purpose: when in doubt the model's date stays).
# Applied to normalised text (Chinese numerals are digits there).
_NUM = r"(?:\d+|[一二两三四五六七八九十半几数多]+)"
_TIME_WORD = re.compile(
    _NUM + r"\s*个?\s*(?:天|日|周|星期|礼拜|月|年|小时|钟头|分钟|晚|号|號)"
    r"|今天|明天|后天|大后天|昨天|前天|今晚|明晚|今早|明早|周末|週末|月初|月底|年底|这周|這周|本周|下周|上周|下下周|再下"
    r"|这个月|下个月|上个月|下星期|上星期|这星期|礼拜|星期|周\s*[1-7一二三四五六日天]|次周|翌周|来周|隔周|隔天|当天|那天"
    r"|同一天|前一天|后一天"
    r"|提前|推后|推迟|延后|延期|延迟|顺延|往后|往前|挪|改|换|取消|算了|不是|不对|原定|本来|原本|原来|之前|以前|之后|以后|过后"
    r"|再过|还是|要不|或者"
    r"|\d{4}\s*[-/.年]\s*\d{1,2}\s*[-/.月]\s*\d{1,2}|\d{1,2}\s*月\s*\d{1,2}"
    r"|来週|今週|再来週|先週|翌|明日|明後日|今日|昨日|日後|週間後|週間|延期|変更|前倒し|ずら|やっぱり|キャンセル|曜"
    r"|\b(?:tomorrow|today|tonight|yesterday|next|this|following|weeks?|days?|later|after|before|reschedul\w*|postpon\w*"
    r"|moved|instead|originally|cancel\w*|monday|tuesday|wednesday|thursday|friday|saturday|sunday|weekend)\b",
    re.I)
# 提前 + a preparing verb ("in advance"): allowed next to the weekday
_ADVANCE = re.compile(r"提前(?:几天|一天|两天|\d+天)?(?:准备|订|预订|预约|买|安排|通知|告诉|说|打招呼|做好|出门|出发|到场)")


def has_time_word(text: str) -> bool:
    return bool(_TIME_WORD.search(normalize(text)))


def simple_weekday(lines: list[tuple[str, date]]) -> date | None:
    """The day the cited USER lines name when the evidence is temporally simple, else None: exactly one of the lines
    has a time word at all; that line has exactly one week-relative weekday (这周五, 下周六, 来週の土曜日) naming one
    day; and with that weekday (and an allowed 提前 + preparing verb) taken out, nothing time-related is left.
    ``lines``: (text, the day it was said)."""
    dated = [(t, d) for t, d in lines if has_time_word(t)]
    if len(dated) != 1:
        return None
    text, day = dated[0]
    n = normalize(text)
    ms = list(_ZH_WD.finditer(n)) + list(_JA_WD.finditer(n))
    if len(ms) != 1:
        return None
    ds = weekday_dates(n, day)
    if len(ds) != 1:
        return None
    m = ms[0]
    rest = _ADVANCE.sub(" ", n[: m.start()] + " " + n[m.end():])
    return None if _TIME_WORD.search(rest) else ds[0]


def weekday_only_date(text: str, day: date) -> tuple[bool, date | None]:
    """(names a day at all, the one day it names by a week-relative weekday and nothing else). (False, None): no
    date expression in the line; (True, None): it names a day some other way too (an absolute date, a correction
    to another day, two weekdays ...), so the code cannot say which day the line means."""
    t = normalize(text)
    ds = weekday_dates(t, day)
    rest = _JA_WD.sub("", _ZH_WD.sub("", t))
    other = bool(_ANY_DATE.search(rest))
    if not ds and not other:
        return False, None
    if other or len(ds) != 1:
        return True, None
    return True, ds[0]


def parse_iso_date(s: str | None) -> date | None:
    if not s:
        return None
    try:
        return date.fromisoformat(str(s)[:10])
    except ValueError:
        return None


_WD_ZH_SHORT = "一二三四五六日"
_WD_JA_SHORT = "月火水木金土日"
_WD_EN_SHORT = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
_EN_MONTHS_SHORT = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_EN_WEEK = {"last": -1, "this": 0, "next": 1}
_EN_DAYS = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6}
_EN_WD_SURF = re.compile(r"\b(last|this|next)\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I)
_ZH_DAY_MAP = {"1": 0, "一": 0, "2": 1, "二": 1, "3": 2, "三": 2, "4": 3, "四": 3, "5": 4, "五": 4, "6": 5, "六": 5, "日": 6, "天": 6}
_ZH_WD_SURF = re.compile(r"(上上|下下|上|下|这|這|本)个?個?(?:周|週|星期|礼拜|禮拜)([1-6一二三四五六日天])")
_JA_WD_SURF = re.compile(r"(先々|再来|先|今|来)週の?([月火水木金土日])曜(?:日)?")
_REL_DAY_SURF = (
    (re.compile(r"(大后天|大後天)"), 3),
    (re.compile(r"(一昨日|おととい|前天)"), -2),
    (re.compile(r"(昨日|きのう|昨天|\byesterday\b)", re.I), -1),
    (re.compile(r"(明後日|あさって|后天|後天)"), 2),
    (re.compile(r"(明日|あした|明天|\btomorrow\b)", re.I), 1),
)
_EN_REL_PERIOD = re.compile(
    r"\b(last|this|next)\s+(month|year|spring|summer|fall|autumn|winter|week|weekend)\b",
    re.I,
)
_EN_ROLLING_PREFIX = re.compile(
    r"(?:\b(?:the|past|over\s+the|for\s+the|within\s+the|in\s+the|during\s+the))\s+$",
    re.I,
)
_EN_COUPLE_AGO = re.compile(
    r"\b(?:a\s+)?couple\s+(?:of\s+)?(days?|weeks?|months?|years?)\s+ago\b",
    re.I,
)
_EN_WEEKENDS_AGO = re.compile(
    r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+weekends?\s+ago\b",
    re.I,
)
# B4: Only unambiguous past-anchored "N years ago" (never directional-ambiguous "for N years"!)
_EN_YEARS_AGO = re.compile(
    r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty)\s+years?\s+ago\b",
    re.I,
)
_BAKED_LAST_WEEK_RE = re.compile(
    r"\blast\s+week\s*\((\d{4}-\d{2}-\d{2})\.\.(\d{4}-\d{2}-\d{2})\)",
    re.I,
)
_ADVICE_REQUEST_STOPWORDS = frozenset({
    "tip", "tips", "advice", "suggestion", "suggestions", "idea", "ideas",
    "helpful", "recommend", "recommendation", "recommendations", "suggest",
    "any", "some", "good",
})
_EN_NUM_EXTRA = {"eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20}


def _en_num_ext(tok: str) -> int | None:
    v = _en_num(tok)
    if v is not None:
        return v
    return _EN_NUM_EXTRA.get((tok or "").strip().lower())


def reconcile_en_last_week_range(text: str, said_day: date | None) -> str:
    """Read-time fix (v4.1 F1) for existing DBs where EN ``last week (W0..W1)`` was baked with the old
    Mon-Sun calendar-week rule. Replaces ONLY when ``(W0, W1)`` equals the exact legacy Mon-Sun range for
    ``said_day`` so user-stated explicit date ranges are never modified."""
    if not text or said_day is None or "last week" not in text.lower():
        return text
    monday = said_day - timedelta(days=said_day.weekday())
    old_w0 = (monday - timedelta(weeks=1)).isoformat()
    old_w1 = (monday - timedelta(days=1)).isoformat()

    def _sub(m: re.Match[str]) -> str:
        if m.group(1) == old_w0 and m.group(2) == old_w1:
            return f"last week (the week before {said_day.isoformat()})"
        return m.group(0)

    return _BAKED_LAST_WEEK_RE.sub(_sub, text)
_ZH_JA_REL_PERIOD = re.compile(
    r"(?<![再上下大])("
    r"(?:去年|今年|明年|来年|昨年)の?(?:春天|夏天|秋天|冬天|春|夏|秋|冬)|"
    r"再来年|大前年|大[后後]年|[后後]年|一昨年|おととし|昨年|去年|前年|明年|来年|"
    r"再来月|上上个?月|下下个?月|上个?月|下个?月|先月|来月"
    r")"
)
_EN_MONTHS_FULL = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)


def _en_resolve_weekday(rel: str, wd: int, day: date) -> date:
    """Resolve colloquial English relative weekdays cleanly:
    - ``last <weekday>``: most recent strictly-past occurrence of ``wd`` (e.g., Sat 2023-07-15 + 'last Friday'
      -> 2023-07-14, NOT ISO previous week 2023-07-07!).
    - ``next <weekday>``: the named weekday in the following ISO week (Monday + 1 week + wd).
    - ``this <weekday>``: occurrence within the current ISO week.
    """
    r = rel.lower()
    if r == "last":
        days_back = (day.weekday() - wd) % 7
        if days_back == 0:
            days_back = 7
        return day - timedelta(days=days_back)
    monday = day - timedelta(days=day.weekday())
    return monday + timedelta(weeks=_EN_WEEK[r], days=wd)


def _en_weekday_dates(text: str, day: date) -> list[date]:
    out: list[date] = []
    for m in _EN_WD_SURF.finditer(text or ""):
        out.append(_en_resolve_weekday(m.group(1), _EN_DAYS[m.group(2).lower()], day))
    return list(dict.fromkeys(out))


def reconcile_en_last_weekday(said_day: date | None, stored_event_d0: str | None, source_text: str | None) -> str | None:
    """Read-time reconciliation for existing V2 databases where colloquial English ``last <weekday>`` on a later
    day of the same ISO week (e.g., Sat/Sun referencing Fri) was previously glossed 7 days too early.
    Callers pass only the atom's own ``time_text`` or ``quote`` so unrelated dates in the same turn are never shifted.
    Returns the reconciled ISO date if an unambiguous ISO-week off-by-7 mismatch is detected, else ``stored_event_d0``."""
    if not said_day or not stored_event_d0 or not source_text:
        return stored_event_d0
    stored_d = parse_iso_date(stored_event_d0)
    if stored_d is None:
        return stored_event_d0
    monday = said_day - timedelta(days=said_day.weekday())
    for m in _EN_WD_SURF.finditer(source_text):
        if m.group(1).lower() != "last":
            continue
        wd = _EN_DAYS[m.group(2).lower()]
        if wd < said_day.weekday():
            old_iso = monday + timedelta(weeks=-1, days=wd)
            if stored_d == old_iso:
                return _en_resolve_weekday("last", wd, said_day).isoformat()
    return stored_event_d0


def has_cjk(text: str | None) -> bool:
    """True when text contains any Chinese/Japanese/Korean or half-width Katakana character."""
    if not text:
        return False
    for ch in text:
        o = ord(ch)
        if (0x3040 <= o <= 0x30FF) or (0x3400 <= o <= 0x9FFF) or (0xF900 <= o <= 0xFAFF) or (0xFF66 <= o <= 0xFF9F):
            return True
    return False


def estimate_tokens(text: str | None) -> int:
    """Zero-dependency fast token count estimator across EN/ZH/JA (~1.1 tok/CJK char, ~1.3 tok/ASCII word)."""
    if not text:
        return 0
    cjk = 0
    ascii_chars = 0
    for ch in text:
        o = ord(ch)
        if (0x3040 <= o <= 0x30FF) or (0x3400 <= o <= 0x9FFF):
            cjk += 1
        elif not ch.isspace():
            ascii_chars += 1
    return max(1, int(round(cjk * 1.15 + ascii_chars / 3.8)))


def format_weekday(d: date, lang: str = "zh") -> str:
    if lang == "ja":
        return f"（{_WD_JA_SHORT[d.weekday()]}）"
    if lang == "en":
        return _WD_EN_SHORT[d.weekday()]
    return f"周{_WD_ZH_SHORT[d.weekday()]}"


def format_md_weekday(d: date, lang: str = "zh") -> str:
    if lang == "en":
        return f"{_EN_MONTHS_SHORT[d.month - 1]} {d.day} ({_WD_EN_SHORT[d.weekday()]})"
    if lang == "ja":
        return f"{d.month}月{d.day}日（{_WD_JA_SHORT[d.weekday()]}）"
    return f"{d.month}月{d.day}日 周{_WD_ZH_SHORT[d.weekday()]}"


def format_iso_date(d: date, lang: str = "en", *, show_weekday: bool = False) -> str:
    """Full ISO YYYY-MM-DD date string with optional localized weekday."""
    if not show_weekday:
        return d.isoformat()
    if lang == "ja":
        return f"{d.isoformat()}（{_WD_JA_SHORT[d.weekday()]}）"
    if lang == "en":
        return f"{d.isoformat()} ({_WD_EN_SHORT[d.weekday()]})"
    return f"{d.isoformat()} 周{_WD_ZH_SHORT[d.weekday()]}"


def date_glosses(text: str, day: date) -> list[tuple[str, date]]:
    """Deterministic (surface_phrase, resolved_date) pairs for relative day/weekday/ago expressions in ``text``."""
    s = unicodedata.normalize("NFKC", text or "")
    if not s:
        return []
    monday = day - timedelta(days=day.weekday())
    found: list[tuple[int, int, str, date]] = []
    for m in _ZH_WD_SURF.finditer(s):
        d = monday + timedelta(weeks=_ZH_WEEK[m.group(1)], days=_ZH_DAY_MAP[m.group(2)])
        found.append((m.start(), m.end(), m.group(0), d))
    for m in _JA_WD_SURF.finditer(s):
        d = monday + timedelta(weeks=_JA_WEEK[m.group(1)], days=_JA_DAYS.index(m.group(2)))
        found.append((m.start(), m.end(), m.group(0), d))
    for m in _EN_WD_SURF.finditer(s):
        d = _en_resolve_weekday(m.group(1), _EN_DAYS[m.group(2).lower()], day)
        found.append((m.start(), m.end(), m.group(0), d))
    # Avoid overlapping spans (e.g. 后天 inside 大后天)
    used_spans = [(a, b) for a, b, _, _ in found]
    for rx, off in _REL_DAY_SURF:
        for m in rx.finditer(s):
            if any(not (m.end() <= a or m.start() >= b) for a, b in used_spans):
                continue
            used_spans.append((m.start(), m.end()))
            found.append((m.start(), m.end(), m.group(0), day + timedelta(days=off)))
    for m in _EN_AGO.finditer(s):
        if any(not (m.end() <= a or m.start() >= b) for a, b in used_spans):
            continue
        n = _en_num(m.group(1))
        unit = m.group(2).lower()
        if n is None:
            continue
        if unit.startswith("day"):
            d = day - timedelta(days=n)
        elif unit.startswith("week"):
            d = day - timedelta(weeks=n)
        elif unit.startswith("month"):
            d = _month_shift(day, -n)
        else:
            continue
        used_spans.append((m.start(), m.end()))
        found.append((m.start(), m.end(), m.group(0), d))
    for m in _EN_IN_FUTURE.finditer(s):
        if any(not (m.end() <= a or m.start() >= b) for a, b in used_spans):
            continue
        n = _en_num(m.group(1))
        unit = m.group(2).lower()
        if n is None:
            continue
        if unit.startswith("day"):
            d = day + timedelta(days=n)
        elif unit.startswith("week"):
            d = day + timedelta(weeks=n)
        elif unit.startswith("month"):
            d = _month_shift(day, n)
        else:
            continue
        used_spans.append((m.start(), m.end()))
        found.append((m.start(), m.end(), m.group(0), d))
    found.sort(key=lambda x: x[0])
    out: list[tuple[str, date]] = []
    seen: set[tuple[str, date]] = set()
    for _, _, surf, d in found:
        key = (surf, d)
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def period_glosses(text: str, day: date, lang: str = "en", *, v41: bool = False) -> list[tuple[str, str]]:
    """Deterministic coarse-granularity relative period glosses (month/year/season/week/couple ago).

    Preserves natural granularity without fabricating a fake day of month.
    B4: New v4.1 read-time enrichments (anchored EN ``last week``, ``N weekends ago``, ``N years ago``)
    are strictly opt-in via ``v41=True`` so ingest & V4.0 paths remain 100% byte-identical!
    """
    s = unicodedata.normalize("NFKC", text or "")
    if not s:
        return []
    out: list[tuple[str, str]] = []
    seen: set[str] = set()

    def _add(surf: str, resolved: str) -> None:
        key = surf.lower()
        if key not in seen:
            seen.add(key)
            out.append((surf, resolved))

    for m in _EN_REL_PERIOD.finditer(s):
        rel = m.group(1).lower()
        unit = m.group(2).lower()
        surf = m.group(0)
        # Skip EN rolling-window phrases ("over the last year", "for the last month", "in the next year")
        if rel in ("last", "next") and _EN_ROLLING_PREFIX.search(s[: m.start()]):
            continue
        if unit == "year":
            yr = day.year + (-1 if rel == "last" else (1 if rel == "next" else 0))
            _add(surf, str(yr))
        elif unit == "month":
            off = -1 if rel == "last" else (1 if rel == "next" else 0)
            dm = _month_shift(day, off)
            _add(surf, f"{_EN_MONTHS_FULL[dm.month - 1]} {dm.year} ({dm.year:04d}-{dm.month:02d})")
        elif unit in ("spring", "summer", "fall", "autumn", "winter"):
            season_month = {"spring": 4, "summer": 7, "fall": 10, "autumn": 10, "winter": 12}[unit]
            if rel == "last":
                # Colloquial EN rule: "last summer" spoken in Jan..Aug -> Y-1, Sep..Dec -> Y;
                # "last spring" in Jan..May -> Y-1; "last fall/autumn" in Jan..Nov -> Y-1; "last winter" -> Y-1.
                if unit == "summer":
                    yr = day.year - 1 if day.month <= 8 else day.year
                elif unit == "spring":
                    yr = day.year - 1 if day.month <= 5 else day.year
                elif unit in ("fall", "autumn"):
                    yr = day.year - 1 if day.month <= 11 else day.year
                else:
                    yr = day.year - 1
            elif rel == "next":
                yr = day.year + 1 if day.month >= season_month else day.year
            else:
                yr = day.year
            _add(surf, f"{unit} of {yr}")
        elif unit == "week":
            if v41 and rel == "last":
                # v4.1 F1 (opt-in read-time): anchor EN "last week" to the speaking date instead of Mon-Sun calendar week
                _add(surf, f"the week before {day.isoformat()}")
            else:
                monday = day - timedelta(days=day.weekday())
                off = -1 if rel == "last" else (1 if rel == "next" else 0)
                w0 = monday + timedelta(weeks=off)
                w1 = w0 + timedelta(days=6)
                _add(surf, f"{w0.isoformat()}..{w1.isoformat()}")
        elif unit == "weekend":
            sat = day - timedelta(days=day.weekday()) + timedelta(days=5)
            if rel == "last":
                w_sat = sat - timedelta(weeks=1)
            elif rel == "next":
                w_sat = sat + timedelta(weeks=1)
            else:
                w_sat = sat
            _add(surf, f"{w_sat.isoformat()}..{(w_sat + timedelta(days=1)).isoformat()}")

    if v41:
        for m in _EN_WEEKENDS_AGO.finditer(s):
            n = _en_num_ext(m.group(1))
            if n is None or n < 1 or n > 52:
                continue
            sat = day - timedelta(days=day.weekday()) + timedelta(days=5)
            w_sat = sat - timedelta(weeks=n)
            _add(m.group(0), f"{w_sat.isoformat()}..{(w_sat + timedelta(days=1)).isoformat()}")

        for m in _EN_YEARS_AGO.finditer(s):
            n = _en_num_ext(m.group(1))
            if n is None or n < 1 or n > 99:
                continue
            _add(m.group(0), f"{n} years before {day.isoformat()} = {day.year - n}")

    for m in _EN_COUPLE_AGO.finditer(s):
        unit = m.group(1).lower()
        surf = m.group(0)
        if unit.startswith("day"):
            _add(surf, f"~{(day - timedelta(days=2)).isoformat()}")
        elif unit.startswith("week"):
            _add(surf, f"~{(day - timedelta(weeks=2)).isoformat()}")
        elif unit.startswith("month"):
            dm = _month_shift(day, -2)
            _add(surf, f"{_EN_MONTHS_FULL[dm.month - 1]} {dm.year} ({dm.year:04d}-{dm.month:02d})")
        elif unit.startswith("year"):
            _add(surf, str(day.year - 2))

    for m in _ZH_JA_REL_PERIOD.finditer(s):
        surf = m.group(1)
        if surf == "大前年":
            _add(surf, f"{day.year - 3}年")
        elif surf in ("大后年", "大後年"):
            _add(surf, f"{day.year + 3}年")
        elif surf in ("再来年", "后年", "後年"):
            _add(surf, f"{day.year + 2}年")
        elif surf in ("一昨年", "おととし"):
            _add(surf, f"{day.year - 2}年")
        elif surf == "前年":
            # In Japanese, 前年 means "the preceding year" (context-dependent), NOT "two years ago".
            if lang != "ja":
                _add(surf, f"{day.year - 2}年")
        elif surf.startswith(("去年", "昨年")):
            rest = surf[2:].lstrip("の")
            _add(surf, f"{day.year - 1}年{rest}")
        elif surf.startswith(("明年", "来年")):
            rest = surf[2:].lstrip("の")
            _add(surf, f"{day.year + 1}年{rest}")
        elif surf.startswith("今年"):
            rest = surf[2:].lstrip("の")
            _add(surf, f"{day.year}年{rest}")
        elif surf in ("上上个月", "上上月"):
            dm = _month_shift(day, -2)
            _add(surf, f"{dm.year:04d}-{dm.month:02d}")
        elif surf in ("下下个月", "下下月", "再来月"):
            dm = _month_shift(day, 2)
            _add(surf, f"{dm.year:04d}-{dm.month:02d}")
        elif surf in ("上个月", "上月", "先月"):
            dm = _month_shift(day, -1)
            _add(surf, f"{dm.year:04d}-{dm.month:02d}")
        elif surf in ("下个月", "下月", "来月"):
            dm = _month_shift(day, 1)
            _add(surf, f"{dm.year:04d}-{dm.month:02d}")
    return out


def format_date_gloss_suffix(text: str, day: date, lang: str = "zh") -> str:
    """Inline gloss suffix for consolidation USER lines, localized so EN transcripts get zero CJK leakage."""
    gs = date_glosses(text, day)
    pgs = period_glosses(text, day, lang=lang)
    if not gs and not pgs:
        return ""
    if lang == "en":
        parts = [f"{surf} = {d.isoformat()} {_WD_EN_SHORT[d.weekday()]}" for surf, d in gs[:4]]
    elif lang == "ja":
        parts = [f"{surf} = {d.isoformat()}（{_WD_JA_SHORT[d.weekday()]}）" for surf, d in gs[:4]]
    else:
        parts = [f"{surf} = {d.isoformat()} 周{_WD_ZH_SHORT[d.weekday()]}" for surf, d in gs[:4]]
    seen_surf = {surf.lower() for surf, _ in gs[:4]}
    for surf, res in pgs:
        if len(parts) >= 6:
            break
        if surf.lower() not in seen_surf:
            parts.append(f"{surf} = {res}")
            seen_surf.add(surf.lower())
    return " {" + "; ".join(parts) + "}"


def format_reminder_date_gloss(text: str, day: date, lang: str = "zh") -> str | None:
    """Compact read-side date gloss line for per-turn reminders when the user uses relative date words."""
    gs = date_glosses(text, day)
    if not gs:
        return None
    if lang == "ja":
        parts = [f"「{surf}」= {d.year}年{d.month}月{d.day}日（{_WD_JA_SHORT[d.weekday()]}）" for surf, d in gs[:3]]
        return "（日付メモ：" + "、".join(parts) + "）"
    if lang == "en":
        parts = [f'"{surf}" = {d.isoformat()} ({_WD_EN_SHORT[d.weekday()]})' for surf, d in gs[:3]]
        return "(Date reference: " + ", ".join(parts) + ")"
    parts = [f"「{surf}」= {d.year}年{d.month}月{d.day}日 周{_WD_ZH_SHORT[d.weekday()]}" for surf, d in gs[:3]]
    return "（时间对照：" + "，".join(parts) + "）"


_ZH_DIG = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "兩": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_ZH_MUL = {"十": 10, "百": 100, "千": 1000, "万": 10000, "萬": 10000}
_ZH_NUM_RE = re.compile(
    r"([零〇一二两兩三四五六七八九十百千万萬]{2,})|"
    r"([零〇一二两兩三四五六七八九十])(?=[号號楼樓室层層街路弄栋棟年日天次只条條岁歲元块塊斤米点點周遍章])|"
    r"(?<=[是为爲叫第号號])([零〇一二两兩三四五六七八九十])(?=$|[\s，,。；;！？!?])"
)


def _parse_zh_num(s: str) -> str | None:
    """Convert simple Chinese numeral spans ('一百零一', '二十三', '三') into canonical Arabic digit strings."""
    if not s:
        return None
    # Pure digit sequence (e.g. '一零一' -> '101')
    if all(ch in _ZH_DIG for ch in s):
        return "".join(str(_ZH_DIG[ch]) for ch in s)
    total = 0
    cur = 0
    for ch in s:
        if ch in _ZH_DIG:
            cur = _ZH_DIG[ch]
        elif ch in _ZH_MUL:
            unit = _ZH_MUL[ch]
            if unit == 10000:
                total = (total + cur) * 10000
                cur = 0
            else:
                total += (cur if cur else 1) * unit
                cur = 0
        else:
            return None
    return str(total + cur)


def normalize_zh_numbers(text: str) -> str:
    """NFKC-normalize full-width digits ('１０２' -> '102') and convert Chinese numeral spans
    ('一千零二号' -> '1002号', '一百零一号' -> '101号') into canonical Arabic digits without stripping
    leading zeros on existing digit codes ('00102' stays '00102')."""
    import unicodedata
    s = unicodedata.normalize("NFKC", text or "")
    def _rep(m: re.Match[str]) -> str:
        raw = m.group(1) or m.group(2) or m.group(3) or ""
        parsed = _parse_zh_num(raw)
        return parsed if parsed is not None else m.group(0)
    return _ZH_NUM_RE.sub(_rep, s)


def extract_numbers(text: str) -> set[str]:
    """Extract canonical digit tokens from ``text`` after NFKC + Chinese numeral normalization
    ('１０２' -> '102', '一千零二号' -> '1002'), preserving leading zeros on numeric codes ('00102' != '102')."""
    s = normalize_zh_numbers(text)
    return set(re.findall(r"\d+", s))


def numbers_conflict(a: str, b: str) -> bool:
    """True when both ``a`` and ``b`` carry canonical numbers that mutually disagree (e.g. 101号 vs 102号,
    一百零一号 vs 一百零二号, 00102 vs 102), while treating '１０２'/'102' and '一千零二'/'1002' as equal."""
    na = extract_numbers(a)
    nb = extract_numbers(b)
    return bool(na and nb and (na - nb) and (nb - na))
