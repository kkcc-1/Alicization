"""Parse a spelled-out correction into hints, and the reading helpers the parse and the resolver share
(split out of repair/hint.py; internal architecture). Regular expressions; the readings need envs/earfix."""
from __future__ import annotations

import functools
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

from alicization.earfix import reading as R
HAN = r"㐀-䶿一-鿿豈-﫿々"
_P = r"[\s、。，,．.！!？?…「」『』“”\"'（）()]"

# ------------------------------------------------------------------------------------------- parse


@dataclass
class Hint:
    kind: str                 # char | phrase | replace | restate
    pattern: str              # which form matched (x_de_y, radical, compose, not_a_b, i_mean, only_word, kaite, ...)
    word: str = ""            # char: the carrier word W as heard
    char: str = ""            # char: the character C as heard (zh one hanzi; ja one kanji or its kana)
    old: str = ""             # replace: A (the wrong form, as the user said it)
    old_char: str = ""        # replace with char descriptions: the wrong character (「不是山峰的山」)
    old_word: str = ""        # ... and its carrier word (山峰): the negated character is the user's only when it holds it
    new: str = ""             # phrase / replace: B
    text: str = ""            # restate: the whole utterance

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v}


# (5d) a clause that only asks to redo / thanks (「帮我再查一下」「もう一回調べて」「お願い」) around a correction
_REDO_ZH = re.compile(r"^(?:帮我|麻烦你?|请|你)?(?:再|重新)?(?:查|搜|找|看)(?:一下|一遍|看|下)?$|^谢谢|^麻烦|^就是这个$|^你再看看$")
_REDO_JA = re.compile(r"(?:調べ|探し|お願い|よろしく|教えて|頼む)")

# questions about a character or a reading are not corrections (RepairHint controls 「考字是怎么写的」「どう書くの」)
ASK_RX = re.compile(r"是不是|怎么写|怎么读|怎么念|哪个字|什么字|什么意思|どう書|どうやって書|どういう(?:漢字|字)|なんて読|何て読|"
                    r"どう読|読み方|書き方|意味")
_ZH_LEAD = re.compile(r"^(?:嗯+|啊+|哦+|呃+|唉|哎|对|不对|不是|是|就是|我是说|我说的是|我问的是|我指的是|应该是|"
                      r"那个|就|哈|我是)[，,、\s]*")
_ZH_TAIL = re.compile(r"(?:啊|呀|吧|呢|啦|嘛|哦|哈|的啊|才对|对吧)$")
_JA_LEAD = re.compile(r"^(?:そうじゃなくて|そうではなくて|そうじゃなく|いや|いえ|ごめんね|ごめん|すみません|えっと|えーと|あのね|あの|"
                      r"そう|違う|ちがう|ちがくて)[、,\s]*")
_JA_TAIL = re.compile(r"(?:です|でした|だよ|だね|ですね|ですよ|だ|ね|よ|のこと|って言ったの|って言ったんだ|"
                      r"なんだ|なんです|のほう|の方|だって)$")


def _clean(s: str) -> str:
    return re.sub(rf"^{_P}+|{_P}+$", "", s or "")


def strip_phrase(s: str, lang: str) -> str:
    s = _clean(s)
    for _ in range(3):
        t = s
        if lang == "zh":
            s = _clean(_ZH_TAIL.sub("", _ZH_LEAD.sub("", s)))
        else:
            s = _clean(_JA_TAIL.sub("", _JA_LEAD.sub("", s)))
        if s == t:
            break
    return s


def _clauses(text: str) -> list[str]:
    return [c for c in (x.strip() for x in re.split(r"[。！!？?\n]+|[，,、](?=\S)", text or "")) if c]


_ZH_CHAR = re.compile(rf"(?P<w>[{HAN}]{{1,4}})(?:的|那个|的那个|那一个)(?:那个)?(?P<c>[{HAN}])(?:字)?$")
_ZH_RADICAL = re.compile(rf"(?P<r>[{HAN}]{{1,2}})(?:字旁|字边|旁|字头|字底|偏旁)(?:的|那个|的那个)+(?P<c>[{HAN}])(?:字)?"
                         rf"(?P<tail>[{HAN}]{{0,3}})$")
_ZH_CHAR_WORD = re.compile(rf"(?P<w>[{HAN}]{{2,4}})的(?P<b>[{HAN}]{{2,5}})$")
_ZH_NOT = re.compile(r"(?:不是|并不是)(?P<a>[^，,、。]+?)[，,、。\s]*(?:而)?(?:是|应该是|我说的是)(?P<b>[^。！？]+)$")
# 「不是小山。」 alone (the 「是B」 may come as the next turn, or not at all): A only
_ZH_NOT_BARE = re.compile(rf"^(?:不对|不是的|不|嗯+|啊+|哦+|呃+)?[，,、。\s]*(?:不是|并不是)(?P<a>[{HAN}A-Za-z]{{2,8}})$")
_ZH_NOT2 = re.compile(r"(?P<a>[^，,、。]+?)不对[，,、\s]*(?:是|应该是)(?P<b>[^。！？]+)$")
_ZH_IMEAN = re.compile(r"(?:我是说|我说的是|我问的是|我指的是|我想问的是|我要查的是|应该是)[，,、\s]*(?P<b>.+)$")
_ZH_LATIN = re.compile(rf"(?P<w>[A-Za-z][A-Za-z\s]*?)\s*(?:的|那个|的那个)+(?P<b>[{HAN}]{{1,6}})$")
_JA_CHAR = re.compile(rf"(?P<w>[{HAN}ぁ-んァ-ヶー]{{1,6}})の(?P<c>(?:(?!字)[{HAN}])|[ぁ-んァ-ヶー]{{1,4}})(?:の字|という字|って字|の漢字)?"
                      r"(?:に|と|で|を)?$")
_JA_CHAR_ANY = re.compile(rf"(?P<w>[{HAN}ァ-ヶー]{{1,5}})の(?P<c>[{HAN}])(?:の字|という字|って字)?(?=に|と|で|、|。|$)")
_JA_NAME_HEAD = re.compile(r"^(?P<n>.+?)(?:について|のこと|を|が|は|に|で|へ|から|まで|です|だよ|だ)")
_JA_RADICAL = re.compile(rf"(?P<r>[{HAN}ぁ-んァ-ヶ]{{1,3}})(?:へん|偏|かんむり|冠|づくり|旁)の(?P<c>[{HAN}]|[ぁ-んァ-ヶー]{{1,4}})(?:の字|という字)?$")
_JA_NOT = re.compile(r"(?P<a>[^、。]+?)(?:じゃなくて|じゃなく|ではなくて|ではなく|じゃないよ|じゃない)[、,\s]*(?P<b>.*)$")
_JA_KAITE = re.compile(r"(?:と|って)(?:書いて|かいて)[、,\s]*(?P<b>[^、。]+?)$")
_JA_HOU = re.compile(r"(?:ほう|方)の[、,\s]*(?P<b>[^、。]+)$")
_JA_SCRIPT = re.compile(r"(?:漢字|ひらがな|カタカナ)の(?P<b>[^、。]+)$")
_JA_CHAR_NAME = re.compile(rf"(?P<c>[{HAN}])(?:の字|という字|って字)の(?P<b>[{HAN}ぁ-んァ-ヶー]{{2,8}})$")
_JA_TOIU = re.compile(rf"(?P<c>[{HAN}])(?:という字|って字)")
# 「吉凶の吉に、野原の野に、家族の家」: a word spelled character by character (as the ear writes it, some parts unparsable)
_JA_SPELL_SEVERAL = re.compile(r"の[^、。の]{1,6}に[、,\s]*[^、。]{1,8}の")


def _same_zh_quick(a: str, b: str) -> bool:
    try:
        return _same_zh(a, b)
    except Exception:  # noqa: BLE001 - no reading library (main environment): exact characters only
        return a == b


def _zh_carrier(w: str, c: str) -> bool:
    """「W的C」 is a character description when C is in W, or W is a real word holding a same-reading character
    (the ear wrote 「仁慈的人」 for 「仁慈的仁」); 「吴老师的事」 is not."""
    w = re.sub(r"^(?:是|就是|我是说|我说的是)", "", w) or w
    if not w or w == c:
        return False
    if c in w:
        return True
    try:
        return zh_freq(w) >= 50 and any(_same_zh(x, c) for x in w)
    except Exception:  # noqa: BLE001
        return False


def _carrier_ok(w: str, c: str) -> bool:
    """A carrier word must hold C, or a character that could be C misheard (checked by reading later)."""
    return bool(w) and bool(c) and len(w) >= 1 and w != c


def parse(text: str, lang: str | None = None) -> list[Hint]:
    """All hint forms found in ``text``, most specific first. No reading library is needed."""
    t = (text or "").strip()
    if not t:
        return []
    lang = lang or R.detect_lang(t)
    if ASK_RX.search(t) or re.search(r"(?:吗|对吧|是吧|对不对)[？?]?$|字[吗呢][？?]?|还是.*[呢吗][？?]?$|でしょうか[？?]?$|ですか[？?]?$", t):
        return []
    out: list[Hint] = []
    cl = _clauses(t)
    whole = strip_phrase(t, lang)
    if lang == "zh":
        m = _ZH_NOT.search(re.sub(r"[。！？]$", "", t)) or _ZH_NOT2.search(re.sub(r"[。！？]$", "", t))
        if m:
            a, b = strip_phrase(m.group("a"), "zh"), strip_phrase(m.group("b"), "zh")
            # (5d) B is its first clause: 「是大阪，帮我再查一下」 - what follows is no part of the word
            bcl = [x for x in (strip_phrase(y, "zh") for y in _clauses(m.group("b"))) if x]
            if len(bcl) > 1 and not _REDO_ZH.search(bcl[0]):
                b = bcl[0]
            ma, mb = _ZH_CHAR.search(a), _ZH_CHAR.search(b)
            if mb:
                # (「不是小杉，是杉树的杉」: A is a word, not a description - kept in ``old`` so the check sees it)
                # (5d) 「不是山，是山峰的山」: a one-character A is the negated character itself (no carrier)
                one = not ma and len(a) == 1 and bool(re.fullmatch(f"[{HAN}]", a))
                out.append(Hint("char", "not_a_b_char", word=mb.group("w"), char=mb.group("c"),
                                old_char=ma.group("c") if ma else (a if one else ""),
                                old_word=ma.group("w") if ma else "", old="" if (ma or one) else a))
            elif a and b and len(a) <= 12 and len(b) <= 12:
                out.append(Hint("replace", "not_a_b", old=a, new=b))
        else:
            mn = _ZH_NOT_BARE.search(_clean(t))
            if mn and not _ZH_CHAR.search(mn.group("a")):
                # only what it is not: no name-only / compose reading of the negated word (「不是小山。」 is not 「小山」)
                return [Hint("replace", "not_a", old=_clean(_ZH_TAIL.sub("", mn.group("a"))), new="")]
        chars: list[Hint] = []
        for c in cl:
            c2 = strip_phrase(c, "zh")
            if re.match(r"^\s*(?:不是|并不是|不要)", c) and not any(h.pattern == "not_a_b_char" for h in out):
                # 「不是山峰的山」 alone (the rest of the turn may come as the next turn): C is the wrong character
                m = _ZH_CHAR.search(c2)
                if m and _zh_carrier(m.group("w"), m.group("c")):
                    chars.append(Hint("char", "neg_char", word=m.group("w"), old_char=m.group("c"),
                                      old_word=m.group("w")))
                continue
            m = _ZH_RADICAL.search(c2)
            if m:
                chars.append(Hint("char", "radical", word="", char=m.group("c")))
                if m.group("tail"):
                    out.append(Hint("phrase", "radical_word", new=m.group("c") + m.group("tail")))
                continue
            m = _ZH_CHAR.search(c2)
            if m and _zh_carrier(m.group("w"), m.group("c")) and not any(h.pattern == "not_a_b_char" for h in out):
                w = re.sub(r"^(?:我是说|我说的是|我是|就是|是)", "", m.group("w")) or m.group("w")
                chars.append(Hint("char", "x_de_y", word=w, char=m.group("c")))
                continue
            m = _ZH_CHAR_WORD.search(c2)
            if m:
                w, b = re.sub(r"^(?:是|就是|我是说|我说的是)", "", m.group("w")) or m.group("w"), m.group("b")
                shared = w[-1] if w[-1] in b and len(b) <= 4 else ""      # 「木子李的李老师」
                if shared:
                    chars.append(Hint("char", "x_de_word", word=w, char=shared))
                    out.append(Hint("phrase", "x_de_word", new=b))
                    continue
            m = _ZH_LATIN.search(c2)
            if m:
                out.append(Hint("phrase", "mixed_en", new=m.group("b")))
        # a short name in another clause that holds the explained character (「纸箱的箱，箱根」): the name first
        names = []
        for c in cl:
            c2 = strip_phrase(c, "zh")
            if (2 <= len(c2) <= 5 and c2 == re.sub(rf"[^{HAN}]", "", c2) and "的" not in c2
                    and any(h.char and h.char in c2 for h in chars)):
                names.append(Hint("phrase", "char_name", new=c2))
        out[:0] = names + chars
        m = _ZH_IMEAN.search(re.sub(r"[。！？]$", "", t))
        if m:
            b = strip_phrase(_clauses(m.group("b"))[0] if _clauses(m.group("b")) else m.group("b"), "zh")
            if b and len(b) <= 14 and not _ZH_CHAR.search(b) and not _ZH_RADICAL.search(b):
                k = next((i for i, h in enumerate(out) if h.pattern in ("x_de_word", "mixed_en")), len(out))
                out.insert(k, Hint("phrase", "i_mean", new=b))
        han = re.sub(rf"[^{HAN}]", "", whole)
        if 2 <= len(han) <= 3 and han == whole and not out:
            out.append(Hint("char", "compose", word=han[:-1], char=han[-1]))
        if not any(h.kind == "char" for h in out) or True:
            parts = [strip_phrase(c, "zh") for c in cl if not re.match(r"\s*(?:不是|并不是|不对)", c)]
            parts = [p for p in parts if p]
            if parts and len(set(parts)) == 1 and 2 <= len(parts[0]) <= 8 and not re.search(r"的|那个|字旁|字头", parts[0]):
                out.append(Hint("phrase", "only_word", new=parts[0]))
            elif whole and 2 <= len(whole) <= 6 and not re.search(r"[吗呢？?的]|字旁|那个", t):
                out.append(Hint("phrase", "only_word", new=whole))
    else:
        tt = re.sub(r"[。！？]$", "", t)
        m = _JA_NOT.search(tt)
        if m and re.search(r"[をがはてっ]|(?<!さ)ん$|る$|た$", strip_phrase(m.group("a"), "ja")):
            m = None          # 「犬を飼っているんじゃなくて…」: a clause, not a misheard word
        if m and not strip_phrase(m.group("a"), "ja") and any(
                len(strip_phrase(x, "ja")) > 8 for x in _clauses(m.group("b"))):
            # 「そうじゃなくて、<the request said again>」: no word is named as wrong and what follows is a sentence - a
            # restatement (judged, and its words checked), not an explicit 「B」. A word or a description
            # (「そうじゃなくて、発熱の熱の、熱いだよ」「そうじゃなくて、武蔵小杉」) stays explicit
            m = None
        if m:
            a = strip_phrase(m.group("a"), "ja")
            bs = [strip_phrase(x, "ja") for x in _clauses(m.group("b"))]
            bs = [x for x in bs if x]
            mb = next((_JA_CHAR.search(x) for x in bs if _JA_CHAR.search(x)), None)
            ma = _JA_CHAR.search(a)
            old_a = ma.group("c") if ma and R.char_script(ma.group("c")[0]) == "han" else a
            if mb and len(bs) == 1 and bs[0] == a:
                # 「鬼滅の歯ではなく、鬼滅の歯です」: the same words twice - a word, not a character description
                mb = None
                out.append(Hint("replace", "not_a_b", old=a, new=a))
            if mb:
                out.append(Hint("char", "not_a_b_char", word=mb.group("w"), char=mb.group("c"), old=old_a,
                                old_word=ma.group("w") if ma and old_a == ma.group("c") else ""))
            # (r6) B written right after じゃなくて, in the same clause (「移動じゃなくて異動、部署が変わるんだ」), is the B; with a
            # comma after じゃなくて the last name clause is (「小杉じゃなくて、富士山の山。武蔵小山だよ」)
            joined = m.start("b") > 0 and m.string[m.start("b") - 1] not in "、,， \u3000"
            order = bs[:1] + list(reversed(bs[1:])) if joined and bs and not _JA_CHAR.search(bs[0]) else list(reversed(bs))
            for b in order:
                if _JA_CHAR.search(b) or (len(bs) > 1 and _REDO_JA.search(b)):
                    continue        # (5d: 「…、もう一回調べて」 / 「…、お願い」 is the request to redo, not B)
                if len(b) > 8:
                    mh = _JA_NAME_HEAD.search(b)
                    b = mh.group("n") if mh else b
                if len(b) <= 14:
                    out.append(Hint("replace", "not_a_b", old=a, new=b))
                    break
            if not bs and a:
                # only what it is not (「小山じゃなくて。」): no name-only reading of the negated words
                return [Hint("replace", "not_a_b", old=a, new="")]
        for c in cl:
            m = _JA_CHAR_NAME.search(strip_phrase(c, "ja"))
            if m:
                # 「川の字の川野さん」「植物の植の字の植野さんです」: the name, then the character
                out.append(Hint("phrase", "char_name", new=strip_phrase(m.group("b"), "ja")))
                out.append(Hint("char", "char_name", char=m.group("c")))
        for c in reversed(cl):
            c2 = strip_phrase(c, "ja")
            if _JA_CHAR_NAME.search(c2):
                continue
            m = _JA_KAITE.search(c2)
            if m:
                b = strip_phrase(m.group("b"), "ja")
                if b:
                    out.append(Hint("phrase", "kaite", new=b))
                mc = _JA_TOIU.search(t)
                if mc:
                    out.append(Hint("char", "toiu", char=mc.group("c")))
                break
            m = _JA_RADICAL.search(c2)
            if m:
                out.append(Hint("char", "radical", char=m.group("c")))
                break
            m = _JA_SCRIPT.search(c2)
            if m:
                out.append(Hint("phrase", "script", new=strip_phrase(m.group("b"), "ja")))
                break
            m = _JA_HOU.search(c2)
            if m:
                out.append(Hint("phrase", "no_hou", new=strip_phrase(m.group("b"), "ja")))
                break
            m = _JA_CHAR.search(c2)
            if m and _carrier_ok(m.group("w"), m.group("c")) and not any(h.kind == "char" for h in out):
                out.append(Hint("char", "x_de_y", word=m.group("w"), char=m.group("c")))
        if not any(h.kind == "char" for h in out):
            for m in _JA_CHAR_ANY.finditer(t):
                if m.group("c") in m.group("w") or len(m.group("w")) >= 2:
                    out.append(Hint("char", "x_de_y", word=m.group("w"), char=m.group("c")))
        # (5c) a clause with a negation (「鬼滅の刃じゃなくて」) is never a name said alone
        parts = [strip_phrase(c, "ja") for c in cl if not re.search(r"じゃなく|ではなく|じゃない|ではない", c)]
        parts = [p for p in parts if p and not _JA_CHAR.search(p) and not _JA_CHAR_NAME.search(p)]
        if len(parts) >= 2:
            # 「京橋。東京の京橋。」: the name every part ends with
            inner = [p for p in parts if all(q.endswith(p) for q in parts)]
            if inner:
                parts = parts + [min(inner, key=len)]
        if parts and not any(h.kind == "phrase" for h in out):
            last = parts[-1]
            if 2 <= len(last) <= 10 and not re.search(r"[かな？?]$", last) and len(parts) <= 3:
                out.append(Hint("phrase", "only_word", new=last))
    if len(whole) >= 6:
        out.append(Hint("restate", "restate", text=whole))
    # de-duplicate (same kind + payload)
    seen, uniq = set(), []
    for h in out:
        k = (h.kind, h.word, h.char, h.old, h.new, h.text)
        if k not in seen:
            seen.add(k)
            uniq.append(h)
    return uniq


def looks_like_hint(text: str, lang: str | None = None) -> str | None:
    """The pattern name when ``text`` has an explicit correction form (char / replace / i_mean / kaite / radical);
    None for name-only or restate forms, which need a judge or a pending request to mean anything."""
    for h in parse(text, lang):
        if h.pattern in ("x_de_y", "radical", "not_a_b", "not_a_b_char", "i_mean", "kaite", "no_hou", "script",
                         "mixed_en", "toiu"):
            return h.pattern
    return None


# ------------------------------------------------------------------------------------------- readings


@functools.cache
def _pp():
    pp = R._pypinyin()
    return None if isinstance(pp, Exception) else pp


@functools.lru_cache(maxsize=50_000)
def zh_readings(ch: str) -> frozenset[str]:
    """Toneless pinyin readings of one hanzi (heteronyms included); Japanese forms go through to_simplified."""
    pp = _pp()
    if pp is None or not ch:
        return frozenset()
    s = R.to_simplified(ch)
    try:
        r = pp.pinyin(s, style=pp.Style.NORMAL, heteronym=True, errors="ignore")
    except Exception:  # noqa: BLE001
        return frozenset()
    return frozenset(x for x in (r[0] if r else []) if x)


@functools.cache
def _rev_pinyin() -> dict[str, list[str]]:
    from pypinyin.contrib.tone_convert import to_normal  # type: ignore
    from pypinyin.pinyin_dict import pinyin_dict  # type: ignore
    rev: dict[str, list[str]] = {}
    for cp, pys in pinyin_dict.items():
        for p in pys.split(","):
            rev.setdefault(to_normal(p), []).append(chr(cp))
    return rev


def same_pinyin_chars(ch: str) -> set[str]:
    out: set[str] = set()
    rev = _rev_pinyin() if _pp() is not None else {}
    for r in zh_readings(ch):
        out.update(rev.get(r, ()))
    return out


@functools.cache
def _jieba_freq():
    jb = R._jieba()
    return None if isinstance(jb, Exception) else jb


def zh_freq(w: str) -> int:
    jb = _jieba_freq()
    if jb is None:
        return 0
    return int(jb.get_FREQ(w) or 0)


def _same_zh(a: str, b: str) -> bool:
    """Same toneless pinyin, or the same coarse phones (lin / ling, chen / cheng: the ear and the speaker blur them)."""
    if zh_readings(a) & zh_readings(b):
        return True
    pa, pb = zh_phones(a), zh_phones(b)
    return bool(pa) and pa == pb


@functools.lru_cache(maxsize=50_000)
def zh_pinyin(text: str) -> tuple[str, ...]:
    """Toneless pinyin of the hanzi of ``text`` (simplified first): the strict "same reading" for Chinese."""
    pp = _pp()
    if pp is None:
        return ()
    s = R.to_simplified(_han(text))
    return tuple(pp.lazy_pinyin(s, style=pp.Style.NORMAL, errors="ignore"))


def zh_same_word(a: str, b: str) -> bool:
    """The hanzi of ``a`` and ``b`` can be read the same, character by character (a heteronym counts with every
    reading: 「五脏小山」 for 「武藏小山」 - 藏 is cang or zang; pypinyin picks one per phrase)."""
    ha, hb = R.to_simplified(_han(a)), R.to_simplified(_han(b))
    if not ha or len(ha) != len(hb):
        return False
    if zh_pinyin(ha) == zh_pinyin(hb):
        return True
    return all(x == y or (zh_readings(x) & zh_readings(y)) for x, y in zip(ha, hb))


@functools.lru_cache(maxsize=50_000)
def zh_tone_readings(ch: str) -> frozenset[str]:
    """Pinyin readings of one hanzi with their tones (heteronyms included): 山 shan1, 杉 shan1 / sha1, 买 mai3."""
    pp = _pp()
    if pp is None or not ch:
        return frozenset()
    try:
        r = pp.pinyin(R.to_simplified(ch), style=pp.Style.TONE3, heteronym=True, errors="ignore", neutral_tone_with_five=True)
    except Exception:  # noqa: BLE001
        return frozenset()
    return frozenset(x for x in (r[0] if r else []) if x)


def zh_same_tones(a: str, b: str) -> bool:
    """(5c) ``a`` and ``b`` read the same with their tones, character by character (小山 / 小杉 yes; 买 / 卖 no)."""
    ha, hb = R.to_simplified(_han(a)), R.to_simplified(_han(b))
    if not ha or len(ha) != len(hb):
        return False
    return all(x == y or (zh_tone_readings(x) & zh_tone_readings(y)) for x, y in zip(ha, hb))


def _reading_in(word: str, ch: str) -> frozenset[str]:
    """The pinyin of ``ch`` as read inside ``word`` (尾 in 尾巴 is wei, not yi); all readings when not in it."""
    pp = _pp()
    if pp is None or ch not in word:
        return zh_readings(ch)
    s = R.to_simplified(word)
    py = pp.lazy_pinyin(s, style=pp.Style.NORMAL, errors="ignore")
    if len(py) == len(word):
        return frozenset([py[word.index(ch)]])
    return zh_readings(ch)


def _near_zh(a: str, b: str) -> float:
    """Phone distance of two hanzi read in Chinese (0 = same)."""
    pa, pb = zh_phones(a), zh_phones(b)
    if not pa or not pb:
        return 1.0
    return R.phone_distance(pa, pb)


@functools.lru_cache(maxsize=20_000)
def ja_reading_phones(text: str) -> tuple[str, ...]:
    return tuple(R.to_phones(text, "ja"))


@functools.lru_cache(maxsize=20_000)
def zh_phones(text: str) -> tuple[str, ...]:
    return tuple(R.to_phones(R.to_simplified(text), "zh"))


def phones(text: str, lang: str) -> tuple[str, ...]:
    return zh_phones(text) if lang == "zh" else ja_reading_phones(text)


def _has_kana(s: str) -> bool:
    return any(R.char_script(c) == "kana" for c in s)


def _han(s: str) -> str:
    return "".join(c for c in s if R.char_script(c) == "han")


@functools.cache
def _zh_words_by_char() -> dict[str, tuple[str, int]]:
    """Each hanzi -> its most frequent two-character jieba word (for 「杉树的杉」 style descriptions)."""
    jb = _jieba_freq()
    out: dict[str, tuple[str, int]] = {}
    if jb is None:
        return out
    for w, f in jb.dt.FREQ.items():
        if len(w) != 2 or not f or any(R.char_script(c) != "han" for c in w):
            continue
        for c in set(w):
            if out.get(c, ("", 0))[1] < f:
                out[c] = (w, int(f))
    return out


def describe_char(ch: str, lang: str, avoid: Iterable[str] = ()) -> str:
    """A way to tell the character apart by voice: zh 「杉树的杉」, ja 「杉の字」. Never from NVDA's GPL table."""
    if lang == "zh":
        c = R.to_simplified(ch)
        w = _zh_words_by_char().get(c, ("", 0))[0]
        if w and not any(x in w for x in avoid):
            return f"{w}的{c}"
        return f"{c}字"
    return f"「{ch}」の字"

# every top-level name (private ones too): repair/hint.py re-exports this module unchanged
__all__ = [k for k in list(globals()) if not k.startswith('__')]
