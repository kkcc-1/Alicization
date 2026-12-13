"""The checks every correction result passes, and the policy around asking (split out of repair/hint.py): the
negation check, the ambiguity of a request's place name, matching an answer to "which one?"."""
from __future__ import annotations

import functools
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

from alicization.earfix import reading as R
from .parse import *  # noqa: F401,F403
from .resolve import *  # noqa: F401,F403


def brings_negated(request: str, fixed: str, hints: list[Hint] | str, lang: str) -> bool:
    """``fixed`` holds the A of a 「不是A」 / 「Aじゃなくて」 of the utterance (``hints``: its parsed hints, or the text)
    that ``request`` did not hold. Allowed only when B is longer than A and holds it (「品川ではなく品川水族館」) and B
    is what came in. The last check of every rewrite (resolver, answers to "which one?", the upgrade tier)."""
    if isinstance(hints, str):
        hints = parse(hints, lang)
    rq, fx = R.to_simplified(request or ""), R.to_simplified(fixed or "")
    if len(rq) != len(request or "") or len(fx) != len(fixed or ""):
        rq, fx = request or "", fixed or ""
    changed = _changed_spans(rq, fx)
    for h in hints:
        if not h.old or h.kind not in ("replace", "char"):
            continue
        if h.kind == "char" and len(strip_phrase(h.old, lang)) < 2:
            continue                    # (a negated character: the character checks)
        a = R.to_simplified(strip_phrase(h.old, lang))
        b = R.to_simplified(strip_phrase(h.new or "", lang)) if h.kind == "replace" else ""
        if not a:
            continue
        # (fifth round) by position: an occurrence of A in the result that touches a changed span is new - whatever
        # the counts (「章先生和张先生」: swapping the two names keeps the count of 张先生)
        k = fx.find(a)
        while k >= 0:
            if any(k < e and s < k + len(a) for s, e in changed):
                inside_b = b and b != a and a in b and any(
                    fx[j:j + len(b)] == b and j <= k and k + len(a) <= j + len(b) for j in range(max(0, k - len(b)), k + 1))
                if not inside_b:
                    return True
            k = fx.find(a, k + 1)
    return False


def _changed_spans(request: str, fixed: str) -> list[tuple[int, int]]:
    """The spans of ``fixed`` that are not copied from ``request`` (an insertion is a zero-width span, widened to
    the characters around it)."""
    import difflib
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=request, b=fixed, autojunk=False).get_opcodes():
        if op != "equal":
            out.append((j1, j2) if j2 > j1 else (max(0, j1 - 1), j1 + 1))
    return out


# ------------------------------------------------------------------------------------------- ambiguity (ask first)

_ZH_KEY_RX = re.compile(r"查|搜|找|几点|什么时候|怎么去|怎么走|在哪|哪里|营业|开门|天气|多少钱|地址|电话|附近|帮我")
_JA_KEY_RX = re.compile(r"調べ|検索|探し|教えて|何時|いつ|行き方|どこ|営業|天気|住所|電話|近く")


def ambiguous_terms(text: str, lang: str, view: LexView, *, layers: tuple[str, ...] = ("gazetteer",),
                    min_phones: int = 6, require_request: bool = True) -> list[dict]:
    """Windows of ``text`` whose reading equals two or more real entries of the given layers that differ in
    writing (zh: 「武藏小山」 = 武蔵小山 / 武蔵小杉). Only for a request (lookup words), when ``require_request``."""
    if require_request and not (_ZH_KEY_RX if lang == "zh" else _JA_KEY_RX).search(text or ""):
        return []
    out = []
    used: list[tuple[int, int]] = []
    wins = sorted(set(list(_windows(text, lang)) + (list(_char_windows(text)) if lang == "zh" else [])),
                  key=lambda x: -(x[1] - x[0]))
    for s, e, w in wins:
        if any(not (e <= a or s >= b) for a, b in used):
            continue
        ph = phones(w, lang)
        if len(ph) < min_phones:
            continue
        ps = [p for p in view.same_reading(w, lang) if p.layer in layers]
        writes = []
        for p in ps:
            wr = p.write(lang)
            if wr not in writes and _han(wr):          # a kana writing of the same name (さっぽろ / 札幌) is no rival
                if lang == "zh" and not zh_same_tones(w, wr):
                    continue        # (5c, the one check for the first-hearing question: only exactly the same sound)
                writes.append(wr)
        if len(writes) < 2:
            continue
        if _overlap(w, writes[0]) * 2 < len(_han(w)) and all(_overlap(w, x) * 2 < len(_han(w)) for x in writes):
            continue
        opts = []
        for wr in writes[:3]:
            diff = [c for c in wr if all(c not in o for o in writes if o != wr)]
            dch = diff[-1] if diff else wr[-1]
            opts.append({"write": wr, "char": dch, "describe": describe_char(dch, lang, avoid=[o for o in writes if o != wr])})
        out.append({"span": [s, e], "heard": w, "options": opts})
        used.append((s, e))
    return out


_ORD_ZH = {"第一个": 0, "第一": 0, "前面那个": 0, "前一个": 0, "第二个": 1, "第二": 1, "后面那个": 1, "后一个": 1, "第三个": 2}
_ORD_JA = {"一つ目": 0, "ひとつめ": 0, "最初": 0, "前のほう": 0, "二つ目": 1, "ふたつめ": 1, "後のほう": 1, "あとのほう": 1,
           "三つ目": 2}


_YES_RX = re.compile(r"^(?:对+|对的|对啊|是的?|是啊|嗯+|没错|就是|はい|うん|そう(?:です|そう|だよ|だね)?|ええ|合ってる|合ってます)"
                     r"(?:[，,、。！!\s]|$)")


def match_answer(text: str, options: list[dict], lang: str) -> int | None:
    """The option the user picked (「杉树的杉」「第二个」「杉のほう」「小杉」), or None. With 「不是A」 / 「Aじゃなくて」 in the
    answer the option the user ruled out (``not_negated``) is never picked: B names one of the others, or exactly one
    is left (「不是小山，是小山。」 as the ear wrote it, 「不是小山。」 alone)."""
    t = text or ""
    hs = parse(t, lang)
    neg = next((h for h in hs if h.kind == "replace" and h.old), None)
    # (fifth round) ordinals clause by clause: one in a negated clause (「不是第一个」「第一个じゃなくて」) is ruled out,
    # whichever order (「第二个，不是第一个」)
    ords = sorted((_ORD_ZH if lang == "zh" else _ORD_JA).items(), key=lambda kv: -len(kv[0]))
    ruled, picked = set(), []
    for c in _clauses(t) or [t]:
        neg_c = bool(re.search(r"不是|不对|并不是|じゃなく|ではなく|じゃない|違う", c))
        for k, v in ords:
            if k in c and v < len(options):
                if neg_c and re.search(r"(?:不是|不对|并不是)\s*" + re.escape(k) + r"|" + re.escape(k) + r"\s*(?:じゃなく|ではなく|じゃない)", c):
                    ruled.add(v)
                elif neg_c and re.search(r"(?:是|应该是)\s*" + re.escape(k), c):
                    picked.append(v)
                elif not neg_c:
                    picked.append(v)
                else:
                    ruled.add(v)
                c = c.replace(k, "")
    picked = [v for v in dict.fromkeys(picked) if v not in ruled]
    if len(picked) == 1:
        return picked[0]
    if ruled and not picked and len(options) - len(ruled) == 1:
        return next(i for i in range(len(options)) if i not in ruled)
    if len(options) == 1 and _YES_RX.search(_clean(t)):
        return 0                    # 「是大阪吗？」 -> 「对。」
    if neg is not None:
        a, b = strip_phrase(neg.old, lang), strip_phrase(neg.new or "", lang)
        writes = [o["write"] for o in options]
        left = not_negated(writes, a)
        keep = [i for i, w in enumerate(writes) if w in left]
        if len(keep) < len(writes):
            sb = R.to_simplified(b)
            named = [i for i in keep if sb and sb != R.to_simplified(a) and (sb in R.to_simplified(writes[i]) or (
                options[i].get("char") and options[i]["char"] in b
                and all(x.get("char") not in b for j, x in enumerate(options) if j != i)))]
            pick = named or keep
            return pick[0] if len(pick) == 1 else None
    chars = [h.char for h in hs if h.kind == "char" and h.char]
    for h in hs:
        if h.kind == "char" and lang == "zh" and h.word:
            tc, _ = Resolver()._zh_target_char(h)
            chars.insert(0, tc)
    for c in chars:
        hit = [i for i, o in enumerate(options) if c in o["write"] or R.to_simplified(c) in R.to_simplified(o["write"])]
        if len(hit) == 1:
            return hit[0]
    # a distinguishing character or the whole option written in the answer
    hit = [i for i, o in enumerate(options) if o["write"] in t or (o.get("char") and o["char"] in t and all(
        x["char"] not in t for j, x in enumerate(options) if j != i))]
    if len(hit) == 1:
        return hit[0]
    return None


# ------------------------------------------------------------------------------------------- the one check
# (2026-11-16, fifth round) Every path that can change the pending request, confirm it or ask about it - the resolver's
# paths (char, char_carrier, char_lexicon, phrase, replace, restate), the answer to her "which one?" (service.repair),
# the upgrade tier's answers (core/repair_hooks.py through the worker's ``repair_verify`` op) - only proposes; ``verify``
# decides. internal architecture 「第五轮：一道总检查」 has the table of exits.

# filler words at either end that do not make an utterance more than an echo (markers like 不是 / じゃなくて stay)
_ECHO_ZH = re.compile(r"^(?:嗯+|啊+|呀|哦+|呃+|唉|哎|哈+|那个|就是)+|(?:啊|呀|吧|呢|啦|嘛|哦|哈|嗯)+$")
_ECHO_JA = re.compile(r"^(?:えっと|えーと|えー|あのね|あの|ねえ|ほら)+|(?:です|でした|だよ|だね|ですね|ですよ|だ|ね|よ|な)+$")
_PUNCT = re.compile(r"[\s、。，,．.！!？?…「」『』“”\"'（）()・~〜ー]+$|^[\s、。，,．.！!？?…「」『』“”\"'（）()・]+")

# what makes 「W的C」 / 「WのC」 a character description by itself: a negation, 「我说的是」, 「的那个」, 「…字」, a radical,
# 「…の字」「と書いて」「のほう」 ... Without one, 「橋の端」「吴老师的事」 is just a phrase
_MARK_ZH = re.compile(r"不是|并不是|不对|我是说|我说的是|我问的是|我指的是|我想问的是|我要查的是|应该是|的那个|那一个|那个|"
                      r"字旁|字边|偏旁|字头|字底|[{h}]字(?=$|[，,。！!？?\s])".format(h=HAN))
_MARK_JA = re.compile(r"じゃなくて|じゃなく|ではなくて|ではなく|じゃない|の字|という字|って字|の漢字|と書いて|とかいて|って書いて|"
                      r"ってかいて|へん|偏|かんむり|冠|づくり|のほう|の方|漢字の|ひらがなの|カタカナの")
_WEAK = {"x_de_y", "x_de_word", "compose"}

# titles / particles at a segment's ends: the word that changed is compared without them (「徳がワイエヤスさん」)
_AFFIX_JA = re.compile(r"(?:さん|さま|様|先生|くん|君|ちゃん|氏|殿|の|が|は|を|に|で|と|へ|も)+$")
_AFFIX_ZH = re.compile(r"(?:先生|老师|女士|小姐|同学|师傅|师父|的|之|们)+$")
_LEAD_ZH = re.compile(r"^(?:的|之)+")
_LEAD_JA = re.compile(r"^(?:の|が|は|を|に|で|と|へ)+")


def echo_core(text: str, lang: str) -> str:
    """``text`` without punctuation and filler words at its ends (markers kept): what an echo is compared on."""
    t = text or ""
    for _ in range(3):
        u = _PUNCT.sub("", t)
        u = (_ECHO_ZH if lang == "zh" else _ECHO_JA).sub("", u)
        u = _PUNCT.sub("", u)
        if u == t:
            break
        t = u
    return re.sub(r"[\s、。，,．.！!？?…「」『』“”\"'（）()]", "", t)


def is_echo(request: str, text: str, lang: str) -> bool:
    """Invariant 1: the user's words, as they are, are part of the request (「橋の端」 for 「橋の端にあるカフェを探して」)."""
    core = echo_core(text, lang)
    if len(core) < 2:
        return False
    rq = re.sub(r"[\s、。，,．.！!？?…「」『』“”\"'（）()]", "", request or "")
    return R.to_simplified(core) in R.to_simplified(rq)


def marked(text: str, lang: str, hints: list[Hint] | None = None) -> bool:
    """A character description that is one by itself: a marker word, or several characters spelled out in a row
    (「漢数字の一に、胡蝶蘭の蘭」「神仙的仙，台湾的台」) - an ordinary phrase never names two characters."""
    if (_MARK_ZH if lang == "zh" else _MARK_JA).search(text or ""):
        return True
    if lang == "ja" and _JA_SPELL_SEVERAL.search(text or ""):
        return True
    return len({h.char for h in (hints or []) if h.kind == "char" and h.char}) >= 2


def _carried(c: str, w: str) -> bool:
    """The negated character is the user's own when its carrier word holds it (「山峰的山」); a carrier without it
    (「三水の川」: さんずい names 河, the ear wrote 川) only tells that some other character is meant."""
    return not w or c in w or R.to_simplified(c) in R.to_simplified(w)


def negations(hints: list[Hint], lang: str) -> tuple[list[str], list[str]]:
    """(negated words A, negated characters C) of an utterance: 「不是A」「Aじゃなくて」, 「不是W的C」「WのCじゃなくて」."""
    words, chars = [], []
    for h in hints:
        if h.kind in ("replace", "char") and h.old and (h.kind == "replace" or len(strip_phrase(h.old, lang)) >= 2):
            a = strip_phrase(h.old, lang)
            if a:
                words.append(a)
        if h.old_char and _carried(h.old_char, h.old_word):
            chars.append(h.old_char)
        if h.kind == "char" and h.old and lang == "ja":
            a = strip_phrase(h.old, lang)
            if len(a) == 1 and R.char_script(a) == "han" and _carried(a, h.old_word):
                chars.append(a)
    return list(dict.fromkeys(words)), list(dict.fromkeys(chars))


def dead_chars(hints: list[Hint], lang: str, resolver: Resolver, res_hint: dict) -> list[str]:
    """Negated characters (the user's own: the carrier holds them) that the same utterance then describes as the
    character again, with nothing else determined. A result that came from that very hint and found another
    character in its carrier word (char_carrier: 「守備の守じゃなくて、森林の守」 -> 森) is not affected."""
    out = []
    for h in hints:
        if h.kind != "char":
            continue
        if lang == "zh":
            c = h.old_char
            if not c or not _carried(c, h.old_word):
                continue
            t = resolver._zh_target_char(h)[0] if h.word else h.char
            # the same description twice (「不是武术的武，是武术的武」): whatever the carrier makes of it, it is one character
            if h.old_word and h.word and (h.old_word, c) == (h.word, h.char):
                t = c
            elif h.old_word:
                ta = resolver._zh_target_char(Hint("char", "x_de_y", word=h.old_word, char=c))[0]
                if R.to_simplified(ta) == R.to_simplified(t):
                    t = c
        else:
            c = strip_phrase(h.old, lang) if h.old else ""
            if len(c) != 1 or R.char_script(c) != "han" or not _carried(c, h.old_word):
                continue
            t = h.char
        if not t or (R.to_simplified(t) != R.to_simplified(c) if lang == "zh" else t != c):
            continue            # (ja: 竜 and 龍 are two characters, though one in simplified Chinese)
        tg = res_hint.get("target") or ""
        if lang == "ja" and res_hint.get("char") == h.char and tg and tg != c:
            continue
        out.append(c)
    return out


def _changes_char(request: str, fixed: str, chars: list[str], lang: str) -> bool:
    """``fixed`` changed a position of ``request`` holding one of ``chars`` (zh: or a character of its sound)."""
    import difflib
    sm = difflib.SequenceMatcher(a=request, b=fixed, autojunk=False)
    for op, i1, i2, _, _ in sm.get_opcodes():
        if op == "equal":
            continue
        for x in request[i1:i2]:
            for c in chars:
                if (x == c if lang == "ja" else R.to_simplified(x) == R.to_simplified(c) or zh_readings(x) & zh_readings(c)):
                    return True
    return False


def _inside_named_a(request: str, fixed: str, hints: list[Hint], lang: str, resolver: Resolver) -> bool:
    """Every changed span of ``request`` lies inside one occurrence of a named A (as written, or a window that reads
    exactly like it)."""
    import difflib
    spans = [(i1, i2) for op, i1, i2, _, _ in difflib.SequenceMatcher(a=request, b=fixed, autojunk=False).get_opcodes()
             if op != "equal"]
    if not spans:
        return False
    rs = R.to_simplified(request)
    for h in hints:
        if h.kind != "replace" or not h.old:
            continue
        a = strip_phrase(h.old, lang)
        wins = []
        k = rs.find(R.to_simplified(a)) if a and len(rs) == len(request) else -1
        while k >= 0:
            wins.append((k, k + len(a)))
            k = rs.find(R.to_simplified(a), k + 1)
        if not wins and a:
            w = resolver._window_like(request, a, lang)
            if w is not None:
                wins.append(w)
        for x, y in wins:
            if all(x <= i1 and i2 <= y for i1, i2 in spans):
                return True
    return False


def _diff(request: str, fixed: str) -> tuple[int, int, int]:
    """(start, end in request, end in fixed) of the smallest differing span."""
    p = 0
    while p < min(len(request), len(fixed)) and request[p] == fixed[p]:
        p += 1
    q = 0
    while q < min(len(request), len(fixed)) - p and request[-1 - q] == fixed[-1 - q]:
        q += 1
    return p, len(request) - q, len(fixed) - q


def _on_units(text: str, s: int, e: int) -> bool:
    """[s, e) of ``text`` starts and ends on word-unit boundaries (Japanese segmentation)."""
    bounds = {0, len(text)}
    for u in R.segment(text, "ja"):
        bounds.add(u.start)
        bounds.add(u.end)
    return s in bounds and e in bounds


def _strip_affix(seg: str, lang: str) -> str:
    if lang == "zh":
        return _AFFIX_ZH.sub("", _LEAD_ZH.sub("", seg)) or seg
    return _AFFIX_JA.sub("", _LEAD_JA.sub("", seg)) or seg


def _segments(request: str, res: Resolution, lang: str) -> tuple[str, str, int, int]:
    """(old, new, start and end of new in fixed) of what the candidate actually replaced, titles / particles off."""
    old, new = res.old, res.new
    if not old and not new or R.to_simplified(old) == R.to_simplified(new):
        p, e_old, e_new = _diff(request, res.fixed)
        old, new = request[p:e_old], res.fixed[p:e_new]
    o2, n2 = _strip_affix(old, lang), _strip_affix(new, lang)
    k = res.fixed.find(n2) if n2 else -1
    return o2, n2, (k if k >= 0 else 0), (k + len(n2) if k >= 0 else 0)


_NEAR = 0.25       # (拉面 / 那明天 .32, あるカフェ / ありがとう .34; 胡老师 / 吴老师 .09, 日本橋 / にっぽんばし .09)


def _near(a: str, b: str, lang: str) -> bool:
    pa, pb = phones(a, lang), phones(b, lang)
    return bool(pa) and bool(pb) and R.phone_distance(tuple(R.normalize_phones(list(pa))),
                                                      tuple(R.normalize_phones(list(pb)))) <= _NEAR


def writing_ok(request: str, res: Resolution, hints: list[Hint], lang: str, resolver: Resolver,
               text: str | None = None) -> tuple[bool, str]:
    """Invariant 3: the words the candidate puts in are a writing. Checked on the segment actually replaced, without
    titles / particles: a lexicon / gazetteer writing; else no kana written over kanji (unless it is one dictionary
    word: 変える; a word said wholly in kana is a reading said clearly: にっぽんばし) and it reads like what it
    replaces (the same sound; for words the user gave, a near sound or dictionary words; for a described
    character, that character)."""
    old, new, s, e = _segments(request, res, lang)
    if not new:
        return False, "the change deletes words"
    if R.to_simplified(new) in resolver._known() or (e > s and resolver._known_around(res.fixed, s, e, lang)):
        return True, "a lexicon writing"
    p, e_old, e_new = _diff(request, res.fixed)
    mo, mn = _strip_affix(request[p:e_old], lang), _strip_affix(res.fixed[p:e_new], lang)
    raw_n = res.fixed[p:e_new]
    for k in range(min(len(raw_n), p), 1, -1):
        if res.fixed[p - k:p] == raw_n[:k]:
            return False, "the change repeats the words before it"     # 「武藏武藏小杉」
    tail = res.fixed[e_new:]
    for k in range(min(len(raw_n), len(tail)), 1, -1):
        if tail[:k] == raw_n[-k:]:
            return False, "the change repeats the words after it"
    kana_word = not _han(new) and _has_kana(new)
    if kana_word and lang == "zh":
        return False, "kana in a Chinese request"
    if (not kana_word and lang == "ja" and mn and not _han(mn) and _has_kana(mn) and _han(mo) and not _has_kana(mo)
            and _on_units(request, p, e_old)):
        # 「宮崎葵じゃなくて、宮崎あおい」: a whole word of the request (葵) said in kana - a reading said clearly, as
        # for にっぽんばし. Not a kana run that starts inside a word (徳川家康 -> 「徳がワイエヤス」)
        kana_word = True
        old, new = request[p:e_old], res.fixed[p:e_new]
    if not kana_word and _han(mo) and _has_kana(mn) and not _has_kana(mo):
        if lang == "ja":
            units = [u for u in R.segment(res.fixed, lang) if u.start < e and s < u.end]
            if len(units) == 1 and not units[0].oov and units[0].pos and units[0].pos[0] not in _EDGE:
                return True, "one dictionary word"
        return False, "kana written over kanji, and no known writing"
    if kana_word:
        # a word said wholly in kana is a reading said clearly (にっぽんばし for 日本橋) - when it reads like what it replaces
        # and replaces whole words of the request (not a kana run from inside 徳川家康: 「徳がワイエヤス」)
        if lang == "ja" and _han(mo) and not _on_units(request, p, e_old):
            return False, "kana written over part of a word"
        if _near(old, new, lang) or _near(mo, mn, lang):
            return True, "a reading said in kana"
        return False, "kana that reads unlike what it replaces"
    # the changed characters widened to the word units around them (家安 -> 家康 inside 徳川家安 / 徳川家康)
    wo, wn = old, new
    kn = res.fixed.find(new) if new else -1
    us = [u for u in R.segment(res.fixed, lang) if kn >= 0 and u.start < kn + len(new) and kn < u.end]
    if us:
        a0, b0 = min(u.start for u in us), max(u.end for u in us)
        lo = request.find(old) if old else -1
        if lo == kn and request[:a0] == res.fixed[:a0]:
            wo, wn = request[a0:b0 - (len(new) - len(old))], res.fixed[a0:b0]
    if resolver._same_sound(mo, mn, lang) or resolver._same_sound(old, new, lang) or (
            wo != old and resolver._same_sound(wo, wn, lang)):
        return True, "the same sound"
    pat = (res.hint or {}).get("pattern", "")
    kind = (res.hint or {}).get("kind", "")
    hd = res.hint or {}
    described = {c for h in hints if h.kind == "char" for c in (h.char,) if c} | {
        c for c in (hd.get("target", ""), hd.get("kanji", ""), hd.get("char", "")) if c}
    extra = [c for c in mn if c not in mo and R.char_script(c) == "han"]
    sd = {R.to_simplified(x) for x in described}
    # (5c) every character the change brings in is a described one: 「刃じゃなくて」 for 歯の作者 brings kana too
    brought = [c for c in mn if c not in mo]
    if extra and len(extra) == len(brought) and all(R.to_simplified(c) in sd for c in extra) and (
            kind == "char" or res.how.startswith("char") or any(h.kind == "char" for h in hints)):
        # the characters a description in the utterance names (「是禾口王程的程经理」 -> 程经理: a phrase that the
        # utterance's own character description backs)
        return True, "the described character"
    if kind == "char" or res.how.startswith("char"):
        if res.how in ("char_lexicon", "char_same_reading"):
            return True, "a lexicon writing"
    # The three looser grounds below (a near sound, dictionary words, the user's word for a named A) are for words
    # the user gave with a correction form: 「不是A，是B」「AじゃなくてB」「我说的是B」「…と書いてB」「…のほうのB」, an
    # answer to her question, the upgrade tier. Without a form (a name said alone, the request said again) they hold
    # never: a plain sentence does not swap a word of the request for one that merely sounds near or is a dictionary
    # word (「就木老吧」 must not make 吴老师 木老师; the cost: 「吴老师。吴老师。」 for 胡老师 is no longer taken)
    formal = (text is None or looks_like_hint(text, lang) is not None or kind == "answer"
              or res.how in ("escalate", "ask_answer"))
    plain_ok = formal
    if not formal and lang == "ja":
        # one exception (Japanese, where Sudachi tells a word from a non-word): a misheard word that is no dictionary
        # word (徳川家安) said again as dictionary words that read near it (徳川家康) - a name said alone / the
        # request said again. (Chinese: jieba cuts names into one-character pieces, so no non-word can be told -
        # 「就水区吧」 would make 中原区 中原水区)
        k = res.fixed.find(new)
        if (k >= 0 and old and _han(old) == old and _han(new) == new
                and _dictionary_word(res.fixed, k, k + len(new), lang)
                and not (e_old > p and _dictionary_word(request, p, e_old, lang))
                and (_near(old, new, lang) or _near(wo, wn, lang)
                     or (res.old and res.new and _near(res.old, res.new, lang)))):
            return True, "dictionary words that read near a non-word"
    if (kind in ("replace", "phrase", "restate", "answer") or res.how in ("escalate", "ask_answer") or pat) and plain_ok:
        if _near(mo, mn, lang) or _near(old, new, lang) or (res.old and res.new and _near(res.old, res.new, lang)):
            return True, "a near sound"
        k = res.fixed.find(new)
        if k >= 0 and _dictionary_word(res.fixed, k, k + len(new), lang):
            return True, "dictionary words"
        # 「松谷ではなく、松屋だよ」: the wrong word named as the request has it, and B given in kanji (no kana, no
        # latin): the user's own word for it, though it reads otherwise
        named = [strip_phrase(h.old, lang) for h in hints if h.kind == "replace" and h.old and h.new]
        if (kind == "replace" and mn and _han(mn) == mn and any(a and a in request and R.to_simplified(mo) in
                                                                  R.to_simplified(a) for a in named)):
            return True, "the user's word for the named wrong word"
    return False, "neither a known writing nor the sound of what it replaces"


def _entry_of(resolver: Resolver, text: str, s: int, e: int, lang: str) -> str:
    """The lexicon writing around [s, e) of ``text`` ("" when none)."""
    kn = resolver._known_around(text, s, e, lang)
    return text[kn[0]:kn[1]] if kn else ""


def _two_real_names(request: str, res: Resolution, hints: list[Hint], lang: str, resolver: Resolver) -> dict:
    """Invariant 5: the entry B resolves to and the request's entry read the same, are both real and differ -> the
    ask ({heard, options}) - whatever the ear made of A. {} otherwise. Not when the request's word is what the first
    piece of this very utterance just put there (``resolver.fresh``)."""
    if lang != "zh":
        return {}
    h = next((x for x in hints if x.kind in ("replace", "phrase") and x.new and x.pattern != "not_a"), None)
    if h is None or (res.hint or {}).get("kind") not in ("replace", "phrase", None, ""):
        return {}
    b = strip_phrase(h.new, lang)
    if not b or not _han(b):
        return {}
    win = None
    rs = R.to_simplified(request)
    j = rs.find(R.to_simplified(b)) if len(rs) == len(request) else -1
    win = (j, j + len(b)) if j >= 0 else resolver._window_like(request, b, lang)
    if win is None:
        return {}
    word = _entry_of(resolver, request, win[0], win[1], lang)
    if not word:
        return {}
    i = request.find(word)
    s0, e0 = win
    nr = request[:s0] + b + request[e0:]
    other = _entry_of(resolver, nr, s0, s0 + len(b), lang)
    if not other and not (h.old and R.to_simplified(strip_phrase(h.old, lang)) == R.to_simplified(b)):
        # B in yet another writing (「不是小删，是五藏小山」): the one real entry of its sound other than the request's
        # word. (B written like A tells nothing: 「不是五脏小山，是五脏小山」 is decided by what A rules out)
        alts = list(dict.fromkeys(p.write(lang) for p in resolver.view.same_reading(b, lang)
                                  if R.to_simplified(p.write(lang)) != R.to_simplified(word)))
        if len(alts) == 1 and resolver._same_sound(alts[0], word, lang):
            other = alts[0]
    if not other or R.to_simplified(other) == R.to_simplified(word):
        return {}
    if not resolver._same_sound(word, other, lang) or R.to_simplified(word) in resolver.fresh:
        return {}
    # a character described in the same utterance tells the two apart (「杉树的杉，小杉」): no question
    targets = set()
    for x in hints:
        if x.kind == "char" and x.char:
            t = resolver._zh_target_char(x)[0] if x.word else x.char
            if not x.old_char or R.to_simplified(t) != R.to_simplified(x.old_char):
                targets.add(R.to_simplified(t))
    sw, so = R.to_simplified(word), R.to_simplified(other)
    if any((t in so) != (t in sw) for t in targets):
        return {}
    return {"heard": word, "options": resolver._options(word, [word, other], lang), "_at": i}


def _family(request: str, res: Resolution, hints: list[Hint], lang: str, resolver: Resolver) -> Resolution | None:
    """(5b, the main session's rule) 「不是A，是B」 / a name said again where A and B read like the request's word W (or
    are written as it): in speech homophones cannot be told apart, so how the ear wrote A and B is no evidence - what is
    sure is that the user rejects W. Decided by the real entries of W's sound (W's homophone family):
      exactly one other entry O -> W becomes O (whatever A, B were written as); W already corrected to / confirmed
      once on this request (settled: the family flipped before) -> ask which, W first (no flipping back and forth)
      none, W a real entry -> confirm W            two or more -> ask which (W ruled out)
    None: the rule does not apply (other sounds, a description that tells them apart, W just put there by the first
    half of this utterance) - the candidate stands as it is."""
    hd = res.hint or {}
    if hd.get("kind") not in ("replace", "phrase") or lang != "zh":
        # (Chinese only: there the ear's characters are its guess among homophones. Japanese readings tell most
        # writings apart, and its long vowels fold - 相模大野 / 相模小野 "read alike" - so the paths decide there)
        return None
    a = strip_phrase(hd.get("old", ""), lang) if hd.get("kind") == "replace" else ""
    b = strip_phrase(hd.get("new", ""), lang)
    if b and len(b) > 8 and lang == "ja":
        mh = _JA_NAME_HEAD.search(b)
        b = mh.group("n") if mh else b
    x = b or a
    if not x or not _han(x):
        return None
    rs = R.to_simplified(request)
    j = rs.find(R.to_simplified(x)) if len(rs) == len(request) else -1
    win = (j, j + len(x)) if j >= 0 else resolver._window_like(request, x, lang)
    if win is None:
        return None
    xw, yw, known, others = resolver._family(request, win[0], win[1], lang)
    w = request[xw:yw]
    if len(_han(w)) < 2:
        return None
    if hd.get("kind") == "phrase" and R.to_simplified(b) in R.to_simplified(w):
        return None          # a name said as the request has it (「广岛的那个府中」): no rejection of W

    def of_w(t: str) -> bool:
        # (5c) the same reading with the tones: 小山 / 小杉 shan1 / shan1 yes; 买 / 卖 no (those go the plain A -> B way)
        if not t:
            return True
        if R.to_simplified(t) in R.to_simplified(w):
            return True
        wt = resolver._window_like(request, t, lang)
        return (wt is not None and xw <= wt[0] and wt[1] <= yw
                and zh_same_tones(t, request[wt[0]:wt[1]]))
    others = [o for o in dict.fromkeys(others) if R.to_simplified(o) != R.to_simplified(w) and zh_same_tones(o, w)]
    # (5c) the request holds more than one word of this family (「武藏小山和武藏小杉」) or the word twice, and the user
    # names that sound: which one is meant is not known - ask, never change one of them on a guess
    rsimp = R.to_simplified(request)
    seen = sum(rsimp.count(R.to_simplified(x)) for x in dict.fromkeys([w] + others))
    if seen > 1 and all(not t or any(zh_same_tones(t, f) or R.to_simplified(t) in R.to_simplified(f)
                                     for f in [w] + others) for t in (a, b)):
        base = Resolution(hint={**hd, "family": True, "word": w, "others": others}, ms=res.ms, checks=list(res.checks),
                          reason="several words of that sound in the request: ask which")
        return resolver._ask(base, w, list(dict.fromkeys([w] + others)), lang)
    if not (of_w(a) and of_w(b)):
        return None
    if R.to_simplified(w) in resolver.fresh:
        return None
    # a character described in the same utterance tells them apart (「杉树的杉，小杉」): the paths decide
    targets = set()
    for h in hints:
        if h.kind == "char" and h.char:
            t = resolver._zh_target_char(h)[0] if (lang == "zh" and h.word) else h.char
            if not h.old_char or R.to_simplified(t) != R.to_simplified(h.old_char):
                targets.add(R.to_simplified(t))
    if targets and any(any((t in R.to_simplified(o)) != (t in R.to_simplified(w)) for o in others) for t in targets):
        return None
    base = Resolution(hint={**hd, "family": True, "word": w, "others": others}, ms=res.ms, checks=list(res.checks))
    flipped = any(R.to_simplified(w) == st for st in resolver.settled)
    if len(others) == 1 and not flipped:
        base.how = "family"
        base.hint["family_choice"] = others[0]
        # how to say which one she now takes (controller.repair.announce_family: the first words of the redo) - only a
        # description that tells the two apart: a carrier word whose character the other writing does not share
        # (「山峰的山」). A bare 「X字」 or a carrier of the same sound in both (中田 / 中畑: 田 and 畑 alike) is none
        opt = resolver._options(w, [others[0], w], lang)
        d0 = opt[0].get("describe", "") if opt else ""
        oc, wc = (opt[0].get("char", ""), opt[1].get("char", "")) if len(opt) > 1 else ("", "")
        telling = bool(d0) and not re.fullmatch(r".字|「.」の字", d0) and not (
            oc and wc and zh_tone_readings(oc) & zh_tone_readings(wc) and d0.replace(oc, "").find(wc) >= 0)
        base.hint["describe"] = d0 if telling else ""
        return resolver._finish(base, request, request[:xw] + others[0] + request[yw:], xw, xw + len(others[0]), lang)
    if len(others) == 1:
        return resolver._ask(base, w, [w] + others, lang)       # the family flipped before: ask, W first
    if not others:
        if known:
            base.confirm, base.reason = w, "no other real word of that sound: a confirmation"
            return base
        return None
    return resolver._ask(base, w, others, lang)


def verify(request: str, res: Resolution, hints: list[Hint], text: str, lang: str, resolver: Resolver | None = None,
           *, answering: bool = False) -> Resolution:
    """The one check every candidate passes (internal architecture, 第五轮). Returns the candidate as it is, voided
    (``ok`` / ``confirm`` dropped, ``reason`` says why), turned into an ask, or with ``veto`` / ``needs_judge`` set.
    ``answering``: the user answers her "which one?" (the echo rule does not apply: naming the request's word is the
    answer)."""
    resolver = resolver or Resolver()
    checks = list(res.checks)

    def void(why: str, veto: str = "") -> Resolution:
        checks.append({"rule": why, "voided": True})
        return Resolution(hint=res.hint, reason=why, veto=veto, ms=res.ms, checks=checks, how="")

    # 1. echo: the user only said words the request already has - no rewrite, no takeover
    if not answering and is_echo(request, text, lang) and (res.ok or res.confirm or res.ask):
        return void("echo: the words are part of the request", veto="echo")
    # 5. the homophone family of the request's word decides (5b; replaces "two real names -> ask")
    fam = _family(request, res, hints, lang, resolver) if not answering else None
    if fam is not None:
        checks.append({"rule": "homophone family", "word": fam.hint.get("word"), "others": fam.hint.get("others"),
                       "result": fam.fixed or fam.confirm or [o["write"] for o in (fam.ask or {}).get("options", [])]})
        res = fam
    family = bool((res.hint or {}).get("family"))
    if not (res.ok or res.confirm or res.ask):
        res.checks = checks
        return res
    words, chars = negations(hints, lang)
    if res.ok:
        # 2. nothing the user ruled out comes in where the change is (in a homophone family: the result is never
        # W again - A and B as the ear wrote them are no evidence there)
        if family:
            if R.to_simplified(res.hint.get("word", "")) in R.to_simplified(res.new or ""):
                return void("the result is the rejected word again")
        elif brings_negated(request, res.fixed, hints, lang):
            return void("the result would contain the negated words")
        o, n, _, _ = _segments(request, res, lang)
        full_o, full_n = res.old or o, res.new or n
        for c in chars:
            sc = R.to_simplified(c)
            if R.to_simplified(full_n).count(sc) > R.to_simplified(full_o).count(sc):
                return void(f"the result would bring the negated character {c}")
        # 2''. two descriptions that give the same character (「不是山峰的山，是高山的山」) determine no other character:
        # no position holding that character (or, zh, one of its sound) may change - whichever hint or path (a
        # chained description, the upgrade tier) changed it
        hd = res.hint or {}
        dead = dead_chars(hints, lang, resolver, hd)
        own = hd.get("kind") == "char" and ((hd.get("old_char") or strip_phrase(hd.get("old", ""), lang)) in dead)
        if dead and (own or _changes_char(request, res.fixed, dead, lang)):
            return void("the same character in both descriptions: no other character is determined")
        # 4'. (5c) every changed region needs its ground: changes in several separate places come only from several
        # character descriptions applied together (「神仙的仙，台湾的台」)
        regions = [sp for sp in _changed_spans(request, res.fixed)]
        if len(regions) > 1 and "+" not in (res.how or "") and res.how != "restate":
            gaps = [regions[k + 1][0] - regions[k][1] for k in range(len(regions) - 1)]
            whole = resolver._known_around(res.fixed, regions[0][0], regions[-1][1], lang)
            # (several changes inside one word written as a real entry - 五藏小山 -> 武藏小杉 - are one change; so are
            # changes inside the A the user named as the request has it, or reads exactly like: 「不是厦目漱时，是夏目
            # 漱石」「斉藤由貴じゃなくて、斎藤由紀」 - one grounded change)
            if whole is None and _inside_named_a(request, res.fixed, hints, lang, resolver):
                whole = (0, 0)
            if any(g >= 2 for g in gaps) and whole is None:
                return void("changes in several places without a ground for each")
        # 3. what comes in is a writing
        ok, why = writing_ok(request, res, hints, lang, resolver, text)
        checks.append({"rule": "writing", "ok": ok, "why": why})
        if not ok:
            return void("the words put in are no writing: " + why)
        # (5c) no flipping back and forth by any path (the upgrade tier too): a word the user settled on this request,
        # changed to a writing of exactly its sound with tones -> ask which, the settled word first
        if (lang == "zh" and not answering and not family and resolver.settled and res.old and res.new
                and (res.hint or {}).get("kind") != "char"):        # (a character description tells them apart)
            st = next((x for x in resolver.settled if x and R.to_simplified(x) in R.to_simplified(res.old)), "")
            if st and zh_same_tones(res.old, res.new) and R.to_simplified(res.old) != R.to_simplified(res.new):
                checks.append({"rule": "no flip of a settled word"})
                r = resolver._ask(Resolution(hint=res.hint, ms=res.ms, checks=checks), res.old, [res.old, res.new],
                                  lang)
                if not answering and not pure_correction(text, lang):
                    r.needs_judge = True         # (r6) the question too goes to the judge unless it is the fast path
                return r
        # a settled word is not moved to another writing of its sound by a name / the request said again
        if (resolver.settled and res.old and res.new
                and (res.hint or {}).get("pattern") in ("only_word", "compose", "restate", "char_name")):
            i = request.find(res.old)
            if (i >= 0 and any(resolver._settled_at(request, k) for k in range(i, i + len(res.old)))
                    and resolver._same_sound(res.old, res.new, lang)):
                return void("a settled word is not changed by the same sound said again")
    if res.confirm:
        # 2'. the confirmed word holds a character the user says is wrong (both descriptions gave the same one)
        if any(c in res.confirm or R.to_simplified(c) in R.to_simplified(res.confirm) for c in chars):
            return void("the word holds the negated character: not a confirmation")
        # ... or the negated word itself (a confirmation is the user's word, never the one ruled out)
        bs = {R.to_simplified(strip_phrase(h.new or "", lang)) for h in hints if h.kind == "replace" and h.old}
        if not family and any(R.to_simplified(a) in R.to_simplified(res.confirm) and R.to_simplified(a) not in bs
                              for a in words):
            return void("the word is the negated word: not a confirmation")
    # 4. an unmarked 「W的C」 / 「WのC」 is a description only with evidence: a real entry comes out, or the judge
    pat = (res.hint or {}).get("pattern", "")
    if pat in _WEAK and (res.hint or {}).get("kind") == "char" and not marked(text, lang, hints):
        if res.ok:
            _, _, s, e = _segments(request, res, lang)
            p, _, e_new = _diff(request, res.fixed)
            # a real entry: a lexicon writing, or the dictionary word(s) the changed character now stands in
            # (期中考试, 伊達政宗; 「橋の橋」 has none: 橋 alone is a one-character unit)
            real = bool(e > s and resolver._known_around(res.fixed, s, e, lang)) or (
                e_new > p and _dictionary_word(res.fixed, p, e_new, lang))
        else:
            real = bool(res.confirm) and R.to_simplified(res.confirm) in resolver._known()
        checks.append({"rule": "unmarked description", "real_entry": real})
        if not real:
            res.needs_judge = True
    # 6. (5d) a form inside other words (a translation request, a quote, 「…更好玩」) is no correction by itself: the
    # judge decides whether to take the turn (never an answer to her question)
    # (r6: no word list vetoes it any more - the judge sees the candidate and decides)
    if not answering and (res.ok or res.confirm or res.ask) and not pure_correction(text, lang):
        checks.append({"rule": "not the whole utterance"})
        res.needs_judge = True
    res.checks = checks
    return res



# ------------------------------------------------------------------------------------------- the whole utterance (5d)
# A correction form counts by itself (no judge) only when the whole utterance is the correction: after the
# acknowledgements / fillers and the punctuation, every clause is a correction clause (「不是A」「是B」「W的C」「Aじゃなくて」
# 「…と書いてB」, a name) and B carries no predicate. A form inside other words - 「请把这句话翻译成英语并解释语法：不是小山，
# 是小杉。」「我在练字，杉树的杉。」「不是小山，是小杉更好玩。」, quoted or after a colon - is the judge's to take.
_ACK_ZH = re.compile(r"^(?:不对|不是的|嗯+|啊+|哦+|呃+|唉|哎|哎呀|等一下|等等|稍等|对+|对的|是的|没错|我是说|我说的是|我问的是|"
                     r"你听错了|听错了|我说错了|说错了|抱歉我没说清楚|没说清楚|不好意思|抱歉|"
                     r"我指的是|就是|那个|我是|好的|不不|不)+$")
_ACK_JA = re.compile(r"^(?:いや|いえ|違う|ちがう|違います|違うよ|そうじゃなくて|そうじゃない|そうではなくて|えっと|えーと|あの|ごめん|"
                     r"あ|聞き間違い|聞き間違いだよ|ちょっと待って|待って|えっとね|"
                     r"ごめんね|すみません|ううん|はい|うん|そう)+$")
_TAIL_ZH = re.compile(r"(?:啊|呀|吧|呢|啦|嘛|哦|哈|的啊|才对|对吧)+$")
_TAIL_JA = re.compile(r"(?:です|でした|だよ|だね|ですね|ですよ|だ|ね|よ|な|のこと)+$")
_NONNAME_ZH = {"v", "vd", "vn", "vg", "a", "ad", "an", "ag", "d", "dg", "p", "r", "rr", "rz", "c", "y", "e", "o", "u",
               "ud", "ug", "ul", "uv", "uz", "ul", "z", "t", "q", "m"}
_NAME_POS_JA = {"名詞", "接頭辞", "接尾辞", "記号", "補助記号"}


@functools.lru_cache(maxsize=1)
def _posseg():
    try:
        import jieba.posseg as ps  # type: ignore
        return ps
    except Exception:  # noqa: BLE001
        return None


def name_head(b: str, lang: str) -> str:
    """The name at the start of ``b`` (its words up to the first predicate / function word): 「小杉更好玩」 -> 小杉. ``b``
    itself when nothing follows the name (or the segmenters are missing)."""
    b = (b or "").strip()
    if not b:
        return b
    if lang == "zh":
        ps = _posseg()
        if ps is None:
            return b
        toks = list(ps.cut(b))
        out = ""
        for k, t in enumerate(toks):
            # (a numeral / pronoun-like first token is often the ear's stand-in inside a name: 五藏小山)
            if t.flag in _NONNAME_ZH and out and t.flag != "m":
                break
            if t.flag in ("v", "a", "d", "p", "r", "c", "y") and k > 0:
                break
            out += t.word
        return out or b
    units = R.segment(b, "ja")
    out_end = 0
    for u in units:
        if u.pos and u.pos[0] not in _NAME_POS_JA:
            break
        out_end = u.end
    return b[:out_end] if out_end else b


def _is_name(c: str, lang: str) -> bool:
    if not c or len(c) > 10:
        return False
    return name_head(c, lang) == c and not (lang == "zh" and _posseg() is not None and any(
        t.flag in ("v", "a", "d", "p", "r", "c", "y") for t in _posseg().cut(c)))


# ------------------------------------------------------------------------------- the fast path without the judge (r6)
# Only one shape counts by itself: after the leading acknowledgements and the punctuation, the utterance is ONE
# correction form and nothing else - 「不是A，是B」「A不对，是B」「AじゃなくてB」「我说的是B」「…と書いてB」, or a single
# character description 「W的C」「WのC」「木字旁的松」 (that one only with a marker word, or right after her question) -
# with A and B names (no predicate: B reads like A, or is a name / a character description). A narration or a list
# (「我先写山峰的山，再写杉树的杉」), words before or after the form (「刚才说错了，…」「…，帮我再查一下」), a quote or a colon: not
# the fast path. Everything else that produced a candidate goes to the judge, who sees what the request would become.
_NEG_ZH = re.compile(r"^(?:不是|并不是)(?P<a>[^，,、]{1,10})$|^(?P<a2>[^，,、]{1,10}?)不对$")
_NEG_JA = re.compile(r"^(?P<a>[^、,]{1,14}?)(?:じゃなくて|じゃなく|ではなくて|ではなく)$")
_ONE_ZH = re.compile(r"^(?:(?:不是|并不是)(?P<a>[^，,、]{1,10}?)|(?P<a2>[^，,、]{1,10}?)不对)(?:而)?(?:是|应该是)(?P<b>[^，,、]+)$")
_ONE_JA = re.compile(r"^(?P<a>[^、,]{1,14}?)(?:じゃなくて|じゃなく|ではなくて|ではなく)(?P<b>[^、,]+)$")
_B_LEAD_ZH = re.compile(r"^(?:而是|是|应该是|我说的是|我是说|我指的是|我问的是)")
_IMEAN_ZH = re.compile(r"^(?:我是说|我说的是|我问的是|我指的是|我要查的是|应该是)(?P<b>[^，,、]+)$")
_KAITE_JA = re.compile(r"^(?P<d>[^、,]{1,10})(?:と|って)(?:書いて|かいて)(?P<b>[^、,]+)$")
_NOHOU_JA = re.compile(r"^(?P<d>[^、,]{1,10}?)の(?:ほう|方)の(?P<b>[^、,]+)$")
_PRED = re.compile(r"说|讲|写|练|觉得|想|看|听|翻译|知道|喜欢|好玩|有趣|言う|言って|言った|書いて|書く|書いた|思う|思って|練習|"
                   r"訳|好き|面白")
_CHARDESC_ZH = re.compile(r"^(?:是|就是|应该是)?(?P<w>[{h}]{{1,4}})(?:的|那个|的那个)(?:那个)?(?P<c>[{h}])字?$|"
                          r"^(?:是|就是|应该是)?(?P<r>[{h}]{{1,2}})(?:字旁|字边|旁|字头|字底|偏旁)(?:的|那个|的那个)+(?P<c2>[{h}])字?"
                          r"[{h}]{{0,3}}$".format(h=HAN))
_CHARDESC_JA = re.compile(r"^(?P<w>[{h}ぁ-んァ-ヶー]{{1,5}})の(?P<c>[{h}])(?:の字|という字|って字|字)?$|"
                          r"^(?P<r>[{h}ぁ-んァ-ヶ]{{1,3}})(?:へん|偏|かんむり|冠|づくり)の(?P<c2>[{h}])(?:の字|という字)?$"
                          .format(h=HAN))


def _char_desc(c: str, lang: str) -> bool:
    """``c`` is one character description and nothing else; the word of 「W的C」 holds C (杉树的杉; 「我先写山峰的山」
    has the verb in W and is no description)."""
    rx = _CHARDESC_ZH if lang == "zh" else _CHARDESC_JA
    for alt in rx.pattern.split("|^"):
        m = re.match(alt if alt.startswith("^") else "^" + alt, c or "")
        if not m:
            continue
        if "w" not in m.groupdict():
            return True                  # a radical description (木字旁的松, 木へんの杉)
        w, ch = m.group("w"), m.group("c")
        # (ja: the ear often writes the carrier word in kana - ウーロン茶の竜)
        if (ch in w or (lang == "ja" and re.search(r"[ぁ-んァ-ヶー]", w))) and not _PRED.search(w):
            return True
    return False


def _plain_name(x: str, a: str, lang: str) -> bool:
    """``x`` is a name and no more: a name to the segmenter, or (a span the user also names as A) it reads like A
    (李有财 for 李有才; 卖 for 买), and it has no predicate word."""
    if not x or len(x) > 14 or _PRED.search(x):
        return False
    if lang == "ja":
        # every unit a noun / affix (name_head gives the whole text back when the first unit is no noun: まず読んで…)
        try:
            us = R.segment(x, "ja")
        except Exception:  # noqa: BLE001
            us = []
        if us and all(u.pos and u.pos[0] in _NAME_POS_JA for u in us):
            return True
    elif _is_name(x, lang):
        return True
    return bool(a) and abs(len(x) - len(a)) <= 1 and _near(a, x, lang)


def _b_ok(b: str, a: str, lang: str) -> bool:
    b = (_TAIL_ZH if lang == "zh" else _TAIL_JA).sub("", b) or b
    b = re.sub(r"(?<=.{2})(?:先生|女士|小姐|老师|同学|さん|さま|様|くん|ちゃん)$", "", b)   # (a title: 李有财先生)
    if _char_desc(b, lang) or _plain_name(b, a, lang):
        return True
    m2 = re.fullmatch(r"([^のは的]{1,6})(?:の|的)([^の的]{2,10})", b)        # 「山の高尾さん」「杉树的武藏小杉」
    return bool(m2 and _is_name(m2.group(2), lang) and not _PRED.search(m2.group(1)))


def _a_ok(a: str, lang: str, b: str = "") -> bool:
    """A is a name (or reads like the B it is corrected to), not a clause (「買えないわけじゃなくて」「不是我不愿意出门」)."""
    a = (a or "").strip()
    if not a or _PRED.search(a) or (lang == "ja" and re.search(r"[はがを]|って", a)):
        return False
    if _char_desc(a, lang):
        return True                      # 「恐竜の竜ではなく」
    bb = (_TAIL_ZH if lang == "zh" else _TAIL_JA).sub("", b or "") or (b or "")
    bb = _B_LEAD_ZH.sub("", bb) if lang == "zh" else bb
    return _plain_name(a, bb, lang) or _plain_name(bb, a, lang)


def pure_kind(text: str, lang: str) -> str:
    """'' (not the fast path), 'form' (one marked correction form, nothing else) or 'char' (one unmarked character
    description: the fast path only right after her question)."""
    t = (text or "").strip()
    if not t:
        return ""
    if re.search(r"[：:]", t) or re.search(r"[“「『\"][^”」』\"]{2,}[”」』\"]", t):
        return ""                        # quoted words / after a colon: about the words, not a correction of them
    t = re.sub(r"[“「『\"]([^”」』\"]?)[”」』\"]", r"\1", t)        # (a quoted single character: 寻找的“寻”)
    clauses = [c for c in re.split(r"[，,、。！!？?；;\s]+", t) if c]
    ack, tail = (_ACK_ZH, _TAIL_ZH) if lang == "zh" else (_ACK_JA, _TAIL_JA)
    k = 0
    while k < len(clauses) and (ack.fullmatch(clauses[k]) or ack.fullmatch(tail.sub("", clauses[k]) or clauses[k])):
        k += 1                           # leading acknowledgements only
    rest = [tail.sub("", c) or c for c in clauses[k:]]
    if not rest or len(rest) > 2:
        return ""
    if len(rest) == 2:
        # 「不是A，是B」「A不对，是B」「Aじゃなくて、B」: the first clause is the bare negation, the second only B
        m = (_NEG_ZH if lang == "zh" else _NEG_JA).match(rest[0])
        if not m:
            return ""
        a = strip_phrase(m.group("a") or (m.groupdict().get("a2") or ""), lang)
        b = _B_LEAD_ZH.sub("", rest[1]) if lang == "zh" else rest[1]
        return "form" if _a_ok(a, lang, b) and _b_ok(b, a, lang) else ""
    c = rest[0]
    mk = marked(t, lang)                 # (a marker anywhere: 「我是说，大山的山」「不对，武藏小山」)
    m = (_ONE_ZH if lang == "zh" else _ONE_JA).match(c)
    if m:
        a = strip_phrase(m.group("a") or (m.groupdict().get("a2") or ""), lang)
        return "form" if _a_ok(a, lang, m.group("b")) and _b_ok(m.group("b"), a, lang) else ""
    m = (_NEG_ZH if lang == "zh" else _NEG_JA).match(c)
    if m:                                # 「不是武藏小山」 alone (the 「是B」 may follow as the next turn)
        a = strip_phrase(m.group("a") or (m.groupdict().get("a2") or ""), lang)
        return "form" if _a_ok(a, lang) else ""
    if lang == "ja":
        m = _NOHOU_JA.match(c)           # 「広島のほうの府中」「私の方の市立図書館」
        if m:
            return "form" if not _PRED.search(m.group("d")) and _b_ok(m.group("b"), "", lang) else ""
    if lang == "zh":
        m = _IMEAN_ZH.match(c)
        if m:
            return "form" if _b_ok(m.group("b"), "", lang) else ""
    else:
        m = _KAITE_JA.match(c)
        if m:
            return "form" if not _PRED.search(m.group("d")) and _b_ok(m.group("b"), "", lang) else ""
    if _char_desc(c, lang):
        return "form" if mk else "char"
    if mk:
        # a marked name alone (「我是说，武藏小山」) or a name with its description (「是 Nvidia 的那个皇仁勋」)
        core = strip_phrase(c, lang)
        if _plain_name(core, "", lang):
            return "form"
        m2 = re.fullmatch(r"(?:是|就是)?([^のは的]{1,10}?)(?:的那个|那个|的|の)([^の的]{2,10})", core)
        if m2 and not _PRED.search(m2.group(1)) and (_is_name(m2.group(2), lang) or (
                re.fullmatch(f"[{HAN}]{{2,4}}", m2.group(2)) and not _PRED.search(m2.group(2)))):
            return "form"
    return ""


def pure_correction(text: str, lang: str) -> bool:
    """The whole utterance is one correction form and nothing else (see above; an unmarked 「W的C」 counts too here -
    the gate drops it to the judge unless she just asked)."""
    return bool(pure_kind(text, lang))


# every top-level name (private ones too): repair/hint.py re-exports this module unchanged
__all__ = [k for k in list(globals()) if not k.startswith('__')]
