"""Is an utterance only the *start* of a self-repair, or an explicit "go on"? (resume evidence, B2 of the V24 fix plan)

When a reply of hers is held and the user's overlapping segment is judged as addressed to her, the controller decides
whether to resume the held reply. Two closed, hand-written word lists give part of that evidence:

``repair_opener(text) -> "opener" | None``
    The text (``stop_intent.normalize``: NFKC + lower case) is consumed from the start by repeatedly stripping
    separators, fillers and repair-opener words. If nothing is left and at least one repair-opener word was stripped,
    it is ``"opener"``: 「Oh no! Sorry.」「No, no.」「Actually…」「I mean,」「啊，不对不对」「说错了」「あ、ごめん」「違う違う」.
    Anything else left over -> None (「No, Phoenix.」「不对，是大阪」「不对称」「いや〜すごい」). A text whose trailing
    punctuation contains ``?`` / ``？`` -> None (「Sorry?」 asks her to repeat). Only fillers (「嗯」「uh」) -> None.
    The meaning is *weak* evidence: the user may be about to say what they really mean ("Sorry - I mean Phoenix"),
    so resuming at once is premature.

``explicit_go_on(text) -> bool``
    Clauses are split with ``stop_intent._CLAUSE_SPLIT_RE``. The last non-empty clause, after leading fillers,
    acknowledgements, apologies and repair openers are stripped, is a "go on" phrase (repeats and a polite tail
    allowed: 「Sorry, go ahead.」「抱歉，你继续」「ごめん、続けて」「はい、どうぞ」). Every earlier clause strips to nothing
    (or is itself a "go on" phrase: 「继续，继续」). Reassurance words count as acknowledgements here (「没事，你继续」
    「大丈夫、続けて」「no worries, go ahead」) but not on their own. Trailing punctuation with a question mark -> False
    (「continue?」「続けて？」). Not a go-on: 「go on a trip」「继续教育」「どうぞよろしく」.
    This is *strong* evidence for resuming.

``pause_only(text) -> bool``
    True when the utterance only asks her to wait (controller.resume.pause_hold, FINAL_PLAN supplement 3 3.2):
    「等一下」「那等一下。」「あ、ちょっと待って。」「ちょっと待ってね。」「Hold on a second.」「Wait, no.」「Sorry, hold on.」.
    The text is consumed from the start like ``repair_opener``, keeping the longest match at each position (a pause
    word wins a tie) over separators, fillers, acknowledgements (only before the first pause word: 「等一下，没事了」
    「Wait, it's fine.」 are not pause-only), repair openers (the two that contain 「wait」 are
    stripped as 「wait」 + 「no」), softeners (「那 / 先 / 请」「じゃあ / ちょっと」「just / please」) and pause words
    (``stop_intent._PAUSE_UNIT`` plus the same meaning in other spellings, with a short tail 「吧 / ね / please」).
    Nothing left and at least one pause word -> True. A question (「Wait, what?」「等一下？」), a stop
    (``stop_intent.detect_stop``), any content (「等一下，改成常州吧」「Wait for me.」) or a go-on (「等一下，你继续」) -> False.

English words match on word boundaries (「no」 is not in 「nobody」「nope」 is its own word); Chinese and Japanese have
no word boundaries, so a word followed by more text simply leaves that text over (「不对称」 -> None).

Excluded on purpose:

* Whole utterances 「不是吧 / 不会吧 / 不是吗 / 没问题 / 没关系 / 没事」 are never openers (surprise / reassurance, not repair).
  「no way / no problem / no worries / no kidding」 fail naturally (a content word is left).
* 「やっぱり / やっぱ」 are not openers: said alone they mostly mean "as expected", not "I take that back".
* 「wait / hold on / 等等 / 待って」 are not openers: they are pause requests owned by ``stop_intent.hold_intent``,
  whose behaviour must not change. Here they are plain leftover content, so 「wait」 -> None.
* Backchannels (「uh-huh」「嗯」「うん」) are not fillers here: an utterance of only those is the closed-class backchannel
  case of ``second_look.in_backchannel_class``, not a repair.

Pure, stateless, no model, sub-millisecond.
"""

from __future__ import annotations

import re

from alicization.turn.stop_intent import _CLAUSE_SPLIT_RE, normalize

# separators (stop_intent._SEP plus the Japanese wave dash 〜, which NFKC leaves alone)
_SEP = r"[\s、。，,.!！?？…~～〜・\-—:：;；「」『』\"'()（）]"
_SEP_RUN = re.compile(rf"^{_SEP}+")
_SEP_ALL = re.compile(rf"{_SEP}+")
# a latin word must not run on into more letters / digits / apostrophes
_END = r"(?![a-z0-9'])"

# what may join 「no」 and 「wait」 inside one opener: spaces and the usual punctuation (「No. Wait.」「No... wait」)
_JOIN = r"[\s,，、.。!！…~～〜\-—]+"
_OPENERS = (
    # ---- en
    r"no", r"nope", r"sorry", r"i'?m (?:so )?sorry", r"so sorry", r"my bad", r"my mistake", r"oops", r"whoops",
    r"actually", r"i mean", r"i meant", r"scratch that", rf"wait{_JOIN}no", rf"no{_JOIN}wait", r"correction",
    # ---- zh (simplified and traditional)
    r"不对", r"不對", r"不是", r"不(?:不)+", r"错了", r"錯了", r"说错了", r"說錯了", r"讲错了", r"講錯了", r"搞错了", r"搞錯了",
    r"弄错了", r"弄錯了", r"记错了", r"記錯了", r"抱歉", r"不好意思", r"对不起", r"對不起", r"我是说", r"我是說",
    r"我的意思是", r"我是想说", r"我是想說", r"改一下", r"更正一下", r"重说", r"重說",
    # ---- ja
    r"違う", r"ちがう", r"違います", r"ちがいます", r"違った", r"ちがった", r"間違えた", r"間違えました", r"まちがえた",
    r"まちがえました", r"言い間違えた", r"言いまちがえた", r"じゃなくて", r"そうじゃなくて", r"ではなくて", r"いや", r"いえ",
    r"いいえ", r"ごめん", r"ごめんね", r"ごめんなさい", r"すみません", r"すいません", r"訂正",
)
# what an opener may carry and still be only an opener (zh 了 / 啊 / 呀 / 哦, ja ね / よ / です / でした)
_TAIL = r"(?:了|啊|呀|哦|ね|よ|です|でした)*"
_FILLERS = (
    # en (elongated spellings too: umm, uhh, hmmm, ohh)
    r"o+h+", r"u+h+", r"u+m+", r"a+h+", r"e+r+", r"h+m+", r"well", r"hey",
    # zh
    r"啊", r"哦", r"噢", r"呃", r"嗯", r"哎", r"哎呀", r"诶", r"欸", r"那个", r"那個",
    # ja (with the long-vowel mark: あー, えー, えーっと)
    r"あ[ーっ]*", r"え[ーっ]*", r"えっと", r"えーと", r"えーっと", r"あの[ーう]?", r"うーん", r"ん+ー*",
)


class _Longest:
    """Match each alternative on its own and keep the longest match, so 「ごめんなさい」 wins over 「ごめん」, 「えっと」
    over 「え」 and 「nope」 over 「no」 whatever the order of the list (a regex alternation takes the first that fits)."""

    def __init__(self, words: tuple[str, ...], tail: str = "") -> None:
        self._rx = [re.compile(rf"(?:{w}){tail}{_END}") for w in words]

    def match(self, s: str) -> re.Match[str] | None:
        best = None
        for rx in self._rx:
            m = rx.match(s)
            if m and (best is None or m.end() > best.end()):
                best = m
        return best


_OPENER_RE = _Longest(_OPENERS, _TAIL)
_FILLER_RE = _Longest(_FILLERS)

_EXCLUDED = frozenset({"不是吧", "不会吧", "不會吧", "不是吗", "不是嗎", "没问题", "沒問題", "没关系", "沒關係", "没事", "沒事"})
_QUESTION_END = re.compile(rf"\?{_SEP}*$")


def _strip_lead(s: str, extra: _Longest | None = None) -> tuple[str, int]:
    """Strip separators / fillers / openers (and ``extra``) from the start; returns (rest, openers stripped)."""
    openers = 0
    while s:
        m = _SEP_RUN.match(s)
        if m:
            s = s[m.end():]
            continue
        best, is_op = 0, False
        for rx, op in ((_OPENER_RE, True), (_FILLER_RE, False), (extra, False)):
            if rx is None:
                continue
            mm = rx.match(s)
            if mm and mm.end() > best:
                best, is_op = mm.end(), op
        if not best:
            break
        s = s[best:]
        openers += is_op
    return s, openers


def _norm(text: str | None) -> str:
    # NFKC does not fold the typographic apostrophe (I’m)
    return normalize(text or "").replace("’", "'").replace("‘", "'")


def repair_opener(text: str | None) -> str | None:
    """``"opener"`` when the utterance is only repair-opener words and fillers (see the module docstring), else None."""
    s = _norm(text)
    if not s or _QUESTION_END.search(s):
        return None
    if _SEP_ALL.sub("", s) in _EXCLUDED:
        return None
    rest, openers = _strip_lead(s)
    return "opener" if not rest and openers else None


# ------------------------------------------------------------------------------------------------- explicit go on
_ACKS = (
    r"ok", r"okay", r"yeah", r"yes", r"yep", r"right", r"sure", r"alright", r"all right",
    r"好", r"好的", r"好吧", r"行", r"对", r"對", r"嗯+", r"是",
    r"うん", r"はい", r"ええ", r"ああ",
    # reassurance (plan supplement 1): only stripped here, in front of a go-on phrase; repair_opener never strips them.
    # 「no worries / no problem」 beat the opener 「no」 because _strip_lead keeps the longest match across the tables.
    r"没事", r"没事儿", r"没事了", r"没关系", r"没问题", r"不要紧", r"没什么",
    r"沒事", r"沒事兒", r"沒事了", r"沒關係", r"沒問題", r"不要緊", r"沒什麼",
    r"大丈夫", r"大丈夫です", r"だいじょうぶ", r"だいじょうぶです", r"何でもない", r"なんでもない", r"なんでもないです",
    r"気にしないで", r"いいよ", r"いいですよ",
    r"no worries", r"no problem", r"it'?s ok", r"it'?s okay", r"it'?s fine", r"that'?s ok", r"that'?s okay",
    r"that'?s fine", r"all good", r"it'?s nothing", r"nothing", r"don'?t worry", r"don'?t worry about it",
)
_ACK_RE = _Longest(_ACKS)
_GO_ON = (
    # en (an optional leading "please" is part of the phrase)
    r"go on", r"go ahead", r"continue", r"carry on", r"keep going", r"you go ahead",
    # zh
    r"继续", r"繼續", r"你继续", r"你繼續", r"请继续", r"請繼續", r"继续说", r"繼續說", r"接着说", r"接著說", r"你接着说",
    r"你接著說", r"你说", r"你說", r"你说吧", r"你說吧", r"说吧", r"說吧", r"讲吧", r"講吧", r"请说", r"請說",
    # ja
    r"続けて", r"続けてください", r"続けて下さい", r"つづけて", r"続けていいよ", r"どうぞ",
)
# full-match below, so alternation order does not matter here (the regex engine backtracks into longer forms)
_GO_ON_UNIT = rf"(?:please\s+)?(?:{'|'.join(_GO_ON)})"
_GO_ON_TAIL = r"(?:\s*please|吧|啊|呀|嘛|よ|ね|ください)*"
_GO_ON_RE = re.compile(rf"^{_GO_ON_UNIT}(?:\s*{_GO_ON_UNIT})*{_GO_ON_TAIL}{_END}\s*$")


# a clause that only adds politeness to the go-on clause before it (「Go ahead, please.」「続けて、お願いします」)
_POLITE_CLAUSE_RE = re.compile(r"^(?:please|お願い(?:します)?|おねがい(?:します)?|拜托了?|拜託了?)$")
_SEP_TRAIL = re.compile(rf"{_SEP}+$")
_CLAUSE_SPLIT_KEEP = re.compile(rf"({_CLAUSE_SPLIT_RE.pattern})")


def explicit_go_on(text: str | None) -> bool:
    """True when the utterance, after fillers / acknowledgements / apologies / repair openers, only tells her to go
    on (see the module docstring)."""
    s = _norm(text)
    if not s or _QUESTION_END.search(s):
        # 「continue?」「続けて？」 may ask whether to go on: not an unambiguous imperative
        return False
    # clauses with the split punctuation in front of each kept, so a question mark that a trailing politeness clause
    # hides (「Continue? Please.」) is still seen. Trailing separators of a clause are dropped too (「どうぞ〜」
    # 「「続けて」」); the question check above already saw them.
    clauses: list[str] = []
    before: list[str] = []
    pending = ""
    parts = _CLAUSE_SPLIT_KEEP.split(s)
    for j, part in enumerate(parts):
        if j % 2:
            pending += part
            continue
        c = _SEP_TRAIL.sub("", part.strip())
        if c:
            clauses.append(c)
            before.append(pending)
            pending = ""
    # a trailing politeness clause hangs on the clause before it; alone (「Please.」) it stays and is no go-on. If a
    # question mark stands right before it, that mark belongs to the clause it hangs on: a question, not a go-on.
    while len(clauses) > 1 and _POLITE_CLAUSE_RE.match(_SEP_RUN.sub("", clauses[-1])):
        clauses.pop()
        if "?" in before.pop():
            return False
    if not clauses:
        return False
    for i, c in enumerate(clauses):
        rest, _ = _strip_lead(c, _ACK_RE)
        if i == len(clauses) - 1:
            return bool(rest) and _GO_ON_RE.match(rest) is not None
        if rest and _GO_ON_RE.match(rest) is None:
            return False
    return False


# ------------------------------------------------------------------------------------------------- pause only
_PAUSE_UNITS = (
    # stop_intent._PAUSE_UNIT, all of it
    r"等等", r"等一下", r"等一等", r"等下", r"等会儿?", r"等會兒?", r"稍等(?:一下)?",
    r"ちょっと待って(?:ください|下さい)?", r"ちょっとまって(?:ください|下さい)?", r"待って(?:ください|下さい)?",
    r"まって(?:ください|下さい)?", r"待て", r"まて", r"wait(?: a (?:sec|second|minute|moment))?", r"hold on", r"hang on",
    # the same meaning in other spellings (FINAL_PLAN supplement 3, 3.2; traditional characters and kana alike)
    r"等一会儿?", r"等一會兒?", r"等我一下", r"稍等片刻", r"慢着", r"慢著",
    r"待ってて", r"まってて", r"ちょっと待ってて", r"ちょっとまってて", r"(?:少々|しょうしょう)?お待ち(?:ください|下さい)",
    r"(?:少々|しょうしょう)?おまち(?:ください|下さい)",
    r"wait up", r"(?:hold|hang) on (?:a|one|for a|for one) (?:sec|second|minute|moment)",
    r"wait (?:for )?(?:a|one) (?:sec|second|minute|moment)", r"(?:a|one) (?:sec|second|minute|moment)",
    r"give me (?:a|one) (?:sec|second|minute|moment)",
)
# what a pause word may carry (zh 啊 / 吧 ..., ja ね / よ / な, en please)
_PAUSE_TAIL = r"(?:啊|呀|吧|哦|哈|嘛|呢|啦|ね|よ|な|\s*please)*"
# softeners in front of / between pause words: stripped, not counted
_SOFTENERS = (r"那", r"那就", r"那先", r"先", r"你", r"您", r"请", r"請", r"麻烦", r"麻煩", r"再",
              r"じゃあ", r"じゃ", r"では", r"ちょっと", r"just", r"please", r"so", r"now", r"then")
_PAUSE_RE = _Longest(_PAUSE_UNITS, _PAUSE_TAIL)
_SOFTENER_RE = _Longest(_SOFTENERS)
# the repair openers without the two that contain 「wait」 (「wait, no」 strips as 「wait」 + 「no」 here)
_OPENER_NO_WAIT_RE = _Longest(tuple(w for w in _OPENERS if "wait" not in w), _TAIL)


def pause_only(text: str | None) -> bool:
    """True when the utterance only asks her to wait (see the module docstring)."""
    from alicization.turn.stop_intent import detect_stop
    s = _norm(text)
    if not s or _QUESTION_END.search(s) or detect_stop(text or "") is not None:
        return False
    units = 0
    while s:
        m = _SEP_RUN.match(s)
        if m:
            s = s[m.end():]
            continue
        best, is_unit = 0, False
        mu = _PAUSE_RE.match(s)
        if mu:
            best, is_unit = mu.end(), True                    # (a pause word wins a tie: the others need more)
        # acknowledgements / reassurance only before the first pause word (FINAL_PLAN supplement 4 A): after it,
        # 「没事了 / いいよ / it's fine」 lift the pause or agree - not only a request to wait
        for rx in ((_OPENER_NO_WAIT_RE, _FILLER_RE, _ACK_RE, _SOFTENER_RE) if not units
                   else (_OPENER_NO_WAIT_RE, _FILLER_RE, _SOFTENER_RE)):
            mm = rx.match(s)
            if mm and mm.end() > best:
                best, is_unit = mm.end(), False
        if not best:
            break
        s = s[best:]
        units += is_unit
    return not s and units >= 1
