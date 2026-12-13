"""stale_results.echo_check: an announced result that says the task's receipt again instead of the result.

V22 rc1 acceptance (tE01, 2026-11-19): after 「名古屋駅周辺のホテルで、明日の一番安い料金を調べてみますね。」 started a
search, the announcement of its result was that same sentence, word for word; the user never heard the result.
No post-processing was involved (one attempt, no number_check / repeat_cut events): the model copied the receipt.

The same guard holds a found result's announcement that asks back before saying anything of the result (rc1
dev-set replies like 「どのコンサートのチケットのことですか。」 with the result in hand): such a reply is redone once with
``QUESTION_NOTE``, a second one is let through.

``EchoGuard`` sits in front of the clause stream of one announcement. Clauses that still read like the beginning of
the receipt are held (an announcement rarely opens like that, so this costs nothing normally); at the first clause
that departs from the receipt everything held goes out - except a held part that already was the whole receipt,
which is dropped (the result follows it). A reply that ends while still reading as the receipt is an echo: the
controller generates the announcement once more with ``ECHO_NOTE``; a second echo is replaced by ``template``.
"""
from __future__ import annotations

import re
from typing import Any

_PUNCT = re.compile(r"[\s、。，,.．！？!?「」『』\"'“”（）()…：:；;~〜～]")
MAX_DIST = 0.2           # normalised edit distance / length: "the same sentence"
MIN_RECEIPT = 5          # a receipt shorter than this (「はい。」) is not checked


def norm(s: str) -> str:
    return _PUNCT.sub("", s or "").lower()


def edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def same_text(a: str, b: str) -> bool:
    """``a`` says ``b`` again (punctuation aside, edit distance <= 20 % of the longer)."""
    x, y = norm(a), norm(b)
    if not x or not y:
        return False
    return edit_distance(x, y) / max(len(x), len(y)) <= MAX_DIST


def _reads_like_start(text: str, receipt: str) -> bool:
    x, r = norm(text), norm(receipt)
    if not x:
        return True
    if len(x) > len(r) * (1 + MAX_DIST):
        return False
    head = r[:len(x)]
    return edit_distance(x, head) / max(1, len(x)) <= MAX_DIST


_TERM = re.compile(r"[ァ-ヶー]{3,}|[一-龥]{3,}|[A-Za-z]{4,}")
_QUESTION = re.compile(r"(？|\?|吗[。．]?|呢[。．]?|ですか[。．]?|ますか[。．]?|でしょうか[。．]?)\s*$")


def mentions_result(text: str, answer: str) -> bool:
    """``text`` says something of ``answer``: one of its numbers with the right value, or one of its names / terms
    (>= 3 kana / kanji, >= 4 Latin letters) as written."""
    from alicization.harness.number_check import judge
    if any(n.get("status") == "ok" for n in judge(text, answer, [])["nums"]):
        return True
    return any(t in text for t in _TERM.findall(answer or ""))


def is_question(text: str) -> bool:
    return bool(_QUESTION.search((text or "").strip()))


class EchoGuard:
    """``receipt``: the task's receipt (echo check; None / short = off). ``answer``: the found result (question check:
    a reply that asks back before saying anything of the result is held to its end; None = off)."""

    def __init__(self, receipt: str | None, answer: str | None = None):
        self.receipt = receipt or ""
        self.answer = (answer or "").strip()
        self.held: list[Any] = []
        self.decided = not self.echo_on
        self.dropped = ""
        self.fact_seen = False
        self.qheld: list[Any] = []

    @property
    def echo_on(self) -> bool:
        return len(norm(self.receipt)) >= MIN_RECEIPT

    @property
    def active(self) -> bool:
        return self.echo_on or bool(self.answer)

    def _question_stage(self, clauses: list[Any]) -> list[Any]:
        if not self.answer:
            return clauses
        out: list[Any] = []
        for c in clauses:
            if self.fact_seen:
                out.append(c)
            elif mentions_result(c.text, self.answer):
                self.fact_seen = True
                out += self.qheld + [c]
                self.qheld = []
            elif self.qheld or is_question(c.text):
                self.qheld.append(c)          # asking back with nothing of the result said yet: wait
            else:
                out.append(c)
        return out

    def feed(self, clause: Any) -> list[Any]:
        """``clause`` (has ``.text``) -> the clauses to pass on now (empty: held)."""
        if self.decided:
            return self._question_stage([clause])
        self.held.append(clause)
        if _reads_like_start(" ".join(c.text for c in self.held), self.receipt):
            return []
        self.decided = True
        before, out = self.held[:-1], self.held
        if before and same_text("".join(c.text for c in before), self.receipt):
            self.dropped = "".join(c.text for c in before)      # the receipt said again, then the result
            out = [self.held[-1]]
        self.held = []
        return self._question_stage(out)

    def finish(self) -> tuple[str, list[Any]]:
        """End of the reply: ("echo", held) when what is held says the receipt again; ("question", held) when the
        reply asked back without saying anything of the found result; else ("ok", the clauses still held)."""
        if not self.decided and self.held:
            held, self.held = self.held, []
            self.decided = True
            if same_text("".join(c.text for c in held), self.receipt):
                return "echo", held
            rest = self._question_stage(held)
        else:
            rest = []
        if self.qheld:
            q, self.qheld = self.qheld, []
            return "question", rest + q
        return "ok", rest


ECHO_NOTE = {
    "ja": "（結果はもう出ている。さっきの「調べてみますね」のような前置きは繰り返さず、payload の answer の中身をそのまま伝える。"
          "answer が空なら見つからなかったと言う。）",
    "zh": "（结果已经出来了。不要再说刚才那句「我查一下」之类的话，直接把 payload 的 answer 里的内容说出来。answer 为空就说没查到。）",
    "en": "(The result is already here. Do not repeat the earlier \"let me look that up\"; say what the payload's answer "
          "says. If the answer is empty, say nothing was found.)",
}
QUESTION_NOTE = {
    "ja": "（結果はもう出ている。聞き返す前に、まず payload の answer に書いてあることをそのまま伝える。"
          "相手の聞きたいことと違いそうなら、伝えたあとに一言だけ確かめてよい。）",
    "zh": "（结果已经出来了。先把 payload 的 answer 里写的内容照实说出来，再问。如果和对方想问的可能不一样，说完以后可以简单确认一句。）",
    "en": "(The result is already here. Before asking anything, say what the payload's answer says. If it may not be "
          "what they meant, you may check briefly after saying it.)",
}
TEMPLATE_FOUND = {"ja": "調べた結果をお伝えしますね。{answer}", "zh": "查到的结果是：{answer}", "en": "Here is what I found: {answer}"}
TEMPLATE_NOT_FOUND = {"ja": "調べてみましたが、見つかりませんでした。", "zh": "查过了，但是没有找到。",
                      "en": "I looked it up, but I couldn't find it."}


def echo_note(lang: str, kind: str = "echo") -> str:
    notes = QUESTION_NOTE if kind == "question" else ECHO_NOTE
    return notes.get(lang, notes["ja"])


def template(lang: str, answer: str | None) -> str:
    lg = lang if lang in TEMPLATE_FOUND else "ja"
    a = (answer or "").strip()
    return TEMPLATE_FOUND[lg].format(answer=a) if a else TEMPLATE_NOT_FOUND[lg]
