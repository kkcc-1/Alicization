"""The controller side of controller.repair: one gate per user turn that has a pending request.

Like ``reason.triage`` (harness/reason/triage.py): the brain's request goes out as usual; as soon as the turn's words
are known (the cascade worker's early ``transcript`` frame) the gate asks the earfix worker's ``repair`` op (the
deterministic parse / resolution against the pending request, a few ms) and, only for a resolved form without an
explicit marker, the single-token judge. Meanwhile the brain's first output is held (at most ``hold_ms`` after the
words). Verdict:

* ``system``: a correction that resolved (or that DeepSeek resolved, escalate on): the brain's request is cancelled
  (nothing it said is spoken or kept) and the controller re-issues the turn with the corrected request as text.
* anything else: nothing changes (the brain's reply goes ahead).

``record()`` is the session-log line (``repair.gate``).
"""
from __future__ import annotations

import asyncio
import time
from typing import Any, Awaitable, Callable

from . import detect as D
from .config import RepairConfig
from .pending import Pending


_SHORT = 12
_FUNCTION = set("我你他她它的了吗呢吧啊是在有不也就都还和与一下个这那么什帮请给对要会能说看想")


def could_be_correction(text: str, request: str) -> bool:
    """Cheap pre-check (no reading library): an explicit form, a short utterance (a name, 「杉树的杉」), or one that
    shares two or more kanji / kana with the pending request (the request said again). Anything else is decided
    "not a correction" at once."""
    import re
    if D.explicit(text, None):
        return True
    core = re.sub(r"[\s、。，,．.！!？?…「」『』“”\"'（）()]", "", text)
    if len(core) <= _SHORT:
        return True
    def content(x: str) -> set[str]:
        return {c for c in x if ("\u4e00" <= c <= "\u9fff" or "\u30a0" <= c <= "\u30ff") and c not in _FUNCTION}
    shared = content(core) & content(request)
    return len(shared) >= 2 and len(core) <= 3 * max(1, len(request))


def confirm_like(text: str, agree: bool) -> bool:
    """A confirmation is taken over only when it reads like one: not an agreement (「そうそう、鬼滅の刃。」 carries on by
    itself) and short (a remark about a character - 「植野さんの植って字、植物の植だから…いいよね」 - is not)."""
    import re
    core = re.sub(r"[\s、。，,．.！!？?…「」『』“”\"'（）()]", "", text or "")
    return not agree and len(core) <= 20


def join_pieces(pieces: list[str], text: str) -> str:
    """The user's unanswered words before this turn (a piece cut off by a pause: 「不是小山。」 then 「是小山。」, 「我是，」
    then 「尾巴的尾。」) and this turn's words, read as one utterance."""
    import re
    from alicization.earfix.reading import detect_lang
    end = r"[\s、。，,．.！!？?…]+$"
    parts = [re.sub(end, "", p or "") for p in pieces]
    # (5c) a backchannel between the pieces (「嗯」「うん」) carries nothing: left out of the joined words
    parts = [p for p in parts if p and not re.fullmatch(r"[\s、。，,]*(?:嗯+|哦+|唔+|うん|ええ)[\s、。，,]*", p)]
    if not parts:
        return text
    sep = "，" if detect_lang("".join(parts) + text) == "zh" else "、"
    return sep.join(parts + [text])


def complete_correction(text: str, lang: str | None = None) -> bool:
    """``text`` is a whole 「不是A，是B」 / 「AじゃなくてB」 / 「不是W的C，是W的C」 by itself: not the second half of a
    correction cut by a pause (fifth round: then the first half's word is not "fresh")."""
    from .hint import parse
    return any((h.kind == "replace" and h.old and h.new) or (h.kind == "char" and h.old_char and h.char)
               or (h.kind == "char" and h.pattern == "not_a_b_char" and h.old) for h in parse(text or "", lang))


def fast_path(res: dict, prev_reply: str, request: str = "") -> bool:
    """(r6) The worker's resolution counts without the judge: the utterance is one correction form and nothing else
    (``pure``); an unmarked 「W的C」 / 「WのC」 (``pure_kind`` 'char') only right after her question. A result without
    ``pure`` (an older worker) keeps the 5d reading (anything but False counts)."""
    if res.get("pure") is False:
        return False
    if res.get("pure_kind") == "char":
        # ... and her question is about the words in play (「是武藏小山还是武藏小杉？」, not 「今天练哪个字？」)
        def bigrams(x: str) -> set[str]:
            x = x or ""
            return {x[i:i + 2] for i in range(len(x) - 1) if all("\u4e00" <= c <= "\u9fff" for c in x[i:i + 2])}
        about = (bigrams(request) | bigrams(res.get("new") or "") | bigrams(res.get("old") or "")
                 | bigrams(res.get("confirm") or ""))
        return D.her_question(prev_reply) and bool(bigrams(prev_reply) & about)
    return True


class RepairGate:
    def __init__(self, cfg: RepairConfig, pending: Pending, *, call_repair: Callable[..., Awaitable[dict]],
                 judge: D.Judge | None, prev_reply: str = "", lang: str = "ja",
                 clock: Callable[[], float] = time.monotonic, pieces: list[str] | None = None,
                 refresh: Callable[[], tuple[list[tuple[str, str]], bool]] | None = None,
                 fresh: tuple[str, str] = ("", "")):
        self.cfg, self.pending, self.call_repair, self.judge = cfg, pending, call_repair, judge
        self.prev_reply, self.lang, self.clock = prev_reply, lang, clock
        self.hold_s = cfg.hold_ms / 1000.0
        self.pieces = list(pieces or [])       # the user's unanswered words just before this turn (raw transcripts)
        self.piece_turns: list[str] = []
        # (fifth round) the pieces are read when this turn's words are known, not when the brain request went out (a
        # first piece whose transcript was not done then was lost); ``refresh`` -> ([(turn id, text)], a piece's
        # transcript still pending)
        self._refresh = refresh
        self.fresh_turn, self.fresh_word = fresh     # the pending request's last correction (Pending.fresh_*)
        self.fresh_used = False
        self.turn_text = ""                    # this turn's own words; ``text`` is what was resolved (maybe joined)
        self.text = ""
        self.action: str | None = None          # system | no | late | no_text | brain_tool | error
        self.pattern: str | None = None
        self.agree = False
        self.res: dict[str, Any] = {}
        self.judge_p: float | None = None
        self.judge_ms: float | None = None
        self.why = ""
        self.first: str | None = None
        self.t_start: float | None = None
        self.t_req: float | None = None
        self.decided_after_start_ms: float | None = None
        self.repair_ms: float | None = None
        self._cancel: Callable[[], Awaitable[None]] | None = None
        self._task: asyncio.Task[None] | None = None
        self._watch: asyncio.Task[None] | None = None
        self._ready = asyncio.Event()
        self._decided = asyncio.Event()
        self.verdict: bool | None = None
        self.held_ms: float | None = None

    # -------------------------------------------------------------- inputs
    def start(self, text: str) -> None:
        if self._task is not None or self.action is not None:
            return
        self.text = self.turn_text = (text or "").strip()
        if not self.text:
            self._decide("no_text")
            return
        waiting = self._read_pieces()
        if self.pieces:
            self.text = join_pieces(self.pieces, self.turn_text)
        self.t_start = self.clock()
        if not waiting and not could_be_correction(self.text, self.pending.text):
            # no explicit form, not short, nothing in common with the request: decided now (no worker call, no hold)
            self.why = "prefiltered"
            self._decide("prefiltered")
            return
        self._task = asyncio.create_task(self._run())
        self._watch_if_ready()

    def _read_pieces(self) -> bool:
        """Read the pieces (``refresh``); True while a piece's transcript is still pending. A turn that is a whole
        correction by itself takes no pieces."""
        if self._refresh is None:
            return False
        items, waiting = self._refresh()
        if complete_correction(self.turn_text):
            items, waiting = [], False
        self.piece_turns = [t for t, _ in items]
        self.pieces = [x for _, x in items]
        return waiting

    def _fresh(self, joined: bool) -> list[str] | None:
        """The word the first piece of this very utterance put into the request, when the words are read joined."""
        if joined and self.fresh_word and self.fresh_turn and self.fresh_turn in self.piece_turns:
            self.fresh_used = True
            return [self.fresh_word]
        return None

    async def _call(self, text: str, ask: dict | None, joined: bool) -> dict:
        fresh = self._fresh(joined)
        kw: dict[str, Any] = {"request": self.pending.text, "text": text, "lang": self.lang, "ask": ask,
                              "pending": self.pending}
        if fresh:
            kw["fresh"] = fresh
        return await self.call_repair(**kw)

    async def _run(self) -> None:
        try:
            from alicization.earfix.reading import detect_lang
            gap = False
            if self._refresh is not None:
                # a piece cut off by a pause whose transcript is not done yet: wait for it (within the hold)
                deadline = (self.t_start or self.clock()) + max(0.0, self.hold_s - 0.08)
                gap = self._read_pieces()
                while gap and self.clock() < deadline:
                    await asyncio.sleep(0.02)
                    gap = self._read_pieces()
                self.text = join_pieces(self.pieces, self.turn_text) if self.pieces else self.turn_text
            lang = detect_lang(self.text)
            self.lang = lang if lang in ("ja", "zh") else self.pending.lang
            t = self.clock()
            ask = self.pending.ask[0] if self.pending.ask else None
            if gap:
                # (fifth round) part of the utterance is still not transcribed: half of it is never resolved on its own
                # (「不是山峰的山」 missing, 「高山的山」 would make it 小山) - the turn is left alone
                self.res = {"ok": False, "veto": "pending_piece", "reason": "a piece of the utterance is not transcribed"}
            else:
                self.res = await self._call(self.text, ask, joined=self.text != self.turn_text)
            settled = bool(self.res.get("ok") or self.res.get("confirm") or self.res.get("ask"))
            # a candidate the one check voided (or vetoed) is a decision about the whole utterance: this turn's words
            # are not tried again without the pieces that made it so
            voided = bool(self.res.get("veto")) or any(c.get("voided") for c in self.res.get("checks") or [])
            if self.text != self.turn_text and not settled and not voided:
                # the joined words settle nothing: this turn's words by themselves
                r2 = await self._call(self.turn_text, ask, joined=False)
                if r2.get("ok") or r2.get("confirm") or r2.get("ask") or not D.explicit(self.text, self.lang):
                    self.res, self.text = r2, self.turn_text
            self.pattern = D.explicit(self.text, self.lang)
            form = self.pattern
            if self.pattern and self.res.get("choice") is None and not fast_path(self.res, self.prev_reply,
                                                                                         self.pending.text):
                # (5d / r6) not the whole utterance one correction form (a translation request, a quote, 「…更好玩」,
                # words around it, an unmarked 「W的C」 not right after her question): it does not count by itself -
                # the judge decides, shown what taking the turn would do
                self.pattern = None
            if self.res.get("needs_judge"):
                # (fifth round, invariant 4) a 「W的C」 / 「WのC」 without a marker whose result is no real entry: not a
                # form that counts by itself - the judge decides, as for a name said alone
                self.pattern = None
            self.agree = D.agreement(self.text)
            self.repair_ms = round((self.clock() - t) * 1000, 1)
            resolved = bool(self.res.get("ok"))
            if self.res.get("choice") is not None:
                self.pattern = self.pattern or "ask_answer"
            judge_on = bool(self.cfg.judge.get("enabled")) and self.judge is not None
            # (fifth round) without a form that counts by itself, any candidate - a rewrite, a confirmation, an ask
            # (two real names: 「武藏小杉」 said alone for 武藏小山) - is the judge's to take
            cand = resolved or bool(self.res.get("ask")) or (bool(self.res.get("confirm"))
                                                             and confirm_like(self.text, self.agree))
            if D.needs_judge(pattern=self.pattern, resolved=cand, agree=self.agree, judge_on=judge_on):
                cand_txt = D.describe_candidate(self.res) if self.cfg.judge.get("prompt", "candidate") == "candidate" \
                    else None
                jr = await self.judge.p_yes(self.pending.text, self.prev_reply, self.text, cand_txt)
                self.judge_p, self.judge_ms = jr.p_yes, round(jr.ms, 1)
                if jr.error:
                    self.res.setdefault("judge_error", jr.error)
            esc = bool(self.cfg.escalate.get("enabled"))
            unsettled = not (resolved or self.res.get("confirm")
                             or (self.res.get("ask") and (self.res["ask"].get("options") or [])))
            if (esc and judge_on and form and not self.pattern and unsettled and not self.agree
                    and self.judge_p is None              # (the judge already said no to this turn's candidate)
                    and not self.res.get("veto") and self.cfg.judge.get("prompt", "candidate") == "candidate"):
                # (r6) a correction form that is not the fast path and that the parser could not resolve: the upgrade
                # tier takes it only when the judge says the user is correcting the request
                jr = await self.judge.p_yes(self.pending.text, self.prev_reply, self.text, D.ESCALATE_CANDIDATE)
                self.judge_p, self.judge_ms = jr.p_yes, round(jr.ms, 1)
                if jr.error:
                    self.res.setdefault("judge_error", jr.error)
                if jr.p_yes is not None and jr.p_yes >= float(self.cfg.judge.get("threshold", 0.5)):
                    self.pattern = form
            is_corr, self.why = D.decide(pattern=self.pattern, resolved=cand, judge_p=self.judge_p,
                                         threshold=float(self.cfg.judge.get("threshold", 0.5)), judge_on=judge_on,
                                         agree=self.agree)
            # a confirmation (「不是高伟山，是高伟山」 for 高尾山) or an "ask which one" is taken over too: the words must
            # not reach the brain as they are (「我是，尾巴的尾」 was answered as a self-introduction)
            confirm, ask2 = bool(self.res.get("confirm")), bool(self.res.get("ask"))
            # "which character?" with nothing to offer (no_candidate): pass = no question, an unresolved correction
            # (the upgrade tier takes it when it is on and not kept away; else the brain answers the turn as it is)
            no_cand = ask2 and not (self.res["ask"].get("options") or [])
            if no_cand and self.cfg.no_candidate == "pass":
                ask2 = False
            if no_cand and not self.cfg.escalate.get("no_candidate", True):
                esc = False
            settled = ask2 or (confirm and confirm_like(self.text, self.agree))
            # (the upgrade tier is for a correction that settled nothing: never for a confirmation or an "ask")
            self.verdict = is_corr and (resolved or settled or (esc and bool(self.pattern) and not confirm and not ask2))
            if self.res.get("veto"):
                # (fifth round, invariant 1) the user only said words the request has: no rewrite, no takeover
                self.verdict, self.why = False, "veto:" + str(self.res["veto"])
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            self.res = {"error": f"{type(e).__name__}: {e}"[:160]}
            self.verdict = None
        finally:
            self._ready.set()

    def arm(self, cancel: Callable[[], Awaitable[None]]) -> None:
        self.t_req = self.clock()
        self._cancel = cancel
        self._watch_if_ready()

    def _watch_if_ready(self) -> None:
        if self._watch is None and self.action is None and self._task is not None and self._cancel is not None:
            self._watch = asyncio.create_task(self._watcher(self._cancel))

    async def _watcher(self, cancel: Callable[[], Awaitable[None]]) -> None:
        assert self.t_start is not None
        left = self.hold_s - (self.clock() - self.t_start)
        try:
            await asyncio.wait_for(self._ready.wait(), max(0.0, left))
        except asyncio.TimeoutError:
            self._decide("late")
            return
        if self.action is not None:
            return
        if self.verdict is None:
            self._decide("error")
        elif not self.verdict:
            self._decide("no")
        else:
            self._decide("system")
            await cancel()

    def on_tool_call(self, name: str | None) -> None:
        # unlike the triage, a tool call of the brain does not void a correction: a lookup with the misheard words
        # is exactly what the correction must replace. The call is not run (final() says system).
        if self.first is None:
            self.first = "tool"

    def _decide(self, action: str) -> None:
        if self.action is None:
            self.action = action
            if self.t_start is not None:
                self.decided_after_start_ms = round((self.clock() - self.t_start) * 1000, 1)
            self._decided.set()

    @property
    def dropping(self) -> bool:
        return self.action == "system"

    async def admit(self) -> bool:
        if self.first is None:
            self.first = "text"
        if self.action is None and self._task is None:
            self._decide("no_text")
        if self.action is None:
            t = self.clock()
            await self._decided.wait()
            self.held_ms = round((self.clock() - t) * 1000, 1)     # the brain's first clause waited this long
        return self.action != "system"

    async def final(self) -> bool:
        if self.action is None and self._task is None:
            self._decide("no_text")
        await self._decided.wait()
        return self.action == "system"

    def close(self, log: Callable[[dict[str, Any]], None]) -> None:
        if self._watch is not None and not self._watch.done():
            self._watch.cancel()
        if self._task is not None and not self._task.done():
            self._task.cancel()
        log(self.record())

    def record(self) -> dict[str, Any]:
        r = self.res or {}
        return {"action": self.action or "cancelled", "why": self.why, "pattern": self.pattern, "agree": self.agree,
                "resolved": bool(r.get("ok")), "how": r.get("how"), "unique": r.get("unique"),
                "old": r.get("old"), "new": r.get("new"), "fixed": r.get("fixed"), "reason": r.get("reason"),
                "choice": r.get("choice"), "confirm": r.get("confirm") or None,
                "ask": bool(r.get("ask")), "judge_p": self.judge_p, "judge_ms": self.judge_ms,
                "repair_ms": self.repair_ms, "worker_ms": r.get("ms"), "error": r.get("error"),
                "decided_after_start_ms": self.decided_after_start_ms, "first": self.first, "held_ms": self.held_ms,
                "words_after_request_ms": None if self.t_start is None or self.t_req is None
                else round((self.t_start - self.t_req) * 1000, 1),
                "pending_turn": self.pending.turn_id, "pending_text": self.pending.text, "text": self.text,
                "veto": r.get("veto") or None, "needs_judge": bool(r.get("needs_judge")),
                **({"turn_text": self.turn_text, "pieces": self.pieces, "piece_turns": self.piece_turns,
                    "fresh": self.fresh_used} if self.pieces else {})}
