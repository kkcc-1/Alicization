"""Controller side of controller.repair (internal architecture): corrections of a misheard word.

Kept out of controller.py as the other hooks are: every call site is guarded by ``self._repair is not None``, which
is only set when ``controller.repair.enabled`` is true and the cascade brain has the earfix worker and the harness
(the redo is a harness continuation). With the block absent nothing here runs.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from alicization.core.session import HistoryItem, ResponseRecord

if TYPE_CHECKING:
    from alicization.harness.runtime import Continuation

log = logging.getLogger("controller.repair")

_REQUEST_RX = None


def _looks_like_request(text: str) -> bool:
    global _REQUEST_RX
    if _REQUEST_RX is None:
        import re
        _REQUEST_RX = re.compile(r"[？?]|吗|呢|帮我|查|搜|找|几|什么|怎么|哪|多少|告诉|提醒|教えて|調べ|探し|何|いつ|どこ|"
                                 r"どう|ください|して|お願い")
    return bool(_REQUEST_RX.search(text or ""))


@dataclass
class RepairState:
    cfg: Any
    store: Any
    judge: Any = None
    redo: dict[str, Any] = field(default_factory=dict)     # response_id -> {old, new, fixed, lang, gate}


class RepairHooks:
    _repair: RepairState | None = None
    _repair_last_gate: Any = None

    # ------------------------------------------------------------------ setup
    def _repair_init(self) -> None:
        self._repair = None
        m = getattr(self.cfg, "repair", None) or {}
        if not m.get("enabled"):
            return
        from alicization.repair.config import RepairConfig
        from alicization.repair.pending import PendingStore
        cfg = RepairConfig.from_mapping(m)
        if self.harness is None or self.earfix_link is None:
            log.warning("controller.repair needs the harness and controller.earfix: off")
            return
        judge = None
        if cfg.judge.get("enabled"):
            from alicization.repair.detect import Judge
            judge = Judge(cfg.judge["endpoint"], float(cfg.judge.get("timeout_ms", 600)))
        self._repair = RepairState(cfg=cfg, store=PendingStore(cfg.pending_ttl_s, cfg.pending_max_turns,
                                                                clock=self.clock), judge=judge)
        self.harness.dedupe_note_neutral = bool(cfg.neutral_dedupe_note)

    async def _repair_close_session(self) -> None:
        if self._repair is not None and self._repair.judge is not None:
            await self._repair.judge.close()

    # ------------------------------------------------------------------ the gate of one user turn
    def _repair_gate(self, resp: ResponseRecord, cont: Continuation | None) -> Any:
        st = self._repair
        if (st is None or cont is not None or resp.kind != "user" or resp.ab is not None or resp.harness is None
                or resp.harness.get("repair_used") or not self._reply_transcripts):
            return None
        p = st.store.get()
        if p is None or p.turn_id == resp.turn_id:
            return None
        resp.harness["repair_used"] = True
        from alicization.repair.gate import RepairGate
        prev = next((h.text for h in reversed(self.session.history) if h.role == "assistant" and h.text), "")
        # (fifth round) the pieces are read when this turn's words are known and bound to their turns; whether the
        # first piece's word is "fresh" is decided by the gate (not when this turn is itself a whole correction)
        tid, ptid = resp.turn_id, p.turn_id
        return RepairGate(st.cfg, p, call_repair=self._repair_call, judge=st.judge, prev_reply=prev, lang=p.lang,
                          clock=self.clock, refresh=lambda: self._repair_pieces_state(tid, ptid),
                          fresh=(p.fresh_turn, p.fresh_word))

    def _repair_pieces(self, turn_id: str, pending_turn: str, max_chars: int = 12) -> list[tuple[str, str]]:
        """The user's short unanswered words at the end of the history, before this turn: a correction cut in two by a
        pause (「不是小山。」 / 「是小山。」: the reply to the first piece was dropped before it sounded, so both are user
        items in a row). (turn id, raw transcript), oldest first; at most four; never the pending request itself."""
        return self._repair_pieces_state(turn_id, pending_turn, max_chars)[0]

    def _repair_pieces_state(self, turn_id: str, pending_turn: str,
                             max_chars: int = 12) -> tuple[list[tuple[str, str]], bool]:
        """(the pieces, a piece right before them still has its transcript pending)."""
        import re
        from alicization.core.session import TYPED_ROLES
        out: list[tuple[str, str]] = []
        waiting = False
        for h in reversed(self.session.history):
            if h.turn_id == turn_id or h.role in TYPED_ROLES:
                continue
            if h.role == "user" and h.status == "pending" and h.turn_id != pending_turn:
                # words of this utterance not transcribed yet (anywhere in the run, not only the last piece: 「不是山峰
                # 的山」 pending, 「是」 done, then 「高山的山」): wait for them rather than read around the gap
                waiting = True
                continue
            if h.role != "user" or h.status != "done" or not h.text or h.turn_id == pending_turn:
                break
            if len(re.sub(r"[\s、。，,．.！!？?…「」『』]", "", h.text)) > max_chars:
                break
            if re.fullmatch(r"[\s、。，,．.！!？?…]*(?:嗯+|哦+|唔+|うん|ええ)[\s、。，,．.！!？?…]*", h.text):
                continue            # (5d) a bare backchannel between the pieces does not count toward the four
            out.insert(0, (h.turn_id, h.text))
            if len(out) >= 4:
                break               # (5c: all pieces of one correction - 「不是山峰的山」/「嗯」/「是」/「高山的山」 - not two)
        return out, waiting

    async def _repair_call(self, *, request: str, text: str, lang: str, ask: dict | None = None,
                           fresh: list[str] | None = None, pending: Any = None) -> dict[str, Any]:
        fields: dict[str, Any] = {"request": request, "text": text, "lang": lang, "session": self.session.session_id}
        persona = self.persona_id or self.earfix_link.cfg.persona
        if persona:
            fields["persona"] = persona
        user = self._earfix_user()
        if user:
            fields["user"] = user
        if ask:
            fields["ask"] = ask
        # the gate's own pending request (never store.cur, which a reply settling meanwhile may have replaced)
        p = pending if pending is not None else self._repair.store.get()
        if p is not None and p.settled:
            fields["settled"] = list(p.settled)     # words the user corrected to / confirmed: not flipped back
        if fresh:
            fields["fresh"] = list(fresh)
        r = await self.earfix_link.client().call("repair", self._repair.cfg.repair_timeout_ms / 1000.0, **fields)
        return r

    def _repair_close(self, resp: ResponseRecord, gate: Any) -> None:
        rid, tid = resp.response_id, resp.turn_id
        gate.close(lambda rec: self.session.log("repair.gate", response_id=rid, turn_id=tid, **rec))

    # ------------------------------------------------------------------ the re-issued turn
    async def _repair_redo(self, resp: ResponseRecord, epoch: int, gate: Any, fresh: bool = False) -> Continuation | None:
        """The continuation that replaces the dropped brain request: the corrected request as text, all tools, the
        lookup not de-duplicated. With escalate on and no resolution: DeepSeek first; nothing usable -> the user's
        words with the pending request next to them (the brain decides)."""
        from alicization.harness.runtime import Continuation
        from alicization.repair import redo as RD
        st = self._repair
        # controller.resume: a held reply (said with the misheard word) and this turn's T1 still deciding: wait for
        # the decision first - a turn T1 swallows as a backchannel (she speaks on) is dropped and never re-issues
        t1 = getattr(self, "_t1", None)
        if (t1 is not None and getattr(self, "_held", None) is not None and not t1["decided"].is_set()
                and resp.turn_id in (t1["prev"] + [t1["turn_id"]])):
            try:
                await asyncio.wait_for(t1["decided"].wait(), self._resume.decide_wait_ms / 1000.0 + 1.0)
            except asyncio.TimeoutError:
                pass
            if self.session.epoch != epoch:
                return None
        if self._repair_stale(resp, gate, "before", epoch):
            return None
        if getattr(self, "_held", None) is not None:
            self._discard_held("repair_redo")    # the held reply used the misheard word: never resumed after a redo
        info = st.redo.get(resp.response_id)
        if info is None:
            r = dict(gate.res or {})
            lang = gate.lang
            # "which character?" with nothing to offer (no_candidate): the upgrade tier first when it is on; then
            # pass (the request and the user's words, as for any correction the tier could not resolve; with the
            # tier off the gate never takes such a turn over), brain (told what is being corrected) or ask
            no_cand = bool(r.get("ask")) and not (r["ask"].get("options") or [])
            if (st.cfg.escalate.get("enabled") and not r.get("ok") and not r.get("confirm")
                    and (not r.get("ask") or (no_cand and st.cfg.escalate.get("no_candidate", True)))):
                from alicization.repair.escalate import escalate
                from alicization.repair.hint import brings_negated
                await self._emit("repair.escalate", response_id=resp.response_id)
                e = await escalate(gate.pending.text, gate.text, st.cfg.escalate)
                if e.get("ok"):
                    e = await self._repair_verify(gate, e, lang)
                self.session.log("repair.escalate", response_id=resp.response_id, turn_id=resp.turn_id,
                                 **{k: v for k, v in e.items() if k != "usage"})
                if e.get("ok"):
                    r = {**{k: v for k, v in r.items() if k != "ask"}, **e}
                    no_cand = False
                elif e.get("ask"):
                    # the check found two real names of one sound in the tier's answer: ask which
                    r = {**{k: v for k, v in r.items() if k not in ("ask", "ok")}, "ask": e["ask"]}
                    no_cand = False
            if self.session.epoch != epoch or self._repair_stale(resp, gate, "after_escalate", epoch):
                return None
            ask_only = False
            if (r.get("ok") and st.cfg.announce_family and r.get("how") == "family"
                    and not (r.get("hint") or {}).get("describe")):
                # (5d) announce_family on, and no way to tell the two writings apart by voice (中田 / 中畑): ask which
                # instead of swapping silently
                old_w, new_w = r.get("old") or "", r.get("new") or ""
                r = {k: v for k, v in r.items() if k not in ("ok", "fixed")}
                r["ask"] = {"heard": old_w, "options": [{"write": new_w, "char": "", "describe": ""},
                                                        {"write": old_w, "char": "", "describe": ""}]}
            if r.get("ok"):
                note = RD.REDO_NOTE[RD._lang(lang)]
                desc = (r.get("hint") or {}).get("describe") if r.get("how") == "family" else ""
                if st.cfg.announce_family and desc:
                    note = RD.announce_note(lang, r.get("new") or "", desc)     # (5c) say which writing it now is
                user = RD.redo_text(lang, r.get("old") or "", r.get("new") or "", r["fixed"]) + "\n" + note
                hist = RD.history_text(lang, r.get("old") or "", r.get("new") or "", r["fixed"])
            elif r.get("confirm"):
                # the request already says it: nothing is changed; the brain is told so and carries on
                user = RD.confirm_text(lang, r["confirm"], gate.pending.text)
                hist = RD.history_confirm_text(lang, r["confirm"])
                st.store.touch(settled=r["confirm"], expect=gate.pending)
                gate.pending.ask = []                      # (an answer to "which one?" that named the request's word)
            elif no_cand and st.cfg.no_candidate == "brain":
                user = RD.guess_text(lang, r["ask"].get("heard") or "", gate.text, gate.pending.text)
                hist = ""
                st.store.touch(expect=gate.pending)
            elif r.get("ask") and not (no_cand and st.cfg.no_candidate == "pass"):
                user = RD.ask_text(lang, r["ask"], gate.text)
                hist = ""                                  # later turns read the turn as it was heard
                ask_only = True
                if r["ask"].get("options"):
                    gate.pending.ask = [r["ask"]]          # the answer is matched against these options
                st.store.touch(expect=gate.pending)
            else:
                user = RD.unparsed_text(lang, gate.pending.text, gate.text)
                hist = None
            info = st.redo[resp.response_id] = {"res": r, "lang": lang, "user": user, "hist": hist,
                                                "prev": gate.prev_reply, "retried": False, "ask_only": ask_only}
            if r.get("ok"):
                st.store.corrected(r.get("old") or "", r.get("new") or "", r["fixed"], turn_id=resp.turn_id,
                                   expect=gate.pending)
                self._repair_learn(r, lang)
            if hist is not None:
                for h in self.session.history:
                    if h.role == "user" and h.turn_id == resp.turn_id:
                        # later turns read the corrected request / the confirmation; for an "ask" the turn as heard
                        # (never the find-back layer's rewrite of a correcting turn: 「是小山。」 became 「西小山。」)
                        h.model_text = hist or None
            await self._emit("repair.redo", response_id=resp.response_id, turn_id=resp.turn_id,
                             old=r.get("old"), new=r.get("new"), fixed=r.get("fixed"), how=r.get("how"),
                             resolved=bool(r.get("ok")), confirm=r.get("confirm") or None, ask=bool(r.get("ask")))
            self.session.log("repair.redo", response_id=resp.response_id, turn_id=resp.turn_id, old=r.get("old"),
                             new=r.get("new"), fixed=r.get("fixed"), how=r.get("how"), user=user)
        user = info["user"] + ("\n" + RD.FRESH_NOTE[RD._lang(info["lang"])] if fresh else "")
        hs = resp.harness
        hs["repair_user"] = user
        hs["repair"] = True
        reason = bool(hs.get("reason"))
        tools = self.harness.tool_schemas(reason=reason)
        if not hs.get("office", True):
            tools = [t for t in tools if t["function"]["name"] not in self._office_names()]
        if info.get("ask_only"):
            # "which one?" is a question and nothing else: with the tools at hand the model looked one of them up
            # instead (real voice, 2026-11-16: 2 of 4 asks)
            tools = []
        self.gen_state = "streaming_text"
        return Continuation(items=hs["base_items"] + [{"type": "user", "text": user}], tools=tools or None, round=0,
                            kind="repair")

    def _repair_stale(self, resp: ResponseRecord, gate: Any, where: str, epoch: int | None = None) -> bool:
        """(5b) The gate's pending request is no longer the current one (another reply recorded a newer request while
        this correction was being decided): nothing of this correction happens - no redo, no history rewrite, no
        learnt word, no pending update. Logged as ``repair.stale``."""
        st = self._repair
        if st.store.cur is gate.pending:
            return False
        self.session.log("repair.stale", response_id=resp.response_id, turn_id=resp.turn_id, where=where,
                         pending_turn=gate.pending.turn_id,
                         current_turn=st.store.cur.turn_id if st.store.cur is not None else None)
        st.redo.pop(resp.response_id, None)
        if epoch is None or self.session.epoch == epoch:
            self.gen_state = "idle"      # this turn ends here (its brain request was already dropped by the gate)
        return True

    async def _repair_verify(self, gate: Any, e: dict[str, Any], lang: str) -> dict[str, Any]:
        """The upgrade tier's answer through the one check (the worker's ``repair_verify``: repair/policy.py). The
        worker unreachable or failing: no answer - never an unchecked rewrite."""
        p = gate.pending
        fields: dict[str, Any] = {"request": p.text, "text": gate.text, "lang": lang, "fixed": e.get("fixed") or "",
                                  "old": e.get("old") or "", "new": e.get("new") or "", "how": "escalate",
                                  "session": self.session.session_id}
        persona = self.persona_id or self.earfix_link.cfg.persona
        if persona:
            fields["persona"] = persona
        user = self._earfix_user()
        if user:
            fields["user"] = user
        if p.settled:
            fields["settled"] = list(p.settled)
        try:
            v = await self.earfix_link.client().call("repair_verify", self._repair.cfg.repair_timeout_ms / 1000.0,
                                                     **fields)
        except Exception as x:  # noqa: BLE001
            v = {"error": f"{type(x).__name__}: {x}"[:120]}
        if v.get("error") or "ok" not in v:
            # the check cannot run: the answer is not taken (the turn goes on as an unresolved correction: the
            # request and the user's words) - nothing unchecked is committed or learnt
            return {**e, "ok": False, "reason": "the check is unavailable: " + str(v.get("error") or "no answer"),
                    "verify": "unavailable"}
        if v.get("ok"):
            return {**e, "fixed": v["fixed"], "old": v.get("old") or e.get("old"), "new": v.get("new") or e.get("new"),
                    "how": v.get("how") or e.get("how"), "hint": v.get("hint") or {}, "verify": "ok"}
        out = {**e, "ok": False, "reason": v.get("reason") or "voided by the check", "verify": "voided"}
        if v.get("ask"):
            out["ask"] = v["ask"]
        return out

    def _repair_learn(self, r: dict[str, Any], lang: str) -> None:
        if not self._repair.cfg.learn or not r.get("new"):
            return
        fields: dict[str, Any] = {"surface": r["new"], "lang": lang, "session": self.session.session_id,
                                  "old": r.get("old") or ""}       # (a learnt word the user now rejects is dropped)
        user = self._earfix_user()
        if user:
            fields["user"] = user
        client = self.earfix_link.client()

        async def run() -> None:
            x = await client.call("learn_correction", 2.0, **fields)
            if x.get("error"):
                log.info("repair learn_correction: %s", x["error"])

        try:
            t = asyncio.get_running_loop().create_task(run())
            self.earfix_link._tasks.add(t)
            t.add_done_callback(self.earfix_link._tasks.discard)
        except RuntimeError:
            pass

    def _repair_copied(self, resp: ResponseRecord, text: str) -> str | None:
        """copy_check: the redo's first clause copies her previous reply's opening (or only acknowledges the
        character): generate once more. None = fine."""
        st = self._repair
        info = st.redo.get(resp.response_id) if st is not None else None
        if info is None or info["retried"] or not st.cfg.copy_check:
            return None
        from alicization.repair.redo import copied_opening
        why = copied_opening(info["prev"], text)
        if why:
            info["retried"] = True
        return why

    # ------------------------------------------------------------------ pending requests
    def _repair_settle(self, r: ResponseRecord, text: str) -> None:
        """A reply to a real user turn settled: record / age the pending request."""
        st = self._repair
        if st is None or not text:
            return
        hs = r.harness or {}
        if hs.get("repair"):
            return                                   # a correction: the pending request was updated at the redo
        from alicization.repair.detect import explicit
        if explicit(text, None):
            return                                   # a correction that was not re-issued: the request stays pending
        tools: list[str] = []
        queries: list[str] = []
        for _, it in r.extra_items:
            if it.role == "tool_call" and it.data:
                name = str(it.data.get("name") or "")
                tools.append(name)
                args = it.data.get("arguments") or {}
                if isinstance(args, str):
                    import json
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {}
                if isinstance(args, dict) and args.get("query"):
                    queries.append(str(args["query"]))
        from alicization.repair.pending import LOOKUP_TOOLS
        from alicization.earfix.reading import detect_lang
        u = next((x for x in self.session.history if x.role == "user" and x.turn_id == r.turn_id), None)
        model_text = u.text_for_model if u is not None else text
        amb = hs.get("repair_ambiguous") or []
        if (set(tools) & LOOKUP_TOOLS) or amb or (len(text) >= 6 and _looks_like_request(text)):
            lang = detect_lang(text)
            st.store.record(turn_id=r.turn_id, raw=text, text=model_text, lang=lang if lang in ("ja", "zh") else "ja",
                            tools=tools, queries=queries, ask=amb)
            self.session.log("repair.pending", turn_id=r.turn_id, tools=tools, queries=queries, ask=bool(amb))
        else:
            st.store.note_turn(r.turn_id)
