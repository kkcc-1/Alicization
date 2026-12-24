"""Content over her reply (controller.overlap2, internal architecture). Mixed into DuplexController; every method is
inert while ``self._ovl2`` is None (config off): the controller then behaves exactly as before.

What changes when on:

1. A user utterance absorbed while she speaks (overlap verdict backchannel / ignore, ``turn.backchannel`` at its
   turn_end) is no longer dropped: its whole audio is transcribed once more and the second look
   (turn/second_look.py) says backchannel / content_keep / yield. yield -> she stops (if still speaking) and the
   utterance becomes a turn; content_keep -> she talks on, the utterance goes into the history as a remark made while
   she was speaking (written before the next turn); backchannel -> as before.
2. An absorbed piece (or a turn swallowed by the resume side's T1) that the user's next turn follows within
   ``merge_gap_s`` is joined to that turn: its audio goes in front of the turn's audio («我是 /(2.4 s)/ 杉树的杉»).
3. One- or two-character transcripts use the session's language prior in the overlap judge
   (OverlapJudge.session_language), not always Japanese.
4. A backchannel / ignore verdict on a transcript that is not a closed-class backchannel (second_look.
   in_backchannel_class) stops her at once, holding the reply (controller.resume): ``prestop``. When the turn closes the
   second look on the full transcript decides: yield -> respond, else resume (the resume side speaks on).
5. The second look also runs alongside the classifier's backchannel / ignore verdicts (languages without pre-stop):
   it can only upgrade (yield -> interrupt); a late verdict acts at the next point it is still relevant.
At T1 (the resume side's decision on a held reply) ``_ovl2_t1`` applies the second look: authoritative for holds made
by pre-stop / the second look; for holds made by the classifier only resume -> respond (``t1_downgrade`` = both ways).

The classifier's own interrupt path is untouched (no extra wait before an interrupt it decides).
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np

from alicization.asr.prior import session_prior, text_language
from alicization.core.session import UPLINK_RATE, HistoryItem
from alicization.turn import second_look as sl
from alicization.turn.overlap import OVERLAP_STRIP_RE

log = logging.getLogger("controller.overlap2")

NOTE_PREFIX = {
    "zh": "（你说话时我插了一句）",
    "ja": "（あなたが話している途中で、こう挟みました）",
    "en": "(Interjected while you were speaking) ",
}


@dataclass
class Overlap2Config:
    enabled: bool = False
    second_look: dict[str, Any] = field(default_factory=dict)   # turn/second_look.SecondLookConfig
    # 1: an absorbed utterance is transcribed whole and looked at again
    look_on_absorb: bool = True
    absorb_transcript_timeout_ms: float = 1500.0
    keep_to_history: bool = True           # content_keep -> a user-side remark in the history
    # 2: join an absorbed / swallowed piece to the next turn that starts at most this long after it (0 = off)
    merge_gap_s: float = 3.0
    merge_silence_s: float = 0.3           # silence put between the joined pieces
    # 3: short transcripts use the session's language prior
    short_by_session: bool = True
    # 4: pre-stop for a non-closed-class backchannel / ignore verdict, per judged language ([] = off)
    prestop_langs: list[str] = field(default_factory=list)
    prestop_min_voiced_ms: float = 300.0   # at least this much voiced speech in the overlap episode
    prestop_look: bool = False             # pre-stop only when the second look on the short transcript is not backchannel
    # 5: second look alongside a backchannel / ignore verdict (languages without pre-stop); upgrade only
    look_on_decision: bool = True
    # the decision-time look judges a short transcript (0.7-1.5 s): its yield threshold (None = second_look.yield_p)
    decision_yield_p: float | None = 0.9
    # ... and its shortest transcript (normalised characters) unless she has just asked a question
    decision_min_chars: int = 2
    # T1 on a held reply
    t1_upgrade: bool = True                # classifier-made hold: resume -> respond when the look says yield
    t1_downgrade: bool = False             # ... and respond -> resume on backchannel / content_keep
    look_timeout_ms: float = 700.0         # T1 waits at most this long for the look; then the old rule's verdict
    note_prefix: dict[str, str] = field(default_factory=dict)
    # echo filter: a short phrase (at most this many characters) that repeats part of the last question she asked
    # offering a choice (「…武藏小山，还是武藏小杉，也就是杉木的杉呢？」 -> 「杉树的杉。」) is the user's pick, not her voice
    # coming back (0 = off)
    answer_echo_max_chars: int = 0
    # a plain "yes" (「对的」「是的，没错」「うん」, second_look.is_affirmative) when the reply she is saying / just said asked a
    # yes / no question that ended at most confirm_tail_chars before what she has played: the answer, so "yield" (a turn
    # for the brain) instead of a closed-class backchannel (2026-11-19: 「你是想说美国长滩吗？」-「对的」 was swallowed).
    # False = as before
    confirm_after_question: bool = False
    confirm_tail_chars: int = 30

    @classmethod
    def from_mapping(cls, m: dict[str, Any] | None) -> "Overlap2Config":
        m = dict(m or {})
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(m) - known)
        if unknown:
            raise ValueError(f"controller.overlap2: unknown keys {unknown}")
        return cls(**m)


class Overlap2Hooks:
    _ovl2: Overlap2Config | None = None

    # ------------------------------------------------------------------ setup
    def _ovl2_init(self) -> None:
        raw = getattr(self.cfg, "overlap2", None) or {}
        self._ovl2 = None
        if not raw.get("enabled"):
            return
        self._ovl2 = Overlap2Config.from_mapping(raw)
        self._ovl2_look = sl.SecondLook(sl.SecondLookConfig.from_mapping(self._ovl2.second_look))
        self._ovl2_frags: list[dict[str, Any]] = []
        self._ovl2_notes: list[dict[str, Any]] = []
        self._ovl2_turn_pos: dict[str, tuple[int | None, int]] = {}
        self._ovl2_t1_label: dict[str, str] = {}
        self._ovl2_dec: dict[str, Any] | None = None     # in-flight look of item 5
        self._ovl2_tasks: set[asyncio.Task] = set()
        if self._ovl2.short_by_session and self._judge is not None:
            self._judge.session_language = self._ovl2_session_lang

    def _ovl2_spawn(self, coro: Any) -> asyncio.Task:
        t = asyncio.create_task(coro)
        self._ovl2_tasks.add(t)
        t.add_done_callback(self._ovl2_tasks.discard)
        return t

    async def _ovl2_close(self) -> None:
        if self._ovl2 is None:
            return
        for t in list(self._ovl2_tasks):
            t.cancel()
        await self._ovl2_look.aclose()

    def _ovl2_session_lang(self) -> str | None:
        c = self.cfg
        return session_prior(self._user_langs, long_s=c.asr_short_prior_long_s, long_chars=c.asr_short_prior_long_chars,
                             last=c.asr_short_prior_turns)

    def _ovl2_en(self) -> bool:
        """overlap_judge.latin_language: en is on: English verdicts keep their language in overlap2."""
        return bool(self._judge is not None and self._judge.latin_language == "en")

    def _ovl2_lang(self, text: str, judged: str | None = None) -> str:
        if judged in ("ja", "zh"):
            return judged
        if judged == "en" and self._ovl2_en():
            return "en"
        lang = text_language(text)
        if lang in ("ja", "zh") and len(OVERLAP_STRIP_RE.sub("", text or "")) > 2:
            return lang
        return self._ovl2_session_lang() or lang or "ja"

    # ------------------------------------------------------------------ context for the look
    def _ovl2_context(self) -> tuple[str, str, bool]:
        """(what she has said of the reply in question, what she was about to say, finished)."""
        h = getattr(self, "_held", None)
        resp = self.session.current_response
        if resp is not None and resp.clauses and resp.final_ack is None:
            # (response.done can be out while the page still plays it: closed, not settled)
            lim = max(resp.rendered_samples, 1)
            played = [c for c in resp.clauses if c.start_sample is not None and c.start_sample < lim]
            spoken = (resp.resume_prefix if resp.resume_merge else "") + "".join(c.text for c in played)
            rest = "".join(c.text for c in resp.clauses[len(played):])
            return spoken, rest, False
        if h is not None:
            texts = h["src"].texts
            cut = h["cut"] if h.get("cut") is not None else len(texts)
            spoken = h.get("prefix") or "".join(texts[:cut])
            return spoken, "".join(texts[cut:]), False
        last = next((x.text for x in reversed(self.session.history) if x.role == "assistant" and x.text), "")
        return last, "", True

    def _ovl2_user_prev(self) -> str:
        return next((x.text_for_model for x in reversed(self.session.history)
                     if x.role == "user" and x.text and x.status != "pending"), "")

    def _ovl2_input(self, text: str) -> sl.LookInput:
        spoken, rest, finished = self._ovl2_context()
        return sl.LookInput(text=text, spoken=spoken, rest=rest, user_prev=self._ovl2_user_prev(),
                            position=sl.position_of(spoken, rest, finished))

    async def _ovl2_judge(self, text: str, lang: str, where: str, **extra: Any) -> tuple[str | None, dict[str, Any]]:
        """Closed-class backchannel -> "backchannel" without asking the model; else the second look."""
        if self._ovl2.confirm_after_question and self._ovl2_confirms(text, where):
            label, info = "yield", {"confirm": True, "ms": 0.0}
        elif sl.in_backchannel_class(text, lang, en_class=self._ovl2_en()):
            label, info = "backchannel", {"closed_class": True, "ms": 0.0}
        else:
            it = self._ovl2_input(text)
            try:
                label, info = await self._ovl2_look.look(it)
            except Exception as e:  # noqa: BLE001 - no verdict: the classifier's / the old rule's stands
                label, info = None, {"error": f"{type(e).__name__}: {e}"[:200]}
            info["position"] = it.position
            if label is not None and where == "decision" and self._ovl2.decision_yield_p is not None and info.get("probs"):
                cfg = self._ovl2_look.cfg
                label = sl.label_of(info["probs"], sl.SecondLookConfig(yield_p=self._ovl2.decision_yield_p,
                                                                        keep_p=cfg.keep_p))
        await self._emit("overlap2.look", where=where, text=text, lang=lang, label=label, **info, **extra)
        return label, info

    def _ovl2_confirms(self, text: str, where: str = "") -> bool:
        """confirm_after_question: a plain "yes" right after her yes / no question (what she has played of the reply
        in question, or her last reply when it is over). At T1 the reply in question is the held one (the turn's own
        reply may already be streaming)."""
        if not sl.is_affirmative(text, "zh"):
            return False
        h = getattr(self, "_ovl2_t1_held", None) if where == "t1" else None
        if h is not None:
            texts = h["src"].texts
            cut = h["cut"] if h.get("cut") is not None else len(texts)
            # (the clause she was cut in counts: the question is often the clause being played)
            spoken = (h.get("prefix") or "".join(texts[:cut])) + (h.get("dup") or "")
        else:
            spoken, _rest, _finished = self._ovl2_context()
        return sl.asked_yes_no(spoken, self._ovl2.confirm_tail_chars)

    # ------------------------------------------------------------------ the echo filter and her question
    def _ovl2_answer_not_echo(self, text: str) -> bool:
        import re
        n = self._ovl2.answer_echo_max_chars
        norm = OVERLAP_STRIP_RE.sub("", text or "")
        if n <= 0 or not norm or len(norm) > n:
            return False
        ref = self._echo_reference().replace("\n", "")
        qs = [m for m in re.finditer(r"[^。！!？?]*[？?]", ref) if re.search(r"还是|哪|どちら|どっち|どれ|か、|それとも|or ", m.group(0))]
        if not qs:
            return False
        # the question and what came just before it (the options are often listed in the sentence before)
        q = OVERLAP_STRIP_RE.sub("", ref[max(0, qs[-1].end() - 100):qs[-1].end()])
        if len(norm) * 2 > len(q):
            return False
        hit = sum(1 for c in norm if c in q) / len(norm)
        if hit >= 0.5:
            self.session.log("overlap2.answer_not_echo", text=text, question=qs[-1].group(0)[-60:])
            return True
        return False

    # ------------------------------------------------------------------ 4 + 5: at a backchannel / ignore verdict
    async def _ovl2_on_decision(self, decision: str, text: str, info: dict[str, Any], onset_sample: int, epoch: int,
                                spoke_at: int, veto_task: Any, dur_s: float) -> bool:
        """After an overlap decision of backchannel / ignore (still playing). True when she was stopped here."""
        cfg = self._ovl2
        norm = OVERLAP_STRIP_RE.sub("", text or "")
        if not norm:
            return False
        if len(norm) < cfg.decision_min_chars and self._ovl2_input(text).position != "after_question":
            return False                     # one character (「我。」 for 「哇」): not without her question before it
        lang = self._ovl2_lang(text, info.get("lang"))
        if sl.in_backchannel_class(text, lang, en_class=self._ovl2_en()):
            return False
        ep = self._ovl_episode
        voiced_ms = (ep["speech_samples"] if ep is not None else dur_s * UPLINK_RATE) * 1000.0 / UPLINK_RATE
        if lang in cfg.prestop_langs and voiced_ms >= cfg.prestop_min_voiced_ms:
            if cfg.prestop_look:
                label, _ = await self._ovl2_judge(text, lang, "prestop_check", onset_sample=onset_sample)
                if label == "backchannel":
                    return False
                if self.session.epoch != epoch or self.play_state not in ("body", "draining"):
                    return True
            if veto_task is not None and await self._addr_t0_veto(veto_task, onset_sample, epoch):
                return True                      # addressee.t0_speaker_veto: clearly another voice
            self._last_overlap = ("prestop", text, self.clock())
            await self._emit("overlap2.prestop", text=text, lang=lang, voiced_ms=round(voiced_ms), decision=decision,
                             onset_sample=onset_sample)
            await self._interrupt(reason=f"prestop:{text}", onset_sample=spoke_at)
            return True
        if cfg.look_on_decision:
            d = self._ovl2_dec
            if d is not None and not d["task"].done():
                d["next"] = (text, lang)         # the newest transcript is looked at when this one is done
            else:
                d = {"onset": onset_sample, "epoch": epoch, "spoke_at": spoke_at, "next": None}
                d["task"] = self._ovl2_spawn(self._ovl2_decision_look(d, text, lang))
                self._ovl2_dec = d
        return False

    async def _ovl2_decision_look(self, d: dict[str, Any], text: str, lang: str) -> None:
        while True:
            label, _ = await self._ovl2_judge(text, lang, "decision", onset_sample=d["onset"])
            if label == "yield" and self.session.epoch == d["epoch"] and self.play_state in ("body", "draining"):
                ep = self._ovl_episode
                if ep is None or ep["onset"] <= d["onset"] or self._overlap_onset_sample is not None:
                    self._last_overlap = ("second_look", text, self.clock())
                    await self._interrupt(reason=f"second_look:{text}", onset_sample=d["spoke_at"])
                    return
            nxt, d["next"] = d["next"], None
            if nxt is None or self.session.epoch != d["epoch"]:
                return
            text, lang = nxt

    # ------------------------------------------------------------------ 1: an absorbed utterance
    def _ovl2_absorb(self, ev: Any, audio: np.ndarray, last: tuple[str, str, float] | None) -> None:
        """turn_end path absorbed an utterance as a backchannel / ignore: keep it and look at it again."""
        end = ev.at_sample - int((ev.silence_ms or 0.0) * UPLINK_RATE / 1000.0)
        frag = {"audio": audio, "start": ev.turn_start_sample, "end": end, "ev": ev, "text": last[1] if last else "",
                "decision": last[0] if last else None, "verdict": None, "consumed": False, "note": None,
                "speech_ms": ev.speech_ms, "t": self.clock(), "epoch": self.session.epoch,
                "sp_id": getattr(self, "_sp_n", 0),
                "stop_v": getattr(self, "_onset_stop_v", getattr(self, "_stop_version", 0))}
        self._ovl2_frags.append(frag)
        del self._ovl2_frags[:-6]
        frag["task"] = self._ovl2_spawn(self._ovl2_frag_run(frag))

    async def _ovl2_frag_run(self, frag: dict[str, Any]) -> None:
        cfg = self._ovl2
        text, lang = frag["text"], None
        if self.overlap is not None:
            req = (self._overlap_asr_language(len(frag["audio"]) / UPLINK_RATE)
                   if hasattr(self, "_overlap_asr_language")
                   else (self._ear_phrase_language() if hasattr(self, "_ear_phrase_language")
                         else ("auto" if self._ear_auto() else ("zh" if self.cfg.input_language == "zh" else "ja"))))
            try:
                text, lang = await asyncio.wait_for(self._ear(self.overlap, "phrase", frag["audio"], req),
                                                    timeout=cfg.absorb_transcript_timeout_ms / 1000.0)
            except Exception as e:  # noqa: BLE001 - keep the short transcript
                log.warning("overlap2: absorbed transcript failed: %s", e)
        frag["text"] = text
        if not cfg.look_on_absorb or frag["consumed"]:
            return
        qny = getattr(self, "_addr", None) is not None and self._addr.cfg.speaker.quieter_no_yield
        if qny:
            # (addressee.speaker.quieter_no_yield, review-C fix #4) run regardless of play_state so quiet TV speech
            # whose reply just ended during re-transcription cannot bypass filtering; verify epoch / consumed after await
            q_text = text
            if getattr(self.cfg, "overlap_echo_filter", False) and hasattr(self, "_echo_verdict"):
                echo = self._echo_verdict(text, frag["start"] if frag["start"] is not None else frag["end"])
                if echo is not None and not echo["echo"]:
                    q_text = echo.get("residual") or text
            qbg = await self._addr_quiet_overlap(frag["audio"], q_text)
            if frag["consumed"]:
                return
            if qbg is not None:
                frag["verdict"], frag["consumed"] = "background_level", True
                if hasattr(self, "_tools_mark_bg_speech"):
                    self._tools_mark_bg_speech(frag.get("sp_id"))
                if self.session.epoch == frag.get("epoch", self.session.epoch):
                    await self._emit("overlap2.background_level", where="absorbed", decision=frag["decision"], **qbg)
                return
        if qny and self.session.epoch != frag.get("epoch", self.session.epoch):
            return
        if hasattr(self, "_addr_is_audio_mode") and self._addr_is_audio_mode():
            probs, jinfo = await self._addr_classify_overlap_audio(frag["audio"])
            if frag["consumed"] or probs is None:
                return
            if qny and self.session.epoch != frag.get("epoch", self.session.epoch):
                return
            na_thr = 1.0 - self._addr.cfg.audio_strict_p
            if float(probs.get("not_addressed", 0.0)) >= na_thr and probs["not_addressed"] >= probs.get("interrupt", 0.0):
                frag["verdict"], frag["consumed"] = "not_addressed", True
                await self._emit("overlap2.look", where="absorbed", text="", lang="audio", label="not_addressed",
                                 audio_probs=probs, ms=jinfo.get("ms"), decision=frag["decision"])
                return
            yield_p = self._ovl2_look.cfg.yield_p
            label = "yield" if float(probs.get("interrupt", 0.0)) >= yield_p else "backchannel"
            await self._emit("overlap2.look", where="absorbed", text="", lang="audio", label=label,
                             audio_probs=probs, ms=jinfo.get("ms"), decision=frag["decision"])
            frag["verdict"] = label
            if label == "yield":
                await self._ovl2_yield(frag)
            return
        lang = self._ovl2_lang(text, lang if len(OVERLAP_STRIP_RE.sub("", text or "")) > 2 else None)
        label, _ = await self._ovl2_judge(text, lang, "absorbed", decision=frag["decision"])
        frag["verdict"] = label
        if frag["consumed"] or label is None:
            return
        if qny and self.session.epoch != frag.get("epoch", self.session.epoch):
            return
        if label == "yield":
            await self._ovl2_yield(frag)
        elif label == "content_keep":
            self._ovl2_note(text, lang, frag)

    async def _ovl2_yield(self, frag: dict[str, Any]) -> None:
        """An absorbed utterance that wants her to stop: stop her (if still speaking) and make it a turn. While the
        user is already talking again, only stop her: the next turn takes the piece in (merge)."""
        from alicization.turn.endpoint import EndpointEvent, InputState
        talking = self.detector.state is not InputState.SILENCE
        speaking = self.play_state in ("body", "draining")
        await self._emit("overlap2.yield", text=frag["text"], speaking=speaking, user_talking=talking)
        if talking and self._ovl2.merge_gap_s > 0:
            if speaking:
                await self._interrupt(reason=f"overlap2_yield:{frag['text']}", wait=False)
            return
        frag["consumed"] = True
        ev = EndpointEvent(kind="turn_end", at_sample=frag["ev"].at_sample, input_revision=frag["ev"].input_revision,
                           turn_start_sample=None, reason="overlap2_yield", silence_ms=frag["ev"].silence_ms,
                           speech_ms=frag["speech_ms"], stop_v=frag.get("stop_v"))   # (spoken before a stop stays so)

        async def start() -> None:
            if self._addr is not None and self._addr_ctx is None:
                self._addr_note_turn_end()
            await self._start_turn(frag["audio"], ev)

        if speaking:
            if self._addr is not None:
                self._addr_note_turn_end()       # she was speaking: the gate's context is taken before the cancel
            await self._interrupt(reason=f"overlap2_yield:{frag['text']}", wait=False, then=start)
        else:
            if self._unsent_reply() is not None or self.gen_state in ("requested", "streaming_text"):
                await self._cancel_generation(reason="overlap2_yield")
            await start()

    # ------------------------------------------------------------------ content_keep: a remark in the history
    def _ovl2_note(self, text: str, lang: str, frag: dict[str, Any] | None = None,
                   turn_id: str | None = None) -> dict[str, Any] | None:
        if not self._ovl2.keep_to_history or not (text or "").strip():
            return None
        src = turn_id or (frag or {}).get("turn_id")
        if self._ovl2_rejected(src) or self._ovl2_overruled(src):
            # (addressee.split) a piece judged not said to her, or one whose own verdict a joint one replaced
            self.session.log("overlap2.note_dropped", turn_id=src, text=text)
            return None
        n = {"text": text.strip(), "lang": lang, "frag": frag, "turn_id": turn_id, "source": src}
        if frag is not None:
            frag["note"] = n
        self._ovl2_notes.append(n)
        self._emit_soon("overlap2.kept", text=n["text"], lang=lang)
        return n

    def _ovl2_flush_notes(self, turn_id: str) -> None:
        """Before a new user turn: the remarks made while she was speaking go into the history (after her reply)."""
        notes, self._ovl2_notes = self._ovl2_notes, []
        kept = {h.turn_id for h in self.session.history if h.role == "user"} if self._split_stop_on() else set()
        for i, n in enumerate(notes):
            src = n.get("source")
            if self._ovl2_rejected(src) or self._ovl2_overruled(src) or (src is not None and src in kept):
                # (addressee.split) rejected / overruled, or the source turn is in the history itself (a copy)
                self.session.log("overlap2.note_dropped", turn_id=src, text=n["text"])
                continue
            pre = (self._ovl2.note_prefix or {}).get(n["lang"]) or NOTE_PREFIX.get(n["lang"], NOTE_PREFIX["ja"])
            item = HistoryItem("user", n["text"], f"{turn_id}~k{i}", status="done", model_text=pre + n["text"],
                               revision=self.session.history_revision)
            self.session._append(item)
            if src:
                self.__dict__.setdefault("_ovl2_note_src", {})[item.turn_id] = src

    def _ovl2_overruled(self, turn_id: str | None) -> bool:
        """(addressee.split) this turn's own verdict was replaced by a later piece's joint one."""
        a = getattr(self, "_addr", None)
        if turn_id is None or a is None or not self._split_stop_on():
            return False
        st = a.turns.get(turn_id)
        return st is not None and st.joined_into is not None

    def _ovl2_retract_source(self, turn_id: str) -> None:
        """(addressee.split) a piece judged not said to her after its remark was written: the remark goes too."""
        srcs = getattr(self, "_ovl2_note_src", {})
        for item_id, src in list(srcs.items()):
            if src != turn_id:
                continue
            del srcs[item_id]
            self.session.drop_user_turn(item_id)
            if getattr(self, "harness", None) is not None:
                self.harness.retract_memory_turn(item_id)
            self.session.log("overlap2.note_retracted", turn_id=turn_id, item=item_id)

    # ------------------------------------------------------------------ 2: join a piece to the next turn
    def _ovl2_merge(self, audio: np.ndarray, ev: Any) -> np.ndarray:
        cfg = self._ovl2
        self._ovl2_merged_ids: list[str] = []   # (addressee.repeat.skip_merged reads it at the turn's start)
        start = getattr(ev, "turn_start_sample", None)
        if cfg.merge_gap_s <= 0 or start is None:
            return audio
        picked = [f for f in self._ovl2_frags
                  if not f["consumed"] and self._ovl2_mergeable(f) and f["end"] <= start
                  and (start - f["end"]) / UPLINK_RATE <= cfg.merge_gap_s]
        if not picked:
            return audio
        parts: list[np.ndarray] = []
        gap = np.zeros(int(cfg.merge_silence_s * UPLINK_RATE), np.float32)
        for f in picked:
            f["consumed"] = True
            t = f.get("task")
            if t is not None and not t.done():
                t.cancel()
            if f.get("note") is not None and f["note"] in self._ovl2_notes:
                self._ovl2_notes.remove(f["note"])
            parts += [np.asarray(f["audio"], np.float32), gap]
        self._ovl2_merged_ids = [f["turn_id"] for f in picked if f.get("turn_id")]
        self._emit_soon("overlap2.merged", pieces=len(picked), texts=[f["text"] for f in picked],
                        gap_s=round((start - picked[-1]["end"]) / UPLINK_RATE, 3))
        return np.concatenate(parts + [audio])

    def _ovl2_rejected(self, turn_id: str | None) -> bool:
        """With the addressee split keys on: the gate's final verdict on this turn (or the joint verdict that took it
        in) is "not said to her". A turn not decided yet keeps its identity (it is checked again when merged)."""
        a = getattr(self, "_addr", None)
        if turn_id is None or a is None or not self._split_stop_on():
            return False
        st = a.turns.get(turn_id)
        if st is None:
            return turn_id in a.dropped
        if st.joined_into is not None:
            gov = a.turns.get(st.joined_into)
            if gov is not None and gov.decision is not None:
                return gov.decision.get("addressed") is False
        return st.decision is not None and st.decision.get("addressed") is False and not st.decision.get("superseded_by")

    def _ovl2_mergeable(self, f: dict[str, Any]) -> bool:
        if self._ovl2_rejected(f.get("turn_id")):
            return False                      # (addressee.split: judged not said to her meanwhile)
        """A piece with content (yield / content_keep) or, not looked at yet, one that is not a closed-class
        backchannel."""
        if f["verdict"] in ("yield", "content_keep"):
            return True
        if f["verdict"] in (None, "swallowed"):
            text = f["text"] or ""
            return bool(OVERLAP_STRIP_RE.sub("", text)) and not sl.in_backchannel_class(text, self._ovl2_lang(text), en_class=self._ovl2_en())
        return False

    def _ovl2_turn_started(self, turn_id: str, ev: Any) -> None:
        end = ev.at_sample - int((getattr(ev, "silence_ms", None) or 0.0) * UPLINK_RATE / 1000.0)
        self._ovl2_turn_pos[turn_id] = (getattr(ev, "turn_start_sample", None), end)
        for k in list(self._ovl2_turn_pos)[:-8]:
            del self._ovl2_turn_pos[k]

    def _ovl2_swallowed(self, t1: dict[str, Any], info: dict[str, Any]) -> None:
        """The resume side's T1 swallowed this turn (she speaks on): a piece the next turn may take in."""
        start, end = self._ovl2_turn_pos.get(t1["turn_id"], (None, None))
        if end is None:
            return
        if self._ovl2_rejected(t1["turn_id"]):
            # (controller.addressee.split) the gate judged it not said to her: its words never join a later turn
            self.session.log("overlap2.swallowed_rejected", turn_id=t1["turn_id"])
            return
        label = self._ovl2_t1_label.pop(t1["turn_id"], None) or "swallowed"
        frag = {"audio": t1["audio"], "start": start, "end": end, "ev": None, "text": info.get("text", ""),
                "decision": "t1", "verdict": label, "consumed": False, "note": None, "speech_ms": t1.get("speech_ms"),
                "t": self.clock(), "task": None, "turn_id": t1["turn_id"]}
        for n in self._ovl2_notes:
            if n.get("turn_id") == t1["turn_id"]:
                frag["note"] = n
                n["frag"] = frag
        self._ovl2_frags.append(frag)
        del self._ovl2_frags[:-6]

    # ------------------------------------------------------------------ T1 on a held reply
    async def _ovl2_t1(self, info: dict[str, Any], h: dict[str, Any] | None, decision: str,
                       why: str) -> tuple[str, str]:
        cfg = self._ovl2
        if cfg is None or h is None:
            return decision, why
        text = info.get("text") or ""
        if info.get("status") not in ("ok", None) or not OVERLAP_STRIP_RE.sub("", text):
            return decision, why
        from alicization.turn.stop_intent import detect_stop
        if detect_stop(text) is not None:
            return decision, why
        reason = str(h.get("reason") or "")
        kind = "prestop" if reason.startswith("prestop") else ("second_look" if reason.startswith("second_look") else "clf")
        authoritative = kind != "clf" or cfg.t1_downgrade
        if not authoritative and (decision == "respond" or not cfg.t1_upgrade):
            return decision, why
        lang = self._ovl2_lang(text, info.get("language"))
        self._ovl2_t1_held = h                   # (confirm_after_question: the held reply is the one that asked)
        try:
            label, linfo = await asyncio.wait_for(
                self._ovl2_judge(text, lang, "t1", turn_id=info.get("turn_id"), held_by=kind),
                timeout=cfg.look_timeout_ms / 1000.0)
        except asyncio.TimeoutError:
            label, linfo = None, {}
        finally:
            self._ovl2_t1_held = None
        if label is None:
            return decision, why
        tid = info.get("turn_id")
        if tid:
            self._ovl2_t1_label[tid] = label
            for k in list(self._ovl2_t1_label)[:-8]:
                del self._ovl2_t1_label[k]
            # the look itself, for the evidence of a resumption (controller.resume.resume_evidence): only a verdict
            # that came (a timeout / error stores nothing)
            t1_info = self.__dict__.setdefault("_ovl2_t1_info", {})
            t1_info[tid] = {"label": label, "probs": dict((linfo or {}).get("probs") or {}) or None,
                            "closed_class": bool((linfo or {}).get("closed_class"))}
            for k in list(t1_info)[:-8]:
                del t1_info[k]
        if label == "yield":
            return "respond", f"overlap2:{kind}:yield"
        res = "resume" if authoritative else decision
        if label == "content_keep" and res == "resume":
            self._ovl2_note(text, lang, turn_id=tid)
        return res, f"overlap2:{kind}:{label}"
