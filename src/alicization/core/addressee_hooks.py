"""Controller side of the addressee gate (controller.addressee, internal architecture). Mixed into
DuplexController; every method is a no-op while ``self._addr`` is None (config off), so the controller behaves as
before.

Per user turn (cascade brain only; audio brains and brains without a transcript are not gated):
- T1 (turn_end, ``_addr_begin``): a run task starts the voice embedding of the turn at once and waits for the
  cascade brain's early transcript (request flags ``early_transcript`` + ``addressee_frames``). The content judge is
  sent on it, and again on ``transcript_fixed`` (the earfix correction) when that comes (``judge_start: transcript``),
  or once the reply's first clause is at the TTS, on the corrected words (``judge_start: first_clause``: the judge
  then does not sit in front of the brain's first token on a shared LLM server; a turn that comes while a reply of
  hers is held follows ``judge_start_held``). The verdict is due ``wait_ms`` after the judge was sent; no verdict
  by then -> the reply goes ahead (``addressee.timeout``).
- The decision (respond | resume | ignore) goes to the resume side (core/resume.py) through ``_addressee_hook``: its
  T1 step acts on it (ignore / resume: cancel the reply that has not made a sound yet and drop the turn; resume: speak
  the held reply on, ``_resume_held``; respond with a held reply: ``_discard_held``). This side does its own
  bookkeeping at the decision: the turn is marked dropped at once (history / transcript / memory / earfix learning),
  ``turn.not_addressed`` is emitted, the "say it again" tracker and the kept audio for "answer this" are updated, an
  answered turn updates the voice profile.
- The reply's first audio frame waits for the decision (``_addr_gate`` in the TTS pump), at most until the deadline.
- The brain/LLM request and the TTS are never delayed: everything runs in parallel with them.

Interface with the resume side (PLAN revision 3, core/resume.py): it owns ``_held`` / ``_resume_held`` /
``_discard_held`` and calls ``_addressee_hook(info)`` once per closed turn; this side's hook returns the decision for
``info["turn_id"]``; a turn it does not gate gets the resume side's default rule. ``_addressee_owns(turn_id)`` tells
the T1 step not to wait for (or ask the ear for) a transcript of a gated turn; it reads the text with
``_addressee_transcript``."""
from __future__ import annotations

import asyncio
import contextlib
import collections
import dataclasses
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from alicization.addressee import AddresseeConfig
from alicization.addressee.fuse import asks_clarification, decide as fuse_decide
from alicization.addressee.judge import ContentJudge, JudgeInput, cut_prev
from alicization.addressee.profile import SpeakerMatch, SpeakerProfile
from alicization.addressee.repeat import RepeatTracker
from alicization.addressee.speaker import SpeakerEncoder, voiced_span
from alicization.asr.prior import text_language
from alicization.core.session import UPLINK_RATE

log = logging.getLogger("controller.addressee")


def _level_db(x: np.ndarray) -> float | None:
    """Median dBFS of the voiced 20 ms frames. Logged (PLAN revision 3: no level gate); with speaker.louder_db a
    voice clearly louder than the main speaker is not treated as a bystander's."""
    a, b = voiced_span(x)
    if b <= a:
        return None
    f = np.asarray(x[a:b][: (b - a) // 320 * 320], np.float64).reshape(-1, 320)
    db = 20 * np.log10(np.sqrt((f ** 2).mean(1)) + 1e-9)
    return round(float(np.median(db[db > db.max() - 30])), 1)


@dataclass
class AddrSession:
    cfg: AddresseeConfig
    encoder: SpeakerEncoder
    judge: ContentJudge
    profile: SpeakerProfile
    repeat: RepeatTracker
    turns: dict[str, "AddrTurn"] = field(default_factory=dict)
    dropped: set[str] = field(default_factory=set)
    uncommitted: set[str] = field(default_factory=set)   # (split) joined pieces in the history, not yet in memory
    pause_cand: dict[str, tuple] = field(default_factory=dict)   # (split) turn -> (kind, text, drafts) until its verdict
    ignored: collections.OrderedDict = field(default_factory=collections.OrderedDict)  # turn id -> (audio, voiced ms, text)
    levels: list[float] = field(default_factory=list)   # dBFS of the answered main-speaker turns (level_rel_db; speaker.louder_db)
    force_next: bool = False                             # the next turn is the page's "answer this" replay


@dataclass
class AddrTurn:
    turn_id: str
    epoch: int
    audio: np.ndarray
    voiced_s: float
    during_her: bool
    her_prev: str
    t0: float                                   # time.monotonic() at turn end
    forced: bool = False
    expect_fix: bool = False                    # the brain request carries earfix
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    got_transcript: asyncio.Event = field(default_factory=asyncio.Event)
    decided: asyncio.Event = field(default_factory=asyncio.Event)
    text: str = ""
    status: str | None = None                   # ok | unclear | empty
    t_transcript: float | None = None
    fixed: str | None = None
    t_fixed: float | None = None
    no_more_fix: bool = False
    emb: np.ndarray | None = None
    spk_info: dict[str, Any] = field(default_factory=dict)
    spk_task: asyncio.Task | None = None
    raw_task: asyncio.Task | None = None
    fix_task: asyncio.Task | None = None
    decision: dict[str, Any] | None = None
    run_task: asyncio.Task | None = None
    gate_waited_ms: float | None = None
    t_judge_start: float | None = None          # time.monotonic() when the content judge was sent
    judge_start_why: str | None = None          # transcript | first_clause | tool_call | max_wait | needed
    judge_timer: asyncio.TimerHandle | None = None   # judge_start first_clause: the latest start
    judge_mode: str = "transcript"              # judge_start (judge_start_held with a held reply) for this turn
    held: bool = False                          # a reply of hers was held when the transcript came
    start_sample: int | None = None             # uplink sample where the turn's speech began
    end_sample: int | None = None               # uplink sample where the turn's speech ended
    restored: bool = False                      # split.restore_cancelled asked for its reply again
    restore_n: int = -1                         # (how many replies this turn had when the restore asked)
    joined_into: str | None = None              # split.joint_verdict: a later piece judges this one with it (governs)
    late_text: bool = False                     # (split) the words came after the gate's own transcript wait
    too_late: bool = False                      # the verdict came after the reply had made a sound
    join_audio: np.ndarray | None = None        # ... the earlier piece's raw audio (the "answer this" replay of both)
    merged_from: tuple = ()                     # turns whose audio overlap2 put in front of this turn's
    joined: str | None = None                   # addressee.split.joint_verdict: the earlier piece judged with this one
    join_text: str = ""                         # ... its words
    join_level: float | None = None             # ... its level (the louder piece counts)
    voice_audio: np.ndarray | None = None       # the audio the voice is matched on (both pieces when joined)
    conf_expected: bool = False                 # (asr_conf) the brain request asked for the transcription's confidence
    conf: dict[str, Any] | None = None          # ... its asr_conf frame (status, mean_logprob, ...)
    t_conf: float | None = None                 # ... when it came
    bg_exempt: str | None = None                # (speaker.quieter_db) why background_level did not apply (short_answer)
    audio_mode: bool = False                    # pure-audio zero-ASR addressee gate (no external ASR transcript)
    skip_audio_judge: bool = False              # Turn-1 fast path (require_her_prev + no profile): skip LLM call


# _cancel_generation reasons that mean "the user (or someone) went on talking before the reply made a sound"
SPLIT_CANCEL_REASONS = frozenset({"user_resumed_after_pause", "user_resumed_before_audio", "user_resumed",
                                  "superseded_before_audio", "addressee_ignore", "resume_held",
                                  "turn_end_while_busy"})


# ... and of those, the ones where the speech that went on was the next piece of the user's own input (not a verdict
# on the turn itself): the cut-off piece may still be waiting for its verdict (split.pending_wait_ms)
USER_WENT_ON = frozenset({"user_resumed_after_pause", "user_resumed_before_audio", "user_resumed",
                          "superseded_before_audio", "turn_end_while_busy"})


class AddresseeHooks:
    _addr: AddrSession | None = None
    _addr_ctx: dict[str, Any] | None = None
    _episodes: Any = None       # core/episode.EpisodeLedger (split keys on): side record only, read by nothing

    def _ep(self, fn: str, *args: Any, **kw: Any) -> None:
        """Tell the episode ledger (a side record: never raises into the caller, never awaited)."""
        led = self._episodes
        if led is None:
            return
        try:
            getattr(led, fn)(*args, **kw)
        except Exception:  # noqa: BLE001 - the ledger must not change behaviour
            log.exception("episode ledger: %s failed", fn)

    # ------------------------------------------------------------------ setup
    def _addr_init(self) -> None:
        raw = getattr(self.cfg, "addressee", None) or {}
        if not raw.get("enabled"):
            if isinstance(raw.get("asr_conf"), dict) and raw["asr_conf"].get("enabled"):
                # the confidence rule is a rule of this gate: on without the gate it would silently do nothing
                raise ValueError("controller.addressee.asr_conf.enabled needs controller.addressee.enabled")
            if isinstance(raw.get("lone_filler"), dict) and raw["lone_filler"].get("enabled"):
                raise ValueError("controller.addressee.lone_filler.enabled needs controller.addressee.enabled")
            sp = raw.get("speaker") if isinstance(raw.get("speaker"), dict) else {}
            wmq = sp.get("weak_main_quiet")
            if (sp.get("quieter_db") is not None or sp.get("quieter_db_main") is not None
                    or sp.get("quieter_no_yield") or (isinstance(wmq, dict) and wmq.get("enabled"))):
                raise ValueError("controller.addressee.speaker.quieter_db / quieter_db_main / quieter_no_yield / "
                                 "weak_main_quiet need controller.addressee.enabled")
            self._addr = None
            return
        cfg = AddresseeConfig.from_mapping(raw)
        sp = cfg.speaker
        self._addr = AddrSession(cfg=cfg, encoder=SpeakerEncoder(sp), judge=ContentJudge(cfg.judge),
                                 profile=SpeakerProfile(threshold=sp.threshold, ema=sp.ema, max_speakers=sp.max_speakers,
                                                        calib=sp if sp.calibrate else None),
                                 repeat=RepeatTracker(cfg.repeat))
        if self._addr.encoder.error:
            log.warning("addressee: speaker model unavailable (%s); voice rule off", self._addr.encoder.error)
        self._addressee_hook = self._addr_hook
        spl = cfg.split
        if spl.hold_draft_until_audio or spl.joint_verdict or spl.restore_cancelled or spl.piece_set_resume:
            from alicization.core.episode import EpisodeLedger
            self._episodes = EpisodeLedger(window_s=spl.window_s, cap_s=cfg.gate_cap_ms / 1000.0,
                                           log=lambda kind, **f: self.session.log(kind, **f))
            h = getattr(self, "harness", None)
            if h is not None:
                h.dedupe_user_commits = True     # one memory row per user turn (harness/runtime.on_history_item)

    def _addr_has_external_asr(self) -> bool:
        """True when an external ASR worker (not the main brain) is configured and available."""
        t = getattr(getattr(self, "cfg", None), "transcriber", None) or "main"
        if t == "main":
            return False
        if t == "overlap":
            return getattr(self, "overlap", None) is not None
        return True

    def _addr_is_audio_mode(self) -> bool:
        """True when pure-audio zero-ASR addressee gating is active for the current non-transcribing audio brain."""
        return (self._addr is not None and getattr(self, "brain_ab", None) is None
                and not getattr(self, "_reply_transcripts", False) and bool(self._addr.cfg.audio_mode))

    def _addr_active(self) -> bool:
        """Gate this user turn: cascade brain that transcribes itself, audio brain in pure-audio zero-ASR mode,
        or audio brain with external ASR when ``controller.addressee.allow_audio_brain`` is enabled."""
        if self._addr is None or getattr(self, "brain_ab", None) is not None:
            return False
        if getattr(self, "_reply_transcripts", False):
            return True
        if self._addr.cfg.audio_mode:
            return True
        return bool(self._addr.cfg.allow_audio_brain and self._addr_has_external_asr())

    # ------------------------------------------------------------------ T1: turn end
    def _addr_note_turn_end(self) -> None:
        """At turn_end, before any interrupt: was she speaking (or busy), and what was she saying."""
        if self._addr is None:
            return
        busy = self.play_state != "idle" or self.gen_state in ("requested", "streaming_text", "cancelling")
        self._addr_ctx = {"busy": busy or getattr(self, "_held", None) is not None, "her_prev": self._addr_her_prev()}

    def _addr_her_prev(self) -> str:
        """What she was saying (the clauses of the current reply that had started playing, "…" if cut), else her
        last reply in the history; "" when she has said nothing yet in this session."""
        resp = self.session.current_response
        if resp is not None and resp.first_audio_sent_at is not None and resp.clauses:
            lim = max(resp.rendered_samples, 1)
            played = [c.text for c in resp.clauses if c.start_sample is not None and c.start_sample < lim]
            if played:
                text = "".join(played)
                return text + ("…" if len(played) < len(resp.clauses) or not resp.closed else "")
        held = getattr(self, "_held", None)
        if held is not None:
            t = getattr(held, "text", None) or (held.get("text") if isinstance(held, dict) else None)
            if not t and isinstance(held, dict) and getattr(self.cfg, "addressee_held_prev_fix", True):
                # _resume_hold stores prefix / resp (played clauses) rather than a top-level "text" key.
                prefix = held.get("prefix") or ""
                if prefix:
                    t = prefix
                else:
                    hresp = held.get("resp")
                    if hresp is not None and getattr(hresp, "clauses", None):
                        lim = max(getattr(hresp, "rendered_samples", 0) or 0, 1)
                        played = [c.text for c in hresp.clauses if c.start_sample is not None and c.start_sample < lim]
                        if played:
                            t = "".join(played) + ("…" if len(played) < len(hresp.clauses) or not hresp.closed else "")
            if t:
                return str(t)
        return next((h.text for h in reversed(self.session.history) if h.role == "assistant" and h.text), "")

    def _addr_names(self, lang: str | None) -> list[str]:
        """Her names for the judge prompt (first = the one shown) and the vocative check of "say it again"."""
        cfg = self._addr.cfg.judge
        per = (cfg.names or {}).get(getattr(self, "persona_id", None) or "") or (cfg.names or {}).get("default") or {}
        names: list[str] = []
        first = per.get(lang or "ja") or per.get("ja")
        if first:
            names.append(first)
        names += [v for v in per.values() if v and v not in names]
        providers = [getattr(self, "persona_provider", None)]
        if getattr(self, "harness", None) is not None:
            providers.append(getattr(self.harness, "prompt_provider", None))
        for p in providers:
            n = getattr(p, "character_name", None)
            if isinstance(n, str) and n and n not in names:
                names.append(n)
        return names

    def _addr_begin(self, turn_id: str, audio: np.ndarray, ev: Any) -> None:
        """_start_turn: start the per-turn run task (no awaits here; the reply starts right after)."""
        if self._addr is None:
            return
        ctx, self._addr_ctx = self._addr_ctx or {}, None
        forced, self._addr.force_next = self._addr.force_next, False
        if not self._addr_active():
            return
        st = AddrTurn(turn_id=turn_id, epoch=self.session.epoch, audio=audio,
                      voiced_s=float(ev.speech_ms or 0.0) / 1000.0 if getattr(ev, "speech_ms", None) is not None
                      else len(audio) / UPLINK_RATE,
                      during_her=bool(ctx.get("busy")), her_prev=ctx.get("her_prev") if ctx else self._addr_her_prev(),
                      t0=time.monotonic(), forced=forced)
        st.start_sample = getattr(ev, "turn_start_sample", None)
        st.merged_from = tuple(getattr(self, "_ovl2_merged_ids", None) or ())
        self._ovl2_merged_ids = []
        at = getattr(ev, "at_sample", None)
        if at is not None:
            st.end_sample = int(at - (getattr(ev, "silence_ms", None) or 0.0) * UPLINK_RATE / 1000.0)
        if self._addr.cfg.split.joint_verdict:
            self._split_join(st, ev)
        self._addr.turns[turn_id] = st
        for k in list(self._addr.turns)[:-8]:
            del self._addr.turns[k]
        self._ep("on_turn", turn_id, st.t0, start_sample=st.start_sample, end_sample=st.end_sample,
                 voiced_s=st.voiced_s, during_her=st.during_her, hold_ref=getattr(self, "_held", None))
        st.spk_task = asyncio.create_task(self._addr_speaker(st))
        st.spk_task.add_done_callback(lambda _t: st.changed.set())
        if self._addr_is_audio_mode():
            a = self._addr
            c = a.cfg
            st.audio_mode = True
            st.status = "audio"
            st.t_transcript = st.t0
            st.held = getattr(self, "_held", None) is not None
            # Turn-1 fast path: no prior assistant line and no speaker profile yet -> fuse_decide always passes
            # (first_turn_pass), so avoid unnecessary LLM contention while CAM++ still learns the main profile.
            if not st.her_prev and c.judge.require_her_prev and not a.profile.ready and not st.held:
                st.skip_audio_judge = True
            else:
                st.judge_mode = c.judge_start_held if st.held else c.judge_start
                if st.judge_mode == "first_clause":
                    st.judge_timer = asyncio.get_running_loop().call_later(
                        c.judge_start_max_ms / 1000.0, self._addr_start_judge, st, "max_wait")
                else:
                    self._addr_start_judge(st, "audio")
            st.got_transcript.set()
            st.changed.set()
        st.run_task = asyncio.create_task(self._addr_run(st))

    async def _addr_speaker(self, st: AddrTurn) -> None:
        a = self._addr
        if a.encoder.error or st.voiced_s < a.cfg.speaker.min_voiced_s:
            st.spk_info = {"skipped": "short" if not a.encoder.error else "no_model"}
            return
        st.emb, st.spk_info = await a.encoder.embed(st.voice_audio if st.voice_audio is not None else st.audio,
                                                    a.cfg.speaker.crop_s)

    # ------------------------------------------------------------------ transcript frames from the brain
    def _addr_request_fields(self, resp: Any, extra: dict[str, Any]) -> None:
        """_respond_once: the cascade brain sends its transcript early (and the earfix correction, unclear / empty)."""
        if not getattr(self, "_reply_transcripts", False):
            return
        st = self._addr.turns.get(resp.turn_id) if self._addr is not None else None
        if st is None:
            return
        extra["early_transcript"] = True
        extra["addressee_frames"] = True
        st.expect_fix = bool(extra.get("earfix"))
        if self._addr.cfg.asr_conf.enabled:
            extra["asr_conf"] = True             # (asr_conf) the brain asks its ear for the confidence too
            st.conf_expected = True
            if self._addr.cfg.asr_conf.wants_all:
                extra["asr_conf_all"] = True     # (asr_conf.not_first / ignore_empty) also for empty / replaced words

    def _addr_on_frame(self, turn_id: str, item: dict[str, Any]) -> None:
        st = self._addr.turns.get(turn_id) if self._addr is not None else None
        if st is None:
            return
        ev = item.get("event")
        now = time.monotonic()
        if ev == "transcript" and st.t_transcript is None:
            st.text = (item.get("text") or "").strip()
            st.status = item.get("status") or "ok"
            if st.status == "ok" and not st.text:
                st.status = "empty"
            st.t_transcript = now
            self.session.log("turn.early_transcript", turn_id=turn_id, text=st.text, status=st.status,
                             ms_since_turn_end=round((now - st.t0) * 1000, 1))
            self._ep("on_transcript", turn_id, st.text, st.status, "early")
            self._hold_words(turn_id, st.text, "early")
            if st.text:
                c = self._addr.cfg
                # (a reply of hers is held: the verdict decides whether she talks on, judge_start_held / wait_ms_held)
                st.held = getattr(self, "_held", None) is not None
                st.judge_mode = c.judge_start_held if st.held else c.judge_start
                if st.judge_mode == "first_clause":
                    # sent when the reply's first clause is out (_addr_reply_progress), at the latest then:
                    st.judge_timer = asyncio.get_running_loop().call_later(
                        c.judge_start_max_ms / 1000.0, self._addr_start_judge, st, "max_wait")
                else:
                    self._addr_start_judge(st, "transcript")
            st.got_transcript.set()
            st.changed.set()
        elif ev == "asr_conf" and st.conf is None:
            # (asr_conf) the confidence of the turn's transcription; after the verdict it is only logged
            st.conf = {k: v for k, v in item.items() if k not in ("event", "id")}
            st.t_conf = now
            self.session.log("turn.asr_conf", turn_id=turn_id, status=st.conf.get("status"),
                             mean_logprob=st.conf.get("mean_logprob"), language=st.conf.get("language"),
                             ms_since_turn_end=round((now - st.t0) * 1000, 1), after_verdict=st.decided.is_set())
            st.changed.set()
        elif ev == "transcript_fixed" and st.decided.is_set():
            # a correction after the verdict changes no verdict, but a pause / stop in it is still a safety fact
            self._hold_words(turn_id, (item.get("text") or "").strip(), "fixed")
        elif ev == "transcript_fixed" and st.fixed is None and not st.decided.is_set():
            st.fixed = (item.get("text") or "").strip()
            st.t_fixed = now
            self.session.log("turn.transcript_fixed", turn_id=turn_id, text=st.fixed,
                             ms_since_turn_end=round((now - st.t0) * 1000, 1))
            self._ep("on_transcript", turn_id, st.fixed, "ok", "fixed")
            self._hold_words(turn_id, st.fixed, "fixed")
            if st.fixed and st.t_judge_start is not None:
                # the judge is already out on the words as heard: once more on the corrected ones (a judge that has
                # not been sent yet - judge_start first_clause - reads the correction when it is)
                st.fix_task = asyncio.create_task(self._addr_judge(st, st.fixed))
                st.fix_task.add_done_callback(lambda _t: st.changed.set())
            st.changed.set()

    def _addr_start_judge(self, st: AddrTurn, why: str) -> None:
        """Send the content judge for this turn, once: on the corrected words when the earfix correction is in,
        or directly on raw 16 kHz audio in pure-audio zero-ASR mode."""
        has_text = bool(st.fixed or st.text)
        has_audio = bool(st.audio_mode and not st.skip_audio_judge and st.audio is not None and len(st.audio) > 0)
        if st.t_judge_start is not None or st.decided.is_set() or not (has_text or has_audio):
            return
        st.t_judge_start = time.monotonic()
        st.judge_start_why = why
        if st.judge_timer is not None:
            st.judge_timer.cancel()
            st.judge_timer = None
        task = asyncio.create_task(self._addr_judge(st, st.fixed or st.text))
        task.add_done_callback(lambda _t: st.changed.set())
        if st.fixed:
            st.fix_task = task
        else:
            st.raw_task = task
        if why != "transcript":
            st.no_more_fix = True    # the brain sends transcript_fixed before any reply text: none is coming now
        st.changed.set()

    def _addr_reply_progress(self, turn_id: str, kind: str) -> None:
        """The reply to ``turn_id`` has its first clause at the TTS / turned out to be a tool call (``kind``
        first_clause | tool_call): with judge_start first_clause the content judge is sent now."""
        st = self._addr.turns.get(turn_id) if self._addr is not None else None
        if st is None or st.t_transcript is None or st.judge_mode != "first_clause":
            return
        self._addr_start_judge(st, kind)

    async def _addr_judge(self, st: AddrTurn, text: str) -> tuple[float | None, dict[str, Any]]:
        a = self._addr
        if st.audio_mode and not text:
            lang = getattr(self.cfg, "reply_language", None) or getattr(self.cfg, "input_language", None) or "en"
            names = self._addr_names(lang)
            audio = st.audio
            if st.joined is not None and st.join_audio is not None:
                gap = np.zeros(int(0.3 * UPLINK_RATE), np.float32)
                audio = np.concatenate([np.asarray(st.join_audio, np.float32), gap, np.asarray(st.audio, np.float32)])
            it = JudgeInput(text="", audio=audio, her_prev=cut_prev(st.her_prev, a.cfg.judge.prev_max_chars),
                            during_her=st.during_her, name=names[0] if names else "")
            return await a.judge.judge(it)
        lang = text_language(text)
        names = self._addr_names(lang)
        if st.joined is not None:
            prev = a.turns.get(st.joined)        # addressee.split.joint_verdict: the two pieces as one sentence
            jt = ((prev.fixed or prev.text) if prev is not None else "") or st.join_text
            if jt:
                st.join_text = jt.strip()
                text = st.join_text + text
        hist = [{"role": h.role, "text": h.text_for_model} for h in self.session.history
                if h.role in ("user", "assistant") and h.text and h.turn_id not in (st.turn_id, st.joined)][-2:]
        it = JudgeInput(text=text, her_prev=cut_prev(st.her_prev, a.cfg.judge.prev_max_chars), during_her=st.during_her,
                        hist=hist, name=names[0] if names else "")
        return await a.judge.judge(it)

    async def _addr_classify_overlap_audio(self, audio: np.ndarray) -> tuple[dict[str, float] | None, dict[str, Any]]:
        """Zero-ASR 3-way audio classification (backchannel / not_addressed / interrupt) during active playback."""
        a = self._addr
        if a is None or audio is None or len(audio) == 0:
            return None, {"error": "empty"}
        lang = getattr(self.cfg, "reply_language", None) or getattr(self.cfg, "input_language", None) or "en"
        names = self._addr_names(lang)
        it = JudgeInput(text="", audio=audio, her_prev=cut_prev(self._addr_her_prev(), a.cfg.judge.prev_max_chars),
                        during_her=True, name=names[0] if names else "")
        _p, info = await a.judge.judge(it)
        probs = info.get("audio_probs") if isinstance(info, dict) else None
        return (dict(probs) if isinstance(probs, dict) else None), info

    # ------------------------------------------------------------------ the decision
    def _addr_judge_ready(self, st: AddrTurn) -> bool:
        if st.audio_mode:
            if st.skip_audio_judge:
                return True
            if st.t_judge_start is None:
                return False
            return st.raw_task is not None and st.raw_task.done()
        if not st.text:
            return True
        if st.t_judge_start is None:
            return False             # judge_start first_clause: not sent yet
        if st.fix_task is not None:
            return st.fix_task.done()
        return st.raw_task is not None and st.raw_task.done() and (not st.expect_fix or st.no_more_fix)

    @staticmethod
    def _addr_conf_ready(st: AddrTurn) -> bool:
        """(asr_conf) the confidence frame is in, or none was asked for. Waited for at most until the deadline."""
        return not st.conf_expected or st.conf is not None

    def _addr_conf_value(self, st: AddrTurn | None) -> float | None:
        """(asr_conf) this turn's own auto value: status ok, or not_first with asr_conf.not_first; else None."""
        c = self._addr.cfg.asr_conf
        if st is None or st.conf is None or st.conf.get("language") != "auto":
            return None
        status = st.conf.get("status")
        if status == "ok" or (status == "not_first" and c.not_first):
            v = st.conf.get("mean_logprob")
            return None if v is None else float(v)
        return None

    def _addr_low_conf(self, st: AddrTurn) -> bool:
        """(asr_conf) rule low_asr_conf: an ``auto`` transcription whose mean text-token log-probability is below
        theta_auto. No value (skipped / error / late / not the first transcription) is never low. A joined turn
        (split.joint_verdict: the words of two pieces) is not judged on one piece's confidence; with asr_conf.joined
        it is judged on the highest value of its pieces (every piece must have one; when the request carried both
        pieces' audio, on its own value). No new recognition request: the verdict is not delayed. With asr_conf.not_first a
        transcript replaced by a retry / the prior is judged on its first, auto attempt."""
        from alicization.asr.confidence import is_low
        c = self._addr.cfg.asr_conf
        if not c.enabled or st.conf is None:
            return False
        if st.joined is not None:
            if not c.joined:
                return False
            if st.turn_id in (getattr(self, "_split_req_audio", None) or {}):
                # the earlier piece had no words: the request carried both pieces' audio, so this turn's own value
                # (_split_request_audio) is the confidence of the whole
                return is_low(self._addr_conf_value(st), c.theta_auto)
            vals = [self._addr_conf_value(st), self._addr_conf_value(self._addr.turns.get(st.joined))]
            if any(v is None for v in vals):
                return False
            return is_low(max(vals), c.theta_auto)
        return is_low(self._addr_conf_value(st), c.theta_auto)

    def _addr_no_words(self, st: AddrTurn) -> bool:
        """(asr_conf.ignore_empty) rule no_words: the transcription is empty and the confidence request's own decoding
        of the same audio has no words either, she has said nothing in this session and is not speaking."""
        c = self._addr.cfg.asr_conf
        if not (c.enabled and c.ignore_empty) or st.conf is None or st.joined is not None:
            return False
        if st.text or st.status != "empty" or st.her_prev or st.during_her:
            return False
        return st.conf.get("status") == "empty" and st.conf.get("words") is False

    def _addr_background_level(self, label: str, level_rel: float | None, st: AddrTurn | None = None,
                               text: str = "") -> bool:
        """(speaker.quieter_db) rule background_level: not the main speaker's voice ("unknown" / "uncertain" /
        "other"; a registered further speaker, "known", is not affected) and at least quieter_db below the main
        speaker's level. No main-speaker level yet (level_rel None): never. Exempt (``st.bg_exempt`` =
        short_answer): the turn is only a short yes / no / OK answer (addressee/short_answer.py), whatever her
        previous line and whether she is speaking - a one- or two-word answer is too short for its level to tell
        the user from the background (it comes out low), and such words are how a user answers quietly."""
        q = self._addr_quiet_threshold(label)
        if q is None or level_rel is None:
            return False
        if level_rel > -q:
            return False
        if st is not None:
            from alicization.addressee.short_answer import is_short_answer
            words = (st.join_text + text) if st.joined else text
            if is_short_answer(words):
                st.bg_exempt = "short_answer"
                return False
        return True

    def _addr_quiet_threshold(self, label: str) -> float | None:
        """(speaker.quieter_db / quieter_db_main) the dB below the main speaker at which a voice with this label is
        taken for the background, or None: unknown / uncertain / other -> quieter_db; main -> quieter_db_main."""
        sp = self._addr.cfg.speaker
        if label in ("unknown", "uncertain", "other"):
            return sp.quieter_db
        if label == "main":
            return sp.quieter_db_main
        return None

    async def _addr_quiet_overlap(self, audio: np.ndarray, text: str, info: dict[str, Any] | None = None
) -> dict[str, Any] | None:
        """(speaker.quieter_no_yield) Speech over her reply that background_level would block: the fields to log, or
        None (stop her as usual). Same conditions as the gate: the level against the main speaker's (a.levels), the
        voice label (matched only when the piece has min_voiced_s of voiced audio and a profile, else "unknown" - as
        the gate would label it), the short-answer exemption. A stop / pause request (turn/stop_intent.hold_intent,
        or the overlap judge's stop_phrase / list_interrupt), a self-repair opener (turn/repair_opener.repair_opener) and
        words that contain her name (_addr_names, NFKC / lower case / punctuation-free substring) always stop her;
        these word checks run before the level and the voice match. Never raises."""
        a = self._addr
        if a is None or not a.cfg.speaker.quieter_no_yield or audio is None or len(audio) == 0:
            return None
        try:
            from alicization.addressee.short_answer import is_short_answer
            from alicization.addressee.repeat import norm
            from alicization.turn.repair_opener import repair_opener
            from alicization.turn.stop_intent import hold_intent
            if info and (info.get("stop_phrase") or info.get("list_interrupt")):
                return None
            if text and hold_intent(text) is not None:
                return None
            if is_short_answer(text):
                return None
            if text and repair_opener(text) is not None:
                return None                      # a quiet self-repair opener (「不对」「あ、ごめん」) is said to her
            if text:
                t = norm(text)
                if t and any(n and n in t for n in (norm(x) for x in self._addr_names(text_language(text)))):
                    return None                  # her name anywhere in the words: said to her
            level = _level_db(audio)
            if level is None or not a.levels:
                return None
            rel = round(level - float(np.median(a.levels)), 1)
            q_any = [q for q in (a.cfg.speaker.quieter_db, a.cfg.speaker.quieter_db_main) if q is not None]
            if not q_any or rel > -min(q_any):
                return None                      # not quiet enough for either label: no voice match needed
            vs, ve = voiced_span(audio)
            voiced_s = max(0, ve - vs) / UPLINK_RATE
            label, sim = "unknown", None
            if a.profile.ready and not a.encoder.error and voiced_s >= a.cfg.speaker.min_voiced_s:
                emb, _ = await a.encoder.embed(audio, a.cfg.speaker.crop_s)
                if emb is None:
                    return None                  # I2.4: encoder timeout/error must never suppress barge-in as background
                m = a.profile.match(emb, voiced_s=voiced_s, min_voiced_s=a.cfg.speaker.min_voiced_s)
                label, sim = m.label, m.sim
            q = self._addr_quiet_threshold(label)
            if q is None or rel > -q:
                return None
            return {"level_rel_db": rel, "threshold_db": q, "label": label,
                    "speaker_sim": None if sim is None else round(sim, 4), "text": text}
        except Exception:  # noqa: BLE001 - never block the barge-in on an error here
            log.exception("addressee: quiet overlap check failed")
            return None

    def _addr_lone_filler(self, st: AddrTurn, text: str) -> bool:
        """(lone_filler) rule lone_filler: the words are only a non-lexical filler (addressee/filler.py), she has said
        nothing in this session (her_prev empty) and is not speaking. Any input language."""
        if not self._addr.cfg.lone_filler.enabled or st.her_prev or st.during_her:
            return False
        from alicization.addressee.filler import is_filler
        return is_filler((st.join_text + text) if st.joined else text)

    async def _addr_run(self, st: AddrTurn) -> None:
        a = self._addr
        timed_out = False
        why_timeout = ""
        try:
            left = a.cfg.no_transcript_ms / 1000.0 - (time.monotonic() - st.t0)
            try:
                await asyncio.wait_for(st.got_transcript.wait(), timeout=max(0.0, left))
            except asyncio.TimeoutError:
                timed_out, why_timeout = True, "no_transcript"
            if not timed_out:
                while not (st.spk_task.done() and self._addr_judge_ready(st) and self._addr_conf_ready(st)):
                    rem = self._addr_deadline(st) - time.monotonic()
                    if rem <= 0:
                        timed_out, why_timeout = True, "deadline"
                        break
                    st.changed.clear()
                    if st.spk_task.done() and self._addr_judge_ready(st) and self._addr_conf_ready(st):
                        break
                    try:
                        await asyncio.wait_for(st.changed.wait(), timeout=rem)
                    except asyncio.TimeoutError:
                        pass
            await self._addr_decide(st, timed_out, why_timeout)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - never block a reply on a bug here
            log.exception("addressee run failed")
            if not st.decided.is_set():
                st.decision = {"decision": "respond", "rule": "error", "error": str(e)}
                st.decided.set()

    def _addr_deadline(self, st: AddrTurn) -> float:
        """When the verdict is due: wait_ms (wait_ms_held with a held reply) after the judge was sent; a judge not sent
        yet (judge_start first_clause) is sent judge_start_max_ms after the transcript at the latest; no words: after
        the transcript."""
        c = self._addr.cfg
        if st.t_judge_start is not None:
            base = st.t_judge_start
        elif (st.text or (st.audio_mode and not st.skip_audio_judge)) and st.judge_mode == "first_clause":
            base = st.t_transcript + c.judge_start_max_ms / 1000.0
        else:
            base = st.t_transcript
        wait = c.wait_ms_held if (st.held and c.wait_ms_held is not None) else c.wait_ms
        return base + wait / 1000.0

    def _addr_match(self, st: AddrTurn) -> SpeakerMatch:
        a = self._addr
        if st.spk_task is None or not st.spk_task.done():
            return SpeakerMatch("unknown", reason="pending")
        return a.profile.match(st.emb, voiced_s=st.voiced_s, min_voiced_s=a.cfg.speaker.min_voiced_s)

    @staticmethod
    def _addr_result(task: asyncio.Task | None) -> tuple[float | None, dict[str, Any]] | None:
        if task is None or not task.done() or task.cancelled() or task.exception() is not None:
            return None
        return task.result()

    async def _addr_decide(self, st: AddrTurn, timed_out: bool, why_timeout: str) -> None:
        a = self._addr
        now = time.monotonic()
        match = self._addr_match(st)
        fix_r, raw_r = self._addr_result(st.fix_task), self._addr_result(st.raw_task)
        judged = fix_r if fix_r is not None else raw_r
        source = "fixed" if fix_r is not None else (("audio" if st.audio_mode else "raw") if raw_r is not None else None)
        p, jinfo = (judged if judged is not None else (None, {}))
        text = (st.fixed or st.text) if source != "raw" else st.text
        if source is None:
            text = st.fixed or st.text
        has_audio = bool(st.audio_mode and st.audio is not None and len(st.audio) > 0)
        judge_timed_out = bool(st.text or (has_audio and not st.skip_audio_judge)) and p is None and (timed_out or (judged is None))
        has_words = bool(text) or has_audio
        resays = a.repeat.hits
        eff_th = (
            dataclasses.replace(
                a.cfg.thresholds,
                strict_p=a.cfg.audio_strict_p,
                strict_p_after_resay=a.cfg.audio_strict_p,
                strict_p_idle_main=None,
            )
            if st.audio_mode
            else a.cfg.thresholds
        )
        strict = eff_th.strict(resays)
        level = _level_db(st.audio)
        if st.joined is not None and st.join_level is not None:
            level = st.join_level if level is None else max(level, st.join_level)
        main_level = float(np.median(a.levels)) if a.levels else None
        level_rel = None if (level is None or main_level is None) else round(level - main_level, 1)
        spk_thr, _band, spk_mode = a.profile.session_threshold()     # as this turn was matched (before it is learned)
        label = match.label
        if (a.cfg.speaker.louder_db is not None and label in ("other", "uncertain") and level_rel is not None
                and level_rel >= a.cfg.speaker.louder_db):
            label = "louder"         # not the profile's voice, but louder than the main speaker: at the device
        rep = None
        downgraded = False
        downgrade_ev: dict[str, Any] | None = None
        insisted = a.cfg.repeat.register_voice and match.label == "other"   # (repeat.register_voice)
        if st.forced:
            addressed, rule, register = True, "user_asked", insisted
        elif self._addr_low_conf(st):
            # (asr_conf) the ear was not sure of these words (noise it read words into): not said to her
            addressed, rule, register = False, "low_asr_conf", False
        elif self._addr_no_words(st):
            # (asr_conf.ignore_empty) no words at all, and she has not said anything yet: nothing to answer
            addressed, rule, register = False, "no_words", False
        elif self._addr_lone_filler(st, text):
            # (lone_filler) before "say it again" / repair / the content judge: repeating 「嗯」 must not pass as a resay
            addressed, rule, register = False, "lone_filler", False
        elif self._addr_background_level(match.label, level_rel, st, text):
            # (speaker.quieter_db) a much quieter voice than the user's, not theirs: the background (a TV), not to her;
            # before "say it again": the background repeating itself must not pass as a resay
            addressed, rule, register = False, "background_level", False
        else:
            lang = text_language(text)
            rep = a.repeat.check(now, text, st.emb, self._addr_names(lang), st.merged_from) if bool(text) else None
            if rep is not None:
                addressed, rule, register = True, "resay_pass", insisted
            elif self._addr_repair_pass(text, match.label):
                addressed, rule, register = True, "repair_pass", False
            else:
                wmq = a.cfg.speaker.weak_main_quiet
                if (wmq and wmq.get("enabled") and not a.cfg.multi_party
                        and match.label == "main" and spk_mode == "cold" and st.during_her
                        and match.sim is not None and match.sim < float(wmq["sim_cap"])
                        and level_rel is not None and a.cfg.speaker.quieter_db is not None
                        and level_rel <= -a.cfg.speaker.quieter_db):
                    # V26 M-B2: cold-start weak-main match that is >= quieter_db quieter while she is speaking /
                    # holding a reply. Soft-downgrade to "uncertain" (after background_level, so never hard-blocked),
                    # keeping short answers, repair openers, and her name exempt.
                    from alicization.addressee.repeat import norm as _norm
                    from alicization.addressee.short_answer import is_short_answer
                    from alicization.turn.repair_opener import repair_opener
                    words = (st.join_text + text) if st.joined else text
                    t_norm = _norm(words) if words else ""
                    named = bool(t_norm and any(n and n in t_norm for n in (_norm(x) for x in self._addr_names(lang))))
                    if not is_short_answer(words) and not (words and repair_opener(words) is not None) and not named:
                        label = "uncertain"
                        downgraded = True
                        downgrade_ev = {
                            "turn_id": st.turn_id, "raw_label": match.label, "effective_label": label,
                            "speaker_sim": round(match.sim, 4), "sim_cap": float(wmq["sim_cap"]),
                            "level_rel_db": level_rel, "quieter_db": a.cfg.speaker.quieter_db,
                            "speaker_mode": spk_mode, "during_her": st.during_her,
                        }
                addressed, rule, register = fuse_decide(
                    label, p, has_words=has_words, judge_timed_out=judge_timed_out,
                    multi_party=a.cfg.multi_party, th=eff_th, resays=resays, her_prev=bool(st.her_prev),
                    require_her_prev=a.cfg.judge.require_her_prev, idle=not st.during_her,
                    clarify=eff_th.clarify_pass and self._addr_clarify(st))
        held = getattr(self, "_held", None) is not None
        held_ref = getattr(self, "_held", None)     # (resume_evidence: the hold may go / change during the look)
        resume_why = None
        held_text = (st.join_text + text) if st.joined else text     # (both pieces of a joined turn)
        if addressed:
            decision = "respond"
            if held:
                # said to her while a reply is held: the resume side's own rule decides between a backchannel she
                # talks on over and a real turn (core/resume.py _resume_default_rule), or pure-audio 3-way probs
                decision, resume_why = self._addr_held_rule(st, held_text, jinfo)
                if getattr(self, "_ovl2", None) is not None:   # controller.overlap2: the second look on held turns
                    decision, resume_why = await self._ovl2_t1(
                        {"turn_id": st.turn_id, "text": text, "status": "ok" if text else (st.status or "empty"),
                         "language": text_language(text)}, self._held, decision, resume_why)
        else:
            decision = "resume" if held else "ignore"
        if (held and decision == "resume" and not st.joined_into
                and getattr(self, "_resume_evidence_gate", None) is not None):
            # controller.resume.resume_evidence: talking her on needs strong evidence (pass-through when off). The
            # evidence reads both pieces of a joined turn, the earlier piece's words fetched now (they may have come
            # after the judge ran, or the judge never ran for a piece without words); only the gate sees this text
            ev_text = text
            if st.joined is not None and (not text or st.turn_id not in (getattr(self, "_split_req_audio", None) or {})):
                # (_split_request_audio: the request carried both pieces' audio, this turn's words are both already -
                # unless it has none: then the earlier piece's words are all there is)
                prev = a.turns.get(st.joined)
                jt = ((prev.fixed or prev.text) if prev is not None else "") or st.join_text
                ev_text = (jt.strip() + text) if jt else text
            decision, resume_why = self._resume_evidence_gate(
                st.turn_id, ev_text, decision, resume_why, addressed=addressed, rule=rule, speaker=match.label,
                status="ok" if ev_text else (st.status or "empty"), joined=bool(st.joined),
                language=text_language(ev_text), held_gone=getattr(self, "_held", None) is not held_ref)
        if decision == "resume" and a.cfg.split.piece_set_resume and not st.joined_into:
            # (split.piece_set_resume) every way to "talk on" passes the evidence check of all pieces of this
            # interruption: the addressed branch, the not-addressed one and the second look's verdict alike
            decision, resume_why = await self._split_piece_set(st, decision, resume_why or rule, addressed=addressed)
        ms = lambda t: round((t - st.t0) * 1000, 1) if t is not None else None  # noqa: E731
        st.decision = {
            "turn_id": st.turn_id, "decision": decision, "addressed": addressed, "rule": rule,
            "p_addressed": None if p is None else round(p, 5), "judge_source": source, "judge_text": text,
            "judge_ms": jinfo.get("ms"), "judge_error": jinfo.get("error"),
            **({"audio_probs": jinfo["audio_probs"]} if jinfo.get("audio_probs") else {}),
            **({"audio_mode": True} if st.audio_mode else {}),
            "p_raw": None if raw_r is None or raw_r[0] is None else round(raw_r[0], 5),
            "speaker": label if downgraded else match.label, "speaker_sim": None if match.sim is None else round(match.sim, 4),
            **({"speaker_raw": match.label, "speaker_downgraded": True} if downgraded else {}),
            "speaker_sim_known": None if match.sim_known is None else round(match.sim_known, 4),
            "speaker_reason": match.reason or None, "speaker_ms": st.spk_info.get("ms"),
            "speaker_threshold": round(spk_thr, 4), "speaker_mode": spk_mode,
            "speaker_error": st.spk_info.get("error"), "voiced_s": round(st.voiced_s, 3),
            "profile_ready": a.profile.ready, "her_prev": bool(st.her_prev), "during_her": st.during_her,
            "held": held, "strict_threshold": strict, "resays": resays, "multi_party": a.cfg.multi_party,
            "timed_out": timed_out, "timeout_reason": why_timeout or None, "transcript_status": st.status,
            "t_transcript_ms": ms(st.t_transcript), "t_fixed_ms": ms(st.t_fixed), "decided_ms": ms(now),
            "judge_start": st.judge_start_why, "t_judge_start_ms": ms(st.t_judge_start),
            "since_transcript_ms": round((now - st.t_transcript) * 1000, 1) if st.t_transcript else None,
            "level_db": level, "level_rel_db": level_rel, **({"joined": st.joined} if st.joined else {}),
            **({"repeat": rep} if rep else {}), **({"resume_rule": resume_why} if resume_why else {}),
            **(self._addr_conf_fields(st, now) if a.cfg.asr_conf.enabled else {}),
            **({"quieter_db": a.cfg.speaker.quieter_db} if a.cfg.speaker.quieter_db is not None else {}),
            **({"background_level_exempt": st.bg_exempt} if st.bg_exempt else {}),
        }
        self._ep("on_proposal", st.turn_id, dict(st.decision, **({"superseded_by": st.joined_into}
                                                                 if st.joined_into is not None else {})))
        if st.joined_into is not None:
            # (split.joint_verdict) a later piece took this one in: that piece's verdict covers both; this one's own
            # verdict is only logged (no dropping, learning or "say it again" bookkeeping of its own)
            st.decision["superseded_by"] = st.joined_into
            st.decided.set()
            with contextlib.suppress(Exception):
                await self._emit("addressee.decision", **st.decision)
            return
        st.decided.set()
        if rep is not None:
            a.repeat.hit()
        # (a voice let through only for being louder or weak-main downgraded teaches nothing)
        learn = not (label == "louder" and rule not in ("resay_pass", "user_asked")) and not downgraded
        # the local actions first (history, memory retraction), the events after, best effort: a closed socket must
        # not skip a retraction
        await self._addr_act(st, decision, addressed, register, match, level, text, p, rule, learn=learn,
                             emit=False)
        self._ep("on_acted", st.turn_id, st.decision, pause=str(resume_why or "").startswith("stop"))
        self._split_settle_pauses([x for x in (st.joined, st.turn_id) if x], addressed)
        with contextlib.suppress(Exception):
            if downgrade_ev is not None:
                await self._emit("addressee.speaker_downgrade", **downgrade_ev)
            if timed_out:
                await self._emit("addressee.timeout", turn_id=st.turn_id, reason=why_timeout,
                                 speaker_done=bool(st.spk_task and st.spk_task.done()),
                                 judge_done=self._addr_judge_ready(st))
            await self._emit("addressee.decision", **st.decision)
            await self._addr_act_events(st, decision, text, p, rule, match)
        if decision == "respond" and addressed:
            with contextlib.suppress(Exception):
                await self._split_restore_late(st)

    def _addr_conf_fields(self, st: AddrTurn, now: float) -> dict[str, Any]:
        """(asr_conf) what addressee.decision logs about the confidence (only with the rule on)."""
        c = st.conf
        status = "not_asked" if not st.conf_expected else ("missing" if c is None else c.get("status"))
        out = {"asr_conf_status": status, "mean_logprob": None if c is None else c.get("mean_logprob"),
               "asr_conf_theta": self._addr.cfg.asr_conf.theta_auto,
               "asr_conf_language": None if c is None else c.get("language"),
               "t_asr_conf_ms": round((st.t_conf - st.t0) * 1000, 1) if st.t_conf is not None else None}
        if self._addr.cfg.asr_conf.wants_all:
            out["asr_conf_words"] = None if c is None else c.get("words")
        if self._addr.cfg.asr_conf.joined and st.joined is not None:
            out["asr_conf_joined"] = self._addr_conf_value(self._addr.turns.get(st.joined))
        return out

    async def _split_restore_late(self, st: AddrTurn) -> None:
        """restore_cancelled, the other order: the turns after ``st`` that cancelled its reply before any sound were all
        rejected while ``st``'s own verdict was still out (the restore looked then and found no verdict): now that it
        is said to her, the same check runs once more against the latest of them."""
        a = self._addr
        if a is None or not a.cfg.split.restore_cancelled:
            return
        ids = list(a.turns)
        if st.turn_id not in ids:
            return
        later = ids[ids.index(st.turn_id) + 1:]
        if not later:
            return
        for x in later:
            t = a.turns[x]
            if not t.decided.is_set() or (t.decision or {}).get("addressed") is not False:
                return
            if x not in a.dropped and x not in self._echo_dropped:
                return
        if self._split_restore_target(later[-1]) is st:
            await self._split_restore(st, later[-1])

    def _addr_clarify(self, st: AddrTurn) -> bool:
        """addressee.thresholds.clarify_pass: her previous line asked the user to say it again / which one / whether X,
        or a correction question of controller.repair is waiting for its answer."""
        if asks_clarification(st.her_prev):
            return True
        rp = getattr(self, "_repair", None)
        pend = rp.store.get() if rp is not None else None
        return bool(pend is not None and getattr(pend, "ask", None))

    def _addr_repair_pass(self, text: str, speaker: str) -> bool:
        """addressee.repair_pass (with controller.repair on): an explicit correction form is said to her - from the main
        speaker or an unknown voice always, from another voice only while a request is pending (the voice rule on
        short synthetic / far-field corrections called the user another speaker in the full-scenario runs)."""
        rp = getattr(self, "_repair", None)
        if not self._addr.cfg.repair_pass or rp is None or not text:
            return False
        if speaker == "other" and rp.store.get() is None:
            return False
        from alicization.repair.detect import explicit
        return explicit(text, None) is not None

    def _addr_held_rule(self, st: AddrTurn, text: str, jinfo: dict[str, Any] | None = None) -> tuple[str, str]:
        """An addressed turn while a reply is held: (resume | respond, why) by the resume side's default rule,
        or by the 3-way audio probabilities in pure-audio zero-ASR mode."""
        if st.audio_mode and not text:
            ap = (jinfo or {}).get("audio_probs")
            if isinstance(ap, dict):
                pa = float(ap.get("backchannel", 0.0))
                pc = float(ap.get("interrupt", 0.0))
                if pa > pc and pa >= self._addr.cfg.audio_backchannel_p:
                    return "resume", "audio_backchannel"
            return "respond", "audio_addressed"
        fn = getattr(self, "_resume_default_rule", None)
        if fn is None:
            return "respond", "no_resume_rule"
        info = {"text": text, "status": "ok" if text else (st.status or "empty"), "language": text_language(text),
                "speech_ms": st.voiced_s * 1000.0, "audio_s": len(st.audio) / UPLINK_RATE}
        try:
            return fn(info, self._held)
        except Exception as e:  # noqa: BLE001
            return "respond", f"rule_error:{type(e).__name__}"

    async def _addr_act(self, st: AddrTurn, decision: str, addressed: bool, register: bool, match: SpeakerMatch,
                        level: float | None, text: str, p: float | None, rule: str, learn: bool = True,
                        emit: bool = True) -> None:
        """Bookkeeping at the decision; cancelling the reply, dropping the turn and resuming are the resume side's
        (core/resume.py _t1_apply, through the hook). ``emit=False``: the local part only (the events follow from
        ``_addr_act_events``)."""
        a = self._addr
        if decision == "respond":
            if learn:
                self._addr_learn_voice(st, match, register, level)
            if st.joined is not None and st.joined in a.uncommitted:
                a.uncommitted.discard(st.joined)
                item = next((h for h in self.session.history if h.role == "user" and h.turn_id == st.joined), None)
                if item is not None and self.session.on_commit is not None:
                    self.session.on_commit(item)      # the joined piece's words, written for the request: now accepted
            return
        if st.joined is not None:
            a.uncommitted.discard(st.joined)
        resp = self.session.current_response
        if resp is not None and resp.turn_id == st.turn_id and resp.first_audio_sent_at is not None:
            st.too_late = True
            if emit:
                await self._addr_act_events(st, decision, text, p, rule, match)
            return
        link = getattr(self, "earfix_link", None)
        for tid in ([st.joined] if st.joined else []) + [st.turn_id]:   # (split.joint_verdict: both pieces)
            a.dropped.add(tid)
            self._echo_dropped.add(tid)          # history / transcript / earfix fix_later all honour it (at once)
            self.session.drop_user_turn(tid)
            if link is not None and getattr(link, "_pending", None) == tid:
                link._pending = None             # no background learning on a turn that was not said to her
            if tid == st.joined and getattr(self, "harness", None) is not None:
                # the earlier piece was committed (memory working log) when it was taken for said to her
                self.harness.retract_memory_turn(tid)
            if getattr(self, "_ovl2", None) is not None:
                self._ovl2_retract_source(tid)   # (a remark written from it while she was speaking)
        a.repeat.note_ignored(time.monotonic(), text, st.emb, st.turn_id)
        if st.joined and st.join_audio is not None:
            # (split.joint_verdict) "answer this" replays both pieces: their audio, words and turn ids
            gap = np.zeros(int(0.3 * UPLINK_RATE), np.float32)
            audio = np.concatenate([st.join_audio, gap, np.asarray(st.audio, np.float32)])
            a.ignored[st.turn_id] = (audio, st.voiced_s * 1000.0, (st.join_text + text), [st.joined, st.turn_id])
        else:
            a.ignored[st.turn_id] = (st.audio, st.voiced_s * 1000.0, text, [st.turn_id])
        while len(a.ignored) > a.cfg.keep_ignored:
            a.ignored.popitem(last=False)
        if emit:
            await self._addr_act_events(st, decision, text, p, rule, match)

    async def _addr_act_events(self, st: AddrTurn, decision: str, text: str, p: float | None, rule: str,
                               match: SpeakerMatch) -> None:
        if decision == "respond":
            return
        if getattr(st, "too_late", False):
            await self._emit("addressee.too_late", turn_id=st.turn_id, decision=decision)
            return
        dec = st.decision or {}
        downgraded = bool(dec.get("speaker_downgraded"))
        await self._emit("turn.not_addressed", turn_id=st.turn_id, text=st.text, model_text=st.fixed,
                         decision=decision, rule=rule, p_addressed=None if p is None else round(p, 5),
                         speaker=dec.get("speaker", match.label) if downgraded else match.label,
                         speaker_sim=None if match.sim is None else round(match.sim, 4),
                         **({"speaker_raw": match.label, "speaker_downgraded": True} if downgraded else {}),
                         **({"joined": st.joined} if st.joined else {}),
                         **({"mean_logprob": (st.conf or {}).get("mean_logprob"),
                             "asr_conf_theta": self._addr.cfg.asr_conf.theta_auto} if rule == "low_asr_conf" else {}),
                         **({"level_rel_db": (st.decision or {}).get("level_rel_db"),
                             "quieter_db": self._addr.cfg.speaker.quieter_db} if rule == "background_level" else {}),
                         **({"label": match.label, "quieter_db_main": self._addr.cfg.speaker.quieter_db_main}
                            if rule == "background_level" and self._addr.cfg.speaker.quieter_db_main is not None
                            else {}))
    def _addr_learn_voice(self, st: AddrTurn, match: SpeakerMatch, register: bool, level: float | None) -> None:
        """An answered turn of >= min_voiced_s: the first one is the profile (whole turn), later main-speaker turns
        update it (EMA); a voice answered as another speaker is registered."""
        a = self._addr
        if st.voiced_s < a.cfg.speaker.min_voiced_s or a.encoder.error:
            return
        if st.joined is not None:
            return                               # (split.joint_verdict: the voice is of both pieces, learn nothing)
        a.profile.note_answered(match)           # speaker.calibrate: this session's evidence
        kind = None
        if not a.profile.ready and match.reason == "no_profile":
            kind = "main"
        elif match.label == "main" and (match.sim is None or match.sim >= a.cfg.speaker.threshold):
            kind = "main"                        # (a turn that is "main" only by the session's lower threshold is not)
        elif register or match.label == "known":
            kind = "other"
        # the main speaker's loudness baseline (speaker.louder_db) learns from every main-speaker turn, also one let in
        # only by the session's lower threshold; the profile itself only from turns at or above the global threshold
        if level is not None and (kind == "main" or (match.label == "main" and not register)):
            a.levels.append(level)
            del a.levels[:-10]
        if kind is None:
            return

        async def run() -> None:
            e, info = await a.encoder.embed(st.audio, a.cfg.speaker.profile_crop_s)
            if e is None:
                return
            if kind == "main":
                a.profile.update_main(e)
                self.session.log("addressee.profile", turn_id=st.turn_id, update="main", ms=info.get("ms"),
                                 **a.profile.summary())
            else:
                idx = a.profile.add_other(e)
                self.session.log("addressee.profile", turn_id=st.turn_id, update="other", speaker_index=idx,
                                 ms=info.get("ms"), **a.profile.summary())

        t = asyncio.create_task(run())
        self._settle_tasks.add(t)
        t.add_done_callback(self._settle_tasks.discard)

    # ------------------------------------------------------------------ waits used by the reply path
    async def _addr_gate(self, resp: Any, epoch: int) -> None:
        """TTS pump, before a reply's first audio frame: wait for this turn's decision (bounded). A decision to drop
        the reply cancels the pump from the run task."""
        if self._addr is None or getattr(resp, "kind", "user") != "user":
            return
        st = self._addr.turns.get(resp.turn_id)
        if st is None or st.decided.is_set():
            return
        st.no_more_fix = True        # the brain sends transcript_fixed before any reply text: none is coming now
        self._addr_start_judge(st, "needed")     # (judge_start first_clause and still not sent)
        st.changed.set()
        t0 = time.monotonic()
        try:
            await asyncio.wait_for(st.decided.wait(), timeout=self._addr.cfg.gate_cap_ms / 1000.0)
        except asyncio.TimeoutError:
            log.warning("addressee gate cap reached for %s", st.turn_id)
        st.gate_waited_ms = round((time.monotonic() - t0) * 1000, 1)
        if st.gate_waited_ms >= 1.0:
            await self._emit("addressee.wait", turn_id=st.turn_id, response_id=resp.response_id, ms=st.gate_waited_ms)

    async def _addr_wait_decided(self, turn_id: str | None, start_judge: bool = True) -> None:
        """Before committing a turn's transcript or running its tool calls: wait for its decision (bounded).
        ``start_judge`` False (the resume side's T1 step, which only waits): a judge that judge_start first_clause
        still holds back is not sent because of this wait."""
        st = self._addr.turns.get(turn_id) if (self._addr is not None and turn_id) else None
        if st is None or st.decided.is_set():
            return
        st.no_more_fix = True
        if start_judge:
            self._addr_start_judge(st, "needed")
        st.changed.set()
        try:
            await asyncio.wait_for(asyncio.shield(st.decided.wait()), timeout=self._addr.cfg.gate_cap_ms / 1000.0)
        except asyncio.TimeoutError:
            pass

    def _addressee_transcript(self, turn_id: str) -> tuple[str, str | None, str, str]:
        """For the resume side's T1 step: (text, language, status ok | unclear | empty | timeout, source)."""
        st = self._addr.turns.get(turn_id) if self._addr is not None else None
        if st is None or st.status is None:
            return "", None, "timeout", "addressee"
        text = st.fixed or st.text
        return text, text_language(text), st.status, "addressee"

    def _addr_is_dropped(self, turn_id: str | None) -> bool:
        return self._addr is not None and turn_id in self._addr.dropped

    # ------------------------------------------------------------------ addressee.split: one sentence, two pieces
    def _split_audible(self, turn_id: str) -> bool:
        """Some reply of hers to ``turn_id`` has made a sound."""
        return any(r.turn_id == turn_id and r.first_audio_sent_at is not None
                   for r in list(self.session.responses.values())[-8:])

    @staticmethod
    def _split_weak(d: dict[str, Any]) -> bool:
        """The verdict had no voice of its own: too short / no profile (unknown), the uncertain band, or only the
        "louder" rule."""
        return d.get("speaker") in ("unknown", "uncertain") or d.get("rule") == "speaker_louder_pass"

    def _split_prev(self, st: AddrTurn, start_sample: int | None) -> AddrTurn | None:
        """The turn just before ``st`` when it was said to her, kept, its reply made no sound, and ``st`` began at most
        split.window_s after it ended."""
        a = self._addr
        prev = next(reversed(a.turns.values()), None) if a.turns else None
        if prev is None or prev is st:
            return None
        if prev.decision is None:
            # not decided yet (its verdict comes after this turn began): only a piece too short for a voice verdict,
            # whose verdict is then sure to have no voice of its own
            if prev.voiced_s >= a.cfg.speaker.min_voiced_s:
                return None
        elif not prev.decision.get("addressed"):
            return None
        if prev.turn_id in a.dropped or prev.turn_id in self._echo_dropped or self._split_audible(prev.turn_id):
            return None
        if prev.forced or st.forced:             # ("answer this" replays are never joined)
            return None
        if start_sample is None or prev.end_sample is None:
            return None
        if (start_sample - prev.end_sample) / UPLINK_RATE > a.cfg.split.window_s:
            return None
        return prev

    def _split_join(self, st: AddrTurn, ev: Any) -> None:
        """joint_verdict: join the earlier piece when its own verdict had no voice evidence (else the two are judged
        apart and restore_cancelled may give the earlier one its reply back)."""
        prev = self._split_prev(st, getattr(ev, "turn_start_sample", None))
        if prev is None or prev.joined is not None or (prev.decision is not None and not self._split_weak(prev.decision)):
            return
        st.joined = prev.turn_id
        prev.joined_into = st.turn_id            # (its own verdict no longer acts: this turn's covers both)
        st.join_audio = np.asarray(prev.audio, np.float32)
        st.join_text = (prev.fixed or prev.text or "").strip()
        st.join_level = _level_db(prev.audio)
        # the voiced part of each piece (the encoder crops from the start: trailing silence of piece 1 would leave
        # piece 2 out)
        parts = []
        for x in (prev.audio, st.audio):
            x = np.asarray(x, np.float32)
            a0, b0 = voiced_span(x)
            parts.append(x[a0:b0] if b0 > a0 else x)
        st.voice_audio = np.concatenate(parts)
        st.voiced_s = st.voiced_s + prev.voiced_s
        self.session.log("addressee.split_join", turn_id=st.turn_id, joined=prev.turn_id, join_text=st.join_text,
                         voiced_s=round(st.voiced_s, 3))

    async def _split_piece_set(self, st: AddrTurn, decision: str, why: str,
                               addressed: bool = True) -> tuple[str, str]:
        """See ``_split_piece_set_inner``. "No talk-on" and "answer this turn" are two things: for a turn not said
        to her the old draft is held back (the hold is dropped at the resumption) while the turn itself stays
        dropped - it is never answered because another piece was a real turn."""
        dec, w = await self._split_piece_set_inner(st, decision, why, addressed)
        if dec == "respond" and not addressed:
            h = getattr(self, "_held", None)
            if isinstance(h, dict):
                h["no_talk_on"] = w
            self.session.log("addressee.piece_set_held_back", turn_id=st.turn_id, why=w)
            return decision, f"{w}:held_back"
        return dec, w

    async def _split_piece_set_inner(self, st: AddrTurn, decision: str, why: str,
                                     addressed: bool = True) -> tuple[str, str]:
        """addressee.split.piece_set_resume: she talks on only on positive evidence from every piece of this
        interruption (the turns since the hold): each one either heard (non-empty words) and not a real turn, a
        pause or a stop, or judged not said to her. A piece whose words or verdict are still on their way is
        waited for, up to the hold's deadline (hold start + gate_cap_ms). Words and verdicts are kept apart: a piece
        with words but no verdict yet still counts as words. No words in any piece = noise (she talks on, as
        before); words and no-words mixed = not a backchannel (a real turn). A verdict another piece's joint
        verdict overruled (``joined_into``) is not evidence."""
        from alicization.turn.stop_intent import hold_intent
        a = self._addr
        h = getattr(self, "_held", None)
        t_hold = h.get("t_mono") if isinstance(h, dict) else None
        if t_hold is None:
            return decision, why
        live_confirmed = [t for t in (h.get("await_audio") or [])
                          if t in a.turns and a.turns[t].joined_into is None]
        if live_confirmed:
            # a real turn was already confirmed over this hold (a "respond" kept the draft until the new reply's first
            # sound): a later backchannel does not talk her on
            self.session.log("addressee.piece_set", turn_id=st.turn_id, by="hold", decision="respond")
            return "respond", "piece_set:confirmed"
        deadline = t_hold + a.cfg.gate_cap_ms / 1000.0
        t_start = time.monotonic()
        while True:
            sibs = [x for x in a.turns.values() if x is not st and x.joined_into != st.turn_id
                    and t_hold - 0.05 <= x.t0 <= st.t0]
            words = nowords = other = 0
            pending = undecided = 0
            for x in sibs + [st]:
                text = (x.fixed or x.text or "").strip()
                if x is st and st.joined is not None and st.join_text:
                    text = (st.join_text + text).strip()
                kind = hold_intent(text) if text else None
                own = (x.decision or {}) if (x is not st and x.joined_into is None and x.decided.is_set()) else None
                pause_valid = ((addressed or st.joined is not None) if x is st
                               else (own is not None and own.get("addressed") is not False) or x.joined_into is not None)
                if kind is not None and pause_valid:
                    self.session.log("addressee.piece_set", turn_id=st.turn_id, by=x.turn_id, decision="respond",
                                     pause=kind)
                    return "respond", f"piece_set:{kind}:{x.turn_id}"
                if own is not None and own.get("decision") == "respond":
                    self.session.log("addressee.piece_set", turn_id=st.turn_id, by=x.turn_id, decision="respond")
                    return "respond", f"piece_set:{x.turn_id}"
                not_to_her = (not addressed) if x is st else (own is not None and own.get("addressed") is False)
                heard = x.t_transcript is not None or x.late_text or bool(text)
                complete = x is st or x.joined_into is not None or x.decided.is_set()
                if not heard or not complete:
                    pending += 1
                if not_to_her:
                    other += 1
                elif text:
                    words += 1
                    undecided += 0 if complete else 1
                else:
                    nowords += 1
            now = time.monotonic()
            if pending and now < deadline:
                await asyncio.sleep(min(0.03, deadline - now))
                continue
            waited = round((now - t_start) * 1000, 1)
            if words and not nowords and undecided:
                # words whose verdict never came: no evidence of a backchannel
                self.session.log("addressee.piece_set", turn_id=st.turn_id, by=None, decision="respond",
                                 undecided=undecided, waited_ms=waited)
                return "respond", "piece_set:undecided"
            if words and not nowords:
                if waited or pending:
                    self.session.log("addressee.piece_set", turn_id=st.turn_id, by=None, decision=decision,
                                     waited_ms=waited, pending=pending)
                return decision, why
            if not words and nowords and not pending:
                # nothing heard in any piece (cough / noise): as before
                self.session.log("addressee.piece_set", turn_id=st.turn_id, by=None, decision=decision, noise=True,
                                 waited_ms=waited)
                return decision, why
            if not words and not nowords:
                return decision, why                # (only voices not to her)
            if not words and pending:
                # the deadline with pieces still without words: counted as no words (noise)
                self.session.log("addressee.piece_set", turn_id=st.turn_id, by=None, decision=decision, noise=True,
                                 pending=pending, waited_ms=waited)
                return decision, why
            self.session.log("addressee.piece_set", turn_id=st.turn_id, by=None, decision="respond", mixed=True,
                             words=words, nowords=nowords, pending=pending, waited_ms=waited)
            return "respond", "piece_set:mixed"

    def _split_fill_history(self, turn_id: str) -> None:
        """Before a request is built: an earlier user turn that was judged said to her and whose words came in its own
        (now cancelled) request's early transcript, but not yet into the history, goes into the history now - a
        question followed at once by 「そうだね」 must not reach the brain as 「そうだね」 alone."""
        a = self._addr
        for h in list(self.session.history):
            if h.role != "user" or h.turn_id == turn_id or (h.text or "").strip():
                continue
            st = a.turns.get(h.turn_id)
            if st is None or not st.decided.is_set() or not (st.decision or {}).get("addressed"):
                continue
            if st.joined_into is not None or h.turn_id in self._echo_dropped:
                continue
            words = (st.fixed or st.text or "").strip()
            if words:
                self.session.set_transcript(h.turn_id, words)
                self.session.log("addressee.history_filled", turn_id=h.turn_id, for_turn=turn_id)

    # ------------------------------------------------------------------ split.pending_wait_ms (V23-S)
    def _split_pending_on(self) -> bool:
        a = self._addr
        return a is not None and a.cfg.split.pending_wait_ms > 0

    def _split_own_verdict(self, st: AddrTurn) -> bool:
        """A piece with a voice of its own: ``_split_prev`` does not let a later piece take it in while its verdict is
        out (a shorter piece is joined instead, and the join waits for its words itself). Only such pieces are
        "pending": a short piece's verdict is not hurried (judged alone before the next piece ends it could be
        rejected on its own, which the joint verdict would not do)."""
        return st.voiced_s >= self._addr.cfg.speaker.min_voiced_s

    def _split_went_on(self, turn_id: str) -> bool:
        """The latest reply to ``turn_id`` went before any sound because the user went on talking."""
        rs = [r for r in list(self.session.responses.values())[-8:] if r.turn_id == turn_id]
        if not rs:
            return False
        last = rs[-1]
        return ((last.cancel_reason or "").split(":", 1)[0] in USER_WENT_ON and last.first_audio_sent_at is None
                and getattr(last, "kind", "user") == "user")

    def _split_reply_gone(self, resp: Any, reason: str) -> None:
        """_cancel_generation (split.pending_wait_ms): the reply to a turn went before any sound because the user went
        on talking, and the turn's own verdict is still out. The next piece's request will want that verdict
        (``_split_wait_pending``), so it is fetched now: the ear's late transcription leaves its poll at once, and
        with the early transcript already in the content judge is sent now."""
        if not self._split_pending_on() or resp is None or getattr(resp, "kind", "user") != "user":
            return
        if (reason or "").split(":", 1)[0] not in USER_WENT_ON or resp.first_audio_sent_at is not None:
            return
        st = self._addr.turns.get(resp.turn_id)
        if st is None or st.decided.is_set() or not self._split_own_verdict(st):
            return
        kick = getattr(self, "_late_kick", {}).get(resp.turn_id)
        if kick is not None:
            kick.set()
        if st.t_transcript is not None and st.t_judge_start is None:
            self._addr_start_judge(st, "needed")     # (sets no_more_fix: the cancelled request sends no correction)
        self.session.log("addressee.split_pending", turn_id=resp.turn_id, reason=reason,
                         words=st.t_transcript is not None, ms_since_turn_end=round((time.monotonic() - st.t0) * 1000, 1))

    def _addr_late_words(self, turn_id: str) -> None:
        """_transcribe_later (split.pending_wait_ms): the ear's late words of a turn whose own request was cancelled
        before its early transcript (``_hold_words`` wrote them into the gate's turn) end the gate's wait for a
        transcript now, not at no_transcript_ms; the content judge is sent on them and the verdict is due wait_ms
        after."""
        if not self._split_pending_on():
            return
        st = self._addr.turns.get(turn_id)
        if st is None or st.decided.is_set() or st.t_transcript is not None or not st.late_text or not st.text:
            return
        if not self._split_own_verdict(st) or st.joined_into is not None or not self._split_went_on(turn_id):
            return
        st.t_transcript = time.monotonic()
        self.session.log("turn.late_transcript", turn_id=turn_id, text=st.text, status=st.status,
                         ms_since_turn_end=round((st.t_transcript - st.t0) * 1000, 1))
        st.no_more_fix = True                        # (its request is gone: no correction frame will come)
        self._addr_start_judge(st, "needed")
        st.got_transcript.set()
        st.changed.set()

    def _split_pending_pieces(self, turn_id: str) -> list[AddrTurn]:
        """split.pending_wait_ms: the earlier pieces of the utterance ``turn_id`` belongs to that still wait for their
        own verdict - walking back from this turn while each turn began within split.window_s of the one before it
        ending and its reply made no sound: the ones not decided yet, not dropped, not taken into this turn (a joined
        piece's words are waited for by ``_split_prepare_history``), whose reply went because the user went on."""
        a = self._addr
        if not self._split_pending_on():
            return []
        st = a.turns.get(turn_id)
        if st is None or st.forced:
            return []
        ids = list(a.turns)
        out: list[AddrTurn] = []
        nxt = st
        for tid in reversed(ids[:ids.index(turn_id)]):
            x = a.turns[tid]
            if x.forced or nxt.start_sample is None or x.end_sample is None:
                break
            if (nxt.start_sample - x.end_sample) / UPLINK_RATE > a.cfg.split.window_s:
                break
            if self._split_audible(tid):
                break                            # she answered that one aloud: an utterance of its own
            nxt = x
            if x.decided.is_set() or tid in a.dropped or tid in self._echo_dropped:
                continue
            if x.joined_into is not None:
                continue                         # (taken into a later piece: that piece's verdict covers it)
            if not self._split_own_verdict(x) or not self._split_went_on(tid):
                continue
            out.append(x)
        return out

    async def _split_wait_pending(self, turn_id: str, pending: list[AddrTurn]) -> None:
        """Before the request for ``turn_id`` is built: wait for the verdicts of the pending earlier pieces, at most
        split.pending_wait_ms in all (``_split_fill_history`` then writes the words of those said to her into the
        history). A judge that judge_start first_clause still holds back is sent now."""
        a = self._addr
        t0 = time.monotonic()
        limit = a.cfg.split.pending_wait_ms / 1000.0
        for x in pending:
            x.no_more_fix = True                 # (its request is gone: no correction frame will come)
            self._addr_start_judge(x, "needed")
            x.changed.set()
        waits = [asyncio.ensure_future(x.decided.wait()) for x in pending]
        try:
            await asyncio.wait(waits, timeout=limit)
        finally:
            for w in waits:
                w.cancel()
        self.session.log("addressee.split_wait", turn_id=turn_id, pending=[x.turn_id for x in pending],
                         ms=round((time.monotonic() - t0) * 1000, 1),
                         undecided=[x.turn_id for x in pending if not x.decided.is_set()],
                         words=[x.turn_id for x in pending if (x.fixed or x.text)])

    def _addr_joined_prev(self, turn_id: str) -> bool:
        """This turn took an earlier piece in (split.joint_verdict)."""
        st = self._addr.turns.get(turn_id) if self._addr is not None else None
        return st is not None and st.joined is not None

    async def _split_prepare_history(self, turn_id: str) -> None:
        """Before the reply to a joined turn is requested: the earlier piece's words are in the history (its
        transcript may still be on its way: waited for, at most no_transcript_ms) - the brain hears what the joint
        verdict read."""
        a = self._addr
        st = a.turns.get(turn_id) if a is not None else None
        if st is None or st.joined is None:
            return
        prev = a.turns.get(st.joined)
        if prev is None:
            return
        t_end = time.monotonic() + a.cfg.no_transcript_ms / 1000.0
        # (early words from its own request, or late ones from the ear: ``_hold_words`` marks those)
        while prev.t_transcript is None and not prev.late_text and time.monotonic() < t_end:
            await asyncio.sleep(min(0.03, max(0.0, t_end - time.monotonic())))
        words = (prev.fixed or prev.text or "").strip()
        if not words:
            return
        item = next((h for h in self.session.history if h.role == "user" and h.turn_id == prev.turn_id), None)
        if item is not None and not (item.text or "").strip():
            if st.decided.is_set() and (st.decision or {}).get("decision") == "respond":
                self.session.set_transcript(prev.turn_id, words)      # accepted already: committed as usual
            else:
                # the joint verdict is still out: the words go into the history the request reads, not into
                # memory - committed when the verdict accepts the group (_addr_act), dropped with it otherwise
                item.text, item.status = words, "done"
                self.session.history_revision += 1
                a.uncommitted.add(prev.turn_id)
            self._ep("on_transcript", prev.turn_id, words, "ok", "prepare_history")
            self._hold_words(prev.turn_id, words, "prepare_history")
            self.session.log("addressee.split_history", turn_id=turn_id, joined=prev.turn_id, text=words)

    def _split_request_audio(self, turn_id: str, audio: Any) -> Any:
        """The earlier piece of a joined turn still has no words after the wait: the request carries its audio in front
        of this turn's (the cascade brain transcribes both), and the earlier piece leaves the history (its words come
        back as this turn's transcript, once)."""
        a = self._addr
        st = a.turns.get(turn_id) if a is not None else None
        if st is None or st.joined is None or audio is None:
            return audio
        done = getattr(self, "_split_req_audio", {}).get(turn_id)
        if done is not None:
            return done                          # (a restore / regeneration: the same input, once)
        prev = a.turns.get(st.joined)
        item = next((h for h in self.session.history if h.role == "user" and h.turn_id == st.joined), None)
        if prev is None or (prev.fixed or prev.text or "").strip() or (item is not None and (item.text or "").strip()):
            return audio
        gap = np.zeros(int(0.3 * UPLINK_RATE), np.float32)
        self._echo_dropped.add(st.joined)        # (its late transcript does not come back as a turn of its own)
        self.session.drop_user_turn(st.joined)
        a.uncommitted.discard(st.joined)
        self.session.log("addressee.split_audio", turn_id=turn_id, joined=st.joined)
        both = np.concatenate([np.asarray(prev.audio, np.float32), gap, np.asarray(audio, np.float32)])
        # the late transcription and a restore of this turn hear the same input as the request
        req = self.__dict__.setdefault("_split_req_audio", {})
        req[turn_id] = both
        for k in list(req)[:-16]:
            del req[k]
        return both

    def _split_joined_ids(self, turn_id: str) -> list[str]:
        st = self._addr.turns.get(turn_id) if self._addr is not None else None
        return [st.joined] if (st is not None and st.joined) else []

    def _split_restore_target(self, turn_id: str) -> AddrTurn | None:
        """restore_cancelled: ``turn_id`` is not said to her; the turn before it was, on its own voice, and its reply
        was cancelled before any sound (by this turn): that turn."""
        a = self._addr
        if a is None or not a.cfg.split.restore_cancelled:
            return None
        st = a.turns.get(turn_id)
        if st is None:
            return None
        ids = list(a.turns)
        # (a joined turn: the turn before its first piece)
        i = ids.index(st.joined) if (st.joined is not None and st.joined in ids) else ids.index(turn_id)
        first = a.turns.get(st.joined) if st.joined is not None else st
        # (someone else may have talked in several turns, each rejected: the user's turn is the one before them all;
        # the window counts from the first of them)
        while i > 0:
            x = a.turns[ids[i - 1]]
            if x.decision is not None and x.decision.get("addressed") is False and (x.turn_id in a.dropped
                                                                                   or x.turn_id in self._echo_dropped):
                i -= 1
                first = x
                continue
            break
        if i == 0:
            return None
        prev = a.turns[ids[i - 1]]
        if prev.decision is None or not prev.decision.get("addressed") or self._split_weak(prev.decision):
            return None
        if prev.turn_id in a.dropped or prev.turn_id in self._echo_dropped or self._split_audible(prev.turn_id):
            return None
        rs = [r for r in list(self.session.responses.values())[-8:] if r.turn_id == prev.turn_id]
        if prev.forced or not rs:
            return None
        last = rs[-1]
        # (a restore asked already: again only once the reply it asked for exists and was itself cancelled before its
        # first sound - by someone else's speech in turn - not while it is on its way)
        if prev.restored and sum(1 for r in self.session.responses.values() if r.turn_id == prev.turn_id) <= prev.restore_n:
            return None
        # only a reply that the next speech cancelled before its first sound: not one stopped by the page, not one that
        # finished silently, not one that already ran tool rounds (they are not re-run); a reason with a detail
        # (``turn_end_while_busy:unsent_while_fading``) counts as its kind
        reason = (last.cancel_reason or "").split(":", 1)[0]
        if (reason not in SPLIT_CANCEL_REASONS or last.first_audio_sent_at is not None or last.extra_items
                or (last.harness or {}).get("round")):
            return None
        start = first.start_sample if first is not None else None
        if start is None or prev.end_sample is None:
            return None
        if (start - prev.end_sample) / UPLINK_RATE > a.cfg.split.window_s:
            return None
        return prev

    async def _split_restore(self, prev: AddrTurn, by: str) -> None:
        """Ask again for the reply to ``prev`` (its audio; the other turn is out of the history already). Skipped
        while the floor is taken (someone talking, a newer turn): the next rejected turn may ask again."""
        prev.restored = True                     # (no second restore runs while this one waits)
        prev.restore_n = sum(1 for r in self.session.responses.values() if r.turn_id == prev.turn_id)
        stop_v = getattr(self, "_stop_version", 0)
        stale = {t for t in (self._gen_task, self._tts_task) if t is not None and not t.done()}
        if stale:
            await asyncio.wait(stale, timeout=1.0)

        def busy() -> bool:
            from alicization.turn.endpoint import InputState
            cur = self.session.current_response
            g = self._gen_task
            return (self.closed or (cur is not None and not cur.closed and cur.final_ack is None)
                    or (g is not None and not g.done()) or self._held is not None
                    or getattr(self, "_stop_version", 0) != stop_v       # the stop button meanwhile
                    or self._last_turn_id != by                          # a newer turn meanwhile
                    or self.detector.state is not InputState.SILENCE)    # the user is talking (no turn end yet)
        if busy() or self._stop_blocks(prev.turn_id):   # the floor taken meanwhile; or asked for before a stop
            self.session.log("addressee.split_restore_skipped", turn_id=prev.turn_id, by=by)
            if getattr(self, "_stop_version", 0) == stop_v and not self._stop_blocks(prev.turn_id):
                prev.restored = False            # (not stopped: a later rejected turn may still give it back)
            return
        self._last_turn_id = prev.turn_id
        audio = getattr(self, "_split_req_audio", {}).get(prev.turn_id, prev.audio)
        self._gen_task = asyncio.create_task(self._generate(prev.turn_id, audio, prev.end_sample or 0))
        self._emit_soon("addressee.split_restore", turn_id=prev.turn_id, by=by)

    def _addressee_owns(self, turn_id: str | None) -> bool:
        """For the resume side's T1 step: this turn is gated (the gate has its transcript and decides it)."""
        return self._addr is not None and bool(turn_id) and turn_id in self._addr.turns

    async def _addr_hook(self, info: Any = None, *args: Any, **kw: Any) -> str:
        """``_addressee_hook`` for the resume side (``info``: its T1 dict with ``turn_id``, or a turn id): the
        decision for that turn. A turn the gate does not decide (audio brain, a brain without its own transcript)
        gets the resume side's default rule, as if the gate were off."""
        turn_id = info.get("turn_id") if isinstance(info, dict) else info
        st = self._addr.turns.get(turn_id) if (self._addr is not None and turn_id) else None
        if st is None:
            fn = getattr(self, "_resume_default_rule", None)
            if fn is None or not isinstance(info, dict) or "text" not in info:
                return "respond"
            return fn(info, self._held if info.get("held") else None)[0]
        await self._addr_wait_decided(st.turn_id, start_judge=False)
        return (st.decision or {}).get("decision", "respond")

    # ------------------------------------------------------------------ the page's "answer this"
    async def on_answer_request(self, turn_id: str) -> bool:
        """``turn.answer``: answer an utterance the gate ignored, as a normal turn (its kept audio, decision forced)."""
        if self._addr is None or turn_id not in self._addr.ignored:
            return False
        audio, speech_ms, _text = self._addr.ignored.pop(turn_id)[:3]
        from alicization.turn.endpoint import EndpointEvent
        ev = EndpointEvent(kind="turn_end", at_sample=self.detector.position, input_revision=0,
                           turn_start_sample=None, reason="answer_request", speech_ms=speech_ms)
        await self._emit("turn.answer", turn_id=turn_id)

        async def start() -> None:
            self._addr_note_turn_end()
            self._addr.force_next = True
            await self._start_turn(audio, ev)

        if self.play_state in ("body", "draining"):
            await self._interrupt(reason="answer_request", wait=False, then=start)
        else:
            if self._unsent_reply() is not None or self.gen_state in ("requested", "streaming_text"):
                await self._cancel_generation(reason="answer_request")
            await start()
        return True

    # ------------------------------------------------------------------ experimental arm: T0 speaker veto
    def _addr_t0_start(self, seg: np.ndarray, preroll: int) -> asyncio.Task | None:
        """_classify_overlap: start the voice embedding of the overlap phrase alongside the ASR (veto arm only)."""
        a = self._addr
        if a is None or not a.cfg.t0_speaker_veto.enabled or not a.profile.ready or a.cfg.multi_party:
            return None
        x = seg[preroll:]
        if len(x) / UPLINK_RATE < a.cfg.t0_speaker_veto.min_voiced_s:
            return None
        return asyncio.create_task(a.encoder.embed(x, None))

    async def _addr_t0_veto(self, task: asyncio.Task | None, onset_sample: int, epoch: int) -> bool:
        """Before an overlap "interrupt" goes through: True = vetoed (clearly another voice at the decision and
        again once the episode has recheck_voiced_s of voiced speech). Never vetoes without a clear verdict."""
        if task is None:
            return False
        a = self._addr
        vc = a.cfg.t0_speaker_veto
        try:
            e, info = await task
        except Exception:  # noqa: BLE001
            return False
        if e is None or a.profile.main is None:
            return False
        sim1 = float(e @ a.profile.main)
        if sim1 >= vc.veto_below:
            await self._emit("addressee.t0_check", onset_sample=onset_sample, sim=round(sim1, 4), vetoed=False,
                             stage="first", ms=info.get("ms"))
            return False
        # clearly another voice: look again once the episode has enough voiced speech
        t0 = time.monotonic()
        need = int(vc.recheck_voiced_s * UPLINK_RATE)

        def current() -> tuple[np.ndarray | None, int]:
            """(audio of the overlap so far, its voiced samples): the D4 episode when there is one, else the segment."""
            ep = self._ovl_episode
            if ep is not None and ep.get("frames"):
                return np.concatenate(ep["frames"])[ep.get("preroll", 0):], int(ep.get("speech_samples", 0))
            if self._overlap_segment:
                x = np.concatenate(self._overlap_segment)[self._overlap_preroll:]
                return x, len(x)
            return None, 0

        x, voiced = current()
        while time.monotonic() - t0 < vc.max_wait_ms / 1000.0:
            if self.session.epoch != epoch or self.play_state not in ("body", "draining"):
                await self._emit("addressee.t0_check", onset_sample=onset_sample, sim=round(sim1, 4), vetoed=True,
                                 stage="stopped_meanwhile", waited_ms=round((time.monotonic() - t0) * 1000, 1))
                return True                      # she stopped anyway (turn end / another path): nothing to interrupt
            x, voiced = current()
            if voiced >= need or self._overlap_onset_sample is None:
                break                            # enough voiced audio, or the speech ended before it
            await asyncio.sleep(0.04)
        sim2 = None
        if x is not None and len(x) >= need * 0.8:
            e2, _ = await a.encoder.embed(x, vc.recheck_voiced_s)
            sim2 = float(e2 @ a.profile.main) if e2 is not None else None
        vetoed = sim2 is not None and sim2 < vc.veto_below
        if sim2 is None and (x is None or len(x) < need * 0.8):
            vetoed = True                        # stopped before 1 s: a short phrase in another voice, no interrupt
        if vetoed:
            self._addr_veto_onset = onset_sample
            ep = self._ovl_episode
            if ep is not None:
                ep["addr_vetoed"] = True         # the D4 deadline does not fire for this episode either
        await self._emit("addressee.t0_check", onset_sample=onset_sample, sim=round(sim1, 4),
                         sim_recheck=None if sim2 is None else round(sim2, 4), vetoed=vetoed, stage="recheck",
                         waited_ms=round((time.monotonic() - t0) * 1000, 1))
        return vetoed

    def _addr_vetoed(self, onset_sample: int) -> bool:
        """The overlap that started at ``onset_sample`` was vetoed as another voice (its deadline does not fire)."""
        return getattr(self, "_addr_veto_onset", None) == onset_sample

    async def _addr_close(self) -> None:
        if self._addr is None:
            return
        if self._episodes is not None:
            with contextlib.suppress(Exception):
                self.session.log("episode.summary", episodes=self._episodes.close())
        for st in self._addr.turns.values():
            if st.judge_timer is not None:
                st.judge_timer.cancel()
            for t in (st.run_task, st.spk_task, st.raw_task, st.fix_task):
                if t is not None and not t.done():
                    t.cancel()
        await self._addr.judge.aclose()
