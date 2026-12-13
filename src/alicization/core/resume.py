"""Resume after a false interruption (``controller.resume``).

When the user's voice interrupts a reply that is already audible, playback stops exactly as before, but the reply is
*held*: its clause texts are kept (and its LLM generation, if still running, keeps writing into them), and once the
user's turn has closed (T1) a decision says ``respond`` (drop the held reply, answer as before), ``resume`` (drop the
new turn, speak the held reply on from the clause that was cut) or ``ignore`` (drop the new turn only).

This module holds the pieces without controller state: the config, the shared clause-text source, and the arithmetic
of where a reply was cut. Everything is inert unless ``controller.resume.enabled`` is true.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import time
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from alicization.core.session import ClauseRecord
from alicization.tts.multi_emotion import ends_sentence

log = logging.getLogger(__name__)

DECISIONS = ("respond", "resume", "ignore")


@dataclass
class ResumeConfig:
    enabled: bool = False
    # the held reply's LLM generation keeps running at most this long after the interruption, and a held reply that
    # no closed user turn has claimed by then is dropped
    hold_max_s: float = 8.0
    # ... and stops once the reply's text (all clauses) is this long
    hold_max_chars: int = 400
    # not held when less than this many characters would be left to say (the cut clause's unplayed share + the rest)
    min_remaining_chars: int = 4
    # one reply (with its resumptions) is resumed at most this many times
    max_resumes: int = 2
    # keep the held reply's LLM generation running (False: cancel it as before; only the text out so far is kept)
    keep_llm: bool = True
    # keep the TTS sentence context across the cut (continue mode): the worker keeps it on cancel and the resumed
    # clause continues the sentence; False = the resumed reply starts its sentences afresh
    keep_tts_context: bool = True
    # default T1 rule: judge the closed turn's full transcript with the overlap judge (False: resume only when the
    # transcript is empty / unclear)
    rejudge_full_transcript: bool = True
    # the new turn's first audio waits at most this long for the T1 decision (a later decision is then "respond")
    decide_wait_ms: float = 600.0
    # T1 waits at most this long for the turn's transcript (early transcript of a cascade brain or the ear)
    transcript_timeout_ms: float = 1200.0
    # tool calls the held generation ended in: False = dropped (resume.tools_dropped, as before); True = kept with the
    # held text and run at most once after a resumption has said (and played out) that text, when every call is
    # read-only (controller.tools: ``tool_class != "write"``), no turn was judged "respond" during the hold and no
    # swallowed piece was weak evidence. A held reply that is dropped (respond /
    # expired) drops them too; the new turn's reply decides afresh
    tools_on_resume: bool = False
    # ... the commit point: at least this long after the resumption's first audio (= the release table's floor)
    tools_commit_min_ms: float = 800.0
    # resumption evidence mode: ``any`` (log evidence only) or ``strong``:
    # resume.evidence); ``strong`` = a turn said to her that would talk her on over a held reply on weak evidence (a
    # repair opener ("Oh no! Sorry."), a second look leaning toward "yield", or no look) is answered instead, and
    # that reply waits ``weak_hold_ms`` (the user may be about to say what they mean)
    resume_evidence: str = "any"
    # the second look's P(yield) above this = weak evidence (mirrors the look's own yield_p 0.7; frozen, not tuned)
    weak_yield_p: float = 0.3
    # the weak-evidence hold, counted from the turn's last voiced frame; None = the largest release of
    # controller.pause_policy's tables (incomplete_hold_ms without a table)
    weak_hold_ms: float | None = None
    # a turn addressed to the assistant that only asks to wait (turn/repair_opener.pause_only: "Hold
    # on."), answered: its reply waits like a weak-evidence hold (``weak_until``), the hold is marked ``pause`` and
    # only read-only tool rounds may run during the pause hold. Needs
    # controller.tools.wait_release writes / all
    pause_hold: bool = False
    # Stream the exact unplayed source-PCM tail of a partially cut clause instead of re-synthesizing it
    # from its beginning. "off" = re-synthesize cut clause; "no_context" = use cached PCM tail whenever
    # the cut clause was synthesized without TTS sentence context.
    pcm_tail: str = "off"
    # Maximum unconfirmed source-PCM seconds cached per response (60 s @ 44.1 kHz int16 mono = ~5.29 MB).
    pcm_tail_max_s: float = 60.0
    # Allow holding a completed post-tool spoken reply (gen_done_at set and a non-keepalive post-tool clause already
    # audible). False (default) disables post-tool hold protection.
    hold_post_tool: bool = False
    # Clock used to expire an unclaimed hold ("wall" = controller monotonic clock; "input" = detector 16 kHz input
    # audio position with a 4x wall-clock safety cap so slower-than-realtime discrete simulations do not expire early).
    hold_clock: str = "wall"

    def __post_init__(self) -> None:
        if not isinstance(self.pause_hold, bool):
            raise ValueError(f"controller.resume.pause_hold: true or false, not {self.pause_hold!r}")
        if not isinstance(self.hold_post_tool, bool):
            raise ValueError(f"controller.resume.hold_post_tool: true or false, not {self.hold_post_tool!r}")
        if self.hold_clock not in ("wall", "input"):
            raise ValueError(f"controller.resume.hold_clock: wall | input, not {self.hold_clock!r}")
        if self.resume_evidence not in ("any", "strong"):
            raise ValueError(f"controller.resume.resume_evidence: any | strong, not {self.resume_evidence!r}")
        if self.pcm_tail not in ("off", "no_context"):
            raise ValueError(f"controller.resume.pcm_tail: off | no_context, not {self.pcm_tail!r}")
        pm = self.pcm_tail_max_s
        if isinstance(pm, bool) or not isinstance(pm, (int, float)) or not math.isfinite(float(pm)) or float(pm) <= 0.0:
            raise ValueError(f"controller.resume.pcm_tail_max_s: a finite positive number, not {pm!r}")
        p = self.weak_yield_p
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0.0 <= float(p) <= 1.0:
            raise ValueError(f"controller.resume.weak_yield_p: a number in [0, 1], not {p!r}")
        c = self.tools_commit_min_ms
        if isinstance(c, bool) or not isinstance(c, (int, float)) or float(c) < 0.0:
            raise ValueError(f"controller.resume.tools_commit_min_ms: a number >= 0, not {c!r}")
        w = self.weak_hold_ms
        if w is not None and (isinstance(w, bool) or not isinstance(w, (int, float)) or float(w) <= 0.0):
            raise ValueError(f"controller.resume.weak_hold_ms: null or a positive number, not {w!r}")

    @classmethod
    def from_mapping(cls, m: dict[str, Any] | None) -> "ResumeConfig":
        m = dict(m or {})
        if "tools_read_only" in m:
            raise ValueError("controller.resume.tools_read_only: moved to controller.tools.read_only (one list for the "
                             "tool gate and the resumption)")
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(m) - known)
        if unknown:
            raise ValueError(f"controller.resume: unknown keys {unknown}")
        return cls(**m)


class HeldText:
    """The clause texts of one reply's generation, shared by the reply and its resumptions. The generation (when it
    keeps running after the cut) appends to it; a resumed reply reads it from its cut index on."""

    def __init__(self, texts: list[str], task: asyncio.Task | None, done: bool, max_chars: int = 0):
        self.texts = list(texts)
        self.task = task
        self.done = done
        self.capped = False
        self.max_chars = max_chars
        self.chars = sum(len(t) for t in self.texts)
        self._ev = asyncio.Event()
        # resume.tools_on_resume: the generation's final RespondResult when it ended in tool calls, the reply's
        # harness state and the user's words it answered (consumed by the first resumption that says the text out)
        self.tool_result: Any = None
        self.tool_state: dict[str, Any] | None = None
        self.tool_user_words: str = ""
        # controller.resume.resume_evidence: (turn_id, strong | weak, why) of every turn this text swallowed (talked
        # on over); B3 runs kept calls only when none of them was weak
        self.evidence: list[tuple[str, str, str]] = []

    def push(self, text: str) -> None:
        self.texts.append(text)
        self.chars += len(text)
        if self.max_chars and self.chars >= self.max_chars:
            self.capped = True
        self._ev.set()

    def finish(self) -> None:
        self.done = True
        self._ev.set()

    def cancel(self) -> None:
        """Stop the generation (if still running); the text so far stays."""
        if self.task is not None and not self.task.done():
            self.task.cancel()
        self.finish()

    async def wait_beyond(self, n: int) -> None:
        """Return once there are more than ``n`` texts or the generation is over."""
        while len(self.texts) <= n and not self.done:
            self._ev.clear()
            await self._ev.wait()


def cut_point(resp: Any) -> tuple[int, bool, float]:
    """(index of the first clause of ``resp`` not fully played, whether it was played in part, unplayed share of that
    clause) from the final acknowledged position. Clauses that never got audio (empty rendering) are skipped when a
    later clause did play."""
    pos = resp.rendered_samples
    cl = resp.clauses
    for i, c in enumerate(cl):
        if c.start_sample is None:
            if any(x.start_sample is not None and x.start_sample < pos for x in cl[i + 1:]):
                continue
            return i, False, 1.0
        if c.end_sample is not None and c.end_sample <= pos:
            continue
        if c.start_sample < pos:
            if c.end_sample is not None and c.end_sample > c.start_sample:
                return i, True, (c.end_sample - pos) / (c.end_sample - c.start_sample)
            return i, True, 1.0
        return i, False, 1.0
    return len(cl), False, 0.0


def _post_tool_start(resp: Any) -> int:
    """First clause index after the last typed tool item of ``resp`` (0 when no typed items exist)."""
    return max((upto for upto, _ in getattr(resp, "extra_items", ())), default=0)


def sentence_parts(texts: list[str], k: int, floor: int = 0) -> int:
    """How many clauses of the sentence that clause ``k`` belongs to come before it (0 = clause k starts a sentence)."""
    s = k
    lo = max(0, floor)
    while s > lo and not ends_sentence(texts[s - 1]):
        s -= 1
    return k - s


def remaining_chars(texts: list[str], k: int, unplayed: float) -> int:
    if k >= len(texts):
        return 0
    return int(round(len(texts[k]) * unplayed)) + sum(len(t) for t in texts[k + 1:])


def apply_pcm16_fade_in(pcm: bytes, ramp_samples: int = 661) -> bytes:
    """Apply a linear fade-in over the first ``min(ramp_samples, n)`` int16 mono samples (0 added/removed samples)."""
    n = len(pcm) // 2
    k = min(max(0, int(ramp_samples)), n)
    if k <= 0:
        return pcm
    arr = np.frombuffer(pcm, dtype="<i2").copy()
    gain = np.arange(k, dtype=np.float32) / float(k)
    arr[:k] = np.rint(arr[:k].astype(np.float32) * gain).astype("<i2")
    return arr.tobytes()


def _opens_with_repair(text: str) -> bool:
    """Rule 3b of the resume evidence: the first clause(s) of the text (``stop_intent._CLAUSE_SPLIT_RE``, the leading
    run up to a clause boundary, punctuation kept so "Sorry?" stays a question) are a repair opener on their own
    ("Oh no." of "Oh no. uh-huh", "No." of "No. Yeah."). Only for joined turns (two pieces): a single piece with more
    words after its opener ("Oh no, that's terrible.") is left to the second look."""
    from alicization.turn.repair_opener import repair_opener
    from alicization.turn.stop_intent import _CLAUSE_SPLIT_RE
    t = text or ""
    for m in _CLAUSE_SPLIT_RE.finditer(t):
        if m.end() >= len(t.rstrip()):
            break                                # the whole text: rule 3's
        if repair_opener(t[: m.end()]) is not None:
            return True
    return False


# ---------------------------------------------------------------------------------------------- controller mixin

INTERRUPT_REASONS = ("user_resumed_after_audio", "overlap_deadline", "turn_end_while_busy")
INTERRUPT_PREFIXES = ("sustained_speech", "short_phrase", "prestop", "second_look")   # the last two: controller.overlap2


class ResumeHooks:
    """DuplexController methods of controller.resume (state: ``_held``, ``_t1``). Interface for the addressee gate:

    * ``_addressee_hook``: optional ``async (info: dict) -> "respond" | "resume" | "ignore"``, called once per closed
      user turn while a reply is held or whenever it is set; None = the default rule (``_resume_default_rule``).
    * ``_resume_held(reason)``: speak the held reply on as a new response (False when there is nothing to resume).
    * ``_discard_held(reason)``: drop the held reply (stops its generation).
    * ``_held``: the held reply (dict) or None.
    """

    _held: dict[str, Any] | None = None
    _t1: dict[str, Any] | None = None
    _addressee_hook: Any = None
    _addressee_wait_ms: float = 250.0
    _resume: ResumeConfig = ResumeConfig()

    def _resume_init(self) -> None:
        self._resume = ResumeConfig.from_mapping(self.cfg.resume) if self.cfg.resume else ResumeConfig()
        self._held = None
        self._t1 = None
        self._addressee_hook = None
        self._t1_ev: dict[str, tuple[str, str]] = {}   # resume_evidence: turn_id -> (strong | weak, why)

    def _emit_soon(self, kind: str, **fields: Any) -> None:
        """An event from synchronous code (diagnostics only)."""
        if self.closed:
            self.session.log(kind, **{k: v for k, v in fields.items() if k != "text"})
            return
        task = asyncio.ensure_future(self._emit(kind, **fields))
        self._settle_tasks.add(task)
        task.add_done_callback(self._settle_tasks.discard)

    # ------------------------------------------------------------------ T0: hold at the interruption
    def _resume_eligible(self, resp: Any, reason: str) -> tuple[bool, str]:
        rc = self._resume
        a = getattr(self, "_addr", None)
        # (addressee.split.hold_draft_until_audio: an utterance overlap2 absorbed and then let stop her is held too -
        # it may be a bystander's piece that the gate then calls not said to her)
        split_hold = a is not None and a.cfg.split.hold_draft_until_audio and reason.startswith("overlap2_yield")
        if not (reason in INTERRUPT_REASONS or reason.startswith(INTERRUPT_PREFIXES) or split_hold):
            return False, "reason"
        if resp.kind != "user" or resp.ab is not None:
            return False, "kind"
        has_tools = bool(resp.extra_items or (resp.harness or {}).get("round"))
        if has_tools:
            if not rc.hold_post_tool:
                return False, "tools"
            if resp.resume_source is not None:
                return False, "tools_resumed"
            if resp.gen_done_at is None:
                return False, "tools_generating"
            post_start = _post_tool_start(resp)
            post_clauses = resp.clauses[post_start:]
            if not any(not getattr(c, "is_keepalive", False) for c in post_clauses):
                return False, "tools_no_post_speech"
            if not any(c.start_sample is not None and not getattr(c, "is_keepalive", False) for c in post_clauses):
                return False, "tools_not_audible"
        if resp.first_audio_sent_at is None or resp.final_ack is not None:
            return False, "not_audible"
        if resp.resume_count >= rc.max_resumes:
            return False, "max_resumes"
        said = reason.split(":", 1)[1] if ":" in reason else ""
        if said:
            from alicization.turn.stop_intent import detect_stop
            if detect_stop(said) is not None:
                return False, "stop"
        return True, ""

    def _resume_hold(self, resp: Any, reason: str) -> dict[str, Any] | None:
        """Called by ``_interrupt`` right before the reply is cancelled: hold it (dict, ``keep_gen`` = its generation
        task must not be cancelled) or None (cancel as before)."""
        rc = self._resume
        prev = self._held
        if prev is not None and prev["resp"] is not resp:
            a = getattr(self, "_addr", None)
            split_hold = a is not None and a.cfg.split.hold_draft_until_audio
            if resp.first_audio_sent_at is None and (prev.get("await_audio") is not None or split_hold):
                # (addressee.split.hold_draft_until_audio: the new reply made no sound, the hold stays for the next turn)
                ok, why = self._resume_eligible(resp, reason)
                self.session.log("resume.not_held", response_id=resp.response_id, why=why or "unsent", reason=reason)
                if resp.resume_source is not None:
                    self._resume_drop_kept(resp.resume_source, resp, f"not_held:{why or 'unsent'}")
                    resp.resume_source.cancel()
                return None
            self._discard_held("superseded")
        ok, why = self._resume_eligible(resp, reason)
        src: HeldText | None = resp.resume_source
        if not ok:
            if src is not None:
                src.cancel()
            self.session.log("resume.not_held", response_id=resp.response_id, why=why, reason=reason)
            if src is not None:
                # (resume.tools_on_resume: a resumption cut again and not held keeps nothing to run them on)
                self._resume_drop_kept(src, resp, f"not_held:{why}")
            return None
        keep_gen = False
        has_tools = bool(resp.extra_items or (resp.harness or {}).get("round"))
        if src is None:
            gen = self._gen_task
            running = gen is not None and not gen.done() and resp.gen_done_at is None
            keep_gen = running and rc.keep_llm
            src = HeldText([c.text for c in resp.clauses], gen if keep_gen else None, done=not keep_gen,
                           max_chars=rc.hold_max_chars)
            if keep_gen:
                resp.detached = src
            base = 0
            post_tool_start = _post_tool_start(resp) if has_tools else 0
            is_post_tool = has_tools
        else:
            if not rc.keep_llm:
                src.cancel()
            base = resp.resume_base
            post_tool_start = int(getattr(resp, "resume_post_start", 0))
            is_post_tool = bool(getattr(resp, "resume_post_tool", False) or post_tool_start > 0)
        det_pos = int(getattr(self.detector, "position", 0)) if getattr(self, "detector", None) is not None else 0
        held = {"resp": resp, "src": src, "base": base, "t": self.clock(), "pos": det_pos,
                "post_tool_start": post_tool_start, "post_tool": is_post_tool, "reason": reason, "keep_gen": keep_gen,
                "settled": asyncio.Event(), "cut": None, "item": None, "prefix": "", "dup": "", "parts": 0, "t_mono": time.monotonic(),
                "claimed": None, "count": resp.resume_count, "ctx": resp.tts_context_id or resp.response_id,
                "swallowed": [], "swallowed_text": ""}
        held["timer"] = asyncio.create_task(self._resume_hold_timer(held))
        self._held = held
        self.session.log("resume.held", response_id=resp.response_id, reason=reason, clauses=len(src.texts),
                         gen_running=keep_gen, base=base)
        return held

    async def _resume_hold_timer(self, held: dict[str, Any]) -> None:
        """hold_max_s: the held generation stops; a hold no turn claimed is dropped. Before that, a hold whose user
        speech went quiet without becoming a turn (a cough, a sound the endpoint dropped) is resumed."""
        from alicization.turn.endpoint import InputState, SR
        rc = self._resume
        t_end = held["t"] + rc.hold_max_s
        use_input = rc.hold_clock == "input"
        t_wall_cap = held["t"] + 4.0 * rc.hold_max_s
        pos0 = int(held["pos"]) if (use_input and "pos" in held) else (
            int(getattr(self.detector, "position", 0)) if use_input else 0
        )
        prev_pos = pos0
        quiet = 0.0
        step = 0.05

        def _within_budget() -> bool:
            if self._held is not held:
                return False
            now = self.clock()
            if not use_input:
                return now < t_end
            if now >= t_wall_cap:
                return False
            cur_pos = int(getattr(self.detector, "position", pos0))
            return ((cur_pos - pos0) / float(SR)) < rc.hold_max_s

        try:
            while _within_budget():
                await asyncio.sleep(step)
                if self._held is not held:
                    return
                if held["claimed"] is not None or not held["settled"].is_set():
                    quiet = 0.0
                    prev_pos = int(getattr(self.detector, "position", prev_pos))
                    continue
                if use_input:
                    cur_pos = int(getattr(self.detector, "position", prev_pos))
                    dt_q = max(0.0, (cur_pos - prev_pos) / float(SR))
                    prev_pos = cur_pos
                else:
                    dt_q = step
                quiet = quiet + dt_q if self.detector.state is InputState.SILENCE else 0.0
                if quiet >= 0.6 and self.session.current_response is None and self._t1 is None:
                    if held.get("await_audio") is not None:
                        # (addressee.split: a "respond" was decided and its reply is gone - stopped, cancelled - with
                        # no turn after it: dropped as the "respond" would have done)
                        self._discard_held("respond")
                        return
                    await self._resume_held("no_turn")
                    return
            if self._held is not held:
                return
            if held["src"].task is not None and not held["src"].done:
                held["src"].cancel()
                self.session.log("resume.generation_capped", response_id=held["resp"].response_id, by="hold_max_s")
            if held["claimed"] is None:
                self._discard_held("expired")
        except asyncio.CancelledError:
            pass

    def _resume_on_settle(self, resp: Any, n_hist: int) -> None:
        """The held reply's final ack is in (its history committed): where it was cut, what is left, the history item
        a resumption merges into."""
        h = self._held
        rc = self._resume
        if resp.playback_unknown:
            self._discard_held("ack_unknown")
            return
        k_local, partial, unplayed = cut_point(resp)
        src: HeldText = h["src"]
        post_start = int(h.get("post_tool_start", 0))
        has_post_tool = bool(h.get("post_tool") or post_start > 0)
        k = h["base"] + k_local
        if h["base"] == 0 and has_post_tool:
            if k < post_start:
                self._discard_held("pre_tool_cut")
                return
            while k_local < len(resp.clauses) and getattr(resp.clauses[k_local], "is_keepalive", False):
                k_local += 1
                k = h["base"] + k_local
                partial = False
                unplayed = 1.0
        parts_floor = post_start
        if h["base"] == 0 and has_post_tool:
            while parts_floor < len(resp.clauses) and getattr(resp.clauses[parts_floor], "is_keepalive", False):
                parts_floor += 1
            h["post_tool_start"] = parts_floor
        left = remaining_chars(src.texts, k, unplayed)
        if src.done and left < rc.min_remaining_chars and src.tool_result is None:
            # (resume.tools_on_resume: calls kept on the text are still to do - a resumption with nothing left to
            # say runs them at its commit point, by "no_text")
            self._discard_held("too_little")
            return
        if resp.resume_merge:
            item = resp.resume_item
        elif has_post_tool:
            item = None
            for x in reversed(self.session.history[n_hist:]):
                if x.role != "assistant" or getattr(x, "tool_calls", None):
                    break
                if x.turn_id == resp.turn_id:
                    item = x
                    break
        else:
            item = next((x for x in reversed(self.session.history[n_hist:])
                         if x.role == "assistant" and x.turn_id == resp.turn_id), None)
        dup = src.texts[k] if (partial and k < len(src.texts)) else ""
        if item is not None:
            if dup and item.text.endswith(dup):
                prefix = item.text[: len(item.text) - len(dup)]
            else:
                prefix, dup = item.text, ""
        elif has_post_tool:
            prefix, dup = "", ""
        else:
            prefix, dup = "".join(src.texts[:k]), ""
        h.update(cut=k, item=item, prefix=prefix, dup=dup, parts=sentence_parts(src.texts, k, floor=parts_floor),
                 partial=partial, left=left)
        tail_pcm: bytes | None = None
        tail_skip_why: str | None = None
        if rc.pcm_tail == "no_context":
            if not partial:
                tail_skip_why = "not_partial"
            elif not getattr(resp, "ack_trusted", True):
                tail_skip_why = "ack_untrusted"
            elif getattr(resp, "pcm_cache_overflow", False):
                tail_skip_why = "cache_overflow"
            elif k_local >= len(resp.clauses):
                tail_skip_why = "no_clause"
            else:
                c = resp.clauses[k_local]
                pos = resp.rendered_samples
                if getattr(c, "tts_error", False):
                    tail_skip_why = "tts_error"
                elif getattr(c, "used_tts_context", False):
                    tail_skip_why = "tts_context"
                elif c.start_sample is None or c.end_sample is None:
                    tail_skip_why = "clause_incomplete"
                elif not (c.start_sample < pos < c.end_sample):
                    tail_skip_why = "pos_not_interior"
                elif c.pcm is None or len(c.pcm) != (c.end_sample - c.start_sample) * 2:
                    tail_skip_why = "pcm_missing"
                else:
                    off = (pos - c.start_sample) * 2
                    end_off = (c.end_sample - c.start_sample) * 2
                    tail_pcm = bytes(c.pcm[off:end_off])
        h["tail_pcm"] = tail_pcm
        h["settled"].set()
        pcm_fields: dict[str, Any] = {}
        if rc.pcm_tail != "off":
            pcm_fields = {"pcm_tail": tail_pcm is not None,
                          "pcm_tail_samples": (len(tail_pcm) // 2) if tail_pcm is not None else 0}
            if tail_skip_why:
                pcm_fields["pcm_tail_skip"] = tail_skip_why
        self.session.log("resume.cut", response_id=resp.response_id, cut=k, partial=partial, left_chars=left,
                         gen_done=src.done, **pcm_fields)

    def _discard_held(self, reason: str) -> None:
        """Drop the held reply (its generation stops). No-op without one."""
        h = self._held
        if h is None:
            return
        self._held = None
        h["tail_pcm"] = None
        if hasattr(h["resp"], "clear_pcm_cache"):
            h["resp"].clear_pcm_cache()
        h["resp"].resume_tail_pcm = None
        t = h.get("timer")
        if t is not None and not t.done() and t is not asyncio.current_task():
            t.cancel()
        h["src"].cancel()
        h["settled"].set()
        self._emit_soon("resume.discarded", response_id=h["resp"].response_id, reason=reason)
        # (resume.tools_on_resume: the kept calls go with the held reply)
        self._resume_drop_kept(h["src"], h["resp"], f"discarded:{reason}")

    def _split_defer_discard(self, h: dict[str, Any], turn_ids: list[str]) -> bool:
        """addressee.split.hold_draft_until_audio: a "respond" verdict does not drop the held reply yet; it goes when a
        new reply of hers makes its first sound (``_split_first_audio``). Until then a later turn may claim it."""
        if self._resume.pause_hold and self._split_halted(h["resp"]):
            # (controller.resume.pause_hold) a draft halted by a pause-only turn - one hold_intent does not know,
            # a pause-only utterance is dropped now so the assistant does not talk over a wait request
            return False
        a = getattr(self, "_addr", None)
        if a is None or not a.cfg.split.hold_draft_until_audio:
            return False
        # (re-checked here, with no await since: a reply that made its sound meanwhile ends the hold as before)
        if self._held is not h or any(r.turn_id in turn_ids and r.first_audio_sent_at is not None
                                      for r in list(self.session.responses.values())[-8:]):
            return False
        # "stop" / "wait" ends the hold so a subsequent acknowledgement cannot resume prematurely
        # her on (DuplexAddr dev zh-B-018)
        # (the turn's own transcript can be empty when the overlap path already captured the pause phrase
        # stopped her, in the hold's reason, count too)
        from alicization.turn.stop_intent import hold_intent
        said = str(h.get("reason") or "").split(":", 1)[1] if ":" in str(h.get("reason") or "") else ""
        texts = [said] + [((a.turns[t].fixed or a.turns[t].text) if t in a.turns else "") for t in turn_ids]
        for text in texts:
            kind = hold_intent(text) if text else None
            if kind is not None:
                self._split_halt(h["resp"], kind, text)
                return False
        h["claimed"] = None
        h["await_audio"] = list(turn_ids)
        self.session.log("resume.respond_deferred", response_id=h["resp"].response_id, turn_ids=list(turn_ids))
        return True

    # ------------------------------------------------------------------ pause / stop over a draft (addressee.split)
    def _split_pause_on(self) -> bool:
        a = getattr(self, "_addr", None)
        return a is not None and bool(a.cfg.split.hold_draft_until_audio or a.cfg.split.piece_set_resume)

    def _draft_root(self, resp: Any) -> str:
        """The original reply a resumption (of a resumption ...) continues."""
        rid = resp.response_id
        seen = set()
        while rid not in seen:
            seen.add(rid)
            r = self.session.responses.get(rid)
            nxt = getattr(r, "resume_of", None) if r is not None else None
            if not nxt:
                break
            rid = nxt
        return rid

    def _split_halt(self, resp: Any, kind: str, text: str) -> None:
        """A pause / stop was said over this draft: no resumption of it any more (a monotonic fact; every resume
        exit, ``_resume_held``, reads it), and a resumption of it that is already out stops."""
        root = self._draft_root(resp)
        halted = self.__dict__.setdefault("_halted_drafts", {})
        if root in halted:
            return
        halted[root] = kind
        self.session.log("resume.halted", response_id=root, intent=kind, text=text)
        cur = self.session.current_response
        if (cur is not None and getattr(cur, "resume_of", None) and self._draft_root(cur) == root and not cur.closed
                and cur.final_ack is None):
            if cur.first_audio_sent_at is not None:
                asyncio.ensure_future(self._interrupt(reason=f"pause_after_resume:{kind}"))
            else:
                asyncio.ensure_future(self._cancel_generation(reason=f"pause_after_resume:{kind}"))

    # ------------------------------------------------------------------ the stop generation (addressee.split)
    def _split_stop_on(self) -> bool:
        a = getattr(self, "_addr", None)
        sp = a.cfg.split if a is not None else None
        return sp is not None and bool(sp.hold_draft_until_audio or sp.joint_verdict or sp.restore_cancelled
                                       or sp.piece_set_resume)

    def _stop_blocks(self, turn_id: str | None, injected: bool = False, draft: Any = None) -> bool:
        """After the stop button nothing that was asked for before it speaks: a reply to a turn whose speech began
        before it, a resumption / restore of a reply from before it, an announcement (until the user begins a new
        turn). Judged by stop generations (the generation a turn's speech began in, the one a reply was created in),
        not by clock times. Only with the split keys on."""
        if not self._split_stop_on():
            return False
        cur = getattr(self, "_stop_version", 0)
        if cur == 0:
            return False
        gens = getattr(self, "_turn_stop_v", {})
        if draft is not None:
            root = self.session.responses.get(self._draft_root(draft))
            return root is None or root.stop_v is None or root.stop_v != cur
        if injected:
            return not any(g == cur for g in gens.values())
        g = gens.get(turn_id) if turn_id is not None else None
        return g is not None and g != cur

    def _split_halted(self, resp: Any) -> bool:
        return self._draft_root(resp) in getattr(self, "_halted_drafts", {})

    def _hold_words(self, turn_id: str, text: str, source: str) -> None:
        try:
            self._hold_words_inner(turn_id, text, source)
        except Exception:  # noqa: BLE001 - a side path: never breaks the turn it is called from
            log.exception("hold words failed")

    def _hold_words_inner(self, turn_id: str, text: str, source: str) -> None:
        """Words of a user turn reached the controller (early / corrected / late transcript; ``probe``: the ear's
        transcript of the turn's end, for the pause check only). A pause or stop said over the held draft, or over
        a resumption of it, halts that draft - once the turn is known to be said to her: until its verdict it is a
        candidate (kept with the drafts it was said over); a bystander's wait phrase halts nothing. Late words also
        reach the gate's turn (the piece-set rule waits for them)."""
        if not self._split_pause_on() or not text:
            return
        from alicization.turn.stop_intent import hold_intent
        a = self._addr
        st = a.turns.get(turn_id) if turn_id else None
        if st is not None and source in ("late", "prepare_history") and st.t_transcript is None and not st.text:
            st.text = text.strip()
            st.status = "ok"
            st.late_text = True
            st.changed.set()
        kind = hold_intent(text)
        if kind is None:
            return
        t_turn = st.t0 if st is not None else time.monotonic()
        h = self._held
        drafts = []
        if h is not None:
            drafts.append(h["resp"])
        cur = self.session.current_response
        if cur is not None and getattr(cur, "resume_of", None):
            drafts.append(cur)
        drafts = [r for r in drafts if (self.session.responses.get(self._draft_root(r)) is not None
                                        and self.session.responses[self._draft_root(r)].created_at <= t_turn)]
        if not drafts:
            return
        verdict = self._split_verdict_of(st) if st is not None else {"addressed": True}
        if verdict is None:
            prev = a.pause_cand.get(turn_id)
            keep = list(prev[2]) if prev else []
            keep += [r for r in drafts if all(r is not x for x in keep)]
            a.pause_cand[turn_id] = (kind, text, keep)
            self.session.log("resume.pause_candidate", turn_id=turn_id, intent=kind, text=text)
            return
        if verdict.get("addressed") is False:
            self.session.log("resume.pause_not_to_her", turn_id=turn_id, intent=kind, text=text)
            return
        for r in drafts:
            self._split_halt(r, kind, text)

    def _split_verdict_of(self, st: Any) -> dict[str, Any] | None:
        """Whether a pause this turn holds was said to her: its own verdict; None = not yet. A piece judged together
        with another one (either side of a join) has no verdict of its own - the joint verdict may be another
        voice's - and its pause counts (stopping is the safe side)."""
        if st.joined_into is not None or st.joined is not None:
            return {"addressed": True}
        return st.decision if st.decided.is_set() and st.decision else None

    def _split_settle_pauses(self, turn_ids: list[str], addressed: bool) -> None:
        """The verdict of these turns is in: their pause candidates become facts (said to her) or go (only a turn
        judged on its own can refute its pause; see ``_split_verdict_of``)."""
        a = self._addr
        joint = len(turn_ids) > 1
        for tid in turn_ids:
            c = a.pause_cand.pop(tid, None)
            if c is None:
                continue
            kind, text, drafts = c
            if not addressed and not joint:
                self.session.log("resume.pause_not_to_her", turn_id=tid, intent=kind, text=text)
                continue
            for r in drafts:
                self._split_halt(r, kind, text)

    def _split_first_audio(self, resp: Any) -> None:
        """A reply of hers made its first sound: a hold kept past a "respond" verdict is dropped now."""
        h = self._held
        if h is not None and h.get("await_audio") is not None and resp is not h["resp"]:
            self._discard_held("respond")

    # ------------------------------------------------------------------ resumption
    async def _resume_held(self, reason: str) -> bool:
        """Speak the held reply on, from the start of the clause that was cut, as a new response (no brain call). A
        reply to the new turn that has no audio out yet is cancelled first; an audible one wins (the hold is dropped).
        False when there is nothing to resume."""
        h = self._held
        if h is None:
            return False
        if self._split_pause_on() and self._split_halted(h["resp"]):
            self._discard_held("halted")         # (addressee.split: a pause / stop was said over this draft)
            return False
        if self._stop_blocks(None, draft=h["resp"]):
            self._discard_held("stopped")        # (addressee.split: a draft from before the stop button)
            return False
        if h.get("no_talk_on"):
            self._discard_held("no_talk_on")     # (addressee.split: the pieces of this interruption gave no evidence)
            return False
        if not h["settled"].is_set():
            try:
                await asyncio.wait_for(h["settled"].wait(), self.cfg.final_ack_timeout_s + 0.5)
            except asyncio.TimeoutError:
                pass
        if self._held is not h or h["cut"] is None or self.closed:
            if self._held is h:
                self._discard_held("not_settled")
            return False
        cur = self.session.current_response
        if cur is not None and cur is not h["resp"] and cur.final_ack is None:
            if cur.first_audio_sent_at is not None:
                self._discard_held("floor_taken")
                return False
            await self._cancel_generation(reason="resume_held")
        # the cancelled reply's tasks finish first: its generation's ``finally`` closes ``self._clause_queue``, which
        # must still be its own queue then, not the resumption's
        stale = {t for t in (self._gen_task, self._tts_task) if t is not None and not t.done()}
        if stale:
            await asyncio.wait(stale, timeout=1.0)
        if self._held is not h:
            return False
        if (self._split_pause_on() and self._split_halted(h["resp"])) or self._stop_blocks(None, draft=h["resp"]):
            self._discard_held("halted")
            return False
        self._held = None
        t = h.get("timer")
        if t is not None and not t.done() and t is not asyncio.current_task():
            t.cancel()
        self._d3_settle_for(h["resp"])
        rc = self._resume
        old = h["resp"]
        src: HeldText = h["src"]
        epoch = self.session.epoch
        r = self.session.begin_response(old.turn_id, self.tts.new_handle())
        r._created_pos = self._input_audio_pos()
        if self._split_stop_on():
            r.stop_v = getattr(self, "_stop_version", 0)
        r.client, r.brain = old.client, old.brain
        r.resume_of = old.response_id
        r.resume_count = h["count"] + 1
        r.resume_source, r.resume_base = src, h["cut"]
        r.resume_post_start = int(h.get("post_tool_start", 0))
        r.resume_post_tool = bool(h.get("post_tool"))
        r.resume_item, r.resume_prefix, r.resume_dup, r.resume_merge = h["item"], h["prefix"], h["dup"], True
        r.resume_tail_pcm = h.get("tail_pcm")
        h["tail_pcm"] = None
        r.resume_sp_n = getattr(self, "_sp_n", 0)    # (tools_on_resume: speech since the resumption blocks the calls)
        if rc.keep_tts_context:
            r.tts_context_id = h["ctx"]
        lang = self.cfg.reply_language or "ja"
        self.gen_state = "streaming_text"
        gap_ms = (self.clock() - h["t"]) * 1000.0
        await self._emit("response.created", response_id=r.response_id, turn_id=r.turn_id, epoch=epoch,
                         audio_handle=r.audio_handle, reply_language=lang, input_language=self.cfg.input_language,
                         n_history=0, resume_of=old.response_id, **self._state_fields(),
                         **({"brain": r.brain} if r.brain is not None else {}))
        pcm_ev: dict[str, Any] = {}
        if rc.pcm_tail != "off":
            pcm_ev = {"pcm_tail": r.resume_tail_pcm is not None,
                      "pcm_tail_samples": (len(r.resume_tail_pcm) // 2) if r.resume_tail_pcm is not None else 0}
        await self._emit("response.resumed", response_id=r.response_id, resume_of=old.response_id,
                         from_clause=h["cut"], cut_partial=bool(h.get("partial")), since_interrupt_ms=round(gap_ms),
                         reason=reason, n_resumes=r.resume_count, swallowed=list(h["swallowed"]),
                         swallowed_text=h["swallowed_text"], gen_running=not src.done,
                         tts_context=bool(rc.keep_tts_context and h["parts"]), **pcm_ev)
        self._clause_queue = q = asyncio.Queue()
        self._tts_task = asyncio.create_task(
            self._tts_pump(r, epoch, resume_parts=h["parts"] if rc.keep_tts_context else None, queue=q))
        self._track_pump(self._tts_task)
        # (resume.tools_on_resume: a "respond" verdict during the hold - its reply then went - means the user's
        # words were for her: the kept calls are not run)
        tools_ok = h.get("await_audio") is None
        self._gen_task = asyncio.create_task(self._resume_feed(r, epoch, q, tools_ok=tools_ok))
        return True

    async def _resume_rehold_unsent(self) -> bool:
        """The user starts talking again before a resumption became audible (split across a pause): it is
        dropped unheard and held again, and the turn that follows decides once more. Not counted as a resumption."""
        r = self.session.current_response
        if (r is None or not r.resume_merge or r.first_audio_sent_at is not None or r.final_ack is not None
                or r.closed or self._held is not None):
            return False
        src: HeldText = r.resume_source
        if (r.extra_items or r.harness is not None
                or (src is not None and src.done and r.resume_base >= len(src.texts) and src.tool_result is None)):
            # (tools_on_resume) a resumption already in its tool round (the calls committed - by no_text, before any
            # sound of it) is not held again, as a reply with a tool round never is (_resume_eligible): the speech
            # goes the ordinary way. Nor is one with nothing left (no text, no kept calls): an empty hold
            return False
        tail_pcm = r.resume_tail_pcm
        await self._cancel_generation(reason="resume_rehold", keep_source=True)
        r.resume_tail_pcm = None
        if hasattr(r, "clear_pcm_cache"):
            r.clear_pcm_cache()
        det_pos = int(getattr(self.detector, "position", 0)) if getattr(self, "detector", None) is not None else 0
        post_start = int(getattr(r, "resume_post_start", 0))
        is_post_tool = bool(getattr(r, "resume_post_tool", False) or post_start > 0)
        held = {"resp": r, "src": src, "base": r.resume_base, "t": self.clock(), "pos": det_pos,
                "post_tool_start": post_start, "post_tool": is_post_tool, "reason": "rehold", "keep_gen": False,
                "settled": asyncio.Event(), "cut": r.resume_base, "item": r.resume_item, "prefix": r.resume_prefix,
                "dup": r.resume_dup, "parts": sentence_parts(src.texts, r.resume_base, floor=post_start),
                "partial": bool(r.resume_dup),
                "left": remaining_chars(src.texts, r.resume_base, 1.0), "claimed": None,
                "count": max(0, r.resume_count - 1), "ctx": r.tts_context_id or r.response_id,
                "swallowed": [], "swallowed_text": "", "tail_pcm": tail_pcm}
        held["settled"].set()
        held["t_mono"] = time.monotonic()
        held["timer"] = asyncio.create_task(self._resume_hold_timer(held))
        self._held = held
        self.session.log("resume.held", response_id=r.response_id, reason="rehold", clauses=len(src.texts),
                         gen_running=not src.done, base=r.resume_base)
        return True

    async def _resume_feed(self, r: Any, epoch: int, q: asyncio.Queue, tools_ok: bool = True) -> None:
        """The resumed reply's clauses, from the held text source (it may still be growing). With
        resume.tools_on_resume, the tool calls the held generation ended in are run after its text."""
        src: HeldText = r.resume_source
        i = r.resume_base
        try:
            while True:
                await src.wait_beyond(i)
                if self.session.epoch != epoch:
                    return
                if i >= len(src.texts):
                    if (self._resume.tools_on_resume and src.tool_result is not None
                            and await self._resume_run_tools(r, epoch, q, src, tools_ok)):
                        return
                    break
                text = src.texts[i]
                i += 1
                c = ClauseRecord(index=len(r.clauses), text=text, t_text=self.clock())
                r.clauses.append(c)
                r.text_full += text
                if r.first_clause_at is None:
                    r.first_clause_at = r.first_token_at = c.t_text
                await self._emit("response.text.delta", response_id=r.response_id, epoch=epoch, text=text,
                                 clause_index=c.index, tokens=0)
                await q.put((c, False))
            r.gen_done_at = self.clock()
            if self.session.epoch == epoch and r.status != "failed":     # (a failed TTS ended the reply already)
                self.gen_state = "idle"
                await self._emit("response.text_done", response_id=r.response_id, epoch=epoch, n_clauses=len(r.clauses),
                                 text=r.text_full, timing={"resumed": True}, **self._state_fields())
        except asyncio.CancelledError:
            # kept calls this resumption will not run: dropped, once - unless they stay for the next verdict (held
            # again: by _interrupt -> _resume_hold, or _resume_rehold_unsent, whose cancel says resume_rehold)
            h = self._held
            if not (getattr(r, "cancel_reason", None) == "resume_rehold" or (h is not None and h["src"] is src)):
                self._resume_drop_kept(src, r, "tts_failed" if r.status == "failed"
                                       else f"cancelled:{getattr(r, 'cancel_reason', None) or 'cancel'}",
                                       resume_of=r.resume_of)
            raise
        except Exception as e:  # noqa: BLE001 - as DuplexController._generate: the reply fails, the floor is freed
            log.exception("resumed reply failed")
            self._resume_drop_kept(src, r, "error", resume_of=r.resume_of)
            if self.session.epoch == epoch:
                r.status = "failed"
                await self._emit("error", code="generate_failed", message=str(e), response_id=r.response_id)
                self.gen_state = "idle"
        finally:
            await q.put(None)

    # ------------------------------------------------------------------ resume.tools_on_resume
    def _resume_keep_tools(self, resp: Any, item: Any) -> bool:
        """The held generation ended in tool calls: keep them with its text (True) or drop them as before (False:
        no harness, or the hold is already gone)."""
        src = resp.detached
        if src is None or src.done or getattr(self, "harness", None) is None or resp.harness is None:
            return False
        src.tool_result = item
        src.tool_state = resp.harness
        self.session.log("resume.tools_kept", response_id=resp.response_id,
                         calls=[c.get("name") for c in item.tool_calls])
        return True

    def _resume_user_words(self, turn_id: str, max_turns: int = 3) -> str:
        """What the user said that the held reply answers (HarnessHooks._recent_user_words, but past the held reply's
        own history item, which a tool round in the normal flow never sees)."""
        out: list[str] = []
        for h in reversed(self.session.history):
            if h.role == "assistant" and h.turn_id == turn_id:
                continue
            if h.role == "assistant" and h.text:
                break
            if h.role == "user" and h.text and h.status not in ("pending", "unclear"):
                out.append(h.text)
                if len(out) >= max_turns:
                    break
        return " ".join(reversed(out))

    @staticmethod
    def _resume_take_kept(src: HeldText) -> tuple[Any, dict[str, Any] | None]:
        """The kept calls leave the held text (the one place they do: run or dropped, never both, at most once)."""
        item, st0 = src.tool_result, src.tool_state
        src.tool_result = src.tool_state = None
        return item, st0

    def _resume_drop_kept(self, src: HeldText | None, resp: Any, why: str, **extra: Any) -> None:
        """Drop the calls kept on ``src`` (no-op without any) with ``resume.tools_dropped``."""
        if src is None or src.tool_result is None:
            return
        item, _ = self._resume_take_kept(src)
        self.session.log("resume.tools_dropped", response_id=resp.response_id, calls=[c.get("name") for c in
                                                                                     item.tool_calls],
                         why=why, **extra)

    def _resume_tools_eligible(self, src: HeldText, tools_ok: bool, turn_id: str | None = None) -> str | None:
        """Gate 1: return a blocking reason if kept calls may not run, or None when eligible. ``turn_id``: the turn of
        the held reply (controller.resume.pause_hold: a pause-only turn's calls never run)."""
        names = [c.get("name") or "" for c in src.tool_result.tool_calls]
        if self._resume.pause_hold and turn_id is not None and turn_id in getattr(self, "_pause_turns", {}):
            return "pause_only"
        if not tools_ok:
            return "respond_turn"
        if getattr(self, "harness", None) is None or src.tool_state is None:
            return "no_harness"
        if not all(self._tool_class(n) != "write" for n in names):
            return "write"
        if any(cls == "weak" for _tid, cls, _why in src.evidence):
            return "weak_piece"
        return None

    def _resume_played(self, r: Any, t0: float, tol: int) -> tuple[str | None, float | None]:
        """(how, since) once the resumption's text is out: ``no_text`` (nothing to say - the held text had been played
        before the cut - or every clause rendered to nothing: since = ``t0``, entering the commit point), ``ack`` (the
        page's progress ack reached the end of the last clause with audio), ``estimate`` (no ack: first audio + the
        audio's length, or the last clause's own start + its length when synthesis / generation stalled, + 0.4 s);
        (None, None) while it is not. A trailing clause the pump rendered to nothing (``ClauseRecord.skipped``, set by
        ``_tts_pump``) is left out."""
        from alicization.core.session import DOWNLINK_RATE
        ref = None
        for c in reversed(r.clauses):
            if c.end_sample is not None:
                ref = c
                break
            if c.skipped:
                continue                             # (the pump rendered it to nothing: no audio will come)
            return None, None                        # still to be synthesized / being synthesized
        if ref is None:
            return "no_text", t0
        fa = r.first_audio_sent_at
        if fa is None:
            return None, None
        if r.rendered_samples > 0 and r.rendered_samples >= ref.end_sample - tol:
            return "ack", fa
        own = (ref.t_first_audio if ref.t_first_audio is not None else fa) + \
            (ref.end_sample - (ref.start_sample or 0)) / DOWNLINK_RATE
        if self.clock() >= max(fa + ref.end_sample / DOWNLINK_RATE, own) + 0.4:
            return "estimate", fa
        return None, None

    async def _resume_tools_commit(self, r: Any, epoch: int, q: asyncio.Queue) -> tuple[str, str, float]:
        """Gate 2, the commit point: ("commit", ack | estimate | no_text) once the resumption's text is out
        (``_resume_played``), at least ``tools_commit_min_ms`` after its first sound (no text: after entering here),
        the input is quiet and no T1 is deciding - and then only if nobody spoke since the resumption (else ("drop",
        "user_spoke"): someone spoke over it and she was not cut). Speech that does cut her comes first: the reply
        is cut / replaced -> ("gone", "cut"), the calls stay on the held text. ("drop", tts_failed | commit_timeout)
        otherwise. The third value: ms waited."""
        from alicization.core.session import DOWNLINK_RATE
        from alicization.turn.endpoint import InputState
        rc = self._resume
        t0 = self.clock()
        tol = int(0.05 * DOWNLINK_RATE)
        quiet_since: float | None = None
        sp_seen = getattr(r, "resume_sp_n", 0)
        settle_s = 2 * float(getattr(self.cfg, "overlap_turn_end_wait_ms", 0.0) or 0.0) / 1000.0 + 0.3
        while True:
            waited = (self.clock() - t0) * 1000.0
            if self.closed or self.session.epoch != epoch or self._clause_queue is not q:
                return "gone", "cut", waited
            if r.status == "failed":
                return "drop", "tts_failed", waited
            if waited >= 10000.0:
                return "drop", "commit_timeout", waited
            played_by, since = self._resume_played(r, t0, tol)
            t1 = self._t1
            sp = getattr(self, "_sp_n", 0)
            if sp != sp_seen:
                # (speech came and went between two polls - the uplink comes in bursts: quiet counts from now)
                sp_seen, quiet_since = sp, None
            quiet = self.detector.state is InputState.SILENCE
            quiet_since = (quiet_since if quiet_since is not None else self.clock()) if quiet else None
            ovl = getattr(self, "_overlap_task", None)
            if (played_by is not None and self.clock() - since >= rc.tools_commit_min_ms / 1000.0 and quiet
                    and (t1 is None or t1["decided"].is_set()) and (ovl is None or ovl.done())):
                spoke = (self._tools_spoke_since(getattr(r, "resume_sp_n", 0))
                         if hasattr(self, "_tools_spoke_since")
                         else getattr(self, "_sp_n", 0) != getattr(r, "resume_sp_n", 0))
                if not spoke:
                    return "commit", played_by, waited
                # someone spoke since the resumption. Their turn_end puts the detector back to SILENCE at once, while
                # the controller may still be deciding whether that speech cuts her (the turn_end branch waits up to
                # 2 x overlap_turn_end_wait_ms for the overlap phrase, then absorbs or interrupts): the calls are
                # dropped only once the input has stayed quiet past that, and she was not cut meanwhile
                if self.clock() - quiet_since >= settle_s:
                    await asyncio.sleep(0)
                    if self.closed or self.session.epoch != epoch or self._clause_queue is not q:
                        return "gone", "cut", (self.clock() - t0) * 1000.0
                    return "drop", "user_spoke", waited
            await asyncio.sleep(0.02)

    async def _resume_run_tools(self, r: Any, epoch: int, q: asyncio.Queue, src: HeldText, tools_ok: bool) -> bool:
        """The resumption has queued the held text: the calls its generation ended in run as the tool round the reply
        would have had (same harness state, the continuation streams into this reply) - only when eligible (gate 1:
        read-only, no "respond" verdict during the hold, no weak swallowed piece; else dropped) and only at the
        commit point (gate 2, ``_resume_tools_commit``). Taken off the held text when committed, at most once; a
        resumption cut before its commit point leaves them on the held text for the next verdict. False = not run."""
        why = self._resume_tools_eligible(src, tools_ok, r.turn_id)
        if why is not None:
            self._resume_drop_kept(src, r, why, resume_of=r.resume_of)
            return False
        verdict, by, waited = await self._resume_tools_commit(r, epoch, q)   # (cancelled: _resume_feed decides)
        if verdict == "gone":
            return False                             # (still on the held text: a re-hold keeps them)
        if verdict != "commit" or src.tool_result is None:
            self._resume_drop_kept(src, r, by, resume_of=r.resume_of, waited_ms=round(waited))
            return False
        item, st0 = self._resume_take_kept(src)
        names = [c.get("name") or "" for c in item.tool_calls]
        st = dict(st0)
        st.update(round_items=list(st0.get("round_items") or []), mark=0,
                  round_prefix="".join(src.texts[: r.resume_base]), user_words=self._resume_user_words(r.turn_id))
        if "executed_tool_keys" in st0:
            st["executed_tool_keys"] = set(st0["executed_tool_keys"])
        r.harness = st
        if not self._harness_take_calls(r, None, item):
            r.harness = None
            self.session.log("resume.tools_dropped", response_id=r.response_id, resume_of=r.resume_of, calls=names,
                             why="not_offered")
            return False
        self.session.log("resume.tools_run", response_id=r.response_id, resume_of=r.resume_of, calls=names,
                         waited_ms=round(waited), by=by)
        if getattr(self, "_addr", None) is not None:
            await self._addr_wait_decided(r.turn_id)
        lang = self.cfg.reply_language or "ja"
        history, _ = self.session.history_for_model(exclude_turn=r.turn_id, merge_user_turns=self.cfg.merge_user_turns,
                                                    max_items=self.cfg.history_max_items)
        text_history = [x for x in history if x["role"] in ("user", "assistant")]
        cont = await self._harness_tool_round(r, epoch)
        forced, rewrite = False, None
        # (the loop of DuplexController._generate after a "tools" round, for this reply)
        while cont is not None and self.session.epoch == epoch and self._clause_queue is q:
            res = await self._respond_once(r, epoch, None, text_history, lang, self.clock(), forced, cont,
                                           **({"rewrite": rewrite} if rewrite is not None else {}))
            if res == "retry":
                forced = True
                continue
            if res == "rewrite":
                forced, rewrite = True, getattr(r, "lang_rewrite_text", "") or ""
                continue
            if res == "say_retry":
                forced = bool((r.harness or {}).get("think_said", {}).get("force"))
                continue
            if res in ("number_retry", "echo_retry"):
                continue
            if res == "tools":
                if getattr(self, "_addr", None) is not None:
                    await self._addr_wait_decided(r.turn_id)
                cont = await self._harness_tool_round(r, epoch)
                forced = False
                continue
            return True                          # the request finished the reply (response.text_done)
        if self.session.epoch == epoch:
            await self._finish_text(r, epoch, r.text_full, {})
        return True

    def _resume_tts_context(self, resp: Any, clause: Any, extra: dict[str, Any], resume_parts: int | None) -> int | None:
        """keep_tts_context: every continue-mode request carries its clause position and asks the worker to keep the
        context on cancel; the first clause of a resumption that continues a sentence asks for that sentence back."""
        if not self._resume.keep_tts_context:
            return resume_parts
        ctx = dict(extra["context"])
        seq = resp.resume_base + clause.index
        ctx["keep"] = True
        ctx["seq"] = seq
        if resume_parts and resp.resume_merge:
            ctx["resume_seq"] = seq
            ctx["reset"] = False
        extra["context"] = ctx
        return None

    def _d3_settle_for(self, resp: Any) -> None:
        """A resumed reply is not a D3 miss (its history is merged by the resumption, not restored)."""
        w = getattr(self, "_d3_watch", None)
        if w is not None and w["resp"] is resp:
            w["done"] = True
            self._d3_watch = None
        for tid, w in list(getattr(self, "_d3_by_turn", {}).items()):
            if w["resp"] is resp:
                w["done"] = True
                self._d3_by_turn.pop(tid, None)

    # ------------------------------------------------------------------ T1: the closed turn decides
    def _t1_held(self, t1: dict[str, Any]) -> dict[str, Any] | None:
        h = self._held
        return h if (h is not None and h["claimed"] == t1["turn_id"]) else None

    def _t1_begin(self, turn_id: str, audio: Any, ev: Any) -> None:
        old = self._t1
        prev: list[str] = []
        if old is not None and not old["decided"].is_set():
            old["task"].cancel()
            old["decided"].set()
            prev = old["prev"] + [old["turn_id"]]
        h = self._held
        if h is not None and (h["claimed"] is None or h["claimed"] in prev):
            h["claimed"] = turn_id
        t1 = {"turn_id": turn_id, "audio": audio, "speech_ms": getattr(ev, "speech_ms", None),
              "audio_s": len(audio) / 16000.0, "decided": asyncio.Event(), "decision": None, "late": False,
              "prev": prev, "early": asyncio.get_running_loop().create_future(), "t0": self.clock()}
        self._t1 = t1
        t1["task"] = asyncio.create_task(self._t1_run(t1))

    def _t1_on_transcript(self, turn_id: str, item: dict[str, Any]) -> None:
        t1 = self._t1
        if t1 is not None and t1["turn_id"] == turn_id and not t1["early"].done():
            t1["early"].set_result((item.get("text") or "", item.get("language"), item.get("status", "ok"), "early"))

    async def _t1_transcript(self, t1: dict[str, Any]) -> tuple[str, str | None, str, str]:
        """(text, language, status ok | unclear | failed | timeout, source early | ear): the cascade brain's early
        transcript or the ear's, whichever comes first."""
        tasks: set[asyncio.Future] = {t1["early"]}
        ear = None
        if self.overlap is not None:
            req = (self._ear_phrase_language() if hasattr(self, "_ear_phrase_language")
                   else ("auto" if self._ear_auto() else ("zh" if self.cfg.input_language == "zh" else "ja")))
            ear = asyncio.create_task(self._ear(self.overlap, "phrase", t1["audio"], req))
            tasks.add(ear)
        deadline = self.clock() + self._resume.transcript_timeout_ms / 1000.0
        try:
            while tasks:
                left = deadline - self.clock()
                if left <= 0:
                    break
                done, tasks = await asyncio.wait(tasks, timeout=left, return_when=asyncio.FIRST_COMPLETED)
                for d in done:
                    if d is t1["early"]:
                        text, lang, status, src = d.result()
                        return text, lang, ("ok" if status == "ok" else str(status)), src
                    if d.exception() is None:
                        text, lang = d.result()
                        return text, lang, "ok", "ear"
            return "", None, "timeout", "none"
        finally:
            if ear is not None and not ear.done():
                ear.cancel()

    async def _t1_run(self, t1: dict[str, Any]) -> None:
        decision, why, info = "respond", "error", {"turn_id": t1["turn_id"]}
        try:
            h = self._t1_held(t1)
            if h is not None and not h["settled"].is_set():
                try:
                    await asyncio.wait_for(h["settled"].wait(), self.cfg.final_ack_timeout_s + 0.5)
                except asyncio.TimeoutError:
                    pass
            # the addressee gate's own hook (core/addressee_hooks.py) decides the turns it gates; other turns get the
            # default rule below. Any other hook is called for every turn, as before.
            gate_hook = getattr(self, "_addr", None) is not None and self._addressee_hook == getattr(self, "_addr_hook", None)
            owns_fn = getattr(self, "_addressee_owns", None) if gate_hook else None
            owns = self._addressee_hook is not None and owns_fn is not None and owns_fn(t1["turn_id"])
            if owns:
                # the addressee gate (core/addressee_hooks.py) has the turn's transcript from the cascade brain: no
                # transcript wait / extra ear call here; its decision comes first, the text from its state
                pre = await self._addressee_hook({"turn_id": t1["turn_id"]})
                text, lang, status, source = self._addressee_transcript(t1["turn_id"])
            else:
                text, lang, status, source = await self._t1_transcript(t1)
            h = self._t1_held(t1)
            last = next((x.text for x in reversed(self.session.history) if x.role == "assistant"), "")
            info = {"turn_id": t1["turn_id"], "text": text, "language": lang, "status": status,
                    "transcript_source": source, "speech_ms": t1["speech_ms"], "audio_s": t1["audio_s"],
                    "audio": t1["audio"], "held": h is not None,
                    "reply_text": ("".join(h["src"].texts[: (h["cut"] or 0) + 1]) if h is not None else last),
                    "prev_turns": list(t1["prev"])}
            if owns:
                decision, why = pre, "hook"
            elif self._addressee_hook is not None and owns_fn is None:
                decision, why = await self._addressee_hook(info), "hook"
            else:
                decision, why = self._resume_default_rule(info, h)
                if getattr(self, "_ovl2", None) is not None:
                    decision, why = await self._ovl2_t1(info, h, decision, why)   # controller.overlap2
                # controller.resume.resume_evidence: a resumption needs strong evidence (no addressee gate on
                # this path: the turn counts as said to her)
                decision, why = self._resume_evidence_gate(t1["turn_id"], text, decision, why, addressed=True,
                                                           rule="no_gate", speaker="none", status=status,
                                                           language=lang,
                                                           held_gone=h is not None and self._held is not h)
            if decision not in DECISIONS:
                decision, why = "respond", f"bad_decision:{decision}"
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - no decision: answer as before
            decision, why = "respond", f"error:{type(e).__name__}"
        try:
            if self._t1 is t1:
                t1["decision"] = decision
                await self._t1_apply(t1, decision, why, info)
        finally:
            t1["decided"].set()
            if self._t1 is t1:
                self._t1 = None

    # ------------------------------------------------------------------ resume.resume_evidence (B2)
    def _resume_evidence(self, turn_id: str, text: str, *, addressed: bool, rule: str, speaker: str, status: str,
                         joined: bool, language: str | None = None) -> tuple[str, str, float | None]:
        """(strong | weak, why, the second look's P(yield) or None) of a closed turn that would talk her on over the
        held reply. ``text``: both pieces of a joined turn. Rule evaluation order checks explicit go-on, stop/pause,
        and joined turns opening with a repair opener (e.g. "Oh no." + "uh-huh")."""
        if not addressed:
            # not said to her: the verdict stands, only the evidence is noted (for the kept calls, B3)
            if rule in ("background_level", "low_asr_conf", "no_words", "lone_filler") or speaker in ("other", "known"):
                return "strong", f"not_addressed:{rule}", None
            return "weak", f"not_addressed_weak:{rule}", None
        from alicization.turn.overlap import OVERLAP_STRIP_RE
        from alicization.turn.repair_opener import explicit_go_on, repair_opener
        t = text or ""
        if status != "ok" or not OVERLAP_STRIP_RE.sub("", t):
            return "strong", "no_words", None                                    # 1
        if explicit_go_on(t):
            return "strong", "go_on", None                                       # 2
        if repair_opener(t) is not None:
            return "weak", "repair_opener", None                                 # 3
        if joined and _opens_with_repair(t):
            return "weak", "repair_opener_piece", None                           # 3b
        from alicization.turn import second_look as sl
        # the language of rule 4 is the one _ovl2_t1 -> _ovl2_judge used: the same _ovl2_lang(text, language)
        # (ASR language on the no-gate path, text_language of this text on the gate's path)
        lang, en = self._ovl2_lang(t, language), self._ovl2_en()
        # (the English closed class says True for "no words at all" and ignores digits: a text judged as English
        # with no latin word, or with digits / non-Latin tokens beside it (e.g. '50', 'Yeah, 50') in an English
        # session - is no English backchannel)
        latin_ok = not (en and lang == "en") or (re.search(r"[a-z]", t.lower()) is not None
                                                 and re.search(r"[\d\u3040-\u30ff\u3400-\u9fff]", t) is None)
        if latin_ok and sl.in_backchannel_class(t, lang, en_class=en):
            return "strong", "closed_class", None                                # 4
        if joined:
            return "weak", "joined_no_look", None                                # 5
        look = getattr(self, "_ovl2_t1_info", {}).get(turn_id)
        if look is None:
            return "weak", "no_look", None                                       # 8
        probs = look.get("probs") or {}
        p = probs.get("yield")
        if p is None:
            # a verdict without probabilities (the closed class short cut): its label stands
            return ("weak", "look_yield", None) if look.get("label") == "yield" else ("strong", "look", None)
        p = float(p)
        if p <= self._resume.weak_yield_p:
            return "strong", "look", p                                           # 6
        return "weak", "look_yield", p                                           # 7

    def _resume_evidence_gate(self, turn_id: str, text: str, decision: str, why: str, *, addressed: bool, rule: str,
                              speaker: str, status: str = "ok", joined: bool = False, language: str | None = None,
                              held_gone: bool = False) -> tuple[str, str]:
        """controller.resume.resume_evidence: the evidence of a closed turn that is about to talk her on over a held
        reply (``decision == "resume"`` with ``self._held`` set) - strong / weak; with ``strong``, an addressed turn on
        weak evidence is answered instead (``respond``, why ``weak_evidence:<why>``) and its reply waits (the hold's
        ``weak`` / ``weak_until``). Called after the overlap2 second look, by ``_t1_run`` (no addressee gate) and
        ``AddresseeHooks._addr_decide`` (``text``: the same string as ``_addr_held_rule`` gets, both pieces of a
        joined turn). Synchronous (both callers are): events go to the session log. Returns (decision, why)."""
        rc = self._resume
        if decision != "resume":
            return decision, why
        if self._held is None or held_gone:
            if rc.resume_evidence == "strong" and addressed:
                # the hold went - or was replaced by another one - while the verdict was being made (the second
                # look's wait: too_little, ack_unknown, hold_max_s, a new reply's sound, the stop button): "resume"
                # would drop this turn said to her with nothing (or something else) to talk on - answered instead
                # (no weak-evidence hold: there is nothing to wait for). ``held_gone``: the caller saw the hold change
                self.session.log("resume.evidence", turn_id=turn_id, cls="weak", why="held_gone", p_yield=None,
                                 mode=rc.resume_evidence, addressed=addressed, changed=True)
                return "respond", "weak_evidence:held_gone"
            return decision, why
        cls, ev_why, p = self._resume_evidence(turn_id, text, addressed=addressed, rule=rule, speaker=speaker,
                                               status=status, joined=joined, language=language)
        store = self.__dict__.setdefault("_t1_ev", {})
        store[turn_id] = (cls, ev_why)
        for k in list(store)[:-16]:
            del store[k]
        changed = rc.resume_evidence == "strong" and addressed and cls == "weak"
        self.session.log("resume.evidence", turn_id=turn_id, cls=cls, why=ev_why,
                         p_yield=None if p is None else round(p, 4), mode=rc.resume_evidence, addressed=addressed,
                         changed=changed)
        if not changed:
            return decision, why
        self._resume_weak_hold(turn_id)
        return "respond", f"weak_evidence:{ev_why}"

    def _resume_weak_hold(self, turn_id: str, source: str | None = None) -> None:
        """The turn was answered on weak evidence: its reply (first audio and tool rounds) waits until the turn's last
        voiced frame + ``weak_hold_ms`` (the hold's ``weak_until``, which a late probe does not overwrite). Only on
        this turn's own pause-guard hold; without one (no probe, another turn's) the verdict alone changes.
        ``source`` (``"pause"``: controller.resume.pause_hold) goes into the event only when given."""
        rc = self._resume
        src = {"source": source} if source is not None else {}
        pp = getattr(self, "_pp", None)
        if rc.weak_hold_ms is not None:
            ms = float(rc.weak_hold_ms)
        else:
            top = pp.max_release_ms() if pp is not None else None
            ms = float(top) if top is not None else float(self.cfg.incomplete_hold_ms)
        hold = getattr(self, "_hold", None)
        why_not = None
        if hold is None:
            why_not = "no_hold"
        elif hold.get("turn_id") != turn_id:
            why_not = "other_turn"
        elif hold.get("epoch") != self.session.epoch:
            why_not = "epoch"
        if why_not is not None:
            self.session.log("resume.weak_hold", turn_id=turn_id, applied=False, hold_ms=ms, until_in_ms=None,
                             why_not=why_not, **src)
            return
        base = hold.get("speech_end")
        if base is None:
            base = hold.get("t_turn_end")
        if base is None:
            base = self.clock()
        hold["weak"] = True
        hold["weak_until"] = base + ms / 1000.0
        self.session.log("resume.weak_hold", turn_id=turn_id, applied=True, hold_ms=ms,
                         until_in_ms=round((hold["weak_until"] - self.clock()) * 1000.0, 1), why_not=None, **src)

    def _resume_pause_hold(self, turn_id: str, text: str, h: dict[str, Any] | None, audible: bool) -> None:
        """``controller.resume.pause_hold``: a turn answered with ``respond`` whose own
        words only ask her to wait (``pause_only``) and that is not judged "not said to her": the held draft (if
        any) is halted, the reply waits like a weak-evidence hold (``_resume_weak_hold``, source ``pause``) and the
        hold is marked ``pause`` (the tool gate's R6b runs none of that reply's tool rounds but pure ones). Called by
        ``_t1_apply`` after ``resume.decision``, only with the switch on and ``decision == "respond"``. A reply
        that is already audible keeps playing; only its later tool rounds are stopped."""
        from alicization.turn.repair_opener import pause_only
        if not pause_only(text):
            return
        a = getattr(self, "_addr", None)
        st = a.turns.get(turn_id) if a is not None else None
        if st is not None and st.decided.is_set() and (st.decision or {}).get("addressed") is False:
            return                                   # the gate's verdict: not said to her (no gate: said to her)
        # the turn by id (the tool gate's R6b and B3 read it): a reply restored on this turn after the hold was
        # cleared, or a resumption of its reply, runs no tool either (kept for the last 32 such turns)
        turns = self.__dict__.setdefault("_pause_turns", {})
        turns[turn_id] = True
        for k in list(turns)[:-32]:
            del turns[k]
        if h is not None and self._split_pause_on():
            self._split_halt(h["resp"], "pause", text)   # (a no-op when already halted)
        self._resume_weak_hold(turn_id, source="pause")
        # (the event's ``audible``: also a reply of this turn that has sounded and is settled already - it is no
        # longer the current response; _t1_apply's own ``audible`` stays as it is)
        audible = audible or any(r.turn_id == turn_id and not getattr(r, "resume_of", None)
                                 and r.first_audio_sent_at is not None
                                 for r in list(self.session.responses.values())[-8:])
        hold = getattr(self, "_hold", None)
        applied = bool(hold is not None and hold.get("turn_id") == turn_id and hold.get("epoch") == self.session.epoch
                       and hold.get("weak"))
        if applied:
            hold["pause"] = True
        self.session.log("resume.pause_hold", turn_id=turn_id, applied=applied, held=h is not None, audible=audible,
                         text=text)

    def _resume_default_rule(self, info: dict[str, Any], h: dict[str, Any] | None) -> tuple[str, str]:
        """Without an addressee gate: resume when the closed turn's full transcript is empty / unclear or judged a backchannel by the overlap judge (as a whole phrase); respond otherwise."""
        from alicization.turn.overlap import OVERLAP_STRIP_RE, legacy_lists, rule_decision
        from alicization.turn.stop_intent import detect_stop
        if h is None:
            return "respond", "not_held"
        text, status = info["text"] or "", info["status"]
        if status in ("failed", "timeout"):
            return "respond", f"transcript_{status}"
        if text and detect_stop(text) is not None:
            return "respond", "stop"
        norm = OVERLAP_STRIP_RE.sub("", text)
        if status == "unclear" or not norm:
            return "resume", "empty"
        # (no echo rule here: on a full turn a user correction often repeats a word from the assistant's reply
        # for her own voice; the overlap path's echo filter already keeps her voice from interrupting)
        if not self._resume.rejudge_full_transcript:
            return "respond", "no_rejudge"
        speech_s = (info.get("speech_ms") or 0.0) / 1000.0
        cap = self.cfg.overlap_absorb_backchannel_max_s
        if cap is not None and speech_s > cap:
            return "respond", "long"
        if self._judge is not None:
            dec, _ = self._judge.decide(text, info.get("language"), self.cfg.input_language, False,
                                        speech_s or info.get("audio_s"))
        else:
            dec = rule_decision(norm, legacy_lists(norm, self.cfg.input_language), False)
        return ("resume" if dec in ("backchannel", "ignore") else "respond"), f"judge:{dec}"

    async def _t1_apply(self, t1: dict[str, Any], decision: str, why: str, info: dict[str, Any]) -> None:
        h = self._t1_held(t1)
        turn_ids = t1["prev"] + [t1["turn_id"]]
        cur = self.session.current_response
        new = cur if (cur is not None and cur.turn_id in turn_ids and not cur.resume_merge) else None
        audible = new is not None and new.first_audio_sent_at is not None
        await self._emit("resume.decision", turn_id=t1["turn_id"], decision=decision, why=why, held=h is not None,
                         too_late=audible and decision != "respond", ms=round((self.clock() - t1["t0"]) * 1000.0),
                         text=info.get("text", ""), transcript_source=info.get("transcript_source"))
        if decision == "respond" and self._resume.pause_hold:
            self._resume_pause_hold(t1["turn_id"], info.get("text") or "", h, audible)
        if decision == "respond" or audible:
            if h is not None:
                if decision == "respond" and not audible and self._split_defer_discard(h, turn_ids):
                    return
                self._discard_held("respond" if decision == "respond" else "too_late")
            return
        joined = self._split_joined_ids(t1["turn_id"]) if getattr(self, "_addr", None) is not None else []
        turn_ids = joined + [x for x in turn_ids if x not in joined]   # (addressee.split.joint_verdict: both pieces)
        if getattr(self, "_addr", None) is not None and self._split_stop_on():
            # (addressee.split: only this turn and earlier pieces already judged not said to her are dropped with it; a
            # gated piece still waiting for its verdict - or judged said to her, e.g. the real turn piece_set held the
            # draft back for - keeps it: its own verdict decides it)
            a = self._addr

            def _not_hers(x: str) -> bool:
                st = a.turns.get(x)
                if st is None:
                    return True
                if x in a.dropped:
                    return True
                if st.joined_into is not None:
                    return True                  # (taken into a later piece: that piece's verdict covers it)
                return st.decided.is_set() and not (st.decision or {}).get("addressed")
            turn_ids = [x for x in turn_ids if x == t1["turn_id"] or _not_hers(x)]
        for tid in turn_ids:
            self._echo_dropped.add(tid)          # transcripts of these turns stay off the page, history and memory
        if new is not None and not new.closed and new.final_ack is None:
            await self._cancel_generation(reason="resume_held" if h is not None else "addressee_ignore")
        for tid in turn_ids:
            self.session.drop_user_turn(tid)
            w = self._d3_by_turn.pop(tid, None)
            if w is not None:
                w["done"] = True
        if self._hold is not None and self._hold.get("turn_id") in turn_ids:
            self._hold = None
        rst = self._split_restore_target(t1["turn_id"]) if getattr(self, "_addr", None) is not None else None
        if rst is not None:
            # addressee.split.restore_cancelled: the turn before was said to her and lost its reply to this one
            if h is not None:
                self._discard_held("restore")
            await self._emit("turn.ignored", turn_id=t1["turn_id"], turn_ids=turn_ids, text=info.get("text", ""),
                             why=why)
            await self._split_restore(rst, t1["turn_id"])
            return
        if h is not None and getattr(self, "_ovl2", None) is not None:
            self._ovl2_swallowed(t1, info)       # controller.overlap2: the next turn may take this one in
        if h is not None:
            # (resume_evidence) the evidence of the piece she talks on over goes with the held text (B3 reads it)
            ev = self.__dict__.setdefault("_t1_ev", {}).pop(t1["turn_id"], None) or ("weak", "no_evidence")
            h["src"].evidence.append((t1["turn_id"], ev[0], ev[1]))
            h["swallowed"] = list(dict.fromkeys(list(h.get("swallowed") or []) + turn_ids))
            h["swallowed_text"] = " ".join(x for x in (h.get("swallowed_text"), info.get("text", "")) if x)
            from alicization.turn.endpoint import InputState
            a = getattr(self, "_addr", None)
            if (a is not None and a.cfg.split.piece_set_resume and not (info.get("text") or "").strip()
                    and self.detector.state is InputState.SILENCE):
                # (addressee.split.piece_set_resume) a piece with no words is no evidence of a backchannel: speech
                # that starts within resume.decide_wait_ms decides instead
                t_end = time.monotonic() + self._resume.decide_wait_ms / 1000.0
                while time.monotonic() < t_end and self.detector.state is InputState.SILENCE and self._held is h:
                    await asyncio.sleep(0.02)
                self.session.log("resume.empty_piece_wait", turn_id=t1["turn_id"],
                                 speech=self.detector.state is not InputState.SILENCE)
                if self._held is not h:
                    return
            if self.detector.state is not InputState.SILENCE:
                # the user is already talking again (continuation split by a pause): defer resumption while held
                # stays for the turn that follows, which decides once more
                h["claimed"] = None
                self.session.log("resume.deferred", turn_id=t1["turn_id"], input_state=self.detector.state.value)
                return
            await self._resume_held(f"t1:{why}")
        else:
            await self._emit("turn.ignored", turn_id=t1["turn_id"], turn_ids=turn_ids, text=info.get("text", ""),
                             why=why)

    async def _await_t1(self, resp: Any, epoch: int) -> None:
        """Before the first audio of the reply to a turn T1 is deciding on: wait for the decision, at most
        decide_wait_ms (held) / _addressee_wait_ms; a later decision cannot stop this reply any more."""
        t1 = self._t1
        if t1 is None or t1["decided"].is_set() or resp.resume_merge or resp.turn_id not in (t1["prev"] + [t1["turn_id"]]):
            return
        limit = (self._resume.decide_wait_ms if self._t1_held(t1) is not None else self._addressee_wait_ms) / 1000.0
        t0 = self.clock()
        try:
            await asyncio.wait_for(t1["decided"].wait(), timeout=limit)
            timed_out = False
        except asyncio.TimeoutError:
            t1["late"] = True
            timed_out = True
        await self._emit("resume.decision_wait", response_id=resp.response_id, ms=round((self.clock() - t0) * 1000.0),
                         timed_out=timed_out, cancelled=self.session.epoch != epoch)

    def _resume_close(self) -> None:
        h = self._held
        self._held = None
        if h is not None:
            if h.get("timer") is not None:
                h["timer"].cancel()
            h["src"].cancel()
        t1 = self._t1
        self._t1 = None
        if t1 is not None and t1.get("task") is not None:
            t1["task"].cancel()
        r = self.session.current_response
        if r is not None and r.resume_source is not None:
            r.resume_source.cancel()
