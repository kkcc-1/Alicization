"""Tool calls wait for the pause guard (``controller.tools``).

A harness tool round ran as soon as the brain's call was parsed: the pause guard (``DuplexController._hold``: the
incompleteness probe's hold window) was only waited for before the reply's first audio frame, so a call written on
half a sentence (half an order number, a write before the correction) ran before the user went on. The gate here
sits in front of every tool round of a user reply (``HarnessHooks._harness_tool_round``) and says ``run``,
``blocked`` (the calls are answered with ``not_run`` results, or the reply ends: ``blocked_reply``) or ``gone``
(the reply was superseded while it waited).

This module holds the config, the tool classes and the controller mixin. ``wait_release: off`` (the default, and
any config without ``controller.tools``) = the gate lets everything through without a wait or an event: events are
exactly as before.

Shared with controller.resume (core/resume.py): ``self._tool_class(name)`` (one read-only list for the gate and the
tool calls of a resumed reply), ``self._sp_n`` (speech_started count) and the hold fields ``weak`` / ``weak_until``
/ ``failed``.
"""

from __future__ import annotations

import asyncio
import fnmatch
import math
from dataclasses import dataclass, fields
from typing import Any

# gate rules are active
GATE_READY = True

WAIT_RELEASE = ("off", "writes", "all")
BLOCKED_REPLY = ("not_run", "silent")
CLASSES = ("pure", "eager", "read_only", "write")      # lightest -> heaviest
_RANK = {c: i for i, c in enumerate(CLASSES)}

# what the brain reads in a not_run result (one per call of a blocked round)
NOT_RUN_NOTE = ("This action was not carried out: the user may not have finished speaking or may have changed the "
                "request. Do not say it was done. Briefly confirm with the user, then act on their answer.")
# ... when the user only asked her to wait (R6b, controller.resume.pause_hold: why ``pause_only``)
# R6c: the reply answers a turn whose earlier reply the pause guard dropped (the turn was never released)
RESTORED_WHY = "restored_after_pause"
_PAUSE_DROP = "user_resumed_after_pause"     # the pause guard's own cancel reason (controller._on_endpoint_event)
PAUSE_NOTE = ("The user asked you to wait, so this was not carried out. Do not say it was done and do not start it "
              "again on your own. Say a few words to show you are waiting, and let the user go on.")


@dataclass
class ToolsConfig:
    # off = no gate (as before); writes = writes wait for the pause guard; all = reads wait for it too
    wait_release: str = "off"
    # never gated: no side effect and nothing the user could still change by going on
    pure: tuple[str, ...] = ("think", "calc", "date_calc", "holiday_date", "get_datetime", "memory_search",
                             "task_list")
    # read-only (also the list controller.resume.tools_on_resume reads); a name in no list is a write
    read_only: tuple[str, ...] = ("web_search", "get_weather", "mail_recent", "mail_read", "agent_sessions",
                                  "agent_session_detail")
    # read-only tools that do not wait for the classifier's hold window (only for a weak-evidence hold)
    eager: tuple[str, ...] = ()
    # the longest a round waits in all (reads then run, writes are not run)
    max_wait_s: float = 4.0
    # a blocked round: not_run = each call gets a not_run result and the reply goes on; silent = the reply ends
    blocked_reply: str = "not_run"
    # a write is not run once the user started speaking again since the turn ended
    write_requires_quiet: bool = True
    # optional deterministic spoken receipt on silent read-only tool rounds (default off; benchmark/telephony opt-in)
    receipt: bool = False
    receipt_text: str = "Let me check."
    receipt_wait_s: float = 0.8
    receipt_wait_playback: bool = False
    receipt_playback_wait_s: float = 3.5
    receipt_playback_stall_s: float = 0.0
    receipt_playback_margin_s: float = 0.22
    # Strict exit arbitration (P0-#2): never bypass preamble drain on _holding(), lock post-drain margin to
    # uplink audio progress when available, and never dispatch tools while unrendered assistant audio remains.
    preamble_drain_strict: bool = False
    # Exempt utterances explicitly absorbed as low-interrupt backchannels or silent-phase benign wait phrases
    # from tripping R5 write ``user_spoke`` (background speech stays blocked per invariant I1.1).
    write_ignore_absorbed_backchannel: bool = False

    @classmethod
    def from_mapping(cls, m: dict[str, Any] | None) -> "ToolsConfig":
        m = dict(m or {})
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(m) - known)
        if unknown:
            raise ValueError(f"controller.tools: unknown keys {unknown}")
        if m.get("wait_release") is False:
            m["wait_release"] = "off"          # (YAML 1.1 reads a bare off as false)
        if "wait_release" in m and m["wait_release"] not in WAIT_RELEASE:
            raise ValueError(f"controller.tools.wait_release: {m['wait_release']!r} not in {WAIT_RELEASE}")
        if "blocked_reply" in m and m["blocked_reply"] not in BLOCKED_REPLY:
            raise ValueError(f"controller.tools.blocked_reply: {m['blocked_reply']!r} not in {BLOCKED_REPLY}")
        for k in ("pure", "read_only", "eager"):
            if k in m:
                v = m[k]
                if v is None:
                    v = ()
                if not isinstance(v, (list, tuple)) or not all(isinstance(x, str) for x in v):
                    raise ValueError(f"controller.tools.{k}: a list of tool names / fnmatch patterns")
                m[k] = tuple(v)
        if "max_wait_s" in m:
            v = m["max_wait_s"]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                raise ValueError("controller.tools.max_wait_s: a finite number >= 0")
            m["max_wait_s"] = float(v)
        if "write_requires_quiet" in m and not isinstance(m["write_requires_quiet"], bool):
            raise ValueError("controller.tools.write_requires_quiet: true or false")
        if "receipt" in m and not isinstance(m["receipt"], bool):
            raise ValueError("controller.tools.receipt: true or false")
        if "receipt_text" in m:
            v = m["receipt_text"]
            if not isinstance(v, str) or not v.strip():
                raise ValueError("controller.tools.receipt_text: a non-empty string")
            m["receipt_text"] = v.strip()
        if "receipt_wait_s" in m:
            v = m["receipt_wait_s"]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                raise ValueError("controller.tools.receipt_wait_s: a finite number >= 0")
            m["receipt_wait_s"] = float(v)
        if "receipt_wait_playback" in m and not isinstance(m["receipt_wait_playback"], bool):
            raise ValueError("controller.tools.receipt_wait_playback: true or false")
        for bk in ("preamble_drain_strict", "write_ignore_absorbed_backchannel"):
            if bk in m and not isinstance(m[bk], bool):
                raise ValueError(f"controller.tools.{bk}: true or false")
        for fk in ("receipt_playback_wait_s", "receipt_playback_stall_s", "receipt_playback_margin_s"):
            if fk in m:
                v = m[fk]
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                    raise ValueError(f"controller.tools.{fk}: a finite number >= 0")
                m[fk] = float(v)
        return cls(**m)


_DEFAULT = ToolsConfig()
POLL_S = 0.03                  # the gate re-reads the hold / T1 / input state this often while it waits


def _match(name: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(name, p) for p in patterns)


def tool_class(name: str | None, cfg: ToolsConfig | None = None) -> str:
    """pure | eager | read_only | write (fnmatch, in this order; an unknown name, a client tool, anything not listed
    is a write). A name in ``eager`` is read-only too."""
    if not name:
        return "write"            # (a "*" pattern must not make a nameless call read-only)
    c = cfg or _DEFAULT
    n = name
    if _match(n, c.pure):
        return "pure"
    if _match(n, c.eager):
        return "eager"
    if _match(n, c.read_only):
        return "read_only"
    return "write"


def round_class(calls: list[dict[str, Any]], cfg: ToolsConfig | None = None) -> str:
    """The heaviest class of a round's calls (write > read_only > eager > pure); no calls = pure."""
    out = "pure"
    for c in calls or ():
        k = tool_class(c.get("name"), cfg)
        if _RANK[k] > _RANK[out]:
            out = k
    return out


class ToolGateHooks:
    """DuplexController methods of controller.tools (state: ``_tools``, ``_sp_n``, ``_tool_sp_base``).

    Hold fields (on ``DuplexController._hold``, the current turn's pause guard), written elsewhere, read by the gate:
    ``weak`` (bool: the turn was answered on weak evidence, controller.resume.resume_evidence), ``weak_until``
    (controller clock: the weak-evidence hold ends; independent of the probe's ``until``), ``failed`` (bool: the
    incompleteness probe failed / timed out), ``pause`` (bool: the turn only asked her to wait,
    controller.resume.pause_hold; R6b runs none of the reply's tool rounds but pure ones).
    """

    _tools: ToolsConfig = _DEFAULT
    _sp_n: int = 0

    def _tools_init(self) -> None:
        """After ``_resume_init`` (the cross-check reads ``self._resume``)."""
        self._tools = ToolsConfig.from_mapping(getattr(self.cfg, "tools", None))
        self._sp_n = 0
        self._bg_sp_ids: set[int] = set()
        self._absorbed_bc_sp_ids: set[int] = set()
        self._tool_sp_base: dict[str, int] = {}
        rc = getattr(self, "_resume", None)
        if getattr(rc, "resume_evidence", "any") == "strong" and self._tools.wait_release == "off":
            raise ValueError("controller.resume.resume_evidence: strong needs controller.tools.wait_release "
                             "writes / all (the weak-evidence hold keeps tools waiting through the gate)")
        if getattr(rc, "pause_hold", False) is True and self._tools.wait_release == "off":
            raise ValueError("controller.resume.pause_hold: true needs controller.tools.wait_release writes / all "
                             "(R6b of the gate keeps the tools of a pause-only turn from running)")

    def _tools_note_speech(self, at_sample: int | None = None) -> None:
        """speech_started (every one, first thing in the endpoint handler)."""
        self._sp_n = getattr(self, "_sp_n", 0) + 1
        if at_sample is not None:
            sp_samples = self.__dict__.setdefault("_sp_samples", {})
            sp_samples[self._sp_n] = int(at_sample)
            cutoff = self._sp_n - 128
            if cutoff > 0 and len(sp_samples) > 128:
                for k in list(sp_samples):
                    if k < cutoff:
                        sp_samples.pop(k, None)

    def _tools_mark_bg_speech(self, sp_id: int | None = None) -> None:
        """Mark a speech_started id whose utterance was absorbed as background_level so it does not falsely
        trip ``_resume_tools_commit`` (read-only tools on resume). Write tools (``_tool_spoke``) never exempt it."""
        sid = getattr(self, "_sp_n", 0) if sp_id is None else int(sp_id)
        if sid <= 0:
            return
        bg = self.__dict__.setdefault("_bg_sp_ids", set())
        bg.add(sid)
        bc = getattr(self, "_absorbed_bc_sp_ids", None)
        if bc:
            bc.discard(sid)
        cutoff = getattr(self, "_sp_n", 0) - 128
        if cutoff > 0 and len(bg) > 128:
            bg.difference_update(x for x in list(bg) if x < cutoff)

    def _tools_unmark_bg_speech(self, sp_id: int | None) -> None:
        """Undo ``_tools_mark_bg_speech`` when an async background recheck determines the speech was addressed."""
        if sp_id is None:
            return
        bg = getattr(self, "_bg_sp_ids", None)
        if bg:
            bg.discard(int(sp_id))

    def _tools_spoke_since(self, base: int) -> bool:
        """True if any non-background speech_started occurred strictly after ``base``."""
        cur = getattr(self, "_sp_n", 0)
        if cur <= base:
            return False
        bg = getattr(self, "_bg_sp_ids", None)
        if not bg:
            return True
        return any(i not in bg for i in range(base + 1, cur + 1))

    def _tools_note_turn(self, turn_id: str) -> None:
        """A user turn closed: the speech_started count at its end (R5 compares against it)."""
        base = self.__dict__.setdefault("_tool_sp_base", {})
        base[turn_id] = getattr(self, "_sp_n", 0)
        for k in list(base)[:-64]:
            del base[k]

    def _tool_class(self, name: str | None) -> str:
        return tool_class(name, getattr(self, "_tools", None))

    def _tool_round_class(self, calls: list[dict[str, Any]]) -> str:
        return round_class(calls, getattr(self, "_tools", None))

    async def _tool_gate(self, resp: Any, epoch: int, calls: list[dict[str, Any]]) -> tuple[str, str]:
        """("run" | "blocked" | "gone", why) for one tool round of ``resp`` (called by ``_harness_tool_round``
        before ``harness.tool_calls``). Off, a round of pure tools only, or a reply that is not to a user turn
        (a notification announcement): ("run", "off") at once, no event. Must not suspend on that pass-through path
        (preserving exact event order when disabled). Otherwise applies read/write gating rules
        then one ``harness.tool_gate`` event. A read that cannot get its verdict runs; a write never does."""
        cfg = self._tools
        if cfg.wait_release == "off" or round_class(calls, cfg) == "pure":
            return "run", "off"
        if getattr(resp, "kind", "user") != "user":
            return "run", "off"
        cls = round_class(calls, cfg)
        t0 = self.clock()
        info: dict[str, Any] = {"probe": "none"}
        try:
            verdict, why = await self._tool_gate_wait(resp, epoch, calls, cls, t0, info)
        except asyncio.CancelledError:
            # the reply was cancelled while it waited (no await is safe here): session log only
            try:
                self.session.log("harness.tool_gate", **self._tool_gate_fields(resp, calls, cls, "gone", "cancelled",
                                                                               t0, info))
            except Exception:  # noqa: BLE001
                pass
            raise
        fields_ = self._tool_gate_fields(resp, calls, cls, verdict, why, t0, info)
        if getattr(self, "closed", False):
            self.session.log("harness.tool_gate", **fields_)   # the session is closing: no send to the client
        else:
            await self._emit("harness.tool_gate", **fields_)
        return verdict, why

    # ------------------------------------------------------------------ the gate's pieces
    def _tool_gate_gone(self, resp: Any, epoch: int) -> bool:
        return (self.session.epoch != epoch or bool(getattr(self, "closed", False))
                or getattr(resp, "status", "active") == "cancelled")

    def _tool_gate_hold(self, resp: Any, epoch: int) -> dict | None:
        """This reply's turn's pause guard, or None (no probe configured, or ``_hold`` belongs to another turn)."""
        hold = getattr(self, "_hold", None)
        if hold is None or hold.get("turn_id") != resp.turn_id or hold.get("epoch") != epoch:
            return None
        return hold

    def _tools_mark_absorbed_backchannel(self, sp_id: int | None = None, *, since_sample: int | None = None) -> None:
        """Mark speech_started id(s) whose utterance was explicitly absorbed as a low-interrupt backchannel or
        silent-phase benign wait/noise phrase (never background speech) so ``write_ignore_absorbed_backchannel``
        does not falsely trip R5 ``user_spoke`` during tool drain."""
        cur = getattr(self, "_sp_n", 0)
        bg = getattr(self, "_bg_sp_ids", None) or ()
        bc = self.__dict__.setdefault("_absorbed_bc_sp_ids", set())
        if sp_id is not None:
            sid = int(sp_id)
            if sid > 0 and sid not in bg:
                bc.add(sid)
        elif since_sample is not None:
            sp_samples = getattr(self, "_sp_samples", None)
            marked = False
            if sp_samples:
                s0 = int(since_sample)
                for sid, pos in list(sp_samples.items()):
                    if sid <= cur and pos >= s0 and sid not in bg:
                        bc.add(sid)
                        marked = True
            if not marked and cur > 0 and cur not in bg:
                bc.add(cur)
        else:
            if cur > 0 and cur not in bg:
                bc.add(cur)
        cutoff = cur - 128
        if cutoff > 0 and len(bc) > 128:
            bc.difference_update(x for x in list(bc) if x < cutoff)

    def _tool_spoke(self, resp: Any) -> bool:
        """R5: any speech_started since this reply's turn ended (background speech always included per invariant
        I1.1; when ``write_ignore_absorbed_backchannel`` is enabled, explicitly absorbed backchannels and benign
        silent-phase wait phrases are exempted). A turn with no recorded base counts as quiet."""
        base = getattr(self, "_tool_sp_base", {}).get(resp.turn_id)
        if base is None:
            return False
        cur = getattr(self, "_sp_n", 0)
        if cur <= base:
            return False
        if not self._tools.write_ignore_absorbed_backchannel:
            return True
        bc = getattr(self, "_absorbed_bc_sp_ids", None)
        if not bc:
            return True
        bg = getattr(self, "_bg_sp_ids", None) or ()
        return any(i in bg or i not in bc for i in range(base + 1, cur + 1))

    def _tool_pause_on(self) -> bool:
        return getattr(getattr(self, "_resume", None), "pause_hold", False) is True

    def _tool_pause(self, resp: Any, hold: dict | None) -> bool:
        """R6b: this reply's turn only asked her to wait (controller.resume.pause_hold) - its hold carries ``pause``,
        or the turn is one of ``_pause_turns`` (kept by turn id: a reply restored on the same turn after the hold
        was cleared, a resumption of that turn's reply)."""
        if hold is not None and hold.get("pause"):
            return True
        turns = getattr(self, "_pause_turns", None)
        return bool(turns) and getattr(resp, "turn_id", None) in turns

    def _tool_restored(self, resp: Any) -> bool:
        """R6c: another reply of this reply's turn was dropped by the pause guard (someone spoke while the turn
        was still held), so this one - asked for again on the same turn (addressee.split.restore_cancelled, or a
        resumption of it) - answers a turn the guard never released."""
        tid = getattr(resp, "turn_id", None)
        if not tid:
            return False
        for r in list((getattr(self.session, "responses", None) or {}).values()):
            if (r is not resp and getattr(r, "turn_id", None) == tid
                    and (getattr(r, "cancel_reason", None) or "").split(":", 1)[0] == _PAUSE_DROP):
                return True
        return False

    def _tool_t1_wait_s(self, resp: Any) -> float | None:
        """R2: how long the T1 decision covering this reply's turn may still be waited for (controller.resume, as
        ``_await_t1``), or None (no such undecided decision). With controller.resume.pause_hold: until it is in
        (unbounded here, R9's ``max_wait_s`` bounds it) - the decision is what marks a pause-only turn."""
        t1 = getattr(self, "_t1", None)
        if (t1 is None or t1["decided"].is_set() or resp.resume_merge
                or resp.turn_id not in (t1["prev"] + [t1["turn_id"]])):
            return None
        if self._tool_pause_on():
            return math.inf
        held = self._t1_held(t1) if hasattr(self, "_t1_held") else None
        ms = self._resume.decide_wait_ms if held is not None else getattr(self, "_addressee_wait_ms", 250.0)
        return ms / 1000.0

    async def _tool_gate_wait(self, resp: Any, epoch: int, calls: list[dict[str, Any]], cls: str, t0: float,
                              info: dict[str, Any]) -> tuple[str, str]:
        from alicization.turn.endpoint import InputState
        cfg = self._tools
        write = cls == "write"
        eager = cls == "eager"
        # R3a / R3b (the probe and the classifier's hold window): writes in both modes, reads only in `all`, eager never
        tier_waits = write or (cfg.wait_release == "all" and not eager)
        probe_s = self.cfg.incomplete_probe_timeout_ms / 1000.0 + 0.3
        onset_s = max(0.0, float(getattr(self.cfg, "first_audio_onset_wait_ms", 0.0) or 0.0)) / 1000.0
        busy = (InputState.ONSET_CANDIDATE, InputState.SPEAKING)
        busy_since: float | None = None
        probe_out = False            # (a write) the probe's wait ran out: not run, once the other waits are over
        restored = self._tool_restored(resp)                         # R6c (fixed for the reply's life)
        if restored:
            info["restored"] = True                                  # (every class / mode: eager runs, marked)
        while True:
            now = self.clock()
            waited = now - t0
            if self._tool_gate_gone(resp, epoch):                   # R1 (re-read on every poll)
                return "gone", "superseded"
            if write and resp.resume_merge:
                return "blocked", "resumed_reply"                   # R8 (nothing to wait for)
            pending: list[str] = []
            # R2: the T1 decision of this turn (respond / resume / ignore), bounded
            t1_s = self._tool_t1_wait_s(resp)
            if t1_s is not None and waited < t1_s:
                pending.append("t1")
            # R3: the pause guard, re-read every poll (controller.resume may write weak_until meanwhile)
            hold = self._tool_gate_hold(resp, epoch)
            info["weak"] = bool(hold is not None and hold.get("weak"))
            paused = self._tool_pause(resp, hold)
            if paused:
                info["pause"] = True                                 # (only then: the event stays as before)
            info["release_ms"] = hold.get("release_ms") if hold is not None else None
            sounded = resp.first_audio_sent_at is not None
            if hold is None:
                info["probe"] = "none"
            elif not hold["decided"].is_set():
                info["probe"] = "pending"
                # a write waits for the verdict even when the reply has sounded (its first audio may have gone out
                # on _await_hold's timeout); a read only while the reply is unheard
                if write or (tier_waits and not sounded):
                    if waited < probe_s:
                        pending.append("probe")                      # R3a
                    else:
                        info["probe"] = "timeout"
                        probe_out = write                            # a write never runs without the verdict
            else:
                info["probe"] = "failed" if hold.get("failed") else "ok"
                if (tier_waits and not sounded and hold.get("incomplete") and hold.get("until") is not None
                        and now < hold["until"]):
                    pending.append("hold")                           # R3b
                elif write and hold.get("write_until") is not None and now < hold["write_until"]:
                    # question_ms_en / dual_key (writes=False) released audio early; writes still wait for the full
                    # text-tier release window even if the preamble audio has already sounded.
                    pending.append("hold")
            if hold is not None:
                w = self._hold_release_at(hold, tier=False)
                if w is not None and now < w:
                    pending.append("weak")                           # R3c: every class, eager too
            # R4: the user is starting to talk / talking
            state = self.detector.state
            if write:
                if state != InputState.SILENCE:
                    pending.append("input")
            elif not eager:
                if state in busy:
                    busy_since = now if busy_since is None else busy_since
                    if now - busy_since < onset_s:
                        pending.append("input")
                else:
                    busy_since = None
            if pending:
                if waited >= cfg.max_wait_s:                         # R9
                    info["pending"] = pending
                    if paused:
                        return "blocked", "pause_only"               # R6b (a read that gave up waiting too)
                    if "t1" in pending and self._tool_pause_on():
                        return "blocked", "max_wait"                 # (pause_hold) no run before the decision
                    if restored and tier_waits and not write:
                        return "blocked", RESTORED_WHY               # R6c (a read that gave up waiting too)
                    return ("blocked", "max_wait") if write else ("run", "max_wait")
                await asyncio.sleep(POLL_S)
                continue
            if paused:
                return "blocked", "pause_only"                       # R6b: every class, after every wait
            if write:
                if cfg.write_requires_quiet and self._tool_spoke(resp):
                    return "blocked", "user_spoke"                   # R5
                if hold is not None and hold.get("weak"):
                    return "blocked", "weak_evidence"                # R6
                if hold is not None and hold.get("failed"):
                    return "blocked", "probe_failed"                 # R7
                if probe_out:
                    info["probe"] = "timeout"                        # (even if a verdict came in after the limit)
                    return "blocked", "probe_timeout"                # R3a, after every other wait was over
            if restored and tier_waits:
                return "blocked", RESTORED_WHY                       # R6c: last, after every wait and rule
            return "run", "released"

    def _tool_gate_fields(self, resp: Any, calls: list[dict[str, Any]], cls: str, verdict: str, why: str, t0: float,
                          info: dict[str, Any]) -> dict[str, Any]:
        """The fields of ``harness.tool_gate``."""
        out = {"response_id": resp.response_id, "turn_id": resp.turn_id, "round": (resp.harness or {}).get("round"),
               "calls": [c.get("name") or "" for c in calls], "cls": cls, "verdict": verdict, "why": why,
               "waited_ms": round((self.clock() - t0) * 1000.0, 1), "release_ms": info.get("release_ms"),
               "weak": bool(info.get("weak")), "probe": info.get("probe", "none"), "mode": self._tools.wait_release}
        if info.get("pending"):
            out["pending"] = list(info["pending"])
        if info.get("pause"):
            out["pause"] = True
        if info.get("restored"):
            out["restored"] = True
        return out

    def _tool_gate_recheck(self, resp: Any, epoch: int, calls: list[dict[str, Any]], cls: str) -> str | None:
        """Synchronous re-check right before ``h.execute``, after the ``harness.tool_calls`` await (the only await
        between a "run" verdict and the execution). None = run; "gone" = the reply was superseded (the round ends,
        no continuation); any other string = blocked with that reason. Never suspends."""
        cfg = self._tools
        if cfg.wait_release == "off" or cls == "pure" or resp is None or getattr(resp, "kind", "user") != "user":
            return None
        if self._tool_gate_gone(resp, epoch):
            return "gone"
        hold = self._tool_gate_hold(resp, epoch)
        if self._tool_pause(resp, hold):
            return "pause_only"                                      # R6b: any class but pure
        if cls == "write":
            if cfg.write_requires_quiet and self._tool_spoke(resp):
                return "user_spoke"
            if hold is not None and hold.get("weak"):
                return "weak_evidence"
            if hold is not None and hold.get("failed"):
                return "probe_failed"
        if (cls == "write" or (cfg.wait_release == "all" and cls == "read_only")) and self._tool_restored(resp):
            return RESTORED_WHY                                      # R6c
        return None

    def _tool_not_run(self, calls: list[dict[str, Any]], why: str) -> list[Any]:
        """The outcomes of a blocked round: one ``not_run`` result per call (its id normalised as
        ``HarnessRuntime.execute`` does), in the calls' order. Nothing is executed."""
        from alicization.harness.runtime import CallOutcome
        from alicization.harness.tools import ToolResult
        note = PAUSE_NOTE if why == "pause_only" else NOT_RUN_NOTE
        out = []
        for i, c in enumerate(calls):
            call = {"id": str(c.get("id") or f"call_{i}"), "name": c.get("name"), "arguments": c.get("arguments")}
            out.append(CallOutcome(call, None, ToolResult("not_run", {"reason": why, "note": note})))
        return out

    def _tool_blocked_fields(self, resp: Any, st: dict[str, Any], calls: list[dict[str, Any]],
                             why: str) -> dict[str, Any]:
        """The fields of ``harness.tool_blocked``."""
        names = [c.get("name") or "" for c in calls]
        return {"response_id": resp.response_id, "round": st.get("round"), "calls": names,
                "writes": [n for n in names if self._tool_class(n) == "write"], "why": why,
                "reply": self._tools.blocked_reply}


__all__ = ["BLOCKED_REPLY", "CLASSES", "GATE_READY", "NOT_RUN_NOTE", "PAUSE_NOTE", "RESTORED_WHY", "ToolGateHooks",
           "ToolsConfig", "WAIT_RELEASE", "round_class", "tool_class"]
