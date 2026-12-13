"""Parallel triage for ``think`` (``controller.harness.reason.triage``, internal architecture

The brain decides by itself whether to call ``think``; on Japanese / Chinese reasoning questions it does so only
about three times in four. The triage is a second, independent signal: as soon as the user's words of a turn are
known (the cascade worker's early ``transcript`` frame), one short request asks a model "does a correct reply need
step-by-step reasoning?" (THINK / NO). The brain's request runs at the same time; its first round is held back
until the verdict, at most ``hold_ms`` after the brain's request went out.

* THINK, and the brain's output does not start with a tool call (nothing yet, or text): the brain's request is
  cancelled (what it said is dropped: not spoken, not in the history) and the controller runs a ``think`` call in
  its place - the receipt, the solver, the brain's ordinary continuation. The history then looks exactly like a
  ``think`` the brain called itself (one tool call, one result).
* THINK, but the brain's output started with a tool call (``think`` or any other): the verdict is void.
* NO, an error, a timeout, or a verdict that comes after ``hold_ms``: nothing changes.

Only for the turns that are offered ``think`` (a user turn of a cascade brain with tools); never for an
announcement, an audio brain or a brain registered with ``tools: false``.

Config ``controller.harness.reason.triage`` (unknown keys raise; ``enabled: false`` = the behaviour without it):

  enabled        false
  backend        local    local: an OpenAI-compatible chat endpoint (``llm``; default: the solver's endpoint) asked
                          with ``TRIAGE_SYSTEM``, one word back | jev: TypeSafe Jev (``jev``), one ``noul`` question;
                          every user turn's words are then sent to TypeSafe
  llm            -        backend local: LLMConfig mapping / preset; default = ``reason.llm``
  hold_ms        250      how long the brain's first round may be held, from the moment its request went out
  timeout_ms     1500     the triage request's own limit (a verdict after ``hold_ms`` is not used anyway)
  history_turns  0        earlier user turns (with the assistant's words) given to the triage as context
  jev            {}       backend jev: {url, model, api_key_env, threshold}
  prefilter      off      off | rules: only words with a digit, a number word, a logic word or more than 80 characters
                          are judged (PREFILTER_RULE); the rest are not sent and the brain is not held
  prompt         v3       backend local: v3 (TRIAGE_SYSTEM) | v4 (TRIAGE_SYSTEM_V4: NO while the message does not end
                          with a question or a request - a question cut off before it is asked)
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import httpx

from alicization.harness.llm import LLMConfig
from alicization.net_utils import httpx_trust_env, shared_ssl_context

TRIAGE_DEFAULTS: dict[str, Any] = {"enabled": False, "backend": "local", "llm": None, "hold_ms": 250,
                                   "timeout_ms": 1500, "history_turns": 0, "jev": {}, "prefilter": "off",
                                   "prompt": "v3"}
PREFILTERS = ("off", "rules")
# prefilter: rules - only words with a digit, a number word, a logic word, or longer than PREFILTER_MAX_CHARS go to the
# triage; the rest are not judged and the brain is not held (no extra load on the shared model, impl2 review 3).
# Fixed on dev in impl2 (calibration notes) and copied here unchanged.
PREFILTER_RULE = re.compile(
    r"[0-9０-９]|[一二三四五六七八九十百千万两半]|[零〇]|いくつ|何個|何人|何日|何時|何分|何曜|几|多少|"
    r"論証|妥当|论证|有效|无效|嘘|本当|真话|假话|撒谎|说谎|歩|步|左|右|前|後|后|"
    r"\b(valid|invalid|lie|lies|truth|steps?|how many|one|two|three|four|five|six|seven|eight|nine|ten)\b", re.I)
PREFILTER_MAX_CHARS = 80


def prefilter_pass(text: str) -> bool:
    """``prefilter: rules``: True when the words go to the triage."""
    t = text or ""
    return bool(PREFILTER_RULE.search(t)) or len(t) > PREFILTER_MAX_CHARS
JEV_DEFAULTS: dict[str, Any] = {"url": "https://api.typesafe.ai/v1/systemone", "model": "jev-1.14.0",
                                "api_key_env": "TYPESAFE_API_KEY", "threshold": 0.5}

# Local reasoning triage prompt (v3): routes user turns that require multi-step deduction,
# counting, spatial reasoning, arithmetic, or follow-up recalculation to the solver.
TRIAGE_SYSTEM = (
    "You route a voice assistant's user turn. The user may speak Japanese, Chinese or English. Answer THINK if a "
    "correct reply needs multi-step reasoning or calculation: logic puzzles or deductive reasoning (including when "
    "asked to verify an argument that is framed affirmatively); multi-step spatial or directional tracking; counting "
    "items in a list (even a short one); arithmetic with more than one step; discounts and change; date / weekday / "
    "time arithmetic; ordering; scheduling; follow-up questions that change a number or condition of an earlier "
    "calculation. Answer NO for chit-chat, feelings, opinions, recommendations, factual questions, weather, news, "
    "tasks for tools, role-play, or one-step facts. Reply with one word: THINK or NO.")
# prompt: v4 adds an end-of-turn question/request check so mid-statement fragments wait until the user finishes asking.
TRIAGE_SYSTEM_V4 = TRIAGE_SYSTEM.replace(
    " Reply with one word: THINK or NO.",
    " Look at how the message ends: answer THINK only if it ends with a question or a request to work something out "
    "(for example 'how many ...?', 'is that right?', 'can you work it out?'). If it ends with a statement - a premise, "
    "an item of a list, a movement step, or a sentence cut off in the middle - the user has not finished asking yet: "
    "answer NO. Reply with one word: THINK or NO.")
TRIAGE_PROMPTS = {"v3": TRIAGE_SYSTEM, "v4": TRIAGE_SYSTEM_V4}
JEV_QUESTION = {"needs_reasoning": {
    "type": "noul",
    "instructions": ("Does a correct reply to this voice-assistant user message need multi-step reasoning or "
                     "calculation (a logic puzzle, deductive reasoning, counting items in a list, multi-step spatial "
                     "tracking, arithmetic with more than one step, discounts and change, date / weekday / time "
                     "arithmetic, ordering or scheduling)?"),
    "criteria": {"true": "the reply needs several steps of reasoning or calculation",
                 "false": ("chit-chat, feelings, opinions, recommendations, a fact to recall or look up, weather, "
                           "news, a task for a tool, role-play, or a one-step fact")}}}
MAX_TEXT_CHARS = 2000


@dataclass
class TriageConfig:
    enabled: bool = False
    backend: str = "local"
    llm: LLMConfig | None = None
    hold_ms: float = 250.0
    timeout_ms: float = 1500.0
    history_turns: int = 0
    jev: dict[str, Any] = field(default_factory=lambda: dict(JEV_DEFAULTS))
    prefilter: str = "off"
    prompt: str = "v3"

    @classmethod
    def from_mapping(cls, d: dict[str, Any] | None, solver_llm: LLMConfig | None = None) -> "TriageConfig":
        raw = dict(d or {})
        unknown = sorted(set(raw) - set(TRIAGE_DEFAULTS))
        if unknown:
            raise ValueError(f"unknown controller.harness.reason.triage keys: {unknown}")
        c = {**TRIAGE_DEFAULTS, **raw}
        if c["backend"] not in ("local", "jev"):
            raise ValueError(f"reason.triage.backend must be local or jev, got {c['backend']!r}")
        jev = dict(c["jev"] or {})
        bad = sorted(set(jev) - set(JEV_DEFAULTS))
        if bad:
            raise ValueError(f"unknown controller.harness.reason.triage.jev keys: {bad}")
        if c["prompt"] not in TRIAGE_PROMPTS:
            raise ValueError(f"reason.triage.prompt must be one of {sorted(TRIAGE_PROMPTS)}, got {c['prompt']!r}")
        if c["prefilter"] not in PREFILTERS:
            raise ValueError(f"reason.triage.prefilter must be one of {PREFILTERS}, got {c['prefilter']!r}")
        if float(c["hold_ms"]) < 0 or float(c["timeout_ms"]) <= 0 or int(c["history_turns"]) < 0:
            raise ValueError("reason.triage: hold_ms >= 0, timeout_ms > 0, history_turns >= 0")
        llm = c["llm"]
        if llm is not None and not isinstance(llm, LLMConfig):
            llm = LLMConfig.from_dict(llm)
        if llm is None:
            llm = solver_llm
        if c["enabled"] and c["backend"] == "local" and llm is None:
            raise ValueError("reason.triage needs an endpoint (triage.llm or reason.llm)")
        return cls(enabled=bool(c["enabled"]), backend=c["backend"], llm=llm, hold_ms=float(c["hold_ms"]),
                   timeout_ms=float(c["timeout_ms"]), history_turns=int(c["history_turns"]),
                   jev={**JEV_DEFAULTS, **jev}, prefilter=c["prefilter"], prompt=c["prompt"])


class Triage:
    """``await classify(text, history)`` -> (True: think | False: no, raw answer). Raises on errors."""

    def __init__(self, cfg: TriageConfig, transport: Any = None):
        self.cfg = cfg
        self._transport = transport
        self._http: httpx.AsyncClient | None = None
        self._http_loop: Any = None

    def _target_url(self) -> str | None:
        if self.cfg.backend == "jev":
            return str((self.cfg.jev or {}).get("url") or "")
        return self.cfg.llm.url if self.cfg.llm is not None else None

    def _client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if self._http is None or self._http.is_closed or self._http_loop is not loop:
            t = self.cfg.timeout_ms / 1000.0
            trust_env = httpx_trust_env(self._target_url())
            kw: dict[str, Any] = {
                "timeout": httpx.Timeout(t, connect=min(1.0, t)),
                "trust_env": trust_env,
            }
            if self._transport is not None:
                kw["transport"] = self._transport
            else:
                kw["verify"] = shared_ssl_context(trust_env)
            self._http = httpx.AsyncClient(**kw)
            self._http_loop = loop
        return self._http

    async def aclose(self) -> None:
        c, self._http, self._http_loop = self._http, None, None
        if c is not None and not c.is_closed:
            await c.aclose()

    @staticmethod
    def user_message(text: str, history: list[str] | None) -> str:
        t = (text or "").strip()[:MAX_TEXT_CHARS]
        if history:
            return "Earlier in the conversation:\n" + "\n".join(history) + "\n\nThe user's turn to route:\n" + t
        return t

    async def classify(self, text: str, history: list[str] | None = None) -> tuple[bool, str]:
        if self.cfg.backend == "jev":
            return await self._jev(text, history)
        llm = self.cfg.llm
        assert llm is not None
        system = TRIAGE_SYSTEM if self.cfg.prompt == "v3" else TRIAGE_PROMPTS[self.cfg.prompt]
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": self.user_message(text, history)}]
        c = self._client()
        resp = await c.post(llm.url, headers=llm.headers(), json=llm.body(msgs, temperature=0, max_tokens=3))
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}")
        raw = (((resp.json().get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        return "THINK" in raw.upper(), raw[:20]

    async def _jev(self, text: str, history: list[str] | None) -> tuple[bool, str]:
        import os
        j = self.cfg.jev
        key = os.environ.get(j["api_key_env"] or "")
        if not key:
            raise RuntimeError(f"environment variable {j['api_key_env']} is not set")
        state: dict[str, Any] = {"user_message": (text or "").strip()[:MAX_TEXT_CHARS]}
        if history:
            state["earlier_conversation"] = history
        body = {"model": j["model"], "state": state, "questions": JEV_QUESTION}
        c = self._client()
        resp = await c.post(j["url"], headers={"Authorization": f"Bearer {key}",
                                               "Content-Type": "application/json"}, json=body)
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}")
        a = ((resp.json().get("answers") or {}).get("needs_reasoning") or {})
        p = a.get("noul")
        if p is None:
            raise RuntimeError("no answer")
        return float(p) > float(j["threshold"]), f"p={float(p):.3f}"


class TriageGate:
    """The triage of one reply's first brain request (the controller's side; core/harness_hooks.py).

    ``start(text)`` when the turn's words are known (starts the ``hold_ms`` clock); ``arm(cancel)`` when the brain's
    request goes out (``cancel`` is awaited to cancel the brain's request when the triage takes over). While the
    brain streams: ``on_tool_call(name)``, ``await admit()`` before a clause goes out (False: drop it), and at its
    end ``await final()`` (True: run a ``think`` call in its place). ``close(log)`` cancels what still runs and hands
    the session-log record to ``log``.

    ``action``: system (the triage took over) | agree (the brain started with ``think`` and the verdict was THINK) |
    void_tool (verdict THINK, the brain had already started with another tool) | brain_tool (the brain started with
    a tool call before any verdict came) | late (no verdict within hold_ms of the turn's words) | prefiltered
    (``triage.prefilter`` did not let the words through) |
    no (verdict NO) | error (the triage request failed or timed out) | no_text (the turn's words never came:
    unclear audio, a fixed stop line) | skipped (a bare stop).
    """

    def __init__(self, triage: Triage, hold_ms: float, history: list[str] | None = None,
                 clock: Callable[[], float] = time.monotonic):
        self.triage, self.hold_s, self.history, self.clock = triage, hold_ms / 1000.0, history, clock
        self.verdict: bool | None = None
        self.raw = ""
        self.error: str | None = None
        self.first: str | None = None            # text | tool (the brain's first output)
        self.first_tool: str | None = None
        self.action: str | None = None           # decided (see the class doc); None = still holding
        self.text = ""
        self.t_start: float | None = None
        self.t_req: float | None = None
        self.ms: float | None = None             # triage request time
        self.decided_after_ms: float | None = None          # from the brain's request
        self.decided_after_start_ms: float | None = None    # from the turn's words (the triage's start)
        self._cancel: Callable[[], Awaitable[None]] | None = None
        self.pending = ""                        # unanswered user words before this turn (set by gate_for)
        self._decided = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._watch: asyncio.Task[None] | None = None
        self._verdict_ready = asyncio.Event()

    # -------------------------------------------------------------- inputs
    def start(self, text: str, skip: bool = False, prefiltered: bool = False) -> None:
        """The turn's words have come. ``skip``: a bare stop; ``prefiltered``: ``triage.prefilter`` did not let the
        words through (no request, nothing held)."""
        if self._task is not None or self.action is not None:
            return
        self.text = (text or "").strip()
        if skip or prefiltered or not self.text:
            self._decide("skipped" if skip else "prefiltered" if prefiltered and self.text else "no_text")
            return
        self.t_start = self.clock()
        self._task = asyncio.create_task(self._run())
        self._watch_if_ready()

    async def _run(self) -> None:
        t0 = self.clock()
        try:
            self.verdict, self.raw = await self.triage.classify(self.text, self.history)
        except asyncio.CancelledError:
            self.error = "cancelled"
            raise
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"[:160]
        finally:
            self.ms = round((self.clock() - t0) * 1000, 1)
            self._verdict_ready.set()

    def arm(self, cancel: Callable[[], Awaitable[None]]) -> None:
        self.t_req = self.clock()
        self._cancel = cancel
        self._watch_if_ready()

    def _watch_if_ready(self) -> None:
        # the hold_ms clock runs from the moment the turn's words came (the triage started), not from the brain's
        # request: in voice the worker transcribes first and the words come ~100 ms after the request, so a clock
        # from the request let most verdicts arrive too late (impl2 review 4.1). Without the words: no watcher (the
        # brain is not held; admit / final decide no_text).
        if self._watch is None and self.action is None and self._task is not None and self._cancel is not None:
            self._watch = asyncio.create_task(self._watcher(self._cancel))

    async def _watcher(self, cancel: Callable[[], Awaitable[None]]) -> None:
        assert self.t_start is not None
        left = self.hold_s - (self.clock() - self.t_start)
        try:
            await asyncio.wait_for(self._verdict_ready.wait(), max(0.0, left))
        except asyncio.TimeoutError:
            self._decide("late")
            return
        if self.action is not None:
            return
        if self.error is not None or self.verdict is None:
            self._decide("error")
        elif not self.verdict:
            self._decide("no")
        else:
            self._decide("system")
            await cancel()

    def on_tool_call(self, name: str | None) -> None:
        if self.first is None:
            self.first, self.first_tool = "tool", name or ""
        if self.action is None and self.first == "tool":
            # the brain's output starts with a tool call: the triage cannot change anything any more
            self._decide("brain_tool")

    def _decide(self, action: str) -> None:
        if self.action is None:
            self.action = action
            if self.t_req is not None:
                self.decided_after_ms = round((self.clock() - self.t_req) * 1000, 1)
            if self.t_start is not None:
                self.decided_after_start_ms = round((self.clock() - self.t_start) * 1000, 1)
            self._decided.set()

    @property
    def dropping(self) -> bool:
        """The triage took over: whatever the brain still streams is thrown away."""
        return self.action == "system"

    async def admit(self) -> bool:
        if self.first is None:
            self.first = "text"
        if self.action is None and self._task is None:
            self._decide("no_text")           # text before the turn's words: nothing to judge (a fixed line)
        await self._decided.wait()
        return self.action != "system"

    async def final(self) -> bool:
        if self.action is None and self._task is None:
            self._decide("no_text")
        await self._decided.wait()
        return self.action == "system"

    # -------------------------------------------------------------- end
    def close(self, log: Callable[[dict[str, Any]], None]) -> None:
        """Cancel what still runs and hand the session-log record to ``log``. When the brain had started with a tool
        call (nothing waits on the verdict any more) a triage request still in flight is left to finish and the
        record is logged then, so the log can compare the two signals (``timeout_ms`` at most)."""
        if self._watch is not None and not self._watch.done():
            self._watch.cancel()
        t = self._task
        if self.action == "brain_tool" and t is not None and not t.done():
            t.add_done_callback(lambda _t: log(self.record()))
            return
        if t is not None and not t.done():
            t.cancel()
        log(self.record())

    def record(self) -> dict[str, Any]:
        action = self.action or "cancelled"
        if action == "brain_tool" and self.verdict is not None:
            # the brain started with a tool call; the verdict (if it came) says how the two compared
            action = ("agree" if self.first_tool == "think" else "void_tool") if self.verdict else "no"
        return {"verdict": None if self.verdict is None else ("think" if self.verdict else "no"),
                "action": action, "ms": self.ms, "decided_after_ms": self.decided_after_ms,
                "decided_after_start_ms": self.decided_after_start_ms,
                "words_after_request_ms": None if self.t_start is None or self.t_req is None
                else round((self.t_start - self.t_req) * 1000, 1),
                "raw": self.raw, "error": self.error, "first": self.first, "first_tool": self.first_tool,
                "backend": self.triage.cfg.backend, "text_chars": len(self.text),
                "history_lines": len(self.history or [])}


# ------------------------------------------------------------------ the controller's side (core/harness_hooks.py)
def gate_for(ctl: Any, resp: Any) -> TriageGate | None:
    """A gate for this reply's first brain request when ``reason.triage`` is on and the turn is offered ``think``
    (``resp.harness["reason"]``, set by ``_harness_respond_fields`` for a user turn of a cascade brain with tools).
    One gate per reply: a language retry of the first request runs without one."""
    h = ctl.harness
    st = resp.harness
    rc = h.reason_cfg if h is not None else None
    if (rc is None or rc.triage is None or not rc.triage.enabled or not st.get("reason")
            or resp.kind != "user" or st.get("triage_used")):
        return None
    st["triage_used"] = True
    if h.reason_triage is None:
        h.reason_triage = Triage(rc.triage)
    from alicization.harness.reason.solver import history_lines, split_unanswered
    earlier, pending = split_unanswered(st.get("base_items"))
    hist = None
    if rc.triage.history_turns:
        # the conversation before the unanswered user words (those are part of the question itself)
        hist = history_lines(earlier, rc.triage.history_turns) or None
    gate = TriageGate(h.reason_triage, rc.triage.hold_ms, hist)
    gate.pending = pending
    return gate


def start_for(ctl: Any, gate: TriageGate, text: str) -> None:
    """The turn's words have come (the cascade worker's early transcript): the same question text the solver will
    get - the user's words at the end of the history that she has not answered yet, then this turn's words. A bare
    stop is not judged; with ``prefilter: rules`` words the rule does not let through are not judged either."""
    from alicization.harness.reason.solver import join_question
    from alicization.turn.stop_intent import detect_stop
    it = detect_stop(text or "")
    words = join_question(gate.pending, text)
    rc = ctl.harness.reason_cfg
    pre = rc is not None and rc.triage is not None and rc.triage.prefilter == "rules"
    gate.start(words, skip=it is not None and it.kind == "bare", prefiltered=pre and not prefilter_pass(words))


def think_call(gate: TriageGate, problem_arg: str = "brief") -> dict[str, Any]:
    """The ``think`` call the controller runs in place of the brain's dropped round (same shape as the brain's: no
    arguments with ``problem_arg: none``)."""
    import uuid
    args = {} if problem_arg == "none" else {"problem": gate.text[:120]}
    return {"id": "call_" + uuid.uuid4().hex[:24], "name": "think", "arguments": args}
