"""``think``: a harness tool that hands a reasoning question to a solver without the persona (internal architecture).

The reply brain (persona, tools, thinking off) calls ``think`` when a question needs step-by-step reasoning; the
solver (harness/reason/solver.py: same or another text model, no persona, "brief steps" prompt, optional calculator
and date tools) works it out and returns its conclusion and one line of reason; the brain then says the conclusion in
the character's voice in the same reply (the ordinary tool continuation).

Config ``controller.harness.reason`` (unknown keys raise; every default keeps the behaviour from before the option):

  enabled          false   offer ``think`` to a cascade brain with tools (audio brains and their co-pilot: never)
  llm              -       the solver's endpoint (``harness/llm.py`` ``LLMConfig`` mapping or preset name);
                           required when enabled
  timeout_s        8.0     the tool's own time limit (not ``sync_budget_s``); past it the result is ``timeout``
  max_tokens       1000    per solver request
  input            user    what the solver gets: user (the user's words; the brain's ``problem`` only when there is
                           no transcript) | problem | both
  history_turns    0       earlier user turns (with the assistant's words) given to the solver as context
  tools            true    the solver may call ``calc`` / ``date_calc`` (harness/reason/calc.py)
  max_tool_rounds  4       solver tool rounds before a forced text answer
  receipt          true    a ``think`` call with nothing said yet in the reply gets a fixed short line first
                           (``THINK_REPLIES``; a persona card's ``think_reply`` replaces it)
  failure_reply    fixed   think gave no conclusion (timeout / error): fixed = say ``THINK_FAILED_REPLIES`` and end the
                           reply; model = the brain continues with the result and a note not to guess
  problem_arg      brief   what the brain is asked to put in ``problem``: brief (a few words; the solver has the
                           user's words) | full (the whole problem restated, the arms experiment's v1 wording) |
                           none (think has no parameters; arguments that come anyway are ignored; with no transcript
                           the solver takes the user's words of the latest turns in the history)
  no_question      false   the solver may conclude NO_QUESTION (only premises / items / steps so far, nothing asked):
                           the result tells the brain to go on naturally (no failure line)
  clock            off     the current date and time in the solver's question: off | line (one line: date, weekday,
                           time, timezone) | week (the line plus this week's and the next two weeks' dates)
  triage           {}      parallel triage (harness/reason/triage.py); {} / enabled: false = only the brain decides
  escalate         {}      second opinion (harness/reason/escalate.py); {} / enabled: false = the local answer only
  solver_concurrency 0     > 0: at most this many solver requests at once on the solver endpoint, across all sessions
                           of the process; the rest queue (the wait counts toward timeout_s). 0 = no limit
  solver_url       ""      another base URL for the solver only (its own model server); the triage and everything
                           else keep ``llm``. "" = the solver uses ``llm`` (as before). desk.yaml fills it from
                           REASON_SOLVER_URL, which launch.sh sets when it started the solver's own vLLM
  triage_on_solver false   the triage (backend local, no ``triage.llm`` of its own) asks the solver's model
                           (``solver_url``) instead of ``llm``; without ``solver_url`` nothing changes
  date_rules       false   the solver is told how to read relative dates ("this year" = the clock line's year even
                           for a day that has passed, last / next month, weekdays from date_calc), gets a "This
                           year: ..." line under the clock and the ``holiday_date`` tool (lunar-calendar holidays)
  answer_language  false   the solver writes its ``Answer:`` line in the reply language (the brain relays it without
                           translating; a Chinese conclusion was read out word for word in a Japanese reply)
  say_check        false   the brain's words after a think result are held until the reply ends and checked
                           (harness/reason/saycheck.py: every clause in the reply language; dates, weekdays and
                           numbers supported by the conclusion); a mismatch -> one regeneration with a note (forced
                           script when it was the language), still wrong -> the conclusion as a fixed line. The
                           think result also carries ``say``: say the conclusion as it is, in the reply language
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from alicization.harness.llm import LLMConfig
from alicization.harness.tools import Tool, ToolContext, ToolResult

if TYPE_CHECKING:
    from alicization.harness.runtime import HarnessRuntime

THINK = "think"
REASON_DEFAULTS: dict[str, Any] = {
    "enabled": False, "llm": None, "timeout_s": 8.0, "max_tokens": 1000, "input": "user", "history_turns": 0,
    "tools": True, "max_tool_rounds": 4, "receipt": True, "problem_arg": "brief",
    "failure_reply": "fixed", "clock": "off", "no_question": False, "triage": {}, "escalate": {},
    "solver_concurrency": 0, "solver_url": "", "triage_on_solver": False,
    "date_rules": False, "answer_language": False, "say_check": False,
}
CLOCK_MODES = ("off", "line", "week")
INPUT_MODES = ("user", "problem", "both")

# Tool description for the dedicated step-by-step reasoning solver.
THINK_DESCRIPTION = (
    "Work out a problem that needs careful step-by-step reasoning before you answer: logic puzzles and deductive "
    "reasoning, counting items in a list, multi-step spatial or directional problems, multi-step arithmetic, "
    "discounts and change, date / weekday / time calculations, putting things in order, and scheduling. "
    "A solver writes out the steps and returns the result for you to say in your own words. "
    "Do not use it for small talk, feelings, opinions, recommendations, facts you can look up, weather or news.")
PROBLEM_DESCRIPTIONS = {
    # v1 of the arms experiment. With it the brain copies the whole question into the call: 174 of 921 triggered
    # calls in the arms test ran into the worker's 256-token cap (invalid JSON), and every call spends its length in
    # tokens before the solver can start.
    "full": "the full problem, with every number, name and condition as the user said it",
    "brief": "what to work out, in a few words; the solver is given the user's own words as well, so do not copy "
             "the question",
    # none: think takes no argument at all (E1b): with brief the brain still restated the question (median 0.8x its
    # length, impl1 test), which the solver never reads under input: user and which costs tokens before the call
    "none": "",
}


# reason.date_rules: also the dates of lunar-calendar holidays (the solver has holiday_date) and any date other than
# today (get_datetime gives only today's date and the next fixed holiday)
# V22 (2026-11-19): limited to questions about a date itself. The earlier "any date or weekday other than today's"
# also pulled in requests that only carry a date (「明天的酒店价格」): the brain searched more at once and took the
# previous session's place 4/16 times (1/16 without the sentence; calibration notes)
THINK_DATES_NOTE = (" Also use it when the question itself is about a date other than today's: which date or weekday "
                    "a day is, how many days until or since a date, or when Chinese New Year, the Lantern, Mid-Autumn "
                    "or Dragon Boat festival falls. A request that only mentions a date (tomorrow's hotel prices, "
                    "Saturday's weather, next week's flights) is not such a question.")
# reason.date_rules: added to a get_datetime result (harness/builtin/basic.py) while think is offered
DATETIME_THINK_NOTE = ("今日の日付と時刻以外（ほかの日の曜日、何日後・何日前、あと何日、春節などの日付）は自分で数えず think を呼ぶ。")


def think_parameters(problem_arg: str) -> dict[str, Any]:
    if problem_arg == "none":
        return {"type": "object", "properties": {}}
    return {"type": "object", "properties": {"problem": {"type": "string",
                                                         "description": PROBLEM_DESCRIPTIONS[problem_arg]}},
            "required": ["problem"]}

# Said by the system when the brain calls ``think`` without a word first (reply language). No answer in it.
THINK_REPLIES = {"ja": "少し考えてみますね。", "zh": "我想一想。", "en": "Let me think that through."}

# Said (no continuation) when think gives no conclusion and failure_reply is fixed.
THINK_FAILED_REPLIES = {"ja": "ごめんなさい、うまく考えがまとまりませんでした。", "zh": "抱歉，我一下子没想明白。",
                        "en": "Sorry, I couldn't work that out just now."}

# What the brain reads with a result that has no conclusion (timeout / error): at concurrency 6 on dev, 3 of 5
# timeouts were answered anyway with a made-up conclusion when the result only said "timeout".
NO_ANSWER_NOTE = ("答えは出ていない。答えを推測して言わない。「うまく考えがまとまりませんでした」と短く正直に伝える"
                  "（「もう一度考えます」とは言わない）。")

# What the brain reads when the solver found no question yet (reason.no_question): the triage started think on half a
# question. Not "could not work it out": the user is still talking.
NO_QUESTION_REPLY_NOTE = ("まだ質問は終わっていない。答えや計算結果は言わない。「考えがまとまらない」とも言わない。"
                          "続きを待つ短い返事で自然に応じる。")

# The rule line next to the tool rules (only when ``think`` is offered). Japanese like the other harness rules.
RULE_THINK = ("- think の結果の answer は、そのまま一、二文で伝える。数字や結論を変えない、自分で計算し直さない。"
              "「ツール」「解き手」「計算機」などの言葉は使わない。think を呼ぶ前に答えを言わない。"
              "status が timeout や error のときは、うまく考えがまとまらなかったと正直に言い、答えを作らない。")


@dataclass
class ReasonConfig:
    enabled: bool = False
    llm: LLMConfig | None = None
    timeout_s: float = 8.0
    max_tokens: int = 1000
    input: str = "user"
    history_turns: int = 0
    tools: bool = True
    max_tool_rounds: int = 4
    receipt: bool = True
    problem_arg: str = "brief"
    failure_reply: str = "fixed"
    clock: str = "off"
    no_question: bool = False
    triage: Any = None                  # TriageConfig (harness/reason/triage.py)
    escalate: Any = None                # EscalateConfig (harness/reason/escalate.py)
    solver_concurrency: int = 0
    solver_llm: LLMConfig | None = None     # solver_url set: ``llm`` with that base URL (the solver only)
    date_rules: bool = False
    answer_language: bool = False
    say_check: bool = False
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, d: dict[str, Any] | None) -> "ReasonConfig":
        raw = dict(d or {})
        unknown = sorted(set(raw) - set(REASON_DEFAULTS))
        if unknown:
            raise ValueError(f"unknown controller.harness.reason keys: {unknown}")
        c = {**REASON_DEFAULTS, **raw}
        if c["problem_arg"] not in PROBLEM_DESCRIPTIONS:
            raise ValueError(f"reason.problem_arg must be one of {sorted(PROBLEM_DESCRIPTIONS)}, "
                             f"got {c['problem_arg']!r}")
        if c["failure_reply"] not in ("fixed", "model"):
            raise ValueError(f"reason.failure_reply must be fixed or model, got {c['failure_reply']!r}")
        if c["input"] not in INPUT_MODES:
            raise ValueError(f"reason.input must be one of {INPUT_MODES}, got {c['input']!r}")
        if float(c["timeout_s"]) <= 0:
            raise ValueError("reason.timeout_s must be > 0")
        if int(c["max_tokens"]) < 50:
            raise ValueError("reason.max_tokens must be at least 50")
        if int(c["solver_concurrency"]) < 0:
            raise ValueError("reason.solver_concurrency must be >= 0")
        if int(c["history_turns"]) < 0 or int(c["max_tool_rounds"]) < 0:
            raise ValueError("reason.history_turns and reason.max_tool_rounds must be >= 0")
        llm = None
        if c["llm"] is not None:
            llm = c["llm"] if isinstance(c["llm"], LLMConfig) else LLMConfig.from_dict(c["llm"])
        if c["enabled"] and llm is None:
            raise ValueError("reason.enabled needs reason.llm (the solver's endpoint)")
        if c["clock"] not in CLOCK_MODES:
            raise ValueError(f"reason.clock must be one of {CLOCK_MODES}, got {c['clock']!r}")
        from alicization.harness.reason.escalate import EscalateConfig
        from alicization.harness.reason.triage import TriageConfig
        triage = TriageConfig.from_mapping(c["triage"], llm)
        solver_llm = None
        if str(c["solver_url"] or "").strip():
            if llm is None:
                raise ValueError("reason.solver_url needs reason.llm (model name and request options)")
            import dataclasses
            solver_llm = dataclasses.replace(llm, base_url=str(c["solver_url"]).strip())
            if (c["triage_on_solver"] and triage.backend == "local"
                    and not (c["triage"] or {}).get("llm")):
                # the parallel triage off the brain's model: the brain's first token no longer queues behind it
                triage = dataclasses.replace(triage, llm=solver_llm)
        escalate = EscalateConfig.from_mapping(c["escalate"])
        return cls(enabled=bool(c["enabled"]), llm=llm, timeout_s=float(c["timeout_s"]),
                   max_tokens=int(c["max_tokens"]), input=c["input"], history_turns=int(c["history_turns"]),
                   tools=bool(c["tools"]), max_tool_rounds=int(c["max_tool_rounds"]), receipt=bool(c["receipt"]),
                   problem_arg=c["problem_arg"], failure_reply=c["failure_reply"], clock=c["clock"],
                   no_question=bool(c["no_question"]), triage=triage,
                   escalate=escalate, solver_concurrency=int(c["solver_concurrency"]), solver_llm=solver_llm,
                   date_rules=bool(c["date_rules"]), answer_language=bool(c["answer_language"]),
                   say_check=bool(c["say_check"]), raw=raw)


class ReasonResult(ToolResult):
    """A ``think`` result. ``content()`` (what the brain reads and the history keeps) is status, answer and reason
    only; ``trace`` (the solver's whole text, timing, tool calls) goes to the session log (``harness.reason``)."""

    def __init__(self, status: str, data: dict[str, Any] | None = None, error: str | None = None,
                 trace: dict[str, Any] | None = None):
        super().__init__(status, data or {}, error)
        self.trace = trace or {}


@dataclass
class ReasonTool(Tool):
    """``think``: the model sees ``problem`` as required, but a call without it (or with arguments cut off at the
    worker's token cap, which arrive as null) still runs - the solver works from the user's words."""

    @property
    def schema(self) -> dict[str, Any]:
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": think_parameters(self.problem_arg)}}

    problem_arg: str = "brief"


def think_reply(language: str | None, override: str | None = None) -> str:
    o = (override or "").strip()
    return o or THINK_REPLIES.get(language or "ja", THINK_REPLIES["ja"])


def think_failed_reply(language: str | None) -> str:
    return THINK_FAILED_REPLIES.get(language or "ja", THINK_FAILED_REPLIES["ja"])


def with_rule(rules: str) -> str:
    """The harness rules with ``RULE_THINK`` at the end of the tool section (before the blank line that closes it,
    like the stop rule); at the end when there is no such section."""
    lines = rules.split("\n")
    try:
        head = lines.index("## [NOTIFICATION] メッセージ")
    except ValueError:
        return rules + "\n" + RULE_THINK
    lines.insert(head - 1, RULE_THINK)
    return "\n".join(lines)


def reason_tools(rt: "HarnessRuntime") -> list[Tool]:
    """``[think]`` when ``controller.harness.reason.enabled``, else []."""
    cfg = rt.reason_cfg
    if cfg is None or not cfg.enabled:
        return []
    from alicization.harness.reason.solver import (Solver, build_question, history_lines, join_question,
                                                    split_unanswered)
    skw: dict[str, Any] = {"no_question": True} if cfg.no_question else {}
    if cfg.solver_concurrency > 0:
        skw["max_concurrent"] = cfg.solver_concurrency
    if cfg.date_rules:
        skw["date_rules"] = True
    solver = rt.reason_solver or Solver(cfg.solver_llm or cfg.llm, max_tokens=cfg.max_tokens, tools=cfg.tools,
                                        max_tool_rounds=cfg.max_tool_rounds, timeout_s=cfg.timeout_s, **skw)
    rt.reason_solver = solver

    esc = cfg.escalate if cfg.escalate is not None and cfg.escalate.enabled else None
    if esc is not None and rt.reason_escalator is None:
        rt.reason_escalator = Solver(esc.llm, max_tokens=esc.max_tokens, tools=False, max_tool_rounds=0,
                                     timeout_s=esc.timeout_s)

    async def think(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        problem = "" if cfg.problem_arg == "none" else str((args or {}).get("problem") or "")
        if (ctx.turn_text or "").strip():
            # the question = the user's words she has not answered yet (the end of the history) + this turn's words;
            # the history given as context stops before them (impl3 H3). Nothing unanswered: as before, byte for byte
            earlier, pending = split_unanswered(ctx.history)
            user_text = join_question(pending, ctx.turn_text)
            hist = history_lines(earlier, cfg.history_turns)
        else:
            user_text = ctx.user_text
            hist = history_lines(ctx.history, cfg.history_turns)
        if cfg.problem_arg == "none" and not (user_text or "").strip():
            # no transcript and no restatement to fall back on: the user's words of the latest turns in the history
            # (none at all -> the solver has no question and the result is "no conclusion")
            user_text = " ".join(x[len("User: "):] for x in history_lines(ctx.history, 1) if x.startswith("User: "))
        kw: dict[str, Any] = {"user_text": user_text, "problem": problem, "mode": cfg.input, "history": hist}
        if cfg.clock != "off":
            kw.update(now=ctx.now, clock=cfg.clock)      # only when on: a solver from before the option still works
        if cfg.answer_language:
            kw["answer_language"] = ctx.reply_language or "ja"
        t0 = time.perf_counter()
        second: asyncio.Task[Any] | None = None
        if esc is not None:
            second = asyncio.create_task(solver.solve(**kw, sampling=esc.second_sampling()))
        try:
            # its own limit (the registry's budget_s is a backstop 0.5 s later): a timeout is a result with a note
            r = await asyncio.wait_for(solver.solve(**kw), cfg.timeout_s)
        except asyncio.TimeoutError:
            if second is not None:
                second.cancel()
            q, _ = build_question(user_text, problem, cfg.input, hist, now=kw.get("now"),
                                  clock=kw.get("clock", "off"))
            return ReasonResult("timeout", {"note": NO_ANSWER_NOTE}, error=f"no result within {cfg.timeout_s:.1f} s",
                                trace={"status": "timeout", "problem": problem[:500], "history_lines": len(hist),
                                       "question": q[:2000], "ms": round((time.perf_counter() - t0) * 1000, 1)})
        except BaseException:
            if second is not None:
                second.cancel()
            raise
        trace = {**r.trace(), "problem": problem[:500], "history_lines": len(hist)}
        if second is not None:
            r, trace["escalate"] = await _second_opinion(r, second, kw, t0)
            if trace["escalate"].get("used") == "api":
                trace.update(status=r.status, answer=r.answer, reason=r.reason)
            trace["ms"] = round((time.perf_counter() - t0) * 1000, 1)
        if r.status == "ok":
            data = {"answer": r.answer, "reason": r.reason}
            if cfg.say_check:
                from alicization.harness.reason.saycheck import SAY_NOTES
                data["say"] = SAY_NOTES.get(ctx.reply_language or "ja", SAY_NOTES["ja"])
            return ReasonResult("ok", data, trace=trace)
        if r.status == "no_question":
            # the user has not asked anything yet (reason.no_question): the brain goes on naturally, no fixed line
            return ReasonResult("no_question", {"note": NO_QUESTION_REPLY_NOTE}, trace=trace)
        why = "no conclusion" if r.status == "no_answer" else "the solver failed"
        return ReasonResult("error", {"note": NO_ANSWER_NOTE}, error=why, trace=trace)

    async def _second_opinion(r: Any, second: "asyncio.Task[Any]", kw: dict[str, Any],
                              t0: float) -> tuple[Any, dict[str, Any]]:
        """escalate (harness/reason/escalate.py): both local passes agree -> the first; they differ -> the API's
        answer, or the first local one when the API fails or is too slow."""
        from alicization.harness.reason.escalate import same_answer
        assert esc is not None
        info: dict[str, Any] = {"first": r.answer, "used": "local"}
        left = max(0.05, cfg.timeout_s - (time.perf_counter() - t0))
        try:
            r2 = await asyncio.wait_for(second, left)
        except (asyncio.TimeoutError, Exception) as e:  # noqa: BLE001
            info.update(second=None, second_error=type(e).__name__, escalated=False)
            return r, info
        info["second"] = r2.answer
        if r.status != "ok" or r2.status != "ok" or same_answer(r.answer, r2.answer):
            info.update(agree=r.status == "ok" and r2.status == "ok", escalated=False)
            return r, info
        info.update(agree=False, escalated=True)
        ta = time.perf_counter()
        try:
            api = await asyncio.wait_for(rt.reason_escalator.solve(**kw), esc.timeout_s)
        except asyncio.TimeoutError:
            api = None
            info["api_status"] = "timeout"
        info["api_ms"] = round((time.perf_counter() - ta) * 1000, 1)
        if api is not None:
            info.update(api_status=api.status, api_answer=api.answer, api_model=esc.llm.model if esc.llm else None)
            if api.status == "ok":
                info["used"] = "api"
                return api, info
        return r, info

    loose = {"type": "object", "properties": think_parameters(cfg.problem_arg)["properties"]}   # nothing required
    desc = THINK_DESCRIPTION + (THINK_DATES_NOTE if cfg.date_rules else "")
    budget = cfg.timeout_s + (esc.timeout_s if esc is not None else 0.0) + 0.5
    return [ReasonTool(THINK, desc, loose, "sync", think, budget_s=budget, problem_arg=cfg.problem_arg)]
