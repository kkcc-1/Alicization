"""The solver behind the ``think`` tool: one request to a text model with no persona and no history rules, thinking
off, temperature 0, at most ``max_tokens`` (1000) tokens, a "brief steps" system prompt (at most 8 short steps in
plain words, no notation, no restating, last line ``Answer: ...``), and optionally two deterministic tools
(``calc``, ``date_calc``: harness/reason/calc.py) for money, unit conversions, dates, weekdays and times.

Why this prompt: ./deploy (R2): the same local Qwen3.8
answering in the product (persona, tools, no steps) gets 74 % (English) / 58 % (Japanese and Chinese) of the
reasoning questions; with this prompt 96 % / 94.5 %, 1.4 s at the median. Free-form "write the steps" with a length
cap was much worse (81 %): logic questions turned into formal derivations and were cut off.

The solver's result is the ``Answer:`` line and one line of reason (the last step before it); the whole text is
kept in ``SolveResult.steps`` for the session log only.

Cancellation: the request is an ``httpx.AsyncClient`` call inside the tool's coroutine; cancelling the reply (the
user spoke again, or stopped it) cancels the coroutine, which closes the connection, and vLLM aborts the request.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from alicization.harness.llm import LLMConfig
from alicization.harness.reason import calc as calc_tools
from alicization.net_utils import httpx_trust_env, shared_ssl_context

BRIEF = ("Solve the question. Reason in plain words, briefly: at most 8 short numbered steps, no formal notation, no "
         "restating the question. Then give the final answer on the last line as 'Answer: <answer>'.")
TOOLS_NOTE = (" For money, discounts and change, unit conversions, and date, weekday or clock-time arithmetic, use the "
              "calc and date_calc tools instead of computing in your head; reason about everything else in plain words "
              "as usual. Always finish with the 'Answer:' line.")
# reason.no_question (impl3 H4): a way out for a question cut off before it is asked (the triage started think on
# half a question); the conclusion is NO_QUESTION_ANSWER and the result tells the brain to go on naturally
NO_QUESTION_NOTE = (" If the user has not asked anything to work out yet - so far only premises, list items or steps, with "
                    "no question or request - do not solve it: give 'Answer: NO_QUESTION'.")
NO_QUESTION_ANSWER = "NO_QUESTION"
# reason.date_rules: relative dates are counted from the current date line; "this year" is its year even for a day that
# has passed (V22 acceptance dev dH02: 「今年的元旦」 was worked out as 1 January of next year)
DATE_RULES_NOTE = (" Dates: count every relative date from the current date given above. 'This year' (今年) is that "
                   "year even when the day asked about has already passed this year (this year's New Year's Day is 1 "
                   "January of that year); 'next year' (明年 / 来年) is the year after, 'last year' (去年) the year "
                   "before; 'last month' / 'next month' are the calendar months before / after it (the last day of last "
                   "month = the 1st of this month minus one day). Day words: 明日 / 明天 / tomorrow +1, 明後日 / 后天 +2, しあさって / 大后天 +3, 昨日 / 昨天 -1, 一昨日 / 前天 -2. Get weekdays from date_calc, never by counting in "
                   "your head. For Chinese New Year (春节 / 旧正月), the Lantern Festival, the Mid-Autumn Festival and "
                   "the Dragon Boat Festival use holiday_date. When the answer is a date, give its weekday with it.")
# reason.answer_language: the Answer line in the reply language, so the brain relays it without translating
ANSWER_LANGUAGE_NOTE = {
    "ja": " Write the text after 'Answer:' in Japanese (a short phrase; dates with their weekday, as 11月27日（金曜日）; a weekday with its date).",
    "zh": " Write the text after 'Answer:' in Simplified Chinese (a short phrase; dates with their weekday, as 11月27日（星期五）; a weekday with its date).",
    "en": " Write the text after 'Answer:' in English (a short phrase; dates with their weekday, as Friday, 27 November; a weekday with its date).",
}
FINAL_ASK = "Give the final answer now, as one line: 'Answer: <answer>'."
_ANSWER = re.compile(r"^[ \t>*_#-]*(?:final\s+)?(?:answer|答え|答案|回答|解答)[ \t*_]*[:：][ \t]*(.+?)[ \t*_]*$",
                     re.I | re.M)
_STEP_NO = re.compile(r"^\s*(?:\d+[.)、:]|[-*•])\s*")
MAX_PROBLEM_CHARS = 2000
_WD = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_MON = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
        "November", "December")
MAX_HISTORY_CHARS = 1500
# reason.solver_concurrency: one gate per solver endpoint and event loop, shared by every session of the process
_GATES: dict[tuple[str, int, int], asyncio.Semaphore] = {}


def _gate(url: str, n: int) -> asyncio.Semaphore:
    key = (url, n, id(asyncio.get_running_loop()))
    g = _GATES.get(key)
    if g is None:
        g = _GATES[key] = asyncio.Semaphore(n)
    return g


@dataclass
class SolveResult:
    status: str                         # ok | no_answer | error
    answer: str = ""
    reason: str = ""
    steps: str = ""                     # the solver's whole text (all rounds), for the session log
    input: str = ""                     # user | problem | both (what the question was built from)
    question: str = ""                  # the solver's user message as sent (session log; cut to 2000 chars)
    rounds: int = 0
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    ms: float = 0.0
    finish: str | None = None
    error: str | None = None
    asked_again: bool = False           # no Answer line at first: one more request asked for it
    queue_ms: float | None = None       # reason.solver_concurrency: time waiting for a free slot (in ``ms``)

    def trace(self) -> dict[str, Any]:
        return {"status": self.status, "answer": self.answer, "reason": self.reason, "steps": self.steps,
                "input": self.input, "question": self.question[:2000], "rounds": self.rounds, "tool_trace": self.tool_trace, "usage": self.usage,
                "ms": round(self.ms, 1), "finish": self.finish, "error": self.error, "asked_again": self.asked_again,
                **({"queue_ms": round(self.queue_ms, 1)} if self.queue_ms is not None else {})}


def extract_answer(text: str) -> tuple[str, str]:
    """(answer, one line of reason) from the solver's text: the last ``Answer:`` line, and the last non-empty line
    before it with its step number removed. No Answer line -> ("", "")."""
    ms = list(_ANSWER.finditer(text or ""))
    if not ms:
        return "", ""
    m = ms[-1]
    answer = m.group(1).strip().strip("*").strip()
    before = [ln.strip() for ln in (text[:m.start()]).split("\n") if ln.strip()]
    reason = _STEP_NO.sub("", before[-1]).strip() if before else ""
    return answer[:200], reason[:200]


def history_lines(items: list[dict[str, Any]] | None, turns: int) -> list[str]:
    """The last ``turns`` user turns of the typed history (and the assistant's words after each), as
    ``User: ...`` / ``Assistant: ...`` lines; tool calls, results and notifications are left out."""
    if not items or turns <= 0:
        return []
    out: list[str] = []
    seen = 0
    for it in reversed(items):
        t = it.get("type")
        text = (it.get("text") or "").strip()
        if t not in ("user", "assistant") or not text:
            continue
        out.append(("User: " if t == "user" else "Assistant: ") + text)
        if t == "user":
            seen += 1
            if seen >= turns:
                break
    lines = list(reversed(out))
    while lines and sum(len(x) for x in lines) > MAX_HISTORY_CHARS:
        lines.pop(0)
    return lines


def clock_text(now: Any, mode: str) -> str:
    """The current date and time for the solver (``reason.clock``): ``line`` = one line; ``week`` = the line plus
    the dates of this week and the next two (Monday to Sunday). "" for off / no time."""
    if now is None or mode == "off":
        return ""
    import datetime as _dt
    tz = now.tzname() or ""
    line = (f"Current date and time: {_WD[now.weekday()]}, {now.day} {_MON[now.month - 1]} {now.year}, "
            f"{now.hour:02d}:{now.minute:02d}" + (f" ({tz})" if tz else "") + ".")
    if mode != "week":
        return line
    d0 = now.date() - _dt.timedelta(days=now.weekday())
    weeks = []
    for k, name in enumerate(("This week", "Next week", "The week after next")):
        days = [d0 + _dt.timedelta(days=7 * k + i) for i in range(7)]
        weeks.append(f"{name}: " + ", ".join(f"{_WD[d.weekday()][:3]} {d.day} {_MON[d.month - 1][:3]}" for d in days))
    return line + "\n" + "\n".join(weeks) + "."


def split_unanswered(items: list[dict[str, Any]] | None) -> tuple[list[dict[str, Any]], str]:
    """(the history before them, the user's words at the end of the typed history that the assistant has not
    answered yet). A question cut into several turns by pauses sits there as one merged user item (merge_user_turns)
    while the reply to each piece was dropped before it sounded; those words are part of the question, not
    background (impl3 H3: with the last three turns only, counting questions were counted from their tail)."""
    items = list(items or [])
    k = len(items)
    while k > 0 and items[k - 1].get("type") == "user":
        k -= 1
    pending = " ".join((it.get("text") or "").strip() for it in items[k:] if (it.get("text") or "").strip())
    return items[:k], pending


def join_question(pending: str, current: str, limit: int = MAX_PROBLEM_CHARS) -> str:
    """The unanswered words, then this turn's words. Only this turn (nothing pending): returned unchanged. Longer
    than ``limit``: the end is kept (the question is usually at the end)."""
    p, c = (pending or "").strip(), (current or "").strip()
    if not p:
        return current or ""
    q = (p + " " + c).strip()
    return q if len(q) <= limit else q[-limit:]


def build_question(user_text: str, problem: str, mode: str, history: list[str] | None = None,
                   now: Any = None, clock: str = "off", year_line: bool = False) -> tuple[str, str]:
    """(user message for the solver, the input actually used). ``mode``: user (the user's own words; the brain's
    restatement only when there is no transcript), problem (the restatement), both (the user's words first, the
    restatement as a reference that loses when they differ)."""
    u = (user_text or "").strip()[:MAX_PROBLEM_CHARS]
    p = (problem or "").strip()[:MAX_PROBLEM_CHARS]
    if mode == "problem" and p or not u:
        q, used = p, "problem"
    elif mode == "both" and p and p != u:
        q = (f"{u}\n\n(The assistant restated the question as: {p}\nIf the two differ, the user's own words above "
             f"are what counts.)")
        used = "both"
    else:
        q, used = u, "user"
    if history:
        q = "Earlier in the conversation:\n" + "\n".join(history) + "\n\nQuestion:\n" + q
    ct = clock_text(now, clock)
    if ct and year_line and now is not None:
        # reason.date_rules: the years spelled out ("this year" is the clock line's year)
        ct += f"\nThis year: {now.year}. Next year: {now.year + 1}. Last year: {now.year - 1}."
    if ct:
        q = ct + "\n\n" + q
    return q, used


class Solver:
    """``await solve(...)`` -> ``SolveResult``. One instance per runtime; ``transport`` (an httpx transport) is for
    tests."""

    def __init__(self, llm: LLMConfig, *, max_tokens: int = 1000, tools: bool = True, max_tool_rounds: int = 4,
                 timeout_s: float = 8.0, transport: Any = None, no_question: bool = False, max_concurrent: int = 0,
                 date_rules: bool = False):
        self.llm = llm
        # > 0: at most this many solves at once on this endpoint across the process; the rest wait in arrival order
        # (the wait counts toward the caller's time limit). 0 = no gate (as before).
        self.max_concurrent = int(max_concurrent)
        self.no_question = bool(no_question)
        self.date_rules = bool(date_rules)   # reason.date_rules: DATE_RULES_NOTE + the holiday_date tool
        self.max_tokens = int(max_tokens)
        self.tools = bool(tools)
        self.max_tool_rounds = int(max_tool_rounds)
        self.timeout_s = float(timeout_s)
        self._transport = transport
        self._http: httpx.AsyncClient | None = None
        self._http_loop: Any = None

    def _client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if self._http is None or self._http.is_closed or self._http_loop is not loop:
            trust_env = httpx_trust_env(self.llm.url)
            kw: dict[str, Any] = {
                "timeout": httpx.Timeout(self.timeout_s, connect=min(3.0, self.timeout_s)),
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

    def system_prompt(self, answer_language: str | None = None) -> str:
        return (BRIEF + (TOOLS_NOTE if self.tools else "") + (DATE_RULES_NOTE if self.tools and self.date_rules else "")
                + (NO_QUESTION_NOTE if self.no_question else "") + ANSWER_LANGUAGE_NOTE.get(answer_language or "", ""))

    def tool_schemas(self) -> list[dict[str, Any]]:
        return calc_tools.TOOL_SCHEMAS + ([calc_tools.HOLIDAY_SCHEMA] if self.date_rules else [])

    async def _post(self, client: httpx.AsyncClient, messages: list[dict[str, Any]], *, tools: bool,
                    max_tokens: int, sampling: dict[str, Any] | None = None) -> dict[str, Any]:
        over: dict[str, Any] = {"temperature": 0, "max_tokens": max_tokens, **(sampling or {})}
        if tools:
            over["tools"] = self.tool_schemas()
            over["tool_choice"] = "auto"
        resp = await client.post(self.llm.url, headers=self.llm.headers(), json=self.llm.body(messages, **over))
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}")
        return resp.json()

    async def solve(self, *, user_text: str, problem: str, mode: str = "user",
                    history: list[str] | None = None, now: Any = None, clock: str = "off",
                    sampling: dict[str, Any] | None = None, answer_language: str | None = None) -> SolveResult:
        """``now`` / ``clock``: reason.clock; ``sampling``: overrides of temperature 0 (the escalation's second
        local pass, harness/reason/escalate.py); ``answer_language``: reason.answer_language (None = as before)."""
        kw = dict(user_text=user_text, problem=problem, mode=mode, history=history, now=now, clock=clock,
                  sampling=sampling)
        if answer_language:
            kw["answer_language"] = answer_language
        if self.max_concurrent <= 0:
            return await self._solve(**kw)
        t0 = time.perf_counter()
        async with _gate(self.llm.url, self.max_concurrent):
            q = (time.perf_counter() - t0) * 1000
            res = await self._solve(**kw)
        res.queue_ms = q
        res.ms += q
        return res

    async def _solve(self, *, user_text: str, problem: str, mode: str = "user",
                     history: list[str] | None = None, now: Any = None, clock: str = "off",
                     sampling: dict[str, Any] | None = None, answer_language: str | None = None) -> SolveResult:
        t0 = time.perf_counter()
        question, used = build_question(user_text, problem, mode, history, now=now, clock=clock,
                                        year_line=self.date_rules)
        res = SolveResult(status="error", input=used, question=question)
        if not question:
            res.error = "empty problem"
            return res
        msgs: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt(answer_language)},
                                      {"role": "user", "content": question}]
        texts: list[str] = []
        usage = {"prompt_tokens": 0, "completion_tokens": 0}
        try:
            client = self._client()
            final_text = ""
            for rnd in range(self.max_tool_rounds + 1):
                offer = self.tools and rnd < self.max_tool_rounds
                data = await self._post(client, msgs, tools=offer, max_tokens=self.max_tokens, sampling=sampling)
                res.rounds += 1
                for k in usage:
                    usage[k] += int((data.get("usage") or {}).get(k) or 0)
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                res.finish = choice.get("finish_reason")
                text = msg.get("content") or ""
                if text.strip():
                    texts.append(text.strip())
                calls = (msg.get("tool_calls") or []) if offer else []
                if not calls:
                    final_text = text
                    break
                msgs.append({"role": "assistant", "content": text,
                             "tool_calls": [{"id": c.get("id") or f"c{rnd}_{i}", "type": "function",
                                             "function": {"name": (c.get("function") or {}).get("name") or "",
                                                          "arguments": (c.get("function") or {}).get("arguments")
                                                          or "{}"}}
                                            for i, c in enumerate(calls)]})
                for i, c in enumerate(calls):
                    fn = c.get("function") or {}
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except (TypeError, ValueError):
                        args = None
                    out = calc_tools.run_tool(fn.get("name") or "", args)
                    res.tool_trace.append({"name": fn.get("name"), "args": args, "out": out})
                    msgs.append({"role": "tool", "tool_call_id": c.get("id") or f"c{rnd}_{i}", "content": out})
            answer, reason = extract_answer(final_text) if final_text else ("", "")
            if not answer:
                answer, reason = extract_answer("\n".join(texts))
            if not answer:
                # tool rounds ended without the last line (or the text was cut off): ask once for the answer
                res.asked_again = True
                if final_text:
                    msgs.append({"role": "assistant", "content": final_text})
                msgs.append({"role": "user", "content": FINAL_ASK})
                data = await self._post(client, msgs, tools=False, max_tokens=60, sampling=sampling)
                res.rounds += 1
                for k in usage:
                    usage[k] += int((data.get("usage") or {}).get(k) or 0)
                text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                if text.strip():
                    texts.append(text.strip())
                answer, r2 = extract_answer(text)
                reason = reason or r2
        except (httpx.HTTPError, RuntimeError, ValueError) as e:
            res.error = f"{type(e).__name__}: {e}"[:200]
            res.steps = "\n\n".join(texts)
            res.usage, res.ms = usage, (time.perf_counter() - t0) * 1000
            return res
        res.steps = "\n\n".join(texts)
        res.usage, res.ms = usage, (time.perf_counter() - t0) * 1000
        res.answer, res.reason = answer, reason
        res.status = "ok" if answer else "no_answer"
        if self.no_question and answer and answer.strip().strip(".").upper().replace(" ", "_") == NO_QUESTION_ANSWER:
            res.status = "no_question"
        return res
