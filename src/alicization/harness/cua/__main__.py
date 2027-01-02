"""Run one task and write a trace: ``python -m alicization.harness.cua``. Development only.

On a replay scenario (scripted screens):

    python -m alicization.harness.cua --scenario tests/fixtures/cua/settings_dark_mode \\
        --base-url https://openrouter.ai/api/v1 --model anthropic/claude-sonnet-5.6 \\
        --api-key-env OPENROUTER_API_KEY --allow-api-key-billing --tool-choice auto --out trace.json

The trace says what happened step by step (kind, target, note, risk class, result, model latency and token usage)
and gives two verdicts that must not be mixed up: ``verified`` is what the model and its own check concluded,
``goal_reached`` is whether the scenario's goal state was really reached. The exit code follows the second: 0 when
the goal was reached, 1 when it was not, 2 when the run could not start or its trace could not be written to
``--out``.

In one app of a real desktop (``--driver-stdio``): this process's standard input and output are then the MCP
stream of a desktop driver that runs on that machine, which is how the machine reaches this one (see
``scripts/cua_mac_link.sh``). A run covers every window of the app that is on the screen, and its menu bar when
the driver offers it; nothing of another app. One connection does one thing:

    ... --driver-stdio --app Calculator --probe DIR           look only, send no input, ask no model
    ... --driver-stdio --app Calculator --task-file FILE --out trace.json --base-url ... --model ...

Standard output carries the protocol and nothing else; what a person should read goes to standard error, which
is the terminal of whoever opened the link: what this is connected to and which app the run covers, each thing
that is done there (for typing only how many characters), the window that is looked at whenever that changes,
each confirmation and its answer, and how it ended. There is no scripted goal on a
real desktop, so the exit code follows the executor's own verdict: 0 when it completed the task and its check
agreed, 1 otherwise, 2 when the run could not start. The probe lists the app's windows, looks at the front one,
and writes ``probe.json`` and ``window.png`` into a directory only its owner can read, and never over a file
that is there.

Those lines are how the person follows a task on their desktop. When one cannot be written (the terminal went,
with the link or before it), nothing more is asked of the desktop from that moment: a task does not start, or is
stopped and leaves its trace, and a confirmation is answered with "deny". The action whose own line was lost has
been done by then; it is the last one. A probe, which only looks, goes on.

What the trace never holds: screenshots, the task text, and anything that was typed (only its length).

Confirmations are answered here, since there is no user: with "deny" unless ``--auto-allow`` is given. An endpoint
called with a key is billed by use and needs ``--allow-api-key-billing``; the key is read from the environment
variable named by ``--api-key-env`` and is never printed.

Five switches change how a step spends its time, each on its own (``docs/computer-use.md`` says what each does and
what was measured): ``--status-with-look`` (the machine promises that its look says when the person has it, and
is not asked first), ``--settle-watch`` (the pause after an action ends when the screen has settled),
``--expect-done`` / ``--no-expect-done`` (an action may say that it finishes the task, and is then followed by
the check directly), ``--cache-prefix`` (the start of every request is marked as cacheable) and ``--fast-model``
(a second model at the same endpoint for routine steps). This command has ``--expect-done`` on and the other
four off when nobody says otherwise. The trace says what each was set to (``switches``) and
counts what a run cost: model calls in all and by what they were for, questions about the machine's status,
looks, the time spent letting the screen settle, and the prompt tokens the endpoint read from its cache.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import signal
import socket
import stat
import sys
import time
import traceback
from collections import Counter
from typing import Any, NoReturn
from urllib.parse import urlsplit

from alicization.harness.cua import RunnerSettings
from alicization.harness.cua.actions import COORDS, one_line, sendable
from alicization.harness.cua.driver import DriverComputer, check_tools, lacking, probe
from alicization.harness.cua.model import TOOL_CHOICES, Profile
from alicization.harness.cua.replay import ReplayComputer
from alicization.harness.cua.runner import CuaRunnerBackend, second_model_problem
from alicization.harness.cua.types import ALL_KINDS
from alicization.harness.cua.wire import LinkError, McpSession
from alicization.harness.llm import PRESETS, LLMConfig, aclose_pooled_clients
from alicization.net_utils import provider_key

TASK_BYTES = 16_000        # the longest instruction read from a file
LIVE_SETTLE_S = 0.5        # pause after an action on a real desktop, which needs a moment to show what changed
# Whether an action may say that it finishes the task, when nobody says either way. On: in the comparison that
# docs/computer-use.md reports, every run with it reached its goal as often as without it, and none was called
# finished that was not. (The executor itself has it off unless it is asked for: ``RunnerSettings.expect_done``.)
EXPECT_DONE = True
LINE_CHARS = 400           # one line for the terminal
LOG_LINES = 30             # lines of one log record (a traceback, say) that are shown
OFFERED_SHOWN = 20         # tool names of a driver that are listed when it does not offer what is needed
PROBE_FILES = ("probe.json", "window.png")
LEGACY_HINT = "start the driver with: cua-driver mcp --legacy-mcp"
UNSEEN = "the terminal this run is shown on is gone, and nothing is done on a desktop unseen"
NOT_A_LINK = ("with --driver-stdio, standard input and output are the driver's stream: each must be a pipe or a "
              "stream socket, not a terminal, a file or /dev/null (see scripts/cua_mac_link.sh)")


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        """As the base class, except that the usage goes to standard error or nowhere. (The base class prints it
        to standard output when there is no standard error: on a desktop, into the link to the driver.)"""
        _put(f"{self.format_usage()}{self.prog}: error: {message}")
        raise SystemExit(2)


def build_parser() -> argparse.ArgumentParser:
    p = _Parser(prog="python -m alicization.harness.cua", description=__doc__.split("\n\n")[0])
    p.add_argument("--scenario", help="a replay scenario: its directory or its JSON file")
    p.add_argument("--driver-stdio", action="store_true",
                   help="work in one app of a real desktop: standard input and output are its driver's MCP stream")
    p.add_argument("--app", help="with --driver-stdio: the app to work in, by its exact name or bundle id")
    p.add_argument("--probe", metavar="DIR",
                   help="with --driver-stdio: only list the app's windows, look at the front one and write what "
                        "was found into DIR")
    p.add_argument("--task", help="the instruction (default: the scenario's own task)")
    p.add_argument("--task-file", help="a UTF-8 file that holds the instruction")
    p.add_argument("--settle-s", type=float, default=None,
                   help="pause after each action (default: none on a scenario, 0.5 on a desktop)")
    p.add_argument("--settle-watch", action="store_true",
                   help="end that pause as soon as the screen has reacted and stopped moving")
    p.add_argument("--status-with-look", action="store_true",
                   help="the machine says in its look when the person has it, and is not asked before every look")
    p.add_argument("--expect-done", action=argparse.BooleanOptionalAction, default=EXPECT_DONE,
                   help="an action may say that it finishes the task; the check then follows it directly "
                        "(default: on)")
    p.add_argument("--cache-prefix", action="store_true",
                   help="mark the start of every request as cacheable (for endpoints that need the mark)")
    p.add_argument("--fast-model", default=None, metavar="NAME",
                   help="a second model at the same endpoint that decides routine steps (an experiment)")
    p.add_argument("--llm-preset", choices=sorted(PRESETS), help="a preset of harness/llm.py")
    p.add_argument("--base-url", help="OpenAI-compatible endpoint")
    p.add_argument("--model", help="model name at that endpoint")
    p.add_argument("--api-key-env", default=None, help="name of the environment variable that holds the key")
    p.add_argument("--extra-body", default=None, help="JSON object merged into every request body")
    p.add_argument("--timeout-s", type=float, default=None, help="per-request timeout")
    p.add_argument("--coords", choices=COORDS, default="norm1000")
    p.add_argument("--tool-choice", choices=TOOL_CHOICES, default="required")
    p.add_argument("--max-elements", type=int, default=120)
    p.add_argument("--hide-elements", action="store_true", help="do not show the element list to the model")
    p.add_argument("--max-steps", type=int, default=20)
    p.add_argument("--max-seconds", type=float, default=300.0)
    p.add_argument("--auto-allow", action="store_true", help="answer every confirmation with allow")
    p.add_argument("--allow-api-key-billing", action="store_true", help="accept an endpoint that is billed by use")
    p.add_argument("--out", help="write the trace to this file instead of standard output")
    return p


def _llm(args: argparse.Namespace) -> LLMConfig:
    d: dict[str, Any] = {"preset": args.llm_preset} if args.llm_preset else {}
    for key, value in (("base_url", args.base_url), ("model", args.model), ("api_key_env", args.api_key_env),
                       ("timeout_s", args.timeout_s)):
        if value is not None:
            d[key] = value
    if not d.get("preset") and not (d.get("base_url") and d.get("model")):
        raise ValueError("give --llm-preset, or --base-url and --model")
    if args.timeout_s is not None and not (math.isfinite(args.timeout_s) and args.timeout_s > 0):
        raise ValueError("--timeout-s must be a positive number")
    cfg = LLMConfig.from_dict(d)
    if not cfg.model:                                # (a preset for a local server leaves the name to the caller)
        raise ValueError("no model name: give --model")
    if args.extra_body:
        try:
            more = json.loads(args.extra_body)
        except RecursionError:
            more = None
        if not isinstance(more, dict):
            raise ValueError("--extra-body must be a JSON object")
        cfg.extra_body = {**(cfg.extra_body or {}), **more}
    problem = second_model_problem(cfg, args.fast_model)
    if problem:
        raise ValueError(f"--fast-model: {problem}")
    return cfg


def _host(url: str) -> str:
    """Host and port of an endpoint, without whatever else its address carries (a name and password, a path)."""
    parts = urlsplit(url)
    try:
        port = parts.port
    except ValueError:
        port = None
    return f"{parts.hostname or ''}:{port}" if port else parts.hostname or ""


def _check_writable(path: str) -> None:
    """Refuse a place where the trace cannot be written. Nothing is created or changed by looking."""
    folder = os.path.dirname(os.path.abspath(path))
    if os.path.isdir(path):
        raise ValueError(f"--out {path!r} is a directory")
    if not os.path.isdir(folder):
        raise ValueError(f"--out: the directory of {path!r} does not exist")
    if not os.access(path if os.path.exists(path) else folder, os.W_OK):
        raise ValueError(f"--out {path!r} cannot be written")


def _sum(values: list[Any]) -> float | None:
    """The sum of what every model call reported, or None when there was no call or one of them did not say."""
    if not values or any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in values):
        return None
    return sum(values)


def _total(calls: list[dict[str, Any]], key: str) -> float | None:
    """The sum of a usage field over all model calls, or None when a call did not report it."""
    return _sum([c["usage"].get(key) for c in calls])


def _totals(steps: list[dict[str, Any]], started: float) -> dict[str, Any]:
    """What a run cost, counted from its steps: the same way for a scenario and for a desktop. Every request to
    the model counts, one that failed too (``model_calls_failed`` says how many did). A sum of tokens or of cost
    is None as soon as one call did not report its part: not knowing is not zero."""
    calls = [c for step in steps for c in step.get("calls", [])]
    return {
        "model_calls": len(calls),
        "model_calls_by_role": dict(sorted(Counter(c.get("role", "decide") for c in calls).items())),
        "model_calls_failed": sum("error" in c for c in calls),
        "model_latency_ms": round(sum(c["latency_ms"] for c in calls), 1),
        "prompt_tokens": _total(calls, "prompt_tokens"),
        "completion_tokens": _total(calls, "completion_tokens"),
        "cached_tokens": _sum([c.get("cached_tokens") for c in calls]),
        "cost_usd": _total(calls, "cost"),
        "status_calls": sum(step.get("status_asked", 0) for step in steps),
        "looks": sum(step.get("looks", 0) for step in steps),
        "settle_ms": round(sum(step.get("settle_ms", 0.0) for step in steps), 1),
        "wall_s": round(time.monotonic() - started, 2),
    }


def _settings(args: argparse.Namespace, settle_s: float) -> RunnerSettings:
    return RunnerSettings.from_mapping({"max_steps": args.max_steps, "max_seconds": args.max_seconds,
                                        "settle_s": settle_s, "settle_watch": args.settle_watch,
                                        "expect_done": args.expect_done})


def _switches(args: argparse.Namespace, settings: RunnerSettings) -> dict[str, Any]:
    """What the five switches of a run were set to, with the pause the second of them goes with."""
    return {"status_with_look": args.status_with_look, "settle_watch": settings.settle_watch,
            "settle_s": settings.settle_s, "expect_done": settings.expect_done,
            "cache_prefix": args.cache_prefix, "fast_model": args.fast_model}


def _usage(args: argparse.Namespace, on_stdio: bool) -> None:
    """Refuse a combination of options that says two things, or too little. Nothing has been started yet."""
    if bool(args.scenario) == bool(args.driver_stdio):
        raise ValueError("give exactly one of --scenario and --driver-stdio")
    if args.task is not None and args.task_file is not None:
        raise ValueError("give the task once: --task or --task-file")
    if args.settle_s is not None and not (math.isfinite(args.settle_s) and 0 <= args.settle_s <= 60):
        raise ValueError("--settle-s must be between 0 and 60")
    if not args.driver_stdio:
        if args.app is not None or args.probe is not None:
            raise ValueError("--app and --probe go with --driver-stdio")
        return
    if not (args.app or "").strip():
        raise ValueError("--driver-stdio needs --app: the app to work in")
    if args.probe is not None:
        if args.task is not None or args.task_file is not None or args.out is not None or args.auto_allow:
            raise ValueError("--probe only looks: it takes no task, no --out and no --auto-allow")
        if not args.probe.strip():
            raise ValueError("--probe needs a directory to write into")
    else:
        if not (args.out or "").strip():
            raise ValueError("--driver-stdio needs --out: standard output is the link to the driver")
        if args.task is None and args.task_file is None:
            raise ValueError("--driver-stdio needs a task: --task or --task-file")
    if on_stdio and not (_is_link(0) and _is_link(1)):
        raise ValueError(NOT_A_LINK)
    if on_stdio and sys.stderr is None:              # (and its number would go to whatever is opened next)
        raise ValueError("with --driver-stdio, standard error is where the run is shown: it must be open")


def _is_link(fd: int) -> bool:
    """Whether a descriptor is an end of a pipe or a stream socket. A terminal is not, and neither is a file or
    ``/dev/null``: the loop would take the latter two for a stream and then wait for a driver that is not there.
    Nor is a socket of another kind, which carries messages and not a stream."""
    try:
        mode = os.fstat(fd).st_mode
        if not stat.S_ISSOCK(mode):
            return stat.S_ISFIFO(mode)
        with _socket_of(fd) as found:
            return found.type == socket.SOCK_STREAM
    except OSError:
        return False


def _socket_of(fd: int) -> socket.socket:
    """A socket object of its own (on a copy of the descriptor) for the socket a descriptor names."""
    copy = os.dup(fd)
    try:
        return socket.socket(fileno=copy)
    except BaseException:
        os.close(copy)
        raise


def _one_socket(a: int, b: int) -> bool:
    """Whether two descriptors name one and the same socket: one link that goes both ways, not two pipes."""
    try:
        first, second = os.fstat(a), os.fstat(b)
    except OSError:
        return False
    return stat.S_ISSOCK(first.st_mode) and os.path.samestat(first, second)


def _task(args: argparse.Namespace) -> str | None:
    """The instruction that was given, or None when none was."""
    if args.task_file is None:
        return args.task.strip() if args.task is not None else None
    with open(args.task_file, "rb") as fh:
        data = fh.read(TASK_BYTES + 1)
    if len(data) > TASK_BYTES:
        raise ValueError(f"--task-file holds more than {TASK_BYTES} bytes")
    try:
        return data.decode("utf-8").strip()
    except UnicodeDecodeError:
        raise ValueError("--task-file is not UTF-8 text") from None


def _task_from(args: argparse.Namespace) -> str:
    return "file" if args.task_file is not None else "argument"


def _profile(args: argparse.Namespace) -> Profile:
    return Profile.from_mapping({"coords": args.coords, "tool_choice": args.tool_choice,
                                 "max_elements": args.max_elements, "show_elements": not args.hide_elements,
                                 "cache_prefix": args.cache_prefix})


async def run(args: argparse.Namespace, transport: Any = None) -> tuple[int, dict[str, Any]]:
    computer = ReplayComputer(args.scenario, pause_in_look=args.status_with_look)
    given = _task(args)                              # (one that is given and empty counts as not given)
    task = given or computer.scenario.task.strip()
    if not task:
        raise ValueError("the scenario has no task of its own: give --task")
    cfg = _llm(args)
    profile = _profile(args)
    settings = _settings(args, args.settle_s or 0)
    backend = CuaRunnerBackend(computer, cfg, profile=profile, settings=settings, fast_model=args.fast_model,
                               allow_api_key_billing=args.allow_api_key_billing, transport=transport)
    if cfg.api_key_env and not provider_key(cfg.api_key_env):    # now, not as the first model call's failure
        raise ValueError(f"the environment variable {cfg.api_key_env} is not set")
    backend.trace = []
    started = time.monotonic()
    confirmations: list[dict[str, Any]] = []
    last = None
    try:
        session = await backend.create_session()
        events = backend.events(session)             # before the prompt: a reader gets what comes after it
        receipt = await backend.prompt(session, task)
        if receipt.status != "accepted":
            raise ValueError(f"the task was not accepted: {receipt.note}")
        async for ev in events:
            if ev.type == "permission_request":
                answer = "allow" if args.auto_allow else "deny"
                confirmations.append({"title": ev.title, "answer": answer})
                await backend.respond_permission(ev.request_id, answer)
            elif ev.type in ("turn_complete", "turn_error"):
                last = ev
                break
    finally:
        await backend.close()
        if transport is None:                        # the shared HTTP clients of this loop, which ends with the run
            await aclose_pooled_clients()
    trace = {
        "scenario": computer.scenario.name,
        "kinds": list(computer.scenario.kinds),
        "task_from": _task_from(args) if given else "scenario",
        "model": cfg.model,
        "endpoint": _host(cfg.url),
        "profile": {"coords": profile.coords, "tool_choice": profile.tool_choice,
                    "show_elements": profile.show_elements},
        "switches": _switches(args, settings),
        "steps": backend.trace,
        "confirmations": confirmations,
        "verified": last is not None and last.type == "turn_complete",
        "goal_reached": computer.goal_reached,
        "final_state": computer.state,
        "actions_carried_out": len(computer.executed),
        # an action that moved the scripted machine nowhere: it met no transition (a wait never does)
        "actions_without_effect": sum(done["from"] == done["to"] and done["kind"] != "wait"
                                      for done in computer.executed),
        "summary": last.summary if last is not None else None,
        "error": last.error if last is not None else "no terminal event",
        **_totals(backend.trace, started),
    }
    return (0 if computer.goal_reached else 1), trace


# ---------------------------------------------------------------- one app of a real desktop
_hushed: Any = None               # the standard error that was found gone: its descriptor points at nothing since


def say(line: str) -> bool:
    """One line for the person at the other end of the link. Whatever it quotes from a screen is made harmless
    for a terminal first. False when the line could not be written: it is dropped, not raised."""
    text = "".join(ch if ch.isprintable() else " " for ch in str(line)[:4 * LINE_CHARS])
    return _put(one_line(text, LINE_CHARS))


def _put(text: str) -> bool:
    """Write a message to standard error. False when it could not be written; it is not raised.

    On a desktop that stream is a person's terminal, and it goes when the link goes (ssh closes all three streams
    of a command together), while a run has still to end in order and leave its trace. What is known of it is
    known of the stream, not of the process: another standard error, later, is tried like a new one."""
    stream = sys.stderr
    if stream is None or stream is _hushed:          # (none: ``print`` would take standard output in its place,
        return False                                 # which on a desktop is the link)
    try:
        print(text, file=stream, flush=True)
        return True
    except (OSError, ValueError):
        _hush(stream)
        return False


def _hush(stream: Any) -> None:
    """``stream``, standard error, takes nothing more. When it writes to descriptor 2, point that at nothing, so
    that what is written there later, by a library or by the interpreter as it ends, does not fail; and remember
    the stream: what goes to it from now on reaches nobody."""
    global _hushed
    try:
        if stream.fileno() != 2:
            return
        nothing = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(nothing, 2)
        finally:
            os.close(nothing)
        _hushed = stream
    except (OSError, ValueError, AttributeError):
        pass


def _settle() -> None:
    """Have nothing left for the interpreter to write to standard error as it ends: a failure there would take
    the place of the command's exit status."""
    try:
        sys.stderr.flush()
    except (OSError, ValueError, AttributeError):
        _hush(sys.stderr)


class _Inlet(asyncio.StreamReaderProtocol):
    """The reading end of a pipe, which also says when it has been closed."""

    def __init__(self, reader: asyncio.StreamReader) -> None:
        super().__init__(reader)
        self.lost: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    def connection_lost(self, exc: Exception | None) -> None:
        super().connection_lost(exc)
        if not self.lost.done():
            self.lost.set_result(None)


class _Outlet(asyncio.BaseProtocol):
    """The writing end of a pipe, with what a session asks of a writer: write, drain, close, wait_closed.

    A session closes its writer last, when nothing reads any more. So the reading end of the same link is handed
    to this object (``inlet``) and closed with it: both ends are then shut, and known to be, before the loop
    ends.

    The two pipes are one link. When the far side stops reading, nothing more can be asked of it, so the reading
    end is closed too (as a socket ends in both directions): the session then sees the end of the stream at once,
    and a call that waits fails as closed instead of waiting out its time."""

    def __init__(self) -> None:
        self._transport: Any = None
        self._room = asyncio.Event()                 # cleared while the pipe takes no more
        self._room.set()
        self._lost = asyncio.get_running_loop().create_future()
        self.inlet: tuple[Any, asyncio.Future[None]] | None = None      # the reading end: transport, closed

    def connection_made(self, transport: Any) -> None:
        self._transport = transport

    def pause_writing(self) -> None:
        self._room.clear()

    def resume_writing(self) -> None:
        self._room.set()

    def connection_lost(self, exc: Exception | None) -> None:
        if not self._lost.done():
            self._lost.set_result(None)
        self._room.set()
        if self.inlet is not None:
            self.inlet[0].close()

    def _shut(self) -> bool:
        """Whether nothing can be written any more. A pipe whose far side is gone is closing from the moment a
        write to it fails, a turn of the loop before that is said with ``connection_lost``."""
        return self._transport is None or self._lost.done() or self._transport.is_closing()

    def write(self, data: bytes) -> None:
        if self._shut():
            raise ConnectionResetError("the pipe is closed")
        self._transport.write(data)

    async def drain(self) -> None:
        await self._room.wait()
        if self._shut():
            raise ConnectionResetError("the pipe is closed")

    def close(self) -> None:
        if self._transport is not None:
            self._transport.close()
        if self.inlet is not None:
            self.inlet[0].close()

    def abort(self) -> None:
        """Close at once, without what the far side has not taken: a pipe that was asked to close stays open
        for as long as it still holds something. (One that holds nothing is closing already, or closed, and is
        left alone: its transport does not stand being closed twice.)"""
        pipe = self._transport
        if pipe is not None and not self._lost.done() and (pipe.get_write_buffer_size() or not pipe.is_closing()):
            pipe.abort()
        if self.inlet is not None:
            self.inlet[0].close()

    async def wait_closed(self) -> None:
        await asyncio.shield(self._lost)
        if self.inlet is not None:
            await asyncio.shield(self.inlet[1])


class _Said(logging.Handler):
    """Log records as lines for the terminal, made harmless like everything else that is shown there."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            for line in self.format(record).split("\n")[:LOG_LINES]:
                say(line)
        except Exception:                            # (the contract of a handler: never raise into the caller)
            self.handleError(record)


def _step_aside() -> None:
    """Point descriptor 1 at standard error and descriptor 0 at nothing, so that nothing else in this process
    writes to the link or reads from it. What is to be the link has been copied before."""
    sys.stdout.flush()
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    nothing = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nothing, 0)
    os.close(nothing)


async def _stdio() -> tuple[asyncio.StreamReader, Any]:
    """This process's standard input and output as the two directions of the link: the reader, and a writer
    (write, drain, close, wait_closed). From here on nothing else can write to the link: descriptor 1 is pointed
    at standard error, and descriptor 0 at nothing."""
    loop = asyncio.get_running_loop()
    if _one_socket(0, 1):
        # One socket that goes both ways (some ssh servers start a command like this). It is taken as what it
        # is and not as two pipes: the transport of a writing pipe watches its descriptor for something to
        # read, which on a pipe means that the far side is gone, and here would be the driver's first answer.
        both = _socket_of(0)
        try:
            _step_aside()
            return await asyncio.open_connection(sock=both)
        except BaseException as error:
            both.close()
            if isinstance(error, ValueError):        # (asyncio's word for what it cannot take as a stream)
                raise ValueError(NOT_A_LINK) from None
            raise
    source = os.fdopen(os.dup(0), "rb", buffering=0)
    sink: Any = None
    reading: Any = None                              # the transport, once it has taken ``source`` over
    try:
        sink = os.fdopen(os.dup(1), "wb", buffering=0)
        _step_aside()
        reader = asyncio.StreamReader()
        reading, inlet = await loop.connect_read_pipe(lambda: _Inlet(reader), source)
        _, outlet = await loop.connect_write_pipe(_Outlet, sink)
    except BaseException as error:
        if sink is not None:
            sink.close()
        (reading or source).close()
        if isinstance(error, ValueError):            # (asyncio's word for what it cannot take as a stream)
            raise ValueError(NOT_A_LINK) from None
        raise
    outlet.inlet = (reading, inlet.lost)
    return reader, outlet


def _private_dir(path: str) -> int:
    """Open the directory a probe writes into, making it when it is not there: a real directory of this user that
    nobody else can enter, with neither of the probe's files in it. Returns its descriptor."""
    path = path.rstrip("/") or path[:1]              # ("dir/" is "dir"; "/" stays what it is; nothing stays nothing)
    try:
        if not os.path.lexists(path):
            os.mkdir(path, 0o700)
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as exc:
        raise ValueError(f"--probe {path!r} is not a directory that can be used ({exc.strerror})") from None
    try:
        status = os.fstat(fd)
        if status.st_uid != os.getuid():
            raise ValueError(f"--probe {path!r} belongs to someone else")
        if stat.S_IMODE(status.st_mode) & 0o077:
            raise ValueError(f"--probe {path!r} is open to others: it must be mode 0700")
        for name in PROBE_FILES:
            try:
                os.stat(name, dir_fd=fd, follow_symlinks=False)
            except FileNotFoundError:
                continue
            raise ValueError(f"--probe {path!r} already holds {name}: nothing is overwritten")
    except BaseException:
        os.close(fd)
        raise
    return fd


def _keep(folder: int, name: str, data: bytes) -> None:
    """Write a new file only its owner can read into the directory. It must not be there already."""
    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=folder)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)


async def live(args: argparse.Namespace, transport: Any = None,
               link: tuple[asyncio.StreamReader, Any] | None = None) -> tuple[int, dict[str, Any] | None]:
    """One connection to a desktop's driver: a probe, or one task. Returns the exit code and the trace (None for
    a probe). ``link``: the two directions of the stream in place of standard input and output, for tests.
    ``ValueError`` and ``OSError`` mean the run could not start."""
    _usage(args, link is None)
    folder: int | None = None
    plan: tuple[str, LLMConfig, Profile, RunnerSettings] | None = None
    if args.probe is not None:
        folder = _private_dir(args.probe)
    else:
        _check_writable(args.out)
        task = _task(args)
        if not task:
            raise ValueError("the task is empty")
        cfg = _llm(args)
        if cfg.api_key_env:                          # both before anything is asked of the desktop
            if not args.allow_api_key_billing:
                raise ValueError(f"the model endpoint is called with an API key ({cfg.api_key_env}) and billed by "
                                 "use: give --allow-api-key-billing to accept that")
            if not provider_key(cfg.api_key_env):
                raise ValueError(f"the environment variable {cfg.api_key_env} is not set")
        settings = _settings(args, LIVE_SETTLE_S if args.settle_s is None else args.settle_s)
        plan = (task, cfg, _profile(args), settings)
    try:
        if link is None:                             # (a process of its own: its log goes the way of ``say``)
            logging.basicConfig(handlers=[_Said()], level=logging.WARNING, force=True)
        reader, writer = link if link is not None else await _stdio()
        session = McpSession(reader, writer)
        try:
            try:
                await session.start()
                listing = await session.tools()
            except LinkError as exc:
                raise ValueError(f"the driver could not be reached: {exc} (is it installed and running? try: "
                                 f"cua-driver status)") from None
            shown = say(f"connected to {session.server['name'] or 'a driver'} {session.server['version']}")
            if folder is not None:
                return await _probe(args, session, listing, folder), None
            problems, offered = check_tools(listing)
            if problems:
                raise ValueError("\n".join(_unfit(problems, listing)))
            # What the run may touch, where the person reads it: every window of this app, and no other app.
            shown = say(f"app: {one_line(args.app, 80)} (this run covers every window of this app on the "
                        f"screen)") and shown
            for kind, why in lacking(offered).items():   # the task goes on without it: say so where it is read
                shown = say(f"not offered by this driver: {kind} ({why})") and shown
            if not shown:                            # (a probe only looks, and its record is what it is for)
                raise ValueError(UNSEEN)
            assert plan is not None
            return await _work(args, session, offered, *plan, transport, link is None)
        finally:
            await session.close()
    finally:
        if folder is not None:
            os.close(folder)


def _unfit(problems: list[str], listing: dict[str, Any]) -> list[str]:
    """What to tell a person whose driver does not offer what is needed, a line each."""
    names = sorted(listing)
    more = f" and {len(names) - OFFERED_SHOWN} more" if len(names) > OFFERED_SHOWN else ""
    return ["the driver does not offer what is needed: " + "; ".join(problems),
            "it offers: " + (", ".join(one_line(n, 40) for n in names[:OFFERED_SHOWN]) or "nothing") + more,
            LEGACY_HINT]


async def _probe(args: argparse.Namespace, session: McpSession, listing: dict[str, Any], folder: int) -> int:
    record, image = await probe(session, args.app, listing)
    _keep(folder, PROBE_FILES[0], (sendable(json.dumps(record, ensure_ascii=False, indent=1)) + "\n").encode())
    if image is not None:
        _keep(folder, PROBE_FILES[1], image)
    if record["error"] is None:
        say(f"probe: listed the windows of {args.app}, looked at the front one and sent no input; the record "
            f"is in {args.probe}")
        return 0
    for line in _unfit(record["missing"], listing) if record["missing"] else [record["error"]]:
        say(f"probe: {line}")
    say(f"probe: what was found is in {args.probe}")
    return 2


async def _work(args: argparse.Namespace, session: McpSession, offered: dict[str, Any], task: str, cfg: LLMConfig,
                profile: Profile, settings: RunnerSettings, transport: Any,
                own_process: bool) -> tuple[int, dict[str, Any]]:
    stops: list[Any] = []                            # how to stop the run, once it runs

    def tell(line: str) -> None:
        """A line of the run, for the person whose desktop it is: the lines are how they follow what is done
        there. When one cannot be shown, nothing more is asked of the desktop, from this call on, and the run is
        stopped (which its loop gets to later)."""
        if not say(line):
            computer.halt(UNSEEN)
            for stop_it in stops:
                stop_it(UNSEEN)

    computer = DriverComputer(session, args.app, offered=offered, say=tell, pause_in_look=args.status_with_look)
    backend = CuaRunnerBackend(computer, cfg, profile=profile, settings=settings, fast_model=args.fast_model,
                               allow_api_key_billing=args.allow_api_key_billing, transport=transport)
    backend.trace = []
    started = time.monotonic()
    confirmations: list[dict[str, Any]] = []
    last = None
    stopped: list[str] = []
    stopping: list[asyncio.Task[Any]] = []
    loop = asyncio.get_running_loop()
    watcher: asyncio.Task[None] | None = None
    signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP) if own_process else ()
    try:
        chat = await backend.create_session()
        events = backend.events(chat)
        receipt = await backend.prompt(chat, task)
        if receipt.status != "accepted":
            raise ValueError(f"the task was not accepted: {receipt.note}")

        def stop(why: str) -> None:
            computer.halt(why)                       # now. (What follows takes effect when the loop gets to it.)
            if not stopped:
                stopped.append(why)
                stopping.append(loop.create_task(backend.cancel(chat)))

        stops.append(stop)

        async def watch() -> None:                   # a link that closes ends the work at once, not at the
            await session.wait_closed()              # next time the desktop is needed
            stop("the link to the desktop closed")

        watcher = loop.create_task(watch())
        for number in signals:
            loop.add_signal_handler(number, stop, "stopped by a signal")
        async for ev in events:
            if ev.type == "permission_request":
                answer = "allow" if args.auto_allow and computer.halted is None else "deny"
                tell(f"confirmation: {ev.title} -> {answer}")
                if computer.halted is not None:      # a yes that could not be shown is a no
                    answer = "deny"
                confirmations.append({"title": ev.title, "answer": answer})
                await backend.respond_permission(ev.request_id, answer)
            elif ev.type in ("turn_complete", "turn_error"):
                last = ev
                break
    finally:
        for number in signals:
            loop.remove_signal_handler(number)
        if watcher is not None:
            watcher.cancel()
            stopping.append(watcher)
        await asyncio.gather(*stopping, return_exceptions=True)
        await backend.close()
        if transport is None:
            await aclose_pooled_clients()
    done = last is not None and last.type == "turn_complete"
    if done:
        error = None
    elif stopped:
        error = stopped[0]
    else:
        error = last.error if last is not None else "no terminal event"
    detail = getattr(last, "detail", None) if not done else None
    trace = {
        "mode": "driver",
        "driver": dict(session.server),
        "app": computer.app_name,
        "kinds": [kind for kind in ALL_KINDS if kind in computer.kinds],
        "task_from": _task_from(args),
        "model": cfg.model,
        "endpoint": _host(cfg.url),
        "profile": {"coords": profile.coords, "tool_choice": profile.tool_choice,
                    "show_elements": profile.show_elements},
        "switches": _switches(args, settings),
        "steps": backend.trace,
        "confirmations": confirmations,
        "verified": done,
        "actions_carried_out": computer.carried_out,
        "actions_not_confirmed": computer.uncertain,
        "summary": last.summary if last is not None else None,
        "error": error,
        "detail": detail,
        **_totals(backend.trace, started),
    }
    if computer.uncertain:                           # said where the person reads: such an action is not a no
        say(f"not confirmed: {computer.uncertain} action{'s' if computer.uncertain != 1 else ''} may or may not "
            f"have taken effect")
    say(f"done: {last.summary}" if done else f"stopped: {error}" + (f" ({detail})" if detail else ""))
    return (0 if done else 1), trace


def _deliver(text: str, out: str | None, fallback: Any) -> bool:
    """Write the trace to ``--out``, or to ``fallback`` when there is none or it fails (None: nowhere else).
    False when ``--out`` was given and could not be written."""
    if not out:
        fallback.write(text)
        return True
    try:
        with open(out, "w", encoding="utf-8") as fh:
            fh.write(text)
        return True
    except OSError as exc:                           # the run is done: its trace is not thrown away
        if fallback is None:                         # (on a desktop: shown like every other line there)
            say(f"error: the trace could not be written to --out ({exc})")
        else:
            fallback.write(text)
            _put(f"error: the trace could not be written to --out ({exc}); it is on standard output")
        return False


def main(argv: list[str] | None = None, *, transport: Any = None) -> int:
    """``transport``: an ``httpx`` transport in place of the network, for tests."""
    args = build_parser().parse_args(argv)
    try:
        if args.driver_stdio:
            code, trace = asyncio.run(live(args, transport))
            if trace is None:
                return code
        else:
            _usage(args, False)
            if args.out:
                _check_writable(args.out)            # now, not after the model calls have been paid for
            code, trace = asyncio.run(run(args, transport))
    except (ValueError, OSError) as exc:
        if args.driver_stdio:                        # it may quote the driver: a line at a time, made harmless
            for place, line in enumerate(str(exc).split("\n")):
                say(line if place else f"error: {line}")
        else:
            _put(f"error: {exc}")
        return 2
    except Exception:                                # a fault of this program
        if not args.driver_stdio:
            raise
        say("error: the command failed in a way it was not written for:")     # shown like everything else on
        for line in traceback.format_exc().rstrip().split("\n")[-LOG_LINES:]:  # that terminal: plain lines
            say(line)
        return 2
    text = sendable(json.dumps(trace, ensure_ascii=False, indent=1)) + "\n"
    # On a desktop, standard output is the link to its driver: a trace never goes there.
    return code if _deliver(text, args.out, None if args.driver_stdio else sys.stdout) else 2


if __name__ == "__main__":
    try:
        status = main()
    finally:                                         # (also when the arguments were turned down)
        _settle()
    raise SystemExit(status)
