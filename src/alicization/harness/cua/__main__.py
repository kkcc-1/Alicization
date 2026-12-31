"""Run one task on a replay scenario and write a trace: ``python -m alicization.harness.cua``. Development only.

    python -m alicization.harness.cua --scenario tests/fixtures/cua/settings_dark_mode \\
        --base-url https://openrouter.ai/api/v1 --model anthropic/claude-sonnet-5.6 \\
        --api-key-env OPENROUTER_API_KEY --allow-api-key-billing --tool-choice auto --out trace.json

The trace says what happened step by step (kind, target, note, risk class, result, model latency and token usage)
and gives two verdicts that must not be mixed up: ``verified`` is what the model and its own check concluded,
``goal_reached`` is whether the scenario's goal state was really reached. The exit code follows the second: 0 when
the goal was reached, 1 when it was not, 2 when the run could not start or its trace could not be written to
``--out``.

What the trace never holds: screenshots, the task text, and anything that was typed (only its length).

Confirmations are answered here, since there is no user: with "deny" unless ``--auto-allow`` is given. An endpoint
called with a key is billed by use and needs ``--allow-api-key-billing``; the key is read from the environment
variable named by ``--api-key-env`` and is never printed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
from typing import Any
from urllib.parse import urlsplit

from alicization.harness.cua import RunnerSettings
from alicization.harness.cua.actions import COORDS, sendable
from alicization.harness.cua.model import TOOL_CHOICES, Profile
from alicization.harness.cua.replay import ReplayComputer
from alicization.harness.cua.runner import CuaRunnerBackend
from alicization.harness.llm import PRESETS, LLMConfig, aclose_pooled_clients
from alicization.net_utils import provider_key


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m alicization.harness.cua", description=__doc__.split("\n\n")[0])
    p.add_argument("--scenario", required=True, help="a replay scenario: its directory or its JSON file")
    p.add_argument("--task", help="the instruction (default: the scenario's own task)")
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


def _total(calls: list[dict[str, Any]], key: str) -> float | None:
    """The sum of a usage field over all model calls, or None when a call did not report it."""
    values = [c["usage"].get(key) for c in calls]
    if not calls or any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in values):
        return None
    return sum(values)


async def run(args: argparse.Namespace, transport: Any = None) -> tuple[int, dict[str, Any]]:
    computer = ReplayComputer(args.scenario)
    task = (args.task or computer.scenario.task).strip()
    if not task:
        raise ValueError("the scenario has no task of its own: give --task")
    cfg = _llm(args)
    profile = Profile.from_mapping({"coords": args.coords, "tool_choice": args.tool_choice,
                                    "max_elements": args.max_elements, "show_elements": not args.hide_elements})
    settings = RunnerSettings.from_mapping({"max_steps": args.max_steps, "max_seconds": args.max_seconds,
                                            "settle_s": 0})
    backend = CuaRunnerBackend(computer, cfg, profile=profile, settings=settings,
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
    calls = [c for step in backend.trace for c in step.get("calls", [])]
    trace = {
        "scenario": computer.scenario.name,
        "task_from": "argument" if args.task else "scenario",
        "model": cfg.model,
        "endpoint": _host(cfg.url),
        "profile": {"coords": profile.coords, "tool_choice": profile.tool_choice,
                    "show_elements": profile.show_elements},
        "steps": backend.trace,
        "confirmations": confirmations,
        "verified": last is not None and last.type == "turn_complete",
        "goal_reached": computer.goal_reached,
        "final_state": computer.state,
        "actions_carried_out": len(computer.executed),
        "summary": last.summary if last is not None else None,
        "error": last.error if last is not None else "no terminal event",
        "model_calls": len(calls),
        "model_latency_ms": round(sum(c["latency_ms"] for c in calls), 1),
        "prompt_tokens": _total(calls, "prompt_tokens"),
        "completion_tokens": _total(calls, "completion_tokens"),
        "cost_usd": _total(calls, "cost"),
        "wall_s": round(time.monotonic() - started, 2),
    }
    return (0 if computer.goal_reached else 1), trace


def main(argv: list[str] | None = None, *, transport: Any = None) -> int:
    """``transport``: an ``httpx`` transport in place of the network, for tests."""
    args = build_parser().parse_args(argv)
    try:
        if args.out:
            _check_writable(args.out)                # now, not after the model calls have been paid for
        code, trace = asyncio.run(run(args, transport))
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    text = sendable(json.dumps(trace, ensure_ascii=False, indent=1)) + "\n"
    if not args.out:
        sys.stdout.write(text)
        return code
    try:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    except OSError as exc:                           # the run is done: its trace is not thrown away
        sys.stdout.write(text)
        print(f"error: the trace could not be written to --out ({exc}); it is on standard output", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":
    raise SystemExit(main())
