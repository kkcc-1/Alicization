"""ALICE's own computer-use executor, the background-agent backend ``cua_runner``.

It looks at a screen, asks a vision model for one step, checks whether that step needs the user's yes, carries it
out, and looks again, until the model says the task is finished and a second look at the screen agrees.

* ``types.py``    the data and the ``Computer`` protocol (observe / act / status / close)
* ``replay.py``   a scripted machine, for development and tests
* ``actions.py``  what the model may ask for and how its answer becomes one decision
* ``keys.py``     the keys that are pressed, and which of them need a yes
* ``model.py``    the two model calls (decide, verify) and the per-endpoint ``Profile``
* ``risk.py``     which actions need a confirmation
* ``runner.py``   ``CuaRunnerBackend``: sessions, the step loop, confirmations, budgets, stopping
* ``wire.py``     MCP over a pair of byte streams, as far as a tool client needs it
* ``driver.py``   the windows of one app on a real desktop as a ``Computer``, through a desktop driver (Cua Driver
                  on macOS)
* ``__main__.py`` a development command: one task on a replay scenario or in one app of a real desktop, or a look
  at that app that sends nothing, each with a trace or a record

A step is a click, typed text, a wait, a scroll, one key out of a short list, a drag, a look at another window of
the app, or a command of its menu bar; a machine says which of these it can carry out, and the model is offered
no more than that.

The executor runs on scripted screens. The link to a real desktop has been tested against a stand-in driver only,
never on a real machine. No server configuration enables any of it, and the conversation model has no route to
it. ``docs/computer-use.md`` says how to try it and what its limits are.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any

NAME = "cua_runner"
LARGEST = 1_000_000_000    # no count and no number of seconds here is ever meant to be larger


@dataclass(frozen=True)
class RunnerSettings:
    """Limits of one turn and of the backend, and the switches of the loop. All of them are defaults that a
    deployment may change. With every switch off a step is: ask the machine for its status, look, decide, act,
    wait ``settle_s``."""

    max_steps: int = 40                  # model decisions per turn, usable or not
    max_seconds: float = 600.0           # one deadline per turn: model calls, checks, confirmations, pauses
    pause_timeout_s: float = 120.0       # how long a turn waits while the user is using the machine
    verify_rejections: int = 2           # "finished" claims the check may reject before the turn fails
    permission_timeout_s: float = 300.0  # how long a confirmation waits for an answer
    settle_s: float = 0.4                # pause after an action before the screen is looked at again
    invalid_decisions: int = 2           # unusable model answers in a row before the turn fails
    action_errors: int = 3               # failed actions in a row before the turn fails
    stuck_hint: int = 3                  # the same action on an unchanged screen: tell the model ...
    stuck_fail: int = 5                  # ... and give up
    history_max: int = 50                # step lines a session keeps
    max_sessions: int = 8                # idle sessions kept before the oldest is dropped
    pause_poll_s: float = 0.25
    close_wait_s: float = 10.0           # how long ``close`` waits for a machine to give up an action
    # The switches of the loop (new fields go here, after the ones that were there: a caller may give those by place).
    settle_watch: bool = False           # end the pause after an action once the screen has reacted and stopped
    settle_floor_s: float = 0.1          # ... the wait before the first look of that kind, and between two
    settle_looks: int = 3                # ... and how many such looks there are at most
    expect_done: bool = False            # the model may say with an action that it finishes the task

    @classmethod
    def from_mapping(cls, raw: dict[str, Any] | None) -> "RunnerSettings":
        if raw is not None and not isinstance(raw, dict):
            raise ValueError("cua settings must be a mapping")
        d = dict(raw or {})
        known = {f.name: f.type for f in fields(cls)}
        unknown = sorted(map(repr, set(d) - set(known)))
        if unknown:
            raise ValueError(f"unknown cua settings keys: {unknown}")
        for key, value in d.items():
            if known[key] == "bool":                 # a switch is on or off, and nothing else says so
                if not isinstance(value, bool):
                    raise ValueError(f"cua settings {key} must be true or false")
                continue
            whole = known[key] == "int"
            if isinstance(value, bool) or not isinstance(value, int if whole else (int, float)):
                raise ValueError(f"cua settings {key} must be {'an integer' if whole else 'a number'}")
            # "inf" would switch a limit off and "nan" passes every comparison; a number beyond ``LARGEST`` is a
            # mistake that would overflow somewhere later (integers are compared as they are, never as floats)
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"cua settings {key} must be a finite number")
            if value > LARGEST:
                raise ValueError(f"cua settings {key} is out of range: larger than {LARGEST}")
            # counts start at 1; durations are positive, except the settle pause, which may be switched off
            if whole:
                too_small = value < 1
            elif key == "settle_s":
                too_small = value < 0
            else:
                too_small = value <= 0
            if too_small:
                raise ValueError(f"cua settings {key} is out of range: {value!r}")
        s = cls(**d)
        if not 2 <= s.stuck_hint < s.stuck_fail:     # (a step taken once counts as one: a hint at 1 is always given)
            raise ValueError("cua settings stuck_hint must be at least 2 and smaller than stuck_fail")
        return s


__all__ = ["NAME", "RunnerSettings"]
