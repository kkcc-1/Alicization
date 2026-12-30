"""Live Canvas (controller.harness.canvas): pages a background agent builds, shown next to the character.

Off by default: without ``canvas.enabled`` no tool, rule line, event or route of this package exists, so every
existing config (and every benchmark prompt) stays byte-identical.

What lives here, and what it leans on:

* ``board``      the per-canvas blackboard (revision, plan, pages, steers, milestones) fed by ``AgentTaskHost``
* ``artifacts``  the watcher of one canvas working directory and the snapshot store of finished pages
* ``render``     turns a stored page into the document the browser puts into a sandboxed frame
* ``hub``        process-scoped glue: owns boards, watchers and the store for ``AgentTaskHost``

Nothing in this package imports ``alicization.brain`` or ``alicization.core.controller``: the reply model is only
reached through tool schemas / results, notification envelopes and the per-turn reminder (the seams the harness
already has), so a brain that thinks while it speaks needs no change here.
"""

from __future__ import annotations

from typing import Any

PROGRESS_DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "first_after_s": 15.0,        # no progress line for a task younger than this (a quick task only reports its result)
    "min_gap_s": 25.0,            # between two progress lines (per task and overall)
    "quiet_ms": 3000.0,           # silence since the user last spoke (results keep harness.floor_quiet_ms)
    "gap_ms": 2000.0,             # since the assistant's previous reply finished playing
    "max_per_task": 4,            # anti-nagging cap
    "visible_gap_factor": 2.0,    # the user is looking at the canvas: progress is on screen, talk less
    "stall_s": 90.0,              # no milestone for this long: at most one "still working" line
}
STEER_DEFAULTS: dict[str, Any] = {
    "mode": "boundary",           # boundary = apply when the page being written is finished; now = replace at once
    "boundary_wait_s": 12.0,      # no page boundary by then: replace anyway
}
LECTURE_DEFAULTS: dict[str, Any] = {
    "page_gap_ms": 1200.0,        # free floor between two pages of a walkthrough
    "resume_quiet_ms": 2500.0,    # quiet after the follow-up's answer before the walkthrough goes on
    "auto_resume": True,          # False = ask once whether to go on instead
}
CANVAS_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "root": None,                 # canvas working directories (default: <background_agents.default_cwd>/canvas)
    "store": None,                # snapshots of finished pages (default: next to background_agents.state_path)
    # A write / edit whose every path resolves inside the task's own canvas directory is answered "allow once"
    # without asking the user. Everything else (shell, network, paths elsewhere) still asks. Off = every page
    # write asks, as the permission broker's "nothing is approved automatically" rule says.
    "auto_allow_scoped_writes": False,
    "max_pages": 30,
    "max_page_bytes": 1_500_000,
    "scan_ms": 400.0,
    "progress": {},
    "steer": {},
    "lecture": {},
}


def _sub(raw: Any, defaults: dict[str, Any], name: str) -> dict[str, Any]:
    d = dict(raw or {})
    unknown = sorted(set(d) - set(defaults))
    if unknown:
        raise ValueError(f"unknown controller.harness.canvas.{name} keys: {unknown}")
    c = {**defaults, **d}
    for k, v in defaults.items():
        if isinstance(v, bool):
            c[k] = bool(c[k])
        elif isinstance(v, (int, float)):
            x = c[k]
            if isinstance(x, bool) or not isinstance(x, (int, float)) or x < 0:
                raise ValueError(f"controller.harness.canvas.{name}.{k} must be a number >= 0, got {x!r}")
            c[k] = type(v)(x)
    return c


def canvas_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    """``controller.harness.canvas`` with defaults filled in; unknown keys and bad values raise at start-up."""
    d = dict(raw or {})
    unknown = sorted(set(d) - set(CANVAS_DEFAULTS))
    if unknown:
        raise ValueError(f"unknown controller.harness.canvas keys: {unknown}")
    c = {**CANVAS_DEFAULTS, **d}
    c["enabled"] = bool(c["enabled"])
    c["auto_allow_scoped_writes"] = bool(c["auto_allow_scoped_writes"])
    for k in ("root", "store"):
        if c[k] is not None and (not isinstance(c[k], str) or not c[k].strip()):
            raise ValueError(f"controller.harness.canvas.{k} must be a directory path")
    for k in ("max_pages", "max_page_bytes"):
        if isinstance(c[k], bool) or not isinstance(c[k], int) or c[k] < 1:
            raise ValueError(f"controller.harness.canvas.{k} must be an integer >= 1, got {c[k]!r}")
    if isinstance(c["scan_ms"], bool) or not isinstance(c["scan_ms"], (int, float)) or c["scan_ms"] < 50:
        raise ValueError(f"controller.harness.canvas.scan_ms must be a number >= 50, got {c['scan_ms']!r}")
    c["scan_ms"] = float(c["scan_ms"])
    c["progress"] = _sub(c["progress"], PROGRESS_DEFAULTS, "progress")
    c["steer"] = _sub(c["steer"], STEER_DEFAULTS, "steer")
    if c["steer"]["mode"] not in ("boundary", "now"):
        raise ValueError(f"controller.harness.canvas.steer.mode must be boundary or now, got {c['steer']['mode']!r}")
    c["lecture"] = _sub(c["lecture"], LECTURE_DEFAULTS, "lecture")
    return c


__all__ = ["CANVAS_DEFAULTS", "LECTURE_DEFAULTS", "PROGRESS_DEFAULTS", "STEER_DEFAULTS", "canvas_config"]
