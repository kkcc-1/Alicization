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
    "absent_after_s": 180.0,      # no word and no touch of the page for this long: nobody is listening, say nothing
}
COMMAND_DEFAULTS: dict[str, Any] = {
    "enabled": True,              # short spoken commands (next page, pause, delete page 3) act without the model
    "write_hold_ms": 1200.0,      # a command that changes the canvas waits for this much silence after it
}
RUNNER_DEFAULTS: dict[str, Any] = {
    "enabled": False,             # the built-in page builder (backend "canvas_runner"); needs `llm`
    "llm": None,                  # harness LLM config (a preset name or {base_url, model, api_key_env, ...})
    "concurrency": 3,             # pages generated at the same time
    # Sent with every request, over the ``extra_body`` of ``llm`` itself. None: what ``llm`` brings (a preset for a
    # hosted model says in its own words that thinking is off); if it brings nothing, THINKING_OFF below.
    "extra_body": None,
    # A page nobody has seen yet is shown while the model writes it (drafts for the panel; the page itself is
    # still the finished file). Off: the panel shows a page only when it is whole.
    "stream": True,
}
# first page speed over deliberation, in the words of a local vLLM endpoint (a bare ``enable_thinking`` is not
# among its request fields)
THINKING_OFF: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": False}}
STEER_DEFAULTS: dict[str, Any] = {
    "mode": "boundary",           # boundary = apply when the page being written is finished; now = replace at once
    "boundary_wait_s": 12.0,      # no page boundary by then: replace anyway
}
LECTURE_DEFAULTS: dict[str, Any] = {
    "page_gap_ms": 1200.0,        # free floor between two pages of a walkthrough
    "resume_quiet_ms": 2500.0,    # quiet after the follow-up's answer before the walkthrough goes on
    "auto_resume": True,          # False = ask once whether to go on instead
    "revision_wait_s": 20.0,      # after a change request: how long the page being told is waited for to change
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
    # The stylesheet every page gets from the server, and what the page writer is told about it (theme.py):
    # None = none (pages bring all their CSS, as before), "default" = the built-in one, or the absolute path of a
    # .css file. theme_guide: the absolute path of a text file with the stylesheet's class names for the writer
    # (the built-in theme has its own). "", "off" and "none" read as None, so a config can take both from the
    # environment: theme_css: ${ALICIZATION_CANVAS_THEME_CSS:-default}
    # theme_palette: the colours pages come in with the built-in theme, "category/id" (palettes.py; None = its
    # default, anime/nilou). The user picks another in the panel; this is what a page has before they do.
    "theme_css": None,
    "theme_guide": None,
    "theme_palette": None,
    "progress": {},
    "steer": {},
    "lecture": {},
    "commands": {},
    "runner": {},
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
    for k in ("theme_css", "theme_guide", "theme_palette"):
        if c[k] is not None and not isinstance(c[k], str):
            raise ValueError(f"controller.harness.canvas.{k} must be a string, got {c[k]!r}")
        v = (c[k] or "").strip()
        c[k] = None if v.lower() in ("", "off", "none") else v
    if c["theme_css"] is None and (c["theme_guide"] is not None or c["theme_palette"] is not None):
        raise ValueError("controller.harness.canvas.theme_guide / theme_palette are set without theme_css")
    if c["theme_palette"] is not None:
        from alicization.harness.canvas import palettes
        if palettes.find(c["theme_palette"]) is None:
            raise ValueError(f"controller.harness.canvas.theme_palette: unknown palette {c['theme_palette']!r} "
                             f"(category/id, such as {palettes.DEFAULT!r})")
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
    if c["progress"]["visible_gap_factor"] < 1:
        raise ValueError("controller.harness.canvas.progress.visible_gap_factor must be >= 1, got "
                         f"{c['progress']['visible_gap_factor']!r}")
    c["lecture"] = _sub(c["lecture"], LECTURE_DEFAULTS, "lecture")
    c["commands"] = _sub(c["commands"], COMMAND_DEFAULTS, "commands")
    c["runner"] = _runner(c["runner"])
    return c


def _runner(raw: Any) -> dict[str, Any]:
    d = dict(raw or {})
    unknown = sorted(set(d) - set(RUNNER_DEFAULTS))
    if unknown:
        raise ValueError(f"unknown controller.harness.canvas.runner keys: {unknown}")
    r = {**RUNNER_DEFAULTS, **d}
    r["enabled"] = bool(r["enabled"])
    if not isinstance(r["stream"], bool):
        raise ValueError(f"controller.harness.canvas.runner.stream must be true or false, got {r['stream']!r}")
    if isinstance(r["concurrency"], bool) or not isinstance(r["concurrency"], int) or r["concurrency"] < 1:
        raise ValueError(f"controller.harness.canvas.runner.concurrency must be an integer >= 1, got {r['concurrency']!r}")
    if r["extra_body"] is not None and not isinstance(r["extra_body"], dict):
        raise ValueError("controller.harness.canvas.runner.extra_body must be a mapping")
    r["extra_body"] = None if r["extra_body"] is None else dict(r["extra_body"])
    if r["llm"] is not None and not isinstance(r["llm"], (str, dict)):
        raise ValueError("controller.harness.canvas.runner.llm must be a preset name or a mapping")
    if r["llm"] is not None:
        from alicization.harness.llm import LLMConfig
        try:
            LLMConfig.from_dict(r["llm"])        # unknown keys or an inline api key raise here, at start-up
        except (TypeError, KeyError) as exc:
            raise ValueError(f"controller.harness.canvas.runner.llm needs base_url and model, or a known preset "
                             f"({exc})") from exc
    return r


def runner_ready(runner: dict[str, Any]) -> bool:
    """Is the built-in page builder to be offered: switched on, and told which model endpoint to call?"""
    if not runner["enabled"] or runner["llm"] is None:
        return False
    from alicization.harness.llm import LLMConfig
    c = LLMConfig.from_dict(runner["llm"])
    return bool(c.base_url and c.model)


__all__ = ["CANVAS_DEFAULTS", "COMMAND_DEFAULTS", "LECTURE_DEFAULTS", "PROGRESS_DEFAULTS", "RUNNER_DEFAULTS",
           "STEER_DEFAULTS", "canvas_config", "runner_ready"]
