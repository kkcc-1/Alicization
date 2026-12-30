"""Built-in harness tools. ``build_registry(runtime)`` offers the ones whose dependencies exist:

=====================  =====  ==========================================================
tool                   mode   needs
=====================  =====  ==========================================================
get_datetime           sync   -
get_weather            sync   network (JMA forecast JSON; ``runtime.weather_fetch`` in tests)
web_search             async  ``web_search.enabled`` (default on); extraction model
task_list, task_stop   sync   -
handoff                async  ``runtime.backend``
respond_permission     sync   ``runtime.backend``
memory_save            sync   ``runtime.memory``
think                  sync   ``reason.enabled`` (harness/reason/; offered to cascade brains only)
memory_search          sync   ``runtime.memory``
agent_sessions         sync   ``office.enabled`` (AgentsView wrapper)
agent_session_detail   sync   ``office.enabled`` (AgentsView wrapper)
mail_recent, mail_read sync   ``office.enabled`` and ``OFFICE_IMAP_HOST`` / ``_USER`` / ``_PASSWORD``
=====================  =====  ==========================================================

``controller.harness.tool_factories`` adds tools from outside this package (e.g. a benchmark's mock APIs): each
entry is ``"module:callable"`` or ``{factory: "module:callable", kwargs: {...}}``, called as
``callable(runtime, **kwargs)`` and returning a list of ``Tool``. Unset (the default) adds nothing.

``controller.harness.tools`` (a list of names) narrows the set, factory tools included.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from alicization.harness.builtin.agents import agent_tools
from alicization.harness.builtin.basic import basic_tools
from alicization.harness.builtin.memory import memory_tools
from alicization.harness.builtin.office import office_tools
from alicization.harness.builtin.search import search_tools
from alicization.harness.tools import Tool, ToolRegistry

if TYPE_CHECKING:
    from alicization.harness.runtime import HarnessRuntime


def factory_spec(entry: Any) -> tuple[str, dict[str, Any]]:
    """One ``tool_factories`` entry -> (``"module:callable"``, kwargs). Raises ValueError on a malformed entry."""
    if isinstance(entry, str) and ":" in entry:
        return entry, {}
    if isinstance(entry, dict) and isinstance(entry.get("factory"), str) and ":" in entry["factory"]:
        unknown = sorted(set(entry) - {"factory", "kwargs"})
        if unknown:
            raise ValueError(f"tool_factories entry: unknown keys {unknown}")
        kwargs = entry.get("kwargs") or {}
        if not isinstance(kwargs, dict):
            raise ValueError(f"tool_factories entry {entry['factory']}: kwargs must be a mapping")
        return entry["factory"], dict(kwargs)
    raise ValueError(f"tool_factories entries are 'module:callable' or {{factory, kwargs}}, got {entry!r}")


def factory_tools(runtime: HarnessRuntime) -> list[Tool]:
    """The tools of every configured factory, in order. A broken factory raises (a config error, not a tool error)."""
    from alicization.harness.runtime import load_factory
    out: list[Tool] = []
    for entry in runtime.cfg.tool_factories or []:
        spec, kwargs = factory_spec(entry)
        tools = load_factory(spec)(runtime, **kwargs)
        if not isinstance(tools, (list, tuple)) or not all(isinstance(t, Tool) for t in tools):
            raise ValueError(f"tool factory {spec} must return a list of Tool")
        out.extend(tools)
    return out


def build_registry(runtime: "HarnessRuntime") -> ToolRegistry:
    tools = (basic_tools(runtime) + search_tools(runtime) + agent_tools(runtime) + memory_tools(runtime)
             + office_tools(runtime))
    if runtime.cfg.tool_factories:
        tools += factory_tools(runtime)
    if getattr(runtime, "reason_cfg", None) is not None:
        from alicization.harness.reason import reason_tools
        tools += reason_tools(runtime)          # think (controller.harness.reason)
    if getattr(runtime, "canvas_on", False):
        from alicization.harness.canvas.tools import canvas_tools
        tools += canvas_tools(runtime)          # canvas_control (controller.harness.canvas)
    wanted = runtime.cfg.tools
    if wanted is not None:
        known = {t.name for t in tools}
        tools = [t for t in tools if t.name in set(wanted)]
        missing = [n for n in wanted if n not in known]
        if missing:
            import logging
            logging.getLogger("harness").warning("configured tools not available here: %s", missing)
    return ToolRegistry(tools)
