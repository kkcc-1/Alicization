"""Tool registry for the harness (plan section 02, "Harness 的 Python 接口").

A ``Tool`` has a name, an OpenAI function schema, a mode and an async ``run(args, ctx)``:

* ``sync``  - the result is needed for this reply; the controller waits at most ``sync_budget_s`` (about 1.5 s)
              and continues the turn with a follow-up ``respond`` that carries the call and its result.
* ``async`` - slow work. ``run`` must return a ``Receipt`` at once (the work goes on in the background, tracked
              in the ``TaskLedger``); the result comes back later as a notification.

Whatever goes wrong - unknown tool, bad arguments, an exception, a timeout - becomes a ``ToolResult`` with
``status != "ok"`` that the model can read; nothing here raises into the controller.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from alicization.harness.runtime import HarnessRuntime

Mode = Literal["sync", "async"]
SideEffect = Literal["pure", "read_only", "write"]


@dataclass
class ToolResult:
    """What a sync tool returns (also the error shape of any tool). ``content()`` is the tool message text."""

    status: str = "ok"                    # ok | error | timeout | rejected | not_found | ...
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def content(self) -> str:
        d: dict[str, Any] = {"status": self.status, **self.data}
        if self.error:
            d["error"] = self.error
        return json.dumps(d, ensure_ascii=False)


@dataclass
class Receipt:
    """What an async tool returns at once: the work was accepted (or queued / rejected) under ``task_id``."""

    task_id: str
    status: str = "accepted"              # accepted | queued | rejected
    note: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)   # more facts for the model (a canvas task: canvas_id)

    def content(self) -> str:
        d: dict[str, Any] = {"status": self.status, "task_id": self.task_id}
        d.update(self.extra)
        if self.note:
            d["note"] = self.note
        return json.dumps(d, ensure_ascii=False)


@dataclass
class ToolContext:
    """Facts about the turn a tool call came from. ``real_user_turn`` is False for anything the runtime
    started itself (notification announcements); state-changing tools refuse such turns."""

    runtime: "HarnessRuntime"
    session_id: str
    turn_id: str
    real_user_turn: bool
    turn_started_at: float                # controller clock at the user's turn end
    now: datetime                         # wall clock in the configured time zone
    reply_language: str = "ja"
    user_text: str = ""                   # transcript of the user turn, when already known
    response_id: str = ""                 # the reply this call belongs to (stale_results bookkeeping)
    history: list[dict[str, Any]] = field(default_factory=list)   # typed items before this turn (reason: think)
    turn_text: str = ""                   # this turn's own words (reason: the question = unanswered words + these)
    no_dedupe: bool = False               # controller.repair: a re-issued lookup is never answered by web_search.dedupe_s
    reply_text: str = ""                  # what the reply already said to the user in the round this call came with


RunFn = Callable[[dict[str, Any], ToolContext], Awaitable["ToolResult | Receipt"]]


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    mode: Mode
    run: RunFn
    budget_s: float | None = None         # its own time limit instead of controller.harness.sync_budget_s (think)
    side_effect: SideEffect | None = None # declarative side-effect class (pure | read_only | write; None -> write)

    def __post_init__(self) -> None:
        if self.side_effect is not None and self.side_effect not in ("pure", "read_only", "write"):
            raise ValueError(f"Tool {self.name}: side_effect must be pure, read_only, write or None, got {self.side_effect!r}")

    @property
    def schema(self) -> dict[str, Any]:
        """OpenAI ``tools`` entry."""
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}


_JSON_TYPES: dict[str, tuple[type, ...]] = {"string": (str,), "integer": (int,), "number": (int, float),
                                            "boolean": (bool,), "object": (dict,), "array": (list,)}


def check_arguments(params: dict[str, Any], args: Any) -> str | None:
    """Small JSON-schema subset (object, required, property type, enum, minLength). Returns an error or None."""
    if not isinstance(args, dict):
        return "arguments must be a JSON object"
    props = params.get("properties") or {}
    for req in params.get("required") or []:
        if req not in args or args[req] is None:
            return f"missing required argument {req!r}"
    for k, v in args.items():
        spec = props.get(k)
        if spec is None:
            if params.get("additionalProperties") is False:
                return f"unknown argument {k!r}"
            continue
        if v is None:
            continue
        typ = spec.get("type")
        if typ in _JSON_TYPES:
            ok = isinstance(v, _JSON_TYPES[typ]) and not (typ in ("integer", "number") and isinstance(v, bool))
            if not ok:
                return f"argument {k!r} must be {typ}"
        if "enum" in spec and v not in spec["enum"]:
            return f"argument {k!r} must be one of {spec['enum']}"
        if typ == "string" and spec.get("minLength") and len(v.strip()) < spec["minLength"]:
            return f"argument {k!r} must not be empty"
    return None


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None, check: bool = True):
        self._tools: dict[str, Tool] = {}
        # check=False (benchmark/external client tools): pass arguments verbatim to the external environment
        self.check = check
        for t in tools or []:
            self.register(t)

    def register(self, tool: Tool) -> None:
        if tool.mode not in ("sync", "async"):
            raise ValueError(f"tool {tool.name}: mode must be sync or async, got {tool.mode!r}")
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} registered twice")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema for t in self._tools.values()]

    async def call(self, name: str, arguments: Any, ctx: ToolContext, budget_s: float | None = None
) -> tuple[Tool | None, ToolResult | Receipt]:
        """Run one call and never raise. ``arguments`` may be a dict or a JSON string. A sync tool is cut off
        after ``budget_s``; an async tool must hand back its receipt within the same budget."""
        tool = self._tools.get(name or "")
        if tool is None:
            return None, ToolResult("error", error=f"unknown tool {name!r}; available: {', '.join(self._tools)}")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except ValueError:
                return tool, ToolResult("error", error="arguments are not valid JSON")
        if arguments is None:
            arguments = {}
        err = check_arguments(tool.parameters, arguments) if self.check else None
        if err:
            return tool, ToolResult("error", error=err)
        try:
            coro = tool.run(arguments, ctx)
            out = await (asyncio.wait_for(coro, budget_s) if budget_s else coro)
        except asyncio.TimeoutError:
            return tool, ToolResult("timeout", error=f"no result within {budget_s:.1f} s")
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - a tool error is a result, not a crash
            return tool, ToolResult("error", error=f"{type(e).__name__}: {e}"[:300])
        if not isinstance(out, (ToolResult, Receipt)):
            return tool, ToolResult("error", error=f"tool returned {type(out).__name__}")
        return tool, out
