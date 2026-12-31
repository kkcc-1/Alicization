"""What the model may ask for, and how its answer becomes one decision.

The model is given five functions: ``click``, ``type_text`` and ``wait`` act on the screen; ``done`` and ``fail``
end the turn. One model step yields exactly one decision: the first tool call. Further calls in the same answer are
dropped (and counted, so the loop can say so). An answer that cannot be carried out as it stands (no call, an
unknown function, arguments that are not an object, no target or two targets, an element that is not on the list,
a point outside the screenshot, a wait or click count out of range, a text that is empty, too long or holds control
characters other than line breaks) is an *invalid* decision: it is never executed and never repaired by guessing.

A target is either ``element``, a short index (``e1``, ``e2``, ...) into the list of controls shown with the
screenshot, or ``x``/``y``. Two coordinate conventions exist because models differ in which one they are good at:
``norm1000`` (x is the fraction of the width times 1000, y likewise) and ``pixel`` (pixels of the screenshot).
Either way a decision carries pixels of the frame it was made on.
"""

from __future__ import annotations

import json
import math
import unicodedata
from dataclasses import dataclass
from typing import Any

from alicization.harness.cua.types import Action, Element, Observation

COORDS = ("norm1000", "pixel")
MAX_WAIT_S = 5.0
NOTE_CHARS = 120
TEXT_CHARS = 10_000    # the longest text one step may type: longer answers are a model gone wrong, not a message
PROGRESS_CHARS = 200
NAME_CHARS = 60


# ------------------------------------------------------------------ where an action lands
def find_element(elements: tuple[Element, ...], ref: str | None) -> Element | None:
    return next((e for e in elements if e.ref == ref), None) if ref else None


def action_point(action: Action, elements: tuple[Element, ...]) -> tuple[float, float] | None:
    """Its own point, or the centre of the element it names (None when that is unknown)."""
    if action.point is not None:
        return action.point
    el = find_element(elements, action.element)
    return el.rect.center if el is not None and el.rect is not None else None


def elements_at(point: tuple[float, float] | None, elements: tuple[Element, ...],
                usable_only: bool = True) -> list[Element]:
    """The elements whose box contains the point, smallest first; the enabled ones unless told otherwise."""
    if point is None:
        return []
    hit = [e for e in elements if (e.enabled or not usable_only) and e.rect is not None and e.rect.contains(*point)]
    return sorted(hit, key=lambda e: e.rect.area)


def led_by(named: Element | None, under: list[Element]) -> list[Element]:
    """``under`` with the element an action names in front, listed once."""
    return ([named] if named is not None else []) + [e for e in under if e is not named]


# ------------------------------------------------------------------ the element list shown to the model
def index_elements(obs: Observation, limit: int) -> dict[str, Element]:
    """``e1``, ``e2``, ... for the first ``limit`` elements, in the order the machine reported them."""
    return {f"e{i}": el for i, el in enumerate(obs.elements[:max(0, limit)], 1)}


def _given(args: dict[str, Any], key: str, default: Any) -> Any:
    """An optional argument: left out and sent as null both mean ``default`` (some endpoints send every key)."""
    value = args.get(key)
    return default if value is None else value


def sendable(text: str) -> str:
    """``text`` fit to be passed on: half of a surrogate pair, which JSON can carry and UTF-8 cannot, becomes "?"."""
    return text.encode("utf-8", "replace").decode("utf-8")


def one_line(text: Any, limit: int) -> str:
    """``text`` on one line, cut to ``limit`` and fit to be passed on."""
    return sendable(" ".join(str(text).split())[:limit])


def to_model_coords(x: float, y: float, obs: Observation, coords: str) -> tuple[int, int]:
    if coords == "pixel":
        return round(x), round(y)
    return round(x / obs.width * 1000), round(y / obs.height * 1000)


def describe_elements(index: dict[str, Element], obs: Observation, coords: str) -> str:
    """One line per element: index, role, name, where its centre is (in the model's convention). A value a
    control holds is never listed."""
    lines = []
    for key, el in index.items():
        line = f'{key} {one_line(el.role, 30) or "element"} "{one_line(el.name, NAME_CHARS)}"'
        if el.rect is not None:
            line += " at ({}, {})".format(*to_model_coords(*el.rect.center, obs, coords))
        if el.secure:
            line += " [secure]"
        if not el.enabled:
            line += " [disabled]"
        lines.append(line)
    return "\n".join(lines)


# ------------------------------------------------------------------ the functions offered to the model
def tool_specs(coords: str) -> list[dict[str, Any]]:
    if coords == "pixel":
        x_doc, y_doc = ("pixel column in the screenshot, counted from its left edge",
                        "pixel row in the screenshot, counted from its top edge")
    else:
        x_doc, y_doc = ("horizontal position from 0 to 1000: the fraction of the screenshot width times 1000 "
                        "(0 is the left edge)",
                        "vertical position from 0 to 1000: the fraction of the screenshot height times 1000 "
                        "(0 is the top edge)")
    target = {
        "element": {"type": "string", "description": "index of the target in the element list, e.g. e7"},
        "x": {"type": "number", "description": x_doc},
        "y": {"type": "number", "description": y_doc},
    }
    common = {
        "note": {"type": "string", "description": "a few words saying what this step does"},
        "progress": {"type": "string",
                     "description": "one short sentence for the user, only when a sub-goal has just been finished"},
        "risk": {"type": "string", "enum": ["normal", "commit"],
                 "description": "commit when the action sends, pays, deletes, installs, submits or cannot be "
                                "undone"},
    }

    def fn(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
        return {"type": "function", "function": {
            "name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required}}}

    return [
        fn("click", "Click a target on the screen: give either element or x and y.",
           {**target, "button": {"type": "string", "enum": ["left", "right"]},
            "count": {"type": "integer", "enum": [1, 2], "description": "2 for a double click"}, **common},
           ["note"]),
        fn("type_text", "Type text into a target: give either element or x and y for the field to type into.",
           {"text": {"type": "string"}, **target,
            "submit": {"type": "boolean", "description": "press Enter after typing"}, **common},
           ["text", "note"]),
        fn("wait", "Wait for the screen to change.",
           {"seconds": {"type": "number", "minimum": 0, "maximum": MAX_WAIT_S},
            "note": common["note"]}, ["seconds", "note"]),
        fn("done", "The task is finished.",
           {"summary": {"type": "string", "description": "one sentence on what was done, in the user's language"}},
           ["summary"]),
        fn("fail", "The task cannot be done.",
           {"reason": {"type": "string"}}, ["reason"]),
    ]


# ------------------------------------------------------------------ one answer -> one decision
@dataclass(frozen=True)
class Decision:
    """``kind``: ``action`` (carry out ``action``), ``done`` / ``fail`` (``text`` is the summary / reason) or
    ``invalid`` (``text`` says what was wrong). ``dropped``: how many further tool calls the answer held."""

    kind: str
    action: Action | None = None
    note: str = ""
    progress: str | None = None
    risk: str = "normal"
    text: str = ""
    dropped: int = 0


def number(value: Any) -> float | None:
    """A finite number as a float, or None: also for what JSON allows and nothing can be done with (an integer
    of hundreds of digits, infinity, NaN)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        result = float(value)
    except OverflowError:
        return None
    return result if math.isfinite(result) else None


def _target(args: dict[str, Any], obs: Observation, index: dict[str, Element],
            coords: str) -> tuple[str | None, tuple[float, float] | None, Element | None, str | None]:
    """(element ref, point, the named element, what is wrong)."""
    has_el = args.get("element") not in (None, "")
    has_xy = args.get("x") is not None or args.get("y") is not None
    if has_el and has_xy:
        return None, None, None, "give either element or x and y, not both"
    if has_el:
        el = index.get(str(args["element"]).strip())
        if el is None:
            return None, None, None, f"unknown element {str(args['element'])[:20]!r}"
        return el.ref, None, el, None
    if not has_xy:
        return None, None, None, "no target: give element or x and y"
    x, y = number(args.get("x")), number(args.get("y"))
    if x is None or y is None:
        return None, None, None, "x and y must both be numbers"
    if coords == "pixel":
        if not (0 <= x < obs.width and 0 <= y < obs.height):
            return None, None, None, "the point is outside the screenshot"
        return None, (x, y), None, None
    if not (0 <= x <= 1000 and 0 <= y <= 1000):
        return None, None, None, "x and y must be between 0 and 1000"
    px, py = min(x / 1000 * obs.width, obs.width - 1), min(y / 1000 * obs.height, obs.height - 1)
    return None, (px, py), None, None


def element_label(el: Element) -> str:
    """Its name in quotes, or its role when it has no name."""
    name = one_line(el.name, NAME_CHARS)
    return f'"{name}"' if name else (one_line(el.role, 30) or "element")


def target_label(el: Element | None, point: tuple[float, float] | None) -> str:
    if el is not None:
        return element_label(el)
    return "at ({:.0f}, {:.0f})".format(*point) if point is not None else "the screen"


def parse_decision(tool_calls: list[Any], obs: Observation, index: dict[str, Element], coords: str) -> Decision:
    """The first tool call of a model answer as a decision (see the module docstring)."""
    calls = [c for c in (tool_calls or []) if isinstance(c, dict)]
    if not calls:
        return Decision("invalid", text="no tool call in the answer")
    dropped = len(calls) - 1

    def invalid(why: str) -> Decision:
        return Decision("invalid", text=why, dropped=dropped)

    fn = calls[0].get("function") if isinstance(calls[0].get("function"), dict) else {}
    name = fn.get("name")
    raw = fn.get("arguments")
    try:
        args = json.loads(raw) if isinstance(raw, str) else raw
    except (ValueError, RecursionError):             # not JSON, or brackets nested thousands deep
        args = None
    if not isinstance(args, dict):
        return invalid("the tool arguments are not a JSON object")

    if name == "done":
        return Decision("done", text=one_line(args.get("summary") or "", 400), dropped=dropped)
    if name == "fail":
        return Decision("fail", text=one_line(args.get("reason") or "", 300) or "the model gave no reason",
                        dropped=dropped)
    if name == "wait":
        seconds = number(args.get("seconds"))
        if seconds is None or not (0 <= seconds <= MAX_WAIT_S):
            return invalid(f"seconds must be between 0 and {MAX_WAIT_S:g}")
        return Decision("action", Action("wait", seconds=seconds),
                        note=one_line(args.get("note") or "", NOTE_CHARS) or "wait", dropped=dropped)
    if name not in ("click", "type_text"):
        return invalid(f"unknown tool {str(name)[:30]!r}")

    ref, point, el, wrong = _target(args, obs, index, coords)
    if wrong:
        return invalid(wrong)
    if name == "click":
        button, count = _given(args, "button", "left"), _given(args, "count", 1)
        if button not in ("left", "right"):
            return invalid("button must be left or right")
        if number(count) not in (1.0, 2.0):
            return invalid("count must be 1 or 2")
        action = Action("click", element=ref, point=point, button=button, count=int(count))
        default_note = f"click {target_label(el, point)}"
    else:
        text, submit = args.get("text"), _given(args, "submit", False)
        if not isinstance(text, str) or not text:
            return invalid("text must be a non-empty string")
        if len(text) > TEXT_CHARS:
            return invalid(f"text is longer than {TEXT_CHARS} characters")
        if sendable(text) != text:
            return invalid("text holds characters that cannot be typed")
        if any(unicodedata.category(c) == "Cc" and c not in "\n\r" for c in text):
            # a tab moves on to the next field, where the rest would be typed unseen by the gate; Escape closes
            return invalid("text holds a tab or another control character; type plain text into one field")
        if not isinstance(submit, bool):
            return invalid("submit must be true or false")
        action = Action("type", element=ref, point=point, text=text, submit=submit)
        default_note = f"type into {target_label(el, point)}"
    risk = args.get("risk")
    return Decision(
        "action", action,
        note=one_line(args.get("note") or "", NOTE_CHARS) or default_note,
        progress=one_line(args.get("progress") or "", PROGRESS_CHARS) or None,
        # a declaration can only tighten: anything other than "normal" counts as "commit"
        risk="normal" if risk in (None, "", "normal") else "commit",
        dropped=dropped)


__all__ = ["COORDS", "Decision", "MAX_WAIT_S", "action_point", "describe_elements", "element_label", "elements_at",
           "find_element", "index_elements", "led_by", "number", "one_line", "parse_decision", "sendable",
           "target_label", "to_model_coords", "tool_specs"]
