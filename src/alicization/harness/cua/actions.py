"""What the model may ask for, and how its answer becomes one decision.

The model is given ``done`` and ``fail``, which end the turn, and one function for each kind of action the machine
can carry out (``FUNCTIONS``): ``click``, ``type_text`` and ``wait`` on every machine; ``scroll``, ``press_key`` and
``drag`` on a machine that says it has them. A function that is not offered does not exist: an answer that calls it
names an unknown tool.

One model step yields exactly one decision: the first tool call. Further calls in the same answer are dropped (and
counted, so the loop can say so). An answer that cannot be carried out as it stands (no call, an unknown function,
arguments that are not an object, no target or two targets, an element that is not on the list, a point outside the
screenshot, a wait or click count out of range, a text that is empty, too long or holds control characters other
than line breaks, an argument that is given twice) is an *invalid* decision: it is never executed and never
repaired by guessing.

A target is either ``element``, a short index (``e1``, ``e2``, ...) into the list of controls shown with the
screenshot, or ``x``/``y``. Two coordinate conventions exist because models differ in which one they are good at:
``norm1000`` (x is the fraction of the width times 1000, y likewise) and ``pixel`` (pixels of the screenshot).
Either way a decision carries pixels of the frame it was made on.

The three newer functions are stricter than the older three in one way: an argument whose name is not theirs makes
the decision invalid (``modifier`` for ``modifiers`` must not turn Cmd+S into the letter S). Beyond that:

* ``scroll`` has a target, a direction, an amount of 1 to 10 (3 when left out) and a unit, lines or pages.
* ``press_key`` has a key from the list in ``keys.py`` and modifiers out of Cmd, Alt and Shift, and no target: the
  key goes to whatever has the keyboard focus. A letter without Cmd, and the space bar, would type a character;
  that is what ``type_text`` is for, and here it is invalid. Whether a well-formed combination is pressed at all
  is the gate's question (``risk.py``), not this module's.
* ``drag`` has two ends, each given like a target (the second as ``to_element`` or ``to_x``/``to_y``). An end
  given as an element needs a box whose centre is in the screenshot, because a drag is carried out between two
  points. The two points must be at least a pixel apart.

A machine that knows the windows of its app has two more (``WINDOW_KINDS``), as strict about their arguments:

* ``switch_window`` names one of the windows the frame lists (``w1``, ``w2``, ...) other than the one it shows.
  It has no ``risk`` and no ``expect_done``: looking at a window risks nothing and finishes nothing.
* ``choose_menu`` has a ``path`` of 2 to 8 labels, the menu's title first and the command last. The first label
  has to be one title of the frame's menu bar, found the way the driver finds a title (``pick_title``); a frame
  without a menu bar has no menu command. It has no ``risk``: the gate asks about every menu command.

Which functions are offered follows the machine's kinds and is the same for a whole run; what a frame lacks (a
second window, a menu bar) makes the call an invalid decision, not a function that comes and goes.

Where the loop asks for it (``expect``), every function that acts except ``wait`` also takes ``expect_done``:
one sentence with which the model says that this action finishes the task. It is a claim like the summary of
``done`` and is kept as ``Decision.expect``; a value that is not a sentence is left aside, the action stands.
Where the loop does not ask for it, the argument does not exist: the older functions ignore it like any name
they do not know, the newer three refuse it.
"""

from __future__ import annotations

import json
import math
import unicodedata
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any

from alicization.harness.cua.keys import KEYS, MODIFIERS, SAME_KEY, ordered, spoken, types_a_character
from alicization.harness.cua.types import (ALL_KINDS, BASE_KINDS, MAX_MENU_PATH, MAX_MENUS, MAX_SCROLL, MAX_WINDOWS,
                                           MENU_LABEL_CHARS, SCROLL_DIRECTIONS, SCROLL_UNITS, Action, Element,
                                           Observation, Window)

COORDS = ("norm1000", "pixel")
FUNCTIONS = {"click": "click", "type_text": "type", "wait": "wait",        # the model's function -> the kind of
             "scroll": "scroll", "press_key": "key", "drag": "drag",       # action it asks for
             "switch_window": "window", "choose_menu": "menu"}
ENDING = ("done", "fail")                                                  # always offered
DEFAULT_SCROLL = 3
_SAID = ("note", "progress", "risk")
_ARGUMENTS = {                               # every argument name of the functions that refuse unknown ones
    "scroll": {"element", "x", "y", "direction", "amount", "by", *_SAID},
    "press_key": {"key", "modifiers", *_SAID},
    "drag": {"element", "x", "y", "to_element", "to_x", "to_y", *_SAID},
    "switch_window": {"window", "note"},
    "choose_menu": {"path", "note", "progress"},
}
_NEVER_EXPECTS = ("switch_window",)           # (looking at a window finishes nothing)
MAX_WAIT_S = 5.0
NOTE_CHARS = 120
EXPECT = "expect_done"
EXPECT_CHARS = 300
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


def drop_point(action: Action, elements: tuple[Element, ...]) -> tuple[float, float] | None:
    """Where a drag ends: its own point, or the centre of the element it names (None when that is unknown)."""
    if action.to_point is not None:
        return action.to_point
    el = find_element(elements, action.to_element)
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


def visible(label: str) -> bool:
    """Whether a label holds a character a person can see: blanks and marks without a width alone name nothing."""
    return any(not c.isspace() and unicodedata.category(c) not in ("Cc", "Cf", "Cs") for c in label)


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


# ------------------------------------------------------------------ windows and the menu bar
def index_windows(obs: Observation) -> dict[str, Window]:
    """``w1``, ``w2``, ... for the windows a frame lists, in the machine's order: at most ``MAX_WINDOWS`` of them,
    the one the frame shows always among them."""
    kept = list(obs.windows[:MAX_WINDOWS])
    if obs.window is not None and all(w.ref != obs.window for w in kept):
        shown = next((w for w in obs.windows if w.ref == obs.window), None)
        if shown is not None:
            kept[-1:] = [shown]
    return {f"w{i}": w for i, w in enumerate(kept, 1)}


def windows_left_out(obs: Observation) -> int:
    """How many windows of the app a model is not shown: those beyond the bound and those the machine left out."""
    return max(0, len(obs.windows) - MAX_WINDOWS) + max(0, obs.more_windows)


def shown_window(obs: Observation) -> Window | None:
    return next((w for w in obs.windows if w.ref == obs.window), None) if obs.window is not None else None


def window_label(window: Window) -> str:
    """A window in a few words: ``the window "Inbox"``, or ``a window without a title``."""
    title = one_line(window.title, NAME_CHARS)
    return f'the window "{title}"' if title else "a window without a title"


def _nth(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def describe_windows(index: dict[str, Window], obs: Observation, seen: Collection[str] | None = None) -> str:
    """One line per window: index, kind, title, which one the screenshot shows. Windows that read the same (their
    titles as they are shown, which may be cut) are told apart by their place among those. A window other than
    the one shown is marked as new when the machine says so, or when it is not among ``seen``: the refs of the
    windows the model was shown at its last decision."""
    titles = [one_line(w.title, NAME_CHARS) for w in index.values()]
    alike, met = Counter(titles), Counter()
    lines = []
    for (key, window), title in zip(index.items(), titles, strict=True):
        met[title] += 1
        line = f'{key} {window.kind} "{title}"'
        if alike[title] > 1:
            line += f" (the {_nth(met[title])} of {alike[title]} with that title)"
        if window.ref == obs.window:
            line += " [shown in the screenshot]"
        elif window.new or (seen is not None and window.ref not in seen):
            line += " [new]"
        lines.append(line)
    return "\n".join(lines)


def menu_titles(obs: Observation) -> list[str]:
    """The titles of a frame's menu bar as a model is shown them: at most ``MAX_MENUS``, each on one line."""
    return [one_line(title, MENU_LABEL_CHARS) for title in obs.menus[:MAX_MENUS]]


def describe_frame(obs: Observation, was: Window | None = None, seen: Collection[str] | None = None) -> str:
    """What a frame says about windows and the menu bar, as lines for a model; nothing for a frame that says
    nothing. ``was``: the window of the frame the model last decided on, to say that it is another one now.
    ``seen``: the refs of the windows that frame listed, to say which are new."""
    lines = []
    index = index_windows(obs)
    if index:
        lines += ["Windows of the app:", describe_windows(index, obs, seen)]
        left_out = windows_left_out(obs)
        if left_out:
            lines.append(f"({left_out} more windows are not listed)")
        now = shown_window(obs)
        if was is not None and now is not None and was.ref != now.ref:
            lines.append(f"The window shown has changed: it was {window_label(was)}, it is now {window_label(now)}"
                         + (" (a dialog)." if now.kind == "dialog" else "."))
    titles = menu_titles(obs)
    if titles:
        lines.append("Menu bar: " + ", ".join(f'"{title}"' for title in titles))
    return "\n".join(lines) + "\n" if lines else ""


def title_key(title: str) -> str:
    """A menu title as titles are compared: trimmed, three periods read as an ellipsis."""
    return title.strip().replace("...", "\u2026")


def pick_title(titles: Sequence[str], label: str) -> int | None:
    """Which of ``titles`` the label names, the way the driver finds a title: exactly, and only when none is,
    without regard to case. None when none does, or more than one: a looser guess would be another command."""
    wanted = title_key(label)
    for same in (lambda title: title_key(title) == wanted,
                 lambda title: title_key(title).lower() == wanted.lower()):
        hits = [i for i, title in enumerate(titles) if same(title)]
        if hits:
            return hits[0] if len(hits) == 1 else None
    return None


def path_key(path: Sequence[str]) -> tuple[str, ...]:
    """A menu path as two paths are told apart: each label as titles are compared, without regard to case."""
    return tuple(title_key(label).lower() for label in path)


def path_words(path: Sequence[str]) -> str:
    """A menu path as a person reads it: ``File > Export as PDF…``."""
    return " > ".join(one_line(label, MENU_LABEL_CHARS) for label in path)


MISS_TITLES = 20       # titles named to a model after a label that is not there
MISS_TITLE_CHARS = 60  # a longer title is left out, not cut: half a title names nothing
MISS_CHARS = 760       # ... and so is a title the sentence has no room for: all of it fits what a loop keeps


def not_there(label: str, under: Sequence[str], titles: Sequence[str] = (), more: int = 0) -> str:
    """What a machine says of a menu label that is not there: where it was looked for and, as far as the machine
    knows, what is there. Titles are the app's own words, like the names of elements; one that is long, holds a
    double quote or is not printable on one line is left out, and so are those past the twentieth or past the
    length of the sentence. How many were not named is said as a number (``more``: those the machine knows of
    and was not given the titles of)."""
    where = 'under "' + path_words(under) + '"' if under else "in the menu bar"
    said = f'"{one_line(label, MENU_LABEL_CHARS)}" is not {where}'
    there = [title for title in (title.strip() for title in titles) if title]
    fit = [title for title in there
           if len(title) <= MISS_TITLE_CHARS and '"' not in title and title.isprintable()]
    named: list[str] = []
    room = MISS_CHARS - len(said) - len(". There: ") - len(" and 1000000 more")
    for title in fit[:MISS_TITLES]:
        room -= len(title) + (4 if named else 2)                   # its quotes, and the comma before it
        if room < 0:
            break
        named.append(f'"{title}"')
    if not named:
        return said
    rest = len(there) - len(named) + min(max(0, more), 999_999)
    return said + ". There: " + ", ".join(named) + (f" and {rest} more" if rest else "")


def _menu_path(args: dict[str, Any], obs: Observation) -> tuple[Action | None, str]:
    """(the menu command asked for, or None; what is wrong with it)."""
    titles = obs.menus
    if not titles:
        return None, "this window has no menu bar" + (": look at a window that has one" if len(obs.windows) > 1 else "")
    path = args.get("path")
    if (not isinstance(path, list) or not (2 <= len(path) <= MAX_MENU_PATH)
            or any(not isinstance(label, str) for label in path)):
        return None, f"path must be a list of 2 to {MAX_MENU_PATH} labels: the menu's title first, the command last"
    one_line_each = f"every label of the path must be 1 to {MENU_LABEL_CHARS} characters on one line"
    if any(unicodedata.category(c) in ("Cc", "Zl", "Zp") for label in path for c in label):
        return None, one_line_each                   # (as it was written: a line break at the end is one too)
    labels = [label.strip() for label in path]
    if any(not visible(label) or len(label) > MENU_LABEL_CHARS or sendable(label) != label for label in labels):
        return None, one_line_each
    # One title of the whole bar, and one of those that are shown: a title that is there twice is no answer,
    # wherever the second one stands.
    at = pick_title(titles, labels[0])
    if at is None or at >= MAX_MENUS:
        there = ", ".join(f'"{title}"' for title in menu_titles(obs))
        return None, f"the menu bar has no one menu called {labels[0][:30]!r}; it has: {there}"
    return Action("menu", path=(titles[at], *labels[1:])), ""


# ------------------------------------------------------------------ the functions offered to the model
def offered(kinds: Collection[str] = BASE_KINDS) -> list[str]:
    """The names of the functions a machine with these kinds of action is given, in the order they are listed."""
    by_kind = {kind: name for name, kind in FUNCTIONS.items()}
    return [by_kind[kind] for kind in ALL_KINDS if kind in kinds] + list(ENDING)


def tool_specs(coords: str, kinds: Collection[str] = BASE_KINDS, expect: bool = False) -> list[dict[str, Any]]:
    """The functions for a machine with these kinds of action. ``expect``: those that act also take
    ``expect_done``."""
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
    if expect:
        common[EXPECT] = {"type": "string",
                          "description": "only on the action that finishes the task: one sentence, in the user's "
                                         "language, on what will have been done once this action has taken effect"}

    end = {
        "to_element": {"type": "string", "description": "index of the place to drop at in the element list"},
        "to_x": {"type": "number", "description": x_doc},
        "to_y": {"type": "number", "description": y_doc},
    }

    def fn(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
        return {"type": "function", "function": {
            "name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required}}}

    specs = {
        "click": fn(
            "click", "Click a target on the screen: give either element or x and y.",
            {**target, "button": {"type": "string", "enum": ["left", "right"]},
             "count": {"type": "integer", "enum": [1, 2], "description": "2 for a double click"}, **common},
            ["note"]),
        "type_text": fn(
            "type_text", "Type text into a target: give either element or x and y for the field to type into.",
            {"text": {"type": "string"}, **target,
             "submit": {"type": "boolean", "description": "press Enter after typing"}, **common},
            ["text", "note"]),
        "wait": fn(
            "wait", "Wait for the screen to change.",
            {"seconds": {"type": "number", "minimum": 0, "maximum": MAX_WAIT_S},
             "note": common["note"]}, ["seconds", "note"]),
        "scroll": fn(
            "scroll", "Turn the scroll wheel over a target, to bring more of a list or a page into view: give "
                      "either element or x and y for the place the pointer is over.",
            {**target,
             "direction": {"type": "string", "enum": list(SCROLL_DIRECTIONS),
                           "description": "down shows what is further down, up what is further up"},
             "amount": {"type": "integer", "minimum": 1, "maximum": MAX_SCROLL,
                        "description": f"how many lines or pages; {DEFAULT_SCROLL} when left out"},
             "by": {"type": "string", "enum": list(SCROLL_UNITS), "description": "line when left out"},
             **common},
            ["direction", "note"]),
        "press_key": fn(
            "press_key", "Press one key, alone or with modifiers held. It has no target: the key goes to "
                         "whatever has the keyboard focus in the window. Only some combinations are pressed at "
                         "all. Text is typed with type_text, never with this.",
            {"key": {"type": "string", "enum": list(KEYS)},
             "modifiers": {"type": "array", "items": {"type": "string", "enum": list(MODIFIERS)},
                           "description": "the modifiers held, each at most once; none when left out"},
             **common},
            ["key", "note"]),
        "drag": fn(
            "drag", "Press the mouse button on one place, move to another and let go: give element or x and y "
                    "for the start, and to_element or to_x and to_y for the place to drop at.",
            {**target, **end, **common},
            ["note"]),
        "switch_window": fn(
            "switch_window", "Look at another window of the app: give its index in the list of windows. Nothing "
                             "moves on the desktop; the next screenshot is of that window.",
            {"window": {"type": "string", "description": "index of the window in the list of windows, e.g. w2"},
             "note": common["note"]},
            ["window", "note"]),
        "choose_menu": fn(
            "choose_menu", "Choose a command of the menu bar: give the labels from the menu's title down to the "
                           "command. The user is asked before it is carried out. If a label is not there, the "
                           "answer says what is there.",
            {"path": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": MAX_MENU_PATH,
                      "description": 'the labels in order, e.g. ["File", "Export as PDF\u2026"]'},
             **{name: spec for name, spec in common.items() if name != "risk"}},
            ["path", "note"]),
        "done": fn(
            "done", "The task is finished.",
            {"summary": {"type": "string",
                         "description": "one sentence on what was done, in the user's language"}},
            ["summary"]),
        "fail": fn(
            "fail", "The task cannot be done.",
            {"reason": {"type": "string"}}, ["reason"]),
    }
    return [specs[name] for name in offered(kinds)]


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
    expect: str | None = None            # the model's word that this action finishes the task (see ``EXPECT``)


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


def _target(args: dict[str, Any], obs: Observation, index: dict[str, Element], coords: str,
            to: str = "") -> tuple[str | None, tuple[float, float] | None, Element | None, str | None]:
    """(element ref, point, the named element, what is wrong). ``to="to_"`` reads the place a drag ends at."""
    element, kx, ky = f"{to}element", f"{to}x", f"{to}y"
    has_el = args.get(element) not in (None, "")
    has_xy = args.get(kx) is not None or args.get(ky) is not None
    if has_el and has_xy:
        return None, None, None, f"give either {element} or {kx} and {ky}, not both"
    if has_el:
        el = index.get(str(args[element]).strip())
        if el is None:
            return None, None, None, f"unknown element {str(args[element])[:20]!r}"
        return el.ref, None, el, None
    if not has_xy:
        return None, None, None, ("no place to drop at" if to else "no target") + f": give {element} or {kx} and {ky}"
    x, y = number(args.get(kx)), number(args.get(ky))
    if x is None or y is None:
        return None, None, None, f"{kx} and {ky} must both be numbers"
    if coords == "pixel":
        if not (0 <= x < obs.width and 0 <= y < obs.height):
            return None, None, None, "the point is outside the screenshot"
        return None, (x, y), None, None
    if not (0 <= x <= 1000 and 0 <= y <= 1000):
        return None, None, None, f"{kx} and {ky} must be between 0 and 1000"
    px, py = min(x / 1000 * obs.width, obs.width - 1), min(y / 1000 * obs.height, obs.height - 1)
    return None, (px, py), None, None


def _drag_point(el: Element | None, point: tuple[float, float] | None,
                obs: Observation) -> tuple[float, float] | None:
    """Where an end of a drag is: its point, or the centre of its element's box when that lies in the
    screenshot; None for an element a drag cannot start or end at."""
    if el is None:
        return point
    if el.rect is None or el.rect.area <= 0:
        return None
    x, y = el.rect.center
    return (x, y) if 0 <= x < obs.width and 0 <= y < obs.height else None


def element_label(el: Element) -> str:
    """Its name in quotes, or its role when it has no name."""
    name = one_line(el.name, NAME_CHARS)
    return f'"{name}"' if name else (one_line(el.role, 30) or "element")


def target_label(el: Element | None, point: tuple[float, float] | None) -> str:
    if el is not None:
        return element_label(el)
    return "at ({:.0f}, {:.0f})".format(*point) if point is not None else "the screen"


def _key(args: dict[str, Any]) -> tuple[Action | None, str]:
    """(the key press asked for, or None; what is wrong with it)."""
    key, held = args.get("key"), ordered(_given(args, "modifiers", []))
    key = SAME_KEY.get(key, key) if isinstance(key, str) else key
    if held is None:
        return None, "modifiers must be a list of " + ", ".join(MODIFIERS) + ", each at most once"
    if key == "space" or (isinstance(key, str) and key in KEYS and types_a_character(key, held)):
        return None, "that would type a character: use type_text to enter text"
    if not isinstance(key, str) or key not in KEYS:
        return None, "key must be one of the listed names or one letter a to z; modifiers go in modifiers"
    return Action("key", key=key, modifiers=held), ""


class _Twice(ValueError):
    """An object of the arguments names something twice."""


def _once_each(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """The pairs of a JSON object as a dict. A name that comes twice is two answers to one question: taking the
    last would be choosing for the model (and would let ``"modifiers": ["ctrl"], "modifiers": []`` through)."""
    found = dict(pairs)
    if len(found) != len(pairs):
        raise _Twice
    return found


def place_label(el: Element | None, point: tuple[float, float] | None) -> str:
    """An end of a drag in a few words: the element's label, or the point as ``(x, y)``."""
    if el is not None:
        return element_label(el)
    return "({:.0f}, {:.0f})".format(*point) if point is not None else "the screen"


def parse_decision(tool_calls: list[Any], obs: Observation, index: dict[str, Element], coords: str,
                   kinds: Collection[str] = BASE_KINDS, expect: bool = False) -> Decision:
    """The first tool call of a model answer as a decision (see the module docstring). ``kinds``: the kinds of
    action the machine can carry out. ``expect``: whether ``expect_done`` was offered."""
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
        args = json.loads(raw, object_pairs_hook=_once_each) if isinstance(raw, str) else raw
    except _Twice:
        return invalid("an argument is given twice: say each thing once")
    except (ValueError, RecursionError):             # not JSON, or brackets nested thousands deep
        args = None
    if not isinstance(args, dict):
        return invalid("the tool arguments are not a JSON object")

    def said(action: Action, default_note: str) -> Decision:
        risk = args.get("risk")
        expected = args.get(EXPECT) if expect else None
        return Decision(
            "action", action,
            note=one_line(args.get("note") or "", NOTE_CHARS) or default_note,
            progress=one_line(args.get("progress") or "", PROGRESS_CHARS) or None,
            # a declaration can only tighten: anything other than "normal" counts as "commit"
            risk="normal" if risk in (None, "", "normal") else "commit",
            dropped=dropped,
            expect=(one_line(expected, EXPECT_CHARS) or None) if isinstance(expected, str) else None)

    if name not in ENDING and (not isinstance(name, str) or FUNCTIONS.get(name) not in kinds):
        return invalid(f"unknown tool {str(name)[:30]!r}")      # also one this machine is not offered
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
    expects = {EXPECT} if expect and name not in _NEVER_EXPECTS else set()
    if name in _ARGUMENTS and (extra := sorted(set(args) - _ARGUMENTS[name] - expects)):
        if name == "press_key" and extra[0] in ("element", "x", "y"):
            return invalid("press_key has no target: the key goes to whatever has the keyboard focus")
        return invalid(f"unknown argument {extra[0][:30]!r} for {name}")
    if name == "switch_window":
        listed, key = index_windows(obs), args.get("window")
        chosen = listed.get(key.strip()) if isinstance(key, str) else None
        if chosen is None:
            return invalid("window must be one of the listed windows, e.g. w2" if len(listed) > 1
                           else "this screen lists no other window to look at")
        if chosen.ref == obs.window:
            return invalid("that window is the one the screenshot shows")
        return Decision("action", Action("window", window=chosen.ref),
                        note=one_line(args.get("note") or "", NOTE_CHARS) or f"look at {window_label(chosen)}",
                        dropped=dropped)
    if name == "choose_menu":
        action, wrong = _menu_path(args, obs)
        if action is None:
            return invalid(wrong)
        return said(action, f'choose "{path_words(action.path)}" from the menu bar')
    if name == "press_key":
        action, wrong = _key(args)
        if action is None:
            return invalid(wrong)
        return said(action, f"press {spoken(action.key, action.modifiers)}")

    ref, point, el, wrong = _target(args, obs, index, coords)
    if wrong:
        return invalid(wrong)
    if name == "scroll":
        direction, by = args.get("direction"), _given(args, "by", "line")
        if direction not in SCROLL_DIRECTIONS:
            return invalid("direction must be one of " + ", ".join(SCROLL_DIRECTIONS))
        if by not in SCROLL_UNITS:
            return invalid("by must be line or page")
        turns = number(_given(args, "amount", DEFAULT_SCROLL))
        if turns is None or turns != int(turns) or not (1 <= turns <= MAX_SCROLL):
            return invalid(f"amount must be a whole number from 1 to {MAX_SCROLL}")
        action = Action("scroll", element=ref, point=point, direction=direction, amount=int(turns), unit=by)
        default_note = f"scroll {direction} " + (f"over {element_label(el)}" if el else target_label(el, point))
    elif name == "drag":
        to_ref, to_point, to_el, wrong = _target(args, obs, index, coords, to="to_")
        if wrong:
            return invalid(wrong)
        start, stop = _drag_point(el, point, obs), _drag_point(to_el, to_point, obs)
        if start is None or stop is None:
            return invalid("an element a drag starts or ends at needs a place on the screenshot: give a point")
        if abs(start[0] - stop[0]) < 1 and abs(start[1] - stop[1]) < 1:
            return invalid("a drag needs two different places")
        action = Action("drag", element=ref, point=point, to_element=to_ref, to_point=to_point)
        default_note = f"drag {place_label(el, point)} to {place_label(to_el, to_point)}"
    elif name == "click":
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
    return said(action, default_note)


__all__ = ["COORDS", "DEFAULT_SCROLL", "Decision", "ENDING", "EXPECT", "FUNCTIONS", "MAX_WAIT_S", "action_point",
           "describe_elements", "describe_frame", "describe_windows", "drop_point", "element_label", "elements_at",
           "find_element", "index_elements", "index_windows", "led_by", "menu_titles", "not_there", "number", "offered",
           "one_line", "parse_decision", "path_key", "path_words", "pick_title", "place_label", "sendable",
           "shown_window", "target_label", "title_key", "to_model_coords", "tool_specs", "window_label",
           "windows_left_out"]
