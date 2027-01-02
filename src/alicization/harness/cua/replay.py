"""A scripted machine: the ``Computer`` the executor is built and tested on before a real desktop exists.

A scenario is a small state machine written as JSON::

    {"name": "settings_dark_mode", "task": "Turn on dark mode.", "start": "home", "goal_states": ["dark_on"],
     "states": {"home": {"image": "home.png", "width": 1280, "height": 800, "app": "Settings", "title": "General",
                         "elements": [{"id": "appearance", "role": "button", "name": "Appearance",
                                       "rect": [24, 132, 200, 36]}],
                         "on": [{"action": "click", "target": "appearance", "goto": "appearance"}]}, ...}}

Each state is one screen: an image (a file next to the scenario; without one a placeholder is used, which is enough
for tests that never show the pixels to a model), its size, its controls, and the transitions that leave it. A
transition fires on an action of its kind that lands inside its target's box (the centre of a named element, or the
point given); for typing it may also ask that the text contains something (``text_contains``, case ignored) or
that Enter was or was not pressed (``submit``). When several fit, the one with the smallest target wins. An action
that fits none is carried out and changes nothing, like a click on empty space.

Three more kinds of transition: ``scroll`` (over its ``target`` when it names one, in its ``direction`` when it
names one), ``key`` (exactly its ``key`` with exactly its ``modifiers``, none when left out; a key has no target)
and ``drag`` (from inside ``target`` to inside ``to``, another element of the state, as far as it names them). A
scenario may say which kinds of action its machine has (``"kinds": ["click", "type", "wait", "scroll"]``); one that
does not has all of them. An action of a kind the machine lacks is answered with ``unsupported``.

A scenario may play an app with more than one window and a menu bar. A state then names the window it shows
(``"window": "export"``, and ``"kind": "dialog"`` for one that is a dialog), lists the app's windows in the order
they are to be shown (``"windows": [{"id": "todo", "title": "Todo", "goto": "todo_home"}, {"id": "export", "title":
"Export", "kind": "dialog"}]``: its own among them, and for every other one the state the machine is in once that
window is looked at) and its menu bar (``"menus": ["Notes", "File", "Edit"]``). An id names one window throughout a
scenario, with one title and one kind; the ref a frame gives it is its id, and after the window was seen to be gone
and turns up again it is the id with a count (``todo#2``), because a window that comes back is another window to
whoever holds an approval for the first. Which window a state shows is the scenario's to say, so a dialog that takes
the look is a state that shows it. Looking at another window needs no transition: it follows the ``goto`` of the
listed window (which has to be a state that shows that window), and a window that is not listed is not found. A
transition of kind ``menu`` fires on exactly its ``path``, compared as the driver compares titles (trimmed, three
periods as an ellipsis, then without regard to case); it has no target, and two of one state may not differ in case
alone. What each menu holds may be listed for the whole scenario (``"menu_items": {"File": ["New Note", "Export as
PDF…"], "File > Share": ["Mail"]}``): a path with a label that is not there then fails with what is there, as the
desktop adapter's does; a path that is there and fits no transition is carried out and changes nothing. After either
of the two the frame is used up, whatever it led to: the next action needs a new look. A scenario that declares no
``kinds`` has the six kinds of action that work on a screen, and ``window`` or ``menu`` when one of its states lists
another window or a menu bar.

The machine behaves like the real thing where the executor depends on it: every observation is a new frame, an
action decided on an older frame is refused (``stale_frame``), an element reference of another frame is not found,
and a paused machine refuses to act (``user_busy``). Whether the scenario's goal was reached (``goal_reached``) is
read off the state, never off what a model said.

A machine made with ``pause_in_look=True`` promises that its look says when it is paused: ``observe`` then raises
``ComputerPaused`` for as long as ``paused`` is set, and the executor does not ask for its status before every
look. Without it a paused machine can still be looked at, and says that it is paused only in its status.

``goto`` and ``inject`` are for tests: they change the screen behind the executor's back and make the next actions
fail with a given code.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any

from alicization.harness.cua.actions import (action_point, drop_point, elements_at, find_element, not_there, number,
                                             path_key, pick_title, sendable, title_key)
from alicization.harness.cua.keys import KEYS, MODIFIERS, ordered
from alicization.harness.cua.types import (ACTION_KINDS, ALL_KINDS, MAX_IMAGE_BYTES, MAX_MENU_PATH, MAX_MENUS,
                                           MENU_LABEL_CHARS, NOT_FOUND, SCROLL_DIRECTIONS, STALE_FRAME,
                                           UNSUPPORTED, USER_BUSY, WINDOW_SORTS,
                                           Action, ActionResult, ComputerPaused, ComputerStatus, Element,
                                           Observation, Rect, Window, frame_too_large)

SCENARIO_FILE = "scenario.json"
LARGEST_SCREEN = 100_000   # pixels a side: beyond any display, and beyond what coordinates are computed for
_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


@dataclass(frozen=True)
class _Rule:
    action: str
    target: str | None
    goto: str
    text_contains: str | None = None
    submit: bool | None = None
    direction: str | None = None                  # of a scroll
    key: str | None = None                        # of a key press, with exactly these modifiers
    modifiers: frozenset[str] = frozenset()
    to: str | None = None                         # the element a drag is let go in
    path: tuple[str, ...] = ()                    # of a menu command, as two paths are told apart


@dataclass(frozen=True)
class _State:
    name: str
    image: bytes
    mime: str
    width: int
    height: int
    app: str | None
    title: str | None
    elements: tuple[tuple[str, Element], ...]     # (id in the scenario, element without its per-frame ref)
    rules: tuple[_Rule, ...]
    window: str | None = None                     # the id of the window it shows, in a scenario with windows
    windows: tuple[Window, ...] = ()              # the app's windows while it is shown, its own among them
    leads: tuple[tuple[str, str], ...] = ()       # (id of another window, the state once it is looked at)
    menus: tuple[str, ...] = ()                   # the titles of its menu bar


@dataclass(frozen=True)
class Scenario:
    name: str
    task: str
    start: str
    goal_states: tuple[str, ...]
    states: dict[str, _State] = field(default_factory=dict)
    kinds: tuple[str, ...] = ACTION_KINDS         # the kinds of action its machine has
    menu_items: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = ()     # (a menu's path, and what it holds)


def _fail(name: str, why: str) -> ValueError:
    return ValueError(f"replay scenario {name!r}: {why}")


def _read_image(name: str, sname: str, base_dir: str | None, image_name: Any) -> tuple[bytes, str]:
    """The screenshot a state names. It is sent to a model, so a scenario can only name a picture, by its file
    type, that lies inside the scenario's own directory (not above it, not elsewhere, not through a link that
    leads out), and no more of it is read than a frame may hold."""
    where = f"state {sname!r}: image file {image_name!r}"
    if not isinstance(image_name, str) or base_dir is None:
        raise _fail(name, f"{where} is missing: images are named by scenarios that come with a directory")
    mime = _MIME.get(os.path.splitext(image_name)[1].lower())
    if mime is None:
        raise _fail(name, f"{where} is not a picture ({', '.join(sorted(_MIME))})")
    root = os.path.realpath(base_dir)
    path = os.path.realpath(os.path.join(root, image_name))
    if os.path.commonpath([root, path]) != root:
        raise _fail(name, f"{where} is outside the scenario's directory")
    if os.path.splitext(path)[1].lower() not in _MIME:           # (a link called .png to something else)
        raise _fail(name, f"{where} is not a picture ({', '.join(sorted(_MIME))})")
    if not os.path.isfile(path):
        raise _fail(name, f"{where} is missing")
    if os.path.getsize(path) > MAX_IMAGE_BYTES:
        raise _fail(name, f"{where} is a screenshot of more than {MAX_IMAGE_BYTES} bytes")
    with open(path, "rb") as fh:
        return fh.read(MAX_IMAGE_BYTES + 1), mime    # (a file that grew meanwhile is refused as too large later)


_ONLY = {"direction": "scroll", "key": "key", "modifiers": "key", "to": "drag",        # what only one kind of
         "text_contains": "type", "submit": "type", "path": "menu"}                   # transition may name
_RULE_KINDS = (*ACTION_KINDS, "menu")         # (looking at another window follows the list of windows)
_FIELDS = frozenset({"action", "goto", "target", *_ONLY})                             # ... and all it may name


def _label(label: Any) -> bool:
    """Whether a scenario's menu label is such as an answer can name: one printable line with something to see
    (a transition on a label of two lines would never fire). Printable leaves out control characters, marks
    without a width and half a surrogate pair, so what is left and is not blank can be seen and passed on."""
    return isinstance(label, str) and label.isprintable() and 0 < len(label.strip()) <= MENU_LABEL_CHARS


def _labels(path: Any) -> tuple[str, ...] | None:
    """A menu path a scenario wrote down, or None when it is not one."""
    if not isinstance(path, list) or not (2 <= len(path) <= MAX_MENU_PATH) or not all(map(_label, path)):
        return None
    return tuple(path)


def _rule(r: Any, ids: set[str], states: dict[str, Any], kinds: tuple[str, ...],
          menus: tuple[str, ...] = ()) -> _Rule:
    """One transition of a state, or a ValueError that says what is wrong with it. ``menus``: the state's menu
    bar."""
    if not isinstance(r, dict) or r.get("action") not in _RULE_KINDS:
        raise ValueError(f"a transition needs 'action' in {_RULE_KINDS}")
    kind = r["action"]
    if kind not in kinds:
        raise ValueError(f"a transition of kind {kind!r}, which the scenario's 'kinds' leave out")
    if not isinstance(r.get("goto"), str) or r["goto"] not in states:
        raise ValueError(f"transition to unknown state {r.get('goto')!r}")
    unknown = sorted(repr(name) for name in r if name not in _FIELDS)
    if unknown:       # "modifier" for "modifiers" would otherwise make a rule for the bare key
        raise ValueError(f"a transition names {', '.join(unknown)}, which it cannot: one of {sorted(_FIELDS)}")
    for name, owner in _ONLY.items():
        if r.get(name) is not None and kind != owner:
            raise ValueError(f"{name!r} belongs to a transition of kind {owner!r}, not {kind!r}")
    target = r.get("target")
    if target is not None and (not isinstance(target, str) or target not in ids):
        raise ValueError(f"transition target {target!r} is not an element of it")
    if target is not None and kind == "key":
        raise ValueError("a key has no target")
    path: tuple[str, ...] = ()
    if kind == "menu":
        if target is not None:
            raise ValueError("a menu command has no target")
        labels = _labels(r.get("path"))
        if labels is None:
            raise ValueError(f"a transition of kind 'menu' needs 'path': a list of 2 to {MAX_MENU_PATH} labels, "
                             f"each one line of at most {MENU_LABEL_CHARS} characters")
        at = pick_title(menus, labels[0])
        if at is None or at >= MAX_MENUS:              # (a frame shows no more of a menu bar than that)
            raise ValueError(f"the menu path starts with {labels[0]!r}, which is not one title of its 'menus'"
                             + ("" if at is None else f" among the first {MAX_MENUS}"))
        path = path_key(labels)
    direction, key, to = r.get("direction"), r.get("key"), r.get("to")
    if direction is not None and direction not in SCROLL_DIRECTIONS:
        raise ValueError(f"unknown direction {direction!r}: one of {SCROLL_DIRECTIONS}")
    if kind == "key" and (not isinstance(key, str) or key not in KEYS):
        raise ValueError(f"unknown key {key!r}: a transition of kind 'key' names one of the keys of keys.py")
    held = ordered(r.get("modifiers") if r.get("modifiers") is not None else [])
    if held is None:
        raise ValueError(f"unknown modifiers {r.get('modifiers')!r}: a list out of {MODIFIERS}, each at most once")
    if to is not None and (not isinstance(to, str) or to not in ids):
        raise ValueError(f"'to' names {to!r}, which is not an element of it")
    contains = r.get("text_contains")
    return _Rule(kind, target, r["goto"], str(contains).lower() if contains else None,
                 r["submit"] if isinstance(r.get("submit"), bool) else None, direction, key, frozenset(held), to,
                 path)


def _windows(name: str, sname: str, raw: dict[str, Any], states: dict[str, Any],
             known: dict[str, tuple[str, str]]) -> tuple[str | None, tuple[Window, ...], tuple[tuple[str, str], ...]]:
    """What a state says about windows: (the id of the one it shows, the app's windows, where each other one
    leads). ``known``: every window id of the scenario so far, with its title and kind."""
    where = f"state {sname!r}"
    own, listed = raw.get("window"), raw.get("windows")
    if own is None:
        if listed is not None or raw.get("kind") is not None:
            raise _fail(name, f"{where}: 'windows' and 'kind' belong to a state that names its 'window'")
        return None, (), ()
    if not isinstance(own, str) or not own:
        raise _fail(name, f"{where}: 'window' must be the id of a window")
    if "#" in own or (isinstance(listed, list) and any(isinstance(w, dict) and "#" in str(w.get("id"))
                                                       for w in listed)):
        raise _fail(name, f"{where}: the id of a window cannot hold '#'")
    kind = raw.get("kind", "window")
    title = raw.get("title") if isinstance(raw.get("title"), str) else ""
    if listed is None:
        listed = [{"id": own, "title": title, "kind": kind}]
    if not isinstance(listed, list) or any(not isinstance(w, dict) for w in listed):
        raise _fail(name, f"{where}: 'windows' must be a list of objects")
    windows: list[Window] = []
    leads: list[tuple[str, str]] = []
    for w in listed:
        wid = w.get("id")
        if not isinstance(wid, str) or not wid or any(wid == seen.ref for seen in windows):
            raise _fail(name, f"{where}: every window needs an 'id' of its own")
        wtitle, wkind = w.get("title", title if wid == own else ""), w.get("kind", kind if wid == own else "window")
        if not isinstance(wtitle, str) or wkind not in WINDOW_SORTS:
            raise _fail(name, f"{where}: window {wid!r} needs a 'title' and a 'kind' out of {WINDOW_SORTS}")
        if known.setdefault(wid, (wtitle, wkind)) != (wtitle, wkind):
            raise _fail(name, f"{where}: window {wid!r} has another title or kind than elsewhere in the scenario")
        goto = w.get("goto")
        if wid == own:
            if goto is not None:
                raise _fail(name, f"{where}: its own window {wid!r} leads nowhere: no 'goto'")
            if (wtitle, wkind) != (title, kind):
                raise _fail(name, f"{where}: its own window {wid!r} is listed with another title or kind than its own")
        elif not isinstance(goto, str) or goto not in states:
            raise _fail(name, f"{where}: window {wid!r} leads to unknown state {goto!r}")
        else:
            leads.append((wid, goto))
        windows.append(Window(wid, sendable(wtitle), wkind))
    if all(w.ref != own for w in windows):
        raise _fail(name, f"{where}: its own window {own!r} is not in its 'windows'")
    return own, tuple(windows), tuple(leads)


def _titles(name: str, where: str, raw: Any) -> tuple[str, ...]:
    """Titles of a menu bar or of a menu: each one printable line of at most ``MENU_LABEL_CHARS`` characters,
    which is what a frame may hold and a path may name."""
    if raw is None:
        return ()
    if not isinstance(raw, list) or any(not isinstance(title, str) or not title.strip()
                                        or len(title) > MENU_LABEL_CHARS or not title.isprintable()
                                        or sendable(title) != title for title in raw):
        raise _fail(name, f"{where} must be a list of titles, each one line of at most {MENU_LABEL_CHARS} "
                          f"characters")
    return tuple(raw)


def load_scenario(source: str | os.PathLike[str] | dict[str, Any], base_dir: str | None = None) -> Scenario:
    """A scenario from a directory (its ``scenario.json``), a JSON file, or a dict. Anything it refers to that
    does not exist (a state, a target, an image file, a kind of action, a direction, a key) is an error here,
    not later."""
    if isinstance(source, dict):
        data = source
    else:
        path = os.fspath(source)
        if os.path.isdir(path):
            path = os.path.join(path, SCENARIO_FILE)
        base_dir = base_dir or os.path.dirname(os.path.abspath(path))
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except RecursionError:
            raise ValueError("replay scenario: the file is nested too deeply to be read") from None
    if not isinstance(data, dict):
        raise ValueError("replay scenario: the top level must be an object")
    name = sendable(str(data.get("name") or "scenario"))
    raw_states = data.get("states")
    if not isinstance(raw_states, dict) or not raw_states:
        raise _fail(name, "needs a non-empty 'states' object")
    start = data.get("start")
    if not isinstance(start, str) or start not in raw_states:
        raise _fail(name, f"start state {start!r} does not exist")
    goals = data.get("goal_states")
    if not isinstance(goals, list) or not goals:
        raise _fail(name, "needs a non-empty 'goal_states' list")
    for g in goals:
        if not isinstance(g, str) or g not in raw_states:
            raise _fail(name, f"goal state {g!r} does not exist")
    # The six kinds that work on a screen unless the scenario says otherwise, and the two of an app with windows
    # where a state speaks of a window or of a menu bar.
    said = [raw for raw in raw_states.values() if isinstance(raw, dict)]
    others = any(isinstance(raw.get("windows"), list) and len(raw["windows"]) > 1 for raw in said)
    usual = [*ACTION_KINDS, *(["window"] if others else []),
             *(["menu"] if any(raw.get("menus") for raw in said) else [])]
    kinds = data.get("kinds", usual)
    if not isinstance(kinds, list) or any(not isinstance(k, str) or k not in ALL_KINDS for k in kinds):
        raise _fail(name, f"'kinds' must be a list out of {ALL_KINDS}, got {kinds!r}")
    kinds = tuple(k for k in ALL_KINDS if k in kinds)
    raw_items = data.get("menu_items", {})
    if not isinstance(raw_items, dict) or any(
            not isinstance(under, str) or len(under.split(" > ")) >= MAX_MENU_PATH     # (a path ends below it)
            or not all(map(_label, under.split(" > ")))
            or not isinstance(held, list) for under, held in raw_items.items()):
        raise _fail(name, "'menu_items' must be an object: the path of a menu (\"File\", \"File > Share\"), and "
                          "the list of titles it holds")
    menu_items = tuple((path_key(under.split(" > ")), _titles(name, f"'menu_items' of {under!r}", held))
                       for under, held in raw_items.items())
    menus_named = Counter(under for under, _ in menu_items)
    if any(count > 1 for count in menus_named.values()):
        twice = next(" > ".join(under) for under, count in menus_named.items() if count > 1)
        raise _fail(name, f"'menu_items' names the menu {twice!r} twice (titles are compared without regard to case)")
    for under, held in menu_items:
        alike = Counter(title_key(title).lower() for title in held)
        if any(count > 1 for count in alike.values()):
            twice = next(title for title, count in alike.items() if count > 1)
            raise _fail(name, f"'menu_items' of {' > '.join(under)!r} holds {twice!r} twice")
    known_windows: dict[str, tuple[str, str]] = {}

    states: dict[str, _State] = {}
    for sname, raw in raw_states.items():
        if not isinstance(raw, dict):
            raise _fail(name, f"state {sname!r} must be an object")
        width, height = raw.get("width"), raw.get("height")
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (width, height)):
            raise _fail(name, f"state {sname!r} needs integer 'width' and 'height'")
        if width <= 0 or height <= 0:
            raise _fail(name, f"state {sname!r} has an empty screen")
        if width > LARGEST_SCREEN or height > LARGEST_SCREEN:
            raise _fail(name, f"state {sname!r}: 'width' and 'height' are at most {LARGEST_SCREEN}")
        image_name = raw.get("image")
        if image_name:
            image, mime = _read_image(name, sname, base_dir, image_name)
        else:
            image, mime = f"replay:{name}:{sname}".encode("utf-8", "replace"), "image/png"
        elements: list[tuple[str, Element]] = []
        ids: set[str] = set()
        if not all(isinstance(raw.get(key) or [], list) for key in ("elements", "on")):
            raise _fail(name, f"state {sname!r}: 'elements' and 'on' must be lists")
        for e in raw.get("elements") or []:
            eid = e.get("id") if isinstance(e, dict) else None
            if not isinstance(eid, str) or not eid or eid in ids:
                raise _fail(name, f"state {sname!r}: every element needs a unique 'id'")
            ids.add(eid)
            box = e.get("rect")
            box = [number(v) for v in box] if isinstance(box, list) and len(box) == 4 else [None]
            if any(v is None or abs(v) > LARGEST_SCREEN for v in box):   # (no boolean, nothing infinite or absurd)
                raise _fail(name, f"state {sname!r}: element {eid!r} needs 'rect' as [x, y, w, h]")
            if box[2] < 0 or box[3] < 0:
                raise _fail(name, f"state {sname!r}: element {eid!r}: the size in 'rect' cannot be negative")
            elements.append((eid, Element(ref="", role=str(e.get("role") or ""), name=str(e.get("name") or ""),
                                          rect=Rect(*box), enabled=bool(e.get("enabled", True)),
                                          secure=bool(e.get("secure", False)))))
        too_large = frame_too_large(image, [el for _, el in elements])
        if too_large:
            raise _fail(name, f"state {sname!r} has {too_large}")
        menus = _titles(name, f"state {sname!r}: 'menus'", raw.get("menus"))
        own, windows, leads = _windows(name, sname, raw, raw_states, known_windows)
        rules: list[_Rule] = []
        for r in raw.get("on") or []:
            try:
                rules.append(_rule(r, ids, raw_states, kinds, menus))
            except ValueError as wrong:
                raise _fail(name, f"state {sname!r}: {wrong}") from None
        paths = [r.path for r in rules if r.action == "menu"]
        if len(set(paths)) != len(paths):            # (a title is found without regard to case: which of the
            raise _fail(name, f"state {sname!r}: two of its menu transitions name the same path")    # two then?)
        states[sname] = _State(sname, image, mime, width, height, raw.get("app"), raw.get("title"),
                               tuple(elements), tuple(rules), own, windows, leads, menus)
    for st in states.values():
        for wid, goto in st.leads:
            if states[goto].window != wid:
                raise _fail(name, f"state {st.name!r}: window {wid!r} leads to state {goto!r}, which shows "
                                  f"another window")
    return Scenario(name, str(data.get("task") or ""), start, tuple(goals), states, kinds, menu_items)


class ReplayComputer:
    """See the module docstring."""

    def __init__(self, scenario: Scenario | str | os.PathLike[str] | dict[str, Any], *,
                 pause_in_look: bool = False):
        if not isinstance(pause_in_look, bool):
            raise ValueError("pause_in_look must be true or false")
        self.scenario = scenario if isinstance(scenario, Scenario) else load_scenario(scenario)
        self.kinds = frozenset(self.scenario.kinds)   # the kinds of action this machine carries out
        self.pause_in_look = pause_in_look            # a look while paused raises ``ComputerPaused``
        self.state = self.scenario.start
        self.paused = False
        # What was carried out: kind, target id, state before ("from") and after ("to"); for a scroll its
        # direction, amount and unit; for a key the key and its modifiers; for a drag "drop", the id of the
        # element it was let go in.
        self.executed: list[dict[str, Any]] = []
        self.visited: list[str] = [self.state]
        self._frames = 0
        self._frame: Observation | None = None        # the latest frame issued
        self._frame_ids: dict[str, str] = {}          # its element ref -> the element's id in the scenario
        self._window_refs: dict[str, str] = {}        # window id -> its ref, for the windows of the latest frame
        self._turned_up: Counter[str] = Counter()     # how often a window id has turned up after not being there
        self._frame_state = self.state                # the state that frame showed
        self._inject: list[str] = []
        self.closed = False

    # ------------------------------------------------------------------ what tests and the dev CLI read
    @property
    def goal_reached(self) -> bool:
        return self.state in self.scenario.goal_states

    def goto(self, state: str) -> None:
        """Change the screen without an action (tests: something happened while nobody looked)."""
        if state not in self.scenario.states:
            raise KeyError(state)
        self.state = state
        self.visited.append(state)

    def inject(self, code: str, times: int = 1) -> None:
        """The next ``times`` actions are not carried out and answer with ``code``."""
        self._inject += [code] * times

    # ------------------------------------------------------------------ Computer
    async def observe(self) -> Observation:
        if self.pause_in_look and self.paused:
            raise ComputerPaused("the user is using the computer")
        st = self.scenario.states[self.state]
        self._frames += 1
        frame_id = f"{self.scenario.name}-{self._frames}"
        self._frame_ids = {f"{frame_id}:{eid}": eid for eid, _ in st.elements}
        elements = tuple(replace(el, ref=f"{frame_id}:{eid}") for eid, el in st.elements)
        self._frame_state = self.state
        refs: dict[str, str] = {}
        for window in st.windows:                     # a window that was seen to be gone and is there again is
            ref = self._window_refs.get(window.ref)   # another window: its ref is not handed out a second time
            if ref is None:
                self._turned_up[window.ref] += 1
                times = self._turned_up[window.ref]
                ref = window.ref if times == 1 else f"{window.ref}#{times}"
            refs[window.ref] = ref
        self._window_refs = refs
        self._frame = Observation(frame_id, st.image, st.mime, st.width, st.height, elements, st.app, st.title,
                                  refs.get(st.window), tuple(replace(w, ref=refs[w.ref]) for w in st.windows),
                                  st.menus)
        return self._frame

    async def act(self, actions: list[Action], frame_id: str) -> list[ActionResult]:
        return [self._act_one(a, frame_id) for a in actions]

    def _act_one(self, action: Action, frame_id: str) -> ActionResult:
        frame = self._frame
        if self._inject:
            return ActionResult(False, self._inject.pop(0), "injected by the test")
        if self.paused:
            return ActionResult(False, USER_BUSY, "the user is using the computer")
        if frame is None or frame_id != frame.frame_id or self.state != self._frame_state:
            return ActionResult(False, STALE_FRAME, "the screen is no longer the one this frame showed")
        if action.kind not in ALL_KINDS:
            return ActionResult(False, UNSUPPORTED, f"unknown action {action.kind!r}")
        if action.kind not in self.kinds:
            return ActionResult(False, UNSUPPORTED, f"this machine has no action of kind {action.kind!r}")
        if action.kind in ("window", "menu"):
            return self._beyond(action)
        if any(ref is not None and find_element(frame.elements, ref) is None
               for ref in (action.element, action.to_element)):
            return ActionResult(False, NOT_FOUND, "the element does not belong to this frame")
        st = self.scenario.states[self.state]
        point, drop = action_point(action, frame.elements), drop_point(action, frame.elements)
        boxes = {eid: el.rect for eid, el in st.elements if el.enabled}
        fits = [r for r in st.rules if self._fits(r, action, point, drop, boxes)]
        before = self.state
        if fits:
            def size(r: _Rule) -> tuple[float, float]:
                return tuple(boxes[eid].area if eid else float("inf") for eid in (r.target, r.to))

            self.state = min(fits, key=size).goto
            self.visited.append(self.state)
        done = {"kind": action.kind, "target": self._id_at(action.element, point), "from": before, "to": self.state}
        if action.kind == "scroll":
            done.update(direction=action.direction, amount=action.amount, unit=action.unit)
        elif action.kind == "key":
            done.update(key=action.key, modifiers=list(action.modifiers))
        elif action.kind == "drag":
            done["drop"] = self._id_at(action.to_element, drop)
        self.executed.append(done)
        return ActionResult(True)

    def _beyond(self, action: Action) -> ActionResult:
        """A look at another window, or a menu command: what is not an action on the screen that is shown."""
        st, before = self.scenario.states[self.state], self.state
        if action.kind == "window":
            wid = next((wid for wid, ref in self._window_refs.items() if ref == action.window), None)
            goto = dict(st.leads).get(wid) if wid != st.window else self.state
            if wid is None or goto is None:
                return ActionResult(False, NOT_FOUND, "that window is no longer open")
            done: dict[str, Any] = {"kind": "window", "window": wid}
        else:
            path = action.path
            if len(path) < 2 or pick_title(st.menus, path[0]) is None:
                return ActionResult(False, NOT_FOUND, not_there(path[0] if path else "", (), st.menus))
            goto = next((r.goto for r in st.rules if r.action == "menu" and r.path == path_key(path)), None)
            held = dict(self.scenario.menu_items)
            for depth in range(1, len(path)) if goto is None else ():
                there = held.get(path_key(path[:depth]))          # (a menu the scenario says nothing of holds
                if there is None or pick_title(there, path[depth]) is None:      # nothing that can be chosen)
                    return ActionResult(False, NOT_FOUND, not_there(path[depth], path[:depth], there or ()))
            goto = self.state if goto is None else goto
            done = {"kind": "menu", "path": list(path)}
        self.state = goto
        if goto != before:
            self.visited.append(goto)
        self._frame = None                            # used up: what it showed is no longer what is there
        self.executed.append({**done, "target": None, "from": before, "to": goto})
        return ActionResult(True)

    def _id_at(self, ref: str | None, point: tuple[float, float] | None) -> str | None:
        """The scenario's id of the element an action names, else of the smallest usable one under its point."""
        if ref is None:
            ref = next((e.ref for e in elements_at(point, self._frame.elements)), None)
        return self._frame_ids[ref] if ref is not None else None

    @staticmethod
    def _fits(rule: _Rule, action: Action, point: tuple[float, float] | None,
              drop: tuple[float, float] | None, boxes: dict[str, Rect]) -> bool:
        if rule.action != action.kind:
            return False
        for eid, place in ((rule.target, point), (rule.to, drop)):
            if eid is not None:
                box = boxes.get(eid)
                if box is None or place is None or not box.contains(*place):
                    return False
        if action.kind == "key":
            return rule.key == action.key and rule.modifiers == frozenset(action.modifiers)
        if rule.direction is not None and rule.direction != action.direction:
            return False
        if rule.text_contains is not None and rule.text_contains not in (action.text or "").lower():
            return False
        return rule.submit is None or rule.submit == action.submit

    async def status(self) -> ComputerStatus:
        return ComputerStatus(paused=self.paused, reason="user_input" if self.paused else None)

    async def close(self) -> None:
        self.closed = True


__all__ = ["ReplayComputer", "Scenario", "load_scenario"]
