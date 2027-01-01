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
from dataclasses import dataclass, field, replace
from typing import Any

from alicization.harness.cua.actions import (action_point, drop_point, elements_at, find_element, number,
                                             sendable)
from alicization.harness.cua.keys import KEYS, MODIFIERS, ordered
from alicization.harness.cua.types import (ACTION_KINDS, MAX_IMAGE_BYTES, NOT_FOUND, SCROLL_DIRECTIONS, STALE_FRAME,
                                           UNSUPPORTED, USER_BUSY, Action, ActionResult, ComputerPaused,
                                           ComputerStatus, Element, Observation, Rect, frame_too_large)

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


@dataclass(frozen=True)
class Scenario:
    name: str
    task: str
    start: str
    goal_states: tuple[str, ...]
    states: dict[str, _State] = field(default_factory=dict)
    kinds: tuple[str, ...] = ACTION_KINDS         # the kinds of action its machine has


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
         "text_contains": "type", "submit": "type"}                                   # transition may name
_FIELDS = frozenset({"action", "goto", "target", *_ONLY})                             # ... and all it may name


def _rule(r: Any, ids: set[str], states: dict[str, Any], kinds: tuple[str, ...]) -> _Rule:
    """One transition of a state, or a ValueError that says what is wrong with it."""
    if not isinstance(r, dict) or r.get("action") not in ACTION_KINDS:
        raise ValueError(f"a transition needs 'action' in {ACTION_KINDS}")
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
                 r["submit"] if isinstance(r.get("submit"), bool) else None, direction, key, frozenset(held), to)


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
    kinds = data.get("kinds", list(ACTION_KINDS))
    if not isinstance(kinds, list) or any(not isinstance(k, str) or k not in ACTION_KINDS for k in kinds):
        raise _fail(name, f"'kinds' must be a list out of {ACTION_KINDS}, got {kinds!r}")
    kinds = tuple(k for k in ACTION_KINDS if k in kinds)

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
        rules: list[_Rule] = []
        for r in raw.get("on") or []:
            try:
                rules.append(_rule(r, ids, raw_states, kinds))
            except ValueError as wrong:
                raise _fail(name, f"state {sname!r}: {wrong}") from None
        states[sname] = _State(sname, image, mime, width, height, raw.get("app"), raw.get("title"),
                               tuple(elements), tuple(rules))
    return Scenario(name, str(data.get("task") or ""), start, tuple(goals), states, kinds)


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
        self._frame = Observation(frame_id, st.image, st.mime, st.width, st.height, elements, st.app, st.title)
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
        if action.kind not in ACTION_KINDS:
            return ActionResult(False, UNSUPPORTED, f"unknown action {action.kind!r}")
        if action.kind not in self.kinds:
            return ActionResult(False, UNSUPPORTED, f"this machine has no action of kind {action.kind!r}")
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
