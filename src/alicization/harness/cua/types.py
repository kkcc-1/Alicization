"""Plain data of the computer-use executor (``cua_runner``) and the ``Computer`` protocol it drives.

The executor never touches a screen itself. Everything it knows about one comes through four verbs:

* ``observe()`` returns a screenshot with its pixel size and, when the machine can tell, the controls on it. Every
  observation is a new *frame* with its own id.
* ``act(actions, frame_id)`` carries out actions that were decided on that frame. A machine refuses with
  ``stale_frame`` when it has issued a newer frame since: nothing is ever done on a screen nobody looked at.
* ``status()`` says whether the person at the machine has taken over (``paused``).
* ``close()`` releases the machine.

A machine may promise that its look says so too: with ``pause_in_look`` set to ``True``, ``observe()`` raises
``ComputerPaused`` whenever ``status()`` would say ``paused``. Such a machine is not asked for its status before
every look (``promises_pause`` is the one place that reads the promise).

Coordinates are pixels of the frame's image, with the origin at the top left. An element's ``ref`` is opaque and
valid only for the frame it came with.

Which kinds of action a machine can carry out is the machine's to say: an attribute ``kinds`` (any collection of
names). One that says nothing can click, type and wait. ``kinds_of`` is the one place that reads it.

Everything here is data; the behaviour lives in ``replay.py`` (a scripted machine), ``actions.py`` (what the model
may ask for), ``risk.py`` (what needs the user's yes) and ``runner.py`` (the loop).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

ACTION_KINDS = ("click", "type", "wait", "scroll", "key", "drag")   # every kind the executor knows
BASE_KINDS = ("click", "type", "wait")                              # those of a machine that declares nothing
SCROLL_DIRECTIONS = ("up", "down", "left", "right")
SCROLL_UNITS = ("line", "page")
MAX_SCROLL = 10                                                     # lines or pages in one scroll

# ActionResult.code values a machine may answer with.
STALE_FRAME = "stale_frame"      # the frame the action was decided on is no longer the latest one
USER_BUSY = "user_busy"          # the person is using the machine; the action was not carried out
NOT_FOUND = "not_found"          # the element reference does not belong to that frame
UNSUPPORTED = "unsupported"      # the machine cannot carry out this kind of action


@dataclass(frozen=True)
class Rect:
    """An axis-aligned box in image pixels."""

    x: float
    y: float
    w: float
    h: float

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.w / 2, self.y + self.h / 2)

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)

    def contains(self, px: float, py: float) -> bool:
        return self.x <= px < self.x + self.w and self.y <= py < self.y + self.h

    def overlaps(self, other: "Rect") -> bool:
        return (self.area > 0 and other.area > 0                      # (an empty box overlaps nothing)
                and self.x < other.x + other.w and other.x < self.x + self.w
                and self.y < other.y + other.h and other.y < self.y + self.h)


@dataclass(frozen=True)
class Element:
    """One control the machine reported with a frame. ``secure`` marks a password field."""

    ref: str
    role: str
    name: str
    rect: Rect | None = None
    enabled: bool = True
    secure: bool = False


@dataclass(frozen=True)
class Observation:
    """One frame. ``width``/``height`` are the pixel size of ``image``."""

    frame_id: str
    image: bytes
    mime: str
    width: int
    height: int
    elements: tuple[Element, ...] = ()
    app: str | None = None
    title: str | None = None


@dataclass(frozen=True)
class Action:
    """One thing to do on a frame. The target is ``element`` (a ref of that frame) or ``point`` (its pixels);
    ``wait`` and ``key`` have none: a key goes to whatever has the keyboard focus. ``submit`` presses Enter after
    typing. A scroll turns the wheel ``amount`` times (``unit``: lines or pages) in ``direction``. ``key`` and
    ``modifiers`` are names of ``keys.py``, the modifiers in its order. A drag starts at the target and ends at
    ``to_element`` or ``to_point``."""

    kind: str
    element: str | None = None
    point: tuple[float, float] | None = None
    text: str | None = None
    button: str = "left"
    count: int = 1
    seconds: float = 0.0
    submit: bool = False
    direction: str | None = None
    amount: int = 0
    unit: str = "line"
    key: str | None = None
    modifiers: tuple[str, ...] = ()
    to_element: str | None = None
    to_point: tuple[float, float] | None = None


@dataclass(frozen=True)
class ActionResult:
    """What came of one action. ``message`` is one short line for the model and the trace. ``maybe`` is for a
    failure after which the action was, or may have been, carried out in whole or in part (no answer came back;
    the text is typed and Enter is not): the executor says so to the model, does not try it again on its own,
    and marks the next confirmation of the same action as a repetition."""

    ok: bool
    code: str | None = None
    message: str | None = None
    maybe: bool = False


@dataclass(frozen=True)
class ComputerStatus:
    paused: bool = False
    reason: str | None = None
    connected: bool = True


class ComputerError(Exception):
    """A machine cannot go on and says why, in one short line a person can be told (the window is gone, the link
    has closed). The executor ends the turn with those words. Any other exception from a machine is a fault of
    its code and is reported by its type only."""


class ComputerPaused(ComputerError):
    """A look that could not be taken because the person has the machine (they are using it, the screen is
    locked), and for no other reason. Raised by a machine that promises ``pause_in_look``: the executor then
    waits for the person as it does when ``status()`` says ``paused``. From any other machine it is a
    ``ComputerError`` like every other."""


# How large a frame may be. A frame is looked through and sent on from the event loop that speech runs on, so a
# machine hands over frames within these bounds (a screenshot scaled for a model is far below them); a larger one
# ends the turn instead of being worked on.
MAX_IMAGE_BYTES = 2_000_000
MAX_ELEMENTS = 5_000
MAX_FRAME_TEXT = 200_000   # characters, roles and names of all elements together


def frame_too_large(image: bytes, elements: Any) -> str | None:
    """What is too large about a frame, in words, or None."""
    if len(image) > MAX_IMAGE_BYTES:
        return f"a screenshot of more than {MAX_IMAGE_BYTES} bytes"
    if len(elements) > MAX_ELEMENTS:
        return f"more than {MAX_ELEMENTS} elements"
    if sum(len(e.role) + len(e.name) for e in elements) > MAX_FRAME_TEXT:
        return f"element names of more than {MAX_FRAME_TEXT} characters together"
    return None


@runtime_checkable
class Computer(Protocol):
    """The seam between the executor and a machine (a scripted one, or a window of a real desktop). ``observe``
    returns frames within the bounds above. A machine may also say which kinds of action it can carry out (see
    ``kinds_of``); that is not a member of this protocol, so a machine that does not say still is one."""

    async def observe(self) -> Observation: ...

    async def act(self, actions: list[Action], frame_id: str) -> list[ActionResult]: ...

    async def status(self) -> ComputerStatus: ...

    async def close(self) -> None: ...


def promises_pause(machine: Any) -> bool:
    """Whether ``machine`` promises that a look of it raises ``ComputerPaused`` whenever its status would say
    ``paused``: its ``pause_in_look`` is ``True`` and nothing else (a promise is not read out of a 1 or a word)."""
    return getattr(machine, "pause_in_look", None) is True


def kinds_of(machine: Any) -> frozenset[str]:
    """The kinds of action ``machine`` can carry out: what its ``kinds`` says, as far as the executor knows the
    names; click, type and wait when it says nothing; none when it says none, or something that cannot be read
    as a collection of names."""
    declared = getattr(machine, "kinds", None)
    if declared is None:
        return frozenset(BASE_KINDS)
    if isinstance(declared, (str, bytes)) or not hasattr(declared, "__iter__"):
        return frozenset()
    return frozenset(kind for kind in declared if isinstance(kind, str) and kind in ACTION_KINDS)


__all__ = ["ACTION_KINDS", "Action", "ActionResult", "BASE_KINDS", "Computer", "ComputerError", "ComputerPaused",
           "ComputerStatus", "Element", "MAX_ELEMENTS", "MAX_FRAME_TEXT", "MAX_IMAGE_BYTES", "MAX_SCROLL",
           "NOT_FOUND", "Observation", "Rect", "SCROLL_DIRECTIONS", "SCROLL_UNITS", "STALE_FRAME", "UNSUPPORTED",
           "USER_BUSY", "frame_too_large", "kinds_of", "promises_pause"]
