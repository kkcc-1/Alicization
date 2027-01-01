"""Plain data of the computer-use executor (``cua_runner``) and the ``Computer`` protocol it drives.

The executor never touches a screen itself. Everything it knows about one comes through four verbs:

* ``observe()`` returns a screenshot with its pixel size and, when the machine can tell, the controls on it. Every
  observation is a new *frame* with its own id.
* ``act(actions, frame_id)`` carries out actions that were decided on that frame. A machine refuses with
  ``stale_frame`` when it has issued a newer frame since: nothing is ever done on a screen nobody looked at.
* ``status()`` says whether the person at the machine has taken over (``paused``).
* ``close()`` releases the machine.

Coordinates are pixels of the frame's image, with the origin at the top left. An element's ``ref`` is opaque and
valid only for the frame it came with.

Everything here is data; the behaviour lives in ``replay.py`` (a scripted machine), ``actions.py`` (what the model
may ask for), ``risk.py`` (what needs the user's yes) and ``runner.py`` (the loop).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

ACTION_KINDS = ("click", "type", "wait")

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
    ``wait`` has none. ``submit`` presses Enter after typing."""

    kind: str
    element: str | None = None
    point: tuple[float, float] | None = None
    text: str | None = None
    button: str = "left"
    count: int = 1
    seconds: float = 0.0
    submit: bool = False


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
    """The seam between the executor and a machine (a scripted one here, a real desktop later). ``observe``
    returns frames within the bounds above."""

    async def observe(self) -> Observation: ...

    async def act(self, actions: list[Action], frame_id: str) -> list[ActionResult]: ...

    async def status(self) -> ComputerStatus: ...

    async def close(self) -> None: ...


__all__ = ["ACTION_KINDS", "Action", "ActionResult", "Computer", "ComputerError", "ComputerStatus", "Element",
           "MAX_ELEMENTS",
           "MAX_FRAME_TEXT", "MAX_IMAGE_BYTES", "NOT_FOUND", "Observation", "Rect", "STALE_FRAME", "UNSUPPORTED",
           "USER_BUSY", "frame_too_large"]
