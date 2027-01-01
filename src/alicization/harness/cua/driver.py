"""A window of a real desktop as a ``Computer``: what stands between the executor and a desktop driver (Cua
Driver on macOS) that is reached over an ``McpSession``.

The executor's gate and its approvals are only as good as the frame they are shown, and a real desktop is not a
scripted one. So this adapter is narrow on purpose:

* **One window.** The app is named by the person who starts the link (exact bundle id, or exact name without
  regard to case). Its process and its front window are fixed at the first observation and never replaced: a
  window that is gone ends the work, it is not swapped for the next one.
* **What a frame holds.** The window's screenshot (a PNG whose size is read from the PNG itself and must be the
  size the driver declares), the controls the driver can address (their ``ref`` is the driver's one-frame token),
  and after them the rows it can only show (static text: a dialog's question lives there). The latter get a ref
  made here and are acted on by their place.
* **Names.** A name is the control's label. What a text field holds is never used as its name. The driver fills
  the label from the title, else the description, else what the field holds, and only then its placeholder; so a
  label that is the field's content is dropped, and the name is what the app itself calls the field (title,
  description, placeholder or help, which the driver also gives one by one), or nothing.
* **Secure fields.** macOS marks them by role or subrole; any positive sign makes the element ``secure``, and
  typing into one is refused here as well as by the gate.
* **Long names.** Names and roles are kept up to a bound. The gate decides on what it is given, so an element
  whose name or role had to be cut is shown, and not acted on: the part that was cut off might be the word
  that matters.
* **Incomplete frames.** When the driver says it did not see the whole window, or a row cannot be read, an action
  that is delivered to a point is refused (nobody knows what is there): a bare point, and a row that can only
  be acted on by its place. One aimed at a control the driver addresses is still carried out.
* **Sending.** Background delivery only. One ``click`` or one addressed ``type_text`` per action; Return, when
  asked for, is a second call and is only sent once the text is known or likely to be there. Refs and points are
  checked against the latest frame before anything is sent. Text is never typed "to wherever the keyboard is":
  what is there cannot be seen, and it may be a password field.
* **Scrolling, keys, dragging.** Each is there when the driver offers what it takes (``OPTIONAL``), and the
  machine's ``kinds`` say which are; a driver without one of them still clicks and types. A scroll goes to a
  control's token or to a point of the window. A key goes to the window, that is, to whatever has the keyboard
  focus in it, and only a combination of the key table (``keys.py``) is ever sent. A drag is one request between
  two points of the window, a control's centre standing for the control; it is refused on an incomplete frame
  and when either end is, or lies in, a password field. After any of the three the frame is used up: what it
  showed is no longer what is there, so nothing further of a batch is carried out and the next action needs a
  new look. There is no falling back to the foreground: what the driver will not do in the background (a
  Chromium window that is not in front does not scroll, by the driver's sources) is reported as refused.
* **Reporting.** The driver says how far it can account for an action. Confirmed is ``ok``; sent but not
  verified, partly done and probably without effect are ``ok`` with a note, and nothing further of a batch is
  carried out; a refusal is a failure with the driver's code; a call that does not come back (the link closed
  under it, or the work was stopped) is one whose effect is not known, and a failure that may have been carried
  out, in whole or in part, says so (``ActionResult.maybe``). ``stale_frame`` is only answered when
  nothing can have been sent, because the executor answers it by trying again. Nothing the driver writes for a
  person (summary, hint, message) is passed on: only codes (a refusal's ``reason``, when it is a code, among
  them) and the sentences of this module.
* **A locked screen.** Whether the screen is locked is asked of the driver by itself (``status``). The driver
  also refuses to read a window behind a locked screen or a display that is asleep. A machine made with
  ``pause_in_look=True`` promises that this refusal is all that is needed: its look then raises
  ``ComputerPaused``, and the executor does not ask for the lock state before every look. Whether the driver
  refuses the look in every case in which it reports a lock has not been seen on a real machine, so the promise
  is not made unless it is asked for; without it, a look that is refused for that reason ends the work.

Nothing here can be tried on the machine the tests run on; it follows the driver's sources and is exercised
against a scripted stand-in. ``probe`` is what the first connection of a real machine runs: it looks, sends no
input, and records what is needed to check these assumptions.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
import struct
import time
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from alicization.harness.cua import keys
from alicization.harness.cua.actions import TEXT_CHARS, number, one_line
from alicization.harness.cua.types import (BASE_KINDS, MAX_IMAGE_BYTES, MAX_SCROLL, NOT_FOUND, SCROLL_DIRECTIONS,
                                           SCROLL_UNITS, STALE_FRAME, UNSUPPORTED, USER_BUSY, Action, ActionResult,
                                           ComputerError, ComputerPaused, ComputerStatus, Element, Observation,
                                           Rect)
from alicization.harness.cua.wire import (CLOSED, RPC, TIMEOUT, TOO_LARGE, WITHHELD, LinkError, McpSession,
                                          ToolReply)

# ---------------------------------------------------------------- what is asked of the driver
DIMENSIONS = (1280, 960, 720)     # longest edge of the screenshot asked for, tried in turn until a frame fits
ROWS_ASKED = 1000                 # addressable rows asked for per frame
WALK_MS = 3000                    # time the driver may spend reading the window's controls
OBSERVE_TIMEOUT_S = 30.0
ACTION_TIMEOUT_S = 30.0
STATUS_TIMEOUT_S = 10.0
MAX_WAIT_S = 30.0                 # the longest a ``wait`` action sleeps
MAX_SIDE = 4096                   # the longest edge of a screenshot that is taken,
MAX_PIXELS = 4_000_000            # and the most pixels (what is asked for stays well below both)
MAX_ROWS = 4000                   # rows of one kind looked at in an answer
NAME_CHARS = 200
ROLE_CHARS = 60
LABEL_CHARS = 80                  # an app name or window title as it is shown
LARGEST = 1_000_000               # a coordinate beyond this is not one

# The tools used, with the argument names that must be on offer for each. The driver's schemas are closed: an
# argument it does not list is refused, so the names are checked when the link starts.
NEEDED: dict[str, tuple[str, ...]] = {
    "list_apps": (),
    "list_windows": ("pid", "on_screen_only"),
    "get_window_state": ("pid", "window_id", "include_screenshot", "tree_format", "max_image_dimension",
                         "max_elements"),
    "click": ("target", "delivery_mode", "element_token", "x", "y", "button", "count"),
    "type_text": ("text", "target", "delivery_mode", "element_token", "x", "y"),
    "press_key": ("key", "target", "delivery_mode", "element_token"),
    "screen_lock": (),
}
# Sent only when the driver lists them.
WANTED: dict[str, tuple[str, ...]] = {
    "get_window_state": ("timeout_ms",),
    "click": ("capture_id",),
    "type_text": ("capture_id", "literal"),
}
# The kinds of action a driver may or may not have: the tool each takes, and the argument names that must be
# on offer for it. (``press_key`` is needed anyway, for Return after typing; a key press of its own also takes
# ``modifiers``.) A kind whose tool or names are missing is left out, and only that kind.
OPTIONAL: dict[str, tuple[str, tuple[str, ...]]] = {
    "scroll": ("scroll", ("direction", "by", "amount", "target", "delivery_mode", "element_token", "x", "y")),
    "key": ("press_key", ("key", "target", "delivery_mode", "modifiers")),
    "drag": ("drag", ("from_x", "from_y", "to_x", "to_y", "target", "delivery_mode")),
}
RETURN_KEY = "return"
BACKGROUND = "background"
# The driver's spelling of a key or a modifier, where it is not ours (``keys.py``).
DRIVER_KEY = {"page_up": "pageup", "page_down": "pagedown"}
DRIVER_MODIFIER = {"alt": "option"}

_TOKEN = re.compile(r"s[0-9a-f]{8}:[0-9]{1,9}\Z")
_CODE = re.compile(r"[a-z][a-z0-9_]{0,47}\Z")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_TEXT_ENTRY = re.compile(r"\b(?:text field|text area|combo box|search field)\b")
_SECURE = re.compile(r"\bsecure\b")

# Codes with which the driver turns a call away before anything is delivered.
_BEFORE_DELIVERY = frozenset({
    "stale_element_token", "invalid_element_token", "conflicting_element_target", "invalid_action_target",
    "stale_revision", "screenshot_context_missing", "capture_id_invalid", "capture_action_refused",
    "capture_not_found", "capture_expired", "capture_generation_mismatch", "capture_target_mismatch",
    "capture_coordinate_invalid", "capture_frame_mismatch", "permissions_pending", "invalid_arguments"})
# Of those, the ones that mean "what you looked at is no longer what is there": looking again helps.
_LOOK_AGAIN = frozenset({"stale_element_token", "stale_revision", "screenshot_context_missing", "capture_not_found",
                         "capture_expired", "capture_generation_mismatch", "capture_frame_mismatch"})
_USER_FIRST = frozenset({"user_busy", "screen_locked", "display_asleep"})
# JSON-RPC errors that are answered before a request is carried out.
_RPC_BEFORE = frozenset({-32700, -32600, -32601, -32602, -32022, -32000})

NOT_DONE = "not_carried_out"      # ActionResult.code of an action that was skipped after an unconfirmed one
HALTED = "halted"                 # ... and of one that came after ``halt``: it was not sent
LINK_CLOSED = "link_closed"       # ... and of one that met a closed link, or a machine that was closed
NOTES = {"unverifiable": "sent, effect not verified", "partial": "only partly done",
         "suspected_noop": "sent, but it probably had no effect"}
NOTHING_SENT = "nothing was sent"
UNREAD = "the name of what is there is too long to be read in full, so nothing is done to it"
MAYBE = "it may or may not have happened"
LINK_GONE = "the link to the desktop is closed"


# ---------------------------------------------------------------- small readers of what the driver sends
def _slug(value: Any) -> str | None:
    """A code of the driver, when it is one."""
    return value if isinstance(value, str) and _CODE.match(value) else None


def _code(answer: dict[str, Any]) -> str | None:
    """The code an answer gives for a refusal or a failure, wherever the driver puts it: at the top, under
    ``refusal`` or under ``error``. Every reading of a code goes through here."""
    return _slug(answer.get("code")) or _slug(_dig(answer, "refusal", "code")) or _slug(_dig(answer, "error", "code"))


def _dig(value: Any, *path: str) -> Any:
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def _is_int(value: Any) -> bool:
    """A whole number: ``True`` equals 1 in Python and is not one."""
    return isinstance(value, int) and not isinstance(value, bool)


def _whole(value: Any, limit: int) -> int | None:
    """A whole number from 1 to ``limit``, or None."""
    return value if _is_int(value) and 0 < value <= limit else None


def _spelled(value: Any) -> str:
    """A role as lower-case words, whole: ``AXSecureTextField`` -> ``secure text field``. What a control is gets
    decided on this, not on the shortened form that is shown."""
    if not isinstance(value, str):
        return ""
    return _CAMEL.sub(" ", value[2:] if value.startswith("AX") else value).lower()


def _line(value: Any) -> str:
    """Text from the screen as one printable line, whole."""
    if not isinstance(value, str):
        return ""
    return " ".join("".join(ch if ch.isprintable() else " " for ch in value).split())


def _shown(value: Any, limit: int) -> str:
    """Text from the screen as one printable line of at most ``limit`` characters."""
    return one_line(_line(value), limit)


def _kept(text: str, limit: int) -> str:
    """``text`` (one line) in at most ``limit`` characters. A text that does not fit ends in a mark made of all
    of it, so that two texts that differ only in what was cut off are still two texts: whoever compares one
    look at a window with the next (an approval does) sees that something changed."""
    if len(text) <= limit:
        return one_line(text, limit)
    mark = " #" + hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()[:8]
    return one_line(text, limit - len(mark)) + mark


def _box(value: Any) -> Rect | None:
    """``{x, y, w, h}`` as a box, or None."""
    if not isinstance(value, dict):
        return None
    x, y, w, h = (number(value.get(k)) for k in ("x", "y", "w", "h"))
    if x is None or y is None or w is None or h is None or w < 0 or h < 0 or max(abs(x), abs(y), w, h) > LARGEST:
        return None
    return Rect(x, y, w, h)


def _bounds(value: Any) -> Rect | None:
    """``{x, y, width, height}`` (a window's place on the screen) as a box, or None."""
    if not isinstance(value, dict):
        return None
    return _box({"x": value.get("x"), "y": value.get("y"), "w": value.get("width"), "h": value.get("height")})


def _nearest(value: float) -> int:
    """Rounded the way the driver rounds: halves away from zero."""
    return int(math.copysign(math.floor(abs(value) + 0.5), value))


def to_pixels(frame: Rect, window: Rect, width: int, height: int) -> Rect | None:
    """A box in screen points as a box in the pixels of the window's screenshot, by the driver's own rule: one
    scale for both axes, taken from the widths unless they are equal, and every component rounded by itself.
    None when that gives no box that can be used (a window a fraction of a point wide makes the scale run away)."""
    if window.w > 0 and width / window.w != 1:
        scale = width / window.w
    elif window.h > 0:
        scale = height / window.h
    else:
        scale = 1.0
    box = ((frame.x - window.x) * scale, (frame.y - window.y) * scale, frame.w * scale, frame.h * scale)
    if not all(math.isfinite(value) and abs(value) <= LARGEST for value in box):
        return None
    return Rect(*map(_nearest, box))


def png_size(data: bytes) -> tuple[int, int] | None:
    """Width and height of a PNG, from its header; None for anything else."""
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        return None
    width, height = struct.unpack(">II", data[16:24])
    return (width, height) if width > 0 and height > 0 else None


def check_tools(listing: Mapping[str, Any]) -> tuple[list[str], dict[str, frozenset[str]]]:
    """What is missing of the tools and argument names this adapter uses, in words, and the argument names each
    of its tools offers."""
    problems: list[str] = []
    offered: dict[str, frozenset[str]] = {}

    def names_of(tool: str) -> frozenset[str] | None:
        properties = _dig(listing[tool], "properties")
        if not isinstance(properties, dict):
            return None
        return frozenset(k for k in properties if isinstance(k, str) and len(k) <= ROLE_CHARS)

    for tool, names in NEEDED.items():
        if tool not in listing:
            problems.append(f"the tool {tool} is not offered")
            continue
        listed = names_of(tool)
        if listed is None:
            if names:
                problems.append(f"the arguments of {tool} are not listed")
            offered[tool] = frozenset()
            continue
        offered[tool] = listed
        missing = [n for n in names if n not in offered[tool]]
        if missing:
            problems.append(f"{tool} does not take {', '.join(missing)}")
    for tool, _ in OPTIONAL.values():                 # (not needed: what is missing here only leaves a kind out)
        if tool not in offered and tool in listing:
            offered[tool] = names_of(tool) or frozenset()
    return problems, offered


def lacking(offered: Mapping[str, Any]) -> dict[str, str]:
    """The kinds of action this driver does not have, each with what is missing for it, in a few words.
    ``offered``: the second result of ``check_tools``."""
    out: dict[str, str] = {}
    for kind, (tool, names) in OPTIONAL.items():
        if tool not in offered:
            out[kind] = f"no tool {tool}"
            continue
        missing = [n for n in names if n not in offered[tool]]
        if missing:
            out[kind] = "no " + ", ".join(f"`{n}`" for n in missing)
    return out


def kinds_offered(offered: Mapping[str, Any]) -> tuple[str, ...]:
    """The kinds of action a machine on this driver has: click, type and wait, and what is not ``lacking``."""
    missing = lacking(offered)
    return (*BASE_KINDS, *(kind for kind in OPTIONAL if kind not in missing))


# ---------------------------------------------------------------- one frame, as the adapter remembers it
@dataclass
class _Frame:
    frame_id: str
    width: int
    height: int
    elements: dict[str, Element]
    tokens: dict[str, str]                 # ref -> the driver's token, for the rows it can address
    complete: bool                         # the driver saw the whole window and every row could be read
    unread: frozenset[str]                 # refs of the elements whose name or role is longer than what is kept
    capture_id: str | None = None          # binds one action at a point to exactly this screenshot
    retired: bool = False                  # something may have been done that this frame does not show


@dataclass
class _Outcome:
    """What came of one call to the driver. ``sure``: a failure of which it is certain that nothing was sent."""

    ok: bool
    effect: str = "confirmed"
    code: str | None = None
    sure: bool = False
    reason: str | None = None              # the driver's own code for why it refused, when it gave one

    @property
    def note(self) -> str | None:
        return NOTES.get(self.effect) if self.ok else None


@dataclass
class _Aim:
    token: str | None = None
    point: tuple[float, float] | None = None
    element: Element | None = None
    label: str = "the window"
    refused: ActionResult | None = None


@dataclass
class _Parsed:
    observation: Observation
    frame: _Frame
    facts: dict[str, Any] = field(default_factory=dict)    # counts a probe reports


# ---------------------------------------------------------------- the machine
class DriverComputer:
    """See the module docstring. ``session`` is lent: ``close()`` leaves it open. ``offered`` is the second
    result of ``check_tools`` (without it, only the argument names every driver must have are sent, and the
    machine clicks, types and waits). ``say`` receives one line for a person about each thing that is done.
    ``pause_in_look``: the promise that a look says when the screen is locked (see "A locked screen")."""

    def __init__(self, session: McpSession, app: str, *, offered: Mapping[str, Any] | None = None,
                 say: Callable[[str], object] | None = None, dimensions: tuple[int, ...] = DIMENSIONS,
                 pause_in_look: bool = False):
        if not isinstance(pause_in_look, bool):
            raise ValueError("pause_in_look must be true or false")
        self.pause_in_look = pause_in_look
        self._session = session
        self._app = app
        self._offered = {tool: frozenset(names) for tool, names in (offered or {}).items()}
        self.kinds = frozenset(kinds_offered(self._offered))   # the kinds of action this driver can be asked for
        self._say = say or (lambda line: None)
        self._dimensions = dimensions
        self._pid: int | None = None
        self._window: int | None = None
        self._frame: _Frame | None = None
        self._frames = 0
        self._announced = False
        self._closed = False
        self.app_name = _shown(app, LABEL_CHARS)
        self.window_title = ""
        self.pin_facts: dict[str, Any] = {}   # how the window was chosen, in numbers (a probe reports them)
        self.carried_out = 0              # actions for which something was sent and that did not fail
        self.uncertain = 0                # actions whose effect the driver could not confirm
        self.halted: str | None = None    # why nothing more is asked of the desktop (see ``halt``)
        self._acting = asyncio.Lock()     # one batch of actions at a time

    def halt(self, why: str) -> None:
        """From this call on, ask nothing more of the desktop: looking fails in these words, and an action is
        answered with "nothing was sent". For whoever has to stop a run at once. Cancelling the run's task is a
        request that takes effect at a later turn of the event loop, and the run can look, ask its model and
        hand over one more action before that."""
        if self.halted is None:
            self.halted = why

    def _stopped(self) -> bool:
        """Whether nothing more may be asked of the desktop: after ``halt``, and after ``close``. Asked before
        every request, and once more by the session at the moment the request would be written."""
        return self.halted is not None or self._closed

    def _unasked(self) -> ActionResult:
        """The answer to an action that is not sent for that reason."""
        if self.halted is not None:
            return ActionResult(False, HALTED, f"{NOTHING_SENT}: {self.halted}")
        return ActionResult(False, LINK_CLOSED, f"{NOTHING_SENT}: {LINK_GONE}")

    def _withheld(self) -> _Outcome:
        """What comes of a request that was kept back: nothing was sent, because of a halt (an action names the
        halt also when the machine was closed as well), because the machine was closed, or because the window
        has been looked at again since the action was aimed."""
        if self.halted is not None:
            code = HALTED
        elif self._closed:
            code = LINK_CLOSED
        else:
            code = STALE_FRAME
        return _Outcome(False, code=code, sure=True)

    # ------------------------------------------------------------------ the four verbs
    async def observe(self) -> Observation:
        self._usable()
        self._frame = None                            # whatever comes of this, the frame before it is history
        if self._pid is None:
            await self._pin()
        parsed: _Parsed | None = None
        for dimension in self._dimensions:
            try:
                reply = await self._read("get_window_state", self._window_request(dimension))
            except LinkError as exc:
                if exc.kind == TOO_LARGE and dimension != self._dimensions[-1]:
                    continue                          # the picture did not fit the link: ask for a smaller one
                raise self._gone(exc, "reading the window") from None
            parsed = self._read_window(reply)
            if len(parsed.observation.image) <= MAX_IMAGE_BYTES:
                break
        if parsed is None:
            raise ComputerError("no screenshot size is set to ask the driver for")
        if not self._announced:
            self._announced = True
            self._say(f"window: {self.app_name} - {self.window_title or '(no title)'}")
        self._usable()                                # halted meanwhile (by whoever was told): nothing is handed on
        self._frame = parsed.frame
        return parsed.observation

    async def act(self, actions: list[Action], frame_id: str) -> list[ActionResult]:
        """Carry out ``actions`` on the frame ``frame_id``, one batch at a time: a second batch waits for the
        first and then meets the frame as the first left it. Every action is checked against the frame as it is
        when its turn comes, because a wait in the batch gives a new look, or a halt, the time to come."""
        async with self._acting:
            return await self._act(actions, frame_id)

    async def _act(self, actions: list[Action], frame_id: str) -> list[ActionResult]:
        if self.halted is not None:
            return [self._unasked() for _ in actions]
        self._usable()
        frame = self._frame
        stale = ActionResult(False, STALE_FRAME, "the window has been looked at again, or changed, since")
        if frame is None or frame.retired or frame.frame_id != frame_id:
            return [stale for _ in actions]
        results: list[ActionResult] = []
        skip: str | None = None
        for action in actions:
            if self._stopped():                       # (halted or closed while the action before it ran)
                results.append(self._unasked())
                continue
            if skip:
                results.append(ActionResult(False, NOT_DONE, f"not carried out: {skip}"))
                continue
            if self._frame is not frame or frame.retired:    # looked at again while an action of this batch waited
                results.append(stale)
                continue
            result = await self._carry_out(frame, action)
            results.append(result)
            if not result.ok or result.message is not None:
                skip = "the action before it was not confirmed"
            elif frame.retired:                       # a scroll, a key or a drag: the frame is used up
                skip = "the action before it changed what this frame showed"
        return results

    async def status(self) -> ComputerStatus:
        if self._closed or self._session.closed:
            return ComputerStatus(connected=False, reason=LINK_GONE)
        if self.halted is not None:
            raise ComputerError(self.halted)
        try:
            reply = await self._session.call("screen_lock", {}, timeout=STATUS_TIMEOUT_S, unless=self._stopped)
        except LinkError as exc:
            if exc.kind == CLOSED or (exc.kind == WITHHELD and self._closed):
                return ComputerStatus(connected=False, reason=LINK_GONE)
            if exc.kind == WITHHELD:
                raise ComputerError(self.halted or LINK_GONE) from None
            return ComputerStatus()                   # the lock state is not known: that is not a pause
        answer = reply.structured
        if not reply.is_error and (answer.get("state") == "locked" or answer.get("screen_locked") is True):
            return ComputerStatus(paused=True, reason="the screen is locked")
        return ComputerStatus()

    async def close(self) -> None:
        """The machine is done with. The session is not ours to close, so what is still under way here (a batch
        of actions, a look) is kept from sending anything more, the way ``halt`` keeps it."""
        self._closed = True

    # ------------------------------------------------------------------ which window
    async def _read(self, tool: str, arguments: dict[str, Any]) -> ToolReply:
        """One request that only looks. A look is several of them, and a halt or a close can come while one is
        under way: the next is not sent."""
        self._usable()
        try:
            return await self._session.call(tool, arguments, timeout=OBSERVE_TIMEOUT_S, unless=self._stopped)
        except LinkError as exc:
            if exc.kind == WITHHELD:                  # halted or closed while this request waited its turn
                raise ComputerError(LINK_GONE if self._closed else self.halted or LINK_GONE) from None
            raise

    def _usable(self) -> None:
        if self._closed or self._session.closed:
            raise ComputerError(LINK_GONE)
        if self.halted is not None:
            raise ComputerError(self.halted)

    def _gone(self, exc: LinkError, doing: str) -> ComputerError:
        """A failed call for looking, as words for a person."""
        if exc.kind == CLOSED:
            return ComputerError(LINK_GONE)
        if exc.kind == TIMEOUT:
            return ComputerError(f"the driver did not answer in time ({doing})")
        if exc.kind == RPC:
            return ComputerError(f"the driver turned the request down ({doing}, error {exc.code})")
        if exc.kind == TOO_LARGE:
            return ComputerError(f"the driver's answer was too large ({doing})")
        return ComputerError(f"the driver's answer could not be read ({doing})")

    async def _ask(self, tool: str, arguments: dict[str, Any], doing: str) -> dict[str, Any]:
        """A call that only looks. Its answer, or ``ComputerError`` in words."""
        try:
            reply = await self._read(tool, arguments)
        except LinkError as exc:
            raise self._gone(exc, doing) from None
        self._not_refused(reply, doing)
        return reply.structured

    def _not_refused(self, reply: ToolReply, doing: str) -> None:
        answer = reply.structured
        code = _code(answer)
        if not reply.is_error and answer.get("effect") != "refused" and answer.get("status") != "refused":
            return
        if code in ("window_not_found", "window_pid_mismatch"):
            raise ComputerError("the window is gone")
        if code in ("screen_locked", "display_asleep"):
            # The person has the machine: a pause, where the machine promised to say so in its look.
            raise (ComputerPaused if self.pause_in_look else ComputerError)("the screen is locked")
        if code in ("permissions_pending", "permission_denied"):
            raise ComputerError("the driver has not been given the Accessibility and Screen Recording permissions")
        raise ComputerError(f"the driver could not do it ({doing}: {code or 'no reason given'})")

    async def _pin(self) -> None:
        """Find the app's process and its front window, once."""
        wanted = self._app.strip().casefold()
        apps = (await self._ask("list_apps", {}, "listing the apps")).get("apps")
        running = [a for a in (apps if isinstance(apps, list) else [])[:MAX_ROWS]
                   if isinstance(a, dict) and a.get("running") is True and _whole(a.get("pid"), 2**31 - 1)]
        found = ([a for a in running if isinstance(a.get("bundle_id"), str) and a["bundle_id"].casefold() == wanted]
                 or [a for a in running if isinstance(a.get("name"), str) and a["name"].casefold() == wanted])
        pids = {a["pid"] for a in found}
        self.pin_facts = {"apps_listed": len(apps) if isinstance(apps, list) else None, "running": len(running),
                          "matching_entries": len(found), "matching_processes": len(pids)}
        if not wanted or not pids:
            raise ComputerError(f"the app is not running: {self.app_name or '(no name given)'}")
        if len(pids) > 1:
            raise ComputerError(f"more than one running process matches {self.app_name}; name the app by its "
                                f"bundle id, or close the others")
        pid = pids.pop()
        listed = (await self._ask("list_windows", {"pid": pid, "on_screen_only": True},
                                  "listing the windows")).get("windows")
        listed = (listed if isinstance(listed, list) else [])[:MAX_ROWS]
        windows = [w for w in listed if self._candidate(w, pid)]
        self.pin_facts.update(windows_listed=len(listed), windows_usable=len(windows),
                              windows=[_window_facts(w) for w in listed[:20] if isinstance(w, dict)])
        if not windows:
            raise ComputerError(f"{self.app_name} has no window on the screen")
        if len(windows) > 1:
            known = all(_stacking(w) is not None for w in windows)
            if known:
                windows.sort(key=_stacking, reverse=True)
            if not known or _stacking(windows[0]) == _stacking(windows[1]):     # not known, or a tie in front
                raise ComputerError(f"{self.app_name} has {len(windows)} windows and the driver cannot tell which "
                                    f"is in front; leave one open")
        self._pid, self._window = pid, windows[0]["window_id"]
        self.app_name = _shown(found[0].get("name"), LABEL_CHARS) or self.app_name

    @staticmethod
    def _candidate(window: Any, pid: int) -> bool:
        """An ordinary window of the process that is on the screen now."""
        if not isinstance(window, dict) or not _is_int(window.get("pid")) or window["pid"] != pid:
            return False
        if window.get("is_on_screen") is not True:
            return False
        if not _whole(window.get("window_id"), 2**32 - 1) or window.get("kind") is not None:
            return False                              # (a kind marks popups and indicators)
        if window.get("layer") not in (0, None) or isinstance(window.get("layer"), bool):
            return False                              # (menus and panels live on other layers)
        if window.get("minimized") is True or window.get("on_current_space") is False:
            return False
        bounds = _bounds(window.get("bounds"))
        return bounds is not None and bounds.area > 0

    def _window_request(self, dimension: int) -> dict[str, Any]:
        request = {"pid": self._pid, "window_id": self._window, "include_screenshot": True,
                   "tree_format": "elements", "max_image_dimension": dimension, "max_elements": ROWS_ASKED}
        if "timeout_ms" in self._offered.get("get_window_state", ()):
            request["timeout_ms"] = WALK_MS
        return request

    # ------------------------------------------------------------------ one answer of get_window_state
    def _read_window(self, reply: ToolReply) -> _Parsed:
        self._not_refused(reply, "reading the window")
        answer = reply.structured
        named = (answer.get("pid"), answer.get("window_id"))
        if not all(map(_is_int, named)) or named != (self._pid, self._window):
            raise ComputerError("the driver answered for another window")
        if answer.get("screenshot_frame_valid") is False or not reply.images:
            why = _slug(_dig(answer, "screenshot_error", "code")) or "no reason given"
            raise ComputerError(f"the driver sent no usable screenshot of the window ({why})")
        mime, image = reply.images[0]
        size = png_size(image)
        if mime != "image/png" or size is None:
            raise ComputerError("the driver sent a screenshot that is not a PNG")
        declared = (answer.get("screenshot_width"), answer.get("screenshot_height"))
        if not all(map(_is_int, declared)) or size != declared:
            raise ComputerError("the screenshot is not the size the driver says it is")
        width, height = size
        if max(width, height) > MAX_SIDE or width * height > MAX_PIXELS:
            raise ComputerError(f"the screenshot is larger than can be worked with ({width} x {height} pixels)")
        window = _bounds(answer.get("window_bounds"))

        complete = not (answer.get("truncated") is True or answer.get("degraded") is True
                        or answer.get("elements_complete") is False or answer.get("observations_truncated") is True)
        total, returned = answer.get("total_element_count"), answer.get("returned_element_count")
        if _is_int(total) and _is_int(returned) and returned < total:
            complete = False                          # the driver held rows back
        rows, notes = answer.get("elements"), answer.get("observations")
        if not isinstance(rows, list):                # no list of controls at all: nothing is known of the window
            rows, complete = [], False
        announced = returned if _is_int(returned) else total
        if _is_int(announced) and len(rows) < announced:
            complete = False                          # fewer rows than it says it sent, or than there are
        if notes is None:
            notes = []
        elif not isinstance(notes, list):
            notes, complete = [], False
        if len(rows) > MAX_ROWS or len(notes) > MAX_ROWS:
            rows, notes, complete = rows[:MAX_ROWS], notes[:MAX_ROWS], False

        carried = Counter(t for t in (r.get("element_token") for r in rows if isinstance(r, dict))
                          if isinstance(t, str))
        twice = {token for token, rows_with_it in carried.items() if rows_with_it > 1}
        elements: dict[str, Element] = {}
        tokens: dict[str, str] = {}
        unread: set[str] = set()
        facts = {"addressable": 0, "shown_only": 0, "secure": 0, "unnamed_text_entry": 0, "unreadable": 0,
                 "cut_short": 0}
        local = 0
        for row, addressable in [(r, True) for r in rows] + [(r, False) for r in notes]:
            if not isinstance(row, dict) or not isinstance(row.get("role"), str):
                complete = False
                facts["unreadable"] += 1
                continue
            whole = f"{_spelled(row.get('role'))} | {_spelled(row.get('subrole'))}"     # (nothing cut off)
            secure = row.get("is_password") is True or bool(_SECURE.search(whole))
            entry = bool(_TEXT_ENTRY.search(whole))
            role, sub = _line(_spelled(row.get("role"))), _line(_spelled(row.get("subrole")))
            if sub and sub != role:
                role = f"{role} ({sub})"
            label, value = row.get("label"), row.get("value")
            named_by_app = [v for v in (row.get(k) for k in ("title", "description", "placeholder", "help"))
                            if isinstance(v, str) and _line(v)]
            if entry and isinstance(label, str) and label == value and label not in named_by_app:
                label = ""                            # the driver fell back to what the field holds: never a name
            if not _line(label) and named_by_app:
                label = named_by_app[0]               # what the app calls it (a placeholder comes after the value
            if entry and not _line(label):            # in the driver's label, so a field that holds text has
                facts["unnamed_text_entry"] += 1      # lost it there)
            rect = _box(row.get("screenshot_frame"))
            if rect is None and window is not None:
                at = _box(row.get("frame"))
                rect = to_pixels(at, window, width, height) if at is not None else None
            token = row.get("element_token") if addressable else None
            if token is not None and (not isinstance(token, str) or not _TOKEN.match(token) or token in twice):
                complete = False                      # a token that is not one, or one that two rows carry: it
                facts["unreadable"] += 1              # cannot be known which of them it would act on
                token = None
            if token is None:
                local += 1
                ref = f"row{local}"
                facts["shown_only"] += 1
            else:
                ref = tokens[token] = token
                facts["addressable"] += 1
            facts["secure"] += secure
            name = _line(label)
            if len(name) > NAME_CHARS or len(role) > ROLE_CHARS:
                unread.add(ref)
                facts["cut_short"] += 1
            if secure and (rect is None or rect.area <= 0):
                complete = False                      # a password field nobody can place may lie under any point
            elements[ref] = Element(ref, _kept(role, ROLE_CHARS) or "element", _kept(name, NAME_CHARS), rect,
                                    enabled=row.get("enabled") is not False, secure=secure)

        self._frames += 1
        self.window_title = _kept(_line(answer.get("window_title")), LABEL_CHARS)
        # The app is the one that was pinned. What this answer calls it is what the frame says, so that an
        # answer which names another app is a frame of another app to whoever compares two looks.
        named_now = _kept(_line(answer.get("app_name")), LABEL_CHARS)
        capture = answer.get("capture_id")
        frame = _Frame(f"frame-{self._frames}", width, height, elements, tokens, complete, frozenset(unread),
                       capture if isinstance(capture, str) and 0 < len(capture) <= NAME_CHARS else None)
        observation = Observation(frame.frame_id, image, "image/png", width, height, tuple(elements.values()),
                                  named_now or self.app_name or None, self.window_title or None)
        facts["complete"] = complete
        return _Parsed(observation, frame, facts)

    # ------------------------------------------------------------------ one action
    async def _carry_out(self, frame: _Frame, action: Action) -> ActionResult:
        if action.kind == "wait":
            await asyncio.sleep(min(max(number(action.seconds) or 0.0, 0.0), MAX_WAIT_S))
            return ActionResult(True)
        if not isinstance(action.kind, str) or action.kind not in self.kinds:
            return ActionResult(False, UNSUPPORTED, f"this machine cannot do {_shown(action.kind, 20)!r}")
        if action.kind == "key":
            return await self._press(frame, action)
        if action.kind == "drag":
            return await self._drag(frame, action)
        # A scroll presses nothing, so it may go to a place on a frame whose list of controls is incomplete.
        aim = self._aim(frame, action, by_place=frame.complete or action.kind == "scroll")
        if aim.refused is not None:
            return aim.refused
        if self._unread_at(frame, aim):
            return ActionResult(False, UNSUPPORTED, UNREAD)
        if action.kind == "click":
            return await self._click(frame, action, aim)
        if action.kind == "scroll":
            return await self._scroll(frame, action, aim)
        return await self._type(frame, action, aim)

    def _unread_at(self, frame: _Frame, aim: _Aim) -> bool:
        return any(e.ref in frame.unread for e in self._touched(frame, aim))

    def _aim(self, frame: _Frame, action: Action, by_place: bool | None = None) -> _Aim:
        """What the action is aimed at, checked against the frame; nothing is sent for an aim that is refused.
        ``by_place``: whether a place (a bare point, or a control that has no token) may be acted on; by default
        only on a frame whose list of controls is complete."""
        by_place = frame.complete if by_place is None else by_place

        def no(code: str, why: str) -> _Aim:
            return _Aim(refused=ActionResult(False, code, why))

        if action.element is not None:
            element = frame.elements.get(action.element) if isinstance(action.element, str) else None
            if element is None:
                return no(NOT_FOUND, "the element does not belong to this frame")
            label = f'{element.role} "{element.name}"'
            token = frame.tokens.get(action.element)
            if token is not None:
                return _Aim(token=token, element=element, label=label)
            point = element.rect.center if element.rect is not None and element.rect.area > 0 else None
            if point is None or not (0 <= point[0] < frame.width and 0 <= point[1] < frame.height):
                return no(UNSUPPORTED, "this element has no place on the screenshot, so it cannot be acted on")
            if not by_place:
                return no(UNSUPPORTED, "this element can only be acted on by its place, and the list of controls "
                                       "of this window is incomplete")
            return _Aim(point=point, element=element, label=label)
        if action.point is not None:
            point = action.point if isinstance(action.point, tuple) and len(action.point) == 2 else (None, None)
            x, y = number(point[0]), number(point[1])
            if x is None or y is None or not (0 <= x < frame.width and 0 <= y < frame.height):
                return no(UNSUPPORTED, "the point is outside the window")
            if not by_place:
                return no(UNSUPPORTED, "the list of controls of this window is incomplete, so a bare point "
                                       "cannot be acted on: name an element")
            return _Aim(point=(x, y), label=f"the point ({round(x)}, {round(y)})")
        return no(UNSUPPORTED, "an action needs an element or a point to be aimed at")

    def _where(self, frame: _Frame, tool: str, aim: _Aim) -> dict[str, Any]:
        """The arguments that say where a call goes. A token names its own window; anything else names ours."""
        if aim.token is not None:
            return {"element_token": aim.token, "delivery_mode": BACKGROUND}
        where: dict[str, Any] = {"target": {"kind": "window", "pid": self._pid, "window_id": self._window},
                                 "delivery_mode": BACKGROUND}
        if aim.point is not None:
            where["x"], where["y"] = aim.point
            if (frame.capture_id is not None and "capture_id" in WANTED.get(tool, ())
                    and "capture_id" in self._offered.get(tool, ())):
                where["capture_id"], frame.capture_id = frame.capture_id, None     # good for one action
        return where

    async def _once(self, frame: _Frame, tool: str, request: dict[str, Any], said: str) -> ActionResult:
        """An action that is one request and after which the frame no longer shows what is there (a scroll, a
        key, a drag): when it was carried out the frame is used up, whatever the driver could confirm."""
        outcome = await self._send(frame, tool, request, said)
        if not outcome.ok:
            return self._told(f"{said} -> {outcome.code}", self._failed(outcome))
        frame.retired = True
        self.carried_out += 1
        return self._told(said, self._done(outcome.note))

    def _told(self, line: str, result: ActionResult) -> ActionResult:
        """Say ``line`` about an action and hand back its ``result``. The result is made by the caller before
        this is called, and the books (``carried_out``, ``uncertain``, a retired frame) with it: the telling may
        fail, and what was done must be counted all the same."""
        self._say(line)
        return result

    async def _scroll(self, frame: _Frame, action: Action, aim: _Aim) -> ActionResult:
        direction, unit, amount = action.direction, action.unit, _whole(action.amount, MAX_SCROLL)
        if direction not in SCROLL_DIRECTIONS or unit not in SCROLL_UNITS or amount is None:
            return ActionResult(False, UNSUPPORTED, "this machine cannot scroll that way")
        said = f"scroll {direction} {amount} {unit}{'' if amount == 1 else 's'} over {aim.label}"
        request = {**self._where(frame, "scroll", aim), "direction": direction, "by": unit, "amount": amount}
        return await self._once(frame, "scroll", request, said)

    async def _press(self, frame: _Frame, action: Action) -> ActionResult:
        """A key, to the window: to whatever has the keyboard focus in it. Only a combination of the key table
        is sent; the gate has said whether it needed a yes."""
        key, held = action.key, keys.ordered(action.modifiers)
        if keys.key_class(key, action.modifiers) is None or held is None:
            return ActionResult(False, UNSUPPORTED, "this is not a key this machine presses")
        request = {**self._where(frame, "press_key", _Aim()), "key": DRIVER_KEY.get(key, key)}
        if held:
            request["modifiers"] = [DRIVER_MODIFIER.get(m, m) for m in held]
        return await self._once(frame, "press_key", request, f"press {keys.spoken(key, held)}")

    def _end(self, frame: _Frame, ref: Any, point: Any) -> _Aim:
        """One end of a drag: always a place, the middle of a control standing for the control. An end that is
        refused says why; nothing is sent then."""
        aim = self._aim(frame, Action("drag", element=ref, point=point), by_place=True)
        if aim.refused is not None or aim.point is not None:
            return aim
        box = aim.element.rect if aim.element is not None else None       # a control the driver addresses
        middle = box.center if box is not None and box.area > 0 else None
        if middle is None or not (0 <= middle[0] < frame.width and 0 <= middle[1] < frame.height):
            return _Aim(refused=ActionResult(False, UNSUPPORTED, "this element has no place on the screenshot, so "
                                                                 "nothing can be dragged from or to it"))
        return _Aim(point=middle, element=aim.element, label=aim.label)

    async def _drag(self, frame: _Frame, action: Action) -> ActionResult:
        if not frame.complete:
            return ActionResult(False, UNSUPPORTED, "the list of controls of this window is incomplete, so nobody "
                                                    "knows what a drag would take hold of or where it would land")
        ends = (self._end(frame, action.element, action.point), self._end(frame, action.to_element, action.to_point))
        for end in ends:
            if end.refused is not None:
                return end.refused
        if any(self._unread_at(frame, end) for end in ends):
            return ActionResult(False, UNSUPPORTED, UNREAD)
        if any(self._secure_at(frame, end) for end in ends):
            return ActionResult(False, UNSUPPORTED, "dragging from or into a password field is never done")
        (from_x, from_y), (to_x, to_y) = ends[0].point, ends[1].point
        if abs(from_x - to_x) < 1 and abs(from_y - to_y) < 1:
            return ActionResult(False, UNSUPPORTED, "a drag needs two different places")
        request = {**self._where(frame, "drag", _Aim()), "from_x": from_x, "from_y": from_y, "to_x": to_x,
                   "to_y": to_y}
        return await self._once(frame, "drag", request, f"drag {ends[0].label} to {ends[1].label}")

    async def _click(self, frame: _Frame, action: Action, aim: _Aim) -> ActionResult:
        button, count = action.button, action.count
        if button not in ("left", "right", "middle") or _whole(count, 3) is None or (button != "left" and count > 1):
            return ActionResult(False, UNSUPPORTED, "this machine cannot click that way")
        how = {"button": button, "count": count}
        if aim.token is not None and (button, count) == ("left", 1):
            how = {}                                  # the driver's own form of a plain press of a control
        said = f"click {aim.label}"
        outcome = await self._send(frame, "click", {**self._where(frame, "click", aim), **how}, said)
        if not outcome.ok:
            return self._told(f"{said} -> {outcome.code}", self._failed(outcome))
        self.carried_out += 1
        return self._told(said, self._done(outcome.note))

    async def _type(self, frame: _Frame, action: Action, aim: _Aim) -> ActionResult:
        text = action.text
        if not isinstance(text, str) or not text or len(text) > TEXT_CHARS:
            return ActionResult(False, UNSUPPORTED, "there is no text to type, or too much of it")
        text = text.replace("\r\n", "\n").replace("\r", "\n")     # (two Returns for one line break otherwise)
        if any(ch != "\n" and unicodedata.category(ch) == "Cc" for ch in text):
            return ActionResult(False, UNSUPPORTED, "the text holds characters that cannot be typed")
        if self._secure_at(frame, aim):
            return ActionResult(False, UNSUPPORTED, "typing into a password field is never done")
        request = {**self._where(frame, "type_text", aim), "text": text}
        if "literal" in self._offered.get("type_text", ()):
            request["literal"] = True                 # typed as given: the driver trims nothing off the end
        said = f"type {len(text)} characters into {aim.label}"
        typed = await self._send(frame, "type_text", request, said)
        if not typed.ok:
            return self._told(f"{said} -> {typed.code}", self._failed(typed))
        self.carried_out += 1                         # the text is out, whatever becomes of Enter
        if not action.submit or text.endswith("\n"):
            return self._told(said, self._done(typed.note))
        if typed.effect not in ("confirmed", "unverifiable"):
            return self._told(f"{said}; Enter not pressed", self._done(f"{typed.note}; Enter was not pressed"))
        pressed = await self._send(frame, "press_key", {**self._where(frame, "press_key", _Aim(token=aim.token)),
                                                        "key": RETURN_KEY}, f"{said}; Enter")
        if pressed.ok:
            notes = [n for n in (typed.note, pressed.note and f"Enter: {pressed.note}") if n]
            return self._told(f"{said} and press Enter", self._done("; ".join(notes) or None))
        # The text went out. Whatever happened to Enter, "look again and retry" would type it a second time.
        self.uncertain += typed.note is not None or not pressed.sure
        text_was = "typed" if typed.note is None else typed.note        # (no more than the driver said of it)
        result = ActionResult(False, "enter_not_pressed" if pressed.sure else "enter_uncertain",
                              f"the text was {text_was}; Enter " + ("was not pressed" if pressed.sure
                                                                    else "may or may not have been pressed"),
                              maybe=True)
        return self._told(f"{said}; Enter -> {pressed.code}", result)

    @staticmethod
    def _touched(frame: _Frame, aim: _Aim) -> list[Element]:
        """What an aim touches: the element it names, and every element whose box holds the place it goes to (a
        control is taken by the centre of its box, as the gate takes it)."""
        point = aim.point
        if point is None and aim.element is not None and aim.element.rect is not None:
            point = aim.element.rect.center
        named = [aim.element] if aim.element is not None else []
        if point is None:
            return named
        return named + [e for e in frame.elements.values() if e.rect is not None and e.rect.contains(*point)]

    def _secure_at(self, frame: _Frame, aim: _Aim) -> bool:
        """Whether text aimed there could land in a password field: the aim is one, or lies in the box of one."""
        return any(e.secure for e in self._touched(frame, aim))

    async def _send(self, frame: _Frame, tool: str, arguments: dict[str, Any], doing: str) -> _Outcome:
        """One call that does something (``doing``: what, for the terminal). Whatever comes of it is an outcome,
        a link that closed under it too: the next look at the machine is what says that the link is gone. Only
        being stopped passes through, and since nothing after this call runs then, the books are closed here:
        the call was under way, so its effect is not known. After a halt nothing is sent: an action can be two
        requests (text, then Enter), and the halt can come under the first. The same after a close."""
        def kept_back() -> bool:
            """Asked here, and again by the session at the moment the request would be written: it may have
            waited for other requests meanwhile, and a look among them makes this frame history."""
            return self._stopped() or self._frame is not frame

        if kept_back():
            return self._withheld()
        try:
            reply = await self._session.call(tool, arguments, timeout=ACTION_TIMEOUT_S, unless=kept_back)
        except LinkError as exc:
            if exc.kind == WITHHELD:
                return self._withheld()
            if not exc.sent:
                return _Outcome(False, code="not_sent", sure=True)
            if exc.kind == RPC and exc.code in _RPC_BEFORE:
                return _Outcome(False, code="turned_down", sure=True)
            frame.retired = True
            code = {CLOSED: LINK_CLOSED, TIMEOUT: "no_answer", RPC: "driver_error"}.get(exc.kind, "unreadable")
            return _Outcome(False, code=code)
        except BaseException:
            frame.retired = True
            self.uncertain += 1
            self._say(f"{doing} -> stopped while it was under way")
            raise
        outcome = self._outcome(reply)
        if not (outcome.ok and outcome.effect == "confirmed") and not outcome.sure:
            frame.retired = True
        return outcome

    @staticmethod
    def _outcome(reply: ToolReply) -> _Outcome:
        answer = reply.structured
        said = answer.get("effect")
        effect = said if isinstance(said, str) else None
        # An effect that is there and cannot be read says nothing, least of all that nothing was sent.
        unread = said is not None and effect is None
        reason = (_slug(answer.get("reason")) or _slug(_dig(answer, "refusal", "reason"))
                  or _slug(_dig(answer, "error", "reason")))
        if reply.is_error or answer.get("status") in ("refused", "failed"):
            code = _code(answer) or "refused"
            sure = not unread and (effect == "refused" or (effect is None and answer.get("status") == "refused")
                                   or (effect is None and code in _BEFORE_DELIVERY))
            return _Outcome(False, code=code, sure=sure, reason=reason)
        if effect == "refused":
            return _Outcome(False, code=_code(answer) or "refused", sure=True, reason=reason)
        if effect == "confirmed" or effect in NOTES:
            return _Outcome(True, effect=effect)
        return _Outcome(False, code="unreadable")     # no effect named: never counted as done

    def _done(self, note: str | None) -> ActionResult:
        """The result of an action that was carried out, with what could not be confirmed about it."""
        self.uncertain += note is not None
        return ActionResult(True, None, note)

    def _failed(self, outcome: _Outcome) -> ActionResult:
        """The result of a call that failed: its code, and whether anything can have been sent."""
        self.uncertain += not outcome.sure
        code = outcome.code or "refused"
        if outcome.sure and code in _LOOK_AGAIN:
            code = STALE_FRAME
        elif outcome.sure and code in _USER_FIRST:
            code = USER_BUSY
        elif code == "invalid_arguments":
            code = UNSUPPORTED
        why = f" ({outcome.reason})" if outcome.reason else ""     # the driver's own code for it, never its words
        return ActionResult(False, code, (NOTHING_SENT if outcome.sure else MAYBE) + why, maybe=not outcome.sure)


def _stacking(window: dict[str, Any]) -> int | None:
    """How near the front a window is, when the driver can tell."""
    rank = window.get("z_index")
    return rank if _is_int(rank) else None


def _window_facts(window: dict[str, Any]) -> dict[str, Any]:
    """What a listed window is like, without its title."""
    def plain(value: Any) -> Any:
        return value if isinstance(value, (bool, int)) or value is None else _shown(value, 40)

    bounds = _bounds(window.get("bounds"))
    return {"keys": sorted(_shown(k, ROLE_CHARS) for k in window if isinstance(k, str))[:40],
            "size": [bounds.w, bounds.h] if bounds is not None else None,
            **{k: plain(window.get(k)) for k in ("is_on_screen", "layer", "z_index", "kind", "on_current_space",
                                                 "minimized")}}


# ---------------------------------------------------------------- looking only
class _Timed:
    """A session that notes how long each of its calls took: ``took``, a tool and its milliseconds, in order."""

    def __init__(self, session: McpSession):
        self._session = session
        self.took: list[dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)

    async def call(self, tool: str, arguments: dict[str, Any], **how: Any) -> ToolReply:
        began = time.monotonic()
        try:
            return await self._session.call(tool, arguments, **how)
        finally:
            self.took.append({"tool": _shown(tool, ROLE_CHARS), "ms": round((time.monotonic() - began) * 1000, 1)})


async def probe(session: McpSession, app: str, listing: Mapping[str, Any]) -> tuple[dict[str, Any], bytes | None]:
    """Look at one window of ``app`` without sending any input, and say what was found: the record, and the
    window's screenshot when there was one. The record holds structure and geometry, never a name, a title or a
    value (those are in the picture only). It also says which of the kinds of action that a driver may or may
    not have this one has, and how long each call of the probe took. A step that fails ends the probe;
    ``error`` then says why."""
    problems, offered = check_tools(listing)
    timed = _Timed(session)
    record: dict[str, Any] = {
        "driver": dict(session.server),
        "tools_offered": sorted(_shown(name, ROLE_CHARS) for name in listing)[:200],
        "missing": problems,
        "arguments": {tool: {"offered": tool in listing,
                             "needed_and_missing": [n for n in names if n not in offered.get(tool, ())],
                             "optional_and_offered": [n for n in WANTED.get(tool, ()) if n in offered.get(tool, ())],
                             "names": sorted(offered.get(tool, ()))[:80]}
                      for tool, names in NEEDED.items()},
        # What is missing here is no error: the machine then lacks that kind of action, and only that kind.
        "optional": {kind: {"tool": tool, "offered": tool in listing,
                            "missing": [n for n in names if n not in offered.get(tool, ())]}
                     for kind, (tool, names) in OPTIONAL.items()},
        "kinds": [] if problems else list(kinds_offered(offered)),    # (a driver that is not fit offers none)
        "took_ms": timed.took,                        # every call of the probe, in order (filled in as it goes)
        "error": None,
    }
    if problems:
        record["error"] = "the driver does not offer what is needed: " + "; ".join(problems)
        return record, None
    computer = DriverComputer(timed, app, offered=offered, dimensions=DIMENSIONS[:1])
    image: bytes | None = None
    try:
        try:
            await computer._pin()
        finally:
            record["choice_of_window"] = computer.pin_facts
        reply = await timed.call("get_window_state", computer._window_request(DIMENSIONS[0]),
                                 timeout=OBSERVE_TIMEOUT_S)
        answer = reply.structured
        image = reply.images[0][1] if reply.images else None
        record["window_state"] = _facts(answer, reply, image)
        parsed = computer._read_window(reply)
        record["frame"] = {**parsed.facts, "width": parsed.frame.width, "height": parsed.frame.height,
                           "title_chars": len(computer.window_title)}
        lock = await timed.call("screen_lock", {}, timeout=STATUS_TIMEOUT_S)
        record["lock"] = {"is_error": lock.is_error, "state": _shown(lock.structured.get("state"), 20),
                          "screen_locked": lock.structured.get("screen_locked") is True}
    except ComputerError as exc:
        record["error"] = str(exc)
    except LinkError as exc:
        record["error"] = str(computer._gone(exc, "probing"))
    return record, image


def _facts(answer: dict[str, Any], reply: ToolReply, image: bytes | None) -> dict[str, Any]:
    """What one window observation looked like on the wire, without anything the window said."""
    def plain(value: Any) -> Any:
        return value if isinstance(value, (bool, int)) or value is None else number(value)

    def dicts(value: Any) -> list[dict[str, Any]]:
        return [r for r in value if isinstance(r, dict)] if isinstance(value, list) else []

    def sides(box: Rect | None) -> list[float] | None:
        return [box.x, box.y, box.w, box.h] if box is not None else None

    size = png_size(image) if image is not None else None
    window = _bounds(answer.get("window_bounds"))
    rows, notes = dicts(answer.get("elements")), dicts(answer.get("observations"))
    compared = differing = 0
    worst = 0.0
    for row in rows[:MAX_ROWS]:
        given, at = _box(row.get("screenshot_frame")), _box(row.get("frame"))
        if given is None or at is None or window is None or size is None:
            continue
        mine = to_pixels(at, window, *size)
        if mine is None:
            continue
        off = max(abs(mine.x - given.x), abs(mine.y - given.y), abs(mine.w - given.w), abs(mine.h - given.h))
        compared += 1
        differing += off > 1
        worst = max(worst, off)

    def converted(at: Rect | None) -> list[float] | None:
        if at is None or window is None or size is None:
            return None
        return sides(to_pixels(at, window, *size))

    def row_facts(row: dict[str, Any]) -> dict[str, Any]:
        at = _box(row.get("frame"))
        return {"role": _shown(row.get("role"), ROLE_CHARS), "subrole": _shown(row.get("subrole"), ROLE_CHARS),
                "keys": sorted(_shown(k, ROLE_CHARS) for k in row if isinstance(k, str))[:40],
                "enabled": plain(row.get("enabled")), "is_password": plain(row.get("is_password")),
                "has_token": isinstance(row.get("element_token"), str),
                "label_is_value": isinstance(row.get("label"), str) and row.get("label") == row.get("value"),
                "name_chars": len(row["label"]) if isinstance(row.get("label"), str) else 0,
                "frame": sides(at), "screenshot_frame": sides(_box(row.get("screenshot_frame"))),
                "converted": converted(at)}

    return {
        "keys": sorted(_shown(k, ROLE_CHARS) for k in answer if isinstance(k, str))[:120],
        "is_error": reply.is_error,
        "code": _code(answer),
        "window_bounds": sides(window),
        "coordinate_frame": _shown(answer.get("coordinate_frame"), 20),
        "screenshot": {"declared": [plain(answer.get("screenshot_width")), plain(answer.get("screenshot_height"))],
                       "png": list(size) if size else None, "bytes": len(image) if image is not None else 0,
                       "mime": _shown(reply.images[0][0], 40) if reply.images else "",
                       "scale": plain(answer.get("screenshot_scale")), "frame_scale": plain(answer.get("frame_scale")),
                       "original": [plain(answer.get("screenshot_original_width")),
                                    plain(answer.get("screenshot_original_height"))],
                       "frame_valid": plain(answer.get("screenshot_frame_valid"))},
        "snapshot_id": isinstance(answer.get("snapshot_id"), str),
        "capture_id": isinstance(answer.get("capture_id"), str),
        "counts": {"elements": len(rows), "observations": len(notes),
                   "total_element_count": plain(answer.get("total_element_count")),
                   "returned_element_count": plain(answer.get("returned_element_count"))},
        "flags": {k: plain(answer.get(k)) for k in ("truncated", "degraded", "elements_complete",
                                                    "observations_truncated")},
        "conversion": {"compared": compared, "differing_by_more_than_1px": differing, "largest_difference": worst},
        "rows": [row_facts(r) for r in rows[:40]],
        "shown_only_rows": [row_facts(r) for r in notes[:20]],
    }


__all__ = ["DIMENSIONS", "DriverComputer", "NEEDED", "NOT_DONE", "OPTIONAL", "WANTED", "check_tools",
           "kinds_offered", "lacking", "png_size", "probe", "to_pixels"]
