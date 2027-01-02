"""The executor itself: the backend ``cua_runner``.

To ``AgentTaskHost`` it is a backend like the others (sessions, ``prompt``, events, ``cancel``,
``respond_permission``). Behind that it owns one machine (a ``Computer``) and runs one turn at a time on it: a desk
has one screen and one pair of hands, so a prompt that arrives while a turn is running is refused, whichever
session it is for. A session keeps what it was asked and what it did, so a follow-up after a finished turn goes on
from there.

One step of a turn:

1. *Look.* Ask the machine whether the user has taken it over; if so nothing is sent until they are done (or the
   turn fails after ``pause_timeout_s``). Then take a new frame.
2. *Decide.* One model call, one decision (``actions.py``). An unusable answer is never carried out; two in a row
   end the turn. The machine says which kinds of action it can carry out (``types.kinds_of``); what it says at
   the start of a step is what the model is offered, what its answer is read against and what the gate allows,
   in that step.
3. *Gate.* ``risk.py`` says whether the action may go ahead, needs the user's yes, or is never done.
4. *Ask* (commit actions only). A request is parked with the permission broker and announced as a
   ``permission_request`` event. Only a one-time approval lets the action through, and only if the screen is still
   the one that was asked about when the answer arrives: the machine is looked at again, and when the window or any
   element has changed (for a bare point: anything in the picture) the approval is dropped and the model decides
   afresh. A denial ends the turn. No answer in time ends it as failed. An action that needed a yes needs a new one
   every time; a repeat says so in its title. A drag is asked about with both of its places and goes ahead only
   when both are what they were. A key has no place: its question names the window and says that the key goes to
   whatever has the keyboard focus, and the approval holds while the window and its elements are what they were
   (the picture may differ: what has the focus cannot be seen in it anyway).
5. *Act*, on the frame the decision (or the approval) was checked against. ``stale_frame`` is answered by looking
   again and trying once more if the target is still there (after an approval: under the same condition as in 4).
6. *Settle*, then start over.

When the model says the task is finished, the screen is looked at once more and a second model call checks the
claim. A claim the check rejects goes back into the history; after ``verify_rejections`` of them the turn fails
and says that completion could not be confirmed.

Five things change how a step spends its time. Each is off unless it is asked for, and with all of them off a
step is the six points above and nothing else:

* *A machine that says "paused" in its look* (its promise ``pause_in_look``, see ``types.py``) is not asked for
  its status before every look. It is asked while a pause lasts. A pause of such a machine begins at its first
  sign, wherever that is seen (a look that says "paused", an action answered with ``user_busy``), and ends with
  the first look that is taken again: it is said once and has one deadline. A look that says "paused" between
  an approval and its action drops the approval; after ``stale_frame`` there is no second try; while the screen
  settles, settling ends. The next step then waits for the person. Before a check of completion the pause is
  waited out and the look is taken again.
* *Watching the screen settle* (``settle_watch``). After an action that was carried out, the loop does not
  sleep ``settle_s`` blindly: it waits ``settle_floor_s`` and looks, at most ``settle_looks`` times. A look that
  shows the same screen as the look before it, and not the screen the action was sent on, ends the pause and is
  the next step's frame. Otherwise the whole pause passes as before (``_watch``).
* *An action that finishes the task* (``expect_done``). The model may say so with the action. When that action
  was carried out and the machine had nothing to add, the next frame goes to the check directly, with the
  model's sentence as what is checked: one model call fewer than deciding ``done`` first. A check that says no
  puts a line into the history, and the next step looks at the screen for itself. That is not a rejected claim
  (``verify_rejections``) and no decision (``max_steps``), and no second expectation is acted on in that turn.
* *A mark on the start of every request* (``Profile.cache_prefix``, see ``model.py``).
* *A second, faster model* (``fast_model``) for the steps that are routine. The main model decides a step alone
  when the last action that was sent left the screen as it was, or when the check has just said no. Otherwise
  the fast model is asked first, and its answer stands only if it is ``done``, which the main model checks, or
  an action the gate classes as navigation that is not the last action that was sent. Any other answer is
  dropped whole: no line in the history, nothing remembered, no count against any budget but ``max_steps``,
  which counts every decision that is asked for. The main model then decides that step. When the answer that
  was dropped was a commit and the main model proposes the same operation on that frame as normal, it stays a
  commit.

A step's record in the trace says where its time went: every model request with what it was for (``decide``,
``fast``, ``verify``), its model, latency, usage and the prompt tokens read from the endpoint's cache (a failed
request with the kind of its failure); how often the machine was asked for its status and looked at; how long
settling took and whether the screen settled; whether an expectation was checked; and why a step went to the
main model (``escalated``).

Events are read through ``events()``: every call is a reader of its own that gets every event emitted after it was
made, of one session or (without a session) of all. A reader made after an event misses it, so make it before
prompting, as the host does. Readers end when their session is dropped or the backend is closed.

A turn always ends with exactly one event, ``turn_complete`` or ``turn_error``, and nothing of that turn follows
it. Stopping a turn (``cancel``, ``close``) sends no further action, drops an action that was decided but not yet
handed to the machine, withdraws a parked request, and says so when an action was already under way. A stopped
turn is over when its task has let go of the machine, not when the stop was asked for: until then the backend is
busy and takes no other prompt, so two turns never have the machine at once. A machine that does not give up an
action when asked keeps the backend busy for as long, but the turn does nothing more once the action returns: it
is checked before every wait and before every request. ``close`` waits ``close_wait_s`` for such a machine, then
ends the turn's events anyway.

Budgets: model decisions (``max_steps``), one deadline for everything a turn waits for (``max_seconds``), failed
actions in a row, and the same action on a screen that does not change.

What is kept out of events and of the session history: screenshots, the text that was typed, and whatever a model
provider sent back with an error. The model's own words (notes, progress, summaries, reasons) may repeat what was
typed, so any run of ``SCRUB_RUN`` characters they share with it is cut out, as is the whole of a shorter text.
That is a filter, not a guarantee: a paraphrase gets through, and so does a typed text of fewer than
``SCRUB_SHORTEST`` characters, which cannot be told from ordinary words. A session remembers the last
``TYPED_KEPT`` typed texts for this; older ones are no longer looked for. Names of elements are not scrubbed
either, and that is a decision, not an omission: when the screen itself shows what was typed as the name of
something (a message that was sent), a confirmation or a step about that element names it as the screen does,
because a person who is asked for a yes has to be able to see what it is for.

An action the machine had in hand when the turn ended (stopped, out of time, or the machine failed) may or may not
have happened. The terminal event says so, the session history keeps a line about it, and when it needed a yes a
later repeat is announced as a repeat.

Billing: an endpoint called with an API key is billed by use, so the backend refuses to be built for one unless
``allow_api_key_billing`` is given. It reports no ``is_api_key_billing`` of its own: the host's subscription rule
is about agents that could run on a subscription and stays as it is for those.
"""

from __future__ import annotations

import asyncio
import bisect
import collections
import contextlib
import dataclasses
import hashlib
import itertools
import logging
import secrets
import time
from array import array
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any

from alicization.harness.backends.types import (BackendCapabilities, BackendEvent, BackendSession, PermissionDetails,
                                                 PermissionOption, PreflightReport, Receipt)
from alicization.harness.cua import NAME, RunnerSettings
from alicization.harness.cua.actions import (NAME_CHARS, Decision, action_point, drop_point, element_label,
                                             elements_at, find_element, index_elements, led_by, one_line,
                                             path_key, path_words, place_label, sendable, shown_window,
                                             target_label, window_label)
from alicization.harness.cua.keys import spoken
from alicization.harness.cua.model import DECIDE, FAST, VERIFY, CallInfo, CuaModel, ModelError, Profile, cached_tokens
from alicization.harness.cua.risk import COMMIT, NAVIGATE, REFUSED, REJECTED, Verdict, classify
from alicization.harness.cua.types import (BASE_KINDS, MENU_LABEL_CHARS, STALE_FRAME, UNSUPPORTED, USER_BUSY,
                                           Action, ActionResult, Computer, ComputerError, ComputerPaused,
                                           ComputerStatus, Element, Observation, Rect, Window, frame_faulty,
                                           frame_too_large, kinds_of, promises_pause)
from alicization.harness.llm import LLMConfig
from alicization.harness.permissions import PermissionBroker, ResolveResult

log = logging.getLogger(__name__)

INSTRUCTION_CHARS = 4000
INSTRUCTIONS_KEPT = 10
TYPED_KEPT = 20        # typed texts a session keeps looking for in what the model says (the newest)
SCRUB_RUN = 12         # a run this long shared with typed text is taken to be the typed text
SCRUB_SHORTEST = 4     # typed text shorter than this is not looked for
MACHINE_CHARS = 200    # what a machine says about its own failure, or about an action it carried out
MENU_CHARS = 800       # ... and about a menu label that is not there: the titles that are
_OPTIONS = (PermissionOption("allow_once", "Allow once", "allow_once"),
            PermissionOption("reject_once", "Deny", "reject_once"))
USAGE_FIELDS, USAGE_NAME_CHARS = 40, 40             # of what an endpoint reports as used: how much of it is kept
# What getting a step's frame took, when nothing had to be asked of the machine for it.
_NOTHING_ASKED = {"status_ms": 0.0, "look_ms": 0.0, "status_asked": 0, "looks": 0}


class _End(Exception):
    """The turn is over: carries the terminal event."""

    def __init__(self, typ: str, **kw: Any):
        super().__init__(typ)
        self.typ, self.kw = typ, kw


@dataclass
class _Session:
    info: BackendSession
    history: collections.deque[str]
    instructions: list[str] = field(default_factory=list)
    committed: set[tuple[Any, ...]] = field(default_factory=set)   # commit actions carried out, or perhaps so
    typed: list[_Typed] = field(default_factory=list)   # what was typed: scrubbed from whatever is said about it
    steps: int = 0                       # numbering of the history's step lines, across turns
    used: int = 0                        # order of last use: the idle session used longest ago is dropped first


@dataclass
class _Job:
    ref: str
    session: _Session
    deadline: float
    task: asyncio.Task[None] | None = None
    finished: bool = False               # its terminal event is out
    cancelled: bool = False              # a stop was asked for; it is over when its task has ended
    cancel_detail: str | None = None     # what the machine was doing when the stop was asked for
    in_flight: str | None = None         # the note of an action the machine is carrying out right now
    look_s: float = 0.0                  # how long the last look of this turn took
    status_s: float = 0.0                # how long the last question about the machine's status took
    pause_until: float | None = None     # when the pause that is under way has lasted too long (None: none is)
    pause_said: bool = False             # the user has been told that the turn waits for them
    announced: set[str] = field(default_factory=set)   # requests whose end has been said


def _window_of(windows: tuple[Window, ...], ref: str | None) -> Window | None:
    """The window of this ref among those a frame lists."""
    return next((w for w in windows if w.ref == ref), None)


def _what(action: Action, target: Element | None, end: Element | None = None,
          windows: tuple[Window, ...] = ()) -> str:
    """What an action does, in words that do not hold the text typed. ``end``: what a drag is let go at.
    ``windows``: those of the frame it was decided on, to name the one that is to be looked at."""
    if action.kind == "window":
        to = _window_of(windows, action.window)
        return "look at " + (window_label(to) if to is not None else "another window")
    if action.kind == "menu":
        return f'choose "{path_words(action.path)}" from the menu bar'
    where = target_label(target, action.point)
    if action.kind == "scroll":
        amount = f"{action.amount} {action.unit}" + ("" if action.amount == 1 else "s")
        return f"scroll {action.direction} {amount} " + (f"over {where}" if target is not None else where)
    if action.kind == "key":
        return "press " + (spoken(action.key, action.modifiers) if action.key else "a key")
    if action.kind == "drag":
        return f"drag {place_label(target, action.point)} to {place_label(end, action.to_point)}"
    if action.kind == "click":
        verb = "click"
        if action.button == "right":
            verb = "right-click"
        elif action.count == 2:
            verb = "double-click"
        return f"{verb} {where}"
    if action.kind == "type":
        return f"type {len(action.text or '')} characters into {where}" + (" and press Enter" if action.submit else "")
    if action.kind == "wait":
        return f"wait {action.seconds:g} s"
    return action.kind


def _this_window(obs: Observation) -> str:
    """The window a frame shows, for a question: named, and marked when another listed window reads the same."""
    now = shown_window(obs)
    if now is None:
        return ""
    alike = sum(one_line(w.title, NAME_CHARS) == one_line(now.title, NAME_CHARS) for w in obs.windows)
    return window_label(now) + (f" (one of {alike} with that title)" if alike > 1 else "")


def _asked(action: Action, what: str, obs: Observation) -> str:
    """The words of a question about an action. A key has no place on the screen, so its question says where it
    goes: to whatever has the keyboard focus, in the window that is named as far as the machine names it. A menu
    command is the app's, and is asked about by its path. Where the app has more than one window, every other
    question says which window it is about."""
    if action.kind == "menu":
        app = one_line(obs.app, NAME_CHARS) if obs.app else ""
        return f"choose {path_words(action.path)} from the menu bar" + (f' of "{app}"' if app else "")
    if action.kind != "key":
        # (several windows: those the frame lists and those it says it left out)
        window = _this_window(obs) if len(obs.windows) + max(0, obs.more_windows) > 1 else ""
        return f"{what} in {window}" if window else what
    title, app = (one_line(name, NAME_CHARS) if name else "" for name in (obs.title, obs.app))
    window = f' in the window "{title}"' if title else ""          # (a title of blanks names nothing)
    app = (" of " if window else " in ") + app if app else ""
    return f"{what}{window}{app}: the key goes to whatever has the keyboard focus there"


def _fold(text: str) -> str:
    """Lower case, character for character (so positions in the result are positions in ``text``)."""
    return "".join(c.lower() if len(c.lower()) == 1 else c for c in text)


@dataclass(frozen=True)
class _Typed:
    """What is kept of a text that was typed, to find it again in what a model says: not the text, but a mark for
    every stretch of ``run`` characters of it (on one line, lower case). Eight bytes a stretch, so the longest
    text a step may type costs some 80 kB, and a session's ``TYPED_KEPT`` of them under 2 MB."""

    run: int
    marks: array                                     # the hashes of its stretches, sorted

    @classmethod
    def of(cls, text: str) -> "_Typed | None":
        line = _fold(" ".join(text.split()))
        if len(line) < SCRUB_SHORTEST:
            return None
        run = min(len(line), SCRUB_RUN)
        return cls(run, array("q", sorted({hash(line[i:i + run]) for i in range(len(line) - run + 1)})))

    def has(self, stretch: str) -> bool:
        mark = hash(stretch)
        at = bisect.bisect_left(self.marks, mark)
        return at < len(self.marks) and self.marks[at] == mark


def _scrub(text: str, typed: list[_Typed]) -> str:
    """``text`` without what was typed. The words come from a model and have been put on one line and shortened
    since, so the typed text is looked for on one line too, and a long enough part of it counts: every stretch
    of ``text`` that some typed text also has is cut out. One pass over ``text`` per typed text and one lookup
    per position, so the cost is a few milliseconds at most, however long the typed texts were (this runs on the
    event loop the voice path uses)."""
    low, cut = _fold(text), bytearray(len(text))
    for t in typed:
        for i in range(len(low) - t.run + 1):
            if t.has(low[i:i + t.run]):
                cut[i:i + t.run] = b"\x01" * t.run
    if not any(cut):
        return text
    kept = ("[text]" if marked else "".join(c for c, _ in group)
            for marked, group in itertools.groupby(zip(text, cut, strict=True), key=lambda pair: pair[1]))
    return "".join(kept)


def _plain(text: str, typed: list[_Typed], limit: int = MACHINE_CHARS) -> str:
    """What a machine said, fit to be shown and kept: one printable line of at most ``limit`` characters,
    without what was typed. That is looked for twice. First in the machine's words on one line, which is how a
    typed text is remembered (it may hold characters that are not printable: the joiner inside an emoji). Then in
    the line as it is shown, because making it printable and closing up its spaces can put a typed text back
    together (a line break or an escape character where the text had a space)."""
    line = _scrub(" ".join(text[:4 * limit].split()), typed)
    line = " ".join("".join(ch if ch.isprintable() else " " for ch in line).split())
    return one_line(_scrub(line, typed), limit)


def _roughly(spot: tuple[float, float] | None) -> tuple[Any, ...]:
    return (round(spot[0] / 10), round(spot[1] / 10)) if spot is not None else ()


def _place(el: Element | None, point: tuple[float, float] | None) -> tuple[Any, ...]:
    """One end of a drag, for telling two drags apart: what is there by role and name, and roughly where (the
    point given, else the middle of the element). Both, because two drags along one slider differ only in where."""
    spot = point
    if spot is None and el is not None and el.rect is not None:
        spot = el.rect.center
    return (el.role if el is not None else None, el.name if el is not None else None, *_roughly(spot))


def _key(action: Action, target: Element | None, end: Element | None = None,
         window: str | None = None) -> tuple[Any, ...]:
    """What makes two actions "the same": kind, target (by role and name, else by a coarse position), how. For a
    scroll the how is direction, amount and unit; for a key, the key and its modifiers (which are kept in one
    order); a drag is told by both of its places, in their order. ``window``: the window of the frame the action
    was decided on, by its ref and not by its title: the same click in two windows is two actions. A look at
    another window is told by the window it goes to, a menu command by its path as titles are compared."""
    where: tuple[Any, ...]
    if action.kind == "drag":
        where = _place(target, action.point)
    elif target is not None and target.name.strip():
        where = (target.role, target.name)
    else:                                            # nothing to call it by: its role and roughly where it is
        spot = target.rect.center if target is not None and target.rect is not None else action.point
        where = (target.role if target is not None else None, *_roughly(spot))
    text_hash = hashlib.sha1(action.text.encode()).hexdigest() if action.text else None
    drop = _place(end, action.to_point) if action.kind == "drag" else None
    return (action.kind, where, action.button, action.count, action.submit, text_hash,
            action.direction, action.amount, action.unit, action.key, action.modifiers, drop,
            window, action.window, path_key(action.path))


def _operation(action: Action, elements: tuple[Element, ...]) -> tuple[Any, ...]:
    """What an action comes to on the frame it was decided on: its kind, where it lands (the pixel of its point
    or of its element's centre, and of the other end of a drag) and how. Two answers to one frame that come to
    the same are the same operation, however each of them named its target; two controls of one name are not."""
    def at(point: tuple[float, float] | None, ref: str | None) -> Any:
        return (round(point[0]), round(point[1])) if point is not None else ref

    return (action.kind, at(action_point(action, elements), action.element),
            at(drop_point(action, elements), action.to_element), action.button, action.count, action.submit,
            action.text, action.direction, action.amount, action.unit, action.key, action.modifiers,
            action.window, path_key(action.path))


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 1)


def _counts(usage: Any, depth: int = 3) -> dict[str, Any]:
    """What an endpoint reported as used, as far as it is numbers: counts, a cost, a yes or no, and groups of
    these under short names. Whatever else it put there is left out of the trace: a string can hold anything a
    provider chose to send back."""
    if not isinstance(usage, dict) or depth <= 0:
        return {}
    kept: dict[str, Any] = {}
    for name, value in list(usage.items())[:USAGE_FIELDS]:
        if not isinstance(name, str) or len(name) > USAGE_NAME_CHARS:
            continue
        if isinstance(value, (bool, int, float)):
            kept[name] = value
        elif isinstance(value, dict) and (inner := _counts(value, depth - 1)):
            kept[name] = inner
    return kept


def _add_check_look(rec: dict[str, Any], took: dict[str, Any]) -> None:
    """Add to a step's record what the frame for its check took: the look's time, and the questions and looks."""
    rec.update(check_look_ms=took["look_ms"], looks=rec["looks"] + took["looks"],
               status_asked=rec["status_asked"] + took["status_asked"])


def _call_record(info: CallInfo) -> dict[str, Any]:
    """One request to the model, for the trace: what it was for and of which model, how long it took, what the
    endpoint reported as used, how much of the prompt it read from its cache (None: it did not say), and for a
    request that failed the kind of failure."""
    rec = {"latency_ms": round(info.latency_ms, 1), "usage": _counts(info.usage),
           "role": info.role, "model": info.model, "cached_tokens": cached_tokens(info.usage)}
    if info.error is not None:
        rec["error"] = info.error
    return rec


def _names(action: Action, obs: Observation, drop: bool = False) -> list[tuple[str, str, bool, bool]]:
    """What an action touches in a frame, by sort: the element it names and everything under its point, the
    disabled ones too (the gate looks at those as well). ``drop``: at the place a drag is let go at."""
    point = drop_point(action, obs.elements) if drop else action_point(action, obs.elements)
    under = elements_at(point, obs.elements, usable_only=False)
    named = find_element(obs.elements, action.to_element if drop else action.element)
    return sorted((e.role, e.name, e.secure, e.enabled) for e in led_by(named, under))


def _twin(was: Element, old: Observation, new: Observation, usable: bool = True) -> Element | None:
    """The element of ``new`` that ``was`` (an element of ``old``) is now, or None when there is none that can be
    used. Elements of one sort (same role, name and password flag: two "Delete" buttons, an icon in front of a
    picture, a node and its parent) cannot be told apart by their boxes: a list that moved, or gained an item,
    puts another row's button where this one was. So nothing about the sort may have changed: there are as many
    of them as before, and the one at the same place in their order is it, if it is still where the old one was
    (its box overlaps the old one; where the old one had none, it has none either). In every other case there
    is no telling, and no telling is answered with None, never with a guess such as the nearest, the only one
    that overlaps, or the one that overlaps most.

    ``usable`` is false for a scroll, the one action that may be aimed at a disabled control. Its twin has to be
    what the old one was in that as well: disabled still, or usable still."""
    def alike(e: Element) -> bool:
        return (e.role, e.name, e.secure) == (was.role, was.name, was.secure)

    def box(e: Element) -> Rect | None:              # (an empty box says as little as none)
        return e.rect if e.rect is not None and e.rect.area > 0 else None

    def still_there(e: Element) -> bool:
        return box(e) is None if box(was) is None else box(e) is not None and e.rect.overlaps(was.rect)

    before = [e for e in old.elements if alike(e)]
    now = [e for e in new.elements if alike(e)]
    place = next((i for i, e in enumerate(before) if e is was), None)
    if place is None or len(now) != len(before) or not still_there(now[place]):
        return None
    found = now[place]                               # (never the next best: that is another control)
    fits = found.enabled if usable else found.enabled == was.enabled
    return found if fits else None


def _same_target(action: Action, old: Observation, new: Observation) -> Action | None:
    """The action re-aimed at ``new`` when that frame still shows what it was aimed at in ``old``, else None.
    An element is the same when role, name and being a password field are, it can still be used (under a scroll:
    it is usable or disabled as it was), and the boxes overlap (``_twin`` picks among look-alikes), and the
    elements under its centre are the same too. A point is the same when the elements under it are, usable or not,
    and, where none is known, when the screenshot is unchanged.
    Nothing is the same in another window: the application, the window title and the size of the picture must be
    the ones it was aimed in, and where the machine knows its windows, the window itself by its ref: two windows
    that read alike in everything are two windows.
    That is everything the gate looks at; ``_reaim`` asks the gate again all the same.

    A look at another window is the same while it is asked from the same window and the window it goes to is
    still listed as it was, by title and kind. A menu command is the same while the frame shows the same window
    with the same menu bar.

    A drag has two places, and each has to be the same in this sense. A key has none. What it is aimed at is
    the window as a whole, so it is the same while the window and every element in it are what and where they
    were, whether it was asked about or not."""
    if action.kind == "wait":
        return action
    if action.kind == "window":
        if (old.app, old.window) != (new.app, new.window):
            return None
        to, now = _window_of(old.windows, action.window), _window_of(new.windows, action.window)
        if to is None or now is None:
            return None
        return action if (to.title, to.kind) == (now.title, now.kind) else None
    if ((old.app, old.title, old.width, old.height, old.window)
            != (new.app, new.title, new.width, new.height, new.window)):
        return None
    if action.kind == "menu":
        return action if old.menus == new.menus else None
    if action.kind == "key":
        return action if _described(old) == _described(new) else None
    aimed = action
    for end in ("element", "to_element"):            # (only a drag has the second)
        ref = getattr(action, end)
        if ref is not None:
            was = find_element(old.elements, ref)
            now = _twin(was, old, new, usable=action.kind != "scroll") if was is not None else None
            if now is None:
                return None
            aimed = dataclasses.replace(aimed, **{end: now.ref})
    for drop in (False, True) if action.kind == "drag" else (False,):
        before = _names(action, old, drop)
        if before != _names(aimed, new, drop):
            return None
        if not before and old.image != new.image:
            return None
    return aimed


def _described(obs: Observation) -> list[tuple[Any, ...]]:
    """Everything the element list says about a frame, in its order."""
    return [(e.role, e.name, e.secure, e.enabled, e.rect) for e in obs.elements]


def _same_screen(one: Observation, other: Observation) -> bool:
    """Whether two frames show the same screen: the same window of the same size, the same picture byte for byte,
    and the same elements in the same order with the same boxes. Refs are not looked at: every frame has its
    own. Nothing here ranks or comes close: a screen that differs in anything that is known of it is another."""
    return ((one.app, one.title, one.width, one.height, one.window)
            == (other.app, other.title, other.width, other.height, other.window)
            and one.image == other.image and _described(one) == _described(other))


def _in_window(obs: Observation, was: Window | None) -> dict[str, Any]:
    """What a step's record says of the window it was decided on, where the machine knows its windows: its ref
    and kind, how many windows the frame listed (and how many more the machine said there were), and whether it
    is another window than the step before was decided on. Nothing for a machine that knows one screen."""
    now = shown_window(obs)
    if now is None:
        return {}
    seen: dict[str, Any] = {"window": now.ref, "window_kind": now.kind, "windows": len(obs.windows)}
    if obs.more_windows > 0:
        seen["windows_unlisted"] = obs.more_windows
    if was is not None and was.ref != now.ref:
        seen["window_changed"] = True
    return seen


def _by_point(action: Action) -> bool:
    """Whether a place of the action was given as a point: nothing but the picture says what is there."""
    if action.kind in ("wait", "key", "window", "menu"):
        return False
    return action.element is None or (action.kind == "drag" and action.to_element is None)


def _reaim(action: Action, old: Observation, new: Observation, declared: str, verdict: Verdict,
           kinds: Collection[str] = BASE_KINDS) -> Action | None:
    """``_same_target``, and the gate asked again on the new frame: the action goes ahead only when the gate says
    of it what it said before. Whatever was approved, or was about to be retried, was an action the gate let
    through as it then was.

    An approval is for the screen the user was asked about, as far as it is known here: it holds only while every
    element is what and where it was (a list that moved by a row, or a question in a dialog that now names
    another file, leaves the button's own role, name and box as they were). For a bare point the elements say
    little about what is drawn there, so the screenshot has to be the same too, byte for byte. (A real desktop
    changes all the time, a clock is enough: there this will need to be narrowed to the window or the region
    around the target, and until then an approval that meets a changed screen is asked for again.) A drag with
    either place given as a point is held to the picture in the same way. A key is not: it has no place, and the
    picture does not show what has the keyboard focus, which its question said."""
    aimed = _same_target(action, old, new)
    if aimed is None or classify(aimed, new.elements, declared, kinds).cls != verdict.cls:
        return None
    if verdict.cls == COMMIT:
        if _described(old) != _described(new):
            return None
        if _by_point(aimed) and old.image != new.image:
            return None
    return aimed


def second_model_problem(cfg: LLMConfig, fast_model: Any) -> str | None:
    """What is wrong with naming ``fast_model`` beside the model of ``cfg``, in words, or None. The second model
    is reached at the same endpoint with the same extra body, and the extra body is merged over the model's
    name: one that names a model would send every request to that one."""
    if fast_model is None:
        return None
    if not isinstance(fast_model, str) or not fast_model.strip() or fast_model != fast_model.strip():
        return "the fast model must be given by its name"
    if fast_model == cfg.model:
        return "the fast model is the main model: name another one, or none"
    if "model" in (cfg.extra_body or {}):
        return "with a fast model, the extra body must not name a model: it is merged over the model's name"
    return None


class CuaRunnerBackend:
    """See the module docstring. ``computer``: the machine. ``llm``: the model endpoint (an ``LLMConfig`` or what
    ``LLMConfig.from_dict`` takes). ``broker``: the permission broker to park requests with (the registry's shared
    one, so a panel shows them; its own when none is given). ``transport``: an ``httpx`` transport, for tests.
    ``trace``: set it to a list and every model step appends a record (the development command does). A record
    also says how long the step's question to the machine, its look at it and its action took (``status_ms``,
    ``look_ms``, ``act_ms``; ``check_look_ms`` for the look before a claim of completion is checked): durations
    and nothing else."""

    name = NAME

    def __init__(self, computer: Computer, llm: LLMConfig | dict[str, Any] | str, *,
                 profile: Profile | None = None, settings: RunnerSettings | None = None,
                 allow_api_key_billing: bool = False, broker: PermissionBroker | None = None,
                 transport: Any = None, fast_model: str | None = None):
        cfg = llm if isinstance(llm, LLMConfig) else LLMConfig.from_dict(llm)
        if cfg.api_key_env and not allow_api_key_billing:
            raise ValueError(f"the model endpoint for {NAME} is called with an API key ({cfg.api_key_env}) and "
                             "billed by use; pass allow_api_key_billing=True to accept that")
        fast_model_problem = second_model_problem(cfg, fast_model)
        if fast_model_problem:
            raise ValueError(fast_model_problem)
        self.computer = computer
        self.settings = settings or RunnerSettings()
        self.model = CuaModel(cfg, profile, transport)
        self.fast = self.model.named(fast_model) if fast_model is not None else None
        self._sleep: Any = asyncio.sleep             # how the loop waits (a pause, the settling of the screen)
        self.broker = broker or PermissionBroker(timeout_s=self.settings.permission_timeout_s)
        self.trace: list[dict[str, Any]] | None = None
        self._sessions: dict[str, _Session] = {}
        self._readers: list[_Stream] = []
        self._job: _Job | None = None
        self._ids = itertools.count(1)
        self._uses = itertools.count(1)
        self._closed = False

    # ------------------------------------------------------------------ what the host asks of a backend
    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(steering="none", image_input=False, permission_forwarding=True)

    async def preflight(self) -> PreflightReport:
        return PreflightReport(backend=self.name, protocol_version=0, agent_info={"model": self.model.cfg.model},
                               agent_capabilities={}, auth_methods=[], capabilities=self.capabilities(), pid=None)

    async def create_session(self, cwd: str | None = None) -> BackendSession:
        if self._closed:
            raise RuntimeError(f"{self.name} is closed")
        idle = sorted((s for s in self._sessions.values() if not self._runs(s)), key=lambda s: s.used)
        while len(self._sessions) >= self.settings.max_sessions and idle:
            gone = idle.pop(0)
            del self._sessions[gone.info.id]         # its id is unknown from now on, and its readers are done
            for reader in [r for r in self._readers if r.session_id == gone.info.id]:
                reader.end()
        s = _Session(BackendSession(id=f"cua-{secrets.token_hex(6)}", backend=self.name, cwd=cwd or ""),
                     history=collections.deque(maxlen=self.settings.history_max), used=next(self._uses))
        self._sessions[s.info.id] = s
        return s.info

    def _of(self, session: Any) -> _Session | None:
        return self._sessions.get(session.id if isinstance(session, BackendSession) else session)

    def _runs(self, s: _Session | None) -> bool:
        return s is not None and self._job is not None and self._job.session is s

    def sessions(self) -> list[dict[str, Any]]:
        return [{"id": sid, "state": "busy" if self._runs(s) else "idle"} for sid, s in self._sessions.items()]

    def is_busy(self, session: Any) -> bool:
        return self._runs(self._of(session))

    def events(self, session: Any = None) -> "_Stream":
        """A reader of the events of one session, or of every session when none is given. It gets what is emitted
        from now on. A session this backend does not know (never made, or dropped) has no events: its reader ends
        at once, as does any reader made after ``close``."""
        if session is None:
            return _Stream(self, None, live=not self._closed)
        s = self._of(session)
        sid = s.info.id if s is not None else session.id if isinstance(session, BackendSession) else str(session)
        return _Stream(self, sid, live=s is not None and not self._closed)

    async def prompt(self, session: Any, text: str) -> Receipt:
        s = self._of(session)
        if s is None or self._closed:
            return Receipt("rejected", note="unknown session")
        if self._job is not None:
            return Receipt("rejected", note="the computer is busy with another task")
        text = (text or "").strip()
        if not text:
            return Receipt("rejected", note="empty instruction")
        s.instructions.append(sendable(str(text)[:INSTRUCTION_CHARS]))
        del s.instructions[:-INSTRUCTIONS_KEPT]
        s.used = next(self._uses)
        job = self._job = _Job(f"{self.name}-job-{next(self._ids)}", s,
                               deadline=time.monotonic() + self.settings.max_seconds)
        # said here, not in the task: a turn that is stopped before its first step still starts before it ends
        self._emit(job, "turn_started")
        job.task = asyncio.get_running_loop().create_task(self._run(job))
        job.task.add_done_callback(lambda _task: self._ended(job))   # (also when it never got to run)
        return Receipt("accepted", job_ref=job.ref, session_id=s.info.id)

    async def cancel(self, session: Any, job_ref: str | None = None) -> str:
        job = self._job
        if job is None or job.session is not self._of(session) or (job_ref and job.ref != job_ref):
            return "not_found"
        self._stop(job)
        return "stopping"

    async def respond_permission(self, request_id: str, decision: str) -> ResolveResult:
        """Answer one of this backend's requests. The broker is shared with other backends (and may be with
        another one of this kind): only a request of one of our own sessions is ours."""
        pending = self.broker.get(request_id)
        if pending is None or pending.backend != self.name or pending.session_id not in self._sessions:
            return ResolveResult("not_found", request_id)
        return self.broker.resolve(request_id, decision)

    async def close(self) -> None:
        self._closed = True
        job = self._job
        try:
            if job is not None:
                self._stop(job)
                if job.task is not None:             # (``wait`` leaves the task alone when ``close`` is cancelled)
                    await asyncio.wait({job.task}, timeout=self.settings.close_wait_s)
        finally:
            if job is not None:
                self._ended(job)                     # said here if the task has not: it was not waited for longer
            for reader in list(self._readers):       # after the last event of the last turn
                reader.end()
            with contextlib.suppress(Exception):
                await self.computer.close()

    # ------------------------------------------------------------------ events and the end of a turn
    def _emit(self, job: _Job, typ: str, **kw: Any) -> None:
        if job.finished:                             # nothing of a turn follows its terminal event
            return
        ev = BackendEvent(typ, self.name, job.session.info.id, job.ref, **kw)
        for reader in list(self._readers):
            if reader.session_id in (None, ev.session_id):
                reader.queue.put_nowait(ev)

    def _finish(self, job: _Job, typ: str, **kw: Any) -> None:
        """The one terminal event of a job, and the moment the machine is free again. Whatever comes second is
        dropped. A turn that was asked to stop ends as stopped, whatever else it was about to say."""
        if job.finished:
            return
        if job.cancelled:
            typ, kw = "turn_error", {"error": "cancelled", "stop_reason": "cancelled", "detail": job.cancel_detail}
        self._emit(job, typ, **kw)
        job.finished = True
        if self._job is job:
            self._job = None

    def _ended(self, job: _Job) -> None:
        """The job's task is done. Normally it has said how the turn ended; if not (it was stopped before its
        first step), this says it."""
        self._finish(job, "turn_error", error="cancelled", stop_reason="cancelled", detail=job.cancel_detail)

    def _resolved(self, job: _Job, pending: Any) -> None:
        res = pending.resolution
        if res is None or pending.request_id in job.announced:
            return
        job.announced.add(pending.request_id)
        self._emit(job, "permission_resolved", request_id=pending.request_id, decision=res.decision,
                   outcome=res.outcome, option_id=res.option_id, by_us=res.by_us, reason=res.reason)

    def _stop(self, job: _Job) -> None:
        """Ask a turn to end. This does not end it: its terminal event comes, and the machine is free, when its
        task has unwound (``_run``, ``_ended``). Until then nothing else may use the machine."""
        if job.finished:
            return
        job.cancelled = True
        if job.in_flight and job.cancel_detail is None:
            job.cancel_detail = f"stopped while an action was being carried out: {job.in_flight}"
        for pending in self.broker.withdraw(backend=self.name, session_id=job.session.info.id,
                                            reason="the task was stopped"):
            self._resolved(job, pending)
        if job.task is not None:                     # (asked again when ``_stop`` is: the first may have been eaten)
            job.task.cancel()                        # nothing further is sent to the machine or the model

    @staticmethod
    def _remember_typed(s: _Session, text: str | None) -> None:
        """Keep what is needed to find a typed text again; the newest ``TYPED_KEPT`` stay."""
        typed = _Typed.of(text) if text else None
        if typed is not None and typed not in s.typed:
            s.typed.append(typed)
            del s.typed[:-TYPED_KEPT]

    async def _look(self, job: _Job, count: dict[str, Any]) -> Observation:
        """A frame from the machine. One that is too large to be worked on from this event loop ends the turn.
        A machine that promises to say so raises ``ComputerPaused`` when the person has it. The look is counted
        in ``count`` when it is handed to the machine, whatever comes of it."""
        async def look() -> Observation:
            count["looks"] += 1
            return await self.computer.observe()

        began = time.monotonic()
        obs: Observation = await self._machine(job, look(), looking=True)
        job.look_s = time.monotonic() - began
        too_large = frame_too_large(obs.image, obs.elements)
        if too_large:
            raise _End("turn_error", error=f"the computer sent a frame that is too large to work with ({too_large})")
        faulty = frame_faulty(obs)
        if faulty:
            raise _End("turn_error", error=f"the computer sent a frame that cannot be worked with ({faulty})")
        return obs

    def _record(self, **rec: Any) -> dict[str, Any]:
        """Add a step to the trace (when one is kept). The step is returned so that its outcome can be filled in
        later: a step that the turn's end cut short is then in the trace all the same, with its model call."""
        if self.trace is not None:
            self.trace.append(rec)
        return rec

    async def _bounded(self, job: _Job, aw: Any) -> Any:
        """Await something a turn waits for: not once the turn was asked to stop (a cancellation can be eaten by
        what it interrupts, so the request is looked at here too), and never past the turn's deadline."""
        left = job.deadline - time.monotonic()
        if job.cancelled or left <= 0:
            if asyncio.iscoroutine(aw):
                aw.close()                           # never started
            raise self._stopped() if job.cancelled else self._out_of_time()
        try:
            async with asyncio.timeout(left) as scope:
                return await aw
        except TimeoutError:
            if not scope.expired():
                raise                                # a timeout of what was awaited, not the turn's deadline
            raise self._out_of_time() from None

    @staticmethod
    def _stopped() -> _End:
        return _End("turn_error", error="cancelled", stop_reason="cancelled")

    def _out_of_time(self) -> _End:
        return _End("turn_error", error=f"time budget exhausted ({self.settings.max_seconds:g} s)")

    async def _machine(self, job: _Job, aw: Any, looking: bool = False) -> Any:
        """Await the machine. Whatever it raises ends the turn, said as the machine's failure: in the machine's
        own words when it gave some (``ComputerError``), by the type of the exception otherwise. One thing is
        passed on as it is: ``ComputerPaused`` from a look (``looking``) of a machine that promises to say
        "paused" there."""
        try:
            return await self._bounded(job, aw)
        except (_End, asyncio.CancelledError):
            raise
        except ComputerError as exc:
            if looking and isinstance(exc, ComputerPaused) and promises_pause(self.computer):
                raise
            said = _plain(str(exc), job.session.typed) or "no reason given"
            raise _End("turn_error", error=f"the computer failed: {said}") from None
        except Exception as exc:  # noqa: BLE001 - a machine is somebody else's code
            log.exception("%s: the computer failed", self.name)
            raise _End("turn_error", error=f"the computer failed ({type(exc).__name__})") from None

    # ------------------------------------------------------------------ one turn
    async def _run(self, job: _Job) -> None:
        try:
            await self._turn(job)
        except asyncio.CancelledError:
            self._ended(job)
            raise
        except _End as end:
            self._finish(job, end.typ, **end.kw)
        except ModelError as exc:
            self._finish(job, "turn_error", error=str(exc))
        except Exception as exc:  # noqa: BLE001 - whatever went wrong ends the turn with one event
            log.exception("%s turn failed", self.name)
            self._finish(job, "turn_error", error=f"the executor failed ({type(exc).__name__})")

    def _say_paused(self, job: _Job) -> None:
        """One progress event per pause, however the machine reported it (its status, a look, a refused action)."""
        if not job.pause_said:
            job.pause_said = True
            self._emit(job, "progress", summary="paused: the user is using the computer")

    async def _status(self, job: _Job, count: dict[str, Any]) -> ComputerStatus:
        """The machine's status; a machine that is not connected ends the turn, whenever that is noticed. The
        question is counted in ``count`` when it is handed to the machine, whatever comes of it."""
        async def ask() -> ComputerStatus:
            count["status_asked"] += 1
            return await self.computer.status()

        began = time.monotonic()
        status = await self._machine(job, ask())
        job.status_s = time.monotonic() - began
        if not status.connected:
            raise _End("turn_error", error="the computer is not connected")
        return status

    def _sign(self, job: _Job) -> None:
        """A sign that the person has the machine. The first one of a pause announces it and starts its one
        deadline; the pause lasts until ``_resumed``, whatever says in between that it is over."""
        self._say_paused(job)
        if job.pause_until is None:
            job.pause_until = time.monotonic() + self.settings.pause_timeout_s

    async def _pause(self, job: _Job) -> None:
        """The person has the machine: wait one poll, if the pause has not lasted too long."""
        cfg = self.settings
        self._sign(job)
        left = job.pause_until - time.monotonic()
        if left <= 0:
            raise _End("turn_error", error=f"the user kept using the computer for more than "
                                           f"{cfg.pause_timeout_s:g} s; stopped")
        await self._bounded(job, self._sleep(min(cfg.pause_poll_s, left)))

    @staticmethod
    def _resumed(job: _Job) -> None:
        """A pause is over: the next one is said again, and the model is told that the screen may have changed."""
        job.pause_until = None
        job.pause_said = False
        job.session.history.append("(paused while the user was using the computer; the screen may have changed)")

    async def _frame(self, job: _Job, carried: Observation | None, took: dict[str, Any],
                     ask: bool = True) -> Observation:
        """The frame a step works on. What it took to get it is written into ``took`` as it happens, so that it
        is known when the turn ends here too: how long the first question about the person and the look took,
        and how many of each there were.

        A machine that does not promise to say "paused" in its look is asked for its status first (``ask``: at
        the top of a step, every time; not before the look for a check of completion, which is a look of that
        step). One that does promise is asked only while a pause lasts: after a look that said "paused", or an
        action it answered with ``user_busy``. ``carried``: a frame that was taken while the screen settled; it is the
        step's frame unless the person has taken the machine meanwhile.

        While the person has the machine nothing is sent to it but the question whether they still do. For a
        machine without the promise a pause begins when its status says so and ends when its status says it is
        over. For one with the promise it begins at its first sign, wherever that was seen, and ends with the
        first look that is taken again. Until then it is one pause, with one announcement and one deadline
        (``pause_timeout_s``), even when the status says "free" and the look says "paused" in turn."""
        promised = promises_pause(self.computer)
        while True:
            if (ask and not promised) or job.pause_until is not None:
                first, asked = not took["status_asked"], time.monotonic()
                status = await self._status(job, took)
                if first:                            # (the cost of asking on a step where nobody was in the way)
                    took["status_ms"] = _ms(time.monotonic() - asked)
                if status.paused:
                    carried = None                   # what was seen before the person took over is history
                    await self._pause(job)
                    continue
                if job.pause_until is not None and not promised:
                    self._resumed(job)
            if carried is not None:
                return carried
            began = time.monotonic()
            try:
                obs = await self._look(job, took)
            except ComputerPaused:
                await self._pause(job)
                continue
            took["look_ms"] = _ms(time.monotonic() - began)
            if job.pause_until is not None:
                self._resumed(job)
            return obs

    async def _again(self, job: _Job, rec: dict[str, Any]) -> Observation | None:
        """One more look within a step (after an approval, after ``stale_frame``, while the screen settles), or
        None when the machine says that the person has it: whatever waited for that look is dropped then. The
        pause has begun, and the next step waits for the person."""
        try:
            return await self._look(job, rec)
        except ComputerPaused:
            self._sign(job)
            return None

    async def _model(self, job: _Job, calls: list[dict[str, Any]], model: CuaModel, role: str, aw: Any) -> Any:
        """Await a call of ``model``. Its record goes to ``calls``: also that of a call that failed, and that of
        one the end of the turn cut off (a stop, the deadline), which was sent and of which nothing more is
        known."""
        began = time.monotonic()
        sent = not job.cancelled and job.deadline > began
        try:
            result, info = await self._bounded(job, aw)
        except ModelError as exc:
            if exc.info is not None:
                calls.append(_call_record(exc.info))
            raise
        except (_End, asyncio.CancelledError):
            if sent:
                calls.append(_call_record(CallInfo(_ms(time.monotonic() - began), {}, role, model.cfg.model,
                                                   "unfinished")))
            raise
        calls.append(_call_record(info))
        return result

    async def _check(self, job: _Job, rec: dict[str, Any], frame: Observation, claim: str, *,
                     expected: bool = False) -> tuple[bool, str]:
        """Ask the main model whether ``frame`` shows the task finished, for a claim (``done``) or for what an
        action was expected to finish. Whether it does, and the check's reason; both go into the step's record
        with the call."""
        s = job.session
        check = await self._model(job, rec["calls"], self.model, VERIFY, self.model.verify(
            list(s.instructions), list(s.history), frame, claim, expected=expected))
        why = _scrub(check.reason, s.typed)
        rec.update(verified=check.complete, reason=why)
        return check.complete, why

    def _routine(self, answer: Decision, obs: Observation, kinds: Collection[str],
                 prior: tuple[Any, ...] | None) -> tuple[str | None, tuple[Any, ...] | None]:
        """Whether the fast model's answer may stand: (why not, or None when it may; the operation it asked for
        when that was a commit). It stands when it is ``done``, which the main model checks, or an action the
        gate classes as navigation that is not the last action that was sent. Whether to give up, whether something
        needs the user's yes, what to say to a refusal and whether there is something to wait for are the main
        model's to decide. Nothing is done here but asking the gate: an answer that does not stand leaves no
        mark."""
        if answer.kind == "done":
            return None, None
        if answer.kind != "action":
            return ("gave_up" if answer.kind == "fail" else "unusable"), None
        verdict = classify(answer.action, obs.elements, answer.risk, kinds)
        if verdict.cls == COMMIT:
            return "commit", _operation(answer.action, obs.elements)
        if verdict.cls in (REFUSED, REJECTED):
            return "not_allowed", None
        if verdict.cls != NAVIGATE:
            return "not_navigation", None
        return ("repeat" if _key(answer.action, verdict.target, verdict.end, obs.window) == prior else None), None

    def _out_of_steps(self) -> _End:
        return _End("turn_error", error=f"step budget exhausted ({self.settings.max_steps} steps)")

    async def _decide(self, job: _Job, obs: Observation, index: dict[str, Element], kinds: Collection[str],
                      alone: str | None, prior: tuple[Any, ...] | None, took: dict[str, Any], spent: int,
                      was: Window | None = None, known: frozenset[str] | None = None,
                      ) -> tuple[Decision, list[dict[str, Any]], dict[str, Any], tuple[Any, ...] | None, int]:
        """The decision of one step: the decision, the records of the requests it took, why it is the main
        model's when a fast model could have made it (``{"escalated": why}``), the action the fast model called
        a commit, and how many decisions were asked for (each counts toward ``max_steps``, of which ``spent``
        are used).

        A step is the main model's when the executor itself can tell that it is not routine: before asking
        (``alone``: the last action changed nothing on the screen, or the check has just said no), or from the
        fast model's answer, which is then dropped whole (``_routine``). When the turn ends in here (a request
        that fails, the budget between the two requests, a stop), the step is in the trace with the requests
        that were sent. ``was`` and ``known``: the window of the frame the last decision was asked on, and the
        refs of the windows that frame listed."""
        cfg, s = self.settings, job.session
        calls: list[dict[str, Any]] = []
        said_so: dict[str, Any] = {}
        tightened: tuple[Any, ...] | None = None
        asked = 0
        kind = "unfinished"

        def ask(model: CuaModel, role: str) -> Any:
            return self._model(job, calls, model, role, model.decide(
                list(s.instructions), list(s.history), obs, index, kinds, expect=cfg.expect_done, role=role,
                was=was, seen=known))

        try:
            if self.fast is not None:
                why_not = alone
                if why_not is None:
                    asked += 1
                    try:
                        answer = await ask(self.fast, FAST)
                    except ModelError:
                        why_not = "call_failed"
                    else:
                        why_not, tightened = self._routine(answer, obs, kinds, prior)
                        if why_not is None:
                            return answer, calls, said_so, None, asked
                said_so["escalated"] = why_not
                if spent + asked >= cfg.max_steps:
                    kind = "discarded"
                    raise self._out_of_steps()
            asked += 1
            decision = await ask(self.model, DECIDE)
        except ModelError:                           # (of the main model: the fast model's is dealt with above)
            self._record(kind="model_error", calls=calls, **took, **said_so)
            raise
        except (_End, asyncio.CancelledError):
            self._record(kind=kind, calls=calls, **took, **said_so)
            raise
        return decision, calls, said_so, tightened, asked

    async def _turn(self, job: _Job) -> None:
        cfg, s = self.settings, job.session
        decisions = invalid_run = error_run = rejections = same = 0
        last: tuple[Any, ...] | None = None
        carried: Observation | None = None           # a frame taken while the screen settled: the next step's
        sent_on: Observation | None = None           # the frame the last action was sent on
        prior: tuple[Any, ...] | None = None         # the last action that was sent
        unsure = False                               # the check has just said no to a claim or an expectation
        pending: tuple[str, str, dict[str, Any]] | None = None     # an expectation that waits for its check
        expect_rejected = False                      # an expectation was rejected: no other is acted on
        was: Window | None = None                    # the window of the frame the last decision was asked on
        known: frozenset[str] | None = None          # ... and the refs of the windows that frame listed
        swings, swung = 0, None                      # looks carried out between one pair of windows, in a row
        kinds = kinds_of(self.computer)              # one answer for the model, the parser and the gate, and
                                                     # the same for the whole turn: the functions do not change
        while True:
            if pending is None and decisions >= cfg.max_steps:
                raise self._out_of_steps()
            took: dict[str, Any] = dict(_NOTHING_ASKED)
            try:
                obs = await self._frame(job, carried, took)
            except (_End, asyncio.CancelledError):   # no frame, no step: what was asked for it is kept all the same
                if pending is not None:
                    _add_check_look(pending[2], took)
                elif took["status_asked"] or took["looks"]:
                    self._record(kind="no_frame", **took)
                raise
            carried = None
            if pending is not None:
                # The action before this look was said to finish the task, and was carried out: the check is
                # asked on this frame, which was taken after it.
                (claim, shown, acted), pending = pending, None
                acted["expected"] = True
                _add_check_look(acted, took)
                complete, why = await self._check(job, acted, obs, claim, expected=True)
                if complete:
                    s.history.append(f"(finished: {shown})")
                    raise _End("turn_complete", stop_reason="end_turn", summary=shown or "done")
                # A no. The check took its time, so the step that follows looks for itself, like any other.
                expect_rejected = unsure = True
                s.history.append(f"(this step was expected to finish the task, but a check of the screen "
                                 f"disagreed: {why}; call `done` when the task is finished)")
                continue
            index = index_elements(obs, self.model.profile.max_elements)
            took.update(_in_window(obs, was))        # (nothing where the machine knows one screen)
            # Not routine, as far as the executor can tell by itself: the last action that was sent left the
            # screen as it was, or the check has just said no.
            alone: str | None = None
            if sent_on is not None and _same_screen(sent_on, obs):
                alone = "stalled"
            elif unsure:
                alone = "check_rejected"
            unsure = False
            decision, calls, said_so, tightened, asked = await self._decide(job, obs, index, kinds, alone, prior,
                                                                            took, decisions, was, known)
            # What the model has now seen. Looks in between (while the screen settles, after a yes) are not
            # decisions and leave both as they are.
            was, known = shown_window(obs), (frozenset(w.ref for w in obs.windows) if obs.windows else None)
            decisions += asked
            if decision.dropped:
                s.history.append(f"({decision.dropped} more function calls in the same answer were ignored: "
                                 "one step at a time)")
            said = _scrub(decision.text, s.typed)   # the model's own words, without what was typed
            if decision.kind == "invalid":
                invalid_run += 1
                s.history.append(f"(unusable answer, nothing was done: {said})")
                self._record(kind="invalid", note=said, calls=calls, **took, **said_so)
                if invalid_run >= cfg.invalid_decisions:
                    raise _End("turn_error", error=f"the model gave {invalid_run} unusable answers in a row ({said})")
                continue
            invalid_run = 0
            if decision.kind == "fail":
                self._record(kind="fail", note=said, calls=calls, **took, **said_so)
                raise _End("turn_error", error=said)
            if decision.kind == "done":
                rec = self._record(kind="done", note=said, verified=False, reason="not checked", calls=calls,
                                   **took, **said_so)
                more: dict[str, Any] = dict(_NOTHING_ASKED)
                try:
                    fresh = await self._frame(job, None, more, ask=False)
                finally:
                    _add_check_look(rec, more)
                complete, why = await self._check(job, rec, fresh, decision.text)
                if complete:
                    s.history.append(f"(finished: {said})")
                    raise _End("turn_complete", stop_reason="end_turn", summary=said or "done")
                rejections += 1
                unsure = True
                s.history.append(f"(said to be finished, but a check of the screen disagreed: {why})")
                if rejections >= cfg.verify_rejections:
                    raise _End("turn_error", detail=f"claimed: {said}",
                               error=f"could not confirm that the task was finished: {why}")
                continue

            action: Action = decision.action
            self._remember_typed(s, action.text)
            declared = decision.risk
            verdict = classify(action, obs.elements, declared, kinds)
            key = _key(action, verdict.target, verdict.end, obs.window)
            if tightened is not None and declared != "commit" and _operation(action, obs.elements) == tightened:
                # The fast model's answer to this frame was this very operation, and it was a commit. A commit
                # can only be added, whoever says so: the main model's "normal" does not take the question to
                # the user away.
                declared = "commit"
                verdict = classify(action, obs.elements, declared, kinds)
            what = _what(action, verdict.target, verdict.end, obs.windows)
            if action.kind == "menu":                # the labels are the model's words: what was typed is
                what = _scrub(what, s.typed)         # kept out of them as out of its notes (not out of the
            note = _scrub(decision.note, s.typed)    # question to the user, who has to see what it is for)
            seen = (key, hashlib.sha1(obs.image).hexdigest())
            same = same + 1 if seen == last else 1
            last = seen
            # Looking back and forth between two windows is the same step tried again, though every look shows
            # another picture: it is counted by the pair of windows, and only looks that were carried out
            # count. (Once there and back, to read something, is ordinary; after the third in a row the model
            # is told, the fifth ends the turn.)
            pair = frozenset((obs.window, action.window)) if action.kind == "window" else None
            swing = swings + 1 if pair is not None and pair == swung else 1
            rec = self._record(kind=action.kind,
                               target=element_label(verdict.target) if verdict.target is not None else None,
                               note=note, risk=verdict.cls, calls=calls, result="unfinished", **took, **said_so)
            if action.text:
                rec["text_len"] = len(action.text)
            if action.kind == "scroll":
                rec.update(direction=action.direction, amount=action.amount, unit=action.unit)
            elif action.kind == "key":
                rec.update(key=action.key, modifiers=list(action.modifiers))
            elif action.kind == "drag":
                rec["end"] = element_label(verdict.end) if verdict.end is not None else None
            elif action.kind == "menu":
                rec["path"] = [_scrub(one_line(label, MENU_LABEL_CHARS), s.typed) for label in action.path]
            elif action.kind == "window":
                to = _window_of(obs.windows, action.window)
                rec["to"] = one_line(to.title, NAME_CHARS) if to is not None else None
            if same >= cfg.stuck_fail:
                rec["result"] = "stuck"
                raise _End("turn_error", error=f"stuck: the same step was tried {same} times and the screen did "
                                               f"not change ({what})")
            if pair is not None and swing >= cfg.stuck_fail:
                rec["result"] = "stuck"
                raise _End("turn_error", error=f"stuck: a look between the same two windows was asked for "
                                               f"{swing} times and nothing was done in between ({what})")
            if verdict.cls in (REFUSED, REJECTED):
                s.history.append(f"(not done: {what}: {verdict.reason})")
                rec["result"] = verdict.cls
                continue
            if verdict.cls == COMMIT:
                rec["result"] = "not_approved"
                await self._approve(job, _asked(action, what, obs), key, verdict)
                rec["result"] = "unfinished"
                fresh = await self._again(job, rec)
                if fresh is None:
                    s.history.append(f"(approved, but the user took the computer over before it was done, so "
                                     f"nothing was done: {what})")
                    rec["result"] = "approval_paused"
                    continue
                aimed = _reaim(action, obs, fresh, declared, verdict, kinds)
                if aimed is None:
                    s.history.append(f"(approved, but the screen changed before it was done, so nothing was done: "
                                     f"{what})")
                    rec["result"] = "approval_stale"
                    continue
                action, obs = aimed, fresh
            if job.cancelled:
                raise self._stopped()                # decided, not handed over: dropped
            commit_key = key if verdict.cls == COMMIT else None
            began = time.monotonic()
            result = await self._dispatch(job, action, obs, note, what, commit_key)
            rec["act_ms"] = _ms(time.monotonic() - began)
            sent_on, prior = obs, key
            if result.code == STALE_FRAME and not result.maybe:
                # The machine has moved on and nothing was done: look again, try once more.
                fresh = await self._again(job, rec)
                aimed = _reaim(action, obs, fresh, declared, verdict, kinds) if fresh is not None else None
                if aimed is not None and not job.cancelled:
                    began = time.monotonic()
                    result = await self._dispatch(job, aimed, fresh, note, what, commit_key)
                    rec["act_ms"] = round(rec["act_ms"] + _ms(time.monotonic() - began), 1)
                    sent_on = fresh
            s.steps += 1
            outcome = rec["result"] = "ok" if result.ok else result.code or "error"
            seen = _plain(result.message or "", s.typed,
                          MENU_CHARS if action.kind == "menu" and not result.ok else MACHINE_CHARS)
            if seen:                                 # what the machine could say about it (its effect was not
                rec["effect"] = seen                 # verified; nothing was sent; it may or may not have happened):
            said = f" ({seen})" if seen else ""      # the model reads it on its next step
            if verdict.cls == COMMIT and (result.ok or result.maybe):
                s.committed.add(key)                 # done, or perhaps done: asking for it again says so
            if result.ok:
                error_run = 0
                job.pause_said = False
                s.history.append(f"{s.steps}. {what} ({note}) -> ok{said}")
                self._emit(job, "activity", kind="tool", text=note, tool_status="completed")
                if decision.progress:
                    self._emit(job, "progress", summary=_scrub(decision.progress, s.typed))
            else:
                error_run += 1
                if outcome == USER_BUSY:             # not carried out: the next step asks and waits for the user
                    if promises_pause(self.computer):
                        self._sign(job)              # (for a machine that is asked every time, the pause begins
                    else:                            # when its status says so)
                        self._say_paused(job)
                s.history.append(f"{s.steps}. {what} ({note}) -> failed: {outcome}{said}")
                self._emit(job, "activity", kind="tool", text=note, tool_status="failed")
                if error_run >= cfg.action_errors:
                    raise _End("turn_error", error=f"the last {error_run} actions failed ({outcome})")
            if pair is not None and result.ok:
                swings, swung = swing, pair
                if swings == cfg.stuck_hint:
                    s.history.append("(the look has gone back and forth between the same two windows and nothing "
                                     "was done in between; do something in a window before looking at the other "
                                     "again)")
            elif pair is None and action.kind != "wait" and (result.ok or result.maybe):
                swings, swung = 0, None              # something was done in a window, or perhaps
            if same == cfg.stuck_hint and not (pair is not None and result.ok):    # (a look that went to the
                # other window did change what is shown)
                s.history.append("(the screen has not changed after this step; do not repeat it, try another way)")
            if (cfg.expect_done and decision.expect and not expect_rejected and result.ok
                    and result.message is None):
                # Carried out, and the machine had nothing to add (not "sent, effect not verified", not "only
                # partly done"): the next frame goes to the check, not to another decision.
                pending = (decision.expect, _scrub(decision.expect, s.typed), rec)
            carried = await self._settle(job, rec, sent_on, result.ok)

    async def _settle(self, job: _Job, rec: dict[str, Any], sent_on: Observation, sent: bool) -> Observation | None:
        """Let the screen come to rest after an action: ``settle_s``, or less when watching shows that it has
        (``_watch``). Returns the frame that showed it, for the next step, or None: the next step looks.
        ``sent``: the action was carried out. One that was not leaves nothing to watch for (it may have been
        refused because the person has the machine), and one that may have been is perhaps still under way on
        the machine: for both the pause is the plain one."""
        cfg = self.settings
        if cfg.settle_s <= 0:
            return None
        began = time.monotonic()
        try:
            if cfg.settle_watch and sent:
                return await self._watch(job, rec, sent_on, began)
            await self._bounded(job, self._sleep(cfg.settle_s))
            return None
        finally:
            rec["settle_ms"] = _ms(time.monotonic() - began)

    async def _watch(self, job: _Job, rec: dict[str, Any], sent_on: Observation, began: float) -> Observation | None:
        """Look at the screen while it settles, and hand back the frame that shows it settled: the same screen as
        in the look before it, and not the screen the action was sent on. The second half matters: an app that is
        slow to react shows the old screen twice, and a model that is shown it would do the action again.

        The first look comes after ``settle_floor_s``, and the floor is waited again between two looks. There are
        at most ``settle_looks`` of them, none is started once ``settle_s`` has passed, and none that is not
        expected to be back by then, going by how long the last look of this turn took: watching must not make
        a step longer than the pause it replaces. A machine that is asked for its status before a look is asked
        before these looks too: a look at a locked screen is a failure there, and a pause is not. The question
        takes time like the look, so there has to be room for both, going by how long the last question took,
        and when the answer is back the room for the look is measured again: a question that was slow this time
        is not followed by a look. When the screen has not settled, the rest of ``settle_s`` is waited and None
        is returned, and the next step looks as it would have. A screen that never shows the same picture twice
        (a caret that blinks, a clock) therefore costs what it costs without watching."""
        cfg = self.settings
        rec.update(settle_looks=0, settled=False)
        asked_first = not promises_pause(self.computer)

        def left() -> float:
            return cfg.settle_s - (time.monotonic() - began)

        def room(needed: float) -> bool:
            return 0 < left() >= needed

        await self._bounded(job, self._sleep(min(cfg.settle_floor_s, cfg.settle_s)))
        previous: Observation | None = None
        looks_before = rec["looks"]
        while rec["settle_looks"] < cfg.settle_looks and room(job.look_s + (job.status_s if asked_first else 0)):
            if asked_first:
                if (await self._status(job, rec)).paused:
                    return None                      # the person has the machine: the next step waits for them
                if not room(job.look_s):
                    break                            # the question took what was left for the look
            try:
                frame = await self._again(job, rec)
            finally:                                 # only looks that were handed to the machine count
                rec["settle_looks"] = rec["looks"] - looks_before
            if frame is None:                        # (the same, said by the look of a machine that promised to)
                return None
            if previous is not None and _same_screen(previous, frame) and not _same_screen(sent_on, frame):
                rec["settled"] = True
                return frame
            previous = frame
            if left() > 0:
                await self._bounded(job, self._sleep(min(cfg.settle_floor_s, left())))
        if left() > 0:
            await self._bounded(job, self._sleep(left()))
        return None

    async def _dispatch(self, job: _Job, action: Action, obs: Observation, note: str, what: str,
                        commit_key: tuple[Any, ...] | None) -> ActionResult:
        """Hand one action to the machine. When the turn ends while the machine has it, nobody knows whether it
        was carried out: the session keeps that, and a commit action counts as done for the repeat mark."""
        s = job.session
        handed_over = False

        async def hand_over() -> list[ActionResult]:
            nonlocal handed_over
            handed_over = True
            job.in_flight = note
            return await self.computer.act([action], obs.frame_id)

        try:
            results = await self._machine(job, hand_over())
        except BaseException as exc:
            if handed_over:
                s.history.append(f"(the task ended while this was being carried out, so it may or may not have "
                                 f"happened: {what})")
                if commit_key is not None:
                    s.committed.add(commit_key)
                if isinstance(exc, _End):
                    exc.kw.setdefault("detail", f"an action was being carried out and may or may not have "
                                                f"happened: {note}")
                elif job.cancel_detail is None:      # cancelled by something other than ``_stop``
                    job.cancel_detail = f"stopped while an action was being carried out: {note}"
            raise
        finally:
            job.in_flight = None
        return results[0] if results else ActionResult(False, UNSUPPORTED, "the machine gave no result")

    async def _approve(self, job: _Job, what: str, key: tuple[Any, ...], verdict: Verdict) -> None:
        """Ask for the user's yes. Returns only on a one-time approval; everything else ends the turn."""
        s, cfg = job.session, self.settings
        if job.cancelled:
            raise self._stopped()                    # nothing is asked on behalf of a turn that was stopped ...
        if job.deadline <= time.monotonic():
            raise self._out_of_time()                # ... or that has no time left to act on the answer
        title = what[:1].upper() + what[1:]
        if key in s.committed:
            title += " (again: this was already done once in this task)"
        details = PermissionDetails(tool_name=key[0], tool_kind="execute", title=title)
        pending = self.broker.register(backend=self.name, session_id=s.info.id, job_ref=job.ref, title=title,
                                       options=_OPTIONS, details=details, timeout_s=cfg.permission_timeout_s)
        self._emit(job, "permission_request", request_id=pending.request_id, title=title, options=_OPTIONS,
                   details=details, important=pending.important, expires_at=pending.expires_at,
                   reason=verdict.reason)
        try:
            res = await self._bounded(job, asyncio.shield(pending.future))
        finally:
            if pending.resolution is None:           # the wait ended first: nobody may answer it afterwards
                self.broker.withdraw(backend=self.name, session_id=s.info.id,
                                     reason="the task ended before an answer")
            self._resolved(job, pending)
        if res.outcome == "selected" and res.option_kind == "allow_once":
            return
        if res.decision == "deny":
            raise _End("turn_error", error=f"the user did not allow: {title}", stop_reason="cancelled")
        if res.decision == "expired":
            raise _End("turn_error", error=f"no answer to the confirmation within {cfg.permission_timeout_s:g} s; "
                                           f"stopped before: {title}")
        raise _End("turn_error", error=f"the confirmation was not an approval, so nothing was done: {title}",
                   stop_reason="cancelled")


class _Stream:
    """One reader of the backend's events: those of one session, or of all sessions (``session_id`` None). It is
    registered when it is made, so it gets everything emitted from then on, whoever else is reading."""

    _END = object()

    def __init__(self, owner: CuaRunnerBackend, session_id: str | None, *, live: bool = True):
        self._owner, self.session_id = owner, session_id
        self.queue: asyncio.Queue = asyncio.Queue()
        if live:
            owner._readers.append(self)
        else:
            self.queue.put_nowait(self._END)

    def __aiter__(self) -> "_Stream":
        return self

    async def __anext__(self) -> BackendEvent:
        item = await self.queue.get()
        if item is self._END:
            self.queue.put_nowait(self._END)         # (it stays ended, however often it is read)
            raise StopAsyncIteration
        return item

    def end(self) -> None:
        """No further event will come: what is already queued is still read, then the reader stops."""
        if self in self._owner._readers:
            self._owner._readers.remove(self)
            self.queue.put_nowait(self._END)

    async def aclose(self) -> None:
        self.end()


__all__ = ["CuaRunnerBackend", "second_model_problem"]
