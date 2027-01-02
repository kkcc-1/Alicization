"""The keys the executor presses, and what each is: one table, read by the parser (``actions.py``), the gate
(``risk.py``) and the desktop adapter (``driver.py``).

A key has no target. It goes to whatever has the keyboard focus in the window, which nobody here can see. So the
table is short, and it is a list of exceptions: a combination that is not in it is not pressed. Each entry is an
exact combination; a further modifier makes another combination, which has to be listed itself.

* Keys that move or look are pressed without asking: the arrow keys, Page Up and Page Down, Home and End, each
  alone or with Shift, Alt, or both (moving, and selecting while moving); Escape; Tab and Shift+Tab.
* Keys that can change or send something are asked about every time: Return, Delete and Forward Delete, and six
  shortcuts (save, undo, redo, find, select all, and Cmd+Return, which sends in many apps).
* Everything else is not pressed at all: closing, quitting, hiding or opening a window (a key goes to whatever has
  the keyboard focus, which nobody here can see; where an app has these in its menu bar, a menu command says in
  words what it does, and the user is asked about it), switching apps, the system's own shortcuts, and the
  clipboard (what would be pasted is text nobody in this loop has read, and a copy would replace what the user
  had there).

A letter without Cmd is no key press either: it would type a character, and text goes through ``type_text``, where
the rule about password fields and the scrubbing of typed text apply.

Limits, stated plainly. "Moves or looks" is what these keys do in ordinary controls; an app is free to give any key
a meaning of its own, and an arrow key changes a slider or a selection just as a click on it would. None of this
has been measured on real apps.
"""

from __future__ import annotations

MODIFIERS = ("cmd", "alt", "shift")                     # the names, in the order they are kept and said
MOVING = ("up", "down", "left", "right", "page_up", "page_down", "home", "end")
NAMED = ("return", "escape", "tab", "delete", "forward_delete", *MOVING)
LETTERS = "abcdefghijklmnopqrstuvwxyz"
KEYS = (*NAMED, *LETTERS)                               # every key a decision may name
SAME_KEY = {"enter": "return"}                          # another name of a key that is on the list

NAVIGATE, COMMIT = "navigate", "commit"                 # (the gate's own names for these two classes)

_TABLE: dict[tuple[str, frozenset[str]], str] = {
    **{(key, frozenset(held)): NAVIGATE
       for key in MOVING for held in ((), ("shift",), ("alt",), ("alt", "shift"))},
    ("escape", frozenset()): NAVIGATE,
    ("tab", frozenset()): NAVIGATE,
    ("tab", frozenset({"shift"})): NAVIGATE,
    ("return", frozenset()): COMMIT,
    ("delete", frozenset()): COMMIT,
    ("forward_delete", frozenset()): COMMIT,
    ("s", frozenset({"cmd"})): COMMIT,
    ("z", frozenset({"cmd"})): COMMIT,
    ("z", frozenset({"cmd", "shift"})): COMMIT,
    ("f", frozenset({"cmd"})): COMMIT,
    ("a", frozenset({"cmd"})): COMMIT,
    ("return", frozenset({"cmd"})): COMMIT,
}


def ordered(modifiers: object) -> tuple[str, ...] | None:
    """``modifiers`` in the fixed order, or None when it is not a collection of distinct names from the list."""
    if isinstance(modifiers, (str, bytes)) or not isinstance(modifiers, (list, tuple, set, frozenset)):
        return None
    held = list(modifiers)
    if any(not isinstance(m, str) or m not in MODIFIERS for m in held) or len(set(held)) != len(held):
        return None
    return tuple(m for m in MODIFIERS if m in held)


def types_a_character(key: str, modifiers: tuple[str, ...]) -> bool:
    """Whether pressing it would put a character into a field: a letter that no Cmd is held with."""
    return len(key) == 1 and "cmd" not in modifiers


def key_class(key: object, modifiers: object) -> str | None:
    """``NAVIGATE`` or ``COMMIT`` for a combination of the table; None for every other one (it is not pressed)."""
    held = ordered(modifiers)
    if not isinstance(key, str) or held is None:
        return None
    return _TABLE.get((key, frozenset(held)))


def spoken(key: str, modifiers: tuple[str, ...] = ()) -> str:
    """A combination as a person reads it: ``Cmd+Shift+Z``, ``Page Down``, ``Escape``."""
    name = key.upper() if len(key) == 1 else key.replace("_", " ").title()
    return "+".join([m.capitalize() for m in MODIFIERS if m in modifiers] + [name])


__all__ = ["COMMIT", "KEYS", "LETTERS", "MODIFIERS", "MOVING", "NAMED", "NAVIGATE", "SAME_KEY", "key_class",
           "ordered", "spoken", "types_a_character"]
