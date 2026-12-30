"""Hooks shared by the tests in this directory."""

from __future__ import annotations

import gc


def pytest_runtest_teardown(item, nextitem):
    """The canvas tests (``test_canvas*.py``) build whole runtimes, agent hosts and a browser. What a module of
    them leaves behind is collected when it is done, and what survives (the modules it imported) is set aside, so
    that a test running after them which times things in tens of milliseconds does not get a full collection of
    that heap in the middle of it."""
    mod = getattr(item, "module", None)
    last_of_module = nextitem is None or getattr(nextitem, "module", None) is not mod
    if last_of_module and getattr(mod, "__name__", "").startswith("test_canvas"):
        gc.collect()
        gc.freeze()
