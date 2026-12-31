"""The stylesheet every page of a canvas gets, and the few lines that tell a page writer what is in it.

``controller.harness.canvas.theme_css`` names it: ``default`` (the one that ships with this package, ``themes/``),
or the absolute path of a ``.css`` file of the deployment's own. With one set, the server puts the stylesheet into
every page document it hands to the browser (``render.render_page``; the page file itself stays as it was
written), and the page writer is told to build on it instead of writing base styles: the agents through the
canvas rules (``artifacts.contract``), the built-in page builder through its page prompt. A page then is a few KB
of plain HTML, which is most of what makes the first page come quickly.

``theme_guide`` is the text the writer gets about the stylesheet (its class names, one line of markup each): an
absolute path of a text file. The built-in theme brings its own; a stylesheet without a guide is still put into
the pages, and the writer is told nothing about it.

The built-in stylesheet names no colours: it reads them from variables, and a palette sets those (``palettes.py``).
``theme_palette`` (``category/id``, by default ``anime/nilou``) is the one pages come in; the browser is sent all of
them and can show any page in any of them. A stylesheet of the deployment's own brings its own colours, and no
palette goes with it.

Both files are read once, at start-up, and anything wrong with them stops the start: a path that is not absolute,
no plain file (a symbolic link is not followed), too large, not UTF-8. Off (the default) nothing is read and no
page, prompt or rule changes.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

from alicization.harness.canvas import blocks, palettes
from alicization.harness.canvas.artifacts import read_plain

BUILTIN = ("default",)
THEME_BYTES = 256 * 1024                 # a stylesheet is sent with every page
GUIDE_CHARS = 6000                       # ... and its guide with every request for one
_HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "themes")


@dataclass(frozen=True)
class Theme:
    name: str                            # "default", or the path it was read from
    css: str
    guide: str = ""
    palette: str | None = None           # the palette pages come in, "category/id" (the built-in theme only)
    vars_css: str = ""                   # ... and its variables, as the ``:root{...}`` block that goes into a page
    sheets: bool = False                 # it has the layouts of content sheets (blocks.py): pages may be written as one

    def registry(self) -> dict | None:
        """What the browser needs to offer the palettes (None for a stylesheet that has none)."""
        return palettes.registry(self.palette) if self.palette else None


def _read(path: str, limit: int, what: str) -> str:
    if not os.path.isabs(path):
        raise ValueError(f"controller.harness.canvas.{what} must be an absolute path, got {path!r}")
    raw = read_plain(path, limit)
    if raw is None:
        raise ValueError(f"controller.harness.canvas.{what}: {path!r} is not a plain file that can be read "
                         f"(a symbolic link is not followed)")
    if len(raw) > limit:
        raise ValueError(f"controller.harness.canvas.{what}: {path!r} is larger than {limit} bytes")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"controller.harness.canvas.{what}: {path!r} is not UTF-8 text") from exc
    if "\x00" in text:
        raise ValueError(f"controller.harness.canvas.{what}: {path!r} is not a text file")
    return text


def _lean(css: str) -> str:
    """A stylesheet without its comments, indentation and empty lines (nothing a browser reads is touched)."""
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    return "\n".join(line for line in (re.sub(r"[ \t]+", " ", x).strip() for x in css.splitlines()) if line)


def load_theme(css: str | None, guide: str | None = None, palette: str | None = None) -> Theme | None:
    """``canvas.theme_css`` / ``theme_guide`` / ``theme_palette`` (as ``canvas_config`` leaves them) -> the theme,
    or None when none is set. Raises ``ValueError`` for anything that cannot be used."""
    if css is None:
        if guide is not None or palette is not None:
            raise ValueError("controller.harness.canvas.theme_guide / theme_palette are set without theme_css")
        return None
    if css not in BUILTIN and palette is not None:
        raise ValueError("controller.harness.canvas.theme_palette goes with the built-in theme (theme_css: default); "
                         "a stylesheet of your own brings its own colours")
    if css in BUILTIN:
        sheet = _read(os.path.join(_HERE, f"{css}.css"), THEME_BYTES, "theme_css")
        words = _read(os.path.join(_HERE, f"{css}.txt"), GUIDE_CHARS * 4, "theme_guide") if guide is None else None
    else:
        if not css.lower().endswith(".css"):
            raise ValueError(f"controller.harness.canvas.theme_css must be one of {list(BUILTIN)} or the path of a "
                             f".css file, got {css!r}")
        sheet, words = _read(css, THEME_BYTES, "theme_css"), None
    if guide is not None:
        words = _read(guide, GUIDE_CHARS * 4, "theme_guide")
    words = (words or "").strip()
    if len(words) > GUIDE_CHARS:
        raise ValueError(f"controller.harness.canvas.theme_guide is longer than {GUIDE_CHARS} characters: it is sent "
                         f"with every page request")
    if css in BUILTIN:
        ref = palette or palettes.DEFAULT
        # (the layouts a content sheet is rendered with: their own classes, the same variables. The stylesheet goes
        # out with every page and every draft of one, so its comments and indentation stay in the file)
        sheet += "\n" + _lean(_read(os.path.join(_HERE, blocks.CSS_FILE), THEME_BYTES, "theme_css"))
        return Theme(name=css, css=sheet, guide=words, palette=ref, vars_css=palettes.palette_css(ref), sheets=True)
    return Theme(name=css, css=sheet, guide=words)


__all__ = ["BUILTIN", "GUIDE_CHARS", "THEME_BYTES", "Theme", "load_theme"]
