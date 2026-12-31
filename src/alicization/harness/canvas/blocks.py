"""A page written as a content sheet: a heading and a few blocks, one item a line, laid out here.

A page writer that answers with a whole HTML page also writes its layout, and a layout written anew for every
page is where pages go wrong: text pushed off the sheet, a decoration across a title, half a page left empty,
no two pages aligned the same way. A content sheet carries only what the page says::

    page: content
    kicker: The deck's name
    title: The seven nations
    lead: One sentence under the title.
    [cards]
    Mondstadt | The city of freedom. | 風
    Liyue | The harbour of contracts. | 岩
    [note]
    One closing line.

Lines before the first block are the heading (``page`` is ``content``, ``cover`` or ``closing``). ``[kind]``
starts a block and every line after it is one item, its fields split by ``|``; a block's own line may carry a
caption (``[bars] Diameter, km``) or, for ``table`` and ``compare``, the column names. ``@k`` at the end of a
block's line or of an item ties it to the k-th thing the narration says about the page.

``render`` turns a sheet into a whole HTML document that uses nothing but the class names of
``themes/blocks.css`` and the colour variables of the palette, so one sheet always gives the same bytes, the
page follows a change of palette, and nothing in it can overlap: every block is put into a row, rows share the
height of the sheet in proportion to what they hold, and the type size is the largest of a few steps at which
the whole page is reckoned to fit (the page bridge scales a page that is still too tall). The sheet itself is
kept in the document (``source``), which is what a later change of the page starts from.

Text that is still being written is a sheet too: ``parse(text, partial=True)`` leaves out the line that is not
finished, so a page can be shown while it grows.
"""

from __future__ import annotations

import html
import math
import re
import unicodedata
from dataclasses import dataclass, field, replace

CSS_FILE = "blocks.css"                  # (under themes/): the stylesheet a rendered sheet needs
MOTIFS = ("waves", "peaks", "stars", "rings", "dots")
PAGES = ("content", "cover", "closing")
KINDS = ("cards", "bullets", "stats", "bars", "steps", "timeline", "table", "compare", "quote", "text", "tags", "note")

GUIDE = """\
Write the page as a content sheet: plain lines, no HTML, no Markdown, no code fence. The canvas lays it out.

page: content
kicker: a few words above the title (the deck's name)
title: the page title
lead: one sentence under the title
[cards]
name | one or two sentences | a 1-2 character badge (optional)
[bullets]
a point | a short detail (optional)
[stats]
12,742 km | what the number is | small print (optional)
[bars] what is measured, with its unit
label | 139.8
[steps]
step name | what happens
[timeline]
2020 | what happened | a detail (optional)
[table] column | column | column
cell | cell | cell
[compare] one side | the other side
its point | the matching point
[quote]
the sentence | who said it
[text]
a short paragraph
[note]
one closing line at the foot of the page

Rules: one item a line, fields split by " | ". A page takes 1 to 3 blocks (4 only when each is small) and at \
most one [note]. Give a block enough to fill its room: 3-8 cards, 3-6 bullets, 2-4 stats, 3-8 bars, 3-5 steps, \
3-6 timeline points, a table of up to 5 columns and 8 rows, 2-5 compare rows. Keep a field under about 40 \
characters (the sentence of a card or a bullet may run to 60). "page: cover" takes kicker, title, lead and up \
to 5 short lines under [tags]; "page: closing" takes title, lead, [bullets] and a [note]. To tie a block or a \
line to presenter note k, end it with " @k". Write all text in the user's language; never write a colour, a \
size or a tag.
"""

MAX_CHARS = 12000                        # of a sheet (a page holds a few hundred)
MAX_BLOCKS = 6
FIELD_CHARS = 400
LIMITS = {"cards": 9, "bullets": 8, "stats": 6, "bars": 10, "steps": 6, "timeline": 7, "table": 12, "compare": 8,
          "quote": 1, "text": 4, "tags": 8, "note": 2}
_ALIASES = {"card": "cards", "bullet": "bullets", "points": "bullets", "point": "bullets", "list": "bullets",
            "stat": "stats", "kpi": "stats", "kpis": "stats", "numbers": "stats", "bar": "bars", "chart": "bars",
            "step": "steps", "flow": "steps", "process": "steps", "time": "timeline", "tag": "tags",
            "notes": "note", "foot": "note", "footer": "note", "paragraph": "text", "vs": "compare"}
_PAGE_ALIASES = {"title": "cover", "end": "closing", "close": "closing", "thanks": "closing", "ending": "closing"}

_FENCE = re.compile(r"\s*```[A-Za-z0-9_-]*[ \t]*\n")
_FIELD = re.compile(r"(page|kicker|title|lead|subtitle|motif)\s*[:：]\s*(.*)$", re.I)
_BLOCK = re.compile(r"[\[【]\s*([A-Za-z][A-Za-z0-9_-]{0,20})\s*[\]】]\s*(.*)$")
_STEP = re.compile(r"(?:^|\s)@(\d{1,3})\s*$")
_BULLET = re.compile(r"(?:[-*•·‣▪]\s+|\d{1,2}[.)、]\s+)")
_SPLIT = re.compile(r"\s*(?<!\\)[|｜]\s*")
_NUMBER = re.compile(r"[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)")
_NUMERIC = re.compile(r"[-+]?[$€£¥]?\s?(?:\d[\d,]*(?:\.\d+)?|\.\d+)\s?[^\s\d]{0,6}$")
_SOURCE = re.compile(r'<meta name="alice-sheet" content="([^"]*)">')


@dataclass
class Item:
    fields: list[str]
    step: int | None = None              # the narration step it is tied to, when the line says so


@dataclass
class Block:
    kind: str
    head: list[str] = field(default_factory=list)    # a caption, or the columns of a table / the sides compared
    items: list[Item] = field(default_factory=list)
    step: int | None = None


@dataclass
class Sheet:
    page: str = "content"
    kicker: str = ""
    title: str = ""
    lead: str = ""
    motif: str | None = None
    blocks: list[Block] = field(default_factory=list)
    src: str = ""                        # the text it was read from (no fence, no unfinished line)


# ---- reading a sheet -------------------------------------------------------------------------------------

def is_sheet(text: str) -> bool:
    """Whether a model's answer, as far as it has come, is a content sheet and not an HTML page. False while
    nothing tells yet (no text, or only the first line of a code fence)."""
    if not isinstance(text, str):
        return False
    t = text.lstrip()
    if t.startswith("```"):
        nl = t.find("\n")
        if nl < 0:
            return False
        t = t[nl + 1:].lstrip()
    return bool(t) and not t.startswith("<")


def _known(line: str) -> bool:
    """A ``[block]`` line that names a block there is."""
    m = _BLOCK.match(line)
    return bool(m) and _ALIASES.get(m.group(1).lower(), m.group(1).lower()) in KINDS


def begins(text: str) -> bool:
    """Whether an answer begins the way a sheet does: its first line (after a code fence's, if any) names a block
    there is (``[bullets]``), or it and the line after it are both a field or such a block (``title: …`` and
    ``lead: …``). A remark does not, nor does a label in front of something else (``[HTML]``, ``Title: …`` and a
    fence)."""
    if not isinstance(text, str):
        return False
    t = _FENCE.sub("", text, count=1) if text.lstrip().startswith("```") else text
    lines = [ln.strip() for ln in t.split("\n") if ln.strip()][:2]
    if not lines:
        return False
    if _known(lines[0]):
        return True
    return bool(_FIELD.match(lines[0])) and len(lines) > 1 and bool(_FIELD.match(lines[1]) or _known(lines[1]))


def opens(text: str) -> bool:
    """Whether what has come of an answer so far reads as a sheet line by line: every finished line (after a
    code fence's first, if any) is a field, a block there is, a list line or an item with its fields split by
    ``|``. One heading line is enough here, where ``begins`` asks for two; a remark, a fence or a block name of
    the model's own among the lines is not a sheet yet (what follows may be a drawing)."""
    if not isinstance(text, str):
        return False
    t = _FENCE.sub("", text, count=1) if text.lstrip().startswith("```") else text
    lines = [ln.strip() for ln in t[:t.rfind("\n") + 1].split("\n") if ln.strip()]
    return bool(lines) and all(_FIELD.match(ln) or _known(ln) or _BULLET.match(ln) or _SPLIT.search(ln)
                               for ln in lines)


def _clean(text: str, partial: bool) -> str:
    if not isinstance(text, str):
        return ""
    t = text.replace("\r\n", "\n").replace("\r", "\n")[:MAX_CHARS]
    m = _FENCE.match(t)
    if m:
        t = t[m.end():]
    if partial:
        cut = t.rfind("\n")
        t = t[:cut + 1] if cut >= 0 else ""          # (the line that is being written right now)
    lines = [line.rstrip() for line in t.split("\n")]
    lines = [line for line in lines if line.strip() != "```"]
    return "\n".join(lines).strip("\n")


def _step(text: str) -> tuple[str, int | None]:
    m = _STEP.search(text)
    if m is None:
        return text, None
    n = int(m.group(1))
    return text[:m.start()].rstrip(), (n if 0 < n < 1000 else None)


def _fields(text: str) -> list[str]:
    out = [f.replace("\\|", "|").strip()[:FIELD_CHARS] for f in _SPLIT.split(text.strip())]
    while out and not out[-1]:
        out.pop()
    return out


def parse(text: str, *, partial: bool = False) -> Sheet:
    """The sheet in ``text``. Never raises on what a model writes: a line it cannot place becomes a point of a
    list. ``partial``: the text is still coming, so its last, unfinished line is left out."""
    src = _clean(text, partial)
    sheet = Sheet(src=src)
    block: Block | None = None
    named = False                                    # a ``[block]`` line was seen: the heading is over
    for raw in src.split("\n"):
        line = raw.strip()
        if not line:
            continue
        m = _BLOCK.match(line)
        if m:
            rest, step = _step(m.group(2))
            name = m.group(1).lower()
            kind = name if name in KINDS else _ALIASES.get(name, "bullets")
            block = Block(kind=kind, head=_fields(rest), step=step)
            named = True
            if len(sheet.blocks) < MAX_BLOCKS:
                sheet.blocks.append(block)           # (a block past the limit still takes its lines, unseen)
            continue
        if not named:
            m = _FIELD.match(line)
            if m:
                # (a heading line may end with a note mark like any other line: the heading is step 1 as it is)
                key, value = m.group(1).lower(), _step(m.group(2).strip())[0][:FIELD_CHARS]
                if key == "page":
                    value = value.lower()
                    sheet.page = value if value in PAGES else _PAGE_ALIASES.get(value, "content")
                elif key == "motif":
                    sheet.motif = value.lower() if value.lower() in MOTIFS else None
                elif key == "subtitle":
                    sheet.lead = value
                else:
                    setattr(sheet, key, value)
                continue
        if block is None:
            block = Block(kind="bullets")
            sheet.blocks.append(block)
        body, step = _step(_BULLET.sub("", line, count=1) if _BULLET.match(line) else line)
        fields = _fields(body)
        if fields and any(fields) and len(block.items) < LIMITS[block.kind]:
            block.items.append(Item(fields, step))
    for b in sheet.blocks:
        # ``[note] the closing line``: what stands after the name of a block that takes no caption is what it holds
        if not b.items and any(b.head):
            if b.kind in ("note", "text", "quote"):
                b.items, b.head = [Item(b.head, b.step)], []
            elif b.kind == "tags":
                b.items, b.head = [Item([f], b.step) for f in b.head if f][:LIMITS["tags"]], []
    return sheet


def source(page: str) -> str | None:
    """The sheet a rendered page was made from; None for a page that was not made from one."""
    if not isinstance(page, str):
        return None
    m = _SOURCE.search(page)
    return html.unescape(m.group(1)) if m else None


# ---- how much room text takes (a reckoning, not a measurement) ---------------------------------------------

def _width(text: str) -> float:
    """The width of ``text`` in ems: a full-width character is one, a Latin letter about half."""
    n = 0.0
    for ch in text:
        if unicodedata.east_asian_width(ch) in ("W", "F"):
            n += 1.0
        elif ch == " ":
            n += 0.3
        elif ch.isupper() or ch.isdigit():
            n += 0.62
        else:
            n += 0.54
    return n


def _lines(text: str, room: float, size: float) -> int:
    """Lines ``text`` takes at a type size of ``size`` px in ``room`` px."""
    if not text:
        return 0
    return max(1, math.ceil(_width(text) * size * 1.04 / max(room, size)))


def _f(item: Item, i: int) -> str:
    return item.fields[i] if i < len(item.fields) else ""


def _caption(b: Block) -> str:
    return "" if b.kind in ("table", "compare") else " ".join(h for h in b.head if h)


def _sides(b: Block) -> list[str]:
    """The names of what a compare block sets side by side (two or three)."""
    sides = [h for h in b.head if h][:3]
    if len(sides) < 2:
        n = max((len(it.fields) for it in b.items), default=2)
        sides = (sides + ["", "", ""])[:max(2, min(n, 3))]
    return sides


def _aspect(b: Block) -> bool:
    """Whether the rows of a compare block start with what is being compared."""
    n = len(_sides(b))
    return bool(b.items) and all(len(it.fields) > n for it in b.items)


def _columns(b: Block) -> int:
    return max([len(b.head)] + [len(it.fields) for it in b.items] + [1])


def _card_cols(n: int, half: bool) -> int:
    if half:
        return 1 if n <= 3 else 2
    return {1: 1, 2: 2, 3: 3, 4: 4, 5: 3, 6: 3, 7: 4, 8: 4}.get(n, 3)


def _stat_cols(n: int, half: bool) -> int:
    if half:
        return min(n, 2) or 1
    return max(1, n if n <= 4 else math.ceil(n / 2))


def _upright(b: Block, half: bool) -> bool:
    """Steps and timelines run across a full row and down a half one."""
    return half or len(b.items) > (6 if b.kind == "steps" else 7)


def _half_ok(b: Block) -> bool:
    """Whether a block can stand beside another one, in half the width."""
    n = len(b.items)
    if b.kind in ("bullets", "bars", "quote", "text"):
        return True
    if b.kind in ("steps", "timeline"):
        return n <= 5
    if b.kind == "cards":
        return n <= 4
    if b.kind == "stats":
        return n <= 4
    if b.kind == "table":
        return _columns(b) <= 3
    if b.kind == "compare":
        return len(_sides(b)) == 2 and not _aspect(b)
    return False


def _need(b: Block, w: float, e: float, half: bool) -> float:
    """The height (px) block ``b`` takes in a width of ``w`` px at a type size of ``e`` px. It follows the
    measures of blocks.css; where it is off, the page bridge still scales a page that is too tall."""
    n = len(b.items)
    cap = 1.25 * e if _caption(b) else 0.0
    if n == 0 and b.kind not in ("table",):
        return cap + 2 * e
    k = b.kind
    if k == "cards":
        cols = _card_cols(n, half)
        feature = not half and n <= 3
        tall = max(_card_need(it, (w - (cols - 1) * 0.8 * e) / cols, e, feature)[0] for it in b.items)
        rows = math.ceil(n / cols)
        return cap + rows * tall + (rows - 1) * 0.8 * e
    if k == "bullets":
        two = not half and n >= 5
        room = (w - 2.2 * e - (2.0 * e if two else 0)) / (2 if two else 1) - 1.4 * e
        tall = max(1.1 * e + _lines(_f(it, 0), room, e) * 1.35 * e + _lines(_f(it, 1), room, 0.82 * e) * 1.15 * e
                   for it in b.items)
        return cap + math.ceil(n / (2 if two else 1)) * tall + 0.6 * e
    if k == "stats":
        cols = _stat_cols(n, half)
        room = (w - (cols - 1) * 0.8 * e) / cols - 2.0 * e
        tall = 0.0
        for it in b.items:
            long = _width(_f(it, 0)) * 2.1 * e * 1.04 > room
            value = _lines(_f(it, 0), room, 1.5 * e) * 1.7 * e if long else 2.35 * e
            tall = max(tall, 1.4 * e + value + _lines(_f(it, 1), room, 0.86 * e) * 1.12 * e
                       + _lines(_f(it, 2), room, 0.7 * e) * 0.95 * e + 0.2 * e)
        rows = math.ceil(n / cols)
        return cap + rows * tall + (rows - 1) * 0.8 * e
    if k == "bars":
        return cap + 1.3 * e + n * 1.75 * e
    if k == "steps":
        if _upright(b, half):
            room = w - 2.0 * e - 2.7 * e
            tall = max(0.9 * e + max(1.9 * e, _lines(_f(it, 0), room, 1.02 * e) * 1.33 * e
                                     + _lines(_f(it, 1), room, 0.84 * e) * 1.22 * e) for it in b.items)
            return cap + n * tall + 0.8 * e
        room = (w - (n - 1) * 1.9 * e) / n - 1.8 * e
        return cap + max(1.6 * e + 2.0 * e + _lines(_f(it, 0), room, 1.02 * e) * 1.33 * e
                         + _lines(_f(it, 1), room, 0.84 * e) * 1.22 * e + 0.3 * e for it in b.items)
    if k == "timeline":
        if _upright(b, half):
            label = min(max((_width(_f(it, 0)) for it in b.items), default=2.0), 7.0) * 0.95 * e
            room = w - 2.0 * e - label - 2.4 * e
            tall = max(0.9 * e + max(1.5 * e, _lines(_f(it, 1), room, 1.0 * e) * 1.33 * e
                                     + _lines(_f(it, 2), room, 0.84 * e) * 1.22 * e) for it in b.items)
            return cap + n * tall + 0.8 * e
        room = (w - (n - 1) * 0.8 * e) / n - 1.6 * e
        return cap + 1.6 * e + 1.25 * e + max(1.3 * e + _lines(_f(it, 1), room, 1.0 * e) * 1.33 * e
                                               + _lines(_f(it, 2), room, 0.84 * e) * 1.22 * e for it in b.items) + 0.8 * e
    if k == "table":
        cols = _columns(b)
        room = w / cols - 1.6 * e
        rows = sum(max([_lines(f, room, 0.86 * e) for f in it.fields] + [1]) * 1.16 * e + 0.9 * e for it in b.items)
        return (1.85 * e if any(b.head) else 0) + rows + 2
    if k == "compare":
        sides = len(_sides(b))
        asp = _aspect(b)
        room = (w - (6.0 * e if asp else 0) - (sides - 1) * 0.8 * e) / sides - 2.0 * e
        rows = 0.0
        for it in b.items:
            cells = it.fields[1:] if asp else it.fields
            rows += max([_lines(f, room, 0.95 * e) for f in cells] + [1]) * 1.3 * e + 0.95 * e
        return 2.35 * e + rows
    if k == "quote":
        said, by = _f(b.items[0], 0), _f(b.items[0], 1)
        return cap + 2.2 * e + _lines(said, w - 5.0 * e, 1.3 * e) * 1.89 * e + (1.5 * e if by else 0)
    if k == "text":
        return cap + 1.8 * e + sum(_lines(" ".join(it.fields), w - 2.4 * e, 0.95 * e) * 1.52 * e + 0.4 * e for it in b.items)
    return cap + 2.0 * e                              # tags


def _card_need(it: Item, w: float, e: float, feature: bool) -> tuple[float, int, int]:
    """The height of one card ``w`` px wide, and the lines its name and its sentence take."""
    chip = _chipped(_f(it, 2))
    if feature:
        room = w - 2.4 * e
        t, x = _lines(_f(it, 0), room, 1.25 * e), _lines(_f(it, 1), room, 0.95 * e)
        return 2.4 * e + (3.15 * e if chip else 0) + t * 1.625 * e + (x * 1.38 * e + 0.6 * e if x else 0), t, x
    room = w - 1.9 * e
    t = _lines(_f(it, 0), room - (2.3 * e if chip else 0), 1.08 * e)
    x = _lines(_f(it, 1), room, 0.86 * e)
    return 1.6 * e + max(1.75 * e if chip else 0, t * 1.4 * e) + (x * 1.25 * e + 0.4 * e if x else 0), t, x


def _cramped(b: Block, w: float, e: float, half: bool) -> bool:
    """Whether the text of block ``b`` breaks into too many short lines at a type size of ``e`` px: a larger
    type that only makes a page harder to read is passed over for the next smaller one."""
    n, k = len(b.items), b.kind
    if not n:
        return False
    if e > _LARGEST.get(k, SIZES[0]):
        return True
    if k == "cards":
        cols = _card_cols(n, half)
        feature = not half and n <= 3
        for it in b.items:
            _, t, x = _card_need(it, (w - (cols - 1) * 0.8 * e) / cols, e, feature)
            if t > 2 or x > (4 if feature else 2):
                return True
        return False
    if k == "bullets":
        two = not half and n >= 5
        room = (w - 2.2 * e - (2.0 * e if two else 0)) / (2 if two else 1) - 1.4 * e
        return any(_lines(_f(it, 0), room, e) > 2 or _lines(_f(it, 1), room, 0.82 * e) > 2 for it in b.items)
    if k == "stats":
        room = (w - (_stat_cols(n, half) - 1) * 0.8 * e) / _stat_cols(n, half) - 2.0 * e
        return any(_width(_f(it, 0)) * 2.1 * e * 1.04 > room for it in b.items)
    if k in ("steps", "timeline"):
        first = 0 if k == "steps" else 1
        if _upright(b, half):
            room = w - 2.0 * e - 5.0 * e
            return any(_lines(_f(it, first), room, e) > 2 or _lines(_f(it, first + 1), room, 0.84 * e) > 2 for it in b.items)
        room = (w - (n - 1) * (1.9 if k == "steps" else 0.8) * e) / n - 1.8 * e
        return any(_lines(_f(it, first), room, 1.02 * e) > 2 or _lines(_f(it, first + 1), room, 0.84 * e) > 3
                   for it in b.items)
    if k == "compare":
        sides = len(_sides(b))
        asp = _aspect(b)
        room = (w - (6.0 * e if asp else 0) - (sides - 1) * 0.8 * e) / sides - 2.0 * e
        return any(_lines(f, room, 0.95 * e) > 2 for it in b.items for f in (it.fields[1:] if asp else it.fields))
    if k == "table":
        room = w / _columns(b) - 1.6 * e
        return any(_lines(f, room, 0.86 * e) > 2 for it in b.items for f in it.fields)
    if k == "quote":
        return _lines(_f(b.items[0], 0), w - 5.0 * e, 1.3 * e) > 4
    return False


def _stretchy(b: Block, half: bool) -> bool:
    """Whether a block may take all the room there is (a list, a table), as against one that only looks right
    near its own height (a strip of tiles)."""
    if b.kind in ("bullets", "bars", "table", "compare", "quote", "text"):
        return True
    if b.kind in ("steps", "timeline"):
        return _upright(b, half)
    return b.kind == "cards" and not half and len(b.items) <= 3


SIZES = (32, 28, 25, 22, 20)             # type sizes of a page's blocks, px: bk-d0 .. bk-d4 in blocks.css
_LARGEST = {"cards": 28, "table": 28, "compare": 28, "bars": 28}   # (the largest is for a page of few words)
_SHEET_W, _SHEET_H, _PAD_X, _PAD_Y = 1280, 720, 52, 76
_CORNER = 230                            # room the heading leaves a decoration in the corner
GROW = 0.75                              # a row of tiles grows by this share of what it needs, at most


def _arrangements(blocks: list[Block]) -> list[list[list[Block]]]:
    """Every way to put ``blocks`` into rows of one or two, in their order."""
    if not blocks:
        return [[]]
    out = [[[blocks[0]]] + rest for rest in _arrangements(blocks[1:])]
    if len(blocks) >= 2 and _half_ok(blocks[0]) and _half_ok(blocks[1]):
        out += [[[blocks[0], blocks[1]]] + rest for rest in _arrangements(blocks[2:])]
    return out


def _row_width(row: list[Block], e: float) -> float:
    return (_SHEET_W - 2 * _PAD_X - (len(row) - 1) * 0.8 * e) / len(row)


def _row_need(row: list[Block], e: float) -> float:
    return max(_need(b, _row_width(row, e), e, len(row) > 1) for b in row)


def _layout(blocks: list[Block], room: float) -> tuple[int, list[list[Block]], list[int]]:
    """The type size step, the rows and what each row needs (px), for ``room`` px of height: the largest type
    at which some arrangement fits and no block is cramped, else the smallest at which one fits (short lines
    read better small), else the smallest type and the arrangement that needs least."""
    if not blocks:
        return 2, [], []
    ways = _arrangements(blocks)
    fits = last = None
    for d, e in enumerate(SIZES):
        scored = []
        for rows in ways:
            needs = [_row_need(row, e) for row in rows]
            cramped = any(_cramped(b, _row_width(row, e), e, len(row) > 1) for row in rows for b in row)
            total = sum(needs) + (len(rows) - 1) * 0.8 * e
            scored.append((total > room, cramped, total, len(rows), rows, needs))
        over, cramped, total, _, rows, needs = min(scored, key=lambda x: x[:4])
        last = (d, rows, [max(1, round(x)) for x in needs])
        if not over and not cramped:
            return last
        if not over:
            fits = last
    return fits or last  # type: ignore[return-value]


# ---- writing the page ----------------------------------------------------------------------------------

def _e(text: str) -> str:
    return html.escape(text, quote=True)


def _at(aid: str, step: int | None = None) -> str:
    return (f' data-step="{step}"' if step else "") + f' data-alice-id="{aid}"'


def _chipped(badge: str) -> bool:
    """A badge of one or two characters is drawn as a round chip, a longer one as a small label."""
    return 0 < len(badge) <= 2 and _width(badge) <= 2.2


def _cards(b: Block, bid: str, half: bool, e: float) -> str:
    n = len(b.items)
    cols = _card_cols(n, half)
    feature = not half and n <= 3
    lone = n % cols                                   # cards in a last row that is not full: they are centred
    out = []
    for i, it in enumerate(b.items):
        badge = _f(it, 2)
        chip = f'<span class="bk-chip">{_e(badge)}</span>' if _chipped(badge) else ""
        tag = f'<span class="bk-tag">{_e(badge)}</span>' if badge and not chip else ""
        start = f' style="grid-column-start:{cols - lone + 1}"' if lone and i == n - lone else ""
        text = f"<p>{_e(_f(it, 1))}</p>" if _f(it, 1) else ""
        out.append(f'<article class="bk-card"{_at(f"{bid}-i{i + 1}", it.step)}{start}>'
                   f'<div class="bk-card-top">{chip}<h3>{_e(_f(it, 0))}{tag}</h3></div>{text}</article>')
    cls = "bk-cards-grid" + (" bk-feature" if feature else "")
    return f'<div class="{cls}" style="--cols:{cols}">{"".join(out)}</div>'


def _bullets(b: Block, bid: str, half: bool, e: float) -> str:
    two = not half and len(b.items) >= 5
    out = []
    for i, it in enumerate(b.items):
        more = f"<span>{_e(_f(it, 1))}</span>" if _f(it, 1) else ""
        out.append(f'<li{_at(f"{bid}-i{i + 1}", it.step)}><i class="bk-mark"></i>'
                   f"<div><b>{_e(_f(it, 0))}</b>{more}</div></li>")
    return f'<ul class="bk-list bk-panel{" bk-two" if two else ""}">{"".join(out)}</ul>'


def _stats(b: Block, bid: str, half: bool, e: float) -> str:
    cols = _stat_cols(len(b.items), half)
    w = (_SHEET_W - 2 * _PAD_X - (0.8 * e if half else 0)) / (2 if half else 1)
    room = (w - (cols - 1) * 0.8 * e) / cols - 2.0 * e
    out = []
    for i, it in enumerate(b.items):
        long = _width(_f(it, 0)) * 2.1 * e * 1.04 > room   # too long for one line: set smaller, and broken
        label = f"<span>{_e(_f(it, 1))}</span>" if _f(it, 1) else ""
        small = f"<small>{_e(_f(it, 2))}</small>" if _f(it, 2) else ""
        out.append(f'<div class="bk-stat{" bk-long" if long else ""}"{_at(f"{bid}-i{i + 1}", it.step)}>'
                   f"<b>{_e(_f(it, 0))}</b>{label}{small}</div>")
    return f'<div class="bk-stats-grid" style="--cols:{cols}">{"".join(out)}</div>'


def _number(text: str) -> float | None:
    m = _NUMBER.search(text)
    if m is None:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def _bars(b: Block, bid: str, half: bool, e: float) -> str:
    values = [_number(_f(it, 1)) for it in b.items]
    top = max([v for v in values if v is not None and v > 0], default=0.0)
    out, widest = [], 2.0
    for i, (it, v) in enumerate(zip(b.items, values)):
        share = round(100 * v / top, 1) if (top > 0 and v is not None and v > 0) else 0
        shown = " ".join(f for f in (_f(it, 1), _f(it, 2)) if f)
        widest = max(widest, _width(shown))
        out.append(f'<div class="bk-bar"{_at(f"{bid}-i{i + 1}", it.step)} style="--v:{share:g}">'
                   f"<span>{_e(_f(it, 0))}</span><i></i><b>{_e(shown)}</b></div>")
    label = min(max((_width(_f(it, 0)) for it in b.items), default=3.0) * 0.86 + 0.3, 6.5 if half else 11.0)
    return (f'<div class="bk-bars bk-panel" style="--lw:{label:.1f}em;--vw:{widest * 0.88 + 0.3:.1f}em">'
            f'{"".join(out)}</div>')


def _steps(b: Block, bid: str, half: bool, e: float) -> str:
    out = []
    for i, it in enumerate(b.items):
        text = f"<span>{_e(_f(it, 1))}</span>" if _f(it, 1) else ""
        out.append(f'<li{_at(f"{bid}-i{i + 1}", it.step)}><i class="bk-num">{i + 1}</i>'
                   f"<div><b>{_e(_f(it, 0))}</b>{text}</div></li>")
    way = "bk-v bk-panel" if _upright(b, half) else "bk-h"
    return f'<ol class="bk-steps {way}">{"".join(out)}</ol>'


def _timeline(b: Block, bid: str, half: bool, e: float) -> str:
    up = _upright(b, half)
    out = []
    for i, it in enumerate(b.items):
        when, title = (_f(it, 0), _f(it, 1)) if len(it.fields) > 1 else ("", _f(it, 0))
        text = f"<span>{_e(_f(it, 2))}</span>" if _f(it, 2) else ""
        out.append(f'<li{_at(f"{bid}-i{i + 1}", it.step)}><em>{_e(when)}</em><i class="bk-dot"></i>'
                   f"<div><b>{_e(title)}</b>{text}</div></li>")
    if up:
        label = min(max((_width(_f(it, 0)) for it in b.items), default=2.0), 7.0)
        return f'<ol class="bk-tl bk-v bk-panel" style="--lw:{label + 0.4:.1f}">{"".join(out)}</ol>'
    return f'<ol class="bk-tl bk-h" style="--cols:{max(len(b.items), 1)}">{"".join(out)}</ol>'


def _table(b: Block, bid: str, half: bool, e: float) -> str:
    cols = _columns(b)
    numeric = [any(_f(it, c) for it in b.items) and all(not _f(it, c) or _NUMERIC.fullmatch(_f(it, c)) for it in b.items)
               for c in range(cols)]
    cls = [' class="bk-fig"' if x else "" for x in numeric]
    head = ""
    if any(b.head):
        cells = "".join(f"<th{cls[c]}>{_e(b.head[c] if c < len(b.head) else '')}</th>" for c in range(cols))
        head = f"<thead><tr>{cells}</tr></thead>"
    rows = []
    for i, it in enumerate(b.items):
        cells = "".join(f"<td{cls[c]}>{_e(_f(it, c))}</td>" for c in range(cols))
        rows.append(f'<tr{_at(f"{bid}-i{i + 1}", it.step)}>{cells}</tr>')
    return f'<div class="bk-table bk-panel"><table class="bk-tbl">{head}<tbody>{"".join(rows)}</tbody></table></div>'


def _compare(b: Block, bid: str, half: bool, e: float) -> str:
    sides = _sides(b)
    asp = _aspect(b)
    out = ['<div class="bk-cmp-corner"></div>'] if asp else []
    out += [f'<div class="bk-cmp-head{f" bk-s{c + 1}" if c else ""}">{_e(s)}</div>' for c, s in enumerate(sides)]
    last = len(b.items) - 1
    for i, it in enumerate(b.items):
        cells = it.fields[1:] if asp else it.fields
        end = " bk-last" if i == last else ""
        if asp:
            out.append(f'<div class="bk-cmp-aspect">{_e(_f(it, 0))}</div>')
        for c in range(len(sides)):
            text = cells[c] if c < len(cells) else ""
            at = _at(f"{bid}-i{i + 1}-{c + 1}", it.step if c == 0 else None)
            out.append(f'<div class="bk-cmp-cell{end}"{at}>{_e(text)}</div>')
    cls = "bk-cmp" + (" bk-asp" if asp else "")
    return f'<div class="{cls}" style="--cols:{len(sides)};--rows:{max(len(b.items), 1)}">{"".join(out)}</div>'


def _quote(b: Block, bid: str, half: bool, e: float) -> str:
    it = b.items[0] if b.items else Item([""])
    by = f"<figcaption>{_e(_f(it, 1))}</figcaption>" if _f(it, 1) else ""
    return f'<figure class="bk-quote"><blockquote>{_e(_f(it, 0))}</blockquote>{by}</figure>'


def _text(b: Block, bid: str, half: bool, e: float) -> str:
    out = "".join(f'<p{_at(f"{bid}-i{i + 1}", it.step)}>{_e(" | ".join(it.fields))}</p>' for i, it in enumerate(b.items))
    return f'<div class="bk-text bk-panel">{out}</div>'


def _tags(items: list[str]) -> str:
    return '<ul class="bk-tags">' + "".join(f"<li>{_e(t)}</li>" for t in items) + "</ul>"


_WRITERS = {"cards": _cards, "bullets": _bullets, "stats": _stats, "bars": _bars, "steps": _steps,
            "timeline": _timeline, "table": _table, "compare": _compare, "quote": _quote, "text": _text}


def _block(b: Block, n: int, step: int, half: bool, e: float) -> str:
    bid = f"b{n}"
    if b.kind == "tags":
        body = _tags([_f(it, 0) for it in b.items])
    else:
        body = _WRITERS[b.kind](b, bid, half, e)
    cap = f'<p class="bk-cap">{_e(_caption(b))}</p>' if _caption(b) else ""
    return f'<section class="bk-block bk-is-{b.kind}"{_at(bid, b.step or step)}>{cap}{body}</section>'


# decorations: drawn with the palette's colours through classes, at the edges of a cover or a closing page and
# in the top right corner of a content page (the heading keeps clear of that corner)
_FULL = {
    "waves": ('<circle class="bk-glow" cx="640" cy="330" r="300"/>'
              '<g class="bk-ln-a" opacity=".5"><path d="M-20 72C110 20 230 118 372 70S540 38 640 64"/>'
              '<path d="M-20 104C120 60 220 140 360 100S520 72 600 92"/>'
              '<path d="M1300 630C1170 588 1050 690 908 640S740 606 640 632"/>'
              '<path d="M1300 664C1160 624 1060 706 920 668S760 640 680 656"/></g>'
              '<g class="bk-ln-b" opacity=".45"><path d="M-20 40C90 10 200 76 330 44"/>'
              '<path d="M1300 696C1190 722 1080 660 950 692"/></g>'),
    "peaks": ('<circle class="bk-glow" cx="640" cy="320" r="300"/>'
              '<circle class="bk-fa" cx="1108" cy="112" r="44" opacity=".22"/>'
              '<path class="bk-fm" opacity=".13" d="M0 720V640L120 590 240 632 380 572 520 630 660 596 800 640 '
              '940 582 1080 634 1200 592 1280 620V720Z"/>'
              '<path class="bk-fm" opacity=".16" d="M0 720V676L160 640 330 682 500 646 700 690 880 652 1060 692 '
              '1280 656V720Z"/>'),
    "stars": ('<circle class="bk-glow" cx="640" cy="330" r="300"/>'
              '<g class="bk-fa" opacity=".55"><path d="M96 70l6 16 16 6-16 6-6 16-6-16-16-6 16-6z"/>'
              '<path d="M1180 96l5 13 13 5-13 5-5 13-5-13-13-5 13-5z"/>'
              '<path d="M1090 640l6 15 15 6-15 6-6 15-6-15-15-6 15-6z"/>'
              '<path d="M214 636l4 11 11 4-11 4-4 11-4-11-11-4 11-4z"/></g>'
              '<g class="bk-fb" opacity=".6"><circle cx="250" cy="96" r="4"/><circle cx="1010" cy="70" r="4"/>'
              '<circle cx="1224" cy="210" r="3"/><circle cx="60" cy="230" r="3"/><circle cx="1204" cy="560" r="4"/>'
              '<circle cx="80" cy="540" r="4"/><circle cx="420" cy="668" r="3"/><circle cx="860" cy="662" r="3"/>'
              '<circle cx="400" cy="52" r="3"/><circle cx="820" cy="48" r="3"/></g>'),
    "rings": ('<circle class="bk-glow" cx="640" cy="330" r="300"/>'
              '<g class="bk-ln-b" opacity=".4"><circle cx="1200" cy="60" r="56"/><circle cx="1200" cy="60" r="96"/>'
              '<circle cx="1200" cy="60" r="132" stroke-dasharray="4 10"/></g>'
              '<g class="bk-ln-a" opacity=".4"><circle cx="80" cy="668" r="54"/><circle cx="80" cy="668" r="92"/>'
              '<circle cx="80" cy="668" r="128" stroke-dasharray="4 10"/></g>'),
    "dots": ('<circle class="bk-glow" cx="640" cy="330" r="300"/>'
             + '<g class="bk-fb" opacity=".45">'
             + "".join(f'<circle cx="{56 + 24 * x}" cy="{52 + 24 * y}" r="3"/>' for y in range(4) for x in range(8 - y))
             + '</g><g class="bk-fa" opacity=".4">'
             + "".join(f'<circle cx="{1224 - 24 * x}" cy="{668 - 24 * y}" r="3"/>' for y in range(4) for x in range(8 - y))
             + "</g>"),
}
_CORNERS = {
    "waves": ('<g class="bk-ln-a" opacity=".45"><path d="M40 38C90 8 150 70 214 36S270 22 310 34"/>'
              '<path d="M70 72C120 44 176 100 236 70S286 58 310 66"/></g>'
              '<g class="bk-ln-b" opacity=".4"><path d="M120 104C160 84 204 122 252 102S290 92 310 98"/></g>'),
    "peaks": ('<circle class="bk-fa" cx="236" cy="46" r="22" opacity=".22"/>'
              '<path class="bk-fm" opacity=".14" d="M70 118L132 66 176 98 222 52 300 118Z"/>'),
    "stars": ('<g class="bk-fa" opacity=".5"><path d="M236 30l5 13 13 5-13 5-5 13-5-13-13-5 13-5z"/>'
              '<path d="M150 62l3 9 9 3-9 3-3 9-3-9-9-3 9-3z"/></g>'
              '<g class="bk-fb" opacity=".6"><circle cx="196" cy="36" r="3"/><circle cx="272" cy="84" r="3"/>'
              '<circle cx="104" cy="34" r="3"/><circle cx="210" cy="98" r="3"/></g>'),
    "rings": ('<g class="bk-ln-b" opacity=".4"><circle cx="262" cy="24" r="38"/><circle cx="262" cy="24" r="68"/>'
              '<circle cx="262" cy="24" r="100" stroke-dasharray="4 9"/></g>'),
    "dots": ('<g class="bk-fb" opacity=".45">'
             + "".join(f'<circle cx="{284 - 22 * x}" cy="{28 + 22 * y}" r="3"/>' for y in range(4) for x in range(7 - y))
             + "</g>"),
}


def _motif(name: str | None, full: bool) -> str:
    if name not in MOTIFS:
        return ""
    if full:
        return (f'<svg class="bk-motif bk-full" viewBox="0 0 1280 720" preserveAspectRatio="xMidYMid slice" '
                f'aria-hidden="true">{_FULL[name]}</svg>')
    return f'<svg class="bk-motif bk-corner" viewBox="0 0 320 130" aria-hidden="true">{_CORNERS[name]}</svg>'


def _heading(sheet: Sheet, room: float) -> tuple[str, float]:
    """The heading of a content page and the height it is reckoned to take."""
    parts, h = [], 0.0
    if sheet.kicker:
        parts.append(f'<p class="bk-kicker">{_e(sheet.kicker)}</p>')
        h += 22.5 + 6
    if sheet.title:
        parts.append(f'<h1 class="bk-title">{_e(sheet.title)}</h1>')
        h += _lines(sheet.title, room, 44) * 51
    if sheet.lead:
        parts.append(f'<p class="bk-lead">{_e(sheet.lead)}</p>')
        h += 6 + _lines(sheet.lead, room, 22) * 33
    if not parts:
        return "", 0.0
    return f'<header class="bk-head"{_at("head", 1)}>{"".join(parts)}</header>', h


def _content(sheet: Sheet, motif: str | None) -> str:
    head, head_h = _heading(sheet, _SHEET_W - 2 * _PAD_X - (_CORNER if motif else 0))
    blocks = [b for b in sheet.blocks if b.kind != "note"]
    note_text, note_step = _note(sheet)
    note_h = (20 + 28 + _lines(note_text, _SHEET_W - 2 * _PAD_X - 40, 20) * 30) if note_text else 0
    room = _SHEET_H - _PAD_Y - head_h - (20 if head else 0) - note_h
    d, rows, needs = _layout(blocks, room)
    step = 2 if head else 1
    order = {id(b): i for i, b in enumerate(blocks)}
    out = []
    lists = [any(_stretchy(b, len(row) > 1) for b in row) for row in rows]
    for row, need, wide in zip(rows, needs, lists):
        fixed = all(b.kind == "tags" for b in row)
        cells = "".join(_block(b, order[id(b)] + 1, step + order[id(b)], len(row) > 1, SIZES[d]) for b in row)
        weight = need if wide or not any(lists) else max(1, round(need * 0.3))
        out.append(f'<div class="bk-row{" bk-fixed" if fixed else ""}" style="--w:{weight}">{cells}</div>')
    air = ""
    if out and not any(lists):
        e = SIZES[d]
        grow = sum(need for row, need in zip(rows, needs) if not all(b.kind == "tags" for b in row))
        free = room - sum(needs) - (len(rows) - 1) * 0.8 * e - 1.6 * e
        if grow and free > GROW * grow:
            air = f' style="--sp:{(free / GROW - grow) / 2:.0f}"'
    body = f'<div class="bk-body{" bk-air" if air else ""}"{air}>{"".join(out)}</div>' if out else ""
    foot = ""
    if note_text:
        foot = f'<p class="bk-note"{_at("note", note_step or step + len(blocks))}>{_e(note_text)}</p>'
    cls = f"bk-page bk-content bk-d{d}" + (" bk-has-motif" if motif else "")
    return f'<main class="{cls}">{_motif(motif, False)}{head}{body}{foot}</main>'


def _note(sheet: Sheet) -> tuple[str, int | None]:
    """The closing line of a page and the narration step it is tied to, if it says so."""
    for b in sheet.blocks:
        if b.kind == "note" and b.items:
            return "　".join(" ".join(f for f in it.fields if f) for it in b.items), b.step or b.items[0].step
    return "", None


def _firsts(sheet: Sheet, limit: int) -> list[Item]:
    """The first items of a page, whatever blocks they stand in (a cover and a closing page have one list)."""
    return [it for b in sheet.blocks if b.kind != "note" for it in b.items][:limit]


def _cover(sheet: Sheet, motif: str | None) -> str:
    parts = []
    if sheet.kicker:
        parts.append(f'<p class="bk-kicker">{_e(sheet.kicker)}</p>')
    if sheet.title:
        long = " bk-long" if _width(sheet.title) > 12 else ""
        parts.append(f'<h1 class="bk-title{long}">{_e(sheet.title)}</h1>')
    parts.append('<i class="bk-rule"></i>')
    if sheet.lead:
        parts.append(f'<p class="bk-lead">{_e(sheet.lead)}</p>')
    tags = [_f(it, 0) for it in _firsts(sheet, 6) if _f(it, 0)]
    if tags:
        parts.append(_tags(tags))
    note_text, note_step = _note(sheet)
    foot = f'<p class="bk-note"{_at("note", note_step or 2)}>{_e(note_text)}</p>' if note_text else ""
    return (f'<main class="bk-page bk-cover">{_motif(motif, True)}'
            f'<div class="bk-cover-in"{_at("head", 1)}>{"".join(parts)}</div>{foot}</main>')


def _closing(sheet: Sheet, motif: str | None) -> str:
    parts = []
    if sheet.kicker:
        parts.append(f'<p class="bk-kicker">{_e(sheet.kicker)}</p>')
    if sheet.title:
        parts.append(f'<h1 class="bk-title">{_e(sheet.title)}</h1>')
    if sheet.lead:
        parts.append(f'<p class="bk-lead">{_e(sheet.lead)}</p>')
    head = f'<header class="bk-head"{_at("head", 1)}>{"".join(parts)}</header>' if parts else ""
    items = _firsts(sheet, 5)
    rows = "".join(f'<li{_at(f"b1-i{i + 1}", it.step)}><i class="bk-mark"></i><div><b>{_e(_f(it, 0))}</b>'
                   + (f"<span>{_e(_f(it, 1))}</span>" if _f(it, 1) else "") + "</div></li>"
                   for i, it in enumerate(items))
    step = 2 if head else 1
    body = f'<ul class="bk-close-list bk-panel"{_at("b1", step)}>{rows}</ul>' if rows else ""
    note_text, note_step = _note(sheet)
    at = _at("note", note_step or step + (1 if rows else 0))
    foot = f'<p class="bk-note"{at}>{_e(note_text)}</p>' if note_text else ""
    cls = "bk-page bk-closing" + (" bk-many" if len(items) > 3 else "")
    return f'<main class="{cls}">{_motif(motif, True)}{head}{body}{foot}</main>'


def render(sheet: Sheet, *, lang: str = "zh-CN", motif: str | None = None) -> str:
    """The page of ``sheet``: a whole HTML document with no style and no script of its own. ``motif``: the
    decoration to draw (one of ``MOTIFS``); None draws the one the sheet names, or none."""
    motif = motif if motif in MOTIFS else (sheet.motif if sheet.motif in MOTIFS else None)
    # a block with nothing in it (its name has come, its lines have not; or the model left it empty) takes no room
    sheet = replace(sheet, blocks=[b for b in sheet.blocks if b.items])
    if sheet.page == "cover":
        body = _cover(sheet, motif)
    elif sheet.page == "closing":
        body = _closing(sheet, motif)
    else:
        body = _content(sheet, motif)
    title = sheet.title or sheet.kicker
    return (f'<!doctype html>\n<html lang="{_e(lang or "zh-CN")}">\n<head>\n<meta charset="utf-8">\n'
            f"<title>{_e(title)}</title>\n"
            f'<meta name="alice-sheet" content="{_e(sheet.src)}">\n</head>\n<body>\n{body}\n</body>\n</html>\n')


def render_text(text: str, *, partial: bool = False, lang: str = "zh-CN", motif: str | None = None) -> str:
    """``render(parse(text, partial=partial))``."""
    return render(parse(text, partial=partial), lang=lang, motif=motif)


__all__ = ["CSS_FILE", "GUIDE", "KINDS", "MOTIFS", "Block", "Item", "Sheet", "is_sheet", "parse", "render",
           "render_text", "source"]
