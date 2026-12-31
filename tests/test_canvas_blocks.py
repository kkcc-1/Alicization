"""A page written as a content sheet (harness/canvas/blocks.py): reading the sheet, and the page made from it."""

from __future__ import annotations

import os
import re

from alicization.harness.canvas import blocks
from alicization.harness.canvas.render import render_draft, render_page

HERE = os.path.dirname(os.path.abspath(blocks.__file__))
with open(os.path.join(HERE, "themes", blocks.CSS_FILE), encoding="utf-8") as _f:
    CSS = _f.read()

SEVEN = """page: content
kicker: A journey
title: The seven nations
lead: Seven gods, seven elements.
[cards]
Mondstadt | The city of freedom. | 風
Liyue | The harbour of contracts. | 岩
Inazuma | The islands of eternity. | 雷
[note]
One closing line.
"""

EVERY_KIND = """page: content
kicker: K
title: T
lead: L
[cards]
a | b | c
[bullets]
a | b
[stats]
12 km | what | small
[bars] caption
x | 10
y | 5
[steps]
one | does
[timeline]
2020 | happened | detail
"""

MORE_KINDS = """title: T
[table] A | B
x | 1
y | 2
[compare] left | right
l | r
[quote]
said | by
[text]
a paragraph
[tags]
one
two
[note]
foot
"""


# the only inline styles: a number a rule of the stylesheet reads, or the column a card starts in
INLINE = r"(?:(?:--(?:w|v|cols|rows|sp|lw|vw):[-0-9.a-z]+|grid-column-start:\d+);?)+"
PALETTE = ({"--bg", "--surface", "--border", "--ink", "--ink-muted", "--track", "--zebra", "--accent", "--accent-ink",
            "--accent-2", "--accent-2-ink", "--accent-soft"}
           | {f"--s{i}" for i in range(1, 9)} | {f"--s{i}-ink" for i in range(1, 9)})
OWN = {"--bk-fs", "--w", "--v", "--c", "--ci", "--cols", "--rows", "--sp", "--lw", "--vw"}


def classes(page: str) -> set[str]:
    return {c for group in re.findall(r'class="([^"]*)"', page) for c in group.split()}


def test_a_sheet_is_read_into_heading_blocks_and_items():
    s = blocks.parse(SEVEN)
    assert (s.page, s.kicker, s.title) == ("content", "A journey", "The seven nations")
    assert s.lead == "Seven gods, seven elements."
    assert [b.kind for b in s.blocks] == ["cards", "note"]
    assert s.blocks[0].items[1].fields == ["Liyue", "The harbour of contracts.", "岩"]
    assert s.blocks[1].items[0].fields == ["One closing line."]


def test_the_line_that_is_being_written_is_left_out():
    text = "title: The seven nations\n[cards]\nMondstadt | The city | 風\nLiyue | The harb"
    s = blocks.parse(text, partial=True)
    assert [it.fields[0] for it in s.blocks[0].items] == ["Mondstadt"]
    assert "Liyue" not in blocks.render(s)
    assert [it.fields[0] for it in blocks.parse(text).blocks[0].items] == ["Mondstadt", "Liyue"]
    assert blocks.parse("title: The sev", partial=True).title == ""
    # the first lines alone are a page already: the heading, and nothing under it
    page = blocks.render_text("page: content\ntitle: The seven nations\n[car", partial=True)
    assert "The seven nations" in page and "bk-row" not in page


def test_a_code_fence_around_the_sheet_is_dropped():
    s = blocks.parse("```text\ntitle: T\n[bullets]\na point\n```\n")
    assert s.title == "T" and s.blocks[0].items[0].fields == ["a point"]
    assert "```" not in s.src


def test_what_cannot_be_placed_becomes_a_point_of_a_list():
    s = blocks.parse("title: T\na line before any block\n[mystery] its caption\n- one | more\n2. two\n[kpi]\n5 | fives")
    assert [b.kind for b in s.blocks] == ["bullets", "bullets", "stats"]
    assert s.blocks[0].items[0].fields == ["a line before any block"]
    assert s.blocks[1].head == ["its caption"]
    assert [it.fields for it in s.blocks[1].items] == [["one", "more"], ["two"]]     # (list marks are taken off)
    assert blocks.parse("page: nonsense\n").page == "content"
    assert blocks.parse("page: end\n").page == "closing"
    # a line ahead of the heading does not cost the page its heading; after a block, "title:" is text
    wide = blocks.parse("标题：不是字段\ntitle：全角冒号\n【bullets】\n左｜右\na \\| b\nlead: said in a block")
    assert wide.title == "全角冒号" and wide.lead == ""
    assert wide.blocks[0].items[0].fields == ["标题：不是字段"]
    assert [it.fields for it in wide.blocks[1].items] == [["左", "右"], ["a | b"], ["lead: said in a block"]]


def test_no_text_makes_it_raise():
    for odd in (None, 7, "", "   \n\n", "|||\n| |", "[", "[]", "[cards", "@3", "\x00\ufffd\n[bars]\n\x00 | \x00",
                "[table]\n", "[compare]\n", "[quote]\n", "x" * 50000, "[bars]\na | b\nc\n| 4"):
        page = blocks.render(blocks.parse(odd))                          # type: ignore[arg-type]
        assert page.startswith("<!doctype html>") and "bk-page" in page
        blocks.render(blocks.parse(odd, partial=True))                   # type: ignore[arg-type]
    assert blocks.parse("x" * 50000).src == "x" * blocks.MAX_CHARS


def test_an_empty_sheet_is_still_a_page():
    page = blocks.render_text("")
    assert '<main class="bk-page bk-content' in page and "<title></title>" in page
    assert blocks.source(page) == ""


def test_text_is_escaped():
    page = blocks.render_text('title: a <b> & "c"\n[cards]\n<script>alert(1)</script> | x < y & z | <i>\n[note]\n</main>')
    assert "<script" not in page and "<b>" not in page and "<i>" not in page.split("</head>")[1].replace('<i class=', "")
    assert "a &lt;b&gt; &amp; &quot;c&quot;" in page and "x &lt; y &amp; z" in page
    assert page.count("</main>") == 1


def test_the_sheet_can_be_got_back_from_the_page():
    text = SEVEN + 'tail "quoted" <x> & more | ｜\n'
    s = blocks.parse(text)
    page = blocks.render(s)
    assert blocks.source(page) == s.src == text.strip("\n")
    assert blocks.parse(blocks.source(page)) == s
    assert blocks.source("<!doctype html><html><body><p>a page of another kind</p></body></html>") is None
    assert blocks.source(None) is None                                    # type: ignore[arg-type]


def test_the_same_sheet_gives_the_same_bytes():
    assert blocks.render_text(SEVEN, motif="waves") == blocks.render(blocks.parse(SEVEN), motif="waves")
    assert blocks.render_text(SEVEN) != blocks.render_text(SEVEN, motif="waves")


def test_a_page_has_no_style_no_script_and_names_no_colour():
    for text in (SEVEN, EVERY_KIND, MORE_KINDS, "page: cover\ntitle: T\n[tags]\na",
                 "page: closing\ntitle: T\n[bullets]\na\n[note]\nb"):
        for motif in (None,) + blocks.MOTIFS:
            page = blocks.render_text(text, motif=motif)
            body = page.split("</head>")[1]
            assert "<style" not in page and "<script" not in page and "<link" not in page
            assert not re.search(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(|\bfill=|\bstroke=|\bcolor\s*[:=]", body)
            for style in re.findall(r'style="([^"]*)"', body):
                assert re.fullmatch(INLINE, style), style
            assert len(re.findall(r"<main\b", body)) == 1 and body.count("</main>") == 1


def test_the_stylesheet_names_no_colour_and_only_its_own_classes():
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|hsla?\(", CSS)
    assert set(re.findall(r"var\((--[a-z0-9-]+)", CSS)) - OWN <= PALETTE
    rules = re.sub(r"/\*.*?\*/", "", CSS, flags=re.S)
    assert all(name.startswith("bk-") for name in re.findall(r"\.([A-Za-z_][\w-]*)", re.sub(r"\{[^}]*\}", "{}", rules)))
    assert "@keyframes" not in CSS and "transition" not in CSS and "animation" not in CSS


def test_every_class_a_page_uses_is_in_the_stylesheet():
    used: set[str] = set()
    for text in (SEVEN, EVERY_KIND, MORE_KINDS, "page: cover\ntitle: A long title for a cover page\n[tags]\na",
                 "page: closing\ntitle: T\n[bullets]\na | b\nc\nd\ne\n[note]\nc", "[compare] a | b | c\nx | 1 | 2 | 3",
                 "[stats]\n1,234,567,890,123 km of something | l", "[bullets]\n" + "p\n" * 6,
                 "[steps]\na\n[timeline]\nb | c"):
        used |= classes(blocks.render_text(text, motif="rings"))
    known = set(re.findall(r"\.(bk-[\w-]+)", CSS))
    assert {c for c in used if not c.startswith("bk-is-") and c not in known} == set()
    assert {c for c in used if not c.startswith("bk-")} == set()


def test_the_narration_steps_follow_the_page_and_the_marks():
    page = blocks.render_text(SEVEN)
    assert re.search(r'<header class="bk-head" data-step="1" data-alice-id="head"', page)
    assert re.search(r'class="bk-block bk-is-cards" data-step="2" data-alice-id="b1"', page)
    assert re.search(r'class="bk-note" data-step="3" data-alice-id="note"', page)
    assert 'data-alice-id="b1-i1"' in page and 'data-alice-id="b1-i3"' in page
    assert not re.search(r'data-step="\d+" data-alice-id="b1-i', page)              # (an item has none of its own)
    marked = blocks.render_text("title: T\n[cards] caption @4\na | b @2\nc | d\n[bullets]\ne @9\n[note]\nf @5")
    assert re.search(r'bk-is-cards" data-step="4" data-alice-id="b1"', marked) and ">caption<" in marked
    assert 'data-step="2" data-alice-id="b1-i1"' in marked and "@" not in marked.split("</head>")[1]
    assert re.search(r'bk-is-bullets" data-step="3" data-alice-id="b2"', marked)
    assert 'data-step="9" data-alice-id="b2-i1"' in marked and re.search(r'bk-note" data-step="5"', marked)
    bare = blocks.render_text("[bullets]\na\n[bars]\nb | 1")
    assert re.search(r'bk-is-bullets" data-step="1"', bare) and re.search(r'bk-is-bars" data-step="2"', bare)
    ids = re.findall(r'data-alice-id="([^"]+)"', blocks.render_text(EVERY_KIND + MORE_KINDS))
    assert len(ids) == len(set(ids))


def test_a_sheet_is_told_from_an_html_page_by_how_it_starts():
    for text in ("page: content\n", "  \n[cards]\na", "title", "```\npage: cover", "```text\n[bullets]\n"):
        assert blocks.is_sheet(text), text
    for text in ("", "   ", "<!doctype html>", "\n<html>", "<", "```", "```html", "```html\n<!doctype html>", "```\n", None):
        assert not blocks.is_sheet(text), text                            # type: ignore[arg-type]


def test_a_cover_and_a_closing_page_have_their_own_layout():
    cover = blocks.render_text("page: cover\nkicker: K\ntitle: The title\nlead: L\n[tags]\none\ntwo\n[cards]\nthree | x",
                               motif="peaks")
    assert '<main class="bk-page bk-cover">' in cover and 'class="bk-cover-in" data-step="1"' in cover
    assert re.findall(r"<li>([^<]*)</li>", cover) == ["one", "two", "three"] and "bk-row" not in cover
    assert 'class="bk-motif bk-full"' in cover
    closing = blocks.render_text("page: closing\ntitle: The end\n[bullets]\na | b\nc\n[note]\nThanks")
    assert '<main class="bk-page bk-closing">' in closing and "bk-close-list" in closing
    assert re.search(r'class="bk-note" data-step="3" data-alice-id="note">Thanks<', closing)
    content = blocks.render_text(SEVEN, motif="waves")
    assert 'class="bk-motif bk-corner"' in content and "bk-has-motif" in content
    assert "bk-motif" not in blocks.render_text(SEVEN) and "bk-motif" not in blocks.render_text(SEVEN, motif="no such")
    assert "bk-motif" in blocks.render_text("motif: stars\n" + SEVEN)       # (a sheet may name its own)


def test_what_is_over_a_limit_is_left_out():
    s = blocks.parse("[bullets]\n" + "".join(f"point {i}\n" for i in range(40))
                     + "".join(f"[text]\nblock {i}\n" for i in range(9)))
    assert len(s.blocks) == blocks.MAX_BLOCKS and len(s.blocks[0].items) == blocks.LIMITS["bullets"]
    assert len(blocks.parse("[quote]\na | b\nc | d").blocks[0].items) == 1


def test_bars_are_drawn_as_shares_of_the_longest():
    page = blocks.render_text("[bars] Diameter, thousand km\nJupiter | 139.8\nSaturn | 69.9 | km\nNone | n/a\nEarth | 1,398")
    assert re.findall(r'style="--v:([0-9.]+)"', page) == ["10", "5", "0", "100"]
    assert ">69.9 km<" in page and ">Diameter, thousand km<" in page


def test_a_table_puts_numbers_to_the_right_and_a_compare_block_reads_its_sides():
    page = blocks.render_text("[table] Planet | Diameter | Moons\nEarth | 12,742 km | 1\nMars | 6,779 km | 2")
    assert page.count('<th class="bk-fig">') == 2 and "<th>Planet</th>" in page
    assert '<td class="bk-fig">12,742 km</td>' in page
    cmp3 = blocks.render_text("[compare] own | hosted\ncost | high | low\nspeed | slow | fast")
    assert "bk-asp" in cmp3 and cmp3.count("bk-cmp-aspect") == 2 and cmp3.count('class="bk-cmp-head') == 2
    assert "bk-asp" not in blocks.render_text("[compare] own | hosted\nhigh | low")


def test_few_words_are_set_large_and_many_small_and_narrow_blocks_share_a_row():
    few = blocks.render_text("title: T\n[bullets]\none\ntwo\nthree")
    assert "bk-d0" in few
    sentence = "a sentence that goes on for a while and then for a while longer still"
    many = blocks.render_text("title: T\n[cards]\n" + f"name | {sentence} | 1\n" * 8 + "[bullets]\n"
                              + f"{sentence} | {sentence}\n" * 6 + "[table] a | b | c | d\n" + "1 | 2 | 3 | 4\n" * 8)
    assert f"bk-d{len(blocks.SIZES) - 1}" in many
    side = blocks.render_text("title: T\n[bars]\na | 1\nb | 2\n[bullets]\none\ntwo")
    assert side.count('class="bk-row"') == 1 and side.count("bk-block") == 2
    stacked = blocks.render_text("title: T\n[stats]\n1 | a\n2 | b\n3 | c\n4 | d\n5 | e\n"
                                 "[table] a | b | c | d | e\n1 | 2 | 3 | 4 | 5")
    assert stacked.count('class="bk-row"') == 2


def test_a_page_from_a_sheet_goes_through_the_page_and_the_draft_documents():
    page = blocks.render_text(SEVEN, motif="waves")
    shown = render_page(page, token="t", theme=CSS, palette=":root{--bg:#FFFFFF;}")
    body = shown[shown.index("<body"):]
    # one element under the body besides the bridge: the sheet the bridge may scale as a whole
    assert len(re.findall(r"<main\b", body)) == 1 and body.index("<main") < body.index("<script>")
    growing = blocks.render_text("page: content\ntitle: The seven nations\n[cards]\nMondstadt | The c", partial=True)
    draft = render_draft(growing, theme=CSS, palette=":root{--bg:#FFFFFF;}")
    assert draft is not None and "The seven nations" in draft and "<script" not in draft
    # a sheet with nothing in it yet is an empty page, not "no page": whoever shows drafts waits for a heading
    nothing = blocks.parse("page: con", partial=True)
    assert not (nothing.title or nothing.kicker or nothing.lead or nothing.blocks)


def test_the_guide_is_short_and_names_every_kind():
    assert len(blocks.GUIDE) < 1700
    for kind in blocks.KINDS:
        if kind != "tags":
            assert f"[{kind}]" in blocks.GUIDE
    assert "[tags]" in blocks.GUIDE and "page: cover" in blocks.GUIDE and "closing" in blocks.GUIDE
    example = blocks.GUIDE.split("\n\n")[1]                                # the example in it is a sheet itself
    assert set(re.findall(r"^\[(\w+)\]", example, re.M)) == set(blocks.KINDS) - {"tags"}
    made = blocks.parse(example)
    assert made.page == "content" and made.title and [b.kind for b in made.blocks][:2] == ["cards", "bullets"]
    assert "bk-row" in blocks.render(made)
    assert set(blocks.KINDS) >= set(blocks.LIMITS) and blocks.CSS_FILE == "blocks.css" and len(blocks.MOTIFS) >= 4


def test_what_a_model_writes_on_the_line_of_a_block_name_or_after_a_heading_is_not_lost():
    s = blocks.parse("page: content\ntitle: 故事的开端 @1\nlead: 一对兄妹在星海间失散。 @2\n"
                     "[bullets] @2\n坎瑞亚覆灭 @1\n[note] 故事由此开始。\n")
    assert (s.title, s.lead) == ("故事的开端", "一对兄妹在星海间失散。")
    note = [b for b in s.blocks if b.kind == "note"][0]
    assert [it.fields for it in note.items] == [["故事由此开始。"]] and note.head == []
    page = blocks.render(s)
    assert "故事由此开始。" in page and "@1" not in page.split("</head>")[1] and "@2" not in page.split("</head>")[1]
    q = blocks.parse("title: t\n[quote] 风带来故事的种子 | 温迪\n[tags] 蒙德 | 璃月\n")
    assert [(b.kind, [it.fields for it in b.items]) for b in q.blocks] == [
        ("quote", [["风带来故事的种子", "温迪"]]), ("tags", [["蒙德"], ["璃月"]])]
    # a caption stays a caption when the block has lines of its own
    t = blocks.parse("title: t\n[bars] 直径（千公里）\n木星 | 139.8\n")
    assert t.blocks[0].head == ["直径（千公里）"] and len(t.blocks[0].items) == 1


def test_a_block_whose_lines_have_not_come_yet_takes_no_room_and_breaks_nothing():
    for kind in blocks.KINDS:
        for page in blocks.PAGES:
            for partial in (True, False):
                doc = blocks.render(blocks.parse(f"page: {page}\ntitle: T\n[{kind}]\n", partial=partial), motif="stars")
                assert ">T</h1>" in doc and f"bk-is-{kind}" not in doc, (kind, page, partial)
    # ... and the page is whole as soon as the first line of the block is
    assert "bk-is-stats" in blocks.render(blocks.parse("title: T\n[stats]\n12,742 km | Earth\n", partial=True))
