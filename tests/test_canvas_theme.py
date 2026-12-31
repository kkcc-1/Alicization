"""The look of the pages: the stylesheet every page gets (harness/canvas/theme.py), the palettes of the built-in
one (palettes.py), and where both go into a page, a draft, the rules and the page builder's prompt."""

from __future__ import annotations

import asyncio
import os
import re

import httpx
import pytest

from alicization.harness.canvas import CANVAS_DEFAULTS, canvas_config, palettes
from alicization.harness.canvas.artifacts import contract
from alicization.harness.canvas.render import BRIDGE_JS, CSP, DRAFT_CSP, render_draft, render_page
from alicization.harness.canvas.runner import CanvasRunnerBackend
from alicization.harness.canvas.theme import GUIDE_CHARS, THEME_BYTES, load_theme
from canvas_fakes import canvas_stack, make_canvas
from test_canvas_commands import _Ctl
from test_canvas_runner import LLM, Endpoint, _turn

PAGE = ("<!doctype html><html><head><title>t</title><style>.mine{color:red}</style></head>"
        "<body><main class=\"page\"><h1>t</h1></main></body></html>")
HEX = re.compile(r"^#[0-9A-F]{6}$")


# ---------------------------------------------------------------------------------------------------- palettes
def test_the_palettes_come_in_categories_with_a_rating_and_one_is_the_default():
    reg = palettes.registry()
    assert reg["default"] == palettes.DEFAULT == "anime/nilou"
    assert [(c["id"], len(c["palettes"])) for c in reg["categories"]] == [("anime", 8), ("museum", 5), ("academic", 4),
                                                                         ("traditional", 3)]
    first = reg["categories"][0]["palettes"][0]
    assert (first["ref"], first["rating"], first["name"]["zh"]) == ("anime/nilou", 5.0, "妮露")
    for c in reg["categories"]:
        assert set(c["name"]) == {"zh", "en", "ja"}
        ratings = [p["rating"] for p in c["palettes"]]
        assert ratings == sorted(ratings, reverse=True) and all(0 < r <= 5 for r in ratings)      # best first
        for p in c["palettes"]:
            assert p["ref"] == f"{c['id']}/{p['id']}" and set(p["name"]) == {"zh", "en", "ja"}
            assert len(p["dots"]) == 5 and all(HEX.match(x) for x in p["dots"])
            assert all(HEX.match(v) for v in p["vars"].values())
            assert {"bg", "surface", "ink", "ink-muted", "border", "accent", "accent-ink", "accent-soft",
                    *(f"s{i}" for i in range(1, 9)), *(f"s{i}-ink" for i in range(1, 9))} <= set(p["vars"])


def test_every_palette_can_be_read():
    for _, _, presets in palettes.CATEGORIES:
        for p in presets:
            v = palettes.palette_vars(p)
            assert len(set(p[7])) == 8, p[0]                                  # eight series colours, all different
            for text in ("ink", "ink-muted", "accent-ink", "accent-2-ink"):
                for ground in ("bg", "surface"):
                    assert palettes.contrast(v[text], v[ground]) >= palettes.TEXT_CONTRAST, (p[0], text, ground)
            for i in range(1, 9):                                             # the label on a series colour: the better of two
                on = palettes.contrast(v[f"s{i}-ink"], v[f"s{i}"])
                assert on >= max(palettes.contrast("#FFFFFF", v[f"s{i}"]), palettes.contrast(v["ink"], v[f"s{i}"])) - 1e-9


def test_a_palette_is_one_block_of_variables_the_page_bridge_takes():
    css = palettes.palette_css()
    assert css == palettes.palette_css("anime/nilou") and "--bg:#F8F2EC;" in css and "--accent:#D64F38;" in css
    assert "--s1:#376795;" in palettes.palette_css("museum/hiroshige")
    # the bridge takes nothing but this shape (render.py, VARS)
    shape = re.search(r"var VARS = /(.+?)/,", BRIDGE_JS).group(1)
    for _, _, presets in palettes.CATEGORIES:
        for p in presets:
            assert re.match(shape, palettes.vars_css(palettes.palette_vars(p)))
    for bad in ("anime/nobody", "nilou", "nowhere/nilou"):
        with pytest.raises(ValueError):
            palettes.palette_css(bad)


# ------------------------------------------------------------------------------------------------------- theme
def test_no_theme_unless_one_is_set():
    assert CANVAS_DEFAULTS["theme_css"] is None and load_theme(None) is None
    for off in ("", "off", "none", " OFF "):
        c = canvas_config({"enabled": True, "theme_css": off, "theme_guide": "", "theme_palette": ""})
        assert (c["theme_css"], c["theme_guide"], c["theme_palette"]) == (None, None, None)
    for bad in ({"theme_guide": "/x/guide.txt"}, {"theme_palette": "anime/nilou"}, {"theme_css": 3},
                {"theme_css": "default", "theme_palette": "anime/nobody"}):
        with pytest.raises(ValueError):
            canvas_config({"enabled": True, **bad})
    with pytest.raises(ValueError):
        load_theme(None, "/x/guide.txt")


def test_the_built_in_theme_names_no_colour_and_moves_nothing():
    t = load_theme("default")
    assert t.name == "default" and t.palette == "anime/nilou" and t.vars_css == palettes.palette_css()
    assert load_theme("default", None, "academic/nature_npg").vars_css == palettes.palette_css("academic/nature_npg")
    assert t.registry()["default"] == "anime/nilou"
    assert len(t.css.encode()) < 28 * 1024 and 0 < len(t.guide) <= GUIDE_CHARS
    assert t.sheets and ".bk-cards" in t.css and "/*" not in t.css.split(".bk-", 1)[1]   # the layouts of content sheets, lean
    for part in (".card", ".kpi", ".bar-chart", ".seg-bar", ".flow", ".tbl", ".grid-2", ".grid-3", ".banner"):
        assert part in t.css
    assert "@keyframes" not in t.css and "transition: none" in t.css and "animation: none" in t.css
    assert "url(" not in t.css and "@import" not in t.css                    # nothing is fetched
    # every colour a palette sets is read, and no colour is written out but the three of meaning
    used = set(re.findall(r"var\(--([a-z0-9-]+)", t.css))
    assert set(palettes.palette_vars(palettes.find("anime/nilou"))) <= used | {"accent-2"}     # (that one is for a drawing)
    assert "var(--accent-2)" in t.guide
    assert len(set(re.findall(r"#[0-9a-fA-F]{6}\b", t.css))) == 5


def test_a_stylesheet_of_ones_own_is_a_plain_file_of_a_sane_size(tmp_path):
    css, guide = tmp_path / "mine.css", tmp_path / "mine.txt"
    css.write_text(".box{color:#123456}", encoding="utf-8")
    guide.write_text('<div class="box">a box</div>\n', encoding="utf-8")
    t = load_theme(str(css), str(guide))
    assert (t.css, t.guide, t.palette, t.vars_css, t.registry()) == (".box{color:#123456}", '<div class="box">a box</div>', None, "", None)
    assert load_theme(str(css)).guide == ""                                   # no guide: the writer is told nothing
    with pytest.raises(ValueError):
        load_theme(str(css), None, "anime/nilou")                             # palettes are the built-in theme's
    link = tmp_path / "link.css"
    os.symlink(css, link)
    big = tmp_path / "big.css"
    big.write_bytes(b"a" * (THEME_BYTES + 1))
    binary = tmp_path / "bin.css"
    binary.write_bytes(b"\xff\xfe\x00x")
    long_guide = tmp_path / "long.txt"
    long_guide.write_text("x" * (GUIDE_CHARS + 1), encoding="utf-8")
    other = tmp_path / "mine.scss"
    other.write_text(".box{}", encoding="utf-8")
    for bad in ("mine.css", str(link), str(big), str(binary), str(tmp_path / "missing.css"), str(tmp_path), str(other)):
        with pytest.raises(ValueError):
            load_theme(bad)
    with pytest.raises(ValueError):
        load_theme(str(css), str(long_guide))


# ------------------------------------------------------------------------------------------------- in the page
def test_the_stylesheet_goes_in_before_the_pages_own_and_changes_no_policy():
    t = load_theme("default")
    plain = render_page(PAGE, token="a")
    doc = render_page(PAGE, token="a", theme=t.css, palette=t.vars_css)
    assert plain == render_page(PAGE, token="a", theme=None, palette=None)
    assert "<style data-alice-theme" not in plain                             # off: the page is what it was
    head = doc[: doc.index("<style data-alice-theme>")]
    assert head == plain[: len(head)] and head.count("Content-Security-Policy") == 1
    theme_at, vars_at, own_at = (doc.index(x) for x in ("<style data-alice-theme>", "<style data-alice-theme-vars>", "<style>.mine"))
    assert theme_at < vars_at < own_at                                        # the page's own rules come last and win
    assert doc.count("<style data-alice-theme>") == doc.count("<style data-alice-theme-vars>") == 1
    assert f"<style data-alice-theme-vars>{t.vars_css}</style>" in doc
    assert doc[own_at:] == plain[plain.index("<style>.mine"):]                # and the page itself is as written
    # a theme without a palette (a stylesheet of the deployment's own): one block
    assert "data-alice-theme-vars>" not in render_page(PAGE, theme=".x{}").split("<style>.mine")[0]


def test_a_stylesheet_cannot_end_its_element_early():
    evil = "a{}</style><script>alert(1)</script><STYLE>b{}</Style >"
    doc = render_page(PAGE, theme=evil, palette=":root{--x:#000000;}</style><b>")
    head = doc[: doc.index("<style>.mine")]
    assert head.count("</style>") == 2 and "<script>alert(1)" not in head.replace("<\\/style><script>alert(1)", "")
    assert "</style><b>" not in head and "<\\/style><b>" in head
    draft = render_draft("<!doctype html><html><body><h1>t</h1>", theme=evil, palette=":root{--x:#000000;}")
    assert draft.count("</style>") == 2 and "default-src" in draft.split("<style")[0] and DRAFT_CSP.split(";")[1].strip() == "style-src 'unsafe-inline'"


def test_a_draft_gets_the_same_look():
    t = load_theme("default")
    text = "<!doctype html><html><head><title>t</title></head><body><main class=\"page\"><h1>t</h1><div cla"
    plain = render_draft(text)
    draft = render_draft(text, theme=t.css, palette=t.vars_css)
    assert "<style data-alice-theme" not in plain
    assert f"<style data-alice-theme-vars>{t.vars_css}</style>" in draft and draft.endswith(plain[plain.index("<html>"):])
    assert CSP not in draft and "script-src" not in draft.split("<style")[0]  # still nothing runs in it


# ------------------------------------------------------------------------------------- what the writer is told
def test_the_writer_is_told_the_parts_only_with_a_theme():
    t = load_theme("default")
    assert contract(["chart"]) == contract(["chart"], "")
    themed = contract(["chart"], t.guide)
    assert themed.startswith(contract(["chart"])) and t.guide in themed and "stylesheet is already on every page" in themed
    assert "stylesheet" not in contract(["chart"])


def test_the_page_builder_writes_for_the_theme_and_its_drafts_carry_it(tmp_path):
    async def run(theme):
        ep = Endpoint(titles=("叶绿体",))
        cfg = canvas_config({"enabled": True, "runner": {"enabled": True, "llm": LLM, "stream": False}})["runner"]
        be = CanvasRunnerBackend(cfg, libs=[], transport=httpx.MockTransport(ep), theme=theme)
        d = tmp_path / ("themed" if theme else "plain")
        d.mkdir()
        sess = await be.create_session(str(d))
        await _turn(be, sess, "讲讲叶绿体")
        await be.close()
        plan, page = ([b for k, b in ep.calls if k == kind][-1]["messages"][0]["content"] for kind in ("plan", "page-1"))
        return be, plan, page

    t = load_theme("default")
    be, plan, page = asyncio.run(run(t))
    assert t.guide in page and "stylesheet is already on the page" in page and "never more than 8 KB" in page
    assert (be.theme_css, be.theme_vars) == (t.css, t.vars_css)
    be, plan0, page0 = asyncio.run(run(None))
    assert "stylesheet" not in page0 and t.guide not in page0 and (be.theme_css, be.theme_vars) == (None, None)
    assert plan != plan0                                                      # (the plan's style line differs too)


# -------------------------------------------------------------------------------------------- server to browser
def test_pages_and_palettes_reach_the_browser_with_the_theme_on(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path, canvas={"theme_css": "default", "theme_palette": "museum/hiroshige"})
        cid = await make_canvas(rt, host, be, ["是什么"])
        doc = hub.document(rt.user_id, cid, 0)[0]
        assert "<style data-alice-theme>" in doc and "--s1:#376795;" in doc.split("</style>")[1]
        assert "stylesheet is already on every page" in hub.contract()
        themes = rt.canvas_themes()
        assert themes["default"] == "museum/hiroshige" and len(themes["categories"]) == 4
        # the palettes go out once, before the first boards, and not into the session log
        ctl = _Ctl(rt)
        ctl._canvas_user_said()
        await ctl._canvas_push()
        await ctl._canvas_push()
        assert [e["type"] for e in ctl.sent] == ["canvas.themes"] and ctl.sent[0]["default"] == "museum/hiroshige"
        assert [k for k, _ in ctl.events] == ["canvas.boards", "canvas.boards"]
        assert [f for k, f in ctl.logs if k == "canvas.themes"] == [{"default": "museum/hiroshige"}]
        await host.shutdown()

    asyncio.run(run())


def test_nothing_of_it_without_a_theme(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path)
        cid = await make_canvas(rt, host, be, ["是什么"])
        assert hub.theme is None and rt.canvas_themes() is None
        assert "<style data-alice-theme" not in hub.document(rt.user_id, cid, 0)[0]
        assert "stylesheet" not in hub.contract()
        ctl = _Ctl(rt)
        ctl._canvas_user_said()
        await ctl._canvas_push()
        assert ctl.sent == [] and [k for k, _ in ctl.events] == ["canvas.boards"]
        await host.shutdown()

    asyncio.run(run())
