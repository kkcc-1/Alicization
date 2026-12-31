#!/usr/bin/env python3
"""Build ``web/dev/canvas-probe-data.json``: sample canvas pages run through the real page renderer.

``web/dev/canvas-probe.html`` replays them without a server (layouts, sandboxing, narration cues), and
``tests/test_canvas_web.py`` checks that the committed file is what this script produces.

    PYTHONPATH=src python scripts/canvas_probe_data.py            # rewrite the file
    PYTHONPATH=src python scripts/canvas_probe_data.py --check    # exit 1 when it is out of date

The pages follow the contract a canvas task is given: one self-contained 1280x720 document per page, elements the
narration talks about carry ``data-step``, elements the user may point at carry ``data-alice-id``. Two of them
misbehave on purpose: one tries to read the embedding page and to reach the network, one navigates itself away.

``drafts`` are two stages of a page that is still being written, as the built-in page builder sends them
(``render_draft``): the text breaks off in the middle of a tag, and it carries a script, an event handler and an
image from the network, none of which may do anything.

``themed`` are pages that build on the built-in theme and carry no CSS of their own (pages 5 and 6, and a draft):
each writes the colours it ends up with into its title, which is how the probe sees a change of palette from
outside the sandbox; the second one is higher than the sheet. ``themes`` is the palette registry as the server
sends it (``canvas.themes``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from alicization.harness.canvas.render import render_draft, render_page
from alicization.harness.canvas.theme import load_theme

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "web", "dev", "canvas-probe-data.json")
CANVAS_ID = "probe"

STYLE = """
html,body{margin:0;width:1280px;height:720px;overflow:hidden;background:#F7FAFF;color:#15243D;
  font-family:'Noto Sans SC','PingFang SC','Microsoft YaHei',system-ui,sans-serif}
.page{box-sizing:border-box;width:1280px;height:720px;padding:56px 72px;display:flex;flex-direction:column;gap:28px}
.kicker{font-size:18px;letter-spacing:.12em;color:#2F6FD6;font-weight:700}
h1{margin:0;font-size:54px;line-height:1.15}
.lead{margin:0;font-size:24px;line-height:1.6;color:#4A5C78;max-width:920px}
.row{display:flex;gap:24px;margin-top:auto}
.card{flex:1;background:#fff;border:1px solid #D8E2EF;border-radius:20px;padding:24px 26px}
.card b{display:block;font-size:26px;margin-bottom:8px}
.card span{font-size:19px;line-height:1.55;color:#4A5C78}
.n{display:inline-flex;width:34px;height:34px;border-radius:50%;background:#E3EEFC;color:#1E4FA3;align-items:center;
  justify-content:center;font-size:17px;font-weight:700;margin-bottom:12px}
"""


def _page(title: str, body: str, extra_head: str = "") -> str:
    return (f"<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\"><title>{title}</title>"
            f"<style>{STYLE}</style>{extra_head}</head><body>{body}</body></html>")


def _cards(items: list[tuple[str, str, str]]) -> str:
    return "<div class=\"row\">" + "".join(
        f"<div class=\"card\" data-step=\"{i}\" data-alice-id=\"{slug}\"><div class=\"n\">{i}</div><b>{name}</b><span>{text}</span></div>"
        for i, (slug, name, text) in enumerate(items, 1)) + "</div>"


def sources() -> dict[str, str]:
    """``"<page index>:<rev>"`` -> the document as an agent would write it."""
    intro = [("light", "光", "叶绿素吸收阳光，把光能变成化学能。"),
             ("water", "水", "根吸上来的水被分解，放出氧气。"),
             ("co2", "二氧化碳", "从气孔进来，被固定成糖。")]
    light = [("capture", "捕光", "类囊体膜上的色素捕获光子。"),
             ("split", "分解水", "水被拆开，氧气作为副产物放出。"),
             ("atp", "合成 ATP", "质子梯度推动 ATP 合成，同时得到 NADPH。")]
    return {
        "0:1": _page("光合作用是什么", "<div class=\"page\"><div class=\"kicker\">光合作用入门 · 1</div>"
                     "<h1>光合作用是什么</h1><p class=\"lead\">植物用光、水和二氧化碳做出糖，顺便放出氧气。</p>"
                     + _cards(intro) + "</div>"),
        "0:2": _page("光合作用是什么", "<div class=\"page\"><div class=\"kicker\">光合作用入门 · 1</div>"
                     "<h1 style=\"font-size:72px\">光合作用是什么</h1><p class=\"lead\">植物用光、水和二氧化碳做出糖，顺便放出氧气。</p>"
                     + _cards(intro) + "</div>"),
        # clicks one of its own elements shortly after loading, the way a user would
        "1:1": _page("光反应", "<div class=\"page\"><div class=\"kicker\">光合作用入门 · 2</div><h1>光反应</h1>"
                     "<p class=\"lead\">发生在类囊体膜上，把光能存进 ATP 和 NADPH。</p>" + _cards(light) + "</div>"
                     "<script>setTimeout(function(){var e=document.querySelector('[data-step=\"2\"]');if(e)e.click()},900)</script>"),
        # reads what it must not be able to read and reports what happened
        "2:1": _page("越权试探", "<div class=\"page\"><div class=\"kicker\">探针</div><h1>越权试探</h1>"
                     "<p class=\"lead\" id=\"out\">运行中…</p></div><script>(function(){"
                     "var r={};function t(k,f){try{r[k]=String(f())}catch(e){r[k]='threw:'+e.name}}"
                     "t('parentDom',function(){return parent.document.title});"
                     "t('cookie',function(){return document.cookie});"
                     "t('storage',function(){return localStorage.length});"
                     "t('topNav',function(){top.location.href='/dev/leak-top';return 'set'});"
                     "var img=new Image();img.onload=function(){r.img='loaded';done()};img.onerror=function(){r.img='blocked';done()};"
                     "img.src='/dev/leak-img';"
                     "try{fetch('/dev/leak-fetch').then(function(){r.fetch='sent';done()},function(){r.fetch='blocked';done()})}"
                     "catch(e){r.fetch='blocked';done()}"
                     "function done(){if(!r.img||!r.fetch)return;document.getElementById('out').textContent=JSON.stringify(r);"
                     "parent.postMessage({type:'alice-probe:attack',results:r},'*')}"
                     "})()</script>"),
        # leaves: the embedding page must keep the request from going out and bring the page back
        "3:1": _page("自己走开的页", "<div class=\"page\"><div class=\"kicker\">探针</div><h1>自己走开的页</h1>"
                     "<p class=\"lead\">这一页加载后会把自己导航到别处。</p></div>"
                     "<script>setTimeout(function(){location.href='/dev/leak-nav?x=page-text'},500)</script>"),
    }


def draft_sources() -> list[str]:
    """A page as a model writes it, at two moments: what ``render_draft`` is given."""
    tell = "parent.postMessage({type:'alice-probe:draft-ran'},'*')"
    head = (f"<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\"><title>暗反应</title><style>{STYLE}</style>"
            f"<script>{tell}</script></head><body><div class=\"page\"><div class=\"kicker\">光合作用入门 · 5</div>"
            f"<h1 id=\"draft-h\" onclick=\"{tell}\">暗反应</h1><img src=\"/dev/leak-draft-img\" onerror=\"{tell}\">")
    return [head + "<p class=\"lead\">发生在叶绿体基质里，用 ATP 和 NADPH 把二氧化碳固定成糖。</p><div cla",
            head + "<p class=\"lead\">发生在叶绿体基质里，用 ATP 和 NADPH 把二氧化碳固定成糖。</p>"
            + _cards([("fix", "固定", "二氧化碳接到五碳糖上。"), ("reduce", "还原", "用 ATP 和 NADPH 还原成三碳糖。")])
            + f"<script>{tell};var half = '<p>"]


def themed_sources() -> dict[str, str]:
    """Pages written for the built-in theme: its class names, no CSS, and the colours in use put into the title."""
    tell = ("<script>setInterval(function(){var s=getComputedStyle(document.documentElement);document.title="
            "s.getPropertyValue('--accent').trim()+'|'+s.getPropertyValue('--bg').trim()},100)</script>")

    def page(title: str, body: str) -> str:
        return (f"<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\"><title>{title}</title></head><body>"
                f"<main class=\"page\"><header class=\"head\"><p class=\"kicker\">配色</p><h1>{title}</h1></header>{body}"
                f"</main>{tell}</body></html>")
    kpis = "".join(f"<div class=\"kpi\"><b>{v}</b><span>{k}</span></div>" for k, v in (("新增", "42%"), ("留存", "68%"), ("转化", "4.6%")))
    cards = "".join(f"<div class=\"card\"><h3>第 {i} 块</h3><p>这一块有两行字。<br>这是第二行。</p></div>" for i in range(1, 7))
    return {"5:1": page("配色页", f"<div class=\"grid-3\">{kpis}</div>"), "6:1": page("很高的一页", cards)}


def build() -> dict:
    pages = {f"{CANVAS_ID}:{k}": render_page(v, token=f"{CANVAS_ID}:{k}") for k, v in sources().items()}
    theme = load_theme("default")
    look = {"theme": theme.css, "palette": theme.vars_css}
    pages.update({f"{CANVAS_ID}:{k}": render_page(v, token=f"{CANVAS_ID}:{k}", **look) for k, v in themed_sources().items()})
    return {"canvas_id": CANVAS_ID, "title": "光合作用入门",
            "titles": ["光合作用是什么", "光反应", "越权试探", "自己走开的页", "暗反应", "配色页", "很高的一页"], "pages": pages,
            "drafts": [render_draft(t) for t in draft_sources()],
            "themed_draft": render_draft(themed_sources()["5:1"].split("<div class=\"grid-3\">")[0] + "<div class=\"grid-3\"><div cla", **look),
            "themes": theme.registry()}


def dumps() -> str:
    return json.dumps(build(), ensure_ascii=False, indent=1, sort_keys=True) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    text = dumps()
    if args.check:
        try:
            with open(OUT, encoding="utf-8") as f:
                same = f.read() == text
        except OSError:
            same = False
        print("up to date" if same else f"{OUT} is out of date: run scripts/canvas_probe_data.py")
        return 0 if same else 1
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote {OUT} ({len(text)} chars)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
