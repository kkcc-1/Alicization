"""Live Canvas in a real browser: the probe page's self-test (sandboxing, layouts, cues) under headless Chrome.

Skipped without a Chrome binary, without the ``websockets`` package, or where a loopback port cannot be opened.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(ROOT, "web")


def _read(*parts: str) -> str:
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as f:
        return f.read()


def test_the_page_and_the_hosted_build_load_the_canvas_module():
    index = _read("web", "index.html")
    assert '<link rel="stylesheet" href="css/canvas.css">' in index
    assert '<section id="canvasPanel" hidden' in index and index.index('id="canvasPanel"') < index.index('id="stage"')
    assert "import { createCanvasPanel } from './canvas.js';" in _read("web", "js", "main.js")
    assert os.path.exists(os.path.join(WEB, "css", "canvas.css")) and os.path.exists(os.path.join(WEB, "js", "canvas.js"))
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    try:
        import build_hosted
    finally:
        sys.path.pop(0)
    assert build_hosted.MODULES.index("canvas.js") < build_hosted.MODULES.index("main.js")
    bundle = build_hosted.bundle()                           # raises on an import it cannot resolve
    assert "const __mod_canvas = " in bundle and "const {createCanvasPanel} = __mod_canvas;" in bundle.replace("{ ", "{").replace(" }", "}")
    assert '"css/canvas.css"' in _read("scripts", "build_hosted.py")
    engine = _read("web", "js", "engine.js")
    for name in ("canvas.boards", "canvas.page", "canvas.view", "canvas.draft"):
        assert f"case '{name}':" in engine
    for lang_marker in ("'canvas.layout.main': 'Canvas'", "'canvas.layout.main': '画布为主'", "'canvas.layout.main': 'キャンバス中心'"):
        assert lang_marker in _read("web", "js", "i18n.js")


def test_every_task_status_has_words_in_the_panel():
    from alicization.harness.ledger import STATUSES

    panel, strings = _read("web", "js", "canvas.js"), _read("web", "js", "i18n.js")
    for status in sorted(STATUSES):
        key = f"'canvas.status.{status}': '"
        assert panel.count(key) == 1, status                 # the panel's own (English) words
        assert strings.count(key) == 3, status               # en, zh, ja


def test_probe_pages_are_what_the_renderer_produces():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "canvas_probe_data.py"), "--check"],
                       capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.path.join(ROOT, "src")})
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.fixture(scope="module")
def site():
    pytest.importorskip("websockets")
    from canvas_browser import StaticServer, find_chrome
    if find_chrome() is None:
        pytest.skip("no Chrome binary")
    try:
        srv = StaticServer(WEB)
    except OSError as e:                                     # no loopback listener in this sandbox
        pytest.skip(f"cannot listen on loopback: {e}")
    yield srv
    srv.close()


@pytest.mark.parametrize("width,height,narrow", [(1440, 900, False), (600, 1000, True)])
def test_probe_selftest_in_headless_chrome(site, tmp_path, width, height, narrow):
    from canvas_browser import Browser
    try:
        b = Browser(str(tmp_path / "profile"), width=width, height=height)
    except RuntimeError as e:
        pytest.skip(f"Chrome did not start: {e}")
    try:
        site.seen.clear()
        b.goto(f"{site.base}/dev/canvas-probe.html?selftest=1")
        b.wait("window.__selftest && window.__selftest.done", timeout=90)
        out = b.eval("window.__selftest")
    finally:
        b.close()
    assert out["info"].get("error") is None, out
    failed = sorted(k for k, v in out["checks"].items() if not v)
    assert not failed, (failed, out["info"])
    assert out["info"]["narrow"] is narrow
    assert len(out["checks"]) >= 56
    # nothing a page did reached this server: no sub-resource, no fetch, no navigation of a frame or of the top page
    leaked = [p for p in site.seen if "leak" in p]
    assert leaked == [], leaked
    assert any(p.startswith("/dev/canvas-probe-data.json") for p in site.seen)        # the log itself works


def test_frame_policy_is_what_stops_a_page_from_leaving(site, tmp_path):
    """The same self-navigating page, in a document without the panel's policy, does reach the server: the
    policy (not luck) is what the self-test's "no leak" result rests on."""
    from canvas_browser import Browser
    with open(os.path.join(WEB, "dev", "canvas-probe-data.json"), encoding="utf-8") as f:
        html = json.load(f)["pages"]["probe:3:1"]
    page = ("<!doctype html><html><body><script>var f=document.createElement('iframe');f.setAttribute('sandbox','allow-scripts');"
            "f.srcdoc=" + json.dumps(html).replace("</", "<\\/") + ";document.body.appendChild(f);window.__up=true;</script></body></html>")
    name = "/dev/_bare.html"
    from canvas_browser import StaticServer
    srv = StaticServer(WEB, extra={name: ("text/html; charset=utf-8", page.encode())})
    try:
        b = Browser(str(tmp_path / "profile"))
    except RuntimeError as e:
        srv.close()
        pytest.skip(f"Chrome did not start: {e}")
    try:
        b.goto(srv.base + name)
        b.wait("window.__up === true")
        import time
        end = time.time() + 10
        while time.time() < end and not any("leak-nav" in p for p in srv.seen):
            time.sleep(0.1)
    finally:
        b.close()
        srv.close()
    assert any(re.match(r"/dev/leak-nav\?x=page-text", p) for p in srv.seen), srv.seen
