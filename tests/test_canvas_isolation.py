"""The canvas leaves everything else as it was: off, nothing of it reaches the reply model; it cannot be on in a
benchmark run; its package reaches neither the reply model's code nor the controller; its deploy overlay adds the
canvas block to the parent config and nothing else."""

from __future__ import annotations

import ast
import copy
import json
import os
from pathlib import Path

import pytest

from alicization.config import load_pipeline_config
from alicization.harness.agent_host import AgentTaskHost
from alicization.harness.canvas import canvas_config
from alicization.harness.canvas.tools import CANVAS_RULES
from alicization.harness.runtime import HarnessRuntime
from canvas_fakes import FakeBackend, FakeRegistry, canvas_stack

pytest.importorskip("fastapi")                # (the start-up checks live with the server: serving/app.py)
from alicization.serving.app import create_app, validate_harness_config  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO / "src" / "alicization" / "harness" / "canvas"
OVERLAY = REPO / "configs" / "pipeline" / "deploy_v28_proactive_companion_canvas.yaml"
PARENT = REPO / "configs" / "pipeline" / "deploy_v28_proactive_companion_acp.yaml"
# every sub-block set, and the page builder switched on with an endpoint: with ``enabled: false`` none of it counts
OFF_BUT_FILLED_IN = {"enabled": False, "auto_allow_scoped_writes": True, "steer": {"mode": "now"},
                     "lecture": {"auto_resume": False}, "commands": {"enabled": False},
                     "runner": {"enabled": True, "llm": {"base_url": "http://model.test/v1", "model": "m"}}}


def _told(rt) -> dict[str, str]:
    """Everything of the harness that reaches the reply model's prompt, as text."""
    return {"tools": json.dumps(rt.tool_schemas(reason=True), ensure_ascii=False),
            "rules": rt.rules_text(),
            "reminder": str(rt.reminder("zh", None, turn_id="t1", user_text="下一页"))}


def _plain(tmp_path, canvas=None, **harness):
    """A runtime over a host that was built without a canvas (what ``build_agent_host`` gives when it is off)."""
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    cfg = {"enabled": True, "background_agents": {"enabled": True}, **harness}
    if canvas is not None:
        cfg["canvas"] = canvas
    host = AgentTaskHost(FakeRegistry(FakeBackend()), state_path=":memory:", default_cwd=str(ws),
                         allowed_cwd_roots=[str(ws)])
    return HarnessRuntime(cfg, agent_host=host), host


def test_with_the_canvas_off_the_reply_model_is_told_what_it_was_told_without_it(tmp_path):
    import asyncio

    async def run():
        stop = {"stale_results": {"stop_phrases": True, "stop_agent": "all"}}
        for harness in ({}, stop):
            absent, h1 = _plain(tmp_path / "a", **harness)                       # no ``canvas`` key at all
            off, h2 = _plain(tmp_path / "b", canvas={"enabled": False}, **harness)
            filled, h3 = _plain(tmp_path / "c", canvas=OFF_BUT_FILLED_IN, **harness)
            base = _told(absent)
            assert _told(off) == base and _told(filled) == base                  # to the byte
            assert "canvas" not in base["tools"] and CANVAS_RULES not in base["rules"] and "［画面］" not in base["reminder"]
            for rt in (absent, off, filled):
                assert rt.canvas_on is False and rt.canvas_session is None
                assert rt.registry.get("canvas_control") is None and rt.canvas_boards() == {"boards": []}
                assert rt.on_canvas_action({"type": "canvas.action", "action": "close"}) is None

            # and switched on, what it is told grows by exactly this: one tool, one argument of ``handoff``, its rules
            on, host, _hub, _be, _floor = canvas_stack(tmp_path / "on", harness=harness)
            got = _told(on)
            assert got["rules"] == base["rules"] + "\n" + CANVAS_RULES
            assert got["reminder"] == base["reminder"]                           # (no canvas yet: no screen line)
            was, now = json.loads(base["tools"]), json.loads(got["tools"])
            assert [t["function"]["name"] for t in now if t not in was] == ["handoff", "canvas_control"]
            new = copy.deepcopy(next(t for t in now if t["function"]["name"] == "handoff"))
            assert new["function"]["parameters"]["properties"].pop("deliverable")["enum"] == ["canvas"]
            assert new == next(t for t in was if t["function"]["name"] == "handoff")
            assert [t for t in now if t["function"]["name"] != "canvas_control" and t != new
                    and t["function"]["name"] != "handoff"] == [t for t in was if t["function"]["name"] != "handoff"]
            for h in (h1, h2, h3, host):
                await h.shutdown()

    asyncio.run(run())


def test_a_benchmark_run_refuses_to_start_with_the_canvas_on(tmp_path, monkeypatch):
    pytest.importorskip("python_multipart")       # (create_app declares an upload route)
    monkeypatch.setenv("ALICIZATION_BENCH", "1")
    with pytest.raises(ValueError, match="ALICIZATION_BENCH=1 forbids.*canvas=True"):
        create_app(str(OVERLAY))
    # the canvas alone is enough: here nothing else that a benchmark forbids is on (not even the harness)
    alone = tmp_path / "alone.yaml"
    alone.write_text("name: t\ncontroller:\n  harness:\n    enabled: false\n    canvas:\n      enabled: true\n")
    with pytest.raises(ValueError, match="background_agents=False.*canvas=True"):
        create_app(str(alone))
    alone.write_text("name: t\ncontroller:\n  harness:\n    enabled: false\n    canvas:\n      enabled: false\n")
    assert create_app(str(alone)) is not None                                    # off: a benchmark config as before


def _imports(path: Path) -> list[str]:
    """Every module a file imports, relative imports resolved against the canvas package."""
    out = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = "alicization.harness.canvas".split(".")
            mod = ".".join(base[: len(base) - node.level + 1] + ([node.module] if node.module else [])) \
                if node.level else node.module or ""
            out += [mod] + [f"{mod}.{a.name}" for a in node.names]
    return out


def test_the_canvas_package_reaches_neither_the_reply_model_nor_the_controller():
    files = sorted(PACKAGE.glob("*.py"))
    assert {"runner.py", "lecture.py", "session.py", "steer.py", "announcer.py", "commands.py", "hub.py",
            "artifacts.py", "board.py", "render.py", "tools.py", "__init__.py"} <= {f.name for f in files}
    for f in files:
        bad = [m for m in _imports(f) if m.split(".")[:2] in (["alicization", "brain"], ["alicization", "core"])]
        assert not bad, f"{f.name} imports {bad}"
    # (the scan sees an import wherever it is written: at the top of a file, inside a function, relative)
    probe = PACKAGE / "runner.py"
    assert "alicization.harness.llm" in _imports(probe) and "alicization.harness.canvas.artifacts" in _imports(probe)


def test_the_tws_overlay_adds_the_thinking_workers_and_leaves_the_canvas_alone(monkeypatch):
    for name in ("DEPLOY_DEFAULT_BRAIN", "ALICIZATION_CANVAS_THEME_CSS", "ALICIZATION_CANVAS_THEME_GUIDE",
                 "ALICIZATION_CANVAS_THEME_PALETTE"):
        monkeypatch.delenv(name, raising=False)
    pipeline = OVERLAY.parent
    both = load_pipeline_config(str(pipeline / "deploy_v28_proactive_companion_canvas_tws.yaml"))
    canvas, tws = load_pipeline_config(str(OVERLAY)), load_pipeline_config(str(pipeline / "deploy_v28_tws.yaml"))
    # the canvas, and everything else of the harness, is the canvas config's
    assert both["controller"]["harness"] == canvas["controller"]["harness"]
    # the workers are the TWS config's three of the local model (same sockets, same settings) and the parent's rest
    mine = {b["id"]: b for b in both["brains"]["items"]}
    theirs = {b["id"]: b for b in tws["brains"]["items"]}
    assert list(mine) == ["qwen38", "qwen38_tws", "qwen38_tws_spkfirst", "flash"]
    for bid in ("qwen38", "qwen38_tws", "qwen38_tws_spkfirst"):
        assert mine[bid] == theirs[bid], bid
    assert mine["flash"] == {b["id"]: b for b in canvas["brains"]["items"]}["flash"]
    assert both["brains"]["default"] == tws["brains"]["default"] == "qwen38_tws_spkfirst"
    assert both["controller"]["history_interrupted_suffix"] == tws["controller"]["history_interrupted_suffix"]
    # nothing else differs from the canvas config
    rest = lambda c: {k: v for k, v in c.items() if k not in ("brains", "name", "controller")}       # noqa: E731
    ctl = lambda c: {k: v for k, v in c["controller"].items() if k != "history_interrupted_suffix"}  # noqa: E731
    assert rest(both) == rest(canvas) and ctl(both) == ctl(canvas)
    # the plain worker stays one setting away, and the canvas config itself still starts with it
    monkeypatch.setenv("DEPLOY_DEFAULT_BRAIN", "qwen38")
    assert load_pipeline_config(str(pipeline / "deploy_v28_proactive_companion_canvas_tws.yaml"))["brains"]["default"] == "qwen38"
    monkeypatch.delenv("DEPLOY_DEFAULT_BRAIN")
    assert canvas["brains"]["default"] == "qwen38" and [b["id"] for b in canvas["brains"]["items"]] == ["qwen38", "flash"]


def test_the_overlay_adds_the_canvas_block_to_its_parent_and_nothing_else(monkeypatch):
    monkeypatch.delenv("DEPLOY_DEFAULT_BRAIN", raising=False)
    for name in ("ALICIZATION_CANVAS_THEME_CSS", "ALICIZATION_CANVAS_THEME_GUIDE", "ALICIZATION_CANVAS_THEME_PALETTE"):
        monkeypatch.delenv(name, raising=False)
    cfg, parent = load_pipeline_config(str(OVERLAY)), load_pipeline_config(str(PARENT))
    harness = cfg["controller"]["harness"]
    validate_harness_config(harness)
    cv = canvas_config(harness["canvas"])
    assert cv["enabled"] is True and cv["auto_allow_scoped_writes"] is True and cv["runner"]["enabled"] is False
    # what the file spells out is what the code does anyway: only ``enabled`` and the look of the pages (the
    # built-in theme in its default colours; the environment can name another, or "off") differ from the defaults
    assert cv == canvas_config({"enabled": True, "auto_allow_scoped_writes": True, "theme_css": "default"})
    assert (cv["theme_guide"], cv["theme_palette"]) == (None, None)
    monkeypatch.setenv("ALICIZATION_CANVAS_THEME_CSS", "off")
    assert canvas_config(load_pipeline_config(str(OVERLAY))["controller"]["harness"]["canvas"])["theme_css"] is None
    monkeypatch.delenv("ALICIZATION_CANVAS_THEME_CSS")
    for block in ("progress", "commands", "steer", "lecture"):
        assert set(harness["canvas"][block]) == set(cv[block]), block             # every setting is shown
    # the reply workers are the parent's, none of which thinks while it speaks
    brains = cfg["brains"]
    assert brains["default"] == "qwen38" and brains == parent["brains"]
    assert not [b["id"] for b in brains["items"] if "tws" in b["id"].lower()]
    rest = copy.deepcopy(cfg)
    del rest["controller"]["harness"]["canvas"]
    rest["name"] = parent["name"]
    assert rest == parent and "canvas" not in parent["controller"]["harness"]
    assert "ALICIZATION_BENCH=1 refuses this config" in OVERLAY.read_text(encoding="utf-8")


def test_a_bad_canvas_block_stops_the_start():
    ok = {"enabled": True, "background_agents": {"enabled": True}}
    validate_harness_config({**ok, "canvas": {"enabled": True}})
    for bad, what in (({"enabeld": True}, "unknown"), ({"enabled": True, "scan_ms": 5}, "scan_ms"),
                      ({"max_pages": 0}, "max_pages"), ({"root": 3}, "root"),
                      ({"steer": {"mode": "later"}}, "steer"), ({"lecture": {"page_gap_ms": -1}}, "lecture"),
                      ({"progress": {"speed": 1}}, "progress"), ({"commands": {"write_hold_ms": "soon"}}, "commands"),
                      ({"runner": {"concurrency": 0}}, "runner"), ({"runner": {"llm": {"model": "m"}}}, "runner")):
        with pytest.raises(ValueError, match=what):
            validate_harness_config({**ok, "canvas": bad})
    # pages are made by background agents: the canvas cannot be on without them
    for harness in ({"enabled": True, "canvas": {"enabled": True}},
                    {"enabled": True, "background_agents": {"enabled": False}, "canvas": {"enabled": True}}):
        with pytest.raises(ValueError, match="background_agents"):
            validate_harness_config(harness)
    validate_harness_config({"enabled": True, "canvas": {"enabled": False}})      # off needs nothing
    assert os.environ.get("ALICIZATION_BENCH", "") in ("", "0")                   # (these tests are no benchmark run)


def test_the_page_knows_every_canvas_event_the_server_sends():
    import re

    hooks = (REPO / "src" / "alicization" / "core" / "canvas_hooks.py").read_text(encoding="utf-8")
    engine = (REPO / "web" / "js" / "engine.js").read_text(encoding="utf-8")
    sent = set(re.findall(r'_emit\(\s*"(canvas\.[a-z_]+)"', hooks))
    sent |= set(re.findall(r'"type":\s*"(canvas\.[a-z_]+)"', hooks))
    assert {"canvas.boards", "canvas.page", "canvas.view", "canvas.action"} <= sent
    known = engine[engine.index("const DIAGNOSTIC_EVENTS"):engine.index("]);", engine.index("const DIAGNOSTIC_EVENTS"))]
    # handled, or known and only looked at for diagnosis: anything else counts as an event the page does not know
    lost = sorted(t for t in sent if f"case '{t}'" not in engine and f"'{t}'" not in known)
    assert not lost, lost

