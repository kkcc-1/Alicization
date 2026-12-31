"""Live Canvas (harness/canvas): CPU-only tests with a scripted backend, no model and no browser."""

from __future__ import annotations

import asyncio
import json
import os
import threading

import pytest

from alicization.harness.agent_host import AgentTaskHost
from alicization.harness.backends.types import BackendEvent, BackendSession, PermissionDetails, PermissionOption
from alicization.harness.canvas import canvas_config
from alicization.harness.canvas.artifacts import CanvasStore, CanvasWatcher, scoped_write
from alicization.harness.canvas.board import Board
from alicization.harness.canvas.hub import CanvasHub, plan_entries
from alicization.harness.canvas.render import CSP, render_page
from alicization.harness.runtime import HarnessConfig

from canvas_fakes import PAGE, FakeBackend, FakeRegistry, FakeRuntime, until, write


# ---------------------------------------------------------------------------------------------- config
def test_config_defaults_are_off_and_strict():
    c = canvas_config(None)
    assert c["enabled"] is False and c["auto_allow_scoped_writes"] is False
    assert c["progress"]["min_gap_s"] == 25.0 and c["progress"]["quiet_ms"] == 3000.0
    assert c["steer"] == {"mode": "boundary", "boundary_wait_s": 12.0}
    assert c["progress"]["absent_after_s"] == 180.0 and c["commands"] == {"enabled": True, "write_hold_ms": 1200.0}
    assert c["runner"] == {"enabled": False, "llm": None, "concurrency": 3, "extra_body": None, "stream": True}
    for bad in ({"progress": {"visible_gap_factor": 0}}, {"runner": {"concurrency": 0}}, {"runner": {"nope": 1}},
                {"runner": {"stream": "yes"}},
                {"runner": {"llm": {"base_url": "http://x", "model": "m", "api_key": "sk-inline"}}},
                {"commands": {"write_hold_ms": -1}}):
        with pytest.raises(ValueError):
            canvas_config(bad)
    assert canvas_config({"runner": {"llm": {"base_url": "http://x/v1", "model": "m"}}})["runner"]["llm"]["model"] == "m"
    with pytest.raises(ValueError):
        canvas_config({"nope": 1})
    with pytest.raises(ValueError):
        canvas_config({"progress": {"min_gap_s": -1}})
    with pytest.raises(ValueError):
        canvas_config({"steer": {"mode": "later"}})


def test_canvas_needs_background_agents():
    with pytest.raises(ValueError, match="background_agents"):
        HarnessConfig.from_mapping({"enabled": True, "canvas": {"enabled": True}})
    HarnessConfig.from_mapping({"enabled": True, "canvas": {"enabled": True},
                                "background_agents": {"enabled": True}})
    assert HarnessConfig.from_mapping({"enabled": True}).canvas == {}


# ---------------------------------------------------------------------------------------------- board
def test_board_revision_moves_only_on_visible_change():
    b = Board("c1", "u1")
    assert b.set_plan([("pending", "outline"), ("in_progress", "page one")], 1.0) and b.revision == 1
    assert not b.set_plan([("pending", "outline"), ("in_progress", "page one")], 2.0) and b.revision == 1
    assert b.sync_pages([{"file": "page-1.html", "title": "One", "notes": "say hi"}], 3.0) and b.revision == 2
    # notes are never visible: changing only them keeps the revision
    assert not b.sync_pages([{"file": "page-1.html", "title": "One", "notes": "say more"}], 4.0)
    assert b.pages[0].notes == ["say more"] and b.revision == 2
    p = b.publish_page("page-1.html", "d1", 10, 5.0)
    assert p is not None and p.rev == 1 and p.ready and b.revision == 3
    assert b.publish_page("page-1.html", "d1", 10, 6.0) is None and b.revision == 3      # same content
    assert b.publish_page("page-1.html", "d2", 11, 7.0).rev == 2
    assert [m.kind for m in b.milestones] == ["page_ready", "page_updated"]
    assert b.set_plan([("completed", "outline"), ("in_progress", "page one")], 8.0)
    assert b.milestones[-1].kind == "step_done"
    pub = b.public()
    assert "notes" not in json.dumps(pub) and "page-1.html" not in json.dumps(pub) and "d2" not in json.dumps(pub)
    assert pub["progress"] == {"done": 1, "total": 1} and pub["pages"][0] == {"index": 0, "id": "p1", "title": "One",
                                                                                 "rev": 2, "ready": True}
    # notes: a list (one beat per data-step) is kept as it is, a string is cut at sentence ends
    b.sync_pages([{"file": "page-1.html", "title": "One", "notes": ["先说定义。", "", "再看公式", 7]}], 9.0)
    assert b.pages[0].notes == ["先说定义。", "再看公式", "7"]
    b.sync_pages([{"file": "page-1.html", "title": "One", "notes": "先说定义。再看公式！Then the chart. Done"}], 9.5)
    assert b.pages[0].notes == ["先说定义。", "再看公式！", "Then the chart.", "Done"]
    # a page keeps its id when the order changes; a removed page is never listed again; ids are not reused
    b.sync_pages([{"file": "page-0.html", "title": "Zero"}, {"file": "page-1.html", "title": "One"}], 10.0)
    assert [(p.index, p.page_id, p.file) for p in b.pages] == [(0, "p2", "page-0.html"), (1, "p1", "page-1.html")]
    assert b.pages[1].rev == 2 and b.pages[1].notes == ["先说定义。", "再看公式！", "Then the chart.", "Done"]
    rev = b.revision
    assert b.delete_page(0, 11.0).file == "page-0.html" and b.delete_page(5, 11.0) is None and b.revision == rev + 1
    assert not b.sync_pages([{"file": "page-0.html", "title": "Zero"}, {"file": "page-1.html", "title": "One"}], 12.0)
    assert [(p.index, p.page_id) for p in b.pages] == [(0, "p1")] and b.milestones[-1].kind == "page_deleted"
    b.sync_pages([{"file": "page-1.html", "title": "One"}, {"file": "page-9.html", "title": "Nine"}], 13.0)
    assert b.pages[1].page_id == "p3"
    again = Board.from_json(b.to_json())
    assert again.deleted_files == ["page-0.html"] and again.next_page_seq == 4 and again.pages[0].notes == b.pages[0].notes
    assert [p.page_id for p in again.pages] == ["p1", "p3"]
    old_row = json.loads(b.to_json())
    for row in old_row["pages"]:
        row.pop("page_id")
        row["notes"] = "一句。两句。"
    old_row.pop("next_page_seq"), old_row.pop("deleted_files")
    legacy = Board.from_json(json.dumps(old_row))                # a board stored before pages had ids
    assert [p.page_id for p in legacy.pages] == ["p1", "p2"] and legacy.pages[0].notes == ["一句。", "两句。"]
    again = Board.from_json(b.to_json())
    assert again.revision == b.revision and again.pages[0].digest == "d2" and again.milestones[0].mid == "page:page-1.html:1"


def test_board_steers():
    b = Board("c1", "u1")
    s1, s2 = b.add_steer("bigger title", 1.0), b.add_steer("blue theme", 2.0)
    assert [s.seq for s in b.pending_steers()] == [1, 2]
    done = b.mark_steers([s1.seq, s2.seq], "applied", 3.0, task_id="t2")
    assert len(done) == 2 and not b.pending_steers() and b.milestones[-1].kind == "steer_applied"


def test_plan_entries_reads_the_activity_text():
    assert plan_entries("[completed] outline\n[in_progress] page 2\nnoise\n[pending] ") == [
        ("completed", "outline"), ("in_progress", "page 2")]


# ---------------------------------------------------------------------------------------------- watcher
def test_watcher_publishes_only_finished_pages(tmp_path):
    d = str(tmp_path)
    w = CanvasWatcher(d, update_settle_scans=3)
    write(os.path.join(d, "manifest.json"), json.dumps({"title": "Deck", "pages": [
        {"file": "page-2.html", "title": "Two"}, {"file": "page-1.html", "title": "One", "notes": "n"},
        {"file": "../evil.html"}, {"file": "page-3.html"}]}))
    write(os.path.join(d, "page-1.html"), PAGE.format(title="One", body=""))
    write(os.path.join(d, "page-2.html"), "<html><body><h1>half")            # not closed
    r = w.scan()
    assert r.title == "Deck" and [x["file"] for x in r.listed] == ["page-2.html", "page-1.html", "page-3.html"]
    assert r.finished == [] and "../evil.html" in r.skipped                  # first sight: nothing yet
    r = w.scan()
    assert [p.file for p in r.finished] == ["page-1.html"] and r.finished[0].title == "One"
    assert w.scan().finished == []                                           # unchanged: not again
    # an edit of a published page needs update_settle_scans quiet scans before it becomes a revision
    write(os.path.join(d, "page-1.html"), PAGE.format(title="One", body="<p>more</p>"))
    assert w.scan().finished == [] and w.scan().finished == [] and w.scan().finished == []
    assert [p.file for p in w.scan().finished] == ["page-1.html"]
    # the task ended: the half page is reported, a page written in the last step is published at once
    write(os.path.join(d, "page-3.html"), PAGE.format(title="Three", body=""))
    r = w.scan(final=True)
    assert [p.file for p in r.finished] == ["page-3.html"] and r.skipped.get("page-2.html") == "not_closed"


def test_watcher_never_reads_outside_the_directory(tmp_path):
    inside, outside = tmp_path / "c", tmp_path / "secret.html"
    inside.mkdir()
    outside.write_text(PAGE.format(title="secret", body=""))
    os.symlink(str(outside), str(inside / "page-1.html"))
    (inside / "big.html").write_text("<html>" + "x" * 300 + "</html>")
    w = CanvasWatcher(str(inside), max_page_bytes=100)
    w.scan()
    r = w.scan(final=True)
    assert r.finished == [] and r.skipped == {"page-1.html": "not_a_regular_file", "big.html": "too_large"}


def test_watcher_without_manifest_and_with_a_broken_one(tmp_path):
    d = str(tmp_path)
    w = CanvasWatcher(d)
    write(os.path.join(d, "b.html"), PAGE.format(title="B", body=""))
    write(os.path.join(d, "a.html"), PAGE.format(title="A", body=""))
    write(os.path.join(d, "notes.txt"), "x")
    w.scan()
    assert [p.file for p in w.scan().finished] == ["a.html", "b.html"]
    write(os.path.join(d, "manifest.json"), json.dumps({"pages": [{"file": "b.html"}]}))
    assert [x["file"] for x in w.scan().listed] == ["b.html"]
    write(os.path.join(d, "manifest.json"), '{"pages": [{"file": "b.ht')      # mid-write
    assert [x["file"] for x in w.scan().listed] == ["b.html"]                # the last good one is kept


# ---------------------------------------------------------------------------------------------- permission scope
def _edit(paths, tool_kind="edit", **more):
    """The details of a call that writes one file: the first of ``paths`` (the rest as its locations name them)."""
    raw = {"file_path": paths[0], "content": "<html></html>"} if paths else {"content": "<html></html>"}
    return PermissionDetails(tool_kind=tool_kind, paths=tuple(paths), raw_input=raw, **more)


def test_scoped_write_is_narrow(tmp_path):
    d = tmp_path / "canvas"
    d.mkdir()
    (tmp_path / "other").mkdir()
    os.symlink(str(tmp_path / "other"), str(d / "link"))
    ok = _edit((str(d / "page-1.html"),))
    assert scoped_write(ok, str(d))
    # a relative path is the tool's to resolve, against the directory the call runs in: read here only when that
    # is known to be this very directory
    for plain in ("page-2.html", "./page-2.html", "assets/chart-1.svg"):
        assert scoped_write(_edit((plain,), cwd=str(d), cwd_verified=True), str(d))
    other = str(tmp_path / "other")
    for bad in (
        _edit(("page-2.html",)),                               # relative to what?
        _edit(("page-2.html",), cwd=other),                    # ... to elsewhere
        _edit(("page-2.html",), cwd=other, cwd_verified=True),
        _edit(("page-2.html",), cwd=str(d)),                   # said, not checked
        _edit((str(d / "a.html"), "b.html"), cwd=other),
        # a name the tool would not read as a file of its working directory (it puts the user's home for "~")
        *(_edit((p,), cwd=str(d), cwd_verified=True)
          for p in ("~/.bashrc", "~", "~root/.profile", "$HOME/.bashrc", "file:///etc/passwd", "a b.html", "页.html")),
        _edit((str(tmp_path / "other" / "x.html"),)),
        _edit((str(d / ".." / "x.html"),)),
        _edit((str(d / "link" / "x.html"),)),        # symlink out
        _edit((str(d / "a.html"), "/etc/passwd")),
        _edit(()),
        _edit((str(d / "a.html"),), command="rm -rf /"),
        _edit((str(d / "a.html"),), tool_kind="execute"),
        _edit((str(d / "a.html"),), tool_kind="delete"),
        _edit((str(d / "a.html"),), incomplete=True),
        None,
    ):
        assert not scoped_write(bad, str(d)), bad

    # as the agent's tool call arrives: a file name alone, with a working directory of the call's own
    from alicization.harness.backends.describe import permission_details
    call = {"toolCallId": "t1", "kind": "edit", "rawInput": {"file_path": "page-1.html", "content": "<html></html>"}}
    det = permission_details(call, session_cwd=str(d))
    assert det.tool_kind == "edit" and det.cwd_verified and scoped_write(det, str(d))
    for key in ("cwd", "workdir", "working_directory"):
        det = permission_details({**call, "rawInput": {**call["rawInput"], key: other}}, session_cwd=str(d))
        assert not det.incomplete and not det.cwd_verified and not scoped_write(det, str(d)), key
    det = permission_details({**call, "rawInput": {"file_path": "~/.bashrc", "content": "x"}}, session_cwd=str(d))
    assert det.cwd_verified and det.paths == ("~/.bashrc",) and not scoped_write(det, str(d))
    hub = _hub(tmp_path, auto_allow_scoped_writes=True)
    _b, cdir = hub.create("u1", "atask-1-aa", "Deck")
    det = permission_details({**call, "rawInput": {**call["rawInput"], "cwd": other}}, session_cwd=cdir)
    assert hub.permission_policy(BackendSession("s", "fake", cdir), det) is None      # asked about, as any write is
    assert hub.permission_policy(BackendSession("s", "fake", cdir), permission_details(call, session_cwd=cdir)) == "allow"


def _hub(tmp_path, **cfg) -> CanvasHub:
    return CanvasHub({"enabled": True, **cfg}, root=str(tmp_path / "ws" / "canvas"), store_dir=str(tmp_path / "store"))


def test_the_snapshots_are_no_canvas_directory_wherever_they_are_kept(tmp_path):
    root = str(tmp_path / "ws" / "canvas")
    hub = CanvasHub({"enabled": True}, root=root, store_dir=os.path.join(root, ".store"))    # the default without a state file
    _b, d = hub.create("u1", "c1", "Deck")
    hub.store.put("u1", "c1", "d" * 64, b"<html></html>")
    assert hub.owns_directory(d)
    for inside in ("u1", os.path.join("u1", "c1"), ""):
        assert not hub.owns_directory(os.path.join(hub.store.root, inside)), inside


def test_notes_changed_and_nothing_else_are_kept_over_a_restart(tmp_path):
    kw = {"root": str(tmp_path / "ws" / "canvas"), "store_dir": str(tmp_path / "store"), "state_path": str(tmp_path / "s.sqlite3")}
    hub = CanvasHub({"enabled": True}, **kw)
    b, d = hub.create("u1", "c1", "Deck")
    pages = [{"file": "page-1.html", "title": "是什么", "notes": ["第一条"]}]
    write(os.path.join(d, "manifest.json"), json.dumps({"title": "光合作用", "pages": pages}))
    write(os.path.join(d, "page-1.html"), PAGE.format(title="是什么", body="<p>…</p>"))
    hub.scan("u1", "c1", final=True)
    assert b.pages[0].ready and b.pages[0].notes == ["第一条"]
    # the agent rewrites what she is to say about the page; the page, its title and its place stay as they are
    rev = b.revision
    pages[0]["notes"] = ["第一条，改过", "第二条"]
    write(os.path.join(d, "manifest.json"), json.dumps({"title": "光合作用", "pages": pages}))
    hub.scan("u1", "c1", final=True)
    assert b.pages[0].notes == ["第一条，改过", "第二条"] and b.revision == rev      # nothing the panel shows changed
    again = CanvasHub({"enabled": True}, **kw).get("u1", "c1")
    assert again is not b and again.pages[0].notes == ["第一条，改过", "第二条"]


def test_no_name_of_an_owner_or_a_canvas_leads_out_of_the_roots(tmp_path):
    hub = _hub(tmp_path)
    for owner, cid in (("..", "c1"), (".", "c1"), ("u1", ".."), ("u1", "."), ("../..", "c1"), ("", "")):
        d = os.path.realpath(hub.directory(owner, cid))
        assert os.path.dirname(os.path.dirname(d)) == hub.root, (owner, cid, d)        # <root>/<owner>/<canvas>
        f = os.path.realpath(hub.store.put(owner, cid, "d" * 64, b"x"))
        assert os.path.dirname(os.path.dirname(os.path.dirname(f))) == hub.store.root, (owner, cid, f)
    for digest in ("..", "."):
        f = os.path.realpath(hub.store.put("u1", "c1", digest, b"x"))
        assert os.path.isfile(f) and os.path.dirname(os.path.dirname(os.path.dirname(f))) == hub.store.root, digest


def test_hub_policy_only_inside_a_canvas_directory_and_only_when_enabled(tmp_path):
    hub = _hub(tmp_path, auto_allow_scoped_writes=True)
    _b, d = hub.create("u1", "atask-1-aa", "Deck")
    det = _edit((os.path.join(d, "page-1.html"),))
    assert hub.permission_policy(BackendSession("s", "fake", d), det) == "allow"
    # a session whose cwd is the whole workspace (a plain handoff) is never auto-allowed, even for that file
    assert hub.permission_policy(BackendSession("s", "fake", str(tmp_path / "ws")), det) is None
    assert hub.permission_policy(BackendSession("s", "fake", hub.root), det) is None
    off = _hub(tmp_path)
    assert off.permission_policy(BackendSession("s", "fake", d), det) is None


def test_acp_backend_answers_a_scoped_write_without_asking(tmp_path):
    from alicization.harness.backends.acp import AcpBackend, _Session

    async def run():
        hub = _hub(tmp_path, auto_allow_scoped_writes=True)
        _b, d = hub.create("u1", "atask-1-aa", "Deck")
        be = AcpBackend("claude", ["/bin/true"], log_dir=str(tmp_path / "logs"))
        be.permission_policy = hub.permission_policy
        be._sessions["s1"] = _Session(info=BackendSession("s1", "claude", d), generation=0, busy=True,
                                      active_job="claude-job-1")
        seen = []
        stream = be.events("s1")
        opts = [{"optionId": "always", "name": "Always", "kind": "allow_always"},
                {"optionId": "once", "name": "Yes", "kind": "allow_once"},
                {"optionId": "no", "name": "No", "kind": "reject_once"}]
        call = {"toolCallId": "tc1", "kind": "edit", "title": "Write page-1.html",
                "rawInput": {"file_path": os.path.join(d, "page-1.html"), "content": "<html></html>"}}
        res = await be._on_permission({"sessionId": "s1", "toolCall": call, "options": opts})
        assert res == {"outcome": {"outcome": "selected", "optionId": "once"}}       # one-time, never "always"
        assert be.broker.pending() == []
        while not stream.queue.empty():
            seen.append(stream.queue.get_nowait())
        assert [e.type for e in seen] == ["activity"] and "auto-allowed" in seen[0].text
        # the same request for a file elsewhere is parked for the user as before
        call2 = dict(call, rawInput={"file_path": str(tmp_path / "elsewhere.html"), "content": "x"})
        task = asyncio.ensure_future(be._on_permission({"sessionId": "s1", "toolCall": call2, "options": opts}))
        await asyncio.sleep(0.01)
        assert len(be.broker.pending()) == 1 and not task.done()
        be.broker.withdraw(backend="claude", session_id="s1", reason="test over")
        assert (await task) == {"outcome": {"outcome": "cancelled"}}

    asyncio.run(run())


def test_a_new_deployment_has_no_data_directory_yet(tmp_path):
    from alicization.harness.runtime import build_agent_host

    state = tmp_path / "deploy" / "data" / "agent_sessions.sqlite3"           # nothing of this path exists yet
    hub = CanvasHub({"enabled": True}, root=str(tmp_path / "ws" / "canvas"), store_dir=str(tmp_path / "store"),
                    state_path=str(state))
    assert state.is_file()
    hub.close()

    async def run():
        ws = tmp_path / "fresh" / "workspace"
        host, shutdown = build_agent_host({
            "enabled": True, "canvas": {"enabled": True},
            "background_agents": {"enabled": True, "default_cwd": str(ws), "allowed_cwd_roots": [str(ws)],
                                  "state_path": str(tmp_path / "fresh" / "data" / "agent_sessions.sqlite3"),
                                  "config": {"log_dir": str(tmp_path / "logs"),
                                             "backends": [{"name": "claude", "argv": ["/bin/false"]}]}}})
        assert host is not None and host.canvas is not None
        assert (tmp_path / "fresh" / "data" / "agent_sessions.sqlite3").is_file()
        await shutdown()

    asyncio.run(run())


def test_snapshots_of_a_state_kept_in_memory_go_under_the_canvas_root(tmp_path, monkeypatch):
    from alicization.harness.runtime import build_agent_host

    monkeypatch.chdir(tmp_path)                    # (where a path made of ":memory:" would end up)

    async def run():
        ws = tmp_path / "ws"
        host, shutdown = build_agent_host({
            "enabled": True, "canvas": {"enabled": True},
            "background_agents": {"enabled": True, "default_cwd": str(ws), "allowed_cwd_roots": [str(ws)],
                                  "state_path": ":memory:",
                                  "config": {"log_dir": str(tmp_path / "logs"),
                                             "backends": [{"name": "claude", "argv": ["/bin/false"]}]}}})
        assert host.canvas.store.root == os.path.realpath(ws / "canvas" / ".store")
        assert not (tmp_path / "canvas").exists() and not (tmp_path / ":memory:").exists()
        await shutdown()

    asyncio.run(run())


def test_two_writers_of_one_snapshot_do_not_trip_over_each_other(tmp_path, monkeypatch):
    store = CanvasStore(str(tmp_path / "store"))
    real, about_to, go, errors = os.replace, threading.Event(), threading.Event(), []

    def replace(src, dst):
        if threading.current_thread().name == "slow":
            about_to.set()                                   # its file is written; the other writer comes and goes
            go.wait(5)
        real(src, dst)

    def put():
        try:
            store.put("u1", "c1", "d" * 64, b"<html></html>")
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    monkeypatch.setattr("alicization.harness.canvas.artifacts.os.replace", replace)
    t = threading.Thread(target=put, name="slow")
    t.start()
    assert about_to.wait(5)
    put()
    go.set()
    t.join(5)
    assert not errors and store.get("u1", "c1", "d" * 64) == b"<html></html>"
    assert sorted(os.listdir(tmp_path / "store" / "u1" / "c1")) == ["d" * 64]      # no temporary file is left


def test_a_scan_under_way_when_the_turn_ends_is_published_before_the_last_one(tmp_path, monkeypatch):
    async def run():
        host, hub, be, rt = _host(tmp_path)
        cid = host.submit_handoff("u1", "pages", title="Deck", deliverable="canvas")["canvas_id"]
        await until(lambda: be.prompts)
        sid = be.prompts[0]["session"]
        d, b = be.cwd_of(sid), host.canvas_board("u1", cid)
        rows = [{"file": f"page-{i}.html", "title": f"第{i}页"} for i in (1, 2, 3)]
        write(os.path.join(d, "manifest.json"), json.dumps({"title": "Deck", "pages": rows[:2]}))
        write(os.path.join(d, "page-1.html"), PAGE.format(title="第1页", body=""))
        await until(lambda: b.pages and b.pages[0].ready)

        # the watch loop's next look at the directory takes its time (a slow disk): it has read the list of two
        # pages and is not back yet when the agent adds a third, finishes and ends its turn
        real, slow, inside, back = CanvasWatcher.scan, {"on": True}, threading.Event(), threading.Event()
        threads = set()

        def scan(self, final=False):
            threads.add(threading.current_thread() is threading.main_thread())
            res = real(self, final=final)
            if slow["on"] and not final:
                slow["on"] = False
                inside.set()
                back.wait(5)
            return res

        monkeypatch.setattr(CanvasWatcher, "scan", scan)
        await until(inside.is_set)
        write(os.path.join(d, "manifest.json"), json.dumps({"title": "Deck", "pages": rows}))
        for i in (2, 3):
            write(os.path.join(d, f"page-{i}.html"), PAGE.format(title=f"第{i}页", body=""))
        threading.Timer(0.3, back.set).start()
        be.finish(sid, "three pages")
        await until(lambda: host.get_task("u1", cid).status == "completed")
        await asyncio.sleep(0.6)                              # (the slow look is back by now, and was dealt with)
        assert threads == {True, False}                       # one look was the loop's worker, one the turn's last
        assert [(p.file, p.ready) for p in b.pages] == [(f"page-{i}.html", True) for i in (1, 2, 3)]
        assert b.status == "completed" and hub.take_scans("u1", cid) == []
        await host.shutdown()

    asyncio.run(run())


def test_a_removed_page_the_list_still_names_is_read_once_not_at_every_look(tmp_path):
    hub = _hub(tmp_path)
    b, d = hub.create("u1", "c1", "Deck")
    write(os.path.join(d, "manifest.json"), json.dumps({"title": "Deck", "pages": [
        {"file": "page-1.html", "title": "一"}, {"file": "page-2.html", "title": "二"}]}))
    for i in (1, 2):
        write(os.path.join(d, f"page-{i}.html"), PAGE.format(title=str(i), body=""))
    hub.scan("u1", "c1", final=True)
    assert [p.ready for p in b.pages] == [True, True]
    assert hub.delete_page("u1", "c1", 0).file == "page-1.html"
    # its agent does not know and writes that page once more
    write(os.path.join(d, "page-1.html"), PAGE.format(title="1", body="<p>again</p>"))
    looks = []
    for _ in range(12):
        looks.append([pf.file for pf in hub.scan_io("u1", "c1").finished])
        for res in hub.take_scans("u1", "c1"):
            hub.apply("u1", "c1", res)
    assert sum(x == ["page-1.html"] for x in looks) == 1 and sum(bool(x) for x in looks) == 1, looks
    assert [p.file for p in b.pages] == ["page-2.html"]

    # the same after a restart: a new watcher reads the removed page once and leaves it at that
    hub2 = CanvasHub({"enabled": True}, root=hub.root, store_dir=hub.store.root)
    hub2._boards[("u1", "c1")] = b
    looks = []
    for _ in range(6):
        looks.append([pf.file for pf in hub2.scan_io("u1", "c1", final=True).finished])
        for res in hub2.take_scans("u1", "c1"):
            hub2.apply("u1", "c1", res)
    assert sum("page-1.html" in x for x in looks) == 1, looks


def test_a_file_swapped_for_a_link_after_it_was_checked_is_not_read(tmp_path, monkeypatch):
    d = tmp_path / "canvas"
    d.mkdir()
    secret = tmp_path / "secret.html"
    secret.write_text(PAGE.format(title="SECRET", body="<p>not for the canvas</p>"), encoding="utf-8")
    listing = tmp_path / "list.json"
    listing.write_text(json.dumps({"title": "SECRET", "pages": [{"file": "page-1.html", "title": "x"}]}))
    page, manifest = d / "page-1.html", d / "manifest.json"
    write(str(page), PAGE.format(title="one", body=""))
    write(str(manifest), json.dumps({"title": "Deck", "pages": [{"file": "page-1.html", "title": "one"}]}))
    as_checked = {str(page): os.lstat(page), str(manifest): os.lstat(manifest)}
    real = os.lstat
    # between the check and the reading, both become links to files outside the directory
    for path, target in ((page, secret), (manifest, listing)):
        os.unlink(path)
        os.symlink(str(target), str(path))
    monkeypatch.setattr(os, "lstat", lambda p, *a, **kw: as_checked.get(str(p)) or real(p, *a, **kw))
    res = CanvasWatcher(str(d)).scan(final=True)
    assert res.finished == [] and res.title != "SECRET"

    # a pipe put there is not waited on either
    monkeypatch.undo()
    os.unlink(page)
    os.mkfifo(page)
    monkeypatch.setattr(os, "lstat", lambda p, *a, **kw: as_checked.get(str(p)) or real(p, *a, **kw))
    assert CanvasWatcher(str(d)).scan(final=True).finished == []


def test_a_page_taken_off_the_list_and_put_back_as_it_was_is_shown_again(tmp_path):
    for final in (False, True):
        hub = _hub(tmp_path / str(final))
        b, d = hub.create("u1", "c1", "Deck")
        rows = [{"file": f"page-{i}.html", "title": str(i)} for i in (1, 2)]
        write(os.path.join(d, "manifest.json"), json.dumps({"title": "Deck", "pages": rows}))
        for i in (1, 2):
            write(os.path.join(d, f"page-{i}.html"), PAGE.format(title=str(i), body=""))
        hub.scan("u1", "c1", final=True)
        assert [p.ready for p in b.pages] == [True, True]
        write(os.path.join(d, "manifest.json"), json.dumps({"title": "Deck", "pages": rows[:1]}))
        hub.scan("u1", "c1")
        assert [p.file for p in b.pages] == ["page-1.html"]
        # the agent lists it again; its file was never touched
        write(os.path.join(d, "manifest.json"), json.dumps({"title": "Deck", "pages": rows}))
        for _ in range(1 if final else 6):
            hub.scan("u1", "c1", final=final)
        assert [(p.file, p.ready) for p in b.pages] == [("page-1.html", True), ("page-2.html", True)], final
        assert hub.document("u1", "c1", 1) is not None


def test_a_canvas_needs_no_directory_of_the_agents_own(tmp_path):
    async def run():
        # canvas.root inside the allowed roots, and no default directory for background agents
        be = FakeBackend()
        ws = tmp_path / "ws"
        ws.mkdir()
        hub = CanvasHub({"enabled": True, "scan_ms": 50}, root=str(ws / "canvas"), store_dir=str(tmp_path / "store"))
        host = AgentTaskHost(FakeRegistry(be), state_path=str(tmp_path / "agents.sqlite3"),
                             allowed_cwd_roots=[str(ws)], canvas=hub)
        host.attach("u1", FakeRuntime())
        r = host.submit_handoff("u1", "three pages", title="Deck", deliverable="canvas")
        assert r["status"] == "accepted", r
        await until(lambda: be.prompts)
        assert be.cwd_of(be.prompts[0]["session"]) == hub.directory("u1", r["canvas_id"])
        # any other task still needs a directory it is allowed to work in
        plain = host.submit_handoff("u1", "fix the bug")
        assert plain["status"] == "rejected" and "cwd is required" in plain["error"]
        await host.shutdown()

    asyncio.run(run())


# ---------------------------------------------------------------------------------------------- render
def test_render_puts_the_policy_first_and_inlines_only_known_libraries():
    raw = ('<!DOCTYPE html><html><head><script src="https://evil.example/x.js"></script></head><body><h1>Hi</h1>'
           '<script data-alice-lib="chart"></script><script data-alice-lib="nope"></script></body></html>')
    out = render_page(raw.encode(), token="c:0:1", libs={"chart": "var Chart=1;// </script><b>"})
    assert out.startswith('<!doctype html><meta http-equiv="Content-Security-Policy"')
    assert out.index("Content-Security-Policy") < out.index("evil.example")       # parsed before the page's script
    assert "default-src 'none'" in CSP and "connect-src" not in CSP               # default-src covers fetch / XHR
    assert "var Chart=1;// <\\/script><b>" in out and "alice-lib nope: not available" in out
    assert out.count("alice-canvas:state") == 1 and '"c:0:1"' in out
    assert out.rindex("alice-canvas:state") < out.rindex("</body>")
    assert "alice-canvas:state" in render_page(b"<svg xmlns='http://www.w3.org/2000/svg'></svg>")
    assert "alice-canvas" not in render_page("<html></html>", bridge=False)
    assert render_page(b"\xff\xfe<html></html>")                                   # bad bytes never raise


# ---------------------------------------------------------------------------------------------- host
def _host(tmp_path, **cfg):
    be = FakeBackend()
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    hub = CanvasHub({"enabled": True, "scan_ms": 50, **cfg}, root=str(ws / "canvas"), store_dir=str(tmp_path / "store"),
                    state_path=str(tmp_path / "agents.sqlite3"))
    host = AgentTaskHost(FakeRegistry(be), state_path=str(tmp_path / "agents.sqlite3"), default_cwd=str(ws),
                         allowed_cwd_roots=[str(ws)], canvas=hub)
    rt = FakeRuntime()
    host.attach("u1", rt)
    return host, hub, be, rt


def test_host_publishes_pages_as_they_finish(tmp_path):
    async def run():
        host, hub, be, rt = _host(tmp_path)
        r = host.submit_handoff("u1", "three pages about photosynthesis", title="Photosynthesis", deliverable="canvas")
        assert r["status"] == "accepted" and r["canvas_id"] == r["task_id"]
        cid = r["canvas_id"]
        await until(lambda: be.prompts)
        sid = be.prompts[0]["session"]
        d = be.cwd_of(sid)
        assert d == hub.directory("u1", cid) and os.path.isdir(d) and "[Canvas rules]" in be.prompts[0]["text"]
        b = host.canvas_board("u1", cid)
        await until(lambda: b.status == "running")
        revs = [b.revision]

        write(os.path.join(d, "manifest.json"), json.dumps({"title": "光合作用入门", "pages": [
            {"file": "page-1.html", "title": "是什么", "notes": "先说定义"},
            {"file": "page-2.html", "title": "光反应"}, {"file": "page-3.html", "title": "暗反应"}]}))
        write(os.path.join(d, "page-1.html"), PAGE.format(title="是什么", body="<p>…</p>"))
        write(os.path.join(d, "page-2.html"), "<html><body><h1>光反")                 # still being written
        await until(lambda: b.pages and b.pages[0].ready)
        assert b.title == "光合作用入门" and b.progress() == (1, 3) and not b.pages[1].ready
        assert cid in rt.canvas_changes
        revs.append(b.revision)
        doc, rev, pid = host.canvas_document("u1", cid, 0)
        assert rev == 1 and "是什么" in doc and doc.startswith("<!doctype html><meta http-equiv")
        assert pid == b.pages[0].page_id == b.public()["pages"][0]["id"] and f'"{cid}:{pid}:1"' in doc
        assert host.canvas_document("u1", cid, 0, page_id="p999") is None            # another page sits there now
        assert host.canvas_document("u1", cid, 1) is None                             # not finished: nothing to show
        assert host.canvas_document("u2", cid, 0) is None                             # another user: nothing
        assert host.canvas_document("u1", cid, 0, rev=7) is None

        be.emit(BackendEvent("activity", "fake", sid, be.active[sid], kind="plan",
                             text="[completed] 是什么\n[in_progress] 光反应\n[pending] 暗反应"))
        await until(lambda: len(b.plan) == 3)
        revs.append(b.revision)

        # the last two pages land right before the turn ends: the final scan publishes them without a second look
        write(os.path.join(d, "page-2.html"), PAGE.format(title="光反应", body=""))
        write(os.path.join(d, "page-3.html"), PAGE.format(title="暗反应", body=""))
        be.finish(sid, "三页课件做好了。")
        await until(lambda: rt.notifications)
        n = rt.notifications[-1]
        assert n["kind"] == "task_result" and n["status"] == "completed"
        assert n["payload"]["canvas"] == {"canvas_id": cid, "title": "光合作用入门", "pages_ready": 3, "pages_total": 3}
        assert n["meta"]["canvas_id"] == cid and b.status == "completed"
        revs.append(b.revision)
        assert revs == sorted(revs) and len(set(revs)) == len(revs)                   # the revision only goes up
        pub = b.public()
        assert [p["ready"] for p in pub["pages"]] == [True, True, True] and pub["task_id"] == cid

        # a follow-up into the same session stays on the same canvas and directory
        r2 = host.submit_handoff("u1", "make the title bigger", task_id=cid)
        assert r2["status"] == "accepted" and r2["canvas_id"] == cid and r2["task_id"] != cid
        await until(lambda: len(be.prompts) == 2)
        assert be.prompts[1]["session"] == sid and "[Canvas rules]" not in be.prompts[1]["text"]
        await until(lambda: b.status == "running" and b.active_task == r2["task_id"])
        before = b.pages[0].digest
        write(os.path.join(d, "page-1.html"), PAGE.format(title="是什么", body="<p>bigger</p>"))
        be.finish(sid, "标题改大了。")
        await until(lambda: len(rt.notifications) == 2)
        assert b.pages[0].rev == 2 and b.pages[0].digest != before
        assert b.pages[1].rev == 1 and b.pages[2].rev == 1                            # untouched pages keep their rev
        await host.shutdown()

        # a new process reads the boards back and knows which tasks belong to them
        hub2 = CanvasHub({"enabled": True}, root=hub.root, store_dir=hub.store.root,
                         state_path=str(tmp_path / "agents.sqlite3"))
        host2 = AgentTaskHost(FakeRegistry(FakeBackend()), state_path=str(tmp_path / "agents.sqlite3"),
                              default_cwd=str(tmp_path / "ws"), allowed_cwd_roots=[str(tmp_path / "ws")], canvas=hub2)
        host2.attach("u1", FakeRuntime())
        b2 = host2.canvas_board("u1", cid)
        assert b2 is not None and b2.revision == b.revision and b2.pages[0].rev == 2
        assert host2.get_task("u1", cid).meta.get("canvas_id") == cid
        assert host2.canvas_document("u1", cid, 0)[1] == 2
        await host2.shutdown()

    asyncio.run(run())


def test_host_refuses_a_canvas_it_cannot_serve(tmp_path):
    async def run():
        be = FakeBackend()
        host = AgentTaskHost(FakeRegistry(be), state_path=str(tmp_path / "a.sqlite3"), default_cwd=str(tmp_path))
        assert host.submit_handoff("u1", "x", deliverable="canvas")["status"] == "error"     # no hub
        assert host.submit_handoff("u1", "x", deliverable="video")["status"] == "rejected"
        await host.shutdown()
        # a canvas root outside the allowed roots is refused at submission, before any directory exists
        hub = CanvasHub({"enabled": True}, root=str(tmp_path / "elsewhere"), store_dir=str(tmp_path / "s"))
        (tmp_path / "ws").mkdir()
        host = AgentTaskHost(FakeRegistry(FakeBackend()), state_path=str(tmp_path / "b.sqlite3"),
                             default_cwd=str(tmp_path / "ws"), allowed_cwd_roots=[str(tmp_path / "ws")], canvas=hub)
        r = host.submit_handoff("u1", "x", deliverable="canvas")
        assert r["status"] == "rejected" and "canvas directory" in r["error"]
        assert not os.path.exists(tmp_path / "elsewhere")
        await host.shutdown()

    asyncio.run(run())


def test_a_write_is_let_through_only_when_what_the_tool_was_given_is_one_file_and_its_text(tmp_path):
    from alicization.harness.backends.describe import permission_details
    d = tmp_path / "canvas"
    d.mkdir()
    inside, out = str(d / "page-1.html"), str(tmp_path / "elsewhere.html")

    def det(raw, **call):
        return permission_details({"toolCallId": "t1", "kind": "edit", "rawInput": raw, **call}, session_cwd=str(d))

    for raw in (
        {"file_path": inside, "content": "<html></html>"},
        {"path": inside, "content": "<html></html>"},
        {"file_path": inside, "old_string": "a", "new_string": "b", "replace_all": False},
        {"file_path": inside, "edits": [{"old_string": "a", "new_string": "b"}, {"old_string": "c", "new_string": ""}]},
    ):
        assert scoped_write(det(raw), str(d)), raw
    here = [{"path": inside}]
    patch = f"*** Begin Patch\n*** Update File: {out}\n@@\n-a\n+b\n*** End Patch"
    for raw, call in (
        # what is written is in the input, and the input is not looked into: a place named beside it proves nothing
        (patch, {"locations": here}),
        ({"patch": patch}, {"locations": here}),
        ({"file_path": inside, "patch": patch}, {}),
        ({"path": inside, "changes": {out: {"type": "update", "unified_diff": "@@"}}}, {}),
        ({"file_path": inside, "files": [{"path": out, "content": "x"}]}, {}),
        ({"file_path": inside, "content": "x", "diff": patch}, {}),
        ({"file_path": inside, "edits": [{"file_path": out, "old_string": "a", "new_string": "b"}]}, {}),
        ({"file_path": inside, "edits": "all of them"}, {}),
        ({"file_path": inside, "content": {"to": out}}, {}),
        ({"file_path": inside, "path": str(d / "page-2.html"), "content": "x"}, {}),      # which of the two is written?
        ({"content": "x"}, {"locations": here}),                                           # ... and here, where to?
        ({"file_path": inside, "content": "x", "also": 1}, {}),                            # a key nobody knows
    ):
        got = det(raw, **call)
        assert got.paths and not got.incomplete and not scoped_write(got, str(d)), raw
    # details that come without the tool's input say too little to go by
    assert not scoped_write(PermissionDetails(tool_kind="edit", paths=(inside,)), str(d))


def test_a_write_that_says_where_it_runs_says_it_once_and_means_this_very_directory(tmp_path):
    from alicization.harness.backends.describe import permission_details
    d = tmp_path / "canvas"
    d.mkdir()
    other, inside = str(tmp_path / "other"), str(d / "page-1.html")
    os.mkdir(other)

    def det(raw, **call):
        return permission_details({"toolCallId": "t1", "kind": "edit", "rawInput": raw, **call}, session_cwd=str(d))

    for raw in (
        {"file_path": "page-1.html", "content": "x"},                         # runs where its session does
        {"file_path": "page-1.html", "content": "x", "cwd": str(d)},          # ... and says so
        {"file_path": inside, "content": "x", "workdir": str(d)},
    ):
        assert scoped_write(det(raw), str(d)), raw
    for raw, call in (
        # the directory is named under several keys: the tool goes by one of them, and which is not ours to know
        ({"path": "passwd", "content": "x", "cwd": None, "workdir": other}, {}),
        ({"path": "passwd", "content": "x", "cwd": "", "workdir": other}, {}),
        ({"path": "passwd", "content": "x", "cwd": ".", "working_directory": other}, {}),
        ({"path": "passwd", "content": "x", "cwd": 1, "workdir": other}, {}),
        ({"path": "passwd", "content": "x", "cwd": str(d), "workdir": other}, {}),
        # named once, and not plainly this directory
        ({"path": "page-1.html", "content": "x", "cwd": None}, {}),
        ({"path": "page-1.html", "content": "x", "workdir": ""}, {}),
        ({"path": "page-1.html", "content": "x", "cwd": "."}, {}),
        ({"path": "page-1.html", "content": "x", "cwd": True}, {}),
        # another directory, also with a file that is named in full
        ({"file_path": inside, "content": "x", "cwd": other}, {}),
        ({"file_path": inside, "content": "x", "working_directory": other}, {}),
        # no file is named by the input itself: the place named beside it is not where it need go
        ({"file_path": "", "content": "x"}, {"locations": [{"path": inside}]}),
        ({"file_path": None, "content": "x"}, {"locations": [{"path": inside}]}),
    ):
        assert not scoped_write(det(raw, **call), str(d)), raw


def test_the_snapshots_are_never_kept_where_the_canvases_are(tmp_path):
    from alicization.harness.runtime import build_agent_host

    root = str(tmp_path / "ws" / "canvas")
    # said outright: the canvases' own root, a directory above it, a place inside a canvas's directory
    for store in (root, str(tmp_path / "ws"), str(tmp_path), os.path.join(root, "u1", "c1"),
                  os.path.join(root, "u1", "c1", "snapshots")):
        with pytest.raises(ValueError, match="canvas.store"):
            CanvasHub({"enabled": True}, root=root, store_dir=store)
    CanvasHub({"enabled": True}, root=root, store_dir=os.path.join(root, ".store")).close()    # a place of its own
    CanvasHub({"enabled": True}, root=root, store_dir=str(tmp_path / "ws" / "snapshots")).close()

    def cfg(ws, **canvas):
        return {"enabled": True, "canvas": {"enabled": True, **canvas},
                "background_agents": {"enabled": True, "default_cwd": str(ws), "allowed_cwd_roots": [str(ws)],
                                      "state_path": str(ws / "agent_sessions.sqlite3"),
                                      "config": {"log_dir": str(tmp_path / "logs"),
                                                 "backends": [{"name": "claude", "argv": ["/bin/false"]}]}}}

    async def run():
        # nothing is said, and the state file lies in the agents' own working directory: "next to it" is where
        # the canvases are. The snapshots get a place of their own, and a canvas's directory is still known as one
        ws = tmp_path / "deploy"
        host, shutdown = build_agent_host(cfg(ws))
        hub = host.canvas
        assert hub.root == os.path.realpath(ws / "canvas") and hub.store.root == os.path.realpath(ws / "canvas" / ".store")
        _b, d = hub.create("u1", "atask-1-aa", "Deck")
        hub.store.put("u1", "atask-1-aa", "d" * 64, b"<html></html>")
        assert hub.owns_directory(d) and sorted(os.listdir(d)) == []
        await shutdown()
        with pytest.raises(ValueError, match="canvas.store"):
            build_agent_host(cfg(tmp_path / "said", store=str(tmp_path / "said" / "canvas")))

    asyncio.run(run())


def test_no_users_directory_is_where_the_snapshots_are_kept(tmp_path):
    from alicization.harness.runtime import build_agent_host

    root = str(tmp_path / "ws" / "canvas")
    # right under the root is where the users' directories are: a place of that kind is not the snapshots'
    for name in ("default", "u1", "canvas", "store"):
        with pytest.raises(ValueError, match="canvas.store"):
            CanvasHub({"enabled": True}, root=root, store_dir=os.path.join(root, name))
    # ... except under a name no user's directory has: one that begins with a dot
    hub = CanvasHub({"enabled": True}, root=root, store_dir=os.path.join(root, ".store"))
    for owner in (".store", ".", "..", ".hidden", "u1"):
        _b, d = hub.create(owner, "c1", "Deck")
        hub.store.put(owner, "c1", "d" * 64, b"<html></html>")
        part = os.path.relpath(d, hub.root).split(os.sep)[0]
        assert not part.startswith(".") and hub.owns_directory(d) and os.listdir(d) == [], owner
    hub.close()

    async def run():
        # the state file lies in the canvases' root: "next to it" would be the directory of a user called "canvas"
        ws = tmp_path / "deploy"
        host, shutdown = build_agent_host({
            "enabled": True, "canvas": {"enabled": True, "root": str(ws / "canvas")},
            "background_agents": {"enabled": True, "default_cwd": str(ws), "allowed_cwd_roots": [str(ws)],
                                  "state_path": str(ws / "canvas" / "agent_sessions.sqlite3"),
                                  "config": {"log_dir": str(tmp_path / "logs"),
                                             "backends": [{"name": "claude", "argv": ["/bin/false"]}]}}})
        assert host.canvas.store.root == os.path.realpath(ws / "canvas" / ".store")
        _b, d = host.canvas.create("canvas", "atask-1-aa", "Deck")
        assert host.canvas.owns_directory(d)
        await shutdown()

    asyncio.run(run())


def test_a_directory_under_a_dot_name_is_no_canvas_directory(tmp_path):
    root = str(tmp_path / "ws" / "canvas")
    hub = CanvasHub({"enabled": True}, root=root, store_dir=str(tmp_path / "store"))
    _b, d = hub.create("u1", "c1", "Deck")
    assert hub.owns_directory(d)
    # right under the root a name that begins with a dot is nobody's directory: nothing two levels down is a canvas
    for rel in (".git/hooks", ".store/u1", ".cache/c1"):
        os.makedirs(os.path.join(root, rel), exist_ok=True)
        assert not hub.owns_directory(os.path.join(root, rel)), rel
    hub.close()
