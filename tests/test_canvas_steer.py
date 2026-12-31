"""Live Canvas: changing a canvas while it is being made (scripted backend, no model)."""

from __future__ import annotations

import asyncio
import json
import os

from alicization.harness.backends.types import BackendCapabilities, BackendEvent, BackendSession

from canvas_fakes import PAGE, FakeBackend, QueueingBackend, canvas_stack, make_canvas, until, write

TITLES = ["是什么", "光反应", "暗反应"]


def _page(be, n, title, body="<p>…</p>"):
    write(os.path.join(be.cwd_of(be.prompts[0]["session"]), f"page-{n}.html"), PAGE.format(title=title, body=body))


def _results(rt):
    return [(n.envelope["status"], n.envelope["task_id"]) for n in rt.notifications.pending() if n.kind == "task_result"]


def test_a_change_waits_for_the_page_being_written_then_replaces_the_turn_once(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path)
        cid = await make_canvas(rt, host, be, TITLES, ready=1)
        b, sid = host.canvas_board(rt.user_id, cid), be.prompts[0]["session"]
        kept = [(p.rev, p.digest) for p in b.pages[:1]]
        rt.on_canvas_state({"canvas_id": cid, "page": 0, "visible": True, "seq": 1, "selection": "叶绿体",
                            "focus": {"step": 2, "id": "split", "text": "分解水"}})

        # asked through the tool the reply model has, twice before any page is finished
        ctx = rt.make_context(turn_id="t2", real_user_turn=True, turn_started_at=0.0, user_text="标题都改成蓝色")
        _, r = await rt.registry.call("handoff", {"instruction": "把所有标题改成蓝色", "task_id": cid}, ctx)
        got = json.loads(r.content())
        assert got["status"] == "accepted" and got["canvas_id"] == cid and got["task_id"] == cid   # the running task
        r2 = host.submit_handoff(rt.user_id, "历史那部分不要了", task_id=cid)
        assert r2["status"] == "accepted" and r2["task_id"] == cid
        # on the board at once, and nothing was cancelled: the page being written goes on
        assert [(s.seq, s.state) for s in b.steers] == [(1, "pending"), (2, "pending")]
        assert [s["state"] for s in rt.canvas_boards()["boards"][0]["steers"]] == ["pending", "pending"]
        await asyncio.sleep(0.15)
        assert len(be.prompts) == 1 and not be.cancels and host.get_task(rt.user_id, cid).status == "running"

        # the page boundary: one replacement turn in the same session carries both, in order
        _page(be, 2, "光反应")
        await until(lambda: len(be.prompts) == 2)
        p = be.prompts[1]
        assert p["replace"] is True and p["session"] == sid and be.cancels == [(sid, be.prompts[0]["job"])]
        text = p["text"]
        assert text.index("1. 把所有标题改成蓝色") < text.index("2. 历史那部分不要了") and "标题都改成蓝色" in text  # her words and the user's
        assert 'page 1 of 3 (page-1.html, "是什么")' in text and '"分解水" (step 2, data-alice-id split)' in text and "叶绿体" in text
        assert 'byte-identical unless the request is about it: page-1.html "是什么", page-2.html "光反应".' in text
        assert 'Not finished yet: page-3.html "暗反应".' in text
        await until(lambda: host.get_task(rt.user_id, cid).status == "cancelled")
        follow = b.active_task
        assert follow != cid and [(s.state, s.task_id) for s in b.steers] == [("applied", follow), ("applied", follow)]
        assert [m.kind for m in b.milestones][-2:] == ["steer_applied", "steer_applied"]
        assert host.get_task(rt.user_id, follow).meta["canvas_id"] == cid and b.status in ("queued", "running")
        assert _results(rt) == []                                        # the replaced turn announces nothing
        await asyncio.sleep(0.1)
        assert len(be.prompts) == 2                                      # once: the later pages do not replace again

        # the agent changes what the request is about; what it did not touch keeps its revision and its bytes
        _page(be, 2, "光反应", "<p style='color:blue'>…</p>")
        _page(be, 3, "暗反应")
        be.finish(sid, "改好了")
        await until(lambda: host.get_task(rt.user_id, follow).status == "completed")
        assert [(p.rev, p.digest) for p in b.pages[:1]] == kept and b.pages[1].rev == 2 and b.pages[2].rev == 1
        assert _results(rt) == [("completed", follow)] and len(be.prompts) == 2
        await host.shutdown()

    asyncio.run(run())


def test_a_change_does_not_wait_forever_or_at_all_when_asked_to_replace(tmp_path):
    async def run():
        # no page gets finished: after boundary_wait_s the turn is replaced anyway
        rt, host, hub, be, _ = canvas_stack(tmp_path / "wait", canvas={"steer": {"boundary_wait_s": 0.2}})
        cid = await make_canvas(rt, host, be, TITLES, ready=0)
        host.submit_handoff(rt.user_id, "换成深色背景", task_id=cid)
        await asyncio.sleep(0.1)
        assert len(be.prompts) == 1
        await until(lambda: len(be.prompts) == 2)
        assert be.prompts[1]["replace"] is True and "What the user asked: 换成深色背景" in be.prompts[1]["text"]
        assert host.canvas_board(rt.user_id, cid).steers[0].state == "applied"
        await asyncio.sleep(0.3)
        assert len(be.prompts) == 2
        await host.shutdown()

        # replace=true (the user said to drop what is being done), or steer.mode: now
        for name, canvas, kw in (("replace", None, {"replace": True}), ("now", {"steer": {"mode": "now"}}, {})):
            rt, host, hub, be, _ = canvas_stack(tmp_path / name, canvas=canvas)
            cid = await make_canvas(rt, host, be, TITLES, ready=0)
            r = host.submit_handoff(rt.user_id, "全部重做成英文", task_id=cid, **kw)
            assert r["status"] == "accepted" and r["task_id"] != cid and r["canvas_id"] == cid, name
            await until(lambda: len(be.prompts) == 2)
            assert be.prompts[1]["replace"] is True and host.canvas_board(rt.user_id, cid).steers[0].state == "applied"
            await host.shutdown()

    asyncio.run(run())


def test_a_change_to_a_finished_canvas_is_one_more_turn_in_its_session(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path)
        cid = await make_canvas(rt, host, be, TITLES)
        b, sid = host.canvas_board(rt.user_id, cid), be.prompts[0]["session"]
        be.finish(sid, "done")
        await until(lambda: host.get_task(rt.user_id, cid).status == "completed")
        b.delete_page(2, hub.clock())
        r = host.submit_handoff(rt.user_id, "第二页加一张图", task_id=cid)
        assert r["status"] == "accepted" and r["task_id"] != cid and r["canvas_id"] == cid
        await until(lambda: len(be.prompts) == 2)
        p = be.prompts[1]
        assert p["replace"] is False and p["session"] == sid and not be.cancels
        assert "removed these pages" in p["text"] and "page-3.html" in p["text"] and "Not finished yet" not in p["text"]
        assert b.steers[0].state == "applied" and b.steers[0].task_id == r["task_id"] and len(host.canvas_boards(rt.user_id)) == 1

        # the work ended by itself with a change still waiting (no page was finished after it): carried out then
        r2 = host.submit_handoff(rt.user_id, "再加一页总结", task_id=r["task_id"])        # asked with the turn's own id
        assert r2["task_id"] == r["task_id"] and b.steers[1].state == "pending" and len(be.prompts) == 2
        be.finish(sid, "done")
        await until(lambda: len(be.prompts) == 3)
        assert be.prompts[2]["replace"] is False and "再加一页总结" in be.prompts[2]["text"] and b.steers[1].state == "applied"
        third = b.active_task
        be.finish(sid, "done")
        await until(lambda: host.get_task(rt.user_id, third).status == "completed")
        # asked with the canvas's id again: the turn still follows the newest of its tasks, not the first
        r4 = host.submit_handoff(rt.user_id, "字再大一点", task_id=cid)
        assert host.get_task(rt.user_id, r4["task_id"]).meta["parent_task_id"] == third
        await host.shutdown()

    asyncio.run(run())


def test_a_change_is_dropped_with_a_stopped_task_and_refused_for_someone_elses_canvas(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path)
        cid = await make_canvas(rt, host, be, TITLES, ready=0)
        b = host.canvas_board(rt.user_id, cid)

        # another user, or an id that does not exist: nothing is queued, nothing is prompted
        for owner, tid in (("u2", cid), (rt.user_id, "atask-9-nothere")):
            r = host.submit_handoff(owner, "改成红色", task_id=tid)
            assert r["status"] == "not_found", (owner, tid)
        assert not b.steers and len(be.prompts) == 1 and not host.canvas_boards("u2")

        # the user stops the task while a change waits: the change is not started behind their back
        host.submit_handoff(rt.user_id, "改成红色", task_id=cid)
        await host.stop_task(rt.user_id, cid, source="voice")
        await until(lambda: host.get_task(rt.user_id, cid).status == "cancelled")
        await asyncio.sleep(0.1)
        assert b.steers[0].state == "dropped" and len(be.prompts) == 1 and _results(rt) == []
        await host.shutdown()

    asyncio.run(run())


def test_a_stopped_task_is_not_started_again_by_a_page_it_had_just_written(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path)
        cid = await make_canvas(rt, host, be, TITLES, ready=0)
        b = host.canvas_board(rt.user_id, cid)
        host.submit_handoff(rt.user_id, "改成红色", task_id=cid)                 # waits for a finished page
        _page(be, 1, "是什么")                                                   # written, not looked at yet
        assert (await host.stop_task(rt.user_id, cid, source="voice"))["status"] == "stopping"
        assert b.steers[0].state == "dropped"                                    # at once, not when the agent confirms
        await until(lambda: host.get_task(rt.user_id, cid).status == "cancelled")
        await asyncio.sleep(0.15)
        # the page it finished before the stop stays; nothing went to work again
        assert b.pages[0].ready and len(be.prompts) == 1 and b.active_task == cid and _results(rt) == []
        await host.shutdown()

    asyncio.run(run())


def test_a_change_asked_after_the_stop_is_a_new_wish(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path)
        cid = await make_canvas(rt, host, be, TITLES, ready=1)
        b, sid = host.canvas_board(rt.user_id, cid), be.prompts[0]["session"]
        host.submit_handoff(rt.user_id, "改成红色", task_id=cid)
        await host.stop_task(rt.user_id, cid, source="voice")
        r = host.submit_handoff(rt.user_id, "算了，改成蓝色", task_id=cid)       # while the agent is still winding down
        assert r["status"] == "accepted" and r["task_id"] != cid
        await until(lambda: len(be.prompts) == 2)
        text = be.prompts[1]["text"]
        assert be.prompts[1]["session"] == sid and "算了，改成蓝色" in text and "改成红色" not in text
        assert [s.state for s in b.steers] == ["dropped", "applied"]
        await until(lambda: host.get_task(rt.user_id, cid).status == "cancelled")
        assert _results(rt) == [] and host.get_task(rt.user_id, r["task_id"]).status == "running"
        await host.shutdown()

    asyncio.run(run())


def test_work_that_ends_with_a_page_and_a_waiting_change_gets_one_more_turn_not_a_replacement(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path)
        cid = await make_canvas(rt, host, be, TITLES, ready=2)
        b, sid = host.canvas_board(rt.user_id, cid), be.prompts[0]["session"]
        host.submit_handoff(rt.user_id, "最后加一页总结", task_id=cid)
        _page(be, 3, "暗反应")                       # the last page and the end of the turn, before anyone looked
        be.finish(sid, "done")
        await until(lambda: len(be.prompts) == 2)
        assert be.prompts[1]["replace"] is False and not be.cancels and "最后加一页总结" in be.prompts[1]["text"]
        assert host.get_task(rt.user_id, cid).status == "completed" and _results(rt) == [("completed", cid)]
        assert b.steers[0].state == "applied" and b.pages[2].ready and b.run == 2
        await asyncio.sleep(0.1)
        assert len(be.prompts) == 2
        await host.shutdown()

    asyncio.run(run())


class _SlowBackend(FakeBackend):
    """A backend whose session setup, and whose taking of an instruction, last until the test lets them go."""

    def __init__(self) -> None:
        super().__init__()
        self.opened, self.accepting = asyncio.Event(), asyncio.Event()
        self.opened.set(), self.accepting.set()
        self.fail_open = False

    async def create_session(self, cwd=None):
        await self.opened.wait()
        if self.fail_open:
            raise RuntimeError("no session")
        return await super().create_session(cwd)

    async def prompt(self, session, text, *, replace=False):
        await self.accepting.wait()
        return await super().prompt(session, text, replace=replace)


def _begin(rt, host):
    return host.submit_handoff(rt.user_id, "讲讲光合作用", title="Deck", deliverable="canvas")["canvas_id"]


def test_a_change_before_the_task_started_goes_in_with_its_instruction(tmp_path, monkeypatch):
    async def run():
        monkeypatch.setattr("canvas_fakes.FakeBackend", _SlowBackend)
        rt, host, hub, be, _ = canvas_stack(tmp_path / "setup")
        be.opened.clear()
        cid = _begin(rt, host)
        b = host.canvas_board(rt.user_id, cid)
        # the user changes their mind while the agent's session is being set up. Even "drop what you are doing"
        # has nothing to drop yet, and must not open a second session next to the first
        r1 = host.submit_handoff(rt.user_id, "做成深色的", task_id=cid, replace=True)
        r2 = host.submit_handoff(rt.user_id, "只要三页", task_id=cid)
        assert r1["status"] == r2["status"] == "accepted" and r1["task_id"] == r2["task_id"] == cid
        assert [s.state for s in b.steers] == ["pending", "pending"] and "not started" in r1["note"]
        await asyncio.sleep(0.05)
        assert not be.prompts and not be.sessions_
        be.opened.set()
        await until(lambda: be.prompts)
        await asyncio.sleep(0.1)
        assert len(be.sessions_) == 1 and len(be.prompts) == 1 and not be.cancels      # one session, one turn
        text = be.prompts[0]["text"]
        assert be.prompts[0]["replace"] is False and "讲讲光合作用" in text and "manifest.json" in text
        assert text.index("Before you began") < text.index("1. 做成深色的") < text.index("2. 只要三页")
        assert [(s.state, s.task_id) for s in b.steers] == [("applied", cid), ("applied", cid)]
        assert host.get_task(rt.user_id, cid).status == "running" and b.active_task == cid
        await host.shutdown()

        # it comes while the instruction is on its way: too late to go in with it. The turn that was told what the
        # canvas is to be is left at work, and the change waits for its page (or for the wait to run out)
        rt, host, hub, be, _ = canvas_stack(tmp_path / "sending")
        hub.cfg["steer"]["boundary_wait_s"] = 0.4
        be.accepting.clear()
        cid = _begin(rt, host)
        b = host.canvas_board(rt.user_id, cid)
        await until(lambda: be.sessions_)
        await asyncio.sleep(0.05)
        r = host.submit_handoff(rt.user_id, "做成深色的", task_id=cid, replace=True)
        assert r["task_id"] == cid and b.steers[0].state == "pending" and not be.prompts
        be.accepting.set()
        await until(lambda: be.prompts)
        await asyncio.sleep(0.15)
        assert len(be.prompts) == 1 and not be.cancels and b.steers[0].state == "pending"
        await until(lambda: len(be.prompts) == 2)
        assert "Before you began" not in be.prompts[0]["text"] and "做成深色的" in be.prompts[1]["text"]
        assert be.prompts[1]["replace"] is True and be.prompts[1]["session"] == be.prompts[0]["session"]
        assert len(be.sessions_) == 1 and b.steers[0].state == "applied" and b.steers[0].task_id == b.active_task != cid
        await host.shutdown()

    asyncio.run(run())


def test_a_task_stopped_or_failed_before_it_started_takes_its_waiting_changes_with_it(tmp_path, monkeypatch):
    async def run():
        monkeypatch.setattr("canvas_fakes.FakeBackend", _SlowBackend)
        for name, end in (("stopped", "cancelled"), ("failed", "failed")):
            rt, host, hub, be, _ = canvas_stack(tmp_path / name, canvas={"steer": {"boundary_wait_s": 0.1}})
            be.opened.clear()
            cid = _begin(rt, host)
            b = host.canvas_board(rt.user_id, cid)
            host.submit_handoff(rt.user_id, "做成深色的", task_id=cid)
            assert b.steers[0].state == "pending"
            if name == "stopped":
                assert (await host.stop_task(rt.user_id, cid, source="voice"))["status"] == "stopped"
                assert b.steers[0].state == "dropped"
            else:
                be.fail_open = True
            be.opened.set()
            await until(lambda: host.get_task(rt.user_id, cid).status == end)
            await asyncio.sleep(0.3)                 # past boundary_wait_s: no timer is left to start it later
            assert b.steers[0].state == "dropped" and not be.prompts, name
            assert host.get_task(rt.user_id, cid).status == end and b.active_task == cid, name
            await host.shutdown()

    asyncio.run(run())


class _NativeBackend(_SlowBackend):
    """A backend that reads change requests between its own steps."""

    def __init__(self) -> None:
        super().__init__()
        self.steered: list[tuple[str, str, int]] = []

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(steering="native")

    def enqueue_steer(self, session_id: str, text: str, *, seq: int = 0) -> None:
        self.steered.append((session_id, text, seq))


def test_a_backend_that_takes_changes_itself_is_not_cancelled(tmp_path, monkeypatch):
    async def run():
        monkeypatch.setattr("canvas_fakes.FakeBackend", _NativeBackend)
        rt, host, hub, be, _ = canvas_stack(tmp_path)
        cid = await make_canvas(rt, host, be, TITLES, ready=1)
        b = host.canvas_board(rt.user_id, cid)
        r = host.submit_handoff(rt.user_id, "标题改成蓝色", task_id=cid)
        assert r["status"] == "accepted" and r["task_id"] == cid
        assert len(be.steered) == 1 and be.steered[0][0] == be.prompts[0]["session"] and be.steered[0][2] == 1
        assert "标题改成蓝色" in be.steered[0][1] and 'page-1.html "是什么"' in be.steered[0][1]
        assert b.steers[0].state == "applied" and len(be.prompts) == 1 and not be.cancels
        await host.shutdown()

        # before its session exists there is nobody to hand the request to: it goes in with the instruction
        rt, host, hub, be, _ = canvas_stack(tmp_path / "setup")
        be.opened.clear()
        cid = _begin(rt, host)
        b = host.canvas_board(rt.user_id, cid)
        host.submit_handoff(rt.user_id, "做成深色的", task_id=cid)
        assert not be.steered and b.steers[0].state == "pending"
        be.opened.set()
        await until(lambda: be.prompts)
        assert "1. 做成深色的" in be.prompts[0]["text"] and not be.steered and b.steers[0].state == "applied"
        host.submit_handoff(rt.user_id, "只要三页", task_id=cid)                 # running now: handed over
        assert [(x[0], x[2]) for x in be.steered] == [(be.prompts[0]["session"], 2)] and len(be.prompts) == 1
        await host.shutdown()

    asyncio.run(run())


def test_a_change_that_was_waiting_when_the_server_went_down_is_not_kept(tmp_path):
    from alicization.harness.agent_host import AgentTaskHost
    from alicization.harness.canvas.hub import CanvasHub
    from canvas_fakes import FakeRegistry, FakeRuntime

    class _Resumable(FakeBackend):
        async def resume_session(self, session_id, cwd=None):        # a session of the process before is opened again
            s = self.sessions_[session_id] = BackendSession(id=session_id, backend=self.name, cwd=cwd or os.getcwd())
            return s

    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path)
        cid = await make_canvas(rt, host, be, TITLES, ready=1)
        b = host.canvas_board(rt.user_id, cid)
        assert host.submit_handoff(rt.user_id, "标题用蓝色", task_id=cid)["status"] == "accepted"
        assert [s.state for s in b.steers] == ["pending"] and b.status == "running"

        # the process ends there (nothing is told to anybody); a new one starts on the same files
        ws = tmp_path / "ws"
        hub2 = CanvasHub({"enabled": True}, root=hub.root, store_dir=hub.store.root,
                         state_path=str(tmp_path / "agents.sqlite3"))
        be2 = _Resumable()
        host2 = AgentTaskHost(FakeRegistry(be2), state_path=str(tmp_path / "agents.sqlite3"), default_cwd=str(ws),
                              allowed_cwd_roots=[str(ws)], canvas=hub2)
        host2.attach(rt.user_id, FakeRuntime())
        b2 = host2.canvas_board(rt.user_id, cid)
        assert host2.get_task(rt.user_id, cid).status == "failed" and b2.status == "failed"
        # the task it was waiting on is gone: the panel does not say "change queued" on it for ever ...
        assert [(s.text, s.state) for s in b2.steers] == [("标题用蓝色", "dropped")] and not b2.pending_steers()
        assert all(s["state"] != "pending" for s in b2.public()["steers"])
        # ... and a request made later is carried out alone, without the old one riding along
        r = host2.submit_handoff(rt.user_id, "加一页总结", task_id=cid)
        assert r["status"] == "accepted"
        await until(lambda: be2.prompts)
        assert "加一页总结" in be2.prompts[0]["text"] and "标题用蓝色" not in be2.prompts[0]["text"]
        await host2.shutdown()
        await host.shutdown()

    asyncio.run(run())


def test_a_canvas_stopped_by_its_id_stops_the_task_that_writes_it_now(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path)
        cid = await make_canvas(rt, host, be, TITLES)
        sid = be.prompts[0]["session"]
        be.finish(sid, "done")
        await until(lambda: host.get_task(rt.user_id, cid).status == "completed")
        r = host.submit_handoff(rt.user_id, "第二页加一张图", task_id=cid)
        follow = r["task_id"]
        await until(lambda: len(be.prompts) == 2)
        assert follow != cid and host.get_task(rt.user_id, follow).status == "running"
        # the panel names tasks one by one: the first task's row is a finished task, as it was
        assert (await host.stop_task(rt.user_id, cid, "panel"))["status"] in ("already_finished", "dismissed")
        assert host.get_task(rt.user_id, follow).status == "running" and not be.cancels
        # the reply model knows the canvas by its id only (the id of its first task): "stop it" is the work on it
        s = await host.stop_task(rt.user_id, cid, "voice")
        assert s["status"] in ("stopping", "stopped") and s["task_id"] == follow and s["canvas_id"] == cid
        await until(lambda: host.get_task(rt.user_id, follow).status in ("stopping", "cancelled"))
        assert be.cancels and host.get_task(rt.user_id, cid).status == "completed"
        # nothing is at work on it any more: the canvas's id means its first task again
        await until(lambda: host.get_task(rt.user_id, follow).done)
        assert (await host.stop_task(rt.user_id, cid, "voice"))["status"] in ("already_finished", "dismissed")
        await host.shutdown()

    asyncio.run(run())


def test_stopping_a_canvas_means_whatever_writes_it_now_whichever_of_its_tasks_is_named(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path)
        cid = await make_canvas(rt, host, be, TITLES, ready=1)
        b, sid = host.canvas_board(rt.user_id, cid), be.prompts[0]["session"]
        # a backend that takes its time to say a cancelled turn is over
        held, emit = [], be.emit
        be.emit = lambda ev: held.append(ev) if ev.type == "turn_error" else emit(ev)
        task = lambda tid: host.get_task(rt.user_id, tid)                           # noqa: E731

        host.submit_handoff(rt.user_id, "把所有标题改成蓝色", task_id=cid)
        _page(be, 2, "光反应")
        await until(lambda: len(be.prompts) == 2)
        second = b.active_task
        # the first task was replaced and is still on its way out; a further change waits on the second
        assert second != cid and not task(cid).done and task(cid).meta["stop_requested"] == "replace"
        host.submit_handoff(rt.user_id, "再加一页总结", task_id=cid)
        assert b.steers[1].state == "pending"

        # the panel names tasks one by one: a stop on the first task's row is about that task. What waits on the
        # canvas waits on the task that replaced it, and is not taken away with it ...
        await host.stop_task(rt.user_id, cid, "panel")
        assert b.steers[1].state == "pending" and task(second).status == "running"
        assert not task(second).meta.get("stop_requested")
        # ... nor when the first task's end is reported at last
        while held:
            emit(held.pop(0))
        await until(lambda: task(cid).done)
        await asyncio.sleep(0.05)
        assert b.steers[1].state == "pending" and task(second).status == "running"

        # the change is carried out by a third task; the second is on its way out now
        _page(be, 3, "暗反应")
        await until(lambda: len(be.prompts) == 3)
        third = b.active_task
        assert third not in (cid, second) and not task(second).done and task(second).meta["stop_requested"] == "replace"
        # "stop it", with the id the reply model was given for the canvas or for its change: the task at work now
        for named in (second, cid):
            assert host._canvas_task_now(rt.user_id, task(named), "voice").task_id == third, named
            assert host._canvas_task_now(rt.user_id, task(named), "panel") is None
        s = await host.stop_task(rt.user_id, second, "voice")
        assert s["task_id"] == third and s["canvas_id"] == cid and b.steers[1].state == "applied"
        assert be.cancels[-1] == (sid, be.prompts[2]["job"]) and task(third).meta["stop_requested"] == "voice"
        assert task(second).meta["stop_requested"] == "replace"                     # (left as it was)
        while held:
            emit(held.pop(0))
        await until(lambda: task(third).done and task(second).done)
        assert len(be.prompts) == 3
        await host.shutdown()

    asyncio.run(run())


def test_a_change_waiting_for_an_owner_without_a_name_is_dropped_with_the_task_too(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path)
        cid = host.submit_handoff("", "pages", title="Deck", deliverable="canvas")["canvas_id"]
        await until(lambda: be.prompts)
        assert host.submit_handoff("", "标题改成蓝色", task_id=cid)["status"] == "accepted"
        b = host.canvas_board("", cid)
        assert b.steers[0].state == "pending"
        await host.stop_task("", cid, "voice")
        assert b.steers[0].state == "dropped"                 # not left waiting, with a timer that would start it
        await host.shutdown()

    asyncio.run(run())


def test_a_change_stopped_before_it_reached_the_agent_stops_the_turn_it_was_to_replace(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path)
        cid = await make_canvas(rt, host, be, TITLES, ready=1)
        b, sid = host.canvas_board(rt.user_id, cid), be.prompts[0]["session"]
        # "do it all again", at once: the turn that is on is to be replaced by a new one ...
        follow = host.submit_handoff(rt.user_id, "全部重做", task_id=cid, replace=True)["task_id"]
        assert follow != cid and host.get_task(rt.user_id, cid).meta["stop_requested"] == "replace"
        assert len(be.prompts) == 1 and not be.cancels                    # ... which has not reached the agent yet
        # "stop it", just then. The new turn never starts; the one it was to replace must not go on writing
        s = await host.stop_task(rt.user_id, cid, "voice")
        assert s["task_id"] == follow and s["status"] == "stopped"
        assert be.cancels == [(sid, be.prompts[0]["job"])]
        await until(lambda: host.get_task(rt.user_id, cid).done)
        await asyncio.sleep(0.1)
        assert len(be.prompts) == 1 and host.get_task(rt.user_id, follow).status == "cancelled"
        assert host.get_task(rt.user_id, cid).status == "cancelled" and b.status == "cancelled"
        assert [st for st, _ in _results(rt)] in ([], ["cancelled"])        # nothing claims the work was done
        await host.shutdown()

    asyncio.run(run())


def test_a_replaced_turn_that_ends_by_itself_announces_nothing(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path)
        cid = await make_canvas(rt, host, be, TITLES, ready=2)
        b, sid = host.canvas_board(rt.user_id, cid), be.prompts[0]["session"]
        # a change replaces the turn that is on, and that turn ends by itself before the agent hears of it
        follow = host.submit_handoff(rt.user_id, "标题改成蓝色", task_id=cid, replace=True)["task_id"]
        _page(be, 3, "暗反应")
        be.finish(sid, "three pages")
        await until(lambda: host.get_task(rt.user_id, cid).done and len(be.prompts) == 2)
        await asyncio.sleep(0.1)
        # the work is not over: the turn that carries out the change is on. No "done" for the canvas yet
        assert host.get_task(rt.user_id, follow).status == "running" and b.status == "running"
        assert _results(rt) == []
        be.finish(sid, "改好了")
        await until(lambda: host.get_task(rt.user_id, follow).status == "completed")
        assert _results(rt) == [("completed", follow)]
        await host.shutdown()

    asyncio.run(run())


def test_a_change_replaced_while_it_waited_in_the_agents_queue_is_never_run(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path, backend=QueueingBackend())
        cid = await make_canvas(rt, host, be, TITLES, ready=1)
        sid, first = be.prompts[0]["session"], be.prompts[0]["job"]
        task = lambda tid: host.get_task(rt.user_id, tid)                           # noqa: E731
        # "make it blue", at once: the turn that is on is asked to stop, the change waits at the head of the queue
        blue = host.submit_handoff(rt.user_id, "标题改成蓝色", task_id=cid, replace=True)["task_id"]
        await until(lambda: task(blue).meta.get("job_ref"))
        assert be.queue[sid] == [be.prompts[1]["job"]] and be.active[sid] == first
        # "no, red", before the first turn has gone: the red one goes to the head. The blue one is still in the
        # queue behind it, and the agent stops only the turn that is running when asked to replace
        red = host.submit_handoff(rt.user_id, "不，改成红色", task_id=cid, replace=True)["task_id"]
        await until(lambda: task(red).meta.get("job_ref") and task(blue).done)
        assert be.queue[sid] == [be.prompts[2]["job"]]                              # blue was taken out by name
        be.ended(sid)                                                               # the first turn has gone
        await until(lambda: task(cid).done and task(red).status == "running")
        _page(be, 2, "光反应", "<p style='color:red'>…</p>")
        be.ended(sid, "改成红色了")
        await until(lambda: task(red).status == "completed")
        await asyncio.sleep(0.1)
        # nothing runs after it: the older wish does not come back over the newer one
        assert be.started == [first, be.prompts[2]["job"]] and sid not in be.active
        assert _results(rt) == [("completed", red)] and task(blue).status == "cancelled"
        await host.shutdown()

    asyncio.run(run())


def test_a_change_that_could_not_be_started_does_not_leave_the_turn_before_it_running(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path)
        cid = await make_canvas(rt, host, be, TITLES, ready=1)
        b, sid, first = host.canvas_board(rt.user_id, cid), be.prompts[0]["session"], be.prompts[0]["job"]
        prompt = be.prompt

        async def refuse(session, text, *, replace=False):                         # the agent is gone for new work
            if replace:
                raise RuntimeError("agent went away")
            return await prompt(session, text, replace=replace)

        be.prompt = refuse
        follow = host.submit_handoff(rt.user_id, "全部重做", task_id=cid, replace=True)["task_id"]
        await until(lambda: host.get_task(rt.user_id, follow).status == "failed")
        # the turn it was to replace was told it is replaced and no prompt ever stopped it: stopped by name
        await until(lambda: host.get_task(rt.user_id, cid).done)
        assert be.cancels == [(sid, first)] and host.get_task(rt.user_id, cid).status == "cancelled"
        assert b.status == "failed" and [st for st, _ in _results(rt)] == ["failed"]
        await host.shutdown()

    asyncio.run(run())


def test_a_replaced_turn_that_breaks_off_by_itself_announces_nothing_either(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path)
        cid = await make_canvas(rt, host, be, TITLES, ready=1)
        b, sid, first = host.canvas_board(rt.user_id, cid), be.prompts[0]["session"], be.prompts[0]["job"]
        follow = host.submit_handoff(rt.user_id, "标题改成蓝色", task_id=cid, replace=True)["task_id"]
        # the turn that is being replaced runs out of room just before the agent hears of the change
        del be.active[sid]
        be.emit(BackendEvent("turn_error", be.name, sid, first, error="max_tokens", stop_reason="max_tokens"))
        await until(lambda: host.get_task(rt.user_id, cid).done and len(be.prompts) == 2)
        await asyncio.sleep(0.1)
        assert host.get_task(rt.user_id, cid).status == "failed" and host.get_task(rt.user_id, follow).status == "running"
        assert _results(rt) == [] and b.status == "running" and b.steers[0].state == "applied"
        be.finish(sid, "改好了")
        await until(lambda: host.get_task(rt.user_id, follow).status == "completed")
        assert _results(rt) == [("completed", follow)]
        await host.shutdown()

    asyncio.run(run())


def test_a_replaced_turn_stays_replaced_whoever_stops_it_once_more(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path, backend=QueueingBackend())
        cid = await make_canvas(rt, host, be, TITLES, ready=1)
        b, sid = host.canvas_board(rt.user_id, cid), be.prompts[0]["session"]
        task = lambda tid: host.get_task(rt.user_id, tid)                           # noqa: E731
        follow = host.submit_handoff(rt.user_id, "标题改成蓝色", task_id=cid, replace=True)["task_id"]
        await until(lambda: task(follow).meta.get("job_ref"))
        host.submit_handoff(rt.user_id, "再加一页总结", task_id=cid)                 # waits on the turn that follows
        assert b.steers[1].state == "pending" and not task(cid).done
        # the first turn's row in the panel still shows it at work; the user stops that row
        await host.stop_task(rt.user_id, cid, "panel")
        assert task(cid).meta["stop_requested"] == "replace"
        # ... and the turn ends by itself before the agent gets to stopping it. It was replaced: its end says
        # nothing, and what waits for the turn after it is not started on the strength of it
        be.ended(sid, "three pages")
        await until(lambda: task(cid).done and task(follow).status == "running")
        await asyncio.sleep(0.1)
        assert _results(rt) == [] and b.steers[1].state == "pending" and len(be.prompts) == 2
        await host.shutdown()

    asyncio.run(run())


def test_stopping_a_canvas_whose_last_turn_has_just_ended_takes_back_what_it_was_about_to_say(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path, harness={"stale_results": {"explicit_cancel": True}})
        cid = await make_canvas(rt, host, be, TITLES)
        sid = be.prompts[0]["session"]
        be.finish(sid, "done")
        await until(lambda: host.get_task(rt.user_id, cid).status == "completed")
        for n in list(rt.notifications.pending()):                       # the first turn's result was heard
            rt.notifications.mark_speaking(n.notification_id, "r1")
            rt.notifications.mark_delivered(n.notification_id)
        follow = host.submit_handoff(rt.user_id, "第二页加一张图", task_id=cid)["task_id"]
        await until(lambda: len(be.prompts) == 2)
        be.finish(sid, "改好了")
        await until(lambda: host.get_task(rt.user_id, follow).status == "completed")
        assert _results(rt) == [("completed", follow)]                   # ... waits to be said
        # "never mind that canvas", by the only id the reply model has for it
        r = await rt.stop_task(cid, source="voice")
        assert r["status"] == "dismissed" and r["task_id"] == follow and r["canvas_id"] == cid
        assert _results(rt) == []
        await host.shutdown()

    asyncio.run(run())


def test_stopping_a_canvas_takes_back_what_its_newest_turn_has_to_say_while_an_older_one_is_on_its_way_out(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path, backend=QueueingBackend(),
                                            harness={"stale_results": {"explicit_cancel": True}})
        cid = await make_canvas(rt, host, be, TITLES, ready=1)
        sid, prompt = be.prompts[0]["session"], be.prompt

        async def refuse(session, text, *, replace=False):                         # the agent takes no new work
            if replace:
                raise RuntimeError("agent went away")
            return await prompt(session, text, replace=replace)

        be.prompt = refuse
        follow = host.submit_handoff(rt.user_id, "全部重做", task_id=cid, replace=True)["task_id"]
        await until(lambda: host.get_task(rt.user_id, follow).status == "failed" and be.cancels)
        # the change failed, which waits to be said; the turn it was to replace has been told to stop and is not gone
        assert _results(rt) == [("failed", follow)] and not host.get_task(rt.user_id, cid).done
        r = await rt.stop_task(cid, source="voice")
        assert r["status"] == "dismissed" and r["task_id"] == follow and r["canvas_id"] == cid
        assert _results(rt) == []
        be.ended(sid)
        await until(lambda: host.get_task(rt.user_id, cid).done)
        assert _results(rt) == []
        await host.shutdown()

    asyncio.run(run())


def test_the_newest_turn_of_a_canvas_is_the_one_its_board_is_with_in_whatever_order_the_tasks_are_kept(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path, harness={"stale_results": {"explicit_cancel": True}})
        cid = await make_canvas(rt, host, be, TITLES)
        sid = be.prompts[0]["session"]
        be.finish(sid, "done")
        await until(lambda: host.get_task(rt.user_id, cid).status == "completed")
        for n in list(rt.notifications.pending()):
            rt.notifications.mark_speaking(n.notification_id, "r1")
            rt.notifications.mark_delivered(n.notification_id)
        follow = host.submit_handoff(rt.user_id, "第二页加一张图", task_id=cid)["task_id"]
        await until(lambda: len(be.prompts) == 2)
        be.finish(sid, "改好了")
        await until(lambda: host.get_task(rt.user_id, follow).status == "completed")
        # the tasks as a restart may hand them back: not in the order they were made
        kept = host._owner(rt.user_id).ledger._tasks
        kept[cid] = kept.pop(cid)
        assert list(kept)[-1] == cid and host.canvas_board(rt.user_id, cid).active_task == follow
        r = await rt.stop_task(cid, source="voice")
        assert r["status"] == "dismissed" and r["task_id"] == follow and _results(rt) == []
        await host.shutdown()

    asyncio.run(run())


def test_stop_said_right_after_a_change_was_asked_for_takes_that_change_back(tmp_path):
    only_the_turn_before = {"stale_results": {"stop_phrases": True, "stop_agent": "previous_turn"}}

    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path, canvas={"steer": {"boundary_wait_s": 0.3}},
                                            harness=only_the_turn_before)
        cid = await make_canvas(rt, host, be, TITLES, ready=0, origin_turn="t1")
        b = host.canvas_board(rt.user_id, cid)
        asked = lambda text, turn: host.submit_handoff(rt.user_id, text, task_id=cid, origin_turn=turn,      # noqa: E731
                                                       origin_session=rt.session_id)
        asked("加一页总结", "t3")                      # waits for the page that is being written
        asked("换成深色背景", "t5")                    # ... and so does this one
        assert [s.state for s in b.steers] == ["pending", "pending"]
        r = rt.on_user_stop(turn_id="t6", text="停", prev_turn="t5")
        # what the turn before asked for is taken back; what was asked earlier, and the work itself, are not
        assert [s.state for s in b.steers] == ["pending", "dropped"]
        assert {"task_id": cid, "kind": "canvas_change", "result": "dropped"} in r["tasks"]
        assert host.get_task(rt.user_id, cid).status == "running"
        assert rt.on_user_stop(turn_id="t6", text="停", prev_turn="t5") is None       # said once, done once
        await until(lambda: len(be.prompts) == 2)     # the wait for a page boundary is over: one turn, the older wish
        assert "加一页总结" in be.prompts[1]["text"] and "换成深色背景" not in be.prompts[1]["text"]
        assert [s.state for s in b.steers] == ["applied", "dropped"]
        follow = b.active_task                         # ... which is the older turn's, and no more this stop's
        assert follow != cid and host.get_task(rt.user_id, follow).meta["origin_turn"] == "t3"
        await host.shutdown()

        # nothing else is asked for on that canvas: no timer is left to carry out nothing
        rt, host, hub, be, _ = canvas_stack(tmp_path / "one", canvas={"steer": {"boundary_wait_s": 0.2}},
                                            harness=only_the_turn_before)
        cid = await make_canvas(rt, host, be, TITLES, ready=0, origin_turn="t1")
        host.submit_handoff(rt.user_id, "换成深色背景", task_id=cid, origin_turn="t5", origin_session=rt.session_id)
        rt.on_user_stop(turn_id="t6", text="停", prev_turn="t5")
        await asyncio.sleep(0.4)
        assert len(be.prompts) == 1 and host.get_task(rt.user_id, cid).status == "running"
        assert [s.state for s in host.canvas_board(rt.user_id, cid).steers] == ["dropped"]
        await host.shutdown()

    asyncio.run(run())


def test_stop_said_right_after_a_change_takes_it_back_from_an_agent_that_has_not_read_it(tmp_path):
    class _Inbox(_NativeBackend):
        """... and gives one back as long as it has not read it."""
        read: set[int] = set()

        def withdraw_steer(self, session_id: str, seq: int) -> bool:
            mine = [x for x in self.steered if x[0] == session_id and x[2] == seq and seq not in self.read]
            self.steered = [x for x in self.steered if x not in mine]
            return bool(mine)

    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path, backend=_Inbox(), harness={
            "stale_results": {"stop_phrases": True, "stop_agent": "previous_turn"}})
        cid = await make_canvas(rt, host, be, TITLES, ready=1, origin_turn="t1")
        b = host.canvas_board(rt.user_id, cid)
        asked = lambda text, turn: host.submit_handoff(rt.user_id, text, task_id=cid, origin_turn=turn,      # noqa: E731
                                                       origin_session=rt.session_id)
        asked("加一页总结", "t3")
        asked("标题改成蓝色", "t5")
        assert [s.state for s in b.steers] == ["applied", "applied"] and [x[2] for x in be.steered] == [1, 2]
        r = rt.on_user_stop(turn_id="t6", text="停", prev_turn="t5")
        # the agent had not got to it: it never does. The request of the earlier turn is still its to read
        assert [s.state for s in b.steers] == ["applied", "dropped"] and [x[2] for x in be.steered] == [1]
        assert r["tasks"] == [{"task_id": cid, "kind": "canvas_change", "result": "dropped"}]
        assert [m.mid for m in b.milestones if m.kind == "steer_applied"] == ["steer:1"]
        assert host.get_task(rt.user_id, cid).status == "running" and not be.cancels
        # one the agent has read is part of the work: a stop that only reaches the turn before leaves the work alone
        asked("换成深色背景", "t7")
        be.read.add(3)
        rt.on_user_stop(turn_id="t8", text="停", prev_turn="t7")
        assert b.steers[2].state == "applied" and [x[2] for x in be.steered] == [1, 3]
        await host.shutdown()

    asyncio.run(run())


def test_a_change_taken_back_takes_with_it_what_came_with_it(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path, canvas={"steer": {"boundary_wait_s": 0.3}}, harness={
            "stale_results": {"stop_phrases": True, "stop_agent": "previous_turn"}})
        cid = await make_canvas(rt, host, be, TITLES, ready=2, origin_turn="t1")
        b = host.canvas_board(rt.user_id, cid)

        def asked(text, turn, page, title, batch):
            return host.submit_handoff(rt.user_id, text, task_id=cid, origin_turn=turn, origin_session=rt.session_id,
                                       title=title, batch_id=batch,
                                       screen={"canvas_id": cid, "visible": True, "page": page})

        asked("这一页加一张图", "t3", 0, "加图", "b3")          # said while looking at page 1
        asked("这一页换成深色", "t5", 1, "深色", "b5")          # ... and at page 2; taken back by the stop that follows
        rt.on_user_stop(turn_id="t6", text="停", prev_turn="t5")
        assert [s.state for s in b.steers] == ["pending", "dropped"]
        await until(lambda: len(be.prompts) == 2)
        # the turn that carries out the request still there is that request's in everything: where the user was
        # looking when they made it, what it is called, the batch it belongs to
        text = be.prompts[1]["text"]
        assert "这一页加一张图" in text and "On the user's screen when they asked: page 1 of 3" in text
        follow = host.get_task(rt.user_id, b.active_task)
        assert (follow.title, follow.meta.get("batch_id"), follow.meta.get("origin_turn")) == ("加图", "b3", "t3")
        await host.shutdown()

    asyncio.run(run())


def test_what_the_user_was_looking_at_when_they_asked_is_kept_as_it_was_then(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path, canvas={"steer": {"boundary_wait_s": 0.3}})
        cid = await make_canvas(rt, host, be, TITLES, ready=2)
        # the session's own picture of the screen: one object, changed in place when the panel is closed or a
        # page goes
        screen = {"canvas_id": cid, "visible": True, "page": 1, "selection": "ATP",
                  "focus": {"text": "类囊体", "id": "h-2", "step": 2}}
        host.submit_handoff(rt.user_id, "这一页换成深色", task_id=cid, screen=screen)
        screen.update(visible=False, page=None, selection="")
        screen["focus"].update(text="别处", id="x-9")
        await until(lambda: len(be.prompts) == 2)
        text = be.prompts[1]["text"]
        assert "On the user's screen when they asked: page 2 of 3" in text
        assert 'They had just clicked "类囊体"' in text and "data-alice-id h-2" in text and '"ATP"' in text
        await host.shutdown()

    asyncio.run(run())


class _Reopening(_NativeBackend):
    """... and whose session of an earlier turn has to be opened again, which lasts until the test says so."""

    def __init__(self) -> None:
        super().__init__()
        self.back = asyncio.Event()

    async def resume_session(self, session_id, cwd=None):
        await self.back.wait()
        s = self.sessions_[session_id] = BackendSession(id=session_id, backend=self.name, cwd=cwd or os.getcwd())
        return s


def _looking(cid, page, text):
    return {"canvas_id": cid, "visible": True, "page": page, "focus": {"text": text, "id": f"card-{page}"}}


async def _finished_deck(tmp_path, backend, **canvas):
    rt, host, hub, be, _ = canvas_stack(tmp_path, backend=backend, canvas=canvas or None)
    cid = await make_canvas(rt, host, be, TITLES, ready=2)
    be.finish(be.prompts[0]["session"], "done")
    await until(lambda: host.get_task(rt.user_id, cid).status == "completed")
    return rt, host, be, cid


def test_every_change_goes_with_what_the_user_was_looking_at_when_they_made_it(tmp_path):
    async def run():
        # handed to an agent that takes changes itself, one by one: two that came while its instruction was on
        # its way are handed over together, each as it was made
        rt, host, be, cid = await _finished_deck(tmp_path / "handed", _NativeBackend())
        be.accepting.clear()
        host.submit_handoff(rt.user_id, "加一页总结", task_id=cid)                   # one more turn, being sent
        await asyncio.sleep(0.05)
        host.submit_handoff(rt.user_id, "这个卡片改成蓝色", task_id=cid, screen=_looking(cid, 0, "叶绿体"))
        host.submit_handoff(rt.user_id, "这个卡片去掉", task_id=cid, screen=_looking(cid, 1, "类囊体"))
        assert not be.steered
        be.accepting.set()
        await until(lambda: len(be.steered) == 2)
        blue, gone = be.steered[0][1], be.steered[1][1]
        assert "这个卡片改成蓝色" in blue and "page 1 of 3" in blue and '"叶绿体"' in blue and "类囊体" not in blue
        assert "这个卡片去掉" in gone and "page 2 of 3" in gone and '"类囊体"' in gone and "叶绿体" not in gone
        await host.shutdown()

        # carried out in one turn: each request has its own line about the screen right under it
        rt, host, be, cid = await _finished_deck(tmp_path / "one-turn", FakeBackend(), steer={"boundary_wait_s": 0.2})
        host.submit_handoff(rt.user_id, "加一页总结", task_id=cid)
        await until(lambda: len(be.prompts) == 2)                                     # ... which is at work now
        host.submit_handoff(rt.user_id, "这个卡片改成蓝色", task_id=cid, screen=_looking(cid, 0, "叶绿体"))
        host.submit_handoff(rt.user_id, "这个卡片去掉", task_id=cid, screen=_looking(cid, 1, "类囊体"))
        await until(lambda: len(be.prompts) == 3)
        text = be.prompts[2]["text"]
        at = [text.index(x) for x in ("1. 这个卡片改成蓝色", "page 1 of 3", "2. 这个卡片去掉", "page 2 of 3")]
        assert at == sorted(at) and text.count("On the user's screen when they asked") == 2
        await host.shutdown()

    asyncio.run(run())


def test_a_change_that_goes_in_with_an_instruction_says_what_the_user_was_looking_at_too(tmp_path):
    async def run():
        rt, host, be, cid = await _finished_deck(tmp_path, _Reopening())
        be.sessions_.clear()                              # the agent's session is not open any more
        host.submit_handoff(rt.user_id, "加一页总结", task_id=cid)                   # one more turn: it is opened again
        await asyncio.sleep(0.05)
        # meanwhile: "make this card blue", said of what is on the screen
        r = host.submit_handoff(rt.user_id, "这个卡片改成蓝色", task_id=cid, screen=_looking(cid, 1, "类囊体"))
        assert r["status"] == "accepted" and len(be.prompts) == 1 and not be.steered
        be.back.set()
        await until(lambda: len(be.prompts) == 2)
        text = be.prompts[1]["text"]
        assert "加一页总结" in text and "Before you began" in text and "这个卡片改成蓝色" in text
        assert "On the user's screen when they asked: page 2 of 3" in text and '"类囊体"' in text
        assert not be.steered
        await host.shutdown()

    asyncio.run(run())


def test_a_stop_by_the_users_words_stops_what_it_picked_and_not_what_took_its_place(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path, backend=QueueingBackend(), harness={
            "stale_results": {"stop_phrases": True, "stop_agent": "previous_turn"}})
        cid = await make_canvas(rt, host, be, TITLES, ready=1, origin_turn="t1")
        sid = be.prompts[0]["session"]
        task = lambda tid: host.get_task(rt.user_id, tid)                           # noqa: E731
        # "stop, make it red instead": the reply to that turn has replaced the work with the new wish before the
        # words of the turn are there (a reply that is ahead of its transcript)
        red = host.submit_handoff(rt.user_id, "改成红色的", task_id=cid, replace=True, origin_turn="t2",
                                  origin_session=rt.session_id)["task_id"]
        await until(lambda: task(red).meta.get("job_ref"))
        assert task(cid).meta["stop_requested"] == "replace" and not task(cid).done
        r = rt.on_user_stop(turn_id="t2", text="停，改成红色的", prev_turn="t1")
        await asyncio.sleep(0.1)
        # the stop picked the task the turn before started, which is on its way out already. What this very turn
        # asked for is none of the stop's
        assert [x["task_id"] for x in r["tasks"]] == [cid]
        assert not task(red).meta.get("stop_requested") and not task(red).done
        be.ended(sid)                                                               # the first turn has gone
        await until(lambda: task(cid).done and task(red).status == "running")
        # the model's own task_stop names the canvas by the only id it has: that one means what writes it now
        r = await rt.stop_task(cid, source="voice")
        assert r["task_id"] == red and r["canvas_id"] == cid and task(red).meta["stop_requested"] == "voice"
        await host.shutdown()

    asyncio.run(run())


def _asked_in(text, *wishes):
    """The lines of the instruction ``text`` each of ``wishes`` is on, and the line under each."""
    lines = text.split("\n")
    at = [next(n for n, x in enumerate(lines) if w in x) for w in wishes]
    return at, [lines[n + 1] if n + 1 < len(lines) else "" for n in at]


def test_a_change_whose_turn_never_began_goes_with_the_one_that_takes_its_place(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path, backend=QueueingBackend())
        cid = await make_canvas(rt, host, be, TITLES, ready=2)
        b, sid, first = host.canvas_board(rt.user_id, cid), be.prompts[0]["session"], be.prompts[0]["job"]
        task = lambda tid: host.get_task(rt.user_id, tid)                           # noqa: E731
        # "bigger titles", said looking at page 1, at once: the turn that is on is asked to stop and the change
        # waits at the head of the queue
        big = host.submit_handoff(rt.user_id, "标题大一点", task_id=cid, replace=True,
                                  screen=_looking(cid, 0, "标题"))["task_id"]
        await until(lambda: task(big).meta.get("job_ref"))
        assert task(big).status == "queued" and be.active[sid] == first
        # "and leave the history out", said looking at page 2, before the first turn has gone. Its turn takes the
        # place of one the agent has never read: what that one was to do is nowhere but in it
        less = host.submit_handoff(rt.user_id, "历史那段不要", task_id=cid, replace=True,
                                   screen=_looking(cid, 1, "历史"))["task_id"]
        await until(lambda: task(less).meta.get("job_ref") and task(big).done)
        at, under = _asked_in(be.prompts[2]["text"], "标题大一点", "历史那段不要")
        assert at[0] < at[1] and "page 1 of" in under[0] and "page 2 of" in under[1]
        # the board says of each who carries it out
        assert [(s.state, s.task_id) for s in b.steers] == [("applied", less)] * 2
        be.ended(sid)
        await until(lambda: task(cid).done and task(less).status == "running")
        assert be.started == [first, be.prompts[2]["job"]]                          # (the one between never ran)
        # a turn the agent did begin has been read: the change that replaces it says only what is new
        more = host.submit_handoff(rt.user_id, "再加一页总结", task_id=cid, replace=True)["task_id"]
        await until(lambda: task(more).meta.get("job_ref"))
        assert "标题大一点" not in be.prompts[3]["text"] and "历史那段不要" not in be.prompts[3]["text"]
        assert [s.task_id for s in b.steers] == [less, less, more]
        await host.shutdown()

    asyncio.run(run())


def test_a_change_that_came_while_the_one_before_it_was_being_sent_does_not_push_that_one_out(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path, backend=QueueingBackend())
        cid = await make_canvas(rt, host, be, TITLES, ready=1)
        b = host.canvas_board(rt.user_id, cid)
        gate, prompt = asyncio.Event(), be.prompt

        async def slow(session, text, *, replace=False):                           # the way to the agent is long
            await gate.wait()
            return await prompt(session, text, replace=replace)

        be.prompt = slow
        # as things are set by default: the change waits for the page being written, and then its turn is sent
        host.submit_handoff(rt.user_id, "标题大一点", task_id=cid)
        _page(be, 2, "光反应")
        await until(lambda: b.steers[0].state == "applied")
        one = b.steers[0].task_id
        # the next change comes while that is on its way: the user is told it goes in with the task
        r = host.submit_handoff(rt.user_id, "历史那段不要", task_id=cid)
        assert r["task_id"] == one and "has not started yet" in r["note"]
        gate.set()
        await until(lambda: len(be.prompts) == 3 and host.get_task(rt.user_id, one).done)
        at, _under = _asked_in(be.prompts[2]["text"], "标题大一点", "历史那段不要")
        assert at[0] < at[1]
        two = {s.task_id for s in b.steers}
        assert len(two) == 1 and one not in two and [s.state for s in b.steers] == ["applied", "applied"]
        assert host.get_task(rt.user_id, two.pop()).meta["job_ref"] == be.prompts[2]["job"]
        await host.shutdown()

    asyncio.run(run())


def test_a_change_whose_turn_is_replaced_the_moment_it_begins_goes_with_the_one_that_replaces_it(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path, backend=QueueingBackend())
        cid = await make_canvas(rt, host, be, TITLES, ready=len(TITLES))
        b, sid = host.canvas_board(rt.user_id, cid), be.prompts[0]["session"]
        be.ended(sid, "done")                                                       # the canvas is finished
        await until(lambda: host.get_task(rt.user_id, cid).status == "completed")
        gate, prompt, sent = asyncio.Event(), be.prompt, []

        async def slow(session, text, *, replace=False):                           # the way to the agent is long
            sent.append(text)
            await gate.wait()
            return await prompt(session, text, replace=replace)

        be.prompt = slow
        # nothing is at work: the change gets a turn of its own at once, and that is on its way
        one = host.submit_handoff(rt.user_id, "标题大一点", task_id=cid)["task_id"]
        await until(lambda: sent)
        r = host.submit_handoff(rt.user_id, "历史那段不要", task_id=cid)
        assert r["task_id"] == one and "has not started yet" in r["note"]
        gate.set()
        # the first turn begins (nothing was in its way) and is replaced in that same moment by the turn of the
        # second change: it has done nothing of what it was to do
        await until(lambda: len(be.prompts) == 3 and host.get_task(rt.user_id, one).meta.get("stop_requested"))
        assert be.started[-1] == be.prompts[1]["job"]                               # (it had begun)
        at, _under = _asked_in(be.prompts[2]["text"], "标题大一点", "历史那段不要")
        assert at[0] < at[1]
        two = {s.task_id for s in b.steers}
        assert len(two) == 1 and one not in two and [s.state for s in b.steers] == ["applied", "applied"]
        await host.shutdown()

    asyncio.run(run())


def test_a_change_that_came_while_the_canvas_was_being_asked_for_does_not_take_the_place_of_that(tmp_path):
    import json

    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path)
        gate, prompt, sent = asyncio.Event(), be.prompt, []

        async def slow(session, text, *, replace=False):                           # the way to the agent is long
            sent.append(text)
            await gate.wait()
            return await prompt(session, text, replace=replace)

        be.prompt = slow
        cid = host.submit_handoff(rt.user_id, "做一个讲光合作用的讲解", title="Deck", deliverable="canvas")["canvas_id"]
        await until(lambda: sent)                                                   # what it is to be is on its way
        r = host.submit_handoff(rt.user_id, "标题大一点", task_id=cid)
        assert "has not started yet" in r["note"]
        b = host.canvas_board(rt.user_id, cid)
        gate.set()
        await until(lambda: host.get_task(rt.user_id, cid).meta.get("job_ref"))
        await asyncio.sleep(0.3)
        # the agent has only just been told what the canvas is to be, and how pages are written: a turn that says
        # the change and nothing else does not take that turn's place
        t = host.get_task(rt.user_id, cid)
        assert len(be.prompts) == 1 and t.status == "running" and not t.meta.get("stop_requested")
        assert "做一个讲光合作用的讲解" in be.prompts[0]["text"] and [s.state for s in b.steers] == ["pending"]
        # the change waits as one does that comes while a task is at work: for the page being written
        d = be.cwd_of(be.prompts[0]["session"])
        write(os.path.join(d, "manifest.json"), json.dumps({"title": "光合作用", "pages": [
            {"file": f"page-{i + 1}.html", "title": x} for i, x in enumerate(TITLES)]}))
        _page(be, 1, TITLES[0])
        await until(lambda: len(be.prompts) == 2)
        assert "标题大一点" in be.prompts[1]["text"] and be.prompts[1]["replace"]
        assert [s.state for s in b.steers] == ["applied"]
        await host.shutdown()

    asyncio.run(run())


def test_a_change_the_user_stopped_is_not_brought_back_by_the_changes_after_it(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path, backend=QueueingBackend())
        cid = await make_canvas(rt, host, be, TITLES, ready=1)
        sid = be.prompts[0]["session"]
        task = lambda tid: host.get_task(rt.user_id, tid)                           # noqa: E731
        blue = host.submit_handoff(rt.user_id, "标题改成蓝色", task_id=cid, replace=True)["task_id"]
        await until(lambda: task(blue).meta.get("job_ref"))
        gone, cancel, tried = task(blue).meta["job_ref"], be.cancel, []

        async def deaf(session, job_ref=None):                                      # the agent does not hear of this one
            if job_ref == gone:
                tried.append(job_ref)
                raise RuntimeError("agent not reachable")
            return await cancel(session, job_ref)

        be.cancel = deaf
        # the user stops that change by its row; the turn stays in the agent's queue, told to stop
        r = await host.stop_task(rt.user_id, blue, "panel")
        assert r["status"] == "error" and task(blue).meta["stop_requested"] == "panel" and not task(blue).done
        # two more changes, the second before the turn of the first has begun
        big = host.submit_handoff(rt.user_id, "字大一点", task_id=cid, replace=True)["task_id"]
        await until(lambda: task(big).meta.get("job_ref"))
        assert task(blue).meta["stop_requested"] == "panel"                         # (stopped stays stopped)
        less = host.submit_handoff(rt.user_id, "历史那段不要", task_id=cid, replace=True)["task_id"]
        await until(lambda: task(less).meta.get("job_ref") and task(big).done)
        text = be.prompts[-1]["text"]
        assert "字大一点" in text and "历史那段不要" in text and "标题改成蓝色" not in text
        assert len(tried) >= 2                                                      # (and it is stopped by name again)
        b = host.canvas_board(rt.user_id, cid)
        # (the canvas is the newest change's: it waits behind the turn that could not be told to stop)
        assert sid in be.active and b.active_task == less and b.public()["status"] in ("queued", "running")
        await host.shutdown()

    asyncio.run(run())
