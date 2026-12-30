"""Live Canvas: changing a canvas while it is being made (scripted backend, no model)."""

from __future__ import annotations

import asyncio
import json
import os

from alicization.harness.backends.types import BackendCapabilities

from canvas_fakes import PAGE, FakeBackend, canvas_stack, make_canvas, until, write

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


class _NativeBackend(FakeBackend):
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

    asyncio.run(run())
