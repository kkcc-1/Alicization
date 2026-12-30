"""Live Canvas, the reply model's side: delegation through ``handoff``, ``canvas_control``, the rule block."""

from __future__ import annotations

import asyncio
import json
import os

from types import SimpleNamespace

from alicization.core.tool_gate import ToolsConfig, tool_class
from alicization.harness.agent_host import AgentTaskHost
from alicization.harness.canvas.tools import ASKED_FIRST, CANVAS_RULES
from alicization.harness.runtime import HarnessRuntime
from alicization.harness.tools import Receipt

from canvas_fakes import canvas_stack, FakeBackend, FakeRegistry, make_canvas, until, views


def _ctx(rt, turn="t1", real=True, said="", heard="スライドを作って"):
    return rt.make_context(turn_id=turn, real_user_turn=real, turn_started_at=0.0, user_text=heard, reply_text=said)


def _dirs(hub):
    return [os.path.join(dp, d) for dp, ds, _ in os.walk(hub.root) for d in ds] if os.path.isdir(hub.root) else []


def test_the_only_new_tool_is_canvas_control_and_rules_follow_the_switch(tmp_path):
    rt, host, hub, be, _ = canvas_stack(tmp_path)
    plain_host = AgentTaskHost(FakeRegistry(FakeBackend()), state_path=":memory:", default_cwd=str(tmp_path / "ws"),
                               allowed_cwd_roots=[str(tmp_path / "ws")])
    off = HarnessRuntime({"enabled": True, "background_agents": {"enabled": True}}, agent_host=plain_host)
    assert rt.canvas_on and not off.canvas_on and off.canvas_session is None
    assert set(rt.registry.names) - set(off.registry.names) == {"canvas_control"}
    assert rt.registry.names[:len(off.registry.names)] == off.registry.names          # nothing moved, one appended

    control, handoff = rt.registry.get("canvas_control"), rt.registry.get("handoff")
    assert control.side_effect == "pure" and tool_class("canvas_control", ToolsConfig(), side_effect="pure") == "pure"
    assert control.parameters["properties"]["action"]["enum"] == ["show", "hide", "goto", "next", "prev", "present",
                                                                  "pause", "resume"]
    # creating is a write for the tool gate: it waits until the user has finished and did not take it back
    assert handoff.side_effect is None and tool_class("handoff", ToolsConfig(), side_effect=None) == "write"
    assert handoff.parameters["properties"]["deliverable"] == {
        "type": "string", "enum": ["canvas"], "description": handoff.parameters["properties"]["deliverable"]["description"]}
    assert "deliverable" not in off.registry.get("handoff").parameters["properties"]

    assert rt.rules_text() == off.rules_text() + "\n" + CANVAS_RULES
    assert "キャンバス" not in off.rules_text() and "deliverable" not in off.rules_text()


def test_handoff_starts_a_canvas_at_once_and_follow_ups_stay_on_it(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path)
        tool, res = await rt.registry.call("handoff", {"instruction": "光合成のスライドを三枚", "deliverable": "canvas"}, _ctx(rt))
        assert isinstance(res, Receipt) and res.status == "accepted"                    # nothing was waited for
        got = json.loads(res.content())
        cid = got["canvas_id"]
        assert got["task_id"] == res.task_id and cid and not be.prompts                 # the agent has not even started
        assert host.canvas_board(rt.user_id, cid) is not None and os.path.isdir(hub.directory(rt.user_id, cid))
        await until(lambda: be.prompts)
        assert "[Canvas rules]" in be.prompts[0]["text"]
        sid = be.prompts[0]["session"]
        be.finish(sid, "done")
        await until(lambda: host.get_task(rt.user_id, cid).status == "completed")

        # a change: the canvas id, then the id of that change's own turn. Neither makes a new canvas.
        _, r2 = await rt.registry.call("handoff", {"instruction": "二枚目の題を短く", "task_id": cid}, _ctx(rt, "t2"))
        got2 = json.loads(r2.content())
        assert got2["status"] == "accepted" and got2["canvas_id"] == cid and got2["task_id"] != cid
        await until(lambda: len(be.prompts) == 2)
        assert be.prompts[1]["session"] == sid and "[Canvas]" in be.prompts[1]["text"]
        be.finish(sid, "done")
        await until(lambda: host.get_task(rt.user_id, got2["task_id"]).status == "completed")
        _, r3 = await rt.registry.call("handoff", {"instruction": "色を青に", "task_id": got2["task_id"]}, _ctx(rt, "t3"))
        assert json.loads(r3.content())["canvas_id"] == cid
        assert [b.canvas_id for b in host.canvas_boards(rt.user_id)] == [cid] and len(_dirs(hub)) == 2   # <owner>/<cid>
        await until(lambda: len(be.prompts) == 3)
        await host.shutdown()

    asyncio.run(run())


def test_creation_is_refused_without_the_user_or_after_a_question(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path)
        args = {"instruction": "光合成のスライド", "deliverable": "canvas"}
        _, r = await rt.registry.call("handoff", args, _ctx(rt, real=False))           # an announcement turn
        assert r.status == "rejected"

        # the reply asked the user something and started the work in the same breath: not started, in code
        for said in ("何枚くらいがいい？", "要做几页呢?先做着吧。"):
            _, r = await rt.registry.call("handoff", args, _ctx(rt, said=said))
            body = json.loads(r.content())
            assert r.status == "not_run" and body["reason"] == ASKED_FIRST and "not started" in body["note"]
        # ... a question does not hold back a change to a canvas that exists, nor ordinary background work
        cid = await make_canvas(rt, host, be, ["一", "二"])
        _, r = await rt.registry.call("handoff", {"instruction": "直して", "task_id": cid, "deliverable": "canvas"},
                                      _ctx(rt, said="これでいい？"))
        assert r.status == "accepted"
        assert len(host.canvas_boards(rt.user_id)) == 1 and not rt.ledger.tasks()
        # ... and once the user has answered (a reply that asks nothing), it starts
        _, r = await rt.registry.call("handoff", args, _ctx(rt, "t9", said="わかった、三枚で作るね。"))
        assert r.status == "accepted" and len(host.canvas_boards(rt.user_id)) == 2
        await host.shutdown()

    asyncio.run(run())


def test_unknown_deliverable_remote_backend_and_canvas_off_make_nothing(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path)
        _, r = await rt.registry.call("handoff", {"instruction": "x", "deliverable": "poster"}, _ctx(rt))
        assert r.status == "error" and "deliverable" in r.error                         # the schema's enum
        assert host.submit_handoff(rt.user_id, "x", deliverable="poster")["status"] == "rejected"

        # a desktop-hosted agent writes on the user's machine: the server could not show its pages. Named for a
        # canvas it is refused; when it is merely where the user's tasks go by default, an agent of this server
        # makes the canvas instead
        host._resolve_backend = lambda owner, name=None, **kw: (be, "remote:desk-1")
        r = host.submit_handoff(rt.user_id, "x", deliverable="canvas", backend_name="desk")
        assert r["status"] == "rejected" and "desktop" in r["error"]
        assert not _dirs(hub) and not host.canvas_boards(rt.user_id) and not be.prompts
        _, r = await rt.registry.call("handoff", {"instruction": "x", "deliverable": "canvas"}, _ctx(rt))
        assert r.status == "accepted"
        assert host.get_task(rt.user_id, r.task_id).meta["backend_key"] == "local:fake"

        ws = tmp_path / "ws"
        plain_host = AgentTaskHost(FakeRegistry(FakeBackend()), state_path=":memory:", default_cwd=str(ws),
                                   allowed_cwd_roots=[str(ws)])
        off = HarnessRuntime({"enabled": True, "background_agents": {"enabled": True}}, agent_host=plain_host)
        _, r = await off.registry.call("handoff", {"instruction": "x", "deliverable": "canvas"}, _ctx(off))
        assert r.status == "rejected" and "not enabled" in r.error and not plain_host.owner_tasks(off.user_id)
        assert off.registry.get("canvas_control") is None
        await host.shutdown()
        await plain_host.shutdown()

    asyncio.run(run())


def test_canvas_control_shows_hides_turns_pages_and_runs_the_walkthrough(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path)
        cs = rt.canvas_session
        changes: list[str] = []
        rt.add_listener(changes.append)
        call = lambda **a: rt.registry.call("canvas_control", a, _ctx(rt))               # noqa: E731
        _, r = await call(action="show")
        assert r.status == "not_found"                                                  # nothing to show yet
        cid = await make_canvas(rt, host, be, ["是什么", "光反应", "暗反应"], ready=2)

        _, r = await call(action="show")
        assert r.status == "ok" and r.data == {"canvas_id": cid, "page": 1, "total": 3, "title": "是什么", "ready": True}
        assert views(cs) == [{"canvas_id": cid, "reason": "tool", "page": 0, "visible": True}]
        assert "canvas_view" in changes                                                 # the controller sends them
        _, r = await call(action="goto", page=3)
        assert r.status == "ok" and r.data["page"] == 3 and r.data["ready"] is False    # shown as "being made"
        _, r = await call(action="next")
        assert r.status == "out_of_range" and r.data["total"] == 3 and cs.state["page"] == 2
        _, r = await call(action="prev")
        assert r.status == "ok" and r.data["page"] == 2
        _, r = await call(action="goto")
        assert r.status == "error"
        _, r = await call(action="goto", page=0)
        assert r.status == "error"                                                      # the schema: pages start at 1
        _, r = await call(action="jump")
        assert r.status == "error"

        _, r = await call(action="pause")
        assert r.status == "not_active"                                                 # no walkthrough to pause
        _, r = await call(action="present", page=1)
        assert r.status == "ok" and r.data["lecture"] == "playing" and cs.lecture.canvas_id == cid
        _, r = await call(action="pause")
        assert r.status == "ok" and cs.lecture.state == "paused"
        _, r = await call(action="resume")
        assert r.status == "ok" and cs.lecture.state == "playing"

        cs.drain_views()
        _, r = await call(action="hide")
        assert r.status == "ok" and views(cs) == [{"canvas_id": cid, "reason": "tool", "visible": False}]
        assert cs.shown() is None
        await host.shutdown()

    asyncio.run(run())


def test_a_change_reaches_the_agent_whole_whatever_the_tool_put_before_it(tmp_path):
    from alicization.harness.canvas.board import Board, Steer
    from alicization.harness.canvas.steer import fold_instruction, wrap_instruction

    async def run():
        rt, host, hub, be, _ = canvas_stack(
            tmp_path, harness={"background_agents": {"enabled": True, "handoff_recent_turns": 3}})
        cid = await make_canvas(rt, host, be, ["是什么", "光反应"], ready=2)
        sid = be.prompts[0]["session"]
        be.finish(sid, "done")
        await until(lambda: host.get_task(rt.user_id, cid).status == "completed")

        # three long turns came before: the tool puts them in front of what is asked now
        rt._user_texts = [f"その{i}、" + "光合成の話をもう少し詳しく聞きたいです。" * 12 for i in range(3)]
        want = "二枚目の題を「光反応のしくみ」に変えて、最後に明反応と暗反応の比較表を一枚足して"
        heard = "二枚目のタイトルを光反応のしくみにして、あと最後に比較の表を足してほしい"
        _, r = await rt.registry.call("handoff", {"instruction": want, "task_id": cid}, _ctx(rt, "t2", heard=heard))
        assert json.loads(r.content())["status"] == "accepted"
        await until(lambda: len(be.prompts) == 2)
        text = be.prompts[1]["text"]
        assert "直近のユーザー発話の文脈" in text and text.index("直近") < text.index(want)
        assert want in text and heard in text                      # ... and neither was cut off behind them
        b = host.canvas_board(rt.user_id, cid)
        # the panel and the progress line are given what was asked, not what was put before it
        assert b.steers[-1].text == want and b.public()["steers"][-1]["text"] == want
        assert [m.text for m in b.milestones if m.kind == "steer_applied"][-1] == want
        again = Board.from_json(b.to_json())
        assert again.steers[-1].instruction == b.steers[-1].instruction and want in again.steers[-1].instruction

        # a caller that gives only one text: the agent gets all of it, the panel its beginning
        long = "これまでの話。" * 120 + "最後のページを消して"
        s = b.add_steer(long, 1.0)
        assert s.instruction.endswith("最後のページを消して") and len(s.text) <= 400
        assert "最後のページを消して" in wrap_instruction(b, [s]) and "最後のページを消して" in fold_instruction("x", [s])
        # a board stored before requests kept their whole text
        old = Steer(1, "色を青に", 0.0)
        assert old.instruction == "" and "色を青に" in wrap_instruction(b, [old])
        await host.shutdown()

    asyncio.run(run())


def test_a_canvas_asked_for_on_a_task_that_is_not_one_is_refused(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path)
        plain = host.submit_handoff(rt.user_id, "fix the bug", title="Bug")
        assert plain["status"] == "accepted" and "canvas_id" not in plain
        await until(lambda: be.prompts)
        # "make slides of it" with that task's id: there is no canvas to change, and none would be made
        r = host.submit_handoff(rt.user_id, "make slides of it", task_id=plain["task_id"], deliverable="canvas")
        assert r["status"] == "rejected" and "task_id" in r["error"] and "canvas" in r["error"]
        _, res = await rt.registry.call("handoff", {"instruction": "スライドにして", "task_id": plain["task_id"],
                                                    "deliverable": "canvas"}, _ctx(rt, "t2"))
        assert res.status == "rejected" and "task_id" in (res.error or "")
        assert len(be.prompts) == 1 and host.canvas_boards(rt.user_id) == []
        # the same task without the word "canvas": a follow-up as always
        assert host.submit_handoff(rt.user_id, "also add a test", task_id=plain["task_id"])["status"] in ("accepted", "queued")
        await host.shutdown()

    asyncio.run(run())


def test_a_canvas_of_an_owner_without_a_name_is_found_where_it_is_looked_for(tmp_path):
    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path)
        seen = []
        host.attach("", SimpleNamespace(on_host_canvas=seen.append, _changed=lambda kind: None))
        r = host.submit_handoff("", "讲讲光合作用", title="光合作用", deliverable="canvas")
        cid = r["canvas_id"]
        # made for the same owner the reads, the page deletions and the notices are about
        assert [b.canvas_id for b in host.canvas_boards("")] == [cid] and host.canvas_board("", cid) is not None
        assert hub.get("", cid) is None and cid in seen
        await host.shutdown()

    asyncio.run(run())
