"""Live Canvas: a word about progress in a quiet window, and never otherwise (fake clock, no model)."""

from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace

from alicization.core.canvas_hooks import CanvasHooks
from alicization.harness.backends.types import BackendEvent
from alicization.harness.canvas.announcer import INSTRUCTION
from alicization.harness.notifications import NotificationQueue, make_envelope

from canvas_fakes import PAGE, canvas_stack, make_canvas, until, write


def _quiet(floor, t=None):
    """A moment at which a progress line may be spoken: nobody talking, the user around."""
    if t is not None:
        floor.t = t
    floor.is_free, floor.is_suppressed = True, False
    floor.last_sound, floor.assistant_end, floor.user_seen = floor.t - 10.0, floor.t - 10.0, floor.t - 10.0


async def _start(tmp_path, titles=("是什么", "光反应", "暗反应"), ready=0, **progress):
    rt, host, hub, be, floor = canvas_stack(tmp_path, canvas={"progress": progress} if progress else None)
    rt.reply_language = "zh"
    cid = await make_canvas(rt, host, be, list(titles), ready=ready)
    rt.canvas_session.tick()                         # the task is seen running: its clock starts at floor.t
    return rt, host, hub, be, floor, cid


def _finish_page(be, n, title):
    d = be.cwd_of(be.prompts[0]["session"])
    write(os.path.join(d, f"page-{n}.html"), PAGE.format(title=title, body="<p>…</p>"))


def _spoken(rt, n, heard=True):
    """The reply that carried ``n`` settled (what the controller does after the announcement)."""
    rt.notifications.mark_speaking(n.notification_id, "r1")
    rt.notifications.mark_delivered(n.notification_id) if heard else rt.notifications.mark_undelivered(n.notification_id, "x")
    rt.canvas_session.progress_settled(n, heard=heard)


def test_progress_is_said_once_about_news_in_a_quiet_window(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _start(tmp_path)
        cs, b = rt.canvas_session, host.canvas_board(rt.user_id, cid)
        t0 = floor.t
        _quiet(floor, t0 + 20.0)
        assert cs.progress_tick() is None                               # running, but nothing new to tell

        _finish_page(be, 1, "是什么")
        _finish_page(be, 2, "光反应")
        await until(lambda: sum(p.ready for p in b.pages) == 2)
        _quiet(floor, t0 + 10.0)
        assert cs.progress_tick() is None                               # a task younger than first_after_s
        _quiet(floor, t0 + 16.0)
        n = cs.progress_tick()
        env = n.envelope
        assert n.kind == "task_progress" and env["status"] == "running" and env["task_id"] == cid
        assert env["payload"] == {"task": "光合作用入门", "done": 2, "total": 3, "new": ["是什么", "光反应"]}   # two in one
        assert env["instruction"] == INSTRUCTION["zh"] and env["output_language"] == "zh"
        assert n.meta["canvas_id"] == cid and len(n.meta["milestone_ids"]) == 2 and rt.next_ready() is n

        # it did not get to play (the floor went to something else): withdrawn, written again from the board
        _finish_page(be, 3, "暗反应")
        await until(lambda: sum(p.ready for p in b.pages) == 3)
        n2 = cs.progress_tick()
        assert n.state == "undelivered" and n.reason == "superseded" and n2 is not n
        assert n2.envelope["payload"]["new"] == ["是什么", "光反应", "暗反应"] and n2.envelope["payload"]["done"] == 3
        assert [x for x in rt.notifications.pending()] == [n2]           # at most one waiting per task

        # cancelled before a sound: nothing was said, the next window says it
        _spoken(rt, n2, heard=False)
        n3 = cs.progress_tick()
        assert n3 is not None and n3.envelope["payload"]["new"] == ["是什么", "光反应", "暗反应"]
        # heard, even if cut short: those milestones are said, and the next line waits min_gap_s
        _spoken(rt, n3, heard=True)
        _quiet(floor, floor.t + 5.0)
        b.set_plan([("completed", "收尾")], hub.clock())
        cs.tick()
        assert cs.progress_tick() is None
        _quiet(floor, floor.t + 21.0)
        n4 = cs.progress_tick()
        assert n4.envelope["payload"]["new"] == ["收尾"]                 # only what no line has mentioned
        await host.shutdown()

    asyncio.run(run())


def test_progress_is_never_said_over_anyone_or_to_nobody(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _start(tmp_path)
        cs, b = rt.canvas_session, host.canvas_board(rt.user_id, cid)
        _finish_page(be, 1, "是什么")
        await until(lambda: b.pages[0].ready)
        base = floor.t + 30.0

        def blocked(**change) -> bool:
            _quiet(floor, base)
            for k, v in change.items():
                setattr(floor, k, v)
            out = cs.progress_tick()
            if out is not None:
                rt.notifications.drop(lambda n: n is out, reason="test")
            return out is None

        assert not blocked()                                             # the reference: this moment is fine
        assert blocked(is_free=False)                                    # the user or she is speaking
        assert blocked(last_sound=base - 2.9) and not blocked(last_sound=base - 3.0)       # quiet_ms
        assert blocked(assistant_end=base - 1.9) and not blocked(assistant_end=base - 2.0)  # gap_ms
        assert blocked(is_suppressed=True)                               # do not disturb, or a crisis tier
        assert blocked(user_seen=base - 180.1) and not blocked(user_seen=base - 180.0)      # absent_after_s

        # a result or a permission request is waiting: it goes first, no progress is queued behind it
        rt.notify("memory", None, "completed", {"note": "x"})
        assert blocked()
        rt.notifications.drop(lambda n: True, reason="test")
        assert not blocked()

        cs.announcer.cfg["enabled"] = False
        assert blocked()
        await host.shutdown()

    asyncio.run(run())


def test_progress_is_limited_per_task_and_slower_while_the_user_watches(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _start(tmp_path, titles=[f"第{i}页" for i in range(1, 9)], max_per_task=2)
        cs, b = rt.canvas_session, host.canvas_board(rt.user_id, cid)
        t0 = floor.t

        def line_at(t):
            _quiet(floor, t)
            cs.tick()
            return cs.progress_tick()

        _finish_page(be, 1, "第1页")
        await until(lambda: b.pages[0].ready)
        _spoken(rt, line_at(t0 + 16.0))
        _finish_page(be, 2, "第2页")
        await until(lambda: b.pages[1].ready)
        assert line_at(t0 + 16.0 + 24.9) is None                         # min_gap_s since the last line
        # the user is looking at this canvas: the page shows the progress, the gap is visible_gap_factor times longer
        rt.on_canvas_state({"canvas_id": cid, "page": 0, "visible": True, "seq": 1})
        assert line_at(t0 + 16.0 + 49.9) is None
        n = line_at(t0 + 16.0 + 50.0)
        assert n is not None and n.envelope["payload"]["new"] == ["第2页"]
        _spoken(rt, n)
        # max_per_task lines have been said: no more for this task, whatever gets done
        _finish_page(be, 3, "第3页")
        await until(lambda: b.pages[2].ready)
        assert line_at(t0 + 500.0) is None

        # the user asked how it is going and was told: that was a progress report
        rt2, host2, hub2, be2, floor2, cid2 = await _start(tmp_path / "second")
        b2 = host2.canvas_board(rt2.user_id, cid2)
        _finish_page(be2, 1, "是什么")
        await until(lambda: b2.pages[0].ready)
        _quiet(floor2, floor2.t + 16.0)
        ctx = rt2.make_context(turn_id="t1", real_user_turn=True, turn_started_at=0.0)
        _, r = await rt2.registry.call("task_list", {}, ctx)
        assert r.status == "ok" and rt2.canvas_session.progress_tick() is None
        await host.shutdown()
        await host2.shutdown()

    asyncio.run(run())


def test_one_still_working_line_when_nothing_gets_done(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _start(tmp_path)
        cs = rt.canvas_session
        t0 = floor.t
        _quiet(floor, t0 + 89.0)
        assert cs.progress_tick() is None
        _quiet(floor, t0 + 90.0)
        n = cs.progress_tick()
        assert n.envelope["payload"] == {"task": "光合作用入门", "done": 0, "total": 3, "new": [], "still_working": True}
        _spoken(rt, n)
        _quiet(floor, t0 + 400.0)
        assert cs.progress_tick() is None                                # said once, not every stall_s
        await host.shutdown()

    asyncio.run(run())


def test_the_result_is_what_is_said_at_the_end(tmp_path):
    async def run():
        # a task that finishes before first_after_s: a result, never a progress line
        rt, host, hub, be, floor, cid = await _start(tmp_path, ready=3)
        cs, sid = rt.canvas_session, be.prompts[0]["session"]
        _quiet(floor, floor.t + 5.0)
        assert cs.progress_tick() is None
        be.finish(sid, "三页都做好了")
        await until(lambda: any(n.kind == "task_result" for n in rt.notifications.pending()))
        _quiet(floor, floor.t + 60.0)
        assert cs.progress_tick() is None
        assert [n.kind for n in rt.notifications.pending()] == ["task_result"]
        assert rt.next_ready().envelope["payload"]["canvas"]["pages_ready"] == 3
        await host.shutdown()

        # a progress line was waiting when the task ended: withdrawn, the result stays
        for how in ("completed", "failed", "stopped"):
            rt, host, hub, be, floor, cid = await _start(tmp_path / how)
            cs, sid, b = rt.canvas_session, be.prompts[0]["session"], host.canvas_board(rt.user_id, cid)
            _finish_page(be, 1, "是什么")
            await until(lambda: b.pages[0].ready)
            _quiet(floor, floor.t + 16.0)
            n = cs.progress_tick()
            assert n is not None and n.state == "queued"
            if how == "completed":
                be.finish(sid, "done")
            elif how == "failed":
                be.emit(BackendEvent("turn_error", be.name, sid, be.active.pop(sid), error="disk full"))
            else:
                await host.stop_task(rt.user_id, cid, source="voice")     # a stop announces nothing
            await until(lambda: host.get_task(rt.user_id, cid).done)
            await until(lambda: n.state == "undelivered")
            assert n.reason == "task_ended" and cs.progress_tick() is None
            kinds = [(x.kind, x.envelope["status"], x.meta.get("canvas_id")) for x in rt.notifications.pending()]
            assert kinds == ({"completed": [("task_result", "completed", cid)], "failed": [("task_result", "failed", cid)],
                              "stopped": []}[how]), how
            await host.shutdown()

    asyncio.run(run())


def test_results_and_permissions_come_out_before_progress_and_old_order_is_unchanged():
    for order in ("fifo", "latest_first"):
        q = NotificationQueue(clock=lambda: 0.0, order=order)
        before = [q.push(make_envelope("search_result", "a", "completed", {}), origin_turn="t1"),
                  q.push(make_envelope("permission", "b", "pending", {}), origin_turn="t1"),
                  q.push(make_envelope("task_result", "c", "completed", {}), origin_turn="t2")]
        plain: list[str] = []
        while (n := q.next_ready()) is not None:
            plain.append(n.envelope["task_id"])
            q.drop(lambda x, n=n: x is n, reason="test")
        assert plain == (["a", "b", "c"] if order == "fifo" else ["b", "c", "a"]) and before

        q = NotificationQueue(clock=lambda: 0.0, order=order)
        q.push(make_envelope("task_progress", "p", "running", {}), origin_turn="t9")
        for kind, tid, status, turn in (("search_result", "a", "completed", "t1"), ("permission", "b", "pending", "t1"),
                                        ("task_result", "c", "completed", "t2")):
            q.push(make_envelope(kind, tid, status, {}), origin_turn=turn)
        mixed: list[str] = []
        while (n := q.next_ready()) is not None:
            mixed.append(n.envelope["task_id"])
            q.drop(lambda x, n=n: x is n, reason="test")
        assert mixed == plain + ["p"]                                    # the others as before, progress last


class _Ctl(CanvasHooks):
    def __init__(self, rt):
        self.harness, self.closed = rt, False

    def clock(self):
        return self.harness.canvas_session.floor.now()


def test_settlement_never_queues_a_progress_line_again(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _start(tmp_path)
        cs, b, ctl = rt.canvas_session, host.canvas_board(rt.user_id, cid), _Ctl(rt)
        _finish_page(be, 1, "是什么")
        await until(lambda: b.pages[0].ready)
        played = dict(status="completed", final_ack={"reason": "ended"}, rendered_samples=4800, playback_unknown=False,
                      first_audio_sent_at=1.0)
        cases = [
            # (what happened to the reply, the queue state after, whether the news counts as said)
            (dict(played, status="cancelled", final_ack={}, rendered_samples=0, first_audio_sent_at=None), "undelivered", False),
            (dict(played, status="cancelled", final_ack={"reason": "cancel"}, rendered_samples=1200), "undelivered", True),
            (played, "delivered", True),
        ]
        said = 0
        for reply, state, heard in cases:
            _quiet(floor, floor.t + 60.0)
            cs.tick()
            ctl._canvas_progress()
            n = rt.next_ready()
            assert n is not None and n.kind == "task_progress", reply
            rt.notifications.mark_speaking(n.notification_id, "r")
            ctl._canvas_settle_note(SimpleNamespace(**reply), n)
            assert n.state == state and not rt.notifications.pending(), reply
            said += heard
            assert cs.announcer._tracks[cid].count == said
            if heard and said == 1:
                _finish_page(be, 2, "光反应")                              # something new for the next round
                await until(lambda: b.pages[1].ready)
        await host.shutdown()

    asyncio.run(run())


def _heard_all(rt):
    """Whatever waits in the queue (a result) is spoken and heard."""
    for n in list(rt.notifications.pending()):
        rt.notifications.mark_speaking(n.notification_id, "r")
        rt.notifications.mark_delivered(n.notification_id)


def test_a_change_mid_way_is_news_and_does_not_restart_the_count(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _start(tmp_path, max_per_task=2)
        cs, b = rt.canvas_session, host.canvas_board(rt.user_id, cid)
        t0 = floor.t
        _finish_page(be, 1, "是什么")
        await until(lambda: b.pages[0].ready)
        _quiet(floor, t0 + 16.0)
        _spoken(rt, cs.progress_tick())                                  # the first of the two this work may have

        # the user asks for a change; at the next finished page another task takes over, in the same run of work
        host.submit_handoff(rt.user_id, "标题改成蓝色", task_id=cid)
        _finish_page(be, 2, "光反应")
        await until(lambda: len(be.prompts) == 2 and b.steers[0].state == "applied")
        follow = b.active_task
        assert follow != cid and b.run == 1
        _quiet(floor, t0 + 42.0)                     # min_gap_s after the first line; no new wait of first_after_s
        n = cs.progress_tick()
        assert n is not None and n.envelope["task_id"] == follow
        assert n.envelope["payload"]["new"] == ["光反应", "标题改成蓝色"]    # that the change is being made is news
        _spoken(rt, n)

        _finish_page(be, 3, "暗反应")
        await until(lambda: b.pages[2].ready)
        _quiet(floor, t0 + 200.0)
        assert cs.progress_tick() is None            # two were said: the task that took over has no count of its own
        await host.shutdown()

    asyncio.run(run())


def test_a_page_finished_before_the_first_look_is_news_and_an_earlier_run_is_not(tmp_path):
    async def run():
        rt, host, hub, be, floor = canvas_stack(tmp_path)
        rt.reply_language = "zh"
        cid = await make_canvas(rt, host, be, ["是什么", "光反应"], ready=1)     # page 1 is there before anyone looked
        cs, b, sid = rt.canvas_session, host.canvas_board(rt.user_id, cid), be.prompts[0]["session"]
        t0 = floor.t
        cs.tick()
        _quiet(floor, t0 + 16.0)
        n = cs.progress_tick()
        assert n is not None and n.envelope["payload"]["new"] == ["是什么"]
        _spoken(rt, n)

        # the work ends (page 2 was never mentioned); later the user wants one more thing: a new run
        _finish_page(be, 2, "光反应")
        be.finish(sid, "done")
        await until(lambda: host.get_task(rt.user_id, cid).status == "completed")
        _heard_all(rt)
        host.submit_handoff(rt.user_id, "加一页总结", task_id=cid)
        await until(lambda: len(be.prompts) == 2)
        assert b.run == 2
        cs.announcer.reset()                         # even with nothing remembered (the user was away and came back)
        cs.tick()
        _quiet(floor, floor.t + 60.0)
        n2 = cs.progress_tick()
        assert n2 is not None and n2.envelope["payload"]["new"] == ["加一页总结"]   # not the pages of the first run
        await host.shutdown()

    asyncio.run(run())


def test_switching_the_user_takes_the_waiting_progress_line_out(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _start(tmp_path)
        b = host.canvas_board(rt.user_id, cid)
        _finish_page(be, 1, "是什么")
        await until(lambda: b.pages[0].ready)
        _quiet(floor, floor.t + 16.0)
        n = rt.canvas_session.progress_tick()
        assert n in rt.notifications.pending() and n.envelope["payload"]["new"] == ["是什么"]
        rt.set_user("someone-else")
        assert n.state == "undelivered" and n.reason == "user_switched"
        assert not [x for x in rt.notifications.pending() if x.kind == "task_progress"]
        await host.shutdown()

    asyncio.run(run())


def test_after_stop_reply_no_progress_line_is_made_at_every_look(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _start(tmp_path)
        cs, b, q = rt.canvas_session, host.canvas_board(rt.user_id, cid), rt.notifications
        t0 = floor.t
        _finish_page(be, 1, "是什么")
        await until(lambda: sum(p.ready for p in b.pages) == 1)
        _quiet(floor, t0 + 20.0)
        n = cs.progress_tick()
        assert n is not None and n.state == "queued"                    # a line waits to be said
        # "stop the reply": the line is taken back, and no new one is written while that holds
        floor.halted = True
        made = []
        for _ in range(4):
            made.append(cs.progress_tick())
            floor.t += 0.2
        assert made == [None] * 4 and not q.pending() and q.get(n.notification_id).state != "queued"
        floor.halted = False
        _quiet(floor)
        assert cs.progress_tick() is not None                           # the news is still to be told
        await host.shutdown()

    asyncio.run(run())


def test_a_line_lost_to_a_fault_is_not_tried_again_at_every_look(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _start(tmp_path)
        cs, b, q = rt.canvas_session, host.canvas_board(rt.user_id, cid), rt.notifications
        t0 = floor.t
        _finish_page(be, 1, "是什么")
        await until(lambda: sum(p.ready for p in b.pages) == 1)

        def lost(n):                                   # the reply that carried it failed, or came without a sound
            q.mark_speaking(n.notification_id, "r1")
            q.mark_undelivered(n.notification_id, "cancelled_before_audio")
            cs.progress_settled(n, heard=False, faulty=True)

        _quiet(floor, t0 + 20.0)
        lost(cs.progress_tick())
        waits = []
        for _ in range(3):                             # each time it waits longer before it tries again
            start, tries = floor.t, 0
            while True:
                floor.t += 0.5
                _quiet(floor)
                tries += 1
                n = cs.progress_tick()
                if n is not None:
                    break
                assert tries < 400
            waits.append(floor.t - start)
            lost(n)
        assert waits[0] >= 5.0 and waits[1] >= 2 * waits[0] - 1.0 and waits[2] >= 2 * waits[1] - 1.0, waits
        # the user speaking over a line is no fault: that one is written again in the next quiet window, as ever
        floor.t += 200.0
        _quiet(floor)
        n = cs.progress_tick()
        _spoken(rt, n, heard=False)
        floor.t += 1.0
        _quiet(floor)
        assert cs.progress_tick() is not None
        await host.shutdown()

    asyncio.run(run())
