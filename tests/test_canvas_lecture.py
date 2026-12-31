"""Live Canvas: walking the user through the pages, and going on after an interruption (fake clock, no model)."""

from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace

from alicization.core.canvas_hooks import CanvasHooks
from alicization.core.harness_hooks import HarnessHooks
from alicization.core.proactive_scheduler import ProactiveScheduler
from alicization.harness.canvas.lecture import INSTRUCTION

from canvas_fakes import PAGE, canvas_stack, make_canvas, until, views, write

TITLES = ["是什么", "光反应", "暗反应"]
POINTS = [["叶绿体在哪里", "光从哪里来"], ["光反应做了什么"], ["暗反应做了什么", "最后得到什么"]]


STOPPABLE = {"stale_results": {"stop_phrases": True, "stop_agent": "all"}}   # 「停」 stops every background task


async def _deck(tmp_path, ready=None, done=True, lecture=None, harness=None, origin_turn=None, canvas=None):
    """A canvas with talking points on every page. ``done``: its task has ended and the result was heard."""
    cv = {**(canvas or {}), **({"lecture": lecture} if lecture else {})}
    rt, host, hub, be, floor = canvas_stack(tmp_path, canvas=cv or None, harness=harness)
    rt.reply_language = "zh"
    cid = await make_canvas(rt, host, be, TITLES, ready=ready, page_notes=POINTS, origin_turn=origin_turn)
    if done:
        be.finish(be.prompts[0]["session"], "done")
        await until(lambda: host.get_task(rt.user_id, cid).status == "completed")
        _heard_all(rt)
    return rt, host, hub, be, floor, cid


def _heard_all(rt):
    for n in list(rt.notifications.pending()):
        rt.notifications.mark_speaking(n.notification_id, "r")
        rt.notifications.mark_delivered(n.notification_id)


def _speaking(rt, n):
    """The reply that carries the beat ``n`` has begun (it is no longer merely queued)."""
    if n.state == "queued":
        rt.notifications.mark_speaking(n.notification_id, "r")
    return n


def _settle(rt, n, completed=True, heard=True, spoken=""):
    """The reply that carried the beat ``n`` is over (what the controller does when it settles)."""
    q = rt.notifications
    _speaking(rt, n)
    q.mark_delivered(n.notification_id) if completed else q.mark_undelivered(n.notification_id, "barge_in")
    rt.canvas_session.lecture_settled(n, completed=completed, heard=heard, spoken=spoken)


def _at(n):
    p = n.envelope["payload"]
    return p["page"], p.get("point")


def _answered(floor, quiet_s):
    """The user said something, was answered, and it has been quiet for ``quiet_s`` since."""
    floor.is_free = True
    floor.last_sound = floor.assistant_end = floor.t
    floor.t += quiet_s


class _Ctl(HarnessHooks, CanvasHooks):
    """The controller's side of the hooks, with only what they read."""

    def __init__(self, rt):
        self.harness, self.closed, self.logs = rt, False, []
        self.session = SimpleNamespace(log=lambda kind, **kw: self.logs.append((kind, kw)), history=[],
                                       insert_after_user=lambda turn_id, item: self.session.history.append(item))

    def _harness_prev_user_turn(self, turn_id):
        return None


def test_one_point_at_a_time_on_a_free_floor_with_the_page_following(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _deck(tmp_path)
        cs = rt.canvas_session
        r = cs.control("present", 1)
        assert r["status"] == "ok" and r["lecture"] == "playing" and cs.lecture.active()
        assert views(cs) == [{"canvas_id": cid, "reason": "tool", "page": 0, "visible": True}]

        floor.is_free = False                                            # someone is speaking: no beat begins
        assert cs.lecture_tick() is None and not rt.notifications.pending()
        floor.is_free = True
        n = cs.lecture_tick()
        env = n.envelope
        assert n.kind == "canvas_narration" and env["status"] == "running" and env["task_id"] == cid
        assert env["payload"] == {"canvas": "光合作用入门", "page": 1, "pages": 3, "page_title": "是什么", "point": 1,
                                  "points": 2, "say": "叶绿体在哪里"}
        assert env["instruction"] == INSTRUCTION["narrate"]["zh"] and env["output_language"] == "zh"
        assert views(cs) == [{"canvas_id": cid, "reason": "lecture", "page": 0, "step": 1, "visible": True}]
        assert rt.next_ready() is n and cs.lecture_tick() is None        # one beat is out: not a second one

        told = [_at(n)]
        _settle(rt, n)
        n = cs.lecture_tick()                                            # the next point of the page: no wait
        told.append(_at(n))
        assert views(cs) == [{"canvas_id": cid, "reason": "lecture", "page": 0, "step": 2, "visible": True}]
        _settle(rt, n)
        floor.t += 0.5
        assert cs.lecture_tick() is None                                 # page_gap_ms before the next page
        floor.t += 1.0
        n = cs.lecture_tick()
        told.append(_at(n))
        assert views(cs) == [{"canvas_id": cid, "reason": "lecture", "page": 1, "step": 1, "visible": True}]
        assert "last" not in n.envelope["payload"]
        while True:
            _settle(rt, n)
            floor.t += 2.0
            n = cs.lecture_tick()
            if n is None:
                break
            told.append(_at(n))
            last = n.envelope["payload"].get("last")
        # every point once, in order; the model is told when it is the last one; then it is over
        assert told == [(1, 1), (1, 2), (2, 1), (3, 1), (3, 2)] and last is True
        assert cs.lecture.state == "done" and not cs.lecture.active() and cs.lecture_tick() is None
        assert cs.control("resume")["status"] == "not_active"
        await host.shutdown()

    asyncio.run(run())


def test_a_beat_cut_short_is_picked_up_after_the_answer_with_the_words_that_were_heard(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _deck(tmp_path)
        cs = rt.canvas_session
        cs.control("present", 1)
        n = cs.lecture_tick()
        floor.user_speaks()                                              # the user cuts in with a question
        _settle(rt, n, completed=False, spoken="叶绿体就在叶子的细胞里。")
        # the reply to their question knows a walkthrough is on, and that it is not hers to go on with
        assert "你正在给用户讲这张画布，讲到第 1 页" in rt.reminder("zh", None, turn_id="t5", user_text="叶绿体是什么颜色的")
        floor.is_free = False
        assert cs.lecture_tick() is None                                 # she is answering
        _answered(floor, 1.0)
        assert cs.lecture_tick() is None                                 # answered, but not quiet for resume_quiet_ms
        floor.t += 2.0
        n = cs.lecture_tick()
        p = n.envelope["payload"]
        assert n.meta["beat"] == "resume" and n.envelope["instruction"] == INSTRUCTION["resume"]["zh"]
        assert (p["page"], p["point"], p["say"], p["said"]) == (1, 1, "叶绿体在哪里", "叶绿体就在叶子的细胞里。")

        # cut before a sound: nothing more was heard. Cut again after a sentence: both are what was said
        floor.user_speaks()
        _settle(rt, n, completed=False, heard=False)
        _answered(floor, 3.0)
        n = cs.lecture_tick()
        assert n.envelope["payload"]["said"] == "叶绿体就在叶子的细胞里。"
        floor.user_speaks()
        _settle(rt, n, completed=False, spoken="它像一个小工厂。")
        _answered(floor, 3.0)
        n = cs.lecture_tick()
        assert n.envelope["payload"]["said"] == "叶绿体就在叶子的细胞里。它像一个小工厂。" and _at(n) == (1, 1)

        # heard to its end: over for good. The next point starts fresh, with nothing to pick up
        _settle(rt, n)
        n = cs.lecture_tick()
        assert _at(n) == (1, 2) and "said" not in n.envelope["payload"] and n.meta["beat"] == "narrate"
        await host.shutdown()

        # auto_resume: false -> she asks once whether to go on, and waits for the answer
        rt, host, hub, be, floor, cid = await _deck(tmp_path / "ask", lecture={"auto_resume": False})
        cs = rt.canvas_session
        cs.control("present", 1)
        n = cs.lecture_tick()
        floor.user_speaks()
        _settle(rt, n, completed=False, spoken="叶绿体就在叶子的细胞里。")
        _answered(floor, 3.0)
        n = cs.lecture_tick()
        assert n.meta["beat"] == "ask" and n.envelope["instruction"] == INSTRUCTION["ask"]["zh"]
        assert "say" not in n.envelope["payload"]
        _settle(rt, n)
        floor.t += 60.0
        assert cs.lecture.state == "paused" and cs.lecture_tick() is None
        assert cs.control("resume")["lecture"] == "playing"
        n = cs.lecture_tick()
        assert n.meta["beat"] == "resume" and n.envelope["payload"]["said"] == "叶绿体就在叶子的细胞里。"
        await host.shutdown()

    asyncio.run(run())


def test_stop_holds_the_walkthrough_and_not_the_work_behind_it(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _deck(tmp_path, ready=2, done=False, origin_turn="t1", harness=STOPPABLE)
        cs, ctl = rt.canvas_session, _Ctl(rt)
        cs.control("present", 1)
        n = _speaking(rt, cs.lecture_tick())

        # 「停」 while she is telling page 1, with page 3 still being made
        floor.user_speaks()
        ctl._harness_check_stop("t3", "停", "early_transcript")
        assert cs.lecture.state == "paused" and rt.stop_of("t3") is None
        assert host.get_task(rt.user_id, cid).status == "running" and not be.cancels     # the pages go on
        _settle(rt, n, completed=False, spoken="叶绿体就在叶子的细胞里。")               # what was heard still counts
        line = rt.reminder("zh", None, turn_id="t3", user_text="停")
        assert "已经按用户的口令暂停讲解。简单应一声，再告诉用户想接着听的时候说一声就行" in line     # told how, once
        floor.t += 120.0
        assert cs.lecture_tick() is None and cs.lecture.state == "paused"                # held, however quiet it is
        assert "讲解停在第 1 页" in rt.reminder("zh", None, turn_id="t4", user_text="今天天气怎么样")

        # 「继续」: on from the very point, with what was heard of it
        assert "已经按用户的口令继续讲解" in rt.reminder("zh", None, turn_id="t5", user_text="继续")
        n = _speaking(rt, cs.lecture_tick())
        assert n.meta["beat"] == "resume" and _at(n) == (1, 1) and n.envelope["payload"]["said"] == "叶绿体就在叶子的细胞里。"

        # held again, in words the page commands do not know: no second lesson in how to go on
        floor.user_speaks()
        line = rt.reminder("zh", None, turn_id="t6", user_text="别说了")
        assert cs.lecture.state == "paused" and "已经按用户的口令暂停讲解，简单应一声" in line and "说一声就行" not in line
        _settle(rt, n, completed=False, heard=False)

        # a question that begins with "wait" is a question: nothing is held by it
        cs.control("resume")
        assert cs.on_command("t7", "等一下，叶绿体是什么颜色的") is None and cs.lecture.active()

        # 「停」 once more while it is on hold is about the work itself: the harness's own stop applies
        cs.control("pause")
        ctl._harness_check_stop("t8", "停", "early_transcript")
        await until(lambda: host.get_task(rt.user_id, cid).status in ("stopping", "cancelled"))
        assert rt.stop_of("t8") is not None and be.cancels
        await host.shutdown()

    asyncio.run(run())


def test_a_page_is_told_only_when_finished_and_again_when_it_was_changed(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _deck(tmp_path, ready=2, done=False, lecture={"revision_wait_s": 5})
        cs, b = rt.canvas_session, host.canvas_board(rt.user_id, cid)
        d = be.cwd_of(be.prompts[0]["session"])

        # a page that is not finished is not told, and the view does not turn to it for that
        r = cs.control("present", 3)
        assert r["status"] == "not_ready" and cs.lecture.state == "idle" and not cs.drain_views()

        cs.control("present", 2)
        n = cs.lecture_tick()
        assert _at(n) == (2, 1)
        _settle(rt, n)
        floor.t += 5.0
        assert cs.lecture_tick() is None and cs.lecture.state == "waiting" and cs.lecture.active()   # page 3 is coming
        write(os.path.join(d, "page-3.html"), PAGE.format(title="暗反应", body="<p>…</p>"))
        await until(lambda: b.pages[2].ready)
        n = cs.lecture_tick()
        assert _at(n) == (3, 1) and "revised" not in n.envelope["payload"]

        # the user asks for a change while page 3 is being told: the walkthrough waits for what becomes of the page
        floor.user_speaks()
        host.submit_handoff(rt.user_id, "这页的标题大一点", task_id=cid)
        _settle(rt, n, completed=False, spoken="暗反应不需要光。")
        _answered(floor, 3.0)
        assert cs.lecture_tick() is None and cs.lecture.state == "waiting"
        write(os.path.join(d, "page-3.html"), PAGE.format(title="暗反应", body="<h1 style='font-size:3em'>…</h1>"))
        await until(lambda: b.pages[2].rev == 2)
        n = cs.lecture_tick()
        p = n.envelope["payload"]
        assert _at(n) == (3, 1) and p["revised"] is True and "said" not in p and n.meta["beat"] == "narrate"

        # a change that leaves this page as it was: after revision_wait_s, on from where it stopped
        floor.user_speaks()
        host.submit_handoff(rt.user_id, "第一页加一张图", task_id=cid)
        _settle(rt, n, completed=False, spoken="暗反应不需要光。")
        _answered(floor, 3.0)
        assert cs.lecture_tick() is None and cs.lecture.state == "waiting"
        floor.t += 6.0
        n = cs.lecture_tick()
        assert n.meta["beat"] == "resume" and _at(n) == (3, 1) and n.envelope["payload"]["said"] == "暗反应不需要光。"
        await host.shutdown()

        # no more work is coming and the next page never got finished: the walkthrough ends there
        rt, host, hub, be, floor, cid = await _deck(tmp_path / "end", ready=2, done=False)
        cs = rt.canvas_session
        cs.control("present", 2)
        n = cs.lecture_tick()
        be.finish(be.prompts[0]["session"], "done")
        await until(lambda: host.get_task(rt.user_id, cid).status == "completed")
        _settle(rt, n)
        floor.t += 5.0
        assert cs.lecture_tick() is None and cs.lecture.state == "playing"       # the result is said first
        _heard_all(rt)
        assert cs.lecture_tick() is None and cs.lecture.state == "done"
        await host.shutdown()

    asyncio.run(run())


def test_the_walkthrough_follows_the_user_and_yields_where_it_must(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _deck(tmp_path)
        cs, ctl = rt.canvas_session, _Ctl(rt)
        cs.control("present", 1)

        # a crisis holds it back; "do not disturb" does not (the user asked for this)
        floor.is_crisis = True
        assert cs.lecture_tick() is None
        floor.is_crisis, floor.is_suppressed = False, True
        n = cs.lecture_tick()
        assert _at(n) == (1, 1)
        floor.is_suppressed = False

        # settled through the controller's hook: played to its end -> the next point
        reply = SimpleNamespace(final_ack={"reason": "ended"}, status="completed", first_audio_sent_at=1.0,
                                rendered_samples=4800, playback_unknown=False, rendered_text=lambda: ("…", None))
        rt.notifications.mark_speaking(n.notification_id, "r1")
        ctl._harness_settle_note(reply, n.notification_id)
        assert n.state == "delivered" and cs.lecture.state == "playing"
        ctl._canvas_lecture()
        n = rt.next_ready()
        assert n.kind == "canvas_narration" and _at(n) == (1, 2)

        # the user turns the page themselves (by word here; a click on the page strip does the same): it follows
        floor.user_speaks()
        assert "已经按用户的口令翻到第 3 页" in rt.reminder("zh", None, turn_id="t4", user_text="翻到第三页")
        cut = SimpleNamespace(final_ack={"reason": "cancel"}, status="cancelled", first_audio_sent_at=1.0,
                              rendered_samples=2400, playback_unknown=False, rendered_text=lambda: ("光来自太阳。", None))
        rt.notifications.mark_speaking(n.notification_id, "r2")
        ctl._harness_settle_note(cut, n.notification_id)                 # the beat about page 1 no longer counts
        assert n.state == "undelivered" and cs.lecture.cur.index == 2 and cs.lecture.cur.tail == ""
        _answered(floor, 3.0)
        n = cs.lecture_tick()
        assert _at(n) == (3, 1) and "said" not in n.envelope["payload"]
        assert rt.on_canvas_state({"canvas_id": cid, "page": 1, "visible": True, "seq": 9, "interacted": True,
                                   "turned": True}) is not False
        assert cs.lecture.cur.index == 1

        # a beat taken out of the queue without being spoken is not lost: the same point again
        _answered(floor, 3.0)
        n = cs.lecture_tick()
        assert _at(n) == (2, 1)
        rt.notifications.drop(lambda x: x.kind == "canvas_narration", reason="test")
        _answered(floor, 3.0)
        n = cs.lecture_tick()
        assert n is not None and _at(n) == (2, 1)

        # between two points the floor is not idle: no small talk of her own goes in there
        _settle(rt, n)
        sched = SimpleNamespace(
            _closed=False, _disabled_reason=None, _effective_idle_s=lambda now: 999.0,
            cfg=SimpleNamespace(enabled=True, live_outreach=True, dnd=False, min_idle_s=0.0, norm_persona=lambda p: p),
            _ctl=SimpleNamespace(closed=False, cfg=None, clock=lambda: floor.t, persona_id="kujira", floor_free=lambda: True,
                                 harness=rt))
        assert ProactiveScheduler.can_proactive_now(sched) == (False, "canvas_walkthrough")

        # another user from here on: nothing of it stays, not even the beat that was waiting to be said
        floor.t += 2.0
        n = cs.lecture_tick()
        assert n in rt.notifications.pending()
        rt.set_user("someone-else")
        assert cs.lecture.state == "idle" and n.state == "undelivered" and n.reason == "user_switched"
        assert cs.lecture_tick() is None
        await host.shutdown()

        # closing the panel, or hiding the canvas, ends it (the next point would only open it again)
        rt, host, hub, be, floor, cid = await _deck(tmp_path / "close")
        cs = rt.canvas_session
        rt.on_canvas_state({"canvas_id": cid, "page": 0, "visible": True, "seq": 1})
        for end in (lambda: rt.on_canvas_action({"type": "canvas.action", "action": "close"}), lambda: cs.control("hide")):
            cs.control("present", 1)
            assert cs.lecture.active()
            end()
            assert cs.lecture.state == "idle" and cs.lecture_tick() is None
            rt.on_canvas_state({"canvas_id": cid, "page": 0, "visible": True, "seq": cs._seq + 1})
        await host.shutdown()

    asyncio.run(run())


def test_stop_and_something_else_holds_it_and_leaves_the_rest_to_be_done(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _deck(tmp_path, ready=2, done=False, origin_turn="t1", harness=STOPPABLE)
        cs, ctl = rt.canvas_session, _Ctl(rt)
        cs.control("present", 1)
        n = _speaking(rt, cs.lecture_tick())

        # 「停，翻到第二页」: held, the pages behind it go on, and the page is turned as asked
        floor.user_speaks()
        ctl._harness_check_stop("t3", "停，翻到第二页", "early_transcript")
        ctl._harness_check_stop("t3", "停，翻到第二页", "transcript")      # the same words again, as the controller does
        assert cs.lecture.state == "paused" and cs.lecture.cur.index == 1 and rt.stop_of("t3") is None
        assert host.get_task(rt.user_id, cid).status == "running" and not be.cancels
        line = rt.reminder("zh", None, turn_id="t3", user_text="停，翻到第二页")
        assert "已经按用户的口令翻到第 2 页" in line and "讲解停在第 2 页" in line
        assert "暂停讲解" not in line and "简单应一声，不要接着讲" not in line     # not "only acknowledge"
        _settle(rt, n, completed=False, spoken="叶绿体就在叶子的细胞里。")
        assert cs.lecture.cur.index == 1 and cs.lecture.cur.tail == ""      # the beat about page 1 no longer counts

        # 「停，把标题改成蓝色」: held; the reply is about the change, and may use the page tool in the same turn
        cs.control("resume")
        n = _speaking(rt, cs.lecture_tick())
        floor.user_speaks()
        ctl._harness_check_stop("t5", "停，把标题改成蓝色", "early_transcript")
        line = rt.reminder("zh", None, turn_id="t5", user_text="停，把标题改成蓝色")
        assert cs.lecture.state == "paused" and "讲解停在第 2 页" in line and "暂停讲解" not in line
        assert host.get_task(rt.user_id, cid).status == "running" and not be.cancels
        r = cs.tool_control("t5", "goto", 1)
        assert r["status"] == "ok" and "already_done" not in r and r["page"] == 1
        _settle(rt, n, completed=False, heard=False)

        # none of that was the one telling how to go on: the first plain 「停」 still brings it
        cs.control("resume")
        _answered(floor, 3.0)
        n = _speaking(rt, cs.lecture_tick())
        floor.user_speaks()
        assert "再告诉用户想接着听的时候说一声就行" in rt.reminder("zh", None, turn_id="t7", user_text="停")
        # what a spoken command did is not done twice by the tool, and only that
        assert cs.tool_control("t7", "pause") == {"status": "ok", "already_done": True,
                                                  "note": "this was already done at the user's word; do not repeat it"}
        assert "already_done" not in cs.tool_control("t7", "goto", 2)
        rt.reminder("zh", None, turn_id="t8", user_text="继续")
        assert cs.tool_control("t8", "present", 1)["already_done"] is True and cs.lecture.cur.index == 1
        await host.shutdown()

        # commands.enabled: false turns the page commands off, not the stop: the walkthrough is held, the work goes on
        rt, host, hub, be, floor, cid = await _deck(tmp_path / "off", ready=2, done=False, origin_turn="t1",
                                                    harness=STOPPABLE, canvas={"commands": {"enabled": False}})
        cs, ctl = rt.canvas_session, _Ctl(rt)
        cs.control("present", 1)
        n = _speaking(rt, cs.lecture_tick())
        floor.user_speaks()
        ctl._harness_check_stop("t3", "停", "early_transcript")
        assert cs.lecture.state == "paused" and rt.stop_of("t3") is None
        assert host.get_task(rt.user_id, cid).status == "running" and not be.cancels
        assert "已经按用户的口令暂停讲解" in rt.reminder("zh", None, turn_id="t3", user_text="停")
        cs.drain_views()
        assert cs.on_command("t4", "下一页") is None and not cs.drain_views() and cs.lecture.cur.index == 0
        await host.shutdown()

    asyncio.run(run())


def test_a_beat_about_a_page_the_cursor_left_changes_nothing_any_more(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _deck(tmp_path)
        cs = rt.canvas_session
        for completed in (False, True):
            cs.control("present", 1)
            n = _speaking(rt, cs.lecture_tick())                         # she is telling page 1
            seq = cs._seq + 1
            rt.on_canvas_state({"canvas_id": cid, "page": 2, "visible": True, "seq": seq, "interacted": True, "turned": True})
            cs.control("pause")                                          # the user clicks page 3, then holds it
            _settle(rt, n, completed=completed, spoken="叶绿体就在叶子的细胞里。")
            cur = cs.lecture.cur
            assert (cur.index, cur.beat, cur.tail, cs.lecture.state) == (2, 0, "", "paused"), completed
            cs.control("resume")
            n = cs.lecture_tick()
            assert _at(n) == (3, 1) and "said" not in n.envelope["payload"]      # page 3 from its top
            _settle(rt, n)

        # a beat that has not begun to play is taken back at once when the walkthrough ends or is held
        rt.on_canvas_state({"canvas_id": cid, "page": 0, "visible": True, "seq": cs._seq + 1})
        for end in (lambda: rt.on_canvas_action({"type": "canvas.action", "action": "close"}), lambda: cs.control("hide"),
                    lambda: cs.control("pause"), lambda: cs.control("goto", 2), lambda: cs.control("present", 3)):
            cs.control("present", 1)
            n = cs.lecture_tick()
            assert n in rt.notifications.pending()
            end()
            assert n.state == "undelivered" and n.reason == "superseded" and not rt.notifications.pending()
            assert cs._beat is None
            rt.on_canvas_state({"canvas_id": cid, "page": 0, "visible": True, "seq": cs._seq + 1})
        await host.shutdown()

    asyncio.run(run())


def test_asking_whether_to_go_on_is_only_for_a_beat_that_is_picked_up(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _deck(tmp_path, ready=3, done=False,
                                                    lecture={"auto_resume": False, "revision_wait_s": 5})
        cs, b = rt.canvas_session, host.canvas_board(rt.user_id, cid)
        d = be.cwd_of(be.prompts[0]["session"])

        # cut short, then the user turns to another page: that page is told, there is nothing to ask about
        cs.control("present", 1)
        n = _speaking(rt, cs.lecture_tick())
        floor.user_speaks()
        _settle(rt, n, completed=False, spoken="叶绿体就在叶子的细胞里。")           # the barge-in settles first
        assert "已经按用户的口令翻到第 3 页" in rt.reminder("zh", None, turn_id="t3", user_text="翻到第三页")
        _answered(floor, 3.0)
        n = _speaking(rt, cs.lecture_tick())
        assert n.meta["beat"] == "narrate" and _at(n) == (3, 1)

        # cut short by a change request, and the page comes back changed: told again from its top, not asked about
        floor.user_speaks()
        host.submit_handoff(rt.user_id, "这页的标题大一点", task_id=cid)
        _settle(rt, n, completed=False, spoken="暗反应不需要光。")
        _answered(floor, 3.0)
        assert cs.lecture_tick() is None and cs.lecture.state == "waiting"
        write(os.path.join(d, "page-3.html"), PAGE.format(title="暗反应", body="<h1 style='font-size:3em'>…</h1>"))
        await until(lambda: b.pages[2].rev == 2)
        n = _speaking(rt, cs.lecture_tick())
        assert n.meta["beat"] == "narrate" and n.envelope["payload"]["revised"] is True and _at(n) == (3, 1)

        # the question itself is cut before a sound: nobody was asked, so it is asked again, not left on hold
        floor.user_speaks()
        _settle(rt, n, completed=False, spoken="暗反应不需要光。")
        _answered(floor, 3.0)
        n = cs.lecture_tick()
        assert n.meta["beat"] == "ask"
        floor.user_speaks()
        _settle(rt, n, completed=False, heard=False)
        assert cs.lecture.state == "playing" and cs.lecture.cur.reminded is False
        _answered(floor, 1.0)
        assert cs.lecture_tick() is None
        floor.t += 2.0
        n = cs.lecture_tick()
        assert n.meta["beat"] == "ask"
        _settle(rt, n)
        assert cs.lecture.state == "paused" and cs.lecture.cur.reminded is True
        await host.shutdown()

    asyncio.run(run())


def test_points_that_became_fewer_than_were_told_end_the_page(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _deck(tmp_path)
        cs, b = rt.canvas_session, host.canvas_board(rt.user_id, cid)

        def shorten(page):
            """The agent rewrites the list with one point for ``page`` (the page itself, so its revision, stays)."""
            rev = page.rev
            b.sync_pages([{"file": p.file, "title": p.title, "notes": ["只剩这一条"] if p is page else p.notes}
                          for p in b.pages], floor.now())
            assert page.notes == ["只剩这一条"] and page.rev == rev

        cs.control("present", 1)
        _settle(rt, _speaking(rt, cs.lecture_tick()))
        assert (cs.lecture.cur.index, cs.lecture.cur.beat) == (0, 1) and len(b.pages[0].notes) == 2
        shorten(b.pages[0])
        floor.t += 2.0
        assert cs.lecture_tick() is None                      # nothing of page 1 is left to tell: on to page 2,
        assert (cs.lecture.cur.index, cs.lecture.cur.beat, cs.lecture.state) == (1, 0, "playing")
        floor.t += 2.0                                        # after the pause there is between two pages
        n = cs.lecture_tick()
        assert n is not None and _at(n) == (2, 1) and cs.lecture.state == "speaking"
        _settle(rt, _speaking(rt, n))

        # the same on the last page ends the walkthrough
        last = b.pages[-1]
        cs.control("goto", len(b.pages))
        for _ in range(len(last.notes) - 1):
            floor.t += 2.0
            _settle(rt, _speaking(rt, cs.lecture_tick()))
        assert cs.lecture.cur.index == last.index and cs.lecture.cur.beat == len(last.notes) - 1 >= 1
        shorten(last)
        floor.t += 2.0
        assert cs.lecture_tick() is None and cs.lecture.state == "done"
        await host.shutdown()

    asyncio.run(run())


def test_the_boards_go_out_before_a_view_of_them(tmp_path):
    class _ViewFirst(set):
        """A set that hands out the view first, whichever way it is asked (a plain set may, on any day)."""

        def pop(self):
            x = "canvas_view" if "canvas_view" in self else next(iter(self))
            self.discard(x)
            return x

        def __iter__(self):
            return iter(sorted(set.__iter__(self), key=lambda k: k != "canvas_view"))

    async def run():
        rt, host, hub, be, floor, cid = await _deck(tmp_path)
        ctl, sent = _Ctl(rt), []

        async def push(kind):
            sent.append(kind)

        ctl._harness_push = push
        # a page the walkthrough waited for is finished and told in one go: the board changed and the view moved
        ctl._harness_dirty = _ViewFirst({"canvas_view", "tasks", "canvas"})
        await ctl._harness_flush_dirty()
        assert sorted(sent) == ["canvas", "canvas_view", "tasks"] and sent.index("canvas") < sent.index("canvas_view")
        await host.shutdown()

    asyncio.run(run())


def test_the_next_page_is_the_one_after_this_page_wherever_this_page_is_by_then(tmp_path):
    async def run():
        # a page before this one is removed while its last point is being said: the next one is not skipped
        rt, host, hub, be, floor, cid = await _deck(tmp_path / "a")
        cs, b = rt.canvas_session, host.canvas_board(rt.user_id, cid)
        cs.control("present", 2)
        n = _speaking(rt, cs.lecture_tick())
        assert _at(n) == (2, 1) and len(b.pages[1].notes) == 1
        b.delete_page(0, floor.now())
        _settle(rt, n)
        assert cs.lecture.state == "playing" and cs.lecture.cur.page_id == b.pages[1].page_id
        floor.t += 2.0
        n = cs.lecture_tick()
        assert n is not None and n.envelope["payload"]["page_title"] == TITLES[2] and _at(n) == (2, 1)
        await host.shutdown()

        # a page is put in before this one: the page that was just told is not told again
        rt, host, hub, be, floor, cid = await _deck(tmp_path / "b")
        cs, b = rt.canvas_session, host.canvas_board(rt.user_id, cid)
        cs.control("present", 2)
        n = _speaking(rt, cs.lecture_tick())
        rows = [{"file": p.file, "title": p.title, "notes": p.notes} for p in b.pages]
        b.sync_pages([{"file": "page-0.html", "title": "前言"}] + rows, floor.now())
        assert [p.title for p in b.pages] == ["前言"] + TITLES
        _settle(rt, n)
        floor.t += 2.0
        n = cs.lecture_tick()
        assert n is not None and n.envelope["payload"]["page_title"] == TITLES[2] and _at(n) == (4, 1)
        await host.shutdown()

    asyncio.run(run())


def test_a_page_turned_to_is_known_by_what_page_it_is_not_by_its_place(tmp_path):
    async def run():
        # held on page 2; page 1 is removed; the user turns to what is now the second page (another page)
        rt, host, hub, be, floor, cid = await _deck(tmp_path / "a")
        cs, b = rt.canvas_session, host.canvas_board(rt.user_id, cid)
        lec = cs.lecture
        cs.control("present", 2)
        cs.control("pause")
        second, third = b.pages[1].page_id, b.pages[2].page_id
        b.delete_page(0, floor.now())
        assert lec.cur.page_id == second and lec.cur.index == 1 and b.pages[1].page_id == third
        assert lec.jump(b, 1) and lec.cur.page_id == third and lec.state == "paused"
        await host.shutdown()

        # held half-way through page 3; page 1 is removed; the user looks at page 3 where it is now: nothing of
        # what was told is forgotten
        rt, host, hub, be, floor, cid = await _deck(tmp_path / "b")
        cs, b = rt.canvas_session, host.canvas_board(rt.user_id, cid)
        lec = cs.lecture
        cs.control("present", 3)
        _settle(rt, _speaking(rt, cs.lecture_tick()))
        cs.control("pause")
        assert (lec.cur.index, lec.cur.beat) == (2, 1) and lec.page_no(b) == 3
        b.delete_page(0, floor.now())
        assert lec.cur.index == 2 and lec.page_no(b) == 2      # the reminder names the page where it is now
        assert "讲解停在第 2 页" in cs.reminder("zh", "t9")
        assert not lec.jump(b, 1) and (lec.cur.index, lec.cur.beat) == (1, 1) and lec.cur.page_id == b.pages[1].page_id
        assert not lec.jump(b, 7)                              # no such page
        await host.shutdown()

        # held on page 2; page 1 goes, then page 2 itself: it goes on with the page that took page 2's place
        rt, host, hub, be, floor, cid = await _deck(tmp_path / "c")
        cs, b = rt.canvas_session, host.canvas_board(rt.user_id, cid)
        lec = cs.lecture
        cs.control("present", 2)
        cs.control("pause")
        b.delete_page(0, floor.now())
        assert cs.lecture_tick() is None and lec.state == "paused" and lec.cur.index == 0
        b.delete_page(0, floor.now())
        cs.control("resume")
        floor.t += 2.0
        n = cs.lecture_tick()
        assert n is not None and n.envelope["payload"]["page_title"] == TITLES[2] and _at(n) == (1, 1)
        await host.shutdown()

    asyncio.run(run())


def test_the_words_of_a_turn_are_wanted_early_while_a_walkthrough_is_on(tmp_path):
    async def run():
        # commands off: a "stop" said while she tells the pages is still held before the reply is written
        rt, host, hub, be, floor, cid = await _deck(tmp_path / "a", canvas={"commands": {"enabled": False}})
        ctl = _Ctl(rt)
        assert not ctl._canvas_early_text()
        rt.canvas_session.control("present", 1)
        assert ctl._canvas_early_text()
        rt.canvas_session.control("hide")
        assert not rt.canvas_session.lecture.active() and not ctl._canvas_early_text()
        await host.shutdown()
        rt, host, hub, be, floor, cid = await _deck(tmp_path / "b")
        assert _Ctl(rt)._canvas_early_text()                   # commands on: always
        await host.shutdown()
        rt.canvas_on = False
        assert not _Ctl(rt)._canvas_early_text()
        # the one place that asks the brain for the early transcript goes by it
        src = open(os.path.join(os.path.dirname(__file__), "..", "src", "alicization", "core", "controller.py"),
                   encoding="utf-8").read()
        assert "patch_canvas = self._canvas_early_text()" in src

    asyncio.run(run())


def test_go_on_is_go_on_whenever_it_is_said(tmp_path):
    HEARD = "叶绿体就在叶子的细胞里。"

    async def cut_short(name):
        """She does not go on by herself; her first point was cut short by the user."""
        rt, host, hub, be, floor, cid = await _deck(tmp_path / name, lecture={"auto_resume": False})
        cs = rt.canvas_session
        cs.control("present", 1)
        n = cs.lecture_tick()
        floor.user_speaks()
        _settle(rt, n, completed=False, spoken=HEARD)
        assert cs.lecture.state == "playing" and cs.lecture.cur.cut
        return rt, host, cs, floor

    def picked_up(cs):
        n = cs.lecture_tick()
        assert n is not None and n.meta["beat"] == "resume" and n.envelope["payload"]["said"] == HEARD
        return n

    async def run():
        # said before she got to ask whether to go on: she does not ask any more
        rt, host, cs, floor = await cut_short("a")
        assert cs.control("resume") == {"status": "ok", "lecture": "playing"}
        _answered(floor, 3.0)
        n = picked_up(cs)
        # (that was for the one time: cut short again, she asks)
        floor.user_speaks()
        _settle(rt, n, completed=False, spoken="")
        _answered(floor, 3.0)
        assert cs.lecture_tick().meta["beat"] == "ask"
        await host.shutdown()

        # said while her question waits to be said: the question is taken back
        rt, host, cs, floor = await cut_short("b")
        _answered(floor, 3.0)
        ask = cs.lecture_tick()
        assert ask.meta["beat"] == "ask" and ask.state == "queued"
        assert cs.control("resume")["lecture"] == "playing"
        assert not [x for x in rt.notifications.pending() if x.notification_id == ask.notification_id]
        picked_up(cs)
        await host.shutdown()

        # said over her question: what becomes of the question no longer holds the walkthrough
        rt, host, cs, floor = await cut_short("c")
        _answered(floor, 3.0)
        ask = _speaking(rt, cs.lecture_tick())
        assert ask.meta["beat"] == "ask"
        floor.user_speaks()
        assert cs.control("resume")["lecture"] == "playing"
        _settle(rt, ask, completed=False)
        assert cs.lecture.state == "playing"
        _answered(floor, 3.0)
        picked_up(cs)
        await host.shutdown()

        # said over a point she was telling, and known before that reply was settled as cut short
        rt, host, hub, be, floor, cid = await _deck(tmp_path / "d", lecture={"auto_resume": False})
        cs = rt.canvas_session
        cs.control("present", 1)
        n = _speaking(rt, cs.lecture_tick())
        floor.user_speaks()
        assert cs.control("resume")["lecture"] == "speaking"
        _settle(rt, n, completed=False, spoken=HEARD)
        _answered(floor, 3.0)
        picked_up(cs)
        await host.shutdown()

    asyncio.run(run())


def test_the_note_for_a_turn_of_the_users_is_not_put_on_a_turn_she_begins(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _deck(tmp_path)
        cs = rt.canvas_session
        cs.control("present", 1)
        cs.lecture_tick()
        # the turn that says the point, and any other turn the system begins (a result, a word on progress): the
        # screen as it is, and nothing about answering the user and stopping there
        for line in (cs.reminder("zh"), rt.reminder("zh", None)):
            assert line and "第 1/3 页" in line and "讲到第" not in line and "不要自己往下讲" not in line
        # a turn of the user's: where the walkthrough stands, and that it is not for the reply to go on with
        line = cs.reminder("zh", "t1", "这个词是什么意思")
        assert "讲到第 1 页" in line and "不要自己往下讲" in line
        cs.control("pause")
        assert "讲解停在第 1 页" in cs.reminder("zh", "t2", "嗯") and "讲解停在" not in cs.reminder("zh")
        await host.shutdown()

    asyncio.run(run())


def test_what_the_browser_said_before_it_was_sent_elsewhere_moves_nothing(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _deck(tmp_path)
        cs, lec = rt.canvas_session, rt.canvas_session.lecture
        seqs = iter(range(100, 200))

        def said(page, **kw):
            return cs.on_state({"canvas_id": cid, "page": page, "visible": True, "seq": next(seqs), **kw})

        assert said(2, view=0) is True and cs.state["page"] == 2          # the browser was on page 3, sent nowhere yet
        cs.control("present", 1)                                          # the first view of the session
        # what it said before that view reached it ("none yet") is not where the user is, nor a page turn
        assert cs._view_seq == 1 and said(2, interacted=True, turned=True, view=0) is False
        assert lec.cur.index == 0 and cs.state["page"] == 0
        for _ in range(2):
            _settle(rt, _speaking(rt, cs.lecture_tick()))
        floor.t += 2.0
        cs.drain_views()
        n = cs.lecture_tick()                                 # on to page 2: the browser is sent there
        (view,) = cs.drain_views()
        assert _at(n) == (2, 1) and view["page"] == 1 and view["seq"] >= 2

        # a report made before that view reached the browser (the user had clicked on page 1, or turned to it):
        # it is about a screen that is gone by now; only that the user is there counts
        assert said(0, interacted=True, view=view["seq"] - 1) is False
        assert said(0, interacted=True, turned=True, view=view["seq"] - 1) is False
        assert lec.cur.index == 1 and cs._beat == n.notification_id and cs.state["page"] == 1
        # its next report, from where it was sent
        assert said(1, view=view["seq"]) is True and cs.state["page"] == 1
        # the user clicks on the page while the browser shows another one than is being told (it opened there by
        # itself): they are here, and they turned nothing
        assert said(0, interacted=True, view=view["seq"]) is True
        assert lec.cur.index == 1 and cs._beat == n.notification_id and cs.state["page"] == 0
        # a browser that says nothing of views is believed as it always was, and a click is still no page turn
        assert said(2, interacted=True) is True and lec.cur.index == 1 and cs.state["page"] == 2
        # the user turns the page themselves: the walkthrough goes there, the point queued for page 2 is taken back
        assert said(2, interacted=True, turned=True, view=view["seq"]) is True
        assert lec.cur.index == 2 and cs._beat is None and n.state != "queued"
        # another user from here on: views are counted anew, so a report is never held against views that were
        # counted for the user before and will not be sent to anybody
        cs.control("goto", 1)
        assert cs._view_seq > view["seq"]
        cs.reset()
        assert cs.on_state({"canvas_id": cid, "page": 0, "visible": True, "seq": 1, "view": 1}) is True
        await host.shutdown()

    asyncio.run(run())


def test_a_stop_the_reply_acted_on_before_its_words_were_known_is_the_walkthroughs(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _deck(tmp_path, ready=2, done=False, origin_turn="t1", harness=STOPPABLE)
        cs, ctl = rt.canvas_session, _Ctl(rt)
        cs.control("present", 1)
        _speaking(rt, cs.lecture_tick())
        floor.user_speaks()
        # the reply model heard the user and held the walkthrough through the tool; the words come afterwards
        assert cs.tool_control("t3", "pause")["status"] == "ok" and cs.lecture.state == "paused"
        ctl._harness_check_stop("t3", "停", "transcript")
        assert rt.stop_of("t3") is None and cs.lecture.state == "paused"
        assert host.get_task(rt.user_id, cid).status == "running" and not be.cancels     # the pages go on
        ctl._harness_check_stop("t3", "停", "transcript")                                 # (asked twice, as it is)
        assert rt.stop_of("t3") is None and not be.cancels
        # the same when what the reply did ended the walkthrough altogether (it put the canvas away)
        cs.control("resume")
        assert cs.lecture.active() and cs.tool_control("t4", "hide")["status"] == "ok" and not cs.lecture.active()
        ctl._harness_check_stop("t4", "停，把它关掉", "transcript")
        assert rt.stop_of("t4") is None and not be.cancels
        # a tool call of a turn in which no walkthrough was on takes no stop: those words mean the work itself
        cs.control("show")
        assert cs.tool_control("t5", "next")["status"] == "ok"
        ctl._harness_check_stop("t5", "停", "transcript")
        await until(lambda: host.get_task(rt.user_id, cid).status in ("stopping", "cancelled"))
        assert rt.stop_of("t5") is not None and be.cancels
        await host.shutdown()

    asyncio.run(run())


CANCELLABLE = {"stale_results": {"stop_phrases": True, "stop_agent": "all", "cancel_phrases": True}}


def test_a_page_command_in_words_that_also_take_a_request_back_cancels_nothing(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _deck(tmp_path, ready=2, done=False, origin_turn="t1", harness=CANCELLABLE)
        cs, ctl = rt.canvas_session, _Ctl(rt)
        search = rt.ledger.create("web_search", "叶绿体", status="running", origin_turn="t2")   # asked a turn ago
        rt.on_canvas_state({"canvas_id": cid, "page": 1, "visible": True, "seq": 1})
        # 「このページいらない」: to the canvas, "remove this page"; to the harness, the words of someone who takes
        # their request back. With the canvas on screen it is the page that is meant
        ctl._harness_check_stop("t3", "このページいらない", "transcript")
        assert rt.stop_of("t3") is None and not be.cancels
        assert cs.on_command("t3", "このページいらない")["action"] == "delete"
        verdicts = rt.on_user_turn_settled(turn_id="t3", text="このページいらない", launched=[], spoke=True)
        await asyncio.sleep(0.05)
        task = host.get_task(rt.user_id, cid)
        assert verdicts == {search: "keep"} and not rt.ledger.get(search).meta.get("dismissed")
        assert task.status == "running" and not be.cancels and not task.meta.get("stop_requested")
        await host.shutdown()

    asyncio.run(run())


def test_a_stop_of_the_walkthrough_in_words_that_also_take_a_request_back_cancels_nothing(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _deck(tmp_path, ready=2, done=False, origin_turn="t1", harness=CANCELLABLE)
        cs, ctl = rt.canvas_session, _Ctl(rt)
        search = rt.ledger.create("web_search", "叶绿体", status="running", origin_turn="t2")
        cs.control("present", 1)
        _speaking(rt, cs.lecture_tick())
        floor.user_speaks()
        ctl._harness_check_stop("t3", "もういい", "transcript")
        assert cs.lecture.state == "paused" and rt.stop_of("t3") is None and not be.cancels
        verdicts = rt.on_user_turn_settled(turn_id="t3", text="もういい", launched=[], spoke=True)
        await asyncio.sleep(0.05)
        assert verdicts == {search: "keep"} and not rt.ledger.get(search).meta.get("dismissed")
        assert host.get_task(rt.user_id, cid).status == "running" and not be.cancels
        await host.shutdown()

    asyncio.run(run())


def test_the_same_words_with_no_canvas_to_mean_are_about_the_work_as_ever(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _deck(tmp_path, ready=2, done=False, origin_turn="t1", harness=CANCELLABLE)
        ctl = _Ctl(rt)
        search = rt.ledger.create("web_search", "叶绿体", status="running", origin_turn="t2")
        # nothing of the canvas is on screen and no walkthrough is on: a request taken back is a request taken back
        ctl._harness_check_stop("t3", "このページいらない", "transcript")
        assert rt.stop_of("t3") is not None
        await until(lambda: host.get_task(rt.user_id, cid).status in ("stopping", "cancelled"))
        rt2, host2, hub2, be2, floor2, cid2 = await _deck(tmp_path / "b", ready=2, done=False, origin_turn="t1",
                                                          harness={"stale_results": {"cancel_phrases": True}})
        search = rt2.ledger.create("web_search", "叶绿体", status="running", origin_turn="t2")
        assert rt2.on_user_turn_settled(turn_id="t3", text="もういい", launched=[], spoke=True) == {search: "cancel"}
        await host.shutdown()
        await host2.shutdown()

    asyncio.run(run())


def test_a_point_still_being_said_when_she_was_held_and_told_to_go_on_is_settled_all_the_same(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _deck(tmp_path)
        cs = rt.canvas_session
        cs.control("present", 1)
        n = _speaking(rt, cs.lecture_tick())                             # page 1, point 1 is being said
        assert _at(n) == (1, 1)
        # held and told to go on before the reply that carries the point is over
        cs.control("pause")
        assert cs.control("resume")["status"] == "ok"
        floor.t += 5.0
        assert cs.lecture_tick() is None and cs._beat == n.notification_id      # nothing new while it is out
        _settle(rt, n, completed=True)                                   # ... and it was said to its end
        floor.t += 5.0
        n2 = cs.lecture_tick()
        assert _at(n2) == (1, 2), "the point that was said is not said again"

        # the same with a point that was cut short: where it got to is kept
        _speaking(rt, n2)
        cs.control("pause")
        cs.control("resume")
        assert cs.lecture_tick() is None
        _settle(rt, n2, completed=False, spoken="叶绿体就在叶子的细胞里。")
        _answered(floor, 10.0)
        n3 = cs.lecture_tick()
        assert n3.meta["beat"] == "resume" and _at(n3) == (1, 2)
        assert n3.envelope["payload"]["said"] == "叶绿体就在叶子的细胞里。"
        await host.shutdown()

    asyncio.run(run())


def test_naming_the_user_sends_their_boards_also_when_the_server_took_the_session_for_them_already(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _deck(tmp_path)
        ctl, changed = _Ctl(rt), []
        rt.add_listener(changed.append)
        assert not getattr(ctl, "_canvas_whose", False)
        assert ctl.on_session_user(rt.user_id)["status"] == "unchanged"     # (a new id would send them anyway)
        assert ctl._canvas_whose and changed == ["canvas"]
        ctl.on_session_user(rt.user_id)
        assert changed == ["canvas"]                                        # said once: nothing is sent again for it
        await host.shutdown()

    asyncio.run(run())


def test_after_stop_reply_no_point_is_queued_and_none_is_left_waiting_to_be_said(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _deck(tmp_path)
        cs, q = rt.canvas_session, rt.notifications
        cs.control("present", 1)
        n = cs.lecture_tick()                                            # the first point is queued, not begun
        assert n.state == "queued" and cs.lecture.state == "speaking"
        cs.drain_views()
        # the user presses "stop the reply": until they begin a new turn the controller lets nothing speak that
        # was not asked for. The point is taken back (it would be said the moment that ends), nothing new is
        # queued, and the page is not turned for a point that is not said
        floor.halted = True
        for _ in range(4):
            assert cs.lecture_tick() is None
            floor.t += 1.0
        assert not q.pending() and cs._beat is None and not cs.drain_views()
        assert cs.lecture.state == "playing" and cs.lecture.cur.cut and cs.lecture.cur.beat == 0
        # they speak again and are answered: only once it has been quiet for a while does she take it up
        floor.halted = False
        floor.user_speaks()
        _answered(floor, 0.5)
        assert cs.lecture_tick() is None
        _answered(floor, 10.0)
        assert _at(cs.lecture_tick()) == (1, 1)
        await host.shutdown()

    asyncio.run(run())


def test_the_floor_is_not_free_for_the_canvas_while_the_stop_button_holds(tmp_path):
    from alicization.core.canvas_hooks import FloorView
    held = {"on": True}
    ctl = SimpleNamespace(clock=lambda: 5.0, floor_free=lambda: True,
                          _stop_blocks=lambda turn_id, injected=False: held["on"] and injected)
    floor = FloorView(ctl)
    assert floor.stopped() and not floor.free()
    held["on"] = False
    assert not floor.stopped() and floor.free()
    plain = FloorView(SimpleNamespace(clock=lambda: 5.0, floor_free=lambda: True))    # a controller without it
    assert not plain.stopped() and plain.free()


def test_a_point_lost_to_a_fault_is_not_said_again_at_every_look(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _deck(tmp_path)
        cs, ctl = rt.canvas_session, _Ctl(rt)
        cs.control("present", 1)
        n = _speaking(rt, cs.lecture_tick())
        cs.drain_views()
        # the reply that carried the point failed (the reply model, the voice): nothing was heard, and the user
        # said nothing. The controller's settle tells the canvas so
        broken = SimpleNamespace(final_ack={"reason": "error"}, status="failed", first_audio_sent_at=None,
                                 rendered_samples=0, playback_unknown=False, rendered_text=lambda: ("", None))
        ctl._canvas_settle_note(broken, n)
        assert n.state == "undelivered" and cs._beat is None
        looks = []
        for _ in range(8):                                               # quiet all the while, and still no retry
            floor.t += 0.5
            looks.append(cs.lecture_tick())
        assert looks == [None] * 8 and not cs.drain_views()
        floor.t += 2.0
        n2 = cs.lecture_tick()                                           # ... until a little later: the same point
        assert n2 is not None and _at(n2) == (1, 1)
        # said and heard: what follows is not held back by the fault before it
        _settle(rt, n2, completed=True)
        floor.t += 0.2
        assert _at(cs.lecture_tick()) == (1, 2)
        await host.shutdown()

    asyncio.run(run())


def test_a_point_lost_to_a_fault_is_said_again_and_not_asked_about(tmp_path):
    async def run():
        # she does not go on by herself after the user cut her short: she asks. A fault is not the user
        rt, host, hub, be, floor, cid = await _deck(tmp_path, lecture={"auto_resume": False})
        cs, q = rt.canvas_session, rt.notifications
        cs.control("present", 1)
        n = _speaking(rt, cs.lecture_tick())
        q.mark_undelivered(n.notification_id, "cancelled_before_audio")
        cs.lecture_settled(n, completed=False, heard=False, spoken="", faulty=True)
        assert not cs.lecture.cur.cut
        floor.t += 6.0
        n2 = cs.lecture_tick()
        assert n2.meta["beat"] == "narrate" and _at(n2) == (1, 1)
        # cut short by the user, it is a question, as before
        _speaking(rt, n2)
        floor.user_speaks()
        _settle(rt, n2, completed=False, spoken="光来自太阳。")
        _answered(floor, 10.0)
        assert cs.lecture_tick().meta["beat"] == "ask"
        await host.shutdown()

    asyncio.run(run())


def test_a_progress_line_that_still_waits_does_not_stand_before_the_walkthrough(tmp_path):
    from alicization.harness.canvas.announcer import KIND
    from alicization.harness.notifications import make_envelope

    async def run():
        rt, host, hub, be, floor, cid = await _deck(tmp_path, ready=2, done=False)
        cs, q = rt.canvas_session, rt.notifications
        # a word about progress was queued and never got to play (the floor was taken, a reply was stopped)
        old = q.push(make_envelope(KIND, cid, "running", {"task": "Deck", "done": 1, "total": 3, "new": []}),
                     canvas_id=cid, milestone_ids=[], stall=False)
        assert q.pending() and old.state == "queued"
        # the walkthrough begins: the page strip shows what gets done, and that line is old news
        cs.control("present", 1)
        assert cs.progress_tick() is None and not q.pending()
        n = cs.lecture_tick()
        assert n is not None and n.kind != KIND and _at(n) == (1, 1)
        await host.shutdown()

    asyncio.run(run())


def test_a_walkthrough_asked_for_does_not_wait_out_a_fault_from_before(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _deck(tmp_path)
        cs, q = rt.canvas_session, rt.notifications

        def lost(n):
            q.mark_speaking(n.notification_id, "r1")
            q.mark_undelivered(n.notification_id, "cancelled_before_audio")
            cs.lecture_settled(n, completed=False, heard=False, spoken="", faulty=True)

        cs.control("present", 1)
        lost(cs.lecture_tick())
        floor.t += 0.5
        assert cs.lecture_tick() is None                     # the fault is waited out ...
        # ... until she is asked to tell the pages: that is the user asking, and nothing to wait for
        assert cs.control("present", 1)["status"] == "ok"
        floor.t += 0.5
        n = cs.lecture_tick()
        assert n is not None and _at(n) == (1, 1)
        lost(n)
        cs.control("pause")
        assert cs.control("resume")["status"] == "ok"       # "go on" is the user asking as well
        floor.t += 0.5
        n = cs.lecture_tick()
        assert n is not None and _at(n) == (1, 1)
        await host.shutdown()

    asyncio.run(run())


def test_a_change_that_went_away_leaves_no_wait_behind_for_the_next_one(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _deck(tmp_path, ready=2, done=False, lecture={"revision_wait_s": 5})
        cs, b = rt.canvas_session, host.canvas_board(rt.user_id, cid)
        cs.control("present", 1)
        n = cs.lecture_tick()
        assert _at(n) == (1, 1)
        # a change is asked for while the page is told: what becomes of the page is waited for ...
        floor.user_speaks()
        first = b.add_steer("标题大一点", floor.t)
        _settle(rt, n, completed=False, spoken="叶绿体在细胞里。")
        _answered(floor, 3.0)
        assert cs.lecture_tick() is None and cs.lecture.state == "waiting"
        # ... and the change is taken back (a stop said right after it): on from where she stopped
        b.take_back_steers([first.seq], floor.t)
        floor.t += 1.0
        n = cs.lecture_tick()
        assert n is not None and _at(n) == (1, 1) and n.meta["beat"] == "resume"
        # much later another change is asked for on the same page: it is waited for as long as any
        floor.t += 30.0
        floor.user_speaks()
        b.add_steer("换成深色背景", floor.t)
        _settle(rt, n, completed=False, spoken="叶绿体在细胞里。")
        _answered(floor, 3.0)
        assert cs.lecture_tick() is None and cs.lecture.state == "waiting"
        floor.t += 6.0
        assert cs.lecture_tick() is not None                     # nothing came of it in that time: on she goes
        await host.shutdown()

    asyncio.run(run())


def test_a_stop_whose_words_come_late_holds_nothing_that_a_later_turn_began(tmp_path):
    async def run():
        for name, again in (("resume", ("resume", None)), ("present", ("present", 2))):
            rt, host, hub, be, floor, cid = await _deck(tmp_path / name, ready=2, done=False, origin_turn="t1",
                                                        harness=STOPPABLE)
            cs, ctl = rt.canvas_session, _Ctl(rt)
            cs.control("present", 1)
            _speaking(rt, cs.lecture_tick())
            floor.user_speaks()
            # the reply heard "stop" and held the walkthrough through the tool; the words of that turn are late
            assert cs.tool_control("t3", "pause")["status"] == "ok" and cs.lecture.state == "paused"
            # the next turn has her go on (or begin anew) before they arrive
            assert cs.tool_control("t4", *again)["status"] == "ok" and cs.lecture.state != "paused", name
            ctl._harness_check_stop("t3", "停", "transcript")
            # they are that turn's stop, and the walkthrough's: nothing is held anew, and the pages go on
            assert cs.lecture.active() and cs.lecture.state != "paused", name
            assert rt.stop_of("t3") is None and not be.cancels, name
            await host.shutdown()

    asyncio.run(run())


def test_a_point_that_waits_unsaid_is_taken_back_when_the_user_speaks_or_a_crisis_begins(tmp_path):
    async def run():
        rt, host, hub, be, floor, cid = await _deck(tmp_path)
        cs, q = rt.canvas_session, rt.notifications
        cs.control("present", 1)
        n = cs.lecture_tick()                                            # the first point is queued, not begun
        assert n.state == "queued"
        cs.drain_views()
        # the reply that was to carry it never began, and the user speaks. Left in the queue it would be said as
        # it is the moment the floor is free again, whatever has become of the page and however short the quiet
        floor.user_speaks()
        assert cs.lecture_tick() is None
        assert not q.pending() and cs._beat is None and cs.lecture.state == "playing" and cs.lecture.cur.cut
        _answered(floor, 0.5)
        assert cs.lecture_tick() is None                                 # (not right after the answer)
        _answered(floor, 10.0)
        n = cs.lecture_tick()
        assert _at(n) == (1, 1) and n.state == "queued"
        # a crisis begins while it waits: nothing of the walkthrough is said into that
        floor.is_crisis = True
        assert cs.lecture_tick() is None and not q.pending() and cs._beat is None
        floor.is_crisis = False
        _answered(floor, 10.0)
        n = cs.lecture_tick()
        assert _at(n) == (1, 1)
        # one she has begun to say is hers to finish or to be cut off in: that is settled by what was heard of it
        q.mark_speaking(n.notification_id, "r1")
        floor.user_speaks()
        assert cs.lecture_tick() is None and cs._beat == n.notification_id and n.state == "speaking"
        await host.shutdown()

    asyncio.run(run())
