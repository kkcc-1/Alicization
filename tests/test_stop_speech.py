"""A stop that names the talking (turn/stop_intent.py): the voice is to stop, not the work in the background."""

import pytest

from alicization.turn.stop_intent import detect_stop


@pytest.mark.parametrize("text", ["停停停！别说了，别说了。", "别说了", "别讲了别讲了", "闭嘴", "不想听了", "黙って",
                                  "言わなくていい", "stop talking", "be quiet"])
def test_a_stop_said_to_the_voice(text):
    it = detect_stop(text)
    assert it is not None and it.kind == "bare" and it.speech and it.to_dict()["speech"] is True


@pytest.mark.parametrize("text", ["停。", "停停停", "别查了", "停，别查了", "算了", "不用查了", "ストップ", "調べなくていい",
                                  "stop", "never mind", "取消"])
def test_a_stop_said_to_the_work(text):
    it = detect_stop(text)
    assert it is not None and it.kind == "bare" and not it.speech and "speech" not in it.to_dict()


@pytest.mark.parametrize("text", ["别说了，取消任务", "别说了，别查了", "闭嘴，算了", "stop talking, cancel it",
                                  "黙って、もういい", "别讲了，不用了"])
def test_a_stop_said_to_the_voice_and_to_the_work_is_not_for_the_voice_alone(text):
    it = detect_stop(text)
    assert it is not None and not it.speech


def test_a_redirect_keeps_what_follows():
    it = detect_stop("别说了，给我讲讲黄仁勋")
    assert (it.kind, it.rest, it.speech) == ("redirect", "给我讲讲黄仁勋", True)


# ---- what such a stop does to the work in the background (harness/runtime.py) ---------------------------------

import asyncio  # noqa: E402

from canvas_fakes import canvas_stack, make_canvas  # noqa: E402

TITLES = ["一", "二", "三"]


def test_a_stop_said_to_the_voice_leaves_the_pages_being_made_alone(tmp_path):
    previous = {"stale_results": {"stop_phrases": True, "stop_agent": "previous_turn"}}

    async def run():
        rt, host, hub, be, _ = canvas_stack(tmp_path, harness=previous)
        cid = await make_canvas(rt, host, be, TITLES, ready=0, origin_turn="t5")
        host.submit_handoff(rt.user_id, "换成深色背景", task_id=cid, origin_turn="t5", origin_session=rt.session_id)
        board = host.canvas_board(rt.user_id, cid)
        r = rt.on_user_stop(turn_id="t6", text="停停停！别说了，别说了。", prev_turn="t5")
        # the task of the turn before goes on, and so does the change that turn asked for
        assert r["speech_only"] is True and r["tasks"] == []
        assert {"task_id": cid, "kind": "agent", "reason": "speech_only"} in r["kept"]
        assert host.get_task(rt.user_id, cid).status == "running" and not host.get_task(rt.user_id, cid).meta.get("dismissed")
        assert [s.state for s in board.steers] != ["dropped"]
        await host.shutdown()

        # the same moment, with a stop that names no talking: the task of the turn before is stopped
        rt, host, hub, be, _ = canvas_stack(tmp_path / "plain", harness=previous)
        cid = await make_canvas(rt, host, be, TITLES, ready=0, origin_turn="t5")
        r = rt.on_user_stop(turn_id="t6", text="停，不用做了。", prev_turn="t5")
        assert "speech_only" not in r and [t["task_id"] for t in r["tasks"]] == [cid]
        await host.shutdown()
    asyncio.run(run())


def test_what_a_stop_ended_is_written_right_after_the_words_of_the_stop():
    from types import SimpleNamespace as NS

    from alicization.core.harness_hooks import STOPPED_KIND, STOPPED_NOTE, HarnessHooks
    from alicization.core.session import HistoryItem, Session

    class C(HarnessHooks):
        def __init__(self, session):
            self.harness = NS(ledger=NS(get=lambda tid: NS(title=f"task {tid}")), agent_host=None, user_id="u")
            self.session = session

    def session(*items):
        s = Session.__new__(Session)
        s.history, s.history_revision, s.on_commit = list(items), 7, None
        return s

    def user(turn, text):
        return HistoryItem("user", text, turn, status="done")

    def roles(s):
        return [(h.role, h.turn_id) for h in s.history]

    # recognised before the reply (the ordinary case): the note follows the user's words, and the reply and its
    # calls are committed after it
    s = session(HistoryItem("assistant", "好的，我来做。", "t3"), user("t4", "停，帮我查一下明天的天气"))
    c = C(s)
    c._harness_tell_stopped("t4", ["a1", "a2"])
    assert roles(s) == [("assistant", "t3"), ("user", "t4"), ("notification", "t4")]
    note = s.history[-1]
    assert note.revision == 7 and s.history_revision == 8
    assert STOPPED_KIND in note.data["envelope"] and STOPPED_NOTE in note.data["envelope"] and "a2" in note.data["envelope"]

    # recognised late (the transcript came in after the reply, and the user has spoken again): the same place,
    # not between the next turn's words and the reply to them
    s = session(user("t4", "停"), HistoryItem("assistant", "好。", "t4"), user("t5", "帮我查一下明天的天气"))
    C(s)._harness_tell_stopped("t4", ["a1"])
    assert roles(s) == [("user", "t4"), ("notification", "t4"), ("assistant", "t4"), ("user", "t5")]

    # the reply to the stop's own turn reads a history without that turn's words (its request carries them), and
    # without the note that came with them: the words said before are still the last thing nobody answered
    from alicization.harness.reason.solver import split_unanswered
    real = Session()
    real.history = [HistoryItem("assistant", "好的，我来做。", "t3"), user("t4", "帮我查一下"), user("t5", "停，明天的天气")]
    c = C(real)
    c._harness_tell_stopped("t5", ["a1"])
    own = real.items_for_model(exclude_turn="t5")
    assert [x["type"] for x in own] == ["user"] and split_unanswered(own)[1] == "帮我查一下"
    later = real.items_for_model(exclude_turn="t6")
    assert [x["type"] for x in later] == ["user", "user", "notification"] and STOPPED_KIND in later[-1]["envelope"]

    # nothing was stopped: nothing is written; a turn whose words are not in the history: at the end
    s = session(user("t4", "停"))
    C(s)._harness_tell_stopped("t4", [])
    assert roles(s) == [("user", "t4")]
    C(s)._harness_tell_stopped("t9", ["a1"])
    assert roles(s) == [("user", "t4"), ("notification", "t9")]


def test_the_note_of_a_stop_does_not_hide_that_her_reply_before_it_was_cut():
    from types import SimpleNamespace as NS

    from alicization.core.controller import DuplexController as Controller
    from alicization.core.harness_hooks import STOPPED_KIND
    from alicization.core.session import HistoryItem

    cut = HistoryItem("assistant", "这五张地图我这就", "t3", status="interrupted")
    note = HistoryItem("notification", "", "t4", data={"envelope": '{"kind": "%s"}' % STOPPED_KIND})
    other = HistoryItem("notification", "", "t4", data={"envelope": '{"kind": "task_result"}'})
    me = HistoryItem("user", "算了算了，取消吧。", "t4", status="done")
    c = NS(session=NS(history=[cut, me, note]))
    assert Controller._cut_switch_pending(c, "t4") == ""          # (only this turn's words follow the cut reply)
    c = NS(session=NS(history=[cut, me, other]))
    assert Controller._cut_switch_pending(c, "t4") is None        # any other note: as before


@pytest.mark.parametrize("text", ["别说了，停止任务", "stop talking, stop the search", "别说了，停止搜索"])
def test_a_stopping_whose_object_is_the_work_is_not_for_the_voice_alone(text):
    it = detect_stop(text)
    assert it is not None and it.kind == "bare" and not it.speech


@pytest.mark.parametrize("text", ["别说了，停", "停停停，别说了", "别说话了", "stop talking, stop it", "闭嘴吧"])
def test_a_stop_that_names_only_the_talking_stays_one_for_the_voice(text):
    it = detect_stop(text)
    assert it is not None and it.speech
