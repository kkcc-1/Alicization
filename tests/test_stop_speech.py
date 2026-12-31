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


def test_a_stop_that_ended_work_is_told_with_the_next_reply_whichever_turn_found_it():
    from types import SimpleNamespace as NS

    from alicization.core.harness_hooks import STOPPED_NOTE, HarnessHooks

    class C(HarnessHooks):
        def __init__(self):
            self.harness = NS(ledger=NS(get=lambda tid: NS(title=f"task {tid}")), agent_host=None, user_id="u")

    c = C()
    c._harness_stop_notes = {"t4": ["a1"], "t6": ["a2", "a1"]}     # (t4's stop was found after its reply was over)
    r = NS(turn_id="t6", clauses=["x", "y"], extra_items=[])
    c._harness_note_stopped(r)
    (at, item), = r.extra_items
    assert at == 2 and item.role == "notification" and STOPPED_NOTE in item.data["envelope"]
    assert "a1" in item.data["envelope"] and "a2" in item.data["envelope"] and c._harness_stop_notes == {}
    c._harness_note_stopped(r)                                     # told once
    assert len(r.extra_items) == 1
