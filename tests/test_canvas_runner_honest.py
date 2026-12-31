"""What the page builder says about its own work: a rewrite that changed nothing is not reported as written, a page
list that cannot be read is asked for once more, and a failure reads as a sentence, not as an exception."""

import asyncio
import os

import httpx

from alicization.harness.canvas.runner import read_manifest
from test_canvas_runner import Endpoint, _events, _files, _runner, _turn

CHANGE_2 = lambda deck: {**deck, "pages": [{**p, "change": p["file"] == "page-2.html"} for p in deck["pages"]]}  # noqa: E731


def test_a_rewrite_that_gives_the_same_page_is_asked_for_anew_and_then_said_to_have_changed_nothing(tmp_path):
    async def run():
        ep = Endpoint(titles=["封面", "故事的开端"])
        be = _runner(ep, concurrency=1)
        sess = await be.create_session(str(tmp_path))
        await _turn(be, sess, "两页")
        before = open(tmp_path / "page-2.html", "rb").read()
        ep.replan, ep.calls = CHANGE_2, []

        _, evs = await _turn(be, sess, "[Canvas] What the user asked: 第二页什么内容都没有，补一下")
        # the page comes back as it was: asked for once more, this time from its notes and without being shown
        assert ep.kinds() == ["replan", "page-2", "page-2"]
        first, again = [b["messages"][1]["content"] for k, b in ep.calls if k == "page-2"]
        assert "The page as it is now" in first and "The page as it is now" not in again
        assert "Write the whole page again" in again and "第二页什么内容都没有" in again
        # the same once more: nothing is written, nothing is reported as written
        done = evs[-1]
        assert done.type == "turn_complete" and "一模一样" in done.summary and "写好" not in done.summary
        assert not [e for e in evs if e.type == "activity" and e.kind == "tool"]
        assert open(tmp_path / "page-2.html", "rb").read() == before

        # a second attempt that does differ is the page, and is reported as one
        real = ep._say
        ep._say = lambda c: real(c.replace("v1", "anew") if isinstance(c, str) and ep.kinds().count("page-2") == 2 else c)
        ep.calls = []
        _, evs = await _turn(be, sess, "[Canvas] What the user asked: 还是看不到字")
        assert ep.kinds() == ["replan", "page-2", "page-2"]
        assert "写好 1 页" in evs[-1].summary and "一模一样" not in evs[-1].summary
        assert b"anew" in open(tmp_path / "page-2.html", "rb").read()
        assert [p["title"] for p in read_manifest(str(tmp_path))["pages"]] == ["封面", "故事的开端"]
        await be.close()
    asyncio.run(run())


def test_a_page_list_that_cannot_be_read_is_asked_for_once_more(tmp_path):
    async def run():
        ep = Endpoint(titles=["一", "二", "三"])
        be = _runner(ep, concurrency=1)
        sess = await be.create_session(str(tmp_path))
        await _turn(be, sess, "三页")
        real, broken = ep._say, {"left": 1}

        def say(content):
            if not isinstance(content, str) and broken["left"]:
                broken["left"] -= 1                                   # (a quote left open in a long list)
                return httpx.Response(200, json={"choices": [{"message": {"content": '{"pages": [{"title": "一'},
                                                               "finish_reason": "stop"}]})
            return real(content)
        ep._say = say
        ep.replan = lambda deck: {**deck, "pages": deck["pages"] + [{"title": "四", "notes": ["甲", "乙"]}]}
        ep.calls = []
        _, evs = await _turn(be, sess, "[Canvas] What the user asked: 再加一页")
        assert ep.kinds() == ["replan", "replan", "page-4"] and evs[-1].type == "turn_complete"
        assert _files(tmp_path) == ["manifest.json"] + [f"page-{i}.html" for i in range(1, 5)]

        # twice in a row: the turn fails, and what the user reads is a sentence in their language
        broken["left"], ep.calls = 2, []
        _, evs = await _turn(be, sess, "[Canvas] What the user asked: 再加一页")
        assert ep.kinds() == ["replan", "replan"]
        assert evs[-1].type == "turn_error" and evs[-1].error == "这次没做成（内部出错），再说一遍可以重做。"
        assert "JSONDecodeError" in evs[-1].detail and "JSONDecodeError" not in evs[-1].error
        assert not os.path.exists(tmp_path / "page-5.html")
        await be.close()
    asyncio.run(run())


def test_a_change_is_answered_with_what_changes_and_not_with_the_whole_deck(tmp_path):
    async def run():
        ep = Endpoint(titles=["封面", "开端", "七国"])
        be = _runner(ep, concurrency=1)
        sess = await be.create_session(str(tmp_path))
        await _turn(be, sess, "三页")
        pages = lambda: [(p["file"], p["title"]) for p in read_manifest(str(tmp_path))["pages"]]  # noqa: E731

        # "the next page": one page is added at the end, and no other page is asked for again
        ep.replan, ep.calls = (lambda deck: {"add": [{"title": "旅行者", "notes": ["空", "荧"]}]}), []
        _, evs = await _turn(be, sess, "[Canvas] What the user asked: 做第四页")
        assert ep.kinds() == ["replan", "page-4"] and "写好 1 页：旅行者" in evs[-1].summary
        assert "do not ask" in ep.calls[0][1]["messages"][0]["content"]
        assert pages()[-1] == ("page-4.html", "旅行者")

        # "two more points on page 2": that page is changed (shown as it is), and no page is added
        ep.replan, ep.calls, ep.mark = (lambda deck: {"change": [{"file": "page-2.html", "notes": ["甲", "乙", "丙"]}]}), [], "v2"
        _, evs = await _turn(be, sess, "[Canvas] What the user asked: 第二页再补充两条要点")
        assert ep.kinds() == ["replan", "page-2"] and "The page as it is now" in ep.asked("page-2")
        assert len(pages()) == 4 and read_manifest(str(tmp_path))["pages"][1]["notes"] == ["甲", "乙", "丙"]
        assert b"v2" in open(tmp_path / "page-2.html", "rb").read() and b"v2" not in open(tmp_path / "page-3.html", "rb").read()

        # two pages after the same one keep their order; one is taken out; the rest is put in a new order
        ep.replan, ep.calls = (lambda deck: {
            "add": [{"title": "蒙德", "notes": ["风"], "after": "page-3.html"}, {"title": "璃月", "notes": ["岩"], "after": "page-3.html"}],
            "remove": ["page-4.html", "page-9.html"], "order": ["page-2.html", "page-1.html", "page-3.html"]}), []
        _, evs = await _turn(be, sess, "[Canvas] What the user asked: 七国后面加蒙德和璃月，去掉旅行者，把开端放最前")
        assert pages() == [("page-2.html", "开端"), ("page-1.html", "封面"), ("page-3.html", "七国"),
                           ("page-5.html", "蒙德"), ("page-6.html", "璃月")]
        assert ep.kinds() == ["replan", "page-4", "page-5"]          # (asked for by their place in the deck: 4th and 5th)
        assert "写好 2 页" in evs[-1].summary and "删掉了 1 页" in evs[-1].summary

        # nothing that applies: nothing is written and nothing is said to be
        ep.replan, ep.calls = (lambda deck: {}), []
        _, evs = await _turn(be, sess, "[Canvas] What the user asked: 嗯")
        assert ep.kinds() == ["replan"] and evs[-1].type == "turn_complete" and "写好" not in evs[-1].summary
        await be.close()
    asyncio.run(run())


def test_a_chinese_deck_with_a_middle_dot_in_its_title_is_not_taken_for_japanese():
    from alicization.harness.canvas.runner import deck_lang
    assert deck_lang({"title": "《原神》故事PPT・封面", "pages": [{"title": "故事的开端", "notes": ["旅行者醒来"]}]}) == "zh"
    assert deck_lang({"title": "光合成のしくみ", "pages": [{"title": "葉緑体", "notes": []}]}) == "ja"
    assert deck_lang({"title": "コーヒー", "pages": []}) == "ja"


def test_a_deck_title_with_marks_of_its_own_is_not_marked_twice(tmp_path):
    async def run():
        ep = Endpoint(titles=["封面"])
        real = ep._say
        ep._say = lambda c: real({**c, "title": "《原神》故事"} if isinstance(c, dict) and "pages" in c else c)
        be = _runner(ep, concurrency=1)
        sess = await be.create_session(str(tmp_path))
        _, evs = await _turn(be, sess, "一页")
        assert evs[-1].summary == "《原神故事》写好 1 页：封面。"
        assert read_manifest(str(tmp_path))["title"] == "《原神》故事"          # (the deck keeps its title)
        await be.close()
    asyncio.run(run())


def test_a_change_to_a_page_that_is_not_written_yet_is_still_a_page_the_request_brings(tmp_path):
    from canvas_fakes import until

    async def run():
        ep = Endpoint(titles=["一", "二", "三"])
        ep.hold = {1}
        be = _runner(ep, concurrency=1)
        sess = await be.create_session(str(tmp_path))
        await _turn(be, sess, "三页", wait=False)
        await until(lambda: ep.kinds() == ["plan", "page-1"])
        # while page 1 is written: a change to page 2, which is still to be written
        ep.replan = lambda deck: {"change": [{"file": "page-2.html", "notes": ["新的"]}]}
        be.enqueue_steer(sess.id, "第二页换个说法")
        ep.go.set()
        evs = await _events(be, sess)
        writes = [e.extra["files"] for e in evs if e.type == "activity" and e.kind == "writes"]
        assert writes == [["page-2.html"]]                       # (the panel turns to it when it is done)
        assert ep.kinds() == ["plan", "page-1", "replan", "page-2", "page-3"]       # written once, as asked
        assert read_manifest(str(tmp_path))["pages"][1]["notes"] == ["新的"]
        await be.close()
    asyncio.run(run())
