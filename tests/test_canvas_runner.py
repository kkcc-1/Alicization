"""The page builder inside the server (harness/canvas/runner.py), against a chat endpoint played by the test."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re

import httpx
import pytest

from alicization.harness.canvas import canvas_config
from alicization.harness.canvas.artifacts import CanvasWatcher, _safe_name, contract
from alicization.harness.canvas.runner import NAME, CanvasRunnerBackend, brief_of, page_html, read_manifest
from alicization.harness.canvas.steer import fold_instruction
from canvas_fakes import FakeRuntime, until

LLM = {"base_url": "http://model.test/v1", "model": "pagewriter"}
HTML = ("<!doctype html><html><head><title>{t}</title></head><body><h1 data-step='1'>{t}</h1>"
        "<p data-step='2'>{mark}</p></body></html>")


class Endpoint:
    """An OpenAI-compatible chat endpoint. ``hold``: page numbers whose answer waits until the test says ``go``."""

    def __init__(self, titles=("叶绿体", "光反应", "暗反应", "总结")):
        self.titles = list(titles)
        self.calls: list[tuple[str, dict]] = []      # (what was asked for, the request body), as they arrived
        self.live = self.peak = 0
        self.hold: set[int] = set()
        self.go = asyncio.Event()
        self.fail: set[int] = set()
        self.replan = lambda deck: deck              # the deck in the request -> the deck in the answer
        self.hold_replan = False                     # the answer to "what does this change" waits for ``go`` too
        self.mark = "v1"

    def kinds(self) -> list[str]:
        return [k for k, _ in self.calls]

    def asked(self, kind: str) -> str:
        """What the (last) request of that kind said to the model."""
        return [b for k, b in self.calls if k == kind][-1]["messages"][1]["content"]

    @staticmethod
    def _say(content) -> httpx.Response:
        text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        return httpx.Response(200, json={"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        system, user = (m["content"] for m in body["messages"])
        if system.startswith("You plan"):
            self.calls.append(("plan", body))
            return self._say({"title": "光合作用入门", "style": "deep green, large type",
                              "pages": [{"title": t, "notes": [f"{t}之一", f"{t}之二"]} for t in self.titles]})
        if system.startswith("A deck of pages"):
            self.calls.append(("replan", body))
            deck = json.loads(user.split("The deck now:\n")[1].split("\n\n")[0])
            if self.hold_replan:
                await self.go.wait()
            return self._say(self.replan(deck))
        n, title = re.search(r'Write page (\d+) of \d+: "(.*)"', user).groups()
        self.calls.append((f"page-{n}", body))
        self.live += 1
        self.peak = max(self.peak, self.live)
        try:
            await (self.go.wait() if int(n) in self.hold else asyncio.sleep(0.01))
            if int(n) in self.fail:
                return httpx.Response(500, text="boom")
            return self._say(HTML.format(t=title, mark=self.mark))
        finally:
            self.live -= 1


def _runner(ep: Endpoint, max_pages: int | None = None, **runner) -> CanvasRunnerBackend:
    cfg = canvas_config({"enabled": True, "runner": {"enabled": True, "llm": LLM, **runner}})["runner"]
    kw = {} if max_pages is None else {"max_pages": max_pages}
    return CanvasRunnerBackend(cfg, libs=["chart"], transport=httpx.MockTransport(ep), **kw)


async def _turn(be: CanvasRunnerBackend, sess, text: str, *, wait: bool = True):
    """Give the session a turn. Returns (receipt, events) — the events up to the turn's end when ``wait``."""
    r = await be.prompt(sess, text)
    return r, (await _events(be, sess) if wait else [])


async def _events(be: CanvasRunnerBackend, sess) -> list:
    out = []
    async for ev in be.events(sess):
        out.append(ev)
        if ev.type in ("turn_complete", "turn_error"):
            return out
    return out


def _files(d) -> list[str]:
    return sorted(os.listdir(d))


def _read(d, name) -> str:
    with open(os.path.join(d, name), encoding="utf-8") as f:
        return f.read()


def test_the_page_list_first_then_pages_side_by_side_the_first_page_first(tmp_path):
    async def run():
        ep = Endpoint()
        ep.hold = {1, 2, 3, 4}
        be = _runner(ep, concurrency=2)
        assert be.capabilities().steering == "native" and be.name == NAME == "canvas_runner"
        sess = await be.create_session(str(tmp_path))
        r, _ = await _turn(be, sess, f"讲讲光合作用\n\n{contract(['chart'])}", wait=False)
        assert r.status == "accepted" and r.job_ref and be.is_busy(sess)
        await until(lambda: ep.live == 2)
        await asyncio.sleep(0.05)
        # one call for the list, written down at once; then two pages at a time, page 1 before any other
        assert ep.kinds() == ["plan", "page-1", "page-2"] and _files(tmp_path) == ["manifest.json"]
        deck = read_manifest(str(tmp_path))
        assert [p["file"] for p in deck["pages"]] == [f"page-{i}.html" for i in range(1, 5)]
        assert deck["pages"][0] == {"file": "page-1.html", "title": "叶绿体", "notes": ["叶绿体之一", "叶绿体之二"]}
        assert deck["brief"] == "讲讲光合作用"                       # the rules for a file-writing agent are not its
        ep.go.set()
        evs = await _events(be, sess)
        assert [e.type for e in evs] == ["turn_started"] + ["activity"] * 4 + ["turn_complete"]
        assert all(e.kind == "tool" and e.tool_status == "completed" and e.details.tool_kind == "edit" for e in evs[1:5])
        assert "写好 4 页" in evs[-1].summary and evs[-1].job_ref == r.job_ref and not be.is_busy(sess)
        assert ep.peak == 2 and sorted(ep.kinds()[1:]) == [f"page-{i}" for i in range(1, 5)]
        assert _files(tmp_path) == ["manifest.json"] + [f"page-{i}.html" for i in range(1, 5)]

        # thinking is switched off in every request; a page gets room that a chat answer does not need
        # (in the words a local vLLM endpoint knows: it takes no notice of a bare ``enable_thinking``)
        assert all(b["chat_template_kwargs"] == {"enable_thinking": False} and "enable_thinking" not in b
                   and b["model"] == "pagewriter" for _, b in ep.calls)
        assert ep.calls[0][1]["response_format"] == {"type": "json_object"} and ep.calls[1][1]["max_tokens"] == 8000
        page = ep.asked("page-2")
        assert "光合作用入门" in page and "deep green" in page and "1. 光反应之一\n2. 光反应之二" in page
        assert "讲讲光合作用" in page and "[Canvas rules]" not in page
        assert "available: chart" in ep.calls[1][1]["messages"][0]["content"]
        await be.close()

        # ... which is a setting: what the endpoint wants instead is sent as it is given
        ep = Endpoint(titles=["只有一页"])
        be = _runner(ep, extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                     llm={**LLM, "extra_body": {"top_k": 20}, "max_tokens": 3000})
        os.makedirs(tmp_path / "b")
        _, evs = await _turn(be, await be.create_session(str(tmp_path / "b")), "一页就好")
        assert evs[-1].type == "turn_complete"
        for _, b in ep.calls:
            assert b["chat_template_kwargs"] == {"enable_thinking": False} and b["top_k"] == 20
            assert "enable_thinking" not in b and b["max_tokens"] == 3000
        await be.close()

    asyncio.run(run())


def test_a_reader_never_finds_half_a_page(tmp_path, monkeypatch):
    async def run():
        ep = Endpoint()
        be = _runner(ep)
        renamed = []
        real = os.replace

        def replace(src, dst):
            # what is put in place is whole already, and until then it has a name no page reader looks at
            data = open(src, encoding="utf-8").read()
            assert _safe_name(os.path.basename(src)) is None and os.path.dirname(src) == os.path.dirname(dst)
            assert data.rstrip().endswith("</html>" if dst.endswith(".html") else "}")
            renamed.append(os.path.basename(dst))
            real(src, dst)

        monkeypatch.setattr("alicization.harness.canvas.runner.os.replace", replace)
        sess = await be.create_session(str(tmp_path))
        w, skipped, seen = CanvasWatcher(str(tmp_path)), {}, set()
        r, _ = await _turn(be, sess, "讲讲光合作用", wait=False)
        while be.is_busy(sess):
            res = w.scan(final=True)                 # (a final scan reads every file as it is, settled or not)
            skipped.update(res.skipped)
            seen.update(p.file for p in res.finished)
            await asyncio.sleep(0.002)
        seen.update(p.file for p in w.scan(final=True).finished)
        assert not skipped and seen == {f"page-{i}.html" for i in range(1, 5)}
        assert renamed[0] == "manifest.json" and sorted(renamed[1:]) == sorted(seen)
        assert not [n for n in _files(tmp_path) if n.endswith(".tmp")]

        # an answer that is no whole document is not put in place at all: the turn fails, nothing half is shown
        ep = Endpoint(titles=["一", "二"])
        ep._say_real, bad = ep._say, "<!doctype html><html><body><h1>cut off"
        ep._say = lambda c: ep._say_real(bad if isinstance(c, str) and "<h1 data-step='1'>二" in c else c)
        be2 = _runner(ep, concurrency=1)
        os.makedirs(tmp_path / "cut")
        _, evs = await _turn(be2, await be2.create_session(str(tmp_path / "cut")), "两页")
        assert evs[-1].type == "turn_error" and "incomplete" in evs[-1].detail and "没做成" in evs[-1].error
        assert _files(tmp_path / "cut") == ["manifest.json", "page-1.html"]
        await be.close(), await be2.close()

    asyncio.run(run())


def test_a_change_request_is_read_before_the_next_page_is_begun(tmp_path):
    async def run():
        ep = Endpoint()
        ep.hold = {1}
        be = _runner(ep, concurrency=1)
        sess = await be.create_session(str(tmp_path))
        await _turn(be, sess, "讲讲光合作用", wait=False)
        await until(lambda: ep.kinds() == ["plan", "page-1"])

        # while page 1 is being written: "blue titles, leave the dark reaction out, add a page on uses"
        def replan(deck):
            p = deck["pages"]
            assert [x["file"] for x in p] == [f"page-{i}.html" for i in range(1, 5)]
            return {"title": deck["title"], "style": "blue titles", "pages": [
                {**p[0], "title": "叶绿体（不该生效）", "change": False},      # written, and not what was asked about
                {**p[1], "title": "光反应（蓝）", "notes": ["蓝色标题"]},        # not written yet: simply as it should be
                {**p[3], "change": True},
                {"title": "应用", "notes": ["农业", "能源"]}]}                 # new (and the dark reaction is gone)
        ep.replan = replan
        be.enqueue_steer(sess.id, "标题用蓝色，不讲暗反应，加一页应用")
        ep.go.set()
        evs = await _events(be, sess)
        assert evs[-1].type == "turn_complete"
        # page 1's request was out: it is finished. Nothing else is begun before the list is looked at again
        assert ep.kinds() == ["plan", "page-1", "replan", "page-2", "page-3", "page-4"]
        said = ep.asked("replan")
        assert "标题用蓝色，不讲暗反应，加一页应用" in said and 'Written pages (on the user\'s screen): ["page-1.html"]' in said
        deck = read_manifest(str(tmp_path))
        assert [(p["file"], p["title"]) for p in deck["pages"]] == [
            ("page-1.html", "叶绿体"), ("page-2.html", "光反应（蓝）"), ("page-4.html", "总结"), ("page-5.html", "应用")]
        assert deck["style"] == "blue titles" and deck["brief"] == "讲讲光合作用"
        assert _files(tmp_path) == ["manifest.json", "page-1.html", "page-2.html", "page-4.html", "page-5.html"]
        for kind in ("page-2", "page-3", "page-4"):      # (numbered by where the page is in the deck now)
            assert "标题用蓝色，不讲暗反应，加一页应用" in ep.asked(kind) and "blue titles" in ep.asked(kind)
        assert "<h1 data-step='1'>光反应（蓝）</h1>" in _read(tmp_path, "page-2.html")
        assert "写好 4 页" in evs[-1].summary                    # page 1, then 2, 4 and 5

        # a later turn on the same pages: its instruction is the wish. Only the page it is about is written again
        before = {n: _read(tmp_path, n) for n in _files(tmp_path)}
        ep.calls.clear()
        ep.mark = "v2"
        ep.replan = lambda deck: {**deck, "pages": [{**p, "change": p["file"] == "page-2.html"} for p in deck["pages"]]}
        wish = "[Canvas] The user asked for a change to the pages in this directory.\nWhat the user asked: 第二页字再大一点"
        _, evs = await _turn(be, sess.id, wish)
        assert ep.kinds() == ["replan", "page-2"] and "写好 1 页" in evs[-1].summary
        assert "第二页字再大一点" in ep.asked("replan") and "第二页字再大一点" in ep.asked("page-2")
        assert "The page as it is now" in ep.asked("page-2") and "<p data-step='2'>v1</p>" in ep.asked("page-2")
        after = {n: _read(tmp_path, n) for n in _files(tmp_path)}
        assert "<p data-step='2'>v2</p>" in after["page-2.html"]
        assert {n for n in after if after[n] != before[n]} == {"page-2.html"}             # the others: to the byte

        # ... and a wish that is about none of them writes nothing
        ep.calls.clear()
        ep.replan = lambda deck: deck
        _, evs = await _turn(be, sess, wish)
        assert ep.kinds() == ["replan"] and evs[-1].type == "turn_complete" and "不需要改动" in evs[-1].summary
        assert {n: _read(tmp_path, n) for n in _files(tmp_path)}.pop("page-1.html") == before["page-1.html"]

        # ... and one that only puts the pages in another order says so: the list was changed, no page written
        ep.calls.clear()
        order = [p["file"] for p in read_manifest(str(tmp_path))["pages"]]
        written = {n: _read(tmp_path, n) for n in order}
        ep.replan = lambda deck: {**deck, "pages": deck["pages"][::-1]}
        _, evs = await _turn(be, sess, "[Canvas] What the user asked: 把顺序倒过来")
        assert ep.kinds() == ["replan"] and "不需要改动" not in evs[-1].summary
        assert evs[-1].summary.endswith("没有新写的页。页面顺序已调整。")
        assert [p["file"] for p in read_manifest(str(tmp_path))["pages"]] == order[::-1] != order
        assert {n: _read(tmp_path, n) for n in order} == written                          # no page was touched
        _, evs = await _turn(be, sess, "[Canvas] What the user asked: 再倒回来")
        assert [p["file"] for p in read_manifest(str(tmp_path))["pages"]] == order
        ep.calls.clear()

        # ... and one that only takes a page out says so (it is what the user is told was done)
        ep.calls.clear()
        ep.replan = lambda deck: {**deck, "pages": deck["pages"][:-1]}
        _, evs = await _turn(be, sess, "[Canvas] What the user asked: 不要最后一页")
        assert ep.kinds() == ["replan"] and "不需要改动" not in evs[-1].summary
        assert evs[-1].summary.endswith("没有新写的页。删掉了 1 页。")
        assert [p["file"] for p in read_manifest(str(tmp_path))["pages"]] == ["page-1.html", "page-2.html", "page-4.html"]
        await be.close()

    asyncio.run(run())


def test_a_change_that_comes_while_the_page_list_is_looked_at_is_not_left_behind(tmp_path):
    async def run():
        ep = Endpoint(titles=["一", "二"])
        be = _runner(ep, concurrency=1)
        sess = await be.create_session(str(tmp_path))
        await _turn(be, sess, "两页")
        ep.calls.clear()
        ep.mark, ep.hold_replan = "v2", True
        answers = [lambda deck: {**deck, "pages": deck["pages"][:1]},              # page 2 goes: nothing to write
                   lambda deck: {**deck, "pages": [{**p, "change": True} for p in deck["pages"]]}]
        ep.replan = lambda deck: answers.pop(0)(deck)
        r, _ = await _turn(be, sess, "[Canvas] What the user asked: 不要第二页", wait=False)
        await until(lambda: ep.kinds() == ["replan"])
        be.enqueue_steer(sess.id, "第一页改成红色")           # ... while the model is still being asked about the first
        ep.go.set()
        evs = await _events(be, sess)
        assert (evs[-1].type, evs[-1].job_ref) == ("turn_complete", r.job_ref) and "写好 1 页" in evs[-1].summary
        assert ep.kinds() == ["replan", "replan", "page-1"]                         # carried out in the same turn
        assert "第一页改成红色" in ep.asked("replan") and "第一页改成红色" in ep.asked("page-1")
        assert "<p data-step='2'>v2</p>" in _read(tmp_path, "page-1.html")
        assert be._sessions[sess.id].inbox == [] and not be.is_busy(sess)           # nothing is left for a later turn
        assert [p["file"] for p in read_manifest(str(tmp_path))["pages"]] == ["page-1.html"]
        await be.close()

    asyncio.run(run())


def test_a_new_page_never_takes_the_file_name_of_one_that_is_gone(tmp_path):
    from alicization.harness.runtime import build_agent_host

    async def run():
        host, shutdown = build_agent_host(_harness(tmp_path, {"enabled": True, "llm": LLM, "concurrency": 1}))
        be = host.registry.get(NAME)
        ep = Endpoint(titles=["一", "二", "三"])
        be.client._transport = httpx.MockTransport(ep)
        host.attach("u", FakeRuntime())

        async def turn(text, **kw):
            r = host.submit_handoff("u", text, **kw)
            assert r["status"] == "accepted", r
            await until(lambda: host.get_task("u", r["task_id"]).status == "completed")
            return r

        cid = (await turn("三页", title="Deck", deliverable="canvas"))["canvas_id"]
        b, d = host.canvas_board("u", cid), host.get_task("u", cid).meta["cwd"]
        assert [(p.file, p.ready) for p in b.pages] == [(f"page-{i}.html", True) for i in (1, 2, 3)]
        # the user removes page 3: the board never lists that file again, whatever is written into it
        host.delete_canvas_page("u", cid, 2)
        assert b.deleted_files == ["page-3.html"] and os.path.exists(os.path.join(d, "page-3.html"))
        ep.replan = lambda deck: {**deck, "pages": deck["pages"][:2] + [{"title": "新甲", "notes": ["甲"]}]}
        await turn("加一页新甲", task_id=cid)                 # page 3 leaves the deck, a page is added
        ep.calls.clear()
        ep.replan = lambda deck: {**deck, "pages": deck["pages"] + [{"title": "新乙", "notes": ["乙"]}]}
        await turn("再加一页新乙", task_id=cid)               # ... and one more: its name must be a new one
        deck = read_manifest(d)
        assert [p["file"] for p in deck["pages"]] == ["page-1.html", "page-2.html", "page-4.html", "page-5.html"]
        assert deck["next_page"] == 6
        assert ep.kinds() == ["replan", "page-4"] and "The page as it is now" not in ep.asked("page-4")
        assert "<h1 data-step='1'>三</h1>" not in ep.asked("page-4")        # nothing of the page that was removed
        await until(lambda: len(b.pages) == 4 and all(p.ready for p in b.pages))
        assert [(p.file, p.title) for p in b.pages] == [("page-1.html", "一"), ("page-2.html", "二"),
                                                        ("page-4.html", "新甲"), ("page-5.html", "新乙")]
        await shutdown()

        # the same for pages that left the deck in other ways: one that was written and then dropped (its file is
        # still there), one that was dropped before it was ever written (nothing on disk tells of it)
        ep = Endpoint()
        ep.hold = {1}
        be = _runner(ep, concurrency=1)
        os.makedirs(tmp_path / "b")
        sess = await be.create_session(str(tmp_path / "b"))
        await _turn(be, sess, "四页", wait=False)
        await until(lambda: ep.kinds() == ["plan", "page-1"])
        ep.replan = lambda deck: {**deck, "pages": deck["pages"][1:3]}      # without page 1 (being written) and page 4
        be.enqueue_steer(sess.id, "不要第一页和第四页")
        ep.go.set()
        evs = await _events(be, sess)
        assert _files(tmp_path / "b") == ["manifest.json", "page-1.html", "page-2.html", "page-3.html"]
        # (the page that was written and is no longer in the deck is not counted as made)
        assert "写好 2 页" in evs[-1].summary and evs[-1].summary.endswith("删掉了 2 页。")
        ep.calls.clear()
        # (a page the model lists twice is one page; one it invents a file name for is a new page)
        ep.replan = lambda deck: {**deck, "pages": deck["pages"] + [deck["pages"][0],
                                                                     {"file": "page-1.html", "title": "附录", "notes": ["附"]}]}
        _, evs = await _turn(be, sess, "[Canvas] What the user asked: 加一页附录")
        deck = read_manifest(str(tmp_path / "b"))
        assert [(p["file"], p["title"]) for p in deck["pages"]] == [("page-2.html", "光反应"), ("page-3.html", "暗反应"),
                                                                    ("page-5.html", "附录")]
        assert deck["next_page"] == 6 and ep.kinds() == ["replan", "page-3"]
        assert "The page as it is now" not in ep.asked("page-3") and "写好 1 页" in evs[-1].summary
        assert "<h1 data-step='1'>叶绿体</h1>" in _read(tmp_path / "b", "page-1.html")      # (left as it was)
        await be.close()

    asyncio.run(run())


def test_it_writes_no_more_pages_than_the_canvas_shows(tmp_path):
    from alicization.harness.runtime import build_agent_host

    async def run():
        ep = Endpoint()                                                     # (the model answers with four pages)
        be = _runner(ep, max_pages=2)
        _, evs = await _turn(be, await be.create_session(str(tmp_path)), "讲讲光合作用")
        assert "never more than 2 pages" in ep.calls[0][1]["messages"][0]["content"] and "写好 2 页" in evs[-1].summary
        assert _files(tmp_path) == ["manifest.json", "page-1.html", "page-2.html"]
        await be.close()
        cfg = _harness(tmp_path / "h", {"enabled": True, "llm": LLM})
        cfg["canvas"]["max_pages"] = 5
        host, shutdown = build_agent_host(cfg)
        assert host.registry.get(NAME).max_pages == 5
        await shutdown()
        host, shutdown = build_agent_host(_harness(tmp_path / "h2", {"enabled": True, "llm": LLM}))
        assert host.registry.get(NAME).max_pages == 12                      # (its own limit, below the canvas's 30)
        await shutdown()

    asyncio.run(run())


def test_what_was_added_before_the_turn_began_is_part_of_the_request():
    from alicization.harness.canvas.board import Steer

    steers = [Steer(1, "做成深色的", 0.0), Steer(2, "只要三页", 0.0, instruction="只要三页")]
    text = fold_instruction(f"讲讲光合作用\n\n{contract(['chart'])}", steers)
    b = brief_of(text)
    assert b.startswith("讲讲光合作用\n\n") and "1. 做成深色的\n2. 只要三页" in b
    assert "[Canvas rules]" not in b and "manifest.json" not in b
    assert brief_of("讲讲光合作用") == "讲讲光合作用"


def test_only_a_whole_document_counts_as_a_page(tmp_path):
    doc = "<!DOCTYPE html><html><body><h1>一</h1></body></html>"
    assert page_html(doc) == doc + "\n"
    assert page_html(f"好的，这是页面：\n```html\n{doc}\n```\n希望有帮助。") == doc + "\n"     # what a model puts around it
    for bad, why in (("", "no closing"), ("<!doctype html><html><body>", "no closing"), ("</html> only the end", "no closing")):
        with pytest.raises(ValueError, match=why):
            page_html(bad)
    with pytest.raises(ValueError, match="max_tokens"):
        page_html("<!doctype html><html><body><h1>cut", "length")

    async def run():
        be = _runner(Endpoint())
        for cwd in (None, str(tmp_path / "nowhere")):            # never the directory the server happens to run in
            with pytest.raises(ValueError, match="canvas directory"):
                await be.create_session(cwd)
        a, b = await be.create_session(str(tmp_path)), await be.create_session(str(tmp_path))
        assert a.id != b.id and (await be.resume_session(a.id, "/elsewhere")).cwd == str(tmp_path)
        # a session from before a restart is opened again where it was, under its own id
        be2 = _runner(Endpoint())
        assert (await be2.resume_session(a.id, str(tmp_path))).id == a.id
        assert (await be2.create_session(str(tmp_path))).id not in (a.id, b.id)
        await be.close(), await be2.close()

    asyncio.run(run())


def test_it_reads_and_writes_plain_files_of_its_directory_only(tmp_path):
    import itertools

    d = tmp_path / "canvas"
    d.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    deck = {"title": "Deck", "style": "", "brief": "", "next_page": 2,
            "pages": [{"file": "page-1.html", "title": "一", "notes": []}]}
    (outside / "manifest.json").write_text(json.dumps(deck), encoding="utf-8")
    (outside / "secret.html").write_text(HTML.format(t="SECRET", mark="not for the model"), encoding="utf-8")
    be = _runner(Endpoint())

    # a link under the list's name, or under a page's, is not followed: neither is read
    os.symlink(str(outside / "manifest.json"), str(d / "manifest.json"))
    assert read_manifest(str(outside)) is not None and read_manifest(str(d)) is None
    os.symlink(str(outside / "secret.html"), str(d / "page-1.html"))
    msgs = be._page_messages(deck, deck["pages"][0], ["make it blue"], str(d), rewrite=True)
    assert "SECRET" not in json.dumps(msgs, ensure_ascii=False)
    os.unlink(d / "page-1.html")
    (d / "page-1.html").write_text(HTML.format(t="一", mark="as it is"), encoding="utf-8")
    msgs = be._page_messages(deck, deck["pages"][0], ["make it blue"], str(d), rewrite=True)
    assert "as it is" in json.dumps(msgs, ensure_ascii=False)              # the page itself is shown, as before

    # a link standing where the next temporary file would be: nothing is written through it
    be._seq = itertools.count(7)
    os.symlink(str(outside / "written.html"), str(d / f"page-2.html.{os.getpid()}.7.tmp"))
    with pytest.raises(FileExistsError):
        be._write(str(d), "page-2.html", b"<html></html>")
    assert not (outside / "written.html").exists() and not (d / "page-2.html").exists()
    assert be._write(str(d), "page-2.html", b"<html></html>") == str(d / "page-2.html")   # the next name is free


def test_a_failed_page_ends_the_turn_and_the_finished_pages_stay(tmp_path):
    async def run():
        ep = Endpoint()
        ep.fail = {3}
        be = _runner(ep, concurrency=1)
        sess = await be.create_session(str(tmp_path))
        _, evs = await _turn(be, sess, "讲讲光合作用")
        assert evs[-1].type == "turn_error" and "HTTP 500" in evs[-1].detail and not be.is_busy(sess)
        assert ep.kinds() == ["plan", "page-1", "page-2", "page-3"]                       # nothing after the failure
        assert _files(tmp_path) == ["manifest.json", "page-1.html", "page-2.html"]
        # a wish the failed turn had not read is not carried out later, behind the user's back
        ep.fail, ep.hold = {4}, {4}
        ep.calls.clear()
        await _turn(be, sess, "[Canvas] What the user asked: 接着做完", wait=False)
        await until(lambda: ep.live == 1)
        be.enqueue_steer(sess.id, "全部改成红色")
        ep.go.set()
        assert (await _events(be, sess))[-1].type == "turn_error"
        ep.fail, ep.calls = set(), []
        _, evs = await _turn(be, sess, "[Canvas] What the user asked: 接着做完")
        assert evs[-1].type == "turn_complete" and "全部改成红色" not in json.dumps([b for _, b in ep.calls], ensure_ascii=False)

        # the list itself cannot be had: an error too, and no file
        os.makedirs(tmp_path / "b")
        ep2 = Endpoint(titles=[])
        be2 = _runner(ep2)
        _, evs = await _turn(be2, await be2.create_session(str(tmp_path / "b")), "讲讲光合作用")
        assert evs[-1].type == "turn_error" and "empty" in evs[-1].detail and _files(tmp_path / "b") == []
        await be.close(), await be2.close()

    asyncio.run(run())


def test_nothing_is_asked_of_the_model_after_a_stop(tmp_path):
    async def run():
        ep = Endpoint()
        ep.hold = {1, 2}
        be = _runner(ep, concurrency=2)
        sess = await be.create_session(str(tmp_path))
        r, _ = await _turn(be, sess, "讲讲光合作用", wait=False)
        await until(lambda: ep.live == 2)
        assert await be.cancel(sess, r.job_ref) == "stopping" and not be.is_busy(sess)
        evs = await _events(be, sess)
        assert evs[-1].type == "turn_error" and evs[-1].error == "cancelled" and evs[-1].job_ref == r.job_ref
        ep.go.set()
        await asyncio.sleep(0.1)
        assert ep.kinds() == ["plan", "page-1", "page-2"] and ep.live == 0
        assert _files(tmp_path) == ["manifest.json"]         # the two that were on their way are dropped, not half kept
        assert await be.cancel(sess, r.job_ref) == "not_found"

        await be.close()

        # "drop that, do this instead": the turn that was running is ended, the new one goes on with what is there
        ep = Endpoint()
        be = _runner(ep, concurrency=1)
        os.makedirs(tmp_path / "b")
        sess = await be.create_session(str(tmp_path / "b"))
        await _turn(be, sess, "讲讲光合作用")
        ep.hold, ep.calls, ep.mark = {1}, [], "v2"
        ep.replan = lambda deck: {**deck, "pages": [{**p, "change": True} for p in deck["pages"]]}
        r1, _ = await _turn(be, sess, "全部换成深色", wait=False)
        await until(lambda: ep.live == 1)
        r2 = await be.prompt(sess, "只把前两页换成深色", replace=True)
        assert r2.status == "accepted" and r2.job_ref != r1.job_ref
        assert (await be.prompt(sess, "再来一个")).status == "rejected"      # (not while one is running)
        evs = await _events(be, sess)
        # (the turn that was ended had said which pages its request brings: all four)
        assert [(e.type, e.kind, e.job_ref) for e in evs] == [("turn_started", None, r1.job_ref),
                                                              ("activity", "writes", r1.job_ref),
                                                              ("turn_error", None, r1.job_ref)]
        assert evs[1].extra == {"files": [f"page-{i}.html" for i in range(1, 5)]} and not evs[1].text
        ep.replan = lambda deck: {**deck, "pages": [{**p, "change": i < 2} for i, p in enumerate(deck["pages"])]}
        ep.go.set()
        evs = await _events(be, sess)
        assert (evs[0].type, evs[0].job_ref) == ("turn_started", r2.job_ref)
        assert (evs[-1].type, evs[-1].job_ref) == ("turn_complete", r2.job_ref) and "写好 2 页" in evs[-1].summary
        assert ep.kinds() == ["replan", "page-1", "replan", "page-1", "page-2"]
        assert ["v2" in _read(tmp_path / "b", f"page-{i}.html") for i in range(1, 5)] == [True, True, False, False]
        await be.close()

    asyncio.run(run())


def _harness(tmp_path, runner):
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    return {"enabled": True,
            "background_agents": {"enabled": True, "default_cwd": str(ws), "allowed_cwd_roots": [str(ws)],
                                  "state_path": str(tmp_path / "agents.sqlite3"),
                                  "config": {"log_dir": str(tmp_path / "logs"),
                                             "backends": [{"name": "claude", "argv": ["/bin/false"]}]}},
            "canvas": {"enabled": True, "scan_ms": 50, "runner": runner}}


def test_it_is_one_more_backend_and_new_canvases_get_it(tmp_path):
    from alicization.harness.runtime import build_agent_host

    async def run():
        host, shutdown = build_agent_host(_harness(tmp_path, {"enabled": True, "llm": LLM, "concurrency": 2}))
        be = host.registry.get(NAME)
        ep = Endpoint()
        be.client._transport = httpx.MockTransport(ep)
        assert host.registry.names() == ["claude", NAME] and host.registry.default_name == "claude"
        assert be.capabilities().steering == "native"
        snap = [b for b in host.registry.snapshot()["backends"] if b["name"] == NAME][0]
        assert snap["kind"] == "builtin" and snap["capabilities"]["steering"] == "native"
        # it draws canvases, which get it without being told to; it is not an agent a task can be given to by name
        assert host.available_backends("u") == ["claude"]
        assert host._canvas_backend(None)[1] == f"local:{NAME}" and host._canvas_backend("claude")[1] == "local:claude"
        r = host.submit_handoff("u", "查一下磁盘", backend_name=NAME)
        assert r["status"] == "rejected" and "only makes canvas pages" in r["error"]

        rt = FakeRuntime()
        host.attach("u", rt)
        ep.hold = {1, 2}
        r = host.submit_handoff("u", "讲讲光合作用", title="光合作用", deliverable="canvas")
        cid = r["canvas_id"]
        assert r["status"] == "accepted" and r["backend"] == NAME
        b = host.canvas_board("u", cid)
        await until(lambda: ep.live == 2 and len(b.pages) == 4)       # the list is on the board before any page is
        assert [p.ready for p in b.pages] == [False] * 4 and b.pages[1].notes == ["光反应之一", "光反应之二"]

        # a change while it works is handed over: no turn is replaced, nothing is cancelled
        ep.replan = lambda deck: {**deck, "pages": [{**p, "change": False} for p in deck["pages"][:3]]}
        s = host.submit_handoff("u", "不要总结那一页", task_id=cid)
        assert s["status"] == "accepted" and s["task_id"] == cid and "handed" in s["note"]
        assert [x.state for x in b.steers] == ["applied"]
        ep.go.set()
        await until(lambda: host.get_task("u", cid).status == "completed")
        assert [(p.title, p.ready, p.rev) for p in b.pages] == [("叶绿体", True, 1), ("光反应", True, 1), ("暗反应", True, 1)]
        assert b.status == "completed" and len(host.registry.get(NAME).sessions()) == 1
        assert ep.kinds() == ["plan", "page-1", "page-2", "replan", "page-3"]     # the page left out was never asked for
        assert "不要总结那一页" in ep.asked("replan")
        t = host.get_task("u", cid)
        assert t.meta["backend"] == NAME and "写好 3 页" in t.summary

        # afterwards a change is one more turn in the same session, and touches only the page it is about
        ep.calls.clear()
        ep.mark = "v2"
        ep.replan = lambda deck: {**deck, "pages": [{**p, "change": p["file"] == "page-2.html"} for p in deck["pages"]]}
        s = host.submit_handoff("u", "第二页字大一点", task_id=cid)
        assert s["status"] == "accepted" and s["task_id"] != cid and s["backend"] == NAME
        await until(lambda: host.get_task("u", s["task_id"]).status == "completed")
        assert ep.kinds() == ["replan", "page-2"] and [p.rev for p in b.pages] == [1, 2, 1]
        assert len(host.registry.get(NAME).sessions()) == 1
        await shutdown()

    asyncio.run(run())


def test_without_a_model_endpoint_there_is_no_such_backend(tmp_path, caplog):
    from alicization.harness.runtime import build_agent_host

    async def run():
        for i, runner in enumerate(({}, {"enabled": False, "llm": LLM}, {"enabled": True},
                                    {"enabled": True, "llm": "vllm-local"})):     # (that preset names no model)
            with caplog.at_level(logging.WARNING, logger="harness"):
                caplog.clear()
                host, shutdown = build_agent_host(_harness(tmp_path / str(i), runner))
            assert host.registry.names() == ["claude"] and host._canvas_backend(None)[1] == "local:claude", runner
            assert bool(runner.get("enabled")) == any("no model endpoint" in r.message for r in caplog.records), runner
            await shutdown()

        # where only subscriptions may be spent, an endpoint that is called with an API key is not offered either
        # (a canvas must not be refused for it: the agents make the pages); one without a key is
        for i, (key, there) in enumerate((("PAGEWRITER_KEY", False), ("", True))):
            cfg = _harness(tmp_path / f"sub{i}", {"enabled": True, "llm": {**LLM, "api_key_env": key}})
            cfg["background_agents"]["require_subscription"] = True
            with caplog.at_level(logging.WARNING, logger="harness"):
                caplog.clear()
                host, shutdown = build_agent_host(cfg)
            assert (NAME in host.registry.names()) is there
            assert any("API key" in r.message for r in caplog.records) is not there
            await shutdown()

    asyncio.run(run())
    for bad in ({"llm": {"base_url": "http://x"}}, {"llm": {"model": "m"}}, {"llm": {"base_url": "http://x", "model": "m", "api_key": "sk"}},
                {"llm": "no-such-preset"}, {"concurrency": 0}, {"extra_body": []}, {"speed": 2}):
        with pytest.raises(ValueError, match="canvas.runner|api_key_env"):
            canvas_config({"enabled": True, "runner": bad})


def test_a_model_that_says_how_its_thinking_is_switched_off_is_sent_that_and_nothing_more(tmp_path):
    async def run():
        ep = Endpoint(titles=["只有一页"])
        # the model's own configuration has its way of saying it (as the presets for hosted models do)
        be = _runner(ep, llm={**LLM, "extra_body": {"thinking": {"type": "disabled"}}})
        os.makedirs(tmp_path / "a")
        _, evs = await _turn(be, await be.create_session(str(tmp_path / "a")), "一页就好")
        assert evs[-1].type == "turn_complete"
        assert ep.calls and all(b["thinking"] == {"type": "disabled"} for _, b in ep.calls)
        assert not any("enable_thinking" in b or "chat_template_kwargs" in b for _, b in ep.calls)
        await be.close()
        # ``extra_body`` given, empty too, is what is sent with the model's own: nothing is put in by default
        ep = Endpoint(titles=["只有一页"])
        be = _runner(ep, extra_body={})
        os.makedirs(tmp_path / "b")
        _, evs = await _turn(be, await be.create_session(str(tmp_path / "b")), "一页就好")
        assert evs[-1].type == "turn_complete"
        assert ep.calls and not any("enable_thinking" in b or "chat_template_kwargs" in b for _, b in ep.calls)
        await be.close()

    asyncio.run(run())
    c = canvas_config({"enabled": True, "runner": {"extra_body": None}})
    assert c["runner"]["extra_body"] is None
    pre = CanvasRunnerBackend({**c["runner"], "llm": "deepseek-flash"}, transport=httpx.MockTransport(lambda r: None))
    assert pre.client.cfg.extra_body == {"thinking": {"type": "disabled"}}


def test_a_change_taken_back_before_it_was_read_is_never_looked_at(tmp_path):
    async def run():
        ep = Endpoint()
        ep.hold = {1}
        be = _runner(ep, concurrency=1)
        sess = await be.create_session(str(tmp_path))
        await _turn(be, sess, "讲讲光合作用", wait=False)
        await until(lambda: ep.kinds() == ["plan", "page-1"])
        # while page 1 is being written: two wishes, and the first is taken back at once
        be.enqueue_steer(sess.id, "全部改成红色", seq=1)
        be.enqueue_steer(sess.id, "标题用蓝色", seq=2)
        assert be.withdraw_steer(sess.id, 1) is True and be.withdraw_steer(sess.id, 1) is False
        assert be.withdraw_steer("nobody", 2) is False
        ep.go.set()
        evs = await _events(be, sess)
        assert evs[-1].type == "turn_complete"
        said = ep.asked("replan")
        assert "标题用蓝色" in said and "全部改成红色" not in said
        assert be.withdraw_steer(sess.id, 2) is False              # read: it is part of what was written
        await be.close()

    asyncio.run(run())


def test_a_change_is_taken_back_by_its_number_not_by_its_words(tmp_path):
    async def run():
        ep = Endpoint()
        ep.hold = {1}
        be = _runner(ep, concurrency=1)
        sess = await be.create_session(str(tmp_path))
        await _turn(be, sess, "讲讲光合作用", wait=False)
        await until(lambda: ep.kinds() == ["plan", "page-1"])
        # red, then blue, then red again; the last one is taken back. What is left says blue last
        be.enqueue_steer(sess.id, "全部改成红色", seq=1)
        be.enqueue_steer(sess.id, "标题用蓝色", seq=2)
        be.enqueue_steer(sess.id, "全部改成红色", seq=3)
        assert be.withdraw_steer(sess.id, 3) is True and be.withdraw_steer(sess.id, 3) is False
        ep.go.set()
        evs = await _events(be, sess)
        assert evs[-1].type == "turn_complete"
        said = ep.asked("replan")
        assert said.count("全部改成红色") == 1 and said.index("全部改成红色") < said.index("标题用蓝色")
        await be.close()

    asyncio.run(run())
