"""With the built-in stylesheet a page is written as a content sheet and laid out by the canvas (blocks.py); a
drawing is still a whole HTML page."""

import asyncio

import httpx

from alicization.harness.canvas import blocks, canvas_config
from alicization.harness.canvas.runner import CanvasRunnerBackend
from alicization.harness.canvas.theme import load_theme
from test_canvas_runner import HTML, LLM, Endpoint, _read, _turn

SHEET = "page: content\nkicker: 光合作用入门\ntitle: {t}\nlead: {mark}\n[bullets]\n{t}之一 | 细节 @1\n{t}之二 @2\n[note] 收尾一句\n"


class SheetEndpoint(Endpoint):
    """Answers a page request with a content sheet, or with what ``answer(n, title)`` gives."""

    answer = None

    def _say(self, content) -> httpx.Response:
        if isinstance(content, str) and content.startswith("<!doctype"):
            title = content.split("<title>")[1].split("</title>")[0]
            n = int(self.calls[-1][0].split("-")[1])
            content = (self.answer(n, title) if self.answer else None) or SHEET.format(t=title, mark=self.mark)
        return Endpoint._say(content)


def _themed(ep, css="default") -> CanvasRunnerBackend:
    cv = canvas_config({"enabled": True, "theme_css": css, "runner": {"enabled": True, "llm": LLM, "concurrency": 1}})
    return CanvasRunnerBackend(cv["runner"], libs=["chart"], transport=httpx.MockTransport(ep),
                               theme=load_theme(cv["theme_css"], cv["theme_guide"]))


def test_a_page_is_written_as_a_sheet_laid_out_by_the_canvas_and_changed_as_one(tmp_path):
    async def run():
        ep = SheetEndpoint(titles=["叶绿体", "光反应"])
        be = _themed(ep)
        sess = await be.create_session(str(tmp_path))
        _, evs = await _turn(be, sess, "两页")
        assert evs[-1].type == "turn_complete" and "写好 2 页" in evs[-1].summary
        system = ep.calls[1][1]["messages"][0]["content"]
        assert system.startswith("You write ONE page") and blocks.GUIDE in system and "whole HTML document" in system
        one, two = _read(tmp_path, "page-1.html"), _read(tmp_path, "page-2.html")
        for page, title in ((one, "叶绿体"), (two, "光反应")):
            assert 'class="bk-page' in page and f">{title}</h1>" in page and "收尾一句" in page
            assert "<style" not in page and "<script" not in page          # the look is the stylesheet's alone
            assert blocks.source(page) == SHEET.format(t=title, mark="v1").strip()
        assert one.count("bk-motif") == two.count("bk-motif") == 1           # one decoration for the deck ...
        assert one.split("bk-motif")[1][:40] == two.split("bk-motif")[1][:40]

        # a change: the model is shown the sheet the page was laid out from, not the markup
        ep.replan, ep.calls, ep.mark = (lambda deck: {"change": [{"file": "page-2.html"}]}), [], "v2"
        _, evs = await _turn(be, sess, "[Canvas] What the user asked: 第二页再补充两条要点")
        asked = ep.asked("page-2")
        assert "as the content sheet it was laid out from" in asked and "title: 光反应\nlead: v1" in asked
        assert "bk-page" not in asked and "写好 1 页：光反应" in evs[-1].summary
        assert blocks.source(_read(tmp_path, "page-2.html")).splitlines()[3] == "lead: v2"
        await be.close()
    asyncio.run(run())


def test_a_drawing_is_still_a_whole_page_and_an_empty_sheet_is_no_page(tmp_path):
    async def run():
        ep = SheetEndpoint(titles=["示意图", "空的"])
        ep.answer = lambda n, title: HTML.format(t=title, mark="drawn") if n == 1 else "page: content\n"
        be = _themed(ep)
        sess = await be.create_session(str(tmp_path))
        _, evs = await _turn(be, sess, "两页")
        assert "<h1 data-step='1'>示意图</h1>" in _read(tmp_path, "page-1.html")      # as the model wrote it
        assert blocks.source(_read(tmp_path, "page-1.html")) is None
        assert "page-2.html" not in sorted(p.name for p in tmp_path.iterdir())
        assert ep.kinds().count("page-2") >= 1 and evs[-1].type in ("turn_complete", "turn_error")
        await be.close()
    asyncio.run(run())


def test_a_drawing_with_a_remark_in_front_is_still_the_drawing(tmp_path):
    async def run():
        ep = SheetEndpoint(titles=["示意图"])
        ep.answer = lambda n, title: "好的，这是示意图：\n```html\n" + HTML.format(t=title, mark="drawn") + "\n```"
        be = _themed(ep)
        sess = await be.create_session(str(tmp_path))
        _, evs = await _turn(be, sess, "画一张")
        page = _read(tmp_path, "page-1.html")
        assert page.startswith("<!doctype html>") and "<h1 data-step='1'>示意图</h1>" in page
        assert "bk-page" not in page and "好的" not in page and evs[-1].type == "turn_complete"
        await be.close()
    asyncio.run(run())


def test_a_sheet_about_html_is_still_a_sheet_and_a_remark_alone_is_no_draft(tmp_path):
    sheet = "page: content\ntitle: HTML 文档结构\n[bullets]\n<!doctype html> | 声明 HTML5\n<html> | 根元素\n</html> | 结束\n"

    async def run():
        ep = SheetEndpoint(titles=["HTML 文档结构"])
        ep.answer = lambda n, title: sheet
        be = _themed(ep)
        sess = await be.create_session(str(tmp_path))
        _, evs = await _turn(be, sess, "讲讲 HTML 的结构")
        page = _read(tmp_path, "page-1.html")
        assert evs[-1].type == "turn_complete" and "bk-page" in page and "&lt;!doctype html&gt;" in page
        assert be._is_sheet(sheet) and be._is_sheet("title: T\n") and be._is_sheet("随便几行字\n- 一\n")
        assert not be._is_sheet("好的，这是示意图：\n```html\n<!doctype html><html>") and not be._is_sheet("<!doctype html>")
        assert not be._is_sheet("[HTML]\n<!doctype html><html>") and not be._is_sheet("Title: 剖面\n```html\n<!doctype html>")
        # a sheet with one heading line, or a block name of the model's own, that names the tags in its lines
        assert be._is_sheet("title: 网页的结构\n- 根元素 | 写作 <html>，以 </html> 结束\n- 声明 | <!doctype html>\n")
        assert be._is_sheet("title: 网页的结构\n[overview]\n<html> | 根元素\n<!doctype html> 是声明\n")
        assert be._is_sheet("[text]\n一个最小的网页：\n<!doctype html>\n<html><body></body></html>\n")     # a sample it shows
        assert not be._is_sheet("title: 剖面\n<!doctype html>\n<html lang=\"zh\">\n<head>")
        assert not be._is_sheet("好的：\n  <html>\n<head></head>") and not be._is_sheet("好的：\r\n<!doctype html>\r\n<html>")
        await be.close()
    asyncio.run(run())

    from alicization.harness.canvas import blocks
    assert blocks.begins("title: T\nlead: L") and blocks.begins("```\n[bullets]\n- a") and blocks.begins("\n\npage: cover\n[note]\n")
    assert blocks.begins("[points]\n- a") and blocks.begins("title: T\n[cards]")
    assert not blocks.begins("好的，这是示意图：\n") and not blocks.begins("") and not blocks.begins("<!doctype html>")
    # one line of a sheet says nothing yet; a label in front of a drawing is not a sheet
    assert not blocks.begins("title: T") and not blocks.begins("[HTML]\n<!doctype html>")
    assert not blocks.begins("[Diagram] 剖面\n<!doctype html>") and not blocks.begins("Title: Cross-section\n```html\n<!doctype html>")
    # what has come so far reads as a sheet line by line (a draft may be made of it): one heading line is enough
    assert blocks.opens("title: T\n") and blocks.opens("title: T\n- 一 | 二\n三 | 四\n好的，这") and blocks.opens("```\n1. 一\n")
    assert not blocks.opens("title: T") and not blocks.opens("") and not blocks.opens("好的，这是示意图：\n")
    # ... and a label in front of a drawing does not: a fence, a block name of the model's own, a remark
    assert not blocks.opens("Title: 剖面\n```html\n<!doc") and not blocks.opens("[HTML]\n```html\n")
    assert not blocks.opens("[Diagram] 剖面\n这是地球剖面图：\n<!doc") and not blocks.opens("title: 剖面\n这是地球剖面图：\n")


def test_a_failed_turn_is_said_in_the_users_language_whatever_was_put_around_the_request(tmp_path):
    from alicization.harness.canvas.runner import text_lang
    wrapped = "做一个封面\n\n（ユーザーの発話そのまま・音声認識なので表記ゆれあり：我想做几页PPT，先做封面）"
    assert text_lang(wrapped) == "zh" and text_lang("make a cover\n\n（ユーザーの発話そのまま・音声認識なので表記ゆれあり：a cover please）") == "en"
    assert text_lang("表紙を作って") == "ja"

    async def run():
        ep = SheetEndpoint(titles=["封面"])
        ep.fail = {1}
        be = _themed(ep)
        sess = await be.create_session(str(tmp_path))
        _, evs = await _turn(be, sess, wrapped)
        assert evs[-1].type == "turn_error" and evs[-1].error.startswith("这次没做成")
        await be.close()
    asyncio.run(run())


def test_a_stylesheet_of_ones_own_has_no_layouts_so_pages_stay_html(tmp_path):
    async def run():
        css = tmp_path / "mine.css"
        css.write_text(".box{color:#123456}", encoding="utf-8")
        ep = Endpoint(titles=["一"])
        be = _themed(ep, str(css))
        work = tmp_path / "deck"
        work.mkdir()
        sess = await be.create_session(str(work))
        await _turn(be, sess, "一页")
        assert blocks.GUIDE not in ep.calls[1][1]["messages"][0]["content"]
        assert "<h1 data-step='1'>一</h1>" in _read(work, "page-1.html")
        await be.close()
    asyncio.run(run())


def _sse(*pieces: str, done: bool = True) -> httpx.Response:
    lines = [f'data: {__import__("json").dumps({"choices": [{"delta": {"content": p}}]}, ensure_ascii=False)}\n\n' for p in pieces]
    if done:
        lines += ['data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\n\n', "data: [DONE]\n\n"]
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content="".join(lines).encode("utf-8"))


def test_a_sheet_with_one_heading_line_is_shown_while_it_is_written(tmp_path, monkeypatch):
    import alicization.harness.canvas.runner as runner_mod
    monkeypatch.setattr(runner_mod, "DRAFT_EVERY_S", 0.0)

    class Streamed(SheetEndpoint):
        async def __call__(self, request):
            body = __import__("json").loads(request.content)
            if not body.get("stream"):
                return await super().__call__(request)
            return _sse("title: 网页的结构\n- 根元素 | 写作 <html>\n", "- 声明 | <!doctype html>\n", "- 结束 | </html>\n")

    async def run():
        be = _themed(Streamed(titles=["网页的结构"]))
        sess = await be.create_session(str(tmp_path))
        _, evs = await _turn(be, sess, "一页")
        drafts = [e.extra["html"] for e in evs if e.type == "activity" and e.kind == "draft"]
        assert drafts and "根元素" in drafts[0] and 'class="bk-page' in drafts[0]
        page = _read(tmp_path, "page-1.html")
        assert evs[-1].type == "turn_complete" and "bk-page" in page and "&lt;!doctype html&gt;" in page
        await be.close()
    asyncio.run(run())


def test_a_page_is_shown_while_it_is_written_and_a_broken_stream_is_asked_for_in_one_piece(tmp_path, monkeypatch):
    import alicization.harness.canvas.runner as runner_mod
    monkeypatch.setattr(runner_mod, "DRAFT_EVERY_S", 0.0)                # every piece may be a draft

    class Streamed(SheetEndpoint):
        broken = 0

        async def __call__(self, request):
            body = __import__("json").loads(request.content)
            if not body.get("stream"):
                return await super().__call__(request)
            assert body["messages"][0]["content"].startswith("You write ONE page")    # only pages are streamed
            self.calls.append(("stream", body))
            if self.broken:
                self.broken -= 1
                return _sse("page: content\ntitle: 叶绿", done=False)                  # ends before it is done
            return _sse("page: con", "tent\ntitle: 叶绿体\nlead: 第一句\n[bullets]\n光反应 | 在类囊体膜上\n暗反", "应 | 在基质里\n")

    async def run():
        ep = Streamed(titles=["叶绿体"])
        be = _themed(ep)
        sess = await be.create_session(str(tmp_path))
        _, evs = await _turn(be, sess, "一页")
        drafts = [e.extra for e in evs if e.type == "activity" and e.kind == "draft"]
        assert drafts and all(d["file"] == "page-1.html" for d in drafts)
        assert [d["seq"] for d in drafts] == sorted(d["seq"] for d in drafts)
        # laid out from the lines that have come: the heading first, then the first point; never half a line
        assert len(drafts) == 2                                           # ("page: con" alone is nothing to show)
        assert "叶绿体" in drafts[0]["html"] and 'class="bk-page' in drafts[0]["html"]
        assert "光反应" in drafts[0]["html"] and "暗反" not in drafts[0]["html"]
        assert "暗反应" in drafts[1]["html"]
        assert all("<script" not in d["html"] and "data-alice-theme" in d["html"] for d in drafts)
        page = _read(tmp_path, "page-1.html")
        assert "暗反应" in page and "在基质里" in page and evs[-1].type == "turn_complete"

        # the stream breaks off: the page is asked for once more, in one piece, and the turn goes on
        ep2 = Streamed(titles=["叶绿体"])
        ep2.broken = 1
        work = tmp_path / "again"
        work.mkdir()
        be2 = _themed(ep2)
        sess2 = await be2.create_session(str(work))
        _, evs2 = await _turn(be2, sess2, "一页")
        assert ep2.kinds() == ["plan", "stream", "page-1"] and evs2[-1].type == "turn_complete"
        assert 'class="bk-page' in _read(work, "page-1.html")
        await be.close()
        await be2.close()
    asyncio.run(run())
