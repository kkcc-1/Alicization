"""A reply that says the page is being made and calls nothing (harness/canvas/promise.py)."""

import pytest

from alicization.harness.canvas.promise import promised


@pytest.mark.parametrize("reply, user", [
    ("好呀，我先帮你把封面做出来。好嘞，我来给你做封面！", "我想做几页讲原神故事的PPT，你先把封面做出来吧。"),
    ("好嘞，这就给你做故事开端那一页。", "接着做下一页，讲讲故事的开端。"),
    ("好，我来补两条。", "第二页再补充两条要点。"),
    ("好呀，这就做第三页。", "做第三页。"),
    ("はい、表紙を作りますね。", "まず表紙を作って。"),
    ("わかりました、すぐに追加します。", "三ページ目を足して。"),
    ("Sure, I'll add that slide now.", "add a slide about the moons"),
    ("没问题，我这就帮你做封面！", "做个封面。"),                                   # a "no" that is not about the making
    ("不好意思，我马上改第二页。", "第二页改一下。"),
    ("好的，我这就做一页未来科技的封面。", "做一页未来科技的封面。"),
    ("No problem, I'll make that slide right away.", "make a slide about the moons"),
    ("Don't worry, I'll fix the cover.", "the cover looks off"),
    ("すみません、すぐに表紙を直しますね。", "表紙を直して。"),
])
def test_a_commitment_to_page_work(reply, user):
    assert promised(reply, user)


@pytest.mark.parametrize("reply, user", [
    ("好，第三页做什么主题？你说个方向我就开做。", "做第三页。"),                 # asks first
    ("这一页讲的是蒙德的故事，主角是温迪。", "这一页讲了什么？"),                  # talks about a page
    ("好，我来给你讲讲这一页。", "把这一页讲给我听。"),                            # reading it out is not page work
    ("好呀，我来帮你查一下明天的天气。", "明天天气怎么样？"),                      # work, but not on the canvas
    ("哈哈，谢谢夸奖！", "这页做得真好。"),
    ("", "做第三页。"), ("好，我来做。", ""),
    ("好的，我先不改封面了。", "别改封面了。"),                                     # says it will not
    ("那这页就不用再加内容了。", "这页不用加了。"),
    ("OK, I won't change the cover.", "leave the cover"),
    ("好的，我先不把第二页改掉了。", "别改第二页了。"),
    ("好，我先不给第二页加内容了。", "第二页先别加了。"),
    ("I cannot make that slide right away.", "make a slide"),
    ("わかりました、追加しなくて大丈夫ですよ、このまま進めますね。", "表紙は追加しなくていいよ"),
    ("わかりました、このページは作らないでおきます。", "このページは作らなくていい"),
    ("好的，这就帮你换到下一页。", "下一页。"),                                     # turning a page is not making one
    ("Sure, I'll put the slide away.", "hide the slide"),
    ("わかりました、表紙は変えません。", "表紙はそのままで。"),
    ("そのページは光合成の説明です。", "このページは何？"),
    ("That page is about the moons.", "what's on this page?"),
])
def test_not_a_commitment(reply, user):
    assert not promised(reply, user)


# ---- the call the controller makes in her place (core/canvas_hooks.py) ---------------------------------------

from types import SimpleNamespace as NS  # noqa: E402

from alicization.core.canvas_hooks import CanvasHooks  # noqa: E402


class _Controller(CanvasHooks):
    def __init__(self, heard, board=None, state="done"):
        self.logged = []
        self.session = NS(log=lambda kind, **kw: self.logged.append((kind, kw)))
        self.commands = {}                                           # turn id -> what a spoken command did
        self.harness = NS(canvas_on=True, canvas_session=NS(
            shown=lambda: board, command_of=self.commands.get))
        self._harness_user_transcript_state = lambda turn_id: (state, heard)


def _resp(*said, kind="user", **harness):
    return NS(kind=kind, turn_id="t3", response_id="r1", harness={"mark": 0, **harness},
              clauses=[NS(text=s) for s in said])


def test_the_users_words_are_handed_over_when_the_reply_only_said_so():
    none = NS(tool_calls=[], cancelled=False)
    c = _Controller("我想做几页讲原神故事的PPT，你先把封面做出来吧。")
    r = _resp("好呀，我先帮你把封面做出来。", "好嘞，我来给你做封面！")
    call = c._canvas_promised_call(r, none)
    assert call["name"] == "handoff" and call["id"].startswith("call_")
    assert call["arguments"] == {"instruction": "我想做几页讲原神故事的PPT，你先把封面做出来吧。", "deliverable": "canvas"}
    assert c.logged[0][0] == "harness.promised_call" and r.harness["promised_call"] is True
    assert c._canvas_promised_call(r, none) is None                         # once a reply

    # a canvas is on the screen: the words go to it, as a change
    c = _Controller("第二页再补充两条要点。", board=NS(task_ids=["task-1", "task-4"]))
    assert c._canvas_promised_call(_resp("好，我来补两条。"), none)["arguments"] == {
        "instruction": "第二页再补充两条要点。", "task_id": "task-4"}

    # not hers to make: the call was made, the round was not a reply to the user, the tools were not offered,
    # the words are not in yet, the canvas is off
    c = _Controller("做第三页。")
    assert c._canvas_promised_call(_resp("好呀，这就做第三页。"), NS(tool_calls=[{"name": "handoff"}], cancelled=False)) is None
    assert c._canvas_promised_call(_resp("好呀，这就做第三页。", kind="notification"), none) is None
    assert c._canvas_promised_call(_resp("好呀，这就做第三页。", brain_no_tools=True), none) is None
    assert _Controller("做第三页。", state="pending")._canvas_promised_call(_resp("好呀，这就做第三页。"), none) is None
    c.harness.canvas_on = False
    assert c._canvas_promised_call(_resp("好呀，这就做第三页。"), none) is None

    # a spoken page command has acted on these words: her "I'll take it out" confirms that, and is no call
    c = _Controller("删掉这一页。", board=NS(task_ids=["task-1"]))
    c.commands["t3"] = {"action": "delete_pending"}
    assert c._canvas_promised_call(_resp("好的，我这就帮你删掉这一页。"), none) is None
    # ... and with no command having acted (spoken commands off; 「继续」 with no walkthrough to go on with), the
    # words are a request like any other
    c = _Controller("删掉这一页。", board=NS(task_ids=["task-1"]))
    assert c._canvas_promised_call(_resp("好的，我这就帮你删掉这一页。"), none) is not None
    c = _Controller("继续。", board=NS(task_ids=["task-1"]))
    assert c._canvas_promised_call(_resp("好的，我这就继续做下一页。"), none) is not None
    # a response that has no harness state is left alone
    r = _resp("好呀，这就做第三页。")
    r.harness = None
    assert _Controller("做第三页。")._canvas_promised_call(r, none) is None
