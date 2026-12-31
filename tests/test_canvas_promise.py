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
    # a "no" that says which thing is meant, or that stands in another clause, takes nothing back
    ("好的，我这就把不需要的内容删掉。", "把第二页不需要的内容删掉"),
    ("好的，我这就帮你把不够清楚的图表改一下。", "图表不够清楚"),
    ("好的，我这就给你做封面，要是不合适我再改！", "做个封面"),
    ("好的，这就帮你做封面，用不了几秒就能生成好！", "做个封面"),
    ("没问题我这就做封面", "做个封面"),
    ("はい、すぐに作成して間もなくお見せしますね。", "表紙を作って"),
    ("はい、スライドの要点が足りなくなっているので追加しますね。", "要点を足して"),
    ("表紙を作っておきますね。", "表紙を作って"),
    ("Sure, I'll make that slide, it won't take long to build.", "make a slide"),
    ("Sure, I'll fix what doesn't look right and update the slide.", "fix the slide"),
    ("I\u2019m adding the slide now.", "add a slide"),
    ("好嘞，马上安排这三张地图。", "再加三页，分别画蒙德、璃月、稻妻的示意地图。"),
    ("好嘞，这就去画。", "再加五页示意地图"),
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
    # taken back or refused in words other than a plain "not"
    ("好的，我马上取消第二页的生成。", "取消第二页的生成"),
    ("好的，这页无需再修改，我这就帮你继续讲。", "这页不用改了"),
    ("好的，目前无法帮你生成这张图表，稍等我看看原因。", "生成一张图表"),
    ("わかりました、表紙の追加はやめておきますね。", "表紙はやめて"),
    ("わかりました、このページの作成は中止しますね。", "このページはやめて"),
    ("わかりました、表紙は追加する必要がないので、そのままにしますね。", "表紙はいらない"),
    ("Sure, I'll keep the cover as is; no need to change it.", "keep the cover"),
    ("I will be unable to make that slide right away.", "make a slide"),
    ("I don't think we need to make a new slide right away.", "do we need a slide"),
    ("I will not change the slide.", "leave the slide"),
    # said as done, an offer, a word that only looks like a making verb
    ("封面已经给你做好了哦。", "封面做好了吗"),
    ("封面给你做好啦，已经出现在画面上咯。", "封面呢"),
    ("我可以帮你加一页哦。", "这个PPT还缺什么"),
    ("好的，我这就把画布收起来。", "把画布收起来"),
    ("好的，我马上把它放到画面上。", "把第二页放出来"),
    ("表紙はもう作りました。", "表紙は？"),
    ("我这就给你加油打气，这页做得很棒。", "这页怎么样"),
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
    # the words only took something back: nothing to hand over, whatever her answer sounds like
    c = _Controller("取消第二页的生成。", board=NS(task_ids=["task-1"]))
    c.harness.stop_of = {"t3": {"kind": "bare", "phrase": "取消"}}.get
    assert c._canvas_promised_call(_resp("好的，我马上帮你改。"), none) is None
    c.harness.stop_of = {"t3": {"kind": "redirect", "rest": "还是加一页吧"}}.get     # ... and asked for something
    assert c._canvas_promised_call(_resp("好的，我马上帮你加。"), none) is not None
    # a response that has no harness state is left alone
    r = _resp("好呀，这就做第三页。")
    r.harness = None
    assert _Controller("做第三页。")._canvas_promised_call(r, none) is None
