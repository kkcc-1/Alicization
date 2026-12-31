"""A reply that says the page is being made and calls nothing (harness/canvas/promise.py)."""

import pytest

from alicization.harness.canvas.promise import promised


@pytest.mark.parametrize("reply, user", [
    ("好呀，我先帮你把封面做出来。好嘞，我来给你做封面！", "你先把封面做出来吧。"),
    ("好嘞，这就给你做故事开端那一页。", "接着做下一页，讲讲故事的开端。"),
    ("好，我来补两条。", "第二页再补充两条要点。"),
    ("好呀，这就做第三页。", "做第三页。"),
    ("好嘞，马上安排这三张地图。", "再加三页，分别画蒙德、璃月、稻妻的示意地图。"),
    ("好嘞，这就去画。", "再加五页示意地图"),
    ("はい、表紙を作りますね。", "まず表紙を作って。"),
    ("わかりました、すぐに追加します。", "三ページ目を足して。"),
    ("表紙を作っておきますね。", "表紙を作って"),
    ("すぐ表紙を作りますからね！", "表紙を作って"),
    ("Sure, I'll add that slide now.", "add a slide about the moons"),
    ("Sure, I'll be happy to make that cover slide for you!", "make a cover slide"),
    # a "no" in another clause, or one that says which thing is meant, takes nothing back
    ("没问题，我这就帮你做封面！", "做个封面。"),
    ("没问题我这就做封面", "做个封面"),
    ("不好意思，我马上改第二页。", "第二页改一下。"),
    ("好的，我这就做一页未来科技的封面。", "做一页未来科技的封面。"),
    ("好的，我这就把不需要的内容删掉。", "把第二页不需要的内容删掉"),
    ("好的，我这就帮你把不够清楚的图表改一下。", "图表不够清楚，改一下"),
    ("好的，我这就给你做封面，要是不合适我再改！", "做个封面"),
    ("好的，这就帮你做封面，用不了几秒就能生成好！", "做个封面"),
    ("No problem, I'll make that slide right away.", "make a slide about the moons"),
    ("Don't worry, I'll fix the cover.", "can you fix the cover"),
    ("Sure, I'll make that slide, it won't take long to build.", "make a slide"),
    ("すみません、すぐに表紙を直しますね。", "表紙を直して。"),
    ("はい、スライドの要点が足りなくなっているので追加しますね。", "要点を足して"),
    # the ways a spoken commitment ends, and what it points back to
    ("好的，我这就把标题改了。", "把第二页标题改一下"),
    ("好的，我这就帮你把第二页删了。", "把第二页删了"),
    ("好的，我这就开始做了！", "做个封面"),
    ("好呀，我这就把封面做出来啦！", "把封面做出来"),
    ("好的，我这就把刚才那页改一下。", "刚才那页再改改"),
    ("好的，我这就把写好了的封面调整一下。", "封面再调整一下"),
    # a request put as a question, or after a word that takes something else back
    ("好的，我马上给你加一页。", "可以再加一页吗"),
    ("好，我这就加。", "能不能再加一页讲璃月"),
    ("好的，这就加一页。", "算了，还是加一页吧"),
])
def test_asked_for_and_said_to_be_under_way(reply, user):
    assert promised(reply, user)


@pytest.mark.parametrize("reply, user", [
    ("好，第三页做什么主题？你说个方向我就开做。", "做第三页。"),                 # asks first
    ("表紙を作りましょうか。", "表紙を作って"),
    ("", "做第三页。"), ("好，我来做。", ""),
    # she says she will not, cannot, has, or could
    ("好的，我先不改封面了。", "改一下封面"),
    ("好的，我先不把第二页改掉了。", "第二页改掉"),
    ("好的，目前无法帮你生成这张图表，稍等我看看原因。", "生成一张图表"),
    ("好的，我先给你做的这页不改了。", "这页再改改"),
    ("封面已经给你做好了哦。", "把封面做出来"),
    ("封面给你做好啦，已经出现在画面上咯。", "把封面做出来"),
    ("我可以帮你加一页哦。", "加一页讲璃月"),
    ("I cannot make that slide right away.", "make a slide"),
    ("I will be unable to make that slide right away.", "make a slide"),
    ("I will not change the slide.", "change the slide"),
    ("I'll make no changes to the cover.", "change the cover"),
    ("わかりました、このページは作らないでおきます。", "このページを作って"),
    ("わかりました、表紙は変えません。", "表紙を変えて"),
    ("表紙はもう作りました。", "表紙を作って"),
    # the user asked for no page work: taken back, asked about, or something else altogether
    ("那这页就不用再加内容了。", "这页不用加了。"),
    ("好，我先不给第二页加内容了。", "第二页先别加了。"),
    ("好的，我马上取消第二页的生成。", "取消第二页的生成"),
    ("好的，我马上把第二页的生成取消。", "取消第二页的生成。"),
    ("好的，我这就帮你把封面的生成停掉。", "把封面生成停了吧"),
    ("好的，这页无需再修改，我这就帮你继续讲。", "这页不用改了"),
    ("好的，我马上给你改。", "第二页改了吗"),
    ("OK, I won't change the cover.", "leave the cover"),
    ("Sure, I'll keep the cover as is; no need to change it.", "keep the cover"),
    ("I don't think we need to make a new slide right away.", "do we need a slide"),
    ("わかりました、追加しなくて大丈夫ですよ、このまま進めますね。", "表紙は追加しなくていいよ"),
    ("わかりました、表紙の追加はやめておきますね。", "表紙はやめて"),
    ("わかりました、このページの作成は中止しますね。", "このページはやめて"),
    ("わかりました、表紙は追加する必要がないので、そのままにしますね。", "表紙はいらない"),
    ("这一页讲的是蒙德的故事，主角是温迪。", "这一页讲了什么？"),
    ("好，我来给你讲讲这一页。", "把这一页讲给我听。"),
    ("好呀，我来帮你查一下明天的天气。", "明天天气怎么样？"),
    ("哈哈，谢谢夸奖！", "这页做得真好。"),
    ("好的，这就帮你换到下一页。", "下一页。"),                                     # turning a page is not making one
    ("好的，我这就把画布收起来。", "把画布收起来"),
    ("好的，我马上把它放到画面上。", "把第二页放出来"),
    ("我这就给你加油打气，这页做得很棒。", "这页怎么样"),
    ("Sure, I'll put the slide away.", "hide the slide"),
    ("That page is about the moons.", "what's on this page?"),
    ("そのページは光合成の説明です。", "このページは何？"),
    # a reply that only sounds like a commitment, to words that asked for something else
    ("没关系，我来帮你弄明白！", "这一页的图表我没看懂"),
    ("好，我来给你做个总结！", "帮我总结一下这几页PPT"),
    ("好的，我来给你念一下这一页写的字。", "帮我读一下这一页"),
    ("このページには光合成の仕組みが書いてありますよ。", "このページは何？"),
    ("このページに書いてあることを説明しますね。", "このページを説明して"),
    ("この図には葉緑体の構造を描いています。", "この図について教えて"),
    ("I'm just making sure you can see the slide.", "Can you see the slide?"),
])
def test_not_both_asked_for_and_under_way(reply, user):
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
    c = _Controller("继续做下一页。", board=NS(task_ids=["task-1"]))
    assert c._canvas_promised_call(_resp("好的，我这就继续做下一页。"), none) is not None
    # the words were a stop and nothing else: nothing to hand over, whatever they and her answer sound like
    c = _Controller("停，做封面的那个。", board=NS(task_ids=["task-1"]))
    c.harness.stop_of = {"t3": {"kind": "bare", "phrase": "停"}}.get
    assert c._canvas_promised_call(_resp("好的，我马上帮你改。"), none) is None
    c = _Controller("算了，还是加一页吧。", board=NS(task_ids=["task-1"]))            # ... a stop, and then a request
    c.harness.stop_of = {"t3": {"kind": "redirect", "rest": "还是加一页吧"}}.get
    assert c._canvas_promised_call(_resp("好的，我马上帮你加。"), none) is not None
    # a response that has no harness state is left alone
    r = _resp("好呀，这就做第三页。")
    r.harness = None
    assert _Controller("做第三页。")._canvas_promised_call(r, none) is None
