"""What a real session showed: pages longer than the bounded copy of a tool's input were asked about whatever
the setting said, and the reply model answered a permission request on a complaint about being asked."""
from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace

import pytest

from alicization.harness.backends.describe import MAX_INPUT_CHARS, permission_details
from alicization.harness.backends.types import BackendSession
from alicization.harness.canvas.hub import CanvasHub
from alicization.harness.canvas.artifacts import CONTRACT, scoped_write
from alicization.harness.consent import spoken_decision
from alicization.harness.runtime import HarnessRuntime


def test_a_page_longer_than_the_kept_copy_of_its_input_is_still_a_write_in_its_own_directory(tmp_path):
    hub = CanvasHub({"enabled": True, "auto_allow_scoped_writes": True}, root=str(tmp_path / "ws" / "canvas"),
                    store_dir=str(tmp_path / "store"))
    _b, cdir = hub.create("u1", "atask-1-aa", "Deck")
    page = "<html>" + "x" * (MAX_INPUT_CHARS + 4000) + "</html>"
    session = BackendSession("s", "fake", cdir)

    def ask(raw, **more):
        call = {"toolCallId": "t1", "kind": "edit", "rawInput": raw, **more}
        det = permission_details(call, session_cwd=cdir)
        return det, hub.permission_policy(session, det, call)

    full = os.path.join(cdir, "page-1.html")
    det, verdict = ask({"file_path": full, "content": page})
    assert det.incomplete and not scoped_write(det, cdir)            # the bounded copy alone proves nothing
    assert verdict == "allow"
    assert ask({"file_path": "page-1.html", "content": page})[1] == "allow"
    assert ask(json.dumps({"file_path": full, "content": page}))[1] == "allow"          # the input as a string
    assert ask({"file_path": full, "content": page}, locations=[{"path": full}])[1] == "allow"

    outside = str(tmp_path / "elsewhere.html")
    for raw, more in (
        ({"file_path": outside, "content": page}, {}),
        ({"file_path": "../x.html", "content": page}, {}),
        ({"file_path": full, "content": page, "also": outside}, {}),                 # a key that is not known
        ({"file_path": full, "content": page, "destination": outside}, {}),
        ({"file_path": full, "content": page, "cwd": str(tmp_path)}, {}),
        ({"file_path": full, "content": page, "command": "rm -rf /"}, {}),
        ({"file_path": full, "content": page}, {"locations": [{"path": outside}]}),
        ({"file_path": full, "content": page}, {"locations": ["x"]}),
        ({"file_path": full, "content": page}, {"command": "rm -rf /"}),
        ({"file_path": full, "content": page}, {"kind": "execute"}),
        ("not json " + page, {}),
    ):
        assert ask(raw, **more)[1] is None, (str(raw)[:80], more)

    hub.cfg["auto_allow_scoped_writes"] = False
    assert ask({"file_path": full, "content": page})[1] is None


def test_the_rules_ask_for_light_pages_and_no_commands():
    assert "never more than 12 KB" in CONTRACT and "Run no command" in CONTRACT


@pytest.mark.parametrize("said, means", [
    ("怎么一直要权限啊？还没做好吗？", None), ("怎么一直要全线啊？还没做好吗？", None), ("啊，改权限了。", None),
    ("这也太慢了吧！", None), ("可以吗？", None), ("行不行", None), ("好慢啊", None), ("对了，第二页呢", None), ("", None),
    ("可以，算了不要了", None), ("is it okay?", None), ("いいですか", None),
    ("可以的，同意了。", "allow"), ("允许。", "allow"), ("嗯，好吧。", "allow"), ("嗯", "allow"), ("没问题", "allow"),
    ("Yes, go ahead.", "allow"), ("はい、どうぞ", "allow"),
    ("不行", "deny"), ("不行不行", "deny"), ("别弄了", "deny"), ("no, don't", "deny"), ("だめ", "deny"),
])
def test_what_the_words_themselves_say(said, means):
    assert spoken_decision(said) == means


def test_a_complaint_about_being_asked_does_not_answer_the_request():
    async def go():
        sent = []

        class Backend:
            async def respond_permission(self, request_id, decision):
                sent.append((request_id, decision))
                return SimpleNamespace(status="delivered")

        rt = SimpleNamespace(permissions={"perm-1": SimpleNamespace(received_at=10.0, task_id=None)},
                             agent_host=None, backend=Backend(), user_id="u1")

        def turn(words, started=20.0):
            return SimpleNamespace(real_user_turn=True, turn_started_at=started, user_text=words, turn_text="")

        async def answer(decision, words, **kw):
            return await HarnessRuntime.resolve_permission(rt, "perm-1", decision, "voice", turn(words, **kw))

        r = await answer("allow", "怎么一直要权限啊？还没做好吗？")
        assert r["status"] == "rejected" and "did not say" in r["error"] and not sent
        assert (await answer("deny", "这也太慢了吧！"))["status"] == "rejected" and not sent
        assert (await answer("allow", "不行"))["status"] == "rejected" and not sent      # the words say the opposite
        assert (await answer("allow", "可以的", started=5.0))["status"] == "rejected"     # said before it was asked
        try:
            await answer("allow", "可以的，同意了。")
        except AttributeError:
            pass                                      # (what follows a delivered answer is not this stand-in's)
        assert sent == [("perm-1", "allow")]
    asyncio.run(go())


def test_an_answer_given_on_the_panel_is_known_to_the_reply_model():
    def runtime(tell=True):
        now = [100.0]
        rt = SimpleNamespace(permissions={"perm-1": SimpleNamespace(title="write page-2.html", received_at=10.0, task_id=None)},
                             background_agents_cfg={"tell_panel_answers": tell}, _answered={}, clock=lambda: now[0],
                             agent_host=None, user_id="u1")
        rt._panel_answers = lambda: HarnessRuntime._panel_answers(rt)
        return rt, now

    async def ask(rt):
        ctx = SimpleNamespace(real_user_turn=True, turn_started_at=200.0, user_text="可以", turn_text="")
        return await HarnessRuntime.resolve_permission(rt, "perm-1", "allow", "voice", ctx)

    async def go():
        rt, now = runtime()
        HarnessRuntime._note_answer(rt, "perm-1", "deny", "panel")
        del rt.permissions["perm-1"]                                    # answered: the request itself is gone
        r = await ask(rt)
        assert (r["status"], r["decision"], r["answered_by"]) == ("already_answered", "deny", "panel")
        # the next turn of the user is told once, in its reply language; the turn after it is not
        line = HarnessRuntime._answered_line(rt, "zh", "t7")
        assert line and "write page-2.html" in line
        assert HarnessRuntime._answered_line(rt, "zh", "t7") == line and HarnessRuntime._answered_line(rt, "zh", "t8") is None
        assert HarnessRuntime._answered_line(rt, "zh", None) is None       # (a turn the system begins uses none up)
        now[0] += 301.0                                                    # ... and after a while it is no news at all
        assert (await ask(rt))["status"] == "not_found"

        # an answer given by voice is the reply model's own call: not kept. Nor is any with the setting off
        rt, _ = runtime()
        HarnessRuntime._note_answer(rt, "perm-1", "allow", "voice")
        del rt.permissions["perm-1"]
        assert (await ask(rt))["status"] == "not_found"
        rt, _ = runtime(tell=False)
        HarnessRuntime._note_answer(rt, "perm-1", "allow", "panel")
        del rt.permissions["perm-1"]
        assert (await ask(rt))["status"] == "not_found" and HarnessRuntime._answered_line(rt, "zh", "t7") is None
    asyncio.run(go())
