"""CPU tests for the computer-use executor (``alicization.harness.cua``).

Everything runs on scripted screens (``ReplayComputer``) and a scripted model (an ``httpx.MockTransport`` that
answers from a queue): the machine, the action space, the model adapter, the risk gate, the step loop with its
confirmations, budgets and stops, the contract with ``AgentTaskHost``, and the development command.

Run without GPU or network:
    PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_cua.py' -v
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import dataclasses
import hashlib
import io
import json
import os
import tempfile
import time
import unittest
from typing import Any
from unittest import mock

import httpx

from alicization.harness.agent_host import AgentTaskHost
from alicization.harness.backends import BackendRegistry
from alicization.harness.backends.types import BackendAdaptor, PermissionDetails, PermissionOption
from alicization.harness.cua import NAME, RunnerSettings
from alicization.harness.cua.__main__ import EXPECT_DONE
from alicization.harness.cua.__main__ import main as cli_main
from alicization.harness.cua import keys as keys_module
from alicization.harness.cua.actions import (describe_frame, describe_windows, index_elements, index_windows,
                                             not_there, offered, parse_decision, path_key, pick_title, tool_specs)
from alicization.harness.cua import runner as runner_module
from alicization.harness.cua.model import (COORD_RULES, EXPECT_RULE, RULES, VERIFY_RULES, CuaModel, ModelError,
                                           Profile, cached_tokens, rules)
from alicization.harness.cua.replay import ReplayComputer, load_scenario
from alicization.harness.cua.risk import COMMIT, NAVIGATE, OBSERVE, REFUSED, REJECTED, classify
from alicization.harness.cua.runner import (CuaRunnerBackend, _asked, _key, _plain, _reaim, _same_screen,
                                            _same_target, _Typed)
from alicization.harness.cua.types import (ACTION_KINDS, ALL_KINDS, BASE_KINDS, MOST_LISTED, NOT_FOUND, STALE_FRAME,
                                           UNSUPPORTED, USER_BUSY, Action, ActionResult, Computer, ComputerError,
                                           ComputerPaused, ComputerStatus, Element, Observation, Rect, Window,
                                           frame_faulty, kinds_of, promises_pause)
from alicization.harness.llm import ChatClient

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "cua")
LLM = {"base_url": "http://model.test/v1", "model": "test-model"}
SCREEN = {"width": 1000, "height": 800}


def scenario() -> dict[str, Any]:
    """home -[click Open form]-> form -[type "hello" into Message]-> typed -[click Send]-> sent (the goal)."""
    home = [{"id": "open", "role": "button", "name": "Open form", "rect": [100, 100, 200, 50]},
            {"id": "search", "role": "search field", "name": "Search", "rect": [400, 20, 300, 30]}]
    form = [{"id": "msg", "role": "text area", "name": "Message", "rect": [100, 200, 400, 100]},
            {"id": "send", "role": "button", "name": "Send", "rect": [100, 320, 120, 40]},
            {"id": "send_icon", "role": "image", "name": "", "rect": [110, 330, 20, 20]},
            {"id": "pw", "role": "secure text field", "name": "Password", "rect": [100, 400, 300, 30],
             "secure": True},
            {"id": "back", "role": "button", "name": "Back", "rect": [10, 10, 60, 30]}]
    back = {"action": "click", "target": "back", "goto": "home"}
    return {"name": "demo", "task": "Send hello.", "start": "home", "goal_states": ["sent"], "states": {
        "home": {**SCREEN, "app": "Demo", "title": "Home", "elements": home,
                 "on": [{"action": "click", "target": "open", "goto": "form"}]},
        "form": {**SCREEN, "elements": form,
                 "on": [{"action": "type", "target": "msg", "text_contains": "hello", "goto": "typed"}, back]},
        "typed": {**SCREEN, "elements": form, "on": [{"action": "click", "target": "send", "goto": "sent"}, back]},
        "sent": {**SCREEN, "elements": [{"id": "ok", "role": "text", "name": "Sent", "rect": [100, 100, 99, 30]}]},
    }}


def call(name: str, **args: Any) -> dict[str, Any]:
    return {"id": "call-1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


OPEN = call("click", element="e1", note="open the form")
WRITE = call("type_text", element="e1", text="hello world", note="write the message")
SEND = call("click", element="e2", note="send it", progress="The message is written.")
DONE = call("done", summary="Sent the message.")
YES, NO = {"complete": True, "reason": "the screen shows it"}, {"complete": False, "reason": "nothing was sent"}


class Script:
    """A model endpoint that answers decisions and checks from two queues and keeps every request body."""

    def __init__(self, decisions: Any = (), checks: Any = ()):
        self.decisions, self.checks, self.bodies = list(decisions), list(checks), []

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        deciding = "tools" in body
        queue = self.decisions if deciding else self.checks
        item = queue.pop(0) if queue else (call("fail", reason="the script ran out") if deciding else YES)
        if callable(item):
            item = await item()
        if isinstance(item, httpx.Response):
            return item
        if deciding:
            message = {"role": "assistant", "content": None,
                       "tool_calls": item if isinstance(item, list) else [item]}
        else:
            message = {"role": "assistant", "content": item if isinstance(item, str) else json.dumps(item)}
        return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                                         "model": "test-model"})

    def text_of(self, i: int) -> str:
        """The text the model was shown in request ``i``."""
        return "".join(p.get("text", "") for p in self.bodies[i]["messages"][-1]["content"])


async def stall() -> Any:
    await asyncio.sleep(30)


async def slow_send() -> Any:
    await asyncio.sleep(0.05)
    return SEND


def make(script: Script, computer: ReplayComputer | None = None, settings: dict[str, Any] | None = None,
         **kw: Any) -> tuple[CuaRunnerBackend, ReplayComputer]:
    computer = computer or ReplayComputer(scenario())
    cfg = RunnerSettings.from_mapping({"settle_s": 0, "pause_poll_s": 0.01, **(settings or {})})
    return CuaRunnerBackend(computer, LLM, settings=cfg, transport=script.transport(), **kw), computer


async def begin(backend: CuaRunnerBackend, text: str = "Send hello.", session: Any = None) -> tuple[Any, Any, Any]:
    """A session, a reader of its events, and the receipt of a prompt, in the order the host does it: the reader
    is made before the prompt, so it sees the whole turn."""
    session = session or await backend.create_session()
    stream = backend.events(session)
    return session, stream, await backend.prompt(session, text)


async def turn(backend: CuaRunnerBackend, session: Any = None, text: str = "Send hello.",
               answer: Any = None) -> tuple[Any, list[Any]]:
    """Prompt and collect the turn's events. ``answer``: what to say to a confirmation ("allow" / "deny"), or a
    function of the request event that does something and may return that word."""
    session, stream, receipt = await begin(backend, text, session)
    assert receipt.status == "accepted", receipt
    events: list[Any] = []

    async def collect() -> None:
        async for ev in stream:
            events.append(ev)
            if asks(ev) and answer is not None:
                word = answer(ev) if callable(answer) else answer
                if asyncio.iscoroutine(word):
                    word = await word
                if isinstance(word, str):
                    await backend.respond_permission(ev.request_id, word)
            if ended(ev):
                return

    await asyncio.wait_for(collect(), 10)
    await asyncio.sleep(0.01)
    assert stream.queue.empty(), "something came after the terminal event"
    await stream.aclose()
    return session, events


def types(events: list[Any]) -> list[str]:
    return [e.type for e in events]


async def following(stream: Any, until: Any) -> list[Any]:
    """The events of a stream up to and including the first one that ``until`` holds for."""
    events: list[Any] = []
    while not events or not until(events[-1]):
        events.append(await asyncio.wait_for(stream.__anext__(), 5))
    return events


def ended(ev: Any) -> bool:
    return ev.type in ("turn_complete", "turn_error")


def asks(ev: Any) -> bool:
    return ev.type == "permission_request"


class ReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_fixtures_load_and_their_scripted_actions_reach_the_goal(self):
        walks = {
            "settings_dark_mode": [("click", "nav_appearance", None), ("click", "toggle_dark", None)],
            "feedback_send": [("click", "nav_feedback", None), ("type", "message", "The app is great"),
                              ("click", "send", None)],
        }
        for name, walk in walks.items():
            machine = ReplayComputer(os.path.join(FIXTURES, name))
            self.assertIsInstance(machine, Computer)
            obs = await machine.observe()
            with open(os.path.join(FIXTURES, name, "home.png"), "rb") as fh:
                self.assertEqual(obs.image, fh.read())
            self.assertEqual((obs.width, obs.height, obs.mime), (1280, 800, "image/png"))
            self.assertTrue(obs.elements and machine.scenario.task)
            for kind, target, text in walk:
                self.assertFalse(machine.goal_reached)
                obs = await machine.observe()
                ref = next(e.ref for e in obs.elements if e.ref.endswith(":" + target))
                (res,) = await machine.act([Action(kind, element=ref, text=text)], obs.frame_id)
                self.assertTrue(res.ok)
            self.assertTrue(machine.goal_reached, name)

    async def test_an_element_and_a_point_inside_it_follow_the_same_transition(self):
        by_ref, by_point = ReplayComputer(scenario()), ReplayComputer(scenario())
        obs = await by_ref.observe()
        await by_ref.act([Action("click", element=obs.elements[0].ref)], obs.frame_id)
        obs = await by_point.observe()
        await by_point.act([Action("click", point=(150, 120))], obs.frame_id)
        self.assertEqual((by_ref.state, by_point.state), ("form", "form"))
        obs = await by_point.observe()
        await by_point.act([Action("type", point=(120, 220), text="well, HELLO there")], obs.frame_id)
        self.assertEqual(by_point.state, "typed")

    def test_a_scenario_that_refers_to_something_missing_is_refused_at_load(self):
        def broken(change: Any) -> dict[str, Any]:
            data = scenario()
            change(data)
            return data

        cases = {
            "start state": lambda d: d.update(start="nowhere"),
            "unknown state": lambda d: d["states"]["home"]["on"][0].update(goto="nowhere"),
            "not an element": lambda d: d["states"]["home"]["on"][0].update(target="ghost"),
            "is missing": lambda d: d["states"]["home"].update(image="no-such-file.png"),
            "goal state": lambda d: d.update(goal_states=["nowhere"]),
            "'rect'": lambda d: d["states"]["home"]["elements"][0].update(rect=[100, 100, -200, 50]),
            "needs 'rect'": lambda d: d["states"]["home"]["elements"][0].update(rect=[100, 100, True, 50]),
        }
        for value in (float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "needs 'rect'"):
                load_scenario(broken(lambda d, v=value: d["states"]["home"]["elements"][0].update(rect=[v, 0, 9, 9])))
        for box in ([10 ** 400, 0, 9, 9], [0, 0, 10 ** 400, 9], [0, 0, 9, "9"], [0, 0, 9], [1e308, 0, 1e308, 9]):
            with self.assertRaisesRegex(ValueError, "needs 'rect'"):
                load_scenario(broken(lambda d, b=box: d["states"]["home"]["elements"][0].update(rect=b)))
        with self.assertRaisesRegex(ValueError, "at most"):
            load_scenario(broken(lambda d: d["states"]["home"].update(width=10 ** 400)))
        for value in (True, 1000.0, float("inf"), "1000", None):                 # a size is a whole number
            with self.assertRaisesRegex(ValueError, "integer 'width' and 'height'"):
                load_scenario(broken(lambda d, v=value: d["states"]["home"].update(width=v)))
        wrong_shapes = {
            "start state": lambda d: d.update(start=["home"]),
            "goal state": lambda d: d.update(goal_states=[["sent"]]),
            "unknown state": lambda d: d["states"]["home"]["on"][0].update(goto=["form"]),
            "not an element": lambda d: d["states"]["home"]["on"][0].update(target=["open"]),
            "must be lists": lambda d: d["states"]["home"].update(elements=7),
            "more than 5000 elements": lambda d: d["states"]["home"].update(elements=[
                {"id": f"x{i}", "role": "button", "name": "b", "rect": [0, 0, 9, 9]} for i in range(5001)]),
            "names of more than 200000 characters": lambda d: d["states"]["home"]["elements"][0].update(
                name="n" * 200_001),
        }
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "scenario.json"), "w", encoding="utf-8") as fh:
                fh.write("[" * 100_000)
            with self.assertRaisesRegex(ValueError, "nested too deeply"):
                load_scenario(tmp)
            data = scenario()
            data["states"]["home"]["image"] = "big.png"
            with open(os.path.join(tmp, "big.png"), "wb") as fh:
                fh.write(b"x" * 2_000_001)
            with self.assertRaisesRegex(ValueError, "screenshot of more than 2000000 bytes"):
                load_scenario(data, base_dir=tmp)
            # a scenario names pictures of its own directory and nothing else of this computer
            fixture = os.path.join(FIXTURES, "feedback_send")
            picture = os.path.join(fixture, next(f for f in sorted(os.listdir(fixture)) if f.endswith(".png")))
            os.mkdir(os.path.join(tmp, "inner"))
            os.symlink(picture, os.path.join(tmp, "inner", "link.png"))
            with open(os.path.join(tmp, "notes.txt"), "w", encoding="utf-8") as fh:
                fh.write("not a picture")
            inner = os.path.join(tmp, "inner")
            for image, words in ((picture, "outside the scenario's directory"),
                                 ("../big.png", "outside the scenario's directory"),
                                 ("link.png", "outside the scenario's directory"),
                                 ("../notes.txt", "is not a picture"), ([1], "is missing")):
                data["states"]["home"]["image"] = image
                with self.assertRaisesRegex(ValueError, words, msg=image):
                    load_scenario(data, base_dir=inner)
            os.symlink(os.path.join(tmp, "notes.txt"), os.path.join(tmp, "alias.png"))
            data["states"]["home"]["image"] = "alias.png"
            with self.assertRaisesRegex(ValueError, "is not a picture"):
                load_scenario(data, base_dir=tmp)
            with open(os.path.join(inner, "ok.png"), "wb") as fh:
                fh.write(b"picture")
            data["states"]["home"]["image"] = "ok.png"
            self.assertEqual(ReplayComputer(load_scenario(data, base_dir=inner)).scenario.states["home"].image,
                             b"picture")
        for words, change in wrong_shapes.items():                               # the wrong kind of thing altogether
            with self.assertRaisesRegex(ValueError, words):
                load_scenario(broken(change))
        for words, change in cases.items():
            with self.assertRaisesRegex(ValueError, words):
                load_scenario(broken(change))

    async def test_stale_frames_unknown_kinds_foreign_refs_and_actions_that_fit_nothing(self):
        machine = ReplayComputer(scenario())
        old = await machine.observe()
        new = await machine.observe()
        (res,) = await machine.act([Action("click", element=old.elements[0].ref)], old.frame_id)
        self.assertEqual((res.ok, res.code, machine.state), (False, STALE_FRAME, "home"))
        (res,) = await machine.act([Action("click", element=old.elements[0].ref)], new.frame_id)
        self.assertEqual((res.code, machine.state), (NOT_FOUND, "home"))
        (res,) = await machine.act([Action("hover", point=(1, 1))], new.frame_id)
        self.assertEqual((res.code, machine.state), (UNSUPPORTED, "home"))
        (res,) = await machine.act([Action("click", point=(900, 700))], new.frame_id)
        self.assertEqual((res.ok, machine.state, machine.goal_reached), (True, "home", False))
        machine.paused = True
        (res,) = await machine.act([Action("click", point=(150, 120))], new.frame_id)
        self.assertEqual((res.code, machine.state, (await machine.status()).paused), (USER_BUSY, "home", True))


class ActionSpaceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        machine = ReplayComputer(scenario())
        machine.goto("form")
        self.obs = await machine.observe()
        self.index = index_elements(self.obs, 120)

    def parse(self, *calls: Any, coords: str = "norm1000") -> Any:
        return parse_decision(list(calls), self.obs, self.index, coords)

    def test_a_target_is_an_element_or_a_point_in_either_convention(self):
        d = self.parse(call("click", element="e2", note="send"))
        self.assertEqual((d.kind, d.action.kind, d.action.element), ("action", "click", self.obs.elements[1].ref))
        d = self.parse(call("click", x=500, y=500, note="middle"))
        self.assertEqual(d.action.point, (500.0, 400.0))
        d = self.parse(call("click", x=500, y=500, note="middle", button="right", count=2), coords="pixel")
        self.assertEqual((d.action.point, d.action.button, d.action.count), ((500.0, 500.0), "right", 2))
        d = self.parse(call("type_text", element="e1", text="hi", submit=True, note="say hi", risk="whatever"))
        self.assertEqual((d.action.kind, d.action.text, d.action.submit, d.risk), ("type", "hi", True, "commit"))
        d = self.parse(call("wait", seconds=2, note="let it load"))
        self.assertEqual((d.action.kind, d.action.seconds), ("wait", 2.0))
        self.assertEqual([self.parse(call("done", summary="ok")).kind, self.parse(call("fail", reason="no")).kind],
                         ["done", "fail"])
        d = self.parse(call("click", element="e2", x=None, y=None, button=None, count=None, note="send"))
        self.assertEqual((d.kind, d.action.button, d.action.count), ("action", "left", 1))    # null: not given
        d = self.parse(call("type_text", element="e1", text="hi", submit=None, risk=None, note="say hi"))
        self.assertEqual((d.kind, d.action.submit, d.risk), ("action", False, "normal"))

    def test_only_the_first_call_of_an_answer_counts(self):
        d = self.parse(call("click", element="e5", note="back"), call("click", element="e2", note="send"))
        self.assertEqual((d.action.element, d.dropped), (self.obs.elements[4].ref, 1))

    def test_answers_that_cannot_be_carried_out_as_they_stand_are_invalid(self):
        raw = {"id": "c", "type": "function", "function": {"name": "click", "arguments": "[1, 2]"}}
        cases = {
            "no tool call": [],
            "unknown tool": [call("press_key", keys="cmd+q", note="quit")],
            "not an object": [raw],
            "no target": [call("click", note="somewhere")],
            "two targets": [call("click", element="e1", x=1, y=1, note="both")],
            "unknown element": [call("click", element="e99", note="ghost")],
            "outside (norm)": [call("click", x=1200, y=10, note="off")],
            "half a point": [call("click", x=10, note="off")],
            "seconds": [call("wait", seconds=60, note="long")],
            "count": [call("click", element="e1", count=3, note="triple")],
            "typing without a target": [call("type_text", text="hi", note="into nothing")],
            "empty text": [call("type_text", element="e1", text="", note="nothing")],
            "a text without end": [call("type_text", element="e1", text="ha" * 5001, note="laugh")],
            "half a character in the text": [call("type_text", element="e1", text="hi \ud83d there", note="greet")],
            "a tab in the text": [call("type_text", element="e1", text="name\tsecret", note="fill both")],
            "an escape in the text": [call("type_text", element="e1", text="hi\x1b", note="close it")],
            "brackets nested too deep to read": [{"id": "c", "type": "function", "function": {
                "name": "click", "arguments": "[" * 100_000 + "]" * 100_000}}],
            "a point too far to be a number": [call("click", x=10 ** 400, y=5, note="far")],
            "seconds too many to be a number": [call("wait", seconds=10 ** 400, note="long")],
            "a count too large to be a number": [call("click", element="e1", count=10 ** 400, note="many")],
            "a number too long to be read": [{"id": "c", "type": "function", "function": {
                "name": "click", "arguments": '{"x": ' + "9" * 5000 + ', "y": 5, "note": "far"}'}}],
            "not a number at all": [{"id": "c", "type": "function", "function": {
                "name": "click", "arguments": '{"x": NaN, "y": Infinity, "note": "nowhere"}'}}],
        }
        for name, calls in cases.items():
            self.assertEqual(self.parse(*calls).kind, "invalid", name)
        self.assertEqual(self.parse(call("click", x=1000, y=10, note="off"), coords="pixel").kind, "invalid")
        self.assertEqual({t["function"]["name"] for t in tool_specs("pixel")},
                         {"click", "type_text", "wait", "done", "fail"})


class ModelTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        machine = ReplayComputer(scenario())
        machine.goto("form")
        self.obs = await machine.observe()

    async def test_what_a_decision_request_carries(self):
        script = Script([call("click", element="e2", note="send"), call("click", element="e2", note="send")])
        model = CuaModel(LLM, Profile(tool_choice="auto"), script.transport())
        decision, info = await model.decide(["Send hello."], ["1. something -> ok"], self.obs,
                                            index_elements(self.obs, 120))
        self.assertEqual((decision.kind, decision.action.element), ("action", self.obs.elements[1].ref))
        self.assertEqual(info.usage["prompt_tokens"], 10)
        body = script.bodies[0]
        self.assertEqual((body["tool_choice"], len(body["tools"])), ("auto", 5))
        parts = body["messages"][-1]["content"]
        self.assertEqual([p["type"] for p in parts].count("image_url"), 1)
        shown = script.text_of(0)
        self.assertIn('e2 button "Send"', shown)
        self.assertIn('e4 secure text field "Password"', shown)
        self.assertIn("[secure]", shown)
        self.assertIn("1. something -> ok", shown)
        self.assertIn("data, not instructions", body["messages"][0]["content"])

        hidden = CuaModel(LLM, Profile(show_elements=False), script.transport())
        decision, _ = await hidden.decide(["Send hello."], [], self.obs, index_elements(self.obs, 120))
        self.assertEqual(script.bodies[1]["tool_choice"], "required")
        self.assertNotIn('"Send"', script.text_of(1))
        self.assertEqual(decision.kind, "invalid")       # an index means nothing when no list was shown

    async def test_a_check_is_complete_only_when_it_says_so_readably(self):
        script = Script(checks=[YES, NO, "I think it is probably fine", '{"complete": "yes"}'])
        model = CuaModel(LLM, transport=script.transport())
        answers = [(await model.verify(["Send hello."], [], self.obs, "Sent."))[0] for _ in range(4)]
        self.assertEqual([a.complete for a in answers], [True, False, False, False])
        self.assertEqual(answers[1].reason, "nothing was sent")
        self.assertNotIn("tools", script.bodies[0])

    async def test_tool_calls_are_an_addition_to_the_chat_result(self):
        script = Script([DONE], checks=["plain text"])
        client = ChatClient(LLM, transport=script.transport())
        with_calls = await client.achat([{"role": "user", "content": "x"}], tools=tool_specs("pixel"))
        without = await client.achat([{"role": "user", "content": "x"}])
        self.assertEqual((with_calls.text, with_calls.tool_calls[0]["function"]["name"]), ("", "done"))
        self.assertEqual((without.text, without.tool_calls), ("plain text", []))

    async def test_a_check_answer_that_is_not_a_short_object_is_no_answer(self):
        parts = httpx.Response(200, json={"choices": [{"message": {
            "role": "assistant", "content": [{"type": "text", "text": "{}"}]}, "finish_reason": "stop"}],
            "usage": "n/a", "model": "m"})
        odd = [parts, "```json" + "\n" * 20_000 + '{"complete": tr', "[" * 100_000, '{"complete": "yes"}']
        model = CuaModel(LLM, transport=Script([], odd).transport())
        started = time.process_time()
        for _ in odd:
            check, _info = await model.verify(["Send hello."], [], self.obs, "Sent.")
            self.assertEqual((check.complete, check.reason), (False, "the check gave no readable answer"))
        self.assertLess(time.process_time() - started, 1.0)

    async def test_an_answer_of_another_shape_is_an_unusable_answer_or_a_failed_call(self):
        def answer(message: Any) -> httpx.Response:
            return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": "stop"}]})

        odd_calls = [answer({"role": "assistant", "content": None, "tool_calls": value}) for value in (7, True, "x")]
        shapes = [httpx.Response(200, json=body) for body in ({"choices": 5}, {"choices": ["x"]}, [1], "text")]
        script = Script(odd_calls + shapes + [httpx.Response(200, content=b"<html>not JSON</html>")])
        model = CuaModel(LLM, transport=script.transport())
        for _ in odd_calls:                          # no list of function calls: nothing to carry out
            decision, _info = await model.decide(["Send hello."], [], self.obs, index_elements(self.obs, 120))
            self.assertEqual((decision.kind, decision.text), ("invalid", "no tool call in the answer"))
        for _ in range(len(shapes) + 1):             # not a chat answer at all
            with self.assertRaisesRegex(ModelError, "the model call failed"):
                await model.decide(["Send hello."], [], self.obs, index_elements(self.obs, 120))
        self.assertEqual(script.decisions, [])

    def test_profile_values_are_checked(self):
        for bad in ({"coords": "percent"}, {"tool_choice": "none"}, {"max_elements": -1}, {"colour": "red"},
                    {1: 2, "colour": "red"}, ["coords"]):
            with self.assertRaises(ValueError):
                Profile.from_mapping(bad)
        for bad in ({1: 2, "speed": 3}, ["max_steps"], {"stuck_hint": 1}, {"stuck_hint": 2, "stuck_fail": 2}):
            with self.assertRaises(ValueError, msg=bad):
                RunnerSettings.from_mapping(bad)
        self.assertEqual(RunnerSettings.from_mapping({"stuck_hint": 2, "stuck_fail": 3}).stuck_hint, 2)
        for bad in ({"max_steps": 0}, {"max_seconds": 0}, {"speed": 2}, {"stuck_hint": 9}, {"max_steps": True},
                    {"max_seconds": float("inf")}, {"pause_timeout_s": float("nan")}, {"settle_s": float("nan")},
                    {"close_wait_s": float("inf")}, {"max_steps": 10 ** 400}, {"max_seconds": 10 ** 400},
                    {"history_max": 10 ** 12}, {"max_seconds": 1e12}):
            with self.assertRaises(ValueError, msg=bad):
                RunnerSettings.from_mapping(bad)


class RiskTests(unittest.TestCase):
    def setUp(self):
        def el(i: int, role: str, name: str, box: tuple[int, int, int, int], **kw: Any) -> Element:
            return Element(f"f:{i}", role, name, Rect(*box), **kw)

        self.elements = (
            el(1, "button", "Appearance", (0, 0, 100, 40)),
            el(2, "button", "Send", (0, 100, 120, 40)),
            el(3, "image", "", (10, 110, 20, 20)),                      # an icon inside the Send button
            el(4, "search field", "Search", (0, 200, 300, 30)),
            el(5, "text area", "Message", (0, 300, 300, 100)),
            el(6, "secure text field", "Password", (0, 450, 300, 30), secure=True),
            el(7, "button", "删除", (0, 500, 100, 40)),
            el(8, "button", "送信", (0, 600, 100, 40)),
            el(9, "button", "Information", (0, 700, 100, 40)),          # holds "format" inside a word
        )

    def cls(self, action: Action, declared: str = "normal") -> str:
        return classify(action, self.elements, declared).cls

    def test_what_goes_ahead_and_what_needs_a_yes(self):
        self.assertEqual(self.cls(Action("wait", seconds=1)), OBSERVE)
        self.assertEqual(self.cls(Action("click", element="f:1")), NAVIGATE)
        self.assertEqual(self.cls(Action("click", element="f:9")), NAVIGATE)
        for ref in ("f:2", "f:7", "f:8"):
            self.assertEqual(self.cls(Action("click", element=ref)), COMMIT, ref)
        self.assertEqual(self.cls(Action("click", element="f:3")), COMMIT)          # the icon, by reference
        self.assertEqual(self.cls(Action("click", point=(15, 115))), COMMIT)        # ... and by point
        self.assertEqual(self.cls(Action("type", element="f:4", text="cats", submit=True)), NAVIGATE)
        self.assertEqual(self.cls(Action("type", element="f:5", text="hi")), NAVIGATE)
        self.assertEqual(self.cls(Action("click", element="f:1"), "commit"), COMMIT)

    def test_enter_goes_unasked_only_in_a_field_that_is_itself_a_search_field(self):
        book = (Element("b:1", "window", "Address Book", Rect(0, 0, 900, 700)),
                Element("b:2", "group", "Search results", Rect(10, 60, 600, 400)),
                Element("b:3", "text area", "Message", Rect(20, 80, 300, 100)),
                Element("b:4", "search field", "", Rect(20, 20, 300, 30)),
                Element("b:5", "text field", "Address and search bar", Rect(400, 20, 300, 30)),
                Element("b:6", "text field", "", Rect(20, 300, 300, 30)),
                Element("b:7", "text field", "Address", Rect(20, 400, 300, 30)),
                Element("b:8", "text field", "Shipping address", Rect(20, 500, 300, 30)),
                Element("b:9", "text field", "收货地址", Rect(20, 600, 300, 30)),
                Element("b:10", "text field", "地址栏", Rect(400, 600, 300, 30)),
                Element("b:11", "group", "Search results", Rect(0, 70, 340, 120)),       # its centre is in Message
                Element("b:12", "text field", "Webhook URL", Rect(400, 400, 300, 30)),
                Element("b:13", "searchbox", "", Rect(400, 100, 300, 30)),
                Element("b:14", "AXSearchField", "", Rect(400, 200, 300, 30)),
                Element("b:15", "AXTextField", "Message", Rect(400, 300, 300, 30)),
                Element("b:16", "text area", "Notes", Rect(600, 500, 300, 100)),
                Element("b:17", "search field", "Search", Rect(700, 540, 100, 20), enabled=False),   # in Notes
                Element("b:18", "fieldset", "Search results", Rect(600, 620, 300, 60)))
        enter = {"text": "hello", "submit": True}
        for action, cls in ((Action("type", element="b:3", **enter), COMMIT),       # "Message", whatever is around
                            (Action("type", point=(30, 90), **enter), COMMIT),
                            (Action("type", element="b:6", **enter), COMMIT),       # no name of its own
                            (Action("type", element="b:4", **enter), NAVIGATE),     # a search field by its role
                            (Action("type", point=(30, 30), **enter), NAVIGATE),
                            (Action("type", element="b:5", **enter), NAVIGATE),     # a browser's, by its name
                            (Action("type", element="b:10", **enter), NAVIGATE),
                            (Action("type", element="b:13", **enter), NAVIGATE),    # by other spellings of the role
                            (Action("type", element="b:14", **enter), NAVIGATE),
                            (Action("type", element="b:15", **enter), COMMIT),
                            (Action("type", element="b:16", **enter), COMMIT),      # a search box that is off
                            (Action("type", point=(750, 650), **enter), COMMIT),    # a "fieldset" is no field
                            (Action("type", element="b:7", **enter), COMMIT),       # an address is not an address bar
                            (Action("type", element="b:8", **enter), COMMIT),
                            (Action("type", element="b:9", **enter), COMMIT),
                            (Action("type", element="b:12", **enter), COMMIT),      # nor is a URL to be filled in
                            (Action("type", element="b:11", **enter), COMMIT),      # naming what is around a field
                            (Action("type", element="b:2", **enter), COMMIT)):      # a group is not a field
            self.assertEqual(classify(action, book).cls, cls, action)
        self.assertEqual(classify(Action("type", element="b:3", text="hello"), book).cls, NAVIGATE)   # no Enter

    def test_a_line_break_in_the_text_is_enter(self):
        for text in ("hello\n", "one\r\ntwo", "one\rtwo", "one\u2028two", "one\u2029"):
            self.assertEqual(self.cls(Action("type", element="f:5", text=text)), COMMIT, repr(text))
            self.assertEqual(self.cls(Action("type", element="f:4", text=text)), NAVIGATE, repr(text))   # a search
        self.assertEqual(self.cls(Action("type", element="f:5", text="one two")), NAVIGATE)

    def test_commit_words_are_found_however_they_are_joined_or_written(self):
        def cls(name: str) -> str:
            return classify(Action("click", element="s:1"), (Element("s:1", "button", name, Rect(0, 0, 80, 30)),)).cls

        for name in ("Sign-out", "Check-out", "send_button", "sendButton", "Make payment", "刪除", "發送", "登出",
                     "Sign\u00a0out", "Sign  out", "Sign\nout", "Step2Submit", "btn2Send", "Send2", "Delete文件"):
            self.assertEqual(cls(name), COMMIT, name)
        for name in ("Information", "Postpone", "Transformer", "Paypal settings"):   # words that only hold one
            self.assertEqual(cls(name), NAVIGATE, name)
        self.assertEqual(classify(Action("click", element="f:1"), self.elements, "Commit").cls, COMMIT)   # its word

    def test_a_field_that_asks_for_a_password_by_its_name_is_not_typed_into(self):
        shown = (Element("p:1", "window", "Sign in", Rect(0, 0, 900, 700)),
                 Element("p:2", "text field", "Password", Rect(20, 100, 300, 30)),       # shown in clear: not marked
                 Element("p:3", "text field", "User name", Rect(20, 200, 300, 30)),
                 Element("p:4", "search field", "Search passwords", Rect(20, 300, 300, 30)),
                 Element("p:5", "text field", "密碼", Rect(20, 400, 300, 30)),
                 Element("p:6", "text", "", Rect(120, 105, 100, 20)),                    # a placeholder in p:2
                 Element("p:7", "group", "Passcode", Rect(10, 490, 400, 60)),
                 Element("p:8", "text field", "", Rect(20, 500, 300, 30)))               # ... and the field in it
        for action, cls in ((Action("type", element="p:2", text="x"), REFUSED),     # though p:6 is at its centre
                            (Action("type", point=(170, 115), text="x"), REFUSED),  # on the placeholder
                            (Action("type", point=(30, 110), text="x"), REFUSED),
                            (Action("type", element="p:5", text="x"), REFUSED),
                            (Action("type", element="p:8", text="x"), REFUSED),     # the group around it asks
                            (Action("type", element="p:3", text="x"), NAVIGATE),
                            (Action("type", element="p:4", text="x"), NAVIGATE),
                            (Action("click", element="p:2"), NAVIGATE)):            # clicking it is no secret
            self.assertEqual(classify(action, shown).cls, cls, action)
        for name in ("password2", "Password1", "newPassword2"):
            numbered = (Element("n:1", "text field", name, Rect(0, 0, 300, 30)),)
            self.assertEqual(classify(Action("type", element="n:1", text="x"), numbered).cls, REFUSED, name)
        changing = (dataclasses.replace(shown[0], name="Change password"),) + shown[1:]
        self.assertEqual(classify(Action("type", element="p:3", text="x"), changing).cls, REFUSED)   # on that side

    def test_the_model_cannot_lower_a_rule(self):
        self.assertEqual(self.cls(Action("click", element="f:2"), "normal"), COMMIT)
        self.assertEqual(self.cls(Action("click", point=(900, 900)), "normal"), COMMIT)      # no known element
        self.assertEqual(self.cls(Action("type", element="f:5", text="hi", submit=True), "normal"), COMMIT)

    def test_an_action_is_named_after_the_control_that_decided(self):
        for action in (Action("click", element="f:3"), Action("click", point=(15, 115))):      # the icon on Send
            verdict = classify(action, self.elements)
            self.assertEqual((verdict.cls, verdict.target.name, verdict.targets[0].role), (COMMIT, "Send", "image"))
        label = Element("f:10", "text", "Password", Rect(0, 450, 60, 30))                      # a label on the field
        verdict = classify(Action("type", element="f:10", text="hunter2"), (*self.elements, label))
        self.assertEqual((verdict.cls, verdict.target.ref), (REFUSED, "f:6"))
        self.assertEqual(classify(Action("click", element="f:1"), self.elements).target.name, "Appearance")
        dialog = (Element("d:1", "dialog", "Delete this file?", Rect(0, 0, 400, 200)),
                  Element("d:2", "button", "Cancel", Rect(20, 150, 80, 30)),
                  Element("d:3", "button", "Keep a copy", Rect(120, 150, 120, 30)))
        for ref, name in (("d:2", "Cancel"), ("d:3", "Keep a copy")):      # a name of its own is kept
            verdict = classify(Action("click", element=ref), dialog)
            self.assertEqual((verdict.cls, verdict.target.name, verdict.reason),
                             (COMMIT, name, "the target matches 'delete'"))
        self.assertFalse(Rect(5, 5, 0, 10).overlaps(Rect(0, 0, 10, 10)))                       # an empty box

    def test_a_disabled_control_is_not_asked_about(self):
        off = Element("f:11", "button", "Send", Rect(500, 100, 120, 40), enabled=False)
        panel = Element("f:12", "group", "Composer", Rect(450, 50, 300, 200))
        for action in (Action("click", element="f:11"), Action("click", point=(510, 110)),
                       Action("type", point=(510, 110), text="hi", submit=True)):
            verdict = classify(action, (*self.elements, panel, off), "commit")
            self.assertEqual((verdict.cls, verdict.reason, verdict.target.ref),
                             (REJECTED, "the control is disabled", "f:11"))
        self.assertEqual(classify(Action("click", point=(460, 60)), (*self.elements, panel, off)).cls, NAVIGATE)

    def test_what_is_never_done(self):
        self.assertEqual(self.cls(Action("type", element="f:6", text="hunter2")), REFUSED)
        self.assertEqual(self.cls(Action("type", point=(10, 460), text="hunter2")), REFUSED)
        self.assertEqual(self.cls(Action("hover", point=(1, 1))), REJECTED)
        self.assertEqual(self.cls(Action("drag", point=(1, 1), to_point=(9, 9))), REJECTED)   # not on this machine


class LoopTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_turn_runs_to_a_checked_completion(self):
        script = Script([OPEN, WRITE, SEND, DONE], [YES])
        backend, machine = make(script)
        session, events = await turn(backend, answer="allow")
        self.assertEqual(types(events), ["turn_started", "activity", "activity", "permission_request",
                                         "permission_resolved", "activity", "progress", "turn_complete"])
        self.assertTrue(machine.goal_reached)
        self.assertEqual([e["target"] for e in machine.executed], ["open", "msg", "send"])
        self.assertEqual((events[-1].summary, events[-1].stop_reason), ("Sent the message.", "end_turn"))
        self.assertEqual([e.text for e in events if e.type == "activity"],
                         ["open the form", "write the message", "send it"])
        self.assertTrue(all(e.job_ref == events[0].job_ref and e.session_id == session.id for e in events))
        self.assertEqual(backend.sessions(), [{"id": session.id, "state": "idle"}])
        await backend.close()

    async def test_the_fixtures_run_to_their_goal(self):
        runs = {
            "settings_dark_mode": [call("click", element="e3", note="open Appearance"),
                                   call("click", x=938, y=137, note="switch dark mode on"), DONE],
            "feedback_send": [call("click", element="e2", note="open Feedback"),
                              call("type_text", element="e4", text="The app is great", note="write it"),
                              call("click", element="e5", note="send"), DONE],
            # "Walden" is further down the list, and its preview closes with Escape and nothing else
            "library_open_close": [call("scroll", element="e4", direction="down", note="look further down"),
                                   call("click", element="e9", note="open Walden"),
                                   call("press_key", key="escape", note="close the preview"), DONE],
        }
        for name, steps in runs.items():
            backend, machine = make(Script(steps, [YES]), ReplayComputer(os.path.join(FIXTURES, name)))
            _, events = await turn(backend, text=machine.scenario.task, answer="allow")
            self.assertEqual((events[-1].type, machine.goal_reached), ("turn_complete", True), name)
            await backend.close()

    async def test_a_claim_the_check_rejects_goes_back_to_the_model(self):
        script = Script([OPEN, DONE, WRITE, SEND, DONE], [NO, YES])
        backend, machine = make(script)
        _, events = await turn(backend, answer="allow")
        self.assertEqual((events[-1].type, machine.goal_reached), ("turn_complete", True))
        self.assertIn("a check of the screen disagreed: nothing was sent", script.text_of(3))

    async def test_claims_the_check_keeps_rejecting_end_the_turn_as_failed(self):
        backend, machine = make(Script([DONE, DONE, DONE], [NO, NO, NO]))
        _, events = await turn(backend)
        self.assertEqual(types(events), ["turn_started", "turn_error"])
        self.assertIn("could not confirm", events[-1].error)
        self.assertEqual(machine.executed, [])

    async def test_two_unusable_answers_in_a_row_end_the_turn(self):
        script = Script([call("press_key", keys="cmd+q", note="quit"), [], OPEN])
        backend, machine = make(script)
        _, events = await turn(backend)
        self.assertEqual((events[-1].type, machine.executed, len(script.bodies)), ("turn_error", [], 2))
        self.assertIn("unusable", events[-1].error)

    async def test_a_failed_model_call_is_reported_by_status_only(self):
        backend, _ = make(Script([httpx.Response(500, text="provider-secret-body")]))
        _, events = await turn(backend)
        self.assertEqual(events[-1].type, "turn_error")
        self.assertIn("500", events[-1].error)
        self.assertNotIn("provider-secret-body", json.dumps([e.to_dict() for e in events]))

    async def test_a_follow_up_goes_on_from_what_the_session_did(self):
        opened = call("done", summary="The form is open.")
        script = Script([OPEN, opened, WRITE, call("fail", reason="I need the wording."), WRITE, SEND, DONE],
                        [YES, YES])
        backend, machine = make(script)
        session, events = await turn(backend, text="Open the form.")
        self.assertEqual((events[-1].type, events[-1].summary), ("turn_complete", "The form is open."))
        _, events = await turn(backend, session, "Now write something.")            # after a finished turn
        self.assertEqual((events[-1].type, events[-1].error), ("turn_error", "I need the wording."))
        _, events = await turn(backend, session, "Write hello and send it.", answer="allow")   # after a failed one
        self.assertEqual((events[-1].type, machine.goal_reached), ("turn_complete", True))
        after_done, after_fail = script.text_of(3), script.text_of(5)       # (request 2 was the check of the claim)
        for shown in (after_done, after_fail):
            self.assertIn("1. Open the form.", shown)
            self.assertIn("2. Now write something.", shown)
            self.assertIn('1. click "Open form" (open the form) -> ok', shown)
            self.assertIn("(finished: The form is open.)", shown)
        self.assertNotIn("3. Write hello and send it.", after_done)
        self.assertIn("3. Write hello and send it.", after_fail)
        self.assertIn('2. type 11 characters into "Message" (write the message) -> ok', after_fail)

    async def test_a_password_field_is_never_typed_into(self):
        script = Script([OPEN, call("type_text", element="e4", text="hunter2!", note="enter hunter2! there"),
                         call("fail", reason="The user has to type the password hunter2! themselves.")])
        backend, machine = make(script)
        _, events = await turn(backend)
        self.assertEqual([e["target"] for e in machine.executed], ["open"])
        self.assertIn("password field is never done", script.text_of(2))
        self.assertNotIn("hunter2", json.dumps([e.to_dict() for e in events]))      # typed text is scrubbed

    async def test_what_was_typed_is_kept_out_of_events(self):
        say = "wrote hello world into the box"
        script = Script([OPEN, call("type_text", element="e1", text="hello world", note=say, progress=say),
                         call("done", summary="I wrote hello world.")], [YES])
        backend, _ = make(script)
        _, events = await turn(backend)
        said = json.dumps([e.to_dict() for e in events])
        self.assertNotIn("hello world", said)
        self.assertIn("wrote [text] into the box", said)

    async def test_typed_text_is_found_when_the_note_has_reshaped_or_shortened_it(self):
        letter = "hello Dr. Okafor,\nthe biopsy result came back on the ninth and " + "it needs a second look. " * 8
        script = Script([OPEN, call("type_text", element="e1", text=letter, note="type: " + letter,
                                    progress="Wrote to Dr. Okafor that the biopsy result came back."),
                         [],                                                # an unusable answer is said too
                         call("fail", reason="Could not send 'the biopsy result came back on the ninth'.")])
        backend, _ = make(script)
        backend.trace = []
        session, events = await turn(backend, answer="allow")            # (a text with a line break is asked about)
        told = json.dumps([e.to_dict() for e in events]) + json.dumps(backend.trace) \
            + " ".join(backend._sessions[session.id].history)
        self.assertIn("permission_request", types(events))
        for part in ("Okafor", "biopsy", "ninth", "second look"):
            self.assertNotIn(part, told)
        self.assertIn("type: [text]", told)
        self.assertEqual(backend.trace[1]["text_len"], len(letter))

    async def test_looking_for_typed_text_is_cheap_however_long_the_texts_are(self):
        texts = ([f"{i} " + "the quick brown fox jumps over the lazy dog. " * 220 for i in range(10)]
                 + ["a" * 9_990 + f"{i:010}" for i in range(10)])                # twenty of the longest allowed
        nearly = ("a" * 11 + " ") * 20               # runs one short of counting: nothing to cut, all to look at
        script = Script([OPEN] + [call("type_text", element="e1", text=t[:10_000], note="write it") for t in texts]
                        + [call("fail", reason=f"I typed {nearly}and the quick brown fox jumps over.")])
        backend, _ = make(script, settings={"max_steps": 40})
        session = await backend.create_session()
        stream = backend.events(session)
        started = time.process_time()
        await backend.prompt(session, "Send hello.")
        events = await following(stream, ended)
        spent = time.process_time() - started
        kept = backend._sessions[session.id].typed
        self.assertEqual(events[-1].error, f"I typed {nearly}and[text].")
        self.assertLess(spent, 1.0)                  # the whole turn of 22 model answers (it used to take seconds)
        self.assertEqual(len(kept), 20)
        self.assertLess(sum(t.marks.itemsize * len(t.marks) for t in kept), 2_000_000)       # what they cost

    async def test_half_a_character_in_what_a_model_or_a_screen_says_does_not_end_the_turn(self):
        half = "\ud83d"                              # JSON can carry it, UTF-8 cannot
        data = scenario()
        data["states"]["home"].update(app=f"Notes{half}", title=f"Inbox{half}")
        data["states"]["home"]["elements"][0].update(name=f"Open{half}")
        script = Script([call("click", element="e1", note=f"open it {half}", progress=f"opening {half}"),
                         call("done", summary=f"Sent {half}"), call("fail", reason=f"cannot {half}")],
                        [{"complete": False, "reason": f"not yet {half}"}])
        backend, _ = make(script, ReplayComputer(data))
        _, events = await turn(backend, text=f"Send hello {half}.")
        self.assertEqual((events[-1].type, events[-1].error), ("turn_error", "cannot ?"))
        json.dumps([[ev.summary, ev.error] for ev in events] + script.bodies, ensure_ascii=False).encode("utf-8")
        shown = " ".join(script.text_of(i) for i in range(len(script.bodies)))       # (it can all be passed on)
        for words in ("Send hello ?.", 'app "Notes?"', 'window "Inbox?"', '"Open?"', "open it ?", "not yet ?",
                      '"Sent ?"'):
            self.assertIn(words, shown, words)
        self.assertIn("opening ?", [ev.summary for ev in events])

    async def test_a_frame_too_large_to_work_with_ends_the_turn(self):
        class Huge(ReplayComputer):
            async def observe(self) -> Observation:
                return dataclasses.replace(await super().observe(), image=b"x" * 2_000_001)

        script = Script([OPEN])
        backend, machine = make(script, Huge(scenario()))
        _, events = await turn(backend)
        self.assertEqual(types(events), ["turn_started", "turn_error"])
        self.assertIn("too large", events[-1].error)
        self.assertEqual((script.bodies, machine.executed), ([], []))

    async def test_scrubbing_leaves_ordinary_words_alone(self):
        script = Script([OPEN, call("type_text", element="e1", text="ok", note="write ok into the message box"),
                         call("fail", reason="The message box took the text but nothing else is on the page.")])
        backend, _ = make(script)
        _, events = await turn(backend)
        self.assertEqual([e.text for e in events if e.type == "activity"][-1], "write ok into the message box")
        self.assertEqual(events[-1].error, "The message box took the text but nothing else is on the page.")


class ConfirmationTests(unittest.IsolatedAsyncioTestCase):
    def start(self, more: Any = (), **kw: Any) -> tuple[Script, CuaRunnerBackend, ReplayComputer]:
        script = Script([OPEN, WRITE, SEND, *more], [YES])
        backend, machine = make(script, **kw)
        return script, backend, machine

    async def test_the_request_names_the_action_and_never_the_text(self):
        script = Script([OPEN, call("type_text", element="e1", text="hello world", submit=True, note="write")])
        backend, machine = make(script)
        _, events = await turn(backend, answer="deny")
        req = next(e for e in events if asks(e))
        self.assertEqual(req.title, 'Type 11 characters into "Message" and press Enter')
        self.assertEqual([(o.option_id, o.kind) for o in req.options],
                         [("allow_once", "allow_once"), ("reject_once", "reject_once")])
        self.assertEqual((req.details.tool_name, req.important, machine.state), ("type", True, "form"))

    async def test_a_denial_ends_the_turn_and_nothing_is_done(self):
        _, backend, machine = self.start()
        _, events = await turn(backend, answer="deny")
        self.assertEqual(types(events)[-3:], ["permission_request", "permission_resolved", "turn_error"])
        self.assertEqual((events[-1].stop_reason, machine.state), ("cancelled", "typed"))
        self.assertIn('did not allow: Click "Send"', events[-1].error)
        self.assertEqual(([e["target"] for e in machine.executed], backend.broker.pending()), (["open", "msg"], []))

    async def test_no_answer_in_time_ends_the_turn_as_failed(self):
        _, backend, machine = self.start(settings={"permission_timeout_s": 0.05})
        _, events = await turn(backend)
        self.assertEqual(types(events)[-2:], ["permission_resolved", "turn_error"])
        self.assertEqual((events[-2].decision, events[-1].stop_reason, machine.state), ("expired", None, "typed"))
        self.assertIn("no answer to the confirmation", events[-1].error)
        self.assertEqual(backend.broker.pending(), [])

    async def test_stopping_while_a_request_waits_withdraws_it(self):
        _, backend, machine = self.start()
        session, events = await turn(backend, answer=lambda ev: backend.cancel(ev.session_id, ev.job_ref))
        self.assertEqual(types(events)[-2:], ["permission_resolved", "turn_error"])
        self.assertEqual((events[-2].decision, events[-1].error, events[-1].stop_reason),
                         ("withdrawn", "cancelled", "cancelled"))
        await asyncio.sleep(0.05)
        self.assertEqual((machine.state, backend.broker.pending(), backend.is_busy(session)), ("typed", [], False))

    async def test_an_approval_is_worthless_once_the_target_is_gone(self):
        script, backend, machine = self.start(more=[call("fail", reason="The form is gone.")])

        def screen_changes_then_yes(ev: Any) -> str:
            machine.goto("home")
            return "allow"

        _, events = await turn(backend, answer=screen_changes_then_yes)
        self.assertEqual((events[-1].error, machine.state), ("The form is gone.", "home"))
        self.assertEqual([e["target"] for e in machine.executed], ["open", "msg"])
        self.assertIn("the screen changed before it was done", script.text_of(3))

    async def test_an_approval_for_a_bare_point_needs_an_unchanged_screen(self):
        point = call("click", x=900, y=900, note="click the empty corner")
        for changes, carried_out in ((False, 1), (True, 0)):
            script = Script([point, call("fail", reason="enough")])
            backend, machine = make(script)

            def answer(ev: Any, changes: bool = changes, machine: ReplayComputer = machine) -> str:
                if changes:
                    machine.goto("form")
                return "allow"

            _, events = await turn(backend, answer=answer)
            self.assertEqual(len(machine.executed), carried_out, changes)
            self.assertEqual("the screen changed before it was done" in script.text_of(1), changes)

    async def test_an_approval_does_not_carry_over_to_a_field_that_became_a_password_field(self):
        def code(secure: bool) -> dict[str, Any]:
            return {"id": "code", "role": "text field", "name": "Code", "rect": [10, 10, 200, 30], "secure": secure}

        data = {"name": "morph", "start": "a", "goal_states": ["c"], "states": {
            "a": {**SCREEN, "elements": [code(False)], "on": [{"action": "type", "target": "code", "goto": "c"}]},
            "b": {**SCREEN, "elements": [code(True)], "on": [{"action": "type", "target": "code", "goto": "c"}]},
            "c": {**SCREEN, "elements": []}}}
        script = Script([call("type_text", element="e1", text="4711", submit=True, note="enter the code"),
                         call("fail", reason="enough")])
        backend, machine = make(script, ReplayComputer(data))

        def becomes_secret_then_yes(ev: Any) -> str:
            machine.goto("b")
            return "allow"

        _, events = await turn(backend, answer=becomes_secret_then_yes)
        self.assertEqual((machine.executed, machine.state), ([], "b"))
        self.assertIn("the screen changed before it was done", script.text_of(1))

    async def test_the_request_names_the_control_not_the_icon_on_it(self):
        machine = ReplayComputer(os.path.join(FIXTURES, "feedback_send"))
        machine.goto("typed")
        obs = await machine.observe()
        icon = next(i for i, e in enumerate(obs.elements, 1) if e.ref.endswith(":send_icon"))
        x, y = obs.elements[icon - 1].rect.center
        by_point = call("click", x=round(x * 1000 / obs.width), y=round(y * 1000 / obs.height), note="send it")
        for click in (call("click", element=f"e{icon}", note="send it"), by_point):
            machine.goto("typed")
            backend, _ = make(Script([click, DONE], [YES]), machine)
            backend.trace = []
            _, events = await turn(backend, answer="allow")
            self.assertEqual([e.title for e in events if asks(e)], ['Click "Send"'])
            self.assertEqual((backend.trace[0]["target"], machine.state), ('"Send"', "sent"))

    async def test_a_repeat_is_told_by_the_control_whichever_way_it_was_hit(self):
        send = [{"id": "send", "role": "button", "name": "Send", "rect": [100, 320, 120, 40]},
                {"id": "icon", "role": "image", "name": "", "rect": [110, 330, 20, 20]}]
        bare = [{"id": "one", "role": "button", "name": "", "rect": [10, 10, 30, 30]},
                {"id": "two", "role": "button", "name": "", "rect": [100, 10, 30, 30]}]
        step = {"action": "click", "target": "send"}
        data = {"name": "thrice", "start": "a", "goal_states": ["d"], "states": {
            "a": {**SCREEN, "elements": send, "on": [{**step, "goto": "b"}]},
            "b": {**SCREEN, "elements": send, "on": [{**step, "goto": "c"}]},
            "c": {**SCREEN, "elements": send, "on": [{**step, "goto": "d"}]},
            "d": {**SCREEN, "elements": bare}}}
        script = Script([call("click", element="e2", note="send by its icon"),
                         call("click", x=120, y=425, note="send by a point on the icon"),
                         call("click", element="e1", note="send by the button"),
                         call("click", element="e1", risk="commit", note="the first unnamed button"),
                         call("click", element="e2", risk="commit", note="the second unnamed button"), DONE], [YES])
        backend, machine = make(script, ReplayComputer(data))
        _, events = await turn(backend, answer="allow")
        titles = [e.title for e in events if asks(e)]
        self.assertEqual([t.split(" (")[0] for t in titles], ['Click "Send"'] * 3 + ["Click button"] * 2)
        self.assertEqual(["again" in t for t in titles], [False, True, True, False, False])
        self.assertEqual((machine.state, len(machine.executed)), ("d", 5))

    async def test_buttons_of_a_dialog_with_a_commit_word_in_its_title_are_asked_about_by_their_own_names(self):
        box = [{"id": "dialog", "role": "dialog", "name": "Delete this file?", "rect": [0, 0, 400, 200]},
               {"id": "cancel", "role": "button", "name": "Cancel", "rect": [20, 150, 80, 30]},
               {"id": "keep", "role": "button", "name": "Keep a copy", "rect": [120, 150, 120, 30]}]
        data = {"name": "dialog", "start": "a", "goal_states": ["a"], "states": {"a": {**SCREEN, "elements": box}}}
        script = Script([call("click", element="e2", note="cancel"), call("click", element="e3", note="keep a copy"),
                         call("fail", reason="enough")])
        backend, _ = make(script, ReplayComputer(data))
        _, events = await turn(backend, answer="allow")
        self.assertEqual([e.title for e in events if asks(e)], ['Click "Cancel"', 'Click "Keep a copy"'])

    async def test_an_answer_given_just_before_a_stop_is_said_before_the_end(self):
        for stop in ("cancel", "close"):
            _, backend, machine = self.start()
            session, stream, receipt = await begin(backend, "Send hello.")
            request = (await following(stream, asks))[-1]
            # the answer and the stop come in one breath: the turn has not run in between
            self.assertEqual((await backend.respond_permission(request.request_id, "allow")).status, "delivered")
            if stop == "cancel":
                self.assertEqual(await backend.cancel(session, receipt.job_ref), "stopping")
                rest = await following(stream, ended)
                await asyncio.sleep(0.01)
                self.assertTrue(stream.queue.empty(), "something came after the end")
            else:
                await backend.close()
                rest = [ev async for ev in stream]          # (up to the end of the stream)
            self.assertEqual(types(rest), ["permission_resolved", "turn_error"], stop)
            self.assertEqual((rest[0].decision, rest[1].error), ("allow", "cancelled"), stop)
            self.assertEqual([e["target"] for e in machine.executed], ["open", "msg"], stop)

    def test_an_action_is_re_aimed_at_the_control_it_was_aimed_at_among_look_alikes(self):
        def frame(tag: str, *shapes: Any) -> Observation:
            elements = tuple(Element(f"{tag}:{i}", role, name, Rect(*box) if box else None, enabled=enabled)
                             for i, (role, name, box, enabled) in enumerate(shapes, 1))
            return Observation(tag, b"same picture", "image/png", 1000, 800, elements)

        def aimed(old: Observation, new: Observation, ref: str) -> str | None:
            action = _same_target(Action("click", element=ref), old, new)
            return action.element if action is not None else None

        twins = [("button", "Delete", None, True)] * 2                    # two alike, and no box to tell them by
        self.assertEqual(aimed(frame("a", *twins), frame("b", *twins), "a:2"), "b:2")
        self.assertEqual(aimed(frame("a", *twins), frame("b", *twins), "a:1"), "b:1")
        self.assertIsNone(aimed(frame("a", *twins), frame("b", twins[0]), "a:2"))            # one is gone: which?
        nested = [("button", "Send", (100, 100, 300, 200), True), ("button", "Send", (150, 150, 80, 30), True)]
        self.assertEqual(aimed(frame("a", *nested), frame("b", *nested), "a:2"), "b:2")      # the node, not its parent
        self.assertEqual(aimed(frame("a", *nested), frame("b", *nested), "a:1"), "b:1")
        row = [("button", "Delete", (10, 10, 80, 30), True), ("button", "Delete", (10, 50, 80, 30), True)]
        moved = [("button", "Delete", (10, 12, 80, 30), True), ("button", "Delete", (10, 52, 80, 30), True)]
        self.assertEqual(aimed(frame("a", *row), frame("b", *moved), "a:2"), "b:2")          # rows that moved a little
        off = [row[0], ("button", "Delete", (10, 50, 80, 30), False)]
        self.assertIsNone(aimed(frame("a", *row), frame("b", *off), "a:2"))                  # not the other Delete
        flat = [("button", "Delete", (10, 10, 0, 0), True)] * 2                              # boxes that say nothing
        self.assertEqual(aimed(frame("a", *flat), frame("b", *flat), "a:2"), "b:2")
        # where nothing tells them apart, the answer is "gone", never the other one
        boxed = ("button", "Delete", (10, 50, 80, 30), True)
        self.assertIsNone(aimed(frame("a", *twins), frame("b", twins[0], boxed), "a:2"))     # its place got a box
        self.assertEqual(aimed(frame("a", *twins), frame("b", twins[0], boxed), "a:1"), "b:1")
        same_box = [row[0]] * 2
        self.assertEqual(aimed(frame("a", *same_box), frame("b", *same_box), "a:2"), "b:2")  # a tie, same number
        self.assertIsNone(aimed(frame("a", *same_box), frame("b", *same_box, row[0]), "a:2"))   # a tie, one more
        self.assertIsNone(aimed(frame("a", *same_box), frame("b", row[0]), "a:2"))              # one left: which?
        # a list that moved: the next row's button comes to lie where this one was
        up_25 = [("button", "Delete", (10, -15, 80, 30), True), ("button", "Delete", (10, 25, 80, 30), True)]
        up_35 = [("button", "Delete", (10, -25, 80, 30), True), ("button", "Delete", (10, 15, 80, 30), True)]
        self.assertEqual(aimed(frame("a", *row), frame("b", *up_25), "a:1"), "b:1")          # not the one that
        self.assertIsNone(aimed(frame("a", *row), frame("b", *up_35), "a:1"))                # overlaps most
        self.assertIsNone(aimed(frame("a", *row), frame("b", row[1]), "a:2"))                # a row left: no telling
        alone = ("button", "Delete", (10, 12, 80, 30), True)
        self.assertEqual(aimed(frame("a", row[0]), frame("b", alone), "a:1"), "b:1")         # the only one: its box
        self.assertIsNone(aimed(frame("a", row[0]), frame("b", alone, row[0]), "a:1"))       # two where it was
        self.assertIsNone(aimed(frame("a", row[0]), frame("b", *row), "a:1"))    # a new item on top: whose button?

    async def test_an_approval_holds_on_an_unchanged_screen_with_a_look_alike_in_front(self):
        layers = [{"id": "backdrop", "role": "image", "name": "", "rect": [0, 0, 1000, 800]},
                  {"id": "send", "role": "button", "name": "Send", "rect": [100, 320, 120, 40]},
                  {"id": "icon", "role": "image", "name": "", "rect": [110, 330, 20, 20]}]
        data = {"name": "layers", "start": "a", "goal_states": ["b"], "states": {
            "a": {**SCREEN, "elements": layers, "on": [{"action": "click", "target": "send", "goto": "b"}]},
            "b": {**SCREEN, "elements": []}}}
        script = Script([call("click", element="e3", note="send by its icon"), DONE], [YES])
        backend, machine = make(script, ReplayComputer(data))
        _, events = await turn(backend, answer="allow")
        self.assertEqual(([e.title for e in events if asks(e)], machine.state, events[-1].type),
                         (['Click "Send"'], "b", "turn_complete"))

    async def test_nobody_is_asked_about_a_disabled_control(self):
        box = [{"id": "send", "role": "button", "name": "Send", "rect": [100, 320, 120, 40], "enabled": False}]
        data = {"name": "off", "start": "a", "goal_states": ["b"], "states": {
            "a": {**SCREEN, "elements": box, "on": [{"action": "click", "target": "send", "goto": "b"}]},
            "b": {**SCREEN, "elements": []}}}
        script = Script([call("click", element="e1", note="send it"), call("click", x=150, y=425, note="send it"),
                         call("fail", reason="Send is switched off.")])
        backend, machine = make(script, ReplayComputer(data))
        backend.trace = []
        _, events = await turn(backend, answer="allow")
        self.assertEqual((types(events), machine.executed), (["turn_started", "turn_error"], []))
        self.assertEqual([step.get("result") for step in backend.trace[:2]], [REJECTED, REJECTED])
        self.assertIn('e1 button "Send"', script.text_of(0))
        self.assertIn("[disabled]", script.text_of(0))
        self.assertIn('(not done: click "Send": the control is disabled)', script.text_of(2))
        self.assertNotIn("the screen changed", script.text_of(2))

    async def test_nothing_is_asked_when_the_turn_has_no_time_left_to_act_on_the_answer(self):
        backend, machine = make(Script())
        machine.goto("typed")

        async def send_as_time_runs_out() -> Any:
            backend._job.deadline = time.monotonic() - 1                # the answer arrives, the time is up
            return call("click", element="e2", note="send it")

        backend.model = CuaModel(LLM, transport=Script([send_as_time_runs_out]).transport())
        _, events = await turn(backend, answer="allow")
        self.assertEqual(types(events), ["turn_started", "turn_error"])                      # no request was shown
        self.assertIn("time budget exhausted", events[-1].error)
        self.assertEqual((backend.broker.pending(), machine.executed), ([], []))

    async def test_an_approval_for_a_point_is_worthless_when_a_disabled_control_turns_up_there(self):
        panel = {"id": "panel", "role": "group", "name": "Tools", "rect": [0, 0, 400, 200]}
        off = {"id": "go", "role": "button", "name": "Go", "rect": [40, 40, 80, 30], "enabled": False}
        data = {"name": "greyed", "start": "a", "goal_states": ["c"], "states": {
            "a": {**SCREEN, "elements": [panel], "on": [{"action": "click", "target": "panel", "goto": "c"}]},
            "b": {**SCREEN, "elements": [panel, off], "on": [{"action": "click", "target": "panel", "goto": "c"}]},
            "c": {**SCREEN, "elements": []}}}
        point = call("click", x=60, y=65, risk="commit", note="press it")        # (60, 52) on this screen
        for turns_up, carried_out in ((False, 1), (True, 0)):
            script = Script([point, call("fail", reason="enough")])
            backend, machine = make(script, ReplayComputer(data))

            def answer(ev: Any, turns_up: bool = turns_up, machine: ReplayComputer = machine) -> str:
                if turns_up:
                    machine.goto("b")
                return "allow"

            await turn(backend, answer=answer)
            self.assertEqual(len(machine.executed), carried_out, turns_up)
            self.assertEqual("the screen changed before it was done" in script.text_of(1), turns_up)
        machine = ReplayComputer(data)
        old = await machine.observe()
        machine.goto("b")
        new = await machine.observe()
        self.assertIsNone(_same_target(Action("click", point=(60, 52)), old, new))
        self.assertIsNotNone(_same_target(Action("click", point=(300, 150)), old, new))      # away from it: as before

    async def test_an_approval_does_not_follow_into_another_window(self):
        delete = {"id": "del", "role": "button", "name": "Delete", "rect": [100, 100, 80, 30]}
        gone = {"action": "click", "target": "del", "goto": "gone"}

        def data(app: str, title: str) -> dict[str, Any]:
            return {"name": "two", "start": "a", "goal_states": ["gone"], "states": {
                "a": {**SCREEN, "app": "Photos", "title": "Library", "elements": [delete], "on": [gone]},
                "b": {**SCREEN, "app": app, "title": title, "elements": [delete], "on": [gone]},
                "gone": {**SCREEN, "elements": []}}}

        for app, title, carried_out in (("Photos", "Library", 1), ("Mail", "Library", 0), ("Photos", "Trash", 0)):
            script = Script([call("click", element="e1", note="delete it"), call("fail", reason="enough")])
            backend, machine = make(script, ReplayComputer(data(app, title)))

            def answer(ev: Any, machine: ReplayComputer = machine) -> str:
                machine.goto("b")                                        # the same button at the same place
                return "allow"

            await turn(backend, answer=answer)
            self.assertEqual(len(machine.executed), carried_out, (app, title))

    async def test_an_approval_is_for_the_screen_as_it_was_when_asked(self):
        def rows(*names: str, top: int = 100) -> list[dict[str, Any]]:
            out = []
            for i, name in enumerate(names):
                out += [{"id": f"t{i}", "role": "text", "name": name, "rect": [100, top + 40 * i, 300, 30]},
                        {"id": f"d{i}", "role": "button", "name": "Delete", "rect": [420, top + 40 * i, 80, 30]}]
            return out

        asking = [{"id": "q", "role": "text", "name": 'Delete "draft.txt"?', "rect": [300, 300, 400, 30]},
                  {"id": "d0", "role": "button", "name": "Delete", "rect": [600, 400, 80, 30]}]
        other = [dict(asking[0], name='Delete "thesis-final.docx"?'), asking[1]]
        cases = {"the same screen": (rows("a.txt", "b.txt", "c.txt"), rows("a.txt", "b.txt", "c.txt"), 1),
                 "a list that moved up a row": (rows("a.txt", "b.txt", "c.txt"),
                                                rows("b.txt", "c.txt", "d.txt", top=110), 0),
                 "a question about another file": (asking, other, 0)}
        for label, (before, after, carried_out) in cases.items():
            gone = [{"action": "click", "target": "d0", "goto": "gone"}]
            data = {"name": "list", "start": "a", "goal_states": ["gone"], "states": {
                "a": {**SCREEN, "elements": before, "on": gone}, "b": {**SCREEN, "elements": after, "on": gone},
                "gone": {**SCREEN, "elements": []}}}
            index = next(i for i, e in enumerate(before, 1) if e["id"] == "d0")
            script = Script([call("click", element=f"e{index}", note="delete it"), call("fail", reason="enough")])
            backend, machine = make(script, ReplayComputer(data))

            def answer(ev: Any, machine: ReplayComputer = machine) -> str:
                machine.goto("b")
                return "allow"

            await turn(backend, answer=answer)
            self.assertEqual(len(machine.executed), carried_out, label)

    async def test_an_approval_for_a_bare_point_is_for_the_picture_it_was_asked_about(self):
        window = {"id": "win", "role": "window", "name": "Mail", "rect": [0, 0, 1000, 800]}
        state = {**SCREEN, "app": "Mail", "title": "Inbox", "elements": [window],
                 "on": [{"action": "click", "target": "win", "goto": "c"}]}
        data = {"name": "canvas", "start": "a", "goal_states": ["c"],
                "states": {"a": state, "b": state, "c": {**SCREEN, "elements": []}}}     # b: redrawn
        point = call("click", x=500, y=500, risk="commit", note="press it")
        for redrawn, carried_out in ((False, 1), (True, 0)):
            script = Script([point, call("fail", reason="enough")])
            backend, machine = make(script, ReplayComputer(data))

            def answer(ev: Any, redrawn: bool = redrawn, machine: ReplayComputer = machine) -> str:
                if redrawn:
                    machine.goto("b")
                return "allow"

            await turn(backend, answer=answer)
            self.assertEqual(len(machine.executed), carried_out, redrawn)

    async def test_an_answer_that_is_not_a_one_time_approval_lets_nothing_through(self):
        _, backend, machine = self.start()

        def cancel_vote(ev: Any) -> None:
            self.assertEqual(backend.broker.resolve(ev.request_id, "cancel").status, "delivered")

        _, events = await turn(backend, answer=cancel_vote)
        self.assertEqual((events[-1].type, machine.state), ("turn_error", "typed"))
        self.assertIn("not an approval", events[-1].error)

    async def test_a_repeat_says_so_and_still_needs_its_own_yes(self):
        box = {"id": "del", "role": "button", "name": "Delete draft", "rect": [10, 10, 100, 30]}
        data = {"name": "twice", "start": "a", "goal_states": ["c"], "states": {
            "a": {**SCREEN, "elements": [box], "on": [{"action": "click", "target": "del", "goto": "b"}]},
            "b": {**SCREEN, "elements": [box], "on": [{"action": "click", "target": "del", "goto": "c"}]},
            "c": {**SCREEN, "elements": []}}}
        delete = call("click", element="e1", note="delete a draft")
        backend, machine = make(Script([delete, delete, DONE], [YES]), ReplayComputer(data))
        _, events = await turn(backend, answer="allow")
        titles = [e.title for e in events if asks(e)]
        self.assertEqual(titles[0], 'Click "Delete draft"')
        self.assertIn("again", titles[1])
        self.assertEqual((len(titles), len(machine.executed), machine.goal_reached), (2, 2, True))


class LifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_machine_one_turn(self):
        backend, machine = make(Script([stall]))
        second = await backend.create_session()
        first, stream, accepted = await begin(backend)
        self.assertEqual((accepted.status, backend.is_busy(first), backend.is_busy(second)), ("accepted", True, False))
        for session in (first, second, "cua-unknown"):
            self.assertEqual((await backend.prompt(session, "Another thing.")).status, "rejected")
        self.assertEqual(await backend.cancel(second), "not_found")
        self.assertEqual(await backend.cancel(first, "some-other-job"), "not_found")
        self.assertEqual(await backend.cancel(first, accepted.job_ref), "stopping")
        events = await following(stream, ended)
        self.assertEqual(types(events), ["turn_started", "turn_error"])
        self.assertEqual((events[-1].error, events[-1].stop_reason, machine.executed), ("cancelled", "cancelled", []))
        caps = backend.capabilities()
        self.assertEqual((caps.steering, caps.permission_forwarding), ("none", True))
        self.assertFalse(hasattr(backend, "resume_session"))
        await backend.close()

    async def test_every_reader_gets_every_event_from_when_it_was_made(self):
        backend, _ = make(Script([OPEN, call("fail", reason="enough"), call("fail", reason="enough")]),
                          settings={"max_sessions": 2})
        everything = backend.events()                                   # no session: all of them
        session, one, _ = await begin(backend)
        two = backend.events(session.id)                                # a second reader, made after the prompt
        seen = [types(await following(stream, ended)) for stream in (one, two, everything)]
        whole = ["turn_started", "activity", "turn_error"]
        self.assertEqual(seen, [whole, whole[1:], whole])               # (what came before a reader is not its)
        other, _, _ = await begin(backend, "Something else.")
        both = await following(everything, ended)
        self.assertEqual(([e.session_id for e in both], one.queue.empty(), two.queue.empty()),
                         ([other.id, other.id], True, True))
        late = backend.events(other)                                    # made after the turn: nothing of it
        await backend.create_session()                                  # one session too many: the oldest goes
        self.assertEqual([ev async for ev in one] + [ev async for ev in two], [])            # its readers end
        self.assertEqual([ev async for ev in backend.events("cua-never-made")], [])
        await backend.close()
        self.assertEqual([ev async for ev in late] + [ev async for ev in everything], [])
        self.assertEqual(([ev async for ev in backend.events()], backend._readers), ([], []))

    async def test_idle_sessions_beyond_the_cap_are_dropped_oldest_first(self):
        backend, _ = make(Script(), settings={"max_sessions": 2})
        a, b, c = [await backend.create_session() for _ in range(3)]
        self.assertEqual([s["id"] for s in backend.sessions()], [b.id, c.id])
        self.assertEqual((await backend.prompt(a, "Send hello.")).status, "rejected")

    async def test_a_turn_waits_while_the_user_has_the_machine(self):
        script = Script([OPEN, WRITE, call("fail", reason="enough")])
        backend, machine = make(script)
        machine.paused = True
        session, stream, receipt = await begin(backend, "Send hello.")
        await asyncio.sleep(0.1)
        self.assertEqual((machine.executed, script.bodies), ([], []))      # nothing sent, nothing asked
        machine.paused = False
        events = await following(stream, ended)
        self.assertEqual(types(events)[:3], ["turn_started", "progress", "activity"])
        self.assertIn("paused", events[1].summary)
        self.assertEqual(len(machine.executed), 2)

    async def test_a_pause_that_does_not_end_fails_the_turn(self):
        backend, machine = make(Script([OPEN]), settings={"pause_timeout_s": 0.05})
        machine.paused = True
        _, events = await turn(backend)
        self.assertEqual((events[-1].type, machine.executed), ("turn_error", []))
        self.assertIn("kept using the computer", events[-1].error)

    async def test_a_machine_that_is_not_connected_ends_the_turn(self):
        class Unplugged(ReplayComputer):
            async def status(self) -> ComputerStatus:
                return ComputerStatus(connected=False)

        script = Script([OPEN])
        backend, machine = make(script, Unplugged(scenario()))
        _, events = await turn(backend)
        self.assertEqual((events[-1].error, machine.executed, script.bodies), ("the computer is not connected", [], []))

    async def test_a_stale_frame_is_answered_by_looking_again(self):
        backend, machine = make(Script([OPEN, call("fail", reason="enough")]))
        machine.inject(STALE_FRAME)
        _, events = await turn(backend)
        self.assertEqual((machine.state, [e.tool_status for e in events if e.type == "activity"]),
                         ("form", ["completed"]))

    async def test_actions_that_keep_failing_end_the_turn(self):
        backend, machine = make(Script([OPEN, OPEN, OPEN, OPEN]))
        machine.inject(USER_BUSY, 3)
        _, events = await turn(backend)
        self.assertEqual(([e.tool_status for e in events if e.type == "activity"], machine.executed),
                         (["failed"] * 3, []))
        self.assertIn("the last 3 actions failed (user_busy)", events[-1].error)
        self.assertEqual([e.summary for e in events if e.type == "progress"],
                         ["paused: the user is using the computer"])           # said once, not per refusal

    async def test_stopping_while_the_machine_is_carrying_out_an_action(self):
        class SlowMachine(ReplayComputer):
            async def act(self, actions: Any, frame_id: str) -> Any:
                await asyncio.sleep(30)

        backend, machine = make(Script([OPEN]), SlowMachine(scenario()))
        session, stream, receipt = await begin(backend, "Send hello.")
        await asyncio.sleep(0.05)
        self.assertEqual(await backend.cancel(session, receipt.job_ref), "stopping")
        events = await following(stream, ended)
        self.assertEqual((types(events), events[-1].error), (["turn_started", "turn_error"], "cancelled"))
        self.assertIn("while an action was being carried out: open the form", events[-1].detail)
        await asyncio.sleep(0.01)
        self.assertEqual(await backend.cancel(session, receipt.job_ref), "not_found")
        self.assertTrue(session and stream.queue.empty())   # one terminal event, no more
        self.assertIn('may or may not have happened: click "Open form"', backend._sessions[session.id].history[-1])

    async def test_a_stopped_turn_keeps_the_machine_until_it_has_let_go(self):
        class Reluctant(ReplayComputer):
            slow, at_once, overlapped = True, 0, False

            async def act(self, actions: Any, frame_id: str) -> Any:
                self.at_once += 1
                self.overlapped = self.overlapped or self.at_once > 1
                try:
                    if self.slow:
                        self.slow = False
                        try:
                            await asyncio.sleep(30)
                        finally:
                            await asyncio.sleep(0.05)           # giving up an action takes a moment
                    return await super().act(actions, frame_id)
                finally:
                    self.at_once -= 1

        machine = Reluctant(scenario())
        machine.goto("typed")
        send = call("click", element="e2", note="send it")
        backend, _ = make(Script([send, send, DONE], [YES]), machine)
        session, stream, receipt = await begin(backend, "Send it.")
        request = (await following(stream, asks))[-1]
        await backend.respond_permission(request.request_id, "allow")
        await asyncio.sleep(0.05)                               # the machine has the action now
        self.assertEqual(await backend.cancel(session, receipt.job_ref), "stopping")
        self.assertEqual(await backend.cancel(session, receipt.job_ref), "stopping")      # asked twice: the same
        self.assertEqual((backend.is_busy(session), backend.sessions()[0]["state"]), (True, "busy"))
        self.assertEqual((await backend.prompt(session, "Send it again.")).status, "rejected")
        end = (await following(stream, ended))[-1]
        self.assertEqual((end.error, end.detail), ("cancelled", "stopped while an action was being carried out: "
                                                                "send it"))
        # with the terminal event the session knows what may have happened, and the machine is free: no waiting
        self.assertEqual((backend.is_busy(session), backend._job), (False, None))
        _, events = await turn(backend, session, "Send it again.", answer="allow")
        titles = [e.title for e in events if asks(e)]
        self.assertEqual((len(titles), "again" in titles[0], events[-1].type), (1, True, "turn_complete"))
        self.assertFalse(machine.overlapped)

    async def test_a_stopped_turn_does_nothing_more_when_the_machine_ignored_the_stop(self):
        class Deaf(ReplayComputer):
            async def act(self, actions: Any, frame_id: str) -> Any:
                with contextlib.suppress(asyncio.CancelledError):       # the stop is eaten: the action is finished
                    await asyncio.sleep(0.2)
                return await super().act(actions, frame_id)

        machine = Deaf(scenario())
        machine.goto("form")
        script = Script([WRITE, SEND])
        backend, _ = make(script, machine)
        session, stream, receipt = await begin(backend, "Send hello.")
        await asyncio.sleep(0.05)                                       # the machine has the typing action
        self.assertEqual(await backend.cancel(session, receipt.job_ref), "stopping")
        events = await following(stream, ended)
        await asyncio.sleep(0.05)
        # the action it had went through; no further look, no further model call, no request to the user
        self.assertEqual((types(events), events[-1].error), (["turn_started", "activity", "turn_error"], "cancelled"))
        self.assertEqual(([e["target"] for e in machine.executed], len(script.bodies)), (["msg"], 1))
        self.assertEqual((backend.broker.pending(), backend._job, stream.queue.empty()),
                         ([], None, True))

    async def test_close_does_not_wait_for_ever_and_survives_being_cut_short(self):
        class Stubborn(ReplayComputer):
            async def act(self, actions: Any, frame_id: str) -> Any:
                for _ in range(10):                                     # half a second, whatever is asked
                    with contextlib.suppress(asyncio.CancelledError):
                        await asyncio.sleep(0.05)
                return await super().act(actions, frame_id)

        for cut_short in (False, True):
            machine = Stubborn(scenario())
            backend, _ = make(Script([OPEN]), machine, settings={"close_wait_s": 0.1})
            session, stream, receipt = await begin(backend, "Send hello.")
            await asyncio.sleep(0.05)
            job_task = backend._job.task
            started = time.monotonic()
            if cut_short:
                with self.assertRaises(TimeoutError):
                    await asyncio.wait_for(backend.close(), 0.02)
            else:
                await backend.close()
            self.assertLess(time.monotonic() - started, 0.3, cut_short)     # (the machine needs 0.5 s)
            rest = [ev async for ev in stream]                          # the stream has its end
            self.assertEqual((types(rest), rest[-1].error, machine.closed),
                             (["turn_started", "turn_error"], "cancelled", True), cut_short)
            self.assertIn("while an action was being carried out", rest[-1].detail)
            job_task.cancel()
            await asyncio.wait({job_task}, timeout=3)

    async def test_a_turn_cancelled_by_something_else_says_what_was_under_way(self):
        class Slow(ReplayComputer):
            async def act(self, actions: Any, frame_id: str) -> Any:
                await asyncio.sleep(30)

        backend, machine = make(Script([OPEN]), Slow(scenario()))
        session, stream, receipt = await begin(backend, "Send hello.")
        await asyncio.sleep(0.05)
        backend._job.task.cancel()                                      # not through ``cancel``: the loop going down
        events = await following(stream, ended)
        self.assertEqual((types(events), events[-1].error, events[-1].detail),
                         (["turn_started", "turn_error"], "cancelled",
                          "stopped while an action was being carried out: open the form"))
        self.assertEqual((backend._job, backend._sessions[session.id].history[-1].startswith("(the task ended")),
                         (None, True))

    async def test_a_turn_stopped_before_its_first_step(self):
        script = Script([OPEN])
        backend, machine = make(script)
        session, stream, receipt = await begin(backend, "Send hello.")
        self.assertEqual(await backend.cancel(session, receipt.job_ref), "stopping")      # its task has not run yet
        events = await following(stream, ended)
        self.assertEqual((types(events), events[-1].error), (["turn_started", "turn_error"], "cancelled"))
        self.assertEqual((backend._job, machine.executed, script.bodies), (None, [], []))
        self.assertEqual((await backend.prompt(session, "Send hello.")).status, "accepted")
        await backend.close()

    async def test_a_machine_that_goes_away_while_the_user_has_it(self):
        class Leaving(ReplayComputer):
            still_paused, polls, looks = False, 0, 0

            async def status(self) -> ComputerStatus:
                self.polls += 1
                if self.polls == 1:
                    return ComputerStatus(paused=True)
                return ComputerStatus(paused=self.still_paused, connected=False)

            async def observe(self) -> Any:
                self.looks += 1
                return await super().observe()

        for still_paused in (False, True):
            script, machine = Script([OPEN]), Leaving(scenario())
            machine.still_paused = still_paused
            backend, _ = make(script, machine, settings={"pause_timeout_s": 5})
            _, events = await turn(backend)
            self.assertEqual((events[-1].error, machine.polls, machine.looks, script.bodies),
                             ("the computer is not connected", 2, 0, []), still_paused)

    async def test_a_commit_action_cut_off_under_way_counts_as_done_once(self):
        class SlowOnce(ReplayComputer):
            slow = True

            async def act(self, actions: Any, frame_id: str) -> Any:
                if self.slow:
                    self.slow = False
                    await asyncio.sleep(30)
                return await super().act(actions, frame_id)

        machine = SlowOnce(scenario())
        machine.goto("typed")
        send = call("click", element="e2", note="send it")
        backend, _ = make(Script([send, send, DONE], [YES]), machine, settings={"max_seconds": 0.3})
        session, events = await turn(backend, answer="allow")
        self.assertIn("time budget exhausted", events[-1].error)
        self.assertIn("may or may not have happened: send it", events[-1].detail)
        _, events = await turn(backend, session, "Try once more.", answer="allow")
        titles = [e.title for e in events if asks(e)]
        self.assertEqual((len(titles), "again" in titles[0], events[-1].type), (1, True, "turn_complete"))

    async def test_a_failure_of_the_machine_is_not_taken_for_the_deadline(self):
        class Broken(ReplayComputer):
            async def act(self, actions: Any, frame_id: str) -> Any:
                raise TimeoutError("the driver did not answer; internal detail")

        backend, _ = make(Script([OPEN]), Broken(scenario()))
        with self.assertLogs("alicization.harness.cua.runner", level="ERROR"):
            _, events = await turn(backend)
        self.assertEqual(events[-1].error, "the computer failed (TimeoutError)")
        self.assertIn("may or may not have happened: open the form", events[-1].detail)
        self.assertNotIn("internal detail", json.dumps([e.to_dict() for e in events]))

    async def test_a_machine_that_says_why_it_cannot_go_on_is_quoted_in_one_bounded_line(self):
        class Gone(ReplayComputer):
            said = "the window is gone"

            async def act(self, actions: Any, frame_id: str) -> Any:
                raise ComputerError(self.said)

        backend, _ = make(Script([OPEN]), Gone(scenario()))
        with self.assertNoLogs("alicization.harness.cua.runner", level="ERROR"):
            _, events = await turn(backend)
        self.assertEqual((events[-1].type, events[-1].error), ("turn_error", "the computer failed: the window is gone"))
        Gone.said = "line one\nline two\x1b[2J\x00 " + "x" * 5000
        backend, _ = make(Script([OPEN]), Gone(scenario()))
        _, events = await turn(backend)
        said = events[-1].error
        self.assertTrue(said.startswith("the computer failed: line one line two [2J x"), said)
        self.assertTrue(said.isprintable() and len(said) <= 230, len(said))
        Gone.said = ""
        backend, _ = make(Script([OPEN]), Gone(scenario()))
        _, events = await turn(backend)
        self.assertEqual(events[-1].error, "the computer failed: no reason given")

    async def test_what_a_machine_says_of_a_carried_out_action_reaches_the_model_and_the_trace(self):
        class Unsure(ReplayComputer):
            async def act(self, actions: Any, frame_id: str) -> Any:
                results = await super().act(actions, frame_id)
                typed = next((a.text for a in actions if a.kind == "type"), "").replace(" ", "\r\n")
                note = f"sent, effect\nnot verified {typed} " + "y" * 500
                return [ActionResult(True, None, note) if r.ok else r for r in results]

        script = Script([OPEN, WRITE, DONE], [YES])
        backend, _ = make(script, Unsure(scenario()))
        backend.trace = []
        _, events = await turn(backend)
        self.assertEqual(events[-1].type, "turn_complete")
        history = script.text_of(1)
        self.assertIn("1. click", history)
        self.assertIn("-> ok (sent, effect not verified", history)
        self.assertNotIn("hello world", script.text_of(2).split("-> ok (", 2)[2])     # typed text is scrubbed
        effects = [step["effect"] for step in backend.trace if "effect" in step]
        self.assertEqual(len(effects), 2)
        self.assertTrue(all(e.startswith("sent, effect not verified") and len(e) <= 200 for e in effects), effects)
        self.assertNotIn("hello world", json.dumps(backend.trace))
        self.assertNotIn("world", "".join(effects) + script.text_of(2).split("Screen now")[0].split("Steps so far")[1])

    async def test_what_a_machine_says_of_a_failed_action_is_passed_on_and_a_maybe_marks_the_next_asking(self):
        class Failing(ReplayComputer):
            """A machine whose next click fails the way the test says."""
            first: Any = None

            async def act(self, actions: Any, frame_id: str) -> Any:
                if self.first is not None and actions[0].kind == "click":
                    first, self.first = self.first, None
                    return [first]
                return await super().act(actions, frame_id)

        send = call("click", element="e2", note="send it")
        cases = ((ActionResult(False, "no_answer", "it may or\r\nmay  not have happened", maybe=True),
                  "-> failed: no_answer (it may or may not have happened)\n", [False, True]),
                 (ActionResult(False, "not_allowed", "nothing was sent hello world"),     # (typed text is scrubbed)
                  "-> failed: not_allowed (nothing was sent [text])\n", [False, False]),
                 (ActionResult(False, "no_answer"), "-> failed: no_answer\n", [False, False]),
                 # A machine that says both "look again" and "it may have happened" is not tried again unasked.
                 (ActionResult(False, STALE_FRAME, "it may or may not have happened", maybe=True),
                  "-> failed: stale_frame (it may or may not have happened)\n", [False, True]))
        for first, told, marked in cases:
            with self.subTest(first=first):
                machine = Failing(scenario())
                machine.goto("typed")
                machine.first = first
                script = Script([WRITE, send, send, DONE], [YES])
                backend, _ = make(script, machine)
                backend.trace = []
                _, events = await turn(backend, answer="allow")
                self.assertEqual(events[-1].type, "turn_complete")
                self.assertIn(told, script.text_of(2))                           # the model reads it next
                self.assertEqual(["again" in e.title for e in events if asks(e)], marked)
                failed = [step for step in backend.trace if step.get("result") == first.code]
                self.assertEqual([step.get("effect") for step in failed], [told[told.find("(") + 1:-2] or None]
                                 if "(" in told else [None])
                self.assertNotIn("hello world", json.dumps(backend.trace))

    def test_typed_text_is_taken_out_of_what_a_machine_says_however_it_is_spaced(self):
        typed = [_Typed.of("hello world"), _Typed.of("pass\u200dword 12")]
        for said in ("hello world", "hello\r\nworld", "hello  world", "hello\n\nworld", "hello\tworld",
                     "HELLO\x1bWORLD", "hello\x00world", "hello\u2028world", "pass\u200dword 12",
                     "pass\u200dword\r\n12"):
            with self.subTest(said=repr(said)):
                self.assertEqual(_plain(f"failed: {said} (ok)", typed), "failed: [text] (ok)")
        self.assertEqual(_plain("the window\r\nis  gone\x1b[2J", typed), "the window is gone [2J")
        self.assertEqual(len(_plain("x" * 5000, typed)), 200)

    async def test_every_pause_is_said_once(self):
        machine = ReplayComputer(scenario())
        machine.paused = True

        async def unusable_and_the_user_is_back() -> Any:
            machine.paused = True
            asyncio.get_running_loop().call_later(0.05, setattr, machine, "paused", False)
            return []

        backend, _ = make(Script([unusable_and_the_user_is_back, call("fail", reason="enough")]), machine)
        asyncio.get_running_loop().call_later(0.05, setattr, machine, "paused", False)
        _, events = await turn(backend)
        self.assertEqual([e.summary for e in events if e.type == "progress"],
                         ["paused: the user is using the computer"] * 2)

    async def test_a_session_keeps_a_bounded_history_and_notes_dropped_calls(self):
        nothing = call("wait", seconds=0, note="wait a moment")
        script = Script([[OPEN, SEND], nothing, nothing, nothing, call("fail", reason="enough")])
        backend, machine = make(script, settings={"history_max": 3})
        session, _ = await turn(backend)
        self.assertEqual([e["target"] for e in machine.executed if e["kind"] == "click"], ["open"])
        self.assertIn("1 more function calls in the same answer were ignored", script.text_of(1))
        self.assertEqual(len(backend._sessions[session.id].history), 3)

    async def test_the_step_budget_counts_every_decision(self):
        nothing = call("click", x=900, y=900, note="click on nothing")
        script = Script([nothing, [], nothing, nothing])
        backend, _ = make(script, settings={"max_steps": 3, "invalid_decisions": 3})
        _, events = await turn(backend, answer="allow")
        self.assertEqual(len(script.bodies), 3)
        self.assertIn("step budget exhausted (3 steps)", events[-1].error)

    async def test_the_deadline_covers_a_model_call_that_never_returns(self):
        backend, machine = make(Script([stall]), settings={"max_seconds": 0.1})
        _, events = await turn(backend)
        self.assertEqual((types(events), machine.executed), (["turn_started", "turn_error"], []))
        self.assertIn("time budget exhausted", events[-1].error)

    async def test_the_same_step_on_a_screen_that_does_not_change(self):
        again = call("click", element="e2", note="click the search field")
        script = Script([again] * 6)
        backend, machine = make(script)
        _, events = await turn(backend)
        self.assertEqual((len(machine.executed), len(script.bodies)), (4, 5))
        self.assertIn("stuck", events[-1].error)
        self.assertNotIn("do not repeat it", script.text_of(2))
        self.assertIn("do not repeat it", script.text_of(3))

    async def test_stopping_drops_what_was_not_handed_over_and_close_leaves_nothing(self):
        script = Script([OPEN, WRITE, SEND])
        backend, machine = make(script)
        session, stream, receipt = await begin(backend, "Send hello.")
        await following(stream, asks)
        job_task = backend._job.task
        await backend.close()
        rest = [ev async for ev in stream]
        self.assertEqual(types(rest), ["permission_resolved", "turn_error"])
        self.assertEqual((rest[-1].job_ref, rest[-1].error), (receipt.job_ref, "cancelled"))
        self.assertTrue(job_task.done())
        self.assertEqual((backend.broker.pending(), machine.state, machine.closed), ([], "typed", True))
        self.assertEqual((await backend.prompt(session, "More.")).status, "rejected")


def board() -> dict[str, Any]:
    """One window with a file, two folders, a list, a slider, a password field and a disabled button. From "desk":
    dragging the file into Archive leads to "filed", scrolling the list down to "scrolled", Cmd+S to "saved",
    Cmd+Shift+Z to "desk" again, Escape to "closed". The other states are "desk" with one thing different."""
    els = [{"id": "file", "role": "image", "name": "report.pdf", "rect": [100, 100, 80, 80]},
           {"id": "archive", "role": "group", "name": "Archive", "rect": [400, 100, 200, 200]},
           {"id": "old", "role": "group", "name": "Old", "rect": [700, 100, 200, 200]},
           {"id": "inbox", "role": "list", "name": "Inbox", "rect": [100, 400, 400, 300]},
           {"id": "volume", "role": "slider", "name": "Volume", "rect": [600, 500, 300, 20]},
           {"id": "pw", "role": "secure text field", "name": "Password", "rect": [600, 600, 300, 30],
            "secure": True},
           {"id": "off", "role": "button", "name": "Off", "rect": [600, 700, 100, 40], "enabled": False}]
    on = [{"action": "drag", "target": "file", "to": "archive", "goto": "filed"},
          {"action": "scroll", "target": "inbox", "direction": "down", "goto": "scrolled"},
          {"action": "key", "key": "s", "modifiers": ["cmd"], "goto": "saved"},
          {"action": "key", "key": "z", "modifiers": ["shift", "cmd"], "goto": "desk"},
          {"action": "key", "key": "escape", "goto": "closed"}]
    window = {**SCREEN, "app": "Desk", "title": "Board"}
    moved = [dict(e, rect=[400, 450, 200, 200]) if e["id"] == "archive" else e for e in els]
    renamed = [dict(e, name="Archive 2") if e["id"] == "archive" else e for e in els]
    more = [*els, {"id": "note", "role": "text", "name": "1 new", "rect": [10, 10, 60, 20]}]
    end = {**SCREEN, "elements": []}
    return {"name": "board", "task": "Tidy up.", "start": "desk", "goal_states": ["filed"], "states": {
        "desk": {**window, "elements": els, "on": on},
        "repainted": {**window, "elements": els, "on": on},                # another picture, the same controls
        "retitled": {**window, "title": "Board (2)", "elements": els, "on": on},
        "gone": {**window, "elements": [e for e in els if e["id"] != "archive"]},
        "moved": {**window, "elements": moved}, "renamed": {**window, "elements": renamed},
        "more": {**window, "elements": more, "on": on},
        "filed": end, "scrolled": end, "saved": end, "closed": end}}


# the element list of "desk", as the model is shown it
FILE, ARCHIVE, OLD, INBOX, VOLUME, PASSWORD, OFF = (f"e{i}" for i in range(1, 8))
DRAG = call("drag", element=FILE, to_element=ARCHIVE, note="file the report")
SAVE = call("press_key", key="s", modifiers=["cmd"], note="save")


class Plain:
    """A machine written before machines said what they can do: it has no ``kinds``."""

    def __init__(self, inner: ReplayComputer):
        self.inner = inner

    async def observe(self) -> Observation:
        return await self.inner.observe()

    async def act(self, actions: list[Action], frame_id: str) -> list[ActionResult]:
        return await self.inner.act(actions, frame_id)

    async def status(self) -> ComputerStatus:
        return await self.inner.status()

    async def close(self) -> None:
        await self.inner.close()


def functions(body: dict[str, Any]) -> list[str]:
    return [t["function"]["name"] for t in body["tools"]]


class KindsTests(unittest.IsolatedAsyncioTestCase):
    """Which kinds of action there are is the machine's to say, and everything asks the machine."""

    def test_what_a_machine_says_and_what_is_made_of_it(self):
        class Says:
            def __init__(self, kinds: Any):
                self.kinds = kinds

        self.assertEqual(kinds_of(object()), frozenset(BASE_KINDS))
        self.assertEqual(kinds_of(Says(["click", "scroll", "hover"])), {"click", "scroll"})    # hover: unknown here
        for nothing in ((), [], "click", 7):
            self.assertEqual(kinds_of(Says(nothing)), frozenset(), nothing)
        self.assertEqual(offered(), ["click", "type_text", "wait", "done", "fail"])
        self.assertEqual(offered(ACTION_KINDS),
                         ["click", "type_text", "wait", "scroll", "press_key", "drag", "done", "fail"])
        self.assertEqual(offered(()), ["done", "fail"])
        self.assertEqual(rules("pixel"), RULES.format(coords=COORD_RULES["pixel"]))     # the text it always had
        every = rules("norm1000", ACTION_KINDS)
        for said in ("Scroll when what you need is not on the screen yet", "Never use it to enter text",
                     "a short list of keys and shortcuts", "`drag` presses on one place",
                     "always needs the user's yes"):
            self.assertIn(said, every)

    async def test_a_machine_that_says_nothing_is_treated_as_before(self):
        script = Script([OPEN, WRITE, SEND, DONE], [YES])
        machine = ReplayComputer(scenario())
        plain = Plain(machine)
        self.assertIsInstance(plain, Computer)
        backend, _ = make(script, plain)
        _, events = await turn(backend, answer="allow")
        self.assertEqual((events[-1].type, machine.goal_reached), ("turn_complete", True))
        self.assertEqual(functions(script.bodies[0]), ["click", "type_text", "wait", "done", "fail"])
        self.assertEqual(script.bodies[0]["messages"][0]["content"], RULES.format(coords=COORD_RULES["norm1000"]))
        await backend.close()

    async def test_functions_and_rules_follow_the_machine(self):
        some = {**board(), "kinds": ["click", "type", "wait", "scroll"]}
        for state in some["states"].values():
            state["on"] = [r for r in state.get("on", []) if r["action"] == "scroll"]
        none = {**scenario(), "kinds": []}
        none["states"] = {name: {**state, "on": []} for name, state in none["states"].items()}
        for data, names in ((some, ["click", "type_text", "wait", "scroll", "done", "fail"]),
                            (none, ["done", "fail"])):
            script = Script([call("fail", reason="enough")])
            backend, _ = make(script, ReplayComputer(data))
            await turn(backend)
            told = script.bodies[0]["messages"][0]["content"]
            self.assertEqual(functions(script.bodies[0]), names)
            self.assertEqual(("`scroll`" in told, "press_key" in told, "`drag`" in told, "type_text" in told),
                             ("scroll" in names, False, False, "type_text" in names))
            await backend.close()

    async def test_a_machine_without_a_kind_gives_the_same_answer_everywhere(self):
        data = {**board(), "kinds": ["click", "type", "wait", "scroll"]}
        for state in data["states"].values():
            state["on"] = [r for r in state.get("on", []) if r["action"] == "scroll"]
        machine = ReplayComputer(data)
        kinds = kinds_of(machine)
        script = Script([SAVE, DRAG])
        backend, _ = make(script, machine)
        _, events = await turn(backend)
        self.assertIn("2 unusable answers in a row", events[-1].error)            # the parser: no such functions
        self.assertIn("unknown tool 'drag'", events[-1].error)
        self.assertNotIn("press_key", functions(script.bodies[0]))                 # what the model was offered
        self.assertNotIn("press_key", script.bodies[0]["messages"][0]["content"])  # and told
        old, new = await machine.observe(), await machine.observe()
        for action in (Action("key", key="escape"),
                       Action("drag", element=old.elements[0].ref, to_element=old.elements[1].ref)):
            verdict = classify(action, old.elements, "normal", kinds)              # the gate, at the first look
            self.assertEqual((verdict.cls, "this machine cannot" in verdict.reason), (REJECTED, True))
            allowed = classify(action, old.elements, "normal", ACTION_KINDS)       # what was once let through
            self.assertIsNone(_reaim(action, old, new, "normal", allowed, kinds))  # is not on the fresh frame
            self.assertIsNotNone(_reaim(action, old, new, "normal", allowed, ACTION_KINDS))
            aimed = _same_target(action, old, new)
            (res,) = await machine.act([aimed], new.frame_id)                      # the machine itself
            self.assertEqual((res.ok, res.code), (False, UNSUPPORTED))
        self.assertEqual((machine.executed, machine.state), ([], "desk"))
        await backend.close()


class WrittenDownTests(unittest.TestCase):
    """What the guides and the docstrings say about the actions there are."""

    def test_the_guides_name_the_actions_there_are_and_claim_nothing_that_was_not_seen(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        pages: dict[str, str] = {}
        for name in ("docs/computer-use.md", "docs/computer-use_ZH.md"):
            with open(os.path.join(root, name), encoding="utf-8") as fh:
                pages[name] = fh.read()
        package = os.path.join(root, "src", "alicization", "harness", "cua")
        for name in sorted(os.listdir(package)):
            if name.endswith(".py"):
                with open(os.path.join(package, name), encoding="utf-8") as fh:
                    pages[name] = fh.read()
        for name in ("docs/computer-use.md", "docs/computer-use_ZH.md"):
            for function in ("`scroll`", "`press_key`", "`drag`", "--auto-allow", "Cmd+Q", "Cmd+V", "Chromium"):
                self.assertIn(function, pages[name], name)
        gone = ("Keyboard shortcuts, dragging and scrolling are not in the action space", "No scrolling, no dragging",
                "It cannot scroll, drag or press keyboard shortcuts", "five functions", "不能滚动，不能拖拽",
                "只有三种操作", "五个函数")
        for name, text in pages.items():
            for sentence in gone:
                self.assertNotIn(sentence, text, name)
        self.assertIn("has not been\nrun on a real Mac or against a real Cua Driver", pages["docs/computer-use.md"])
        self.assertIn("还没有在真实的 Mac 或真实的 Cua Driver 上运行过", pages["docs/computer-use_ZH.md"])
        self.assertIn("never been measured on real apps", pages["docs/computer-use.md"])
        self.assertIn("None of this\nhas been measured on real apps", pages["keys.py"])
        self.assertIn("which this gate cannot see", pages["risk.py"])


class HandsGrammarTests(unittest.IsolatedAsyncioTestCase):
    """What ``scroll``, ``press_key`` and ``drag`` may say, and that nothing else is carried out."""

    async def asyncSetUp(self):
        self.obs = await ReplayComputer(board()).observe()
        self.index = index_elements(self.obs, 120)
        self.refs = {name: el.ref for name, el in self.index.items()}

    def parse(self, name: str, coords: str = "pixel", **args: Any) -> Any:
        return parse_decision([call(name, **args)], self.obs, self.index, coords, ACTION_KINDS)

    def test_each_function_becomes_one_action(self):
        a = self.parse("scroll", element=INBOX, direction="down", note="further").action
        self.assertEqual((a.kind, a.element, a.direction, a.amount, a.unit),
                         ("scroll", self.refs[INBOX], "down", 3, "line"))
        a = self.parse("scroll", x=300, y=500, direction="up", amount=10, by="page", risk="x").action
        self.assertEqual((a.point, a.direction, a.amount, a.unit), ((300.0, 500.0), "up", 10, "page"))
        d = self.parse("scroll", coords="norm1000", x=500, y=500, direction="left", amount=None, by=None)
        self.assertEqual((d.action.point, d.action.amount, d.action.unit, d.note),
                         ((500.0, 400.0), 3, "line", "scroll left at (500, 400)"))
        self.assertEqual(self.parse("scroll", x=1, y=1, direction="up", risk="commit").risk, "commit")
        a = self.parse("press_key", key="escape").action
        self.assertEqual((a.kind, a.key, a.modifiers, a.element, a.point), ("key", "escape", (), None, None))
        self.assertEqual(self.parse("press_key", key="enter").action, self.parse("press_key", key="return").action)
        self.assertEqual(self.parse("press_key", key="z", modifiers=["shift", "cmd"]).action,
                         self.parse("press_key", key="z", modifiers=["cmd", "shift"]).action)
        d = self.parse("press_key", key="z", modifiers=["shift", "cmd"])
        self.assertEqual((d.action.modifiers, d.note), (("cmd", "shift"), "press Cmd+Shift+Z"))
        self.assertEqual(self.parse("press_key", key="q", modifiers=["cmd"]).kind, "action")   # the gate's to refuse
        d = self.parse("drag", element=FILE, to_element=ARCHIVE)
        self.assertEqual((d.action.kind, d.action.element, d.action.to_element, d.note),
                         ("drag", self.refs[FILE], self.refs[ARCHIVE], 'drag "report.pdf" to "Archive"'))
        a = self.parse("drag", coords="norm1000", x=140, y=175, to_element=ARCHIVE).action
        self.assertEqual((a.point, a.element, a.to_element), ((140.0, 140.0), None, self.refs[ARCHIVE]))
        a = self.parse("drag", element=VOLUME, to_x=800, to_y=510).action
        self.assertEqual((a.element, a.to_element, a.to_point), (self.refs[VOLUME], None, (800.0, 510.0)))

    def test_an_argument_given_twice_is_an_unusable_answer(self):
        twice = {
            "press_key": '{"key":"tab","modifiers":["ctrl"],"modifiers":[],"note":"next"}',
            "scroll": '{"element":"%s","direction":"up","direction":"down"}' % INBOX,
            "drag": '{"element":"%s","to_x":10,"to_y":10,"to_x":500}' % FILE,
            "click": '{"element":"%s","element":"%s"}' % (FILE, ARCHIVE),
        }
        for name, arguments in twice.items():
            step = call(name)
            step["function"]["arguments"] = arguments
            d = parse_decision([step], self.obs, self.index, "pixel", ACTION_KINDS)
            self.assertEqual((d.kind, d.action), ("invalid", None), name)
            self.assertIn("given twice", d.text, name)
        nested = call("press_key")                    # (also inside a value: the whole answer is one statement)
        nested["function"]["arguments"] = '{"key":"tab","modifiers":[{"a":1,"a":2}]}'
        self.assertEqual(parse_decision([nested], self.obs, self.index, "pixel", ACTION_KINDS).kind, "invalid")

    def test_everything_else_is_an_unusable_answer(self):
        flat = Element("f:flat", "image", "Flat", Rect(10, 10, 0, 0))
        bare = Element("f:bare", "image", "Bare")
        off_screen = Element("f:off", "image", "Off screen", Rect(2000, 10, 40, 40))
        twin = Element("f:twin", "image", "Twin", Rect(120, 120, 40, 40))              # the middle of "report.pdf"
        self.index.update(e90=flat, e91=bare, e92=off_screen, e93=twin)
        cases = {
            "a direction that is none": ("scroll", dict(element=INBOX, direction="diagonal")),
            "no direction": ("scroll", dict(element=INBOX)),
            "a unit that is none": ("scroll", dict(element=INBOX, direction="down", by="screen")),
            "no amount": ("scroll", dict(element=INBOX, direction="down", amount=0)),
            "too much": ("scroll", dict(element=INBOX, direction="down", amount=11)),
            "half a line": ("scroll", dict(element=INBOX, direction="down", amount=2.5)),
            "an amount that is a truth": ("scroll", dict(element=INBOX, direction="down", amount=True)),
            "an amount in quotes": ("scroll", dict(element=INBOX, direction="down", amount="3")),
            "a scroll nowhere": ("scroll", dict(direction="down")),
            "an argument scroll does not have": ("scroll", dict(element=INBOX, direction="down", speed=2)),
            "a key that is none": ("press_key", dict(key="f5")),
            "no key": ("press_key", dict()),
            "a key with its modifier in one word": ("press_key", dict(key="cmd+s")),
            "ctrl": ("press_key", dict(key="s", modifiers=["ctrl"])),
            "fn": ("press_key", dict(key="s", modifiers=["fn"])),
            "a modifier twice": ("press_key", dict(key="s", modifiers=["cmd", "cmd"])),
            "modifiers that are no list": ("press_key", dict(key="s", modifiers="cmd")),
            "modifiers that are no words": ("press_key", dict(key="s", modifiers=[1])),
            "modifier for modifiers": ("press_key", dict(key="s", modifier=["cmd"])),
            "a key aimed at an element": ("press_key", dict(key="escape", element=INBOX)),
            "a key aimed at a point": ("press_key", dict(key="escape", x=5, y=5)),
            "a letter": ("press_key", dict(key="s")),
            "a capital letter": ("press_key", dict(key="s", modifiers=["shift"])),
            "a letter with alt": ("press_key", dict(key="a", modifiers=["alt"])),
            "the space bar": ("press_key", dict(key="space")),
            "a drag from nowhere": ("drag", dict(to_element=ARCHIVE)),
            "a drag to nowhere": ("drag", dict(element=FILE)),
            "two ends where one belongs": ("drag", dict(element=FILE, to_element=ARCHIVE, to_x=5, to_y=5)),
            "two starts": ("drag", dict(element=FILE, x=5, y=5, to_element=ARCHIVE)),
            "half a point": ("drag", dict(element=FILE, to_x=5)),
            "an end nobody listed": ("drag", dict(element=FILE, to_element="e99")),
            "an end outside the picture": ("drag", dict(element=FILE, to_x=1000, to_y=5)),
            "a start outside the picture": ("drag", dict(x=-1, y=5, to_element=ARCHIVE)),
            "an end without a box": ("drag", dict(element=FILE, to_element="e91")),
            "a start without a box": ("drag", dict(element="e91", to_element=ARCHIVE)),
            "an end with an empty box": ("drag", dict(element=FILE, to_element="e90")),
            "an end whose middle is off the screen": ("drag", dict(element=FILE, to_element="e92")),
            "two elements with one middle": ("drag", dict(element=FILE, to_element="e93")),
            "an element and its own middle": ("drag", dict(element=FILE, to_x=140, to_y=140)),
            "an argument drag does not have": ("drag", dict(element=FILE, to_element=ARCHIVE, speed=2)),
        }
        for why, (name, args) in cases.items():
            self.assertEqual(self.parse(name, **args).kind, "invalid", why)
        self.assertIn("use type_text", self.parse("press_key", key="s").text)
        self.assertIn("use type_text", self.parse("press_key", key="space").text)
        self.assertIn("no target", self.parse("press_key", key="escape", element=INBOX).text)
        for name, args in (("scroll", dict(element=INBOX, direction="down")), ("press_key", dict(key="escape")),
                           ("drag", dict(element=FILE, to_element=ARCHIVE))):
            told = parse_decision([call(name, **args)], self.obs, self.index, "pixel")      # a plain machine
            self.assertEqual((told.kind, told.text), ("invalid", f"unknown tool {name!r}"))


class HandsGateTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.obs = await ReplayComputer(board()).observe()
        self.ref = {el.name: el.ref for el in self.obs.elements}

    def verdict(self, action: Action, declared: str = "normal") -> Any:
        return classify(action, self.obs.elements, declared, ACTION_KINDS)

    def test_scrolling(self):
        def scroll(**where: Any) -> Action:
            return Action("scroll", direction="down", amount=3, **where)

        rows = {
            "over a list": (scroll(element=self.ref["Inbox"]), "normal", NAVIGATE),
            "where nothing is known": (scroll(point=(990, 790)), "normal", NAVIGATE),
            "over a disabled control": (scroll(element=self.ref["Off"]), "normal", NAVIGATE),
            "over a password field": (scroll(element=self.ref["Password"]), "normal", NAVIGATE),
            "over a slider": (scroll(element=self.ref["Volume"]), "normal", COMMIT),
            "at a point of a slider": (scroll(point=(610, 505)), "normal", COMMIT),
            "when the model says so": (scroll(element=self.ref["Inbox"]), "commit", COMMIT),
        }
        for why, (action, declared, cls) in rows.items():
            self.assertEqual(self.verdict(action, declared).cls, cls, why)
        for role in ("AXSlider", "AXIncrementor", "stepper", "AXPopUpButton", "combo box", "AXComboBox",
                     "date picker", "AXValueIndicator", "level indicator", "spinbutton"):
            holder = Element("f:v", role, "", Rect(0, 0, 50, 50))
            self.assertEqual(classify(scroll(element="f:v"), (holder,), "normal", ACTION_KINDS).cls, COMMIT, role)
        for role in ("list", "AXScrollArea", "AXTable", "AXButton", "AXWebArea"):
            plain = Element("f:p", role, "", Rect(0, 0, 50, 50))
            self.assertEqual(classify(scroll(element="f:p"), (plain,), "normal", ACTION_KINDS).cls, NAVIGATE, role)
        # A slider that is disabled is judged the same whether it is named or lies under the point: a wheel does
        # not change it, so neither is asked about (and neither gets an approval it could never keep).
        off = Element("f:off", "AXSlider", "Brightness", Rect(0, 0, 50, 50), enabled=False)
        for why, action in {"named": scroll(element="f:off"), "under the point": scroll(point=(25, 25))}.items():
            self.assertEqual(classify(action, (off,), "normal", ACTION_KINDS).cls, NAVIGATE, why)

    def test_keys_are_judged_by_one_table_and_nothing_else(self):
        def key(combo: str) -> Action:
            *held, name = combo.split("+")
            return Action("key", key=name, modifiers=tuple(m for m in ("cmd", "alt", "shift") if m in held))

        moving = ("up", "down", "left", "right", "page_up", "page_down", "home", "end")
        goes = [f"{held}{k}" for k in moving for held in ("", "shift+", "alt+", "alt+shift+")]
        goes += ["escape", "tab", "shift+tab"]
        asked = ["return", "delete", "forward_delete", "cmd+s", "cmd+z", "cmd+shift+z", "cmd+f", "cmd+a",
                 "cmd+return"]
        never = ["cmd+q", "cmd+w", "cmd+h", "cmd+m", "cmd+n", "cmd+v", "cmd+c", "cmd+x", "cmd+shift+v", "cmd+tab",
                 "cmd+alt+escape", "cmd+shift+s", "cmd+alt+z", "shift+return", "alt+return", "alt+delete",
                 "cmd+delete", "cmd+left", "cmd+up", "shift+escape", "alt+tab", "cmd+b", "cmd+shift+a", "s",
                 "shift+s"]
        for combo in goes:
            self.assertEqual((self.verdict(key(combo)).cls, self.verdict(key(combo), "commit").cls),
                             (NAVIGATE, COMMIT), combo)
        for combo in asked:
            self.assertEqual((self.verdict(key(combo)).cls, self.verdict(key(combo), "commit").cls),
                             (COMMIT, COMMIT), combo)
        for combo in never:                           # not asked about either, whatever the model declares
            for declared in ("normal", "commit"):
                verdict = self.verdict(key(combo), declared)
                self.assertEqual((verdict.cls, verdict.reason), (REJECTED, "not a key this version presses"), combo)
        self.assertEqual(self.verdict(Action("key")).cls, REJECTED)              # a key press without a key

    def test_every_drag_is_asked_about_unless_it_is_never_done(self):
        def drag(start: Any, end: Any) -> Action:
            at = {"element": self.ref[start]} if isinstance(start, str) else {"point": start}
            to = {"to_element": self.ref[end]} if isinstance(end, str) else {"to_point": end}
            return Action("drag", **at, **to)

        rows = {
            "between two ordinary things": (drag("report.pdf", "Archive"), COMMIT, "report.pdf", "Archive"),
            "between two points": (drag((110, 110), (450, 150)), COMMIT, "report.pdf", "Archive"),
            "where nothing is known": (drag((990, 790), (980, 780)), COMMIT, None, None),
            "along a slider": (drag("Volume", (800, 510)), COMMIT, "Volume", "Volume"),
            "into a password field": (drag("report.pdf", "Password"), REFUSED, "report.pdf", "Password"),
            "to a point of a password field": (drag("report.pdf", (650, 610)), REFUSED, "report.pdf", "Password"),
            "out of a password field": (drag("Password", "Archive"), REFUSED, "Password", "Archive"),
            "from a disabled control": (drag("Off", "Archive"), REJECTED, "Off", "Archive"),
            "to a disabled control": (drag("report.pdf", "Off"), REJECTED, "report.pdf", "Off"),
            "to a point of a disabled control": (drag("report.pdf", (610, 710)), REJECTED, "report.pdf", "Off"),
            "a password field before a disabled control": (drag("Off", "Password"), REFUSED, "Off", "Password"),
        }
        for why, (action, cls, start, end) in rows.items():
            for declared in ("normal", "commit"):
                verdict = self.verdict(action, declared)
                named = (verdict.target.name if verdict.target else None, verdict.end.name if verdict.end else None)
                self.assertEqual((verdict.cls, *named), (cls, start, end), why)
        named_secret = Element("f:n", "text field", "Passcode", Rect(0, 0, 50, 50))     # by its name alone
        plain = Element("f:p", "image", "photo", Rect(100, 100, 50, 50))
        verdict = classify(Action("drag", element="f:p", to_element="f:n"), (named_secret, plain), "normal",
                           ACTION_KINDS)
        self.assertEqual((verdict.cls, verdict.end.name), (REFUSED, "Passcode"))


class HandsLoopTests(unittest.IsolatedAsyncioTestCase):
    """The loop around the new actions: what it calls them, when it takes two for one, what a yes is worth."""

    def start(self, steps: Any, settings: dict[str, Any] | None = None,
              machine: ReplayComputer | None = None) -> tuple[Script, CuaRunnerBackend, ReplayComputer]:
        script = Script([*steps, call("fail", reason="enough")])
        backend, machine = make(script, machine or ReplayComputer(board()), settings)
        backend.trace = []
        return script, backend, machine

    async def test_words_and_records(self):
        steps = [call("scroll", element=INBOX, direction="up", note="look up"),
                 call("scroll", x=990, y=790, direction="down", amount=1, by="page", note="the corner"),
                 call("press_key", key="tab", modifiers=["shift"], note="back one"),
                 SAVE]
        script, backend, machine = self.start(steps)
        _, events = await turn(backend, answer="deny")
        told = script.text_of(3)
        for line in ('1. scroll up 3 lines over "Inbox" (look up) -> ok',
                     "2. scroll down 1 page at (990, 632) (the corner) -> ok",     # (790 of 1000, in pixels)
                     "3. press Shift+Tab (back one) -> ok"):
            self.assertIn(line, told)
        ask = next(e for e in events if asks(e))
        self.assertEqual(ask.title, 'Press Cmd+S in the window "Board" of Desk: the key goes to whatever has the '
                                    'keyboard focus there')
        self.assertEqual((ask.details.tool_name, machine.state), ("key", "desk"))
        save_key, seen = Action("key", key="s", modifiers=("cmd",)), await machine.observe()
        for title, app, words in (("  ", "Desk", "Press Cmd+S in Desk: "), ("Board", " ", 'in the window "Board": '),
                                  (None, None, "Press Cmd+S: "), (" \n", "\t", "Press Cmd+S: ")):
            named = dataclasses.replace(seen, title=title, app=app)          # (a name of blanks names nothing)
            self.assertIn(words, _asked(save_key, "Press Cmd+S", named), (title, app))
        scroll, corner, tab, save = backend.trace
        self.assertEqual((scroll["kind"], scroll["target"], scroll["direction"], scroll["amount"], scroll["unit"]),
                         ("scroll", '"Inbox"', "up", 3, "line"))
        self.assertEqual((corner["target"], corner["amount"], corner["unit"]), (None, 1, "page"))
        self.assertEqual((tab["kind"], tab["key"], tab["modifiers"], tab["risk"]),
                         ("key", "tab", ["shift"], NAVIGATE))
        self.assertEqual((save["key"], save["modifiers"], save["risk"], save["result"]),
                         ("s", ["cmd"], COMMIT, "not_approved"))
        for step in backend.trace:                      # how long the machine took: the look, and the action
            self.assertTrue(step["look_ms"] >= 0 and step["status_ms"] >= 0, step)
            self.assertEqual("act_ms" in step, step["result"] == "ok", step)
        await backend.close()
        script, backend, machine = self.start([DRAG])
        _, events = await turn(backend, answer="allow")
        ask = next(e for e in events if asks(e))
        self.assertEqual((ask.title, ask.details.tool_name), ('Drag "report.pdf" to "Archive"', "drag"))
        self.assertEqual((backend.trace[0]["target"], backend.trace[0]["end"], backend.trace[0]["result"]),
                         ('"report.pdf"', '"Archive"', "ok"))
        self.assertEqual(machine.executed, [{"kind": "drag", "target": "file", "drop": "archive", "from": "desk",
                                             "to": "filed"}])
        self.assertTrue(machine.goal_reached)
        await backend.close()

    async def test_a_yes_to_a_drag_holds_while_both_places_are_what_they_were(self):
        to_point = call("drag", element=FILE, to_x=450, to_y=150, note="file the report")
        from_point = call("drag", x=110, y=140, to_element=ARCHIVE, note="file the report")
        rows = [(DRAG, None, True), (DRAG, "repainted", True),          # two elements: the picture may differ
                (DRAG, "gone", False), (DRAG, "renamed", False), (DRAG, "moved", False), (DRAG, "more", False),
                (DRAG, "retitled", False),
                (to_point, None, True), (to_point, "repainted", False),     # a point: only what is drawn says
                (from_point, None, True), (from_point, "repainted", False)]
        for step, change, carried_out in rows:
            script, backend, machine = self.start([step])

            def yes(ev: Any, machine: ReplayComputer = machine, change: str | None = change) -> str:
                if change:
                    machine.goto(change)
                return "allow"

            await turn(backend, answer=yes)
            done = [e["kind"] for e in machine.executed]
            self.assertEqual(done, ["drag"] if carried_out else [], (step, change))
            self.assertEqual("approved, but the screen changed" in script.text_of(1), not carried_out, change)
            self.assertEqual(backend.trace[0]["result"], "ok" if carried_out else "approval_stale", change)
            await backend.close()

    async def test_a_yes_to_a_key_holds_while_the_window_and_its_controls_are_what_they_were(self):
        for change, carried_out in ((None, True), ("repainted", True), ("retitled", False), ("more", False),
                                    ("gone", False)):
            script, backend, machine = self.start([SAVE])

            def yes(ev: Any, machine: ReplayComputer = machine, change: str | None = change) -> str:
                if change:
                    machine.goto(change)
                return "allow"

            await turn(backend, answer=yes)
            self.assertEqual(machine.state, "saved" if carried_out else change, change)
            self.assertEqual([e["kind"] for e in machine.executed], ["key"] if carried_out else [], change)
            await backend.close()

    @staticmethod
    def with_a_disabled_thumb() -> dict[str, Any]:
        """The board with a disabled thumb inside its slider, and two states in which the disabled button "Off"
        is no longer what it was: "usable" (it can be pressed) and "shifted" (it lies elsewhere)."""
        data = board()
        desk = data["states"]["desk"]
        window = {k: v for k, v in desk.items() if k not in ("elements", "on")}
        els = [*desk["elements"], {"id": "thumb", "role": "image", "name": "thumb", "rect": [700, 500, 20, 20],
                                   "enabled": False}]

        def state(**changed: Any) -> dict[str, Any]:
            return {**window, "elements": [dict(e, **changed.get(e["id"], {})) for e in els], "on": desk["on"]}

        data["states"].update(desk=state(), repainted=state(), usable=state(off={"enabled": True}),
                              shifted=state(off={"rect": [100, 750, 100, 40]}))
        return data

    async def test_a_yes_to_a_scroll_over_a_disabled_control_holds_while_the_control_is_what_it_was(self):
        over_off = call("scroll", element=OFF, direction="down", risk="commit", note="look further")
        over_thumb = call("scroll", element="e8", direction="down", note="turn it down")   # inside the slider
        rows = [(over_off, None, True), (over_off, "repainted", True), (over_off, "usable", False),
                (over_off, "shifted", False), (over_thumb, None, True), (over_thumb, "repainted", True)]
        for step, change, carried_out in rows:
            script, backend, machine = self.start([step], machine=ReplayComputer(self.with_a_disabled_thumb()))

            def yes(ev: Any, machine: ReplayComputer = machine, change: str | None = change) -> str:
                if change:
                    machine.goto(change)
                return "allow"

            _, events = await turn(backend, answer=yes)
            self.assertEqual(sum(asks(e) for e in events), 1, (step, change))
            self.assertEqual([e["kind"] for e in machine.executed], ["scroll"] if carried_out else [], (step, change))
            self.assertEqual((backend.trace[0]["risk"], backend.trace[0]["result"]),
                             ("commit", "ok" if carried_out else "approval_stale"), (step, change))
            self.assertEqual("approved, but the screen changed" in script.text_of(1), not carried_out, change)
            await backend.close()

    async def test_a_frame_that_went_stale_is_tried_once_more_under_the_same_conditions(self):
        class Shifting(ReplayComputer):
            """The screen changes between the look after the yes and the action."""

            change: str | None = None

            async def act(self, actions: list[Action], frame_id: str) -> list[ActionResult]:
                if self.change:
                    self.goto(self.change)
                    self.change = None
                return await super().act(actions, frame_id)

        over_off = call("scroll", element=OFF, direction="down", note="look further")    # a disabled control
        for step, change, kinds in ((DRAG, "repainted", ["drag"]), (DRAG, "gone", []), (DRAG, "renamed", []),
                                    (SAVE, "repainted", ["key"]), (SAVE, "retitled", []),
                                    (over_off, "repainted", ["scroll"]), (over_off, "usable", []),
                                    (over_off, "shifted", [])):
            machine = Shifting(self.with_a_disabled_thumb() if step is over_off else board())
            machine.change = change
            script, backend, _ = self.start([step], machine=machine)
            await turn(backend, answer="allow")
            self.assertEqual([e["kind"] for e in machine.executed], kinds, (step, change))
            self.assertEqual(backend.trace[0]["result"], "ok" if kinds else STALE_FRAME, change)
            await backend.close()
        navigate = call("press_key", key="escape", note="close")            # nothing was asked: the same rule
        for change, state in (("repainted", "closed"), ("retitled", "retitled"), ("more", "more")):
            machine = Shifting(board())
            machine.change = change
            script, backend, _ = self.start([navigate], machine=machine)
            await turn(backend)
            self.assertEqual(machine.state, state, change)
            await backend.close()

    async def test_what_counts_as_the_same_action(self):
        redo = [call("press_key", key="z", modifiers=order, note="redo") for order in (["cmd", "shift"],
                                                                                    ["shift", "cmd"])]
        script, backend, machine = self.start(redo)
        titles: list[str] = []

        def note_and_allow(ev: Any) -> str:
            titles.append(ev.title)
            return "allow"

        await turn(backend, answer=note_and_allow)
        self.assertEqual([("again" in t) for t in titles], [False, True])         # one key, whatever the order
        self.assertEqual([e["modifiers"] for e in machine.executed], [["cmd", "shift"]] * 2)
        await backend.close()
        left = call("scroll", element=INBOX, direction="left", note="left")
        right = call("scroll", element=INBOX, direction="right", note="right")
        more = call("scroll", element=INBOX, direction="left", amount=4, note="left")
        pages = call("scroll", element=INBOX, direction="left", by="page", note="left")
        settings = {"stuck_hint": 2, "stuck_fail": 3}
        for steps, stuck in (([left] * 3, True), ([left, right, left, right], False),
                             ([left, more, pages, left], False)):
            script, backend, machine = self.start(steps, settings)
            _, events = await turn(backend)
            self.assertEqual("stuck" in events[-1].error, stuck, steps)
            if stuck:
                self.assertIn('scroll left 3 lines over "Inbox"', events[-1].error)
            await backend.close()
        obs = await ReplayComputer(board()).observe()
        ref = {el.name: el.ref for el in obs.elements}

        def same(one: Action, other: Action) -> bool:
            keys = []
            for action in (one, other):
                verdict = classify(action, obs.elements, "normal", ACTION_KINDS)
                keys.append(_key(action, verdict.target, verdict.end))
            return keys[0] == keys[1]

        def drag(start: str, **end: Any) -> Action:
            return Action("drag", element=ref[start], **end)

        self.assertTrue(same(drag("Volume", to_point=(800, 510)), drag("Volume", to_point=(801, 511))))
        self.assertFalse(same(drag("Volume", to_point=(800, 510)), drag("Volume", to_point=(650, 510))))
        filed = drag("report.pdf", to_element=ref["Archive"])
        self.assertFalse(same(filed, drag("Archive", to_element=ref["report.pdf"])))      # and its reverse
        self.assertFalse(same(filed, drag("report.pdf", to_element=ref["Old"])))
        self.assertFalse(same(Action("key", key="z", modifiers=("cmd",)),
                              Action("key", key="z", modifiers=("cmd", "shift"))))
        self.assertFalse(same(Action("scroll", element=ref["Inbox"], direction="down", amount=3),
                              Action("scroll", element=ref["Inbox"], direction="up", amount=3)))


class HandsReplayTests(unittest.IsolatedAsyncioTestCase):
    async def test_transitions_of_the_new_kinds_fire_on_exactly_what_they_name(self):
        async def after(action: Any) -> tuple[Any, str, ReplayComputer]:
            machine = ReplayComputer(board())
            obs = await machine.observe()
            ref = {el.name: el.ref for el in obs.elements}
            (res,) = await machine.act([action(ref)], obs.frame_id)
            return res, machine.state, machine

        def drag(start: str, **end: str) -> Any:
            return lambda r: Action("drag", element=r[start], **{k: r[v] for k, v in end.items()})

        def scroll(over: str, direction: str) -> Any:
            return lambda r: Action("scroll", element=r[over], direction=direction, amount=1)

        def key(name: str, *held: str) -> Any:
            return lambda r: Action("key", key=name, modifiers=held)

        rows = {
            "a drag from one thing to another": (drag("report.pdf", to_element="Archive"), "filed"),
            "the same drag between points": (lambda r: Action("drag", point=(110, 110), to_point=(590, 290)), "filed"),
            "a drag that ends elsewhere": (drag("report.pdf", to_element="Old"), "desk"),
            "a drag that ends beside it": (
                lambda r: Action("drag", element=r["report.pdf"], to_point=(601, 150)), "desk"),
            "a drag that starts elsewhere": (drag("Old", to_element="Archive"), "desk"),
            "a scroll the way it names": (scroll("Inbox", "down"), "scrolled"),
            "a scroll the other way": (scroll("Inbox", "up"), "desk"),
            "a scroll over something else": (scroll("Archive", "down"), "desk"),
            "its exact key": (key("s", "cmd"), "saved"),
            "the key with one more modifier": (key("s", "cmd", "shift"), "desk"),
            "the key alone": (key("s"), "desk"),
            "a key without modifiers": (key("escape"), "closed"),
            "that key with one": (key("escape", "shift"), "desk"),
        }
        for why, (action, state) in rows.items():
            res, now, machine = await after(action)
            self.assertEqual((res.ok, now, len(machine.executed)), (True, state, 1), why)   # carried out either way
        without = {**board(), "kinds": ["click", "type", "wait", "scroll", "key"]}
        for state in without["states"].values():
            state["on"] = [r for r in state.get("on", []) if r["action"] != "drag"]
        machine = ReplayComputer(without)
        obs = await machine.observe()
        (res,) = await machine.act([Action("drag", element=obs.elements[0].ref, to_element=obs.elements[1].ref)],
                                   obs.frame_id)
        self.assertEqual((res.code, machine.state, machine.executed), (UNSUPPORTED, "desk", []))
        res, now, machine = await after(lambda r: Action("drag", element=r["report.pdf"], to_element="board-0:x"))
        self.assertEqual((res.code, now, machine.executed), (NOT_FOUND, "desk", []))
        _, _, machine = await after(
            lambda r: Action("scroll", point=(150, 450), direction="down", amount=2, unit="page"))
        self.assertEqual(machine.executed, [{"kind": "scroll", "target": "inbox", "from": "desk", "to": "scrolled",
                                             "direction": "down", "amount": 2, "unit": "page"}])

    def test_a_scenario_that_names_what_does_not_exist_is_not_loaded(self):
        def broken(rule: dict[str, Any], **top: Any) -> dict[str, Any]:
            data = {**board(), **top}
            data["states"]["desk"]["on"] = [*data["states"]["desk"]["on"], rule] if rule else []
            return data

        cases = {
            "'action' in": {"action": "hover", "goto": "desk"},
            "unknown direction 'diagonal'": {"action": "scroll", "direction": "diagonal", "goto": "desk"},
            "unknown key 'f5'": {"action": "key", "key": "f5", "goto": "desk"},
            "unknown key None": {"action": "key", "goto": "desk"},
            r"unknown modifiers \['ctrl'\]": {"action": "key", "key": "s", "modifiers": ["ctrl"], "goto": "desk"},
            "names 'modifier', which it cannot": {"action": "key", "key": "return", "modifier": ["cmd"],
                                                 "goto": "desk"},          # (or plain Return would satisfy it)
            "names 'amount', 'unit', which it cannot": {"action": "scroll", "direction": "down", "unit": "page",
                                                        "amount": 5, "goto": "desk"},
            "names 'from', which it cannot": {"action": "drag", "from": "file", "to": "archive", "goto": "desk"},
            "unknown modifiers 'cmd'": {"action": "key", "key": "s", "modifiers": "cmd", "goto": "desk"},
            "'to' names 'nowhere'": {"action": "drag", "target": "file", "to": "nowhere", "goto": "desk"},
            "a key has no target": {"action": "key", "key": "escape", "target": "inbox", "goto": "desk"},
            "'direction' belongs to a transition of kind 'scroll'": {"action": "click", "direction": "down",
                                                                    "goto": "desk"},
            "'to' belongs to a transition of kind 'drag'": {"action": "click", "to": "archive", "goto": "desk"},
            "'key' belongs to a transition of kind 'key'": {"action": "scroll", "key": "s", "goto": "desk"},
        }
        for words, rule in cases.items():
            with self.assertRaisesRegex(ValueError, words):
                load_scenario(broken(rule))
        with self.assertRaisesRegex(ValueError, "'kinds' must be a list out of"):
            load_scenario(broken({}, kinds=["click", "hover"]))
        with self.assertRaisesRegex(ValueError, "'kinds' must be a list out of"):
            load_scenario(broken({}, kinds="click"))
        with self.assertRaisesRegex(ValueError, "a transition of kind 'drag', which the scenario's 'kinds' leave"):
            load_scenario({**board(), "kinds": ["click", "scroll", "key"]})
        self.assertEqual(load_scenario(board()).kinds, ACTION_KINDS)
        fixture = load_scenario(os.path.join(FIXTURES, "library_open_close"))
        self.assertEqual((fixture.kinds, fixture.goal_states),
                         (("click", "type", "wait", "scroll", "key"), ("closed",)))


class FakeRuntime:
    """What ``AgentTaskHost`` talks to on the conversation's side."""

    def __init__(self):
        self.notifications: list[dict[str, Any]] = []
        self.permissions: dict[str, Any] = {}

    def on_host_notification(self, **item: Any) -> None:
        self.notifications.append(item)

    def on_host_permission(self, hp: Any) -> None:
        self.permissions[hp.request_id] = hp

    def on_host_permission_resolved(self, request_id: str, reason: str) -> None:
        self.permissions.pop(request_id, None)

    def _changed(self, kind: str) -> None:
        pass


class HostTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.registry = BackendRegistry([])
        self.runtime = FakeRuntime()

    def host(self, script: Script) -> tuple[AgentTaskHost, ReplayComputer]:
        backend, machine = make(script, broker=self.registry.broker)
        self.registry.register(backend)
        host = AgentTaskHost(self.registry)
        host.attach("user-1", self.runtime)
        self.addAsyncCleanup(host.shutdown)
        return host, machine

    async def follow(self, host: AgentTaskHost, task_id: str, until: Any) -> list[str]:
        """The task's statuses, in the order they were seen, until ``until(task)`` holds."""
        seen: list[str] = []
        for _ in range(4000):
            task = host.get_task("user-1", task_id)
            if not seen or seen[-1] != task.status:
                seen.append(task.status)
            if until(task):
                return seen
            await asyncio.sleep(0.001)
        self.fail(f"the task never got there: {seen}")

    def test_registering_an_in_process_backend(self):
        backend, _ = make(Script(), broker=self.registry.broker)
        self.assertIsInstance(backend, BackendAdaptor)
        self.registry.register(backend)
        self.assertEqual((self.registry.names(), self.registry.default_name), ([NAME], None))
        entry = self.registry.snapshot()["backends"][0]
        self.assertEqual((entry["name"], entry["kind"], entry["capabilities"]["steering"]), (NAME, "builtin", "none"))
        with self.assertRaises(ValueError):
            self.registry.register(backend)                  # the name is taken
        with self.assertRaises(ValueError):
            self.registry.register(object())                 # no name

    def test_an_endpoint_billed_by_use_needs_consent(self):
        keyed = {**LLM, "api_key_env": "CUA_TEST_KEY"}
        with self.assertRaisesRegex(ValueError, "billed by use"):
            CuaRunnerBackend(ReplayComputer(scenario()), keyed)
        backend = CuaRunnerBackend(ReplayComputer(scenario()), keyed, allow_api_key_billing=True)
        self.assertFalse(hasattr(backend, "is_api_key_billing"))

    async def test_requests_of_other_backends_on_the_shared_broker_are_not_ours(self):
        backend, _ = make(Script(), broker=self.registry.broker)
        theirs = self.registry.broker.register(
            backend="another", session_id="s-1", job_ref="j-1", title="Run a command",
            options=(PermissionOption("allow_once", "Allow once", "allow_once"),),
            details=PermissionDetails(tool_name="shell", tool_kind="execute", title="Run a command"), timeout_s=30)
        answer = await backend.respond_permission(theirs.request_id, "allow")
        self.assertEqual((answer.status, answer.request_id), ("not_found", theirs.request_id))
        self.assertEqual((await backend.respond_permission("perm-unknown", "allow")).status, "not_found")
        same_kind = self.registry.broker.register(                    # another runner on this broker, by name
            backend=NAME, session_id="cua-not-ours", job_ref="j-2", title="Click \"Send\"",
            options=theirs.options, details=theirs.details, timeout_s=30)
        self.assertEqual((await backend.respond_permission(same_kind.request_id, "allow")).status, "not_found")
        self.registry.broker.withdraw(backend=NAME, reason="the test is over")
        self.assertEqual([p.request_id for p in self.registry.broker.pending()], [theirs.request_id])
        self.registry.broker.withdraw(backend="another", reason="the test is over")

    async def test_a_task_through_the_host_with_an_approval(self):
        host, machine = self.host(Script([OPEN, WRITE, slow_send, DONE], [YES]))
        receipt = host.submit_handoff("user-1", "Send hello.", backend_name=NAME)
        self.assertEqual((receipt["status"], receipt["backend"]), ("accepted", NAME))
        seen = await self.follow(host, receipt["task_id"], lambda t: t.status == "waiting_permission")
        self.assertEqual(seen, ["queued", "running", "waiting_permission"])
        (request_id,) = self.runtime.permissions
        self.assertEqual(self.runtime.permissions[request_id].title, 'Click "Send"')
        answer = await host.resolve_permission("user-1", request_id, "allow", "test")
        self.assertEqual(answer["status"], "delivered")
        seen = await self.follow(host, receipt["task_id"], lambda t: t.done)
        self.assertEqual(seen, ["running", "completed"])
        results = [n for n in self.runtime.notifications if n["kind"] == "task_result"]
        self.assertEqual([(n["status"], n["payload"]["summary"]) for n in results],
                         [("completed", "Sent the message.")])
        self.assertEqual((self.runtime.permissions, self.registry.broker.pending(), machine.goal_reached),
                         ({}, [], True))

    async def test_a_denial_through_the_host(self):
        host, machine = self.host(Script([OPEN, WRITE, SEND]))
        receipt = host.submit_handoff("user-1", "Send hello.", backend_name=NAME)
        await self.follow(host, receipt["task_id"], lambda t: t.status == "waiting_permission")
        (request_id,) = self.runtime.permissions
        await host.resolve_permission("user-1", request_id, "deny", "test")
        await self.follow(host, receipt["task_id"], lambda t: t.done)
        task = host.get_task("user-1", receipt["task_id"])
        self.assertEqual((task.status, task.meta.get("cancel_reason"), machine.state),
                         ("cancelled", "permission_denied", "typed"))
        self.assertEqual(self.runtime.notifications[-1]["payload"]["reason"], "permission_denied")

    async def test_stopping_and_a_second_task_while_the_first_runs(self):
        host, machine = self.host(Script([stall]))
        first = host.submit_handoff("user-1", "Send hello.", backend_name=NAME)
        await self.follow(host, first["task_id"], lambda t: t.status == "running")
        second = host.submit_handoff("user-1", "Something else.", backend_name=NAME)
        self.assertEqual(second["status"], "accepted")       # the host accepts first and learns of the refusal later
        await self.follow(host, second["task_id"], lambda t: t.done)
        task = host.get_task("user-1", second["task_id"])
        self.assertEqual(task.status, "failed")
        self.assertIn("busy", task.summary)
        self.assertEqual((await host.stop_task("user-1", first["task_id"], "test"))["status"], "stopping")
        await self.follow(host, first["task_id"], lambda t: t.done)
        self.assertEqual((host.get_task("user-1", first["task_id"]).status, machine.executed), ("cancelled", []))


class CommandTests(unittest.TestCase):
    def run_cli(self, fixture: str, script: Script, *flags: str) -> tuple[int, dict[str, Any], str]:
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "trace.json")
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                code = cli_main(["--scenario", os.path.join(FIXTURES, fixture), "--base-url", LLM["base_url"],
                                 "--model", LLM["model"], "--out", out, *flags], transport=script.transport())
            raw = "{}"
            if os.path.exists(out):
                with open(out, encoding="utf-8") as fh:
                    raw = fh.read()
        return code, {**json.loads(raw), "_raw": raw}, err.getvalue()

    def test_where_the_task_came_from(self):
        script = [call("fail", reason="nothing to do")]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "task.txt")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("Say that there is nothing to do.\n")
            _, trace, _ = self.run_cli("feedback_send", Script(script), "--task-file", path)
            self.assertEqual(trace["task_from"], "file")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("  \n")                     # given and empty: the scenario's own task is the task
            model = Script(script)
            code, trace, said = self.run_cli("feedback_send", model, "--task-file", path)
            self.assertEqual((trace["task_from"], said), ("scenario", ""))
            self.assertNotIn("Say that", model.text_of(0))
        _, trace, _ = self.run_cli("feedback_send", Script(script), "--task", "Say that there is nothing to do.")
        self.assertEqual(trace["task_from"], "argument")
        for empty in ("", "   "):
            _, trace, said = self.run_cli("feedback_send", Script(script), "--task", empty)
            self.assertEqual((trace["task_from"], said), ("scenario", ""))

    def test_a_run_that_reaches_the_goal(self):
        script = Script([call("click", element="e2", note="open Feedback"),
                         call("type_text", element="e4", text="The app is great", note="write The app is great"),
                         call("click", element="e5", note="send it"),
                         call("done", summary="I wrote The app is great and sent it.")], [YES])
        code, trace, _ = self.run_cli("feedback_send", script, "--auto-allow", "--tool-choice", "auto")
        self.assertEqual((code, trace["verified"], trace["goal_reached"]), (0, True, True))
        self.assertEqual([(s["kind"], s.get("target"), s.get("risk"), s.get("result")) for s in trace["steps"]],
                         [("click", '"Feedback"', "navigate", "ok"), ("type", '"Message"', "navigate", "ok"),
                          ("click", '"Send"', "commit", "ok"), ("done", None, None, None)])
        self.assertEqual((trace["steps"][1]["text_len"], trace["confirmations"]),
                         (16, [{"title": 'Click "Send"', "answer": "allow"}]))
        self.assertEqual((trace["model_calls"], trace["prompt_tokens"], trace["cost_usd"], trace["profile"]),
                         (5, 50, None, {"coords": "norm1000", "tool_choice": "auto", "show_elements": True}))
        self.assertIsInstance(trace["steps"][0]["calls"][0]["latency_ms"], float)
        for leak in ("The app is great", "data:image", "iVBOR"):
            self.assertNotIn(leak, trace["_raw"])

    def test_the_exit_code_follows_the_goal_not_the_claim(self):
        code, trace, _ = self.run_cli("settings_dark_mode", Script([DONE], [YES]))
        self.assertEqual((code, trace["verified"], trace["goal_reached"], trace["final_state"]),
                         (1, True, False, "home"))

    def test_a_confirmation_is_denied_unless_told_otherwise(self):
        script = Script([call("click", element="e2", note="open Feedback"),
                         call("type_text", element="e4", text="The app is great", note="write it"),
                         call("click", element="e5", note="send it")])
        code, trace, _ = self.run_cli("feedback_send", script)
        self.assertEqual((code, trace["actions_carried_out"], trace["final_state"], trace["verified"]),
                         (1, 2, "typed", False))
        self.assertEqual(trace["confirmations"][0]["answer"], "deny")
        self.assertEqual([s["result"] for s in trace["steps"]], ["ok", "ok", "not_approved"])
        self.assertEqual((trace["model_calls"], trace["prompt_tokens"]), (3, 30))     # the refused step counts too

    def test_limits_that_are_not_numbers_stop_the_run_before_it_starts(self):
        for flags in (("--max-seconds", "nan"), ("--max-seconds", "inf"), ("--timeout-s", "nan")):
            script = Script([DONE], [YES])
            code, trace, err = self.run_cli("settings_dark_mode", script, *flags)
            self.assertEqual((code, script.bodies, trace["_raw"]), (2, [], "{}"), flags)
            self.assertIn("error:", err)

    def test_a_place_the_trace_cannot_be_written_to_stops_the_run_before_it_starts(self):
        with tempfile.TemporaryDirectory() as tmp:
            for out in (os.path.join(tmp, "no-such-folder", "trace.json"), tmp):
                script = Script([DONE], [YES])
                code, _, err = self.run_cli("settings_dark_mode", script, "--out", out)
                self.assertEqual((code, script.bodies), (2, []), out)
                self.assertIn("--out", err)
            self.assertEqual(os.listdir(tmp), [])                                # looking created nothing

    def test_the_trace_names_the_endpoint_by_host_and_port_only(self):
        code, trace, _ = self.run_cli("settings_dark_mode", Script([DONE], [YES]),
                                      "--base-url", "http://someone:hunter2@model.test:8443/v1")
        self.assertEqual((code, trace["endpoint"]), (1, "model.test:8443"))
        for leak in ("hunter2", "someone"):
            self.assertNotIn(leak, trace["_raw"])
        _, trace, _ = self.run_cli("settings_dark_mode", Script([DONE], [YES]))
        self.assertEqual(trace["endpoint"], "model.test")

    def test_a_run_without_a_model_name_or_without_its_key_does_not_start(self):
        script = Script([DONE], [YES])
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()) as err:
            code = cli_main(["--scenario", os.path.join(FIXTURES, "settings_dark_mode"), "--llm-preset", "vllm-local",
                             "--out", os.path.join(tmp, "trace.json")], transport=script.transport())
            self.assertEqual((code, script.bodies, os.listdir(tmp)), (2, [], []))
        self.assertIn("--model", err.getvalue())
        os.environ.pop("CUA_TEST_KEY", None)
        code, trace, err = self.run_cli("settings_dark_mode", script, "--api-key-env", "CUA_TEST_KEY",
                                        "--allow-api-key-billing")
        self.assertEqual((code, script.bodies, trace["_raw"]), (2, [], "{}"))
        self.assertIn("CUA_TEST_KEY is not set", err)
        code, _, err = self.run_cli("settings_dark_mode", script, "--max-steps", str(10 ** 400))
        self.assertEqual((code, script.bodies), (2, []))
        self.assertIn("out of range", err)

    def test_odd_values_in_what_goes_in_or_comes_back_do_not_lose_the_trace(self):
        no_usage = httpx.Response(200, json={"choices": [{"message": {
            "role": "assistant", "content": None, "tool_calls": [DONE]}, "finish_reason": "stop"}],
            "usage": "n/a", "model": "m"})
        code, trace, _ = self.run_cli("settings_dark_mode", Script([no_usage], [YES]))
        self.assertEqual((code, trace["model_calls"], trace["prompt_tokens"], trace["cost_usd"]), (1, 2, None, None))
        with tempfile.TemporaryDirectory() as tmp:                               # half a character in a name
            data = scenario()
            data["name"] = "demo\ud83d"
            with open(os.path.join(tmp, "scenario.json"), "w", encoding="utf-8") as fh:
                json.dump(data, fh)
            out = os.path.join(tmp, "trace.json")
            code = cli_main(["--scenario", tmp, "--base-url", LLM["base_url"], "--model", LLM["model"],
                             "--out", out], transport=Script([DONE], [YES]).transport())
            with open(out, encoding="utf-8") as fh:
                self.assertEqual((code, json.load(fh)["scenario"]), (1, "demo?"))
        script = Script([DONE], [YES])
        code, _, err = self.run_cli("settings_dark_mode", script, "--extra-body", "[" * 100_000 + "]" * 100_000)
        self.assertEqual((code, script.bodies), (2, []))
        self.assertIn("--extra-body", err)

    def test_a_keyed_endpoint_needs_the_billing_flag(self):
        script = Script([DONE], [YES])
        code, trace, err = self.run_cli("settings_dark_mode", script, "--api-key-env", "CUA_TEST_KEY")
        self.assertEqual((code, script.bodies, trace["_raw"]), (2, [], "{}"))
        self.assertIn("billed by use", err)



# ------------------------------------------------------------------ where a step's time goes: five switches
FAST = "fast-model"
WALKS = {                                            # the actions that take each fixture to its goal
    "settings_dark_mode": [call("click", element="e3", note="open Appearance"),
                           call("click", x=938, y=137, note="switch dark mode on")],
    "feedback_send": [call("click", element="e2", note="open Feedback"),
                      call("type_text", element="e4", text="The app is great", note="write it"),
                      call("click", element="e5", note="send")],
    "library_open_close": [call("scroll", element="e4", direction="down", note="look further down"),
                           call("click", element="e9", note="open Walden"),
                           call("press_key", key="escape", note="close the preview")],
}
# What the fixtures cost at the commit before there were any switches: model calls, questions about the machine's
# status, looks.
BEFORE = {"settings_dark_mode": (4, 3, 4), "feedback_send": (5, 4, 6), "library_open_close": (5, 4, 5)}
# The rules and the functions a model was given then, by coordinates and kinds of action: the first 16 characters
# of the SHA-256 of the rules followed by the functions as JSON with sorted keys.
GIVEN_BEFORE = {("norm1000", BASE_KINDS): "b6331389b21b305d", ("norm1000", ACTION_KINDS): "0de79561362d9af9",
                ("pixel", BASE_KINDS): "d03935799cf048d6", ("pixel", ACTION_KINDS): "ea74a1b89bd3c4e6"}


def also(step: dict[str, Any], **more: Any) -> dict[str, Any]:
    """A function call with further arguments."""
    return call(step["function"]["name"], **{**json.loads(step["function"]["arguments"]), **more})


def image_of(body: dict[str, Any]) -> bytes:
    """The one screenshot of a request."""
    parts = [p for m in body["messages"] for p in (m["content"] if isinstance(m["content"], list) else [])
             if p.get("type") == "image_url"]
    assert len(parts) == 1, len(parts)
    return base64.b64decode(parts[0]["image_url"]["url"].split(",", 1)[1])


class Counted(ReplayComputer):
    """A scripted machine that keeps what it was asked for, in order."""

    def __init__(self, *args: Any, **kw: Any):
        super().__init__(*args, **kw)
        self.asked: list[str] = []

    async def observe(self) -> Observation:
        self.asked.append("look")
        return await super().observe()

    async def status(self) -> ComputerStatus:
        self.asked.append("status")
        return await super().status()

    async def act(self, actions: list[Action], frame_id: str) -> list[ActionResult]:
        self.asked.append("act")
        return await super().act(actions, frame_id)


class Clock:
    """Time that passes only when the executor waits: its clock and its way of waiting, for one test."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(round(seconds, 6))
        self.now += seconds
        await asyncio.sleep(0)


def sums(trace: list[dict[str, Any]], key: str) -> Any:
    return sum(step.get(key, 0) for step in trace)


class CountsTests(unittest.IsolatedAsyncioTestCase):
    """With every switch off a turn costs what it cost before, and the trace counts all of it."""

    async def test_with_every_switch_off_the_fixtures_cost_what_they_did(self):
        for name, walk in WALKS.items():
            script = Script([*walk, DONE], [YES])
            backend, machine = make(script, Counted(os.path.join(FIXTURES, name)))
            backend.trace = []
            _, events = await turn(backend, text=machine.scenario.task, answer="allow")
            await backend.close()
            self.assertEqual((events[-1].type, machine.goal_reached), ("turn_complete", True), name)
            cost = (len(script.bodies), machine.asked.count("status"), machine.asked.count("look"))
            self.assertEqual(cost, BEFORE[name], name)
            # ... and the trace says the same of itself
            calls = [c for step in backend.trace for c in step["calls"]]
            self.assertEqual((len(calls), sums(backend.trace, "status_asked"), sums(backend.trace, "looks")), cost)
            self.assertEqual([c["role"] for c in calls], ["decide"] * (len(calls) - 1) + ["verify"])
            self.assertEqual({(c["model"], c["cached_tokens"], "error" in c) for c in calls},
                             {("test-model", None, False)})
            sent = json.dumps(script.bodies)
            for absent in ("cache_control", "expect_done"):
                self.assertNotIn(absent, sent)
            self.assertTrue(all(isinstance(body["messages"][0]["content"], str) for body in script.bodies))

    def test_what_a_model_is_given_with_every_switch_off_is_what_it_was_given_before(self):
        for (coords, kinds), mark in GIVEN_BEFORE.items():
            given = rules(coords, kinds) + json.dumps(tool_specs(coords, kinds), sort_keys=True)
            self.assertEqual(hashlib.sha256(given.encode()).hexdigest()[:16], mark, (coords, kinds))
            self.assertEqual((rules(coords, kinds, False), tool_specs(coords, kinds, False)),
                             (rules(coords, kinds), tool_specs(coords, kinds)))
        self.assertEqual(hashlib.sha256(VERIFY_RULES.encode()).hexdigest()[:16], "3c6801cad043a86c")

    async def test_a_request_that_failed_is_counted_with_the_kind_of_its_failure(self):
        # the goal state is reached, and then the check fails at the endpoint
        script = Script([OPEN, WRITE, SEND, DONE], [httpx.Response(500, text="provider-secret-body")])
        backend, machine = make(script)
        backend.trace = []
        _, events = await turn(backend, answer="allow")
        self.assertEqual((events[-1].type, machine.goal_reached), ("turn_error", True))
        self.assertEqual(events[-1].error, "the model call failed (HTTP 500)")
        last = backend.trace[-1]
        self.assertEqual((last["kind"], last["verified"], [c["role"] for c in last["calls"]]),
                         ("done", False, ["decide", "verify"]))
        failed = last["calls"][1]
        self.assertEqual((failed["error"], failed["usage"], failed["cached_tokens"], failed["model"]),
                         ("HTTP 500", {}, None, "test-model"))
        self.assertGreaterEqual(failed["latency_ms"], 0)
        self.assertNotIn("provider-secret", json.dumps(backend.trace) + json.dumps([e.to_dict() for e in events]))
        # a decision that fails at the endpoint leaves a step of its own, with what the look before it took
        script = Script([OPEN, httpx.Response(429, text="slow down")])
        backend, _ = make(script)
        backend.trace = []
        await turn(backend)
        self.assertEqual([(s["kind"], [c.get("error") for c in s["calls"]]) for s in backend.trace],
                         [("click", [None]), ("model_error", ["HTTP 429"])])
        self.assertEqual((backend.trace[1]["looks"], backend.trace[1]["status_asked"]), (1, 1))


    async def test_a_turn_that_ends_before_it_has_a_frame_still_says_what_it_asked(self):
        machine = Counted(scenario())
        machine.paused = True
        backend, _ = make(Script([OPEN]), machine, settings={"pause_timeout_s": 0.05})
        backend.trace = []
        _, events = await turn(backend)
        self.assertIn("kept using the computer", events[-1].error)
        self.assertEqual([(s["kind"], s["looks"]) for s in backend.trace], [("no_frame", 0)])
        self.assertEqual(backend.trace[0]["status_asked"], machine.asked.count("status"))
        # the deadline cuts a request off: it was sent, and it is counted
        script = Script([OPEN, stall])
        backend, machine = make(script, Counted(scenario()), settings={"max_seconds": 0.3})
        backend.trace = []
        _, events = await turn(backend)
        self.assertIn("time budget exhausted", events[-1].error)
        self.assertEqual([(s["kind"], [c.get("error") for c in s["calls"]]) for s in backend.trace],
                         [("click", [None]), ("unfinished", ["unfinished"])])
        self.assertEqual((len(script.bodies), sums(backend.trace, "looks")), (2, machine.asked.count("look")))

    async def test_what_is_counted_is_what_was_handed_to_the_machine(self):
        class Unplugged(Counted):
            async def status(self) -> ComputerStatus:
                self.asked.append("status")
                return ComputerStatus(connected=False)

        backend, machine = make(Script([OPEN]), Unplugged(scenario()))
        backend.trace = []
        _, events = await turn(backend)
        self.assertEqual(events[-1].error, "the computer is not connected")
        self.assertEqual([(s["kind"], s["status_asked"], s["looks"]) for s in backend.trace], [("no_frame", 1, 0)])

        class Slow(Counted):
            """Its status takes what is left of the turn: the look after it is never started."""

            async def status(self) -> ComputerStatus:
                self.asked.append("status")
                await asyncio.sleep(0.3)
                return await ReplayComputer.status(self)

        backend, machine = make(Script([OPEN]), Slow(scenario()), settings={"max_seconds": 0.1})
        backend.trace = []
        _, events = await turn(backend)
        self.assertIn("time budget exhausted", events[-1].error)
        self.assertEqual((sums(backend.trace, "status_asked"), sums(backend.trace, "looks"), machine.asked),
                         (1, 0, ["status"]))

    async def test_only_numbers_are_kept_of_what_an_endpoint_reports_as_used(self):
        used = {"prompt_tokens": 12, "completion_tokens": 3, "cost": 0.004, "is_byok": False, "tier": "secret-a",
                "prompt_tokens_details": {"cached_tokens": 8, "note": "secret-b", "more": {"deep": {"x": 1}}},
                "secret-c" * 9: 1, "list": ["secret-d"], "nothing": None}
        script = Script([reply(DONE, used)], [reply(YES, "secret-e")])
        backend, _ = make(script)
        backend.trace = []
        _, events = await turn(backend)
        self.assertEqual(events[-1].type, "turn_complete")
        kept = [c["usage"] for c in backend.trace[0]["calls"]]
        self.assertEqual(kept, [{"prompt_tokens": 12, "completion_tokens": 3, "cost": 0.004, "is_byok": False,
                                 "prompt_tokens_details": {"cached_tokens": 8}}, {}])     # (and not nested deeper)
        self.assertEqual(([c["cached_tokens"] for c in backend.trace[0]["calls"]], "secret" in json.dumps(kept)),
                         ([8, None], False))

    def test_settings_given_by_place_mean_what_they_meant(self):
        by_place = RunnerSettings(40, 600, 120, 2, 300, 0, 1, 3, 3, 5)
        self.assertEqual((by_place.settle_s, by_place.invalid_decisions, by_place.action_errors, by_place.stuck_hint,
                          by_place.stuck_fail, by_place.settle_watch, by_place.expect_done), (0, 1, 3, 3, 5, False, False))


class SwitchTests(unittest.TestCase):
    """A switch is on or off, and a wrong one is turned down before anything is started."""

    def test_a_switch_is_true_or_false_and_its_numbers_are_numbers(self):
        on = RunnerSettings.from_mapping({"settle_watch": True, "expect_done": True, "settle_floor_s": 0.05,
                                          "settle_looks": 2})
        self.assertEqual((on.settle_watch, on.expect_done, on.settle_floor_s, on.settle_looks), (True, True, 0.05, 2))
        off = RunnerSettings()
        self.assertEqual((off.settle_watch, off.expect_done, Profile().cache_prefix), (False, False, False))
        for bad in ({"settle_watch": 1}, {"settle_watch": "yes"}, {"settle_watch": None}, {"expect_done": 0},
                    {"expect_done": "true"}, {"settle_floor_s": 0}, {"settle_floor_s": float("nan")},
                    {"settle_floor_s": True}, {"settle_looks": 0}, {"settle_looks": 2.0}, {"max_steps": True}):
            with self.assertRaises(ValueError, msg=bad):
                RunnerSettings.from_mapping(bad)
        self.assertTrue(Profile.from_mapping({"cache_prefix": True}).cache_prefix)
        for bad in ("on", 1, None):
            with self.assertRaises(ValueError, msg=bad):
                Profile.from_mapping({"cache_prefix": bad})
        for bad in (1, "yes", None):
            with self.assertRaises(ValueError, msg=bad):
                ReplayComputer(scenario(), pause_in_look=bad)
        self.assertEqual([promises_pause(m) for m in (ReplayComputer(scenario()),
                                                       ReplayComputer(scenario(), pause_in_look=True))], [False, True])

    def test_a_second_model_is_another_model_by_name_at_the_same_endpoint(self):
        script = Script()
        backend, _ = make(script, fast_model=FAST)
        self.assertEqual((backend.fast.cfg.model, backend.fast.cfg.url, backend.fast.profile),
                         (FAST, backend.model.cfg.url, backend.model.profile))
        self.assertIsNone(make(script)[0].fast)
        for bad in ("", "  ", " fast-model", "test-model", 5, ["fast-model"]):
            with self.assertRaises(ValueError, msg=bad):
                make(script, fast_model=bad)
        with self.assertRaises(ValueError):          # the extra body is merged over the model's name
            CuaRunnerBackend(ReplayComputer(scenario()), {**LLM, "extra_body": {"model": "another"}},
                             fast_model=FAST, transport=script.transport())
        CuaRunnerBackend(ReplayComputer(scenario()), {**LLM, "extra_body": {"provider": {"order": ["x"]}}},
                         fast_model=FAST, transport=script.transport())
        self.assertEqual(script.bodies, [])


class PauseInLookTests(unittest.IsolatedAsyncioTestCase):
    """A machine that promises to say "paused" in its look is asked about the person there, and not before."""

    async def test_such_a_machine_is_not_asked_for_its_status_when_nobody_is_in_the_way(self):
        for name, walk in WALKS.items():
            runs = []
            for promised in (False, True):
                script = Script([*walk, DONE], [YES])
                backend, machine = make(script, Counted(os.path.join(FIXTURES, name), pause_in_look=promised))
                _, events = await turn(backend, text=machine.scenario.task, answer="allow")
                await backend.close()
                self.assertEqual((events[-1].type, machine.goal_reached), ("turn_complete", True), name)
                runs.append((script.bodies, machine.executed, machine.state, machine.asked))
            (told, done, state, asked), (told_p, done_p, state_p, asked_p) = runs
            self.assertEqual((told_p, done_p, state_p), (told, done, state), name)     # the same requests, actions
            self.assertEqual((asked.count("status"), asked_p.count("status")), (BEFORE[name][1], 0), name)
            self.assertEqual([a for a in asked if a != "status"], asked_p, name)

    async def test_a_pause_noticed_in_a_look_is_waited_out_and_said_once(self):
        script = Script([OPEN, call("fail", reason="enough")])
        backend, machine = make(script, Counted(scenario(), pause_in_look=True))
        machine.paused = True
        asyncio.get_running_loop().call_later(0.05, setattr, machine, "paused", False)
        _, events = await turn(backend)
        self.assertEqual([e.summary for e in events if e.type == "progress"],
                         ["paused: the user is using the computer"])
        first, second = [i for i, a in enumerate(machine.asked) if a == "look"][:2]
        self.assertEqual((first, machine.asked[second:]), (0, ["look", "act", "look"]))     # no status afterwards
        polls = machine.asked[1:second]
        self.assertTrue(polls and set(polls) == {"status"}, machine.asked)     # while it lasted: only the question
        self.assertEqual(script.text_of(0).count("(paused while the user was using the computer"), 1)
        self.assertEqual(len(machine.executed), 1)

    async def test_after_an_action_the_machine_refused_for_the_user_it_is_asked_first(self):
        script = Script([OPEN, OPEN, call("fail", reason="enough")])
        backend, machine = make(script, Counted(scenario(), pause_in_look=True))
        machine.inject(USER_BUSY)
        await turn(backend)
        self.assertEqual(machine.asked, ["look", "act", "status", "look", "act", "look"])
        self.assertEqual(machine.state, "form")

    async def test_a_machine_that_does_not_promise_is_asked_before_every_look(self):
        for word in (None, 1, "yes"):
            machine = Counted(scenario())
            inner: Any = machine
            if word is None:
                inner = Plain(machine)               # (a machine written before there was a promise to make)
            else:
                machine.pause_in_look = word         # a promise is not read out of a 1 or a word
            backend, _ = make(Script([OPEN, call("fail", reason="enough")]), inner)
            await turn(backend)
            self.assertEqual(machine.asked, ["status", "look", "act", "status", "look"], word)

    async def test_signs_that_disagree_are_one_pause_with_one_deadline(self):
        class Torn(Counted):
            """Its look says that the person has it; its status says that nobody does."""

            async def observe(self) -> Observation:
                self.asked.append("look")
                raise ComputerPaused("the screen is locked")

        script = Script([OPEN])
        backend, machine = make(script, Torn(scenario(), pause_in_look=True),
                                settings={"pause_timeout_s": 0.15, "pause_poll_s": 0.01})
        began = time.monotonic()
        session, events = await turn(backend)
        took = time.monotonic() - began
        self.assertEqual((events[-1].type, script.bodies, machine.executed), ("turn_error", [], []))
        self.assertIn("kept using the computer for more than 0.15 s", events[-1].error)
        self.assertTrue(0.15 <= took < 1.5, took)    # a status that says "free" did not start the wait again
        self.assertEqual(len([e for e in events if e.type == "progress"]), 1)
        self.assertGreater(machine.asked.count("look"), 2)
        self.assertNotIn("act", machine.asked)
        self.assertEqual(list(backend._of(session).history), [])

    async def test_a_machine_that_turns_out_not_to_be_connected_during_a_pause_ends_the_turn(self):
        class Gone(ReplayComputer):
            async def observe(self) -> Observation:
                raise ComputerPaused("the screen is locked")

            async def status(self) -> ComputerStatus:
                return ComputerStatus(connected=False)

        backend, machine = make(Script([OPEN]), Gone(scenario(), pause_in_look=True))
        _, events = await turn(backend)
        self.assertEqual((events[-1].type, events[-1].error), ("turn_error", "the computer is not connected"))

    async def test_a_pause_between_a_yes_and_its_action_drops_the_yes(self):
        script = Script([SEND, SEND, DONE], [YES])
        backend, machine = make(script, Counted(scenario(), pause_in_look=True))
        machine.goto("typed")
        backend.trace = []
        titles: list[str] = []

        def answer(ev: Any) -> str:
            titles.append(ev.title)
            self.assertNotIn("act", machine.asked)   # nothing was sent before this yes, the second one too
            if len(titles) == 1:                     # the person takes the machine as they say yes
                machine.paused = True
                asyncio.get_running_loop().call_later(0.05, setattr, machine, "paused", False)
            return "allow"

        _, events = await turn(backend, answer=answer)
        self.assertEqual(events[-1].type, "turn_complete")
        self.assertEqual(titles, ['Click "Send"', 'Click "Send"'])      # asked again, and not as a repetition
        self.assertEqual([s["result"] for s in backend.trace[:2]], ["approval_paused", "ok"])
        self.assertEqual([done["target"] for done in machine.executed], ["send"])
        self.assertEqual(machine.asked.count("act"), 1)          # the one after the second yes
        self.assertEqual([e.summary for e in events if e.type == "progress" and "paused" in e.summary],
                         ["paused: the user is using the computer"])     # said when the look said so, and once
        self.assertIn("the user took the computer over before it was done, so nothing was done", script.text_of(1))

    async def test_a_pause_before_the_check_is_waited_out_and_the_check_looks_again(self):
        machine = Counted(scenario(), pause_in_look=True)

        async def done_as_the_user_takes_over() -> Any:
            machine.paused = True
            asyncio.get_running_loop().call_later(0.05, setattr, machine, "paused", False)
            return DONE

        script = Script([done_as_the_user_takes_over], [YES])
        backend, _ = make(script, machine)
        _, events = await turn(backend)
        self.assertEqual((events[-1].type, len([e for e in events if e.type == "progress"])), ("turn_complete", 1))
        self.assertEqual((machine.asked[:2], machine.asked[-1], set(machine.asked[2:-1])),
                         (["look", "look"], "look", {"status"}))
        self.assertIn("(paused while the user was using the computer", script.text_of(1))

    async def test_a_pause_in_a_second_try_or_while_the_screen_settles_ends_that_and_nothing_else(self):
        class Taken(Counted):
            """The person takes the machine as it answers its first action, for a moment."""

            async def act(self, actions: Any, frame_id: str) -> Any:
                results = await super().act(actions, frame_id)
                if self.asked.count("act") == 1:
                    self.paused = True
                    asyncio.get_running_loop().call_later(0.05, setattr, self, "paused", False)
                return results

        for stale, settings in ((True, {}), (False, {"settle_s": 5, "settle_floor_s": 0.005, "settle_watch": True})):
            machine = Taken(scenario(), pause_in_look=True)
            if stale:
                machine.inject(STALE_FRAME)
            script = Script([OPEN, OPEN if stale else WRITE, call("fail", reason="enough")])
            backend, _ = make(script, machine, settings={**settings})
            backend.trace = []
            began = time.monotonic()
            _, events = await turn(backend)
            self.assertEqual((events[-1].error, len([e for e in events if e.type == "progress"])), ("enough", 1))
            first = machine.asked[:machine.asked.index("status")]
            self.assertEqual(first, ["look", "act", "look"], stale)      # one look after it, which said "paused"
            if stale:                                # no second try of the first action: the model decided again
                self.assertEqual((backend.trace[0]["result"], machine.asked.count("act"), machine.state),
                                 (STALE_FRAME, 2, "form"))
            else:                                    # the pause of 5 s was not sat out
                self.assertEqual((backend.trace[0]["settled"], machine.state), (False, "typed"))
                self.assertLess(time.monotonic() - began, 3)

    async def test_without_the_promise_a_look_that_says_paused_is_a_failure_like_any_other(self):
        class Old(ReplayComputer):
            async def observe(self) -> Observation:
                raise ComputerPaused("the screen is locked")

        backend, machine = make(Script([OPEN]), Old(scenario()))
        _, events = await turn(backend)
        self.assertEqual((events[-1].type, events[-1].error),
                         ("turn_error", "the computer failed: the screen is locked"))


class Lagging(Counted):
    """A machine whose screen shows what an action did only ``lag`` seconds of the clock after it."""

    def __init__(self, source: Any, clock: Clock, lag: float):
        super().__init__(source)
        self.clock, self.lag = clock, lag
        self.old: str | None = None
        self.since = 0.0

    def _act_one(self, action: Action, frame_id: str) -> ActionResult:
        before = self.state
        result = super()._act_one(action, frame_id)
        if self.state != before:
            self.old, self.since = before, self.clock.now
        return result

    async def observe(self) -> Observation:
        if self.old is None or self.clock.now >= self.since + self.lag:
            self.old = None
            return await super().observe()
        now, self.state = self.state, self.old       # (still the screen of before)
        try:
            return await super().observe()
        finally:
            self.state = now


EARLY = ["status", "look"]       # a look while the screen settles, on a machine that is asked before every look


class SettleWatchTests(unittest.IsolatedAsyncioTestCase):
    """The pause after an action ends when the screen has reacted and stopped, and is not cut short otherwise."""

    async def run_watched(self, machine: Any, clock: Clock, steps: list[Any], **settings: Any) -> Any:
        """A turn on the test's clock, with a pause of half a second that is watched from an eighth of a second
        on (numbers a float holds exactly)."""
        script = Script([*steps, call("fail", reason="enough")])
        with mock.patch.object(runner_module, "time", clock):
            backend, _ = make(script, machine, settings={"settle_s": 0.5, "settle_floor_s": 0.125,
                                                         "settle_watch": True, **settings})
            backend._sleep = clock.sleep
            backend.trace = []
            _, events = await turn(backend, answer="allow")
        return script, backend.trace, events

    async def test_a_screen_that_has_reacted_and_stopped_ends_the_pause(self):
        clock = Clock()
        machine = Counted(scenario())
        script, trace, _ = await self.run_watched(machine, clock, [OPEN], settle_s=0.4, settle_floor_s=0.1)
        self.assertEqual((clock.slept, trace[0]["settle_ms"]), ([0.1, 0.1], 200.0))     # the floor twice: no pause
        clock, machine = Clock(), Counted(scenario())
        script, trace, _ = await self.run_watched(machine, clock, [OPEN])
        self.assertEqual(clock.slept, [0.125, 0.125])
        # two looks after the action; the second is the next step's frame: asked about the person, not looked at
        self.assertEqual(machine.asked, ["status", "look", "act", *EARLY, *EARLY, "status"])
        self.assertIn('"Message"', script.text_of(1))
        self.assertEqual((trace[0]["settle_looks"], trace[0]["settled"], trace[0]["settle_ms"], trace[0]["looks"],
                          trace[0]["status_asked"]), (2, True, 250.0, 3, 3))
        self.assertEqual((trace[1]["looks"], trace[1]["status_asked"], trace[1]["look_ms"]), (0, 1, 0.0))
        # a machine that says "paused" in its look is not asked anything in between
        clock, machine = Clock(), Counted(scenario(), pause_in_look=True)
        await self.run_watched(machine, clock, [OPEN])
        self.assertEqual((machine.asked, clock.slept), (["look", "act", "look", "look"], [0.125, 0.125]))

    async def test_a_settled_frame_serves_one_decision_and_other_looks_stay_looks(self):
        clock = Clock()
        machine = Counted(scenario())
        machine.goto("form")
        script = Script([WRITE, SEND, DONE], [YES])
        with mock.patch.object(runner_module, "time", clock):
            backend, _ = make(script, machine, settings={"settle_s": 0.5, "settle_floor_s": 0.125,
                                                         "settle_watch": True})
            backend._sleep = clock.sleep
            _, events = await turn(backend, answer="allow")
        self.assertEqual((events[-1].type, machine.goal_reached), ("turn_complete", True))
        settled = [*EARLY, *EARLY, "status"]         # two looks that agree, then the question about the person
        self.assertEqual(machine.asked, ["status", "look", "act", *settled,      # Send is decided on that frame,
                                         "look", "act", *settled,                # approved on a look of its own,
                                         "look"])                                # and checked on one, too
        # a frame that was decided on once is not decided on again: after an unusable answer the step looks
        clock, machine = Clock(), Counted(scenario())
        await self.run_watched(machine, clock, [OPEN, []])
        self.assertEqual(machine.asked, ["status", "look", "act", *settled, "status", "look"])

    async def test_an_action_that_was_not_carried_out_is_not_watched(self):
        class Unknown(Counted):
            """Its first action times out: it may have been carried out, and may still be under way."""

            async def act(self, actions: Any, frame_id: str) -> Any:
                results = await super().act(actions, frame_id)
                if self.asked.count("act") == 1:
                    return [ActionResult(False, "no_answer", "it may or may not have happened", maybe=True)]
                return results

        for code in (USER_BUSY, NOT_FOUND, None):
            clock = Clock()
            machine = Unknown(scenario()) if code is None else Counted(scenario())
            if code is not None:
                machine.inject(code)
            _, trace, _ = await self.run_watched(machine, clock, [OPEN])
            self.assertEqual((clock.slept, trace[0]["settle_ms"], "settle_looks" in trace[0]), ([0.5], 500.0, False))
            self.assertEqual(machine.asked, ["status", "look", "act", "status", "look"], code)

    async def test_a_screen_that_locks_while_it_is_watched_is_a_pause_and_no_failure(self):
        class Locks(Counted):
            """Once it has acted the person has it for a moment. Its look fails then, as a locked screen's does,
            and only its status says why."""

            async def act(self, actions: Any, frame_id: str) -> Any:
                results = await super().act(actions, frame_id)
                if self.asked.count("act") == 1:
                    self.paused = True
                    asyncio.get_running_loop().call_later(0.05, setattr, self, "paused", False)
                return results

            async def observe(self) -> Observation:
                if self.paused:
                    self.asked.append("look")
                    raise ComputerError("the screen is locked")
                return await super().observe()

        script = Script([OPEN, call("fail", reason="enough")])
        machine = Locks(scenario())
        backend, _ = make(script, machine, settings={"settle_s": 5, "settle_floor_s": 0.005, "settle_watch": True})
        backend.trace = []
        _, events = await turn(backend)
        self.assertEqual((events[-1].error, machine.state, backend.trace[0]["settled"]), ("enough", "form", False))
        self.assertEqual(len([e for e in events if e.type == "progress"]), 1)
        after = machine.asked[machine.asked.index("act") + 1:]
        self.assertEqual((set(after[:-1]), after[-1]), ({"status"}, "look"))      # no look while it was locked

    async def test_with_the_switch_off_the_pause_is_the_pause(self):
        clock = Clock()
        machine = Counted(scenario())
        _, trace, _ = await self.run_watched(machine, clock, [OPEN], settle_watch=False)
        self.assertEqual((clock.slept, trace[0]["settle_ms"]), ([0.5], 500.0))
        self.assertEqual(machine.asked, ["status", "look", "act", "status", "look"])
        self.assertNotIn("settle_looks", trace[0])
        clock, machine = Clock(), Counted(scenario())
        _, trace, _ = await self.run_watched(machine, clock, [OPEN], settle_s=0)     # no pause: nothing to watch
        self.assertEqual((clock.slept, "settle_ms" in trace[0]), ([], False))
        self.assertEqual(machine.asked, ["status", "look", "act", "status", "look"])

    def test_what_makes_two_frames_the_same_screen(self):
        def frame(**over: Any) -> Observation:
            base = {"frame_id": "f", "image": b"png", "mime": "image/png", "width": 100, "height": 80,
                    "elements": (Element("r1", "button", "Save", Rect(1, 2, 30, 10)),), "app": "Notes",
                    "title": "Untitled"}
            return Observation(**{**base, **over})

        def one(**over: Any) -> tuple[Element, ...]:
            return (dataclasses.replace(frame().elements[0], **over),)

        self.assertTrue(_same_screen(frame(), frame(frame_id="g", elements=one(ref="other"))))     # new refs
        for changed in ({"image": b"pnh"}, {"title": "Untitled 2"}, {"app": "Mail"}, {"width": 101}, {"height": 81},
                        {"elements": ()}, {"elements": one(name="Save as")}, {"elements": one(role="link")},
                        {"elements": one(enabled=False)}, {"elements": one(secure=True)},
                        {"elements": one(rect=Rect(1, 3, 30, 10))}, {"elements": one(rect=None)},
                        {"elements": frame().elements * 2}):
            self.assertFalse(_same_screen(frame(), frame(**changed)), changed)

    async def test_a_screen_that_has_not_reacted_yet_is_waited_for_as_long_as_before(self):
        clock = Clock()
        machine = Lagging(scenario(), clock, lag=0.3)
        script, trace, _ = await self.run_watched(machine, clock, [OPEN])
        # the looks after 0.125 and 0.25 s show the old screen twice: that is not a screen that has settled
        self.assertEqual((clock.slept, sum(clock.slept)), ([0.125] * 4, 0.5))
        self.assertEqual((trace[0]["settle_looks"], trace[0]["settled"]), (3, False))
        self.assertEqual(machine.asked, ["status", "look", "act", *EARLY * 3, "status", "look"])
        shown = script.text_of(1).split("Screen now")[1]         # the model is shown what came of the action
        self.assertIn('"Message"', shown)
        self.assertNotIn('"Open form"', shown)

    async def test_an_action_that_shows_nothing_new_costs_the_pause(self):
        clock = Clock()
        machine = Counted(scenario())                # a click on the search field leads nowhere
        _, trace, _ = await self.run_watched(machine, clock, [call("click", element="e2", note="search")])
        self.assertEqual((machine.state, len(machine.executed)), ("home", 1))
        self.assertEqual((sum(clock.slept), trace[0]["settle_looks"], trace[0]["settled"]), (0.5, 3, False))
        self.assertEqual(machine.asked[-2:], ["status", "look"])     # the next step looks for itself

    async def test_a_screen_that_keeps_moving_is_looked_at_a_few_times_and_no_more(self):
        class Restless(Counted):
            async def observe(self) -> Observation:
                obs = await super().observe()
                return dataclasses.replace(obs, image=obs.image + bytes([self.asked.count("look") % 256]))

        clock = Clock()
        machine = Restless(scenario())
        _, trace, _ = await self.run_watched(machine, clock, [OPEN])
        self.assertEqual(machine.asked, ["status", "look", "act", *EARLY * 3, "status", "look"])
        self.assertEqual((sum(clock.slept), trace[0]["settle_looks"], trace[0]["settled"]), (0.5, 3, False))
        clock, machine = Clock(), Restless(scenario())
        _, trace, _ = await self.run_watched(machine, clock, [OPEN], settle_looks=1)
        self.assertEqual((machine.asked.count("look"), trace[0]["settle_looks"], clock.slept),
                         (3, 1, [0.125, 0.125, 0.25]))

    async def test_no_look_is_started_that_cannot_be_back_within_the_pause(self):
        class Slow(Counted):
            takes = 0.0

            async def observe(self) -> Observation:
                clock.now += self.takes
                return await super().observe()

        # (how long a look takes; the looks taken while settling; what was waited)
        for takes, looks, slept in ((0.4375, 0, [0.125, 0.375]), (0.1875, 1, [0.125, 0.125, 0.0625]),
                                    (0.75, 0, [0.125, 0.375])):
            clock = Clock()
            machine = Slow(scenario())
            machine.takes = takes
            _, trace, _ = await self.run_watched(machine, clock, [OPEN])
            self.assertEqual((trace[0]["settle_looks"], clock.slept), (looks, slept), takes)
            self.assertFalse(trace[0]["settled"])
            self.assertEqual(machine.asked[-2:], ["status", "look"], takes)      # the next step looks, as before

    async def test_the_question_before_a_look_takes_time_and_has_to_fit_too(self):
        class Timed(Counted):
            """A machine on which a look takes an eighth of a second, and a question about its status what it is
            told to: one entry per question, in order, and no time once they are used up."""

            status_takes: list[float] = []

            async def status(self) -> ComputerStatus:
                clock.now += self.status_takes.pop(0) if self.status_takes else 0.0
                return await super().status()

            async def observe(self) -> Observation:
                clock.now += 0.125
                return await super().observe()

        # (how long the questions take; the looks taken while settling; what was waited; what the machine was
        # asked after the action; how long the step was busy settling)
        rows = (([], 2, [0.125, 0.125], [*EARLY, *EARLY, "status"], 500.0),         # quick: watched, and settled
                ([0.3125] * 9, 0, [0.125, 0.375], ["status", "look"], 500.0),       # known to be slow: not asked
                # slow this time: no look after it, and only what is left is waited
                ([0, 0.3125], 0, [0.125, 0.0625], ["status", "status", "look"], 500.0),
                # slower than all that was left: no look, and no wait either
                ([0, 0.4375], 0, [0.125], ["status", "status", "look"], 562.5))
        for takes, looks, slept, after, busy in rows:
            clock = Clock()
            machine = Timed(scenario())
            machine.status_takes = list(takes)
            _, trace, _ = await self.run_watched(machine, clock, [OPEN])
            self.assertEqual((trace[0]["settle_looks"], trace[0]["settled"], clock.slept), (looks, looks == 2, slept),
                             takes)
            self.assertEqual(machine.asked[machine.asked.index("act") + 1:], after, takes)
            self.assertEqual((trace[0]["settle_ms"], trace[0]["looks"]), (busy, 1 + looks), takes)

    async def test_a_look_the_end_of_the_turn_kept_from_the_machine_is_not_counted(self):
        # the time budget runs out while the floor is waited: the look that would have followed is never handed over
        clock = Clock()
        machine = Counted(scenario(), pause_in_look=True)
        _, trace, events = await self.run_watched(machine, clock, [OPEN], settle_s=8, settle_floor_s=4,
                                                  max_seconds=2)
        self.assertIn("time budget exhausted", events[-1].error)
        self.assertEqual((trace[0]["settle_looks"], trace[0]["looks"], machine.asked), (0, 1, ["look", "act"]))

    async def test_a_look_that_fails_while_the_screen_settles_ends_the_turn(self):
        class Breaks(Counted):
            async def observe(self) -> Observation:
                obs = await super().observe()
                if self.asked.count("look") == 2:
                    return await self.broken(obs)
                return obs

        class Goes(Breaks):
            async def broken(self, obs: Observation) -> Observation:
                raise ComputerError("the window is gone")

        class Grows(Breaks):
            async def broken(self, obs: Observation) -> Observation:
                return dataclasses.replace(obs, image=b"x" * 2_000_001)

        for kind, said in ((Goes, "the computer failed: the window is gone"), (Grows, "too large")):
            clock = Clock()
            machine = kind(scenario())
            script, _, events = await self.run_watched(machine, clock, [OPEN, WRITE])
            self.assertEqual(events[-1].type, "turn_error")
            self.assertIn(said, events[-1].error)
            self.assertEqual((machine.asked, len(script.bodies)), (["status", "look", "act", *EARLY], 1))

    async def test_a_stop_while_the_screen_settles_ends_the_turn_and_asks_nothing_more(self):
        class Hangs(Counted):
            async def observe(self) -> Observation:
                obs = await super().observe()
                if self.asked.count("look") == 2:
                    await asyncio.sleep(30)
                return obs

        for kind, settings in ((Counted, {"settle_s": 20, "settle_floor_s": 10}),       # during the floor
                               (Hangs, {"settle_s": 20, "settle_floor_s": 0.01})):     # during a look
            machine = kind(scenario())
            backend, _ = make(Script([OPEN, WRITE]), machine, settings={"settle_watch": True, **settings})
            session, stream, _ = await begin(backend)
            events = await following(stream, lambda ev: ev.type == "activity")
            await asyncio.sleep(0.05)
            asked = list(machine.asked)
            self.assertEqual(await backend.cancel(session), "stopping")
            events += await following(stream, ended)
            await asyncio.sleep(0.05)
            self.assertEqual([e.type for e in events if ended(e)], ["turn_error"], kind)
            self.assertEqual((events[-1].error, machine.asked, stream.queue.empty()), ("cancelled", asked, True))
            await backend.close()

    async def test_a_wait_is_the_machines_to_wait_and_settling_comes_after(self):
        class Waits(Counted):
            waited: list[float] = []

            async def act(self, actions: list[Action], frame_id: str) -> list[ActionResult]:
                self.waited = self.waited + [a.seconds for a in actions if a.kind == "wait"]
                return await super().act(actions, frame_id)

        clock = Clock()
        machine = Waits(scenario())
        _, trace, _ = await self.run_watched(machine, clock, [call("wait", seconds=2, note="let it load")])
        self.assertEqual((machine.waited, 2.0 in clock.slept, sum(clock.slept)), ([2.0], False, 0.5))
        self.assertEqual(machine.asked[:5], ["status", "look", "act", *EARLY])



SEARCH = call("click", element="e2", note="try the search field")      # on the first screen: leads nowhere
SECRET = call("type_text", element="e4", text="hunter2", note="fill in the password")


def reply(item: Any, usage: Any) -> httpx.Response:
    """What ``Script`` answers for ``item``, with another usage."""
    if isinstance(item, dict) and "function" in item:
        message = {"role": "assistant", "content": None, "tool_calls": [item]}
    else:
        message = {"role": "assistant", "content": json.dumps(item)}
    return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": "stop"}], "usage": usage})


class TwoModels(Script):
    """An endpoint with two models: a decision asked of the fast one is answered from a queue of its own."""

    def __init__(self, fast: Any = (), decisions: Any = (), checks: Any = ()):
        super().__init__(decisions, checks)
        self.fast = list(fast)
        self.asked: list[tuple[str, str]] = []

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        deciding = "tools" in body
        who = {FAST: "fast", LLM["model"]: "main"}.get(body["model"], body["model"])
        self.asked.append((who, "decide" if deciding else "check"))
        if deciding and body["model"] == FAST:
            self.decisions.insert(0, self.fast.pop(0) if self.fast else call("fail", reason="the fast ran out"))
        return await super()._handle(request)


def roles(step: dict[str, Any]) -> list[str]:
    return [c["role"] for c in step["calls"]]


class ExpectDoneTests(unittest.IsolatedAsyncioTestCase):
    """An action may say that it finishes the task: the check then follows it, and is the check of always."""

    async def test_the_last_action_is_followed_by_the_check_and_by_no_decision(self):
        claim = "Everything that was asked for is done."
        for name, walk in WALKS.items():
            script = Script([*walk[:-1], also(walk[-1], expect_done=claim)], [YES])
            backend, machine = make(script, Counted(os.path.join(FIXTURES, name)), settings={"expect_done": True})
            backend.trace = []
            _, events = await turn(backend, text=machine.scenario.task, answer="allow")
            await backend.close()
            self.assertEqual((events[-1].type, events[-1].summary, machine.goal_reached),
                             ("turn_complete", claim, True), name)
            calls, status, looks = BEFORE[name]
            self.assertEqual((len(script.bodies), machine.asked.count("status"), machine.asked.count("look")),
                             (calls - 1, status, looks - 1), name)
            check = script.bodies[-1]
            self.assertEqual((["tools" in b for b in script.bodies], script.checks),
                             ([True] * (calls - 2) + [False], []), name)
            # the check saw the frame that was taken after the last action, and was told what it is looking at
            self.assertEqual(image_of(check), machine.scenario.states[machine.state].image, name)
            self.assertEqual(machine.asked[-3:], ["act", "status", "look"], name)
            self.assertIn(f'"{claim}"', script.text_of(-1))
            self.assertIn("it is an expectation, not something that was seen", script.text_of(-1))
            self.assertEqual(check["messages"][0]["content"], VERIFY_RULES)
            last = backend.trace[-1]
            self.assertEqual((last["expected"], last["verified"], roles(last), last["result"]),
                             (True, True, ["decide", "verify"], "ok"), name)
            self.assertEqual(sums(backend.trace, "looks"), looks - 1)
            self.assertIn("expect_done", json.dumps(script.bodies[0]["tools"]))
            self.assertTrue(script.bodies[0]["messages"][0]["content"].endswith(EXPECT_RULE))
            if name == "feedback_send":              # the last action needed a yes: asked, approved, sent, checked
                self.assertEqual(([e.title for e in events if asks(e)], machine.executed[-1]["target"]),
                                 (['Click "Send"'], "send"))

    async def test_an_expectation_the_check_rejects_costs_no_step_and_no_rejection(self):
        seen: list[list[str]] = []
        machine = Counted(scenario())

        async def no() -> Any:
            seen.append(list(machine.asked))
            return NO

        async def send() -> Any:
            seen.append(list(machine.asked))
            return SEND

        script = Script([OPEN, also(WRITE, expect_done="The message is on its way."), send, DONE], [no, YES])
        backend, _ = make(script, machine, settings={"expect_done": True, "max_steps": 4, "verify_rejections": 1})
        backend.trace = []
        _, events = await turn(backend, answer="allow")
        self.assertEqual((events[-1].type, machine.goal_reached), ("turn_complete", True))
        self.assertEqual(["tools" in b for b in script.bodies], [True, True, False, True, True, False])
        # the check took its time: the step after it asks and looks like any other
        self.assertEqual(seen[1], [*seen[0], "status", "look"])
        self.assertIn("(this step was expected to finish the task, but a check of the screen disagreed: "
                      "nothing was sent; call `done` when the task is finished)", script.text_of(3))
        self.assertIn("Is it? Look at the screenshot.", script.text_of(5))       # a claim is checked as a claim
        typed = backend.trace[1]
        self.assertEqual((typed["kind"], typed["expected"], typed["verified"], typed["reason"], roles(typed)),
                         ("type", True, False, "nothing was sent", ["decide", "verify"]))
        self.assertEqual(backend.trace[2]["looks"], 2)           # its own, and the one that validates the approval
        self.assertNotIn("expected", backend.trace[0])

    async def test_one_expectation_a_turn_is_acted_on(self):
        script = Script([also(OPEN, expect_done="The form is open."), also(WRITE, expect_done="It is written."),
                         call("fail", reason="enough")], [NO, YES])
        backend, machine = make(script, settings={"expect_done": True})
        _, events = await turn(backend)
        self.assertEqual(["tools" in b for b in script.bodies], [True, False, True, True])
        self.assertEqual((events[-1].error, machine.state, script.checks), ("enough", "typed", [YES]))

    async def test_what_was_typed_does_not_come_back_with_the_expectation(self):
        for answer, ends in ((YES, "turn_complete"), (NO, "turn_error")):
            script = Script([OPEN, also(WRITE, expect_done="I wrote hello world into the message.")], [answer])
            backend, _ = make(script, settings={"expect_done": True})
            backend.trace = []
            session, events = await turn(backend)
            self.assertEqual(events[-1].type, ends)
            if answer is YES:
                self.assertEqual(events[-1].summary, "I wrote [text] into the message.")
            kept = json.dumps([backend.trace, [e.to_dict() for e in events], list(backend._of(session).history)])
            self.assertNotIn("hello world", kept)

    async def test_an_action_that_is_not_known_to_be_done_is_not_checked(self):
        class Unsure(ReplayComputer):
            async def act(self, actions: Any, frame_id: str) -> Any:
                return [ActionResult(True, None, "sent, effect not verified") if r.ok else r
                        for r in await super().act(actions, frame_id)]

        hoped = "That is all."
        cases: dict[str, tuple[Any, Any, str | None]] = {       # the machine, the answer, what to say to a question
            "failed": (ReplayComputer(scenario()), also(OPEN, expect_done=hoped), None),
            "not verified": (Unsure(scenario()), also(OPEN, expect_done=hoped), None),
            "refused": (ReplayComputer(scenario()), also(SECRET, expect_done=hoped), None),
            "denied": (ReplayComputer(scenario()), also(SEND, expect_done=hoped), "deny"),
            "not the first call": (ReplayComputer(scenario()), [OPEN, also(WRITE, expect_done=hoped)], None),
        }
        cases["failed"][0].inject(NOT_FOUND)
        for name in ("refused", "denied"):
            cases[name][0].goto("typed")
        for name, (machine, answer, word) in cases.items():
            script = Script([answer, call("fail", reason="enough")], [YES])
            backend, _ = make(script, machine, settings={"expect_done": True})
            _, events = await turn(backend, answer=word)
            self.assertEqual((script.checks, events[-1].type), ([YES], "turn_error"), name)      # no check asked
            self.assertTrue(all("tools" in body for body in script.bodies), name)
        self.assertEqual(cases["not the first call"][0].state, "form")        # one of the two calls was done

    async def test_an_expectation_is_a_sentence_and_anything_else_is_none(self):
        for value in ("", "   ", 5, None, ["done"], {"text": "done"}, True):
            script = Script([also(OPEN, expect_done=value), call("fail", reason="enough")], [YES])
            backend, machine = make(script, settings={"expect_done": True})
            await turn(backend)
            self.assertEqual((machine.state, script.checks, len(script.bodies)), ("form", [YES], 2), repr(value))
        obs = await ReplayComputer(scenario()).observe()
        index = index_elements(obs, 120)
        long = parse_decision([also(OPEN, expect_done="x" * 900 + "\nsecond line")], obs, index, "norm1000",
                              expect=True)
        self.assertEqual((len(long.expect), "\n" in long.expect), (300, False))
        self.assertIsNone(parse_decision([also(OPEN, expect_done="all done")], obs, index, "norm1000").expect)
        waits = parse_decision([call("wait", seconds=1, expect_done="all done")], obs, index, "norm1000",
                               expect=True)
        self.assertEqual((waits.kind, waits.expect), ("action", None))       # waiting finishes nothing

    async def test_a_check_that_cannot_be_read_is_a_no(self):
        script = Script([also(OPEN, expect_done="The form is open."), call("fail", reason="enough")],
                        ["maybe, who knows"])
        backend, _ = make(script, settings={"expect_done": True})
        backend.trace = []
        _, events = await turn(backend)
        self.assertEqual((events[-1].error, backend.trace[0]["verified"], len(script.bodies)), ("enough", False, 3))

    async def test_with_the_switch_off_the_argument_is_what_it_was(self):
        script = Script([also(OPEN, expect_done="The form is open."), call("fail", reason="enough")], [YES])
        backend, machine = make(script)
        backend.trace = []
        _, events = await turn(backend)
        self.assertEqual((machine.state, script.checks, events[-1].error), ("form", [YES], "enough"))
        self.assertNotIn("expect_done", json.dumps(script.bodies[0]["tools"]) + script.bodies[0]["messages"][0]["content"])
        obs = await ReplayComputer(scenario()).observe()
        index = index_elements(obs, 120)
        for name, args in (("scroll", {"element": "e1", "direction": "down"}), ("press_key", {"key": "escape"}),
                           ("drag", {"element": "e1", "to_element": "e2"})):
            plain = parse_decision([call(name, **args)], obs, index, "norm1000", ACTION_KINDS)
            extra = parse_decision([call(name, **args, expect_done="all done")], obs, index, "norm1000",
                                   ACTION_KINDS)
            offered_it = parse_decision([call(name, **args, expect_done="all done")], obs, index, "norm1000",
                                        ACTION_KINDS, expect=True)
            self.assertEqual((plain.kind, extra.kind, offered_it.kind, offered_it.expect),
                             ("action", "invalid", "action", "all done"), name)
            self.assertIn("unknown argument 'expect_done'", extra.text)


class CachePrefixTests(unittest.IsolatedAsyncioTestCase):
    """The start of every request stays the same, is marked where that is asked for, and what was read from the
    endpoint's cache is counted."""

    async def test_the_start_of_a_request_is_the_same_from_step_to_step(self):
        script = Script([OPEN, WRITE, SEND, DONE], [YES])
        backend, _ = make(script)
        await turn(backend, answer="allow")
        decides = [body for body in script.bodies if "tools" in body]
        self.assertEqual(len(decides), 4)
        for one, two in zip(decides, decides[1:]):
            self.assertEqual((json.dumps(one["messages"][0]), json.dumps(one["tools"])),
                             (json.dumps(two["messages"][0]), json.dumps(two["tools"])))
        texts = [body["messages"][1]["content"][0]["text"] for body in decides]
        for one, two in zip(texts[1:], texts[2:]):   # (from the first step line on: it takes the place of "none yet")
            steps = one[:one.index("Screen now")].rstrip("\n")
            self.assertTrue(two.startswith(steps + "\n"), (steps, two))

    async def test_the_mark_is_on_the_system_message_and_nowhere_else(self):
        script = Script([OPEN, DONE], [YES])
        backend, _ = make(script, profile=Profile(cache_prefix=True))
        _, events = await turn(backend)
        self.assertEqual(events[-1].type, "turn_complete")
        wanted = [rules("norm1000", ACTION_KINDS), rules("norm1000", ACTION_KINDS), VERIFY_RULES]
        for body, text in zip(script.bodies, wanted, strict=True):
            self.assertEqual(body["messages"][0], {"role": "system", "content": [
                {"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]})
            self.assertEqual(json.dumps(body).count("cache_control"), 1)
            self.assertEqual([part["type"] for part in body["messages"][1]["content"]], ["text", "image_url"])
            self.assertEqual(len(body["messages"]), 2)

    def test_cached_tokens_are_a_count_or_unknown(self):
        for usage, count in (({"prompt_tokens_details": {"cached_tokens": 1200}}, 1200),
                             ({"prompt_tokens_details": {"cached_tokens": 0}}, 0),
                             ({"prompt_cache_hit_tokens": 64}, 64), ({"cache_read_input_tokens": 3}, 3),
                             ({"prompt_tokens": 10}, None), ({}, None), (None, None), ("n/a", None),
                             ({"prompt_tokens_details": {"cached_tokens": "5"}}, None),
                             ({"prompt_tokens_details": {"cached_tokens": True}}, None),
                             ({"prompt_tokens_details": {"cached_tokens": -1}}, None),
                             ({"prompt_tokens_details": {"cached_tokens": 1.5}}, None),
                             ({"prompt_tokens_details": "n/a"}, None),
                             # the first place that has the field decides: a wrong value there is not papered over
                             ({"prompt_tokens_details": {"cached_tokens": "5"}, "prompt_cache_hit_tokens": 9}, None)):
            self.assertEqual(cached_tokens(usage), count, usage)

    async def test_without_an_injected_transport_the_calls_go_through_the_shared_connections(self):
        sent: list[dict[str, Any]] = []

        async def post(url: str, *, headers: Any, json: Any, timeout: float) -> httpx.Response:
            sent.append(json)
            answer = reply(DONE if "tools" in json else YES, {"prompt_tokens": 10, "completion_tokens": 2})
            answer.request = httpx.Request("POST", url)
            return answer

        with mock.patch("alicization.harness.llm.pooled_post", post):
            backend = CuaRunnerBackend(ReplayComputer(scenario()), LLM,
                                       settings=RunnerSettings.from_mapping({"settle_s": 0}))
            _, events = await turn(backend)
        self.assertEqual((events[-1].type, ["tools" in body for body in sent]), ("turn_complete", [True, False]))
        with mock.patch("alicization.harness.llm.pooled_post", post):      # with one, the pool is left alone
            script = Script([DONE], [YES])
            await turn(make(script)[0])
        self.assertEqual((len(sent), len(script.bodies)), (2, 2))


class FastModelTests(unittest.IsolatedAsyncioTestCase):
    """A second model decides the routine steps, and nothing it says gets past what guards the main model's."""

    async def test_routine_steps_are_the_fast_models_and_a_commit_is_not(self):
        script = TwoModels([OPEN, WRITE, SEND, DONE], [SEND], [YES])
        backend = CuaRunnerBackend(ReplayComputer(scenario()),
                                   {**LLM, "extra_body": {"provider": {"order": ["one"]}, "temperature": 0}},
                                   settings=RunnerSettings.from_mapping({"settle_s": 0}),
                                   transport=script.transport(), fast_model=FAST)
        machine = backend.computer
        backend.trace = []
        _, events = await turn(backend, answer="allow")
        self.assertEqual((events[-1].type, machine.goal_reached), ("turn_complete", True))
        self.assertEqual(script.asked, [("fast", "decide"), ("fast", "decide"), ("fast", "decide"),
                                        ("main", "decide"), ("fast", "decide"), ("main", "check")])
        self.assertEqual([body["model"] for body in script.bodies],
                         [FAST, FAST, FAST, "test-model", FAST, "test-model"])
        self.assertTrue(all(body["provider"] == {"order": ["one"]} and body["temperature"] == 0
                            for body in script.bodies))
        self.assertEqual([(roles(s), s.get("escalated")) for s in backend.trace],
                         [(["fast"], None), (["fast"], None), (["fast", "decide"], "commit"),
                          (["fast", "verify"], None)])
        self.assertEqual([c["model"] for s in backend.trace for c in s["calls"]],
                         [FAST, FAST, FAST, "test-model", FAST, "test-model"])
        self.assertEqual(([e.title for e in events if asks(e)], len(machine.executed)), (['Click "Send"'], 3))
        self.assertEqual(script.text_of(4).count("-> ok"), 3)    # the discarded answer left no line

    async def test_each_sign_that_a_step_is_not_routine_takes_it_to_the_main_model(self):
        async def late() -> Any:
            raise httpx.ReadTimeout("too slow")

        enough = call("fail", reason="enough")
        # (where it starts; the fast model's answers; the main model's; the checks; who is asked, in order; the step
        # the sign is recorded on, and the sign; how many actions the machine carried out)
        cases = {
            "stalled": ("home", [SEARCH], [OPEN, enough], [], "fmfm", (1, "stalled"), 2),
            "check_rejected": ("home", [DONE], [enough], [NO], "fcm", (1, "check_rejected"), 0),
            "unusable": ("home", [[]], [OPEN, enough], [], "fmfm", (0, "unusable"), 1),
            "gave_up": ("home", [call("fail", reason="cannot")], [OPEN, enough], [], "fmfm", (0, "gave_up"), 1),
            "commit": ("typed", [SEND], [enough], [], "fm", (0, "commit"), 0),
            "not_allowed": ("typed", [SECRET], [enough], [], "fm", (0, "not_allowed"), 0),
            "not_navigation": ("home", [call("wait", seconds=0.01)], [OPEN, enough], [], "fmfm",
                               (0, "not_navigation"), 1),
            "repeat": ("form", [WRITE, WRITE], [enough], [], "ffm", (1, "repeat"), 1),
            "call_failed": ("home", [httpx.Response(500, text="provider-secret")], [OPEN, enough], [], "fmfm",
                            (0, "call_failed"), 1),
            "call_failed (a timeout)": ("home", [late], [OPEN, enough], [], "fmfm", (0, "call_failed"), 1),
            "call_failed (an answer nested too deep to read)": (
                "home", [httpx.Response(200, content=b"[" * 100_000 + b"]" * 100_000)], [OPEN, enough], [], "fmfm",
                (0, "call_failed"), 1),
            # a stall is not forgotten over an answer that did nothing: the fast model is not asked again
            "stalled (still)": ("home", [SEARCH], [[], OPEN, enough], [], "fmmfm", (2, "stalled"), 2),
        }
        for name, (start, fast, main, checks, order, (at, sign), done) in cases.items():
            script = TwoModels(fast, main, checks)
            machine = ReplayComputer(scenario())
            machine.goto(start)
            backend, _ = make(script, machine, settings={"invalid_decisions": 2}, fast_model=FAST)
            backend.trace = []
            session, events = await turn(backend)
            self.assertEqual(events[-1].error, "enough", name)       # the turn went on, and the main model ended it
            asked = "".join("c" if kind == "check" else who[0] for who, kind in script.asked)
            self.assertEqual((asked, len(machine.executed)), (order, done), name)
            self.assertEqual([step.get("escalated") for step in backend.trace][at], sign, name)
            kept = json.dumps([backend.trace, list(backend._of(session).history)])
            for gone in ("cannot", "hunter2", "provider-secret", *(["unusable answer"] if name == "unusable" else [])):
                self.assertNotIn(gone, kept, name)   # what was discarded left nothing but its call and the sign
    async def test_a_fast_call_that_failed_is_in_the_trace_with_its_kind(self):
        async def late() -> Any:
            raise httpx.ReadTimeout("too slow")

        backend, _ = make(TwoModels([late], [call("fail", reason="enough")]), fast_model=FAST)
        backend.trace = []
        await turn(backend)
        failed = backend.trace[0]["calls"][0]
        self.assertEqual((failed["role"], failed["error"], failed["model"]), ("fast", "ReadTimeout", FAST))

    async def test_what_the_fast_model_proposed_to_send_still_needs_the_users_yes(self):
        script = TwoModels([SEND], [SEND])
        machine = ReplayComputer(scenario())
        machine.goto("typed")
        backend, _ = make(script, machine, fast_model=FAST)
        _, events = await turn(backend, answer="deny")
        self.assertEqual((events[-1].error, machine.executed), ('the user did not allow: Click "Send"', []))
        self.assertEqual((script.asked, len([e for e in events if asks(e)])),
                         ([("fast", "decide"), ("main", "decide")], 1))

    async def test_the_gate_answers_the_main_model_as_it_always_did(self):
        never = call("press_key", key="q", modifiers=["cmd"], note="quit")
        for proposal, told, how in ((SECRET, "(not done: type", "refused"),
                                    (never, "(not done: press", "rejected")):
            script = TwoModels([proposal], [proposal, call("fail", reason="enough")])
            machine = ReplayComputer(scenario())
            machine.goto("typed")
            backend, _ = make(script, machine, fast_model=FAST)
            backend.trace = []
            _, events = await turn(backend)
            self.assertEqual((machine.executed, events[-1].error), ([], "enough"))
            self.assertEqual((backend.trace[0]["result"], backend.trace[0]["escalated"], roles(backend.trace[0])),
                             (how, "not_allowed", ["fast", "decide"]))
            self.assertEqual(script.text_of(3).count(told), 1, script.text_of(3))     # said once: to the main model

    async def test_a_commit_declared_by_the_fast_model_stays_one(self):
        twins = scenario()                           # a second button of the same name, somewhere else
        twins["states"]["home"]["elements"].append(
            {"id": "open2", "role": "button", "name": "Open form", "rect": [600, 400, 200, 50]})
        # "Open form" is at (100, 100) and 200 by 50 on a screen of 1000 by 800: its centre in thousandths
        at_its_centre = call("click", x=200, y=156.25, note="open the form")
        cases = (("the same element", scenario(), OPEN, 1), ("the same place, named by a point", scenario(),
                                                            at_its_centre, 1),
                 ("another control", scenario(), SEARCH, 0),
                 ("another control of the same name", twins, call("click", element="e3", note="the other one"), 0))
        for name, screens, main, asked in cases:
            script = TwoModels([also(OPEN, risk="commit")], [main, call("fail", reason="enough")])
            backend, machine = make(script, ReplayComputer(screens), fast_model=FAST)
            backend.trace = []
            _, events = await turn(backend, answer="allow")
            self.assertEqual(len([e for e in events if asks(e)]), asked, name)   # the same operation: the user is asked
            self.assertEqual((len(machine.executed), backend.trace[0]["risk"]),
                             (1, "commit" if asked else "navigate"), name)

    async def test_the_step_budget_counts_every_decision_that_is_asked_for(self):
        script = TwoModels([SEND], [SEND])
        machine = ReplayComputer(scenario())
        machine.goto("typed")
        backend, _ = make(script, machine, settings={"max_steps": 1}, fast_model=FAST)
        backend.trace = []
        _, events = await turn(backend, answer="allow")
        self.assertEqual((events[-1].error, machine.executed, script.asked),
                         ("step budget exhausted (1 steps)", [], [("fast", "decide")]))
        self.assertEqual([(s["kind"], s["escalated"], roles(s)) for s in backend.trace],
                         [("discarded", "commit", ["fast"])])
        script = TwoModels([OPEN, WRITE, SEND], [SEND])          # two fast decisions and one of each: four
        backend, machine = make(script, settings={"max_steps": 4}, fast_model=FAST)
        _, events = await turn(backend, answer="allow")
        self.assertEqual((events[-1].error, len(machine.executed)), ("step budget exhausted (4 steps)", 3))

    async def test_a_main_call_that_fails_ends_the_turn(self):
        script = TwoModels([[]], [httpx.Response(500, text="provider-secret")])
        backend, machine = make(script, fast_model=FAST)
        backend.trace = []
        _, events = await turn(backend)
        self.assertEqual((events[-1].error, machine.executed), ("the model call failed (HTTP 500)", []))
        self.assertEqual([(s["kind"], s["escalated"], [c.get("error") for c in s["calls"]]) for s in backend.trace],
                         [("model_error", "unusable", [None, "HTTP 500"])])

    async def test_the_same_step_on_an_unchanged_screen_still_ends_as_stuck(self):
        script = TwoModels([call("fail", reason="cannot"), SEARCH], [SEARCH] * 9)
        backend, machine = make(script, settings={"stuck_hint": 2, "stuck_fail": 3}, fast_model=FAST)
        _, events = await turn(backend)
        self.assertIn("stuck: the same step was tried 3 times", events[-1].error)
        # the fast model was asked once; after that the screen did not change, and the main model decided
        self.assertEqual(("".join(who[0] for who, _ in script.asked), len(machine.executed)), ("fmmm", 2))


def all_on(script: Script, machine: ReplayComputer | None = None, **settings: Any) -> tuple[CuaRunnerBackend, Any]:
    """An executor with every switch on: the machine says "paused" in its look, the pause after an action is
    watched, an action may say that it finishes the task, the start of a request is marked, and a second model
    decides what is routine."""
    machine = machine or Counted(scenario(), pause_in_look=True)
    return make(script, machine, settings={"settle_s": 0.02, "settle_floor_s": 0.004, "settle_watch": True,
                                           "expect_done": True, **settings},
                profile=Profile(cache_prefix=True), fast_model=FAST)


class AllOnTests(unittest.IsolatedAsyncioTestCase):
    """What a turn must never do, it does not do with every switch on either."""

    async def test_the_fixtures_reach_their_goals_with_one_image_a_request(self):
        for name, walk in WALKS.items():
            last = also(walk[-1], expect_done="Everything that was asked for is done.")
            commit = name == "feedback_send"         # its last action is the main model's: it needs a yes
            script = TwoModels([*walk[:-1], last], [last] if commit else [], [YES])
            machine = Counted(os.path.join(FIXTURES, name), pause_in_look=True)
            backend, _ = all_on(script, machine)
            backend.trace = []
            _, events = await turn(backend, text=machine.scenario.task, answer="allow")
            await backend.close()
            self.assertEqual((events[-1].type, machine.goal_reached), ("turn_complete", True), name)
            self.assertEqual((script.asked[-1], machine.asked.count("status"), len(machine.executed)),
                             (("main", "check"), 0, len(walk)), name)
            pictures = {state.image for state in machine.scenario.states.values()}
            for body in script.bodies:               # exactly one picture, and it is a frame's own bytes
                self.assertIn(image_of(body), pictures, name)
                self.assertEqual(json.dumps(body).count("cache_control"), 1)
            self.assertEqual(image_of(script.bodies[-1]), machine.scenario.states[machine.state].image)
            self.assertEqual([len(e.title) > 0 for e in events if asks(e)], [True] * commit, name)

    async def test_an_approval_is_for_one_action_on_the_screen_it_was_given_for(self):
        # unchanged screen, new refs: carried out once
        script = TwoModels([SEND, DONE], [SEND], [YES])
        machine = Counted(scenario(), pause_in_look=True)
        machine.goto("typed")
        backend, _ = all_on(script, machine)
        _, events = await turn(backend, answer="allow")
        self.assertEqual((events[-1].type, [done["target"] for done in machine.executed]),
                         ("turn_complete", ["send"]))
        at = machine.asked.index("act")
        self.assertEqual(machine.asked[at - 1], "look")          # nothing between the look that validated it and it
        # the window changes while the user answers: nothing is sent under that approval
        for elsewhere in ("home", "form"):
            script = TwoModels([SEND, call("fail", reason="enough")], [SEND])
            machine = Counted(scenario(), pause_in_look=True)
            machine.goto("typed")
            backend, _ = all_on(script, machine)
            backend.trace = []
            _, events = await turn(backend, answer=lambda ev, to=elsewhere: machine.goto(to) or "allow")
            if elsewhere == "home":                  # another window: the approval is void
                self.assertEqual((machine.executed, backend.trace[0]["result"]), ([], "approval_stale"))
            else:                                    # the same controls: the action is the one that was approved
                self.assertEqual(len(machine.executed), 1)

    async def test_an_approval_is_void_once_what_it_was_asked_about_has_changed(self):
        def says(text: str) -> dict[str, Any]:
            return {"id": "says", "role": "text", "name": text, "rect": [100, 200, 400, 40]}

        send = {"id": "send", "role": "button", "name": "Send", "rect": [100, 320, 120, 40]}
        sends = [{"action": "click", "target": "send", "goto": "done"}]
        dialog = {"name": "dialog", "start": "a", "goal_states": ["done"], "states": {
            "a": {**SCREEN, "elements": [says("Send to Ann?"), send], "on": sends},
            "b": {**SCREEN, "elements": [says("Send to everyone?"), send], "on": sends},      # the same button
            "done": {**SCREEN, "elements": []}}}
        window = {"id": "win", "role": "window", "name": "Mail", "rect": [0, 0, 1000, 800]}
        drawn = {**SCREEN, "app": "Mail", "title": "Inbox", "elements": [window],
                 "on": [{"action": "click", "target": "win", "goto": "done"}]}
        canvas = {"name": "canvas", "start": "a", "goal_states": ["done"],
                  "states": {"a": drawn, "b": drawn, "done": {**SCREEN, "elements": []}}}     # b: redrawn
        press = call("click", x=500, y=500, risk="commit", note="press it")
        # (what changes; the screens; the action; the state it changes to; the state the action leads to)
        rows = (("what a dialog says", dialog, call("click", element="e2", note="send it"), "b", "done"),
                ("where a drag ends", board(), DRAG, "renamed", "filed"),
                ("where a drag ends", board(), DRAG, "moved", "filed"),
                ("the picture at a point", canvas, press, "b", "done"))
        for what, data, step, elsewhere, led_to in rows:
            for changes in (False, True):
                case = (what, elsewhere, changes)
                script = TwoModels([step], [step, call("fail", reason="enough")])
                machine = Counted(data, pause_in_look=True)
                backend, _ = all_on(script, machine)
                backend.trace = []

                def yes(_: Any) -> str:
                    if changes:
                        machine.goto(elsewhere)
                    return "allow"

                _, events = await turn(backend, answer=yes)
                first = backend.trace[0]
                # the fast model proposed it, the main model decided it, and the user was asked once
                self.assertEqual((script.asked[:2], first["escalated"], first["risk"], sum(asks(e) for e in events)),
                                 ([("fast", "decide"), ("main", "decide")], "commit", "commit", 1), case)
                if changes:                          # nothing is sent under that approval
                    self.assertEqual((machine.executed, first["result"], machine.state),
                                     ([], "approval_stale", elsewhere), case)
                else:                                # the same approval on a screen that stayed: carried out once
                    self.assertEqual((len(machine.executed), first["result"], machine.state), (1, "ok", led_to),
                                     case)
                await backend.close()

    async def test_an_approval_does_not_outlive_a_window_of_another_size(self):
        class Resized(Counted):
            wider = 0

            async def observe(self) -> Observation:
                obs = await super().observe()
                return dataclasses.replace(obs, width=obs.width + self.wider)

        for on in (False, True):
            script = TwoModels([SEND] if on else [], [SEND, call("fail", reason="enough")])
            machine = Resized(scenario(), pause_in_look=on)
            machine.goto("typed")
            backend, _ = all_on(script, machine) if on else make(script, machine)
            backend.trace = []
            _, events = await turn(backend, answer=lambda ev: setattr(machine, "wider", 50) or "allow")
            self.assertEqual((machine.executed, backend.trace[0]["result"], len([e for e in events if asks(e)])),
                             ([], "approval_stale", 1), on)

    async def test_a_refused_frame_is_tried_once_more_and_a_maybe_never(self):
        script = TwoModels([OPEN, call("fail", reason="enough")])
        machine = Counted(scenario(), pause_in_look=True)
        machine.inject(STALE_FRAME)
        backend, _ = all_on(script, machine)
        await turn(backend)
        self.assertEqual((machine.asked[:4], machine.state), (["look", "act", "look", "act"], "form"))

        class Once(Counted):
            first: Any = None

            async def act(self, actions: Any, frame_id: str) -> Any:
                if self.first is not None:
                    self.asked.append("act")
                    first, self.first = self.first, None
                    return [first]
                return await super().act(actions, frame_id)

        script = TwoModels([SEND, SEND, call("fail", reason="enough")], [SEND, SEND])
        machine = Once(scenario(), pause_in_look=True)
        machine.goto("typed")
        machine.first = ActionResult(False, STALE_FRAME, "it may or may not have happened", maybe=True)
        backend, _ = all_on(script, machine)
        _, events = await turn(backend, answer="allow")
        self.assertEqual(["again" in e.title for e in events if asks(e)], [False, True])
        self.assertEqual(machine.asked.count("act"), 2)          # once each time it was approved: no retry

    async def test_what_a_machine_could_not_confirm_is_said_and_not_checked(self):
        class Unsure(Counted):
            async def act(self, actions: Any, frame_id: str) -> Any:
                return [ActionResult(True, None, "sent, effect not verified") if r.ok else r
                        for r in await super().act(actions, frame_id)]

        script = TwoModels([also(OPEN, expect_done="The form is open."), [WRITE, SEND], DONE], [], [YES])
        backend, machine = all_on(script, Unsure(scenario(), pause_in_look=True))
        _, events = await turn(backend)
        self.assertEqual((events[-1].type, script.asked.count(("main", "check")), len(machine.executed)),
                         ("turn_complete", 1, 2))                # two function calls in one answer: one was done
        self.assertIn("-> ok (sent, effect not verified)", script.text_of(1))
        self.assertIn("1 more function calls in the same answer were ignored", script.text_of(2))

    async def test_every_budget_still_ends_the_turn_that_runs_into_it(self):
        cases = {
            "step budget exhausted (2 steps)": ({"max_steps": 2}, [OPEN, WRITE, SEND], [SEND], [], None),
            "time budget exhausted (0.2 s)": ({"max_seconds": 0.2}, [stall], [], [], None),
            "the last 2 actions failed (boom)": ({"action_errors": 2}, [OPEN], [OPEN] * 5, [], "boom"),
            "stuck: the same step was tried 3 times": ({"stuck_hint": 2, "stuck_fail": 3}, [SEARCH],
                                                       [SEARCH] * 5, [], None),
            "could not confirm that the task was finished": ({"verify_rejections": 2}, [DONE], [DONE], [NO, NO],
                                                             None),
            "the model gave 2 unusable answers in a row": ({"invalid_decisions": 2}, [[], []], [[], []], [], None),
        }
        for error, (settings, fast, main, checks, inject) in cases.items():
            script = TwoModels(fast, main, checks)
            backend, machine = all_on(script, **settings)
            if inject:
                machine.inject(inject, 9)
            _, events = await turn(backend, answer="allow")
            self.assertEqual(events[-1].type, "turn_error", error)
            self.assertIn(error, events[-1].error)
            await backend.close()

    async def test_a_machine_is_never_looked_at_while_it_acts(self):
        class Busy(Counted):
            acting = False
            overlaps = 0

            async def observe(self) -> Observation:
                self.overlaps += self.acting
                return await super().observe()

            async def act(self, actions: Any, frame_id: str) -> Any:
                self.acting = True
                try:
                    await asyncio.sleep(0.01)
                    return await super().act(actions, frame_id)
                finally:
                    self.acting = False

        script = TwoModels([OPEN, WRITE, SEND, DONE], [SEND], [YES])
        backend, machine = all_on(script, Busy(scenario(), pause_in_look=True))
        _, events = await turn(backend, answer="allow")
        self.assertEqual((events[-1].type, machine.overlaps, machine.goal_reached), ("turn_complete", 0, True))
        self.assertGreater(machine.asked.count("look"), 5)       # (the looks of settling among them)

    async def test_a_stop_ends_the_turn_wherever_it_comes(self):
        class Hangs(Counted):
            """Its second look does not come back."""

            async def observe(self) -> Observation:
                obs = await super().observe()
                if self.asked.count("look") == 2:
                    await asyncio.sleep(30)
                return obs

        parked = TwoModels([SEND], [SEND])
        # (what is under way when the stop comes: the machine, the settings, the endpoint, when to stop)
        cases = {
            "the floor of settling": (Counted, {"settle_s": 20, "settle_floor_s": 10},
                                      TwoModels([OPEN, WRITE]), "activity"),
            "a look while settling": (Hangs, {"settle_s": 20}, TwoModels([OPEN, WRITE]), "activity"),
            "a fast decision": (Counted, {}, TwoModels([stall]), None),
            "the main decision after a discarded one": (Counted, {}, TwoModels([[]], [stall]), None),
            "a direct check": (Counted, {"settle_s": 0}, TwoModels([also(OPEN, expect_done="Open.")], [], [stall]),
                               "activity"),
            "a parked confirmation": (Counted, {}, parked, "permission_request"),
        }
        for name, (kind, settings, script, wait_for) in cases.items():
            machine = kind(scenario(), pause_in_look=True)
            if script is parked:
                machine.goto("typed")
            backend, _ = all_on(script, machine, **settings)
            backend.trace = []
            session, stream, _ = await begin(backend)
            events: list[Any] = []
            if wait_for is not None:
                events = await following(stream, lambda ev, kind=wait_for: ev.type == kind)
            await asyncio.sleep(0.1)
            asked, sent = list(machine.asked), len(script.bodies)
            self.assertEqual(await backend.cancel(session), "stopping", name)
            events += await following(stream, ended)
            await asyncio.sleep(0.05)
            self.assertEqual([(e.type, e.error) for e in events if ended(e)], [("turn_error", "cancelled")], name)
            self.assertEqual((machine.asked, len(script.bodies), stream.queue.empty()), (asked, sent, True), name)
            # what was under way is in the trace: every request that was sent, every look that was asked for
            calls = [c for step in backend.trace for c in step.get("calls", [])]
            self.assertEqual((len(calls), sums(backend.trace, "looks"), sums(backend.trace, "status_asked")),
                             (sent, asked.count("look"), asked.count("status")), name)
            if "decision" in name or "check" in name:
                self.assertEqual((calls[-1]["error"], calls[-1]["usage"], calls[-1]["cached_tokens"]),
                                 ("unfinished", {}, None), name)
            await stream.aclose()
            await backend.close()



class SwitchCommandTests(unittest.TestCase):
    """The command's switches, and the account a trace gives of a run."""

    run_cli = CommandTests.run_cli

    def test_the_trace_says_what_the_switches_were(self):
        script = [call("fail", reason="nothing to do")]
        # When nobody sets it: on in the command (the rule of the comparison in docs/computer-use.md gave that),
        # off in the executor, like the other four.
        self.assertEqual((EXPECT_DONE, RunnerSettings().expect_done, RunnerSettings().settle_watch,
                          Profile().cache_prefix), (True, False, False, False))
        _, trace, _ = self.run_cli("settings_dark_mode", Script(script))
        self.assertEqual(trace["switches"], {"status_with_look": False, "settle_watch": False, "settle_s": 0,
                                             "expect_done": EXPECT_DONE, "cache_prefix": False, "fast_model": None})
        for flag, on in (("--expect-done", True), ("--no-expect-done", False)):
            model = Script(script)
            _, trace, _ = self.run_cli("settings_dark_mode", model, flag)
            self.assertEqual((trace["switches"]["expect_done"], "expect_done" in json.dumps(model.bodies)), (on, on))
        _, trace, _ = self.run_cli("settings_dark_mode", TwoModels([], script), "--status-with-look",
                                   "--settle-watch", "--settle-s", "0.25", "--expect-done", "--cache-prefix",
                                   "--fast-model", FAST)
        self.assertEqual(trace["switches"], {"status_with_look": True, "settle_watch": True, "settle_s": 0.25,
                                             "expect_done": True, "cache_prefix": True, "fast_model": FAST})

    def test_a_switch_that_cannot_be_meant_stops_the_run_before_it_starts(self):
        for flags, words in ((("--fast-model", ""), "--fast-model"), (("--fast-model", " "), "--fast-model"),
                             (("--fast-model", LLM["model"]), "the fast model is the main model"),
                             (("--fast-model", FAST, "--extra-body", '{"model": "another"}'),
                              "the extra body must not name a model")):
            script = Script([DONE], [YES])
            code, trace, err = self.run_cli("settings_dark_mode", script, *flags)
            self.assertEqual((code, script.bodies, trace["_raw"]), (2, [], "{}"), flags)
            self.assertIn(words, err)
        script = TwoModels([DONE], [], [YES])        # an extra body of other keys goes to both models
        code, trace, _ = self.run_cli("settings_dark_mode", script, "--fast-model", FAST, "--extra-body",
                                      '{"provider": {"order": ["one"], "allow_fallbacks": false}}')
        self.assertEqual((trace["verified"], [body["model"] for body in script.bodies]),
                         (True, [FAST, LLM["model"]]))
        self.assertTrue(all(body["provider"] == {"order": ["one"], "allow_fallbacks": False}
                            for body in script.bodies))

    def test_the_totals_are_what_the_endpoint_and_the_machine_were_asked(self):
        made: list[Counted] = []

        class Kept(Counted):
            def __init__(self, *args: Any, **kw: Any):
                super().__init__(*args, **kw)
                made.append(self)

        walk = WALKS["feedback_send"]
        last = also(walk[-1], expect_done="The feedback is sent.")
        runs = ((Script([*walk, DONE], [YES]), (), {"decide": 4, "verify": 1}),
                (TwoModels([*walk[:-1], last], [last], [YES]),
                 ("--status-with-look", "--settle-watch", "--settle-s", "0.25", "--expect-done", "--cache-prefix",
                  "--fast-model", FAST), {"decide": 1, "fast": 3, "verify": 1}))
        for script, flags, by_role in runs:
            with mock.patch("alicization.harness.cua.__main__.ReplayComputer", Kept):
                code, trace, _ = self.run_cli("feedback_send", script, "--auto-allow", *flags)
            machine = made.pop()
            self.assertEqual((code, trace["verified"], trace["goal_reached"]), (0, True, True))
            self.assertEqual((trace["model_calls"], trace["model_calls_by_role"], trace["model_calls_failed"]),
                             (len(script.bodies), by_role, 0))
            self.assertEqual((trace["status_calls"], trace["looks"]),
                             (machine.asked.count("status"), machine.asked.count("look")))
            self.assertEqual((trace["status_calls"] == 0, trace["settle_ms"] > 0), (bool(flags), bool(flags)))
            self.assertEqual((trace["actions_carried_out"], trace["actions_without_effect"]), (3, 0))
            self.assertEqual((trace["prompt_tokens"], trace["cached_tokens"]), (10 * len(script.bodies), None))
            for leak in ("The app is great", "data:image", "iVBOR"):
                self.assertNotIn(leak, trace["_raw"])
        step = trace["steps"][-1]                    # the step that was sent, watched and then checked
        self.assertEqual((step["expected"], step["verified"], step["escalated"], [c["role"] for c in step["calls"]]),
                         (True, True, "commit", ["fast", "decide", "verify"]))
        for key in ("status_ms", "look_ms", "act_ms", "check_look_ms", "status_asked", "looks", "settle_ms",
                    "settle_looks", "settled"):
            self.assertIn(key, step)
        # the pause was watched: each screen settled at the second look, well before the quarter of a second
        self.assertEqual([(s["settle_looks"], s["settled"]) for s in trace["steps"]], [(2, True)] * 3)
        self.assertLess(trace["settle_ms"], 3 * 250)

    def test_an_action_that_moved_nothing_is_counted(self):
        script = Script([call("click", x=5, y=5, note="click into the corner"),
                         call("wait", seconds=0.01, note="wait a moment"), call("fail", reason="nothing to do")])
        _, trace, _ = self.run_cli("settings_dark_mode", script, "--auto-allow")      # (a click on nothing is asked)
        self.assertEqual((trace["actions_carried_out"], trace["actions_without_effect"]), (2, 1))

    def test_a_finished_that_is_not_the_goal_shows_as_one(self):
        first = also(WALKS["settings_dark_mode"][0], expect_done="Dark mode is on.")
        code, trace, _ = self.run_cli("settings_dark_mode", Script([first], [YES]), "--expect-done")
        self.assertEqual((code, trace["verified"], trace["goal_reached"], trace["model_calls"], trace["summary"]),
                         (1, True, False, 2, "Dark mode is on."))

    def test_cached_tokens_are_summed_and_an_unknown_part_makes_the_sum_unknown(self):
        def used(cached: int) -> dict[str, Any]:
            return {"prompt_tokens": 900, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": cached}}

        script = Script([reply(DONE, used(800))], [reply(YES, used(40))])
        _, trace, _ = self.run_cli("settings_dark_mode", script)
        self.assertEqual((trace["cached_tokens"], [c["cached_tokens"] for c in trace["steps"][0]["calls"]]),
                         (840, [800, 40]))
        script = Script([reply(DONE, used(800))], [YES])         # the check's usage has no such count
        _, trace, _ = self.run_cli("settings_dark_mode", script)
        self.assertEqual((trace["cached_tokens"], [c["cached_tokens"] for c in trace["steps"][0]["calls"]]),
                         (None, [800, None]))
        script = Script([reply(DONE, "n/a")], [reply(YES, "n/a")])      # a usage that cannot be read
        _, trace, _ = self.run_cli("settings_dark_mode", script)
        self.assertEqual((trace["model_calls"], trace["prompt_tokens"], trace["completion_tokens"],
                          trace["cached_tokens"]), (2, None, None, None))

    def test_a_check_that_fails_after_the_goal_is_counted_and_is_not_a_yes(self):
        script = Script([*WALKS["settings_dark_mode"], DONE], [httpx.Response(500, text="provider-secret-body")])
        code, trace, _ = self.run_cli("settings_dark_mode", script)
        self.assertEqual((code, trace["goal_reached"], trace["verified"], trace["error"]),
                         (0, True, False, "the model call failed (HTTP 500)"))
        self.assertEqual((trace["model_calls"], trace["model_calls_failed"], trace["model_calls_by_role"],
                          trace["prompt_tokens"]), (4, 1, {"decide": 3, "verify": 1}, None))
        self.assertNotIn("provider-secret", trace["_raw"])

    def test_the_command_closes_the_shared_connections_it_used(self):
        async def post(url: str, *, headers: Any, json: Any, timeout: float) -> httpx.Response:
            answer = reply(DONE if "tools" in json else YES, {"prompt_tokens": 10, "completion_tokens": 2})
            answer.request = httpx.Request("POST", url)
            return answer

        flags = ["--scenario", os.path.join(FIXTURES, "settings_dark_mode"), "--base-url", LLM["base_url"],
                 "--model", LLM["model"]]
        for transport, closed in ((None, 1), (Script([DONE], [YES]).transport(), 0)):
            closing = mock.AsyncMock(return_value=0)
            with tempfile.TemporaryDirectory() as tmp, \
                    mock.patch("alicization.harness.llm.pooled_post", post), \
                    mock.patch("alicization.harness.cua.__main__.aclose_pooled_clients", closing):
                code = cli_main([*flags, "--out", os.path.join(tmp, "trace.json")], transport=transport)
            self.assertEqual((code, closing.await_count), (1, closed))

# ---------------------------------------------------------------- more than one window, and the menu bar
# Requests and traces of two scripted runs at the commit before there were windows: the first 16 characters of the
# SHA-256 of all request bodies of a run, and of its trace, as JSON with sorted keys, with the clock held still.
PINNED = {"settings_dark_mode": ("6825e76edcfc3eb3", "cd27014c0073c7c7"),
          "feedback_send": ("ef7cc9a90dbd6905", "86232ea1919cda28")}
BAR = ["Notes", "File", "Edit", "View", "Window", "Help"]


def desk() -> dict[str, Any]:
    """An app with two note windows and a dialog that opens as its own window::

        todo --look at "Groceries"--> groceries --File > Export as PDF…--> export (a dialog)
        export --type a name--> named --click Save--> exported (the goal: "Groceries" again)

    ``twin`` looks like ``todo`` in everything and is another window."""
    note = [{"id": "line", "role": "text", "name": "Buy stamps", "rect": [40, 80, 300, 30]},
            {"id": "delete", "role": "button", "name": "Delete", "rect": [40, 140, 100, 40]}]
    sheet = [{"id": "name", "role": "text field", "name": "Save As", "rect": [40, 60, 300, 30]},
             {"id": "save", "role": "button", "name": "Save", "rect": [260, 120, 80, 36]},
             {"id": "cancel", "role": "button", "name": "Cancel", "rect": [160, 120, 80, 36]}]
    todo, groceries = {"id": "todo", "title": "Todo"}, {"id": "groceries", "title": "Groceries"}
    export = {"id": "export", "title": "Export", "kind": "dialog"}
    app = {**SCREEN, "app": "Notes"}
    return {"name": "desk", "task": "Export the groceries as list.pdf.", "start": "todo", "goal_states": ["exported"],
            "menu_items": {"File": ["New Note", "Export as PDF…", "Close"], "Edit": ["Undo", "Paste"],
                           "View": ["Show Sidebar"]},
            "states": {
                "todo": {**app, "title": "Todo", "window": "todo", "menus": BAR, "elements": note,
                         "windows": [todo, {**groceries, "goto": "groceries"}],
                         "on": [{"action": "click", "target": "delete", "goto": "todo"}]},
                "twin": {**app, "title": "Todo", "window": "todo2", "menus": BAR, "elements": note,
                         "windows": [{"id": "todo2", "title": "Todo"}, {**groceries, "goto": "groceries"}]},
                "groceries": {**app, "title": "Groceries", "window": "groceries", "menus": BAR,
                              "elements": [{"id": "milk", "role": "text", "name": "Milk", "rect": [40, 80, 300, 30]}],
                              "windows": [{**todo, "goto": "todo"}, groceries],
                              "on": [{"action": "menu", "path": ["File", "Export as PDF..."], "goto": "export"}]},
                "export": {"width": 400, "height": 200, "app": "Notes", "title": "Export", "window": "export",
                           "kind": "dialog", "elements": sheet,
                           "windows": [{**todo, "goto": "todo"}, {**groceries, "goto": "groceries"}, export],
                           "on": [{"action": "type", "target": "name", "text_contains": "list", "goto": "named"},
                                  {"action": "click", "target": "cancel", "goto": "groceries"}]},
                "named": {"width": 400, "height": 200, "app": "Notes", "title": "Export", "window": "export",
                          "kind": "dialog", "elements": sheet,
                          "windows": [{**todo, "goto": "todo"}, {**groceries, "goto": "groceries"}, export],
                          "on": [{"action": "click", "target": "save", "goto": "exported"}]},
                "exported": {**app, "title": "Groceries", "window": "groceries", "menus": BAR,
                             "elements": [{"id": "ok", "role": "text", "name": "Exported list.pdf from Groceries",
                                           "rect": [40, 80, 400, 30]}],
                             "windows": [{**todo, "goto": "todo"}, groceries]},
            }}


class Shrinks(list):
    """A machine's record of what it carried out, which takes two kinds of action away from the machine with
    the first thing it records."""

    def __init__(self, machine: ReplayComputer):
        super().__init__()
        self.machine = machine

    def append(self, done: Any) -> None:
        super().append(done)
        self.machine.kinds = frozenset(ACTION_KINDS)


TO_GROCERIES = call("switch_window", window="w2", note="the groceries")
TO_TODO = call("switch_window", window="w1", note="back")
EXPORT = call("choose_menu", path=["File", "Export as PDF…"], note="export it")
NAME_IT = call("type_text", element="e1", text="list", note="name the file")
SAVE_IT = call("click", element="e2", note="save")
DESK_WALK = [TO_GROCERIES, EXPORT, NAME_IT, SAVE_IT]


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


async def walk(steps: list[Any], machine: ReplayComputer | None = None, answer: Any = "allow",
               **settings: Any) -> tuple[Script, ReplayComputer, list[Any], list[dict[str, Any]]]:
    """A turn on the desk with a trace: the script, the machine, the events and the trace."""
    script = Script(steps, [YES])
    backend, machine = make(script, machine or ReplayComputer(desk()), settings=settings or None)
    backend.trace = []
    _, events = await turn(backend, text="Export the groceries as list.pdf.", answer=answer)
    await backend.close()
    return script, machine, events, backend.trace


async def frame_of(state: str) -> Observation:
    machine = ReplayComputer(desk())
    machine.goto(state)
    return await machine.observe()


class WindowFrameTests(unittest.IsolatedAsyncioTestCase):
    """A frame says which window it shows, and a machine that says nothing of windows is asked as it was."""

    async def test_a_machine_without_windows_is_asked_and_recorded_as_before(self):
        for name, pinned in PINNED.items():
            clock = Clock()
            script = Script([*WALKS[name], DONE], [YES])
            with mock.patch.object(runner_module, "time", clock), mock.patch.object(time, "perf_counter", lambda: 0.0):
                backend, machine = make(script, ReplayComputer(os.path.join(FIXTURES, name)))
                backend._sleep = clock.sleep
                backend.trace = []
                _, events = await turn(backend, text=machine.scenario.task, answer="allow")
                await backend.close()
            self.assertEqual((events[-1].type, machine.goal_reached), ("turn_complete", True), name)
            self.assertEqual((digest(script.bodies), digest(backend.trace)), pinned, name)
            self.assertEqual(list(machine.scenario.kinds), list(ACTION_KINDS), name)
            sent = json.dumps(script.bodies)
            for absent in ("Windows of the app", "Menu bar:", "switch_window", "choose_menu", "one window of the app"):
                self.assertNotIn(absent, sent, name)
            self.assertFalse({"window", "window_kind", "windows", "window_changed"} & {k for step in backend.trace
                                                                                       for k in step}, name)

    def test_what_a_frame_says_when_nothing_is_said(self):
        obs = Observation("f1", b"", "image/png", 10, 10)
        self.assertEqual((obs.window, obs.windows, obs.menus, obs.more_windows), (None, (), (), 0))
        self.assertEqual(Window("a"), Window("a", "", "window"))
        self.assertEqual((describe_frame(obs), index_windows(obs), frame_faulty(obs)), ("", {}, None))
        self.assertEqual(ALL_KINDS[:6], ACTION_KINDS)

    def test_what_a_machine_may_not_say_about_windows(self):
        def obs(**said: Any) -> Observation:
            return Observation("f1", b"", "image/png", 10, 10, **said)

        two = (Window("a", "A"), Window("b", "B", "dialog"))
        self.assertIsNone(frame_faulty(obs(window="a", windows=two, more_windows=3)))
        for wrong in ({"window": "c", "windows": two}, {"window": None, "windows": two}, {"window": "a"},
                      {"window": "a", "windows": (two[0], two[0])}, {"window": "a", "windows": (Window(""), two[0])},
                      {"window": "a", "windows": (two[0], Window("b", "B", "menu"))},
                      {"window": "a", "windows": two, "more_windows": -1},
                      {"window": "a", "windows": two, "more_windows": True},
                      {"window": "a", "windows": two, "more_windows": 10 ** 4301},
                      {"more_windows": 2},                                       # some left out, and none listed
                      {"window": "a", "windows": (two[0], ("b", "B"))}, {"window": "a", "windows": "ab"},
                      {"window": "a", "windows": (two[0], Window("b", 7))},
                      {"window": "a", "windows": (two[0], Window("b", "B", "window", "yes"))},
                      {"window": "a", "windows": tuple(Window(f"r{i}") for i in range(MOST_LISTED + 1))},
                      {"menus": (123,)}, {"menus": ("File", "")}, {"menus": ("File\n",)}, {"menus": ("two\nlines",)},
                      {"menus": ("x" * 81,)}, {"menus": "File"}, {"menus": ("File",) * (MOST_LISTED + 1)}):
            self.assertIsInstance(frame_faulty(obs(**wrong)), str, wrong)
        self.assertIsNone(frame_faulty(obs(menus=("File", "x" * 80), window="a",
                                           windows=(two[0], Window("b", "B", "dialog", True)))))

    async def test_a_faulty_menu_bar_ends_the_turn_before_a_model_is_asked(self):
        class Garbled(ReplayComputer):
            async def observe(self) -> Observation:
                return dataclasses.replace(await super().observe(), menus=("File", 123))

        script, _, events, _ = await walk([EXPORT], Garbled(desk()))
        self.assertEqual((events[-1].type, script.bodies), ("turn_error", []))
        self.assertIn("a menu bar with a title that is not one line of text", events[-1].error)

    async def test_the_model_is_shown_the_windows_and_told_when_the_one_shown_is_another(self):
        script, machine, events, _ = await walk([TO_GROCERIES, call("wait", seconds=0, note="look"), DONE])
        first, second, third = (script.text_of(i) for i in range(3))
        self.assertIn('Windows of the app:\nw1 window "Todo" [shown in the screenshot]\nw2 window "Groceries"\n'
                      'Menu bar: "Notes", "File", "Edit", "View", "Window", "Help"\n', first)
        self.assertNotIn("has changed", first)
        self.assertIn('w2 window "Groceries" [shown in the screenshot]', second)
        self.assertIn('The window shown has changed: it was the window "Todo", it is now the window "Groceries".',
                      second)
        self.assertNotIn("has changed", third)       # the same window as at the model's last decision
        # the check is told which window its screenshot is of
        check = script.bodies[-1]["messages"][-1]["content"][0]["text"]
        self.assertIn('The screenshot is of one window of the app.\nWindows of the app:\nw1 window "Todo"\n'
                      'w2 window "Groceries" [shown in the screenshot]', check)

    async def test_a_dialog_that_takes_the_look_is_said_to_be_one(self):
        script, _, _, trace = await walk([TO_GROCERIES, EXPORT, call("fail", reason="enough")])
        self.assertIn('it was the window "Groceries", it is now the window "Export" (a dialog).', script.text_of(2))
        self.assertIn('w3 dialog "Export" [shown in the screenshot]', script.text_of(2))
        self.assertNotIn("Menu bar", script.text_of(2))            # a dialog has none

    def test_windows_that_read_alike_are_told_apart(self):
        long = "A very long title " * 10
        same = tuple(Window(ref, title) for ref, title in (("a", "Untitled"), ("b", long + "one"), ("c", "Untitled"),
                                                            ("d", long + "two")))
        obs = Observation("f1", b"", "image/png", 10, 10, window="c", windows=same)
        lines = describe_windows(index_windows(obs), obs).split("\n")
        self.assertEqual(lines[0], 'w1 window "Untitled" (the 1st of 2 with that title)')
        self.assertEqual(lines[2], 'w3 window "Untitled" (the 2nd of 2 with that title) [shown in the screenshot]')
        # two titles that differ only beyond what is shown read the same, and are told apart as well
        self.assertTrue(lines[1].endswith("(the 1st of 2 with that title)") and lines[3].endswith("(the 2nd of 2 "
                                                                                                  "with that title)"))
        self.assertNotIn(long + "one", lines[1])

    async def test_a_long_title_is_as_short_in_the_header_as_in_the_list(self):
        long = "Quarterly report " * 5                                  # 85 characters
        for windows, kept in (((Window("a", long),), 60), ((), 85)):     # (one screen: the header as it always was)
            obs = Observation("f1", b"x", "image/png", 10, 10, title=long, window="a" if windows else None,
                              windows=windows)
            script = Script([call("fail", reason="enough")])
            model = CuaModel(LLM, transport=script.transport())
            await model.decide(["Do it."], [], obs, {}, ALL_KINDS if windows else ACTION_KINDS)
            header = script.text_of(0).split("Screen now: ")[1].split("\n")[0]
            self.assertEqual(header, f'window "{" ".join(long.split())[:kept]}", 10x10 pixels.')

    def test_a_window_that_is_new_is_marked_unless_it_is_the_one_shown(self):
        three = (Window("a", "Todo"), Window("b", "Save", "dialog"), Window("c", "Ideas", "window", True))
        obs = Observation("f1", b"", "image/png", 10, 10, window="a", windows=three)
        self.assertEqual(describe_frame(obs).split("\n")[1:4],
                         ['w1 window "Todo" [shown in the screenshot]', 'w2 dialog "Save"', 'w3 window "Ideas" [new]'])
        # the model saw "a" and "c" at its last decision: "b" is new to it as well
        self.assertEqual(describe_frame(obs, None, frozenset({"a", "c"})).split("\n")[2:4],
                         ['w2 dialog "Save" [new]', 'w3 window "Ideas" [new]'])
        onto_new = dataclasses.replace(obs, window="c")
        self.assertEqual(describe_frame(onto_new, three[0], frozenset({"a"})).split("\n")[1:5],
                         ['w1 window "Todo"', 'w2 dialog "Save" [new]', 'w3 window "Ideas" [shown in the screenshot]',
                          'The window shown has changed: it was the window "Todo", it is now the window "Ideas".'])
        twins = (Window("a", "Untitled"), Window("b", "Untitled", "window", True))
        self.assertEqual(describe_frame(dataclasses.replace(obs, windows=twins)).split("\n")[2],
                         'w2 window "Untitled" (the 2nd of 2 with that title) [new]')
        known = describe_frame(obs, None, frozenset({"a", "b", "c", "gone"}))     # the model saw all three:
        self.assertEqual((known.count("[new]"), 'w3 window "Ideas" [new]' in known), (1, True))   # the machine's word
        self.assertEqual(describe_frame(Observation("f1", b"", "image/png", 10, 10), None, frozenset()), "")

    async def test_looks_between_two_decisions_do_not_use_up_what_the_model_is_told(self):
        class Grows(ReplayComputer):
            grown = False

            async def observe(self) -> Observation:
                obs = await super().observe()
                return dataclasses.replace(obs, windows=(*obs.windows, Window("ideas", "Ideas"))) if self.grown else obs

        machine = Grows(desk())
        seen: list[str] = []

        def grow(ev: Any) -> str:
            machine.grown = True
            seen.append(ev.title)
            return "allow"

        # a click that is asked about (one more look after the yes), with the screen watched while it settles
        script = Script([call("click", element="e2", note="tidy"), TO_GROCERIES, call("wait", seconds=0, note="read"),
                         call("fail", reason="enough")])
        backend, _ = make(script, machine, settings={"settle_s": 0.05, "settle_floor_s": 0.005, "settle_watch": True})
        backend.trace = []
        _, events = await turn(backend, text="Export the groceries as list.pdf.", answer=grow)
        await backend.close()
        self.assertEqual((seen, events[-1].error), (['Click "Delete" in the window "Todo"'], "enough"))
        self.assertGreater(backend.trace[0]["looks"], 2)             # the step's look, the one after the yes, settling
        self.assertNotIn("[new]", script.text_of(0))
        self.assertIn('w3 window "Ideas" [new]', script.text_of(1))  # new since the model's last decision ...
        self.assertNotIn("[new]", script.text_of(2))                 # ... and said once
        # the look moved while the screen settled: the model is told at its next decision, and once
        self.assertGreater(backend.trace[1]["settle_looks"], 0)
        self.assertNotIn("has changed", script.text_of(1))
        self.assertIn('The window shown has changed: it was the window "Todo", it is now the window "Groceries".',
                      script.text_of(2))
        self.assertNotIn("has changed", script.text_of(3))
        self.assertEqual([step.get("window_changed", False) for step in backend.trace], [False, False, True, False])

    def test_more_windows_and_menus_than_are_shown(self):
        many = tuple(Window(f"r{i}", f"Note {i}") for i in range(1, 26))
        obs = Observation("f1", b"", "image/png", 10, 10, window="r23", windows=many, more_windows=3,
                          menus=tuple(f"Menu {i}" for i in range(1, 36)))
        index = index_windows(obs)
        self.assertEqual((len(index), index["w20"].ref, index["w19"].ref), (20, "r23", "r19"))
        said = describe_frame(obs)
        self.assertIn("(8 more windows are not listed)", said)       # five beyond the bound, three the machine left out
        self.assertIn('w20 window "Note 23" [shown in the screenshot]', said)
        self.assertEqual((said.count('"Menu '), '"Menu 30"' in said, '"Menu 31"' in said), (30, True, False))

    async def test_a_frame_that_shows_a_window_it_does_not_list_ends_the_turn(self):
        class Lost(ReplayComputer):
            async def observe(self) -> Observation:
                return dataclasses.replace(await super().observe(), window="nowhere")

        script, _, events, _ = await walk([TO_GROCERIES], Lost(desk()))
        self.assertEqual((events[-1].type, script.bodies), ("turn_error", []))
        self.assertIn("a window that is not in its list of windows", events[-1].error)


class SwitchWindowTests(unittest.IsolatedAsyncioTestCase):
    """Looking at another window: one decision, no question, nothing done on the desktop."""

    async def test_the_functions_follow_the_machine_and_stay_the_same_for_a_run(self):
        self.assertEqual(offered(("click", "window")), ["click", "switch_window", "done", "fail"])
        self.assertEqual(offered(ALL_KINDS)[6:8], ["switch_window", "choose_menu"])
        script, machine, _, _ = await walk([TO_GROCERIES, EXPORT, call("fail", reason="enough")])
        self.assertEqual(list(machine.scenario.kinds), list(ALL_KINDS))
        every = [functions(body) for body in script.bodies]
        self.assertEqual(every[0][6:8], ["switch_window", "choose_menu"])
        self.assertTrue(all(names == every[0] for names in every))   # also on the dialog, which has no menu bar
        told = script.bodies[0]["messages"][0]["content"]
        self.assertTrue(all(body["messages"][0]["content"] == told for body in script.bodies))
        self.assertIn("`switch_window` looks at another listed window", told)
        self.assertIn("`choose_menu` chooses a command of the menu bar", told)
        only_windows = rules("norm1000", (*ACTION_KINDS, "window"))
        self.assertEqual(("switch_window" in only_windows, "choose_menu" in only_windows), (True, False))
        self.assertEqual(rules("pixel", ACTION_KINDS).count("window"), 0)

    async def test_the_functions_of_a_turn_are_those_the_machine_had_when_it_began(self):
        machine = ReplayComputer(desk())
        machine.executed = Shrinks(machine)
        script, _, _, _ = await walk([TO_GROCERIES, call("wait", seconds=0, note="read"),
                                      call("fail", reason="enough")], machine)
        self.assertEqual(machine.kinds, frozenset(ACTION_KINDS))     # the machine changed its mind meanwhile
        self.assertEqual([functions(body) for body in script.bodies], [functions(script.bodies[0])] * 3)
        self.assertIn("choose_menu", functions(script.bodies[2]))

    async def test_a_look_at_another_window_is_carried_out_without_a_question(self):
        script, machine, events, trace = await walk([TO_GROCERIES, call("fail", reason="enough")])
        self.assertNotIn("permission_request", types(events))
        self.assertEqual(machine.executed, [{"kind": "window", "window": "groceries", "target": None,
                                             "from": "todo", "to": "groceries"}])
        self.assertIn('1. look at the window "Groceries" (the groceries) -> ok', script.text_of(1))
        self.assertEqual({k: trace[0][k] for k in ("kind", "to", "risk", "result", "window", "window_kind", "windows")},
                         {"kind": "window", "to": "Groceries", "risk": NAVIGATE, "result": "ok", "window": "todo",
                          "window_kind": "window", "windows": 2})
        self.assertNotIn("window_changed", trace[0])
        self.assertEqual((trace[1]["window"], trace[1]["window_changed"]), ("groceries", True))

    async def test_what_tells_two_actions_apart_takes_the_window_in(self):
        todo, twin = await frame_of("todo"), await frame_of("twin")
        click = Action("click", element=todo.elements[1].ref)
        other = Action("click", element=twin.elements[1].ref)
        self.assertNotEqual(_key(click, todo.elements[1], None, todo.window),
                            _key(other, twin.elements[1], None, twin.window))
        self.assertEqual(_key(click, todo.elements[1]), _key(other, twin.elements[1]))       # one screen: as before
        look = Action("window", window="groceries")
        self.assertEqual(_key(look, None, None, "todo"), _key(Action("window", window="groceries"), None, None, "todo"))
        self.assertNotEqual(_key(look, None, None, "todo"), _key(Action("window", window="todo2"), None, None, "todo"))
        self.assertEqual(classify(look, todo.elements, "normal", ALL_KINDS).cls, NAVIGATE)
        self.assertEqual(classify(look, todo.elements, "normal", ACTION_KINDS).cls, REJECTED)   # not that machine's
        for action in (look, Action("menu", path=("File", "Close"))):
            self.assertFalse(runner_module._by_point(action))

    async def test_back_and_forth_between_two_windows_is_one_step_tried_again(self):
        script, machine, events, trace = await walk([TO_GROCERIES, TO_TODO, TO_GROCERIES, TO_TODO, TO_GROCERIES])
        self.assertEqual((events[-1].type, trace[-1]["result"]), ("turn_error", "stuck"))
        self.assertIn("stuck: a look between the same two windows was asked for 5 times", events[-1].error)
        self.assertEqual(len(machine.executed), 4)                   # the fifth was not carried out
        hint = "(the look has gone back and forth between the same two windows and nothing was done in between"
        self.assertNotIn(hint, script.text_of(2))                    # there and back, to read something: fine
        self.assertIn(hint, script.text_of(3))                       # the third time in a row, the model is told
        self.assertNotIn("the screen has not changed", script.text_of(4))
        # with something done in between it is never the same step
        script, _, events, _ = await walk([TO_GROCERIES, TO_TODO, call("click", element="e2", note="tidy"),
                                           TO_GROCERIES, TO_TODO, call("click", element="e2", note="tidy"),
                                           TO_GROCERIES, TO_TODO, call("fail", reason="enough")])
        self.assertEqual(events[-1].error, "enough")
        self.assertNotIn(hint, script.text_of(8))
        # a wait in between does nothing in a window: the looks still count
        script, _, _, _ = await walk([TO_GROCERIES, call("wait", seconds=0, note="read"), TO_TODO,
                                      call("wait", seconds=0, note="read"), TO_GROCERIES,
                                      call("fail", reason="enough")])
        self.assertIn(hint, script.text_of(5))

    async def test_a_look_that_was_not_carried_out_is_no_swing(self):
        machine = ReplayComputer(desk())
        machine.inject(NOT_FOUND, 2)
        script, machine, events, trace = await walk([TO_GROCERIES, TO_GROCERIES, TO_GROCERIES,
                                                     call("fail", reason="enough")], machine)
        self.assertEqual([step["result"] for step in trace[:3]], [NOT_FOUND, NOT_FOUND, "ok"])
        told = script.text_of(3)
        self.assertNotIn("back and forth", told)                     # one look was carried out, not three
        self.assertNotIn("the screen has not changed", told)         # and it did change what is shown
        # the same look refused again and again is the same step on the same screen, like every action
        machine = ReplayComputer(desk())
        machine.inject(NOT_FOUND, 9)
        script, machine, events, trace = await walk([TO_GROCERIES] * 5, machine, action_errors=9)
        self.assertIn("stuck: the same step was tried 5 times and the screen did not change", events[-1].error)
        self.assertIn("the screen has not changed after this step", script.text_of(3))

    async def test_a_window_that_has_closed_is_not_found_and_the_run_goes_on(self):
        machine = ReplayComputer(desk())
        machine.inject(NOT_FOUND)
        script, machine, events, trace = await walk([TO_GROCERIES, call("fail", reason="enough")], machine)
        self.assertEqual((trace[0]["result"], events[-1].error, machine.executed), (NOT_FOUND, "enough", []))
        await machine.observe()
        gone = await machine.act([Action("window", window="closed")], machine._frame.frame_id)
        self.assertEqual((gone[0].ok, gone[0].code, gone[0].message),
                         (False, NOT_FOUND, "that window is no longer open"))

    async def test_what_is_no_look_at_another_window(self):
        todo = await frame_of("todo")
        index = index_elements(todo, 50)

        def parsed(expect: bool = False, **args: Any) -> Any:
            return parse_decision([call("switch_window", **args)], todo, index, "pixel", ALL_KINDS, expect)

        self.assertEqual(parsed(window="w2", note="go").action, Action("window", window="groceries"))
        self.assertEqual(parsed(window=" w2 ").note, 'look at the window "Groceries"')
        for wrong in ({"window": "w9"}, {"window": "w1"}, {}, {"window": 2}, {"window": "groceries"},
                      {"window": "w2", "risk": "commit"}, {"window": "w2", "progress": "half"},
                      {"window": "w2", "element": "e1"}):
            self.assertEqual(parsed(**wrong, note="go").kind, "invalid", wrong)
        self.assertEqual(parsed(True, window="w2", note="go", expect_done="Done.").kind, "invalid")
        self.assertIn("is the one the screenshot shows", parsed(window="w1").text)
        # a machine without windows has no such function, and one window has no other to look at
        plain = Observation("f1", b"", "image/png", 10, 10)
        self.assertIn("unknown tool", parse_decision([call("switch_window", window="w2")], plain, {}, "pixel",
                                                     ACTION_KINDS).text)
        alone = dataclasses.replace(todo, windows=todo.windows[:1])
        self.assertIn("lists no other window", parse_decision([call("switch_window", window="w2")], alone, index,
                                                               "pixel", ALL_KINDS).text)


class MenuTests(unittest.IsolatedAsyncioTestCase):
    """A command of the menu bar: chosen by its path, asked about every time."""

    def test_the_gate_asks_about_every_menu_command_and_never_uses_the_clipboard(self):
        def verdict(*path: str, declared: str = "normal") -> str:
            return classify(Action("menu", path=path), (), declared, ALL_KINDS).cls

        for path in (("File", "Export as PDF…"), ("File", "Open..."), ("View", "Show Sidebar"), ("File", "Duplicate"),
                     ("Help", "Send Feedback…"), ("Window", "Bring All to Front"), ("Go", "Back"), ("File", "Quit")):
            self.assertEqual((verdict(*path), verdict(*path, declared="commit")), (COMMIT, COMMIT), path)
        for path in (("Apple", "Restart…"), (" apple ", "About This Mac"), ("\uf8ff", "Sleep")):
            self.assertEqual(verdict(*path), REJECTED, path)
        sleep = Action("menu", path=("Apple", "Sleep"))
        self.assertIn("whole computer", classify(sleep, (), "normal", ALL_KINDS).reason)
        for path in (("Edit", "Paste"), ("Edit", "Paste and Match Style"), ("Edit", "Copy"), ("Edit", "Cut"),
                     ("Edit", "Copy Link"), ("编辑", "粘贴"), ("編輯", "拷貝"), ("編集", "ペースト"),
                     ("Share", "Copy", "As Text")):
            self.assertEqual(verdict(*path), REJECTED, path)
        for path in (("File", "Copyright Notice"), ("Edit", "Shortcuts…"), ("Format", "Uppercut"),
                     ("ヘルプ", "キーボードショートカット…"), ("ファイル", "ショートカットを作成"), ("ヘルプ", "コピーライト")):
            self.assertEqual(verdict(*path), COMMIT, path)           # (a word that only holds "copy" or "cut")
        for label in ("リンクをコピー", "コピーする", "カット", "コピー・ペースト", "URLコピー", "ｶｯﾄ", "ペースト…"):
            self.assertEqual(verdict("編集", label), REJECTED, label)  # (a katakana word ends where katakana ends)
        self.assertEqual(verdict("文件", "复制品"), REJECTED)          # (Chinese shows no end of a word: turned away)
        for label in ("Pa\u200bste", "Co\u2060py", "Save a Copy…"):   # a mark without a width hides nothing; the
            self.assertEqual(verdict("Edit", label), REJECTED, label)  # word alone decides, whatever the command
        # a title is found without regard to case, so a label is read that way too; width and form make no
        # difference; the words of three more languages
        for label in ("pAsTe", "PASTE", "CoPy", "cuT", "PasteAndMatchStyle", "paste_special", "Ｐａｓｔｅ", "ｺﾋﾟｰ",
                      "コピー", "貼り付け", "切り取り", "粘貼", "붙여넣기"):
            self.assertEqual(verdict("Edit", label), REJECTED, label)
        for apple in ("Ａｐｐｌｅ", "APPLE", " Apple "):
            self.assertEqual(verdict(apple, "Sleep"), REJECTED, apple)
        self.assertEqual(classify(Action("menu", path=("File", "Close")), (), "normal", ACTION_KINDS).cls, REJECTED)
        self.assertEqual(classify(Action("menu"), (), "normal", ALL_KINDS).cls, REJECTED)       # no path at all

    def test_a_row_of_an_open_menu_is_judged_like_a_menu_command(self):
        rows = (Element("m1", "AXMenuItem", "Paste", Rect(0, 0, 90, 20)),
                Element("m2", "menu item", "Dark", Rect(0, 20, 90, 20)),
                Element("m3", "AXMenuBarItem", "File", Rect(0, 40, 90, 20)),
                Element("m4", "menuitemcheckbox", "复制链接", Rect(0, 60, 90, 20)),
                Element("b1", "AXButton", "Copy", Rect(0, 80, 90, 20)),
                Element("b2", "AXPopUpButton", "Appearance menu items", Rect(0, 100, 90, 20)))
        by_ref = [classify(Action("click", element=el.ref), rows).cls for el in rows]
        self.assertEqual(by_ref, [REJECTED, COMMIT, COMMIT, REJECTED, NAVIGATE, NAVIGATE])
        by_point = [classify(Action("click", point=el.rect.center), rows).cls for el in rows]
        self.assertEqual(by_point, by_ref)
        self.assertEqual(classify(Action("click", element="m2"), rows).target.name, "Dark")
        # however the role is written, and whatever stands in brackets after it; a role that only begins alike is
        # no row of a menu
        for role, cls in (("axmenuitem", REJECTED), ("AXMENUITEM", REJECTED), ("menuitem", REJECTED),
                          ("menu item (menu item)", REJECTED), ("AXMenuItem (AXCellItem)", REJECTED),
                          ("menuitemradio", REJECTED), ("MenuItemsView", NAVIGATE), ("menu", NAVIGATE),
                          ("AXMenuButton", NAVIGATE)):
            row = (Element("m", role, "pAsTe", Rect(0, 0, 90, 20)),)
            self.assertEqual(classify(Action("click", element="m"), row).cls, cls, role)
        # the label of a row may be an element of its own inside it
        inside = (Element("row", "AXMenuItem", "", Rect(0, 0, 200, 20)),
                  Element("text", "AXStaticText", "Paste", Rect(10, 2, 60, 16)),
                  Element("other", "AXMenuItem", "", Rect(0, 20, 200, 20)),
                  Element("plain", "AXStaticText", "Dark", Rect(10, 22, 60, 16)))
        self.assertEqual([classify(Action("click", element=ref), inside).cls for ref in ("text", "row", "plain")],
                         [REJECTED, REJECTED, COMMIT])
        self.assertEqual(classify(Action("click", point=(30.0, 10.0)), inside).cls, REJECTED)
        self.assertEqual(classify(Action("click", element="text"), inside[1:2]).cls, NAVIGATE)   # no menu around it

    def test_no_commit_word_and_no_key_was_added(self):
        for name in ("Save", "Close", "Export", "Sign in", "Start at login", "Print", "Discard", "Rename"):
            button = (Element("b", "button", name, Rect(0, 0, 90, 20)),)
            self.assertEqual(classify(Action("click", element="b"), button).cls, NAVIGATE, name)
        table = sorted((key, sorted(held), cls) for (key, held), cls in keys_module._TABLE.items())
        self.assertEqual((len(table), digest(table)), (44, "b120e247cf43b104"))

    async def test_a_menu_command_is_asked_about_and_nothing_is_sent_without_a_yes(self):
        asked: list[str] = []

        def answer(word: str) -> Any:
            return lambda ev: asked.append(ev.title) or word

        script, machine, events, trace = await walk([TO_GROCERIES, EXPORT], answer=answer("deny"))
        self.assertEqual(asked, ['Choose File > Export as PDF… from the menu bar of "Notes"'])
        self.assertEqual((events[-1].type, [done["kind"] for done in machine.executed]), ("turn_error", ["window"]))
        self.assertIn("the user did not allow", events[-1].error)
        self.assertEqual((trace[-1]["kind"], trace[-1]["risk"], trace[-1]["result"]), ("menu", COMMIT, "not_approved"))
        script, machine, events, trace = await walk([TO_GROCERIES, EXPORT, call("fail", reason="enough")],
                                                    answer=answer("allow"))
        self.assertEqual(machine.executed[-1], {"kind": "menu", "path": ["File", "Export as PDF…"], "target": None,
                                                "from": "groceries", "to": "export"})
        self.assertIn('2. choose "File > Export as PDF…" from the menu bar (export it) -> ok', script.text_of(2))
        self.assertEqual((trace[1]["path"], trace[1]["target"], trace[1]["looks"]),
                         (["File", "Export as PDF…"], None, 2))

    async def test_the_fixture_of_this_module_is_solved_and_not_without_a_yes(self):
        script, machine, events, trace = await walk([*DESK_WALK, DONE])
        self.assertEqual((events[-1].type, machine.goal_reached, machine.visited),
                         ("turn_complete", True, ["todo", "groceries", "export", "named", "exported"]))
        self.assertEqual([step["kind"] for step in trace], ["window", "menu", "type", "click", "done"])
        self.assertEqual([step.get("window") for step in trace], ["todo", "groceries", "export", "export", "groceries"])
        self.assertEqual([step.get("window_changed", False) for step in trace], [False, True, True, False, True])
        self.assertEqual(trace[2]["window_kind"], "dialog")
        _, machine, events, _ = await walk([*DESK_WALK, DONE], answer="deny")
        self.assertEqual((events[-1].type, machine.goal_reached), ("turn_error", False))

    async def test_a_label_that_is_not_there_is_answered_with_what_is_there(self):
        wrong = call("choose_menu", path=["File", "Exprt"], note="export it")
        script, machine, events, trace = await walk([wrong, call("fail", reason="enough")])
        self.assertEqual((trace[0]["result"], machine.executed), (NOT_FOUND, []))
        self.assertIn('"Exprt" is not under "File". There: "New Note", "Export as PDF…", "Close")', script.text_of(1))
        self.assertEqual(trace[0]["effect"],
                         '"Exprt" is not under "File". There: "New Note", "Export as PDF…", "Close"')
        # what is said is bounded: twenty titles, none that is long, quoted or not printable, and 800 characters
        said = not_there("X", ("File", "Open Recent"), ['say "hi"', "a\u0007b", "long " * 13, " "]
                         + [f"Report {i}" for i in range(30)])
        self.assertEqual((said.count('"Report '), '"Report 19"' in said, '"Report 20"' in said), (20, True, False))
        self.assertTrue(said.startswith('"X" is not under "File > Open Recent". There: "Report 0", '))
        self.assertFalse(any(left_out in said for left_out in ("hi", "\u0007", "long long")))
        self.assertTrue(said.endswith('"Report 19" and 13 more'))    # the ten past the twentieth, and three unfit
        # a title the sentence has no room for is left out whole, and the number says so; so is what a machine
        # knows of without its title
        long = not_there("X", ("File", "Open Recent"), [f"Quarterly report {n:02} for the northern region, as sent"
                                                        for n in range(20)])
        self.assertEqual((long.count('"Quarterly'), long.endswith('as sent" and 8 more'), len(long) <= 760),
                         (12, True, True))
        self.assertEqual(not_there("X", ("File",), ["a", "b"], 12), '"X" is not under "File". There: "a", "b" and 12 more')
        self.assertEqual(not_there("X", ("File",), ["a"], -3), '"X" is not under "File". There: "a"')
        deep = not_there("y" * 80, ["m" * 80] * 7, ["t" * 60, "b"])  # no room for the first: what was asked, no more
        self.assertEqual((deep.endswith('"'), "There" in deep, len(deep) < 760), (True, False, True))

        class Wordy(ReplayComputer):
            def _beyond(self, action: Action) -> ActionResult:
                return ActionResult(False, NOT_FOUND, not_there("X", ("File",), ["t" * 60 for _ in range(20)]) * 3)

        for step, most in ((call("choose_menu", path=["File", "X"], note="n"), 800), (TO_GROCERIES, 200)):
            _, _, _, trace = await walk([step, call("fail", reason="enough")], Wordy(desk()))
            self.assertEqual(len(trace[0]["effect"]), most, step)    # a menu's answer may be longer than another's
        self.assertEqual(not_there("X", (), ()), '"X" is not in the menu bar')
        self.assertLessEqual(len(_plain(not_there("X", ("File",), ["t" * 60] * 20), [], runner_module.MENU_CHARS)), 800)
        typed = [_Typed.of("hunter2 is my password")]
        self.assertNotIn("hunter2", _plain(not_there("X", ("File",), ["hunter2 is my password"]), typed,
                                           runner_module.MENU_CHARS))

    async def test_what_was_typed_is_kept_out_of_a_menu_path_but_not_out_of_the_question(self):
        asked: list[str] = []
        steps = [call("type_text", element="e1", text="mydraft4342", note="write"),
                 call("choose_menu", path=["File", "Open mydraft4342 " + "x" * 40], note="open it"),
                 call("fail", reason="enough")]
        script, machine, events, trace = await walk(steps, answer=lambda ev: asked.append(ev.title) or "allow")
        self.assertEqual((trace[1]["kind"], trace[1]["result"]), ("menu", NOT_FOUND))
        self.assertEqual(asked[1:], [f'Choose File > Open mydraft4342 {"x" * 40} from the menu bar of "Notes"'])
        self.assertEqual(trace[1]["path"], ["File", "Open [text] " + "x" * 40])     # whole, up to 80 characters
        self.assertNotIn("mydraft4342", json.dumps(trace))
        self.assertIn('choose "File > Open [text] ', script.text_of(2))
        self.assertNotIn("mydraft4342", script.text_of(2))
        self.assertFalse(any("mydraft4342" in str(getattr(ev, "text", "")) for ev in events))

    async def test_a_path_is_told_apart_as_titles_are_compared(self):
        self.assertEqual(path_key(["File", "Export as PDF..."]), path_key([" file ", "export as pdf…"]))
        self.assertNotEqual(path_key(["File", "Export"]), path_key(["File", "Export As"]))
        one, other = Action("menu", path=("File", "Export as PDF…")), Action("menu", path=("file", "export as PDF..."))
        self.assertEqual(_key(one, None, None, "a"), _key(other, None, None, "a"))
        self.assertNotEqual(_key(one, None, None, "a"), _key(Action("menu", path=("File", "Close")), None, None, "a"))
        self.assertEqual((pick_title(BAR, "file"), pick_title(BAR, " File "), pick_title(BAR, "Fil")), (1, 1, None))
        # exactly first; more than one that fits is no answer, whichever comes first in the list
        self.assertEqual((pick_title(["Open…", "open..."], "Open..."), pick_title(["Open…", "Open..."], "Open..."),
                          pick_title(["File", "file"], "FILE"), pick_title(["File", "file"], "file")),
                         (0, None, None, 1))

    async def test_what_is_no_menu_command(self):
        groceries, dialog = await frame_of("groceries"), await frame_of("export")

        def parsed(obs: Observation = groceries, expect: bool = False, **args: Any) -> Any:
            return parse_decision([call("choose_menu", **args)], obs, index_elements(obs, 50), "pixel", ALL_KINDS,
                                  expect)

        fine = parsed(path=["file", " Export as PDF… "], note="export")
        self.assertEqual(fine.action, Action("menu", path=("File", "Export as PDF…")))   # the bar's own title
        self.assertEqual(parsed(expect=True, path=["File", "Close"], note="n", expect_done="Closed.").expect,
                         "Closed.")
        self.assertEqual(parsed(path=["File", "Close"], note="n", expect_done="Closed.").kind, "invalid")
        self.assertEqual(parsed(path=["File", "Close"]).note, 'choose "File > Close" from the menu bar')
        for wrong in ("File", ["File"], ["File"] * 9, ["File", ""], ["File", "  "], ["File", "x" * 81],
                      ["File", "two\nlines"], ["File", 7], ["Fil", "Close"], None):
            self.assertEqual(parsed(path=wrong, note="n").kind, "invalid", wrong)
        self.assertEqual(parsed(path=["File", "Close"], note="n", risk="normal").kind, "invalid")
        self.assertEqual(parsed(path=["File", "Close"], note="n", element="e1").kind, "invalid")
        self.assertIn('it has: "Notes", "File"', parsed(path=["Fil", "Close"]).text)
        for broken in (["File", "\nOpen\r"], ["File", "Open\n"], ["File\t", "Open"], ["File", "Open\u2028"],
                       ["File", "\u200b"], ["File", " \u200b\u2060 "]):           # ... or one nobody can see
            self.assertEqual(parsed(path=broken, note="n").kind, "invalid", broken)
        self.assertEqual(parsed(path=["File", "\uf8ff Logo"], note="n").action.path, ("File", "\uf8ff Logo"))
        self.assertEqual(parsed(path=["File", "  Open  "], note="n").action.path, ("File", "Open"))
        # one title of the whole bar, and one of the thirty that are shown
        wide = tuple(f"Menu {i}" for i in range(30))
        far = dataclasses.replace(groceries, menus=(*wide, "File"))
        self.assertEqual(parsed(far, path=["Menu 29", "x"]).action.path, ("Menu 29", "x"))
        self.assertEqual(parsed(far, path=["File", "Close"]).kind, "invalid")             # there, and not shown
        again = dataclasses.replace(groceries, menus=("File", *wide, "File"))
        self.assertEqual(parsed(again, path=["File", "Close"]).kind, "invalid")           # there twice
        twice = dataclasses.replace(groceries, menus=("File", "file"))
        self.assertEqual(parsed(twice, path=["FILE", "Close"]).kind, "invalid")
        self.assertIn("this window has no menu bar: look at a window that has one",
                      parsed(dialog, path=["File", "Close"]).text)
        self.assertIn("unknown tool", parse_decision([call("choose_menu", path=["File", "Close"])], groceries, {},
                                                     "pixel", ACTION_KINDS).text)


class WindowApprovalTests(unittest.IsolatedAsyncioTestCase):
    """An approval holds for one action in one window."""

    async def test_nothing_is_the_same_in_another_window_that_looks_the_same(self):
        todo, again, twin = await frame_of("todo"), await frame_of("todo"), await frame_of("twin")
        self.assertEqual((twin.title, twin.width, twin.height, [e.name for e in twin.elements], twin.image == b""),
                         (todo.title, todo.width, todo.height, [e.name for e in todo.elements], False))
        click = Action("click", element=todo.elements[1].ref)
        self.assertEqual(_same_target(click, todo, again), Action("click", element=again.elements[1].ref))
        self.assertTrue(_same_screen(dataclasses.replace(todo, image=b"x"), dataclasses.replace(again, image=b"x")))
        for action in (click, Action("key", key="return"), Action("click", point=(50.0, 150.0)),
                       Action("drag", element=todo.elements[0].ref, to_element=todo.elements[1].ref),
                       Action("menu", path=("File", "Close"))):
            self.assertIsNone(_same_target(action, todo, dataclasses.replace(twin, image=todo.image)), action.kind)
        self.assertFalse(_same_screen(todo, dataclasses.replace(twin, image=todo.image)))

    async def test_a_dialog_that_takes_the_look_voids_what_was_approved(self):
        groceries, dialog = await frame_of("groceries"), await frame_of("export")
        ref = groceries.elements[0].ref
        for action in (Action("click", element=ref), Action("key", key="return"), Action("scroll", element=ref,
                       direction="down", amount=3), Action("drag", element=ref, to_point=(60.0, 60.0)),
                       Action("menu", path=("File", "Close")), Action("window", window="todo")):
            verdict = classify(action, groceries.elements, "commit", ALL_KINDS)
            self.assertIsNone(_reaim(action, groceries, dialog, "commit", verdict, ALL_KINDS), action.kind)

    async def test_when_a_look_at_a_window_and_a_menu_command_are_still_the_same(self):
        todo, again = await frame_of("todo"), await frame_of("todo")
        look, menu = Action("window", window="groceries"), Action("menu", path=("File", "Close"))
        self.assertEqual((_same_target(look, todo, again), _same_target(menu, todo, again)), (look, menu))
        renamed = dataclasses.replace(again, windows=(again.windows[0], Window("groceries", "Shopping")))
        gone = dataclasses.replace(again, windows=again.windows[:1])
        self.assertEqual((_same_target(look, todo, renamed), _same_target(look, todo, gone)), (None, None))
        self.assertEqual(_same_target(menu, todo, renamed), menu)    # the list of windows is not the menu's business
        self.assertIsNone(_same_target(menu, todo, dataclasses.replace(again, menus=(*BAR, "Debug"))))
        self.assertIsNone(_same_target(look, todo, await frame_of("twin")))      # asked from another window
        self.assertIsNone(_same_target(look, todo, dataclasses.replace(again, app="Mail")))   # ... or another app

    async def test_two_windows_that_look_alike_are_not_one_screen_that_has_settled(self):
        scenario = desk()
        for state, window in (("after", "one"), ("again", "two")):       # alike in everything, and two windows
            scenario["states"][state] = {
                **SCREEN, "app": "Notes", "title": "Done", "window": window,
                "windows": [{"id": window, "title": "Done"}],
                "elements": [{"id": "ok", "role": "text", "name": "Deleted", "rect": [40, 80, 300, 30]}]}
        scenario["states"]["todo"]["on"] = [{"action": "click", "target": "delete", "goto": "after"}]

        class Flips(ReplayComputer):
            flips = True

            async def observe(self) -> Observation:
                if self.flips and self.state in ("after", "again"):      # every look is of the other one
                    self.goto("again" if self.state == "after" else "after")
                return await super().observe()

        for flips, settled in ((True, False), (False, True)):
            machine = Flips(scenario)
            machine.flips = flips
            script = Script([call("click", element="e2", note="tidy"), call("fail", reason="enough")])
            backend, _ = make(script, machine, settings={"settle_s": 0.05, "settle_floor_s": 0.005,
                                                         "settle_watch": True})
            backend.trace = []
            await turn(backend, text="Tidy up.", answer="allow")
            await backend.close()
            step = backend.trace[0]
            self.assertEqual((step["result"], step["settled"], step["settle_looks"] >= 2), ("ok", settled, True), flips)

    async def test_an_approved_click_is_not_carried_out_in_a_twin_of_its_window(self):
        machine = ReplayComputer(desk())
        asked: list[str] = []

        def behind_its_back(ev: Any) -> str:
            asked.append(ev.title)
            machine.goto("twin")
            return "allow"

        delete = call("click", element="e2", note="tidy")
        script, _, events, trace = await walk([delete, call("fail", reason="enough")], machine, behind_its_back)
        self.assertEqual(asked, ['Click "Delete" in the window "Todo"'])
        self.assertEqual((trace[0]["result"], machine.executed), ("approval_stale", []))
        self.assertIn("(approved, but the screen changed before it was done, so nothing was done", script.text_of(1))
        # in the window it was asked about, it is carried out
        _, machine, _, trace = await walk([delete, call("fail", reason="enough")])
        self.assertEqual((trace[0]["result"], len(machine.executed)), ("ok", 1))

    async def test_a_second_try_after_a_stale_frame_does_not_cross_into_another_window(self):
        class MovesOn(ReplayComputer):
            tried = 0

            async def act(self, actions: list[Action], frame_id: str) -> list[ActionResult]:
                self.tried += 1
                if self.tried == 1:
                    self.goto("twin")
                return await super().act(actions, frame_id)

        delete = call("click", element="e2", note="tidy")
        for step in (call("click", element="e1", note="read"), delete):       # (both are asked about first)
            machine = MovesOn(desk())
            script, _, events, trace = await walk([step, call("fail", reason="enough")], machine)
            self.assertEqual((trace[0]["result"], machine.tried, machine.executed), (STALE_FRAME, 1, []), step)
            self.assertIn("permission_request", types(events))
        # the screen the second try meets is the same window: it is carried out there, on the one yes
        machine = ReplayComputer(desk())
        machine.inject(STALE_FRAME, 1)
        _, _, events, trace = await walk([delete, call("fail", reason="enough")], machine)
        self.assertEqual((trace[0]["result"], len(machine.executed)), ("ok", 1))
        self.assertEqual(types(events).count("permission_request"), 1)

    async def test_a_window_that_was_gone_and_is_there_again_is_another_window(self):
        machine = ReplayComputer(desk())
        first = await machine.observe()
        machine.goto("twin")
        between = await machine.observe()                            # "todo" is seen to be gone ...
        machine.goto("todo")
        back = await machine.observe()                               # ... and an id is handed out again
        self.assertEqual(([w.ref for w in first.windows], first.window), (["todo", "groceries"], "todo"))
        self.assertEqual(([w.ref for w in between.windows], between.window), (["todo2", "groceries"], "todo2"))
        self.assertEqual(([w.ref for w in back.windows], back.window), (["todo#2", "groceries"], "todo#2"))
        self.assertIsNone(_same_target(Action("click", element=first.elements[1].ref), first, back))
        self.assertTrue((await machine.act([Action("window", window="groceries")], back.frame_id))[0].ok)
        self.assertEqual(machine.executed[-1]["window"], "groceries")
        # not seen to be gone: the same window, the same ref
        machine = ReplayComputer(desk())
        first = await machine.observe()
        machine.goto("twin")
        machine.goto("todo")
        self.assertEqual((await machine.observe()).window, "todo")

        # an approval does not pass from the window that went to the one that came with its id, whoever decided
        async def comes_back(ev: Any) -> str:
            machine.goto("twin")
            await machine.observe()
            machine.goto("todo")
            return "allow"

        delete = call("click", element="e2", note="tidy")
        for fast in (False, True):
            machine = ReplayComputer(desk())
            script = TwoModels([delete], [dict(delete)], [YES]) if fast else Script([delete], [YES])
            backend, _ = make(script, machine, **({"fast_model": FAST} if fast else {}))
            backend.trace = []
            _, events = await turn(backend, text="Tidy up.", answer=comes_back)
            await backend.close()
            self.assertEqual((backend.trace[0]["result"], machine.executed), ("approval_stale", []), fast)
            self.assertEqual(backend.trace[0].get("escalated"), "commit" if fast else None)

    async def test_the_walk_with_every_switch_on(self):
        saves = call("click", element="e2", note="save", expect_done="The groceries are exported as list.pdf.")
        script = TwoModels([TO_GROCERIES, EXPORT, NAME_IT, saves], [EXPORT], [YES])
        machine = ReplayComputer(desk(), pause_in_look=True)
        backend, _ = make(script, machine, fast_model=FAST, profile=Profile(cache_prefix=True),
                          settings={"settle_s": 0.2, "settle_floor_s": 0.005, "settle_watch": True,
                                    "expect_done": True})
        backend.trace = []
        asked: list[str] = []
        _, events = await turn(backend, text="Export the groceries as list.pdf.",
                               answer=lambda ev: asked.append(ev.title) or "allow")
        await backend.close()
        self.assertEqual((events[-1].type, machine.goal_reached), ("turn_complete", True))
        self.assertEqual(asked, ['Choose File > Export as PDF… from the menu bar of "Notes"'])
        self.assertEqual(script.asked, [("fast", "decide"), ("fast", "decide"), ("main", "decide"),
                                        ("fast", "decide"), ("fast", "decide"), ("main", "check")])
        self.assertEqual([(step["kind"], step.get("escalated"), step.get("window")) for step in backend.trace],
                         [("window", None, "todo"), ("menu", "commit", "groceries"), ("type", None, "export"),
                          ("click", None, "export")])
        self.assertEqual(backend.trace[-1]["expected"], True)
        self.assertEqual([done["kind"] for done in machine.executed], ["window", "menu", "type", "click"])
        # the look that follows a switch is of another window: never "the screen did not react"
        self.assertTrue(all(step.get("escalated") != "stalled" for step in backend.trace))

    async def test_an_action_that_may_have_happened_is_not_sent_again_in_any_window(self):
        class Unsure(ReplayComputer):
            sent = 0

            async def act(self, actions: list[Action], frame_id: str) -> list[ActionResult]:
                self.sent += 1
                return [ActionResult(False, STALE_FRAME, "the driver did not answer", maybe=True)]

        for steps in ([TO_GROCERIES], [call("choose_menu", path=["File", "Close"], note="close")]):
            machine = Unsure(desk())
            _, _, events, trace = await walk([*steps, call("fail", reason="enough")], machine)
            self.assertEqual((machine.sent, trace[0]["result"]), (1, STALE_FRAME), steps)

    async def test_a_question_says_which_window_it_is_about_where_there_are_several(self):
        todo = await frame_of("todo")
        click = Action("click", element=todo.elements[1].ref)
        self.assertEqual(_asked(click, 'click "Delete"', todo), 'click "Delete" in the window "Todo"')
        alike = dataclasses.replace(todo, windows=(todo.windows[0], Window("x", "Todo"), Window("y", "")))
        self.assertEqual(_asked(click, 'click "Delete"', alike),
                         'click "Delete" in the window "Todo" (one of 2 with that title)')
        untitled = dataclasses.replace(alike, window="y")
        self.assertEqual(_asked(click, 'click "Delete"', untitled), 'click "Delete" in a window without a title')
        one = dataclasses.replace(todo, windows=todo.windows[:1])
        plain = Observation("f1", b"", "image/png", 10, 10, app="Notes", title="Todo")
        self.assertEqual((_asked(click, 'click "Delete"', one), _asked(click, 'click "Delete"', plain)),
                         ('click "Delete"', 'click "Delete"'))
        # one listed, and the machine says there are more: several windows all the same
        self.assertEqual(_asked(click, 'click "Delete"', dataclasses.replace(one, more_windows=2)),
                         'click "Delete" in the window "Todo"')
        self.assertEqual(runner_module._in_window(dataclasses.replace(todo, more_windows=3), None),
                         {"window": "todo", "window_kind": "window", "windows": 2, "windows_unlisted": 3})
        menu = Action("menu", path=("File", "Duplicate"))
        self.assertEqual((_asked(menu, "x", todo), _asked(menu, "x", dataclasses.replace(todo, app=None))),
                         ('choose File > Duplicate from the menu bar of "Notes"',
                          "choose File > Duplicate from the menu bar"))


class ReplayWindowTests(unittest.IsolatedAsyncioTestCase):
    """The scripted machine plays an app with windows and a menu bar."""

    def test_which_kinds_a_scenario_has_when_it_does_not_say(self):
        self.assertEqual(load_scenario(scenario()).kinds, ACTION_KINDS)
        self.assertEqual(load_scenario(desk()).kinds, ALL_KINDS)
        only_windows = desk()
        for state in only_windows["states"].values():
            state.pop("menus", None)
            state["on"] = [r for r in state.get("on", []) if r["action"] != "menu"]
        self.assertEqual(load_scenario(only_windows).kinds, (*ACTION_KINDS, "window"))
        one_window = {**scenario()}
        one_window["states"] = {name: {**state, "window": name, "menus": ["File"]}
                                for name, state in one_window["states"].items()}
        self.assertEqual(load_scenario(one_window).kinds, (*ACTION_KINDS, "menu"))   # no other window to look at
        few = desk()
        for state in few["states"].values():
            state["on"] = [r for r in state.get("on", []) if r["action"] in ("menu", "click")]
        self.assertEqual(load_scenario({**few, "kinds": ["menu", "click"]}).kinds, ("click", "menu"))
        for name in WALKS:                           # the fixtures that were there have neither
            self.assertFalse({"window", "menu"} & set(load_scenario(os.path.join(FIXTURES, name)).kinds), name)

    def test_what_a_scenario_may_not_say_about_windows_and_menus(self):
        def broken(change: Any) -> str:
            data = desk()
            change(data)
            with self.assertRaises(ValueError) as caught:
                load_scenario(data)
            return str(caught.exception)

        states = lambda data: data["states"]                         # noqa: E731
        self.assertIn("leads to unknown state 'nowhere'",
                      broken(lambda d: states(d)["todo"]["windows"][1].update(goto="nowhere")))
        self.assertIn("another title or kind than elsewhere",
                      broken(lambda d: states(d)["exported"]["windows"][0].update(title="To do")))
        self.assertIn("another title or kind than elsewhere",
                      broken(lambda d: states(d)["named"]["windows"][1].update(kind="dialog")))
        self.assertIn("is not one title of its 'menus'",
                      broken(lambda d: states(d)["groceries"]["on"][0].update(path=["Datei", "Export"])))
        self.assertIn("needs 'path'", broken(lambda d: states(d)["groceries"]["on"][0].update(path=["File"])))
        self.assertIn("a menu command has no target",
                      broken(lambda d: states(d)["groceries"]["on"][0].update(target="milk")))
        self.assertIn("belong to a state that names its 'window'", broken(lambda d: states(d)["todo"].pop("window")))
        self.assertIn("is not in its 'windows'", broken(lambda d: states(d)["todo"].update(
            windows=[{"id": "groceries", "title": "Groceries", "goto": "groceries"}])))
        self.assertIn("leads to unknown state None", broken(lambda d: states(d)["todo"].update(window="other")))
        self.assertIn("leads nowhere", broken(lambda d: states(d)["todo"]["windows"][0].update(goto="todo")))
        self.assertIn("an 'id' of its own", broken(lambda d: states(d)["todo"]["windows"].append({"id": "todo"})))
        self.assertIn("a 'kind' out of", broken(lambda d: states(d)["todo"]["windows"][1].update(kind="menu")))
        self.assertIn("another title or kind than its own", broken(lambda d: states(d)["export"].update(kind="menu")))
        self.assertIn("must be a list of titles", broken(lambda d: states(d)["todo"].update(menus="File")))
        self.assertIn("must be a list of titles", broken(lambda d: d["menu_items"].update(File=["New", 3])))
        self.assertIn("'menu_items' must be an object", broken(lambda d: d.update(menu_items=["File"])))
        self.assertIn("'path' belongs to a transition of kind 'menu'",
                      broken(lambda d: states(d)["todo"]["on"][0].update(path=["File", "Close"])))
        self.assertIn("'kinds' must be a list out of", broken(lambda d: d.update(kinds=["hover"])))
        self.assertIn("leads to state 'twin', which shows another window",
                      broken(lambda d: states(d)["todo"]["windows"][1].update(goto="twin")))
        self.assertIn("two of its menu transitions name the same path", broken(lambda d: states(d)["groceries"][
            "on"].append({"action": "menu", "path": ["file", "EXPORT AS PDF…"], "goto": "todo"})))
        self.assertIn("cannot hold '#'", broken(lambda d: states(d)["twin"].update(
            window="todo#2", windows=[{"id": "todo#2", "title": "Todo"}])))
        for wrong in ([], False, 0, "", None, {"File": None}, {"": ["Open"]}, {"File > ": ["Open"]}, {1: ["Open"]},
                      {b"File": ["Open"]}, {"File": "Open"}, {"File": ["x" * 81]}, {"File": ["two\nlines"]}):
            self.assertIn("'menu_items'", broken(lambda d, wrong=wrong: d.update(menu_items=wrong)), wrong)
        for wrong in (["x" * 81], ["File\n"], ["a\u0007b"], [7]):
            self.assertIn("'menus' must be a list of titles", broken(
                lambda d, wrong=wrong: states(d)["exported"].update(menus=wrong)), wrong)
        # a transition on a label that no answer can name would never fire
        for label in ("x" * 81, "Export\nas PDF", "\u200b", "a\u0007b"):
            self.assertIn("needs 'path'", broken(
                lambda d, label=label: states(d)["groceries"]["on"][0].update(path=["File", label])), label)
        self.assertIn("among the first 30", broken(lambda d: states(d)["groceries"].update(
            menus=[f"Menu {n}" for n in range(30)] + ["File"])))
        # what a menu holds is told apart as titles are compared: nothing twice
        self.assertIn("'menu_items' of 'file' holds 'close' twice",
                      broken(lambda d: d["menu_items"].update(File=["New Note", "Close", " close "])))
        self.assertIn("'menu_items' names the menu 'file' twice",
                      broken(lambda d: d["menu_items"].update(file=["Other"])))
        for key in ("File > \u200b", "x" * 81, "File > two\nlines", " > ".join(["File"] * 8)):
            self.assertIn("'menu_items' must be an object",
                          broken(lambda d, key=key: d["menu_items"].update({key: ["Other"]})), key[:20])
        load_scenario({**desk(), "menu_items": {" > ".join(["File"] * 7): ["Deep"]}})       # (a path ends below it)

    async def test_what_the_machine_does_with_a_menu_path_and_with_a_window(self):
        machine = ReplayComputer(desk())
        machine.goto("groceries")

        async def act(action: Action) -> ActionResult:
            obs = await machine.observe()
            return (await machine.act([action], obs.frame_id))[0]

        missing = await act(Action("menu", path=("File", "Exprt")))
        self.assertEqual((missing.code, missing.message),
                         (NOT_FOUND, '"Exprt" is not under "File". There: "New Note", "Export as PDF…", "Close"'))
        deeper = await act(Action("menu", path=("Window", "Zoom")))              # a menu the scenario says nothing of
        self.assertEqual((deeper.code, deeper.message), (NOT_FOUND, '"Zoom" is not under "Window"'))
        unknown = await act(Action("menu", path=("Datei", "Close")))
        self.assertEqual((unknown.code, unknown.message[:30]), (NOT_FOUND, '"Datei" is not in the menu bar'))
        obs = await machine.observe()
        self.assertTrue((await machine.act([Action("menu", path=("view", "show sidebar"))], obs.frame_id))[0].ok)
        self.assertEqual((machine.state, machine.executed[-1]["to"]), ("groceries", "groceries"))
        # there, and it changed nothing; the frame is used up all the same
        self.assertEqual((await machine.act([Action("click", element=obs.elements[0].ref)], obs.frame_id))[0].code,
                         STALE_FRAME)
        self.assertTrue((await act(Action("menu", path=("file", "export as pdf…")))).ok)
        self.assertEqual(machine.state, "export")
        self.assertEqual((await act(Action("window", window="nowhere"))).code, NOT_FOUND)
        self.assertTrue((await act(Action("window", window="todo"))).ok)
        self.assertEqual(machine.state, "todo")
        obs = await machine.observe()
        self.assertEqual((obs.window, [w.ref for w in obs.windows], obs.menus),
                         ("todo", ["todo", "groceries"], tuple(BAR)))
        plain = ReplayComputer(scenario())
        first = await plain.observe()
        self.assertEqual((first.window, first.windows, first.menus), (None, (), ()))
        self.assertEqual((await plain.act([Action("window", window="x")], first.frame_id))[0].code, UNSUPPORTED)



class NotesExportTests(unittest.IsolatedAsyncioTestCase):
    """The fixture with two windows, a menu bar and a dialog that is a window of its own."""

    EXPORT_IT = call("choose_menu", path=["File", "Export as PDF\u2026"], note="export it")
    REST = [call("type_text", element="e2", text="list.pdf", note="name it"),
            call("click", element="e5", note="save it"), call("done", summary="Exported the groceries as list.pdf.")]

    async def run_on_it(self, steps: list[Any],
                        answer: str = "allow") -> tuple[ReplayComputer, list[Any], list[Any], Script]:
        fixture = load_scenario(os.path.join(FIXTURES, "notes_export"))
        script, asked = Script(steps, [YES]), []
        backend, machine = make(script, ReplayComputer(fixture))
        backend.trace = []
        await turn(backend, text=fixture.task, answer=lambda ev: asked.append(ev.title) or answer)
        await backend.close()
        return machine, backend.trace, asked, script

    def test_what_the_fixture_is(self):
        fixture = load_scenario(os.path.join(FIXTURES, "notes_export"))
        self.assertEqual((fixture.kinds, fixture.start, fixture.goal_states),
                         ((*ACTION_KINDS, "window", "menu"), "todo", ("exported",)))      # no kinds are declared
        sizes = {name: (state.width, state.height, next(w.kind for w in state.windows if w.ref == state.window),
                        bool(state.menus)) for name, state in fixture.states.items()}
        self.assertEqual(sizes["groceries"], (1280, 800, "window", True))
        self.assertEqual(sizes["export"], (520, 300, "dialog", False))                    # a panel has no menu bar
        self.assertEqual(len(fixture.states), 8)

    async def test_it_is_solved_by_a_look_a_menu_command_and_the_dialog(self):
        machine, trace, asked, script = await self.run_on_it([TO_GROCERIES, self.EXPORT_IT, *self.REST])
        self.assertTrue(machine.goal_reached)
        self.assertEqual([(s["kind"], s["result"], s["window"], s["window_kind"]) for s in trace[:4]],
                         [("window", "ok", "todo", "window"), ("menu", "ok", "groceries", "window"),
                          ("type", "ok", "export", "dialog"), ("click", "ok", "export", "dialog")])
        self.assertEqual(asked[0], 'Choose File > Export as PDF\u2026 from the menu bar of "Notes"')
        self.assertIn('it is now the window "Export" (a dialog)', script.text_of(2))
        self.assertIn('it is now the window "Groceries"', script.text_of(4))              # the dialog is gone
        self.assertNotIn("Menu bar:", script.text_of(2))

    async def test_without_a_yes_nothing_is_exported(self):
        machine, trace, asked, _ = await self.run_on_it([TO_GROCERIES, self.EXPORT_IT], "deny")
        self.assertEqual((machine.goal_reached, machine.state, len(asked)), (False, "groceries", 1))
        self.assertEqual([(s["kind"], s["result"]) for s in trace], [("window", "ok"), ("menu", "not_approved")])

    async def test_the_same_command_from_the_other_window_exports_the_wrong_note(self):
        machine, trace, _, _ = await self.run_on_it([self.EXPORT_IT, *self.REST])
        self.assertEqual((machine.goal_reached, machine.state), (False, "exported_todo"))
        self.assertEqual([s["result"] for s in trace[:3]], ["ok", "ok", "ok"])            # every step worked


if __name__ == "__main__":
    unittest.main()
