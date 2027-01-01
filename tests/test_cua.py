"""CPU tests for the computer-use executor (``alicization.harness.cua``).

Everything runs on scripted screens (``ReplayComputer``) and a scripted model (an ``httpx.MockTransport`` that
answers from a queue): the machine, the action space, the model adapter, the risk gate, the step loop with its
confirmations, budgets and stops, the contract with ``AgentTaskHost``, and the development command.

Run without GPU or network:
    PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_cua.py' -v
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import io
import json
import os
import tempfile
import time
import unittest
from typing import Any

import httpx

from alicization.harness.agent_host import AgentTaskHost
from alicization.harness.backends import BackendRegistry
from alicization.harness.backends.types import BackendAdaptor, PermissionDetails, PermissionOption
from alicization.harness.cua import NAME, RunnerSettings
from alicization.harness.cua.__main__ import main as cli_main
from alicization.harness.cua.actions import index_elements, offered, parse_decision, tool_specs
from alicization.harness.cua.model import COORD_RULES, RULES, CuaModel, ModelError, Profile, rules
from alicization.harness.cua.replay import ReplayComputer, load_scenario
from alicization.harness.cua.risk import COMMIT, NAVIGATE, OBSERVE, REFUSED, REJECTED, classify
from alicization.harness.cua.runner import (CuaRunnerBackend, _asked, _key, _plain, _reaim, _same_target,
                                            _Typed)
from alicization.harness.cua.types import (ACTION_KINDS, BASE_KINDS, NOT_FOUND, STALE_FRAME, UNSUPPORTED, USER_BUSY,
                                           Action, ActionResult, Computer, ComputerError, ComputerStatus, Element,
                                           Observation, Rect, kinds_of)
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


if __name__ == "__main__":
    unittest.main()
