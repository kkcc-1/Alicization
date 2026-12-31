"""A backend's ``config_options`` (the agent's model, how hard it thinks) are set on every session and checked."""

import asyncio

import pytest

from alicization.harness.backends.acp import AcpBackend, BackendError, RpcError, option_values
from alicization.harness.backends.registry import BackendConfig, BackendRegistry
from alicization.harness.runtime import build_agent_host

OFFERED = [
    {"id": "model", "category": "model", "type": "select", "currentValue": "neon",
     "options": [{"value": "neon"}, {"name": "fast", "options": [{"value": "helium"}, {"value": "hydrogen"}]}]},
    {"id": "thought_level", "category": "thought_level", "type": "select", "currentValue": "high",
     "options": [{"value": "low"}, {"value": "medium"}, {"value": "high"}]},
    {"id": "mode", "category": "mode", "type": "select", "currentValue": "default", "options": [{"value": "default"}]},
]


class Agent:
    """What answers ``session/set_config_option``. ``keep``: option ids the agent leaves as they are."""

    def __init__(self, keep=(), fail=()):
        self.sent, self.now = [], {o["id"]: o["currentValue"] for o in OFFERED}
        self.keep, self.fail = set(keep), set(fail)

    async def request(self, method, params, timeout):
        self.sent.append((method, params["sessionId"], params["configId"], params["value"]))
        if params["configId"] in self.fail:
            raise RpcError(-32602, "no such value")
        if params["configId"] not in self.keep:
            self.now[params["configId"]] = params["value"]
        return {"configOptions": [{**o, "currentValue": self.now[o["id"]]} for o in OFFERED]}


def _backend(**options) -> AcpBackend:
    return AcpBackend("agy", ["/bin/true"], config_options=options)


def _apply(be, agent, offered=OFFERED):
    asyncio.run(be._apply_config_options(agent, "s1", {"sessionId": "s1", "configOptions": offered}))


def test_options_are_set_in_the_order_written_and_nothing_is_sent_without_them():
    assert option_values(OFFERED[0]) == ["neon", "helium", "hydrogen"]
    a = Agent()
    _apply(_backend(thought_level="medium", model="helium"), a)
    assert a.sent == [("session/set_config_option", "s1", "thought_level", "medium"),
                      ("session/set_config_option", "s1", "model", "helium")]
    b = Agent()
    _apply(_backend(), b)
    assert b.sent == []


@pytest.mark.parametrize("options, agent, says", [
    ({"speed": "fast"}, Agent(), "'speed' is not offered (offered: model, thought_level, mode)"),
    ({"model": "argon"}, Agent(), "'model' cannot be 'argon' (allowed: neon, helium, hydrogen)"),
    ({"mode": "default"}, Agent(), "session_mode"),
    ({"model": "helium"}, Agent(fail={"model"}), "could not set config option 'model' to 'helium'"),
    ({"model": "helium"}, Agent(keep={"model"}), "kept config option 'model' at 'neon', not 'helium'"),
])
def test_an_option_the_agent_does_not_take_fails_the_session(options, agent, says):
    with pytest.raises(BackendError) as e:
        _apply(_backend(**options), agent)
    assert says in str(e.value)
    assert all(m[2] != "mode" for m in agent.sent)                      # the approval mode is never set this way


def test_an_agent_that_reports_no_options_cannot_be_given_one():
    with pytest.raises(BackendError) as e:
        _apply(_backend(model="helium"), Agent(), offered=None)
    assert "offered: none" in str(e.value)


def test_the_config_is_checked_when_it_is_read():
    entry = {"name": "agy", "argv": ["/bin/true"], "config_options": {"model": "helium", "thought_level": "medium"}}
    c = BackendConfig.from_mapping(entry)
    assert list(c.config_options.items()) == [("model", "helium"), ("thought_level", "medium")]
    assert BackendConfig.from_mapping({"name": "agy", "argv": ["/bin/true"]}).config_options == {}
    assert BackendRegistry.from_config({"backends": [entry]}).get("agy").config_options == c.config_options
    for bad in (["model"], {"model": 3}, {"model": ""}, {3: "x"}, "helium"):
        with pytest.raises(ValueError):
            BackendConfig.from_mapping({**entry, "config_options": bad})


def test_a_deployment_sets_them_per_backend(tmp_path):
    reg = {"backends": [{"name": "agy", "argv": ["/bin/true"], "session_mode": "default",
                         "config_options": {"model": "neon", "thought_level": "high"}},
                        {"name": "claude", "argv": ["/bin/true"], "session_mode": "default"}]}

    def host(options):
        return build_agent_host({"enabled": True, "background_agents": {
            "enabled": True, "config": reg, "state_path": str(tmp_path / "s.sqlite3"), "config_options": options}})

    h, close = host({"agy": {"model": "helium"}})
    try:
        assert list(h.registry.get("agy").config_options.items()) == [("model", "helium"), ("thought_level", "high")]
        assert h.registry.get("claude").config_options == {}
    finally:
        r = close()
        if asyncio.iscoroutine(r):
            asyncio.run(r)
    for bad in ({"nobody": {"model": "x"}}, {"agy": {"model": 1}}, ["agy"]):
        with pytest.raises(ValueError):
            host(bad)
