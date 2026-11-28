"""The tcc_ros modules are thin wrappers; check them with stub rospy/rospkg."""

import os
import sys
import types

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def fake_ros(monkeypatch):
    params = {
        "speeds/default_linear_speed": 0.3,
        "models/llm_provider": "gemini",
        "models/llm_name": "",
        "models/llm_endpoint": "http://localhost:1234/{model}",
        "models/llm_timeout_seconds": 7,
    }
    rospy = types.ModuleType("rospy")
    rospy.get_param = lambda key, default=None: params.get(key, default)
    rospy.core = types.SimpleNamespace(is_initialized=lambda: False)
    for name in ("loginfo", "logwarn", "logerr"):
        setattr(rospy, name, lambda *a, **k: None)
    rospkg = types.ModuleType("rospkg")
    rospkg.RosPack = lambda: types.SimpleNamespace(get_path=lambda pkg: os.path.join(REPO, "tcc_ros"))
    monkeypatch.setitem(sys.modules, "rospy", rospy)
    monkeypatch.setitem(sys.modules, "rospkg", rospkg)
    monkeypatch.syspath_prepend(os.path.join(REPO, "tcc_ros", "src"))
    for mod in [m for m in sys.modules if m == "tcc_ros" or m.startswith("tcc_ros.")]:
        monkeypatch.delitem(sys.modules, mod)
    return params


def test_command_parser_wrapper(fake_ros):
    from tcc_ros.commands_parser import CommandParser

    p = CommandParser(action_executor=None)
    assert p.linear_speed == 0.3
    assert p.parse_actions("Action 1: Stop.") == [{"action": "STOP"}]


def test_llm_node_wrapper(fake_ros):
    from tcc_ironl.llm_provider import DEFAULT_MODELS
    from tcc_ros.llm_node import LLMInterface

    llm = LLMInterface(api_key="k", destinations={"Kitchen": "kitchen"})
    assert llm.LLM_PROVIDER == "gemini"
    assert llm.llm_client.model_name == DEFAULT_MODELS["gemini"]
    assert llm.llm_client.endpoint == "http://localhost:1234/{model}"
    assert llm.llm_client.timeout == 7


def test_reexports(fake_ros):
    from tcc_ros.data_logger import DataLogger, LogEntry  # noqa: F401
    from tcc_ros.destination_resolver import DestinationResolver
    from tcc_ros.llm_provider import LLMProviderFactory  # noqa: F401

    r = DestinationResolver(os.path.join(REPO, "tcc_ros", "config", "config.yaml"), use_embeddings=False)
    assert r.resolve("elevator") == ("elevator", "exact")
