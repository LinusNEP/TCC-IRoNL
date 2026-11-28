import json

import pytest

from tcc_ironl import cli, llm_provider, weights
from tcc_ironl.llm_provider import DEFAULT_MODELS, FALLBACK_REPLY, LLMProviderFactory


class FakeResponse:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


@pytest.fixture
def capture_post(monkeypatch):
    calls = []

    def fake_post(reply):
        def _post(url, json=None, headers=None, timeout=None):
            calls.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
            return FakeResponse(reply)
        monkeypatch.setattr(llm_provider.requests, "post", _post)
    return calls, fake_post


def test_unknown_provider():
    with pytest.raises(ValueError):
        LLMProviderFactory.create_provider("nope", None, None)


def test_default_model_used_when_empty():
    p = LLMProviderFactory.create_provider("gemini", "k", "", 100, 0)
    assert p.model_name == DEFAULT_MODELS["gemini"]


def test_gemini_request(capture_post):
    calls, fake = capture_post
    fake({"candidates": [{"content": {"parts": [{"text": "Action 1: STOP."}]}}]})
    p = LLMProviderFactory.create_provider("gemini", "secret", "gemini-x", 64, 0, timeout=5)
    assert p.chat("sys", "stop") == "Action 1: STOP."
    c = calls[0]
    assert c["url"].endswith("/models/gemini-x:generateContent")
    assert "secret" not in c["url"] and c["headers"]["x-goog-api-key"] == "secret"
    assert c["json"]["systemInstruction"]["parts"][0]["text"] == "sys"
    assert c["json"]["generationConfig"]["maxOutputTokens"] == 64
    assert c["timeout"] == 5


def test_claude_request(capture_post):
    calls, fake = capture_post
    fake({"content": [{"type": "text", "text": "Action 1: Report coordinates."}]})
    p = LLMProviderFactory.create_provider("claude", "k", None, 50, 0)
    assert p.chat("sys", "where are you") == "Action 1: Report coordinates."
    assert calls[0]["json"]["system"] == "sys"
    assert calls[0]["json"]["model"] == DEFAULT_MODELS["claude"]


def test_custom_endpoint(capture_post):
    calls, fake = capture_post
    fake({"content": "hi"})
    p = LLMProviderFactory.create_provider("llama.cpp", None, None, 10, 0, endpoint="http://robot:9000/completion")
    assert p.chat("", "hello") == "hi"
    assert calls[0]["url"] == "http://robot:9000/completion"


def test_errors_return_fallback(monkeypatch):
    def boom(*a, **k):
        raise ConnectionError("offline")
    monkeypatch.setattr(llm_provider.requests, "post", boom)
    p = LLMProviderFactory.create_provider("deepseek", "k", None)
    assert p.chat("s", "u") == FALLBACK_REPLY


def test_resolve_sam(tmp_path, monkeypatch):
    monkeypatch.delenv("SAM_MODEL_PATH", raising=False)
    monkeypatch.setenv("TCC_IRONL_MODELS", str(tmp_path / "cache"))
    assert weights.resolve_sam_checkpoint("sam_vit_b_01ec64.pth", search_dirs=[str(tmp_path)]) is None
    ckpt = tmp_path / "sam_vit_b_01ec64.pth"
    ckpt.write_bytes(b"x")
    assert weights.resolve_sam_checkpoint("sam_vit_b_01ec64.pth", search_dirs=[str(tmp_path)]) == str(ckpt)
    other = tmp_path / "elsewhere.pth"
    other.write_bytes(b"y")
    monkeypatch.setenv("SAM_MODEL_PATH", str(other))
    assert weights.resolve_sam_checkpoint("sam_vit_b_01ec64.pth") == str(other)


def test_sam_url():
    assert weights.sam_url() == "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
    with pytest.raises(ValueError):
        weights.sam_url("vit_x")


def test_cli_parse_plain_steps(capsys):
    assert cli.main(["parse", "--json", "Move forward 2 meters; Turn right 45 degrees"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [a["action"] for a in out] == ["FORWARD", "TURN_RIGHT"]
    assert out[1]["angle"] == 45.0


def test_cli_resolve(capsys):
    assert cli.main(["resolve", "--json", "--no-embeddings", "elevator"]) == 0
    assert json.loads(capsys.readouterr().out)["destination"] == "elevator"


def test_cli_chat_without_key(monkeypatch, capsys):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert cli.main(["chat", "--provider", "gemini", "hello"]) == 2


def test_cli_chat_with_fake_llm(capture_post, monkeypatch, capsys):
    calls, fake = capture_post
    fake({"candidates": [{"content": {"parts": [{"text": "Action 1: Move forward 1.5 meters at 0.2 m/s."}]}}]})
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    assert cli.main(["chat", "--json", "--provider", "gemini", "Move forward 1.5 m at 0.2 m/s"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["actions"] == [{"action": "FORWARD", "distance": 1.5, "speed": 0.2}]
    assert "Kitchen" in calls[0]["json"]["systemInstruction"]["parts"][0]["text"]
