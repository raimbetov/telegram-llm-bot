"""Offline checks for the two hosted chat presets."""

import json

import httpx
import pytest

import bot
from llm import Message, get_llm_provider


@pytest.fixture(params=[
    ("cheaper-inference", "CHEAPER_INFERENCE", "gpt-4.1-mini",
     "https://api.cheaperinference.com/v1/chat/completions"),
    ("freeai", "FREEAI", "auto/chat:free",
     "https://www.freeai.com/api/v1/chat/completions"),
])
def preset(request, monkeypatch):
    name, prefix, _, _ = request.param
    monkeypatch.setattr(bot, "LLM_PROVIDER", name)
    monkeypatch.setattr(bot, "LLM_API_KEY", "shared")
    monkeypatch.setattr(bot, "LLM_MODEL", "unrelated")
    monkeypatch.setattr(bot, "LLM_BASE_URL", "https://other.invalid")
    monkeypatch.setattr(bot, "llm", None)
    monkeypatch.delenv("OPENAI_CUSTOM_HEADERS", raising=False)
    monkeypatch.delenv(prefix + "_MODEL", raising=False)
    for key in ("OPENAI_API_KEY", "OPENAI_ADMIN_KEY", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID",
                "CHEAPER_INFERENCE_API_KEY", "FREEAI_API_KEY"):
        monkeypatch.setenv(key, "other")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://other.invalid")
    monkeypatch.setenv(prefix + "_API_KEY", "dedicated")
    return request.param


def test_bot_tool_round_trip(preset, monkeypatch):
    name, _, model, url = preset
    requests = []

    def reply(_, request):
        requests.append(request)
        message = {"role": "assistant", "content": "done"}
        if len(requests) == 1:
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": "c1", "type": "function",
                "function": {"name": "search_web", "arguments": '{"query":"x"}'},
            }]}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", reply)
    monkeypatch.setattr(bot, "ENABLE_TOOLS", True)
    bot.initialize_llm()
    assert bot.llm.supports_tool_calling() and not requests
    messages = [Message(role="user", content="find x")]
    turn = bot.llm.generate(messages, tools=bot.TOOLS)
    assert turn.tool_calls[0].arguments == {"query": "x"}
    messages.append(Message(role="assistant", tool_calls=turn.tool_calls))
    messages.append(Message(role="tool", tool_call_id="c1", content="result"))
    assert bot.llm.generate(messages, tools=bot.TOOLS).content == "done"
    assert len(requests) == 2
    for request in requests:
        assert str(request.url) == url
        assert request.headers.get_list("authorization") == ["Bearer dedicated"]
        assert "openai-organization" not in request.headers
        assert "openai-project" not in request.headers
        paid = name == "cheaper-inference"
        assert request.headers.get("x-ci-model-lock") == ("1" if paid else None)
        body = json.loads(request.content)
        assert body["model"] == model and body["max_tokens"] == 4096
        assert ("temperature" in body) == paid
        assert body["tools"][0]["function"]["parameters"] == bot.TOOLS[0]["input_schema"]
    assert body["messages"][-2]["tool_calls"][0]["id"] == "c1"
    assert body["messages"][-1]["tool_call_id"] == "c1"


def test_preset_rejects_foreign_keys_and_overrides(preset, monkeypatch):
    name, prefix, _, _ = preset
    for key in ("", " ", "bad\nkey"):
        monkeypatch.setenv(prefix + "_API_KEY", key)
        with pytest.raises(ValueError, match=prefix + "_API_KEY"):
            bot.initialize_llm()
    monkeypatch.setenv(prefix + "_API_KEY", "dedicated")
    with pytest.raises(ValueError):
        get_llm_provider(name, "shared", "generic")
    with pytest.raises(ValueError):
        get_llm_provider(name, base_url="https://other.invalid")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer other")
    with pytest.raises(ValueError, match="OPENAI_CUSTOM_HEADERS"):
        bot.initialize_llm()


@pytest.mark.parametrize("status", [307, 429])
def test_tools_off_and_http_errors(preset, status, monkeypatch, caplog):
    _, prefix, _, _ = preset
    seen = []

    def reject(_, request):
        seen.append(request)
        return httpx.Response(status, headers={"Location": "https://other.invalid"},
                              text="private details")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", reject)
    monkeypatch.setattr(bot, "ENABLE_TOOLS", False)
    monkeypatch.setenv(prefix + "_MODEL", "selected")
    bot.initialize_llm()
    assert not bot.llm.supports_tool_calling()
    with pytest.raises(RuntimeError) as exc:
        bot.llm.generate([Message(role="user", content="hi")], tools=bot.TOOLS)
    assert bot._status_code(exc.value) == status
    assert bot._is_retryable(exc.value) == (status == 429)
    assert "private details" not in caplog.text + str(exc.value)
    assert len(seen) == 1
    body = json.loads(seen[0].content)
    assert "tools" not in body and body["model"] == "selected"


def test_no_unsolicited_tool_calls(preset, monkeypatch):
    def respond(_, request):
        message = {"role": "assistant", "tool_calls": [{
            "id": "c1", "type": "function",
            "function": {"name": "search_web", "arguments": "{}"},
        }]}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    bot.initialize_llm()
    with pytest.raises(ValueError, match="unexpected tool call"):
        bot.llm.generate([Message(role="user", content="hello")])


def test_existing_default_uses_shared_config(monkeypatch):
    monkeypatch.setattr(bot, "LLM_PROVIDER", "anthropic")
    monkeypatch.setattr(bot, "LLM_API_KEY", "shared")
    monkeypatch.setattr(bot, "LLM_MODEL", None)
    monkeypatch.setattr(bot, "llm", None)
    monkeypatch.setenv("FREEAI_API_KEY", "other")
    bot.initialize_llm()
    assert bot.llm.model == "claude-sonnet-5"
    assert bot.llm.api_key == "shared"


def test_history_stays_with_selected_provider(tmp_path, monkeypatch):
    path = str(tmp_path / "history.db")
    monkeypatch.setattr(bot, "DB_PATH", path)
    monkeypatch.setattr(bot, "store", None)
    for name in ("openai", "cheaper-inference", "freeai"):
        monkeypatch.setattr(bot, "LLM_PROVIDER", name)
        bot.initialize_storage()
        assert not bot.store.load(1)
        bot.store.replace(1, [Message(role="user", content=name)])
        bot.store.close()
        bot.initialize_storage()
        assert bot.store.load(1)[0].content == name
        if name == "openai":
            assert bot.store.path == path
        bot.store.close()
