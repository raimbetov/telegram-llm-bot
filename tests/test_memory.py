"""What the bot remembers, what it forgets, and what it says about it."""

import pytest

import bot
from llm.base import LLMResponse, Message, ToolCall
from test_integration import FakeLLM, make_context, make_update, wired  # noqa: F401


class TestSystemPrompt:
    @pytest.mark.asyncio
    async def test_model_is_told_history_is_saved(self, wired, monkeypatch):
        """Untold, the model says it has no memory across sessions."""
        llm = FakeLLM([LLMResponse(content="hi")])
        monkeypatch.setattr(bot, "llm", llm)
        await bot.handle_message(make_update("hello"), make_context())

        system = llm.calls[0]["messages"][0]
        assert system.role == "system"
        assert "You remember this chat" in system.content
        assert "survive restarts" in system.content
        assert "/clear" in system.content

    @pytest.mark.asyncio
    async def test_existing_chat_gets_the_current_prompt(self, wired, monkeypatch):
        """Chats started before a prompt change must not keep the old wording."""
        bot.store.replace(1, [
            Message(role="system", content="OLD PROMPT"),
            Message(role="user", content="earlier question"),
            Message(role="assistant", content="earlier answer"),
        ])
        llm = FakeLLM([LLMResponse(content="hi")])
        monkeypatch.setattr(bot, "llm", llm)
        await bot.handle_message(make_update("hello"), make_context())

        sent = llm.calls[0]["messages"]
        assert [m.role for m in sent] == ["system", "user", "assistant", "user"]
        assert "OLD PROMPT" not in sent[0].content
        assert sent[1].content == "earlier question"

    @pytest.mark.asyncio
    async def test_prompt_follows_the_tools_switch(self, wired, monkeypatch):
        monkeypatch.setattr(bot, "llm", FakeLLM([LLMResponse(content="a")]))
        await bot.handle_message(make_update("one"), make_context())

        llm = FakeLLM([LLMResponse(content="b")], supports_tools=False)
        monkeypatch.setattr(bot, "llm", llm)
        await bot.handle_message(make_update("two"), make_context())
        assert "no tools available" in llm.calls[0]["messages"][0].content


def _search(call_id):
    return LLMResponse(content="", tool_calls=[
        ToolCall(id=call_id, name="search_web", arguments={"query": "x"})
    ])


def _bad_request():
    error = Exception("nope")
    error.status_code = 400
    return error


def _saved():
    """What a restart would load, ignoring the system row."""
    return [m.content for m in bot.store.load(1) if m.role != "system"]


class TestFailedTurns:
    """A question that got no answer must leave no trace in the history."""

    @pytest.fixture
    def after_one_exchange(self, wired, monkeypatch):
        bot.store.replace(1, [
            Message(role="system", content="s"),
            Message(role="user", content="q1"),
            Message(role="assistant", content="a1"),
        ])
        monkeypatch.setattr(bot, "execute_tool", lambda name, args: "result")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("responses", [
        pytest.param([_bad_request()], id="immediate-error"),
        pytest.param([_search("a"), _bad_request()], id="error-after-a-tool"),
        pytest.param([_search(str(i)) for i in range(5)], id="tool-cap"),
        pytest.param([LLMResponse(content="")], id="empty-answer"),
    ])
    async def test_rolled_back(self, after_one_exchange, monkeypatch, responses):
        monkeypatch.setattr(bot, "llm", FakeLLM(responses))
        update = make_update("q2")
        await bot.handle_message(update, make_context())

        assert len(update.message.sent) == 1, "the user is still told"
        assert _saved() == ["q1", "a1"]
        assert [m.content for m in bot.get_history(1)][1:] == ["q1", "a1"]

    @pytest.mark.asyncio
    async def test_resend_after_failure_is_clean(self, wired, monkeypatch):
        llm = FakeLLM([_bad_request(), LLMResponse(content="hello Zed")])
        monkeypatch.setattr(bot, "llm", llm)
        for _ in range(2):
            await bot.handle_message(make_update("I am Zed"), make_context())
        assert [m.role for m in llm.calls[1]["messages"]] == ["system", "user"]
        assert _saved() == ["I am Zed", "hello Zed"]

    @pytest.mark.asyncio
    async def test_undelivered_answer_is_kept(self, after_one_exchange, monkeypatch):
        """Telegram failing to deliver is not the model failing to answer."""
        monkeypatch.setattr(bot, "llm", FakeLLM([LLMResponse(content="a2")]))

        async def broken_send(message, text):
            raise RuntimeError("telegram down")

        monkeypatch.setattr(bot, "send_reply", broken_send)
        await bot.handle_message(make_update("q2"), make_context())
        assert _saved() == ["q1", "a1", "q2", "a2"]
