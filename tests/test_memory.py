"""What the bot remembers, what it forgets, and what it says about it."""

import pytest

import bot
from llm.base import LLMResponse, Message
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
