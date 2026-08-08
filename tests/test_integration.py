"""End-to-end handler wiring, with the LLM and Telegram both faked."""

import asyncio
from types import SimpleNamespace

import pytest

import bot
from llm.base import LLMResponse, Message, ToolCall
from storage import HistoryStore


class FakeLLM:
    """Replays scripted responses and records what it was asked."""

    def __init__(self, responses, supports_tools=True):
        self.responses = list(responses)
        self._supports_tools = supports_tools
        self.calls = []

    def supports_tool_calling(self):
        return self._supports_tools

    def generate(self, messages, tools=None, **kwargs):
        self.calls.append({"messages": list(messages), "tools": tools})
        if not self.responses:
            return LLMResponse(content="done")
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class FakeMessage:
    def __init__(self, text, chat_id=1, chat_type="private"):
        self.text = text
        self.caption = None
        self.chat_id = chat_id
        self.chat = SimpleNamespace(type=chat_type)
        self.reply_to_message = None
        self.forward_origin = None
        self.sent = []

    async def reply_text(self, text, parse_mode=None):
        self.sent.append(text)


def make_update(text, chat_id=1, user_id=42, chat_type="private"):
    message = FakeMessage(text, chat_id, chat_type)
    return SimpleNamespace(
        message=message,
        effective_user=SimpleNamespace(id=user_id),
    )


def make_context():
    async def send_chat_action(chat_id, action):
        return None

    return SimpleNamespace(
        bot=SimpleNamespace(username="testbot", id=999, send_chat_action=send_chat_action)
    )


@pytest.fixture
def wired(tmp_path, monkeypatch):
    """A bot module with fresh storage, no allowlist, and no rate limit."""
    monkeypatch.setattr(bot, "store", HistoryStore(str(tmp_path / "t.db")))
    monkeypatch.setattr(bot, "conversation_history", {})
    monkeypatch.setattr(bot, "_chat_locks", bot.defaultdict(asyncio.Lock))
    monkeypatch.setattr(bot, "ALLOWED_USERS", set())
    monkeypatch.setattr(bot, "ALLOWED_GROUPS", set())
    monkeypatch.setattr(bot, "RATE_LIMIT_PER_MINUTE", 0)
    monkeypatch.setattr(bot, "MAX_HISTORY_MESSAGES", 20)
    yield
    bot.store.close()


@pytest.mark.asyncio
async def test_plain_answer_round_trip(wired, monkeypatch):
    monkeypatch.setattr(bot, "llm", FakeLLM([LLMResponse(content="Hello there")]))
    update = make_update("hi")
    await bot.handle_message(update, make_context())

    assert update.message.sent == ["Hello there"]
    roles = [m.role for m in bot.get_history(1)]
    assert roles == ["system", "user", "assistant"]


@pytest.mark.asyncio
async def test_tool_loop_executes_and_answers(wired, monkeypatch):
    tc = ToolCall(id="call_1", name="search_web", arguments={"query": "nobel"})
    monkeypatch.setattr(bot, "llm", FakeLLM([
        LLMResponse(content="", tool_calls=[tc]),
        LLMResponse(content="The answer is 42"),
    ]))
    monkeypatch.setattr(bot, "execute_tool", lambda name, args: f"RESULT for {args['query']}")

    update = make_update("who won?")
    await bot.handle_message(update, make_context())

    assert update.message.sent == ["The answer is 42"]
    history = bot.get_history(1)
    assert [m.role for m in history] == ["system", "user", "assistant", "tool", "assistant"]
    assert history[3].tool_call_id == "call_1"
    assert "RESULT for nobel" in history[3].content


@pytest.mark.asyncio
async def test_max_iterations_sends_exactly_one_message(wired, monkeypatch):
    """The old code could send an answer *and* an error on the last iteration."""
    tc = ToolCall(id="c", name="search_web", arguments={"query": "x"})
    monkeypatch.setattr(bot, "llm", FakeLLM([LLMResponse(content="", tool_calls=[tc])] * 10))
    monkeypatch.setattr(bot, "execute_tool", lambda name, args: "r")

    update = make_update("loop forever")
    await bot.handle_message(update, make_context())

    assert len(update.message.sent) == 1
    assert "couldn't finish" in update.message.sent[0]


@pytest.mark.asyncio
async def test_success_on_final_iteration_sends_no_error(wired, monkeypatch):
    tc = ToolCall(id="c", name="search_web", arguments={"query": "x"})
    monkeypatch.setattr(bot, "llm", FakeLLM(
        [LLMResponse(content="", tool_calls=[tc])] * 4 + [LLMResponse(content="finally")]
    ))
    monkeypatch.setattr(bot, "execute_tool", lambda name, args: "r")

    update = make_update("slow")
    await bot.handle_message(update, make_context())

    assert update.message.sent == ["finally"]


@pytest.mark.asyncio
async def test_long_reply_is_split(wired, monkeypatch):
    long_text = "\n".join(f"line {i} " + "x" * 60 for i in range(200))
    monkeypatch.setattr(bot, "llm", FakeLLM([LLMResponse(content=long_text)]))

    update = make_update("say a lot")
    await bot.handle_message(update, make_context())

    assert len(update.message.sent) > 1
    assert all(len(chunk) <= 4096 for chunk in update.message.sent)


@pytest.mark.asyncio
async def test_transient_failure_is_retried(wired, monkeypatch):
    boom = Exception("upstream exploded")
    boom.status_code = 503
    monkeypatch.setattr(bot, "llm", FakeLLM([boom, LLMResponse(content="recovered")]))
    monkeypatch.setattr(bot, "LLM_MAX_RETRIES", 3)
    # Collapse backoff without recursing into the patched function.
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda *_: real_sleep(0))

    update = make_update("hi")
    await bot.handle_message(update, make_context())

    assert update.message.sent == ["recovered"]


@pytest.mark.asyncio
async def test_auth_failure_is_not_retried_and_is_explained(wired, monkeypatch):
    boom = Exception("bad key")
    boom.status_code = 401
    llm = FakeLLM([boom, LLMResponse(content="should never be reached")])
    monkeypatch.setattr(bot, "llm", llm)

    update = make_update("hi")
    await bot.handle_message(update, make_context())

    assert len(llm.calls) == 1, "401 must not be retried"
    assert "credentials" in update.message.sent[0]


@pytest.mark.asyncio
async def test_rate_limited_user_is_refused(wired, monkeypatch):
    monkeypatch.setattr(bot, "RATE_LIMIT_PER_MINUTE", 1)
    bot._user_requests.clear()
    llm = FakeLLM([LLMResponse(content="one"), LLMResponse(content="two")])
    monkeypatch.setattr(bot, "llm", llm)
    context = make_context()

    first = make_update("a")
    await bot.handle_message(first, context)
    second = make_update("b")
    await bot.handle_message(second, context)

    assert first.message.sent == ["one"]
    assert "faster than I can keep up" in second.message.sent[0]
    assert len(llm.calls) == 1


@pytest.mark.asyncio
async def test_history_persists_across_a_reload(wired, monkeypatch):
    monkeypatch.setattr(bot, "llm", FakeLLM([LLMResponse(content="remembered")]))
    await bot.handle_message(make_update("hi"), make_context())

    # Simulate a restart: drop the in-memory cache, keep the store.
    bot.conversation_history.clear()
    reloaded = bot.get_history(1)
    assert [m.role for m in reloaded] == ["system", "user", "assistant"]
    assert reloaded[-1].content == "remembered"


@pytest.mark.asyncio
async def test_clear_wipes_memory_and_disk(wired, monkeypatch):
    monkeypatch.setattr(bot, "llm", FakeLLM([LLMResponse(content="x")]))
    await bot.handle_message(make_update("hi"), make_context())

    update = make_update("/clear")
    await bot.clear_command(update, make_context())

    bot.conversation_history.clear()
    assert bot.get_history(1) == []


@pytest.mark.asyncio
async def test_concurrent_messages_do_not_interleave_history(wired, monkeypatch):
    """Without the per-chat lock these two turns corrupt each other's history."""
    class SlowLLM(FakeLLM):
        def generate(self, messages, tools=None, **kwargs):
            import time
            time.sleep(0.05)  # runs in a worker thread via asyncio.to_thread
            return super().generate(messages, tools=tools, **kwargs)

    monkeypatch.setattr(bot, "llm", SlowLLM(
        [LLMResponse(content="first"), LLMResponse(content="second")]
    ))
    context = make_context()
    a, b = make_update("one"), make_update("two")
    await asyncio.gather(
        bot.handle_message(a, context),
        bot.handle_message(b, context),
    )

    roles = [m.role for m in bot.get_history(1)]
    # Strict alternation after the system prompt proves no interleaving.
    assert roles == ["system", "user", "assistant", "user", "assistant"]


@pytest.mark.asyncio
async def test_group_message_without_mention_is_ignored(wired, monkeypatch):
    llm = FakeLLM([LLMResponse(content="nope")])
    monkeypatch.setattr(bot, "llm", llm)

    update = make_update("just chatting", chat_id=-100, chat_type="supergroup")
    await bot.handle_message(update, make_context())

    assert update.message.sent == []
    assert llm.calls == []


@pytest.mark.asyncio
async def test_tools_not_offered_when_disabled(wired, monkeypatch):
    llm = FakeLLM([LLMResponse(content="no tools")], supports_tools=False)
    monkeypatch.setattr(bot, "llm", llm)

    await bot.handle_message(make_update("hi"), make_context())

    assert llm.calls[0]["tools"] is None
    system = bot.get_history(1)[0].content
    assert "no tools available" in system
