"""History trimming, rate limiting, persistence, and the SSRF guard."""

import socket
import sqlite3
import time

import pytest

import bot
from llm.base import Message, ToolCall
from storage import HistoryStore
from tools.web_tools import _check_public_url


@pytest.fixture
def tight_history(monkeypatch):
    """A budget small enough that trimming bites mid-tool-exchange."""
    monkeypatch.setattr(bot, "MAX_HISTORY_MESSAGES", 5)


def _tool_turn(call_id="a"):
    tc = ToolCall(id=call_id, name="search_web", arguments={"query": "x"})
    return [
        Message(role="assistant", content="", tool_calls=[tc]),
        Message(role="tool", content="result", tool_call_id=call_id),
    ]


class TestTrimHistory:
    def test_short_history_untouched(self, tight_history):
        history = [Message(role="user", content="u")]
        assert bot._trim_history(history) == history

    def test_system_messages_always_kept(self, tight_history):
        history = [Message(role="system", content="s")]
        history += [Message(role="user", content=f"u{i}") for i in range(20)]
        assert any(m.role == "system" for m in bot._trim_history(history))

    def test_window_starts_on_a_user_turn(self, tight_history):
        history = [Message(role="system", content="s")]
        for i in range(6):
            history.append(Message(role="user", content=f"u{i}"))
            history.append(Message(role="assistant", content=f"a{i}"))
        trimmed = bot._trim_history(history)
        first = next(m for m in trimmed if m.role != "system")
        assert first.role == "user"

    def test_tool_result_is_never_orphaned(self, tight_history):
        """A naive tail slice would cut between tool_calls and its result."""
        history = [Message(role="system", content="s"), Message(role="user", content="u")]
        history += _tool_turn("a")
        history += _tool_turn("b")
        trimmed = bot._trim_history(history)

        callers = {tc.id for m in trimmed if m.tool_calls for tc in m.tool_calls}
        results = {m.tool_call_id for m in trimmed if m.role == "tool"}
        assert results <= callers

    def test_budget_exceeded_rather_than_split_a_turn(self, tight_history):
        """An over-long request beats a malformed one."""
        history = [Message(role="system", content="s"), Message(role="user", content="u")]
        for i in range(4):
            history += _tool_turn(f"call{i}")
        trimmed = bot._trim_history(history)
        assert len(trimmed) > bot.MAX_HISTORY_MESSAGES
        assert next(m for m in trimmed if m.role != "system").role == "user"

    def test_never_returns_empty(self, tight_history):
        history = [Message(role="user", content="u")] + _tool_turn()
        assert bot._trim_history(history)


class TestRateLimit:
    def test_allows_under_the_limit(self, monkeypatch):
        monkeypatch.setattr(bot, "RATE_LIMIT_PER_MINUTE", 3)
        bot._user_requests.clear()
        assert [bot.is_rate_limited(1) for _ in range(3)] == [False, False, False]

    def test_blocks_over_the_limit(self, monkeypatch):
        monkeypatch.setattr(bot, "RATE_LIMIT_PER_MINUTE", 2)
        bot._user_requests.clear()
        bot.is_rate_limited(1)
        bot.is_rate_limited(1)
        assert bot.is_rate_limited(1) is True

    def test_users_are_independent(self, monkeypatch):
        monkeypatch.setattr(bot, "RATE_LIMIT_PER_MINUTE", 1)
        bot._user_requests.clear()
        bot.is_rate_limited(1)
        assert bot.is_rate_limited(2) is False

    def test_window_slides(self, monkeypatch):
        monkeypatch.setattr(bot, "RATE_LIMIT_PER_MINUTE", 1)
        bot._user_requests.clear()
        bot.is_rate_limited(1)
        # Age the recorded hit past the 60s window.
        bot._user_requests[1] = [time.monotonic() - 61]
        assert bot.is_rate_limited(1) is False

    def test_zero_disables(self, monkeypatch):
        monkeypatch.setattr(bot, "RATE_LIMIT_PER_MINUTE", 0)
        bot._user_requests.clear()
        assert all(bot.is_rate_limited(1) is False for _ in range(50))


class TestHistoryStore:
    def test_round_trip_preserves_tool_calls(self, tmp_path):
        store = HistoryStore(str(tmp_path / "t.db"))
        tc = ToolCall(id="call_1", name="search_web", arguments={"query": "x"})
        original = [
            Message(role="system", content="s"),
            Message(role="user", content="u"),
            Message(role="assistant", content="", tool_calls=[tc]),
            Message(role="tool", content="r", tool_call_id="call_1", name="search_web"),
        ]
        store.replace(7, original)

        loaded = store.load(7)
        assert [m.role for m in loaded] == ["system", "user", "assistant", "tool"]
        assert loaded[2].tool_calls[0].id == "call_1"
        assert loaded[2].tool_calls[0].arguments == {"query": "x"}
        assert loaded[3].tool_call_id == "call_1"
        store.close()

    def test_replace_is_not_append(self, tmp_path):
        store = HistoryStore(str(tmp_path / "t.db"))
        store.replace(1, [Message(role="user", content="a")])
        store.replace(1, [Message(role="user", content="b")])
        assert [m.content for m in store.load(1)] == ["b"]
        store.close()

    def test_chats_are_isolated(self, tmp_path):
        store = HistoryStore(str(tmp_path / "t.db"))
        store.replace(1, [Message(role="user", content="one")])
        store.replace(2, [Message(role="user", content="two")])
        assert [m.content for m in store.load(1)] == ["one"]
        store.close()

    def test_clear(self, tmp_path):
        store = HistoryStore(str(tmp_path / "t.db"))
        store.replace(1, [Message(role="user", content="a")])
        store.clear(1)
        assert store.load(1) == []
        store.close()

    def test_survives_reopen(self, tmp_path):
        path = str(tmp_path / "t.db")
        store = HistoryStore(path)
        store.replace(1, [Message(role="user", content="persisted")])
        store.close()

        reopened = HistoryStore(path)
        assert [m.content for m in reopened.load(1)] == ["persisted"]
        reopened.close()

    def test_unknown_chat_is_empty(self, tmp_path):
        store = HistoryStore(str(tmp_path / "t.db"))
        assert store.load(999) == []
        store.close()


@pytest.fixture
def fake_dns(monkeypatch):
    """
    Resolve hostnames from a table instead of the network.

    These tests exercise the guard's IP classification, not DNS. Hitting the
    real resolver made them fail on offline CI and gave wrong answers behind a
    captive portal or a wildcard DNS provider.
    """
    table = {
        "public.example": "93.184.216.34",
        "localhost": "127.0.0.1",
        "internal.example": "10.0.0.5",
        "metadata.example": "169.254.169.254",
        "rebind.example": "192.168.1.1",
        "v6.example": "::1",
    }

    def fake_getaddrinfo(host, port, *args, **kwargs):
        if host not in table:
            raise socket.gaierror(-2, "Name or service not known")
        ip = table[host]
        family = socket.AF_INET6 if ":" in ip else socket.AF_INET
        return [(family, socket.SOCK_STREAM, 6, "", (ip, port or 0))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    return table


class TestSSRFGuard:
    @pytest.mark.parametrize("url", [
        "http://localhost:8080/",
        "http://metadata.example/latest/meta-data/",  # cloud metadata
        "http://internal.example/",
        "http://rebind.example/",
        "http://v6.example/",
    ])
    def test_blocks_non_public_addresses(self, url, fake_dns):
        allowed, reason = _check_public_url(url)
        assert allowed is False
        assert reason

    @pytest.mark.parametrize("url", [
        "http://127.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/",
        "http://192.168.1.1/",
        "http://[::1]/",
    ])
    def test_blocks_literal_ips(self, url):
        """No fake_dns needed: getaddrinfo parses numeric addresses without a lookup."""
        assert _check_public_url(url)[0] is False

    @pytest.mark.parametrize("url", [
        "file:///etc/passwd",
        "gopher://example.com/",
        "ftp://example.com/",
    ])
    def test_blocks_non_http_schemes(self, url):
        """Scheme is rejected before any resolution, so no DNS is involved."""
        assert _check_public_url(url)[0] is False

    def test_blocks_unresolvable_host(self, fake_dns):
        assert _check_public_url("http://nope.example/")[0] is False

    def test_allows_public_host(self, fake_dns):
        allowed, reason = _check_public_url("https://public.example")
        assert allowed is True, reason
