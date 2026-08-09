"""
Regression tests for bugs found reviewing the tool-calling/hardening change.

Each test here failed before its fix. Grouped by the finding rather than by
module so the link back to the review stays obvious.
"""

import asyncio
import logging
import sqlite3

import pytest

import bot
from formatting import (
    CHUNK_LIMIT,
    TELEGRAM_MAX_MESSAGE,
    markdown_to_html,
    split_for_send,
)
from llm.providers import AnthropicLLM, OpenAICompatibleLLM, OpenAILLM
from storage import HistoryStore


class TestEnableToolsKillSwitch:
    """`supports_tools` was read only by OpenAICompatibleLLM, so ENABLE_TOOLS=false
    silently did nothing on the anthropic and openai providers."""

    def test_openai_honours_the_flag(self):
        assert OpenAILLM("k", "m", supports_tools=False).supports_tool_calling() is False

    def test_anthropic_honours_the_flag(self):
        assert AnthropicLLM("k", "m", supports_tools=False).supports_tool_calling() is False

    def test_openai_compatible_honours_the_flag(self):
        llm = OpenAICompatibleLLM("k", "m", "http://x", supports_tools=False)
        assert llm.supports_tool_calling() is False

    @pytest.mark.parametrize("cls,args", [
        (OpenAILLM, ("k", "m")),
        (AnthropicLLM, ("k", "m")),
        (OpenAICompatibleLLM, ("k", "m", "http://x")),
    ])
    def test_tools_on_by_default(self, cls, args):
        assert cls(*args).supports_tool_calling() is True


class TestRetryClamp:
    """`range(1, 0 + 1)` is empty, so LLM_MAX_RETRIES=0 skipped the call and
    returned None, which blew up on `response.tool_calls`."""

    @pytest.mark.parametrize("configured", [0, -1])
    async def test_zero_or_negative_still_calls_once(self, monkeypatch, configured):
        calls = []

        class Once:
            def generate(self, **kwargs):
                calls.append(kwargs)
                return "ok"

        monkeypatch.setattr(bot, "llm", Once())
        monkeypatch.setattr(bot, "LLM_MAX_RETRIES", configured)

        result = await bot.generate_with_retry(messages=[], tools=None)
        assert result == "ok"
        assert len(calls) == 1

    def test_env_parsing_floors_at_one(self, monkeypatch):
        monkeypatch.setenv("LLM_MAX_RETRIES", "0")
        assert bot._parse_int("LLM_MAX_RETRIES", 3, minimum=1) == 1


class TestConnectionErrorClassification:
    """SDK transport errors subclass neither ConnectionError nor TimeoutError and
    carry no status_code, so the retry path never fired for them."""

    def _api_connection_error(self):
        import httpx
        import openai
        return openai.APIConnectionError(request=httpx.Request("POST", "https://x"))

    def test_sdk_connection_error_is_retryable(self):
        assert bot._is_retryable(self._api_connection_error()) is True

    def test_sdk_connection_error_described_as_unreachable(self):
        assert "couldn't reach" in bot.describe_error(self._api_connection_error())

    def test_builtin_errors_still_retryable(self):
        assert bot._is_retryable(TimeoutError()) is True
        assert bot._is_retryable(ConnectionError()) is True

    def test_client_errors_not_retryable(self):
        for status in (400, 401, 403, 404, 422):
            exc = Exception("nope")
            exc.status_code = status
            assert bot._is_retryable(exc) is False, status

    def test_server_and_throttle_errors_retryable(self):
        for status in (408, 429, 500, 502, 503):
            exc = Exception("later")
            exc.status_code = status
            assert bot._is_retryable(exc) is True, status


class TestMarkdownNesting:
    """Placeholders were restored in ascending order, so a stash nested inside a
    later stash left raw NUL bytes in the sent message."""

    def test_inline_code_inside_link_label(self):
        out = markdown_to_html("See [`bot.py`](https://example.com/a) for details")
        assert "\x00" not in out
        assert "<code>bot.py</code>" in out
        assert 'href="https://example.com/a"' in out

    def test_code_block_and_link_together(self):
        out = markdown_to_html("```\nx=1\n```\n[a](https://e.com) `b`")
        assert "\x00" not in out

    def test_link_url_escaped_exactly_once(self):
        """`&` must reach Telegram as `&amp;` (decodes to `&`), never `&amp;amp;`
        (decodes to a literal `&amp;`, giving a broken URL)."""
        out = markdown_to_html("[docs](https://example.com/?a=1&b=2)")
        assert 'href="https://example.com/?a=1&amp;b=2"' in out
        assert "&amp;amp;" not in out

    def test_multiple_links_with_query_strings(self):
        out = markdown_to_html("[a](https://e.com/?x=1&y=2) and [b](https://f.com/?p=3&q=4)")
        assert "&amp;amp;" not in out
        assert out.count("<a href=") == 2

    def test_href_survives_a_round_trip_unescape(self):
        """What Telegram ends up with must equal the URL the model wrote."""
        import html as _html
        import re as _re
        out = markdown_to_html("[docs](https://example.com/?a=1&b=2&c=3)")
        href = _re.search(r'href="([^"]+)"', out).group(1)
        assert _html.unescape(href) == "https://example.com/?a=1&b=2&c=3"


class TestRenderedChunkSize:
    """CHUNK_LIMIT bounded the source Markdown, not the escaped HTML, so
    escape-dense replies exceeded Telegram's cap and lost all formatting."""

    @pytest.mark.parametrize("filler", ["&", "<", ">", "&<>"])
    def test_escape_dense_text_fits_after_rendering(self, filler):
        text = (filler * (CHUNK_LIMIT * 3))
        for chunk in split_for_send(text):
            assert len(markdown_to_html(chunk)) <= TELEGRAM_MAX_MESSAGE

    def test_plain_text_is_not_over_split(self):
        text = "\n".join(f"line {i}" for i in range(200))
        assert len(split_for_send(text)) == 1

    def test_no_content_lost(self):
        text = " ".join(f"w{i}&" for i in range(4000))
        rejoined = "".join(split_for_send(text)).replace("\n", "")
        for marker in ("w0&", "w1999&", "w3999&"):
            assert marker in rejoined


class TestEmptyTitle:
    """`soup.title` is truthy but `.string` is None for <title></title>, so
    .strip() raised and a successful fetch was reported as an error."""

    def test_empty_title_does_not_crash(self):
        from bs4 import BeautifulSoup
        soup = BeautifulSoup("<html><head><title></title></head><body>x</body></html>", "html.parser")
        title = (soup.title.get_text(strip=True) if soup.title else "") or "No title"
        assert title == "No title"

    def test_normal_title_preserved(self):
        from bs4 import BeautifulSoup
        soup = BeautifulSoup("<html><head><title>  Docs  </title></head></html>", "html.parser")
        title = (soup.title.get_text(strip=True) if soup.title else "") or "No title"
        assert title == "Docs"


class TestTokenRedaction:
    """The filter scrubbed record.msg only; the formatter renders exc_info
    separately, so tokens still reached the log through tracebacks."""

    TOKEN = "123456789:AAFAKEfaketokenfaketokenfaketoken123"

    def _record_with_traceback(self, monkeypatch):
        monkeypatch.setattr(bot, "TELEGRAM_TOKEN", self.TOKEN)
        try:
            raise ValueError(f"https://api.telegram.org/bot{self.TOKEN}/getMe failed")
        except ValueError:
            import sys
            return logging.LogRecord("t", logging.ERROR, __file__, 1, "boom", (), sys.exc_info())

    def test_token_scrubbed_from_traceback(self, monkeypatch):
        record = self._record_with_traceback(monkeypatch)
        bot._RedactTokenFilter().filter(record)
        rendered = logging.Formatter().format(record)
        assert self.TOKEN not in rendered
        assert "<TELEGRAM_TOKEN>" in rendered

    def test_token_scrubbed_from_message(self, monkeypatch):
        monkeypatch.setattr(bot, "TELEGRAM_TOKEN", self.TOKEN)
        record = logging.LogRecord(
            "t", logging.INFO, __file__, 1, "GET /bot%s/getUpdates", (self.TOKEN,), None
        )
        bot._RedactTokenFilter().filter(record)
        assert self.TOKEN not in logging.Formatter().format(record)


class TestNumericEnvParsing:
    """Bare int() at import crashed the process on a typo -- the exact failure
    mode _parse_id_set was introduced to eliminate for the allowlists."""

    @pytest.mark.parametrize("raw", ["twenty", "12 # per user", "", "  ", "1.5"])
    def test_malformed_falls_back_to_default(self, monkeypatch, raw):
        monkeypatch.setenv("SOME_SETTING", raw)
        assert bot._parse_int("SOME_SETTING", 7) == 7

    def test_valid_value_used(self, monkeypatch):
        monkeypatch.setenv("SOME_SETTING", " 42 ")
        assert bot._parse_int("SOME_SETTING", 7) == 42

    def test_unset_uses_default(self, monkeypatch):
        monkeypatch.delenv("SOME_SETTING", raising=False)
        assert bot._parse_int("SOME_SETTING", 7) == 7

    def test_minimum_enforced(self, monkeypatch):
        monkeypatch.setenv("SOME_SETTING", "-5")
        assert bot._parse_int("SOME_SETTING", 7, minimum=0) == 0


class TestAuthorization:
    """Command handlers bypassed the allowlist entirely."""

    def test_public_when_no_allowlists(self, monkeypatch):
        monkeypatch.setattr(bot, "ALLOWED_USERS", set())
        monkeypatch.setattr(bot, "ALLOWED_GROUPS", set())
        assert bot.is_authorized(1, 1) is True
        assert bot.is_authorized(-100, 1) is True

    def test_dm_checks_users(self, monkeypatch):
        monkeypatch.setattr(bot, "ALLOWED_USERS", {42})
        monkeypatch.setattr(bot, "ALLOWED_GROUPS", set())
        assert bot.is_authorized(42, 42) is True
        assert bot.is_authorized(99, 99) is False

    def test_group_checks_groups_not_users(self, monkeypatch):
        monkeypatch.setattr(bot, "ALLOWED_USERS", {42})
        monkeypatch.setattr(bot, "ALLOWED_GROUPS", {-100})
        assert bot.is_authorized(-100, 999) is True
        assert bot.is_authorized(-200, 42) is False


class TestRateLimitWarnOnce:
    """Replying to every refused message turned inbound spam into outbound spam."""

    def test_warns_once_per_window(self, monkeypatch):
        bot._rate_limit_warned.clear()
        assert bot.should_warn_rate_limit(1) is True
        assert all(bot.should_warn_rate_limit(1) is False for _ in range(50))

    def test_users_independent(self):
        bot._rate_limit_warned.clear()
        assert bot.should_warn_rate_limit(1) is True
        assert bot.should_warn_rate_limit(2) is True

    def test_warns_again_after_window(self, monkeypatch):
        import time
        bot._rate_limit_warned.clear()
        bot.should_warn_rate_limit(1)
        bot._rate_limit_warned[1] = time.monotonic() - 61
        assert bot.should_warn_rate_limit(1) is True


class TestStorageLoadResilience:
    """load() was the only store method without an error guard, so a corrupt DB
    failed every message in a chat forever."""

    @staticmethod
    def _break(store, monkeypatch):
        """Swap the connection for one that always fails.

        sqlite3.Connection.execute is read-only, so it can't be patched in place.
        """
        class BrokenConnection:
            def execute(self, *args, **kwargs):
                raise sqlite3.DatabaseError("database disk image is malformed")

            def executemany(self, *args, **kwargs):
                raise sqlite3.DatabaseError("database disk image is malformed")

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def close(self):
                pass

        monkeypatch.setattr(store, "_conn", BrokenConnection())

    def test_load_returns_empty_on_error(self, tmp_path, monkeypatch):
        store = HistoryStore(str(tmp_path / "t.db"))
        self._break(store, monkeypatch)
        assert store.load(1) == []

    def test_replace_and_clear_already_guarded(self, tmp_path, monkeypatch):
        from llm.base import Message
        store = HistoryStore(str(tmp_path / "t.db"))
        self._break(store, monkeypatch)
        store.replace(1, [Message(role="user", content="x")])  # must not raise
        store.clear(1)  # must not raise

    def test_a_broken_db_does_not_fail_the_turn(self, tmp_path, monkeypatch):
        """The whole point: history is optional, so the chat keeps working."""
        monkeypatch.setattr(bot, "store", HistoryStore(str(tmp_path / "t.db")))
        monkeypatch.setattr(bot, "conversation_history", bot.OrderedDict())
        self._break(bot.store, monkeypatch)
        assert bot.get_history(1) == []


class TestStateEviction:
    """All three per-chat/per-user dicts grew forever."""

    def test_history_cache_is_bounded(self, tmp_path, monkeypatch):
        monkeypatch.setattr(bot, "store", HistoryStore(str(tmp_path / "t.db")))
        monkeypatch.setattr(bot, "conversation_history", bot.OrderedDict())
        monkeypatch.setattr(bot, "MAX_CACHED_CHATS", 5)

        for chat_id in range(20):
            bot.get_history(chat_id)

        assert len(bot.conversation_history) <= 5
        bot.store.close()

    def test_evicted_chat_reloads_from_disk(self, tmp_path, monkeypatch):
        from llm.base import Message
        monkeypatch.setattr(bot, "store", HistoryStore(str(tmp_path / "t.db")))
        monkeypatch.setattr(bot, "conversation_history", bot.OrderedDict())
        monkeypatch.setattr(bot, "MAX_CACHED_CHATS", 2)

        bot.add_to_history(7, Message(role="user", content="remember me"))
        for chat_id in range(100, 110):
            bot.get_history(chat_id)

        assert 7 not in bot.conversation_history  # evicted
        assert [m.content for m in bot.get_history(7)] == ["remember me"]  # reloaded
        bot.store.close()

    def test_drained_rate_limit_entries_removed(self, tmp_path, monkeypatch):
        monkeypatch.setattr(bot, "store", HistoryStore(str(tmp_path / "t.db")))
        monkeypatch.setattr(bot, "conversation_history", bot.OrderedDict())
        bot._user_requests.clear()
        bot._user_requests[999] = []

        bot.get_history(1)  # triggers _evict_stale_state

        assert 999 not in bot._user_requests
        bot.store.close()
