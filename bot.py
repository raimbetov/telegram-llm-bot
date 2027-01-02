"""
Telegram LLM Bot

A Telegram bot that uses LLMs to respond to messages with support for:
- Multiple LLM providers (Anthropic, OpenAI, OpenAI-compatible)
- Tool calling (web search, URL fetching, YouTube transcripts)
- Conversation history per chat
- Group chat and direct message support
"""

import asyncio
import os
import logging
import re
import time
import traceback
from contextlib import asynccontextmanager, suppress
from typing import Dict, List, Optional
from collections import defaultdict, OrderedDict

from telegram import Update, BotCommand
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes,
)
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest

from dotenv import load_dotenv

from formatting import markdown_to_html, split_for_send
from storage import HistoryStore
from llm import get_llm_provider, Message, BaseLLM
from llm.providers import HOSTED_PROVIDERS
from tools import (
    fetch_url,
    extract_urls,
    get_video_info,
    is_youtube_url,
    format_video_info,
    search_web,
    format_search_results,
)

# Load environment variables
load_dotenv()

# Configuration
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic").lower()
LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL")
LLM_BASE_URL = os.getenv("LLM_BASE_URL")
SEARCH_ENGINE = os.getenv("SEARCH_ENGINE", "tavily").lower()
ENABLE_TOOLS = os.getenv("ENABLE_TOOLS", "true").strip().lower() not in ("false", "0", "no")
DB_PATH = os.getenv("DB_PATH", "history.db")


class _RedactTokenFilter(logging.Filter):
    """
    Scrub the bot token out of log records.

    python-telegram-bot talks to api.telegram.org/bot<TOKEN>/..., and httpx logs
    the full URL at INFO. That wrote the token in plaintext into every line of
    bot.log.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if not TELEGRAM_TOKEN:
            return True

        try:
            rendered = record.getMessage()
        except Exception:
            return True

        if TELEGRAM_TOKEN in rendered:
            record.msg = rendered.replace(TELEGRAM_TOKEN, "<TELEGRAM_TOKEN>")
            record.args = ()

        # The formatter renders record.exc_info independently of record.msg, so
        # scrubbing the message alone still leaks the token through any
        # traceback -- and handle_message and error_handler both log with
        # exc_info. Pre-render the traceback here and scrub that text; setting
        # exc_text makes the formatter reuse it instead of re-rendering.
        if record.exc_info:
            if record.exc_text is None:
                record.exc_text = "".join(
                    traceback.format_exception(*record.exc_info)
                ).rstrip("\n")
            record.exc_text = record.exc_text.replace(TELEGRAM_TOKEN, "<TELEGRAM_TOKEN>")

        return True


# Configure logging
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
for _handler in logging.getLogger().handlers:
    _handler.addFilter(_RedactTokenFilter())
# Belt and braces: these per-request lines are noise as well as a leak.
logging.getLogger("httpx").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

def _parse_int(var_name: str, default: int, minimum: Optional[int] = None) -> int:
    """
    Parse a numeric setting, falling back to the default on anything malformed.

    Same fail-soft principle as _parse_id_set: a stray character in one env var
    shouldn't crash the process at import, before logging is useful and before
    the token check runs.

    Args:
        var_name: Environment variable to read
        default: Value to use when unset or unparseable
        minimum: Optional floor; values below it are raised to it

    Returns:
        The parsed integer
    """
    raw = os.getenv(var_name)
    if raw is None or not raw.strip():
        return default

    try:
        value = int(raw.strip())
    except ValueError:
        logger.error(
            f"{var_name}={raw!r} is not a whole number -- falling back to {default}"
        )
        return default

    if minimum is not None and value < minimum:
        logger.warning(f"{var_name}={value} is below the minimum {minimum} -- using {minimum}")
        return minimum
    return value


def _parse_id_set(var_name: str) -> set:
    """
    Parse a comma-separated allowlist of Telegram IDs.

    A malformed entry used to raise at import and take the whole bot down.
    Skipping it instead fails closed -- that ID simply isn't allowed -- so a
    typo costs one group its access rather than the entire service.

    Args:
        var_name: Environment variable to read

    Returns:
        Set of integer IDs; malformed entries are logged and dropped
    """
    ids = set()
    for raw in os.getenv(var_name, "").split(","):
        entry = raw.strip()
        if not entry:
            continue
        try:
            ids.add(int(entry))
        except ValueError:
            logger.error(
                f"{var_name} contains a malformed ID {entry!r} -- ignoring it. "
                f"That chat will NOT be allowed until the value is corrected."
            )
    return ids


# Numeric settings, parsed after the logger exists so failures are reportable.
# Exchanges remembered per chat: a user message plus everything answering it.
MAX_HISTORY_TURNS = _parse_int("MAX_HISTORY_TURNS", 30, minimum=1)
if os.getenv("MAX_HISTORY_MESSAGES"):
    logger.warning(
        "MAX_HISTORY_MESSAGES is no longer used; set MAX_HISTORY_TURNS instead "
        f"(currently {MAX_HISTORY_TURNS} exchanges)"
    )
# Recent exchanges that keep their tool calls and results verbatim. Older ones
# keep only the question and the answer, since page dumps dominate the prompt.
FULL_TOOL_TURNS = 3
RATE_LIMIT_PER_MINUTE = _parse_int("RATE_LIMIT_PER_MINUTE", 12, minimum=0)
LLM_MAX_RETRIES = _parse_int("LLM_MAX_RETRIES", 3, minimum=1)
MAX_CONCURRENT_UPDATES = _parse_int("MAX_CONCURRENT_UPDATES", 16, minimum=1)
MAX_YOUTUBE_LINKS = _parse_int("MAX_YOUTUBE_LINKS", 3, minimum=1)
# Chats held in the in-memory cache. Beyond this the oldest are dropped; they
# reload from SQLite on next use, so eviction costs a read, never data.
MAX_CACHED_CHATS = _parse_int("MAX_CACHED_CHATS", 500, minimum=1)

# Access control
ALLOWED_USERS = _parse_id_set("ALLOWED_USERS")
ALLOWED_GROUPS = _parse_id_set("ALLOWED_GROUPS")

# In-memory working set, backed by `store`. Populated lazily per chat.
# Ordered so the least recently used chat can be evicted; it is a cache, so a
# dropped entry just reloads from SQLite.
# Structure: {chat_id: [Message, Message, ...]}
conversation_history: "OrderedDict[int, List[Message]]" = OrderedDict()

# Serialises turns within a chat. Without this, two messages arriving together
# interleave their appends and corrupt the tool call/result ordering.
_chat_locks: Dict[int, asyncio.Lock] = defaultdict(asyncio.Lock)

# Sliding window of request timestamps per user, for rate limiting.
_user_requests: Dict[int, List[float]] = defaultdict(list)

# Last time each user was told they were rate limited, so we warn once a window.
_rate_limit_warned: Dict[int, float] = {}

# Initialize LLM provider
llm: BaseLLM = None
store: HistoryStore = None


def initialize_storage():
    """Open the history store."""
    global store
    # Switching to either hosted preset must not replay another provider's
    # chat backlog or tool results. Keep existing deployments on DB_PATH.
    path = DB_PATH
    if LLM_PROVIDER in HOSTED_PROVIDERS and path not in ("", ":memory:"):
        path = f"{path}.{LLM_PROVIDER}.db"
    store = HistoryStore(path)


def initialize_llm():
    """Initialize the LLM provider based on environment variables."""
    global llm

    options = {}
    if LLM_PROVIDER not in HOSTED_PROVIDERS:
        if not LLM_API_KEY:
            raise ValueError("LLM_API_KEY environment variable is required")
        defaults = {"anthropic": "claude-sonnet-5", "openai": "gpt-4o"}
        model = LLM_MODEL or defaults.get(LLM_PROVIDER, os.getenv("LLM_MODEL", "gpt-4o"))
        options = dict(api_key=LLM_API_KEY, model=model, base_url=LLM_BASE_URL)

    llm = get_llm_provider(LLM_PROVIDER, supports_tools=ENABLE_TOOLS, **options)
    logger.info(f"Initialized LLM provider: {LLM_PROVIDER} with model: {llm.model} (tools: {ENABLE_TOOLS})")

    # Log access control settings
    if ALLOWED_USERS or ALLOWED_GROUPS:
        logger.info(f"Access control enabled - Allowed users: {ALLOWED_USERS}, Allowed groups: {ALLOWED_GROUPS}")
    else:
        logger.info("Access control disabled - Bot is public")


# Define tools for LLM function calling
TOOLS = [
    {
        "name": "search_web",
        "description": "Search the web for information. Use this when you need to find current information, verify facts, or answer questions that require up-to-date knowledge.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query"
                }
            },
            "required": ["query"],
            "additionalProperties": False
        }
    },
    {
        "name": "fetch_url",
        "description": "Fetch and extract content from a web page URL. Use this to read articles, documentation, or any web page content.",
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The URL to fetch"
                }
            },
            "required": ["url"],
            "additionalProperties": False
        }
    },
    {
        "name": "get_youtube_info",
        "description": "Get information and transcript from a YouTube video. Use this when the user shares a YouTube link or asks about a video.",
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The YouTube video URL"
                }
            },
            "required": ["url"],
            "additionalProperties": False
        }
    },
]


def execute_tool(tool_name: str, arguments: Dict) -> str:
    """
    Execute a tool and return the result as a string.

    Args:
        tool_name: Name of the tool to execute
        arguments: Tool arguments

    Returns:
        Tool execution result as a string
    """
    try:
        if tool_name == "search_web":
            query = arguments.get("query")
            # Default to 5 results if not specified
            max_results = 5
            result = search_web(query, max_results, SEARCH_ENGINE)
            return format_search_results(result)

        elif tool_name == "fetch_url":
            url = arguments.get("url")
            result = fetch_url(url)
            if result["success"]:
                return f"**{result['title']}**\n\nURL: {result['url']}\n\n{result['content']}"
            else:
                return f"Error fetching URL: {result.get('error', 'Unknown error')}"

        elif tool_name == "get_youtube_info":
            url = arguments.get("url")
            result = get_video_info(url)
            return format_video_info(result)

        else:
            return f"Unknown tool: {tool_name}"

    except Exception as e:
        logger.error(f"Error executing tool {tool_name}: {e}")
        return f"Error executing {tool_name}: {str(e)}"


def _trim_history(history: List[Message]) -> List[Message]:
    """
    Keep the last MAX_HISTORY_TURNS exchanges, dropping old tool traffic.

    Counts exchanges rather than messages: one web lookup can add half a dozen
    messages, so a message budget let a single search evict real conversation.

    Tool calls and their results are only ever kept or dropped together. Both
    providers reject one without the other: OpenAI wants every tool message
    preceded by its tool_calls, Anthropic wants every tool_result paired with
    its tool_use. Working in whole exchanges guarantees that, and the current
    one is always kept intact however long its tool loop gets.

    Args:
        history: Full message list for a chat

    Returns:
        Trimmed message list, system messages preserved
    """
    system_messages = [msg for msg in history if msg.role == "system"]
    rest = [msg for msg in history if msg.role != "system"]

    starts = [i for i, msg in enumerate(rest) if msg.role == "user"]
    if not starts:
        return system_messages + rest

    # Anything before the first user message has lost its question; leave it out.
    turns = [rest[start:end] for start, end in zip(starts, starts[1:] + [len(rest)])]
    turns = turns[-MAX_HISTORY_TURNS:]

    kept = []
    for age, turn in enumerate(reversed(turns)):
        if age >= FULL_TOOL_TURNS:
            turn = [msg for msg in turn if msg.role != "tool" and not msg.tool_calls]
        kept.append(turn)

    return system_messages + [msg for turn in reversed(kept) for msg in turn]


def get_history(chat_id: int) -> List[Message]:
    """
    Get conversation history for a chat, loading it from disk on first use.

    Args:
        chat_id: Telegram chat ID

    Returns:
        List of messages
    """
    if chat_id not in conversation_history:
        conversation_history[chat_id] = store.load(chat_id) if store else []
        _evict_stale_state()
    conversation_history.move_to_end(chat_id)
    return conversation_history[chat_id]


def recover_history(chat_id: int):
    """
    Retry a history load that failed earlier, keeping what was said since.

    Until this succeeds the chat runs from memory alone and nothing is saved,
    because saving would overwrite the history that couldn't be read. Call it
    between turns, holding the chat lock.
    """
    if not store or not store.is_unread(chat_id):
        return

    stored = store.load(chat_id)
    if store.is_unread(chat_id):
        return

    recent = conversation_history.get(chat_id, [])
    if stored:
        recent = [msg for msg in recent if msg.role != "system"]
    set_history(chat_id, _trim_history(stored + recent))
    logger.info(f"Recovered saved history for chat {chat_id}")


def _evict_stale_state():
    """
    Bound the per-chat and per-user dictionaries.

    All three grow one entry per distinct chat or user and nothing ever removed
    them, so a long-lived deployment leaked memory indefinitely.
    """
    while len(conversation_history) > MAX_CACHED_CHATS:
        evicted, _ = conversation_history.popitem(last=False)
        logger.debug(f"Evicted chat {evicted} from the history cache")

    # Users whose rate-limit window has fully drained.
    for user_id in [uid for uid, hits in _user_requests.items() if not hits]:
        del _user_requests[user_id]

    # Locks nobody holds or is waiting on. Safe because acquiring one is a
    # dict lookup immediately followed by `async with`, with no await between,
    # so no coroutine can be holding a reference to an unlocked lock here.
    for chat_id in [cid for cid, lock in _chat_locks.items() if not lock.locked()]:
        if chat_id not in conversation_history:
            del _chat_locks[chat_id]


def add_to_history(chat_id: int, message: Message):
    """
    Add a message to conversation history and persist it.

    Args:
        chat_id: Telegram chat ID
        message: Message to add
    """
    set_history(chat_id, _trim_history(get_history(chat_id) + [message]))


def set_history(chat_id: int, messages: List[Message]):
    """Replace a chat's history, in memory and on disk."""
    conversation_history[chat_id] = messages
    if store:
        store.replace(chat_id, messages)


def is_rate_limited(user_id: int) -> bool:
    """
    Check and record a request against the per-user sliding window.

    Args:
        user_id: Telegram user ID

    Returns:
        True if the user is over RATE_LIMIT_PER_MINUTE and should be refused
    """
    if RATE_LIMIT_PER_MINUTE <= 0:
        return False

    now = time.monotonic()
    recent = _user_requests[user_id]
    recent[:] = [t for t in recent if now - t < 60]

    if len(recent) >= RATE_LIMIT_PER_MINUTE:
        return True

    recent.append(now)
    return False


def should_warn_rate_limit(user_id: int) -> bool:
    """
    Whether to tell this user they're rate limited, at most once per window.

    Replying to every refused message turns inbound spam into outbound spam:
    120 messages a minute at a limit of 12 means 108 replies, which blows past
    Telegram's own per-chat send limits and can get the bot restricted.
    """
    now = time.monotonic()
    last_warned = _rate_limit_warned.get(user_id)
    if last_warned is not None and now - last_warned < 60:
        return False
    _rate_limit_warned[user_id] = now
    return True


def is_authorized(chat_id: int, user_id: int) -> bool:
    """
    Whether this chat/user may use the bot.

    Gated on the chat ID's sign: negative IDs are groups and check
    ALLOWED_GROUPS, positive IDs are DMs and check ALLOWED_USERS. Both lists
    empty means the bot is public.
    """
    if not (ALLOWED_USERS or ALLOWED_GROUPS):
        return True
    if chat_id < 0:
        return chat_id in ALLOWED_GROUPS
    return user_id in ALLOWED_USERS


@asynccontextmanager
async def typing_action(context: ContextTypes.DEFAULT_TYPE, chat_id: int):
    """
    Keep the "typing..." indicator alive for the whole turn.

    Telegram clears it after ~5s, so a single send at the start leaves the chat
    looking dead through a multi-step tool loop.
    """
    async def keep_alive():
        while True:
            try:
                await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
            except Exception as e:  # never let the indicator kill the turn
                logger.debug(f"Could not send chat action: {e}")
            await asyncio.sleep(4)

    task = asyncio.create_task(keep_alive())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


# Provider SDKs raise their own connection/timeout types, none of which subclass
# the builtin ConnectionError or TimeoutError. Matching on class name across the
# MRO covers openai and anthropic (both expose APIConnectionError /
# APITimeoutError) as well as the httpx errors underneath them, without
# importing SDKs that may not be installed.
_CONNECTION_ERROR_NAMES = frozenset({
    "APIConnectionError",
    "APITimeoutError",
    "APIConnectionTimeoutError",
    "ConnectError",
    "ConnectTimeout",
    "ReadTimeout",
    "WriteTimeout",
    "PoolTimeout",
    "TimeoutException",
    "RemoteProtocolError",
    "ReadError",
})


def _status_code(exc: Exception) -> Optional[int]:
    """Pull an HTTP status off an SDK exception, if it carries one."""
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status if isinstance(status, int) else None


def _is_connection_error(exc: Exception) -> bool:
    """Whether an exception represents a transport failure rather than a reply."""
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    return any(cls.__name__ in _CONNECTION_ERROR_NAMES for cls in type(exc).__mro__)


def _is_retryable(exc: Exception) -> bool:
    """Whether an LLM call failure is worth retrying (429s and 5xx, not 4xx)."""
    status = _status_code(exc)
    if status is not None:
        return status in (408, 429) or status >= 500
    return _is_connection_error(exc)


async def generate_with_retry(messages: List[Message], tools: Optional[List[Dict]]):
    """
    Call the LLM off the event loop, retrying transient failures.

    The provider SDKs are synchronous, so a bare call blocks every other chat
    for the duration of the request.
    """
    # Clamp: LLM_MAX_RETRIES=0 reads as "don't retry", but an empty range would
    # skip the call entirely and return None, which blows up on response.tool_calls.
    attempts = max(1, LLM_MAX_RETRIES)

    delay = 1.0
    for attempt in range(1, attempts + 1):
        try:
            return await asyncio.to_thread(
                llm.generate,
                messages=messages,
                tools=tools,
                max_tokens=4096,
                temperature=0.7,
            )
        except Exception as e:
            if attempt >= attempts or not _is_retryable(e):
                raise
            logger.warning(
                f"LLM call failed ({type(e).__name__}: {e}); "
                f"retry {attempt}/{attempts - 1} in {delay:.0f}s"
            )
            await asyncio.sleep(delay)
            delay *= 2

    # Unreachable: the loop either returns or raises. Here so a future edit that
    # changes the range can't silently reintroduce the None return.
    raise RuntimeError("generate_with_retry exhausted its loop without returning")


def describe_error(exc: Exception) -> str:
    """
    Turn an exception into something a chat user can act on.

    Deliberately coarse: enough to tell "my key is wrong" from "try again in a
    minute", without echoing provider payloads that may contain credentials.
    """
    status = _status_code(exc)

    if status in (401, 403):
        return "the model API rejected my credentials. The bot owner needs to check the API key."
    if status == 429:
        return "I'm being rate limited by the model API. Please try again shortly."
    if status is not None and status >= 500:
        return "the model API is having trouble right now. Please try again shortly."
    if _is_connection_error(exc):
        return "I couldn't reach the model API. Please try again shortly."
    return f"something went wrong ({type(exc).__name__}). The bot owner can check the logs."


async def send_reply(message, text: str):
    """
    Send a reply, split to fit Telegram and rendered as HTML.

    Falls back to plain text if the model produced Markdown that survives
    conversion but still trips Telegram's HTML parser -- better a plain message
    than no message.
    """
    for chunk in split_for_send(text):
        try:
            await message.reply_text(markdown_to_html(chunk), parse_mode=ParseMode.HTML)
        except BadRequest as e:
            logger.warning(f"HTML send rejected ({e}); resending as plain text")
            await message.reply_text(chunk)


def should_respond(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    """
    Determine if the bot should respond to a message.

    In direct chats: respond to all messages
    In group chats: respond only when mentioned

    Args:
        update: Telegram update
        context: Bot context

    Returns:
        True if bot should respond, False otherwise
    """
    message = update.message

    # Always respond to direct messages
    if message.chat.type == "private":
        return True

    # In groups, check if bot is mentioned
    bot_username = context.bot.username
    if message.text:
        # Check for @botname mention
        if f"@{bot_username}" in message.text:
            return True

    # Check if message is a reply to the bot
    if message.reply_to_message and message.reply_to_message.from_user.id == context.bot.id:
        return True

    return False


def extract_user_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> str:
    """
    Extract the user's message, handling replies and forwarded messages.

    Args:
        update: Telegram update
        context: Bot context

    Returns:
        Extracted message text
    """
    message = update.message
    parts = []

    # Handle forwarded message. Bot API 7.0 replaced forward_from /
    # forward_from_chat with the single forward_origin attribute.
    if getattr(message, "forward_origin", None):
        parts.append("[Forwarded message]")

    # Handle reply to another message
    if message.reply_to_message:
        replied_text = message.reply_to_message.text or message.reply_to_message.caption or "[No text]"
        parts.append(f"[Replying to: {replied_text}]")

    # Get the actual message text
    text = message.text or message.caption or ""

    # Remove bot mention from group messages
    if message.chat.type != "private":
        bot_username = context.bot.username
        text = text.replace(f"@{bot_username}", "").strip()

    parts.append(text)

    return "\n".join(parts)


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Handle incoming messages.

    Args:
        update: Telegram update
        context: Bot context
    """
    try:
        if not should_respond(update, context):
            return

        chat_id = update.message.chat_id
        user_id = update.effective_user.id

        if not is_authorized(chat_id, user_id):
            logger.warning(f"Unauthorized access attempt: chat={chat_id} user={user_id}")
            return

        user_message = extract_user_message(update, context)

        if not user_message.strip():
            return

        if is_rate_limited(user_id):
            logger.warning(f"Rate limited user {user_id}")
            # Warn once per window; see should_warn_rate_limit.
            if should_warn_rate_limit(user_id):
                await update.message.reply_text(
                    f"You're sending messages faster than I can keep up "
                    f"(limit is {RATE_LIMIT_PER_MINUTE}/minute). Give me a moment."
                )
            return

        logger.info(f"Chat {chat_id}: User message: {user_message[:100]}...")

        # One turn at a time per chat, so concurrent messages can't interleave
        # their history writes and split a tool call from its result.
        async with _chat_locks[chat_id], typing_action(context, chat_id):
            await run_turn(update, context, chat_id, user_message)

    except Exception as e:
        logger.error(
            f"Error handling message: {type(e).__name__}: {e}", exc_info=True
        )
        with suppress(Exception):
            await update.message.reply_text(f"Sorry, {describe_error(e)}")


def build_system_prompt() -> str:
    """
    Describe the bot to the model, as it is configured right now.

    Includes what the model can't infer: that this chat's history is persisted.
    Without being told, models answer "I have no memory between sessions" while
    looking straight at messages from last week.
    """
    # Only advertise tools the model can actually reach, otherwise it promises
    # searches it has no way to run.
    if llm.supports_tool_calling():
        capabilities = (
            "You can search the web, fetch web pages, and analyze YouTube videos. "
            "When asked to verify claims, provide context, suggest alternatives, or explain simply, "
            "use the available tools to gather accurate information. "
        )
    else:
        capabilities = (
            "You have no tools available and cannot browse the web, so answer from your own "
            "knowledge and say plainly when something may be out of date or unverifiable. "
        )

    # Lead with what it does remember: stressing the limits first made the model
    # answer "do you remember our earlier conversations?" with "No".
    memory = (
        "You remember this chat: its recent messages are saved, survive restarts, and are "
        "included in every request. The messages that follow are your conversation so far, "
        "even if parts of it happened days ago. If asked whether you remember earlier "
        "conversations, say yes and mention what you recall from those messages; if there are "
        "none before the question, say this chat has no saved history yet. "
        "If something isn't there, say you don't have it rather than guessing; the oldest "
        "exchanges are dropped over time. Only if it's relevant, explain that other chats are "
        "separate, that in groups you only see messages addressed to you, and that /clear "
        "erases this chat's history. "
    )

    return (
        "You are a helpful AI assistant in a Telegram chat. "
        + capabilities
        + memory
        + "Be concise but thorough in your responses."
    )


def messages_for_request(chat_id: int) -> List[Message]:
    """
    Build the message list for an LLM call: a current system prompt plus history.

    The system message saved with a chat is frozen at whatever it said when the
    chat began, so it goes stale when the prompt or ENABLE_TOOLS changes.
    """
    return [Message(role="system", content=build_system_prompt())] + [
        msg for msg in get_history(chat_id) if msg.role != "system"
    ]


async def run_turn(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    chat_id: int,
    user_message: str,
):
    """
    Run one full exchange: build the user turn, loop over tools, send a reply.

    Args:
        update: Telegram update
        context: Bot context
        chat_id: Telegram chat ID
        user_message: Extracted user text
    """
    recover_history(chat_id)

    # Seed the chat with a system message. The stored copy only marks the chat as
    # started; messages_for_request() sends a freshly built one every time.
    if not get_history(chat_id):
        add_to_history(chat_id, Message(role="system", content=build_system_prompt()))

    # Resolve YouTube links eagerly so the transcript is available without
    # spending a tool round-trip. This is folded into the user's own turn
    # rather than injected as a synthetic assistant message: two links in
    # one message used to produce two consecutive assistant turns, which
    # Anthropic rejects.
    # Deduplicated and capped: one message can carry arbitrarily many links, and
    # each lookup is a yt-dlp extraction plus a transcript fetch taking seconds,
    # run while holding this chat's lock. Unbounded, a single paste stalls the
    # chat for minutes and balloons the prompt by ~2.3 KB per link, forever,
    # since the turn is persisted and replayed until trimmed.
    youtube_urls = list(dict.fromkeys(
        url for url in extract_urls(user_message) if is_youtube_url(url)
    ))
    skipped = len(youtube_urls) - MAX_YOUTUBE_LINKS
    youtube_urls = youtube_urls[:MAX_YOUTUBE_LINKS]

    turn_parts = [user_message]
    if youtube_urls:
        # Independent lookups, so fetch them concurrently rather than serially.
        infos = await asyncio.gather(
            *(asyncio.to_thread(get_video_info, url) for url in youtube_urls),
            return_exceptions=True,
        )
        for yt_url, info in zip(youtube_urls, infos):
            if isinstance(info, Exception):
                logger.warning(f"YouTube lookup failed for {yt_url}: {info}")
                continue
            turn_parts.append(f"[YouTube video info]\n{format_video_info(info)}")

    if skipped > 0:
        logger.info(f"Chat {chat_id}: skipped {skipped} YouTube link(s) over the cap")
        turn_parts.append(
            f"[{skipped} further YouTube link(s) in this message were not fetched; "
            f"ask about them one at a time.]"
        )

    history_before = list(get_history(chat_id))
    add_to_history(chat_id, Message(role="user", content="\n\n".join(turn_parts)))
    try:
        await answer_turn(update, chat_id)
    finally:
        # No final answer (API error, tool cap, shutdown mid-turn): forget the
        # attempt, so resending doesn't stack unanswered copies of the question.
        # An answer Telegram failed to deliver is still saved and is kept.
        last = get_history(chat_id)[-1]
        if last.role != "assistant" or last.tool_calls:
            set_history(chat_id, history_before)


async def answer_turn(update: Update, chat_id: int):
    """
    Get the model's answer to the latest user message, running tools as asked.

    Args:
        update: Telegram update
        chat_id: Telegram chat ID
    """
    # Tool loop: keep going while the model asks for tools, up to a cap.
    max_iterations = 5
    replied = False

    for iteration in range(1, max_iterations + 1):
        response = await generate_with_retry(
            messages=messages_for_request(chat_id),
            tools=TOOLS if llm.supports_tool_calling() else None,
        )

        if response.tool_calls:
            logger.info(
                f"Chat {chat_id}: iteration {iteration}, "
                f"LLM requested {len(response.tool_calls)} tool call(s)"
            )

            # Record the assistant turn verbatim (including the tool calls),
            # then answer each one keyed by its id. Providers need both
            # halves to reconstruct a valid exchange.
            add_to_history(chat_id, Message(
                role="assistant",
                content=response.content or "",
                tool_calls=response.tool_calls,
            ))

            for tool_call in response.tool_calls:
                logger.info(
                    f"Chat {chat_id}: executing {tool_call.name} "
                    f"with args {tool_call.arguments}"
                )
                result = await asyncio.to_thread(
                    execute_tool, tool_call.name, tool_call.arguments
                )
                add_to_history(chat_id, Message(
                    role="tool",
                    content=result,
                    tool_call_id=tool_call.id,
                    name=tool_call.name,
                ))

            continue

        if response.content:
            add_to_history(chat_id, Message(role="assistant", content=response.content))
            await send_reply(update.message, response.content)
            logger.info(f"Chat {chat_id}: Sent response ({len(response.content)} chars)")
        else:
            await update.message.reply_text(
                "I'm not sure how to respond. Could you rephrase your question?"
            )

        replied = True
        break

    if not replied:
        # Still calling tools when the cap was hit. Tracked separately from
        # the success path so a slow-but-successful run can't send both a
        # real answer and an error.
        logger.warning(
            f"Chat {chat_id}: hit max_iterations ({max_iterations}) without a final answer"
        )
        await update.message.reply_text(
            "I couldn't finish looking that up. Please try again or narrow the question."
        )


# Registered with Telegram so they appear in the client's command menu.
BOT_COMMANDS = [
    BotCommand("start", "What this bot can do"),
    BotCommand("help", "Show usage and available commands"),
    BotCommand("clear", "Forget this chat's conversation history"),
    BotCommand("chatid", "Show chat and user IDs (whitelisted users only)"),
]

_HELP_TEXT = (
    "Hello! I'm an AI assistant powered by LLMs.\n\n"
    "I can:\n"
    "- Answer questions and have conversations\n"
    "- Search the web for information\n"
    "- Fetch and analyze web pages\n"
    "- Extract information from YouTube videos\n"
    "- Verify claims and provide context\n\n"
    "In direct messages, just send me a message.\n"
    "In groups, mention me with @botname to get my attention.\n\n"
    "Commands:\n"
    "/start - this message\n"
    "/help - this message\n"
    "/clear - forget this chat's history\n"
    "/chatid - show chat and user IDs\n\n"
    "These are phrases, not commands - just say them:\n"
    "• 'verify claims' - fact-check statements\n"
    "• 'provide context' - get background info\n"
    "• 'suggest alternatives' - explore different explanations\n"
    "• 'explain simply' or 'eli5' - simplify complex topics"
)


def _command_allowed(update: Update) -> bool:
    """
    Access control and rate limiting for command handlers.

    Commands used to bypass both, so with an allowlist configured a stranger
    could still get /start's capability blurb and, worse, run /clear -- which
    now destroys persisted history rather than a throwaway memory buffer.
    """
    chat_id = update.message.chat_id
    user_id = update.effective_user.id

    if not is_authorized(chat_id, user_id):
        logger.warning(f"Unauthorized command: chat={chat_id} user={user_id}")
        return False
    if is_rate_limited(user_id):
        logger.warning(f"Rate limited command from user {user_id}")
        return False
    return True


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /start command."""
    if not _command_allowed(update):
        return
    await update.message.reply_text(_HELP_TEXT)


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /help command."""
    if not _command_allowed(update):
        return
    await update.message.reply_text(_HELP_TEXT)


async def clear_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /clear command to clear conversation history."""
    if not _command_allowed(update):
        return

    chat_id = update.message.chat_id

    # Take the same lock a turn takes. Otherwise a /clear landing mid-tool-loop
    # wipes the assistant turn that requested a tool while its result is still
    # in flight; the result then gets appended to an empty history and the next
    # request carries a tool_result with no matching tool_use, which both
    # providers reject with a 400 that wedges the chat.
    async with _chat_locks[chat_id]:
        conversation_history.pop(chat_id, None)
        if store:
            store.clear(chat_id)

    await update.message.reply_text("Conversation history cleared!")


async def chatid_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Handle /chatid command to show chat and user IDs.
    Only responds to whitelisted users for security.
    Bypasses group access control to allow discovery of new group IDs.
    """
    user_id = update.effective_user.id
    chat_id = update.message.chat_id

    # Security: Only respond to whitelisted users
    if ALLOWED_USERS and user_id not in ALLOWED_USERS:
        logger.warning(f"Unauthorized /chatid attempt by user {user_id}")
        return

    # Determine chat type
    chat_type = update.message.chat.type
    chat_type_display = {
        "private": "Direct Message",
        "group": "Group",
        "supergroup": "Supergroup",
        "channel": "Channel"
    }.get(chat_type, chat_type.capitalize())

    response = (
        f"📋 Chat Information\n\n"
        f"Chat ID: `{chat_id}`\n"
        f"Your User ID: `{user_id}`\n"
        f"Chat Type: {chat_type_display}"
    )

    await update.message.reply_text(response, parse_mode="Markdown")


async def error_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle errors."""
    logger.error(f"Update {update} caused error {context.error}", exc_info=context.error)


async def _post_init(application: Application):
    """Publish the command list so clients show a command menu."""
    try:
        await application.bot.set_my_commands(BOT_COMMANDS)
    except Exception as e:
        logger.warning(f"Could not register bot commands: {e}")


def main():
    """Start the bot."""
    if not TELEGRAM_TOKEN:
        raise ValueError("TELEGRAM_TOKEN environment variable is required")

    initialize_storage()
    initialize_llm()

    # Create application
    # Without concurrent_updates, python-telegram-bot awaits each update in turn
    # (SimpleUpdateProcessor defaults to max_concurrent_updates=1), so one slow
    # tool loop blocks every other chat no matter how much work is offloaded to
    # threads. Per-chat locking still serialises turns within a single chat.
    application = (
        Application.builder()
        .token(TELEGRAM_TOKEN)
        .concurrent_updates(MAX_CONCURRENT_UPDATES)
        .post_init(_post_init)
        .build()
    )

    # Add handlers
    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("clear", clear_command))
    application.add_handler(CommandHandler("chatid", chatid_command))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    application.add_error_handler(error_handler)

    # Start bot
    logger.info("Starting bot...")
    application.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
