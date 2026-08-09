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
import json
import re
import time
from contextlib import asynccontextmanager, suppress
from typing import Dict, List, Optional
from collections import defaultdict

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

from formatting import markdown_to_html, split_message
from storage import HistoryStore
from llm import get_llm_provider, Message, BaseLLM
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
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "20"))
ENABLE_TOOLS = os.getenv("ENABLE_TOOLS", "true").strip().lower() not in ("false", "0", "no")
DB_PATH = os.getenv("DB_PATH", "history.db")
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "12"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "3"))


class _RedactTokenFilter(logging.Filter):
    """
    Scrub the bot token out of log records.

    python-telegram-bot talks to api.telegram.org/bot<TOKEN>/..., and httpx logs
    the full URL at INFO. That wrote the token in plaintext into every line of
    bot.log.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if TELEGRAM_TOKEN:
            try:
                rendered = record.getMessage()
            except Exception:
                return True
            if TELEGRAM_TOKEN in rendered:
                record.msg = rendered.replace(TELEGRAM_TOKEN, "<TELEGRAM_TOKEN>")
                record.args = ()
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


# Access control
ALLOWED_USERS = _parse_id_set("ALLOWED_USERS")
ALLOWED_GROUPS = _parse_id_set("ALLOWED_GROUPS")

# In-memory working set, backed by `store`. Populated lazily per chat.
# Structure: {chat_id: [Message, Message, ...]}
conversation_history: Dict[int, List[Message]] = {}

# Serialises turns within a chat. Without this, two messages arriving together
# interleave their appends and corrupt the tool call/result ordering.
_chat_locks: Dict[int, asyncio.Lock] = defaultdict(asyncio.Lock)

# Sliding window of request timestamps per user, for rate limiting.
_user_requests: Dict[int, List[float]] = defaultdict(list)

# Initialize LLM provider
llm: BaseLLM = None
store: HistoryStore = None


def initialize_storage():
    """Open the history store."""
    global store
    store = HistoryStore(DB_PATH)


def initialize_llm():
    """Initialize the LLM provider based on environment variables."""
    global llm

    if not LLM_API_KEY:
        raise ValueError("LLM_API_KEY environment variable is required")

    # Set default models if not specified
    if not LLM_MODEL:
        if LLM_PROVIDER == "anthropic":
            model = "claude-sonnet-5"
        elif LLM_PROVIDER == "openai":
            model = "gpt-4o"
        else:
            model = os.getenv("LLM_MODEL", "gpt-4o")
    else:
        model = LLM_MODEL

    # Kill switch for deployments whose OpenAI-compatible endpoint implements
    # function calling badly. Prefer flipping this over editing code.
    supports_tools = ENABLE_TOOLS

    llm = get_llm_provider(
        provider=LLM_PROVIDER,
        api_key=LLM_API_KEY,
        model=model,
        base_url=LLM_BASE_URL,
        supports_tools=supports_tools,
    )

    logger.info(f"Initialized LLM provider: {LLM_PROVIDER} with model: {model} (tools: {supports_tools})")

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
    Trim history to MAX_HISTORY_MESSAGES without breaking tool call linkage.

    A naive tail slice can cut between an assistant turn that requested tools
    and the tool results answering it. Both providers reject that: OpenAI wants
    every tool message preceded by its tool_calls, Anthropic wants every
    tool_result paired with its tool_use. So the window is always advanced to
    begin on a real user turn. If the budget is too small to hold even one
    complete turn, the whole current turn is kept and the budget is exceeded --
    an over-long request beats a malformed one.

    Args:
        history: Full message list for a chat

    Returns:
        Trimmed message list, system messages preserved
    """
    system_messages = [msg for msg in history if msg.role == "system"]
    rest = [msg for msg in history if msg.role != "system"]

    budget = max(1, MAX_HISTORY_MESSAGES - len(system_messages))
    if len(rest) <= budget:
        return system_messages + rest

    window = rest[-budget:]
    start = next((i for i, msg in enumerate(window) if msg.role == "user"), None)
    if start is not None:
        window = window[start:]
    else:
        # The window landed entirely inside a tool exchange. Fall back to the
        # start of the current turn so no tool result is left orphaned.
        last_user = max(
            (i for i, msg in enumerate(rest) if msg.role == "user"), default=0
        )
        window = rest[last_user:]

    return system_messages + window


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
    return conversation_history[chat_id]


def add_to_history(chat_id: int, message: Message):
    """
    Add a message to conversation history and persist it.

    Args:
        chat_id: Telegram chat ID
        message: Message to add
    """
    history = get_history(chat_id)
    history.append(message)
    conversation_history[chat_id] = _trim_history(history)
    if store:
        store.replace(chat_id, conversation_history[chat_id])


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


def _is_retryable(exc: Exception) -> bool:
    """Whether an LLM call failure is worth retrying (429s and 5xx, not 4xx)."""
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is not None:
        return status == 408 or status == 429 or status >= 500
    return isinstance(exc, (TimeoutError, ConnectionError))


async def generate_with_retry(messages: List[Message], tools: Optional[List[Dict]]):
    """
    Call the LLM off the event loop, retrying transient failures.

    The provider SDKs are synchronous, so a bare call blocks every other chat
    for the duration of the request.
    """
    delay = 1.0
    for attempt in range(1, LLM_MAX_RETRIES + 1):
        try:
            return await asyncio.to_thread(
                llm.generate,
                messages=messages,
                tools=tools,
                max_tokens=4096,
                temperature=0.7,
            )
        except Exception as e:
            if attempt == LLM_MAX_RETRIES or not _is_retryable(e):
                raise
            logger.warning(
                f"LLM call failed ({type(e).__name__}: {e}); "
                f"retry {attempt}/{LLM_MAX_RETRIES - 1} in {delay:.0f}s"
            )
            await asyncio.sleep(delay)
            delay *= 2


def describe_error(exc: Exception) -> str:
    """
    Turn an exception into something a chat user can act on.

    Deliberately coarse: enough to tell "my key is wrong" from "try again in a
    minute", without echoing provider payloads that may contain credentials.
    """
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)

    if status == 401 or status == 403:
        return "the model API rejected my credentials. The bot owner needs to check the API key."
    if status == 429:
        return "I'm being rate limited by the model API. Please try again shortly."
    if status is not None and status >= 500:
        return "the model API is having trouble right now. Please try again shortly."
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return "I couldn't reach the model API. Please try again shortly."
    return f"something went wrong ({type(exc).__name__}). The bot owner can check the logs."


async def send_reply(message, text: str):
    """
    Send a reply, split to fit Telegram and rendered as HTML.

    Falls back to plain text if the model produced Markdown that survives
    conversion but still trips Telegram's HTML parser -- better a plain message
    than no message.
    """
    for chunk in split_message(text):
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

        # Access control check
        if ALLOWED_USERS or ALLOWED_GROUPS:
            # If chat is a group, check against ALLOWED_GROUPS
            if chat_id < 0:  # Negative IDs are groups/channels
                if chat_id not in ALLOWED_GROUPS:
                    logger.warning(f"Unauthorized group access attempt: {chat_id}")
                    return
            # If chat is a direct message, check against ALLOWED_USERS
            else:
                if user_id not in ALLOWED_USERS:
                    logger.warning(f"Unauthorized user access attempt: {user_id}")
                    return

        user_message = extract_user_message(update, context)

        if not user_message.strip():
            return

        if is_rate_limited(user_id):
            logger.warning(f"Rate limited user {user_id}")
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
    # Initialize conversation with system message if empty
    if not get_history(chat_id):
        # Only advertise tools the model can actually reach, otherwise it
        # promises searches it has no way to run.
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

        add_to_history(chat_id, Message(
            role="system",
            content=(
                "You are a helpful AI assistant in a Telegram chat. "
                + capabilities +
                "Be concise but thorough in your responses."
            ),
        ))

    # Resolve YouTube links eagerly so the transcript is available without
    # spending a tool round-trip. This is folded into the user's own turn
    # rather than injected as a synthetic assistant message: two links in
    # one message used to produce two consecutive assistant turns, which
    # Anthropic rejects.
    youtube_urls = [url for url in extract_urls(user_message) if is_youtube_url(url)]
    turn_parts = [user_message]
    for yt_url in youtube_urls:
        info = await asyncio.to_thread(get_video_info, yt_url)
        turn_parts.append(f"[YouTube video info]\n{format_video_info(info)}")

    add_to_history(chat_id, Message(role="user", content="\n\n".join(turn_parts)))

    # Tool loop: keep going while the model asks for tools, up to a cap.
    max_iterations = 5
    replied = False

    for iteration in range(1, max_iterations + 1):
        response = await generate_with_retry(
            messages=get_history(chat_id),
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


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /start command."""
    await update.message.reply_text(_HELP_TEXT)


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /help command."""
    await update.message.reply_text(_HELP_TEXT)


async def clear_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle /clear command to clear conversation history."""
    chat_id = update.message.chat_id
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
    application = (
        Application.builder()
        .token(TELEGRAM_TOKEN)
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
