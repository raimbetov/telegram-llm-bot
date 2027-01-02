# Telegram LLM Bot

A powerful Telegram bot that integrates with multiple LLM providers (Anthropic Claude, OpenAI, and OpenAI-compatible APIs) to provide intelligent responses with web search, URL fetching, and YouTube video analysis capabilities.

## Features

- **Multiple LLM Providers**: Easily switch between Anthropic Claude, OpenAI, or any OpenAI-compatible API (Nebius, SambaNova, Together AI, Groq, etc.)
- **Smart Conversation**: Maintains conversation history per chat for context-aware responses
- **Group Chat Support**: Responds when mentioned with `@botname` in groups, or to all messages in direct chats
- **Forwarded/Replied Messages**: Analyzes forwarded or replied-to messages when you mention the bot
- **Built-in Tools**:
  - Web search (Tavily or Brave; DuckDuckGo is currently rate-limited, see below)
  - URL fetching and web scraping, with a guard against non-public addresses
  - YouTube video transcript extraction
- **Custom Commands**: Natural language commands like "verify claims", "provide context", "explain simply"
- **Tool Calling**: Native function calling support for compatible LLMs
- **Persistent History**: Conversations survive restarts (SQLite)
- **Rate Limiting**: Per-user request cap, on by default

## Architecture

The bot is designed with a clean abstraction layer that separates concerns:

```
telegram-llm-bot/
├── bot.py                 # Main bot logic, handlers, tool loop
├── formatting.py          # Message chunking + Markdown -> Telegram HTML
├── storage.py             # SQLite conversation history
├── llm/                   # LLM abstraction layer
│   ├── __init__.py
│   ├── base.py           # Abstract LLM interface + Message/ToolCall types
│   └── providers.py      # Concrete implementations (Anthropic, OpenAI, etc.)
├── tools/                 # Bot tools/capabilities
│   ├── __init__.py
│   ├── web_tools.py      # URL fetching, web scraping, SSRF guard
│   ├── youtube_tools.py  # YouTube video info and transcripts
│   └── search_tools.py   # Web search functionality
├── tests/                 # pytest suite (run: python -m pytest)
├── requirements.txt
├── .env.example
└── README.md
```

## Setup Instructions

### 1. Prerequisites

- Python 3.10 or higher
- A Telegram account
- API key for your chosen LLM provider

### 2. Create a Telegram Bot

1. Open Telegram and search for [@BotFather](https://t.me/BotFather)
2. Send `/newbot` and follow the instructions
3. Choose a name and username for your bot
4. Save the API token provided by BotFather (you'll need this later)
5. (Optional) Configure your bot settings:
   - `/setdescription` - Set bot description
   - `/setabouttext` - Set about text
   - `/setuserpic` - Set bot profile picture

### 3. Clone and Setup

```bash
# Clone the repository (or download the code)
cd telegram-llm-bot

# Create a virtual environment
python3 -m venv telegram-llm-env

# Activate the virtual environment
# On Linux/Mac:
source telegram-llm-env/bin/activate
# On Windows:
# telegram-llm-env\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Copy the example environment file and configure it:

```bash
cp .env.example .env
```

Edit `.env` and configure your settings. See [Configuration Examples](#configuration-examples) below.

### 5. Run the Bot

```bash
# Make sure virtual environment is activated
python bot.py
```

The bot will start and begin polling for messages. You should see:
```
INFO - Starting bot...
```

## Configuration Examples

### Anthropic Claude (Recommended)

Claude offers excellent instruction-following and tool use capabilities.

```bash
# .env
TELEGRAM_TOKEN=your_telegram_bot_token
LLM_PROVIDER=anthropic
LLM_API_KEY=sk-ant-api03-xxx
LLM_MODEL=claude-sonnet-5
```

Get your API key from: https://console.anthropic.com/

**Available Models**:
- `claude-sonnet-5` (Recommended - best balance)
- `claude-opus-5` (Most capable)
- `claude-haiku-4-5-20251001` (Fastest, most economical)

Check the Anthropic docs for the current model list before pinning one.

### OpenAI

```bash
# .env
TELEGRAM_TOKEN=your_telegram_bot_token
LLM_PROVIDER=openai
LLM_API_KEY=sk-xxx
LLM_MODEL=gpt-4o
```

Get your API key from: https://platform.openai.com/api-keys

**Available Models**:
- `gpt-4o` (Recommended)
- `gpt-4o-mini` (Faster, cheaper)
- `gpt-4-turbo`

### Cheaper Inference and FreeAI

Keep `TELEGRAM_TOKEN` set. Choose one block, fill in the matching key and
restart the bot. Both presets use fixed Chat Completions endpoints and
ignore `LLM_API_KEY`, `LLM_MODEL` and `LLM_BASE_URL`. Unset `OPENAI_CUSTOM_HEADERS`
to avoid forwarding headers intended for another service.

**[Cheaper Inference](https://www.cheaperinference.com/docs)** charges for
inference. The bot requests model lock for the selected model. The model
line in each block shows the default and can be omitted.

```bash
LLM_PROVIDER=cheaper-inference
CHEAPER_INFERENCE_API_KEY=
CHEAPER_INFERENCE_MODEL=gpt-4.1-mini
```

**[FreeAI](https://www.freeai.com/docs)** can select a different model on
each request. Its [upstream providers may train on inputs](https://www.freeai.com/privacy).
Auto routes accept function tools when a compatible model is available.

```bash
LLM_PROVIDER=freeai
FREEAI_API_KEY=
FREEAI_MODEL=auto/chat:free
```

Set `ALLOWED_USERS` and `ALLOWED_GROUPS` and tell participants what leaves
Telegram. Requests include recent chat history, quoted or forwarded text
and tool results. `ENABLE_TOOLS=false` disables new function calls. The bot
still resolves YouTube links eagerly and can include previously saved results.

Check configuration offline with `python -c "import bot; bot.initialize_llm()"`.
The live `test_llm.py` script expects a shared key and does not support these presets.

### Nebius AI Studio

Nebius provides free access to various open-source models.

```bash
# .env
TELEGRAM_TOKEN=your_telegram_bot_token
LLM_PROVIDER=openai-compatible
LLM_API_KEY=your_nebius_api_key
LLM_BASE_URL=https://api.studio.nebius.ai/v1
LLM_MODEL=meta-llama/Meta-Llama-3.1-70B-Instruct
```

Get your API key from: https://studio.nebius.ai/

### SambaNova

SambaNova offers fast inference for Llama models.

```bash
# .env
TELEGRAM_TOKEN=your_telegram_bot_token
LLM_PROVIDER=openai-compatible
LLM_API_KEY=your_sambanova_api_key
LLM_BASE_URL=https://api.sambanova.ai/v1
LLM_MODEL=Meta-Llama-3.1-405B-Instruct
```

Get your API key from: https://cloud.sambanova.ai/

### Together AI

```bash
# .env
TELEGRAM_TOKEN=your_telegram_bot_token
LLM_PROVIDER=openai-compatible
LLM_API_KEY=your_together_api_key
LLM_BASE_URL=https://api.together.xyz/v1
LLM_MODEL=meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo
```

Get your API key from: https://api.together.xyz/

### Groq

Groq provides extremely fast inference.

```bash
# .env
TELEGRAM_TOKEN=your_telegram_bot_token
LLM_PROVIDER=openai-compatible
LLM_API_KEY=your_groq_api_key
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=llama-3.1-70b-versatile
```

Get your API key from: https://console.groq.com/

## How It Works

### LLM Abstraction Layer

The bot uses an abstraction layer to support multiple LLM providers:

1. **Base Interface** ([llm/base.py](llm/base.py)): Defines `BaseLLM` abstract class with a `generate()` method
2. **Providers** ([llm/providers.py](llm/providers.py)): Implements concrete classes for each provider
3. **Factory Pattern**: `get_llm_provider()` function returns the appropriate LLM instance based on configuration

This design allows you to:
- Switch providers by changing environment variables (no code changes)
- Add new providers by implementing the `BaseLLM` interface
- Use provider-specific features while maintaining a common interface

### Tool Integration

The bot supports two modes of tool integration:

#### 1. Native Tool Calling (Anthropic, OpenAI)

For providers that support function calling:

1. Tools are defined with JSON schemas in the `TOOLS` list in [bot.py](bot.py)
2. The LLM can request tool execution in its response
3. Bot executes the tool and adds results to conversation history
4. LLM generates a final response using the tool results

#### 2. Fallback Mode

For providers without native tool calling:

- Tools can still be invoked through natural language instructions
- The bot detects URLs and YouTube links automatically
- You can extend this with prompt engineering or manual tool detection

### Conversation History

Each chat (direct or group) has its own conversation history:

- Persisted to SQLite using `DB_PATH` (default `history.db`), so it survives restarts
- Limited to the last `MAX_HISTORY_TURNS` exchanges (default: 30) to manage token usage
- Includes system message, user messages, and assistant responses
- Tool results are kept for the last 3 exchanges; older ones keep only the question and answer

An exchange is one user message plus everything answering it, however many tool
calls that took. Trimming never splits an assistant's tool calls from the results
answering them — both providers reject that. `MAX_HISTORY_MESSAGES`, which counted
tool traffic too, is no longer used.

On Railway and similar platforms the container filesystem is ephemeral. Point
`DB_PATH` at a mounted volume if you want history to survive redeploys; without
one it still survives ordinary restarts and crashes.

The Cheaper Inference and FreeAI presets each use a separate file next to
`DB_PATH`, by default `history.db.cheaper-inference.db` and `history.db.freeai.db`.
Switching back restores that provider's history. Changing the model within
a preset keeps the same history. `/clear` clears the current chat in the active file only.

### Message Handling

The bot intelligently handles different message types:

1. **Direct Messages**: Responds to all messages
2. **Group Chats**: Responds only when:
   - Mentioned with `@botname`
   - Replying to a bot message
3. **Forwarded Messages**: Includes forwarded content in context
4. **Replies**: Includes the replied-to message in context
5. **YouTube Links**: Automatically fetches video info and transcript

## Usage Examples

### Basic Conversation

```
You: What's the weather like today?
Bot: I don't have real-time weather data. Let me search for current weather information...
[Bot searches the web and provides answer]
```

### Verify Claims

```
You: verify claims: "Coffee is bad for your health"
Bot: [Searches for evidence and provides fact-check]
```

### Analyze YouTube Videos

```
You: https://www.youtube.com/watch?v=dQw4w9WgXcQ
Bot: [Fetches video title, description, and transcript]

You: Summarize the main points from this video
Bot: [Uses transcript to provide summary]
```

### Fetch Web Pages

```
You: Can you read this article and summarize it? https://example.com/article
Bot: [Fetches article content and provides summary]
```

### Group Chat Usage

```
User1: @yourbot explain quantum computing simply
Bot: [Provides ELI5 explanation]

User2: @yourbot provide context about the recent tech news
Bot: [Searches and provides context]
```

## Available Commands

- `/start` - Show welcome message and bot capabilities
- `/help` - Same as `/start`
- `/clear` - Clear conversation history for the current chat
- `/chatid` - Show chat and user IDs (whitelisted users only; useful for filling in `ALLOWED_GROUPS`)

These are registered with Telegram at startup, so they appear in the client's command menu.

## Advanced Configuration

### Search Engines

The bot supports multiple search engines:

**Tavily** (Default; free tier, built for LLM agents — https://tavily.com/):
```bash
SEARCH_ENGINE=tavily
TAVILY_API_KEY=your_tavily_api_key
```

**Brave Search** (Requires API key from https://brave.com/search/api/):
```bash
SEARCH_ENGINE=brave
BRAVE_API_KEY=your_brave_api_key
```

**DuckDuckGo** (no API key needed, but **currently unusable**):
```bash
SEARCH_ENGINE=duckduckgo
```

DuckDuckGo support is unauthenticated scraping, and it now returns
`202 Ratelimit` on every backend (`api`, `html`, `lite`). It is kept as a
fallback engine only — don't rely on it.

### Access Control

By default the bot responds to **anyone** who finds it, spending your API budget.
Restrict it with comma-separated ID allowlists:

```bash
ALLOWED_USERS=123456789,987654321        # who may DM the bot
ALLOWED_GROUPS=-1001234567890            # which groups it works in
```

Leave both empty to keep the bot public. The check keys off the chat ID's sign:
negative IDs are groups (checked against `ALLOWED_GROUPS`), positive IDs are
direct messages (checked against `ALLOWED_USERS`).

To find an ID, send `/chatid` in the chat. That command deliberately bypasses the
*group* check — otherwise you could never discover a new group's ID to allowlist
it — but it still requires you to be in `ALLOWED_USERS`.

A malformed ID is logged as an error and skipped rather than crashing the bot,
so check startup logs for `contains a malformed ID` after editing these.

### Other Settings

```bash
ENABLE_TOOLS=true          # false disables web search, URL fetch, and YouTube tools
DB_PATH=history.db         # where conversation history is persisted
RATE_LIMIT_PER_MINUTE=12   # per-user cap; 0 disables
LLM_MAX_RETRIES=3          # attempts per LLM call; retries 429/5xx/timeouts with backoff
MAX_CONCURRENT_UPDATES=16  # updates handled at once; 1 makes one chat block all others
MAX_YOUTUBE_LINKS=3        # links resolved eagerly per message
MAX_CACHED_CHATS=500       # in-memory history cache size; evicted chats reload from SQLite
```

Malformed values are logged and replaced with the default rather than crashing
the bot at startup.

### Playwright for JavaScript Sites

Some websites require JavaScript rendering. To enable Playwright:

1. Uncomment in `requirements.txt`:
   ```
   playwright==1.49.0
   ```

2. Install Playwright:
   ```bash
   pip install playwright
   playwright install
   ```

3. Pass `use_playwright=True` to `fetch_url()`

Note: this is **not** wired up automatically. `fetch_url()` accepts the flag but
nothing in `bot.py` ever sets it, so installing Playwright alone changes nothing.

### Conversation History Limit

Adjust the number of exchanges kept in history:

```bash
MAX_HISTORY_TURNS=50  # Increase for more context (uses more tokens)
```

## Troubleshooting

See [TROUBLESHOOTING.md](TROUBLESHOOTING.md) for the full guide.

### Bot doesn't respond in groups

Make sure you:
1. Added the bot to the group
2. Mention the bot with `@botname` in your message
3. Added the group's ID to `ALLOWED_GROUPS` (send `/chatid` to find it)
4. Check bot logs for errors, including `contains a malformed ID`

### Search returns nothing / `202 Ratelimit`

`SEARCH_ENGINE` is still `duckduckgo`. Set it to `tavily` and add `TAVILY_API_KEY`.

### Tool calling not working

- Check `ENABLE_TOOLS` isn't set to `false`
- Verify your LLM provider supports tool calling
- Check logs — every tool call is logged with its arguments. Arguments coming
  through as `{}` means the schema isn't reaching the model
- Some OpenAI-compatible providers accept `tools` and silently ignore it

### Rate limiting errors

- "You're sending messages faster than I can keep up" is the bot's own limit —
  tune `RATE_LIMIT_PER_MINUTE`
- Provider 429s are retried automatically with backoff (`LLM_MAX_RETRIES`)
- Reduce `MAX_HISTORY_TURNS` to use fewer tokens per call

### Import errors

Make sure you installed all dependencies:
```bash
pip install -r requirements.txt
```

## Development

### Adding a New LLM Provider

1. Create a new class in [llm/providers.py](llm/providers.py) inheriting from `BaseLLM`
2. Implement the `generate()` and `supports_tool_calling()` methods
3. Add the provider to `get_llm_provider()` factory function
4. Update `.env.example` and README with configuration examples

### Adding a New Tool

1. Create tool function in appropriate module under `tools/`. Return a
   `{"success": bool, ..., "error": str}` dict rather than raising, and add a
   `format_*` helper that renders it to a model-facing string.
2. Define tool schema in the `TOOLS` list in [bot.py](bot.py). Use Anthropic's
   canonical shape (`name` / `description` / `input_schema`) — the OpenAI
   provider translates `input_schema` to `parameters` for you.
3. Add tool execution logic in `execute_tool()` function
4. Update README with tool documentation

### Running Tests

```bash
pip install -r requirements-dev.txt
python -m pytest        # or plain `pytest`
```

The suite covers provider translation, message formatting, history trimming,
persistence, rate limiting, the SSRF guard, and the full handler wiring with a
faked LLM, plus regression tests for every bug found in review. No network or
API keys required — DNS is stubbed, so it runs offline.

## Security Considerations

- **Never commit `.env` file** - It contains sensitive API keys
- Keep your `TELEGRAM_TOKEN` secret. It's redacted from log output, but treat
  log files as sensitive anyway
- **Set `ALLOWED_USERS` / `ALLOWED_GROUPS`.** Without them the bot answers
  anyone who finds it, on your API budget
- Conversation history is stored unencrypted in [SQLite files](#conversation-history)
- Per-user rate limiting is on by default (`RATE_LIMIT_PER_MINUTE=12`)
- URL fetching refuses private, loopback, link-local, and reserved addresses,
  and re-checks every redirect hop. This is best-effort: DNS rebinding between
  the check and the request can still get through
- Tool output is fed straight back to the model, so a fetched page can attempt
  prompt injection. Don't give this bot tools with side effects

## License

This project is open source and available under the MIT License.

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## Support

If you encounter any issues or have questions:
1. Check the troubleshooting section above
2. Review the code comments in the source files
3. Open an issue on GitHub

## Acknowledgments

Built with:
- [python-telegram-bot](https://github.com/python-telegram-bot/python-telegram-bot)
- [Anthropic SDK](https://github.com/anthropics/anthropic-sdk-python)
- [OpenAI SDK](https://github.com/openai/openai-python)
- [yt-dlp](https://github.com/yt-dlp/yt-dlp)
- [DuckDuckGo Search](https://github.com/deedy5/duckduckgo_search)
