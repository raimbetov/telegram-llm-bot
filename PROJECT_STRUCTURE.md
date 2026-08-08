# Project Structure

```
telegram-llm-bot/
│
├── bot.py                      # Main bot application
│   ├── Message handlers and command handlers
│   ├── Access control, rate limiting, per-chat locking
│   ├── Tool loop and tool execution
│   └── History cache in front of storage.py
│
├── formatting.py               # Outbound message rendering
│   ├── split_message()        # Chunk to Telegram's 4096 limit
│   └── markdown_to_html()     # Markdown -> Telegram HTML subset
│
├── storage.py                  # SQLite conversation history
│   └── HistoryStore           # load() / replace() / clear()
│
├── llm/                        # LLM abstraction layer
│   ├── __init__.py            # Package exports
│   ├── base.py                # BaseLLM abstract interface
│   │   ├── Message dataclass  # role, content, tool_calls, tool_call_id
│   │   ├── ToolCall dataclass
│   │   ├── LLMResponse dataclass
│   │   └── BaseLLM abstract class
│   └── providers.py           # Concrete LLM implementations
│       ├── AnthropicLLM       # Claude integration
│       ├── OpenAILLM          # OpenAI integration
│       ├── OpenAICompatibleLLM # For DeepSeek, Nebius, Groq, etc.
│       ├── _to_openai_tools() # input_schema -> parameters
│       ├── _to_openai_messages()   # tool_calls + role:tool
│       ├── _to_anthropic_messages() # tool_use/tool_result blocks
│       └── get_llm_provider() # Factory function
│
├── tools/                      # Bot tools and capabilities
│   ├── __init__.py            # Package exports
│   ├── web_tools.py           # Web scraping
│   │   ├── fetch_url()        # Fetch and extract web content
│   │   ├── extract_urls()     # Find URLs in text
│   │   ├── _check_public_url() # SSRF guard
│   │   ├── _fetch_with_requests()
│   │   └── _fetch_with_playwright()
│   ├── youtube_tools.py       # YouTube integration
│   │   ├── extract_video_id() # Parse YouTube URLs
│   │   ├── is_youtube_url()   # Check if URL is YouTube
│   │   ├── get_video_info()   # Get video metadata + transcript
│   │   └── format_video_info() # Format for display
│   └── search_tools.py        # Web search
│       ├── search_web()       # Main search function
│       ├── _search_tavily()   # Tavily API (default)
│       ├── _search_brave()    # Brave Search API
│       ├── _search_duckduckgo() # Rate-limited, fallback only
│       └── format_search_results()
│
├── tests/                      # pytest suite (no network, no keys)
│   ├── test_providers.py      # Tool schema + message translation
│   ├── test_formatting.py     # Chunking and HTML conversion
│   ├── test_bot_logic.py      # Trimming, rate limit, storage, SSRF
│   └── test_integration.py    # Handler wiring with a faked LLM
│
├── telegram-llm-env/          # Python virtual environment
│
├── requirements.txt           # Python dependencies
├── pytest.ini                # Test configuration
├── .env.example              # Configuration template
├── .gitignore               # Git ignore rules
│
├── Procfile                 # Railway/Heroku process definition
├── railway.json            # Railway build and restart policy
├── runtime.txt             # Python version pin
│
├── README.md                # Full documentation
├── QUICKSTART.md           # Quick start guide
├── DEPLOYMENT.md           # Railway and VPS deployment
├── TROUBLESHOOTING.md      # Common failures and fixes
├── CLAUDE.md               # Guidance for AI coding agents
├── PROJECT_STRUCTURE.md    # This file
│
├── run.sh                  # Start script
└── test_llm.py            # Live LLM credential check (makes a real API call)
```

## Key Components

### 1. Bot Core ([bot.py](bot.py))

**Main Functions:**
- `initialize_storage()` / `initialize_llm()` - Set up from env vars
- `handle_message()` - Gatekeeping: should-respond, access control, rate limit, lock
- `run_turn()` - The actual exchange: build turn, loop over tools, reply
- `execute_tool()` - Run tools requested by LLM
- `should_respond()` - Determine if bot should reply (DM vs group)
- `extract_user_message()` - Handle forwarded/replied messages
- `get_history()` / `add_to_history()` - History cache over `HistoryStore`
- `_trim_history()` - Trim without splitting a tool exchange
- `_parse_id_set()` - Parse allowlists, skipping malformed IDs
- `is_rate_limited()` - Per-user sliding window
- `typing_action()` - Keep the typing indicator alive across a long turn
- `generate_with_retry()` - Off-thread LLM call with backoff on 429/5xx
- `describe_error()` - Map an exception to something a user can act on
- `send_reply()` - Chunk, render as HTML, fall back to plain text

**Features:**
- Conversation history per chat, persisted to SQLite
- Automatic YouTube link detection
- Tool calling with iteration loop (capped at 5)
- Group and DM support, with ID allowlists
- Per-user rate limiting and per-chat serialization
- Blocking SDK calls offloaded via `asyncio.to_thread`

### 2. LLM Abstraction ([llm/](llm/))

**Design Pattern:** Abstract Factory

**Base Classes:**
- `Message` - Chat message (user/assistant/system/tool). Carries `tool_calls`
  on assistant turns and `tool_call_id` on tool turns, so providers can
  reconstruct a valid exchange
- `ToolCall` - Represents LLM tool/function calls
- `LLMResponse` - Unified response format
- `BaseLLM` - Abstract base class for all providers

**Providers:**
- `AnthropicLLM` - Claude via Anthropic API
- `OpenAILLM` - GPT via OpenAI API
- `OpenAICompatibleLLM` - Any OpenAI-compatible API

**Key Methods:**
- `generate()` - Generate LLM response
- `supports_tool_calling()` - Check for function calling support

**Translation layer.** Tools are declared once in Anthropic's canonical shape
(`name` / `description` / `input_schema`) and translated per provider. OpenAI
needs the schema under `parameters` — passing `input_schema` through makes the
model see a tool that takes no arguments. Anthropic additionally requires
strictly alternating roles, so consecutive same-role messages are merged.

### 3. Tools ([tools/](tools/))

All tool functions return `{"success": bool, ..., "error": str}` rather than
raising, paired with a `format_*` helper that renders the dict to a
model-facing string. New tools should follow that contract.

**Web Tools:**
- Fetch web pages with requests + BeautifulSoup
- Rejects URLs resolving to private, loopback, link-local, or reserved
  addresses, and re-validates every redirect hop
- Playwright support exists but is **not** wired up — `fetch_url()` accepts
  `use_playwright=True`, and nothing passes it
- Truncates extracted text to 8000 chars

**YouTube Tools:**
- Parse various YouTube URL formats
- Extract video metadata using yt-dlp
- Get transcripts via youtube-transcript-api (1.x instance API)
- Falls back to transcript-only if yt-dlp extraction fails for any reason

**Search Tools:**
- Tavily API (default; free tier)
- Brave Search API
- DuckDuckGo — no API key, but hard rate-limited; fallback only
- Unified search interface

## Data Flow

```
User Message (Telegram)
    ↓
should_respond() - Check if bot should reply
    ↓
Access control - ALLOWED_USERS / ALLOWED_GROUPS
    ↓
is_rate_limited() - Per-user sliding window
    ↓
Acquire per-chat lock + start typing indicator
    ↓
extract_user_message() - Parse message content
    ↓
Detect YouTube URLs → get_video_info() → folded into the user's turn
    ↓
add_to_history() - Append user turn, trim, persist to SQLite
    ↓
generate_with_retry() - Off-thread LLM call, backoff on 429/5xx
    ↓
Tool Calls?
├─ Yes → record assistant turn WITH tool_calls
│        → execute_tool() per call
│        → append role="tool" messages keyed by tool_call_id
│        → Loop (max 5 iterations)
└─ No → add_to_history() → send_reply()
                             ↓
                    split_message() → markdown_to_html()
                    (falls back to plain text on BadRequest)
```

## Configuration Flow

```
.env file
    ↓
load_dotenv() - Load environment variables
    ↓
get_llm_provider(provider, api_key, model, base_url)
    ↓
Returns appropriate LLM instance
    ↓
Used by bot for all generation
```

## Extension Points

### Adding a New LLM Provider

1. Create class in `llm/providers.py` inheriting `BaseLLM`
2. Implement `generate()` and `supports_tool_calling()`
3. Add to `get_llm_provider()` factory
4. Update `.env.example` and README

### Adding a New Tool

1. Create function in appropriate `tools/*.py` module, returning a
   `{"success": ..., "error": ...}` dict plus a `format_*` helper
2. Add tool schema to `TOOLS` list in `bot.py`, using `input_schema`
   (providers translate it)
3. Add execution logic in `execute_tool()`
4. Add a test in `tests/`
5. Update documentation

### Adding New Commands

1. Create handler function in `bot.py`
2. Add `CommandHandler` in `main()`
3. Add a `BotCommand` entry to `BOT_COMMANDS` so it appears in the client menu
4. Update `_HELP_TEXT`

## Dependencies

**Core:**
- `python-telegram-bot` - Telegram bot framework
- `python-dotenv` - Environment variable management

**LLM SDKs:**
- `anthropic` - Claude API
- `openai` - OpenAI/compatible APIs

**Tools:**
- `requests` + `beautifulsoup4` - Web scraping
- `yt-dlp` - YouTube metadata (goes stale fast; bump it first when YouTube breaks)
- `youtube-transcript-api` - Video transcripts (1.x; 0.x API is incompatible)
- `tavily-python` - Default search backend
- `duckduckgo-search` - Fallback search; currently rate-limited

**Dev:**
- `pytest` + `pytest-asyncio` - Test suite

**Optional:**
- `playwright` - JavaScript rendering (not wired up)

## Environment Variables

**Required:**
- `TELEGRAM_TOKEN` - Bot token from @BotFather
- `LLM_PROVIDER` - Provider name (anthropic/openai/openai-compatible)
- `LLM_API_KEY` - API key for LLM provider

**Optional:**
- `LLM_MODEL` - Model name (defaults to best for provider)
- `LLM_BASE_URL` - Base URL for OpenAI-compatible APIs
- `SEARCH_ENGINE` - Search engine (tavily/brave/duckduckgo; default: tavily)
- `TAVILY_API_KEY` - Tavily API key (needed for the default engine)
- `BRAVE_API_KEY` - Brave Search API key
- `MAX_HISTORY_MESSAGES` - Chat history limit (default: 20; soft during a tool exchange)
- `ENABLE_TOOLS` - Set `false` to disable all tools (default: true)
- `DB_PATH` - SQLite history location (default: `history.db`)
- `RATE_LIMIT_PER_MINUTE` - Per-user cap (default: 12; `0` disables)
- `LLM_MAX_RETRIES` - Attempts per LLM call (default: 3)
- `ALLOWED_USERS` / `ALLOWED_GROUPS` - Comma-separated ID allowlists

## Development Workflow

1. **Setup:** Copy `.env.example` → `.env`
2. **Run Tests:** `python -m pytest` (no network or API keys needed)
3. **Test LLM:** `python test_llm.py` (makes one real, billed API call)
4. **Run Bot:** `./run.sh` or `python bot.py`
5. **Test in Telegram:** Message your bot
6. **Monitor Logs:** Check console output
7. **Iterate:** Modify code, add a test, restart bot

Only one instance may poll a given `TELEGRAM_TOKEN` at a time — stop a deployed
bot before running locally, or use a second bot for development.

## Production Considerations

**Included:**
- Persistent conversation history (SQLite; see `DB_PATH`)
- Per-user rate limiting
- Access control via ID allowlists
- Retry with backoff on transient provider failures
- SSRF guard on URL fetching
- Bot token redacted from logs
- Test suite runnable in CI

**Not Included (add if you need it):**
- Admin commands
- Usage tracking / cost accounting
- Health checks and uptime monitoring
- Error reporting (Sentry)
- Docker / systemd packaging
- Backup/restore for the history database
- Multi-instance deployment (would need webhooks instead of long-polling,
  plus shared storage — `conversation_history` and the rate limiter are
  per-process)

**Known Limits:**
- SQLite writes happen synchronously on the event loop (sub-millisecond
  locally; revisit if `DB_PATH` moves to network storage)
- `_chat_locks` and `_user_requests` grow per distinct chat/user and are never
  evicted — negligible with an allowlist, unbounded without one
- Long-polling means a single instance only
