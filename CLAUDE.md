# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

The virtual environment lives in the repo at `telegram-llm-env/` (gitignored). Always activate it first — `bot.py` imports the local `llm/` and `tools/` packages, so it must be run from the repo root.

```bash
source telegram-llm-env/bin/activate
pip install -r requirements.txt

python bot.py          # run the bot (long-polling, blocks)
./run.sh               # same, but checks for .env first and activates the venv
python -m pytest       # test suite: no network, no API keys needed
python -m pytest tests/test_providers.py::TestOpenAIToolSchema -q   # single class
python test_llm.py     # live smoke test: real API call using your .env config
```

`pytest` covers provider translation, formatting, history trimming, persistence, rate limiting, the SSRF guard, and the full handler wiring against a faked LLM. `test_llm.py` is different — a manual script with no assertions that makes a real billed API call. Use pytest for logic, `test_llm.py` for "are my credentials live".

No linter or formatter is configured.

Config comes entirely from `.env` (see `.env.example`); there is no config file or CLI flag. Changing providers is an env-only operation.

## Architecture

Single-process Telegram bot: `bot.py` (handlers + orchestration) over two swappable packages — `llm/` (provider abstraction) and `tools/` (capabilities) — plus `formatting.py` (outbound message rendering) and `storage.py` (SQLite history).

`handle_message` does gatekeeping only: should-respond, access control, rate limit, then takes the per-chat lock and opens the typing indicator. All the actual work is in `run_turn`. Errors are caught at the `handle_message` level and rendered through `describe_error()`, which maps status codes to something a chat user can act on without echoing provider payloads.

**Provider abstraction** (`llm/`). `BaseLLM` in [llm/base.py](llm/base.py) defines abstract `generate(messages, tools, ...) -> LLMResponse`, plus a concrete `supports_tool_calling()` that returns the `supports_tools` kwarg. **Do not override `supports_tool_calling` with a hardcoded `return True`** — that is exactly how `ENABLE_TOOLS=false` came to be a no-op on two of the three providers. Override it only to *add* a capability check that still honours the flag. `get_llm_provider()` in [llm/providers.py](llm/providers.py) is the only construction path; `LLM_PROVIDER` selects `anthropic` / `openai` / `openai-compatible`. `OpenAICompatibleLLM` subclasses `OpenAILLM` and just adds a required `base_url` plus a configurable `supports_tools` — that's how Groq/Nebius/SambaNova/Together are supported without new code. Provider SDKs are imported lazily inside each `__init__`, so a missing SDK surfaces only at bot startup, not at import time. Adding a provider means: subclass `BaseLLM`, implement both abstract methods, add a branch to `get_llm_provider()`.

Each provider normalizes its own wire format into the shared `Message`/`ToolCall`/`LLMResponse` dataclasses — notably, Anthropic's `system` messages are split out of the message list into the top-level `system` param, while OpenAI keeps them inline.

**Tool calling.** On by default; set `ENABLE_TOOLS=false` to kill it without editing code. Tools are declared once in `TOOLS` ([bot.py](bot.py)) using Anthropic's canonical `name`/`description`/`input_schema` shape, and each provider translates:

- `_to_openai_tools()` renames `input_schema` → `parameters`. This mattered: OpenAI's `FunctionDefinition` ignores `input_schema` and treats a function with no `parameters` as taking no arguments, so models called every tool with `{}`. Keep the canonical form Anthropic-shaped and translate at the provider boundary — don't "fix" it by rewriting `TOOLS`.
- `_to_openai_messages()` / `_to_anthropic_messages()` carry the tool round-trip. `Message` has `tool_calls` (on assistant turns) and `tool_call_id` (on `role="tool"` turns); providers turn those into OpenAI `tool_calls` + `role: tool`, or Anthropic `tool_use` + `tool_result` blocks. `bot.py` never touches provider JSON.
- The Anthropic converter also **merges consecutive same-role messages**, because that API requires strict alternation — two tool results from one multi-tool turn must land in a single user message.

YouTube links are additionally resolved *eagerly* in `handle_message()`, outside the tool loop, to save a round-trip. The result is folded into the user's own turn rather than injected as a synthetic `assistant` message, which is what previously broke role alternation when one message held two links.

The Anthropic conversion path is unit-tested for shape but has not been exercised against the live API — the configured provider is `openai-compatible`.

**Conversation state.** History is keyed by Telegram `chat_id` and shared by all users in a group; it lives in SQLite with an in-memory cache in front (see Persistence). The system prompt is **rebuilt for every request** by `messages_for_request()`; the stored `system` row only marks a chat as started, so never send `get_history()` to the model directly. The prompt tells the model its history is persisted — without that, it tells users it has no memory.

`_trim_history()` keeps the last `MAX_HISTORY_TURNS` exchanges, where an exchange is a `user` message plus everything up to the next one. All but the newest `FULL_TOOL_TURNS` lose their tool calls *and* results, keeping only question and answer. Always drop those as a pair and never split the current exchange: both providers reject a call without its result or vice versa. It replaced `MAX_HISTORY_MESSAGES`, which counted tool traffic, so one web search evicted several real exchanges.

A turn that ends without a final answer (API error, tool cap, cancellation) is rolled back by `run_turn`, so history only holds answered exchanges. The rollback relies on holding the chat lock.

**Access control.** Two env allowlists, gated on chat-ID sign: negative `chat_id` → checked against `ALLOWED_GROUPS`, positive → `user_id` checked against `ALLOWED_USERS`. If both lists are empty the bot is fully public. `/chatid` intentionally bypasses the group check (checking only `ALLOWED_USERS`) so an admin can discover a new group's ID before allowlisting it — preserve that asymmetry when touching it.

**Response gating.** `should_respond()`: always in private chats; in groups only on `@botusername` mention or a reply to the bot. `extract_user_message()` then strips the mention and prepends `[Forwarded message]` / `[Replying to: ...]` markers so that context reaches the model as plain text.

**Outbound rendering** ([formatting.py](formatting.py)). `send_reply()` uses `split_for_send()`, which splits on line boundaries (closing and reopening code fences across a split) and then re-splits any chunk whose *rendered* HTML still exceeds 4096. That second pass matters: `CHUNK_LIMIT` budgets the source Markdown, but `html.escape` turns `&` into `&amp;`, so an escape-dense chunk grows up to fivefold — bounding only the source silently dropped whole messages to the plain-text fallback. HTML rather than Markdown because we escape everything first and only emit the tags we generate; Telegram's Markdown parsers reject ordinary model output like an unmatched `*`.

`markdown_to_html` stashes code spans and links as `\x00N\x00` placeholders and **restores them in reverse index order**, because a later stash can contain an earlier one (inline code used as a link label). Ascending order leaves raw NUL bytes in the sent message. The link URL is deliberately *not* escaped a second time inside the `_LINK` substitution — the global `html.escape` already ran, and a second pass produces `&amp;amp;`.

**Persistence** ([storage.py](storage.py)). SQLite, one row per message, rewritten wholesale per chat on each append (histories are tiny, and it keeps trimming logic in one place). `tool_calls` round-trip as JSON. `conversation_history` is now an in-memory cache in front of it, loaded lazily per chat — so it is a plain dict, not a `defaultdict`; use `get_history()`, never subscript it directly. When a read fails, the store marks the chat unread and refuses to save it, so an unreadable history is never mistaken for an empty one and overwritten; `recover_history()` retries at the start of each turn and merges in what was said meanwhile.

## Constraints to keep in mind

- Blocking SDK calls are offloaded with `asyncio.to_thread` (`generate_with_retry`, `execute_tool`, `get_video_info`). Anything new that does sync I/O in a handler must do the same or it stalls the chat.
- **`concurrent_updates(MAX_CONCURRENT_UPDATES)` is load-bearing.** python-telegram-bot defaults to `max_concurrent_updates=1`, which `await`s each update in turn — with that default, the thread offload and per-chat locks buy nothing, because the dispatcher serialises everything anyway. Removing it silently reverts all the concurrency work.
- Because updates now run concurrently, **anything mutating a chat's history must hold `_chat_locks[chat_id]`** — `run_turn` and `clear_command` both do. A `/clear` landing between an assistant's `tool_calls` and its result orphans the result and wedges the chat with a provider 400.
- Env parsing goes through `_parse_int` / `_parse_id_set`, which log and fall back rather than raising. Don't reintroduce bare `int(os.getenv(...))` at import: it crashes before logging is useful and before the token check.
- **SQLite writes are the exception** — `add_to_history()` writes synchronously on the event loop. Fine for sub-millisecond local writes; revisit if the DB moves to a network filesystem.
- Retries cover 408/429/5xx only, with exponential backoff. 4xx fails fast so a bad key surfaces immediately rather than after three sleeps.
- Long-polling (`run_polling`) — no webhook. Only one instance may run against a given token; a second one causes Telegram `getUpdates` conflicts. Deployment (`Procfile`, `railway.json`) runs it as a Railway `worker`.
- Scraped content is truncated defensively before hitting the model: 8000 chars for page text ([tools/web_tools.py](tools/web_tools.py)), 2000 for transcripts and 300 for video descriptions ([tools/youtube_tools.py](tools/youtube_tools.py)).
- `tools/` functions never raise — they return `{"success": bool, ..., "error": str}` dicts, paired with `format_*` helpers that render them to model-facing strings. Keep new tools to that contract.
- `fetch_url()` validates that a URL resolves to a public address, and re-validates every redirect hop, because the URL comes from whoever is talking to the bot. It's best-effort: DNS rebinding between check and request still gets through.
- Allowlist parsing (`_parse_id_set`) skips malformed IDs with a logged error rather than raising. Fail-closed by design — a typo costs one chat its access, not the whole service.

## Known-stale things

- **`duckduckgo` search is dead.** Unauthenticated scraping, returns `202 Ratelimit` on all three backends (`api`/`html`/`lite`). `SEARCH_ENGINE` defaults to `tavily` for this reason; DDG is kept only as a fallback engine. Don't "restore" it as the default.
- **`yt-dlp` goes stale fast.** When YouTube extraction starts failing (`Requested format is not available`), bump the pin first. `get_video_info()` falls back to transcript-only on *any* yt-dlp failure, not just `ImportError`.
- **`youtube-transcript-api` is pinned to 1.x**, which is instance-based (`YouTubeTranscriptApi().fetch(...)` returning snippet objects). The 0.x `get_transcript()` classmethod and its dict rows are gone.
- **Playwright is dead code.** `fetch_url()` accepts `use_playwright=True` but nothing ever passes it, so that branch is unexercised — and the per-hop redirect validation lives in `_fetch_with_requests`, not in it. Wire up the guard before wiring up the branch.
