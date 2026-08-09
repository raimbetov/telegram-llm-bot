# Quick Start Guide

Get your Telegram LLM bot running in 5 minutes!

## Step 1: Create a Telegram Bot

1. Open Telegram and search for `@BotFather`
2. Send `/newbot`
3. Follow the prompts to name your bot
4. Save the API token (looks like: `1234567890:ABCdefGHIjklMNOpqrsTUVwxyz`)

## Step 2: Get an LLM API Key

Choose one provider:

### Anthropic Claude (Recommended)
- Go to: https://console.anthropic.com/
- Sign up and get API key
- You'll get free credits to start

### OpenAI
- Go to: https://platform.openai.com/
- Sign up and create API key
- Requires payment setup

### Nebius (Free)
- Go to: https://studio.nebius.ai/
- Sign up for free access
- Get API key

## Step 3: Configure the Bot

```bash
# Copy the example config
cp .env.example .env

# Edit the config file
nano .env  # or use any text editor
```

**Minimal configuration** (for Anthropic):
```bash
TELEGRAM_TOKEN=your_bot_token_from_botfather
LLM_PROVIDER=anthropic
LLM_API_KEY=your_anthropic_api_key

# Needed for web search. Free key from https://tavily.com/
SEARCH_ENGINE=tavily
TAVILY_API_KEY=your_tavily_api_key
```

The bot works without `TAVILY_API_KEY` — it just can't search the web. Don't
fall back to `SEARCH_ENGINE=duckduckgo`; that path is hard rate-limited and
returns `202 Ratelimit` on every request.

**For Nebius** (free alternative):
```bash
TELEGRAM_TOKEN=your_bot_token_from_botfather
LLM_PROVIDER=openai-compatible
LLM_API_KEY=your_nebius_api_key
LLM_BASE_URL=https://api.studio.nebius.ai/v1
LLM_MODEL=meta-llama/Meta-Llama-3.1-70B-Instruct
```

## Step 4: Run the Bot

```bash
# Using the provided script
./run.sh

# OR manually
source telegram-llm-env/bin/activate
python bot.py
```

You should see:
```
INFO - Initialized LLM provider: anthropic with model: claude-sonnet-5
INFO - Starting bot...
```

## Step 5: Test Your Bot

1. Open Telegram and search for your bot by username
2. Click "Start" or send `/start`
3. Try these test messages:

```
Hello! Can you help me?

What's the weather like today?

https://www.youtube.com/watch?v=dQw4w9WgXcQ
Summarize this video

Search for the latest news about AI
```

## Troubleshooting

### "TELEGRAM_TOKEN environment variable is required"
- Make sure you created `.env` file
- Check that the token is correct (no extra spaces)

### "LLM_API_KEY environment variable is required"
- Add your API key to `.env` file
- Make sure there are no quotes around the key

### Bot doesn't respond in groups
- Make sure you mention the bot: `@yourbotname your message`
- OR reply to one of the bot's messages

### "You're sending messages faster than I can keep up"
- That's the bot's own per-user limit, not the provider's
- Adjust `RATE_LIMIT_PER_MINUTE` in `.env` (default 12; `0` disables it)

### Rate limiting / Too many requests from the provider
- The bot already retries 429s and 5xx with backoff (`LLM_MAX_RETRIES`)
- If it persists, wait a few minutes or reduce `MAX_HISTORY_MESSAGES`

## Next Steps

- Read the full [README.md](README.md) for advanced features
- Try different LLM providers
- Customize the system prompt in [bot.py](bot.py) (search for "You are a helpful AI assistant")
- Add the bot to group chats
- Run the tests: `python -m pytest`

## Commands

- `/start` - Welcome message
- `/help` - Same as `/start`
- `/clear` - Clear conversation history
- `/chatid` - Show chat and user IDs (whitelisted users only)

## Support

If you have issues:
1. Check the bot logs for errors
2. Verify your API keys are valid
3. Make sure you have internet connection
4. Check the [README.md](README.md) troubleshooting section

Enjoy your AI-powered Telegram bot!
