# Deployment Guide

## Deploying to Railway

Railway is a platform that makes it easy to deploy and host your Telegram bot.

### Prerequisites

1. A GitHub account with your repository pushed
2. A Railway account (sign up at https://railway.app)
3. Your bot token and LLM API key ready

### Deployment Steps

#### 1. Push Your Code to GitHub

```bash
git init
git add .
git commit -m "Initial commit"
git remote add origin https://github.com/YOUR-USERNAME/telegram-llm-bot.git
git branch -M main
git push -u origin main
```

#### 2. Deploy to Railway

1. Go to [Railway](https://railway.app) and sign in
2. Click **"New Project"**
3. Select **"Deploy from GitHub repo"**
4. Select your `telegram-llm-bot` repository
5. Railway will automatically detect the Python project

#### 3. Configure Environment Variables

In the Railway dashboard for your project:

1. Go to the **Variables** tab
2. Add the following environment variables:

**Required:**
- `TELEGRAM_TOKEN` - Your bot token from @BotFather
- `LLM_PROVIDER` - e.g., `openai-compatible`
- `LLM_API_KEY` - Your LLM API key
- `LLM_MODEL` - e.g., `llama-3.3-70b-versatile`
- `LLM_BASE_URL` - e.g., `https://api.groq.com/openai/v1`

**Needed for web search:**
- `SEARCH_ENGINE` - Default: `tavily`
- `TAVILY_API_KEY` - Required when `SEARCH_ENGINE=tavily`
- `BRAVE_API_KEY` - Required when `SEARCH_ENGINE=brave`

Don't set `SEARCH_ENGINE=duckduckgo`. It needs no key, but it's unauthenticated
scraping and now returns `202 Ratelimit` on every backend.

**Optional:**
- `MAX_HISTORY_TURNS` - Default: `30` exchanges
- `ENABLE_TOOLS` - Default: `true`; set `false` to disable web search, URL fetch, and YouTube
- `DB_PATH` - Default: `history.db` (see "Persistent History" below)
- `RATE_LIMIT_PER_MINUTE` - Default: `12`; `0` disables
- `LLM_MAX_RETRIES` - Default: `3`
- `ALLOWED_USERS` / `ALLOWED_GROUPS` - Comma-separated ID allowlists

A malformed ID in either allowlist is logged and skipped rather than crashing
the bot — but that chat silently won't be allowed, so check the startup logs
for `contains a malformed ID` after changing them.

#### 4. Deploy

Railway will automatically:
1. Install dependencies from `requirements.txt`
2. Start the bot using `Procfile`
3. Keep the bot running 24/7

#### Persistent History

Conversation history is stored in SQLite at `DB_PATH`. **Railway containers have
an ephemeral filesystem**, so by default history is wiped on every redeploy
(though it does survive ordinary restarts and crashes).

To keep history across deploys:

1. In the Railway dashboard, add a **Volume** to the service
2. Mount it at, say, `/data`
3. Set `DB_PATH=/data/history.db`

If you don't care about history surviving deploys, leave `DB_PATH` unset.

#### Only Run One Instance

The bot uses long-polling (`getUpdates`), not webhooks. Two instances sharing a
token will fight over updates and both behave erratically. If the bot is
deployed, stop it before running `python bot.py` locally against the same
`TELEGRAM_TOKEN` — or use a second bot from @BotFather for local testing.

#### 5. Monitor Your Bot

In the Railway dashboard:
- **Deployments** tab: See deployment status
- **Logs** tab: View bot logs in real-time
- **Metrics** tab: Monitor resource usage

### Important Notes

#### Pricing

Railway offers:
- **Free tier**: $5 credit per month (usually enough for a bot)
- **Pro tier**: Pay for what you use

Monitor your usage to stay within limits.

#### Bot Restarts

The bot will automatically restart if it crashes (configured in `railway.json`).

#### Environment Variables

Never commit your `.env` file! Railway uses its own environment variable system.

#### Updates

To update your bot:
```bash
git add .
git commit -m "Update message"
git push
```

Railway will automatically redeploy.

### Troubleshooting

#### Bot Not Starting

1. Check logs in Railway dashboard
2. Verify all required environment variables are set
3. Check that `TELEGRAM_TOKEN` is correct

#### Bot Not Responding

1. Check logs for errors
2. Verify LLM API key is valid and has credits — `python test_llm.py` makes one
   real call and reports exactly why it failed
3. Make sure no second instance is polling the same token
4. In a group, check the chat ID is in `ALLOWED_GROUPS` (send `/chatid` to find it)

The bot now reports failures rather than saying "I encountered an error" for
everything — an invalid key, a rate limit, and a provider outage each produce a
distinct message.

#### Search Not Working

`202 Ratelimit` in the logs means `SEARCH_ENGINE` is still `duckduckgo`. Set
`SEARCH_ENGINE=tavily` and add `TAVILY_API_KEY`.

#### Out of Memory

If the bot crashes due to memory:
1. Reduce `MAX_HISTORY_TURNS` (try `10`)
2. Consider upgrading Railway plan
3. Check for memory leaks in logs

### Alternative Deployment Options

- **Heroku**: Similar to Railway, use same Procfile
- **Google Cloud Run**: Containerized deployment
- **AWS EC2**: Traditional VPS hosting
- **DigitalOcean**: VPS with more control
- **Render**: Another PaaS option
- **VPS**: Any VPS with Python 3.10+

For VPS deployment, simply:
```bash
git clone https://github.com/YOUR-USERNAME/telegram-llm-bot.git
cd telegram-llm-bot
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your keys
python bot.py
```

Use `screen`, `tmux`, or `systemd` to keep it running.

### Production Best Practices

1. **Monitoring**: Set up alerts for bot downtime
2. **Backups**: Keep your configuration backed up; back up the `DB_PATH` volume
   if conversation history matters
3. **Updates**: Regularly update dependencies. `yt-dlp` in particular goes stale
   fast — bump it first when YouTube extraction starts failing
4. **Security**: Rotate API keys periodically. Restrict access with
   `ALLOWED_USERS` / `ALLOWED_GROUPS`; without them the bot is public and anyone
   who finds it spends your API budget
5. **Logs**: Monitor logs for errors or abuse. The bot token is redacted from
   log output, but treat logs as sensitive anyway
6. **Rate Limiting**: `RATE_LIMIT_PER_MINUTE` caps each user; the provider has
   its own limits on top, which the bot retries with backoff
7. **Tests**: `python -m pytest` needs no network or API keys, so it's safe to
   run in CI

### Cost Optimization

- Use cheaper LLM models (e.g., `gpt-4o-mini` or Groq's free tier)
- Reduce `MAX_HISTORY_TURNS` to save tokens
- Use DuckDuckGo search (free) instead of paid alternatives
- Monitor usage to avoid unexpected costs

### Support

- Railway Docs: https://docs.railway.app/
- Railway Discord: https://discord.gg/railway
- Check bot logs first when troubleshooting
