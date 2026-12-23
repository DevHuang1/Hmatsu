# Hmatsu server (Railway)

Dependency-free Python service: stores class transcripts, structures them
into notes, creates a Notion page, and posts to Telegram.

The Telegram bot also receives updates: it greets a group when added and
answers `/history`, `/notes`, `/latest`, `/chatid`, `/help`. On Railway the
webhook registers itself from `RAILWAY_PUBLIC_DOMAIN`; for local dev set
`TELEGRAM_POLLING=1` (long polling, no public URL needed). Set
`TELEGRAM_WEBHOOK_SECRET` to have Telegram sign every webhook request.

## Run locally

```bash
python3 server.py --host 127.0.0.1 --port 8766
```

## Deploy on Railway

1. New service from this repo/folder with **root directory = `server/`**
   (Dockerfile is picked up automatically; port from `PORT` env).
2. Attach a **Volume at `/data`** and set `DATA_DIR=/data` for persistence.
3. Set env vars: `API_TOKEN` (required for public use), and optionally
   `LLM_API_KEY`/`LLM_BASE_URL`/`LLM_MODEL`, `NOTION_TOKEN`,
   `NOTION_PARENT_PAGE_ID`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`,
   `AGENT_WEBHOOK_URL`. See the main README for setup instructions.

Endpoints and full pipelineDocs: see `../README.md`.
