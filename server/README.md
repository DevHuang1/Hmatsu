# Hmatsu server

Python service (stdlib only, plus `psycopg` when `DATABASE_URL` is set):
stores class transcripts, structures them into notes with an LLM
(extractive fallback when no LLM key is configured), optionally creates a
Notion page (off by default), and posts to Telegram.

Storage is **Postgres on Railway** in production (`DATABASE_URL`); locally
it falls back to a SQLite file (`hmatsu.db` under `DATA_DIR`, legacy
`athan.db`/`raj.db` are adopted if present). No volume is required.

The Telegram bot also receives updates: it greets a group when added and
answers `/history`, `/notes`, `/latest`, `/chatid`, `/help`. On Railway the
webhook registers itself from `RAILWAY_PUBLIC_DOMAIN`; for local dev set
`TELEGRAM_POLLING=1` (long polling, no public URL needed). Set
`TELEGRAM_WEBHOOK_SECRET` to have Telegram sign every webhook request.

Health: `GET /health` (shallow, env-only booleans) and
`GET /health?deep=1` (adds cached DB + ASR reachability checks).

## Run locally

```bash
python3 server.py --host 127.0.0.1 --port 8766   # from server/, or python3 -m server.server from the repo root
```

## Deploy on Railway

1. Service from this repo with **root directory `/`** and Dockerfile
   **`server/Dockerfile`** (the image bundles the web UI from
   `app/live_test/` and sets `UI_PATH=/app/ui/index.html`).
2. Attach the **Postgres** service and reference its `DATABASE_URL`.
   No volume needed (Postgres holds all state).
3. Set env vars: `API_TOKEN` (required for public use), `ASR_URL`
   (private-network URL of the `hmatsu-asr` service), and optionally
   `LLM_API_KEY`/`LLM_BASE_URL`/`LLM_MODEL`, `NOTION_TOKEN`,
   `NOTION_PARENT_PAGE_ID`, `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`,
   `AGENT_WEBHOOK_URL`, `CORS_ALLOW_ORIGIN`. See `env.example.txt` in
   this folder (canonical server list) and the main README.
