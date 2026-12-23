# Hmatsu (မှတ်စု)

*Hmatsu (မှတ်စု) — “notes.”* A project by **Team Pattinson**.

Capture a teacher's talk during a class period, transcribe it with the
**Raj-1.7B** Burmese speech-to-text model (locally on Apple Silicon or on our
own Railway server), turn it into structured notes and a study pack, and
deliver the summary to the classroom Telegram group (Notion optional) —
automatically.

```
┌──────────────────────────────┐   transcript    ┌─────────────────────────────┐
│  Classroom device (mic)      │ ──────────────▶ │  Hmatsu server on Railway   │
│  browser app or CLI recorder │   POST JSON     │                             │
│  local MLX on Apple Silicon  │                 │  stores session (Postgres)  │
│  or cloud ASR over HTTPS     │                 │  structures notes (LLM)     │
│  on-device 6 s chunk queue   │                 │  study pack and lecture chat│
└──────────────────────────────┘                 │  Telegram (Notion optional) │
  local mode: audio stays on the Mac             └─────────────────────────────┘
                                                    stdlib Python + Postgres
```

> Why transcription stays on the Mac: Raj's MLX runtime needs Apple Silicon.
> Railway is Linux, so your Mac does capture + transcription during/after the
> period and sends only the **text** to Railway. Audio never leaves your machine.
> **Windows / Linux / phones:** use the hosted cloud mode instead — any modern
> browser records audio and the Railway server transcribes it. No Mac or local
> Python install is needed.
>
> **Naming:** Hmatsu (မှတ်စု) is by **Team Pattinson**, on Railway project
> `Hmatsu` (`hmatsu-server` + `hmatsu-asr`) at
> `https://hmatsu-server-production.up.railway.app`. Legacy `ATHAN_*`
> environment names are still accepted as fallbacks.

## Folder layout

```
Hmatsu/                     # fresh clones (older local folders may still be Athan/)
├── model/Raj-1.7B/          # Raj weights (MLX + GGUF, ~4.4 GB) — Apache-2.0
├── app/
│   ├── main.py              # CLI: record / transcribe / upload
│   ├── capture.py           # microphone recording → chunked WAVs
│   ├── transcribe.py        # Raj MLX transcription (+ optional diarization)
│   ├── diarize.py           # optional pyannote speaker labels (Mac only)
│   ├── client.py            # upload transcript to the server
│   └── live_test/           # browser app (mic → transcript → notes; PWA)
├── server/                  # Railway-ready server (Dockerfile included)
│   ├── vad.py               # pure-stdlib VAD + speech-aware chunking
│   ├── lecture_chat.py      # BM25 retrieval for "ask your lectures"
│   ├── study.py             # quiz / flashcards / mind map / Anki export
│   └── burmese_text.py      # Myanmar normalization + Zawgyi detection
├── eval/benchmark_asr.py    # ASR comparison: CER / WER / RTF / hallucination rate
├── samples/promo-16k.wav    # short Burmese+English test clip
├── data/sessions/           # your recordings + transcripts (local only)
├── setup.sh                 # one-time environment setup
├── requirements.txt
└── THIRD_PARTY_NOTICES.md   # model/runtime licenses & attribution
```

## Moving this project

The whole folder is self-contained except the Python environment (which is
machine-specific). To move it anywhere (another folder or another Mac):

1. Copy the entire project folder (`Hmatsu/`, or the older `Athan/` name), including `model/` (~4.4 GB).
2. On the new machine run `./setup.sh` — it recreates `.venv`
   (Python 3.12 via `uv`; needs Apple Silicon + macOS, and `uv` installed:
   `brew install uv`). This local MLX path is macOS-only; Windows users use
   the hosted URL in a browser (see **Windows** below).
3. Done — all paths inside the code are relative to the project folder.

## Everything on Railway (current setup)

The whole pipeline can run in the cloud; only the **microphone** stays on the
operator's device — any modern browser on **Windows, macOS, Linux, iPhone or
Android** works (no Mac or local Python install needed in cloud mode):

```
Browser on Windows/Mac/phone (mic) ──WAV──▶ Railway: Hmatsu server (this repo's server/)
                            ├── /transcribe → ASR service (llama.cpp + Raj GGUF, private network)
                            ├── Postgres: stores transcript + cleaned text + notes (AI context)
                            ├── OpenRouter: clean-up + structured notes
                            ├── Notion (optional, off by default)
                            └── Telegram bot → classroom group chat
```

Open `https://<your-service>.up.railway.app/` (the server serves the UI at
`/`). Press Start → speak → Stop; everything after that is automatic.

Measured on Railway's CPU: **52 s of audio → 21 s** to transcribe
(~0.4× realtime, so about **24 min for a 1-hour class**), vs ~12 min with MLX
on an M4 Mac. The ASR context is finite, so the server splits any long WAV
into 30 s pieces before sending them (a 5-minute single request silently
truncated to 31 characters before this fix).

Two services in the Railway project:

| Service | Source | Notes |
|---|---|---|
| `hmatsu-server` | this repo, Dockerfile `server/Dockerfile` | public domain, `ASR_URL` points at `hmatsu-asr` |
| `hmatsu-asr` | this repo, Dockerfile `asr/Dockerfile` | llama.cpp at the pinned Raj revision + Raj GGUF, private network only, no public domain |
| `Postgres` | Railway database | referenced as `${{Postgres.DATABASE_URL}}` |

## Windows (and Linux / phone)

**Cloud mode works on Windows:** open `https://<your-service>.up.railway.app/`
in Chrome or Edge, fill Class settings, press Start and Stop — exactly like the
macOS path. Everything after recording runs on the Railway server (Linux).

What is still macOS-only, by design:

- **Local MLX transcription** (`app/transcribe.py`, `app/live_test/server.py`)
  and the `mlx-qwen3-asr` package — Apple's MLX runtime needs Apple Silicon.
  The CLI `record` command captures on Windows via `sounddevice`, but its
  default local transcribe step will stop with a clear message telling you to
  use cloud mode.
- `setup.sh` and `Hmatsu.command` are macOS launchers. On Windows just use the
  hosted web app. To run the Python server locally on Windows, use
  `py -3 server/server.py` with the environment variables from
  `server/env.example.txt` (stdlib + optional `psycopg[binary]`).
- The ASR service is a Linux Docker image on Railway; llama.cpp also supports
  native Windows if you ever want a local `llama-server.exe` with the Raj GGUF.

The evaluation harness works on Windows with `--backend http` / `--backend
hmatsu`; only `--backend mlx` needs a Mac. Unit tests run on Windows too
(`python -m unittest discover -s tests`).

## One-press UI (local, MLX — macOS Apple Silicon only)

```bash
./setup.sh        # one time
```

Then **double-click `Hmatsu.command`** in Finder (it starts the local server and
opens `http://127.0.0.1:8765/` in your browser). In the page:

1. Fill **Class settings** once: Subject, Title, and (to use the full
   pipeline) your **Hmatsu server URL** + **API token**. They are remembered
   in the browser on this Mac.
2. Press **Start** before class and **Stop** after.
3. Everything else is automatic: the Mac transcribes locally, then the
   finished transcript is uploaded to your server, which stores it, runs AI
   clean-up + structured notes, and posts to the classroom Telegram group.
   The page shows the final notes and delivery status.

Without a server URL the page still works fully offline: it shows AI notes
locally (using the LLM configured in `.env`) without uploading anything.
Keep the tab open for the period; the page holds a screen wake lock while
recording. `lsof -ti :8765 | xargs kill` stops the local server.

The page is also an installable PWA (`manifest.webmanifest`, `sw.js`,
`icon.svg`) with AudioWorklet capture (`recorder-worklet.js`). Every 6 s
audio chunk is written to IndexedDB before transcription, so a crash, refresh,
phone lock or campus-Wi-Fi drop does not lose the lecture: pending chunks and
the final upload retry automatically when online (and via Background Sync in
the service worker where the browser supports it), and an "Unfinished
lecture" banner lets you resume or discard the saved session.

After notes exist, the same page offers a **study pack** (interactive quiz,
flip flashcards, mind-map tree, Anki CSV/`.apkg` and mind-map downloads, and
sending the next quiz poll to the Telegram group), **"ask your lectures"**
chat with citation chips that jump back to `[MM:SS]` transcript lines, a
"listen to notes" button (when `TTS_URL` is configured) and whiteboard-photo
OCR (when `OCR_URL` is configured).

## Evaluating ASR models

`eval/benchmark_asr.py` compares models honestly on Burmese audio (CER with
Myanmar-aware units, WER, real-time factor and hallucination rate on silence
clips) and appends labelled runs to one Markdown table:

```bash
# local MLX Raj on a folder of clip.wav + clip.txt pairs
.venv/bin/python -m eval.benchmark_asr --audio-dir data/eval/clips --label Raj-1.7B-MLX
# the Railway llama.cpp ASR
python -m eval.benchmark_asr --manifest eval.jsonl --backend http \
  --asr-url http://127.0.0.1:8080 --label Raj-1.7B-GGUF --out results.md
# Optional FLEURS-Burmese loader (not yet run; install datasets + huggingface_hub)
python -m eval.benchmark_asr --fleurs my_mm --limit 50 --out results.md
```

See `eval/README.md` for the manifest format and metric definitions.

## Local usage (CLI)

```bash
cd Hmatsu   # older local copies: cd Athan
./setup.sh        # one time

# 1) Quick test with the bundled sample clip
.venv/bin/python -m app.main transcribe samples/promo-16k.wav

# 2) Record a 45-minute period, transcribe, upload (Ctrl-C stops early;
#    whatever was recorded is still transcribed and uploaded)
.venv/bin/python -m app.main record \
  --duration-sec 2700 --subject "Physics" --title "Chapter 4: Waves" \
  --server-url https://YOUR-APP.up.railway.app

# Pick a different mic (e.g. iPhone Continuity mic appears in the list):
.venv/bin/python -m app.main record --list-devices

# Transcribe an existing recording later / re-upload after a network hiccup:
.venv/bin/python -m app.main transcribe data/sessions/2026-12-16_153000_physics
.venv/bin/python -m app.main upload data/sessions/2026-12-16_153000_physics \
  --server-url https://YOUR-APP.up.railway.app
```

### Long sessions (up to 1 hour)

```bash
caffeinate -is .venv/bin/python -m app.main record \
  --duration-sec 3600 --subject Physics --server-url https://YOUR-APP.up.railway.app
```

- `--duration-sec 3600` records a full hour (`0` = until Ctrl-C).
- `caffeinate -is` keeps the Mac awake for the hour (system and display sleep).
- Disk: ~115 MB of WAVs per hour (16 kHz mono). Transcription ~13–15 min for
  the hour (measured ~0.22× realtime), ~2.5 GB RAM.
- The server handles long transcripts: chunked cleanup + structuring with
  automatic retry/backoff on LLM rate limits (`LLM_MAX_RETRIES`). Cleanup is
  capped at `TRANSCRIPT_CLEANUP_MAX_CHARS` (default 150000) and gracefully
  skipped beyond it; structuring always processes the full transcript.
- Everything is stored per 30 s chunk, so an interrupted hour is never lost.

Notes:

- Grant microphone permission to your terminal app first
  (System Settings → Privacy & Security → Microphone).
- Recordings are saved as 30s WAV chunks, so an interrupted period never
  loses everything. Each session folder ends up with `audio/`,
  `transcript.txt`, `transcript.json`, and `session.json`.
- The bundled browser app (`app/live_test/`) is a quick way to sanity-check
  the mic/model before class:
  `.venv/bin/python app/live_test/server.py` → open http://127.0.0.1:8765/

## Railway server

`server/server.py` is a small Python service (stdlib only, plus `psycopg` for
Postgres). Endpoints:

| Endpoint | Description |
|---|---|
| `GET /health` | liveness + config summary |
| `POST /api/sessions` | ingest a transcript (`{title, subject, started_at, transcript_text, segments}`), returns `202 {id}` and processes in the background |
| `GET /api/sessions` | list stored sessions |
| `GET /api/sessions/{id}` | full session incl. structured notes + delivery status |
| `POST /api/sessions/{id}/process` | re-run cleanup + structuring/delivery |
| `POST /api/chat` | ask across stored lectures (`{question, session_id?, limit?}`) → grounded `{answer, citations, declined, hits}` (BM25 retrieval; decline when unsupported) |
| `GET /api/sessions/{id}/study` | generated study pack: `{quiz, flashcards, mindmap}` (deterministic per notes) |
| `GET /api/sessions/{id}/mindmap` | mind map as Mermaid Markdown |
| `GET /api/sessions/{id}/anki` | flashcards as Anki CSV (`.apkg` with `?format=apkg` when the optional `genanki` is installed) |
| `POST /api/sessions/{id}/quiz` | send the next quiz item to the classroom Telegram group as a native quiz poll |
| `POST /api/tts` | proxy to `TTS_URL` (OpenAI-compatible) for audio study summaries; `503` when unconfigured |
| `POST /api/ocr` | proxy to `OCR_URL` for whiteboard/textbook photos; `503` when unconfigured |
| `POST /api/telegram/update` | Telegram webhook: bot updates (join greeting, `/history`, `/notes`, quiz buttons, …); verified by `X-Telegram-Bot-Api-Secret-Token`, not `API_TOKEN` |
| `GET /api/telegram/webhook` | current Telegram webhook registration (`getWebhookInfo`) |
| `POST /api/telegram/webhook` | (re)register the webhook (auto-registered on Railway at startup) |

Processing pipeline per session: **Burmese text normalization** (canonical
Myanmar mark order; Zawgyi input is detected and flagged, converted only when
a `zg2uni` binary is on PATH) → **transcript clean-up** (LLM fixes ASR
errors — misheard words, split Burmese syllables — while preserving
`[MM:SS]` timestamps; original is always kept, disable with
`TRANSCRIPT_CLEANUP=0`; an optional local Gemma 270M path can run first) → LLM
structuring — the notes **adapt to the subject** (the AI picks section
headings such as Formulas/Code/Timeline/Grammar patterns that fit the lesson),
items keep their `[MM:SS]` source markers (a Timestamps section is added to
the Markdown and optional Notion page) and a ready-to-share **Markdown**
version is attached to every result (the UI can download `.md` or print to
PDF) (long transcripts are chunked and consolidated; extractive fallback if
no LLM key) → optional Notion page (blocks past the 100-child create limit are
appended in batches) → Telegram message → optional agent webhook. Every external step is skipped
gracefully when its env vars are unset, and per-step status is recorded on
the session. Re-uploads of the same session are deduplicated (no duplicate
Notion pages or Telegram messages). All `/api/*` endpoints require the
`API_TOKEN` when one is set, including GETs. The UI endpoints `/transcribe`
and `/structure` require it too, and everything is rate-limited per IP
(auth failures: 10/min → 429; transcribe: 120/min; structure: 60/min;
Telegram webhook: 300/min). When a token is set, the web UI asks for the
password once on open (popup gate, verified against the server) and
remembers it on that device; auth failures forget any wrong saved password.
The page is served with `no-store`, CSP, `nosniff`, frame and referrer
policies. UI assets and JSON/markdown responses ≥ 1 KB are gzip-compressed
when the client accepts it (UI shell ~141 KB → ~35 KB, compressed once and
cached by file mtime); ASR calls share keepalive connections to the private
`hmatsu-asr` service. Passwords are never interpolated into SQL (all queries are
parameterized), Telegram HTML output is escaped, and the LLM prompts treat
transcripts as data — never as instructions.

### Deploy on Railway

The `Hmatsu` project is already set up: a `hmatsu-server` service built from
this GitHub repo (root directory `server/`) plus a `Postgres` database, with
`DATABASE_URL` wired as `${{Postgres.DATABASE_URL}}` and a public domain.

Setup from scratch:

1. Create a project, add a **Postgres** database, and create a service from
   this repo with **root directory `server/`** (it has a `Dockerfile`).
2. On the service, set `DATABASE_URL` to the Postgres reference
   (`${{Postgres.DATABASE_URL}}` from the dashboard's variable picker).
   No Volume is needed: sessions live in Postgres. Without `DATABASE_URL`
   the server falls back to SQLite in `DATA_DIR` (local dev).
3. Set the remaining variables below (see table) and generate a domain.
4. On your Mac, put the server URL + API token into the UI's Class settings,
   or pass `--server-url`/`--api-token` on the CLI.

### Environment variables (server)

| Variable | Required | Purpose |
|---|---|---|
| `API_TOKEN` | strongly recommended | shared secret; the client sends `Authorization: Bearer <token>` (set `HMATSU_API_TOKEN` locally — legacy `ATHAN_API_TOKEN` also works — or pass `--api-token`) |
| `DATABASE_URL` | for Railway | Postgres connection string (on Railway: `${{Postgres.DATABASE_URL}}`). When set, SQLite/`DATA_DIR` is ignored |
| `DB_POOL_SIZE` / `DB_POOL_IDLE_SEC` / `DB_POOL_PING_SEC` | optional | idle Postgres connection pool (default 8 idle connections, 300 s idle expiry, ping after 30 s idle). Avoids a fresh TCP+auth connection on every `db()` call; `DB_POOL_SIZE=0` disables pooling |
| `ASR_CONCURRENCY` | optional | parallel ASR pieces for long uploads (default 4, matching the ASR service's 4 llama.cpp slots); set 2 on a memory-tight container |
| `ASR_URL` | for Railway transcription | base URL of the ASR service (`asr/Dockerfile`, llama.cpp + Raj GGUF). Without it, `/transcribe` explains that no ASR is configured |
| `ASR_VAD` / `ASR_VAD_*` | optional, on by default | pure-Python voice activity detection (`server/vad.py`): skips silent audio, splits at speech pauses instead of hard 30 s cuts. `ASR_VAD=0` restores fixed splitting; thresholds tunable (`ASR_VAD_THRESHOLD`, `ASR_VAD_MIN_SILENCE_SEC`, …) |
| `ASR_REPEAT_FILTER` | optional, on by default | collapse repeated / near-duplicate ASR sentences and boilerplate loops (the classic hallucination failure); `0` disables |
| `ASR_THREADS_BATCH` / `ASR_BATCH_SIZE` / `ASR_UBATCH_SIZE` | optional (ASR service) | llama.cpp CPU knobs appended to `llama-server` only when set (batch-processing threads, logical/physical batch size). Defaults are unchanged; benchmark one at a time |
| `TTS_URL` / `TTS_MODEL` / `TTS_VOICE` | optional | OpenAI-compatible TTS endpoint for the "Listen to notes" button (e.g. a local Howard/llama.cpp server). Unset → the endpoint returns 503 and the UI hides the button |
| `OCR_URL` | optional | OCR endpoint for whiteboard/textbook photos (`{image_base64}` in, JSON out). Unset → 503 and hidden button |
| `HMATSU_DIARIZE`, `HF_TOKEN`, `DIARIZE_MODEL` | optional (Mac only) | speaker labels in local transcripts via pyannote (`pip install pyannote.audio`, ffmpeg, accepted model licence). Off unless `HMATSU_DIARIZE=1` (legacy `ATHAN_DIARIZE=1` also works) |
| `GENANKI` | optional | `pip install genanki` enables binary `.apkg` Anki export; otherwise flashcards download as CSV |
| `LOCAL_CLEANUP_URL` | optional | OpenAI-compatible endpoint of a local llama.cpp server running the tiny Gemma-3-270M Burmese cleanup model (`saturngod/gemma-3-270m-burmese-fix-GGUF`). Runs before the big-LLM cleanup with strict timestamp/digit/loop guards and safe fallback (`LOCAL_CLEANUP_MODEL`, `LOCAL_CLEANUP_ONLY=1`, …) |
| `UI_PATH` | optional | where the web UI lives (defaults to `app/live_test/index.html`; the Docker image sets `/app/ui/index.html`) |
| `DATA_DIR` | local dev only | where the SQLite fallback `hmatsu.db` lives (a legacy `athan.db` is adopted if present) |
| `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` | optional | AI structuring of notes (any OpenAI-compatible API). This project's preset: OpenRouter free — `LLM_BASE_URL=https://openrouter.ai/api/v1`, `LLM_MODEL=openrouter/free` (or pin e.g. `google/gemma-4-31b-it:free`). Long transcripts are chunked + consolidated. Without a key, a basic extractive fallback is used. Note free endpoints may log prompts |
| `TRANSCRIPT_CLEANUP=1` / `TRANSCRIPT_CLEANUP_MAX_CHARS` | optional, on by default with an LLM key | correct ASR errors with the LLM before structuring; original transcript preserved; long transcripts skip cleanup unless the cap is raised |
| `LLM_CONCURRENCY` / `LLM_PROVIDER_SORT` | optional | chunk LLM calls run in parallel (default 3, max 6) — set `LLM_PROVIDER_SORT=throughput` on OpenRouter to route to the fastest provider instead of the slow free pool. Structuring is single-pass up to 50k chars; longer transcripts chunk + consolidate. Per-phase timings are printed to the server log |
| `NOTION_TOKEN`, `NOTION_PARENT_PAGE_ID` | optional | create the structured notes page in Notion |
| `NOTION_VIA_MCP=1` | optional | create the Notion page through the official Notion MCP server (`@notionhq/notion-mcp-server` over stdio) instead of REST; falls back to REST on failure |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | optional | post the summary into the classroom group |
| `TELEGRAM_WEBHOOK_SECRET` | optional | secret Telegram must send with every webhook update (recommended; passed to `setWebhook`) |
| `TELEGRAM_WEBHOOK_URL` | optional | override the webhook URL; default on Railway is `https://$RAILWAY_PUBLIC_DOMAIN/api/telegram/update` |
| `TELEGRAM_POLLING` | optional | `1` = receive bot updates by long polling instead of a webhook (local dev, no public URL) |
| `AGENT_WEBHOOK_URL` | optional | POST the processed session to your own AI agent |
| `AGENT_OWNS_DELIVERY=1` | optional | let that agent own Notion + Telegram (built-ins skipped, no duplicates) |

### Notion setup (optional — not part of the current pilot)

1. Create an integration at notion.so/my-integrations → copy its secret (`NOTION_TOKEN`).
2. Share the parent page with that integration (page `…` → Connections → your integration).
3. `NOTION_PARENT_PAGE_ID` = the page ID from its URL.

### Telegram setup

1. Talk to **@BotFather** → `/newbot` → copy the token (`TELEGRAM_BOT_TOKEN`).
2. Add the bot to your classroom group. Get the group chat ID by messaging
   the group, then calling `https://api.telegram.org/bot<TOKEN>/getUpdates`
   and reading `message.chat.id` (groups look like `-100…`). With the bot
   running you can also just type `/chatid` in the group.
3. Set `TELEGRAM_CHAT_ID` to that ID (or save it from the web UI's Telegram panel).
4. The web UI's password popup also asks for your Telegram username and
   which group to send to (the bot must already be invited there); the
   username is announced in the group as “📤 Sent by @you” on every notes
   message and recorded in the .md header. Both are remembered per device.
5. Bot commands: when the server starts with a bot token it registers its
   command menu (`/history`, `/notes`, `/latest`, `/chatid`, `/help`) and
   receives updates. When the bot is added to a group it says hello and prints
   the chat id; `/history` lists every stored set of notes (.md) with its
   class and saved timestamps, `/notes <id>` resends one as a `.md` file, and
   `/latest` sends the most recent. Retrieval commands only work in the
   configured classroom chat. PDFs are made in the web UI (print → Save as PDF).
   On Railway the webhook registers itself from `RAILWAY_PUBLIC_DOMAIN`; locally
   run the server with `TELEGRAM_POLLING=1` instead (no public URL needed).

### Notion via MCP (optional)

Two MCP options, both producing the same structured page:

1. **Built-in MCP mode (unattended):** set `NOTION_VIA_MCP=1`. The server
   spawns the official `@notionhq/notion-mcp-server` over stdio (Node is in
   the Docker image), calls its `API-post-page` tool with the same payload
   as the REST path, and falls back to REST if MCP fails. This uses the
   same `NOTION_TOKEN` integration secret.
2. **External agent with hosted Notion MCP:** set `AGENT_WEBHOOK_URL` to
   your agent (e.g. an Eve/agent service wired to the hosted Remote Notion
   MCP at `mcp.notion.com`, whose `notion-create-pages` tool takes Markdown
   content) and `AGENT_OWNS_DELIVERY=1` so the built-in steps are skipped.
   The server POSTs `{session_id, structured, transcript_text, …}`; your
   agent creates the page via MCP and/or posts to Telegram itself. The same
   payload is available anytime from `GET /api/sessions/{id}`.

> Note: the hosted Remote Notion MCP (`mcp.notion.com`) authenticates via
> OAuth (or a Business/Enterprise MCP token) — it does not accept plain
> integration tokens — which is why the unattended server path uses the
> stdio MCP server or REST with `NOTION_TOKEN`.

## Privacy & permission

You are recording a teacher and a classroom. Get permission from the
teacher/school first and follow your school's recording policy. Transcripts
are personal data: keep `API_TOKEN` set, keep the Railway volume private,
and don't commit `data/` or `.env` files (already in `.gitignore`).

## Troubleshooting

- `Bad CPU type in executable` for system Python → use `./setup.sh`; it uses
  uv-managed Python 3.12 and ignores broken Intel system builds.
- Upload fails (no network on campus Wi-Fi) → the transcript stays local;
  re-run the `upload` command above later.
- Wrong mic picked → `--list-devices`, then `--device <index-or-name>`.
- MP3/M4A files: the pipeline works with WAV internally; for manual files use
  WAV (no ffmpeg needed).

## License

Raj-1.7B weights are **Apache-2.0** (Raj adaptations © Aung Zay Thant 2026;
upstream Qwen3-ASR © Alibaba Cloud) — free for personal, educational, and
commercial use with attribution. See `THIRD_PARTY_NOTICES.md` and
`model/Raj-1.7B/LICENSE`. The capture/server code in this project is yours
to use and modify as you like.
