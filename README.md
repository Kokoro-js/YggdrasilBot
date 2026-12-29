<div align="center">

# YggdrasilBot

**An LLM agent that lives in QQ group chats, and remembers them.**

It answers when it is asked, checks its facts with real tools, reads what people post (links, files, images,
chat-log forwards), keeps a searchable long-term memory of each group, and can do actual work in a sandboxed
Linux workspace. All of it is configured live from a web dashboard.

[![CI](https://github.com/FYWinds/YggdrasilBot/actions/workflows/ci.yaml/badge.svg)](https://github.com/FYWinds/YggdrasilBot/actions/workflows/ci.yaml)
![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![NoneBot2](https://img.shields.io/badge/NoneBot2-Milky%20%2B%20OneBot%20v11-ea5252)
![pydantic-ai](https://img.shields.io/badge/agents-pydantic--ai-E92063)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-ParadeDB-4169E1?logo=postgresql&logoColor=white)
![Kubernetes](https://img.shields.io/badge/runs%20on-Kubernetes-326CE5?logo=kubernetes&logoColor=white)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

[Features](#features) · [Architecture](#architecture) · [Quick start](#quick-start-local-development) · [Deployment](deploy/README.md) · [Development](#development)

</div>

---

## Features

### Conversation

| | |
|---|---|
| **Answers when addressed** | Triggers on an @mention, a reply to the bot, or its name in the text. Trigger rules (keywords, regex, scope, roles, cooldowns, priorities) are data, edited and tested in the dashboard. Other bots never trigger it: accounts tagged `[bot]`, official QQ bots and an ignore list. |
| **Checks before it answers** | The chat agent searches the web, reads the sources, and looks up the group's own history before it writes. Replies are QQ merged-forward cards with sections and cited sources. The agent may also decide a message wasn't meant for it and stay silent. |
| **Follow-ups keep the thread** | Replying to one of its answers (chat or TL;DR) within an hour continues that answer's conversation: the model still has what it looked up and said, and only gets the chat since then plus the new question. The chat it sees marks who replies to whom. A reply to a TL;DR goes on as a chat, with the chat tools, skills and workspace: on Claude models that take a system message and tool definitions inside the conversation (Opus 4.8, the 5 family except Sonnet 5), these arrive after the question, so what the provider cached of the summary's run is still read. |
| **Recalling the question stops it** | Recalling the message that asked the bot (or having an admin recall it) stops the run if the answer hasn't gone out yet, whether it is still queued or the model is mid-answer. Nothing is posted, and the same question can be asked again. |
| **Takes feedback** | When a member tells the bot it got something wrong, that something is broken, what they wish it did, or that it did well, the bot writes it down (`record_feedback`) with their words and the answer they were replying to. The superusers get a private message, and the dashboard's 反馈 page lists the remarks and marks them handled. |
| **TL;DR** | Reply `tldr` / `太长不看` / `总结一下` to a message, link, file or forwarded chat log and get a summary of it. Asking again for the same target within a few minutes gets a reaction instead of a second summary. |
| **Persona and prompts** | Name, voice, reply style, quoting and status reactions per group; every prompt is a Jinja template you can override. |
| **Operations by chat** | Superusers give the ops agent natural-language instructions to inspect or change configuration (`@bot ops <指令>` in a group, `ops <指令>` in private chat), and approve or reject held replies in private chat with `通过` / `拒绝` / `改`. |

### Understanding what people post

| Input | How |
|---|---|
| Links | `read_url`: fast HTTP extraction with a browser TLS fingerprint (curl_cffi) and site adapters (bilibili and YouTube videos with their subtitles as a timed transcript, GitHub repos, folders, files, issues, pull requests and profiles through the public API, Tangled code, Hacker News and Lobsters threads with all comments, Telegram, X, Statuspage incidents, Ubuntu CVEs, Hugging Face model and dataset cards, MSN articles, ...), then a real Chrome for JavaScript-only or blocked pages, then (optionally) the DeepSeek Fetch API for pages neither can read from your IP, such as many Chinese platforms. A link's `#fragment` starts the text at that section, and JSON API responses are compacted (no ids, API cross-links or signatures). Login walls, captchas, cookie-consent walls and anti-bot block pages come back as a clear error, not a hallucinated summary. |
| X | `read_x` reads a post with its full text, quoted post, poll, community note, conversation and images through FxTwitter, falling back to the official X API. `search_x` asks Grok (xAI Responses API with its `x_search` tool) to search X and summarize the posts with links; when no Grok key is configured or the call fails, it falls back to X News stories and recent posts from the official X API. Both are pay per use; their keys are stored as search providers. |
| Files | PDF, Office documents, text and code via markitdown and pypdfium2. Scanned PDFs are sent to vision models as page images. |
| Images | Vision models see the original; otherwise a vision route describes and transcribes it (OCR fallback). Animated GIF/WebP stickers become one sheet of up to 16 frames, sampled where the picture changes (every 0.1–0.3 s), because models only read an animation's first frame. Images from earlier in the chat can be opened by message id, and expired QQ image links are re-signed transparently. |
| Chat-log forwards | Expanded recursively, nested forwards included. The bot's own forwards hand their pictures back as handles, so a later request can look at one, draw over it or send it again. |
| Cards, replies, mentions | Normalized into readable text with stable `名字(QQ号)` labels. |

### Long-term memory

The worker turns the raw message stream into memory the agent can search:

- **Topics**: messages are segmented into topics with titles, summaries, keywords and participants. Topics close when a conversation goes idle; recalled messages trigger a recompute.
- **Glossary**: group slang and in-jokes are mined nightly and defined from real examples.
- **Profiles**: per-member interests, recurring themes and facts, built from closed topics. The `get_profile` tool shows the ten highest-weighted facts.
- **Curation**: an hourly job rates closed topics and profile facts 1–5 with the topic and profile routes, weights them by size, supporting messages and age, merges duplicate facts, keeps at most `memory.facts_per_user` active facts per member, and archives what falls below `memory.topic_archive_below_weight` / `memory.fact_archive_below_importance`. Archived items leave search, digests, profile updates and prompts but stay in the console, where they can be restored.
- **Daily digests**: one summary of each day in a fixed plain-text format (overview, then numbered events with message counts and participants).
- **Hybrid search**: BM25 with the jieba tokenizer (ParadeDB `pg_search`) plus pgvector embeddings, fused with RRF, over messages, topics, glossary and digests.
- **Stickers**: custom stickers seen in chat are saved on first sight (QQ image links expire quickly), counted per group, and described, tagged and moderation-flagged by a vision model (`sticker` route). Flagged stickers stay enabled unless `moderation.disable_unsafe_stickers` is on, but the bot never sends them on its own.
- **Sticker drops** (`sticker_drop`, off by default): every five minutes, once enough members' messages came in since the last decision, a decision model (`sticker_pick` route: `typesafe/jev-1.14` or another model on OpenRouter's Decisions API, or `gemini-decision-1` on Google's own, picked by the provider's base URL) judges whether the live chat invites a sticker and picks one from the collected stickers whose tags are nearest to the last messages (embedding similarity; a sticker the bot sent in the past week rarely comes up again). Without an embedding route the candidates are a weighted sample instead (log-compressed use counts, so rare ones get picked too; recent picks weigh less). A daily cap, a minimum gap, an activity window, a fit threshold and a final dice roll (skipped when the fit is above `sure_fit`) keep it occasional.
- **Picture search** (`image_embedding` route, a multimodal embedding model such as `wemm-embedding-2b`): every photo and sticker members send gets a vector, so `search_images` and the console's 图片 page find them by what they show, or by a similar picture ("who posted this before?"). The vectors and who sent what are kept; the pictures themselves are a size-capped cache of shrunk copies (`gallery.cache_max_mb`, 1 GB by default, the longest unseen go first). A picture that left the cache is only reachable through QQ, which deletes it about 30 days after it was sent. `python -m yggdrasil.app.cli images-backfill` indexes what is already in the message history.
- **Privacy**: members can say `不要记我` / `记得我` / `忘记我` (with an @mention) to opt out, opt back in, or delete what was stored about them.
- **Link cards**: `xgg <link>` (or `xgg` as a reply to a message with one) sends a post as a picture of a card: X, Weibo, Xiaohongshu, Bilibili videos, Reddit and YouTube. The card has the text in Chinese with the original below, the pictures or the video's cover, the counts, and on X the posts it answers and the one it quotes; GIFs follow as moving pictures. The `translate` route's model translates and refuses what the bot does not discuss; a post it or the provider's safeguard refuses shows only the reason. Chinese posts from Weibo, Xiaohongshu and Bilibili need no translation and are sent without a model. Quoting the card in a chat or tldr request gives the bot its full text.
- **Starting over**: `/clear` (with an @mention) keeps the group's earlier chat out of later requests; words after it are answered right away. A reply to a request the model provider refused, or to the bot's notice about it, is answered without that chat too. Searching the history still finds everything.

### Doing real work: sandbox workspaces

With the optional sandbox, the chat model gets persistent Linux workspaces, one per topic. Each is its own
gVisor pod, claimed from a warm pool.

- `sh` runs shell scripts; `py` is a persistent IPython kernel with a scriptable headless Chromium.
- `background` runs long commands and reports back to the group when they finish.
- Code in a workspace can call the chat model's own tools and fetch chat images and files by reference (`tool(...)` / `media(...)` in `py`, `ygg tool` / `ygg media` in shell scripts and background jobs), so one script can batch dozens of searches or page reads. Tokens are per chat run or job, with their own call limit (30 per run, 120 per job by default).
- That code can also fetch the group's stored chat as a CSV (`media("chat?days=7&user=123")`: a time range, the last 30 days by default, and optionally certain members; recalled messages and members who asked not to be recorded are left out), so questions like "what does everyone keep saying" or "draw a word cloud" are answered by counting instead of from a few search results. It needs `search_history` among the group's tools.
- Services started in a workspace can be published on a public link, on a domain reserved for untrusted content.

### Rendering

`render_markdown`, `render_mermaid` and `render_html` turn tables, diagrams, math and code into crisp images
(GitHub-style Markdown with Shiki and KaTeX, every Mermaid diagram type, sanitized inline HTML) via a warm
Chromium page pool, typically in well under a second.

Images go into a reply by reference: a render, a drawing (`generate_image`, up to 8 per request), a workspace
`show()`, a chat or web picture is an `img#N` handle, and each section of the reply lists the handles to place right
after it (at most 4 per reply). Unreferenced images are never sent. Every embedded picture passes the group's output
image moderation, except rendered pages; a drawing is moderated when it is made. Workspace code can call the render
tools and `generate_image` too, and fetch the result to work on it.

### Safety and operations

- **Input filter**: regular expressions set in the console (`input_filter`, globally or per group). When any line of a request or of the message it quotes matches one, the request is refused with a configurable message and no model is called. The surrounding chat is not checked, and superusers' `ops` commands are exempt.
- **Moderation**: an optional Qwen3Guard classifier checks requests and replies. Suspicious replies are held for a superuser's review instead of being sent.
- **Guardrails in code**: per-user and per-group concurrency limits with bounded queues, a daily token budget per group, usage limits per run, SSRF-guarded fetching, untrusted content fenced in prompts, and action tools only handed to a run once the speaker is allowed to use them.
- **Dashboard**: providers and model routes, groups and per-group settings, triggers (with a live tester), versioned prompts, stickers, picture search, search providers, memory browser, review queue, sandbox workspaces and a searchable, permanent history of background jobs with their full event logs, and invocation history with tool calls, token usage and latency. Every configuration change is audited.
- **Observability**: OpenTelemetry traces, metrics and logs, with invocations linked to their traces.
- **Any model**: OpenAI- and Anthropic-compatible providers, a model route per task (chat, tldr, vision, memory, moderation, embeddings, ...) with fallbacks; model capabilities come from models.dev.

## Architecture

```mermaid
flowchart LR
  qq([QQ]) <--> yogurt["<b>Yogurt</b><br/>Milky · recommended"]
  qq <--> snowluma["<b>SnowLuma</b><br/>OneBot v11 · alternative"]
  bot -- "WebSocket /event + HTTP /api" --> yogurt
  snowluma -- reverse WebSocket --> bot

  subgraph cluster[Kubernetes namespace]
    bot["<b>bot</b><br/>NoneBot2 + FastAPI<br/>agents · dashboard · /api"]
    worker["<b>worker</b><br/>taskiq<br/>memory pipelines"]
    scheduler["<b>scheduler</b><br/>cron"]
    pg[("PostgreSQL<br/>pg_search + pgvector")]
    redis[("Redis")]
    render["<b>render</b><br/>Chromium: Markdown/HTML to PNG"]
    browser["<b>browser</b><br/>real Chrome for read_url"]
    embed["embeddings<br/>llama.cpp"]
    guard["moderation<br/>llama.cpp"]
    sandbox["sandbox workspaces<br/>gVisor pods"]
  end

  scheduler --> redis --> worker
  bot & worker --> pg
  bot & worker --> redis
  bot --> render
  bot & worker --> browser
  bot & worker --> embed
  bot --> guard
  bot <--> sandbox
  bot & worker --> llm["LLM providers<br/>OpenAI / Anthropic format"]
  admin([Admin browser]) -- SSO proxy --> bot
```

One image serves the bot, worker, scheduler and migration roles. The bot owns the single QQ connection
(`yggdrasil/qq/`): it dials out to a Milky endpoint (Yogurt) or accepts a OneBot v11 reverse WebSocket (SnowLuma);
heavy work runs in the worker, and anything the worker wants to say goes back through the bot.

<details>
<summary><b>What happens when someone @-mentions the bot</b></summary>

```mermaid
sequenceDiagram
  autonumber
  participant U as Group member
  participant O as QQ endpoint
  participant B as Bot
  participant A as Chat agent
  participant T as Tools
  U->>O: @bot question (+ link / image / quote)
  O->>B: message event
  B->>B: store message, route trigger, check rate limits and roles
  B->>B: moderation (optional), build context: recent chat, attachments, workspace state
  B->>A: run with the group's persona and tools
  loop until it can answer
    A->>T: web_search, read_url, search_history, view_image, sh, render_markdown, ...
    T-->>A: results
  end
  A-->>B: structured reply (sections, sources) or silence
  B->>B: output moderation (optional), hold for review if flagged
  B->>O: merged-forward card (+ rendered images)
  O->>U: reply
```

</details>

<details>
<summary><b>Agent tools</b></summary>

| Group | Tools |
|---|---|
| Web | `web_search`, `read_url`, `search_x`, `read_x` |
| Attachments | `view_image`, `read_file`, `expand_forward` |
| Group memory | `search_history`, `get_messages_around`, `recent_chat`, `search_images`, `lookup_glossary`, `get_profile` |
| Pictures (in chat the skill `draw`, loaded on demand) | `render_markdown`, `render_mermaid`, `render_html`, `generate_image` |
| Workspaces | `open_workspace`, `sh`, `py`, `sandbox_put`, `reset_workspace` |
| Background jobs | `background`, `jobs`, `cancel_job` |
| Actions (in every run) | `recall_message` (only when the speaker may have that message recalled), `record_feedback` (where `tools.feedback` is on) |
| QQ group (skill `qq`, loaded on demand where `tools.skills` has it) | `member_info`, `group_info` (name, size, announcements, essence messages), `get_avatar`, `group_files`, `upload_file` (workspace file to the group files), `nudge` (pokes the requester), `bot_status` (the bot itself: version, pod, uptime, QQ connection, models, the group's last 24 hours, database and Redis) |
| Memory (skill `memory`, same) | `list_topics`, `edit_topic`, `set_topic_status` (end, archive, restore), `save_term`, `delete_term`, `list_facts`, `save_fact`, `set_fact_status`, `edit_profile`, `clear_profile`, `set_recording`. A member changes only their own profile; topics, the glossary and other profiles take a superuser |

</details>

## Tech stack

| Layer | Choice |
|---|---|
| Runtime | Python 3.13, uv, NoneBot2 (FastAPI driver) with the Milky and OneBot v11 adapters behind the bot's own QQ layer, Alconna |
| Agents | pydantic-ai (OpenAI and Anthropic model classes), structured outputs, usage limits |
| Storage | PostgreSQL 18 with ParadeDB (`pg_search` BM25 + jieba, `pgvector`), SQLAlchemy 2 async, Alembic |
| Background | taskiq + Redis |
| Dashboard | React 19, Vite, shadcn/ui, TanStack Query/Router, client generated from the OpenAPI schema |
| Render service | Node + TypeScript, Playwright Chromium, markdown-it, Shiki, KaTeX, Mermaid, DOMPurify |
| Browser service | Google Chrome (headed, Xvfb), patchright, nodriver, curl_cffi for the plain-HTTP tier |
| Sandbox | kubernetes-sigs/agent-sandbox, gVisor, sandboxd (REST + gRPC), IPython |
| Local inference | llama.cpp: Qwen3-Embedding-0.6B, Qwen3Guard-Gen-0.6B |
| Observability | OpenTelemetry (OTLP/HTTP), loguru JSON logs |
| Quality | ruff, basedpyright, pytest against real Postgres, Redis and sandboxd |

## Quick start (local development)

You need [uv](https://docs.astral.sh/uv/), Node 22+, Docker (or any OCI runtime) and a QQ endpoint logged in to
the bot's QQ account: [Yogurt](https://acidify.ntqqrev.org/docs/yogurt/start) (Milky, recommended) or SnowLuma
(OneBot v11).

```sh
# 1. Postgres with pg_search + pgvector, and Redis
docker run -d --name ygg-pg -p 5432:5432 \
  -e POSTGRES_USER=ygg -e POSTGRES_PASSWORD=ygg -e POSTGRES_DB=ygg paradedb/paradedb:0.26.0-pg18
docker run -d --name ygg-redis -p 6379:6379 redis:8

# 2. Configuration
cp .env.example .env    # then set YGG_SECRET_KEY (command inside); ONEBOT_ACCESS_TOKEN only for SnowLuma

# 3. Dependencies and schema
uv sync
uv run alembic upgrade head

# 4. Run the bot, the worker and the scheduler
uv run python -m yggdrasil
uv run taskiq worker yggdrasil.app.worker.broker:broker yggdrasil.app.worker.tasks
uv run taskiq scheduler yggdrasil.app.worker.broker:scheduler yggdrasil.app.worker.tasks
```

**Yogurt (Milky).** Install it with `npm install -g @acidify/yogurt` and run `yogurt` once in an empty directory;
it writes `config.json` there. Stop it and set:

- `protocol.uin` to the bot's QQ number, `protocol.os` to `Linux` and `protocol.version` to a fixed Linux QQ build
  such as `46494` (current builds reject `fetched`);
- `protocol.signApiUrl` and `protocol.pcLagrangeSignToken`: a PC signing API (Lagrange V2 style). Yogurt ships
  none; bring your own;
- `milky.http.accessToken` to a random token, and `milky.reportSelfMessage` to `false` (the bot records its own
  messages).

Start `yogurt` again and scan the QR code it prints with the bot account's phone; it exits if another account
scans. The session is kept, so later starts log in by themselves. The bot connects out to Yogurt (WebSocket
`/event`, HTTP `/api`) once its address and token are set in the dashboard (below), not in `.env`.

**Alternative: SnowLuma (OneBot v11).** Point its **reverse WebSocket client** at
`ws://127.0.0.1:8192/onebot/v11/ws` with `ONEBOT_ACCESS_TOKEN` as access token, array message format and self
messages off. Both adapters are always registered; nothing else changes on the bot's side.

`.env.example` runs the bot on port 8192, where the dashboard's dev server expects the API.

Then open the dashboard. Either build it once (`cd web && npm ci && npm run build`; the bot serves `web/dist`
at http://127.0.0.1:8192/), or run the dev server:

```sh
cd web && npm install && npm run dev    # Vite proxies /api to 127.0.0.1:8192
```

With `YGG_ENV=dev` and `YGG_DEV_ADMIN_EMAIL` set, the dashboard needs no login. In it:

1. **设置 → QQ 连接** (Yogurt): address `http://127.0.0.1:3000` and the Milky access token. The bot connects at
   once and the card shows the account it reached or why it can't; the token is stored encrypted with
   `YGG_SECRET_KEY`, changing it reconnects, clearing it disconnects.
2. **Providers**: add an LLM provider (OpenAI- or Anthropic-format base URL and key) and an embedding provider.
3. **Models**: map the task routes (`chat`, `tldr`, `vision`, `memory_*`, ...) and activate an embedding space.
4. **Groups**: enable a group. @-mention the bot there.

<details>
<summary>Optional: render service and API-only mode</summary>

```sh
# Render service (render_* tools)
docker build -t ygg-render render
docker run -d --name ygg-render -p 8580:8080 --tmpfs /tmp --shm-size 1g ygg-render
# Browser service (read_url's real-Chrome tier); built from the repository root
docker build -t ygg-browser -f browser/Dockerfile .
docker run -d --name ygg-browser -p 8680:8080 --tmpfs /tmp --shm-size 1g ygg-browser
# then set YGG_RENDER_URL=http://127.0.0.1:8580 and YGG_BROWSER_URL=http://127.0.0.1:8680 in .env

# Instead of the bot: the dashboard API alone, without a QQ connection
uv run uvicorn yggdrasil.app.admin.standalone:app --port 8192
```

</details>

## Deployment

Production runs on Kubernetes. [`deploy/README.md`](deploy/README.md) walks through a complete install, and
[`deploy/example/`](deploy/example) contains the manifests: Postgres (CloudNativePG), Redis, the migration job,
bot, worker, scheduler, Yogurt or SnowLuma, render, embeddings and moderation, network policies, an SSO-protected
dashboard route, and an optional sandbox component.

## Development

```sh
uv sync --locked
uv run ruff format --check . && uv run ruff check .
uv run basedpyright
uv run alembic upgrade head && YGG_TEST_DB=1 uv run pytest -q
(cd web && npx tsc -b --noEmit)
(cd render && npx tsc --noEmit -p .)
```

Database tests run only with `YGG_TEST_DB=1`, against the Postgres that `POSTGRES_*` names; use a disposable
database, since they delete rows. Without the flag they are skipped, and any other test that reaches the database
fails. Redis is faked in-process; `YGG_SECRET_KEY` must be set. Bot-side sandbox tests use an in-memory sandboxd. The
tests of the sandbox image itself (in-sandbox helpers, backend conformance) need a sandboxd container
(`sandbox/Dockerfile`, target `sandboxd-test`) and `YGG_TEST_SANDBOXD_REST` / `_GRPC` / `_TOKEN`; they are skipped
otherwise. CI (`.github/workflows/ci.yaml`) runs the image tests in the `sandbox-v*` release job and everything else
on every push and pull request, including a `web` job that regenerates and builds the dashboard client.

After changing the admin API, regenerate the dashboard client:

```sh
uv run python -m yggdrasil.app.admin.dump_openapi > web/openapi.json && (cd web && npm run gen)
```

### Repository layout

```
yggdrasil/      each layer imports only from those above it in this list; tests/test_architecture.py checks it
  core/           platform and storage: config, logging, telemetry, db/, runtime settings, prompts/ (Jinja templates)
  qq/             QQ protocol layer: Milky and OneBot v11 backends, message segments and what they say as text
  llm/            model routes, streaming, balances
  tools/          web reading and search, documents, rendering client; browser/ is the browser service
  sandbox/        workspaces: sandboxd, Kubernetes claims, records (qq, llm, tools and sandbox do not import each other)
  domain/         what the bot knows and keeps, and how it speaks
    chat/           message storage, history, backfill, names
    memory/         topics, glossary, profiles, digests, hybrid search
    stickers/       sticker collection, vision tagging and sticker drops
    gallery/        picture index: collection, cache, vectors, search
    media/          downloading pictures and files, preparing them for models and for QQ
    transcript/     what a run said and did, for the console
    delivery/       sending: text, pictures, merged forwards, notices to admins
    moderation/     input filter, guard model, review queue
    jobs/           background jobs in workspaces
    triggers/       commands and the rules that start them
    stores/         configuration tables: settings, groups, routes, providers, admins, bans
  runs/           one request from admission to answer
    execution/      limits, recalls, the run itself, bookkeeping
    agent/          chat / tldr agents: context building, tools, on-demand skills, tool bridge
    pipeline/       chat, tldr and job reports
    linkcard/       link cards
    ops/            natural-language admin agent
  app/            ways in: bot/ (NoneBot plugin), admin/ (dashboard API), worker/ (taskiq), cli.py
  devtools/       synthetic seed data
migration/      Alembic migrations
web/            dashboard (React)
render/         render service (Node + Chromium)
sandbox/        workspace image (sandboxd, Python, Chromium, helpers)
deploy/         deployment guide and example manifests
```

### Releases

Each image is released by its own git tag; one commit may carry several:

| Tag | Image |
|---|---|
| `vX.Y.Z` | `yggdrasil-bot:vX.Y.Z` (bot, worker, scheduler, migration) |
| `sandbox-vX.Y.Z` | `yggdrasil-sandbox:vX.Y.Z` |
| `render-vX.Y.Z` | `yggdrasil-render:vX.Y.Z` |
| `browser-vX.Y.Z` | `yggdrasil-browser:vX.Y.Z` |

## Sponsors

**[NearToken](https://neartoken.cc)** sponsors YggdrasilBot. It is a unified AI API gateway: one OpenAI-compatible
API key for the models of many providers.

## Acknowledgements

YggdrasilBot is built on these open-source projects. Thanks to everyone who writes and maintains them.

| Area | Projects |
|---|---|
| QQ access | [Yogurt](https://github.com/LagrangeDev/acidify) (Milky), [SnowLuma](https://github.com/SnowLuma/SnowLuma) (OneBot v11) |
| Bot framework | [NoneBot2](https://github.com/nonebot/nonebot2) |
| Agents | [pydantic-ai](https://github.com/pydantic/pydantic-ai) |
| Storage and search | [PostgreSQL](https://www.postgresql.org), [ParadeDB](https://github.com/paradedb/paradedb), [pgvector](https://github.com/pgvector/pgvector), [SQLAlchemy](https://github.com/sqlalchemy/sqlalchemy), [Alembic](https://github.com/sqlalchemy/alembic) |
| Background jobs | [taskiq](https://github.com/taskiq-python/taskiq), [Redis](https://github.com/redis/redis) |
| Local models | [llama.cpp](https://github.com/ggml-org/llama.cpp), [Qwen3-Embedding](https://github.com/QwenLM/Qwen3-Embedding), [Qwen3Guard](https://github.com/QwenLM/Qwen3Guard) |
| Reading the web | [curl_cffi](https://github.com/lexiforest/curl_cffi), [trafilatura](https://github.com/adbar/trafilatura), [patchright](https://github.com/Kaliiiiiiiiii-Vinyzu/patchright), [nodriver](https://github.com/ultrafunkamsterdam/nodriver) |
| Documents | [markitdown](https://github.com/microsoft/markitdown), [pypdfium2](https://github.com/pypdfium2-team/pypdfium2) |
| Rendering | [Playwright](https://github.com/microsoft/playwright), [markdown-it](https://github.com/markdown-it/markdown-it), [Shiki](https://github.com/shikijs/shiki), [KaTeX](https://github.com/KaTeX/KaTeX), [Mermaid](https://github.com/mermaid-js/mermaid), [DOMPurify](https://github.com/cure53/DOMPurify) |
| Sandboxes | [agent-sandbox](https://github.com/kubernetes-sigs/agent-sandbox), [gVisor](https://github.com/google/gvisor) |
| Dashboard | [React](https://github.com/facebook/react), [Vite](https://github.com/vitejs/vite), [shadcn/ui](https://github.com/shadcn-ui/ui), [TanStack Query](https://github.com/TanStack/query) and [Router](https://github.com/TanStack/router), [Hey API](https://github.com/hey-api/hey-api) |
| Tooling | [uv](https://github.com/astral-sh/uv), [ruff](https://github.com/astral-sh/ruff), [basedpyright](https://github.com/DetachHead/basedpyright), [loguru](https://github.com/Delgan/loguru) |

## License

[GNU Affero General Public License v3.0 or later](LICENSE). If you run a modified version as a network service,
you must offer its users the corresponding source.
