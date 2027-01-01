# Ultimate Macroeconomics Dashboard

Technical stack (not exhaustive):

![Visual Studio Code](https://img.shields.io/badge/Visual%20Studio%20Code-0078d7.svg?style=for-the-badge&logo=visual-studio-code&logoColor=white)
![Google Gemini](https://img.shields.io/badge/google%20gemini-8E75B2?style=for-the-badge&logo=google%20gemini&logoColor=white)
![Claude](https://img.shields.io/badge/Claude-D97757?style=for-the-badge&logo=claude&logoColor=white)
![Docker](https://img.shields.io/badge/docker-%230db7ed.svg?style=for-the-badge&logo=docker&logoColor=white)
![GitHub](https://img.shields.io/badge/github-%23121011.svg?style=for-the-badge&logo=github&logoColor=white)
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![uv](https://img.shields.io/badge/uv-%23DE5FE9.svg?style=for-the-badge&logo=uv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-%23FE4B4B.svg?style=for-the-badge&logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)
![Pydantic](https://img.shields.io/badge/pydantic-%23E92063.svg?style=for-the-badge&logo=pydantic&logoColor=white)
![Polars](https://img.shields.io/badge/polars-0075ff?style=for-the-badge&logo=polars&logoColor=white)
![LangGraph](https://img.shields.io/badge/langgraph-%231C3C3C.svg?style=for-the-badge&logo=langgraph&logoColor=white)
![NVIDIA Triton](https://img.shields.io/badge/nvidia%20triton-%2376B900.svg?style=for-the-badge&logo=nvidia&logoColor=white)
![Postgres](https://img.shields.io/badge/postgres-%23316192.svg?style=for-the-badge&logo=postgresql&logoColor=white)
![Qdrant](https://img.shields.io/badge/qdrant-%23dc2626.svg?style=for-the-badge&logo=qdrant&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-%233F4F75.svg?style=for-the-badge&logo=plotly&logoColor=white)
![DuckDuckGo](https://img.shields.io/badge/duckduckgo-de5833?style=for-the-badge&logo=duckduckgo&logoColor=white)

[`Ultimate Macroeconomics Dashboard`](https://github.com/aleksey-karasev/Ultimate-Macroeconomics-Dashboard) is an AI-powered macroeconomic analytics tool: a **multi-page Streamlit dashboard** talking directly to Postgres + Qdrant and to FastAPI micro-services for the AI analyst, forecasting, clustering, on-demand data ingestion, document conversion, and a sandboxed Python executor, plus an NVIDIA Triton Inference Server hosting all model inference. It covers World Bank, Yahoo Finance, Binance crypto, FRED US-state and Eurostat EU-regional (NUTS-2) data, plus a **30 000+** article news RAG corpus — **70+** World Bank indicators, **90+** Yahoo Finance tickers, and **150+** prebuilt charts.

## Images

|                          |                          |
|--------------------------|--------------------------|
|  ![Dashboard screenshot 1](app/assets/01.png)  |  ![Dashboard screenshot 2](app/assets/02.png)  |
|  ![Dashboard screenshot 3](app/assets/03.png)  |  ![Dashboard screenshot 4](app/assets/04.png)  |
|  ![Dashboard screenshot 5](app/assets/05.png)  |  ![Dashboard screenshot 6](app/assets/06.png)  |
|  ![Dashboard screenshot 7](app/assets/07.png)  |  ![Dashboard screenshot 8](app/assets/08.png)  |
|  ![Dashboard screenshot 9](app/assets/09.png)  |  ![Dashboard screenshot 10](app/assets/10.png)  |
|  ![Dashboard screenshot 11](app/assets/11.png)  |  ![Dashboard screenshot 12](app/assets/12.png)  |

## Architecture

The stack is a set of `Docker` containers following a strict micro-service design, each container responsible for one capability. The dashboard is at **`http://localhost:8501`**.

**Application services**

* `app` — the multi-page Streamlit dashboard (this is what the user opens in the browser). It talks **directly** to the backend: the read-only Postgres role for page reads, Qdrant for the news/RAG pages, and the agent / forecaster / clustering / docling HTTP APIs. The AI chat supports **multimodal input** — attach text/image/audio/document files or record a voice message and it normalizes them (transcribes audio via Whisper, converts documents via `docling`, forwards images to the vision model) before streaming to the agent.
* `agent` — `FastAPI` backend hosting the multi-agent AI analyst (LangGraph supervisor + specialised workers).
* `forecaster` — `FastAPI` adapter that forwards time-series forecasting requests (ARIMA family, Prophet, Chronos, moving-average, XGBoost) to `triton` over gRPC.
* `clustering` — `FastAPI` adapter that forwards unsupervised clustering requests (KMeans, DBSCAN, …) to `triton` over gRPC.
* `downloader_extra` — `FastAPI` micro-service that ingests additional data on demand from five sources (World Bank indicator, Yahoo ticker, Binance pair, FRED state indicator, Eurostat NUTS-2 dataset), called by the agent.
* `python_sandbox` — `FastAPI` sandbox that executes LLM-generated Plotly/Polars code in an isolated environment.
* `docling` — `FastAPI` micro-service that converts uploaded documents (`.pdf` / `.docx` / `.pptx` / `.xlsx`) to Markdown for the chat's file input. PDFs use docling's VLM pipeline, offloading OCR inference to a **cloud OpenAI-compatible endpoint** (configured under `docling.vlm` in `config.yaml`); Office formats parse locally.
* `triton` — NVIDIA Triton Inference Server: hosts every forecasting + clustering model (python backend, CUDA/cuML where supported). No vLLM/VLM. Internal-only ports.

**Data services**

* `db` — relational database (`PostgreSQL 18`) for World Bank indicators and WITS trade flows, Yahoo Finance, Binance crypto, FRED US-state and Eurostat EU-NUTS2 data.
* `vector_db` — vector database (`Qdrant`) for news + curated-news + World Bank document embeddings.
* `downloader_general` — fetches the initial dataset into both databases, then stays running as an incremental update scheduler that keeps each source fresh.

**Observability & operations**

* Langfuse v4 traces the AI analyst and embedding downloads. It uses PostgreSQL, ClickHouse, Redis and SeaweedFS. Open the UI at <http://localhost:3000>.
* Grafana + Prometheus + OpenTelemetry (`grafana`, `prometheus`, `otel-collector`, `blackbox_exporter`) — external container/service resource + health monitoring; Grafana at `http://localhost:3001`, Prometheus at `http://localhost:9092`.
* `backup` — scheduled cloud backups of the dashboard Postgres database, Qdrant and Langfuse ClickHouse via `rclone`.

## Quick start

**Already running the dashboard?** Read the [v0.21 upgrade notes](#upgrade-to-v021) before restarting. The default embedding model and cloud backup settings have changed.

Prerequisites: Docker (with the Compose plugin) and a working **NVIDIA GPU + the NVIDIA Container Toolkit** — the `triton` service reserves the GPU for all model inference.

```bash
# 1. Clone the v0.21 release
git clone --branch v0.21 https://github.com/aleksey-karasev/Ultimate-Macroeconomics-Dashboard
cd Ultimate-Macroeconomics-Dashboard/

# 2. Create the `.env` file (fill in your secrets)
cp .env.example .env
$EDITOR .env

# 3. Check shared.openai_* and set backup.enabled to false unless you use cloud backups
$EDITOR _container_data/config.yaml

# 4. Build and run
docker compose up --build
```

On first boot, the stack downloads the datasets and inserts them into both databases (relational and vector). How long this takes depends heavily on your network speed, but it usually takes 1–2 hours. The dashboard is not available while the data is downloading; once the download completes, it becomes available at <http://localhost:8501>.

### Upgrade to v0.21

If you still run v0.19, [back up Grafana](#monitoring) and [migrate Langfuse from v3](#upgrade-langfuse-from-v3) with the v0.20 files first.

When upgrading from v0.20, keep your Compose project name, `.env`, data volumes and `_container_data/downloader_general/.download_completed`. Merge your local settings into the v0.21 `_container_data/config.yaml` so you retain the new `clickhouse`, `downloader_general.wits` and `scheduler.sources.wits` sections. Check these settings before starting the containers:

1. **News search:** Keep your [existing embedding model and vector size](#required-configyaml-keys) until you can back up and re-embed your Qdrant collections. You can switch chat models immediately.
2. **Cloud backups:** Set `backup.enabled: false` to opt out, or [verify the rclone destination and retention policy](#cloud-backups). The new archive mount recreates the ClickHouse container and briefly interrupts tracing.

Rebuild the affected services. With the default scheduler settings, `downloader_general` imports [WITS trade flows](#global-economic-network) on startup without repeating the full download.

```bash
docker compose up -d --build langfuse_clickhouse backup downloader_general agent app
```

### Required `.env` variables

| Variable                   | Purpose                                                                |
| -------------------------- | ---------------------------------------------------------------------- |
| `POSTGRES_USER`            | Postgres superuser created natively by the `postgres:18` image on first boot. |
| `POSTGRES_PASSWORD`        | Password for the superuser.                                            |
| `POSTGRES_DB`              | Default database created on first boot.                                |
| `POSTGRES_LLM_USER`        | Read-only role used by the AI analyst and the Streamlit dashboard to query the database. |
| `POSTGRES_LLM_PASSWORD`    | Password for the read-only role (rotatable; takes effect on next boot). |
| `QDRANT__SERVICE__API_KEY` | Bearer token protecting the Qdrant HTTP API.                           |
| `OPENAI_API_KEY`           | API key for the LLM provider in `config.yaml`; also used for embeddings and Whisper audio transcription. |
| `FRED_API_KEY`             | API key for FRED (GeoFRED) US-state indicator ingestion.               |
| `LANGFUSE_*`               | Langfuse project keys (`PUBLIC`/`SECRET`), first-boot login (`INIT_USER_*`), and self-host infra secrets (`ENCRYPTION_KEY`, `SALT`, `NEXTAUTH_SECRET`, and the backing-store passwords). |
| `LANGFUSE_S3_SECRET_ACCESS_KEY` | Required SeaweedFS secret for the `langfuse` S3 identity. Generate a fresh value with `openssl rand -hex 32`. |
| `GRAFANA_ADMIN_PASSWORD`   | Password for the Grafana `admin` login.                                |

> Never commit `.env`

### Required `config.yaml` keys

The defaults use OpenRouter. Set `OPENAI_API_KEY` to your OpenRouter key, or adapt these values for another OpenAI-compatible provider:

```yaml
shared:
  openai_base_url: https://openrouter.ai/api/v1
  openai_llm_model: openai/gpt-6.2-sol
  openai_llm_model_fast: openai/gpt-6-luna
  openai_plot_max_tokens: 4096
  openai_embedding_model: openai/text-embedding-3-large
  openai_embedding_model_max_tokens: 8192
  openai_embedding_model_dimensions: 3072
```

GPT-6.2 Sol handles planning, SQL, chart generation and interpretation. Its chart description budget includes reasoning tokens. GPT-6 Luna handles screening, search and other lighter tasks. The downloader and analyst use the same embedding model for documents and queries.

**Existing Qdrant data:** If you indexed with `openai/text-embedding-3-small`, keep that model and `openai_embedding_model_dimensions: 1536` until you can re-embed the `*_webhose`, `actually_relevant` and `world_bank` collections. Back up Qdrant first. The new model produces 3,072-dimensional vectors and requires rebuilding those collections. A restart or scheduled update leaves existing vectors in place. You can upgrade the chat models independently.

The chat's multimodal inputs are configured the same way: voice/audio transcription under `whisper:` (defaults to the same OpenAI-compatible endpoint) and document OCR under `docling.vlm:` (`base_url` + `model` of a cloud OpenAI-compatible vision endpoint) — both authenticate with the shared `OPENAI_API_KEY`. See [`_container_data/config.yaml`](_container_data/config.yaml) for the full schema.

## Global Economic Network

Open **Other data → [Global Economic Network](http://localhost:8501/trade_network)**. Choose a country and select **Exports** or **Imports**. Each arrow points from exporter to destination. For example, select Germany and click the arrow to France to compare both directions over time.

* Choose 5, 10, 15 or 20 partners. Click a country to centre the network on it. Drag nodes, zoom or hide **Partner links** to isolate direct trade.
* Use the year slider or **Play** to follow changes from the first available year. The Plotly ranking and bilateral history update when you release the slider, pause playback or select a flow.
* Colour by World Bank region or annual trade community. NetworkX computes weighted Louvain communities and directional degree centrality on the full annual network. **Network reach** is the share of other economies connected in the chosen direction. **Top 5 share** uses the country's total recorded trade in that direction.

[World Bank WITS TradeStats](https://wits.worldbank.org/witsapiintro.aspx) supplies annual merchandise exports across all products (`XPRT-TRD-VL`). Values are in current US dollars. Imports are inferred from partners’ export reports and can differ from official import totals. Reporting coverage varies by year. The network includes positive flows between distinct economies in the World Bank catalogue. It excludes aggregates and unspecified partners. Gaps in the history indicate missing observations.

On [upgrade](#upgrade-to-v021), the default scheduler fills a missing `wits_trade_flows` table on startup. `_container_data/config.yaml` sets the initial `downloader_general.wits.start_year` (2000 by default) and `max_parallel_reporters`. `scheduler.sources.wits` checks weekly for years newer than each exporter's last report. It leaves earlier reports unchanged.

Docker builds the TypeScript/D3.js component automatically. For a local Streamlit checkout, run these commands from the repository root before starting the app, and rebuild after editing the component:

```sh
pnpm --dir app/network install --frozen-lockfile
pnpm --dir app/network build
```

## Langfuse tracing

The web service provisions the project and login from `.env` on first boot. SeaweedFS creates the private `langfuse` bucket in `langfuse_seaweedfs_data`. Signed media links use <http://localhost:9090> for browsers on the Docker host. The agent uploads chat attachments over the `langfuse_storage` network using `langfuse.media_internal_host` from `config.yaml`. The old console port 9091 is unused.

To check a local installation without calling an LLM, run the following from the repository root. This writes one synthetic observation with a small text attachment in the `smoke-test` environment. It checks token usage through the observations API, downloads the signed attachment and verifies that unsigned access fails.

```bash
docker compose up -d --wait langfuse_web langfuse_worker
docker compose run --build --rm --no-deps -T agent python - --in-container < scripts/smoke_langfuse.py
```

To check the published port from the Docker host as well, run `uv run --frozen --project agent --env-file .env python scripts/smoke_langfuse.py`.

### Upgrade Langfuse from v3

For the v0.19 stack, schedule a maintenance window and keep the same Compose project name throughout. Review the [Langfuse v4 migration guide](https://langfuse.com/self-hosting/upgrade/upgrade-guides/upgrade-v3-to-v4) for any external SDKs or legacy API consumers. The default v4 backfill can require about three times the current ClickHouse storage, plus space for a second copy of the bucket.

1. **While still on v3.225.15**, pause trace producers, let the worker drain and check for unfinished migrations. Resolve any failed jobs or incomplete v3 jobs before proceeding. The five `20260701_v4_step_*` jobs are dormant on v3.

   ```bash
   docker compose stop agent downloader_general
   docker compose exec -T db sh -c 'psql -U "$POSTGRES_USER" -d langfuse' <<'SQL'
   SELECT name, failed_at, failed_reason FROM background_migrations
   WHERE finished_at IS NULL;
   SQL
   ```

2. Stop the old Langfuse services. Back up the `langfuse` PostgreSQL database, ClickHouse, Redis, the MinIO volume and the existing secrets. The v0.19 scheduler covers only the dashboard database and Qdrant. Keep these backups for rollback and **never run `docker compose down -v` during migration**.

   ```bash
   docker compose stop langfuse_web langfuse_worker langfuse_minio langfuse_clickhouse
   ```

3. Switch to the v0.20 files. Keep `LANGFUSE_MINIO_PASSWORD` in `.env` and add a new `LANGFUSE_S3_SECRET_ACCESS_KEY`. Preserve the other keys. Upgrade ClickHouse first, then copy the entire old bucket over S3. The migration override uses the existing MinIO volume and refuses to create a missing source volume.

   ```bash
   docker compose up -d --wait langfuse_clickhouse
   docker compose -f docker-compose.yaml -f docker-compose.langfuse-migration.yaml run --rm langfuse_copy
   ```

4. **Continue only if the copy and byte comparison succeed.** The copy can be rerun before starting v4. Remove the temporary MinIO container, keeping its volume, then start v4 and run the smoke test.

   ```bash
   docker compose -f docker-compose.yaml -f docker-compose.langfuse-migration.yaml rm -sf langfuse_minio
   docker compose up -d --wait langfuse_web langfuse_worker
   docker compose run --build --rm --no-deps -T agent python - --in-container < scripts/smoke_langfuse.py
   ```

5. Rebuild and restart the producers with Python SDK v5. If you run Prometheus, [update the monitoring services](#monitoring) to pick up the new probe targets.

   ```bash
   docker compose up -d --build agent downloader_general
   ```

Older traces appear gradually. Check **Background Migrations** in Langfuse and verify a historical trace and its media before retiring the old credentials. The optional `20260701_v4_step_5_drop_pid_tid_sorting_tables` job stays pending by default. To roll back after v4 starts, restore the pre-upgrade backups and the previous images together.

## Local MCP servers

`.mcp.json` configures read-only MCP access to Postgres, ClickHouse, Grafana, and Langfuse. Run MCP clients from the repository root so the pinned `uvx` commands can find `scripts/mcp-overrides.txt`. ClickHouse's HTTP API is exposed only on loopback (`127.0.0.1:8123`); the other services use their existing local ports.

If you use `direnv`, review and approve [`.envrc`](.envrc) to load `.env` and generate the Langfuse Basic-auth token from your project keys. For manual setup, run the following before starting the MCP client:

```bash
set -a; source .env; set +a
export LANGFUSE_MCP_BASIC_AUTH="$(printf '%s' "${LANGFUSE_PUBLIC_KEY}:${LANGFUSE_SECRET_KEY}" | base64 | tr -d '\n')"
```

`scripts/check_config.py` validates the MCP configuration and rejects mutable `:latest` images or missing MCP package pins. Live MCP connectivity is intentionally not tested in CI because it depends on the local environment.

## Contributing

See the [contribution guide](CONTRIBUTING.md) to set up a development checkout on `dev`, run checks for a single service and prepare a change for review.

## Continuous integration

GitHub Actions runs on pull requests targeting `dev` or `main`, and on pushes to those branches. It does **not** automatically merge branches. The workflow includes:

* formatting, Ruff linting, `ty`, lockfile checks, and unit/component tests for all 10 Python services;
* Taplo TOML formatting/linting and markdownlint-cli2 checks using the shared root configs;
* Docker builds for the application services that fit hosted runners;
* the complete Playwright dashboard suite against deterministic offline fixtures and health stubs for GPU/external services.

Run the local equivalents with `uv run pytest` in each service and `uv run --with pyyaml==6.0.3 python scripts/check_config.py`.

## LLM requirements

The agent needs a model with reasoning, tool/function calling, vision, and ≥256k context. Any recent flagship from OpenAI, Google, Anthropic, Qwen, or DeepSeek works. Local models served via [vLLM](https://github.com/vllm-project/vllm) on a powerful GPU also work.

## Custom theming

The active colour palette is controlled by `_container_data/themes.yaml`, read directly by the Streamlit `app`. Each theme defines a token tree that the app exposes as colour tokens across the pages and registers as a Plotly template. To change the palette, set the `active` key (or add a theme that covers every token — no rebuild needed):

```yaml
active: dark
...
```

## Adding extra indicators

To add more World Bank indicators to the dashboard, append them to `_container_data/_configs/world_bank_download_config.json`. Each top-level key is one dashboard page:

```json
{
    "General Economics Indicators": [
        {
            "name": "GDP",
            "id": "NY.GDP.MKTP.CD",
            "db": 2
        },
        {
            "name": "GDP_PPP",
            "id": "NY.GDP.MKTP.PP.CD",
            "db": 2
        },
        ...
    ],
    ...
}
```

`downloader_general` will pick the new entries up on the next clean boot. Already-running stacks can fetch new data on demand via the AI analyst (which delegates to `downloader_extra`) — this covers World Bank indicators, Yahoo tickers, Binance pairs, FRED state indicators, and Eurostat NUTS-2 datasets.

## Cloud backups

The optional `backup` service captures three stores in sequence and uploads them to an [rclone](https://rclone.org/)-supported remote (S3, Backblaze B2, Google Drive, …). Each run writes:

* `postgres/<db>_<timestamp>.dump` — a `pg_dump` custom-format archive of the dashboard database.
* `qdrant/<name>.snapshot` — a full-storage Qdrant snapshot.
* `clickhouse/<db>_<timestamp>.zip` — a native `BACKUP DATABASE` archive of Langfuse's entire ClickHouse database (`default`). It includes all tables and their data, views, materialized views and `schema_migrations`. New tables are included automatically.

The captures have separate points in time. **For full Langfuse recovery**, also preserve the separate `langfuse` PostgreSQL database, Redis, the SeaweedFS bucket and your secrets. The scheduled job does not capture those.

**Check the destination before starting.** The v0.21 configuration enables backups at startup and every hour to `main:Backup/umd`. Without `rclone.conf`, the job skips each run. Use a dedicated directory: after a successful upload, the default retention policy deletes **all files older than seven days** under that path. Set `backup.enabled: false` to disable the schedule.

**Configure backups:**

1. Create the rclone remote. Copy the example and edit it, or generate one interactively:

   ```bash
   cp _container_data/backup/rclone.conf.example _container_data/backup/rclone.conf
   # or, interactively (writes the same file):
   rclone config --config _container_data/backup/rclone.conf
   ```

   `rclone.conf` holds cloud credentials and is gitignored — never commit it.

2. Edit the `backup:` block in `_container_data/config.yaml`:

   ```yaml
   backup:
     enabled: true                # master on/off switch
     interval_minutes: 60         # how often to back up
     run_on_start: true           # also back up immediately on container start
     rclone_remote: "s3remote"    # must match a [remote] name in rclone.conf
     rclone_path: macro-backups   # destination dir/bucket under that remote
     retention_days: 7            # prune remote backups older than N days (negative = keep forever)
   ```

3. Check `LANGFUSE_CLICKHOUSE_PASSWORD` in `.env`. The job uses the existing Langfuse credential. The `clickhouse:` block in `_container_data/config.yaml` must match `langfuse_clickhouse` in Compose. On an existing installation, applying the new archive mount recreates the ClickHouse container and briefly interrupts tracing. The data volume is preserved.

   ```bash
   docker compose up -d --build langfuse_clickhouse backup
   docker compose logs -f backup
   ```

Allow enough free space under `_container_data/backup/` for all three files. ClickHouse writes its ZIP in a temporary directory under `clickhouse/`, shared with the server at `/var/lib/clickhouse/backups`. The job moves the completed ZIP into staging. If any capture fails, including an empty ClickHouse database before Langfuse has created its tables, the scheduler skips upload and pruning and retries next interval. After a successful upload, it prunes remote files older than `retention_days`. Set `backup.enabled: false` and restart the backup service to pause the schedule.

**Restore** (run inside the service so it has `rclone` + `pg_restore` + the mounted config):

```bash
# list what's on the remote
docker compose run --rm backup python restore.py --list

# restore a Postgres dump (overwrites the target DB)
docker compose run --rm backup python restore.py --postgres macro_2026-07-04T12-00-00Z.dump

# download a Qdrant snapshot and print its (restart-based) recovery steps
docker compose run --rm backup python restore.py --qdrant full-snapshot-....snapshot
```

Postgres restore is automated (`pg_restore --clean --if-exists`); a full Qdrant snapshot is recovered into storage at Qdrant startup, so `restore.py` downloads it and prints the exact steps.

**Restore ClickHouse** on a fresh instance with the same database name. Keep Langfuse web and worker stopped until recovery is complete, since web runs migrations on startup. The command refuses a target containing any tables or views, even if they have no rows. Pass only the ZIP filename from `--list`:

```bash
docker compose stop backup langfuse_worker langfuse_web
docker compose up -d --wait langfuse_clickhouse
docker compose run --rm --no-deps backup python restore.py --clickhouse default_2026-07-04T12-00-00Z.zip
```

The helper downloads the ZIP into the shared directory, runs `RESTORE DATABASE` and removes the temporary download. Once the other Langfuse stores are ready, run `docker compose up -d langfuse_web langfuse_worker backup` and verify a historical trace.

## Monitoring

Container and service health is monitored **externally** by a fully open-source **Grafana + Prometheus + OpenTelemetry** stack — deliberately separate from the dashboard so it keeps reporting even when the app is down. Every container is treated as an external service: both its resources and its health are tracked from the outside, with no per-service instrumentation. Open **Grafana at `http://localhost:3001`** (log in as `admin` with `GRAFANA_ADMIN_PASSWORD` from your `.env`). It gives you, out of the box:

* **Container and host metrics** — the OpenTelemetry Collector reads the Docker socket with `docker_stats` and the host's `/proc` and `/sys` with `host_metrics`. Prometheus keeps 15 days of history.
* **Per-service health checks** — a **blackbox exporter** runs HTTP probes against each service's health endpoint (`agent`, `forecaster`, `clustering`, `downloader_extra`, `python_sandbox`, `docling`, `app`, `triton`, `vector_db`, `langfuse_web`, `langfuse_worker`, `langfuse_seaweedfs`) and TCP probes for Postgres, ClickHouse and Redis.
* Three provisioned dashboards — **Containers**, **Host**, and **Service health** — backed by **Prometheus** (`http://localhost:9092`), which also scrapes Triton's native inference/GPU metrics.

Set `GRAFANA_ADMIN_PASSWORD` in `.env` before first boot. For an existing installation, stop Grafana and [back up its database](https://grafana.com/docs/grafana/latest/upgrade-guide/upgrade-v13.0/#back-up-the-grafana-database) in `grafana_data` before upgrading to Grafana 13. Apply the new images and their matching configuration together. This leaves the app services running.

```bash
docker compose up -d --wait otel-collector prometheus blackbox_exporter grafana
```

To change a health probe later, edit the `blackbox-http` or `blackbox-tcp` targets in `_container_data/prometheus/prometheus.yml` and restart `prometheus`.

## Disclaimer

All data is sourced from third-party providers and presented as-is. The author makes no representations about its accuracy or completeness.

## License

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
