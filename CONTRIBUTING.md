# Contributing to Ultimate Macroeconomics Dashboard

Pick an [open task](TODO.md) or [report an issue](https://github.com/aleksey-karasev/Ultimate-Macroeconomics-Dashboard/issues). If the scope is unclear or the change is unplanned, discuss it with the maintainer first.

For bug reports, name the page or service, give steps to reproduce the problem and describe what you expected and what happened. For data problems, include the source, indicator or ticker, region and date range. Remove credentials and private data from logs and screenshots.

## Run your first check

Work on `dev`. With Python 3.12 and [uv](https://docs.astral.sh/uv/) installed, try the clustering service first. Its tests mock calls to Triton, so you can run them without Docker, a GPU or API keys.

```sh
git clone --branch dev https://github.com/aleksey-karasev/Ultimate-Macroeconomics-Dashboard.git
cd Ultimate-Macroeconomics-Dashboard
python3 .agents/skills/verify-service/scripts/verify.py clustering
```

In an existing checkout, run the last command from the repository root. Replace `clustering` with one or more service names. The [verification script](.agents/skills/verify-service/scripts/verify.py) checks each lockfile, runs Ruff for formatting and linting, checks types with ty, and runs pytest with coverage.

Each Python service has its own `pyproject.toml`, `uv.lock` and virtual environment. To rerun a single test file, start at the repository root and enter the service directory.

```sh
cd clustering
uv run --frozen pytest tests/test_adapter.py
```

## Make a change

Use the [architecture overview](README.md#architecture) to find the service that owns the behaviour. Add or update tests in its `tests/` directory. For a bug fix, include a test that reproduces the failure.

* Use strict types in Python and TypeScript. Use Pydantic for validation, Polars for backend data processing and SQLAlchemy ORM for PostgreSQL models.
* Choose maintained dependencies. Run `uv add` in the relevant service directory and include the updated lockfile. Triton's uv environment covers CPU tests only. Its container dependencies live in [triton/requirements.txt](triton/requirements.txt).
* Build dashboard pages with Streamlit and Plotly. Use [theme tokens](app/core/theming.py) for colours and [the API client](app/core/api_client.py) for service calls.
* Keep the dashboard and AI analyst on the read-only PostgreSQL role. Give each service only the secrets it uses. Never commit `.env` or `_container_data/backup/rclone.conf`.

## Check the affected areas

Run the [service checks](#run-your-first-check) for every affected service. When an HTTP or gRPC contract changes, test both the caller and the service that handles the request. Start the examples below from the repository root.

### Dashboard

Playwright needs Node.js, pnpm and a running dashboard with data. It defaults to <http://localhost:8501>. Set `BASE_URL` to test another instance.

* For the full stack, stay on `dev` and follow the [README quick start](README.md#quick-start) from step 2. Keep your existing `.env` if you have one. You'll need Docker Compose, an NVIDIA GPU and the NVIDIA Container Toolkit. The initial download usually takes 1–2 hours.
* To test the UI without a GPU, follow the `ui` job in the [CI workflow](.github/workflows/ci.yml) using a disposable environment. It seeds test data and replaces Triton and Docling with health check stubs. This run cannot verify live inference or document conversion.

```sh
cd app/e2e
pnpm install --frozen-lockfile
pnpm exec playwright install chromium
pnpm exec playwright test --retries=0
```

Update the [Playwright tests](app/e2e/README.md) for changed interactions. Inspect the rendered page and try the affected controls. Run `pnpm run test:headed` in `app/e2e` to watch the tests in a browser.

### Configuration and service wiring

Keep ports and mount paths consistent across [config.yaml](_container_data/config.yaml), [Compose](docker-compose.yaml) and the affected services. Update [.env.example](.env.example) with placeholders for new secrets. These checks use the tracked template and need no running containers.

```sh
uv run --python 3.12 --with pyyaml==6.0.3 python scripts/check_config.py
docker compose --env-file .env.example config --quiet
docker compose --env-file .env.example -f docker-compose.yaml -f docker-compose.ci.yaml config --quiet
```

### Documentation and formatting

To enable the [repository hooks](.pre-commit-config.yaml), run `uvx pre-commit install` once. You can also check an individual Markdown file with `uvx pre-commit run markdownlint-cli2 --files CONTRIBUTING.md`. Review any automatic fixes.

## Prepare for review

* Keep commits focused and messages short. Target `dev` for pull requests. Coding agents must work locally and never push to GitHub.
* Describe the problem, what changed and how to verify it. List the checks you ran and any you skipped. Include screenshots for visual changes.
* Update [AGENTS.md](AGENTS.md) when architecture or workflows change. Keep [TODO.md](TODO.md) limited to remaining work.
* Reserve [CHANGELOG.md](CHANGELOG.md) for tagged `v0.x` releases. Tag only major commits with explicit maintainer confirmation.
