# Dashboard coding agents

Start with [AGENTS.md](../AGENTS.md) for repository rules and architecture. The workflows below use the [Agent Skills format](https://agentskills.io/specification). Each directory under `.agents/skills/` contains a `SKILL.md` with a name, description and instructions.

## Use a workflow

Open the repository root in your client. [Codex](https://developers.openai.com/codex/skills/), [Copilot CLI](https://docs.github.com/en/copilot/how-tos/copilot-cli/customize-copilot/add-skills) and [Gemini CLI](https://geminicli.com/docs/cli/skills/) support project skills here. For clients that read [AGENTS.md](../AGENTS.md) only, follow its links. If discovery is unavailable, give the agent the file path directly.

> Read `AGENTS.md` and `.agents/skills/graphify/SKILL.md`. Find the callers of `forecast_timeseries` and confirm them in the source.

| Task | Skill |
| --- | --- |
| Trace code, callers, impact and tests | [graphify](skills/graphify/SKILL.md) |
| Reorganize modules while preserving public contracts | [dev-refactor](skills/dev-refactor/SKILL.md) |
| Simplify code and improve readability | [dev-simplify](skills/dev-simplify/SKILL.md) |
| Run a service's CI checks | [verify-service](skills/verify-service/SKILL.md) |
| Validate Compose, images, environment and MCP wiring | [check-config](skills/check-config/SKILL.md) |
| Add a FastAPI service or worker | [service-scaffold](skills/service-scaffold/SKILL.md) |
| Exercise Streamlit pages in Playwright | [dashboard-e2e](skills/dashboard-e2e/SKILL.md) |
| Extend tabular ingestion | [add-data-source](skills/add-data-source/SKILL.md) |
| Diagnose news embeddings and retrieval | [qdrant-rag](skills/qdrant-rag/SKILL.md) |
| Change LangGraph routing and worker output | [analyst-worker](skills/analyst-worker/SKILL.md) |
| Change forecasting or clustering models | [triton-model](skills/triton-model/SKILL.md) |

The [service scaffolding role](agents/service-scaffold.md) is an optional prompt for clients with delegated roles. Each skill can also run directly. Clients control their own execution permissions and hook registration. No shared tool allowlist, editor plugin or global agent installation is required.

## Run tools directly

Use Python 3.12 and uv from the repository root. Substitute your Python launcher for `python3` as needed. The first run may download tools and locked dependencies.

```sh
python3 .agents/skills/graphify/scripts/graph.py build
python3 .agents/skills/graphify/scripts/graph.py callers forecast_timeseries
python3 .agents/skills/verify-service/scripts/verify.py backup clustering
```

Run `graph.py update` with the same path after source changes. The interactive graph and report stay in the ignored `graphify-out/` directory. The [Graphify skill](skills/graphify/SKILL.md) covers more queries and limitations.

## Format edited Python files

Pass repository-relative or absolute paths to the [Ruff helper](hooks/ruff_format.py). It applies safe fixes and formats existing Python files inside the checkout. Use the verification skill for checks that leave source untouched.

```sh
python3 .agents/hooks/ruff_format.py app/core/api_client.py app/core/plotting.py
```

On POSIX, `.agents/hooks/ruff-format.sh` runs the same helper. For automatic formatting, configure your client's after-edit event to call either entry point from the repository root. Pass paths as arguments or send JSON on stdin with no arguments.

```json
{"files": ["app/core/api_client.py", "app/core/plotting.py"]}
```

A single `file_path`, `filePath` or `path` also works, directly or under `tool_input`. JSON events are best-effort so an editor can finish the edit. Explicit arguments propagate Ruff failures. For a client without hooks, use the direct command or the existing [pre-commit configuration](../.pre-commit-config.yaml).

## Check the helpers

Run `python3 -m unittest discover -s .agents/tests` from the repository root. The tests use temporary checkouts and stub external commands, so they run offline without Docker or service dependencies.
