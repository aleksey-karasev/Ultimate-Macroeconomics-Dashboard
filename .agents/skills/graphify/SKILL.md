---
name: graphify
description: Build, refresh and query the local Graphify code graph to locate symbols, trace callers, find related tests and assess the impact of changes across the dashboard services.
---

# Trace code with Graphify

Run [graph.py](scripts/graph.py) from the repository root with Python and uv. The first run can download the pinned `graphifyy` package and Python 3.12 through `uvx`. The helper uses local code extraction and disables LLM labels and skill auto-refresh. It needs no API key, running stack, global install or Git hook.

## Build and refresh

If `graphify-out/graph.json` is missing, build it. To refresh after source changes or a branch switch, use `update`. Rebuild after changing `.graphifyignore` or if removed symbols persist.

```sh
python3 .agents/skills/graphify/scripts/graph.py build
python3 .agents/skills/graphify/scripts/graph.py update
```

Both commands write `graphify-out/graph.json`, `GRAPH_REPORT.md` and `graph.html` under `graphify-out/`. The report lists major components and the commit used. Check the working tree for uncommitted changes too. Keep generated artifacts local as they contain source details.

## Follow a question

Start with a distinctive symbol and a small query budget. Pick the lookup that answers the next question.

```sh
python3 .agents/skills/graphify/scripts/graph.py query "forecast_timeseries" --budget 600
python3 .agents/skills/graphify/scripts/graph.py callers forecast_timeseries
python3 .agents/skills/graphify/scripts/graph.py explain forecast_timeseries
python3 .agents/skills/graphify/scripts/graph.py path chunk_entries chunk_text
python3 .agents/skills/graphify/scripts/graph.py affected chunk_entries --depth 1
python3 .agents/skills/graphify/scripts/graph.py tests chunk_text
```

- Confirm reported files and lines before editing. For duplicate names, use the listed node ID or a file-qualified symbol in `callers`. Treat inferred relationships as leads.
- Follow HTTP, gRPC and configuration boundaries explicitly. For example, trace `forecast_timeseries` to `/predict` in `forecaster/main.py`, then follow `infer_json` to the Triton model. Runtime files under `_container_data/` are intentionally excluded.
- If the CLI is unavailable, the graph has no match or an edge is missing, search the sources and tests directly. Identify any gaps in the result. The [Graphify CLI guide](https://docs.graphify.com/open-source/quickstart) describes the underlying commands.
