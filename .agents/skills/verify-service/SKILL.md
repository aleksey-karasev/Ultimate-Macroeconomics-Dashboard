---
name: verify-service
description: Run the repository's lockfile, Ruff, ty and pytest checks for one or more Python services. Use after service changes or when reproducing a quality job from CI.
---

# Verify a service

Choose the services touched by the change. For a shared contract include both producer and consumer. Run from the repository root with Python and uv.

```sh
python3 .agents/skills/verify-service/scripts/verify.py backup clustering
```

Use `--help` to list the services discovered from their `pyproject.toml` and `uv.lock`. Use `--all` for a requested full sweep. Each service has a separate environment and some downloads are large. Triton's uv environment covers CPU tests only.

The [runner](scripts/verify.py) runs every step in each selected service directory, collects failures and exits nonzero if any check fails. For individual reruns use the corresponding command from inside that service.

```sh
uv lock --check
uv run --frozen ruff format --check .
uv run --frozen ruff check .
uv run --frozen ty check .
uv run --frozen pytest
```

Report the service, failing step, file and line, rule or test ID, and any skipped checks. Distinguish dependency or environment failures from test failures and coverage gates. Keep verification read-only with respect to source and lockfiles. If fixes are in scope, rerun affected checks after editing.
