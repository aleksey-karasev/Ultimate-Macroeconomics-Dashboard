---
name: check-config
description: Validate dashboard Compose files, Docker image pins, MCP settings, typed service configuration and environment wiring without starting the stack. Use after deployment or service configuration changes.
---

# Check repository configuration

Run the static checks from the repository root. They use the tracked environment template and need no running containers or production credentials.

```sh
uv run --python 3.12 --with pyyaml==6.0.3 python scripts/check_config.py
docker compose --env-file .env.example config --quiet
docker compose --env-file .env.example -f docker-compose.yaml -f docker-compose.ci.yaml config --quiet
```

`scripts/check_config.py` checks image references and the expected MCP servers and package pins. Compose validates the effective configuration including the CI override's `!reset` tags. Use `--quiet` to keep interpolated values out of logs. Report each command separately if a tool is unavailable.

Check the parts these commands cannot compare automatically.

- Match internal hostnames, ports, bind targets and health probes in `docker-compose.yaml` to `_container_data/config.yaml`, the service's `config.py` and any callers. Check `_container_data/prometheus/prometheus.yml` for changed probe addresses.
- Compare **names only** across the root `.env.example`, the service's Compose `environment` and its `settings.py`. Keep the app and analyst on the read-only database role. Keep secrets out of YAML and reports.
- When changing `.mcp.json`, check read-only options, environment references, `scripts/mcp-overrides.txt` and the validator together. Static validation leaves live connectivity untested.
- Run the affected service's `tests/test_config.py` and settings tests where present. Check override precedence and omitted optional values.
