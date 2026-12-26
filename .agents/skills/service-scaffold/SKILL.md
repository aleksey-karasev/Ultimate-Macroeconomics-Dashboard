---
name: service-scaffold
description: Add a FastAPI microservice or Python worker to the dashboard stack with its own uv project, typed configuration, tests, Docker image and Compose wiring.
---

# Scaffold a Python service

Start from `clustering/` for an HTTP adapter or `backup/` for a scheduled worker. Establish its role, startup command, lifetime, dependencies, configuration and secrets. For an HTTP server check both internal and published ports for conflicts.

1. Copy only the needed project structure. Set `name = "umd-<service>"`, `requires-python = ">=3.12,<3.13"` and `[tool.uv] package = false`. Keep a dev dependency group for Ruff, ty, pytest and pytest-cov, with pytest and coverage settings for the new layout. Ruff and ty share root config.
2. Implement `main.py`, a typed Pydantic `config.py` for the relevant slice of `_container_data/config.yaml`, and `settings.py` using `BaseSettings` if secrets are needed. For backend tabular work use Polars and SQLAlchemy ORM with `Mapped` models. Keep per-service code independent.
3. Add offline tests in `tests/` for config loading, successful operation and failures. For FastAPI include `/health` and exercise endpoints with a fake downstream. Run `uv sync` in the new service and include `uv.lock`.
4. Adapt the sibling Dockerfile and `.dockerignore`. Pin base images and uv, sync frozen production dependencies into `/opt/venv`, and check the command, log config mount and health probe. Match the restart policy to the service lifetime.
5. Wire `docker-compose.yaml` and `_container_data/config.yaml` together. Match ports, hosts and read-only mounts. Pass only needed environment variables and add placeholders to the root `.env.example`. Never put credentials into versioned files.
6. For dashboard consumers add a wrapper to `app/core/api_client.py`. Review `_container_data/prometheus/prometheus.yml` for health targets and `.github/workflows/ci.yml` for the quality and Docker build matrices. Update the service map in `AGENTS.md`.
7. Run the repository configuration checks and the service quality checks. Build the image with `docker compose --env-file .env.example build <service>` when available. Report files changed, checks run, required environment variable names and any untested integration.
