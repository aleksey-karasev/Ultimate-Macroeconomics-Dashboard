"""Offline configuration for tests that load the FastAPI entry point."""

from pathlib import Path

import pytest

from agent import settings, tools


@pytest.fixture
def offline_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text(
        "shared: {openai_llm_model: test-model, openai_base_url: 'https://example.invalid/v1'}\n"
        "python_sandbox: {port: 8004}\ndownloader_extra: {port: 8003}\n",
        encoding="utf-8",
    )
    for key in ("OPENAI_API_KEY", "POSTGRES_LLM_USER", "POSTGRES_LLM_PASSWORD"):
        monkeypatch.setenv(key, "test")
    monkeypatch.setattr(settings, "get_settings", settings.Settings)
    monkeypatch.setattr(tools, "configure_runtime", lambda **kwargs: None)
