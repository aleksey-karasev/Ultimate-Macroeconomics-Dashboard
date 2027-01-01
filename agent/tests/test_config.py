"""Validation tests for the agent's typed ``config.yaml`` view."""

from agent.config import AgentConfig, SharedConfig, build_postgres_uri
from pydantic import ValidationError
import pytest
from sqlalchemy.engine import make_url

VALID: dict = {
    "shared": {
        "openai_base_url": "https://api.openai.com/v1",
        "openai_llm_model": "gpt-5.4",
        "openai_llm_model_fast": "gpt-5.4-mini",
        "openai_embedding_model": "text-embedding-3-small",
    },
    "postgres": {"host": "db", "port": 5432},
    "qdrant": {"host": "vector_db", "port": 6333},
    "python_sandbox": {"port": 8004},
    "downloader_extra": {"port": 8003},
    # Sections owned by other services must be ignored, not rejected.
    "app": {"port": 8501},
    "forecaster": {"port": 8001, "ARIMA_AVAILABLE": True},
}


def test_valid_config_parses() -> None:
    cfg = AgentConfig.model_validate(VALID)
    assert cfg.shared.openai_llm_model == "gpt-5.4"
    assert cfg.shared.openai_llm_model_fast == "gpt-5.4-mini"
    assert cfg.shared.openai_embedding_model == "text-embedding-3-small"
    assert cfg.postgres.host == "db"
    assert cfg.qdrant.port == 6333
    assert cfg.python_sandbox.port == 8004
    assert cfg.downloader_extra.port == 8003


def test_optional_model_defaults() -> None:
    shared = SharedConfig(openai_llm_model="gpt-5.4")
    assert shared.openai_llm_model_fast == "gpt-5.4"
    assert shared.openai_embedding_model == "text-embedding-3-large"


def test_plot_token_budget_must_be_positive() -> None:
    with pytest.raises(ValidationError, match="openai_plot_max_tokens"):
        SharedConfig(openai_llm_model="test", openai_plot_max_tokens=0)


def test_missing_required_section_raises() -> None:
    bad = {k: v for k, v in VALID.items() if k != "python_sandbox"}
    with pytest.raises(ValidationError):
        AgentConfig.model_validate(bad)


def test_missing_required_shared_model_raises() -> None:
    with pytest.raises(ValidationError) as exc:
        SharedConfig.model_validate({})
    assert exc.value.errors()[0]["loc"] == ("openai_llm_model",)


def test_postgres_uri_percent_encodes_credentials() -> None:
    uri = build_postgres_uri("llm@example", "p@ss/word", "db", 5432, "macro")
    parsed = make_url(uri)

    assert "llm%40example:p%40ss%2Fword" in uri
    assert parsed.username == "llm@example"
    assert parsed.password == "p@ss/word"
    assert parsed.host == "db"
    assert parsed.port == 5432
    assert parsed.database == "macro"
