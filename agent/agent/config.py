"""Typed view over ``config.yaml`` for the agent service.

The bind-mounted ``config.yaml`` is the single source of truth for ports,
hostnames and LLM settings. This module parses the slice the agent actually
reads into Pydantic models so access is attribute-based and validated at
startup instead of silent ``dict.get(...)`` chains. Unknown keys (sections
owned by other services) are ignored.
"""

from pathlib import Path

from pydantic import BaseModel, PositiveInt, model_validator
from sqlalchemy.engine import URL
import yaml


class SharedConfig(BaseModel):
    """The ``shared`` section: OpenAI endpoint + model names."""

    openai_base_url: str = "https://api.openai.com/v1"
    openai_llm_model: str
    openai_llm_model_fast: str | None = None
    openai_plot_max_tokens: PositiveInt | None = None
    openai_embedding_model: str = "text-embedding-3-large"

    @model_validator(mode="after")
    def _default_fast_model(self) -> "SharedConfig":
        """Fall back to the strong model when no fast model is configured."""
        if not self.openai_llm_model_fast:
            self.openai_llm_model_fast = self.openai_llm_model
        return self


class PostgresConfig(BaseModel):
    """The ``postgres`` section. ``database`` falls back to ``POSTGRES_DB``."""

    host: str = "db"
    port: int = 5432
    database: str | None = None


class QdrantConfig(BaseModel):
    """The ``qdrant`` section."""

    host: str = "vector_db"
    port: int = 6333


class PortConfig(BaseModel):
    """A bare ``{port: int}`` service block."""

    port: int


class LangfuseConfig(BaseModel):
    """The ``langfuse`` section — LLM tracing knobs (keys live in ``.env``).

    Absent/``enabled: false`` means the SDK integration is a no-op. The API keys
    are secrets (read from the environment via :class:`Settings`), so only these
    non-secret knobs live in ``config.yaml``.
    """

    enabled: bool = False
    host: str = "http://langfuse_web:3000"
    media_internal_host: str | None = None
    environment: str = "dev"
    sample_rate: float = 1.0


class AgentConfig(BaseModel):
    """The portion of ``config.yaml`` the agent service reads."""

    shared: SharedConfig
    postgres: PostgresConfig = PostgresConfig()
    qdrant: QdrantConfig = QdrantConfig()
    python_sandbox: PortConfig
    downloader_extra: PortConfig
    langfuse: LangfuseConfig = LangfuseConfig()


def build_postgres_uri(
    username: str, password: str, host: str, port: int, database: str | None
) -> str:
    """Build a SQLAlchemy Postgres URI with safely percent-encoded credentials."""
    return URL.create(
        "postgresql+psycopg2",
        username=username,
        password=password,
        host=host,
        port=port,
        database=database,
    ).render_as_string(hide_password=False)


def load_config(path: Path) -> AgentConfig:
    """Parse and validate ``config.yaml`` into an :class:`AgentConfig`."""
    return AgentConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
