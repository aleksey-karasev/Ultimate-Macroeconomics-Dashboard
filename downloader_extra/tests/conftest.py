"""Isolated API tests with SQLite and store integration tests with Postgres."""

from __future__ import annotations

from collections.abc import Iterator
import importlib
from pathlib import Path
from types import ModuleType

import pytest
from schema import Base
from settings import get_settings
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from testcontainers.community.postgres import PostgresContainer


@pytest.fixture
def ingestion_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[ModuleType]:
    # A file-backed database lets the fetcher's worker thread open its own engine.
    sql_uri = f"sqlite:///{tmp_path / 'ingestion.db'}"
    engine = create_engine(sql_uri)
    Base.metadata.create_all(engine)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("postgres: {database: macro}\n", encoding="utf-8")
    monkeypatch.setenv("POSTGRES_USER", "test")
    monkeypatch.setenv("POSTGRES_PASSWORD", "test")
    get_settings.cache_clear()
    api = importlib.import_module("main")
    monkeypatch.setattr(api.app.state, "sql_uri", sql_uri, raising=False)
    monkeypatch.setattr(api.app.state, "session_factory", sessionmaker(bind=engine), raising=False)
    try:
        yield api
    finally:
        get_settings.cache_clear()
        engine.dispose()


@pytest.fixture(scope="session")
def postgres_uri() -> Iterator[str]:
    with PostgresContainer("postgres:18-alpine") as postgres:
        yield postgres.get_connection_url()


@pytest.fixture(scope="session")
def engine(postgres_uri: str) -> Iterator[Engine]:
    engine = create_engine(postgres_uri, future=True)
    Base.metadata.create_all(bind=engine)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture()
def session(engine: Engine) -> Iterator[Session]:
    with Session(engine) as session:
        yield session
        session.rollback()
