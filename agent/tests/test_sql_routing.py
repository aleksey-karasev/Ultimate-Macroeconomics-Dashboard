"""Verify SQL worker outcomes with scripted queries and database responses."""

import asyncio
from contextlib import closing
import re
import sqlite3
from typing import cast
from unittest.mock import AsyncMock, MagicMock

from agent.graph import MacroAgentGraph
from agent.prompts import SQL_AGENT_PREAMBLE
from agent.schemas import AgentState, SQLGeneration
from agent.workers import data
from agent.workers.data import SQLAgent
import pytest


def _run_sql(monkeypatch: pytest.MonkeyPatch, steps: list[tuple[str, dict]]) -> dict:
    llm = MagicMock()
    llm.with_structured_output.return_value.ainvoke = AsyncMock(
        side_effect=[
            SQLGeneration(thought_process="...", sql_query=query, is_final_step=i == len(steps))
            for i, (query, _) in enumerate(steps, 1)
        ]
    )
    worker = SQLAgent(llm)
    monkeypatch.setattr(worker, "MAX_SQL_STEPS", len(steps))
    monkeypatch.setattr(data, "run_sql_query", AsyncMock(side_effect=[r for _, r in steps]))
    state = cast(AgentState, MacroAgentGraph._build_initial_state("Look up an indicator", []))
    return asyncio.run(worker.ainvoke(state))


EMPTY = {"rows": [], "row_count": 0, "columns": []}
ERROR = {"error": "query timed out", "rows": [], "row_count": 0}
MATCH = {
    "rows": [{"indicator_id": "unemployment_rate"}],
    "row_count": 1,
    "columns": ["indicator_id"],
}


@pytest.mark.parametrize(
    ("source", "catalogue", "values"),
    [
        ("fred", "fred_state_indicators", "fred_state_indicator_values"),
        ("eurostat", "eurostat_indicators", "eurostat_indicator_values"),
    ],
)
def test_missing_regional_indicator_triggers_download_but_missing_year_does_not(
    monkeypatch: pytest.MonkeyPatch, source: str, catalogue: str, values: str
) -> None:
    lookup = f"SELECT indicator_id FROM {catalogue} WHERE name ILIKE '%unemployment%'"
    missing = _run_sql(monkeypatch, [(lookup, EMPTY)])
    assert missing["last_worker_status"] == "NEEDS_DOWNLOAD"
    assert f"source={source}" in missing["worker_results"][0]

    data = f"SELECT value FROM {values} WHERE indicator_id='unemployment_rate' AND year=1900"
    no_year = _run_sql(monkeypatch, [(lookup, MATCH), (data, EMPTY)])
    assert no_year["last_worker_status"] == "EMPTY"


@pytest.mark.parametrize(
    "steps",
    [
        [("SELECT ticker FROM yahoo_metadata", ERROR)],
        [
            ("SELECT indicator_id FROM fred_state_indicators", MATCH),
            ("SELECT value FROM fred_state_indicator_values", ERROR),
        ],
    ],
)
def test_unresolved_query_error_never_returns_download_or_stale_rows(
    monkeypatch: pytest.MonkeyPatch, steps: list[tuple[str, dict]]
) -> None:
    result = _run_sql(monkeypatch, steps)
    assert result["last_worker_status"] == "ERROR"
    assert "artifacts" not in result


def test_failed_market_query_does_not_override_a_later_empty_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _run_sql(
        monkeypatch,
        [("SELECT ticker FROM yahoo_metadata", ERROR), ("SELECT id FROM fred_states", EMPTY)],
    )
    assert result["last_worker_status"] == "EMPTY"


@pytest.mark.parametrize(
    "query",
    [
        "SELECT * FROM information_schema.tables WHERE table_name = 'fred_state_indicators'",
        "SELECT * FROM fred_states WHERE name = 'from fred_state_indicators'",
        "SELECT * FROM fred_states -- next, select from fred_state_indicators",
        "SELECT * FROM fred_states /* JOIN fred_state_indicators */",
    ],
)
def test_mentioning_a_catalogue_is_not_a_lookup(
    monkeypatch: pytest.MonkeyPatch, query: str
) -> None:
    assert _run_sql(monkeypatch, [(query, EMPTY)])["last_worker_status"] == "EMPTY"


@pytest.mark.parametrize(
    ("last_table", "status"),
    [("world_bank_indicators", "NEEDS_DOWNLOAD"), ("world_bank_countries", "EMPTY")],
)
def test_world_bank_catalogue_only_applies_to_a_data_lookup(
    monkeypatch: pytest.MonkeyPatch, last_table: str, status: str
) -> None:
    found = {"rows": [{"id": "NY.GDP.MKTP.CD"}], "row_count": 1, "columns": ["id"]}
    result = _run_sql(
        monkeypatch,
        [
            ("SELECT id FROM world_bank_database_indicators WHERE database_id = 2", found),
            (f"SELECT * FROM {last_table}", EMPTY),
        ],
    )
    assert result["last_worker_status"] == status
    if status == "NEEDS_DOWNLOAD":
        assert "indicator_id=NY.GDP.MKTP.CD, db_id=2" in result["worker_results"][0]


def test_retry_history_distinguishes_an_error_from_zero_matching_rows() -> None:
    history = SQLAgent._build_history_block(
        [{"thought": "...", "query": "SELECT * FROM yahoo_metadata", "result": ERROR}]
    )
    assert "query timed out" in history
    assert "Rows returned: 0" not in history


def test_world_bank_examples_return_on_demand_observations_without_metadata() -> None:
    # downloader_extra inserts observations only. Run the actual GDP examples
    # from the SQL prompt against that same database shape.
    examples = [
        sql
        for sql in re.findall(r"(?m)^\s*SELECT\s+[^;]+;", SQL_AGENT_PREAMBLE)
        if "FROM world_bank_indicators" in sql and "NY.GDP.PCAP.CD" in sql
    ]
    assert examples
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("""
            CREATE TABLE world_bank_indicators (economy, year, value, indicator_id, db_id);
            CREATE TABLE world_bank_metadata (indicator_id, db_id, indicator_name, units);
            CREATE TABLE world_bank_countries (id, value);
            INSERT INTO world_bank_indicators VALUES ('DEU', 2024, 42, 'NY.GDP.PCAP.CD', 2);
        """)
        for sql in examples:
            assert db.execute(sql).fetchall() == [("DEU", None, 2024, 42, None, None)]


def test_successful_retry_can_recover_from_query_error(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _run_sql(
        monkeypatch,
        [
            ("SELECT bad_column FROM fred_state_indicators", ERROR),
            ("SELECT indicator_id FROM fred_state_indicators", MATCH),
        ],
    )
    assert result["last_worker_status"] == "SUCCESS"
    assert result["artifacts"]["latest_data"] == MATCH
