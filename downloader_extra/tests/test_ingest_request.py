"""Validation tests for the unified ``IngestRequest`` source/field matrix."""

import asyncio
from types import ModuleType
from unittest.mock import AsyncMock

from pydantic import ValidationError
import pytest
from schema import IngestRequest, StateIndicator, YahooMetadata


def test_default_source_is_worldbank():
    req = IngestRequest(indicator_id="NY.GDP.MKTP.CD", db_id=2)
    assert req.source == "worldbank"
    assert req.indicator_id == "NY.GDP.MKTP.CD"
    assert req.db_id == 2


def test_worldbank_requires_indicator_and_db():
    with pytest.raises(ValidationError):
        IngestRequest(source="worldbank", indicator_id="NY.GDP.MKTP.CD")  # missing db_id
    with pytest.raises(ValidationError):
        IngestRequest(source="worldbank", db_id=2)  # missing indicator_id


def test_yahoo_requires_ticker():
    ok = IngestRequest(source="yahoo", ticker="AAPL")
    assert ok.ticker == "AAPL"
    with pytest.raises(ValidationError):
        IngestRequest(source="yahoo")


def test_binance_requires_symbol():
    ok = IngestRequest(source="binance", symbol="BTCUSDT")
    assert ok.symbol == "BTCUSDT"
    with pytest.raises(ValidationError):
        IngestRequest(source="binance")


def test_fred_requires_series_id():
    ok = IngestRequest(source="fred", series_id="CAUR")
    assert ok.series_id == "CAUR"
    with pytest.raises(ValidationError):
        IngestRequest(source="fred")


def test_eurostat_requires_dataset():
    ok = IngestRequest(source="eurostat", dataset="nama_10r_2gdp", filters={"unit": "EUR_HAB"})
    assert ok.dataset == "nama_10r_2gdp"
    assert ok.filters == {"unit": "EUR_HAB"}
    with pytest.raises(ValidationError):
        IngestRequest(source="eurostat")  # missing dataset


def test_eurostat_filters_optional():
    ok = IngestRequest(source="eurostat", dataset="demo_r_pjanaggr3")
    assert ok.dataset == "demo_r_pjanaggr3"
    assert ok.filters is None


def test_unknown_source_rejected():
    with pytest.raises(ValidationError):
        IngestRequest.model_validate({"source": "gdelt", "indicator_id": "x", "db_id": 1})


@pytest.mark.parametrize(
    ("source", "field"),
    [
        ("worldbank", "indicator_id"),
        ("yahoo", "ticker"),
        ("binance", "symbol"),
        ("fred", "series_id"),
        ("eurostat", "dataset"),
    ],
)
def test_whitespace_is_not_a_valid_identifier(source: str, field: str) -> None:
    with pytest.raises(ValidationError):
        IngestRequest.model_validate({"source": source, field: "  ", "db_id": 2})


@pytest.mark.parametrize("series_id", ["CAUR", " caur "])
def test_fred_reuses_the_stored_indicator_id(
    ingestion_api: ModuleType, monkeypatch: pytest.MonkeyPatch, series_id: str
) -> None:
    with ingestion_api.app.state.session_factory() as session, session.begin():
        session.add(StateIndicator(indicator_id="unemployment_rate", example_series_id="CAUR"))
    fetch = AsyncMock(return_value=1)
    monkeypatch.setattr(ingestion_api, "fetch_and_store_fred", fetch)
    response = asyncio.run(
        ingestion_api.ingest_data(IngestRequest(source="fred", series_id=series_id))
    )
    assert response.status == "already_downloaded"
    assert response.identifier == "unemployment_rate"
    fetch.assert_not_awaited()


@pytest.mark.parametrize(("stored", "requested"), [("AAPL", " aapl "), ("aapl", "AAPL")])
def test_yahoo_ticker_case_does_not_duplicate_a_download(
    ingestion_api: ModuleType, monkeypatch: pytest.MonkeyPatch, stored: str, requested: str
) -> None:
    with ingestion_api.app.state.session_factory() as session, session.begin():
        session.add(YahooMetadata(ticker=stored))
    fetch = AsyncMock(return_value=1)
    monkeypatch.setattr(ingestion_api, "fetch_and_store_yahoo", fetch)
    response = asyncio.run(
        ingestion_api.ingest_data(IngestRequest(source="yahoo", ticker=requested))
    )
    assert response.status == "already_downloaded"
    assert response.identifier == stored
    fetch.assert_not_awaited()


@pytest.mark.parametrize(
    ("payload", "identifier"),
    [
        (IngestRequest(source="yahoo", ticker=" aapl "), "AAPL"),
        (IngestRequest(source="fred", series_id=" caur "), "CAUR"),
        (IngestRequest(source="binance", symbol=" btcusdt "), "BTCUSDT"),
    ],
)
def test_new_download_uses_the_returned_identifier(
    ingestion_api: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    payload: IngestRequest,
    identifier: str,
) -> None:
    fetch = AsyncMock(return_value=2)
    monkeypatch.setattr(ingestion_api, f"fetch_and_store_{payload.source}", fetch)
    response = asyncio.run(ingestion_api.ingest_data(payload))
    assert response.status == "success"
    assert response.identifier == identifier
    fetch.assert_awaited_once()
    assert fetch.await_args_list[0].args[0] == identifier
