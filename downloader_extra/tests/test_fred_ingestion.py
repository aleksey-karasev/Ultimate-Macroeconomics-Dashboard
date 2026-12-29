"""Run on-demand FRED ingestion against a temporary store and a local HTTP transport."""

import asyncio
from functools import partial
from types import ModuleType
from unittest.mock import Mock

from fastapi import HTTPException
import httpx
import pytest
from schema import IngestRequest, State, StateIndicator, StateIndicatorValue
from sqlalchemy import select

GROUP = {
    "title": "Unemployment Rate",
    "series_group": "1224",
    "region_type": "state",
    "units": "Percent",
    "frequency": "Monthly",
    "season": "SA",
    "min_date": "2023-01-01",
    "max_date": "2024-12-01",
}


@pytest.fixture
def fred(ingestion_api: ModuleType, monkeypatch: pytest.MonkeyPatch) -> Mock:
    with ingestion_api.app.state.session_factory() as session, session.begin():
        session.add_all([State(id="CA"), State(id="TX")])
    monkeypatch.setattr(ingestion_api.SETTINGS, "fred_api_key", "test-key")
    handler = Mock()
    monkeypatch.setattr(
        httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(handler))
    )
    return handler


def test_fred_stores_one_observation_per_state_year_and_reuses_the_panel(
    ingestion_api: ModuleType, fred: Mock
) -> None:
    panel = {
        "invalid": [{"code": "06", "value": 99}],
        "2023-01-01": [
            {"code": "06", "region": "California", "value": None},
            {"code": "06", "series_id": "unrelated", "value": "4.75"},
            {"code": "06", "value": 99},
            {"code": "48", "value": 0},
            {"code": "99", "value": 3},
        ],
        "2024-01-01": [{"code": "06", "value": 5.25}],
    }
    fred.side_effect = [
        httpx.Response(200, json={"series_group": GROUP}),
        httpx.Response(200, json={"meta": {"data": panel}}),
    ]
    first = asyncio.run(ingestion_api.ingest_data(IngestRequest(source="fred", series_id=" caur ")))
    assert first.status == "success"
    assert first.identifier == "CAUR"
    assert first.rows_inserted == 3
    repeated = asyncio.run(
        ingestion_api.ingest_data(IngestRequest(source="fred", series_id="CAUR"))
    )
    assert repeated.status == "already_downloaded"
    assert repeated.identifier == first.identifier
    assert repeated.rows_inserted == 0

    lookup, data = [call.args[0].url for call in fred.call_args_list]
    assert lookup.path == "/geofred/series/group"
    assert lookup.params["series_id"] == "CAUR"
    assert data.path == "/geofred/regional/data"
    assert dict(data.params) == {
        "api_key": "test-key",
        "file_type": "json",
        "series_group": "1224",
        "region_type": "state",
        "frequency": "a",
        "units": "Percent",
        "season": "SA",
        "start_date": "2023-01-01",
        "date": "2024-12-01",
    }
    with ingestion_api.app.state.session_factory() as session:
        indicator = session.get(StateIndicator, first.identifier)
        assert indicator.example_series_id == "CAUR"
        assert indicator.frequency == "Monthly"
        assert indicator.units == "Percent"
        values = session.scalars(select(StateIndicatorValue)).all()
        assert {(r.indicator_id, r.state, r.year): r.value for r in values} == {
            ("CAUR", "CA", 2023): 4.75,
            ("CAUR", "TX", 2023): 0.0,
            ("CAUR", "CA", 2024): 5.25,
        }


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="<error>Unknown series</error>"),
        httpx.Response(200, json={"series_group": {}}),
        httpx.Response(200, json={"series_group": {**GROUP, "region_type": "county"}}),
    ],
    ids=["xml-error", "missing-group", "county-series"],
)
def test_unusable_group_stops_before_requesting_a_panel(
    ingestion_api: ModuleType, fred: Mock, response: httpx.Response
) -> None:
    fred.return_value = response
    with pytest.raises(HTTPException) as error:
        asyncio.run(ingestion_api.ingest_data(IngestRequest(source="fred", series_id="UNKNOWN")))
    assert error.value.status_code == 404
    fred.assert_called_once()


def test_empty_fred_panel_leaves_no_metadata_and_can_be_retried(
    ingestion_api: ModuleType, fred: Mock
) -> None:
    empty = {"2024-01-01": [{"code": "06", "value": None}]}
    recovered = {"2024-01-01": [{"code": "06", "value": 5.25}]}
    fred.side_effect = [
        httpx.Response(200, json={"series_group": GROUP}),
        httpx.Response(200, json={"meta": {"data": empty}}),
        httpx.Response(200, json={"series_group": GROUP}),
        httpx.Response(200, json={"meta": {"data": recovered}}),
    ]
    request = IngestRequest(source="fred", series_id="CAUR")
    with pytest.raises(HTTPException) as error:
        asyncio.run(ingestion_api.ingest_data(request))
    assert error.value.status_code == 404
    with ingestion_api.app.state.session_factory() as session:
        assert session.get(StateIndicator, "CAUR") is None
        assert session.scalar(select(StateIndicatorValue)) is None

    retry = asyncio.run(ingestion_api.ingest_data(request))
    assert retry.status == "success"
    assert retry.rows_inserted == 1


def test_fred_missing_marker_does_not_hide_valid_observations(
    ingestion_api: ModuleType, fred: Mock
) -> None:
    panel = {
        "2023-01-01": [{"code": "06", "value": "."}, {"code": "48", "value": 4.0}],
        "2024-01-01": [{"code": "06", "value": "."}, {"code": "06", "value": "5.25"}],
    }
    fred.side_effect = [
        httpx.Response(200, json={"series_group": GROUP}),
        httpx.Response(200, json={"meta": {"data": panel}}),
    ]
    result = asyncio.run(ingestion_api.ingest_data(IngestRequest(source="fred", series_id="CAUR")))
    assert result.rows_inserted == 2
    with ingestion_api.app.state.session_factory() as session:
        values = session.scalars(select(StateIndicatorValue)).all()
        assert {(r.state, r.year): r.value for r in values} == {
            ("TX", 2023): 4.0,
            ("CA", 2024): 5.25,
        }
