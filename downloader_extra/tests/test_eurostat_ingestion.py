"""Eurostat ingestion keeps filtered panels distinct and reuses existing slugs."""

import asyncio
import json
from types import ModuleType

import client_eurostat
from fastapi import HTTPException
import httpx
import pytest
from schema import EurostatIndicator, EurostatIndicatorValue, IngestRequest, Region
from sqlalchemy import select

DATASET = "nama_10r_2gdp"


@pytest.fixture(autouse=True)
def regions(ingestion_api: ModuleType) -> None:
    with ingestion_api.app.state.session_factory() as session, session.begin():
        session.add(Region(id="BE10", name="Brussels", level=2))


@pytest.fixture
def eurostat_requests(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        unit = request.url.params.get("unit", "DEFAULT")
        return httpx.Response(
            200,
            json={
                "id": ["unit", "geo", "time"],
                "size": [1, 2, 2],
                "dimension": {
                    "unit": {"category": {"index": {unit: 0}}},
                    "geo": {"category": {"index": {"BE10": 0, "BE99": 1}}},
                    "time": {"category": {"index": {"2024": 0, "1990": 1}}},
                },
                # Only the obsolete region has data for 1990.
                "value": {"0": 100.0 if unit == "EUR_HAB" else 120.0, "3": 12.0},
            },
        )

    monkeypatch.setattr(
        client_eurostat,
        "build_async_client",
        lambda: httpx.AsyncClient(
            base_url="https://eurostat.test/", transport=httpx.MockTransport(handler)
        ),
    )
    return seen


def test_unmapped_panel_is_not_cached_as_a_success(
    ingestion_api: ModuleType, eurostat_requests: list[httpx.Request]
) -> None:
    with ingestion_api.app.state.session_factory() as session, session.begin():
        session.delete(session.get(Region, "BE10"))
    request = IngestRequest(source="eurostat", dataset=DATASET)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(ingestion_api.ingest_data(request))
    assert exc.value.status_code == 404
    with ingestion_api.app.state.session_factory() as session, session.begin():
        assert session.scalar(select(EurostatIndicator)) is None
        session.add(Region(id="BE10", name="Brussels", level=2))
    retry = asyncio.run(ingestion_api.ingest_data(request))
    assert retry.status == "success"
    assert retry.rows_inserted == 1
    assert len(eurostat_requests) == 2


def test_retry_recovers_an_empty_on_demand_panel(
    ingestion_api: ModuleType, eurostat_requests: list[httpx.Request]
) -> None:
    slug = client_eurostat.eurostat_indicator_id(DATASET, {})
    with ingestion_api.app.state.session_factory() as session, session.begin():
        session.add(EurostatIndicator(indicator_id=slug, dataset=DATASET, filters="{}"))
    request = IngestRequest(source="eurostat", dataset=DATASET)
    repaired = asyncio.run(ingestion_api.ingest_data(request))
    assert repaired.status == "success"
    assert repaired.identifier == slug
    assert repaired.rows_inserted == 1
    assert asyncio.run(ingestion_api.ingest_data(request)).status == "already_downloaded"
    assert len(eurostat_requests) == 1


def test_different_filters_store_distinct_panels(
    ingestion_api: ModuleType, eurostat_requests: list[httpx.Request]
) -> None:
    first = asyncio.run(
        ingestion_api._ingest_eurostat(
            IngestRequest(source="eurostat", dataset=DATASET, filters={"unit": "EUR_HAB"})
        )
    )
    second = asyncio.run(
        ingestion_api._ingest_eurostat(
            IngestRequest(source="eurostat", dataset=DATASET, filters={"unit": "PPS_HAB"})
        )
    )
    assert first.status == second.status == "success"
    assert first.identifier != second.identifier
    assert first.rows_inserted == second.rows_inserted == 1

    with ingestion_api.app.state.session_factory() as session:
        indicators = session.scalars(select(EurostatIndicator)).all()
        assert {row.indicator_id for row in indicators} == {first.identifier, second.identifier}
        for indicator in indicators:
            assert indicator.min_year == indicator.max_year == 2024
            assert "Coverage: 2024-2024" in indicator.notes
        values = session.scalars(select(EurostatIndicatorValue)).all()
        assert {row.indicator_id: row.value for row in values} == {
            first.identifier: 100.0,
            second.identifier: 120.0,
        }

    repeated = asyncio.run(
        ingestion_api._ingest_eurostat(
            IngestRequest(source="eurostat", dataset=DATASET, filters={"unit": "EUR_HAB"})
        )
    )
    assert repeated.status == "already_downloaded"
    assert repeated.identifier == first.identifier
    assert len(eurostat_requests) == 2


@pytest.mark.parametrize("existing_id", [DATASET, "gdp_per_capita"])
@pytest.mark.parametrize("dataset", [DATASET, DATASET.upper()])
def test_matching_legacy_or_curated_indicator_returns_its_actual_id(
    ingestion_api: ModuleType,
    eurostat_requests: list[httpx.Request],
    existing_id: str,
    dataset: str,
) -> None:
    with ingestion_api.app.state.session_factory() as session, session.begin():
        session.add(
            EurostatIndicator(
                indicator_id=existing_id,
                dataset=DATASET,
                filters=json.dumps({"unit": "EUR_HAB", "freq": "A"}),
            )
        )

    result = asyncio.run(
        ingestion_api._ingest_eurostat(
            IngestRequest(
                source="eurostat", dataset=dataset, filters={"freq": "A", "unit": "EUR_HAB"}
            )
        )
    )
    assert result.status == "already_downloaded"
    assert result.identifier == existing_id
    assert not eurostat_requests


@pytest.mark.parametrize("filters", [{"unit": "PPS_HAB"}, None])
def test_different_filters_preserve_a_legacy_panel(
    ingestion_api: ModuleType,
    eurostat_requests: list[httpx.Request],
    filters: dict[str, str] | None,
) -> None:
    with ingestion_api.app.state.session_factory() as session, session.begin():
        session.add(
            EurostatIndicator(
                indicator_id=DATASET, dataset=DATASET, filters=json.dumps({"unit": "EUR_HAB"})
            )
        )
        session.add(
            EurostatIndicatorValue(region="BE10", year=2024, indicator_id=DATASET, value=100.0)
        )

    result = asyncio.run(
        ingestion_api._ingest_eurostat(
            IngestRequest(source="eurostat", dataset=DATASET, filters=filters)
        )
    )
    assert result.status == "success"
    assert result.identifier != DATASET
    with ingestion_api.app.state.session_factory() as session:
        values = session.scalars(select(EurostatIndicatorValue)).all()
        assert {row.indicator_id: row.value for row in values} == {
            DATASET: 100.0,
            result.identifier: 120.0,
        }
