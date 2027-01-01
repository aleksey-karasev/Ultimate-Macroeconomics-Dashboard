"""WITS SDMX responses and incremental writes to a disposable PostgreSQL instance."""

import asyncio
from datetime import date
from pathlib import Path

import httpx
from main import INGEST_ORDER
import polars as pl
import pytest
from sqlalchemy import create_engine, select
from src.config import WitsConfig
from src.extractors.wits_download import TABLE, WitsDownloader
from src.utils import wb_client, wits_client
from src.utils.schema import _build_metadata, load_database_schema


def _series(partner: str, values: dict[int, str], reporter: str = "DEU") -> str:
    observations = "".join(
        f'<Obs><ObsDimension value="{year}"/><ObsValue value="{value}"/></Obs>'
        for year, value in values.items()
    )
    return f"""<Series><SeriesKey>
        <Value id="FREQ" value="A"/>
        <Value id="REPORTER" value="{reporter}"/>
        <Value id="PARTNER" value="{partner}"/>
        <Value id="PRODUCTCODE" value="Total"/>
        <Value id="INDICATOR" value="XPRT-TRD-VL"/>
        </SeriesKey>{observations}</Series>"""


def _response(*series: str) -> bytes:
    return (
        '<GenericData xmlns="urn:sdmx:message"><DataSet xmlns="urn:sdmx:generic">'
        + "".join(series)
        + "</DataSet></GenericData>"
    ).encode()


def test_sdmx_converts_thousands_to_dollars_and_filters_partners() -> None:
    xml = _response(
        _series("FRA", {1999: "3", 2021: "0", 2022: "", 2023: "130330913.943063", 2024: "1"}),
        _series("ROM", {2022: "2.5", 2023: "NaN"}),
        _series("ROM", {2022: "2.5"}),
        _series("DEU", {2022: "1"}),
        _series("WLD", {2022: "1"}),
        _series("SDN", {2010: "1"}),
        _series("SUD", {2011: "1", 2012: "2"}),
    )
    frame = wits_client.parse_exports(xml, "DEU", {"DEU", "ROU", "FRA", "SDN"}, 2000, 2023)
    assert frame.sort("year").rows() == [
        (2012, "DEU", "SDN", 2000.0),
        (2022, "DEU", "ROU", 2500.0),
        (2023, "DEU", "FRA", pytest.approx(130330913943.063)),
    ]


@pytest.mark.parametrize(
    "xml",
    [
        _response(),
        _response(_series("FRA", {2023: "100"}, "USA")),
        _response(
            _series("FRA", {2023: "100"}).replace('id="FREQ" value="A"', 'id="FREQ" value="Q"')
        ),
        _response(_series("FRA", {2023: "100"}).replace('<ObsValue value="100"/>', "")),
    ],
)
def test_invalid_responses_are_not_treated_as_missing_data(xml: bytes) -> None:
    with pytest.raises(ValueError):
        wits_client.parse_exports(xml, "DEU", {"DEU", "FRA"}, 2000, 2023)


def test_request_uses_reporter_code_and_only_accepts_explicit_no_records() -> None:
    replies = iter(
        [
            httpx.Response(200, content=_response(_series("FRA", {2023: "1"}, "ROM"))),
            httpx.Response(404, text="Not Found - NoRecordsFound"),
            httpx.Response(404, text="Not Found"),
            httpx.Response(503),
        ]
    )

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/A.ROM..Total.XPRT-TRD-VL/")
        assert dict(request.url.params) == {"startperiod": "2022", "endperiod": "2023"}
        return next(replies)

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:

            async def fetch() -> pl.DataFrame:
                return await wits_client.fetch_exports(client, "ROU", {"ROU", "FRA"}, 2022, 2023)

            assert (await fetch()).rows() == [(2023, "ROU", "FRA", 1000.0)]
            assert (await fetch()).is_empty()
            for status in (404, 503):
                with pytest.raises(httpx.HTTPStatusError) as error:
                    await fetch()
                assert error.value.response.status_code == status

    asyncio.run(run())


def test_wits_backfill_and_updates(postgres_uri: str, monkeypatch: pytest.MonkeyPatch) -> None:
    assert INGEST_ORDER.index("world_bank") < INGEST_ORDER.index("wits")
    schema = load_database_schema(
        Path(__file__).parents[2] / "_container_data/database_schema.yaml"
    )
    dl = WitsDownloader(postgres_uri, WitsConfig(), schema)
    engine = create_engine(postgres_uri)
    wb, _ = _build_metadata(schema, "world_bank")
    countries = wb.tables["world_bank_countries"]
    table = dl.metadata.tables[TABLE]
    with engine.begin() as conn:
        countries.create(conn)
        conn.execute(
            countries.insert(), [{"id": c, "aggregate": c == "WLD"} for c in ("DEU", "FRA", "WLD")]
        )

    calls: list[tuple[str, int]] = []
    reports: dict[str, dict[int, str]] = {}

    async def fetch(
        client: httpx.AsyncClient, exporter: str, codes: set[str], start: int, end: int
    ) -> pl.DataFrame:
        assert codes == {"DEU", "FRA"}
        assert end == date.today().year - 1
        calls.append((exporter, start))
        if exporter not in reports:
            return pl.DataFrame()
        partner = "FRA" if exporter == "DEU" else "DEU"
        xml = _response(_series(partner, reports[exporter], exporter))
        return wits_client.parse_exports(xml, exporter, codes, start, end)

    monkeypatch.setattr(wits_client, "fetch_exports", fetch)
    monkeypatch.setattr(wb_client, "compute_backoff_delay", lambda *args, **kwargs: 0)
    assert dl.needs_backfill()
    with pytest.raises(RuntimeError, match="no bilateral"):
        dl.run()
    assert dl.needs_backfill()
    reports["DEU"] = {2020: "10"}
    reports["FRA"] = {2021: "20"}
    dl.run()
    assert not dl.needs_backfill()
    assert set(calls) == {("DEU", 2000), ("FRA", 2000)}

    reports["DEU"] = {2020: "99", 2021: "30"}
    reports["FRA"] = {2022: "invalid"}
    with pytest.raises(RuntimeError, match="FRA"):
        dl.update()
    with engine.connect() as conn:
        assert len(conn.execute(select(table)).all()) == 2
    calls.clear()
    reports["FRA"] = {2022: "40"}
    dl.update()
    assert sorted(calls) == [("DEU", 2021), ("FRA", 2022)]
    dl.update()
    with engine.connect() as conn:
        assert conn.execute(select(table).order_by(table.c.year, table.c.exporter)).all() == [
            (2020, "DEU", "FRA", 10000.0),
            (2021, "DEU", "FRA", 30000.0),
            (2021, "FRA", "DEU", 20000.0),
            (2022, "FRA", "DEU", 40000.0),
        ]
    engine.dispose()
