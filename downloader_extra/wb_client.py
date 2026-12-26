"""Async World Bank v2 REST client (httpx) — single-indicator subset.

The on-demand ingestion service only ever needs one indicator's observations,
so this is a trimmed copy of ``downloader_general``'s client: it pages the
``/country/all/indicator`` data endpoint and drops aggregate economies
(``region.id == "NA"``) to match the old ``wbgapi`` ``skipAggs=True`` behaviour.
Null observations are kept (``skipBlanks=False`` parity).
"""

import logging
from typing import Any, Optional

import httpx

logger = logging.getLogger(__name__)

WB_API_BASE = "https://api.worldbank.org/v2"
_PER_PAGE = 1000
DEFAULT_TIMEOUT = 30.0

# Aggregate ISO3 codes, cached for the process lifetime (only /country once).
_aggregate_codes_cache: Optional[set[str]] = None


def build_async_client() -> httpx.AsyncClient:
    """Return an ``httpx.AsyncClient`` configured for the WB API."""
    return httpx.AsyncClient(
        timeout=DEFAULT_TIMEOUT,
        limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
        headers={"Accept": "application/json"},
    )


def _parse_list_page(
    response: httpx.Response, page: int, expected_pages: int
) -> tuple[int, list[dict[str, Any]]]:
    """Accept an empty first result, but never silently truncate a paged download."""
    try:
        payload = response.json()
    except ValueError:
        payload = None

    invalid = httpx.DecodingError(
        f"Invalid World Bank response for page {page}", request=response.request
    )
    if not isinstance(payload, list) or len(payload) < 2:
        # Unknown indicators can return an XML error or a single JSON message.
        if page == 1:
            return 1, []
        raise invalid

    header, rows = payload[:2]
    if not isinstance(header, dict):
        raise invalid
    try:
        current = int(header.get("page", page))
        pages = int(header.get("pages", expected_pages))
    except (ValueError, TypeError) as exc:
        raise invalid from exc

    if current != page or (page > 1 and pages != expected_pages):
        raise invalid
    if page == 1 and pages in (0, 1) and (rows is None or rows == []):
        return 1, []
    if pages < page or not isinstance(rows, list) or not rows:
        raise invalid
    if not all(isinstance(row, dict) for row in rows):
        raise invalid
    return pages, rows


async def _fetch_list(
    client: httpx.AsyncClient,
    path: str,
    params: Optional[dict[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Page through a v2 ``[header, [records]]`` list endpoint.

    Args:
        client: Shared async HTTP client.
        path: Path relative to :data:`WB_API_BASE`.
        params: Extra query parameters merged with ``format``/``per_page``.

    Returns:
        All records, or an empty list for an XML error on the first page.
    """
    query: dict[str, Any] = {"format": "json", "per_page": _PER_PAGE}
    query.update(params or {})
    page = pages = 1
    records: list[dict[str, Any]] = []
    while page <= pages:
        query["page"] = page
        resp = await client.get(f"{WB_API_BASE}/{path}", params=query)
        resp.raise_for_status()
        pages, page_records = _parse_list_page(resp, page, pages)
        records.extend(page_records)
        page += 1
    return records


async def aggregate_codes(client: httpx.AsyncClient) -> set[str]:
    """Return (and cache) the set of aggregate ISO3 codes (``region.id == "NA"``)."""
    global _aggregate_codes_cache
    if _aggregate_codes_cache is None:
        countries = await _fetch_list(client, "country")
        if not countries:
            raise httpx.DecodingError("World Bank returned an empty country catalogue")
        _aggregate_codes_cache = {
            country["id"]
            for country in countries
            if (country.get("region") or {}).get("id") == "NA"
        }
    return _aggregate_codes_cache


async def fetch_indicator_data(
    client: httpx.AsyncClient, indicator_id: str, db: int
) -> list[dict[str, Any]]:
    """Fetch one indicator's observations.

    Drops aggregate economies and non-ISO3 rows; keeps null observations and
    rows whose ``date`` parses as an integer year.

    Returns:
        Rows shaped as ``{"economy", "year", "value"}``.
    """
    aggregates = await aggregate_codes(client)
    records = await _fetch_list(client, f"country/all/indicator/{indicator_id}", {"source": db})
    rows: list[dict[str, Any]] = []
    for record in records:
        iso3 = record.get("countryiso3code", "")
        if not isinstance(iso3, str) or len(iso3) != 3 or iso3 in aggregates:
            continue
        try:
            year = int(record["date"])
        except (ValueError, TypeError, KeyError):
            continue
        rows.append({"economy": iso3, "year": year, "value": record.get("value")})
    return rows
