"""World Bank WITS TradeStats: annual, all-product, exporter-reported flows."""

from xml.etree import ElementTree as ET

import httpx
import polars as pl

BASE_URL = "https://wits.worldbank.org/API/V1/SDMX/V21/rest/data/DF_WITS_TRADESTATS_TRADE"
INDICATOR = "XPRT-TRD-VL"  # US$ thousands, per CL_TS_INDICATOR_WITS

# CL_TS_COUNTRY_WITS uses legacy codes on both sides of a flow. Do not assign
# the former Sudan or the pre-separation Serbia/Montenegro to today's countries.
WITS_CODES = {
    "COD": "ZAR",
    "MNE": "MNT",
    "ROU": "ROM",
    "SDN": "SUD",
    "SRB": "SER",
    "TLS": "TMP",
}
WB_CODES = {wits: wb for wb, wits in WITS_CODES.items()}
FIRST_FULL_YEAR = {"SRB": 2007, "MNE": 2007, "SDN": 2012, "SSD": 2012}


def parse_exports(
    content: bytes, exporter: str, countries: set[str], start: int, end: int
) -> pl.DataFrame:
    """Decode SDMX generic data, rejecting unrelated responses before advancing a watermark."""
    root = ET.fromstring(content)
    series = root.findall("{*}DataSet/{*}Series")
    if not series:
        raise ValueError("Missing WITS trade series")

    rows: list[tuple[int, str, float]] = []
    for item in series:
        key = {v.attrib["id"]: v.attrib["value"] for v in item.findall("{*}SeriesKey/{*}Value")}
        if (
            key["REPORTER"] != WITS_CODES.get(exporter, exporter)
            or key["PRODUCTCODE"] != "Total"
            or key["INDICATOR"] != INDICATOR
            or key["FREQ"] != "A"
        ):
            raise ValueError(f"Unexpected WITS series for {exporter}: {key}")
        partner = key["PARTNER"]
        importer = WB_CODES.get(partner, partner)
        if partner == "SDN" or importer == exporter or importer not in countries:
            continue
        first = max(
            start, FIRST_FULL_YEAR.get(exporter, start), FIRST_FULL_YEAR.get(importer, start)
        )
        for obs in item.findall("{*}Obs"):
            period = obs.find("{*}ObsDimension")
            value = obs.find("{*}ObsValue")
            if period is None or value is None:
                raise ValueError("Incomplete WITS observation")
            year = int(period.attrib["value"])
            raw = value.get("value")
            if first <= year <= end and raw:
                rows.append((year, importer, float(raw)))

    return (
        pl.DataFrame(
            rows,
            schema={"year": pl.Int32, "importer": pl.String, "value": pl.Float64},
            orient="row",
        )
        .select(
            "year",
            pl.lit(exporter).alias("exporter"),
            "importer",
            (pl.col("value") * 1000).alias("value_usd"),
        )
        .filter(pl.col("value_usd").is_finite() & (pl.col("value_usd") > 0))
        .unique(subset=["year", "importer"], keep="last")
    )


async def fetch_exports(
    client: httpx.AsyncClient, exporter: str, countries: set[str], start: int, end: int
) -> pl.DataFrame:
    """Query one reporter and all partners. WITS disallows two country wildcards."""
    reporter = WITS_CODES.get(exporter, exporter)
    response = await client.get(
        f"{BASE_URL}/A.{reporter}..Total.{INDICATOR}/",
        params={"startperiod": start, "endperiod": end},
    )
    if response.status_code == 404 and response.text.strip() == "Not Found - NoRecordsFound":
        return pl.DataFrame()
    response.raise_for_status()
    return parse_exports(response.content, exporter, countries, start, end)
