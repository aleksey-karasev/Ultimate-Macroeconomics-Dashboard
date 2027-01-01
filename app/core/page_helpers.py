"""Prepare World Bank indicators and country metadata for dashboard pages."""

from __future__ import annotations

from collections.abc import Collection

import polars as pl

from core.postgres_client import get_world_bank_country_mapping, get_world_bank_indicator

_REQUIRED_COLUMNS: frozenset[str] = frozenset({"year", "economy", "value"})
_COUNTRY_CODE = pl.col("id").cast(pl.Utf8).str.to_uppercase().alias("economy")
_COUNTRY_NAME = pl.col("value").cast(pl.Utf8).alias("country_name")


def prepare_indicator_slice(
    df: pl.DataFrame,
    value_col: str = "value",
) -> pl.DataFrame:
    """Normalize a raw World Bank indicator frame into the canonical shape.

    - Casts ``year`` to ``Int64`` and uppercases ``economy``.
    - Aliases ``value`` to ``value_col`` so callers can join multiple
      indicators side-by-side without column collisions.
    - Drops rows with null key/value, deduplicates per (year, economy)
      by mean — World Bank source dumps occasionally include duplicate
      rows from overlapping country aggregates.
    - Returns an empty frame if input is empty or missing required cols
      (callers must check ``.is_empty()``).
    """
    if df.is_empty() or not _REQUIRED_COLUMNS.issubset(df.columns):
        return pl.DataFrame()

    return (
        df.select(
            [
                pl.col("year").cast(pl.Int64, strict=False).alias("year"),
                pl.col("economy").cast(pl.Utf8).str.to_uppercase().alias("economy"),
                pl.col("value").cast(pl.Float64, strict=False).alias(value_col),
            ]
        )
        .filter(
            pl.col("year").is_not_null()
            & pl.col("economy").is_not_null()
            & pl.col(value_col).is_not_null()
        )
        .group_by(["year", "economy"])
        .agg(pl.col(value_col).mean().alias(value_col))
        .sort(["year", "economy"])
    )


def fetch_indicator_slice(
    indicator_id: str,
    country_code: str | list[str] = "ALL",
    value_col: str = "value",
) -> pl.DataFrame:
    """Fetch a World Bank indicator and run it through ``prepare_indicator_slice``."""
    df = get_world_bank_indicator(indicator_id, country_code=country_code)
    return prepare_indicator_slice(df, value_col=value_col)


def country_names_by_iso() -> dict[str, str]:
    """Return trimmed country names for widget and chart labels."""
    countries = get_world_bank_country_mapping()
    names: dict[str, str] = {}
    if {"id", "value"}.issubset(countries.columns):
        for row in countries.iter_rows(named=True):
            iso = str(row["id"]).strip().upper()
            name = str(row["value"]).strip()
            if iso and name:
                names[iso] = name
    return names


def with_country_names(data: pl.DataFrame) -> pl.DataFrame:
    """Join country names to an indicator panel, using ISO codes for unmatched rows."""
    countries = get_world_bank_country_mapping()
    if countries.is_empty() or not {"id", "value"}.issubset(countries.columns):
        return data.with_columns(pl.col("economy").alias("country_name"))

    names = countries.select(_COUNTRY_CODE, _COUNTRY_NAME)
    return data.join(names, on="economy", how="left").with_columns(
        pl.col("country_name").fill_null(pl.col("economy"))
    )


def prepare_country_regions(regions: pl.DataFrame) -> pl.DataFrame:
    """Align the region catalogue with the country keys used by indicator panels."""
    return regions.select(_COUNTRY_CODE, _COUNTRY_NAME, pl.col("region").cast(pl.Utf8))


def top_with_selected(data: pl.DataFrame, *, by: str, n: int, selected: list[str]) -> pl.DataFrame:
    """Keep the top N and any other selected countries, largest bar at the top."""
    top = data.sort(by, descending=True).head(n)
    top_codes = top.get_column("economy").to_list()
    extra = data.filter(pl.col("economy").is_in(selected) & ~pl.col("economy").is_in(top_codes))
    return pl.concat([top, extra], how="vertical_relaxed").sort(by)


def country_year_matrix(
    data: pl.DataFrame,
    *,
    value_col: str,
    economies: list[str],
    years: list[int],
    selected: Collection[str] = (),
) -> tuple[list[list[float | None]], list[str]]:
    """Build heatmap rows in ranking order, leaving gaps for missing years."""
    names = country_names_by_iso()
    pivot = data.pivot(values=value_col, index="economy", on="year", aggregate_function="mean")
    rows = {row["economy"]: row for row in pivot.iter_rows(named=True)}
    matrix = []
    labels = []
    for code in economies:
        if code not in rows:
            continue
        matrix.append([rows[code].get(str(year)) for year in years])
        marker = " ★" if code in selected else ""
        labels.append(f"{names.get(code, code)} ({code}){marker}")
    return matrix, labels
