"""Check country and year selection on World Bank pages without a database."""

import runpy
from unittest.mock import Mock

from core import page_helpers
from pages import page_utils
import polars as pl
import pytest


def test_country_selection_keeps_default_and_user_order(monkeypatch: pytest.MonkeyPatch) -> None:
    codes = ["DEU", "ARG", "usa", "CHN"]
    assert page_utils._resolve_default_countries(codes) == ["usa", "CHN", "DEU"]
    state = {page_utils.SHARED_COUNTRIES_STATE_KEY: [" deu ", "", "usa", "CHN"]}
    monkeypatch.setattr(page_utils.st, "session_state", state)
    assert page_utils.get_selected_country_codes() == ["DEU", "USA", "CHN"]


def test_country_labels_preserve_unmatched_economies(monkeypatch: pytest.MonkeyPatch) -> None:
    lookup = pl.DataFrame({"id": ["deu", " CHN ", ""], "value": ["Germany", " China ", "Blank"]})
    monkeypatch.setattr(page_helpers, "get_world_bank_country_mapping", lambda: lookup)
    assert page_helpers.country_names_by_iso() == {"DEU": "Germany", "CHN": "China"}

    data = pl.DataFrame({"economy": ["DEU", "ARG"]})
    named = page_helpers.with_country_names(data)
    assert named["country_name"].to_list() == ["Germany", "ARG"]


@pytest.mark.parametrize(
    "lookup",
    [
        pl.DataFrame(),
        pl.DataFrame(schema={"id": pl.String, "value": pl.String}),
        pl.DataFrame({"id": ["DEU"]}),
    ],
    ids=["no-columns", "no-rows", "missing-names"],
)
def test_country_labels_use_iso_codes_without_a_lookup(
    monkeypatch: pytest.MonkeyPatch, lookup: pl.DataFrame
) -> None:
    monkeypatch.setattr(page_helpers, "get_world_bank_country_mapping", lambda: lookup)
    data = pl.DataFrame({"economy": ["DEU", "ARG"], "value": [10, 20]})
    named = page_helpers.with_country_names(data)
    assert named["country_name"].to_list() == ["DEU", "ARG"]
    assert named.drop("country_name").equals(data)


def test_heatmap_preserves_rank_gaps_and_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(page_helpers, "country_names_by_iso", lambda: {"DEU": "Germany"})
    data = pl.DataFrame(
        {"economy": ["DEU", "ARG", "ARG"], "year": [2022, 2020, 2020], "cpi": [5.0, 8.0, 6.0]}
    )
    matrix, labels = page_helpers.country_year_matrix(
        data,
        value_col="cpi",
        economies=["ARG", "USA", "DEU"],
        years=[2020, 2021, 2022],
        selected=["DEU"],
    )
    assert labels == ["ARG (ARG)", "Germany (DEU) ★"]
    assert matrix == [[7.0, None, None], [None, None, 5.0]]


def test_ranking_adds_only_selected_countries_outside_top_n() -> None:
    data = pl.DataFrame({"economy": ["DEU", "USA", "ARG", "CHN"], "gap": [2, 4, 1, 3]})
    ranked = page_helpers.top_with_selected(data, by="gap", n=2, selected=["USA", "ARG"])
    assert ranked["economy"].to_list() == ["ARG", "CHN", "USA"]


def test_year_slider_defaults_to_latest_and_filters_by_choice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slider = Mock(return_value=2020)
    monkeypatch.setattr(page_utils.st, "select_slider", slider)
    data = pl.DataFrame({"year": [2022, 2020, 2020], "economy": ["DEU", "USA", "ARG"]})
    selection = page_utils.select_year_slice(
        data, "Year", key="test_year", missing_years="No years", no_observations="No rows"
    )
    slider.assert_called_once_with("Year", options=[2020, 2022], value=2022, key="test_year")
    assert selection is not None
    year, rows = selection
    assert year == 2020
    assert rows["economy"].to_list() == ["USA", "ARG"]


def test_gdp_summary_uses_previous_available_year_and_skips_zero_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(page_utils, "render_page_from_config", Mock())
    summary = runpy.run_module("pages.01_basic_indicators")["_compute_summary"]
    data = pl.DataFrame({"year": [2018, 2020, 2022, 2022], "value": [0.0, 10.0, 5.0, 7.0]})
    assert summary(data, "sum", target_year=2023) == {
        "target_year": 2022,
        "previous_year": 2020,
        "target_value": 12.0,
        "pct_change": 20.0,
    }
    assert summary(data, "mean", target_year=2020)["pct_change"] is None
    assert summary(pl.DataFrame(), "mean") is None


def test_sector_donut_requires_all_series_but_trajectory_can_use_partial_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fetch(indicator_id: str, country_code: str) -> pl.DataFrame:
        if indicator_id == "NV.IND.MANF.ZS":
            return pl.DataFrame()
        return pl.DataFrame({"year": [2020], "value": [25.0]})

    monkeypatch.setattr(page_utils, "render_page_from_config", Mock())
    monkeypatch.setattr(page_helpers, "fetch_indicator_slice", fetch)
    page = runpy.run_module("pages.02_economy_structure")
    donut, year = page["_build_economy_structure_data"]("DEU")
    assert donut.is_empty() and year is None
    panel = page["_build_sector_timeseries"]("DEU")
    assert panel.to_dicts() == [{"year": 2020, "Agriculture": 25.0, "Services": 25.0}]


@pytest.mark.parametrize(
    "missing",
    ["SP.POP.TOTL", "SP.POP.GROW", "SL.TLF.TOTL.IN", "SP.POP.TOTL.MA.IN", "SP.POP.TOTL.FE.IN"],
)
def test_demography_bubble_reports_missing_series(
    monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    def fetch(indicator_id: str, *, value_col: str) -> pl.DataFrame:
        if indicator_id == missing:
            return pl.DataFrame()
        return pl.DataFrame({"year": [2020], "economy": ["DEU"], value_col: [10.0]})

    info = Mock()
    chart = Mock()
    monkeypatch.setattr(page_utils, "render_page_from_config", Mock())
    monkeypatch.setattr(page_helpers, "fetch_indicator_slice", fetch)
    monkeypatch.setattr(page_utils.st, "info", info)
    monkeypatch.setattr(page_utils.st, "plotly_chart", chart)
    page = runpy.run_module("pages.05_demography")
    page["_render_demography_bubble"]()
    info.assert_called_once_with(
        "Demography bubble chart is unavailable because source data is incomplete."
    )
    chart.assert_not_called()
