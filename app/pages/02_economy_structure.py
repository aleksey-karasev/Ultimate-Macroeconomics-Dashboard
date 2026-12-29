"""Economy-structure page — agriculture / manufacturing / services shares of GDP.

In addition to the standard indicator cards, this page renders two custom
sections: a donut showing the sector mix for one selected country in the
latest year where all three sectors are reported, and a stacked-area
small-multiples view of how each country's mix has shifted over time.
"""

from core.page_helpers import country_names_by_iso, fetch_indicator_slice
from core.plotting import apply_plotly_theme
from core.postgres_client import get_world_bank_country_codes
from core.theming import get_color
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from pages.page_utils import (
    get_selected_country_codes,
    get_shared_selected_countries,
    render_page_from_config,
)

ECONOMY_STRUCTURE_INDICATORS = [
    ("Agriculture", "NV.AGR.TOTL.ZS", "sector_agriculture"),
    ("Manufacturing", "NV.IND.MANF.ZS", "sector_manufacturing"),
    ("Services", "NV.SRV.TOTL.ZS", "sector_services"),
]
PAGE_TITLE = "Economy Structure"


def _resolve_default_structure_country(country_options: list[str]) -> str | None:
    """Pick a sensible default: first selected trend country, else USA, else first option."""
    if not country_options:
        return None

    selected_trend_countries = get_shared_selected_countries()
    if selected_trend_countries:
        first_selected = str(selected_trend_countries[0]).strip().upper()
        if first_selected in country_options:
            return first_selected

    if "USA" in country_options:
        return "USA"

    return country_options[0]


def _build_sector_timeseries(
    country_code: str | None, *, require_all: bool = False
) -> pl.DataFrame:
    """Join sectors by year for one country or the global cross-country mean.

    The donut requires all three sectors. Trajectories use the available series.
    """
    panel: pl.DataFrame | None = None
    for sector_name, indicator_id, _ in ECONOMY_STRUCTURE_INDICATORS:
        data = fetch_indicator_slice(
            indicator_id, country_code=country_code if country_code is not None else "ALL"
        )
        if data.is_empty():
            if require_all:
                return pl.DataFrame()
            continue

        if country_code is None:
            series = data.group_by("year").agg(pl.col("value").mean().alias(sector_name))
        else:
            series = data.select("year", pl.col("value").alias(sector_name))
        panel = series if panel is None else panel.join(series, on="year", how="inner")

    return panel.sort("year") if panel is not None else pl.DataFrame()


def _build_economy_structure_data(country_code: str) -> tuple[pl.DataFrame, int | None]:
    """Get sector shares for the latest year in which all sectors are reported."""
    panel = _build_sector_timeseries(country_code, require_all=True)
    if panel.is_empty():
        return pl.DataFrame(), None

    latest = panel.row(-1, named=True)
    structure_df = pl.DataFrame(
        [
            {
                "sector": name,
                "indicator_id": indicator_id,
                "color": get_color(color_token),
                "value": float(latest[name]),
            }
            for name, indicator_id, color_token in ECONOMY_STRUCTURE_INDICATORS
        ]
    ).filter(pl.col("value").is_not_null() & (pl.col("value") >= 0))

    return structure_df, int(latest["year"])


def _build_economy_structure_pie(
    structure_df: pl.DataFrame,
    country_name: str,
    year: int,
) -> go.Figure:
    """Build the donut chart that summarises the sector split for one country/year."""
    fig = go.Figure(
        data=[
            go.Pie(
                labels=structure_df["sector"].to_list(),
                values=structure_df["value"].to_list(),
                sort=False,
                hole=0.35,
                marker=dict(colors=structure_df["color"].to_list()),
                texttemplate="%{label}<br>%{value:.1f}%",
                textinfo="text",
                customdata=structure_df["indicator_id"].to_list(),
                hovertemplate=(
                    "%{label}<br>%{value:.2f}% of GDP<br>Indicator: %{customdata}<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        title=f"Economic Structure of {country_name} ({year})",
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return apply_plotly_theme(fig)


def _render_economy_structure_section() -> None:
    """Render the country selector + sector donut block at the top of the page."""
    st.subheader("Economy Structure")

    country_options = sorted(get_world_bank_country_codes())
    name_by_iso = country_names_by_iso()
    label_by_iso = {iso: f"{name} ({iso})" for iso, name in name_by_iso.items()}
    default_country = _resolve_default_structure_country(country_options)
    if default_country is None:
        st.info("Country selector is unavailable right now.")
        return

    selected_country = st.selectbox(
        "Country for economy structure",
        options=country_options,
        index=country_options.index(default_country),
        format_func=lambda iso: label_by_iso.get(str(iso).upper(), str(iso).upper()),
        key="economy_structure_country",
    )

    structure_df, latest_year = _build_economy_structure_data(selected_country)
    if structure_df.is_empty() or latest_year is None:
        st.info(
            "No common year with all three structure indicators is available for the selected country."
        )
        return

    country_name = name_by_iso.get(selected_country, selected_country)
    st.plotly_chart(
        _build_economy_structure_pie(
            structure_df,
            country_name=country_name,
            year=latest_year,
        ),
        width="stretch",
    )
    st.caption(
        "Uses the latest year where agriculture, manufacturing, and services values are all available. "
        "The pie is normalized across these three indicators, while slice labels show each indicator's original value as a percent of GDP."
    )

    st.divider()


def _build_sector_area(panel: pl.DataFrame, title: str) -> go.Figure:
    """Build the stacked-area chart for the panel returned by ``_build_sector_timeseries``."""
    fig = go.Figure()
    for sector_name, _, color_token in ECONOMY_STRUCTURE_INDICATORS:
        if sector_name not in panel.columns:
            continue
        fig.add_trace(
            go.Scatter(
                x=panel["year"].to_list(),
                y=panel[sector_name].to_list(),
                mode="lines",
                stackgroup="one",
                name=sector_name,
                line={"color": get_color(color_token), "width": 0.5},
                hovertemplate=f"%{{x}}<br>{sector_name}: %{{y:.2f}}% of GDP<extra></extra>",
            )
        )
    fig.update_layout(
        title=title,
        xaxis_title="Year",
        yaxis_title="% of GDP (stacked)",
        margin={"l": 40, "r": 20, "t": 50, "b": 40},
    )
    return apply_plotly_theme(fig)


def _render_sector_trajectory_deep_dive() -> None:
    """Render the small-multiples sector trajectory block at the bottom of the page."""
    st.divider()
    st.subheader("Sector Trajectory (1960 → today)")
    st.caption(
        "Stacked-area view of how each economy has rebalanced agriculture, "
        "manufacturing, and services value-added over time. One small-multiple "
        "per selected country (up to 4); if no countries are selected the chart "
        "shows the global cross-country mean."
    )

    selected_codes = get_selected_country_codes()[:4]
    name_by_iso = country_names_by_iso()

    if not selected_codes:
        panel = _build_sector_timeseries(None)
        if panel.is_empty():
            st.info("Sector trajectory data is unavailable.")
            return
        fig = _build_sector_area(panel, title="Global cross-country mean — sector shares of GDP")
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "Showing the global cross-country mean. Select countries above to "
            "compare individual trajectories side by side."
        )
        return

    columns = st.columns(min(2, len(selected_codes)))
    for index, code in enumerate(selected_codes):
        panel = _build_sector_timeseries(code)
        with columns[index % len(columns)]:
            if panel.is_empty():
                st.info(f"No sector data available for {code}.")
                continue
            country_name = name_by_iso.get(code, code)
            fig = _build_sector_area(panel, title=f"{country_name} ({code})")
            st.plotly_chart(fig, width="stretch")


render_page_from_config(
    page_title=PAGE_TITLE,
    section_keys=["Structure"],
    caption=(
        "Explore the structure of national economies: agriculture, manufacturing, "
        "and services as a share of GDP."
    ),
    before_graphs_renderer=_render_economy_structure_section,
    after_graphs_renderer=_render_sector_trajectory_deep_dive,
)
