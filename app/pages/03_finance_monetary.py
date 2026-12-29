"""Finance and monetary page — inflation, interest rates, fiscal indicators.

Adds two custom blocks around the standard indicator cards: a
year-sliced inflation vs. real-rate scatter highlighting selected
countries and a population-weighted inflation heatmap for the last 25
years.
"""

from core.country_charts import build_country_scatter
from core.page_helpers import country_year_matrix, fetch_indicator_slice, with_country_names
from core.plotting import apply_plotly_theme
from core.theming import get_color, get_diverging_colorscale
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from pages.page_utils import get_selected_country_codes, render_page_from_config, select_year_slice

PAGE_TITLE = "Finance and Monetary"
INFLATION_INDICATOR_ID = "FP.CPI.TOTL.ZG"
REAL_RATE_INDICATOR_ID = "FR.INR.RINR"


def _render_inflation_vs_rate_overview() -> None:
    """Render the year-sliced inflation × real-rate scatter at the top of the page."""
    st.subheader("Inflation vs Real Rate")
    st.caption(
        "Compares CPI inflation against the real lending interest rate across "
        "countries. Quadrants separate monetary-policy stances: top-right "
        "(high inflation, positive real rates) typically signals tight policy "
        "fighting price pressures."
    )

    inflation_df = fetch_indicator_slice(INFLATION_INDICATOR_ID, value_col="inflation_pct")
    rate_df = fetch_indicator_slice(REAL_RATE_INDICATOR_ID, value_col="real_rate_pct")

    if inflation_df.is_empty() or rate_df.is_empty():
        st.info("Inflation/interest scatter is unavailable because source data is empty.")
        st.divider()
        return

    joined_df = inflation_df.join(rate_df, on=["year", "economy"], how="inner")
    if joined_df.is_empty():
        st.info("No overlapping inflation and interest-rate values were found.")
        st.divider()
        return

    joined_df = with_country_names(joined_df)

    selection = select_year_slice(
        joined_df,
        "Scatter year",
        key="finmon_inflation_rate_year",
        missing_years="Inflation/interest scatter is unavailable because years are missing.",
        no_observations="No inflation/interest observations are available for this year.",
    )
    if selection is None:
        return
    selected_year, year_df = selection

    fig = build_country_scatter(
        year_df,
        x="inflation_pct",
        y="real_rate_pct",
        selected=get_selected_country_codes(),
        hovertemplate=(
            "<b>%{text}</b> (%{customdata[0]})<br>"
            "CPI inflation: %{x:.2f}%<br>"
            "Real interest rate: %{y:.2f}%<extra></extra>"
        ),
    )
    fig.add_hline(
        y=0,
        line={"color": get_color("reference_line"), "dash": "dash", "width": 1.2},
    )
    fig.add_vline(
        x=0,
        line={"color": get_color("reference_line"), "dash": "dash", "width": 1.2},
    )

    fig.update_layout(
        title=f"Inflation vs Real Rate ({selected_year})",
        xaxis_title="CPI inflation (%)",
        yaxis_title="Real interest rate (%)",
    )
    fig = apply_plotly_theme(fig)

    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Reference lines at 0 split the plane into monetary-policy quadrants. "
        "Selected countries from the multiselect above are highlighted and labelled."
    )
    st.divider()


POPULATION_INDICATOR_ID = "SP.POP.TOTL"
HEATMAP_TOP_N = 30
HEATMAP_YEARS = 25
INFLATION_CLIP = 50.0


def _render_inflation_heatmap_deep_dive() -> None:
    """Render the 25-year CPI heatmap of the most populous economies."""
    st.divider()
    st.subheader("Inflation Heatmap")
    st.caption(
        f"CPI inflation (%) for the {HEATMAP_TOP_N} most populous economies "
        f"over the last {HEATMAP_YEARS} years. Colour is clipped to "
        f"±{INFLATION_CLIP:.0f}% so hyperinflation episodes don't drown out "
        "everything else. Countries from your multiselect are outlined."
    )

    inflation_df = fetch_indicator_slice(INFLATION_INDICATOR_ID, value_col="cpi")
    population_df = fetch_indicator_slice(POPULATION_INDICATOR_ID, value_col="pop")

    if inflation_df.is_empty() or population_df.is_empty():
        st.info("Inflation heatmap is unavailable - source data missing.")
        return

    latest_pop_year = int(population_df.select(pl.col("year").max()).item())
    latest_pop = (
        population_df.filter(pl.col("year") == latest_pop_year)
        .sort("pop", descending=True)
        .head(HEATMAP_TOP_N)
    )
    top_economies = latest_pop.get_column("economy").to_list()

    latest_inf_year = int(inflation_df.select(pl.col("year").max()).item())
    start_year = latest_inf_year - HEATMAP_YEARS + 1

    grid = inflation_df.filter(
        pl.col("economy").is_in(top_economies)
        & (pl.col("year") >= start_year)
        & (pl.col("year") <= latest_inf_year)
    )

    if grid.is_empty():
        st.info("No inflation observations in the heatmap window.")
        return

    years = list(range(start_year, latest_inf_year + 1))
    z, y_labels = country_year_matrix(
        grid,
        value_col="cpi",
        economies=top_economies,
        years=years,
        selected=get_selected_country_codes(),
    )
    if not z:
        st.info("No inflation matrix could be built.")
        return

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=years,
            y=y_labels,
            zmin=-INFLATION_CLIP,
            zmax=INFLATION_CLIP,
            colorscale=get_diverging_colorscale(reverse=True),
            colorbar={"title": "CPI %"},
            hovertemplate="%{y}<br>%{x}: %{z:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Inflation Heatmap ({start_year}–{latest_inf_year})",
        xaxis_title="Year",
        yaxis_title="",
        height=max(420, 22 * len(y_labels) + 100),
        margin={"l": 40, "r": 20, "t": 60, "b": 40},
    )
    fig.update_yaxes(autorange="reversed")
    fig = apply_plotly_theme(fig)

    st.plotly_chart(fig, width="stretch")
    st.caption(
        "★ marks countries selected in the multiselect above. Deep red = "
        "hyperinflation (>+50% clipped); deep blue = deflation (<-50% clipped). "
        "Rows are ordered by population (largest first)."
    )


render_page_from_config(
    page_title=PAGE_TITLE,
    section_keys=["Finance and Monetary", "Fiscal"],
    caption=(
        "Monitor monetary, fiscal, and financial indicators to compare policy "
        "stance and macro-financial stability across economies."
    ),
    before_graphs_renderer=_render_inflation_vs_rate_overview,
    after_graphs_renderer=_render_inflation_heatmap_deep_dive,
)
