"""Environment and sustainability page — emissions, energy mix, air quality.

Custom blocks: a renewables-share × PM2.5 scatter highlighting selected
countries and an animated Environmental Kuznets Curve (income vs. CO₂
per capita over time, faceted by region).
"""

import math

from core.country_charts import build_country_scatter, build_region_animation
from core.page_helpers import fetch_indicator_slice, prepare_country_regions, with_country_names
from core.plotting import apply_plotly_theme
from core.postgres_client import get_world_bank_country_regions
import polars as pl
import streamlit as st

from pages.page_utils import get_selected_country_codes, render_page_from_config, select_year_slice

PAGE_TITLE = "Environment and Sustainability"
RENEWABLE_INDICATOR_ID = "EG.FEC.RNEW.ZS"
PM25_INDICATOR_ID = "EN.ATM.PM25.MC.M3"


def _render_renewable_vs_pm25_overview() -> None:
    """Render the renewables-share × PM2.5 scatter at the top of the page."""
    st.subheader("Renewable Energy vs PM2.5 Air Pollution")
    st.caption(
        "Compares the share of renewables in final energy consumption with "
        "average ambient PM2.5 pollution. The expected pattern is a negative "
        "slope — cleaner energy mixes coincide with cleaner air — but the "
        "relationship is noisy because of geography, density, and industry mix."
    )

    renewable_df = fetch_indicator_slice(RENEWABLE_INDICATOR_ID, value_col="renewable_pct")
    pm25_df = fetch_indicator_slice(PM25_INDICATOR_ID, value_col="pm25_ugm3")

    if renewable_df.is_empty() or pm25_df.is_empty():
        st.info("Renewable / PM2.5 scatter is unavailable because source data is empty.")
        st.divider()
        return

    joined_df = renewable_df.join(pm25_df, on=["year", "economy"], how="inner")
    if joined_df.is_empty():
        st.info("No overlapping renewable and PM2.5 values were found.")
        st.divider()
        return

    joined_df = with_country_names(joined_df)

    selection = select_year_slice(
        joined_df,
        "Scatter year",
        key="env_renewable_pm25_year",
        missing_years="Renewable / PM2.5 scatter is unavailable because years are missing.",
        no_observations="No renewable / PM2.5 observations are available for this year.",
    )
    if selection is None:
        return
    selected_year, year_df = selection

    fig = build_country_scatter(
        year_df,
        x="renewable_pct",
        y="pm25_ugm3",
        selected=get_selected_country_codes(),
        hovertemplate=(
            "<b>%{text}</b> (%{customdata[0]})<br>"
            "Renewable: %{x:.2f}%<br>"
            "PM2.5: %{y:.2f} µg/m³<extra></extra>"
        ),
    )
    fig.update_layout(
        title=f"Renewable Energy vs PM2.5 ({selected_year})",
        xaxis_title="Renewable energy (% of final consumption)",
        yaxis_title="PM2.5 (µg/m³, lower is better)",
    )
    fig = apply_plotly_theme(fig)

    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Lower Y is healthier air. Selected countries from the multiselect "
        "above are highlighted and labelled."
    )
    st.divider()


GHG_PC_INDICATOR_ID = "EN.GHG.ALL.PC.CE.AR5"
GHG_TOTAL_INDICATOR_ID = "EN.GHG.ALL.MT.CE.AR5"
GDP_PC_INDICATOR_ID = "NY.GDP.PCAP.CD"


def _render_kuznets_curve_deep_dive() -> None:
    """Render the animated Environmental Kuznets Curve at the bottom of the page."""
    st.divider()
    st.subheader("Environmental Kuznets Curve (animation)")
    st.caption(
        "X = GDP per capita (current US$, log). Y = total greenhouse-gas "
        "emissions per capita (t CO2e/capita). Bubble size = total emissions "
        "(Mt). Animation frame = year. Watch the inverted-U / sideways drift "
        "as economies decouple growth from emissions intensity."
    )

    ghg_pc = fetch_indicator_slice(GHG_PC_INDICATOR_ID, value_col="ghg_pc")
    ghg_total = fetch_indicator_slice(GHG_TOTAL_INDICATOR_ID, value_col="ghg_total")
    gdp_pc = fetch_indicator_slice(GDP_PC_INDICATOR_ID, value_col="gdp_pc")
    regions_df = get_world_bank_country_regions()

    if any(df.is_empty() for df in (ghg_pc, ghg_total, gdp_pc)) or regions_df.is_empty():
        st.info("Kuznets-curve animation is unavailable - source data missing.")
        return

    regions_df = prepare_country_regions(regions_df)
    joined = (
        ghg_pc.join(ghg_total, on=["year", "economy"])
        .join(gdp_pc, on=["year", "economy"])
        .join(regions_df, on="economy", how="inner")
        .filter((pl.col("ghg_pc") > 0) & (pl.col("ghg_total") > 0) & (pl.col("gdp_pc") > 0))
        .sort(["year", "economy"])
    )
    if joined.is_empty():
        st.info("No overlapping observations for the Kuznets curve.")
        return

    plot_df = joined.to_pandas().sort_values(["year", "country_name"])
    fig = build_region_animation(
        plot_df,
        x="gdp_pc",
        y="ghg_pc",
        size="ghg_total",
        hovertemplate=(
            "<b>%{text}</b> (%{customdata[0]})<br>"
            "Region: %{customdata[4]}<br>"
            "GDP per capita: %{customdata[1]:,.0f}<br>"
            "GHG per capita: %{customdata[2]:.2f}<br>"
            "Total emissions: %{customdata[3]:,.1f} Mt<extra></extra>"
        ),
    )

    x_min = max(100.0, float(plot_df["gdp_pc"].min()) * 0.8)
    x_max = float(plot_df["gdp_pc"].max()) * 1.2

    fig.update_layout(
        title="Income vs Emissions intensity",
        xaxis_title="GDP per capita (US$, log)",
        yaxis_title="GHG emissions per capita (t CO2e)",
        xaxis_type="log",
        xaxis_range=[math.log10(x_min), math.log10(x_max)],
        yaxis_range=[0.0, float(plot_df["ghg_pc"].quantile(0.99)) * 1.1],
    )
    fig = apply_plotly_theme(fig)

    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Y-axis clipped at the 99th percentile so a few extreme outliers don't "
        "compress the rest of the chart. The classic Kuznets-curve hypothesis "
        "is that emissions per capita rise with income, peak, then decline as "
        "economies decarbonise."
    )


render_page_from_config(
    page_title=PAGE_TITLE,
    section_keys=["Environment and ecology"],
    caption=(
        "Track environmental pressures and sustainability signals that interact "
        "with growth, risk, and long-term development."
    ),
    before_graphs_renderer=_render_renewable_vs_pm25_overview,
    after_graphs_renderer=_render_kuznets_curve_deep_dive,
)
