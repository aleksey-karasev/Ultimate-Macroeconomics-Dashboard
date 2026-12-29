"""General-economics indicator page — entry for the "Dashboard" navigation group.

Renders three sections: (1) a global GDP snapshot with summary cards and the
top-10-by-GDP table, (2) the standard set of WB indicators driven by
:func:`pages.page_utils.render_page_from_config`, and (3) a Hans-Rosling-style
animated bubble chart (GDP per capita × life expectancy × population by region).
"""

import math
from typing import TypedDict

from core.assets import get_markup_template, render_markup_template
from core.country_charts import build_region_animation
from core.page_helpers import fetch_indicator_slice, prepare_country_regions
from core.plotting import apply_plotly_theme
from core.postgres_client import (
    get_world_bank_country_mapping,
    get_world_bank_country_regions,
)
from core.theming import get_color
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from pages.page_utils import render_page_from_config

LIFE_EXP_INDICATOR_ID = "SP.DYN.LE00.IN"
POPULATION_INDICATOR_ID = "SP.POP.TOTL"


GDP_INDICATOR_ID = "NY.GDP.MKTP.CD"
GDP_PER_CAPITA_INDICATOR_ID = "NY.GDP.PCAP.CD"
SUMMARY_CARD_MIN_HEIGHT = 150
TOP10_TABLE_HEIGHT = (2 * SUMMARY_CARD_MIN_HEIGHT) + 90
PAGE_TITLE = "General Economics Indicators"


def _format_large_usd(value: float) -> str:
    """Render a USD amount with ``T/B/M`` suffix and dollar sign."""
    abs_value = abs(value)
    if abs_value >= 1_000_000_000_000:
        return f"${value / 1_000_000_000_000:.2f}T"
    if abs_value >= 1_000_000_000:
        return f"${value / 1_000_000_000:.2f}B"
    if abs_value >= 1_000_000:
        return f"${value / 1_000_000:.2f}M"
    return f"${value:,.0f}"


class _IndicatorSummary(TypedDict):
    target_year: int
    previous_year: int | None
    target_value: float
    pct_change: float | None


def _compute_summary(
    indicator_df: pl.DataFrame,
    aggregation: str,
    target_year: int | None = None,
) -> _IndicatorSummary | None:
    """Aggregate an indicator for one target year and compute YoY change.

    Args:
        indicator_df: Frame with ``year``/``economy``/``value`` columns.
        aggregation: ``"sum"`` (totals) or ``"mean"`` (averages).
        target_year: Preferred year; falls back to the latest available
            when missing.

    Returns:
        Dict with ``target_year``, ``previous_year``, ``target_value``,
        and ``pct_change`` (or ``None`` when the frame is empty).
    """
    if indicator_df.is_empty():
        return None

    available_years = indicator_df.get_column("year").unique().sort().to_list()
    if not available_years:
        return None

    resolved_target_year = (
        target_year
        if target_year is not None and target_year in available_years
        else int(available_years[-1])
    )
    previous_candidates = [
        int(year) for year in available_years if int(year) < resolved_target_year
    ]
    previous_year = previous_candidates[-1] if previous_candidates else None

    if aggregation == "sum":
        agg_expr = pl.col("value").sum()
    elif aggregation == "mean":
        agg_expr = pl.col("value").mean()
    else:
        raise ValueError(f"Unsupported aggregation: {aggregation}")

    def value_for_year(year: int) -> float:
        rows = indicator_df.filter(pl.col("year") == year)
        return float(rows.select(agg_expr).item() or 0.0)

    target_value = value_for_year(resolved_target_year)
    pct_change = None
    if previous_year is not None:
        previous_value = value_for_year(previous_year)
        if previous_value != 0:
            pct_change = ((target_value - previous_value) / abs(previous_value)) * 100

    return {
        "target_year": resolved_target_year,
        "previous_year": previous_year,
        "target_value": target_value,
        "pct_change": pct_change,
    }


def _render_snapshot_card(title: str, summary: _IndicatorSummary) -> None:
    """Draw one bordered summary card with value, YoY delta, and trend colour."""
    pct_change = summary["pct_change"]
    previous_year = summary["previous_year"]
    trend_is_positive = pct_change is None or pct_change >= 0
    trend_color = get_color("positive") if trend_is_positive else get_color("negative")
    delta_prefix = "+" if pct_change is not None and pct_change >= 0 else ""

    if pct_change is None:
        comparison_label = str(previous_year) if previous_year is not None else "previous year"
        delta_text = f"Change vs {comparison_label}: n/a"
    else:
        delta_text = f"{delta_prefix}{pct_change:.2f}% vs {previous_year}"

    with st.container(border=True):
        st.markdown(
            render_markup_template(
                "gdp_snapshot_card",
                min_height=SUMMARY_CARD_MIN_HEIGHT,
                title=title,
                trend_color=trend_color,
                card_title_color=get_color("card_title_color"),
                formatted_value=_format_large_usd(summary["target_value"]),
                delta_text=delta_text,
            ),
            unsafe_allow_html=True,
        )


def _build_gdp_share_pie(share_df: pl.DataFrame, title: str) -> go.Figure:
    """Build the "GDP share of world total" pie chart."""
    fig = go.Figure(
        data=[
            go.Pie(
                labels=share_df["country"].to_list(),
                values=share_df["value"].to_list(),
                sort=False,
                textinfo="label+percent",
                hovertemplate=get_markup_template("gdp_share_pie_hovertemplate"),
            )
        ]
    )
    fig.update_layout(
        title=title,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return apply_plotly_theme(fig)


def _render_gdp_overview() -> None:
    """Render the GDP snapshot block (summary cards + top-10 table + share pie)."""
    gdp_df = fetch_indicator_slice(GDP_INDICATOR_ID)
    gdp_per_capita_df = fetch_indicator_slice(GDP_PER_CAPITA_INDICATOR_ID)

    gdp_summary = _compute_summary(gdp_df, aggregation="sum")
    if gdp_summary is None:
        st.info("GDP summary is unavailable right now.")
        return

    target_year = gdp_summary["target_year"]
    gdp_per_capita_summary = _compute_summary(
        gdp_per_capita_df, aggregation="mean", target_year=target_year
    )

    target_year_df = gdp_df.filter(pl.col("year") == target_year)
    if target_year_df.is_empty():
        st.info(f"No GDP data available for {target_year} yet.")
        return

    country_map = get_world_bank_country_mapping()
    if not country_map.is_empty() and {"id", "value"}.issubset(set(country_map.columns)):
        country_map = country_map.select(
            [
                pl.col("id").cast(pl.Utf8).str.to_uppercase().alias("economy"),
                pl.col("value").cast(pl.Utf8).alias("country"),
            ]
        )
        target_year_df = target_year_df.join(country_map, on="economy", how="left")
    else:
        target_year_df = target_year_df.with_columns(pl.col("economy").alias("country"))

    ranked_gdp_df = target_year_df.sort("value", descending=True).with_columns(
        pl.col("country").fill_null(pl.col("economy")).alias("country")
    )

    top10 = ranked_gdp_df.head(10)
    top10_df = top10.select(
        pl.col("country").alias("Country"),
        pl.col("economy").alias("Code"),
        pl.col("value").alias("GDP (current US$)"),
    )

    pie_df = top10.select("country", "value")
    other_value = gdp_summary["target_value"] - float(pie_df["value"].sum() or 0.0)
    if ranked_gdp_df.height > 10 and other_value > 0:
        pie_df = pl.concat(
            [
                pie_df,
                pl.DataFrame({"country": ["Other"], "value": [other_value]}),
            ],
            how="vertical_relaxed",
        )

    left_col, right_col = st.columns([0.38, 0.62])
    with left_col:
        st.subheader(f"Global GDP Snapshot ({target_year})")
        _render_snapshot_card("Total GDP", gdp_summary)
        if gdp_per_capita_summary is not None:
            _render_snapshot_card("Average GDP per Capita", gdp_per_capita_summary)
        else:
            st.info("Average GDP per capita is unavailable right now.")

    with right_col:
        st.subheader(f"Top-10 Countries by GDP ({target_year})")
        st.dataframe(
            top10_df,
            width="stretch",
            hide_index=True,
            height=TOP10_TABLE_HEIGHT,
            column_config={
                "GDP (current US$)": st.column_config.NumberColumn(
                    "GDP (current US$)", format="$%.0f"
                )
            },
        )

    st.subheader(f"GDP Share of World Total ({target_year})")
    st.plotly_chart(
        _build_gdp_share_pie(pie_df, title=f"GDP Share of World Total ({target_year})"),
        width="stretch",
    )

    st.divider()


def _render_development_transition_deep_dive() -> None:
    """Render the animated Hans-Rosling bubble chart at the bottom of the page."""
    st.divider()
    st.subheader("Development Transition (Hans-Rosling animation)")
    st.caption(
        "Each bubble is a country. X = GDP per capita (current US$, log scale). "
        "Y = life expectancy at birth. Size = total population. Color = World "
        "Bank region. Use the play button or scrub the year slider to watch the "
        "global development transition unfold."
    )

    gdp_pc = fetch_indicator_slice(GDP_PER_CAPITA_INDICATOR_ID, value_col="gdp_pc")
    life_exp = fetch_indicator_slice(LIFE_EXP_INDICATOR_ID, value_col="life_exp")
    pop = fetch_indicator_slice(POPULATION_INDICATOR_ID, value_col="pop")

    if gdp_pc.is_empty() or life_exp.is_empty() or pop.is_empty():
        st.info("Development transition animation is unavailable - missing source data.")
        return

    regions_df = get_world_bank_country_regions()
    if regions_df.is_empty() or not {"id", "value", "region"}.issubset(set(regions_df.columns)):
        st.info("Country region metadata is unavailable.")
        return

    regions_df = prepare_country_regions(regions_df)
    joined = (
        gdp_pc.join(life_exp, on=["year", "economy"])
        .join(pop, on=["year", "economy"])
        .join(regions_df, on="economy", how="inner")
        .filter((pl.col("gdp_pc") > 0) & (pl.col("life_exp") > 0) & (pl.col("pop") > 0))
        .sort(["year", "economy"])
    )

    if joined.is_empty():
        st.info("No overlapping observations for the development transition.")
        return

    plot_df = joined.to_pandas().sort_values(["year", "country_name"])
    fig = build_region_animation(
        plot_df,
        x="gdp_pc",
        y="life_exp",
        size="pop",
        hovertemplate=(
            "<b>%{text}</b> (%{customdata[0]})<br>"
            "Region: %{customdata[4]}<br>"
            "GDP per capita: %{customdata[1]:,.0f}<br>"
            "Life expectancy: %{customdata[2]:.1f}<br>"
            "Population: %{customdata[3]:,.0f}<extra></extra>"
        ),
    )

    x_min = max(100.0, float(plot_df["gdp_pc"].min()) * 0.8)
    x_max = float(plot_df["gdp_pc"].max()) * 1.2

    fig.update_layout(
        title="Income vs Longevity over time",
        xaxis_title="GDP per capita (US$, log)",
        yaxis_title="Life expectancy at birth (years)",
        xaxis_type="log",
        xaxis_range=[math.log10(x_min), math.log10(x_max)],
        yaxis_range=[
            float(plot_df["life_exp"].min()) - 2.0,
            float(plot_df["life_exp"].max()) + 2.0,
        ],
    )
    fig = apply_plotly_theme(fig)

    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Inspired by Gapminder/Hans-Rosling. The rightward-and-upward drift over "
        "time shows the global development transition: rising incomes alongside "
        "longer lives, with regional clusters diverging then partially converging."
    )


render_page_from_config(
    page_title=PAGE_TITLE,
    section_keys=["General Economics Indicators"],
    caption=(
        "Track core macroeconomic and structural indicators across countries with "
        "map, trend, and distribution views."
    ),
    before_graphs_renderer=_render_gdp_overview,
    after_graphs_renderer=_render_development_transition_deep_dive,
)
