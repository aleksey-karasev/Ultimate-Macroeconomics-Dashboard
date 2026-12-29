"""Health and well-being page — life expectancy, mortality, health spending.

Custom blocks: the female-vs-male life-expectancy gap bar chart at the
top, and an animated health-transition bubble at the bottom (analogous
to the Hans-Rosling bubble on page 01 but over health metrics).
"""

import math

from core.country_charts import build_region_animation
from core.page_helpers import (
    fetch_indicator_slice,
    prepare_country_regions,
    top_with_selected,
    with_country_names,
)
from core.plotting import apply_plotly_theme
from core.postgres_client import get_world_bank_country_regions
from core.theming import get_color, get_colorway
import plotly.graph_objects as go
import polars as pl
import streamlit as st

from pages.page_utils import get_selected_country_codes, render_page_from_config, select_year_slice

PAGE_TITLE = "Health and wellbeing"
LIFE_EXP_FEMALE_ID = "SP.DYN.LE00.FE.IN"
LIFE_EXP_MALE_ID = "SP.DYN.LE00.MA.IN"
TOP_N_GAPS = 15


def _render_life_expectancy_gap_overview() -> None:
    """Render the female-minus-male life expectancy gap bar chart at the top of the page."""
    st.subheader("Life Expectancy Gender Gap")
    st.caption(
        "Female minus male life expectancy at birth in years. Positive values "
        "mean women outlive men, the typical worldwide pattern."
    )

    female_df = fetch_indicator_slice(LIFE_EXP_FEMALE_ID, value_col="life_exp_female")
    male_df = fetch_indicator_slice(LIFE_EXP_MALE_ID, value_col="life_exp_male")

    if female_df.is_empty() or male_df.is_empty():
        st.info("Life-expectancy gap bar is unavailable because source data is empty.")
        st.divider()
        return

    joined_df = female_df.join(male_df, on=["year", "economy"], how="inner")
    if joined_df.is_empty():
        st.info("No overlapping male/female life-expectancy values were found.")
        st.divider()
        return

    joined_df = joined_df.with_columns(
        (pl.col("life_exp_female") - pl.col("life_exp_male")).alias("gap_years")
    )

    selection = select_year_slice(
        joined_df,
        "Snapshot year",
        key="health_lifeexp_gap_year",
        missing_years="Life-expectancy gap bar is unavailable because years are missing.",
        no_observations="No life-expectancy gap observations are available for this year.",
    )
    if selection is None:
        return
    selected_year, year_df = selection

    year_df = with_country_names(year_df)

    selected_iso_codes = get_selected_country_codes()

    combined_df = top_with_selected(
        year_df, by="gap_years", n=TOP_N_GAPS, selected=selected_iso_codes
    )
    if combined_df.is_empty():
        st.info("No countries to display for this year.")
        st.divider()
        return

    plot_df = combined_df.with_columns(
        pl.when(pl.col("economy").is_in(selected_iso_codes))
        .then(pl.lit("Selected"))
        .otherwise(pl.lit("Top-15"))
        .alias("bar_group")
    ).to_pandas()

    color_map = {
        "Top-15": get_color("reference_line"),
        "Selected": get_colorway()[0],
    }
    fig = go.Figure()
    for group_name, group_color in color_map.items():
        group_rows = plot_df[plot_df["bar_group"] == group_name]
        if group_rows.empty:
            continue
        fig.add_trace(
            go.Bar(
                y=group_rows["country_name"],
                x=group_rows["gap_years"],
                orientation="h",
                marker={"color": group_color},
                name=group_name,
                hovertemplate=(
                    "<b>%{y}</b><br>Female - Male life expectancy: %{x:.2f} years<extra></extra>"
                ),
            )
        )

    fig.add_vline(
        x=0,
        line={"color": get_color("reference_line"), "dash": "dash", "width": 1.2},
    )
    fig.update_layout(
        title=f"Female minus Male Life Expectancy ({selected_year})",
        xaxis_title="Years",
        yaxis_title="",
        barmode="group",
        bargap=0.25,
        height=max(380, 28 * combined_df.height + 120),
        margin={"l": 40, "r": 40, "t": 60, "b": 40},
    )
    fig = apply_plotly_theme(fig)

    st.plotly_chart(fig, width="stretch")
    st.caption(
        f"Top {TOP_N_GAPS} widest gaps shown by default; any countries selected "
        "in the multiselect above are appended in the highlighted colour if not "
        "already in the top set."
    )
    st.divider()


FERTILITY_INDICATOR_ID = "SP.DYN.TFRT.IN"
UNDER5_INDICATOR_ID = "SH.DYN.MORT"
POPULATION_INDICATOR_ID = "SP.POP.TOTL"


def _render_health_transition_deep_dive() -> None:
    """Render the animated health-transition bubble chart at the bottom of the page."""
    st.divider()
    st.subheader("Demographic-Health Transition (animation)")
    st.caption(
        "X = total fertility rate (births per woman). Y = under-5 mortality "
        "(per 1,000 live births, log). Size = total population. Colour = WB "
        "region. Play the animation to see the global health transition: "
        "fertility and child mortality fall together as development progresses."
    )

    fert = fetch_indicator_slice(FERTILITY_INDICATOR_ID, value_col="tfr")
    u5 = fetch_indicator_slice(UNDER5_INDICATOR_ID, value_col="u5m")
    pop = fetch_indicator_slice(POPULATION_INDICATOR_ID, value_col="pop")
    regions_df = get_world_bank_country_regions()

    if any(df.is_empty() for df in (fert, u5, pop)) or regions_df.is_empty():
        st.info("Health transition animation is unavailable.")
        return

    regions_df = prepare_country_regions(regions_df)
    joined = (
        fert.join(u5, on=["year", "economy"])
        .join(pop, on=["year", "economy"])
        .join(regions_df, on="economy", how="inner")
        .filter((pl.col("tfr") > 0) & (pl.col("u5m") > 0) & (pl.col("pop") > 0))
        .sort(["year", "economy"])
    )
    if joined.is_empty():
        st.info("No overlapping fertility/under-5 mortality observations.")
        return

    plot_df = joined.to_pandas().sort_values(["year", "country_name"])
    fig = build_region_animation(
        plot_df,
        x="tfr",
        y="u5m",
        size="pop",
        opacity=0.72,
        hovertemplate=(
            "<b>%{text}</b> (%{customdata[0]})<br>"
            "Region: %{customdata[4]}<br>"
            "Fertility: %{customdata[1]:.2f}<br>"
            "Under-5 mortality: %{customdata[2]:.1f}<br>"
            "Population: %{customdata[3]:,.0f}<extra></extra>"
        ),
    )

    y_min = max(1.0, float(plot_df["u5m"].min()) * 0.8)
    y_max = float(plot_df["u5m"].max()) * 1.2

    fig.update_layout(
        title="Fertility vs Under-5 Mortality over time",
        xaxis_title="Fertility rate (births per woman)",
        yaxis_title="Under-5 mortality (per 1,000, log)",
        xaxis_range=[
            max(0.5, float(plot_df["tfr"].min()) - 0.3),
            float(plot_df["tfr"].max()) + 0.3,
        ],
        yaxis_type="log",
        yaxis_range=[math.log10(y_min), math.log10(y_max)],
    )
    fig = apply_plotly_theme(fig)

    st.plotly_chart(fig, width="stretch")
    st.caption(
        "The classic demographic-and-health transition: a southwestward drift "
        "from the upper-right (high fertility, high child mortality) to the "
        "lower-left over the decades."
    )


render_page_from_config(
    page_title=PAGE_TITLE,
    section_keys=["Health and wellbeing"],
    caption=(
        "Assess health outcomes and wellbeing indicators that influence human "
        "capital, resilience, and long-run economic performance."
    ),
    before_graphs_renderer=_render_life_expectancy_gap_overview,
    after_graphs_renderer=_render_health_transition_deep_dive,
)
