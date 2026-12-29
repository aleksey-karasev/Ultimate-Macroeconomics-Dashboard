"""Plotly traces shared by the World Bank overview and deep-dive charts."""

import pandas as pd
import plotly.graph_objects as go
import polars as pl

from core.theming import get_color, get_colorway


def build_country_scatter(
    data: pl.DataFrame,
    *,
    x: str,
    y: str,
    selected: list[str],
    hovertemplate: str,
    hover_columns: tuple[str, ...] = (),
    size: str | None = None,
) -> go.Figure:
    """Draw selected countries last, with their ISO codes above the markers."""
    plot_df = data.with_columns(
        pl.when(pl.col("economy").is_in(selected))
        .then(pl.lit("Selected"))
        .otherwise(pl.lit("Other"))
        .alias("country_group")
    ).to_pandas()

    # Keep fixed-size markers when the optional size series has no positive values.
    sizeref = None
    if size is not None and size in plot_df.columns and plot_df[size].fillna(0).gt(0).any():
        sizeref = 2.0 * float(plot_df[size].max()) / (45.0 * 45.0)

    fig = go.Figure()
    colors = {"Other": get_color("reference_line"), "Selected": get_colorway()[0]}
    for group, color in colors.items():
        rows = plot_df[plot_df["country_group"] == group]
        if rows.empty:
            continue
        marker = go.scatter.Marker(color=color, size=9, opacity=0.78, line={"width": 0.5})
        if size is not None and sizeref is not None:
            marker.update(size=rows[size].fillna(0), sizemode="area", sizeref=sizeref, sizemin=4)
        fig.add_trace(
            go.Scatter(
                x=rows[x],
                y=rows[y],
                mode="markers",
                name=group,
                marker=marker,
                text=rows["country_name"],
                customdata=rows[["economy", *hover_columns]].to_numpy(),
                hovertemplate=hovertemplate,
            )
        )
        if group == "Selected":
            fig.add_trace(
                go.Scatter(
                    x=rows[x],
                    y=rows[y],
                    mode="text",
                    text=rows["economy"],
                    textposition="top center",
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
    return fig


def _playback_controls() -> go.layout.Updatemenu:
    return go.layout.Updatemenu(
        type="buttons",
        direction="left",
        showactive=False,
        x=0.1,
        xanchor="right",
        y=0,
        yanchor="top",
        pad={"r": 10, "t": 70},
        buttons=[
            {
                "label": "Play",
                "method": "animate",
                "args": [None, {"frame": {"duration": 500, "redraw": True}, "fromcurrent": True}],
            },
            {
                "label": "Pause",
                "method": "animate",
                "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
            },
        ],
    )


def _year_slider(years: list[int]) -> go.layout.Slider:
    return go.layout.Slider(
        active=0,
        x=0.1,
        xanchor="left",
        y=0,
        yanchor="top",
        len=0.9,
        pad={"b": 10, "t": 50},
        currentvalue={"prefix": "Year: "},
        steps=[
            {
                "label": str(year),
                "method": "animate",
                "args": [
                    [str(year)],
                    {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"},
                ],
            }
            for year in years
        ],
    )


def build_region_animation(
    plot_df: pd.DataFrame,
    *,
    x: str,
    y: str,
    size: str,
    hovertemplate: str,
    opacity: float = 0.7,
) -> go.Figure:
    """Animate a nonempty country panel with a single size scale across years."""
    regions = sorted(plot_df["region"].dropna().unique().tolist())
    years = sorted(plot_df["year"].dropna().unique().tolist())
    palette = get_colorway()
    sizeref = 2.0 * float(plot_df[size].max() or 1.0) / (55.0 * 55.0)

    def year_frame(year: int) -> go.Frame:
        year_data = plot_df[plot_df["year"] == year]
        traces: list[go.Scatter] = []
        # Every frame needs the same trace order, even when a region has no data.
        for index, region in enumerate(regions):
            rows = year_data[year_data["region"] == region]
            traces.append(
                go.Scatter(
                    x=rows[x],
                    y=rows[y],
                    mode="markers",
                    name=region,
                    marker={
                        "size": rows[size],
                        "sizemode": "area",
                        "sizeref": sizeref,
                        "sizemin": 4,
                        "color": palette[index % len(palette)] if palette else None,
                        "opacity": opacity,
                        "line": {"width": 0.5},
                    },
                    text=rows["country_name"],
                    customdata=rows[["economy", x, y, size, "region"]].to_numpy(),
                    hovertemplate=hovertemplate,
                )
            )
        return go.Frame(data=traces, name=str(year))

    frames = [year_frame(year) for year in years]
    fig = go.Figure(data=frames[0].data, frames=frames)
    fig.update_layout(
        margin={"l": 60, "r": 40, "t": 60, "b": 110},
        updatemenus=[_playback_controls()],
        sliders=[_year_slider(years)],
    )
    return fig
