"""Plotly detail views linked to the trade network."""

import plotly.graph_objects as go
import polars as pl

from core.theming import apply_plotly_theme, get_color, get_colorway
from core.trade_network import Flow, Frame


def partner_ranking(
    frame: Frame, exports: bool, selected: Flow, names: dict[str, str]
) -> go.Figure:
    """Rank the visible partners; shares use every observed partner."""
    focus = frame.nodes[0]
    total = focus.exports if exports else focus.imports
    codes = [edge.target if exports else edge.source for edge in frame.links]
    values = [edge.value for edge in frame.links]
    accent = get_colorway()[0]
    highlight = get_color("selected_marker")
    fig = go.Figure(
        go.Bar(
            x=values,
            y=codes,
            orientation="h",
            marker_color=[highlight if edge == selected else accent for edge in frame.links],
            text=[f"{value / total:.1%}" for value in values],
            textposition="outside",
            cliponaxis=False,
            customdata=[names[code] for code in codes],
            hovertemplate="%{customdata}<br>$%{x:,.0f} · %{text}<extra></extra>",
        )
    )
    fig.update_layout(
        yaxis_autorange="reversed",
        xaxis=dict(tickprefix="$", exponentformat="B", range=[0, values[0] * 1.25]),
        height=max(330, len(codes) * 26 + 60),
        margin=dict(l=12, r=32, t=10, b=20),
    )
    return apply_plotly_theme(fig)


def bilateral_history(flows: pl.DataFrame, selected: Flow, year: int) -> go.Figure:
    """Both directions, preserving missing observations as breaks in each line."""
    first, last = flows.select(pl.min("year"), pl.max("year").alias("last")).row(0)
    years = list(range(first, last + 1))
    fig = go.Figure()
    a, b = selected.source, selected.target
    for source, target in [(a, b), (b, a)]:
        series = flows.filter((pl.col("exporter") == source) & (pl.col("importer") == target))
        values = dict(series.select("year", "value_usd").iter_rows())
        if values:
            fig.add_scatter(
                x=years,
                y=[values.get(y) for y in years],
                mode="lines+markers",
                name=f"{source} → {target}",
                connectgaps=False,
                hovertemplate="%{fullData.name} · $%{y:,.0f}<extra></extra>",
            )
    fig.add_vline(x=year, line_dash="dot", line_color=get_color("reference_line"))
    fig.update_layout(
        hovermode="x unified",
        height=330,
        xaxis=dict(tickformat="d", dtick=max(1, len(years) // 5)),
        yaxis=dict(tickprefix="$", exponentformat="B", rangemode="tozero"),
        legend=dict(orientation="h", y=1.1),
        margin=dict(l=12, r=20, t=22, b=20),
    )
    return apply_plotly_theme(fig)
