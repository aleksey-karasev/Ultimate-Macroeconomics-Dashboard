"""Line charts with optional forecasts, distributions and World Bank maps."""

from typing import Any, Dict, Optional

from plotly.colors import hex_to_rgb
import plotly.graph_objects as go
import polars as pl

from core.assets import get_markup_template, render_markup_template
from core.theming import (
    apply_plotly_theme,
    get_color,
    get_colorway,
    get_confidence_band_alpha,
    get_sequential_colorscale,
)


def build_line_plot(
    df: pl.DataFrame,
    x_col: str,
    y_col: str,
    group_col: Optional[str] = None,
    title: str = "",
    forecast_df: Optional[pl.DataFrame] = None,
    forecast_lower_col: Optional[str] = None,
    forecast_upper_col: Optional[str] = None,
    hover_context: Optional[str] = None,
    show_markers: bool = False,
) -> go.Figure:
    """Build a Plotly line chart for one or more time series.

    Args:
        df: Historical data. Must contain ``x_col`` and ``y_col``.
        x_col: Name of the column holding the x-axis values (typically year).
        y_col: Name of the column holding the y-axis values.
        group_col: When supplied, draws one line per distinct value.
        title: Chart title.
        forecast_df: Optional forecast frame appended as dashed lines. When
            both ``forecast_lower_col`` and ``forecast_upper_col`` are present,
            a shaded confidence band is added around each forecast trace.
        forecast_lower_col: Column name of the lower CI bound in ``forecast_df``.
        forecast_upper_col: Column name of the upper CI bound in ``forecast_df``.
        hover_context: Optional descriptive string injected into the unified
            hover title — used to surface units/source.
        show_markers: When ``True``, every historical and forecast point is
            rendered with a circle marker on top of the line.

    Returns:
        Themed ``go.Figure`` ready to pass to ``st.plotly_chart``.
    """
    fig = go.Figure()
    line_mode = "lines+markers" if show_markers else "lines"

    def _rgba(color: str, alpha: float) -> str:
        """Convert a ``#rrggbb`` hex colour into ``rgba(...)`` with given alpha."""
        if color.startswith("#"):
            red, green, blue = hex_to_rgb(color)
            return f"rgba({red}, {green}, {blue}, {alpha})"
        return color

    def _prepare_line_df(local_df: pl.DataFrame) -> pl.DataFrame:
        """Drop rows missing x/y, deduplicate per x (keep last), and sort by x."""
        if local_df.is_empty() or x_col not in local_df.columns or y_col not in local_df.columns:
            return pl.DataFrame()
        return (
            local_df.filter(pl.col(x_col).is_not_null() & pl.col(y_col).is_not_null())
            .sort(x_col)
            .unique(subset=[x_col], keep="last", maintain_order=True)
            .sort(x_col)
        )

    def _build_hovertemplate(include_ci: bool = False) -> str:
        """Resolve the right hover template (single vs. grouped, with/without CI)."""
        value_label = "Forecast" if include_ci else "Value"
        ci_suffix = get_markup_template("line_plot_ci_suffix") if include_ci else ""
        if group_col:
            series_label = "Country" if hover_context else "Series"
            return render_markup_template(
                "line_plot_group_hovertemplate",
                series_label=series_label,
                value_label=value_label,
                ci_suffix=ci_suffix,
            )
        return render_markup_template(
            "line_plot_single_hovertemplate",
            value_label=value_label,
            ci_suffix=ci_suffix,
        )

    def _build_unified_hover_title() -> Optional[str]:
        """Render the unified-hover title only when context (units/source) is set."""
        if hover_context:
            return render_markup_template(
                "line_plot_unified_hover_title",
                hover_context=hover_context,
            )
        return None

    series_names: list[str] = []
    if group_col and group_col in df.columns:
        series_names.extend(
            [str(val) for val in df[group_col].drop_nulls().unique(maintain_order=True).to_list()]
        )
    elif not df.is_empty():
        series_names.append("Historical")

    if forecast_df is not None and not forecast_df.is_empty():
        if group_col and group_col in forecast_df.columns:
            for value in forecast_df[group_col].drop_nulls().unique(maintain_order=True).to_list():
                series_name = str(value)
                if series_name not in series_names:
                    series_names.append(series_name)
        elif "Historical" not in series_names:
            series_names.append("Historical")

    palette = get_colorway()
    series_colors = {name: palette[index % len(palette)] for index, name in enumerate(series_names)}

    last_historical_by_series: dict[str, tuple[Any, Any]] = {}
    if not df.is_empty():
        if group_col and group_col in df.columns:
            for (group_val,), group_df in df.partition_by(group_col, as_dict=True).items():
                prepared = _prepare_line_df(group_df)
                if prepared.is_empty():
                    continue
                last_historical_by_series[str(group_val)] = (
                    prepared[x_col].to_list()[-1],
                    prepared[y_col].to_list()[-1],
                )
        else:
            prepared_all = _prepare_line_df(df)
            if not prepared_all.is_empty():
                last_historical_by_series["Historical"] = (
                    prepared_all[x_col].to_list()[-1],
                    prepared_all[y_col].to_list()[-1],
                )

    def _add_forecast_connector(
        series_key: str, trace_color: Optional[str], prepared_forecast: pl.DataFrame
    ) -> None:
        """Bridge the last actual point to the first predicted point with a dashed segment.

        The connector carries no confidence band: the CI shading starts at the
        first forecast point so the join with history reads cleanly.
        """
        if prepared_forecast.is_empty() or series_key not in last_historical_by_series:
            return
        last_x, last_y = last_historical_by_series[series_key]
        first_x = prepared_forecast[x_col].to_list()[0]
        first_y = prepared_forecast[y_col].to_list()[0]
        fig.add_trace(
            go.Scatter(
                x=[last_x, first_x],
                y=[last_y, first_y],
                mode="lines",
                line=dict(color=trace_color, width=2, dash="dash"),
                legendgroup=series_key,
                showlegend=False,
                hoverinfo="skip",
            )
        )

    if df.is_empty():
        fig.add_annotation(text="No historical data.", showarrow=False)
        fig.update_layout(title=title)
        return apply_plotly_theme(fig)

    if group_col and group_col in df.columns:
        for (group_val,), group_df in df.partition_by(group_col, as_dict=True).items():
            prepared_group_df = _prepare_line_df(group_df)
            if prepared_group_df.is_empty():
                continue
            fig.add_trace(
                go.Scatter(
                    x=prepared_group_df[x_col],
                    y=prepared_group_df[y_col],
                    mode=line_mode,
                    name=str(group_val),
                    line=dict(color=series_colors.get(str(group_val))),
                    legendgroup=str(group_val),
                    hovertemplate=_build_hovertemplate(),
                )
            )
    else:
        prepared_df = _prepare_line_df(df)
        if prepared_df.is_empty():
            fig.add_annotation(text="No historical data.", showarrow=False)
            fig.update_layout(title=title)
            return apply_plotly_theme(fig)
        fig.add_trace(
            go.Scatter(
                x=prepared_df[x_col],
                y=prepared_df[y_col],
                mode=line_mode,
                name="Historical",
                line=dict(color=series_colors.get("Historical")),
                legendgroup="Historical",
                hovertemplate=_build_hovertemplate(),
            )
        )

    if forecast_df is not None and not forecast_df.is_empty():
        if group_col and group_col in forecast_df.columns:
            for (group_val,), f_df in forecast_df.partition_by(group_col, as_dict=True).items():
                prepared_forecast_df = _prepare_line_df(f_df)
                if prepared_forecast_df.is_empty():
                    continue
                series_name = str(group_val)
                trace_color = series_colors.get(series_name)
                has_ci = bool(
                    forecast_lower_col
                    and forecast_upper_col
                    and forecast_lower_col in prepared_forecast_df.columns
                    and forecast_upper_col in prepared_forecast_df.columns
                )
                if has_ci:
                    fig.add_trace(
                        go.Scatter(
                            x=prepared_forecast_df[x_col],
                            y=prepared_forecast_df[forecast_upper_col],
                            mode="lines",
                            line=dict(color=trace_color, width=0),
                            legendgroup=series_name,
                            showlegend=False,
                            hoverinfo="skip",
                        )
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=prepared_forecast_df[x_col],
                            y=prepared_forecast_df[forecast_lower_col],
                            mode="lines",
                            line=dict(color=trace_color, width=0),
                            fill="tonexty",
                            fillcolor=_rgba(
                                trace_color or get_colorway()[0],
                                get_confidence_band_alpha(),
                            ),
                            legendgroup=series_name,
                            showlegend=False,
                            hoverinfo="skip",
                        )
                    )
                _add_forecast_connector(series_name, trace_color, prepared_forecast_df)
                fig.add_trace(
                    go.Scatter(
                        x=prepared_forecast_df[x_col],
                        y=prepared_forecast_df[y_col],
                        mode=line_mode,
                        name=f"{series_name} (Forecast)",
                        line=dict(color=trace_color, width=2, dash="dash"),
                        legendgroup=series_name,
                        customdata=(
                            prepared_forecast_df.select(
                                [forecast_lower_col, forecast_upper_col]
                            ).to_numpy()
                            if has_ci
                            else None
                        ),
                        hovertemplate=_build_hovertemplate(include_ci=has_ci),
                    )
                )
        else:
            prepared_forecast_df = _prepare_line_df(forecast_df)
            has_ci = bool(
                forecast_lower_col
                and forecast_upper_col
                and forecast_lower_col in prepared_forecast_df.columns
                and forecast_upper_col in prepared_forecast_df.columns
            )
            trace_color = series_colors.get("Historical")
            if has_ci:
                fig.add_trace(
                    go.Scatter(
                        x=prepared_forecast_df[x_col],
                        y=prepared_forecast_df[forecast_upper_col],
                        mode="lines",
                        line=dict(color=trace_color, width=0),
                        legendgroup="Historical",
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=prepared_forecast_df[x_col],
                        y=prepared_forecast_df[forecast_lower_col],
                        mode="lines",
                        line=dict(color=trace_color, width=0),
                        fill="tonexty",
                        fillcolor=_rgba(trace_color, 0.18)
                        if trace_color
                        else "rgba(99, 110, 250, 0.18)",
                        legendgroup="Historical",
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
            _add_forecast_connector("Historical", trace_color, prepared_forecast_df)
            fig.add_trace(
                go.Scatter(
                    x=prepared_forecast_df[x_col],
                    y=prepared_forecast_df[y_col],
                    mode=line_mode,
                    name="Forecast",
                    line=dict(color=trace_color, width=2, dash="dash"),
                    legendgroup="Historical",
                    customdata=(
                        prepared_forecast_df.select(
                            [forecast_lower_col, forecast_upper_col]
                        ).to_numpy()
                        if has_ci
                        else None
                    ),
                    hovertemplate=_build_hovertemplate(include_ci=has_ci),
                )
            )

    fig.update_layout(title=title, hovermode="x unified", margin=dict(l=20, r=20, t=40, b=20))
    unified_hover_title = _build_unified_hover_title()
    if unified_hover_title:
        fig.update_xaxes(unifiedhovertitle_text=unified_hover_title)
    return apply_plotly_theme(fig)


def build_distribution_plot(
    df: pl.DataFrame,
    val_col: str,
    group_col: Optional[str] = None,
    title: str = "",
    plot_type: str = "histplot",
    orientation: str = "vertical",
    reference_lines: Optional[list[dict[str, Any]]] = None,
) -> go.Figure:
    """Build a distribution chart (histogram / density / violin / box).

    Args:
        df: Input data.
        val_col: Numeric column to summarise.
        group_col: When supplied, draws one overlaid trace per group.
        title: Chart title.
        plot_type: One of ``"histplot"``, ``"normalized_histplot"``,
            ``"violinplot"``, or ``"boxplot"``.
        orientation: ``"vertical"`` (default) or ``"horizontal"``.
        reference_lines: Optional list of ``{"label", "value"}`` dicts drawn
            as dashed reference lines (used to highlight selected countries
            against the global distribution).

    Returns:
        Themed ``go.Figure`` ready to render.
    """
    fig = go.Figure()
    is_normalized_hist = plot_type == "normalized_histplot"
    is_histplot = plot_type in {"histplot", "normalized_histplot"}
    is_vertical = orientation != "horizontal"

    if df.is_empty() or val_col not in df.columns:
        fig.add_annotation(text="No data available for distribution.", showarrow=False)
        fig.update_layout(title=title)
        return apply_plotly_theme(fig)

    def _add_distribution_trace(
        local_df: pl.DataFrame,
        trace_name: str,
        nbins: int,
        opacity: Optional[float] = None,
    ) -> None:
        """Append one trace whose kind matches the outer ``plot_type`` switch."""
        values = local_df[val_col]

        if plot_type == "violinplot":
            trace_kwargs: Dict[str, Any] = {
                "name": trace_name,
                "box_visible": True,
                "meanline_visible": True,
                "orientation": "v" if is_vertical else "h",
            }
            if is_vertical:
                trace_kwargs["y"] = values
            else:
                trace_kwargs["x"] = values
            fig.add_trace(go.Violin(**trace_kwargs))
            return

        if plot_type == "boxplot":
            trace_kwargs: Dict[str, Any] = {
                "name": trace_name,
                "orientation": "v" if is_vertical else "h",
            }
            if is_vertical:
                trace_kwargs["y"] = values
            else:
                trace_kwargs["x"] = values
            fig.add_trace(go.Box(**trace_kwargs))
            return

        trace_kwargs = {
            "name": trace_name,
            "histnorm": "probability density" if is_normalized_hist else None,
        }
        if opacity is not None:
            trace_kwargs["opacity"] = opacity
        if is_vertical:
            trace_kwargs["x"] = values
            trace_kwargs["nbinsx"] = nbins
        else:
            trace_kwargs["y"] = values
            trace_kwargs["nbinsy"] = nbins
        fig.add_trace(go.Histogram(**trace_kwargs))

    if group_col and group_col in df.columns:
        for (group_val,), group_df in df.partition_by(group_col, as_dict=True).items():
            _add_distribution_trace(
                group_df,
                trace_name=str(group_val),
                nbins=20,
                opacity=0.65 if is_histplot else None,
            )
        if is_histplot:
            fig.update_layout(barmode="overlay")
    else:
        _add_distribution_trace(df, trace_name="Distribution", nbins=30)

    if is_histplot:
        numeric_axis = "x" if is_vertical else "y"
        distribution_axis_title = "Density" if is_normalized_hist else "Count"
        xaxis_title = val_col if numeric_axis == "x" else distribution_axis_title
        yaxis_title = distribution_axis_title if numeric_axis == "x" else val_col
    else:
        numeric_axis = "y" if is_vertical else "x"
        category_axis_title = group_col if group_col and group_col in df.columns else ""
        xaxis_title = category_axis_title if numeric_axis == "y" else val_col
        yaxis_title = val_col if numeric_axis == "y" else category_axis_title

    fig.update_layout(
        title=title,
        hovermode=numeric_axis,
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
    )

    if reference_lines:
        line_palette = get_colorway()
        for idx, line_info in enumerate(reference_lines):
            raw_value = line_info.get("value")
            if raw_value is None:
                continue
            try:
                level = float(raw_value)
            except (TypeError, ValueError):
                continue
            label = str(line_info.get("label") or f"Series {idx + 1}")
            line_color = line_palette[idx % len(line_palette)]
            if numeric_axis == "x":
                fig.add_vline(
                    x=level,
                    line_width=1,
                    line_dash="dash",
                    line_color=line_color,
                    annotation_text=label,
                    annotation_position="top right",
                    annotation_font_size=10,
                )
            else:
                fig.add_hline(
                    y=level,
                    line_width=1,
                    line_dash="dash",
                    line_color=line_color,
                    annotation_text=label,
                    annotation_position="top right",
                    annotation_font_size=10,
                )

    return apply_plotly_theme(fig)


def build_map_plot(
    df: pl.DataFrame,
    iso_col: str,
    val_col: str,
    title: str = "",
    text_col: Optional[str] = None,
    hover_context: Optional[str] = None,
    value_label: str = "Value",
) -> go.Figure:
    """Build a choropleth world map keyed by ISO-3 country codes.

    Args:
        df: Source frame.
        iso_col: Column holding ISO-3 codes (upper-cased internally).
        val_col: Column holding the metric to colour by.
        title: Chart title.
        text_col: Optional column used for the hover label (defaults to ISO code).
        hover_context: Optional descriptive string injected into the hover.
        value_label: Legend / hover label for the value scale.

    Returns:
        Themed ``go.Figure`` ready to render.
    """
    fig = go.Figure()

    if df.is_empty():
        fig.add_annotation(text="No data available for map.", showarrow=False)
        fig.update_layout(title=title)
        return apply_plotly_theme(fig)

    locations = [str(code).upper() for code in df[iso_col].to_list()]
    z_values = df[val_col].to_list()
    hover_text = df[text_col].to_list() if text_col and text_col in df.columns else locations
    hovertemplate = render_markup_template(
        "map_hovertemplate",
        value_label=value_label,
    )
    if hover_context:
        hovertemplate = render_markup_template(
            "map_hovertemplate_with_context",
            hover_context=hover_context,
            value_label=value_label,
        )

    fig.add_trace(
        go.Choropleth(
            locations=locations,
            z=z_values,
            text=hover_text,
            hovertemplate=hovertemplate,
            locationmode="ISO-3",
            autocolorscale=False,
            colorscale=get_sequential_colorscale(),
            colorbar_title=value_label,
        )
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        geo=dict(
            showframe=False,
            showcoastlines=True,
            coastlinecolor=get_color("map_coastline"),
            projection_type="natural earth",
        ),
        margin=dict(l=0, r=0, t=50, b=0),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )

    return apply_plotly_theme(fig)
