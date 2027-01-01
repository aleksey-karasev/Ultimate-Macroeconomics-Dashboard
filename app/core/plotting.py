"""World Bank indicator cards and the dashboard's public chart imports.

:class:`GraphBox` owns Streamlit state, data access, forecasts and descriptions.
Pages can continue to import the Plotly builders from this module.
"""

import base64
from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

import plotly.graph_objects as go
import plotly.io as pio
import polars as pl
import streamlit as st

from core.api_client import forecast_timeseries, interpret_plot_image
from core.assets import render_markup_template
from core.config import load_config
from core.indicator_charts import build_distribution_plot, build_line_plot, build_map_plot
from core.market_charts import build_candlestick_plot, build_correlation_heatmap
from core.postgres_client import (
    get_world_bank_country_mapping,
    get_world_bank_indicator,
    get_world_bank_indicator_name,
    get_world_bank_metadata,
)
from core.regional_charts import (
    build_nuts_choropleth,
    build_region_ranking_bar,
    build_region_trend_lines,
    build_us_state_choropleth,
)
from core.theming import apply_plotly_theme

__all__ = [
    "CONFIG",
    "CONFIG_PATH",
    "FORECASTER_BASE_URL",
    "GraphBox",
    "apply_plotly_theme",
    "build_candlestick_plot",
    "build_correlation_heatmap",
    "build_distribution_plot",
    "build_line_plot",
    "build_map_plot",
    "build_nuts_choropleth",
    "build_region_ranking_bar",
    "build_region_trend_lines",
    "build_us_state_choropleth",
]

CONFIG_PATH = Path("config.yaml")

CONFIG = load_config(CONFIG_PATH)
FORECASTER_BASE_URL = f"http://forecaster:{CONFIG.forecaster.port}"


class GraphBox:
    def __init__(
        self,
        item_config: Dict[str, Any],
        selected_countries: Optional[list[str]] = None,
    ):
        """Stateful renderer for a World Bank indicator card.

        Composes the left-side world map and the right-side
        (time-trend or distribution) chart, with optional log-transform,
        on-demand forecasting, year filter, metadata expander, and the
        two LLM-driven plot description toggles. Each instance is bound
        to a single indicator id; pages instantiate one per chart.

        Args:
            item_config: Indicator descriptor with at least ``id`` and
                ``name`` keys (typically loaded from the page's chart
                config block).
            selected_countries: ISO codes selected globally on the page;
                used as forecast inputs and as reference lines on the
                distribution plot.
        """
        self.config = item_config
        self.item_id = self.config["id"]
        self.name = self.config["name"]
        self.selected_countries = selected_countries or []
        resolved_name = get_world_bank_indicator_name(
            self.item_id,
            preferred_database_id="2",
        )
        if resolved_name:
            self.name = resolved_name

        self.key_prefix = f"world_bank_{self.item_id}"

    def _get_schema_mapping(self) -> Dict[str, str]:
        """Return the canonical ``{role: column_name}`` mapping used by the helpers."""
        return {
            "x": "year",
            "y": "value",
            "group": "economy",
        }

    def _fetch_data(self) -> pl.DataFrame:
        """Pull every year/economy row for this indicator from Postgres."""
        return get_world_bank_indicator(self.item_id, country_code="ALL")

    def _prepare_time_trend_df(self, historical_df: pl.DataFrame) -> pl.DataFrame:
        """Return the time-trend slice: rows with non-null y, optionally filtered to selected countries, sorted."""
        schema = self._get_schema_mapping()
        if historical_df.is_empty() or schema["y"] not in historical_df.columns:
            return pl.DataFrame()

        cleaned = historical_df.filter(pl.col(schema["y"]).is_not_null())
        if self.selected_countries:
            normalized = [str(c).upper() for c in self.selected_countries]
            cleaned = cleaned.filter(
                pl.col(schema["group"]).cast(pl.Utf8).str.to_uppercase().is_in(normalized)
            )

        return cleaned.sort([schema["x"], schema["group"]])

    def _build_forecast_input(
        self,
        historical_df: pl.DataFrame,
    ) -> tuple[list[str], list[float]]:
        """Convert a per-country historical slice into ``(dates, values)`` lists.

        Args:
            historical_df: Sub-frame for one country (already filtered).

        Returns:
            Tuple of ISO date strings and floats, suitable for the
            forecaster's JSON payload.
        """
        schema = self._get_schema_mapping()
        if historical_df.is_empty() or schema["x"] not in historical_df.columns:
            return [], []

        series_df = (
            historical_df.filter(pl.col(schema["y"]).is_not_null())
            .sort(schema["x"])
            .unique(subset=[schema["x"]], keep="last", maintain_order=True)
            .sort(schema["x"])
        )

        dates = [f"{int(year)}-01-01" for year in series_df[schema["x"]].to_list()]
        values = [float(v) for v in series_df[schema["y"]].to_list()]

        return dates, values

    def _format_forecast_response(
        self,
        points: list[dict[str, Any]],
        group_value: str,
    ) -> pl.DataFrame:
        """Reshape the forecaster's ``ds/yhat/...`` payload into the page's schema.

        Args:
            points: Raw rows from the forecast service.
            group_value: Country code (or ``"Forecast"`` when ungrouped) to
                stamp into the group column so the trace gets the right colour.

        Returns:
            Polars frame with columns ``year`` / ``value`` /
            ``value_lower`` / ``value_upper`` / ``economy``.
        """
        schema = self._get_schema_mapping()
        forecast_df = pl.DataFrame(points)

        return forecast_df.with_columns(
            pl.col("ds").str.strptime(pl.Datetime, strict=False).dt.year().alias(schema["x"]),
            pl.col("yhat").alias(schema["y"]),
            pl.col("yhat_lower").alias(f"{schema['y']}_lower"),
            pl.col("yhat_upper").alias(f"{schema['y']}_upper"),
            pl.lit(group_value).alias(schema["group"]),
        ).select(
            [
                schema["x"],
                schema["y"],
                f"{schema['y']}_lower",
                f"{schema['y']}_upper",
                schema["group"],
            ]
        )

    def _fetch_forecast(
        self,
        historical_df: pl.DataFrame,
        lookback: int,
        steps: int,
        alpha: float,
        model_type: str,
        model_params: Optional[dict[str, Any]] = None,
    ) -> pl.DataFrame:
        """Call the forecaster service for each country in scope, concatenated.

        Args:
            historical_df: Time-trend frame (one row per year × economy).
            lookback: Number of historical points the model is allowed to use.
            steps: Forecast horizon.
            alpha: Confidence-interval alpha (e.g. 0.05 -> 95% CI).
            model_type: One of the model ids from the forecaster's
                ``Literal``. See :func:`core.api_client.forecast_timeseries`.
            model_params: Model-specific hyperparameters (forwarded to the
                forecaster service; unknown keys are ignored downstream).

        Returns:
            Concatenated forecast frame across countries, or an empty
            frame when the inputs are too short or the service errors.
            Side-effect: writes Streamlit warnings/info messages.
        """
        schema = self._get_schema_mapping()
        if historical_df.is_empty():
            return pl.DataFrame()

        group_values: list[str] = []
        if schema["group"] in historical_df.columns:
            group_values = [
                str(value)
                for value in historical_df[schema["group"]]
                .drop_nulls()
                .unique(maintain_order=True)
                .to_list()
            ]

        if group_values and len(group_values) > 20:
            st.warning(
                "Forecasting is limited to 20 series at a time. Narrow the country selection and rerun the model."
            )
            return pl.DataFrame()

        series_frames: list[pl.DataFrame] = []
        insufficient_series: list[str] = []

        if group_values:
            grouped_series = historical_df.partition_by(schema["group"], as_dict=True)
            for (group_value,), group_df in grouped_series.items():
                dates, values = self._build_forecast_input(group_df)
                if len(values) < 6:
                    insufficient_series.append(str(group_value))
                    continue

                try:
                    response = forecast_timeseries(
                        base_url=FORECASTER_BASE_URL,
                        dates=dates,
                        values=values,
                        n_prev=lookback,
                        n_predict=steps,
                        alpha=alpha,
                        model_type=model_type,
                        model_params=model_params or {},
                    )
                except Exception as exc:
                    st.warning(f"Forecast service is unavailable: {exc}")
                    return pl.DataFrame()

                points = response.get("forecast", [])
                if points:
                    series_frames.append(self._format_forecast_response(points, str(group_value)))
        else:
            dates, values = self._build_forecast_input(historical_df)
            if len(values) < 6:
                st.warning("Not enough historical points to run forecasting.")
                return pl.DataFrame()

            try:
                response = forecast_timeseries(
                    base_url=FORECASTER_BASE_URL,
                    dates=dates,
                    values=values,
                    n_prev=lookback,
                    n_predict=steps,
                    alpha=alpha,
                    model_type=model_type,
                    model_params=model_params or {},
                )
            except Exception as exc:
                st.warning(f"Forecast service is unavailable: {exc}")
                return pl.DataFrame()

            points = response.get("forecast", [])
            if points:
                series_frames.append(self._format_forecast_response(points, "Forecast"))

        if insufficient_series:
            st.info(
                "Skipped series with fewer than 6 historical points: "
                + ", ".join(insufficient_series)
            )

        if not series_frames:
            return pl.DataFrame()

        return pl.concat(series_frames, how="vertical_relaxed")

    def _get_metadata(self) -> dict[str, Any]:
        """Return the first metadata row for this indicator (or empty dict)."""
        meta_df = get_world_bank_metadata(self.item_id)
        if meta_df.is_empty():
            return {}
        return meta_df.to_dicts()[0]

    def _build_hover_context(self, metadata: dict[str, Any]) -> str:
        """Build the indicator-name (and units, when present) hover banner."""
        indicator_name = self.name
        units = str(metadata.get("units") or "").strip()
        if units:
            return render_markup_template(
                "indicator_hover_context_with_units",
                indicator_name=indicator_name,
                units=units,
            )
        return render_markup_template(
            "indicator_hover_context",
            indicator_name=indicator_name,
        )

    def _apply_log_to_columns(
        self,
        df: pl.DataFrame,
        value_columns: list[str],
    ) -> tuple[pl.DataFrame, int]:
        """Replace each value column with its natural log; drop non-positive rows.

        Args:
            df: Input frame.
            value_columns: Columns to log-transform; missing columns are ignored.

        Returns:
            Tuple of ``(transformed_df, dropped_row_count)``. ``dropped_row_count``
            is surfaced to the user as a caption.
        """
        valid_columns = [col for col in value_columns if col in df.columns]
        if df.is_empty() or not valid_columns:
            return df, 0

        positive_mask = pl.all_horizontal(
            [
                pl.col(col).is_not_null() & (pl.col(col).cast(pl.Float64) > 0)
                for col in valid_columns
            ]
        )
        filtered_df = df.filter(positive_mask)
        dropped_rows = df.height - filtered_df.height

        transformed_df = filtered_df.with_columns(
            [pl.col(col).cast(pl.Float64).log().alias(col) for col in valid_columns]
        )
        return transformed_df, dropped_rows

    def _render_metadata_markdown(self, metadata: dict[str, Any]) -> None:
        """Stream the indicator metadata into the page as titled markdown sections."""
        if not metadata:
            st.info("No metadata found for this identifier.")
            return

        ordered_fields = [
            "indicator_name",
            "units",
            "source",
            "development_relevance",
            "limitations_and_exceptions",
            "Statisticalconceptandmethodology",
        ]

        def _format_label(field: str) -> str:
            """Humanise a metadata key for display (special-case the WB camel-case one)."""
            if field == "Statisticalconceptandmethodology":
                return "Statistical concept and methodology"
            return field.replace("_", " ").strip().title()

        st.markdown("## Metadata Overview")
        st.markdown("---")
        for field in ordered_fields:
            value = metadata.get(field)
            if value is None:
                continue
            text_value = str(value).strip()
            if not text_value:
                continue
            st.markdown(f"### {_format_label(field)}")
            st.markdown(text_value)
            st.markdown("")

        extra_keys = [
            key
            for key in metadata.keys()
            if key not in ordered_fields and str(metadata.get(key, "")).strip()
        ]
        for key in extra_keys:
            st.markdown(f"### {_format_label(key)}")
            st.markdown(str(metadata[key]).strip())
            st.markdown("")

    def _right_plot_signature(self, figure: go.Figure) -> str:
        """Hash the figure's JSON so plot-description caching survives reruns."""
        try:
            raw_json = figure.to_plotly_json()
            serialized = json.dumps(raw_json, sort_keys=True, default=str)
        except Exception:
            serialized = f"{self.key_prefix}:{datetime.now().isoformat()}"
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def _get_plot_description(
        self,
        figure: go.Figure,
        mode: str,
        chart_context: str,
    ) -> str:
        """Render the figure to PNG and ask the agent's vision endpoint to describe it.

        Results are cached per ``(mode, figure_hash)`` in ``st.session_state``
        so toggling the description checkbox on/off does not re-call the LLM.

        Args:
            figure: The figure to describe (right-side chart).
            mode: ``"no_hallucinations"`` for a strict factual reading or
                ``"creative"`` for an interpretive narrative.
            chart_context: Free-text context appended to the prompt
                (indicator name, year, chart type).

        Returns:
            The model's description (or a placeholder string when empty).
        """
        fig_signature = self._right_plot_signature(figure)
        cache_key = f"{self.key_prefix}_plot_description_cache"
        mode_cache_key = f"{mode}:{fig_signature}"

        cached = st.session_state.get(cache_key, {})
        if isinstance(cached, dict) and mode_cache_key in cached:
            return str(cached[mode_cache_key])

        image_bytes = pio.to_image(figure, format="png")
        image_base64 = base64.b64encode(image_bytes).decode("ascii")
        response = interpret_plot_image(
            image_base64=image_base64,
            mode=mode,
            chart_context=chart_context,
        )
        description = str(response.get("description", "")).strip()
        if not description:
            description = "No interpretation returned."

        if not isinstance(cached, dict):
            cached = {}
        cached[mode_cache_key] = description
        st.session_state[cache_key] = cached
        return description

    def _render_model_param_inputs(self, selected_model: str) -> dict[str, Any]:
        """Render the hyperparameter widgets for ``selected_model`` and collect them.

        Each model exposes a small, opinionated set of knobs (e.g. ``(p, d, q)``
        for ARIMA, ``(P, D, Q, s)`` plus the non-seasonal triple for SARIMA,
        ``window`` for the moving-average baseline, lag/tree settings for
        XGBoost). The returned dict is forwarded verbatim to the forecaster
        service as ``model_params``; models that don't expect a given key just
        ignore it.
        """
        params: dict[str, Any] = {}
        if selected_model == "arima":
            params["p"] = int(
                st.number_input("AR order (p)", 0, 10, 1, key=f"{self.key_prefix}_arima_p")
            )
            params["d"] = int(
                st.number_input("Diff order (d)", 0, 3, 1, key=f"{self.key_prefix}_arima_d")
            )
            params["q"] = int(
                st.number_input("MA order (q)", 0, 10, 1, key=f"{self.key_prefix}_arima_q")
            )
        elif selected_model == "sarima":
            params["p"] = int(
                st.number_input("AR order (p)", 0, 10, 1, key=f"{self.key_prefix}_sarima_p")
            )
            params["d"] = int(
                st.number_input("Diff order (d)", 0, 3, 1, key=f"{self.key_prefix}_sarima_d")
            )
            params["q"] = int(
                st.number_input("MA order (q)", 0, 10, 1, key=f"{self.key_prefix}_sarima_q")
            )
            params["P"] = int(
                st.number_input("Seasonal AR (P)", 0, 5, 0, key=f"{self.key_prefix}_sarima_P")
            )
            params["D"] = int(
                st.number_input("Seasonal diff (D)", 0, 2, 0, key=f"{self.key_prefix}_sarima_D")
            )
            params["Q"] = int(
                st.number_input("Seasonal MA (Q)", 0, 5, 0, key=f"{self.key_prefix}_sarima_Q")
            )
            params["s"] = int(
                st.number_input(
                    "Seasonal period (s)", 1, 365, 12, key=f"{self.key_prefix}_sarima_s"
                )
            )
        elif selected_model == "moving_average":
            params["window"] = int(
                st.number_input("Window", 1, 100, 5, key=f"{self.key_prefix}_ma_window")
            )
        elif selected_model == "xgboost":
            params["lags"] = int(
                st.number_input("Lags", 1, 60, 5, key=f"{self.key_prefix}_xgb_lags")
            )
            params["n_estimators"] = int(
                st.number_input(
                    "Estimators", 50, 1000, 200, step=50, key=f"{self.key_prefix}_xgb_n_estimators"
                )
            )
            params["max_depth"] = int(
                st.number_input("Max depth", 1, 12, 3, key=f"{self.key_prefix}_xgb_max_depth")
            )
            params["learning_rate"] = float(
                st.number_input(
                    "Learning rate",
                    min_value=0.005,
                    max_value=0.5,
                    value=0.05,
                    step=0.005,
                    format="%.3f",
                    key=f"{self.key_prefix}_xgb_lr",
                )
            )
        return params

    def _render_header_and_settings(
        self,
        defaults: dict[str, Any],
    ) -> dict[str, Any]:
        """Render the title bar and settings popover; return the chosen settings.

        Mutates nothing on ``self``; the returned dict carries every choice
        the rest of ``render_streamlit_ui`` needs (right_plot, forecast
        params, distribution params, run-button click, marker toggle).
        """
        settings: dict[str, Any] = dict(defaults)

        col_title, col_settings = st.columns([0.85, 0.15])
        with col_title:
            st.markdown(f"**{self.name}**")

        with col_settings:
            with st.popover("⚙️"):
                st.markdown("**Layout**")
                settings["right_plot"] = st.selectbox(
                    "Right-side chart",
                    ["time trend", "distribution"],
                    index=0,
                    key=f"{self.key_prefix}_right_plot",
                )

                if settings["right_plot"] == "time trend":
                    settings["show_markers"] = st.toggle(
                        "Highlight points",
                        value=False,
                        key=f"{self.key_prefix}_show_markers",
                        help=(
                            "Adds a circle marker on every historical and forecast point. "
                            "Off by default."
                        ),
                    )
                else:
                    settings["show_markers"] = False

                st.divider()
                if settings["right_plot"] == "time trend":
                    st.markdown("**Time Series Forecasting**")
                    settings["selected_model"] = st.selectbox(
                        "Model",
                        [
                            "prophet",
                            "auto_arima",
                            "arima",
                            "sarima",
                            "moving_average",
                            "xgboost",
                            "chronos",
                        ],
                        index=0,
                        key=f"{self.key_prefix}_model",
                        help=(
                            "auto_arima tunes (p, d, q) automatically; arima/sarima take "
                            "the orders from the inputs below."
                        ),
                    )
                    with st.form(
                        key=f"{self.key_prefix}_forecast_form",
                        border=False,
                    ):
                        settings["model_params"] = self._render_model_param_inputs(
                            settings["selected_model"],
                        )
                        settings["alpha_value"] = st.slider(
                            "Alpha",
                            min_value=0.01,
                            max_value=0.2,
                            value=0.05,
                            step=0.01,
                            key=f"{self.key_prefix}_alpha",
                        )
                        settings["points_to_use"] = st.number_input(
                            "Points to use",
                            min_value=6,
                            max_value=500,
                            value=50,
                            key=f"{self.key_prefix}_lookback",
                        )
                        settings["points_to_predict"] = st.number_input(
                            "Points to predict",
                            min_value=1,
                            max_value=int(settings["points_to_use"]),
                            value=min(10, int(settings["points_to_use"])),
                            key=f"{self.key_prefix}_predict",
                        )
                        settings["run_model_clicked"] = st.form_submit_button(
                            "Run model",
                            type="primary",
                            width="stretch",
                        )
                else:
                    st.markdown("**Distribution**")
                    settings["distribution_type"] = st.selectbox(
                        "Distribution plot type",
                        [
                            "histplot",
                            "normalized_histplot",
                            "violinplot",
                            "boxplot",
                        ],
                        index=0,
                        key=f"{self.key_prefix}_distribution_type",
                    )
                    settings["distribution_orientation"] = st.selectbox(
                        "Distribution orientation",
                        ["vertical", "horizontal"],
                        index=0,
                        key=f"{self.key_prefix}_distribution_orientation",
                    )

        return settings

    def _render_dropped_log_notes(
        self,
        right_plot: str,
        dropped_map_points: int,
        dropped_time_trend_points: int,
        dropped_forecast_points: int,
        dropped_distribution_points: int,
        dropped_reference_points: int,
    ) -> None:
        """Emit a single caption summarising every row dropped by the log transform."""
        notes: list[str] = []
        if dropped_map_points:
            notes.append(f"map: {dropped_map_points}")
        if right_plot == "time trend":
            if dropped_time_trend_points:
                notes.append(f"time trend: {dropped_time_trend_points}")
            if dropped_forecast_points:
                notes.append(f"forecast: {dropped_forecast_points}")
        else:
            if dropped_distribution_points:
                notes.append(f"distribution: {dropped_distribution_points}")
            if dropped_reference_points:
                notes.append(f"distribution reference lines: {dropped_reference_points}")

        if notes:
            st.caption("ln transform skipped non-positive values in " + ", ".join(notes) + ".")

    @st.fragment
    def render_streamlit_ui(self):
        """Render the full indicator card and re-execute as a Streamlit fragment.

        This is the only public entry-point. Pages call it inside a column
        layout; everything (fetching, forecasting, log-transform, plotting,
        plot description, metadata expander) happens inside one fragment
        so toggling a control re-renders this card only.
        """
        schema = self._get_schema_mapping()
        use_log_key = f"{self.key_prefix}_use_log_transform"
        use_log = bool(st.session_state.get(use_log_key, False))

        with st.container(border=True):
            settings = self._render_header_and_settings(
                defaults={
                    "right_plot": "time trend",
                    "distribution_type": "histplot",
                    "distribution_orientation": "vertical",
                    "selected_model": "prophet",
                    "alpha_value": 0.05,
                    "points_to_use": 50,
                    "points_to_predict": 10,
                    "run_model_clicked": False,
                    "show_markers": False,
                    "model_params": {},
                },
            )
            right_plot = settings["right_plot"]
            distribution_type = settings["distribution_type"]
            distribution_orientation = settings["distribution_orientation"]
            selected_model = settings["selected_model"]
            alpha_value = settings["alpha_value"]
            points_to_use = settings["points_to_use"]
            points_to_predict = settings["points_to_predict"]
            run_model_clicked = settings["run_model_clicked"]
            show_markers = bool(settings.get("show_markers", False))
            model_params: dict[str, Any] = dict(settings.get("model_params") or {})

            df_hist_raw = self._fetch_data()
            if df_hist_raw.is_empty():
                st.warning(f"No data available for {self.name}.")
                return

            df_hist_non_null = df_hist_raw.filter(pl.col(schema["y"]).is_not_null())
            with_year = df_hist_non_null.with_columns(
                pl.col(schema["x"]).cast(pl.Int64).alias("__year")
            )

            available_years = with_year["__year"].drop_nulls().unique().sort().to_list()
            year_key = f"{self.key_prefix}_selected_year"
            if available_years:
                min_year = int(available_years[0])
                max_year = int(available_years[-1])
                default_year = datetime.now().year - 1
                if default_year < min_year:
                    default_year = min_year
                if default_year > max_year:
                    default_year = max_year

                if year_key not in st.session_state:
                    st.session_state[year_key] = default_year

                selected_year = int(st.session_state.get(year_key, default_year))
                if selected_year < min_year:
                    selected_year = min_year
                    st.session_state[year_key] = selected_year
                if selected_year > max_year:
                    selected_year = max_year
                    st.session_state[year_key] = selected_year

                df_year = with_year.filter(pl.col("__year") == selected_year).drop("__year")
            else:
                selected_year = datetime.now().year - 1
                min_year = selected_year
                max_year = selected_year
                df_year = pl.DataFrame()

            df_time_trend = self._prepare_time_trend_df(df_hist_raw)

            df_forecast = None
            forecast_data_key = f"{self.key_prefix}_forecast_df"
            forecast_params_key = f"{self.key_prefix}_forecast_params"
            if right_plot == "time trend":
                current_forecast_params = {
                    "model": selected_model,
                    "alpha": float(alpha_value),
                    "points_to_use": int(points_to_use),
                    "points_to_predict": int(points_to_predict),
                    "countries": tuple(sorted(str(c) for c in self.selected_countries)),
                    "model_params": tuple(sorted(model_params.items())),
                }
                previous_params = st.session_state.get(forecast_params_key)
                if previous_params != current_forecast_params and not run_model_clicked:
                    st.session_state.pop(forecast_data_key, None)

                if run_model_clicked:
                    with st.spinner("Generating forecast..."):
                        fresh_forecast = self._fetch_forecast(
                            df_time_trend,
                            int(points_to_use),
                            int(points_to_predict),
                            float(alpha_value),
                            selected_model,
                            model_params=model_params,
                        )
                    st.session_state[forecast_params_key] = current_forecast_params
                    st.session_state[forecast_data_key] = (
                        fresh_forecast.to_dicts()
                        if fresh_forecast is not None and not fresh_forecast.is_empty()
                        else []
                    )

                stored_forecast = st.session_state.get(forecast_data_key, [])
                if stored_forecast:
                    df_forecast = pl.DataFrame(stored_forecast)

            plotted_time_trend_df = df_time_trend
            plotted_forecast_df = df_forecast
            dropped_time_trend_points = 0
            dropped_forecast_points = 0
            if use_log:
                plotted_time_trend_df, dropped_time_trend_points = self._apply_log_to_columns(
                    df_time_trend, [schema["y"]]
                )

                if df_forecast is not None and not df_forecast.is_empty():
                    plotted_forecast_df, dropped_forecast_points = self._apply_log_to_columns(
                        df_forecast,
                        [
                            schema["y"],
                            f"{schema['y']}_lower",
                            f"{schema['y']}_upper",
                        ],
                    )

            map_title = "Map"
            metadata_for_hover = self._get_metadata()
            hover_context = self._build_hover_context(metadata_for_hover)
            map_value_label = "Value"
            dropped_map_points = 0
            country_lookup = get_world_bank_country_mapping()
            map_df = (
                df_year.filter(
                    pl.col(schema["group"]).cast(pl.Utf8).str.to_uppercase().str.len_chars() == 3
                )
                .group_by(schema["group"])
                .agg(pl.col(schema["y"]).last().alias(schema["y"]))
            )
            if not country_lookup.is_empty() and {"id", "value"}.issubset(
                set(country_lookup.columns)
            ):
                map_df = map_df.join(
                    country_lookup.rename({"id": schema["group"], "value": "country_name"}),
                    on=schema["group"],
                    how="left",
                ).with_columns(
                    pl.coalesce([pl.col("country_name"), pl.col(schema["group"])]).alias(
                        "country_name"
                    )
                )
            if use_log:
                map_df, dropped_map_points = self._apply_log_to_columns(map_df, [schema["y"]])
                map_title = "Map (ln)"
                map_value_label = "ln(Value)"

            map_fig = build_map_plot(
                map_df,
                iso_col=schema["group"],
                val_col=schema["y"],
                title=map_title,
                text_col="country_name",
                hover_context=hover_context,
                value_label=map_value_label,
            )

            dropped_distribution_points = 0
            dropped_reference_points = 0

            if right_plot == "time trend":
                right_fig = build_line_plot(
                    plotted_time_trend_df,
                    x_col=schema["x"],
                    y_col=schema["y"],
                    group_col=schema["group"],
                    title=("Time trend (ln)" if use_log else "Time trend"),
                    forecast_df=plotted_forecast_df,
                    forecast_lower_col=f"{schema['y']}_lower",
                    forecast_upper_col=f"{schema['y']}_upper",
                    hover_context=hover_context,
                    show_markers=show_markers,
                )
            else:
                distribution_df = df_year
                if use_log:
                    distribution_df, dropped_distribution_points = self._apply_log_to_columns(
                        df_year, [schema["y"]]
                    )

                distribution_reference_lines = None
                if not df_year.is_empty():
                    selected_country_codes = [
                        str(country).upper() for country in self.selected_countries
                    ]
                    if selected_country_codes:
                        selected_levels_df = (
                            df_year.filter(
                                pl.col(schema["group"])
                                .cast(pl.Utf8)
                                .str.to_uppercase()
                                .is_in(selected_country_codes)
                            )
                            .group_by(schema["group"])
                            .agg(pl.col(schema["y"]).last().alias(schema["y"]))
                        )

                        country_lookup = get_world_bank_country_mapping()
                        if (
                            not selected_levels_df.is_empty()
                            and not country_lookup.is_empty()
                            and {"id", "value"}.issubset(set(country_lookup.columns))
                        ):
                            selected_levels_df = selected_levels_df.join(
                                country_lookup.rename(
                                    {"id": schema["group"], "value": "country_name"}
                                ),
                                on=schema["group"],
                                how="left",
                            )

                        if not selected_levels_df.is_empty():
                            if use_log:
                                selected_levels_df, dropped_reference_points = (
                                    self._apply_log_to_columns(selected_levels_df, [schema["y"]])
                                )

                            selected_levels_df = selected_levels_df.with_columns(
                                pl.coalesce(
                                    [
                                        pl.col("country_name")
                                        if "country_name" in selected_levels_df.columns
                                        else pl.lit(None),
                                        pl.col(schema["group"]).cast(pl.Utf8),
                                    ]
                                ).alias("country_label")
                            )
                            distribution_reference_lines = [
                                {
                                    "label": str(row.get("country_label", "")),
                                    "value": row.get(schema["y"]),
                                }
                                for row in selected_levels_df.to_dicts()
                                if row.get(schema["y"]) is not None
                            ]

                right_fig = build_distribution_plot(
                    distribution_df,
                    val_col=schema["y"],
                    group_col=None,
                    title=("Distribution (ln)" if use_log else "Distribution"),
                    plot_type=distribution_type,
                    orientation=distribution_orientation,
                    reference_lines=distribution_reference_lines,
                )

            left_col, right_col = st.columns([1, 1])
            with left_col:
                st.plotly_chart(
                    map_fig,
                    width="stretch",
                    key=f"{self.key_prefix}_left_map_chart",
                )
                st.toggle(
                    "Apply log transformation",
                    value=use_log,
                    key=use_log_key,
                    help=(
                        "Applies natural logarithm (ln) to map values and to the "
                        "selected right-side chart. Non-positive values are skipped."
                    ),
                )
            with right_col:
                st.plotly_chart(
                    right_fig,
                    width="stretch",
                    key=f"{self.key_prefix}_right_selected_chart",
                )

                strict_desc_toggle = st.toggle(
                    "Plot description",
                    value=False,
                    key=f"{self.key_prefix}_strict_plot_description",
                    help=(
                        "Describes only visible line behavior over time without causal explanations."
                    ),
                )
                creative_desc_toggle = st.toggle(
                    "Creative plot description",
                    value=False,
                    key=f"{self.key_prefix}_creative_plot_description",
                    help=(
                        "Describes patterns and also suggests plausible reasons behind the changes."
                    ),
                )

                context_label = (
                    f"{self.name} | right chart: distribution | year: {selected_year} | type: {distribution_type} | orientation: {distribution_orientation}"
                    if right_plot == "distribution"
                    else f"{self.name} | right chart: time trend | full history"
                )

                if strict_desc_toggle:
                    st.markdown("**No-hallucinations description**")
                    with st.spinner("Generating strict plot description..."):
                        try:
                            strict_text = self._get_plot_description(
                                figure=right_fig,
                                mode="no_hallucinations",
                                chart_context=context_label,
                            )
                            st.write(strict_text)
                        except Exception as exc:
                            st.error(f"Plot description failed: {exc}")

                if creative_desc_toggle:
                    st.markdown("**Creative description**")
                    with st.spinner("Generating creative plot description..."):
                        try:
                            creative_text = self._get_plot_description(
                                figure=right_fig,
                                mode="creative",
                                chart_context=context_label,
                            )
                            st.write(creative_text)
                        except Exception as exc:
                            st.error(f"Creative plot description failed: {exc}")

            if use_log:
                self._render_dropped_log_notes(
                    right_plot=right_plot,
                    dropped_map_points=dropped_map_points,
                    dropped_time_trend_points=dropped_time_trend_points,
                    dropped_forecast_points=dropped_forecast_points,
                    dropped_distribution_points=dropped_distribution_points,
                    dropped_reference_points=dropped_reference_points,
                )

            if available_years:
                st.slider(
                    "Year filter",
                    min_value=min_year,
                    max_value=max_year,
                    key=year_key,
                    help="Default is current year minus one. Applies to the map and distribution chart only.",
                )
            else:
                st.info("No year data available for this indicator.")

            show_meta = st.toggle("ℹ️ Metadata", key=f"{self.key_prefix}_toggle_meta")

            if show_meta:
                with st.expander("Database Details", expanded=True):
                    metadata = metadata_for_hover
                    self._render_metadata_markdown(metadata)
