"""Shared rendering helpers used by every indicator-style dashboard page.

A page that displays a set of World Bank indicators only needs to call
:func:`render_page_from_config` with its title and the list of section
keys it wants from ``_configs/world_bank_download_config.json``. This
module handles loading the config, rendering the country multi-select,
and instantiating one :class:`core.plotting.GraphBox` per indicator.
"""

import json
import logging
from pathlib import Path
from typing import Any, Callable

from core.app_logging import log_page_render
from core.page_helpers import country_names_by_iso
from core.plotting import GraphBox
from core.postgres_client import get_world_bank_country_codes
import polars as pl
import streamlit as st

logger = logging.getLogger(__name__)

INDICATOR_CONFIG = Path("_configs/world_bank_download_config.json")
DEFAULT_COUNTRY_CODES = ("USA", "CHN", "DEU")
MAX_COUNTRY_SELECTION = 10
SHARED_COUNTRIES_STATE_KEY = "wb_selected_countries"


def get_shared_selected_countries() -> list[str]:
    """Return the shared multiselect values in the user's original order."""
    return list(st.session_state.get(SHARED_COUNTRIES_STATE_KEY, []) or [])


def get_selected_country_codes() -> list[str]:
    """Normalize nonblank codes while preserving the selection order for charts."""
    return [
        str(code).strip().upper() for code in get_shared_selected_countries() if str(code).strip()
    ]


def select_year_slice(
    data: pl.DataFrame,
    label: str,
    *,
    key: str,
    missing_years: str,
    no_observations: str,
) -> tuple[int, pl.DataFrame] | None:
    """Render a year slider for an overview chart, defaulting to the latest year."""
    years = data.get_column("year").unique().sort().to_list()
    if not years:
        st.info(missing_years)
        st.divider()
        return None

    year = st.select_slider(label, options=years, value=years[-1], key=key)
    snapshot = data.filter(pl.col("year") == int(year))
    if snapshot.is_empty():
        st.info(no_observations)
        st.divider()
        return None
    return year, snapshot


@st.cache_data(show_spinner=False)
def load_dashboard_config() -> dict[str, list[dict[str, Any]]]:
    """Load and cache the WB indicator config; return an empty dict on failure."""
    try:
        loaded = json.loads(INDICATOR_CONFIG.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not load %s: %s", INDICATOR_CONFIG, exc)
        return {}

    return loaded if isinstance(loaded, dict) else {}


def _collect_items(
    config_data: dict[str, list[dict[str, Any]]], section_keys: list[str]
) -> list[dict[str, Any]]:
    """Collect indicators with IDs and names in the page's section order."""
    return [
        item
        for section in section_keys
        for item in config_data.get(section, [])
        if "id" in item and "name" in item
    ]


def _resolve_default_countries(available_countries: list[str]) -> list[str]:
    """Keep default order and use the exact casing present in the database."""
    available = {code.strip().upper(): code.strip() for code in available_countries}
    return [available[code] for code in DEFAULT_COUNTRY_CODES if code in available]


def render_country_selector(page_title: str) -> list[str]:
    """Render the country multiselect shared across every World Bank page.

    All pages persist the selection under the single session-state key
    :data:`SHARED_COUNTRIES_STATE_KEY`, so switching between Dashboard pages
    keeps the same countries selected. Labels are pretty-printed
    (``"Germany (DEU)"``) when the country lookup table is available.

    Args:
        page_title: Retained for callers that pass it. All pages use the same key.

    Returns:
        List of selected ISO codes (capped at
        :data:`MAX_COUNTRY_SELECTION`).
    """
    del page_title  # the selection is shared across pages — no per-page key
    country_options = get_world_bank_country_codes()
    label_by_iso = {iso: f"{name} ({iso})" for iso, name in country_names_by_iso().items()}

    sorted_options = sorted(country_options)
    default_countries = _resolve_default_countries(country_options)

    selected_countries = st.multiselect(
        "Countries for time trends",
        options=sorted_options,
        default=st.session_state.get(SHARED_COUNTRIES_STATE_KEY, default_countries),
        max_selections=MAX_COUNTRY_SELECTION,
        format_func=lambda iso: label_by_iso.get(str(iso).upper(), str(iso).upper()),
        help=(
            "Shared across all Dashboard pages. Applies to time trends and to "
            "reference lines in distribution plots; distribution shape still "
            "uses global data."
        ),
        key=SHARED_COUNTRIES_STATE_KEY,
    )

    return selected_countries[:MAX_COUNTRY_SELECTION]


def render_page_from_config(
    page_title: str,
    section_keys: list[str],
    caption: str | None = None,
    before_graphs_renderer: Callable[[], None] | None = None,
    after_graphs_renderer: Callable[[], None] | None = None,
) -> None:
    """Render a standard indicator-style page end-to-end.

    Steps: log the render, write the title and optional caption, pull
    the relevant indicators from the config, render the country selector,
    optionally call ``before_graphs_renderer``, render one ``GraphBox``
    per indicator, and optionally call ``after_graphs_renderer``.

    Args:
        page_title: Heading and page name for the render log.
        section_keys: Section names to pull indicators from.
        caption: Optional one-line description shown under the title.
        before_graphs_renderer: Optional callback rendered after the
            country selector and before the indicator cards.
        after_graphs_renderer: Optional callback rendered after the
            indicator cards.
    """
    log_page_render(page_title)
    st.title(page_title)
    if caption:
        st.caption(caption)

    items = _collect_items(load_dashboard_config(), section_keys)

    if not items:
        st.warning("No indicators found for this page in config.json")
        return

    selected_countries = render_country_selector(page_title)

    if before_graphs_renderer:
        before_graphs_renderer()

    for item in items:
        GraphBox(
            item_config=item,
            selected_countries=selected_countries,
        ).render_streamlit_ui()

    if after_graphs_renderer:
        after_graphs_renderer()
