"""Explore World Bank WITS trade flows and their evolution over time."""

from dataclasses import asdict
from pathlib import Path

from core.app_logging import log_page_render
from core.postgres_client import get_wits_flows, get_world_bank_country_regions
from core.theming import get_active_theme, get_color, get_colorway
from core.trade_charts import bilateral_history, partner_ranking
from core.trade_network import Frame, annual_metrics, build_frames, select_frame
import polars as pl
import streamlit as st

from pages.page_utils import get_selected_country_codes

TITLE = "Global Economic Network"
ASSETS = Path(__file__).resolve().parents[1] / "network"


@st.cache_resource
def network_component():
    """Register trusted, locally bundled assets once; inject data only at mount time."""
    return st.components.v2.component(
        "wits_network",
        html=(ASSETS / "network.html").read_text(encoding="utf-8"),
        css=(ASSETS / "network.css").read_text(encoding="utf-8"),
        js=(ASSETS / "dist/network.js").read_text(encoding="utf-8"),
    )


def _selection_changed(codes: dict[str, str]) -> None:
    event = st.session_state["trade_graph"].get("selection")
    if not isinstance(event, dict):
        return
    country = event.get("country")
    if isinstance(country, str) and country in codes:
        st.session_state["trade_country"] = country
    st.session_state["trade_year"] = event.get("year")
    st.session_state["trade_pair"] = (event.get("source"), event.get("target"))


def _clear_pair() -> None:
    st.session_state.pop("trade_pair", None)


def _render_graph(
    flows: pl.DataFrame,
    frames: list[Frame],
    exports: bool,
    communities: bool,
    names: dict[str, str],
    regions: dict[str, str],
) -> None:
    frame = select_frame(frames, st.session_state.get("trade_year"))
    pair = st.session_state.get("trade_pair")
    selected = next(
        (edge for edge in frame.links + frame.context if (edge.source, edge.target) == pair),
        frame.links[0],
    )
    theme = get_active_theme()["streamlit"]
    network_component()(
        key="trade_graph",
        data={
            "frames": [asdict(item) for item in frames],
            "year": frame.year,
            "selected": asdict(selected),
            "exports": exports,
            "communities": communities,
            "names": names,
            "regions": regions,
            "colors": get_colorway(),
            "theme": {
                "accent": theme["primaryColor"],
                "background": theme["backgroundColor"],
                "text": theme["textColor"],
                "muted": get_color("reference_line"),
                "highlight": get_color("selected_marker"),
            },
        },
        on_selection_change=lambda: _selection_changed(names),
    )
    st.caption(
        "Select a country to explore its partners or an arrow to compare both directions. "
        "Drag nodes to reposition them. Charts update when playback pauses."
    )
    ranking, history = st.columns(2)
    with ranking:
        label = "Export destinations" if exports else "Import origins"
        st.subheader(f"{label} · {frame.year}")
        st.plotly_chart(partner_ranking(frame, exports, selected, names), width="stretch")
    with history:
        st.subheader(f"{names[selected.source]} ↔ {names[selected.target]}")
        st.plotly_chart(bilateral_history(flows, selected, frame.year), width="stretch")


def render_page() -> None:
    log_page_render(TITLE)
    st.title(TITLE)
    st.caption(
        "Explore merchandise trade in current US dollars. Each arrow follows goods from exporter "
        "to destination. Source: [World Bank WITS](https://wits.worldbank.org/witsapiintro.aspx)."
    )
    flows = get_wits_flows()
    if flows.is_empty():
        st.info("Trade flows are unavailable. Check the WITS import in downloader_general.")
        return
    if not (ASSETS / "dist/network.js").is_file():
        st.info(
            "Build the D3 component with `pnpm install --frozen-lockfile` and `pnpm build` in `app/network`."
        )
        return

    lookup = get_world_bank_country_regions()
    codes = set(flows["exporter"].unique()) | set(flows["importer"].unique())
    names = {code: code for code in codes}
    regions = {code: "Unclassified" for code in codes}
    for code, name, region in lookup.iter_rows():
        if code in codes:
            names[code] = name or code
            regions[code] = region or "Unclassified"
    ordered = sorted(codes, key=names.__getitem__)
    preferred = [*get_selected_country_codes(), "DEU", ordered[0]]
    default = next(code for code in preferred if code in codes)
    country_col, direction_col, count_col, color_col = st.columns([1.5, 1, 1, 1.25])
    country = country_col.selectbox(
        "Country",
        ordered,
        format_func=lambda code: f"{names[code]} ({code})",
        index=ordered.index(default),
        key="trade_country",
        on_change=_clear_pair,
    )
    direction = direction_col.selectbox("Trade flow", ["Exports", "Imports"], on_change=_clear_pair)
    exports = direction == "Exports"
    limit = count_col.selectbox("Top partners", [5, 10, 15, 20], index=1)
    communities = (
        color_col.selectbox("Color by", ["Region", "Trade community"]) == "Trade community"
    )

    with st.spinner("Analyzing annual trade networks…"):
        metrics = annual_metrics(flows, communities)
        frames = build_frames(flows, metrics, country, exports, limit)
    if not frames:
        st.info("No observations for this country and direction. Try the opposite trade flow.")
        return
    _render_graph(flows, frames, exports, communities, names, regions)
    with st.expander("How to read this network"):
        st.markdown(
            """
            - **Trade data:** WITS `XPRT-TRD-VL` covers goods across all products. Imports are
              reconstructed from partners’ export reports. Reporting varies by year. Missing flows
              appear as gaps. Totals and shares cover matched economies only, excluding aggregates
              and unspecified destinations.
            - **Network:** larger partner circles indicate more total incoming and outgoing trade.
              Thicker arrows represent larger flows. Faint links show the largest flows among visible
              partners, keeping the stronger direction for each pair.
            - **Reach:** the percentage of other economies in that year’s network connected in the
              selected direction (NetworkX degree centrality). The top-five share measures concentration.
              Both metrics include partners outside the displayed set.
            - **Trade communities:** Louvain groups economies by the strength of their trade links.
              Each group is named for its largest trader. Membership can change annually.
            """
        )


if __name__ == "__main__":
    # On a cold direct visit Streamlit discovers pages/ before the first
    # st.navigation call. Use the same disclaimer and theme as sidebar visits.
    from core.dashboard import run_dashboard

    run_dashboard()
