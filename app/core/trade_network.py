"""Compute annual statistics before limiting the network sent to the browser."""

from dataclasses import dataclass

import networkx as nx
import polars as pl
import streamlit as st


@dataclass(frozen=True)
class Economy:
    code: str
    exports: float
    imports: float
    out_reach: float
    in_reach: float
    community: str


@dataclass(frozen=True)
class Flow:
    source: str
    target: str
    value: float


@dataclass(frozen=True)
class Frame:
    year: int
    nodes: list[Economy]
    links: list[Flow]
    context: list[Flow]
    partners: int
    reporters: int
    top_five_share: float


@st.cache_data(ttl=3600, max_entries=2, show_spinner=False)
def annual_metrics(flows: pl.DataFrame, communities: bool) -> dict[int, dict[str, Economy]]:
    """Analyze the full directed graph; optional Louvain groups use USD edge weights."""
    result = {}
    for panel in flows.partition_by("year"):
        graph = nx.DiGraph()
        graph.add_weighted_edges_from(panel.select("exporter", "importer", "value_usd").iter_rows())
        outgoing = nx.out_degree_centrality(graph)
        incoming = nx.in_degree_centrality(graph)
        groups = {}
        if communities:
            volumes = dict(graph.degree(weight="weight"))
            for members in nx.community.louvain_communities(graph, weight="weight", seed=42):
                # Name each community after its largest trading economy for this year.
                hub = max(members, key=lambda code: (volumes[code], code))
                groups.update(dict.fromkeys(members, hub))
        result[panel.item(0, "year")] = {
            code: Economy(
                code,
                graph.out_degree(code, weight="weight"),
                graph.in_degree(code, weight="weight"),
                outgoing[code],
                incoming[code],
                groups.get(code, ""),
            )
            for code in graph
        }
    return result


def _links(frame: pl.DataFrame) -> list[Flow]:
    return [Flow(*row) for row in frame.select("exporter", "importer", "value_usd").iter_rows()]


def build_frames(
    flows: pl.DataFrame,
    metrics: dict[int, dict[str, Economy]],
    country: str,
    exports: bool,
    limit: int,
) -> list[Frame]:
    """Keep the top partners and the largest distinct pairs between those partners."""
    focus, other = ("exporter", "importer") if exports else ("importer", "exporter")
    frames = []
    for panel in flows.partition_by("year"):
        direct = panel.filter(pl.col(focus) == country).sort(
            ["value_usd", other], descending=[True, False]
        )
        if direct.is_empty():
            continue
        year = panel.item(0, "year")
        economies = metrics[year]
        partners = direct[other].head(limit).to_list()
        # Draw at most one arrow per adjacent pair to avoid overlapping reverse arrows.
        context = (
            panel.filter(pl.col("exporter").is_in(partners) & pl.col("importer").is_in(partners))
            .sort(["value_usd", "exporter", "importer"], descending=[True, False, False])
            .with_columns(
                pl.min_horizontal("exporter", "importer").alias("a"),
                pl.max_horizontal("exporter", "importer").alias("b"),
            )
            .unique(["a", "b"], keep="first", maintain_order=True)
            .head(len(partners))
        )
        frames.append(
            Frame(
                year=year,
                nodes=[economies[code] for code in [country, *partners]],
                links=_links(direct.head(limit)),
                context=_links(context),
                partners=direct.height,
                reporters=sum(e.exports > 0 for e in economies.values()),
                top_five_share=direct.head(5).select(pl.sum("value_usd")).item()
                / direct.select(pl.sum("value_usd")).item(),
            )
        )
    return sorted(frames, key=lambda frame: frame.year)


def select_frame(frames: list[Frame], year: int | None) -> Frame:
    """Keep the chosen year where available, defaulting to the latest report."""
    return next((frame for frame in frames if frame.year == year), frames[-1])
