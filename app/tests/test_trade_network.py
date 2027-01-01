"""Annual network metrics, filtered playback and the linked Plotly figures."""

from core.theming import get_color, get_colorway, register_plotly_template
from core.trade_charts import bilateral_history, partner_ranking
from core.trade_network import Flow, annual_metrics, build_frames, select_frame
import polars as pl
import pytest


@pytest.fixture
def flows() -> pl.DataFrame:
    register_plotly_template()
    return pl.DataFrame(
        [
            (2023, "DEU", "FRA", 40.0),
            (2023, "DEU", "USA", 30.0),
            (2023, "DEU", "BRA", 10.0),
            (2023, "DEU", "JPN", 10.0),
            (2023, "DEU", "CAN", 8.0),
            (2023, "DEU", "AUT", 2.0),
            (2023, "FRA", "DEU", 20.0),
            (2023, "FRA", "USA", 5.0),
            (2023, "USA", "FRA", 6.0),
            (2023, "USA", "DEU", 60.0),
            (2023, "IND", "USA", 9.0),
            (2021, "DEU", "FRA", 15.0),
            (2022, "FRA", "DEU", 12.0),
        ],
        schema=["year", "exporter", "importer", "value_usd"],
        orient="row",
    )


def test_full_graph_metrics_before_display_limit(flows: pl.DataFrame) -> None:
    metrics = annual_metrics(flows, False)
    deu = metrics[2023]["DEU"]
    assert (deu.exports, deu.imports, deu.community) == (100, 80, "")
    assert deu.in_reach == pytest.approx(2 / 7)
    assert deu.out_reach == pytest.approx(6 / 7)
    frames = build_frames(flows, metrics, "DEU", True, 2)
    assert [frame.year for frame in frames] == [2021, 2023]
    latest = select_frame(frames, None)
    assert latest == select_frame(frames, 2022) == frames[-1]
    assert select_frame(frames, 2021) == frames[0]
    assert (latest.reporters, latest.partners, latest.top_five_share) == (4, 6, 0.98)
    assert [e.code for e in latest.nodes] == ["DEU", "FRA", "USA"]
    assert latest.links == [Flow("DEU", "FRA", 40), Flow("DEU", "USA", 30)]
    assert latest.context == [Flow("USA", "FRA", 6)]
    assert build_frames(flows, metrics, "AUT", True, 10) == []


def test_imports_keep_exporter_as_source_and_rank_by_full_total(flows: pl.DataFrame) -> None:
    frames = build_frames(flows, annual_metrics(flows, False), "DEU", False, 2)
    assert [frame.year for frame in frames] == [2022, 2023]
    latest = frames[-1]
    assert latest.links == [Flow("USA", "DEU", 60), Flow("FRA", "DEU", 20)]
    names = {"USA": "United States", "FRA": "France"}
    (bars,) = partner_ranking(latest, False, latest.links[1], names).data
    assert list(bars.y) == ["USA", "FRA"]
    assert list(bars.customdata) == ["United States", "France"]
    assert list(bars.text) == ["75.0%", "25.0%"]
    assert list(bars.marker.color) == [get_colorway()[0], get_color("selected_marker")]
    outgoing = build_frames(flows, annual_metrics(flows, False), "DEU", True, 2)[-1]
    (bars,) = partner_ranking(outgoing, True, outgoing.links[0], names).data
    assert list(bars.text) == ["40.0%", "30.0%"]


def test_communities_named_for_largest_trader_in_each_group(flows: pl.DataFrame) -> None:
    metrics = annual_metrics(flows, True)
    # A single unreciprocated link need not merge two directed communities.
    assert len({e.community for e in metrics[2023].values()}) < len(metrics[2023])
    for economies in metrics.values():
        for economy in economies.values():
            hub = economies[economy.community]
            assert hub.community == economy.community
            assert hub.exports + hub.imports >= economy.exports + economy.imports


def test_history_preserves_missing_years_and_directions(flows: pl.DataFrame) -> None:
    history = bilateral_history(flows, Flow("DEU", "FRA", 40), 2023)
    outgoing, incoming = history.data
    assert outgoing.name == "DEU → FRA"
    assert incoming.name == "FRA → DEU"
    assert list(outgoing.x) == [2021, 2022, 2023]
    assert list(outgoing.y) == [15, None, 40]
    assert list(incoming.y) == [None, 12, 20]
    assert not outgoing.connectgaps
    assert history.layout.shapes[0].x0 == 2023
    single = bilateral_history(flows, Flow("DEU", "AUT", 2), 2023)
    assert [trace.name for trace in single.data] == ["DEU → AUT"]
