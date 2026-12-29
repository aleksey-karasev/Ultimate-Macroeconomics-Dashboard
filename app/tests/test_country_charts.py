"""Check the Plotly traces shared by World Bank pages."""

from core.country_charts import build_country_scatter, build_region_animation
from core.theming import get_color, get_colorway
import polars as pl
import pytest


@pytest.fixture
def countries() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "economy": ["DEU", "CHN", "USA"],
            "country_name": ["Germany", "China", "United States"],
            "year": [2022, 2021, 2022],
            "region": ["Europe", "Asia", "Americas"],
            "income": [100.0, 40.0, 120.0],
            "growth": [2.0, 4.0, 3.0],
            "population": [80.0, 1400.0, 330.0],
        }
    )


def test_scatter_highlights_and_labels_selected_countries(countries: pl.DataFrame) -> None:
    fig = build_country_scatter(
        countries,
        x="income",
        y="growth",
        selected=["USA", "DEU"],
        hover_columns=("year",),
        hovertemplate="%{customdata[1]}",
        size="population",
    )

    other, selected, labels = fig.data
    assert (other.name, selected.name) == ("Other", "Selected")
    assert other.marker.color == get_color("reference_line")
    assert selected.marker.color == get_colorway()[0]
    assert selected.marker.sizeref == other.marker.sizeref == 2 * 1400 / 45**2
    assert list(selected.marker.size) == [80, 330]
    assert selected.customdata.tolist() == [["DEU", 2022], ["USA", 2022]]
    assert selected.hovertemplate == "%{customdata[1]}"
    assert labels.mode == "text"
    assert list(labels.text) == ["DEU", "USA"]
    assert list(labels.x) == list(selected.x)
    assert list(labels.y) == list(selected.y)


@pytest.mark.parametrize("size", [None, "missing", "zero"])
def test_scatter_without_sizes_or_selection(countries: pl.DataFrame, size: str | None) -> None:
    fig = build_country_scatter(
        countries.with_columns(pl.lit(0).alias("zero")),
        x="income",
        y="growth",
        selected=[],
        hovertemplate="%{text}",
        size=size,
    )
    (trace,) = fig.data
    assert trace.name == "Other"
    assert trace.marker.size == 9
    assert trace.marker.sizeref is None
    assert trace.customdata.tolist() == [["DEU"], ["CHN"], ["USA"]]


def test_animation_keeps_region_positions_and_size_scale_between_years(
    countries: pl.DataFrame,
) -> None:
    fig = build_region_animation(
        countries.to_pandas(),
        x="income",
        y="growth",
        size="population",
        hovertemplate="%{customdata[4]}",
        opacity=0.72,
    )
    assert [frame.name for frame in fig.frames] == ["2021", "2022"]
    assert [step.label for step in fig.layout.sliders[0].steps] == ["2021", "2022"]
    assert [button.label for button in fig.layout.updatemenus[0].buttons] == ["Play", "Pause"]
    for frame in fig.frames:
        assert [trace.name for trace in frame.data] == ["Americas", "Asia", "Europe"]
        for trace in frame.data:
            assert trace.marker.opacity == 0.72
            assert trace.marker.sizeref == 2 * 1400 / 55**2
    assert list(fig.data[1].text) == ["China"]
    assert list(fig.frames[1].data[1].text) == []
    assert fig.frames[1].data[2].customdata.tolist() == [["DEU", 100, 2, 80, "Europe"]]
