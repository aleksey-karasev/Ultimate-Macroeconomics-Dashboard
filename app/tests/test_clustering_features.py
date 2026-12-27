"""Verify the Polars transformations used to prepare clustering requests."""

import importlib

import polars as pl
import pytest

page = importlib.import_module("pages.13_clustering_sandbox")


@pytest.mark.parametrize(("strategy", "expected"), [("mean", 4.0), ("median", 2.0)])
def test_fill_only_missing_features(strategy: str, expected: float) -> None:
    data = pl.DataFrame({"value": [1.0, None, 2.0, 9.0], "country": ["a", "b", "c", "d"]})
    filled = page._apply_missing_strategy(data, ["value"], strategy)
    assert filled["value"].to_list() == [1.0, expected, 2.0, 9.0]
    assert filled["country"].equals(data["country"])


@pytest.mark.parametrize(
    ("mode", "expected"), [("zscore", [-1.0, 0.0, 1.0]), ("minmax", [0.0, 0.5, 1.0])]
)
def test_normalization_handles_constant_features(mode: str, expected: list[float]) -> None:
    data = pl.DataFrame({"value": [10, 20, 30], "constant": [1, 1, 1]})
    normalized = page._normalize_features(data, ["value", "constant"], mode)
    assert normalized["value"].to_list() == pytest.approx(expected)
    assert normalized["constant"].to_list() == [0.0, 0.0, 0.0]
