"""CPU tests for clustering, projection fallbacks and the cuML PCA interface."""

from __future__ import annotations

import math
import sys
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from umd_common import clustering


def _rows(n: int = 8, features: int = 3) -> list[dict[str, Any]]:
    return [{f"f{j}": float(i * (j + 1)) for j in range(features)} for i in range(n)]


def test_kmeans_labels_and_projection() -> None:
    request = {
        "method": "kmeans",
        "dataframe": _rows(),
        "k": 2,
        "n_init": 5,
        "reduction_method": "pca",
        "output_dim": 2,
    }
    result = clustering.run(request)
    assert result["method_used"] == "kmeans"
    assert result["visualization_mode"] == "pca"
    assert result["visualization_columns"] == ["__viz_x", "__viz_y"]
    assert len(result["dataframe"]) == 8
    assert all("cluster" in row and "__viz_x" in row for row in result["dataframe"])


@pytest.mark.parametrize("output_dim", [2, 3])
def test_pca_uses_cuml_when_available(monkeypatch: pytest.MonkeyPatch, output_dim: int) -> None:
    # Match the cuML constructor so unsupported keywords trigger the real CPU fallback.
    class CuPCA:
        def __init__(self, *, n_components: int, output_type: str) -> None:
            self.n_components = n_components

        def fit_transform(self, values: np.ndarray) -> np.ndarray:
            return values[:, : self.n_components]

    monkeypatch.setattr(clustering, "_has_cuml", lambda: True)
    monkeypatch.setitem(sys.modules, "cuml.decomposition", Mock(PCA=CuPCA))
    matrix = np.arange(32.0).reshape(8, 4)
    projected = clustering._pca(matrix, output_dim, random_state=42)
    np.testing.assert_array_equal(projected, matrix[:, :output_dim])


def test_hierarchical_sklearn_path() -> None:
    request = {
        "method": "hierarchical",
        "dataframe": _rows(),
        "hierarchical_n_clusters": 3,
        "reduction_method": "none",
        "output_dim": 2,
    }
    result = clustering.run(request)
    assert result["method_used"] == "hierarchical"
    assert result["visualization_mode"] == "feature_space"


def test_cpu_umap_projects_three_dimensions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clustering, "_has_cuml", lambda: False)
    result = clustering.run(
        {
            "method": "kmeans",
            "dataframe": _rows(n=20, features=4),
            "k": 2,
            "reduction_method": "umap",
            "umap_n_neighbors": 5,
            "output_dim": 3,
            "random_state": 42,
        }
    )
    assert result["visualization_mode"] == "umap"
    assert result["visualization_columns"] == ["__viz_x", "__viz_y", "__viz_z"]
    assert len(result["dataframe"]) == 20
    for row in result["dataframe"]:
        assert all(math.isfinite(row[col]) for col in result["visualization_columns"])


def test_passthrough_when_features_fit_output_dim() -> None:
    request = {
        "method": "kmeans",
        "dataframe": _rows(features=2),
        "k": 2,
        "reduction_method": "tsne",
        "output_dim": 2,
    }
    result = clustering.run(request)
    # 2 features into a 2D plot needs no reduction.
    assert result["visualization_mode"] == "feature_space"


def test_dbscan_keeps_noise_and_feature_order_in_a_padded_3d_plot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(clustering, "_has_cuml", lambda: False)
    rows = [
        {"name": "A", "x": 1.0, "y": 2.0},
        {"name": "B", "x": 50.0, "y": 60.0},
        {"name": "C", "x": 1.1, "y": 2.1},
    ]
    result = clustering.run(
        {
            "method": "dbscan",
            "dataframe": rows,
            "feature_columns": ["y", "x"],
            "eps": 0.25,
            "min_samples": 2,
            "output_dim": 3,
        }
    )
    assert result["visualization_mode"] == "feature_space"
    assert result["visualization_labels"] == ["y", "x", "Zero axis"]
    assert result["visualization_columns"] == ["__viz_x", "__viz_y", "__viz_z"]
    first, noise, last = result["dataframe"]
    assert first["cluster"] == last["cluster"] != -1
    assert noise["cluster"] == -1
    for source, point in zip(rows, result["dataframe"], strict=True):
        assert point["name"] == source["name"]
        assert (point["__viz_x"], point["__viz_y"], point["__viz_z"]) == (
            source["y"],
            source["x"],
            0.0,
        )
        assert "cluster" not in source


@pytest.mark.parametrize(
    ("second_row", "reason"),
    [({}, "missing"), ({"income": None}, "non-numeric"), ({"income": "42"}, "non-numeric")],
)
def test_explicit_feature_must_be_numeric_in_every_row(second_row: dict, reason: str) -> None:
    with pytest.raises(clustering.InputError, match=reason) as error:
        clustering.run(
            {
                "method": "kmeans",
                "dataframe": [{"income": 10}, second_row],
                "feature_columns": ["income"],
                "k": 2,
            }
        )
    assert "income" in str(error.value)


def test_no_numeric_features_raises() -> None:
    request = {
        "method": "kmeans",
        "dataframe": [{"label": "a"}, {"label": "b"}],
        "k": 2,
    }
    with pytest.raises(clustering.InputError):
        clustering.run(request)


@pytest.mark.parametrize(
    ("method", "parameter"),
    [
        ("kmeans", "k"),
        ("spectral", "spectral_n_clusters"),
        ("hierarchical", "hierarchical_n_clusters"),
    ],
)
def test_cluster_count_cannot_exceed_rows(method: str, parameter: str) -> None:
    request = {"method": method, "dataframe": _rows(n=3), parameter: 5}
    with pytest.raises(clustering.InputError, match=parameter):
        clustering.run(request)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("feature_columns", [None, ["f0", "f1", "f2"]])
def test_non_finite_features_raise_input_error(
    invalid: float, feature_columns: list[str] | None
) -> None:
    rows = _rows()
    rows[2]["f1"] = invalid
    with pytest.raises(clustering.InputError, match="non-finite"):
        clustering.run(
            {"method": "kmeans", "dataframe": rows, "feature_columns": feature_columns, "k": 2}
        )
