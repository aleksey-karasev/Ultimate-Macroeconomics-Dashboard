"""CPU-runnable smoke tests for the ported forecasting maths (``umd_common``).

These exercise the exact functions the Triton python-backend models call, so the
numbers match the pre-Triton wrappers. GPU-only models (chronos, GPU xgboost) are
not tested here — they need a device and are covered by the end-to-end run.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any

import numpy as np
import pytest
from umd_common import forecasting


def _payload(model_params: dict[str, Any] | None = None, n_predict: int = 6) -> dict[str, Any]:
    dates = [f"2020-{m:02d}-01" for m in range(1, 13)] + [f"2021-{m:02d}-01" for m in range(1, 13)]
    values = [float(i) + (i % 3) * 0.5 for i in range(len(dates))]
    return {
        "dates": dates,
        "values": values,
        "n_predict": n_predict,
        "alpha": 0.05,
        "model_params": model_params or {},
    }


def _assert_shape(result: dict[str, Any], n: int) -> None:
    assert set(result.keys()) == {"ds", "yhat", "yhat_lower", "yhat_upper"}
    assert len(result["ds"]) == len(result["yhat"]) == n
    for lo, mid, hi in zip(result["yhat_lower"], result["yhat"], result["yhat_upper"]):
        assert lo <= mid <= hi


def test_moving_average_is_flat_and_shaped() -> None:
    result = forecasting.run("moving_average", _payload({"window": 4}))
    _assert_shape(result, 6)
    assert all(abs(v - result["yhat"][0]) < 1e-9 for v in result["yhat"])


@pytest.mark.parametrize("alpha", [0.05, 0.2])
def test_moving_average_bands_reflect_residuals_and_forecast_horizon(alpha: float) -> None:
    result = forecasting.run(
        "moving_average",
        {
            "dates": ["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01"],
            "values": [2, 4, 5, 8.5],
            "model_params": {"window": 2},
            "n_predict": 4,
            "alpha": alpha,
        },
    )
    # One-step residuals are 5 - 3 = 2 and 8.5 - 4.5 = 4, giving sample variance 2.
    z = NormalDist().inv_cdf(1 - alpha / 2)
    margins = [z * math.sqrt(2 * step) for step in range(1, 5)]
    assert result["yhat"] == [6.75] * 4
    assert result["yhat_lower"] == pytest.approx([6.75 - m for m in margins])
    assert result["yhat_upper"] == pytest.approx([6.75 + m for m in margins])


def test_xgboost_lag_features_use_only_observations_before_the_target() -> None:
    history = np.array([1.0, 3.0, 5.0, 99.0])
    features, targets = forecasting._build_training_matrix(history, lags=2)
    np.testing.assert_array_equal(targets, [5, 99])
    # Both training and recursive prediction use two lags, mean, std and time index.
    np.testing.assert_array_equal(features, [[1, 3, 2, 1, 2], [3, 5, 4, 1, 3]])
    next_step = forecasting._features_for_step(history[:3], lags=2, t_index=3)
    np.testing.assert_array_equal(next_step, features[1:])


def test_arima_shape() -> None:
    result = forecasting.run("arima", _payload({"p": 1, "d": 1, "q": 1}))
    _assert_shape(result, 6)


def test_sarima_shape() -> None:
    result = forecasting.run("sarima", _payload({"p": 1, "d": 0, "q": 1, "P": 1, "s": 12}))
    _assert_shape(result, 6)


def test_auto_arima_shape() -> None:
    result = forecasting.run("auto_arima", _payload())
    _assert_shape(result, 6)


def test_prophet_monthly_forecast() -> None:
    result = forecasting.run("prophet", _payload(n_predict=3))
    _assert_shape(result, 3)
    assert result["ds"][-1] == "2022-03-01 00:00:00"


def test_unknown_model_raises_input_error() -> None:
    with pytest.raises(forecasting.InputError):
        forecasting.run("does_not_exist", _payload())


def test_future_dates_follow_history() -> None:
    result = forecasting.run("moving_average", _payload(n_predict=3))
    # Monthly history → first forecast timestamp is the next month start.
    assert result["ds"][0].startswith("2022-01")


def test_moving_average_with_two_historical_points() -> None:
    result = forecasting.run(
        "moving_average",
        {
            "dates": ["2024-01-01", "2024-01-08"],
            "values": [10.0, 20.0],
            "n_predict": 3,
            "model_params": {"window": 2},
        },
    )
    _assert_shape(result, 3)
    assert result["ds"] == [
        "2024-01-15 00:00:00",
        "2024-01-22 00:00:00",
        "2024-01-29 00:00:00",
    ]
    assert result["yhat"] == [15.0, 15.0, 15.0]
