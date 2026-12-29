"""Exercise the forecasting HTTP API and Triton tensor codec with a local gRPC stub."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

from fastapi.testclient import TestClient
import main
import numpy as np
import pytest
from tritonclient.grpc import service_pb2_grpc
from tritonclient.utils import deserialize_bytes_tensor, serialize_byte_tensor


@pytest.fixture
def infer(monkeypatch: pytest.MonkeyPatch) -> Mock:
    stub = Mock()
    monkeypatch.setattr(service_pb2_grpc, "GRPCInferenceServiceStub", lambda channel: stub)
    return stub.ModelInfer


def _reply(**envelope: object) -> SimpleNamespace:
    output = SimpleNamespace(name="OUTPUT", datatype="BYTES", shape=[1])
    encoded = np.array([json.dumps(envelope).encode()], dtype=object)
    return SimpleNamespace(
        outputs=[output], raw_output_contents=[serialize_byte_tensor(encoded).item()]
    )


def _base_request(model_type: str = "arima") -> dict[str, Any]:
    return {
        "model_type": model_type,
        "dates": [f"2020-{m:02d}-01" for m in range(1, 13)],
        "values": [float(v) for v in range(12)],
        "n_prev": 12,
        "n_predict": 3,
        "alpha": 0.05,
        "model_params": {"p": 1, "d": 1, "q": 1},
    }


def _fake_result(n: int) -> dict[str, list[Any]]:
    return {
        "ds": [f"2021-{i:02d}-01 00:00:00" for i in range(1, n + 1)],
        "yhat": [float(i) for i in range(n)],
        "yhat_lower": [float(i) - 1.0 for i in range(n)],
        "yhat_upper": [float(i) + 1.0 for i in range(n)],
    }


def test_predict_forwards_to_named_model_and_reshapes(infer: Mock) -> None:
    infer.return_value = _reply(ok=True, result=_fake_result(3))
    with TestClient(main.app) as client:
        response = client.post("/predict", json=_base_request("arima"))

    assert response.status_code == 200
    body = response.json()
    assert body["model_used"] == "arima"
    assert len(body["forecast"]) == 3
    assert body["forecast"][1] == {
        "ds": "2021-02-01 00:00:00",
        "yhat": 1.0,
        "yhat_lower": 0.0,
        "yhat_upper": 2.0,
    }

    rpc = infer.call_args.kwargs["request"]
    assert rpc.model_name == "forecast_arima"
    [tensor] = rpc.inputs
    assert (tensor.name, tensor.datatype, list(tensor.shape)) == ("INPUT", "BYTES", [1])
    assert [out.name for out in rpc.outputs] == ["OUTPUT"]
    [raw] = rpc.raw_input_contents
    payload = json.loads(deserialize_bytes_tensor(raw).item())
    assert payload["n_predict"] == 3
    assert payload["model_params"] == {"p": 1, "d": 1, "q": 1}
    assert len(payload["dates"]) == len(payload["values"]) == 12


def test_predict_keeps_last_duplicate_then_takes_latest_dates(infer: Mock) -> None:
    request = _base_request("moving_average")
    request.update(
        dates=["2020-04-01", "2020-02-01", "2020-04-01", "2020-01-01", "2020-03-01"],
        values=[-1, 20, 40, 10, 30],
        n_prev=3,
        alpha=0.1,
        model_params={"window": 2},
    )
    infer.return_value = _reply(ok=True, result=_fake_result(3))
    with TestClient(main.app) as client:
        response = client.post("/predict", json=request)
    assert response.status_code == 200
    rpc = infer.call_args.kwargs["request"]
    assert rpc.model_name == "forecast_moving_average"
    assert json.loads(deserialize_bytes_tensor(rpc.raw_input_contents[0]).item()) == {
        "dates": ["2020-02-01 00:00:00", "2020-03-01 00:00:00", "2020-04-01 00:00:00"],
        "values": [20.0, 30.0, 40.0],
        "n_predict": 3,
        "alpha": 0.1,
        "model_params": {"window": 2},
    }


@pytest.mark.parametrize("dates", [["bad"] * 2, ["2024-01-01", "bad"]])
def test_predict_rejects_bad_dates(infer: Mock, dates: list[str]) -> None:
    request = _base_request() | {"dates": dates, "values": [1, 2]}

    with TestClient(main.app) as client:
        response = client.post("/predict", json=request)

    assert response.status_code == 400
    assert "Invalid date format" in response.json()["detail"]
    infer.assert_not_called()


@pytest.mark.parametrize(
    "invalid",
    [
        {"dates": [], "values": []},
        {"values": [1.0]},
        {"values": [1.0] * 11 + ["NaN"]},
        {"n_prev": 0},
        {"n_predict": 0},
        {"alpha": 0.21},
    ],
)
def test_invalid_history_or_horizon_never_reaches_triton(infer: Mock, invalid: dict) -> None:
    with TestClient(main.app) as client:
        response = client.post("/predict", json=_base_request() | invalid)
    assert response.status_code == 422
    infer.assert_not_called()


@pytest.mark.parametrize("model", ["auto_arima", "arima", "sarima", "prophet", "chronos"])
def test_predict_gates_disabled_models(
    monkeypatch: pytest.MonkeyPatch, infer: Mock, model: str
) -> None:
    monkeypatch.setattr(main, "ARIMA_AVAILABLE", False)
    monkeypatch.setattr(main, "PROPHET_AVAILABLE", False)
    monkeypatch.setattr(main, "CHRONOS_AVAILABLE", False)
    with TestClient(main.app) as client:
        response = client.post("/predict", json=_base_request(model))
        assert set(client.get("/models").json()["available_models"]) == {
            "moving_average",
            "xgboost",
        }

    assert response.status_code == 400
    assert "disabled" in response.json()["detail"]
    infer.assert_not_called()


@pytest.mark.parametrize(("code", "detail"), [(400, "history too short"), (500, "fit failed")])
def test_predict_maps_triton_error_status(infer: Mock, code: int, detail: str) -> None:
    infer.return_value = _reply(ok=False, error_code=code, detail=detail)
    with TestClient(main.app) as client:
        response = client.post("/predict", json=_base_request("xgboost"))

    assert response.status_code == code
    assert response.json()["detail"] == detail


def test_predict_reports_transport_and_missing_tensor_as_bad_gateway(infer: Mock) -> None:
    infer.side_effect = [ConnectionError("offline"), SimpleNamespace(outputs=[])]
    with TestClient(main.app) as client:
        offline = client.post("/predict", json=_base_request())
        missing = client.post("/predict", json=_base_request())
    assert offline.status_code == missing.status_code == 502
    assert "offline" in offline.json()["detail"]
    assert "OUTPUT" in missing.json()["detail"]


def test_models_lists_enabled_only() -> None:
    with TestClient(main.app) as client:
        models = client.get("/models").json()["available_models"]

    assert "arima" in models  # ARIMA family enabled
    assert "moving_average" in models and "xgboost" in models  # always on
    assert not any(m.startswith("chronos") for m in models)  # Chronos disabled
    assert "prophet" not in models  # Prophet disabled
