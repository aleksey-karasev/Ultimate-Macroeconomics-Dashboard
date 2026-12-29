"""Exercise the clustering HTTP API and Triton tensor codec with a local gRPC stub."""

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
    encoded = np.array([json.dumps(envelope, ensure_ascii=False).encode()], dtype=object)
    return SimpleNamespace(
        outputs=[output], raw_output_contents=[serialize_byte_tensor(encoded).item()]
    )


def _base_request() -> dict[str, Any]:
    return {
        "method": "kmeans",
        "dataframe": [
            {"region": f"Région {i}", "a": float(i), "b": float(i * 2)} for i in range(6)
        ],
        "feature_columns": ["b", "a"],
        "k": 2,
        "reduction_method": "pca",
        "output_dim": 2,
    }


@pytest.mark.parametrize("output_dim", [2, 3])
def test_cluster_forwards_and_reshapes(infer: Mock, output_dim: int) -> None:
    request = _base_request()
    request["output_dim"] = output_dim
    rows = [
        dict(row, cluster=i % 2, __viz_x=row["b"], __viz_y=row["a"])
        for i, row in enumerate(request["dataframe"])
    ]
    if output_dim == 3:
        for row in rows:
            row["__viz_z"] = 0.0
    result = {
        "method_used": "kmeans",
        "dataframe": rows,
        "visualization_mode": "feature_space",
        "visualization_columns": ["__viz_x", "__viz_y", "__viz_z"][:output_dim],
        "visualization_labels": ["b", "a", "Zero axis"][:output_dim],
    }
    infer.return_value = _reply(ok=True, result=result)
    with TestClient(main.app) as client:
        response = client.post("/cluster", json=request)

    assert response.status_code == 200
    assert response.json() == result
    rpc = infer.call_args.kwargs["request"]
    assert rpc.model_name == "cluster"
    [tensor] = rpc.inputs
    assert (tensor.name, tensor.datatype, list(tensor.shape)) == ("INPUT", "BYTES", [1])
    assert [out.name for out in rpc.outputs] == ["OUTPUT"]
    [raw] = rpc.raw_input_contents
    payload = json.loads(deserialize_bytes_tensor(raw).item())
    assert {key: payload[key] for key in request} == request
    assert payload["n_init"] == 10
    assert payload["random_state"] == 42


@pytest.mark.parametrize(("code", "detail"), [(400, "k exceeds row count"), (500, "fit failed")])
def test_cluster_maps_triton_error_status(infer: Mock, code: int, detail: str) -> None:
    infer.return_value = _reply(ok=False, error_code=code, detail=detail)
    with TestClient(main.app) as client:
        response = client.post("/cluster", json=_base_request())

    assert response.status_code == code
    assert response.json()["detail"] == detail


def test_cluster_reports_transport_and_missing_tensor_as_bad_gateway(infer: Mock) -> None:
    infer.side_effect = [ConnectionError("offline"), SimpleNamespace(outputs=[])]
    with TestClient(main.app) as client:
        offline = client.post("/cluster", json=_base_request())
        missing = client.post("/cluster", json=_base_request())
    assert offline.status_code == missing.status_code == 502
    assert "offline" in offline.json()["detail"]
    assert "OUTPUT" in missing.json()["detail"]


@pytest.mark.parametrize(
    "invalid",
    [
        {"dataframe": []},
        {"feature_columns": []},
        {"feature_columns": ["a", "unknown"]},
        {"output_dim": 4},
        {"k": 0},
        {"umap_min_dist": 1.0},
    ],
)
def test_invalid_cluster_input_never_reaches_triton(infer: Mock, invalid: dict) -> None:
    with TestClient(main.app) as client:
        response = client.post("/cluster", json=_base_request() | invalid)
    assert response.status_code == 422
    infer.assert_not_called()


def test_methods_endpoint_lists_algorithms() -> None:
    with TestClient(main.app) as client:
        payload = client.get("/methods").json()
    assert "kmeans" in payload["available_methods"]
    assert "hdbscan" in payload["available_methods"]
    assert set(payload["available_reductions"]) == {"tsne", "pca", "umap", "kpca"}
