"""Check the dashboard's outgoing HTTP requests and decoding without live services."""

from functools import partial
import json
from unittest.mock import Mock

from core import api_client
import httpx
import pytest


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> Mock:
    handler = Mock()
    monkeypatch.setattr(
        httpx, "Client", partial(httpx.Client, transport=httpx.MockTransport(handler))
    )
    monkeypatch.setattr(api_client, "log_http_request", Mock())
    return handler


def test_chat_stream_decodes_split_frames_and_forwards_turn_context(
    backend: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AGENT_BASE_URL", "  http://agent.test/gateway/  ")
    history = [{"role": "user", "content": "Show prices in euros."}]
    images = ["data:image/png;base64,cG5n"]
    events = [
        {"type": "step", "node": "sql_agent"},
        {"type": "token", "delta": "€42\n"},
        {"type": "final", "answer": "€42\n", "artifacts": {"latest_data": {"rows": [{"y": 42}]}}},
    ]
    stream = ": keepalive\r\n\r\ndata:  \r\n" + "".join(
        f"data: {json.dumps(event, ensure_ascii=False)}\r\n\r\n" for event in events
    )
    # Transport chunks can end halfway through a UTF-8 character or an SSE line.
    raw = stream.encode()
    split = raw.index("€".encode()) + 1
    backend.return_value = httpx.Response(200, content=iter([raw[:split], raw[split:]]))

    received = api_client.agent_chat_stream(
        "Read this chart", chat_history=history, session_id="turn-1", images=images
    )
    # The first step must reach the UI while the response is still open.
    assert next(received) == events[0]
    assert not backend.return_value.is_closed
    assert list(received) == events[1:]
    assert backend.return_value.is_closed
    request = backend.call_args.args[0]
    assert request.method == "POST"
    assert str(request.url) == "http://agent.test/gateway/chat/stream"
    assert json.loads(request.content) == {
        "user_message": "Read this chart",
        "chat_history": history,
        "session_id": "turn-1",
        "images": images,
    }


def test_chat_stream_closes_on_malformed_event_after_a_valid_step(backend: Mock) -> None:
    backend.return_value = httpx.Response(
        200, content=iter([b'data: {"type":"step","node":"guardrail"}\n\n', b"data: {bad}\n\n"])
    )
    stream = api_client.agent_chat_stream("Hello")
    assert next(stream) == {"type": "step", "node": "guardrail"}
    with pytest.raises(RuntimeError, match="Invalid streaming payload") as error:
        next(stream)
    assert isinstance(error.value.__cause__, json.JSONDecodeError)
    assert backend.return_value.is_closed
    assert json.loads(backend.call_args.args[0].content) == {
        "user_message": "Hello",
        "chat_history": [],
    }


def test_chat_stream_reports_transport_errors_with_the_endpoint(backend: Mock) -> None:
    backend.side_effect = httpx.ReadTimeout("agent timed out")
    with pytest.raises(RuntimeError, match="/chat/stream request failed: agent timed out") as error:
        list(api_client.agent_chat_stream("Hello"))
    assert isinstance(error.value.__cause__, httpx.ReadTimeout)


def test_chat_stream_reports_non_success_status_and_streamed_body(backend: Mock) -> None:
    backend.return_value = httpx.Response(503, content=iter([b"agent ", b"unavailable"]))
    with pytest.raises(
        RuntimeError, match="/chat/stream returned HTTP 503: agent unavailable"
    ) as error:
        list(api_client.agent_chat_stream("Hello"))
    assert isinstance(error.value.__cause__, httpx.HTTPStatusError)
    assert backend.return_value.is_closed


@pytest.mark.parametrize("body", ["GDP rose.", {"description": "GDP rose.", "mode": "creative"}])
def test_plot_interpretation_forwards_context_and_normalizes_the_answer(
    backend: Mock, body: object
) -> None:
    backend.return_value = httpx.Response(200, json=body)
    response = api_client.interpret_plot_image("cG5n", "creative", "GDP in 2024")
    request = backend.call_args.args[0]
    assert request.method == "POST" and request.url.path == "/plots/interpret"
    assert json.loads(request.content) == {
        "image_base64": "cG5n",
        "mode": "creative",
        "chart_context": "GDP in 2024",
    }
    assert response == {"description": "GDP rose.", "mode": "creative"}


def test_forecast_sends_model_parameters_to_explicit_url(
    backend: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FORECASTER_BASE_URL", "http://other.test")
    prediction = {"model_used": "moving_average", "forecast": [{"yhat": 3.5}]}
    backend.return_value = httpx.Response(200, json=prediction)
    payload = {
        "dates": ["2023-01-01", "2024-01-01"],
        "values": [3.0, 4.0],
        "n_prev": 2,
        "n_predict": 1,
        "alpha": 0.1,
        "model_type": "moving_average",
        "model_params": {"window": 2},
    }
    assert api_client.forecast_timeseries("http://forecast.test/", **payload) == prediction
    request = backend.call_args.args[0]
    assert str(request.url) == "http://forecast.test/predict"
    assert json.loads(request.content) == payload


def test_cluster_preserves_feature_order_and_projection_settings(
    backend: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CLUSTERING_BASE_URL", raising=False)
    rows = [
        {"country": "Åland", "income": 10, "exports": 2},
        {"country": "UK", "income": 12, "exports": 3},
    ]
    result = {"method_used": "dbscan", "visualization_mode": "feature_space"}
    backend.return_value = httpx.Response(200, json=result)
    received = api_client.cluster_dataframe(
        rows,
        "dbscan",
        ["exports", "income"],
        eps=0.25,
        min_samples=2,
        reduction_method="none",
        output_dim=3,
    )
    assert received == result
    request = backend.call_args.args[0]
    assert str(request.url) == "http://clustering:8002/cluster"
    payload = json.loads(request.content)
    assert payload["dataframe"] == rows
    assert payload["feature_columns"] == ["exports", "income"]
    assert payload["method"] == "dbscan"
    assert payload["eps"] == 0.25 and payload["min_samples"] == 2
    assert payload["reduction_method"] == "none" and payload["output_dim"] == 3


def test_backend_error_includes_status_and_limits_the_body_excerpt(backend: Mock) -> None:
    backend.return_value = httpx.Response(502, text="x" * 300 + "omitted")
    with pytest.raises(RuntimeError) as error:
        api_client.forecast_timeseries("", ["2024-01-01"], [3.0], 1, 1)
    assert str(error.value) == "/predict returned HTTP 502: " + "x" * 300
    assert isinstance(error.value.__cause__, httpx.HTTPStatusError)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"models": ["strong", "", "fast"]}, ["strong", "fast"]),
        (["  ", "standalone"], ["standalone"]),
        ({"models": "invalid"}, []),
    ],
)
def test_model_list_accepts_wrapped_or_plain_arrays(
    backend: Mock, body: object, expected: list[str]
) -> None:
    backend.return_value = httpx.Response(200, json=body)
    assert api_client.list_agent_models("http://agent.test") == expected
    request = backend.call_args.args[0]
    assert request.method == "GET" and request.url.path == "/models"
