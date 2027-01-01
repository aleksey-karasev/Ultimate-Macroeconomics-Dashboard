"""Exercise the vision endpoint and SDK serialization with an offline transport."""

import json
from pathlib import Path
import runpy
from unittest.mock import AsyncMock, Mock

from fastapi.testclient import TestClient
import httpx2
import openai
import pytest
import yaml

from agent import tools, tracing


@pytest.mark.usefixtures("offline_config")
@pytest.mark.parametrize("budget", [None, 4096])
def test_vision_completion_and_shutdown(
    monkeypatch: pytest.MonkeyPatch, budget: int | None
) -> None:
    if budget is not None:
        path = Path("config.yaml")
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        config["shared"]["openai_plot_max_tokens"] = budget
        path.write_text(yaml.safe_dump(config), encoding="utf-8")

    close, flush = AsyncMock(), Mock()
    monkeypatch.setattr(tools, "aclose_runtime_clients", close)
    monkeypatch.setattr(tracing, "flush", flush)

    def complete(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        assert body["model"] == "test-model"
        assert body["stream"] is False
        assert body["max_tokens"] == (budget or 200)
        image = body["messages"][1]["content"][1]
        assert image["image_url"]["url"] == "data:image/png;base64,cG5n"
        return httpx2.Response(
            200,
            json={
                "id": "test",
                "object": "chat.completion",
                "created": 1,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "GDP rose."},
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
            },
        )

    with httpx2.Client(transport=httpx2.MockTransport(complete)) as http:
        sdk = openai.OpenAI(api_key="test", base_url="https://example.invalid/v1", http_client=http)
        monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: sdk)
        with TestClient(runpy.run_module("main")["app"]) as client:
            response = client.post("/plots/interpret", json={"image_base64": "cG5n"})
            assert response.status_code == 200
            assert response.json()["description"] == "GDP rose."
            assert response.json()["usage"]["total_tokens"] == 13
    close.assert_awaited_once()
    flush.assert_called_once()
