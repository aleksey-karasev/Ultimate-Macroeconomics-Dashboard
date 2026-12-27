"""Exercise the vision endpoint and SDK serialization with an offline transport."""

import json
from pathlib import Path
import runpy
from unittest.mock import AsyncMock, Mock

from fastapi.testclient import TestClient
import httpx2
import openai
import pytest

from agent import settings, tools, tracing


def test_vision_completion_and_shutdown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text(
        "shared: {openai_llm_model: test-vision}\n"
        "python_sandbox: {port: 8004}\ndownloader_extra: {port: 8003}\n"
    )
    for key in ("OPENAI_API_KEY", "POSTGRES_LLM_USER", "POSTGRES_LLM_PASSWORD"):
        monkeypatch.setenv(key, "test")
    monkeypatch.setattr(settings, "get_settings", settings.Settings)
    monkeypatch.setattr(tools, "configure_runtime", lambda **kwargs: None)
    close, flush = AsyncMock(), Mock()
    monkeypatch.setattr(tools, "aclose_runtime_clients", close)
    monkeypatch.setattr(tracing, "flush", flush)

    def complete(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        assert body["model"] == "test-vision"
        assert body["stream"] is False
        image = body["messages"][1]["content"][1]
        assert image["image_url"]["url"] == "data:image/png;base64,cG5n"
        return httpx2.Response(
            200,
            json={
                "id": "test",
                "object": "chat.completion",
                "created": 1,
                "model": "test-vision",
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
