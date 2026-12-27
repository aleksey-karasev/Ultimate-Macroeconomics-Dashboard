"""Offline tests for tracing gates and Langfuse's asynchronous callback."""

from __future__ import annotations

import asyncio
from functools import partial

from agent.config import LangfuseConfig
import httpx
from langchain_core.runnables import RunnableLambda
import langfuse
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
import pytest

from agent import tracing


@pytest.fixture(autouse=True)
def _reset_tracing_state():
    """Reset the module-global enabled flag around every test."""
    tracing._ENABLED = False
    yield
    tracing._ENABLED = False


def test_disabled_config_is_noop() -> None:
    assert tracing.init_tracing(LangfuseConfig(enabled=False), "pk", "sk") is False
    assert tracing.tracing_enabled() is False
    assert tracing.get_callback_handler() is None
    # Flushing while disabled must not raise.
    tracing.flush()


def test_enabled_but_missing_keys_is_noop() -> None:
    cfg = LangfuseConfig(enabled=True)
    assert tracing.init_tracing(cfg, public_key="", secret_key="") is False
    assert tracing.tracing_enabled() is False
    assert tracing.get_callback_handler() is None


def test_media_upload_preserves_signed_host_and_object_key() -> None:
    url = "http://localhost:9090/langfuse/media/project/a%2Bb.png?X-Amz-Signature=abc%2F123"
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200))) as client:
        tracing.route_local_media(client, "langfuse-seaweedfs")
        request = client.put(url, content=b"png").request
    assert request.url == httpx.URL(url).copy_with(host="langfuse-seaweedfs")
    assert request.headers["host"] == "localhost:9090"
    assert request.url.raw_path == httpx.URL(url).raw_path
    assert request.content == b"png"


@pytest.mark.parametrize(
    "url",
    [
        "http://langfuse_web:3000/api/public/media",
        "http://localhost:9090/langfuse/events/event.json",
        "http://localhost:9000/langfuse/media/file",
        "https://objects.example.com/langfuse/media/file",
    ],
)
def test_media_routing_leaves_other_requests_unchanged(url: str) -> None:
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200))) as client:
        tracing.route_local_media(client, "langfuse-seaweedfs")
        assert client.get(url).request.url == httpx.URL(url)


def test_chat_session_and_tags_reach_child_observations(monkeypatch: pytest.MonkeyPatch) -> None:
    # Langfuse v4 filters observations individually, including child LLM calls.
    exporter = InMemorySpanExporter()
    monkeypatch.setattr(
        langfuse,
        "Langfuse",
        partial(langfuse.Langfuse, tracer_provider=TracerProvider(), span_exporter=exporter),
    )
    cfg = LangfuseConfig(enabled=True, host="http://langfuse_web:3000", environment="test")
    assert tracing.init_tracing(cfg, public_key="pk-lf-x", secret_key="sk-lf-x") is True
    assert tracing.tracing_enabled() is True
    handler = tracing.get_callback_handler()
    assert handler is not None
    chain = RunnableLambda(str.strip) | RunnableLambda(str.upper)
    result = asyncio.run(
        chain.ainvoke(
            " GDP ",
            config={
                "callbacks": [handler],
                "run_name": "macro-agent-chat",
                "metadata": {"langfuse_session_id": "chat-1", "langfuse_tags": ["macro-agent"]},
            },
        )
    )
    tracing.flush()
    assert result == "GDP"
    spans = exporter.get_finished_spans()
    assert any(span.name == "macro-agent-chat" for span in spans)
    assert any(span.parent is not None for span in spans)
    for span in spans:
        assert span.attributes is not None
        assert span.attributes["session.id"] == "chat-1"
        tags = span.attributes["langfuse.trace.tags"]
        assert isinstance(tags, (tuple, list)) and "macro-agent" in tags
