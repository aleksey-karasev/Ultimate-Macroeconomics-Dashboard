"""Verify the strong/fast LLM split is wired to the right sub-agents."""

import asyncio
from functools import partial
import json

from agent.graph import MacroAgentGraph
from agent.usage import UsageTracker
import httpx2
from langchain_openai import ChatOpenAI
import pytest

from agent import graph


def _build(fast: str = "fast-model") -> MacroAgentGraph:
    return MacroAgentGraph(
        base_url="https://example.invalid/v1",
        model_name="strong-model",
        fast_model_name=fast,
        api_key="sk-test",
    )


def test_strong_and_fast_models_are_distinct() -> None:
    graph = _build()
    assert graph.smart_llm is not graph.fast_llm
    assert graph.smart_llm.model_name == "strong-model"
    assert graph.fast_llm.model_name == "fast-model"


def test_strong_model_handles_planning_and_code() -> None:
    graph = _build()
    for agent in (graph.supervisor, graph.sql_agent, graph.plotly_agent, graph.chat_agent):
        assert agent.llm is graph.smart_llm


def test_fast_model_handles_screen_and_light_workers() -> None:
    graph = _build()
    for agent in (
        graph.guardrail,
        graph.table_agent,
        graph.rag_agent,
        graph.web_search_agent,
        graph.downloader_agent,
    ):
        assert agent.llm is graph.fast_llm


def test_empty_fast_model_falls_back_to_strong() -> None:
    graph = _build(fast="")
    assert graph.fast_llm.model_name == "strong-model"


def test_structured_supervisor_streams_answer_and_counts_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run the graph, LangChain and OpenAI SDK against a local response."""
    answer = "GDP measures the value of final goods and services."
    usage = UsageTracker()

    def complete(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        assert body["model"] == "strong-model"
        assert body["response_format"]["json_schema"]["name"] == "SupervisorDecision"
        decision = {
            "thought_process": "define GDP",
            "updated_plan": "done",
            "next_worker": "FINISH",
            "isolated_worker_task": answer,
        }
        return httpx2.Response(
            200,
            json={
                "id": "test",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": json.dumps(decision)},
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
            },
        )

    async def run() -> list[dict]:
        async with httpx2.AsyncClient(transport=httpx2.MockTransport(complete)) as client:
            monkeypatch.setattr(graph, "ChatOpenAI", partial(ChatOpenAI, http_async_client=client))
            events = _build().astream_events("What is GDP?", usage_tracker=usage)
            return [event async for event in events]

    events = asyncio.run(run())
    assert [e["node"] for e in events if e["type"] == "step"] == [
        "guardrail",
        "supervisor",
        "FINISH",
    ]
    assert "".join(e["delta"] for e in events if e["type"] == "token") == answer
    assert events[-1]["response"] == answer
    assert usage.total_tokens == 30
