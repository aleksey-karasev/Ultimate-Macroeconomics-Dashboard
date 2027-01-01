"""Exercise worker handoffs through the compiled graph and the public SSE endpoint."""

import json
import runpy
from typing import Any
from unittest.mock import AsyncMock, Mock

from agent.schemas import (
    WORKER_LITERAL,
    DownloadPlan,
    GuardrailDecision,
    RAGSearchPlan,
    SQLGeneration,
    SupervisorDecision,
    WebSearchPlan,
)
from agent.workers import search
from fastapi.testclient import TestClient
import httpx
from pydantic import BaseModel
import pytest
from sqlalchemy import create_engine

from agent import graph, tools

pytestmark = pytest.mark.usefixtures("offline_config")


def _route(worker: WORKER_LITERAL, task: str) -> SupervisorDecision:
    return SupervisorDecision(
        thought_process="test", updated_plan=task, next_worker=worker, isolated_worker_task=task
    )


def _chat(
    monkeypatch: pytest.MonkeyPatch,
    message: str,
    replies: list[BaseModel],
    *,
    history: list[dict[str, str]] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    # Script only the model boundary. The graph still decides which nodes run
    # and builds every prompt from the state returned by the preceding worker.
    model = Mock()
    invoke = AsyncMock(side_effect=replies)
    model.with_structured_output.return_value.ainvoke = invoke
    monkeypatch.setattr(graph, "ChatOpenAI", Mock(return_value=model))
    monkeypatch.setattr(graph.MacroAgentGraph, "DRAFT_STREAM_DELAY_SECONDS", 0)
    with TestClient(runpy.run_module("main")["app"]) as client:
        response = client.post(
            "/chat/stream", json={"user_message": message, "chat_history": history or []}
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    frames = response.text.split("\n\n")
    assert frames.pop() == ""
    assert all(frame.startswith("data: ") for frame in frames)
    events = [json.loads(frame.removeprefix("data: ")) for frame in frames]
    assert events[-1]["type"] == "final"
    assert all(e["type"] in {"step", "token"} for e in events[:-1])
    assert "".join(e["delta"] for e in events if e["type"] == "token") == events[-1]["answer"]
    assert invoke.await_count == len(replies)
    prompts = []
    expected_messages = [turn["content"] for turn in history or []] + [message]
    for reply, call in zip(replies, invoke.await_args_list, strict=True):
        if isinstance(reply, SupervisorDecision):
            system, *messages = call.args[0]
            assert [msg.content for msg in messages] == expected_messages
            prompts.append(system.content)
    return events, prompts


def test_missing_indicator_downloads_then_queries_stored_identifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = create_engine("sqlite:///fred.db")
    with engine.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE fred_state_indicators (indicator_id, name)")
        conn.exec_driver_sql(
            "CREATE TABLE fred_state_indicator_values (indicator_id, state, year, value)"
        )
    monkeypatch.setattr(tools, "_get_engine", lambda: engine)
    requests: list[httpx.Request] = []

    def ingest(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        with engine.begin() as conn:
            conn.exec_driver_sql(
                "INSERT INTO fred_state_indicator_values VALUES ('CAUR', 'CA', 2024, 5.25)"
            )
        return httpx.Response(
            200, json={"identifier": "CAUR", "rows_inserted": 1, "status": "success"}
        )

    monkeypatch.setitem(tools._runtime, "downloader_extra_base_url", "http://downloader.test")
    monkeypatch.setitem(
        tools._runtime, "_httpx_client", httpx.AsyncClient(transport=httpx.MockTransport(ingest))
    )
    answer = "The table shows California's unemployment rate for 2024."
    try:
        events, prompts = _chat(
            monkeypatch,
            "Show California's unemployment rate for 2024.",
            [
                _route("sql_agent", "Find the state unemployment indicator."),
                SQLGeneration(
                    thought_process="lookup",
                    sql_query=(
                        "SELECT indicator_id FROM fred_state_indicators "
                        "WHERE name LIKE '%unemployment%'"
                    ),
                    is_final_step=True,
                ),
                _route("downloader_agent", "Fetch the FRED state unemployment series."),
                DownloadPlan(thought_process="state series", source="fred", series_id="CAUR"),
                _route("sql_agent", "Fetch CAUR for California in 2024."),
                SQLGeneration(
                    thought_process="read observations",
                    sql_query=(
                        "SELECT value FROM fred_state_indicator_values "
                        "WHERE indicator_id='CAUR' AND state='CA' AND year=2024"
                    ),
                    is_final_step=True,
                ),
                _route("FINISH", f"sql_agent: internal note\n{answer}"),
            ],
        )
    finally:
        engine.dispose()

    assert [e["node"] for e in events if e["type"] == "step"] == [
        "guardrail",
        "supervisor",
        "sql_agent",
        "supervisor",
        "downloader_agent",
        "supervisor",
        "sql_agent",
        "supervisor",
        "FINISH",
    ]
    assert "LAST WORKER STATUS: NEEDS_DOWNLOAD" in prompts[1]
    assert "SQL_AGENT NEEDS_DOWNLOAD (source=fred)" in prompts[1]
    assert "LAST WORKER STATUS: SUCCESS" in prompts[2]
    assert "identifier=CAUR" in prompts[2]
    assert "LAST WORKER STATUS: SUCCESS" in prompts[3]
    assert "latest_data: 1 rows" in prompts[3]
    [request] = requests
    assert request.method == "POST" and request.url.path == "/ingest"
    assert json.loads(request.content) == {"source": "fred", "series_id": "CAUR"}
    assert events[-1]["artifacts"]["latest_data"]["rows"] == [{"value": 5.25}]
    assert events[-1]["answer"] == answer


@pytest.mark.parametrize(
    ("search_result", "status"),
    [
        ({"articles": [], "error": "Search unavailable"}, "ERROR"),
        ({"articles": [], "message": "No matches"}, "EMPTY"),
    ],
)
def test_news_follow_up_recovers_with_web_search(
    monkeypatch: pytest.MonkeyPatch, search_result: dict, status: str
) -> None:
    news = AsyncMock(return_value=search_result)
    monkeypatch.setattr(search, "search_qdrant_news", news)
    hit = {
        "title": "Price index",
        "body": "Inflation eased.",
        "href": "https://example.test/prices",
    }
    web = AsyncMock(return_value={"results": [hit]})
    monkeypatch.setattr(search, "web_search", web)

    events, prompts = _chat(
        monkeypatch,
        "What about Germany?",
        [
            _route("rag_agent", "Look for German inflation news."),
            RAGSearchPlan(thought_process="news", search_query="German inflation", top_k=2),
            _route("web_search", "Find an external source."),
            WebSearchPlan(thought_process="fallback", search_queries=["Germany price index"]),
            _route("FINISH", "Inflation eased. [Price index](https://example.test/prices)"),
        ],
        history=[{"role": "user", "content": "Find inflation news for France."}],
    )

    assert [e["node"] for e in events if e["type"] == "step"] == [
        "guardrail",
        "supervisor",
        "rag_agent",
        "supervisor",
        "web_search",
        "supervisor",
        "FINISH",
    ]
    assert f"LAST WORKER STATUS: {status}" in prompts[1]
    assert "LAST WORKER STATUS: SUCCESS" in prompts[2]
    assert hit["href"] in prompts[2]
    news.assert_awaited_once_with(
        query="German inflation", topic_filter=None, sentiment_filter=None, top_k=2
    )
    web.assert_awaited_once_with(["Germany price index"])
    assert events[-1]["artifacts"] == {"latest_web_results": [hit]}
    assert hit["body"] in events[-1]["answer"]
    assert hit["href"] in events[-1]["answer"]


def test_guardrail_refusal_ends_the_turn_before_planning(monkeypatch: pytest.MonkeyPatch) -> None:
    refusal = "Please ask about the dashboard."
    events, prompts = _chat(
        monkeypatch,
        "Write a bedtime story.",
        [GuardrailDecision(is_inappropriate=True, refusal_message=refusal)],
    )
    assert not prompts
    assert [e["node"] for e in events if e["type"] == "step"] == ["guardrail", "FINISH"]
    assert events[-1]["answer"] == refusal
    assert events[-1]["artifacts"] == {}
