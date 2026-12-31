"""Exercise news ranking and failure reporting without network or model calls."""

import asyncio
from contextlib import closing
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, MagicMock

from agent.graph import MacroAgentGraph
from agent.schemas import AgentState, RAGSearchPlan
from agent.workers.search import RAGAgent
import pytest
from qdrant_client import QdrantClient, models

from agent import tools


def _client(monkeypatch: pytest.MonkeyPatch, collections: dict, *, legacy: bool = False) -> None:
    method = "search" if legacy else "query_points"
    client = MagicMock(spec=["get_collections", method])
    client.get_collections.return_value.collections = [
        SimpleNamespace(name=name) for name in collections
    ]

    def search(*, collection_name: str, limit: int, **kwargs):
        scores = collections[collection_name]
        if scores is None:
            raise RuntimeError("unavailable")
        hits = [
            SimpleNamespace(score=score, payload={"article": {"title": str(score)}})
            for score in scores[:limit]
        ]
        return hits if legacy else SimpleNamespace(points=hits)

    getattr(client, method).side_effect = search
    monkeypatch.setattr(tools, "_get_qdrant_client", lambda: client)


@pytest.mark.parametrize("legacy", [False, True])
def test_global_best_hits_can_come_from_one_collection(
    monkeypatch: pytest.MonkeyPatch, legacy: bool
) -> None:
    _client(
        monkeypatch,
        {
            "politics_positive_webhose": [0.2],
            "politics_negative_webhose": [1.0],  # excluded by the sentiment filter
            "actually_relevant": [0.9, 0.8, 0.7, 0.6],
            "world_bank": [0.1],
        },
        legacy=legacy,
    )
    result = tools._sync_qdrant_search([1.0], "Politics", "positive", top_k=3)
    assert [a["score"] for a in result["articles"]] == [0.9, 0.8, 0.7]


def test_economy_topic_uses_the_configured_webhose_spelling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    topic = "Economy, Business and Finance"
    monkeypatch.setattr(tools, "get_news_topics", lambda: [topic, "Politics"])
    with closing(QdrantClient(":memory:")) as client:
        monkeypatch.setattr(tools, "_get_qdrant_client", lambda: client)
        # Match the collection name written by NewsDownloader._collection_name_for.
        name = "economy _business_and_finance_positive_webhose"
        client.create_collection(
            name, vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE)
        )
        point = models.PointStruct(
            id=1, vector=[1.0, 0.0], payload={"article": {"title": "GDP", "thread": None}}
        )
        client.upsert(name, points=[point])
        result = tools._sync_qdrant_search(
            [1.0, 0.0], "Economy Business and Finance", None, top_k=2
        )
        assert [a["title"] for a in result["articles"]] == ["GDP"]


@pytest.mark.parametrize(
    ("collections", "status"),
    [
        ({"world_bank": None, "actually_relevant": None}, "ERROR"),
        ({"world_bank": [], "actually_relevant": []}, "EMPTY"),
        ({"world_bank": None, "actually_relevant": [0.8]}, "SUCCESS"),
    ],
)
def test_rag_distinguishes_unavailable_from_empty_and_partial_results(
    monkeypatch: pytest.MonkeyPatch, collections: dict, status: str
) -> None:
    _client(monkeypatch, collections)
    monkeypatch.setattr(tools, "_get_embedding", AsyncMock(return_value=[1.0]))
    plan = RAGSearchPlan(thought_process="...", search_query="inflation")
    llm = MagicMock()
    llm.with_structured_output.return_value.ainvoke = AsyncMock(return_value=plan)
    state = cast(AgentState, MacroAgentGraph._build_initial_state("Find news", []))
    result = asyncio.run(RAGAgent(llm).ainvoke(state))
    assert result["last_worker_status"] == status
    if status == "SUCCESS":
        assert result["artifacts"]["latest_rag_results"][0]["score"] == 0.8
