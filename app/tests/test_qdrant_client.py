"""Check news browsing and similarity search with a small in-memory Qdrant collection."""

from collections.abc import Iterator
from contextlib import closing
import runpy
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

from core import app_logging
import pytest
import qdrant_client
from qdrant_client import QdrantClient, models

COLLECTION = "actually_relevant"


def _article(index: int, vector: list[float], topic: str, sentiment: str) -> models.PointStruct:
    return models.PointStruct(
        id=str(UUID(int=index)),
        vector=vector,
        payload={
            "article": {"title": f"Report {index}", "text": "Full article text"},
            "topic": topic,
            "sentiment": sentiment,
        },
    )


@pytest.fixture
def news(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    with closing(QdrantClient(":memory:")) as client:
        client.create_collection(
            COLLECTION, vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE)
        )
        client.upsert(
            COLLECTION,
            points=[
                _article(1, [1.0, 0.0], "Economy", "positive"),
                _article(2, [1.0, 0.1], "Economy", "negative"),
                _article(3, [1.0, 0.2], "Politics", "positive"),
                _article(4, [0.8, 0.6], "Economy", "positive"),
                _article(5, [0.0, 1.0], "Economy", "positive"),
            ],
        )
        # The reader builds its default client at import time. Keep that client
        # local without leaving a closed connection in the module cache.
        monkeypatch.setattr(qdrant_client, "QdrantClient", Mock(return_value=client))
        monkeypatch.setattr(app_logging, "log_vector_query", Mock())
        yield SimpleNamespace(**runpy.run_module("core.qdrant_client"))


@pytest.mark.parametrize("with_vectors", [False, True])
def test_scroll_reads_every_page_once_and_only_fetches_requested_vectors(
    news: SimpleNamespace, with_vectors: bool
) -> None:
    assert news.is_qdrant_available()
    assert news.list_collections() == [COLLECTION]
    points = news.scroll_collection(COLLECTION, page_limit=2, with_vectors=with_vectors)
    assert len(points) == 5
    assert {p.payload["article"]["title"] for p in points} == {f"Report {i}" for i in range(1, 6)}
    assert all((p.vector is not None) == with_vectors for p in points)


def test_related_articles_filter_before_ranking_and_exclude_selected_item(
    news: SimpleNamespace,
) -> None:
    selected = news.get_point(COLLECTION, str(UUID(int=1)), with_vector=True)
    assert selected.vector == [1.0, 0.0]
    hits = news.find_nearest_embeddings(
        COLLECTION,
        selected.vector,
        exclude_point_id=selected.id,
        exact_match_filter={"topic": "Economy", "sentiment": "positive"},
        return_payload_fields=["article.title"],
        limit=1,
    )
    [hit] = hits
    assert hit.id == str(UUID(int=4))
    assert hit.score == pytest.approx(0.8)
    assert hit.payload == {"article": {"title": "Report 4"}}
    assert hit.vector is None


def test_unavailable_collection_returns_empty_results(news: SimpleNamespace) -> None:
    assert news.get_point(COLLECTION, str(UUID(int=99))) is None
    assert news.scroll_collection("missing") == []
    assert news.find_nearest_embeddings("missing", [1.0, 0.0]) == []


def test_failed_second_page_does_not_expose_a_partial_collection(news: SimpleNamespace) -> None:
    client = Mock(spec=QdrantClient)
    client.scroll.side_effect = [([models.Record(id=1)], 2), TimeoutError("page unavailable")]
    assert news.scroll_collection(COLLECTION, client=client, page_limit=1) == []
    assert client.scroll.call_args.kwargs["offset"] == 2
