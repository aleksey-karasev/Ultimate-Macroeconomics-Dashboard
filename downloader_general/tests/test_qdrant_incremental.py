"""Incremental Qdrant writes and deduplication against the in-memory client."""

from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import pytest
from qdrant_client import QdrantClient, models
from src.core.qdrant_uploader import (
    QdrantEmbeddingUploaderMixin,
    ensure_collection,
    existing_payload_values,
)


@pytest.fixture
def client() -> Iterator[QdrantClient]:
    db = QdrantClient(":memory:")
    try:
        yield db
    finally:
        db.close()


def _seed(client: QdrantClient, payloads: list[dict[str, Any]]) -> None:
    ensure_collection(client, "c", 2)
    client.upsert(
        collection_name="c",
        points=[
            models.PointStruct(id=i, vector=[1.0, 0.0], payload=payload)
            for i, payload in enumerate(payloads)
        ],
    )


def test_existing_payload_values_top_level_key(client: QdrantClient) -> None:
    _seed(client, [{"archive_name": "a1"}, {"archive_name": "a2"}])
    assert existing_payload_values(client, "c", "archive_name") == {"a1", "a2"}


def test_existing_payload_values_nested_key(client: QdrantClient) -> None:
    _seed(client, [{"article": {"id": "x"}}, {"article": {"id": "y"}}])
    assert existing_payload_values(client, "c", "article.id") == {"x", "y"}


def test_existing_payload_values_missing_collection_is_empty(client: QdrantClient) -> None:
    assert existing_payload_values(client, "nope", "archive_name") == set()


def test_ensure_collection_preserves_existing_points(client: QdrantClient) -> None:
    _seed(client, [{"archive_name": "original"}])
    ensure_collection(client, "c", 2)
    assert existing_payload_values(client, "c", "archive_name") == {"original"}


def test_upsert_collections_ensures_and_skips_empty(client: QdrantClient) -> None:
    mixin = QdrantEmbeddingUploaderMixin()
    mixin.qdrant_client = client
    mixin.openai_model_dimensions = 1536
    entries = [{"article": {"text": "t"}}]
    with patch.object(mixin, "_embed_and_upsert") as embed:
        mixin.upsert_collections({"c1": entries, "c2": []})

    embed.assert_called_once_with("c1", entries)
    assert client.collection_exists("c1")
    assert not client.collection_exists("c2")
