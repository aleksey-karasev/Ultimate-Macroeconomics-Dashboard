---
name: qdrant-rag
description: Trace and change dashboard news ingestion, Qdrant collections, chunking, embeddings and analyst retrieval. Use for missing articles, duplicate chunks or mismatched search results.
---

# Trace news from ingestion to retrieval

Follow one article through the writer, both readers and the final ranked results. Use offline fixtures and fake clients for development. No editor plugin is required.

1. **Collection selection.** Webhose uses `{topic}_{sentiment}_webhose`. Check the normalization in `downloader_general/src/extractors/github_download.py` against `_make_collection_name` in `agent/agent/tools.py`. The curated `actually_relevant` and `world_bank` collections enter filtered searches through `ALWAYS_SEARCH_COLLECTION_PREFIXES`. The dashboard lists collections directly via `app/core/qdrant_client.py`.
2. **Payload and vector shape.** Inspect `downloader_general/src/core/qdrant_uploader.py`. Preserve nested `article` fields, including `text`, `title`, `url`, `published` and `thread.site`, plus top-level `topic`, `sentiment` and `date`. Check chunk overlap, part labels, the configured embedding model, dimensions and cosine distance against both readers.
3. **Incremental writes.** Confirm the deduplication key survives chunking. `upsert_collections` expects prefiltered new documents. `upload_collections` recreates collections and is destructive. Keep live diagnostics read-only and avoid printing credentials, full documents or raw vectors.
4. **Read path.** Check `_sync_qdrant_search` for target collections, per-collection limits, logged failures and merged scores. Compare with `app/pages/15_news.py` and its Qdrant calls. A collection visible in the dashboard can still be excluded by an analyst filter.

Run focused tests from `downloader_general/` and cover any changed filtering or ranking in the affected reader's suite.

```sh
uv run --frozen pytest tests/test_qdrant_incremental.py tests/test_wb_articles_chunking.py tests/test_actually_relevant_parsing.py
```
