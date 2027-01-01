---
name: add-data-source
description: Add or change a tabular economic data source, indicator or ticker in the bulk, incremental and on-demand ingestion paths. Use for Postgres-backed dashboard datasets.
---

# Extend tabular ingestion

Choose the smallest change that serves the request. For an existing source, check its `_container_data/_configs/*_download_config.json` first. Changing a catalogue does not rerun initial ingestion on a populated stack. Check how that source's `update()` handles new items or use its existing `/ingest` path when a live import is requested.

## Bulk and scheduled data

1. Define the stable key, units, frequency, null handling and regional IDs. For new tables update `_container_data/database_schema.yaml`, including foreign keys. Match the Polars casts in `downloader_general/src/utils/schema.py` and write referenced metadata first.
2. Follow a similar extractor in `downloader_general/src/extractors/`. Keep HTTP parsing in `src/utils/` and validate new settings in `src/config.py` and `src/settings.py`. Use small recorded responses for tests.
3. For a new source register matching keys in `INGEST_ORDER` and `build_downloaders` in `downloader_general/main.py` and `scheduler.sources` in `_container_data/config.yaml`. Initial `run()` failures must prevent a completion marker. Scheduled `update()` must tolerate repeated input and preserve history. Use `src/utils/incremental.py` for watermarks.
4. Plan the upgrade for existing volumes separately. Schema bootstrap can drop tables. Do not clear the ingestion marker or reset databases as a test shortcut.

## Consumers and checks

- For on-demand support align `downloader_extra/schema.py`, `main.py` dispatch and the per-source client with `DownloadPlan` in `agent/agent/schemas.py` and `DownloaderAgent._build_payload` in `agent/agent/workers/data.py`. Match identifiers, validation and the `already_downloaded` response. Review routing prompts and tests.
- Add read-only queries in `app/core/postgres_client.py` for dashboard data. For new UI paths update the deterministic fixtures in `scripts/seed_test_data.py` and the corresponding browser test.
- Test missing values, upstream errors, first load, repeated updates and new observations. Start with `downloader_general/tests/test_initial_ingest.py`, `test_incremental.py` and `test_scheduler.py`, then run checks for each changed service.
