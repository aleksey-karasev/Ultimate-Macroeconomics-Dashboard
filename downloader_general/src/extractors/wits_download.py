"""Incrementally populate the country network without rebuilding the WDI schema."""

import asyncio
from datetime import date
import logging
from typing import Any

import httpx
import polars as pl
from sqlalchemy import create_engine, inspect
from sqlalchemy.dialects.postgresql import insert

from src.config import WitsConfig
from src.utils import wb_client, wits_client
from src.utils.downloads import log_progress
from src.utils.incremental import group_max, read_rows
from src.utils.schema import _build_metadata

logger = logging.getLogger(__name__)
TABLE = "wits_trade_flows"


class WitsDownloader:
    def __init__(self, sql_uri: str, config: WitsConfig, database_schema: dict[str, Any]) -> None:
        self.sql_uri = sql_uri
        self.config = config
        self.metadata, _ = _build_metadata(database_schema, "wits")

    def needs_backfill(self) -> bool:
        """Older volumes have a completed WDI import but no trade table."""
        engine = create_engine(self.sql_uri)
        try:
            inspector = inspect(engine)
            return not inspector.has_table(TABLE) and inspector.has_table("world_bank_countries")
        finally:
            engine.dispose()

    async def _fetch(
        self, countries: set[str], latest: dict[tuple[str], int], end: int
    ) -> list[pl.DataFrame]:
        semaphore = asyncio.Semaphore(self.config.max_parallel_reporters)
        async with httpx.AsyncClient(timeout=wb_client.DEFAULT_TIMEOUT) as client:

            async def fetch(exporter: str) -> pl.DataFrame:
                start = max(self.config.start_year, latest.get((exporter,), 0) + 1)
                if start > end:
                    return pl.DataFrame()
                async with semaphore:
                    frame = await wb_client.call_with_retries(
                        operation_name=f"WITS exports {exporter} {start}-{end}",
                        request_coro_factory=lambda: wits_client.fetch_exports(
                            client, exporter, countries, start, end
                        ),
                        retry_delay_seconds=5,
                        max_retries=5,
                    )
                if frame is None:
                    raise RuntimeError(f"WITS exports failed for {exporter}")
                return frame

            tasks = [fetch(code) for code in sorted(countries)]
            frames = []
            for pending in log_progress(
                asyncio.as_completed(tasks), label="WITS reporters", total=len(tasks)
            ):
                frame = await pending
                if not frame.is_empty():
                    frames.append(frame)
            return frames

    def update(self) -> None:
        """Commit a complete batch atomically, including table creation on the first run."""
        rows = read_rows(self.sql_uri, "world_bank_countries", ["id", "aggregate"])
        countries = {row["id"] for row in rows or [] if row["aggregate"] is False}
        if not countries:
            raise RuntimeError("WITS needs a populated World Bank country catalogue")
        latest = group_max(self.sql_uri, TABLE, ["exporter"], "year") or {}
        frames = asyncio.run(self._fetch(countries, latest, date.today().year - 1))
        if not frames:
            if not latest:
                raise RuntimeError("WITS returned no bilateral trade flows for the initial import")
            return

        engine = create_engine(self.sql_uri)
        try:
            with engine.begin() as conn:
                self.metadata.create_all(conn)
                stmt = insert(self.metadata.tables[TABLE]).on_conflict_do_nothing()
                for frame in frames:
                    conn.execute(stmt, frame.to_dicts())
        finally:
            engine.dispose()
        logger.info("WITS: processed %d bilateral flows", sum(f.height for f in frames))

    def run(self) -> None:
        self.update()
