"""Native, synchronous ClickHouse backups of the entire Langfuse database."""

from collections.abc import Callable, Generator
from contextlib import contextmanager
import logging
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import is_zipfile

from config import ClickHouseConfig
import httpx
from pydantic import SecretStr

logger = logging.getLogger(__name__)


def _client(config: ClickHouseConfig, password: SecretStr) -> httpx.Client:
    return httpx.Client(
        base_url=f"http://{config.host}:{config.port}",
        auth=(config.user, password.get_secret_value()),
        params={"wait_end_of_query": "1", "default_format": "JSONEachRow"},
        timeout=httpx.Timeout(3600.0, connect=15.0),
        trust_env=False,
    )


def _object_count(client: httpx.Client, database: str) -> int:
    """Include ordinary and materialized views in the empty-database check."""
    response = client.post(
        "/",
        content="SELECT count() AS objects FROM system.tables WHERE database = {db:String}",
        params={"param_db": database},
    )
    response.raise_for_status()
    return int(response.json()["objects"])


@contextmanager
def _shared_archive(root: Path) -> Generator[Path, None, None]:
    """Give ClickHouse a private workspace for its ZIP and temporary lock file."""
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as directory:
        # In Compose, backup runs as root and langfuse_clickhouse as 101:101.
        # Leave the parent mount and other transfers' permissions untouched.
        if os.geteuid() == 0:
            os.chown(directory, 101, 101)
        yield Path(directory) / "database.zip"


def _execute(client: httpx.Client, sql: str, archive: Path, expected: str) -> None:
    # File() resolves relative to /var/lib/clickhouse/backups on the server.
    relative = f"{archive.parent.name}/{archive.name}"
    response = client.post("/", content=sql, params={"param_file": relative})
    response.raise_for_status()
    status = response.json()["status"]
    if status != expected:
        raise RuntimeError(f"ClickHouse returned {status!r}, expected {expected}")


def backup_clickhouse(*, config: ClickHouseConfig, password: SecretStr, out_path: Path) -> Path:
    """Stage a complete database archive only after ClickHouse finishes writing it."""
    with _client(config, password) as client:
        count = _object_count(client, config.database)
        if not count:
            raise RuntimeError(f"ClickHouse database {config.database!r} has no tables or views")
        logger.info("Backing up ClickHouse database %s (%d objects)", config.database, count)
        with _shared_archive(config.backup_dir) as archive:
            _execute(
                client,
                f"BACKUP DATABASE `{config.database}` TO File({{file:String}})",
                archive,
                "BACKUP_CREATED",
            )
            if archive.is_symlink() or not archive.is_file() or not is_zipfile(archive):
                raise RuntimeError(
                    "Missing or invalid ClickHouse ZIP; check the shared backup mount"
                )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(archive, out_path)
    logger.info("ClickHouse backup complete -> %s (%s bytes)", out_path, out_path.stat().st_size)
    return out_path


def restore_clickhouse(
    *, config: ClickHouseConfig, password: SecretStr, download: Callable[[Path], None]
) -> None:
    """Restore into an empty database. Check before downloading a potentially large ZIP."""
    with _client(config, password) as client:
        if _object_count(client, config.database):
            raise RuntimeError(
                f"Refusing to restore into non-empty ClickHouse database {config.database!r}"
            )
        with _shared_archive(config.backup_dir) as archive:
            download(archive)
            if os.geteuid() == 0:
                os.chown(archive, 101, 101, follow_symlinks=False)
            # Also reject tables created between the preflight and the restore.
            _execute(
                client,
                f"RESTORE DATABASE `{config.database}` FROM File({{file:String}}) "
                "SETTINGS create_table='create'",
                archive,
                "RESTORED",
            )
    logger.info("ClickHouse restore complete: %s", config.database)
