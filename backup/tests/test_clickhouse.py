"""Exercise the native database commands over HTTP and a temporary shared mount."""

from base64 import b64encode
from collections.abc import Callable
from functools import partial
from pathlib import Path
from zipfile import ZipFile

from backup_clickhouse import backup_clickhouse, restore_clickhouse
from config import ClickHouseConfig
import httpx
from pydantic import SecretStr
import pytest

PASSWORD = SecretStr("test-password")


@pytest.fixture
def config(tmp_path: Path) -> ClickHouseConfig:
    return ClickHouseConfig(
        host="traces", user="backup", database="langfuse_v4", backup_dir=tmp_path / "shared"
    )


def _mock_server(
    monkeypatch: pytest.MonkeyPatch,
    config: ClickHouseConfig,
    objects: int,
    command: Callable[[str, Path], httpx.Response],
) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.host == "traces"
        assert request.url.port == 8123
        token = b64encode(b"backup:test-password").decode()
        assert request.headers["Authorization"] == f"Basic {token}"
        assert "test-password" not in str(request.url)
        params = request.url.params
        assert params["wait_end_of_query"] == "1"
        assert params["default_format"] == "JSONEachRow"
        sql = request.content.decode()
        if sql.startswith("SELECT"):
            assert "system.tables" in sql and params["param_db"] == config.database
            return httpx.Response(200, json={"objects": str(objects)})
        archive = config.backup_dir / params["param_file"]
        assert archive.parent.parent == config.backup_dir
        return command(sql, archive)

    monkeypatch.setattr(
        httpx, "Client", partial(httpx.Client, transport=httpx.MockTransport(handle))
    )


def _write_zip(path: Path) -> None:
    with ZipFile(path, "w") as archive:
        archive.writestr(".backup", "manifest")
        archive.writestr("metadata/langfuse_v4/schema_migrations.sql", "CREATE TABLE ...")


def test_stages_whole_database_and_removes_workspace(
    tmp_path: Path, config: ClickHouseConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def backup(sql: str, archive: Path) -> httpx.Response:
        assert sql == "BACKUP DATABASE `langfuse_v4` TO File({file:String})"
        assert not archive.exists()
        _write_zip(archive)
        return httpx.Response(200, json={"status": "BACKUP_CREATED"})

    _mock_server(monkeypatch, config, 26, backup)
    dest = tmp_path / "staging" / "clickhouse" / "archive.zip"
    assert backup_clickhouse(config=config, password=PASSWORD, out_path=dest) == dest
    with ZipFile(dest) as staged:
        assert "metadata/langfuse_v4/schema_migrations.sql" in staged.namelist()
    assert not list(config.backup_dir.iterdir())


@pytest.mark.parametrize(
    ("status", "error"),
    [
        ("HTTP_ERROR", httpx.HTTPStatusError),
        ("BACKUP_FAILED", RuntimeError),
        ("CREATING_BACKUP", RuntimeError),
        ("BACKUP_CREATED", RuntimeError),  # truncated file despite success response
    ],
)
def test_failed_capture_discards_partial_files(
    tmp_path: Path,
    config: ClickHouseConfig,
    monkeypatch: pytest.MonkeyPatch,
    status: str,
    error: type[Exception],
) -> None:
    def backup(sql: str, archive: Path) -> httpx.Response:
        archive.write_bytes(b"partial")
        archive.with_suffix(".zip.lock").touch()
        return httpx.Response(503 if status == "HTTP_ERROR" else 200, json={"status": status})

    _mock_server(monkeypatch, config, 26, backup)
    dest = tmp_path / "archive.zip"
    with pytest.raises(error):
        backup_clickhouse(config=config, password=PASSWORD, out_path=dest)
    assert not dest.exists()
    assert not list(config.backup_dir.iterdir())


def test_refuse_empty_backup_and_populated_restore(
    tmp_path: Path, config: ClickHouseConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected(sql: str, archive: Path) -> httpx.Response:
        pytest.fail(f"Unexpected ClickHouse command: {sql}")

    _mock_server(monkeypatch, config, 0, unexpected)
    with pytest.raises(RuntimeError, match="no tables or views"):
        backup_clickhouse(config=config, password=PASSWORD, out_path=tmp_path / "empty.zip")
    _mock_server(monkeypatch, config, 1, unexpected)
    with pytest.raises(RuntimeError, match="non-empty"):
        restore_clickhouse(
            config=config, password=PASSWORD, download=lambda _: pytest.fail("Unexpected download")
        )


@pytest.mark.parametrize("status", ["RESTORED", "RESTORE_FAILED"])
def test_restore_never_merges_tables_and_cleans_up(
    config: ClickHouseConfig, monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    def restore(sql: str, archive: Path) -> httpx.Response:
        assert sql == (
            "RESTORE DATABASE `langfuse_v4` FROM File({file:String}) SETTINGS create_table='create'"
        )
        assert archive.is_file()
        return httpx.Response(200, json={"status": status})

    _mock_server(monkeypatch, config, 0, restore)
    if status == "RESTORED":
        restore_clickhouse(config=config, password=PASSWORD, download=_write_zip)
    else:
        with pytest.raises(RuntimeError, match=status):
            restore_clickhouse(config=config, password=PASSWORD, download=_write_zip)
    assert not list(config.backup_dir.iterdir())
