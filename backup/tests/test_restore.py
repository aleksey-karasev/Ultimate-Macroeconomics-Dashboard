"""Tests for manual cloud backup recovery."""

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from config import BackupConfig, BackupServiceConfig, ClickHouseConfig
from pydantic import SecretStr
import pytest
import restore


def test_clickhouse_cli_downloads_from_the_clickhouse_subdirectory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = BackupServiceConfig(backup=BackupConfig(rclone_remote="remote", rclone_path="backups"))
    password = SecretStr("test-secret")
    monkeypatch.setattr(restore, "load_config", lambda _: config)
    monkeypatch.setattr(
        restore, "get_settings", lambda: SimpleNamespace(clickhouse_password=password)
    )
    rclone = Mock()
    monkeypatch.setattr(restore, "_rclone", rclone)
    dest = tmp_path / "shared" / "database.zip"

    def restore_zip(
        *, config: ClickHouseConfig, password: SecretStr, download: Callable[[Path], None]
    ) -> None:
        assert config.database == "default"
        assert password.get_secret_value() == "test-secret"
        download(dest)

    monkeypatch.setattr(restore, "restore_clickhouse", restore_zip)
    filename = "default_2026-07-04T12-30-00Z.zip"
    restore.main(["--clickhouse", filename])
    rclone.assert_called_once_with(
        config.backup.rclone_config_path,
        "copyto",
        f"remote:backups/clickhouse/{filename}",
        str(dest),
    )


@pytest.mark.parametrize("filename", ["../old.zip", "/root.zip", "foo\\bar.zip", "traces.dump"])
def test_clickhouse_rejects_paths_and_non_zip_names(filename: str) -> None:
    with pytest.raises(SystemExit, match="ZIP filename"):
        restore._restore_clickhouse(filename, BackupServiceConfig())


def test_qdrant_recovery_mounts_snapshot_and_stops_live_server(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    snapshot = "full-snapshot-test.snapshot"
    local = Path("_container_data/restore") / snapshot
    config = SimpleNamespace(
        backup=SimpleNamespace(
            rclone_config_path="_container_data/rclone.conf",
            rclone_remote="remote",
            rclone_path="backups",
        )
    )
    monkeypatch.setattr(restore, "load_config", lambda _: config)
    monkeypatch.setattr(restore, "_download", lambda *args: local)

    restore._restore_qdrant(snapshot, local.parent)
    output = capsys.readouterr().out

    assert "docker compose stop app agent vector_db" in output
    assert f"$(pwd)/_container_data/backup/restore/{snapshot}" in output
    assert f"/qdrant/snapshots/{snapshot}:ro" in output
    assert "docker cp" not in output
