"""Tests for the single-run orchestration and the loop's error swallowing."""

from pathlib import Path
from unittest.mock import Mock

import backup_runner
from config import BackupConfig, BackupServiceConfig, PostgresConfig, QdrantConfig
import pytest
from settings import Settings


def _settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("POSTGRES_USER", "main")
    monkeypatch.setenv("POSTGRES_PASSWORD", "pw")
    monkeypatch.setenv("POSTGRES_DB", "macro")
    monkeypatch.setenv("QDRANT__SERVICE__API_KEY", "k")
    monkeypatch.setenv("LANGFUSE_CLICKHOUSE_PASSWORD", "clickhouse-test-secret")
    return Settings()  # populated from env


def _config(tmp_path: Path, **backup_overrides: object) -> BackupServiceConfig:
    rclone_conf = tmp_path / "rclone.conf"
    rclone_conf.write_text("[s3remote]\ntype = local\n", encoding="utf-8")
    defaults: dict[str, object] = {
        "enabled": True,
        "rclone_remote": "s3remote",
        "rclone_path": "macro-backups",
        "rclone_config_path": str(rclone_conf),
        "staging_dir": str(tmp_path / "staging"),
        "retention_days": 7,
    }
    defaults.update(backup_overrides)
    return BackupServiceConfig(
        postgres=PostgresConfig(host="db", port=5432, database="macro"),
        qdrant=QdrantConfig(host="vector_db", port=6333),
        backup=BackupConfig.model_validate(defaults),
    )


def _patch_steps(monkeypatch: pytest.MonkeyPatch, calls: list[str]) -> None:
    monkeypatch.setattr(
        backup_runner, "dump_postgres", lambda **kw: calls.append("dump") or kw["out_path"]
    )
    monkeypatch.setattr(
        backup_runner, "snapshot_qdrant", lambda **kw: calls.append("snapshot") or Path("snap")
    )
    monkeypatch.setattr(
        backup_runner,
        "backup_clickhouse",
        lambda **kw: calls.append("clickhouse") or kw["out_path"],
    )
    monkeypatch.setattr(backup_runner.rclone_runner, "upload", lambda **kw: calls.append("upload"))
    monkeypatch.setattr(backup_runner.rclone_runner, "prune", lambda **kw: calls.append("prune"))


def test_run_backup_once_calls_steps_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    _patch_steps(monkeypatch, calls)
    backup_runner.run_backup_once(_config(tmp_path), _settings(monkeypatch))
    assert calls == ["dump", "snapshot", "clickhouse", "upload", "prune"]


def test_clickhouse_failure_cleans_staging_and_skips_upload_and_prune(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    settings = _settings(monkeypatch)
    calls: list[str] = []
    _patch_steps(monkeypatch, calls)
    timestamp = "2026-07-04T12-30-00Z"
    monkeypatch.setattr(backup_runner, "utc_timestamp", lambda: timestamp)
    staging = Path(config.backup.staging_dir)

    def fail(**_kwargs: object) -> None:
        staging.mkdir()
        (staging / "partial").touch()
        raise RuntimeError("ClickHouse failed")

    capture = Mock(side_effect=fail)
    monkeypatch.setattr(backup_runner, "backup_clickhouse", capture)
    with pytest.raises(RuntimeError, match="ClickHouse failed"):
        backup_runner.run_backup_once(config, settings)

    assert settings.clickhouse_password.get_secret_value() == "clickhouse-test-secret"
    assert "clickhouse-test-secret" not in repr(settings)
    capture.assert_called_once_with(
        config=config.clickhouse,
        password=settings.clickhouse_password,
        out_path=staging / "clickhouse" / f"default_{timestamp}.zip",
    )
    assert calls == ["dump", "snapshot"]
    assert not staging.exists()


def test_run_backup_once_skips_when_no_remote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    _patch_steps(monkeypatch, calls)
    backup_runner.run_backup_once(_config(tmp_path, rclone_remote=""), _settings(monkeypatch))
    assert calls == []  # nothing dumped/uploaded without a configured remote


def test_run_backup_once_skips_when_rclone_conf_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    _patch_steps(monkeypatch, calls)
    backup_runner.run_backup_once(
        _config(tmp_path, rclone_config_path=str(tmp_path / "nope.conf")),
        _settings(monkeypatch),
    )
    assert calls == []


def test_run_backup_once_propagates_step_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(**_kw: object) -> Path:
        raise RuntimeError("pg_dump exploded")

    monkeypatch.setattr(backup_runner, "dump_postgres", boom)
    with pytest.raises(RuntimeError, match="pg_dump exploded"):
        backup_runner.run_backup_once(_config(tmp_path), _settings(monkeypatch))


def test_safe_run_swallows_exceptions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import main

    def boom(_config: object, _settings: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(main, "run_backup_once", boom)
    # Must not raise — the scheduler loop relies on this.
    main._safe_run(_config(tmp_path), _settings(monkeypatch))
