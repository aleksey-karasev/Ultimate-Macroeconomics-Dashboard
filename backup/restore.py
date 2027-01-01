"""Restore helper for cloud backups (manual, run on demand).

Run inside the backup container so it has ``rclone`` + ``pg_restore`` + the
mounted ``rclone.conf`` + the database credentials, e.g.::

    docker compose run --rm backup python restore.py --list
    docker compose run --rm backup python restore.py --postgres macro_2026-07-04T12-00-00Z.dump
    docker compose run --rm backup python restore.py --qdrant <name>.snapshot
    docker compose run --rm backup python restore.py --clickhouse default_2026-07-04T12-00-00Z.zip

ClickHouse restore requires an empty database. Postgres restore is automated
(``pg_restore --clean --if-exists``). A Qdrant
*full* snapshot cannot be recovered into a live instance with a single API
call, so this tool downloads the snapshot and prints the exact restart-based
recovery steps.
"""

import argparse
import logging
import os
from pathlib import Path
import re
import subprocess
import sys

from backup_clickhouse import restore_clickhouse
from config import BackupServiceConfig, load_config
from settings import get_settings

CONFIG_PATH = Path("config.yaml")

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("restore")


def _rclone(config_path: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["rclone", "--config", config_path, *args], check=True, capture_output=True, text=True
    )


def _list(config_path: str, remote: str, remote_path: str) -> None:
    out = _rclone(config_path, "lsf", "-R", f"{remote}:{remote_path}")
    print(out.stdout or "(no files found)")


def _download(config_path: str, remote: str, remote_src: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s:%s -> %s", remote, remote_src, dest)
    _rclone(config_path, "copyto", f"{remote}:{remote_src}", str(dest))
    return dest


def _restore_clickhouse(file_name: str, config: BackupServiceConfig) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*\.zip", file_name):
        raise SystemExit("Pass the ClickHouse ZIP filename without a directory.")
    backup = config.backup

    def download(dest: Path) -> None:
        _download(
            backup.rclone_config_path,
            backup.rclone_remote,
            f"{backup.rclone_path}/clickhouse/{file_name}",
            dest,
        )

    restore_clickhouse(
        config=config.clickhouse, password=get_settings().clickhouse_password, download=download
    )


def _restore_postgres(file_name: str, download_dir: Path) -> None:
    config = load_config(CONFIG_PATH)
    settings = get_settings()
    backup = config.backup
    database = settings.postgres_db or config.postgres.database
    if not database:
        raise SystemExit("No Postgres database name (set POSTGRES_DB or postgres.database).")

    local = _download(
        backup.rclone_config_path,
        backup.rclone_remote,
        f"{backup.rclone_path}/postgres/{file_name}",
        download_dir / file_name,
    )
    env = {**os.environ, "PGPASSWORD": settings.postgres_password}
    cmd = [
        "pg_restore",
        "--clean",
        "--if-exists",
        "--no-owner",
        "--host",
        config.postgres.host,
        "--port",
        str(config.postgres.port),
        "--username",
        settings.postgres_user,
        "--dbname",
        database,
        str(local),
    ]
    logger.warning(
        "Restoring Postgres database %r from %s (this overwrites data!)", database, local
    )
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        # pg_restore often exits non-zero on benign "does not exist" notices with
        # --clean; surface stderr so the operator can judge.
        logger.error("pg_restore exited %s:\n%s", result.returncode, result.stderr.strip())
        raise SystemExit(result.returncode)
    logger.info("Postgres restore complete.")


def _host_snapshot_path(local: Path) -> str:
    """Translate the backup container's bind-mounted path to its host equivalent."""
    container_path = local if local.is_absolute() else Path.cwd() / local
    try:
        relative = container_path.relative_to(Path.cwd() / "_container_data")
    except ValueError:
        return str(container_path)
    return f"$(pwd)/_container_data/backup/{relative.as_posix()}"


def _restore_qdrant(file_name: str, download_dir: Path) -> None:
    config = load_config(CONFIG_PATH)
    backup = config.backup
    local = _download(
        backup.rclone_config_path,
        backup.rclone_remote,
        f"{backup.rclone_path}/qdrant/{file_name}",
        download_dir / file_name,
    )
    host_snapshot = _host_snapshot_path(local)
    print(
        f"""
Downloaded Qdrant full snapshot to: {local}

A full-storage snapshot is restored by recovering it into Qdrant's storage at
startup (there is no single live-instance API call for a *full* snapshot).
Run these commands from the repository root (brief Qdrant downtime):

  1. Stop writers and the running Qdrant server so its storage cannot change:
       docker compose stop app agent vector_db

  2. Recover into storage with a one-off Qdrant container. The snapshot is
     mounted directly from the host, and the named storage volume is shared:
       docker compose run --rm \\
         --volume "{host_snapshot}:/qdrant/snapshots/{file_name}:ro" \\
         --entrypoint ./qdrant vector_db \\
         --storage-snapshot /qdrant/snapshots/{file_name}

  3. Bring the stack back up:
       docker compose up -d

See https://qdrant.tech/documentation/concepts/snapshots/ for details.
"""
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Restore Postgres, Qdrant or ClickHouse backups.")
    parser.add_argument("--list", action="store_true", help="List available backups on the remote.")
    parser.add_argument("--postgres", metavar="FILE", help="Postgres dump file name to restore.")
    parser.add_argument("--qdrant", metavar="FILE", help="Qdrant snapshot file name to restore.")
    parser.add_argument(
        "--clickhouse",
        metavar="FILE",
        help="Restore a ZIP into an empty Langfuse ClickHouse database.",
    )
    parser.add_argument(
        "--download-dir",
        default="_container_data/restore",
        help="Download directory for Postgres and Qdrant (default: _container_data/restore).",
    )
    args = parser.parse_args(argv)

    config = load_config(CONFIG_PATH)
    backup = config.backup
    if not backup.rclone_remote:
        raise SystemExit("backup.rclone_remote is empty; nothing to restore from.")

    download_dir = Path(args.download_dir)

    if args.list:
        _list(backup.rclone_config_path, backup.rclone_remote, backup.rclone_path)
        return
    if args.postgres:
        _restore_postgres(args.postgres, download_dir)
    if args.qdrant:
        _restore_qdrant(args.qdrant, download_dir)
    if args.clickhouse:
        _restore_clickhouse(args.clickhouse, config)
    if not (args.postgres or args.qdrant or args.clickhouse):
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
