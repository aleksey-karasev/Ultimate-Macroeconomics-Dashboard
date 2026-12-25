"""Apply safe Ruff fixes and formatting to edited Python files in this checkout."""

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
RUFF = ["uvx", "--quiet", "ruff==0.15.14"]


def event_paths(event: object) -> list[str]:
    """Accept a file path or a list of files, optionally nested under tool_input."""
    if not isinstance(event, dict):
        return []
    data = event.get("tool_input", event)
    if not isinstance(data, dict):
        return []
    files = data.get("files")
    if isinstance(files, list):
        return [file for file in files if isinstance(file, str)]
    for key in ("file_path", "filePath", "path"):
        path = data.get(key)
        if isinstance(path, str):
            return [path]
    return []


def format_files(paths: list[str], *, quiet: bool = False) -> int:
    files = []
    for name in paths:
        if not name.endswith(".py"):
            continue
        path = (ROOT / name).resolve()
        if path.suffix != ".py" or not path.is_relative_to(ROOT) or not path.is_file():
            continue
        if {".git", ".venv", "node_modules", "graphify-out"} & set(path.relative_to(ROOT).parts):
            continue
        files.append(str(path))
    if not files:
        return 0
    arguments = ["--force-exclude", "--", *files]
    if quiet:
        arguments.insert(0, "--silent")
    lint = subprocess.run([*RUFF, "check", "--fix", *arguments], cwd=ROOT)
    fmt = subprocess.run([*RUFF, "format", *arguments], cwd=ROOT)
    return lint.returncode or fmt.returncode


if __name__ == "__main__":
    if len(sys.argv) > 1:
        try:
            sys.exit(format_files(sys.argv[1:]))
        except OSError as error:
            sys.exit(str(error))
    # Editor notifications are best-effort. A malformed event or unavailable
    # formatter must not block an edit.
    if not sys.stdin.isatty():
        try:
            format_files(event_paths(json.load(sys.stdin)), quiet=True)
        except (OSError, ValueError, RuntimeError):
            pass
