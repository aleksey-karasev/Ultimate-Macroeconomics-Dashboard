"""Run CI's quality checks in each selected service's own uv environment."""

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
CHECKS = (
    ("lock", ["uv", "lock", "--check"]),
    ("format", ["uv", "run", "--frozen", "ruff", "format", "--check", "."]),
    ("lint", ["uv", "run", "--frozen", "ruff", "check", "."]),
    ("types", ["uv", "run", "--frozen", "ty", "check", "."]),
    ("tests", ["uv", "run", "--frozen", "pytest"]),
)


def main() -> int:
    services = sorted(
        path.parent.name
        for path in ROOT.glob("*/pyproject.toml")
        if not path.parent.is_symlink() and (path.parent / "uv.lock").is_file()
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("services", nargs="*", help=", ".join(services))
    parser.add_argument("--all", action="store_true", help="check all services")
    args = parser.parse_args()
    if args.all and args.services:
        parser.error("use either --all or explicit service names")
    selected = services if args.all else list(dict.fromkeys(args.services))
    if not selected:
        parser.error("specify service names or --all")
    for name in selected:
        if name not in services:
            parser.error(f"unknown service {name!r}. Choose from {', '.join(services)}")

    failures = []
    for name in selected:
        for step, command in CHECKS:
            print(f"\n[{name}] {' '.join(command)}", flush=True)
            result = subprocess.run(command, cwd=ROOT / name)
            if result.returncode:
                failures.append(f"{name}/{step}")
    if failures:
        print("Failed checks:", ", ".join(failures), file=sys.stderr)
        return 1
    print("All checks passed for", ", ".join(selected))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except FileNotFoundError:
        sys.exit("Install uv to run the service checks.")
