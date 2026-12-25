"""Build and query the dashboard's code graph without installing editor integrations."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
GRAPH = ROOT / "graphify-out" / "graph.json"
CLI = ["uvx", "--python", "3.12", "--from", "graphifyy==0.9.133", "graphify"]
LOOKUPS = (
    "query",
    "explain",
    "path",
    "affected",
    "def",
    "callers",
    "callees",
    "chain",
    "importers",
    "tests",
    "outline",
    "god-nodes",
    "cycles",
)


def graphify(*args: str) -> None:
    # Keep outputs in this checkout and leave user-installed skills untouched.
    env = dict(os.environ, GRAPHIFY_OUT=GRAPH.parent.name, GRAPHIFY_NO_AUTO_REFRESH="1")
    subprocess.run([*CLI, *args], cwd=ROOT, env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["build", "update", *LOOKUPS])
    parser.add_argument("args", nargs=argparse.REMAINDER, help="Graphify lookup arguments")
    options = parser.parse_args()
    if options.command in {"build", "update"}:
        if options.args:
            parser.error("build and update take no arguments")
        # Extract reuses the manifest unless a full rescan was requested.
        force = ["--force"] if options.command == "build" else []
        graphify("extract", ".", "--code-only", *force)
        graphify("cluster-only", ".", "--no-label")
    else:
        if not GRAPH.is_file():
            parser.error(f"Missing {GRAPH.name}. Run {sys.argv[0]} build first.")
        graphify(options.command, *options.args)


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError:
        sys.exit("Install uv to run the pinned Graphify CLI with uvx.")
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
