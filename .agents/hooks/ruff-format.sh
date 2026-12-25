#!/bin/sh
# Accept explicit file paths or pass an editor's JSON event through stdin.
exec python3 "$(dirname "$0")/ruff_format.py" "$@"
