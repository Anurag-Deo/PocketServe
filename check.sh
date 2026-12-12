#!/usr/bin/env bash
# Runs every check the repository defines: formatting, lint, types, unit tests.
set -euo pipefail
cd "$(dirname "$0")"
uv run ruff format --check .
uv run ruff check .
uv run pyright
uv run pytest
