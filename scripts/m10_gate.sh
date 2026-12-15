#!/usr/bin/env bash
# M10 agent gate: wheel builds, imports without acados, docs build has no warnings.
set -euo pipefail
cd "$(dirname "$0")/.."

uv build
docker run --rm -v "$PWD/dist":/dist python:3.12-slim bash -c \
  "pip install -q /dist/*.whl && python -c 'import safefilter; print(safefilter.__version__)'"
uv run --extra docs zensical build
