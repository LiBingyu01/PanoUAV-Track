#!/usr/bin/env bash
set -euo pipefail
GASA_REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
GASA_PROJECT_ROOT="$(cd -- "$GASA_REPO_DIR/../../.." && pwd)"
GASA_PYTHON_BIN="${GASA_PYTHON:-$GASA_PROJECT_ROOT/results/LAPS/runtime_env/bin/python}"
cd -- "$GASA_REPO_DIR"
exec "$GASA_PYTHON_BIN" -m gasa.run_benchmark "$@"
