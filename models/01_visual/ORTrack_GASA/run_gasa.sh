#!/usr/bin/env bash
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$REPO/../../.." && pwd)"
PYTHON_BIN="${GASA_PYTHON:-$ROOT/.venvs/visual_tracking/bin/python}"
if [[ -d "$ROOT/.venvs/putrack_runtime_deps" ]]; then
  export PYTHONPATH="$ROOT/.venvs/putrack_runtime_deps${PYTHONPATH:+:$PYTHONPATH}"
fi
if [[ -d "$ROOT/.venvs/ortrack_gasa_deps" ]]; then
  export PYTHONPATH="$ROOT/.venvs/ortrack_gasa_deps${PYTHONPATH:+:$PYTHONPATH}"
fi
cd "$REPO"
exec "$PYTHON_BIN" -m gasa.run_benchmark --config "$REPO/configs/gasa/default.json" "$@"
