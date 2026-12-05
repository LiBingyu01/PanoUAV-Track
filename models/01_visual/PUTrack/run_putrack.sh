#!/usr/bin/env bash
set -euo pipefail
PUTRACK_REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PUTRACK_PROJECT_ROOT="$(cd -- "$PUTRACK_REPO_DIR/../../.." && pwd)"
PUTRACK_PYTHON_BIN="${PUTRACK_PYTHON:-$PUTRACK_PROJECT_ROOT/.venvs/visual_tracking/bin/python}"
if [[ -d "$PUTRACK_PROJECT_ROOT/.venvs/putrack_runtime_deps" ]]; then
  export PYTHONPATH="$PUTRACK_PROJECT_ROOT/.venvs/putrack_runtime_deps${PYTHONPATH:+:$PYTHONPATH}"
fi
cd -- "$PUTRACK_REPO_DIR"
exec "$PUTRACK_PYTHON_BIN" -m putrack.run_benchmark "$@"
