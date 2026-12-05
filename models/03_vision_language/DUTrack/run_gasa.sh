#!/usr/bin/env bash
set -euo pipefail
GASA_REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
GASA_PROJECT_ROOT="$(cd -- "$GASA_REPO_DIR/../../.." && pwd)"
GASA_PYTHON_BIN="${GASA_PYTHON:-$GASA_PROJECT_ROOT/.venvs/dutrack_gasa/bin/python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd -- "$GASA_REPO_DIR"
exec "$GASA_PYTHON_BIN" -m gasa.run_benchmark "$@"
