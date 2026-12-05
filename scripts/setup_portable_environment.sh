#!/usr/bin/env bash
set -euo pipefail

# Install common runtime packages after installing a CUDA-matched torch build.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="${DATA_ROOT:-$ROOT/data/final}"
DOWNLOAD_WEIGHTS="${DOWNLOAD_WEIGHTS:-0}"

"$PYTHON_BIN" -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available())'
"$PYTHON_BIN" -m pip install -r "$ROOT/requirements.txt"
# visdom's source distribution currently needs the caller environment's
# setuptools/pkg_resources instead of an isolated build environment.
"$PYTHON_BIN" -m pip install --no-build-isolation 'visdom>=0.2.4'
if [[ "$DOWNLOAD_WEIGHTS" == 1 ]]; then
  "$PYTHON_BIN" "$ROOT/scripts/download_checkpoints.py" --download
else
  "$PYTHON_BIN" "$ROOT/scripts/download_checkpoints.py"
fi
"$PYTHON_BIN" "$ROOT/scripts/validate_final_data.py" --root "$DATA_ROOT"
"$PYTHON_BIN" "$ROOT/scripts/check_environment.py" --require-cuda
"$PYTHON_BIN" "$ROOT/scripts/runtime_status.py"
