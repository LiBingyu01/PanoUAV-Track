#!/usr/bin/env bash
set -euo pipefail

# Same prediction/evaluation format as the other native model launchers.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export MODEL="${MODEL:-ODTrack}"
export PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venvs/visual_tracking/bin/python}"
export MODE=vision
export DATA_ROOT="${DATA_ROOT:-$ROOT/data/final_V2}"
export OUT_ROOT="${OUT_ROOT:-$ROOT/results/native_source/zero-shot/$MODEL}"
export GPU_IDS="${GPU_IDS:-0}"
export FACTORY=pano_track.adapters.pytracking_native:build

readarray -t DEFAULTS < <("$PYTHON_BIN" - "$ROOT" "$MODEL" <<'PY'
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
records = json.loads((root / 'configs/visual_pretrained.json').read_text())['models']
if sys.argv[2] not in records:
    raise SystemExit(f'Unsupported pretrained visual model: {sys.argv[2]}')
r = records[sys.argv[2]]
print(root / 'checkpoints_pretrained' / sys.argv[2] / r['file'])
print(r['variant'])
PY
)
if [[ "${#DEFAULTS[@]}" != 2 ]]; then
  echo 'Could not resolve model checkpoint/config defaults' >&2
  exit 2
fi
export CHECKPOINT="${CHECKPOINT:-${DEFAULTS[0]}}"
export VARIANT="${VARIANT:-${DEFAULTS[1]}}"
exec bash "$ROOT/scripts/run_sharded_model_eval.sh"
