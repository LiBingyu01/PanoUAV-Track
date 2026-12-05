#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$ROOT/data/final}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/runs/manifests}"
MODEL="${MODEL:-}"
MODE="${MODE:-vision}"
if [[ -z "$MODEL" ]]; then
  echo "Usage: MODEL=OSTrack MODE=vision $0" >&2
  exit 2
fi
python "$ROOT/scripts/validate_final_data.py" --root "$DATA_ROOT"
python "$ROOT/scripts/train_and_evaluate.py" --model "$MODEL" --mode "$MODE" \
  --data-root "$DATA_ROOT" --output-root "$OUTPUT_ROOT" --prepare-only
