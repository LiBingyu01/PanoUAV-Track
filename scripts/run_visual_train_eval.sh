#!/usr/bin/env bash
set -euo pipefail

# Portable wrapper for a model-owned train/val-best/test adapter.  The adapter
# must preserve the upstream network and implement PanoRunner; this wrapper
# deliberately refuses to substitute a random or backbone-only checkpoint.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$ROOT/data/final_V2}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/results/native_source/visual_runs}"
MODEL="${MODEL:-}"
MODE="${MODE:-vision}"
ADAPTER="${ADAPTER:-}"
EPOCHS="${EPOCHS:-100}"
VALIDATION_INTERVAL="${VALIDATION_INTERVAL:-5}"
RUN_NAME="${RUN_NAME:-source_planar_v1}"
GPU_IDS="${GPU_IDS:-0}"
MAX_FRAMES="${MAX_FRAMES:-}"

usage() {
  echo "Usage: MODEL=OSTrack ADAPTER=my_ostrack_adapter:build [MODE=vision EPOCHS=100 VALIDATION_INTERVAL=5 GPU_IDS=0,1,2,3] $0"
}

if [[ -z "$MODEL" || -z "$ADAPTER" ]]; then
  usage >&2
  echo "ADAPTER must be a model-owned PanoRunner factory; no generic random-weight fallback exists." >&2
  exit 2
fi

IFS=',' read -r -a GPUS <<< "$GPU_IDS"
export CUDA_VISIBLE_DEVICES="${GPUS[0]}"
EXTRA=()
if [[ -n "$MAX_FRAMES" ]]; then EXTRA+=(--max-frames-per-task "$MAX_FRAMES"); fi

"$ROOT/scripts/check_environment.py" --require-cuda --models "$MODEL"
"$ROOT/scripts/train_and_evaluate.py" \
  --data-root "$DATA_ROOT" --model "$MODEL" --mode "$MODE" \
  --adapter "$ADAPTER" --output-root "$OUTPUT_ROOT" --run-name "$RUN_NAME" \
  --epochs "$EPOCHS" --validation-interval "$VALIDATION_INTERVAL" "${EXTRA[@]}"
echo "Visual train/val-best/test result: $OUTPUT_ROOT/$MODEL/$RUN_NAME/test_best.json"
