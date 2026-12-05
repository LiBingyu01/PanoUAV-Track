#!/usr/bin/env bash
set -euo pipefail

# One model, one public prediction file. Use run_foundation_test.sh for the
# built-in SAM factories and four-GPU foundation orchestration.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-}"
MODE="${MODE:-}"
FACTORY="${FACTORY:-}"
SPLIT="${SPLIT:-test}"
DATA_ROOT="${DATA_ROOT:-$ROOT/data/final_V2}"
OUT="${OUT:-$ROOT/results/native_source/predictions/$MODEL/$SPLIT.json}"
GPU="${GPU:-0}"
MAX_TASKS="${MAX_TASKS:-}"
CHECKPOINT="${CHECKPOINT:-}"
VARIANT="${VARIANT:-}"

if [[ -z "$MODEL" || -z "$FACTORY" ]]; then
  echo "Usage: MODEL=OSTrack MODE=vision FACTORY=my_factory:build $0" >&2
  exit 2
fi
if [[ -z "$MODE" ]]; then
  MODE=vision
fi
EXTRA=()
if [[ -n "$MAX_TASKS" ]]; then EXTRA+=(--max-tasks "$MAX_TASKS"); fi
if [[ -n "$CHECKPOINT" ]]; then EXTRA+=(--checkpoint "$CHECKPOINT"); fi
if [[ -n "$VARIANT" ]]; then EXTRA+=(--variant "$VARIANT"); fi
CUDA_VISIBLE_DEVICES="$GPU" python "$ROOT/scripts/run_model_adapter.py" \
  --model "$MODEL" --mode "$MODE" --split "$SPLIT" --data-root "$DATA_ROOT" \
  --native-factory "$FACTORY" --out "$OUT" "${EXTRA[@]}"
python "$ROOT/scripts/evaluate_all_models.py" \
  --predictions-root "$(dirname "$(dirname "$OUT")")" \
  --out-root "$(dirname "$(dirname "$OUT")")/../evaluations" \
  --data-root "$DATA_ROOT" --split "$SPLIT" --models "$MODEL"
