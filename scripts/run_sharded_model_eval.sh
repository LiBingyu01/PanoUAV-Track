#!/usr/bin/env bash
set -euo pipefail

# Four-GPU (or N-GPU) inference for one non-SSIA model and one split. The
# tracker factory loads the unchanged upstream model in an isolated process.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-}"
MODE="${MODE:-vision}"
SPLIT="${SPLIT:-test}"
CHECKPOINT="${CHECKPOINT:-}"
VARIANT="${VARIANT:-}"
FACTORY="${FACTORY:-pano_track.adapters.pytracking_native:build}"
DATA_ROOT="${DATA_ROOT:-$ROOT/data/final_V2}"
OUT_ROOT="${OUT_ROOT:-$ROOT/results/native_source/model_eval/$MODEL}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
PYTHON_BIN="${PYTHON_BIN:-python}"
MAX_TASKS="${MAX_TASKS:-}"
DATASET_SIGNATURE="${DATASET_SIGNATURE:-}"
DATA_CHECK_MODE="${DATA_CHECK_MODE:-audit}"

if [[ -z "$MODEL" || -z "$CHECKPOINT" ]]; then
  echo "Usage: MODEL=OSTrack CHECKPOINT=/path/to/final.pth.tar [MODE=vision SPLIT=test] $0" >&2
  exit 2
fi
if [[ ! -f "$CHECKPOINT" || "$CHECKPOINT" == *.part ]]; then
  echo "CHECKPOINT must be a complete native checkpoint: $CHECKPOINT" >&2
  exit 2
fi
IFS=',' read -r -a GPUS <<< "$GPU_IDS"
if [[ "${#GPUS[@]}" -lt 1 ]]; then
  echo "GPU_IDS must contain at least one GPU id" >&2
  exit 2
fi

SHARD_DIR="$OUT_ROOT/predictions/$MODEL/shards/$SPLIT"
LOG_DIR="$OUT_ROOT/logs"
TORCH_CACHE="$OUT_ROOT/torch_cache"
mkdir -p "$SHARD_DIR" "$LOG_DIR" "$OUT_ROOT/evaluations" "$TORCH_CACHE/hub/checkpoints"
case "$MODEL" in
  ORTrack)
    CACHE_SOURCE="$ROOT/checkpoints/ORTrack/pretrained_models/deit_tiny_patch16_224-a1311bcf.pth"
    CACHE_NAME="deit_tiny_patch16_224-a1311bcf.pth" ;;
  SGLATrack)
    CACHE_SOURCE="$ROOT/checkpoints/SGLATrack/pretrained_models/deit_tiny_distilled_patch16_224.pth"
    CACHE_NAME="deit_tiny_distilled_patch16_224-b40b3cf7.pth" ;;
  *) CACHE_SOURCE=""; CACHE_NAME="" ;;
esac
if [[ -n "$CACHE_SOURCE" ]]; then
  if [[ ! -f "$CACHE_SOURCE" ]]; then
    echo "Missing $MODEL backbone initialization: $CACHE_SOURCE" >&2
    exit 2
  fi
  ln -sfn "$CACHE_SOURCE" "$TORCH_CACHE/hub/checkpoints/$CACHE_NAME"
fi
PIDS=()
INFERENCE_EXTRA=()
EVALUATION_EXTRA=()
case "$DATA_CHECK_MODE" in
  audit) INFERENCE_EXTRA+=(--audited-data) ;;
  files) ;;
  none) INFERENCE_EXTRA+=(--skip-file-checks) ;;
  *) echo "DATA_CHECK_MODE must be audit, files, or none" >&2; exit 2 ;;
esac
if [[ -n "$MAX_TASKS" ]]; then
  INFERENCE_EXTRA+=(--max-tasks "$MAX_TASKS")
  EVALUATION_EXTRA+=(--max-tasks "$MAX_TASKS")
fi
if [[ -n "$VARIANT" ]]; then INFERENCE_EXTRA+=(--variant "$VARIANT"); fi
SIGNATURE_ARGS=(--data-root "$DATA_ROOT" --split "$SPLIT")
if [[ -n "$MAX_TASKS" ]]; then SIGNATURE_ARGS+=(--max-tasks "$MAX_TASKS"); fi
if [[ -z "$DATASET_SIGNATURE" ]]; then
  DATASET_SIGNATURE="$("$PYTHON_BIN" "$ROOT/scripts/dataset_signature.py" "${SIGNATURE_ARGS[@]}")"
elif [[ ! "$DATASET_SIGNATURE" =~ ^[0-9a-f]{64}$ ]]; then
  echo "DATASET_SIGNATURE must be a lowercase SHA-256 digest" >&2
  exit 2
fi
for INDEX in "${!GPUS[@]}"; do
  OUT="$SHARD_DIR/$SPLIT.shard-$INDEX.json"
  LOG="$LOG_DIR/$SPLIT.shard-$INDEX.log"
  CUDA_VISIBLE_DEVICES="${GPUS[$INDEX]}" TORCH_HOME="$TORCH_CACHE" \
    "$PYTHON_BIN" "$ROOT/scripts/run_model_adapter.py" \
    --model "$MODEL" --mode "$MODE" --split "$SPLIT" --data-root "$DATA_ROOT" \
    --native-factory "$FACTORY" --checkpoint "$CHECKPOINT" \
    --task-shard-index "$INDEX" --task-shard-count "${#GPUS[@]}" \
    --out "$OUT" --resume --checkpoint-every 5 \
    --dataset-signature "$DATASET_SIGNATURE" \
    "${INFERENCE_EXTRA[@]}" >"$LOG" 2>&1 &
  PIDS+=("$!")
done
FAILED=0
for PID in "${PIDS[@]}"; do
  if ! wait "$PID"; then FAILED=1; fi
done
if [[ "$FAILED" -ne 0 ]]; then
  echo "$MODEL/$SPLIT failed; inspect $LOG_DIR" >&2
  exit 1
fi

"$PYTHON_BIN" "$ROOT/scripts/merge_prediction_shards.py" \
  --input-dir "$SHARD_DIR" --model "$MODEL" --split "$SPLIT" \
  --data-root "$DATA_ROOT" --out "$OUT_ROOT/predictions/$MODEL/$SPLIT.json" \
  "${EVALUATION_EXTRA[@]}"
"$PYTHON_BIN" "$ROOT/scripts/evaluate_all_models.py" \
  --predictions-root "$OUT_ROOT/predictions" --out-root "$OUT_ROOT/evaluations" \
  --data-root "$DATA_ROOT" --split "$SPLIT" --models "$MODEL" "${EVALUATION_EXTRA[@]}"
echo "$OUT_ROOT/evaluations/$MODEL/$SPLIT.json"
