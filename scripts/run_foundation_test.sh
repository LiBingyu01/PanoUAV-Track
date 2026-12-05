#!/usr/bin/env bash
set -euo pipefail

# Run inference-only SAM models with one process per visible GPU.  The model
# architecture is imported from the upstream checkout through sam_native.py;
# this script only schedules task shards and merges their public predictions.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$ROOT/data/final_V2}"
RESULT_ROOT="${RESULT_ROOT:-$ROOT/results/native_source/foundation}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
SPLIT="${SPLIT:-test}"
MAX_TASKS="${MAX_TASKS:-}"
PYTHON_BIN="${PYTHON_BIN:-python}"
FOUNDATION_MODELS="${FOUNDATION_MODELS:-SAM2.1 SAM2Long SAM3.1}"
FOUNDATION_MODE="${FOUNDATION_MODE:-vision}"
RESUME="${RESUME:-1}"
TASK_SHARD_COUNT="${TASK_SHARD_COUNT:-}"
TASK_SHARD_INDICES="${TASK_SHARD_INDICES:-}"
CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export WANDB_MODE="${WANDB_MODE:-disabled}"

IFS=',' read -r -a GPUS <<< "$GPU_IDS"
if [[ "${#GPUS[@]}" -lt 1 ]]; then
  echo "GPU_IDS must contain at least one GPU id" >&2
  exit 2
fi
if [[ -z "$TASK_SHARD_COUNT" ]]; then TASK_SHARD_COUNT="${#GPUS[@]}"; fi
if [[ ! "$TASK_SHARD_COUNT" =~ ^[1-9][0-9]*$ ]]; then
  echo "TASK_SHARD_COUNT must be a positive integer" >&2
  exit 2
fi
if [[ -n "$TASK_SHARD_INDICES" ]]; then
  IFS=',' read -r -a SHARD_INDICES <<< "$TASK_SHARD_INDICES"
else
  SHARD_INDICES=("${!GPUS[@]}")
fi
if [[ "${#SHARD_INDICES[@]}" -ne "${#GPUS[@]}" ]]; then
  echo "TASK_SHARD_INDICES must contain one index per GPU_IDS entry" >&2
  exit 2
fi
for INDEX in "${SHARD_INDICES[@]}"; do
  if [[ ! "$INDEX" =~ ^[0-9]+$ || "$INDEX" -ge "$TASK_SHARD_COUNT" ]]; then
    echo "Invalid task shard index $INDEX for count $TASK_SHARD_COUNT" >&2
    exit 2
  fi
done

mkdir -p "$RESULT_ROOT/logs" "$RESULT_ROOT/predictions" "$RESULT_ROOT/evaluations"

read -r -a MODELS <<< "$FOUNDATION_MODELS"
SIGNATURE_ARGS=(--data-root "$DATA_ROOT" --split "$SPLIT")
if [[ -n "$MAX_TASKS" ]]; then SIGNATURE_ARGS+=(--max-tasks "$MAX_TASKS"); fi
DATASET_SIGNATURE="$("$PYTHON_BIN" "$ROOT/scripts/dataset_signature.py" "${SIGNATURE_ARGS[@]}" --audited-data)"
for MODEL in "${MODELS[@]}"; do
  case "$MODEL" in
    SAM2.1) FACTORY="pano_track.adapters.sam_native:build_sam21" ;;
    SAM2Long) FACTORY="pano_track.adapters.sam_native:build_sam2long" ;;
    SAM3.1) FACTORY="pano_track.adapters.sam_native:build_sam3" ;;
  esac
  if [[ "$FOUNDATION_MODE" != vision && "$MODEL" != SAM3.1 ]]; then
    echo "$MODEL does not support FOUNDATION_MODE=$FOUNDATION_MODE" >&2
    exit 2
  fi
  SHARD_DIR="$RESULT_ROOT/predictions/$MODEL/shards"
  mkdir -p "$SHARD_DIR"
  PIDS=()
  for POSITION in "${!GPUS[@]}"; do
    INDEX="${SHARD_INDICES[$POSITION]}"
    OUT="$SHARD_DIR/$SPLIT.shard-$INDEX.json"
    LOG="$RESULT_ROOT/logs/${MODEL//./_}.shard-$INDEX.log"
    EXTRA=()
    RESUME_ARGS=()
    if [[ "$RESUME" == 1 ]]; then RESUME_ARGS+=(--resume); fi
    if [[ -n "${CHECKPOINT:-}" ]]; then RESUME_ARGS+=(--checkpoint "$CHECKPOINT"); fi
    if [[ -n "$MAX_TASKS" ]]; then EXTRA+=(--max-tasks "$MAX_TASKS"); fi
    echo "[$MODEL] shard $INDEX/$TASK_SHARD_COUNT on CUDA_VISIBLE_DEVICES=${GPUS[$POSITION]}"
    PYTORCH_CUDA_ALLOC_CONF="$CUDA_ALLOC_CONF" CUDA_VISIBLE_DEVICES="${GPUS[$POSITION]}" \
      "$PYTHON_BIN" "$ROOT/scripts/run_model_adapter.py" \
      --model "$MODEL" --mode "$FOUNDATION_MODE" --split "$SPLIT" --data-root "$DATA_ROOT" \
      --native-factory "$FACTORY" --task-shard-index "$INDEX" \
      --task-shard-count "$TASK_SHARD_COUNT" --out "$OUT" "${RESUME_ARGS[@]}" --checkpoint-every 5 \
      --dataset-signature "$DATASET_SIGNATURE" --audited-data \
      "${EXTRA[@]}" >"$LOG" 2>&1 &
    PIDS+=("$!")
  done
  FAILED=0
  for PID in "${PIDS[@]}"; do
    if ! wait "$PID"; then FAILED=1; fi
  done
  if [[ "$FAILED" -ne 0 ]]; then
    echo "[$MODEL] one or more shards failed; inspect $RESULT_ROOT/logs" >&2
    exit 1
  fi
  "$PYTHON_BIN" "$ROOT/scripts/merge_prediction_shards.py" \
    --input-dir "$SHARD_DIR" --model "$MODEL" --split "$SPLIT" \
    --data-root "$DATA_ROOT" --out "$RESULT_ROOT/predictions/$MODEL/$SPLIT.json" \
    "${EXTRA[@]}"
done

"$PYTHON_BIN" "$ROOT/scripts/evaluate_all_models.py" \
  --predictions-root "$RESULT_ROOT/predictions" --out-root "$RESULT_ROOT/evaluations" \
  --data-root "$DATA_ROOT" --split "$SPLIT" --models "${MODELS[@]}" \
  "${EXTRA[@]}"
echo "Foundation results: $RESULT_ROOT/evaluations/all_$SPLIT.json"
