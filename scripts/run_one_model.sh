#!/usr/bin/env bash
set -euo pipefail

# Portable single-model entrypoint.
#
# Required model weights and sources are declared in configs/checkpoints.json.
# Initialization downloads are documented in configs/checkpoints.json.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-}"
PROFILE="${PROFILE:-smoke}"
DATA_ROOT="${DATA_ROOT:-$ROOT/data/final_V2}"
RESULT_ROOT="${RESULT_ROOT:-$ROOT/results/native_source}"
RUN_NAME="${RUN_NAME:-source_planar_v1}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
TRAIN_GPU_IDS="${TRAIN_GPU_IDS:-$GPU_IDS}"
EVAL_GPU_IDS="${EVAL_GPU_IDS:-${EVAL_GPU_ID:-0,1,2,3}}"
PYTHON_BIN="${PYTHON_BIN:-python}"
VALIDATE_DATA="${VALIDATE_DATA:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export WANDB_MODE="${WANDB_MODE:-disabled}"

if [[ -z "$MODEL" ]]; then
  echo "Usage: MODEL=OSTrack PROFILE=smoke|full $0" >&2
  exit 2
fi
if [[ "$PROFILE" != smoke && "$PROFILE" != full ]]; then
  echo "PROFILE must be smoke or full" >&2
  exit 2
fi

set_default() {
  local name="$1" value="$2"
  if [[ -z "${!name+x}" ]]; then printf -v "$name" '%s' "$value"; export "$name"; fi
}

if [[ "$PROFILE" == smoke ]]; then
  set_default EPOCHS 1
  set_default CHECKPOINT_INTERVAL 1
  set_default BATCH_SIZE 1
  set_default SAMPLES_PER_EPOCH 4
  set_default WORKERS 0
  set_default VAL_SAMPLES 4
  set_default MAX_TASKS 1
  set_default EVAL_MAX_TASKS 1
  RUN_NAME="${RUN_NAME}_smoke"
else
  # Fair comparison protocol: every trainable model sees the same number of
  # epochs and sampled train/validation pairs. Batch size remains model-specific
  # because memory footprints differ substantially.
  set_default EPOCHS 100
  set_default CHECKPOINT_INTERVAL 5
  set_default SAMPLES_PER_EPOCH 60000
  set_default VAL_SAMPLES 10000
  case "$MODEL" in
    DTPTrack)
      set_default BATCH_SIZE 256; set_default WORKERS 16 ;;
    ORTrack|OSTrack)
      set_default BATCH_SIZE 64; set_default WORKERS 16 ;;
    SGLATrack)
      set_default BATCH_SIZE 64; set_default WORKERS 16 ;;
    DUTrack)
      set_default BATCH_SIZE 16; set_default WORKERS 16 ;;
    UETrack)
      set_default BATCH_SIZE 128; set_default WORKERS 16 ;;
    UVLTrack)
      set_default BATCH_SIZE 16; set_default WORKERS 16 ;;
    JointNLT)
      set_default BATCH_SIZE 8; set_default WORKERS 16 ;;
    MVLM)
      set_default BATCH_SIZE 16; set_default WORKERS 16 ;;
  esac
fi

case "$MODEL" in
  SAM2.1|SAM2Long|SAM3.1)
    FOUNDATION_MODELS="$MODEL" DATA_ROOT="$DATA_ROOT" GPU_IDS="$EVAL_GPU_IDS" \
      MAX_TASKS="${MAX_TASKS:-}" PYTHON_BIN="$PYTHON_BIN" \
      RESULT_ROOT="$RESULT_ROOT/foundation" "$ROOT/scripts/run_foundation_test.sh"
    ;;
  SAM3.1-text)
    FOUNDATION_MODELS="SAM3.1" FOUNDATION_MODE="language" DATA_ROOT="$DATA_ROOT" \
      GPU_IDS="$EVAL_GPU_IDS" MAX_TASKS="${MAX_TASKS:-}" PYTHON_BIN="$PYTHON_BIN" \
      TASK_SHARD_COUNT="${TEXT_TASK_SHARD_COUNT:-4}" \
      TASK_SHARD_INDICES="${TEXT_TASK_SHARD_INDICES:-0,1,2,3}" \
      RESULT_ROOT="$RESULT_ROOT/foundation_text_only" "$ROOT/scripts/run_foundation_test.sh"
    ;;
  DTPTrack)
    MODEL="$MODEL" DATA_ROOT="$DATA_ROOT" TRAIN_GPU_IDS="$TRAIN_GPU_IDS" \
      EVAL_GPU_IDS="$EVAL_GPU_IDS" PYTHON_BIN="$PYTHON_BIN" \
      RESULT_ROOT="$RESULT_ROOT/trained" RUN_NAME="$RUN_NAME" VALIDATE_DATA="$VALIDATE_DATA" \
      "$ROOT/scripts/run_trackit_train_eval.sh"
    ;;
  ORTrack|OSTrack|SGLATrack|DUTrack|UETrack|UVLTrack|JointNLT|MVLM)
    MODEL="$MODEL" DATA_ROOT="$DATA_ROOT" TRAIN_GPU_IDS="$TRAIN_GPU_IDS" \
      EVAL_GPU_IDS="$EVAL_GPU_IDS" PYTHON_BIN="$PYTHON_BIN" \
      RESULT_ROOT="$RESULT_ROOT/trained" RUN_NAME="$RUN_NAME" VALIDATE_DATA="$VALIDATE_DATA" \
      "$ROOT/scripts/run_ltr_train_eval.sh"
    ;;
  *) echo "Unknown or excluded model: $MODEL" >&2; exit 2 ;;
esac
