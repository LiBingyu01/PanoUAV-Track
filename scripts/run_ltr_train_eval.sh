#!/usr/bin/env bash
set -euo pipefail

# Native train -> unified val checkpoint selection -> final test for the
# LTR/PyTracking-style repositories. The network, loss and optimizer stay
# upstream-owned; only the PanoUAV planar dataset reader is injected.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-}"
MODE="${MODE:-}"
VARIANT="${VARIANT:-}"
DATA_ROOT="${DATA_ROOT:-$ROOT/data/final_V2}"
RESULT_ROOT="${RESULT_ROOT:-$ROOT/results/native_source/trained}"
RUN_NAME="${RUN_NAME:-source_planar_v1}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
TRAIN_GPU_IDS="${TRAIN_GPU_IDS:-$GPU_IDS}"
EVAL_GPU_IDS="${EVAL_GPU_IDS:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"
EPOCHS="${EPOCHS:-100}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-${VALIDATION_INTERVAL:-5}}"
BATCH_SIZE="${BATCH_SIZE:-4}"
WORKERS="${WORKERS:-16}"
SAMPLES_PER_EPOCH="${SAMPLES_PER_EPOCH:-60000}"
VAL_SAMPLES="${VAL_SAMPLES:-10000}"
MAX_VAL_CHECKPOINTS="${MAX_VAL_CHECKPOINTS:-3}"
EVAL_MAX_TASKS="${EVAL_MAX_TASKS:-}"
VALIDATE_DATA="${VALIDATE_DATA:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="${TORCH_ALLOW_TF32_CUBLAS_OVERRIDE:-1}"

if [[ -z "$MODEL" ]]; then
  echo "Usage: MODEL=OSTrack [EPOCHS=100 CHECKPOINT_INTERVAL=5 GPU_IDS=0,1,2,3] $0" >&2
  exit 2
fi
case "$MODEL" in
  ORTrack) SCRIPT=ortrack; DEFAULT_VARIANT=deit_tiny_patch16_224; DEFAULT_MODE=vision ;;
  OSTrack) SCRIPT=ostrack; DEFAULT_VARIANT=vitb_256_mae_ce_32x4_ep300; DEFAULT_MODE=vision ;;
  SGLATrack) SCRIPT=sglatrack; DEFAULT_VARIANT=deit_distilled; DEFAULT_MODE=vision ;;
  DUTrack) SCRIPT=dutrack; DEFAULT_VARIANT=dutrack_256_full; DEFAULT_MODE=vision ;;
  UETrack) SCRIPT=uetrack; DEFAULT_VARIANT=uetrack_base; DEFAULT_MODE=vl ;;
  UVLTrack) SCRIPT=uvltrack; DEFAULT_VARIANT=baseline_base; DEFAULT_MODE=vl ;;
  JointNLT) SCRIPT=jointnlt; DEFAULT_VARIANT=swin_b_ep300; DEFAULT_MODE=language ;;
  MVLM) SCRIPT=mvlm; DEFAULT_VARIANT=mvlm_TF; DEFAULT_MODE=language ;;
  *) echo "$MODEL is not an LTR/PyTracking training model" >&2; exit 2 ;;
esac
VARIANT="${VARIANT:-$DEFAULT_VARIANT}"
MODE="${MODE:-$DEFAULT_MODE}"
RUN_ROOT="$RESULT_ROOT/$MODEL/$RUN_NAME"
TRAIN_OUTPUT="$RUN_ROOT/native_train"
TORCH_CACHE="$RUN_ROOT/torch_cache"
mkdir -p "$RUN_ROOT" "$TORCH_CACHE/hub/checkpoints"

case "$MODEL" in
  ORTrack)
    CACHE_SOURCE="$ROOT/checkpoints/ORTrack/pretrained_models/deit_tiny_patch16_224-a1311bcf.pth"
    CACHE_NAME="deit_tiny_patch16_224-a1311bcf.pth"
    ;;
  SGLATrack)
    CACHE_SOURCE="$ROOT/checkpoints/SGLATrack/pretrained_models/deit_tiny_distilled_patch16_224.pth"
    CACHE_NAME="deit_tiny_distilled_patch16_224-b40b3cf7.pth"
    ;;
  *) CACHE_SOURCE=""; CACHE_NAME="" ;;
esac
if [[ -n "$CACHE_SOURCE" ]]; then
  if [[ ! -f "$CACHE_SOURCE" ]]; then
    echo "Missing $MODEL backbone initialization: $CACHE_SOURCE" >&2
    echo "Run: python scripts/download_checkpoints.py --download --model $MODEL" >&2
    exit 1
  fi
  ln -sfn "$CACHE_SOURCE" "$TORCH_CACHE/hub/checkpoints/$CACHE_NAME"
fi

if [[ "$VALIDATE_DATA" == 1 ]]; then
  "$PYTHON_BIN" "$ROOT/scripts/validate_final_data.py" --root "$DATA_ROOT"
fi
"$PYTHON_BIN" "$ROOT/scripts/check_environment.py" --require-cuda --models "$MODEL"
IFS=',' read -r -a GPUS <<< "$TRAIN_GPU_IDS"
CUDA_VISIBLE_DEVICES="$TRAIN_GPU_IDS" TORCH_HOME="$TORCH_CACHE" "$PYTHON_BIN" -m torch.distributed.run \
  --standalone --nproc_per_node="${#GPUS[@]}" \
  "$ROOT/scripts/run_upstream_ltr_training.py" \
  --model "$MODEL" --data-root "$DATA_ROOT" --output "$TRAIN_OUTPUT" \
  --variant "$VARIANT" --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" \
  --checkpoint-interval "$CHECKPOINT_INTERVAL" \
  --workers "$WORKERS" --samples-per-epoch "$SAMPLES_PER_EPOCH" --val-samples "$VAL_SAMPLES"

CHECKPOINT_DIR="$TRAIN_OUTPUT/checkpoints/train/$SCRIPT/$VARIANT"
"$PYTHON_BIN" "$ROOT/scripts/select_checkpoint_candidates.py" \
  --framework ltr --checkpoint-dir "$CHECKPOINT_DIR" --metric-source "$TRAIN_OUTPUT/epoch_proxy.json" \
  --require-scores --top-k "$MAX_VAL_CHECKPOINTS" \
  --out "$RUN_ROOT/checkpoint_candidates.json" --print-paths > "$RUN_ROOT/checkpoint_candidates.txt"
mapfile -t CHECKPOINTS < "$RUN_ROOT/checkpoint_candidates.txt"
if [[ "${#CHECKPOINTS[@]}" -eq 0 ]]; then
  echo "Native trainer produced no selectable checkpoint under $CHECKPOINT_DIR" >&2
  exit 1
fi
"$PYTHON_BIN" - "$CHECKPOINT_DIR" "$EPOCHS" "$CHECKPOINT_INTERVAL" <<'PY'
from pathlib import Path
import re
import sys

root, epochs, interval = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
found = {int(m.group(1)) for p in root.glob('*.pth.tar')
         if (m := re.search(r'_ep(\d+)\.pth\.tar$', p.name))}
expected = set(range(interval, epochs + 1, interval)) | {epochs}
if expected - found:
    raise SystemExit(f'Training is incomplete; missing checkpoint epochs: {sorted(expected - found)}')
PY
for CHECKPOINT_PATH in "${CHECKPOINTS[@]}"; do
  STEM="$(basename "$CHECKPOINT_PATH")"
  MODEL="$MODEL" MODE="$MODE" SPLIT=val CHECKPOINT="$CHECKPOINT_PATH" VARIANT="$VARIANT" \
    DATA_ROOT="$DATA_ROOT" GPU_IDS="$EVAL_GPU_IDS" PYTHON_BIN="$PYTHON_BIN" \
    MAX_TASKS="$EVAL_MAX_TASKS" OUT_ROOT="$RUN_ROOT/val/$STEM" \
    "$ROOT/scripts/run_sharded_model_eval.sh"
done
BEST_CHECKPOINT="$($PYTHON_BIN "$ROOT/scripts/select_best_checkpoint.py" \
  --model "$MODEL" --checkpoint-dir "$CHECKPOINT_DIR" --evaluation-root "$RUN_ROOT/val" \
  --candidate-manifest "$RUN_ROOT/checkpoint_candidates.json" \
  --out "$RUN_ROOT/best_checkpoint.json" --print-path)"
MODEL="$MODEL" MODE="$MODE" SPLIT=test CHECKPOINT="$BEST_CHECKPOINT" VARIANT="$VARIANT" \
  DATA_ROOT="$DATA_ROOT" GPU_IDS="$EVAL_GPU_IDS" PYTHON_BIN="$PYTHON_BIN" \
  MAX_TASKS="$EVAL_MAX_TASKS" OUT_ROOT="$RUN_ROOT/test" \
  "$ROOT/scripts/run_sharded_model_eval.sh"
echo "Best checkpoint: $BEST_CHECKPOINT"
echo "Final metrics: $RUN_ROOT/test/evaluations/$MODEL/test.json"
