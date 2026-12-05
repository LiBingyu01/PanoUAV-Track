#!/usr/bin/env bash
set -euo pipefail

# Native DTPTrack train -> validation checkpoint selection -> test.
# Foundation models are intentionally not accepted by this training command.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-}"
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
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
WORKERS="${WORKERS:-16}"
SAMPLES_PER_EPOCH="${SAMPLES_PER_EPOCH:-60000}"
VAL_SAMPLES="${VAL_SAMPLES:-10000}"
MAX_VAL_CHECKPOINTS="${MAX_VAL_CHECKPOINTS:-3}"
VALIDATE_DATA="${VALIDATE_DATA:-1}"
MAX_TASKS="${MAX_TASKS:-}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="${TORCH_ALLOW_TF32_CUBLAS_OVERRIDE:-1}"

case "$MODEL" in
  DTPTrack) REPO="$ROOT/models/01_visual/DTPTrack"; METHOD=DTPTrack; CONFIG=Base ;;
  *) echo "Usage: MODEL=DTPTrack $0" >&2; exit 2 ;;
esac

RUN_ROOT="$RESULT_ROOT/$MODEL/$RUN_NAME"
DINOV2="$ROOT/checkpoints/$MODEL/pretrained/dinov2_vitb14_pretrain.pth"
TRAIN_MIXIN="$RUN_ROOT/train_runtime.yaml"
EVAL_MIXIN="$RUN_ROOT/eval_runtime.yaml"
mkdir -p "$RUN_ROOT"

if [[ "$VALIDATE_DATA" == 1 ]]; then
  "$PYTHON_BIN" "$ROOT/scripts/validate_final_data.py" --root "$DATA_ROOT"
fi
"$PYTHON_BIN" "$ROOT/scripts/check_environment.py" --require-cuda --models "$MODEL"
"$PYTHON_BIN" "$ROOT/scripts/write_trackit_overrides.py" --model "$MODEL" --phase train \
  --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --workers "$WORKERS" \
  --checkpoint-interval "$CHECKPOINT_INTERVAL" \
  --samples-per-epoch "$SAMPLES_PER_EPOCH" --val-samples "$VAL_SAMPLES" \
  --dinov2 "$DINOV2" --out "$TRAIN_MIXIN" --schedule-report "$RUN_ROOT/training_schedule.json"
"$PYTHON_BIN" "$ROOT/scripts/write_trackit_overrides.py" --model "$MODEL" --phase eval \
  --batch-size "$EVAL_BATCH_SIZE" --workers "$WORKERS" --dinov2 "$DINOV2" --out "$EVAL_MIXIN"

TORCH_CACHE="$RUN_ROOT/torch_cache"
mkdir -p "$TORCH_CACHE/hub/checkpoints"
ln -sfn "$DINOV2" "$TORCH_CACHE/hub/checkpoints/dinov2_vitb14_pretrain.pth"
LIMIT_ARGS=()
if [[ -n "$MAX_TASKS" ]]; then LIMIT_ARGS+=(--max-tasks "$MAX_TASKS"); fi

run_trackit() {
  local selected_gpus="$1" run_id="$2"; shift 2
  local -a selected_gpu_array
  IFS=',' read -r -a selected_gpu_array <<< "$selected_gpus"
  local selected_checkpoint="$DINOV2"
  local previous_arg="" current_arg
  for current_arg in "$@"; do
    if [[ "$previous_arg" == --weight_path ]]; then selected_checkpoint="$current_arg"; fi
    previous_arg="$current_arg"
  done
  "$PYTHON_BIN" "$ROOT/scripts/trackit_run_guard.py" --run-root "$RUN_ROOT/$run_id" \
    --checkpoint "$selected_checkpoint" --data-root "$DATA_ROOT" --phase "$run_id" --max-tasks "$MAX_TASKS"
  (
    cd "$REPO"
    PANO_UAV_DATA_ROOT="$DATA_ROOT" PANO_UAV_MAX_TASKS="$MAX_TASKS" TORCH_HOME="$TORCH_CACHE" \
      PYTHONPATH="$ROOT:$REPO${PYTHONPATH:+:$PYTHONPATH}" CUDA_VISIBLE_DEVICES="$selected_gpus" \
      "$PYTHON_BIN" main.py "$METHOD" "$CONFIG" --output_dir "$RUN_ROOT" --run_id "$run_id" \
      --pin_memory --distributed_nproc_per_node "${#selected_gpu_array[@]}" --distributed_do_spawn_workers "$@"
  )
}

# DTPTrack requires four template frames and one search frame per tuplet.
# Filter only its train/internal-val sources; formal val/test evaluation keeps
# every task because run_trackit calls below do not inherit this assignment.
RESUME_ARGS=()
if [[ -f "$RUN_ROOT/train/checkpoint/recovery.yaml" ]]; then
  RESUME_ARGS+=(--resume "$RUN_ROOT/train/checkpoint/recovery.yaml")
fi
PANO_UAV_MIN_VISIBLE_FRAMES=5 run_trackit "$TRAIN_GPU_IDS" train \
  --mixin_config panouav_train --mixin_config "${TRAIN_MIXIN%.yaml}" "${RESUME_ARGS[@]}"
"$PYTHON_BIN" - "$RUN_ROOT/train/checkpoint" "$EPOCHS" "$CHECKPOINT_INTERVAL" <<'PY'
from pathlib import Path
import sys

root, epochs, interval = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
expected = set(range(interval - 1, epochs, interval)) | {epochs - 1}
found = {int(p.name.split('_')[1]) for p in root.glob('epoch_*')
         if (p / 'model.safetensors').is_file() and (p / 'state.tar').is_file()}
if expected - found:
    raise SystemExit(f'Training is incomplete; missing checkpoint epochs (1-based): {[e + 1 for e in sorted(expected - found)]}')
PY
mapfile -t CHECKPOINTS < <(
  "$PYTHON_BIN" "$ROOT/scripts/select_checkpoint_candidates.py" \
    --framework trackit --checkpoint-dir "$RUN_ROOT/train/checkpoint" \
    --metric-source "$RUN_ROOT/train/log.0.txt" --top-k "$MAX_VAL_CHECKPOINTS" \
    --out "$RUN_ROOT/checkpoint_candidates.json" --print-paths
)
if [[ "${#CHECKPOINTS[@]}" -eq 0 ]]; then
  echo "Trackit produced no selectable checkpoint under $RUN_ROOT/train/checkpoint" >&2
  exit 1
fi

for CHECKPOINT_PATH in "${CHECKPOINTS[@]}"; do
  KEY="$(basename "$(dirname "$CHECKPOINT_PATH")")"
  RUN_ID="val-$KEY"
  run_trackit "$EVAL_GPU_IDS" "$RUN_ID" --mixin_config panouav_eval_val --mixin_config "${EVAL_MIXIN%.yaml}" \
    --weight_path "$CHECKPOINT_PATH"
  OPE_ZIP="$(find "$RUN_ROOT/$RUN_ID" -type f -name ope_results.zip -print -quit)"
  [[ -n "$OPE_ZIP" ]] || { echo "No OPE result for $CHECKPOINT_PATH" >&2; exit 1; }
  VAL_ROOT="$RUN_ROOT/val/$KEY"
  mkdir -p "$VAL_ROOT"
  "$PYTHON_BIN" "$ROOT/scripts/convert_trackit_ope.py" --zip "$OPE_ZIP" --model "$MODEL" \
    --split val --data-root "$DATA_ROOT" --run-manifest "$RUN_ROOT/$RUN_ID/native_protocol.json" --out "$VAL_ROOT/predictions.json" "${LIMIT_ARGS[@]}"
  "$PYTHON_BIN" "$ROOT/scripts/evaluate_predictions.py" --predictions "$VAL_ROOT/predictions.json" \
    --data-root "$DATA_ROOT" --split val --model "$MODEL" --mode vision --out "$VAL_ROOT/evaluation.json" \
    "${LIMIT_ARGS[@]}"
  printf '%s\n' "$CHECKPOINT_PATH" > "$VAL_ROOT/checkpoint.txt"
done

BEST_CHECKPOINT="$($PYTHON_BIN "$ROOT/scripts/select_best_trackit.py" --model "$MODEL" \
  --evaluation-root "$RUN_ROOT/val" --out "$RUN_ROOT/best_checkpoint.json" --print-path)"
run_trackit "$EVAL_GPU_IDS" test-best --mixin_config panouav_eval_test --mixin_config "${EVAL_MIXIN%.yaml}" \
  --weight_path "$BEST_CHECKPOINT"
OPE_ZIP="$(find "$RUN_ROOT/test-best" -type f -name ope_results.zip -print -quit)"
[[ -n "$OPE_ZIP" ]] || { echo "No final test OPE result" >&2; exit 1; }
mkdir -p "$RUN_ROOT/test"
"$PYTHON_BIN" "$ROOT/scripts/convert_trackit_ope.py" --zip "$OPE_ZIP" --model "$MODEL" \
  --split test --data-root "$DATA_ROOT" --run-manifest "$RUN_ROOT/test-best/native_protocol.json" --out "$RUN_ROOT/test/predictions.json" "${LIMIT_ARGS[@]}"
"$PYTHON_BIN" "$ROOT/scripts/evaluate_predictions.py" --predictions "$RUN_ROOT/test/predictions.json" \
  --data-root "$DATA_ROOT" --split test --model "$MODEL" --mode vision --out "$RUN_ROOT/test/evaluation.json" \
  "${LIMIT_ARGS[@]}"
echo "Best checkpoint: $BEST_CHECKPOINT"
echo "Final metrics: $RUN_ROOT/test/evaluation.json"
