#!/usr/bin/env bash
set -euo pipefail

# Evaluate one already-trained DTPTrack checkpoint on PanoUAV val/test.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-}"
CHECKPOINT="${CHECKPOINT:-}"
SPLIT="${SPLIT:-test}"
DATA_ROOT="${DATA_ROOT:-$ROOT/data/final_V2}"
OUT_ROOT="${OUT_ROOT:-$ROOT/results/native_source/inference/$MODEL/$SPLIT}"
GPU_IDS="${GPU_IDS:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
WORKERS="${WORKERS:-4}"
MAX_TASKS="${MAX_TASKS:-}"

case "$MODEL" in
  DTPTrack) REPO="$ROOT/models/01_visual/DTPTrack"; METHOD=DTPTrack; CONFIG=Base ;;
  *) echo "Usage: MODEL=DTPTrack CHECKPOINT=/path/to/model.safetensors $0" >&2; exit 2 ;;
esac
[[ -f "$CHECKPOINT" ]] || { echo "Missing final tracker checkpoint: $CHECKPOINT" >&2; exit 2; }
[[ "$SPLIT" == val || "$SPLIT" == test ]] || { echo "SPLIT must be val or test" >&2; exit 2; }
mkdir -p "$OUT_ROOT"
DINOV2="$ROOT/checkpoints/$MODEL/pretrained/dinov2_vitb14_pretrain.pth"
MIXIN="$OUT_ROOT/eval_runtime.yaml"
"$PYTHON_BIN" "$ROOT/scripts/write_trackit_overrides.py" --model "$MODEL" --phase eval \
  --batch-size "$EVAL_BATCH_SIZE" --workers "$WORKERS" --dinov2 "$DINOV2" --out "$MIXIN"
TORCH_CACHE="$OUT_ROOT/torch_cache"
mkdir -p "$TORCH_CACHE/hub/checkpoints"
ln -sfn "$DINOV2" "$TORCH_CACHE/hub/checkpoints/dinov2_vitb14_pretrain.pth"
IFS=',' read -r -a GPUS <<< "$GPU_IDS"
LIMIT_ARGS=()
if [[ -n "$MAX_TASKS" ]]; then LIMIT_ARGS+=(--max-tasks "$MAX_TASKS"); fi
"$PYTHON_BIN" "$ROOT/scripts/trackit_run_guard.py" --run-root "$OUT_ROOT/source-planar-v1" \
  --checkpoint "$CHECKPOINT" --data-root "$DATA_ROOT" --phase "$SPLIT" --max-tasks "$MAX_TASKS"
(
  cd "$REPO"
  PANO_UAV_DATA_ROOT="$DATA_ROOT" PANO_UAV_MAX_TASKS="$MAX_TASKS" TORCH_HOME="$TORCH_CACHE" \
    PYTHONPATH="$ROOT:$REPO${PYTHONPATH:+:$PYTHONPATH}" CUDA_VISIBLE_DEVICES="$GPU_IDS" \
    "$PYTHON_BIN" main.py "$METHOD" "$CONFIG" --output_dir "$OUT_ROOT" --run_id source-planar-v1 \
    --pin_memory --distributed_nproc_per_node "${#GPUS[@]}" --distributed_do_spawn_workers \
    --mixin_config "panouav_eval_$SPLIT" --mixin_config "${MIXIN%.yaml}" --weight_path "$CHECKPOINT"
)
OPE_ZIP="$(find "$OUT_ROOT/source-planar-v1" -type f -name ope_results.zip -print -quit)"
[[ -n "$OPE_ZIP" ]] || { echo "No Trackit OPE output" >&2; exit 1; }
"$PYTHON_BIN" "$ROOT/scripts/convert_trackit_ope.py" --zip "$OPE_ZIP" --model "$MODEL" --split "$SPLIT" \
  --data-root "$DATA_ROOT" --run-manifest "$OUT_ROOT/source-planar-v1/native_protocol.json" --out "$OUT_ROOT/predictions.json" "${LIMIT_ARGS[@]}"
"$PYTHON_BIN" "$ROOT/scripts/evaluate_predictions.py" --predictions "$OUT_ROOT/predictions.json" \
  --data-root "$DATA_ROOT" --split "$SPLIT" --model "$MODEL" --mode vision --out "$OUT_ROOT/evaluation.json" \
  "${LIMIT_ARGS[@]}"
