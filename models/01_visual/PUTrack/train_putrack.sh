#!/usr/bin/env bash
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$REPO/../../.." && pwd)"
OUTPUT="${OUTPUT:-$ROOT/results/PUTrack/z_trained_final/PUTrack}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venvs/language_tracking/bin/python}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1
if [[ -d "$OUTPUT/runtime_deps" ]]; then
  export PYTHONPATH="$OUTPUT/runtime_deps${PYTHONPATH:+:$PYTHONPATH}"
fi
IFS=',' read -r -a GPUS <<< "$GPU_IDS"
exec "$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node="${#GPUS[@]}" \
  "$REPO/putrack/train.py" --data-root "${DATA_ROOT:-$ROOT/data/final_V2}" \
  --output "$OUTPUT/native_train" --epochs "${EPOCHS:-100}" \
  --checkpoint-interval "${CHECKPOINT_INTERVAL:-5}" \
  --batch-size "${BATCH_SIZE:-64}" --workers "${WORKERS:-16}" \
  --samples-per-epoch "${SAMPLES_PER_EPOCH:-60000}" \
  --val-samples "${VAL_SAMPLES:-10000}" --seed "${SEED:-42}" "$@"
