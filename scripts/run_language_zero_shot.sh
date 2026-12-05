#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export MODEL="${MODEL:?Set MODEL=JointNLT or MODEL=MVLM}"
case "$MODEL" in
  JointNLT)
    export CHECKPOINT="${CHECKPOINT:-$ROOT/checkpoints_pretrained/JointNLT/JointNLT_ep0300.pth.tar}"
    export VARIANT=swin_b_ep300 ;;
  MVLM)
    export CHECKPOINT="${CHECKPOINT:-$ROOT/checkpoints_pretrained/MVLM/MVLM_TF.pth.tar}"
    export VARIANT=mvlm_TF ;;
  *) echo "Unsupported language model: $MODEL" >&2; exit 2 ;;
esac
export MODE=language
export SPLIT="${SPLIT:-test}"
export DATA_ROOT="${DATA_ROOT:-$ROOT/data/final_V2}"
export OUT_ROOT="${OUT_ROOT:-$ROOT/results/native_source/zero-shot/$MODEL}"
export PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venvs/language_tracking/bin/python}"
export GPU_IDS="${GPU_IDS:-0,1,2,3}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
exec bash "$ROOT/scripts/run_sharded_model_eval.sh"
