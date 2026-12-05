#!/usr/bin/env bash
set -euo pipefail

# One model at a time; GPU_IDS controls task-level parallel inference.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export MODEL="${MODEL:?Set MODEL to a registered baseline}"
export DATA_ROOT="${DATA_ROOT:-$ROOT/data/final_V2}"
export SPLIT="${SPLIT:-test}"
export GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
export OUT_ROOT="${OUT_ROOT:-$ROOT/results/native_source/$(basename "$DATA_ROOT")/$MODEL}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
case "$MODEL" in
  SAM2.1|SAM2Long|SAM3.1)
    export PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/thinkcot/bin/python}"
    export FOUNDATION_MODELS="$MODEL"
    export FOUNDATION_MODE="${MODE:-vision}"
    export RESULT_ROOT="$OUT_ROOT"
    exec bash "$ROOT/scripts/run_foundation_test.sh" ;;
  DTPTrack)
    export PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/thinkcot/bin/python}"
    : "${CHECKPOINT:?DTPTrack requires its full tracker checkpoint, not DINOv2 backbone weights}"
    exec bash "$ROOT/scripts/run_trackit_inference.sh" ;;
  ODTrack|SGLATrack|MCITrack|MambaLCT)
    exec bash "$ROOT/scripts/run_visual_pretrained.sh" ;;
  JointNLT|MVLM)
    exec bash "$ROOT/scripts/run_language_zero_shot.sh" ;;
  OSTrack) DEFAULT_WEIGHT=OSTrack_ep0300.pth.tar; export MODE=vision ;;
  ORTrack)
    DEFAULT_WEIGHT=ORTrack_ep0300.pth.tar; export MODE=vision
    # Reuse the already installed timm 1.x dependency required by upstream ORTrack.
    ORTRACK_DEPS="$ROOT/results/zero-shot-000_trans_organized/runtime_deps/ortrack"
    if [[ -d "$ORTRACK_DEPS/timm" ]]; then
      export PYTHONPATH="$ORTRACK_DEPS${PYTHONPATH:+:$PYTHONPATH}"
    fi ;;

  DUTrack) DEFAULT_WEIGHT=DUTrack_ep0045.pth.tar; export MODE="${MODE:-vl}" ;;
  UVLTrack) DEFAULT_WEIGHT=UVLTrack_ep0300.pth.tar; export MODE="${MODE:-vl}" ;;
  UETrack) DEFAULT_WEIGHT=uetrack_base.tar; export MODE="${MODE:-vl}" ;;
  *) echo "Unknown or archived model: $MODEL" >&2; exit 2 ;;
esac
export PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venvs/language_tracking/bin/python}"
export CHECKPOINT="${CHECKPOINT:-$ROOT/checkpoints_pretrained/$MODEL/$DEFAULT_WEIGHT}"
exec bash "$ROOT/scripts/run_sharded_model_eval.sh"
