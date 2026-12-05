#!/usr/bin/env bash
set -euo pipefail

# Sequential four-GPU training and evaluation for the two language trackers.
# Each model resumes from its latest locally generated checkpoint after a
# restart. Only generic encoder initialization under checkpoints/ is allowed.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-$ROOT/data/final_V2}"
RESULT_ROOT="${RESULT_ROOT:-$ROOT/results/native_source/language_training}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venvs/language_tracking/bin/python}"
GPU_IDS="${GPU_IDS:-0,1,2,3}"
EPOCHS="${EPOCHS:-100}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-5}"
SAMPLES_PER_EPOCH="${SAMPLES_PER_EPOCH:-60000}"
VAL_SAMPLES="${VAL_SAMPLES:-10000}"
MAX_VAL_CHECKPOINTS="${MAX_VAL_CHECKPOINTS:-3}"
RUN_NAME="${RUN_NAME:-source_planar_encoder_init_100ep}"
VALIDATE_DATA="${VALIDATE_DATA:-0}"

mkdir -p "$RESULT_ROOT/orchestration/logs"
STATUS="$RESULT_ROOT/orchestration/status.tsv"
printf '%s\n' "$$" > "$RESULT_ROOT/orchestration/worker.pid"
CURRENT_MODEL="startup"
CURRENT_LOG="$RESULT_ROOT/orchestration/nohup.log"

record_failure() {
  local rc=$?
  if [[ "$rc" -ne 0 ]]; then
    printf '%s\tfailed(exit=%s)\t%s\t%s\n' \
      "$CURRENT_MODEL" "$rc" "$(date -u +%FT%TZ)" "$CURRENT_LOG" >> "$STATUS"
  fi
}
trap record_failure EXIT

if [[ "$EPOCHS" != 100 ]]; then
  echo "Fair V2 protocol requires EPOCHS=100, got $EPOCHS" >&2
  exit 2
fi
if [[ "$GPU_IDS" != "0,1,2,3" ]]; then
  echo "This run is fixed to four GPUs 0,1,2,3, got $GPU_IDS" >&2
  exit 2
fi
if [[ ! -d "$DATA_ROOT/train" || ! -d "$DATA_ROOT/val" || ! -d "$DATA_ROOT/test" ]]; then
  echo "Missing final_V2 train/val/test under $DATA_ROOT" >&2
  exit 1
fi
if [[ "$RESULT_ROOT" == *checkpoints_pretrained* ]]; then
  echo "Refusing a result path under checkpoints_pretrained" >&2
  exit 1
fi

printf 'model\tstate\tutc_time\tlog\n' > "$STATUS"

run_model() {
  local model="$1" variant="$2" batch_size="$3"
  local log="$RESULT_ROOT/orchestration/logs/$model.log"
  CURRENT_MODEL="$model"
  CURRENT_LOG="$log"
  printf '%s\trunning\t%s\t%s\n' "$model" "$(date -u +%FT%TZ)" "$log" >> "$STATUS"
  MODEL="$model" MODE=language VARIANT="$variant" \
    DATA_ROOT="$DATA_ROOT" RESULT_ROOT="$RESULT_ROOT" RUN_NAME="$RUN_NAME" \
    GPU_IDS="$GPU_IDS" TRAIN_GPU_IDS="$GPU_IDS" EVAL_GPU_IDS="$GPU_IDS" \
    PYTHON_BIN="$PYTHON_BIN" EPOCHS="$EPOCHS" \
    CHECKPOINT_INTERVAL="$CHECKPOINT_INTERVAL" BATCH_SIZE="$batch_size" \
    WORKERS=16 SAMPLES_PER_EPOCH="$SAMPLES_PER_EPOCH" VAL_SAMPLES="$VAL_SAMPLES" \
    MAX_VAL_CHECKPOINTS="$MAX_VAL_CHECKPOINTS" VALIDATE_DATA="$VALIDATE_DATA" \
    "$ROOT/scripts/run_ltr_train_eval.sh" >> "$log" 2>&1
  printf '%s\tcomplete\t%s\t%s\n' "$model" "$(date -u +%FT%TZ)" "$log" >> "$STATUS"
}

run_model JointNLT swin_b_ep300 8
run_model MVLM mvlm_TF 16
printf 'all\tcomplete\t%s\t%s\n' "$(date -u +%FT%TZ)" "$RESULT_ROOT" >> "$STATUS"
CURRENT_MODEL="complete"
trap - EXIT
