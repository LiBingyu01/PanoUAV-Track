#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export MODEL=LETrack MODE=vision SPLIT=test
export PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venvs/visual_tracking/bin/python}"
export CHECKPOINT="${CHECKPOINT:-$ROOT/checkpoints_pretrained/LETrack/LETrack_ep0298.pth.tar}"
export VARIANT=baseline_WOCE
export DATA_ROOT="${DATA_ROOT:-$ROOT/data/final_V2}"
export OUT_ROOT="${OUT_ROOT:-$ROOT/results/zero-shot_final/01_visual/LETrack}"
export GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
export DATA_CHECK_MODE=none
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
mkdir -p "$OUT_ROOT/orchestration"
exec 9>"$OUT_ROOT/orchestration/run.lock"
flock -n 9 || { echo 'A LETrack evaluation is already running in this output directory.' >&2; exit 1; }

write_status() {
    "$PYTHON_BIN" - "$OUT_ROOT/orchestration/status.json" "$1" "$2" "$$" <<'PY'
from pathlib import Path
from datetime import datetime, timezone
import json, sys
p = Path(sys.argv[1])
d = {'model': 'LETrack', 'state': sys.argv[2], 'exit_code': int(sys.argv[3]),
     'pid': int(sys.argv[4]), 'updated_at_utc': datetime.now(timezone.utc).isoformat()}
tmp = p.with_suffix('.tmp')
tmp.write_text(json.dumps(d, indent=2) + '\n')
tmp.replace(p)
PY
}
finish() {
    code=$?
    if [[ "$code" != 0 ]]; then write_status failed "$code"; fi
}
trap finish EXIT
printf '%s\n' "$$" > "$OUT_ROOT/orchestration/run.pid"
write_status inference 0
bash "$ROOT/scripts/run_visual_pretrained.sh"
write_status five_metrics 0
"$PYTHON_BIN" "$ROOT/scripts/calculate_final_five_metrics.py" \
    --predictions "$OUT_ROOT/predictions/LETrack/test.json" \
    --evaluation "$OUT_ROOT/evaluations/LETrack/test.json" \
    --output "$OUT_ROOT/five_metrics" --model LETrack
write_status completed 0
