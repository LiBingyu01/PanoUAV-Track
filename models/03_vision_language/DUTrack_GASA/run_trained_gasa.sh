#!/usr/bin/env bash
set -euo pipefail
GASA_REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
GASA_PROJECT_ROOT="$(cd -- "$GASA_REPO_DIR/../../.." && pwd)"
GASA_PYTHON_BIN="${GASA_PYTHON:-$GASA_PROJECT_ROOT/.venvs/dutrack_gasa/bin/python}"
GASA_BASELINE="$GASA_PROJECT_ROOT/results/z_train_final/trained/DUTrack/source_planar_encoder_init_100ep/five_metrics/summary.json"
GASA_CHECKPOINT="$("$GASA_PYTHON_BIN" - "$GASA_BASELINE" <<'PY'
import json
from pathlib import Path
import sys

record = json.loads(Path(sys.argv[1]).read_text())['inference_config']
path = Path(record['checkpoint'])
stat = path.stat()
if (stat.st_size, stat.st_mtime_ns) != (record['checkpoint_bytes'], record['checkpoint_mtime_ns']):
    raise SystemExit('The checkpoint differs from the baseline test record')
print(path)
PY
)"
export GASA_PYTHON="$GASA_PYTHON_BIN"
exec bash "$GASA_REPO_DIR/run_gasa.sh" \
  --config "$GASA_REPO_DIR/configs/gasa/adaptive_1.25.json" \
  --checkpoint "$GASA_CHECKPOINT" --variant dutrack_256_full \
  --data-root "$GASA_PROJECT_ROOT/data/final_V2" --split test \
  --gpus "${GASA_GPU_IDS:-0,1,2,3,4,5,6,7}" \
  --output "${GASA_OUTPUT:-$GASA_PROJECT_ROOT/results/GASA/z_trained_final/DUTrack_GASA}"
