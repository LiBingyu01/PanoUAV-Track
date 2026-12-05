#!/usr/bin/env python3
"""Audit the project-side adapter registry and checkpoint readiness."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pano_track.adapters import DEFAULT_MODES, SSIA_MODELS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-ready", action="store_true")
    args = parser.parse_args()
    document = json.loads((ROOT / "configs" / "model_adapters.json").read_text())
    registered = set(document["models"])
    expected = set(DEFAULT_MODES)
    if registered != expected:
        raise SystemExit(f"Adapter registry mismatch: missing={sorted(expected - registered)} extra={sorted(registered - expected)}")
    status_path = ROOT / "checkpoints" / "download_status.json"
    status = json.loads(status_path.read_text()) if status_path.is_file() else {"models": {}}
    failures = []
    print("MODEL\tMODE\tCHECKPOINT\tSAM")
    for model in sorted(DEFAULT_MODES):
        checkpoint_ready = bool(status.get("models", {}).get(model, {}).get("ready"))
        inference_only = bool(document["models"][model].get("inference_only"))
        print(f"{model}\t{DEFAULT_MODES[model]}\t{checkpoint_ready}\t{inference_only}")
        if args.require_ready and not checkpoint_ready:
            failures.append(model)
    if failures:
        raise SystemExit(f"Checkpoint-incomplete adapters: {', '.join(failures)}")
    print(f"adapters={len(expected)} ssia_excluded={len(SSIA_MODELS)}")


if __name__ == "__main__":
    main()
