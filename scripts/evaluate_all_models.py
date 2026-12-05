#!/usr/bin/env python3
"""Score prediction files from all non-SSIA models with one protocol.

Expected layout (one file per model):
``predictions/<model>/<split>.json``. Files are generated in each model's
isolated environment by ``run_model_adapter.py``; this command needs only the
common NumPy/Pillow environment and never imports model code.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pano_track.adapters import DEFAULT_MODES, SSIA_MODELS
from pano_track.evaluation import evaluate_prediction_document
from pano_track.metrics import write_evaluation
from pano_track.model_interfaces import get_model_spec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-root", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "final")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--models", nargs="*", choices=sorted(DEFAULT_MODES))
    parser.add_argument("--max-tasks", type=int)
    args = parser.parse_args()
    selected = tuple(args.models or DEFAULT_MODES)
    rows = {}
    for model in selected:
        if model in SSIA_MODELS:
            raise SystemExit(f"SSIA model selected: {model}")
        path = args.predictions_root / model / f"{args.split}.json"
        if not path.is_file():
            raise SystemExit(f"Missing prediction file for {model}: {path}")
        document = json.loads(path.read_text())
        mode = document.get("mode") or DEFAULT_MODES[model]
        if mode not in get_model_spec(model).benchmark_modes:
            raise SystemExit(
                f"Prediction mode {mode!r} is not approved for {model}; "
                f"allowed={get_model_spec(model).benchmark_modes}"
            )
        bundle = evaluate_prediction_document(
            args.data_root,
            args.split,
            document,
            mode,
            max_tasks=args.max_tasks,
        )
        output = args.out_root / model / f"{args.split}.json"
        write_evaluation(output, bundle.aggregate, bundle.per_task, {
            "model": model,
            "mode": mode,
            "split": args.split,
            "prediction_file": str(path.resolve()),
            "inference_config": document.get("inference_config"),
        })
        rows[model] = bundle.aggregate
        print(f"{model}: {bundle.aggregate}")
    args.out_root.mkdir(parents=True, exist_ok=True)
    (args.out_root / f"all_{args.split}.json").write_text(
        json.dumps({"split": args.split, "models": rows}, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
