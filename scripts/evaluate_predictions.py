#!/usr/bin/env python3
"""Evaluate serialized predictions with the common PanoUAV protocol.

Input JSON format::

    {"predictions": {"light/seq/track-1": [{"bbox": [x,y,w,h]}, ...]},
     "elapsed_seconds": {"light/seq/track-1": 1.25}}

Lists may be aligned to all frames or to frames from ``init_frame``.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pano_track.metrics import evaluate_task, aggregate_results, write_evaluation
from pano_track.training import final_tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "final")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="external")
    parser.add_argument("--mode", choices=("vision", "language", "vl"), default="vision")
    parser.add_argument("--max-tasks", type=int)
    args = parser.parse_args()
    document = json.loads(args.predictions.read_text())
    predictions = document.get("predictions", document)
    elapsed = document.get("elapsed_seconds", {})
    rows = []
    per_task = {}
    missing = []
    tasks = final_tasks(
        args.data_root,
        args.split,
        check_files=True,
        strict_frame_count=True,
        max_tasks=args.max_tasks,
    )
    expected_ids = {task.task_id for task in tasks}
    extra = sorted(set(predictions) - expected_ids)
    if extra:
        raise SystemExit(f"Predictions contain {len(extra)} unknown tasks; first: {extra[:3]}")
    for task in tasks:
        if task.task_id not in predictions:
            missing.append(task.task_id)
            continue
        duration = elapsed.get(task.task_id) if isinstance(elapsed, dict) else None
        result = evaluate_task(task, predictions[task.task_id], duration, mode=args.mode)
        rows.append(result)
        per_task[task.task_id] = result.as_dict()
    if missing:
        raise SystemExit(f"Missing predictions for {len(missing)} tasks; first: {missing[:3]}")
    total_elapsed = None
    if isinstance(elapsed, dict) and elapsed:
        missing_times = expected_ids - set(elapsed)
        if missing_times:
            raise SystemExit(
                f"elapsed_seconds is partial; missing {len(missing_times)} tasks; first: {sorted(missing_times)[:3]}"
            )
        total_elapsed = sum(float(elapsed[task_id]) for task_id in expected_ids)
    aggregate = aggregate_results(rows, total_elapsed)
    write_evaluation(args.out, aggregate, per_task, {"model": args.model, "mode": args.mode, "split": args.split,
        "data_root": str(args.data_root.resolve()),
        "prediction_file": str(args.predictions.resolve()),
        "inference_config": document.get("inference_config")})
    print(json.dumps(aggregate, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
