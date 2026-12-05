#!/usr/bin/env python3
"""Merge deterministic task-sharded prediction JSON files.

The command validates that every expected PanoUAV task is present exactly once,
so a missing GPU shard cannot silently produce a partial benchmark result.
"""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pano_track.training import dataset_signature, final_tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "final")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expected-tasks", type=int)
    parser.add_argument("--max-tasks", type=int, help="Validate a deterministic prefix smoke subset.")
    args = parser.parse_args()

    files = sorted(args.input_dir.glob(f"{args.split}.shard-*.json"))
    if not files:
        raise SystemExit(f"No shard files found in {args.input_dir} for {args.split}")
    merged_predictions = {}
    merged_elapsed = {}
    modes = set()
    data_roots = set()
    signatures = set()
    inference_configs = set()
    shard_ids = []
    for path in files:
        document = json.loads(path.read_text())
        if document.get("model") != args.model:
            raise SystemExit(f"{path}: model mismatch: {document.get('model')!r}")
        if document.get("split") != args.split:
            raise SystemExit(f"{path}: split mismatch")
        modes.add(document.get("mode"))
        data_roots.add(document.get("data_root"))
        signatures.add(document.get("dataset_signature"))
        inference_configs.add(json.dumps(document.get("inference_config"), sort_keys=True))
        shard_ids.append(document.get("task_shard_index"))
        for task_id, values in document.get("predictions", {}).items():
            if task_id in merged_predictions:
                raise SystemExit(f"Duplicate task in prediction shards: {task_id}")
            merged_predictions[task_id] = values
        for task_id, elapsed in document.get("elapsed_seconds", {}).items():
            if task_id in merged_elapsed:
                raise SystemExit(f"Duplicate elapsed time in prediction shards: {task_id}")
            merged_elapsed[task_id] = elapsed
    if len(modes) != 1:
        raise SystemExit(f"Shard modes disagree: {sorted(modes)}")
    if len(data_roots) != 1:
        raise SystemExit("Shard data roots disagree")
    if len(signatures) != 1 or None in signatures:
        raise SystemExit("Shard dataset signatures are missing or disagree")
    if len(inference_configs) != 1:
        raise SystemExit("Shard inference configurations disagree (checkpoint, crop, or coordinate bridge)")
    expected_tasks = final_tasks(
        args.data_root,
        args.split,
        check_files=True,
        strict_frame_count=True,
        max_tasks=args.max_tasks,
    )
    expected = args.expected_tasks if args.expected_tasks is not None else len(expected_tasks)
    expected_ids = {task.task_id for task in expected_tasks}
    current_signature = dataset_signature(expected_tasks)
    if next(iter(signatures)) != current_signature:
        raise SystemExit("Prediction shards were produced from a different dataset revision")
    actual_ids = set(merged_predictions)
    unknown = sorted(actual_ids - expected_ids)
    missing = sorted(expected_ids - actual_ids)
    if unknown:
        raise SystemExit(f"Unknown tasks in shards: {unknown[:3]}")
    if missing:
        raise SystemExit(f"Missing {len(missing)} tasks after merge; first: {missing[:3]}")
    if len(merged_predictions) != expected:
        raise SystemExit(f"Expected {expected} tasks, merged {len(merged_predictions)}")
    if set(merged_elapsed) != actual_ids:
        raise SystemExit("elapsed_seconds does not cover exactly the merged task set")
    result = {
        "schema_version": 2,
        "model": args.model,
        "mode": next(iter(modes)),
        "split": args.split,
        "data_root": next(iter(data_roots)),
        "task_shards": sorted(shard_ids),
        "merged_task_count": len(merged_predictions),
        "dataset_signature": current_signature,
        "predictions": dict(sorted(merged_predictions.items())),
        "elapsed_seconds": dict(sorted(merged_elapsed.items())),
    }
    inference_config = json.loads(next(iter(inference_configs)))
    if inference_config is not None:
        result["inference_config"] = inference_config
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"merged {len(merged_predictions)} tasks from {len(files)} shards -> {args.out}")


if __name__ == "__main__":
    main()
