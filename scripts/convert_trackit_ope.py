#!/usr/bin/env python3
"""Convert a Trackit OPE zip into the common planar prediction document."""

import argparse
import json
from pathlib import Path
import pickle
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pano_track.native_protocol import PROTOCOL, clip_box
from pano_track.training import final_tasks, dataset_signature


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=("vision", "language", "vl"), default="vision")
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/final")
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run-manifest", type=Path, required=True, help="Native run provenance created BEFORE Trackit inference.")
    args = parser.parse_args()
    provenance = json.loads(args.run_manifest.read_text())
    if (provenance.get("inference_config", {}).get("protocol") != PROTOCOL
            or provenance.get("data_root") != str(args.data_root.resolve())
            or not args.zip.resolve().is_relative_to(args.run_manifest.parent.resolve())):
        raise SystemExit("Trackit result does not belong to this native planar run")
    tasks = final_tasks(
        args.data_root,
        args.split,
        check_files=True,
        strict_frame_count=True,
        max_tasks=args.max_tasks,
    )
    sequence_to_task = {task.task_id.replace("/", "__"): task for task in tasks}
    if len(sequence_to_task) != len(tasks):
        raise RuntimeError("PanoUAV task IDs collide after Trackit sequence-name encoding")

    predictions = {}
    elapsed = {}
    with zipfile.ZipFile(args.zip) as archive:
        result_files = [name for name in archive.namelist() if name.endswith("/eval.pkl")]
        for name in result_files:
            sequence_name = Path(name).parent.name
            task = sequence_to_task.get(sequence_name)
            if task is None:
                continue
            result = pickle.loads(archive.read(name))
            boxes = np.asarray(result["bounding_box"], dtype=np.float64)
            times = np.asarray(result["time"], dtype=np.float64)
            if boxes.shape != (len(task.frames), 4):
                raise ValueError(f"{name}: boxes have shape {boxes.shape}, expected {(len(task.frames), 4)}")
            task_predictions = []
            for x1, y1, x2, y2 in boxes:
                x, y, width, height = x1, y1, x2 - x1, y2 - y1
                bbox = clip_box((x, y, width, height), task.width, task.height)
                task_predictions.append(None if bbox is None else {
                    "bbox": list(bbox), "segments": [list(bbox)],
                })
            predictions[task.task_id] = task_predictions
            elapsed[task.task_id] = float(np.maximum(times, 0.0).sum())

    missing = sorted(set(task.task_id for task in tasks) - set(predictions))
    if missing:
        raise SystemExit(f"Trackit zip is missing {len(missing)} PanoUAV tasks; first: {missing[:3]}")
    document = {
        "schema_version": 2,
        "inference_config": provenance["inference_config"],
        "dataset_signature": dataset_signature(tasks),
        "model": args.model,
        "mode": args.mode,
        "split": args.split,
        "data_root": str(args.data_root.resolve()),
        "predictions": predictions,
        "elapsed_seconds": elapsed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n")
    print(f"converted {len(predictions)} tasks from {args.zip} to {args.out}")


if __name__ == "__main__":
    main()
