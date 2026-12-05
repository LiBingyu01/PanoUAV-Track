#!/usr/bin/env python3
"""Run one unchanged upstream model through the PanoUAV adapter contract.

This command is executed from the model's isolated environment. The native
factory is supplied as ``module:callable`` and must construct the original
tracker/predictor using the checkpoint paths in ``context.checkpoints``. The
adapter itself only handles PanoUAV prompts, full-frame calls, and output shape.
"""

import argparse
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pano_track.adapters import DEFAULT_MODES, SSIA_MODELS, AdapterContext, build_model_adapter
from pano_track.experiment import build_inference_task
from pano_track.model_interfaces import get_model_spec
from pano_track.training import dataset_signature, final_tasks
from pano_track.native_protocol import inference_config


def _load_factory(value: str):
    if ":" not in value:
        raise ValueError("--native-factory must be module:callable")
    module_name, function_name = value.split(":", 1)
    module = importlib.import_module(module_name)
    factory = getattr(module, function_name)
    if not callable(factory):
        raise TypeError(f"Native factory is not callable: {value}")
    return factory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(DEFAULT_MODES))
    parser.add_argument("--mode", choices=("vision", "language", "vl"))
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "final_V2")
    parser.add_argument("--native-factory", required=True, help="module:callable in the upstream model environment")
    parser.add_argument("--checkpoint", type=Path, help="Final native tracker checkpoint (never a backbone-only fallback).")
    parser.add_argument("--variant", help="Native experiment/config variant override.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument(
        "--dataset-signature",
        help="Precomputed signature from the parent scheduler; avoids one full metadata scan per shard.",
    )
    data_checks = parser.add_mutually_exclusive_group()
    data_checks.add_argument(
        "--audited-data",
        action="store_true",
        help="Trust a successful current_resolution_audit_report.json instead of restating every frame path.",
    )
    data_checks.add_argument(
        "--skip-file-checks",
        action="store_true",
        help="Load the selected split without a full-tree audit or a preliminary frame-file scan.",
    )
    parser.add_argument("--resume", action="store_true", help="Resume a validated partial shard output.")
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=0,
        help="Atomically checkpoint shard predictions every N completed tasks (0 disables).",
    )
    parser.add_argument(
        "--task-shard-index",
        type=int,
        default=0,
        help="Zero-based task shard index for multi-GPU inference.",
    )
    parser.add_argument(
        "--task-shard-count",
        type=int,
        default=1,
        help="Number of task shards; tasks are assigned by stable index modulo this count.",
    )
    args = parser.parse_args()
    if args.model in SSIA_MODELS:
        parser.error("SSIA models are intentionally excluded")
    mode = args.mode or DEFAULT_MODES[args.model]
    spec = get_model_spec(args.model)
    if mode not in spec.benchmark_modes:
        parser.error(f"{args.model} does not support mode={mode}; allowed={spec.benchmark_modes}")
    checkpoint_manifest_path = ROOT / "checkpoints" / args.model / "manifest.json"
    if not checkpoint_manifest_path.is_file():
        parser.error(f"Missing checkpoint manifest: {checkpoint_manifest_path}")
    checkpoint_manifest = json.loads(checkpoint_manifest_path.read_text())
    if not checkpoint_manifest.get("ready"):
        parser.error(f"{args.model} checkpoint manifest is incomplete")
    context = AdapterContext(
        model=args.model,
        mode=mode,
        root=ROOT,
        repo=spec.repo_path,
        checkpoints=ROOT / "checkpoints" / args.model,
        checkpoint_manifest=checkpoint_manifest,
        default_variant=args.variant or checkpoint_manifest.get("default_variant"),
        config={
            "split": args.split,
            "checkpoint": str(args.checkpoint.resolve()) if args.checkpoint else None,
            "variant": args.variant,
        },
    )
    native_factory = _load_factory(args.native_factory)
    runner = build_model_adapter(args.model, context, native_factory, mode)
    if args.audited_data:
        audit_path = args.data_root / "current_resolution_audit_report.json"
        audit = json.loads(audit_path.read_text()) if audit_path.is_file() else {}
        if audit.get("target_size") != [1920, 960] or audit.get("errors") or not audit.get("frames"):
            parser.error(f"Missing or invalid full-tree audit report: {audit_path}")
    tasks = final_tasks(
        args.data_root,
        args.split,
        check_files=not (args.audited_data or args.skip_file_checks),
        strict_frame_count=not (args.audited_data or args.skip_file_checks),
        max_tasks=args.max_tasks,
    )
    if args.task_shard_count <= 0:
        parser.error("--task-shard-count must be positive")
    if args.task_shard_index < 0 or args.task_shard_index >= args.task_shard_count:
        parser.error("--task-shard-index must be in [0, task-shard_count)")
    if args.checkpoint_every < 0:
        parser.error("--checkpoint-every must be non-negative")
    total_tasks = len(tasks)
    signature = args.dataset_signature or dataset_signature(tasks)
    tasks = tasks[args.task_shard_index :: args.task_shard_count]
    prediction_document = {
        "schema_version": 2,
        "model": args.model,
        "mode": mode,
        "split": args.split,
        "data_root": str(args.data_root.resolve()),
        "task_shard_index": args.task_shard_index,
        "task_shard_count": args.task_shard_count,
        "total_tasks_before_sharding": total_tasks,
        "dataset_signature": signature,
        "predictions": {},
        "elapsed_seconds": {},
    }
    prediction_document["inference_config"] = inference_config(context, args.native_factory)
    if args.resume and args.out.is_file():
        previous = json.loads(args.out.read_text())
        identity_matches = (
            previous.get("model") == args.model
            and previous.get("mode") == mode
            and previous.get("split") == args.split
            and previous.get("data_root") == str(args.data_root.resolve())
            and previous.get("task_shard_index") == args.task_shard_index
            and previous.get("task_shard_count") == args.task_shard_count
            and previous.get("total_tasks_before_sharding") == total_tasks
            and previous.get("dataset_signature") == signature
            and previous.get("inference_config") == prediction_document.get("inference_config")
        )
        completed = set(previous.get("predictions", {}))
        expected_ids = {task.task_id for task in tasks}
        if (
            not identity_matches
            or set(previous.get("elapsed_seconds", {})) != completed
            or not completed <= expected_ids
        ):
            raise SystemExit(f"Refusing incompatible partial shard: {args.out}")
        prediction_document["predictions"].update(previous["predictions"])
        prediction_document["elapsed_seconds"].update(previous["elapsed_seconds"])

    def write_progress() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.out.with_suffix(args.out.suffix + ".tmp")
        temporary.write_text(json.dumps(prediction_document, indent=2, ensure_ascii=False) + "\n")
        temporary.replace(args.out)

    completed_this_run = 0
    for index, task in enumerate(tasks, start=1):
        if task.task_id in prediction_document["predictions"]:
            continue
        inference_task = build_inference_task(task, mode)
        predictions, elapsed = runner.predict(inference_task, args.split)
        prediction_document["predictions"][task.task_id] = [
            None if value is None else (
                {"bbox": list(value.bbox), "segments": [list(segment) for segment in (value.segments or ())]}
                if hasattr(value, "bbox") else value
            )
            for value in predictions
        ]
        prediction_document["elapsed_seconds"][task.task_id] = float(elapsed)
        completed_this_run += 1
        if args.checkpoint_every and completed_this_run % args.checkpoint_every == 0:
            write_progress()
        if index % 10 == 0 or index == len(tasks):
            print(f"[{args.model}] {index}/{len(tasks)} tasks", flush=True)
    write_progress()
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
