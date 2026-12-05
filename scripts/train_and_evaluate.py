#!/usr/bin/env python3
"""Run the common PanoUAV train -> val -> best -> test lifecycle.

Upstream repositories are intentionally isolated.  A model adapter is supplied
as ``module:factory`` and implements the small PanoRunner contract documented
in ``pano_track/experiment.py``.  ``--prepare-only`` is useful before the
upstream environment is installed and writes the exact final-tree manifests.
"""

import argparse
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pano_track.experiment import run_experiment
from pano_track.training import final_tasks, write_split_manifest


def _load_factory(value: str):
    if ":" not in value:
        raise ValueError("--adapter must be module:factory")
    module_name, function_name = value.split(":", 1)
    module = importlib.import_module(module_name)
    factory = getattr(module, function_name)
    if not callable(factory):
        raise TypeError(f"Adapter factory is not callable: {value}")
    return factory


def _checkpoint_state(model: str):
    path = ROOT / "checkpoints" / model / "manifest.json"
    if not path.is_file():
        return path, None
    return path, json.loads(path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "final")
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=("vision", "language", "vl"), default="vision")
    parser.add_argument("--adapter", help="Python factory module:callable; required for training")
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--run-name", default="default")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--validation-interval", type=int, default=5)
    parser.add_argument("--crop-width", type=int, default=512)
    parser.add_argument("--crop-height", type=int, default=512)
    parser.add_argument("--max-frames-per-task", type=int)
    parser.add_argument("--manifest-dir", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--allow-incomplete-initialization",
        action="store_true",
        help="Allow an adapter to start without every registered paper initialization dependency",
    )
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    manifest_dir = (args.manifest_dir or args.output_root / args.model / args.run_name / "manifests").resolve()
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_stats = {
        split: write_split_manifest(
            data_root,
            split,
            manifest_dir / f"{split}.json",
            check_files=True,
            strict_frame_count=True,
            include_ground_truth=split == "train",
            mode=args.mode,
        )
        for split in ("train", "val", "test")
    }
    print(json.dumps({"data_root": str(data_root), "manifests": manifest_stats}, indent=2))
    if args.prepare_only:
        return
    if not args.adapter:
        parser.error("--adapter is required unless --prepare-only is set")

    checkpoint_manifest_path, checkpoint_manifest = _checkpoint_state(args.model)
    if checkpoint_manifest is None:
        parser.error(
            f"Missing {checkpoint_manifest_path}; run "
            f"'python scripts/download_checkpoints.py --download --model {args.model}'"
        )
    if not checkpoint_manifest.get("ready") and not args.allow_incomplete_initialization:
        missing = [
            item.get("name", item.get("artifact", "unknown"))
            for item in checkpoint_manifest.get("dependencies", [])
            if item.get("status") not in ("present", "downloaded", "linked", "present_copy")
        ]
        reason = checkpoint_manifest.get("reason")
        parser.error(
            f"{args.model} initialization is incomplete: {missing or reason or 'unknown dependency'}. "
            "Run the checkpoint downloader or explicitly pass --allow-incomplete-initialization."
        )

    factory = _load_factory(args.adapter)
    context = SimpleNamespace(
        root=ROOT,
        data_root=data_root,
        model=args.model,
        mode=args.mode,
        output_root=args.output_root.resolve(),
        run_name=args.run_name,
        checkpoints=ROOT / "checkpoints" / args.model,
        checkpoint_manifest=checkpoint_manifest,
        default_variant=checkpoint_manifest.get("default_variant"),
        manifests=manifest_dir,
    )
    runner = factory(context)
    required_methods = ("train_epoch", "predict", "save_checkpoint", "load_checkpoint")
    missing_methods = [name for name in required_methods if not callable(getattr(runner, name, None))]
    if missing_methods:
        raise TypeError(f"Adapter runner is missing methods: {missing_methods}")
    summary = run_experiment(
        runner,
        data_root=data_root,
        model_name=args.model,
        output_root=args.output_root,
        mode=args.mode,
        run_name=args.run_name,
        epochs=args.epochs,
        validation_interval=args.validation_interval,
        crop_size=(args.crop_width, args.crop_height),
        max_frames_per_task=args.max_frames_per_task,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
