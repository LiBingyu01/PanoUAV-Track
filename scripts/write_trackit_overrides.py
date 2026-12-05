#!/usr/bin/env python3
"""Write portable runtime overrides for DTPTrack training."""

import argparse
import json
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("DTPTrack",), required=True)
    parser.add_argument("--phase", choices=("train", "eval"), required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument(
        "--checkpoint-interval", "--validation-interval",
        dest="checkpoint_interval", type=int, default=5,
        help="Checkpoint cadence; --validation-interval is a compatibility alias",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--samples-per-epoch", type=int, default=60000)
    parser.add_argument("--val-samples", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dinov2", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--schedule-report", type=Path)
    args = parser.parse_args()
    if min(args.epochs, args.checkpoint_interval, args.batch_size, args.samples_per_epoch, args.val_samples) <= 0:
        parser.error("epochs, batch size, and sample counts must be positive")
    if args.workers < 0:
        parser.error("workers must be non-negative")
    if not args.dinov2.is_file():
        parser.error(f"DINOv2 initialization checkpoint is missing: {args.dinov2}")

    if args.phase == "train":
        values = [
            {"path": "run.profiling.enabled", "value": False},
            {
                "path": "run.runner.train.torch_compile",
                "value": {
                    "enabled": True,
                    "parameters": {"mode": "reduce-overhead", "dynamic": False},
                },
            },
            {
                "path": "run.runner.train.optimization.lr_scheduler.parameters.warmup_epochs",
                "value": max(1, round(2 * args.epochs / 170)),
            },
            {"path": "run.num_epochs", "value": args.epochs},
            {
                "path": "run.task.val.epoch_trigger",
                "value": {"values": []},
            },
            {
                "path": "run.checkpoint",
                "value": [{
                    "type": "regular",
                    "epoch_trigger": {"interval": args.checkpoint_interval, "last": True},
                    "resumable": True,
                    "max_to_keep": -1,
                }],
            },
            {
                "path": ["run.data.train.global_batch_size", "run.data.val.global_batch_size"],
                "value": args.batch_size,
            },
            {"path": "run.data.train.sampler.samples_per_epoch", "value": args.samples_per_epoch},
            {"path": "run.data.val.sampler.samples_per_epoch", "value": args.val_samples},
            {
                "path": ["run.data.train.num_workers", "run.data.val.num_workers"],
                "value": args.workers,
            },
        ]
    else:
        values = [
            {"path": "run.profiling.enabled", "value": False},
            {"path": "run.data.eval.batch_size", "value": args.batch_size},
            {"path": "run.data.eval.num_workers", "value": args.workers},
        ]
    if args.model == "DTPTrack":
        values.append({
            "path": "model.backbone.parameters.pretrained_cfg_overlay",
            "value": {"file": str(args.dinov2.resolve())},
        })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(yaml.safe_dump(values, sort_keys=False))
    if args.schedule_report is not None and args.phase == "train":
        args.schedule_report.parent.mkdir(parents=True, exist_ok=True)
        args.schedule_report.write_text(json.dumps({
            "model": args.model,
            "original_epochs": 170,
            "epochs": args.epochs,
            "scheduler": "cosine_per_iteration",
            "scheduler_horizon_epochs": args.epochs,
            "warmup_epochs": max(1, round(2 * args.epochs / 170)),
            "optimization": {
                "optimizer": "AdamW",
                "base_lr": 1e-4,
                "weight_decay": 0.1,
                "minimum_lr": 1e-6,
                "warmup_lr": 1e-7,
            },
            "checkpoint_interval": args.checkpoint_interval,
            "native_pair_validation": "disabled",
            "checkpoint_selection": "top_3_proxy_candidates_then_full_val_then_best_test",
        }, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
