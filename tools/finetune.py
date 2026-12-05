#!/usr/bin/env python3
"""Train an upstream tracker with the PanoUAV train/val/best/test protocol."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("DTPTrack", "DUTrack", "JointNLT", "MVLM", "ORTrack", "OSTrack", "SGLATrack", "UETrack", "UVLTrack"))
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/final_V2")
    parser.add_argument("--output", type=Path, default=ROOT / "results/finetune")
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--checkpoint-interval", type=int, default=5)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--samples-per-epoch", type=int, default=60000)
    parser.add_argument("--val-samples", type=int, default=10000)
    parser.add_argument("--run-name", default="panouav_finetune")
    parser.add_argument("--smoke", action="store_true", help="Use one epoch and one task for a launch check")
    args = parser.parse_args()
    env = dict(os.environ, MODEL=args.model, DATA_ROOT=str(args.data_root),
               RESULT_ROOT=str(args.output), RUN_NAME=args.run_name,
               GPU_IDS=args.gpus, TRAIN_GPU_IDS=args.gpus, EVAL_GPU_IDS=args.gpus,
               EPOCHS=str(1 if args.smoke else args.epochs),
               CHECKPOINT_INTERVAL=str(1 if args.smoke else args.checkpoint_interval),
               WORKERS=str(0 if args.smoke else args.workers),
               SAMPLES_PER_EPOCH=str(4 if args.smoke else args.samples_per_epoch),
               VAL_SAMPLES=str(4 if args.smoke else args.val_samples),
               PROFILE="smoke" if args.smoke else "full")
    if args.batch_size is not None:
        env["BATCH_SIZE"] = str(args.batch_size)
    subprocess.run(["bash", str(ROOT / "scripts/run_one_model.sh")], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
