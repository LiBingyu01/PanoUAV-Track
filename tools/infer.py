#!/usr/bin/env python3
"""Unified direct-inference launcher for baselines and PUTrack."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "weights/manifest.json").read_text())
DEFAULT_MODE = {"DUTrack": "vision", "UETrack": "vl", "UVLTrack": "vl", "JointNLT": "language", "MVLM": "language"}


def find_weight(model: str, regime: str) -> dict:
    matches = [x for x in MANIFEST["weights"] if x["model"] == model and x["regime"] == regime]
    if not matches:
        raise SystemExit(f"No published {regime} checkpoint for {model}; see weights/manifest.json")
    return matches[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="OSTrack, PUTrack, ORTrack, ...")
    parser.add_argument("--regime", choices=("zero_shot", "fine_tuned"), default="zero_shot")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/final_V2")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--checkpoint", type=Path, help="Override the manifest checkpoint")
    parser.add_argument("--variant")
    parser.add_argument("--config", type=Path, default=ROOT / "models/01_visual/PUTrack/configs/default.json")
    args = parser.parse_args()
    # PUTrack has its own manifest entry even though its zero-shot run reuses
    # the official OSTrack tracker checkpoint. This keeps the download target
    # (`checkpoints_pretrained/PUTrack/...`) aligned with the inference lookup.
    item = find_weight(args.model, args.regime)
    if args.checkpoint:
        checkpoint = args.checkpoint
    else:
        source = ROOT / item.get("source_override", item["source"])
        downloaded = ROOT / "checkpoints_pretrained" / item["target"]
        checkpoint = source if source.is_file() else downloaded
    if not checkpoint.is_file():
        raise SystemExit(f"Checkpoint is not present: {checkpoint}\nRun tools/download_release_weights.py first or pass --checkpoint.")
    variant = args.variant or item.get("variant", "")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.model == "PUTrack":
        command = ["bash", str(ROOT / "models/01_visual/PUTrack/run_putrack.sh"),
                   "--config", str(args.config), "--split", args.split,
                   "--gpus", args.gpus, "--checkpoint", str(checkpoint),
                   "--data-root", str(args.data_root), "--output", str(args.output)]
        if args.max_tasks is not None:
            command += ["--max-tasks", str(args.max_tasks)]
    else:
        env = dict(os.environ, MODEL=args.model, MODE=DEFAULT_MODE.get(args.model, "vision"),
                   SPLIT=args.split, DATA_ROOT=str(args.data_root), OUT_ROOT=str(args.output),
                   GPU_IDS=args.gpus, CHECKPOINT=str(checkpoint), VARIANT=variant,
                   PYTHON_BIN=os.environ.get("PYTHON_BIN", "python"))
        if args.max_tasks is not None:
            env["MAX_TASKS"] = str(args.max_tasks)
        command = ["bash", str(ROOT / "scripts/run_sharded_model_eval.sh")]
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        return
    subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
