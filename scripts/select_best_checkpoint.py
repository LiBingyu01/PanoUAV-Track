#!/usr/bin/env python3
"""Select the native epoch checkpoint with the highest unified val AUC."""

import argparse
import json
import math
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path, help="Restrict selection to this run's fully evaluated candidates")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--print-path", action="store_true")
    args = parser.parse_args()

    checkpoints = sorted(args.checkpoint_dir.glob("*.pth.tar"))
    if args.candidate_manifest:
        selected = json.loads(args.candidate_manifest.read_text())["selected"]
        checkpoints = [Path(item["path"]).resolve() for item in selected]
        if not checkpoints or len(set(checkpoints)) != len(checkpoints):
            raise ValueError("Candidate manifest is empty or contains duplicate checkpoints")
        for checkpoint in checkpoints:
            if checkpoint.parent != args.checkpoint_dir.resolve() or not checkpoint.is_file():
                raise ValueError(f"Invalid candidate checkpoint: {checkpoint}")
    candidates = []
    for checkpoint in checkpoints:
        evaluation = args.evaluation_root / checkpoint.name / "evaluations" / args.model / "val.json"
        if not evaluation.is_file():
            if args.candidate_manifest:
                raise ValueError(f"Missing candidate validation: {evaluation}")
            continue
        document = json.loads(evaluation.read_text())
        auc = document.get("metrics", {}).get("AUC(%)")
        if not isinstance(auc, (int, float)) or not math.isfinite(auc):
            raise ValueError(f"No finite val AUC in {evaluation}")
        candidates.append({"checkpoint": str(checkpoint.resolve()), "val_auc": float(auc), "evaluation": str(evaluation.resolve())})
    if not candidates:
        raise SystemExit("No checkpoint has a matching unified val evaluation")
    best = max(candidates, key=lambda item: (item["val_auc"], item["checkpoint"]))
    payload = {"model": args.model, "selection_metric": "AUC(%)", "best": best, "candidates": candidates}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    if args.print_path:
        print(best["checkpoint"])
    else:
        print(json.dumps(best, ensure_ascii=False))


if __name__ == "__main__":
    main()
