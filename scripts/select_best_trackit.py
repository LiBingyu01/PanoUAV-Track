#!/usr/bin/env python3
"""Select a Trackit checkpoint using unified circular val AUC."""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--print-path", action="store_true")
    args = parser.parse_args()
    candidates = []
    for checkpoint_file in sorted(args.evaluation_root.glob("*/checkpoint.txt")):
        run_root = checkpoint_file.parent
        evaluation = run_root / "evaluation.json"
        if not evaluation.is_file():
            continue
        document = json.loads(evaluation.read_text())
        auc = document.get("metrics", {}).get("AUC(%)")
        if not isinstance(auc, (int, float)):
            raise ValueError(f"No numeric val AUC in {evaluation}")
        candidates.append({
            "checkpoint": checkpoint_file.read_text().strip(),
            "val_auc": float(auc),
            "evaluation": str(evaluation.resolve()),
        })
    if not candidates:
        raise SystemExit("No Trackit checkpoint has a unified val evaluation")
    best = max(candidates, key=lambda item: (item["val_auc"], item["checkpoint"]))
    payload = {"model": args.model, "selection_metric": "AUC(%)", "best": best, "candidates": candidates}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(best["checkpoint"] if args.print_path else json.dumps(best, ensure_ascii=False))


if __name__ == "__main__":
    main()

