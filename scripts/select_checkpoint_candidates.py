#!/usr/bin/env python3
"""Preselect a small checkpoint set before expensive sequence-level val."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
from statistics import fmean
from typing import Iterable


_FLOAT = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def checkpoint_epoch(path: Path) -> int:
    # Inspect the checkpoint filename before its parent directories. Several
    # upstream experiment directories contain names such as ``ep300`` even
    # when the runtime checkpoint itself is ``*_ep0005.pth.tar``.
    for component in reversed(path.parts):
        for pattern in (r"epoch[_-]?(\d+)", r"_ep(\d+)"):
            match = re.search(pattern, component, flags=re.IGNORECASE)
            if match:
                return int(match.group(1))
    raise ValueError(f"Cannot determine checkpoint epoch from {path}")


def find_checkpoints(root: Path, framework: str) -> list[Path]:
    if framework == "trackit":
        paths = [
            path
            for pattern in ("*/model.safetensors", "*/model.pth")
            for path in root.glob(pattern)
        ]
    else:
        paths = list(root.glob("*.pth.tar"))
    return sorted((path.resolve() for path in paths), key=checkpoint_epoch)


def parse_trackit_scores(log_path: Path) -> dict[int, float]:
    """Read the final aggregate training loss for each zero-based epoch."""

    scores: dict[int, float] = {}
    pattern = re.compile(
        rf"^Epoch:\s*\[(\d+)\]\s*\[\s*(\d+)/(\d+)\].*?\bloss:\s*{_FLOAT}\s*\(({_FLOAT})\)"
    )
    for raw_line in log_path.read_text(errors="replace").splitlines():
        match = pattern.search(raw_line)
        if not match or int(match.group(2)) + 1 != int(match.group(3)):
            continue
        score = float(match.group(4))
        if math.isfinite(score):
            scores[int(match.group(1))] = score
    return scores


def parse_ltr_scores(log_path: Path) -> dict[int, float]:
    """Average final per-rank Loss/total lines for each completed epoch."""

    values: dict[int, list[float]] = defaultdict(list)
    pattern = re.compile(r"^\[train:\s*(\d+),\s*(\d+)\s*/\s*(\d+)\]")
    loss_pattern = re.compile(rf"(?<![\w/])((?:\d+frame_)?Loss/total):\s*({_FLOAT})")
    for raw_line in log_path.read_text(errors="replace").splitlines():
        match = pattern.search(raw_line)
        if not match or int(match.group(2)) != int(match.group(3)):
            continue
        losses = {name: float(value) for name, value in loss_pattern.findall(raw_line)}
        if not losses:
            continue
        score = losses["Loss/total"] if "Loss/total" in losses else sum(losses.values())
        if math.isfinite(score):
            values[int(match.group(1))].append(score)
    return {epoch: fmean(epoch_values) for epoch, epoch_values in values.items()}


def parse_epoch_scores(path: Path) -> dict[int, float]:
    document = json.loads(path.read_text())
    if document.get("metric") != "global_mean_native_train_loss":
        raise ValueError(f"Unexpected proxy metric in {path}")
    scores = {}
    for epoch, record in document["epochs"].items():
        score = float(record["loss"])
        if not math.isfinite(score) or record["samples"] <= 0:
            raise ValueError(f"Invalid epoch {epoch} score in {path}")
        scores[int(epoch)] = score
    return scores


def select_candidates(
    checkpoints: Iterable[Path], scores: dict[int, float], top_k: int
) -> tuple[list[Path], list[dict], str]:
    checkpoints = list(checkpoints)
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    scored = []
    unscored = []
    for path in checkpoints:
        epoch = checkpoint_epoch(path)
        if epoch in scores:
            scored.append((scores[epoch], -epoch, path))
        else:
            unscored.append((epoch, path))
    scored.sort()
    selected = [path for _, _, path in scored[:top_k]]
    strategy = "lowest_proxy_loss"
    if len(selected) < min(top_k, len(checkpoints)):
        selected_ids = {str(path) for path in selected}
        for _, path in sorted(unscored, reverse=True):
            if str(path) not in selected_ids:
                selected.append(path)
                selected_ids.add(str(path))
            if len(selected) == min(top_k, len(checkpoints)):
                break
        strategy = "lowest_proxy_loss_then_latest_fallback" if scored else "latest_fallback"
    details = [
        {
            "path": str(path),
            "epoch": checkpoint_epoch(path),
            "proxy_loss": scores.get(checkpoint_epoch(path)),
        }
        for path in selected
    ]
    return selected, details, strategy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework", choices=("trackit", "ltr"), required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--metric-source", type=Path)
    parser.add_argument("--require-scores", action="store_true", help="Fail if any saved checkpoint lacks a proxy score")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--print-paths", action="store_true")
    args = parser.parse_args()

    checkpoints = find_checkpoints(args.checkpoint_dir, args.framework)
    if not checkpoints:
        raise SystemExit(f"No {args.framework} checkpoints under {args.checkpoint_dir}")
    scores: dict[int, float] = {}
    metric_name = "none"
    if args.metric_source and args.metric_source.is_file():
        if args.framework == "trackit":
            scores = parse_trackit_scores(args.metric_source)
            metric_name = "aggregate_train_loss"
        elif args.framework == "ltr":
            if args.metric_source.suffix == ".json":
                scores = parse_epoch_scores(args.metric_source)
                metric_name = "global_mean_native_train_loss"
            else:
                scores = parse_ltr_scores(args.metric_source)
                metric_name = "logged_train_loss"

    missing = [checkpoint_epoch(path) for path in checkpoints if checkpoint_epoch(path) not in scores]
    if args.require_scores and missing:
        raise SystemExit(f"Missing checkpoint proxy scores for epochs: {missing}")

    selected, details, strategy = select_candidates(checkpoints, scores, args.top_k)
    report = {
        "framework": args.framework,
        "metric": metric_name,
        "strategy": strategy,
        "top_k": args.top_k,
        "available_checkpoints": len(checkpoints),
        "scored_checkpoints": sum(checkpoint_epoch(path) in scores for path in checkpoints),
        "selected": details,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(args.out)
    if args.print_paths:
        for path in selected:
            print(path)


if __name__ == "__main__":
    main()
