#!/usr/bin/env python3
"""Strictly validate sequence.json frame counts in the reviewed final tree."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pano_track.benchmark import iter_final_tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "data" / "final")
    parser.add_argument("--split", choices=("train", "val", "test"))
    args = parser.parse_args()
    splits = (args.split,) if args.split else ("train", "val", "test")
    total = 0
    for split in splits:
        tasks = tuple(iter_final_tasks(args.root, split, check_files=True, strict_frame_count=True))
        total += len(tasks)
        print(f"{split}: {len(tasks)} target tasks; strict frame counts OK")
    print(f"validated {total} target tasks")


if __name__ == "__main__":
    main()

