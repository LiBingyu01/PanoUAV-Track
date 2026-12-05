#!/usr/bin/env python3
"""Print the identity of one PanoUAV split/task selection."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pano_track.training import dataset_signature, final_tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/final")
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument(
        "--audited-data",
        action="store_true",
        help="Use a completed resolution audit and skip repeated per-frame filesystem checks.",
    )
    args = parser.parse_args()
    tasks = final_tasks(
        args.data_root,
        args.split,
        check_files=not args.audited_data,
        strict_frame_count=not args.audited_data,
        max_tasks=args.max_tasks,
    )
    print(dataset_signature(tasks))


if __name__ == "__main__":
    main()
