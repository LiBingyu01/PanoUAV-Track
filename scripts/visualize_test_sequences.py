#!/usr/bin/env python3
"""Render a reproducible stratified sample of PanoUAV test sequences to MP4."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
from pathlib import Path
import random
import re
import sys
from typing import Dict, Iterable, List, Tuple

import cv2


ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ("light", "night", "simulation")


def _allocate_quotas(counts: Dict[str, int], requested: int) -> Dict[str, int]:
    total = sum(counts.values())
    if requested <= 0 or requested > total:
        raise ValueError(f"count must be in [1, {total}], got {requested}")
    exact = {domain: requested * count / total for domain, count in counts.items()}
    quotas = {domain: min(counts[domain], int(math.floor(value))) for domain, value in exact.items()}
    remaining = requested - sum(quotas.values())
    order = sorted(DOMAINS, key=lambda domain: (exact[domain] - quotas[domain], counts[domain]), reverse=True)
    while remaining:
        progressed = False
        for domain in order:
            if quotas[domain] < counts[domain]:
                quotas[domain] += 1
                remaining -= 1
                progressed = True
                if not remaining:
                    break
        if not progressed:
            raise RuntimeError("Could not allocate requested sample count")
    return quotas


def _color(track_id: int) -> Tuple[int, int, int]:
    # Bright deterministic BGR colors that remain legible in day and night data.
    palette = (
        (80, 220, 80),
        (40, 190, 255),
        (255, 170, 60),
        (210, 90, 240),
        (240, 220, 60),
        (70, 230, 230),
    )
    return palette[(track_id - 1) % len(palette)]


def _load_annotations(annotation_dir: Path) -> Tuple[Dict[int, str], Dict[int, List[dict]]]:
    objects = json.loads((annotation_dir / "objects.json").read_text(encoding="utf-8"))["objects"]
    categories = {int(obj["track_id"]): str(obj["category"]) for obj in objects}
    rows: Dict[int, List[dict]] = {}
    with (annotation_dir / "gt.txt").open(newline="", encoding="utf-8") as handle:
        for values in csv.reader(handle):
            if not values:
                continue
            if len(values) != 10:
                raise ValueError(f"{annotation_dir / 'gt.txt'}: expected 10 columns")
            frame_id, track_id = int(values[0]), int(values[1])
            rows.setdefault(frame_id, []).append(
                {
                    "track_id": track_id,
                    "xywh": tuple(float(value) for value in values[2:6]),
                    "visible": bool(int(values[6])),
                    "occluded": bool(int(values[7])),
                    "wraparound": bool(int(values[8])),
                    "segment_index": int(values[9]),
                }
            )
    return categories, rows


def _draw_frame(
    image,
    domain: str,
    sequence: str,
    frame_id: int,
    frame_count: int,
    categories: Dict[int, str],
    annotations: Iterable[dict],
) -> None:
    header = f"{domain} | {sequence} | frame {frame_id}/{frame_count}"
    cv2.rectangle(image, (0, 0), (image.shape[1], 42), (0, 0, 0), -1)
    cv2.putText(image, header, (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    labeled = set()
    for item in sorted(annotations, key=lambda row: (row["track_id"], row["segment_index"])):
        if not item["visible"]:
            continue
        track_id = item["track_id"]
        x, y, width, height = item["xywh"]
        left, top = int(round(x)), int(round(y))
        right, bottom = int(round(x + width)), int(round(y + height))
        color = _color(track_id)
        cv2.rectangle(image, (left, top), (right, bottom), color, 3, cv2.LINE_AA)
        if track_id not in labeled:
            suffix = " occluded" if item["occluded"] else ""
            label = f"id {track_id}: {categories.get(track_id, 'target')}{suffix}"
            (text_width, text_height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            label_left = max(0, min(left, image.shape[1] - text_width - 8))
            label_top = max(43, top - text_height - 9)
            cv2.rectangle(
                image,
                (label_left, label_top),
                (label_left + text_width + 8, label_top + text_height + 8),
                color,
                -1,
            )
            cv2.putText(
                image,
                label,
                (label_left + 4, label_top + text_height + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
            labeled.add(track_id)


def _render(data_root: Path, output: Path, domain: str, sequence: str, fps: float) -> dict:
    sequence_dir = data_root / "test" / domain / "sequences" / sequence
    annotation_dir = data_root / "test" / domain / "annotations" / sequence
    metadata = json.loads((annotation_dir / "sequence.json").read_text(encoding="utf-8"))
    width, height = int(metadata["width"]), int(metadata["height"])
    frame_count = int(metadata["num_frames"])
    categories, annotations = _load_annotations(annotation_dir)

    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not initialize the mp4v encoder")
    try:
        for frame_id in range(1, frame_count + 1):
            frame_path = sequence_dir / f"{frame_id:05d}.jpg"
            image = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(f"Could not decode {frame_path}")
            if image.shape[:2] != (height, width):
                raise ValueError(
                    f"{frame_path}: got {image.shape[1]}x{image.shape[0]}, expected {width}x{height}"
                )
            _draw_frame(image, domain, sequence, frame_id, frame_count, categories, annotations.get(frame_id, ()))
            writer.write(image)
    finally:
        writer.release()

    capture = cv2.VideoCapture(str(output))
    try:
        actual_frames = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        actual_width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
        actual_height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        readable, _ = capture.read()
    finally:
        capture.release()
    if not readable or (actual_width, actual_height) != (width, height) or actual_frames != frame_count:
        raise RuntimeError(
            f"Invalid output {output}: readable={readable}, frames={actual_frames}/{frame_count}, "
            f"size={actual_width}x{actual_height}/{width}x{height}"
        )
    return {
        "domain": domain,
        "sequence": sequence,
        "frames": frame_count,
        "width": width,
        "height": height,
        "fps": fps,
        "duration_seconds": frame_count / fps,
        "output": str(output.resolve()),
        "bytes": output.stat().st_size,
    }


def _existing_record(
    data_root: Path,
    output: Path,
    domain: str,
    sequence: str,
    fps: float,
) -> dict | None:
    metadata_path = data_root / "test" / domain / "annotations" / sequence / "sequence.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    width, height = int(metadata["width"]), int(metadata["height"])
    frame_count = int(metadata["num_frames"])
    capture = cv2.VideoCapture(str(output))
    try:
        actual_frames = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        actual_width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
        actual_height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        readable, _ = capture.read()
    finally:
        capture.release()
    if not readable or (actual_width, actual_height) != (width, height) or actual_frames != frame_count:
        return None
    return {
        "domain": domain,
        "sequence": sequence,
        "frames": frame_count,
        "width": width,
        "height": height,
        "fps": fps,
        "duration_seconds": frame_count / fps,
        "output": str(output.resolve()),
        "bytes": output.stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/final")
    parser.add_argument("--out", type=Path, default=ROOT / "mp4_test")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261005)
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("--fps must be positive")
    if args.workers <= 0:
        parser.error("--workers must be positive")

    names = {
        domain: [
            value
            for value in (args.data_root / "split" / domain / "test.txt").read_text(encoding="utf-8").splitlines()
            if value
        ]
        for domain in DOMAINS
    }
    quotas = _allocate_quotas({domain: len(values) for domain, values in names.items()}, args.count)
    rng = random.Random(args.seed)
    selected = [
        (domain, sequence)
        for domain in DOMAINS
        for sequence in sorted(rng.sample(names[domain], quotas[domain]))
    ]

    args.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for index, (domain, sequence) in enumerate(selected, start=1):
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", sequence)
        output = args.out / f"{index:03d}_{domain}_{safe_name}.mp4"
        if output.exists() and not (args.overwrite or args.resume):
            raise FileExistsError(f"Refusing to overwrite {output}; pass --overwrite")
        jobs.append((index, domain, sequence, output))

    def render_one(job):
        index, domain, sequence, output = job
        if args.resume and output.exists():
            record = _existing_record(args.data_root, output, domain, sequence, args.fps)
            if record is not None:
                return index, record, True
        return index, _render(args.data_root, output, domain, sequence, args.fps), False

    indexed_records = {}
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(render_one, job): job for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            index, record, reused = future.result()
            indexed_records[index] = record
            completed += 1
            state = "reused" if reused else "rendered"
            print(
                f"[{completed:02d}/{len(selected)}] {state} "
                f"{record['domain']}/{record['sequence']} ({record['frames']} frames)",
                flush=True,
            )
    records = [indexed_records[index] for index in range(1, len(selected) + 1)]

    manifest = {
        "schema_version": 1,
        "data_root": str(args.data_root.resolve()),
        "split": "test",
        "selection": "domain-stratified random sequence sample",
        "seed": args.seed,
        "requested_count": args.count,
        "domain_population": {domain: len(values) for domain, values in names.items()},
        "domain_quotas": quotas,
        "codec": "mp4v",
        "fps": args.fps,
        "workers": args.workers,
        "total_frames": sum(record["frames"] for record in records),
        "videos": records,
    }
    manifest_path = args.out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(records)} videos and {manifest_path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"error: {error}", file=sys.stderr)
        raise
