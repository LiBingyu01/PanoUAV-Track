#!/usr/bin/env python3
"""Create a difficulty-stratified, source-group-isolated final_V2 dataset."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import shutil
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pano_track.geometry import circular_center, circular_iou
from pano_track.benchmark import iter_final_tasks
from pano_track.training import final_tasks


DOMAINS = ("light", "night", "simulation")
SPLITS = ("train", "val", "test")
TARGET_COUNTS = {
    "light": {"train": 666, "val": 95, "test": 190},
    "night": {"train": 424, "val": 61, "test": 121},
    "simulation": {"train": 70, "val": 10, "test": 20},
}


def source_group(domain: str, name: str) -> str:
    """Collapse fragments that originate from one recording/episode."""
    if domain in ("light", "night"):
        match = re.match(r"(YL-(?:light|night)-\d{8}_\d{6}_\d{3})", name)
        if match:
            return match.group(1)
        normalized = re.sub(r"(?:__kf\d+)+$", "", name)
        normalized = re.sub(r"(?:-\d+)+$", "", normalized)
        normalized = re.sub(r"(_clip\d+)_\d+$", r"\1", normalized)
        return re.sub(r"_clip\d+$", "", normalized)
    normalized = re.sub(r"^simulation_", "", name)
    episode = re.match(r"(seq_\d{5})_", normalized)
    if episode:
        return episode.group(1)
    normalized = re.sub(r"_part\d+$", "", normalized)
    normalized = re.sub(r"_frames_1_\d+$", "_frames", normalized)
    return re.sub(r"_attempt_\d+(?=_frames$)", "", normalized)


def percentile_rank(values: dict[str, float]) -> dict[str, float]:
    ordered = sorted(values.items(), key=lambda item: (item[1], item[0]))
    if len(ordered) <= 1:
        return {key: 0.0 for key in values}
    return {key: index / (len(ordered) - 1) for index, (key, _value) in enumerate(ordered)}


def finite_mean(values: list[float], default: float = 0.0) -> float:
    finite = [value for value in values if math.isfinite(value)]
    return float(np.mean(finite)) if finite else default


def task_difficulty(task) -> dict:
    """Return GT-only temporal and visibility difficulty features for one target."""
    ious: list[float] = []
    center_errors: list[float] = []
    angular_errors: list[float] = []
    scale_changes: list[float] = []
    seam_frames = 0
    current_visible = 0
    missing_previous = 0
    init = task.init_frame - 1
    for index in range(init + 1, len(task.ground_truth)):
        current = task.ground_truth[index]
        if not current.is_present:
            continue
        current_visible += 1
        if current.crosses_seam:
            seam_frames += 1
        previous = task.ground_truth[index - 1]
        if not previous.is_present:
            missing_previous += 1
            continue
        previous_segments = tuple(segment.xywh for segment in previous.segments if segment.visible)
        current_segments = tuple(segment.xywh for segment in current.segments if segment.visible)
        ious.append(circular_iou(previous_segments, current_segments, task.width, task.height))
        previous_center = circular_center(previous_segments, task.width)
        current_center = circular_center(current_segments, task.width)
        dx = abs(current_center[0] - previous_center[0]) % task.width
        dx = min(dx, task.width - dx)
        dy = current_center[1] - previous_center[1]
        current_box = current.circular_bbox(task.width, task.height)
        center_errors.append(
            math.sqrt((dx / max(current_box[2], 1e-9)) ** 2 + (dy / max(current_box[3], 1e-9)) ** 2)
        )
        longitude_a = 2.0 * math.pi * ((current_center[0] % task.width) / task.width) - math.pi
        longitude_b = 2.0 * math.pi * ((previous_center[0] % task.width) / task.width) - math.pi
        latitude_a = math.pi / 2.0 - math.pi * (current_center[1] / task.height)
        latitude_b = math.pi / 2.0 - math.pi * (previous_center[1] / task.height)
        vector_a = np.asarray(
            [math.cos(latitude_a) * math.cos(longitude_a), math.cos(latitude_a) * math.sin(longitude_a), math.sin(latitude_a)]
        )
        vector_b = np.asarray(
            [math.cos(latitude_b) * math.cos(longitude_b), math.cos(latitude_b) * math.sin(longitude_b), math.sin(latitude_b)]
        )
        angular_errors.append(
            float(math.degrees(math.acos(np.clip(np.dot(vector_a, vector_b), -1.0, 1.0))))
        )
        previous_box = previous.circular_bbox(task.width, task.height)
        scale_changes.append(abs(math.log(max(current_box[2] * current_box[3], 1e-9) / max(previous_box[2] * previous_box[3], 1e-9))))

    transition_count = max(len(task.ground_truth) - task.init_frame - 0, 0)
    visible_ratio = current_visible / max(transition_count, 1)
    missing_ratio = missing_previous / max(current_visible, 1)
    return {
        "domain": task.domain,
        "sequence": task.sequence_name,
        "track_id": task.track_id,
        "frames": len(task.frames),
        "evaluated_frames": current_visible,
        "mean_previous_iou": finite_mean(ious),
        "p90_center_error": float(np.percentile(center_errors, 90)) if center_errors else float("inf"),
        "p90_angular_degrees": float(np.percentile(angular_errors, 90)) if angular_errors else float("inf"),
        "p90_scale_change": float(np.percentile(scale_changes, 90)) if scale_changes else float("inf"),
        "visible_ratio": visible_ratio,
        "missing_previous_ratio": missing_ratio,
        "seam_ratio": seam_frames / max(current_visible, 1),
    }


def load_all_tasks(root: Path, domains: tuple[str, ...] = DOMAINS):
    for split in SPLITS:
        # Keep one split's parsed GT alive at a time.  The full dataset has
        # roughly half a million frame records, so retaining all tasks would
        # unnecessarily raise the memory peak during the audit.
        yield from iter_final_tasks(root, split, domains=domains, check_files=False)


def build_difficulty(
    root: Path, selected_domains: tuple[str, ...] = DOMAINS
) -> tuple[list[dict], dict]:
    task_rows = []
    task_keys = set()
    for task in load_all_tasks(root, selected_domains):
        key = (task.domain, task.sequence_name, task.track_id)
        if key in task_keys:
            raise ValueError(f"Duplicate target task in input dataset: {key}")
        task_keys.add(key)
        task_rows.append(task_difficulty(task))
    by_sequence: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in task_rows:
        by_sequence[(row["domain"], row["sequence"])].append(row)

    feature_names = (
        "iou_loss",
        "motion",
        "angular_motion",
        "scale_change",
        "visibility_loss",
        "missing_previous_ratio",
        "seam_ratio",
    )
    sequence_rows = []
    for (domain, sequence), rows in sorted(by_sequence.items()):
        sequence_rows.append(
            {
                "domain": domain,
                "sequence": sequence,
                "source_group": source_group(domain, sequence),
                "tasks": len(rows),
                "frames": sum(row["frames"] for row in rows),
                "evaluated_frames": sum(row["evaluated_frames"] for row in rows),
                "iou_loss": 1.0 - finite_mean([row["mean_previous_iou"] for row in rows]),
                "motion": finite_mean([row["p90_center_error"] for row in rows], 0.0),
                "angular_motion": finite_mean([row["p90_angular_degrees"] for row in rows], 0.0),
                "scale_change": finite_mean([row["p90_scale_change"] for row in rows], 0.0),
                "visibility_loss": 1.0 - finite_mean([row["visible_ratio"] for row in rows], 1.0),
                "missing_previous_ratio": finite_mean([row["missing_previous_ratio"] for row in rows]),
                "seam_ratio": finite_mean([row["seam_ratio"] for row in rows]),
            }
        )
    rank_maps = {feature: percentile_rank({row["sequence"] + "\0" + row["domain"]: row[feature] for row in sequence_rows}) for feature in feature_names}
    for row in sequence_rows:
        key = row["sequence"] + "\0" + row["domain"]
        row["difficulty_score"] = float(np.mean([rank_maps[feature][key] for feature in feature_names]))

    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in sequence_rows:
        groups[(row["domain"], row["source_group"])].append(row)
    assignments: dict[str, dict[str, list[str]]] = {}
    group_rows = []
    for domain in selected_domains:
        domain_groups = [(group, rows) for (group_domain, group), rows in groups.items() if group_domain == domain]
        names = sorted(group for group, _rows in domain_groups)
        index = {name: i for i, name in enumerate(names)}
        n = len(names)
        costs = np.zeros(n * 3, dtype=np.float64)
        for group, rows in domain_groups:
            score = float(np.mean([row["difficulty_score"] for row in rows]))
            i = index[group]
            costs[i * 3 : i * 3 + 3] = (0.0, -0.20 * score, -score)
        matrix = lil_matrix((n + 3, n * 3), dtype=np.float64)
        lower = np.full(n + 3, -np.inf)
        upper = np.full(n + 3, np.inf)
        for group, _rows in domain_groups:
            i = index[group]
            matrix[i, i * 3 : i * 3 + 3] = 1.0
            lower[i] = upper[i] = 1.0
        for split_index, split in enumerate(SPLITS):
            row_index = n + split_index
            for group, rows in domain_groups:
                i = index[group]
                matrix[row_index, i * 3 + split_index] = len(rows)
            lower[row_index] = upper[row_index] = TARGET_COUNTS[domain][split]
        result = milp(
            c=costs,
            integrality=np.ones(n * 3),
            bounds=Bounds(np.zeros(n * 3), np.ones(n * 3)),
            constraints=LinearConstraint(matrix.tocsr(), lower, upper),
            options={"mip_rel_gap": 0.0, "time_limit": 120},
        )
        if result.x is None:
            raise RuntimeError(f"Difficulty split failed for {domain}: {result.message}")
        assignment = {split: [] for split in SPLITS}
        for group, rows in domain_groups:
            i = index[group]
            split = SPLITS[int(np.argmax(result.x[i * 3 : i * 3 + 3]))]
            assignment[split].extend(row["sequence"] for row in rows)
            score = float(np.mean([row["difficulty_score"] for row in rows]))
            group_rows.append({"domain": domain, "source_group": group, "sequences": len(rows), "difficulty_score": score, "assigned_split": split})
        for split in SPLITS:
            assignment[split].sort()
        assignments[domain] = assignment

    owner = {}
    for domain, domain_assignment in assignments.items():
        for split, names in domain_assignment.items():
            for name in names:
                group = source_group(domain, name)
                key = (domain, group)
                if key in owner and owner[key] != split:
                    raise ValueError(f"Source-group leakage: {domain}/{group}")
                owner[key] = split
    return sequence_rows, {"assignments": assignments, "groups": group_rows, "task_count": len(task_rows)}


def materialize(input_root: Path, output_root: Path, sequence_rows: list[dict], split_info: dict) -> None:
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_root}")
    assignments = split_info["assignments"]
    source_paths: dict[tuple[str, str], tuple[Path, Path]] = {}
    # The new split deliberately moves sequences between the old train/val/test
    # directories. Locate each source pair across all old splits, then require
    # exactly one match so a duplicate sequence cannot be silently selected.
    for target_split in SPLITS:
        for domain in DOMAINS:
            for name in assignments[domain][target_split]:
                key = (domain, name)
                if key in source_paths:
                    raise ValueError(f"Duplicate sequence assignment: {key}")
                matches = []
                for old_split in SPLITS:
                    sequence_path = input_root / old_split / domain / "sequences" / name
                    annotation_path = input_root / old_split / domain / "annotations" / name
                    if sequence_path.is_dir() and annotation_path.is_dir():
                        matches.append((sequence_path, annotation_path))
                if len(matches) != 1:
                    locations = [str(sequence_path.parent.parent) for sequence_path, _ in matches]
                    raise FileNotFoundError(
                        f"Expected one source pair for {domain}/{name}, found {len(matches)}: {locations}"
                    )
                source_paths[key] = tuple(path.resolve() for path in matches[0])
    # Do not leave a partially-created output tree if source validation fails.
    output_root.mkdir(parents=True)
    for domain in DOMAINS:
        split_dir = output_root / "split" / domain
        split_dir.mkdir(parents=True, exist_ok=True)
        for split in SPLITS:
            (split_dir / f"{split}.txt").write_text("\n".join(assignments[domain][split]) + "\n", encoding="utf-8")
    for split in SPLITS:
        for domain in DOMAINS:
            for name in assignments[domain][split]:
                root = output_root / split / domain
                (root / "sequences").mkdir(parents=True, exist_ok=True)
                (root / "annotations").mkdir(parents=True, exist_ok=True)
                sequence_path, annotation_path = source_paths[(domain, name)]
                (root / "sequences" / name).symlink_to(sequence_path, target_is_directory=True)
                (root / "annotations" / name).symlink_to(annotation_path, target_is_directory=True)

    by_key = {(row["domain"], row["sequence"]): row for row in sequence_rows}
    split_stats = {}
    for split in SPLITS:
        split_stats[split] = {}
        for domain in DOMAINS:
            rows = [by_key[(domain, name)] for name in assignments[domain][split]]
            split_stats[split][domain] = {
                "sequences": len(rows),
                "frames": sum(row["frames"] for row in rows),
                "targets": sum(row["tasks"] for row in rows),
                "mean_difficulty": float(np.mean([row["difficulty_score"] for row in rows])),
                "p90_difficulty": float(np.percentile([row["difficulty_score"] for row in rows], 90)),
            }
    (output_root / "difficulty_by_sequence.csv").write_text("", encoding="utf-8")
    fields = list(sequence_rows[0]) + ["assigned_split"]
    with (output_root / "difficulty_by_sequence.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in sorted(sequence_rows, key=lambda item: (item["domain"], item["sequence"])):
            writer.writerow({**row, "assigned_split": next(split for split in SPLITS if row["sequence"] in assignments[row["domain"]][split])})
    (output_root / "difficulty_by_source_group.csv").write_text("", encoding="utf-8")
    with (output_root / "difficulty_by_source_group.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(split_info["groups"][0]))
        writer.writeheader()
        writer.writerows(sorted(split_info["groups"], key=lambda item: (item["domain"], item["difficulty_score"])))
    report = {
        "schema_version": 1,
        "input_root": str(input_root.resolve()),
        "output_root": str(output_root.resolve()),
        "protocol": "GT-only difficulty stratification with source-group isolation",
        "difficulty_features": [
            "1 - mean previous-frame circular IoU",
            "90th percentile normalized center motion",
            "90th percentile spherical angular motion",
            "90th percentile absolute log area change",
            "1 - visible ratio after initialization",
            "missing previous-GT ratio",
            "seam-crossing ratio",
        ],
        "target_counts": TARGET_COUNTS,
        "split_stats": split_stats,
        "source_group_leakage": [],
        "storage": "sequence and annotation directories are read-only symlinks to data/final",
    }
    (output_root / "README.md").write_text(
        "# PanoUAV-Track final_V2\n\n"
        "This split is GT-only difficulty stratified. Whole source groups (capture fragments, keyframe clips, and simulation episodes) remain in one split. The hardest groups are prioritized for test under fixed per-domain sequence counts.\n\n"
        "The `sequences/` and `annotations/` directories are symlinks to `data/final`; no image or annotation bytes were duplicated.\n",
        encoding="utf-8",
    )
    (output_root / "split_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/final")
    parser.add_argument("--output", type=Path, default=ROOT / "data/final_V2")
    parser.add_argument("--work-dir", type=Path, default=ROOT / "data/final_V2_work")
    parser.add_argument("--domain", choices=DOMAINS)
    parser.add_argument("--combine", action="store_true")
    args = parser.parse_args()
    if args.combine:
        sequence_rows = []
        assignments = {}
        groups = []
        task_count = 0
        for domain in DOMAINS:
            payload = json.loads((args.work_dir / f"{domain}.json").read_text(encoding="utf-8"))
            sequence_rows.extend(payload["sequence_rows"])
            assignments.update(payload["split_info"]["assignments"])
            groups.extend(payload["split_info"]["groups"])
            task_count += payload["split_info"]["task_count"]
        materialize(args.input, args.output, sequence_rows, {"assignments": assignments, "groups": groups, "task_count": task_count})
        print(json.dumps({"task_count": task_count, "output": str(args.output), "target_counts": TARGET_COUNTS}, indent=2))
        return
    selected_domains = (args.domain,) if args.domain else DOMAINS
    sequence_rows, split_info = build_difficulty(args.input, selected_domains)
    if args.domain:
        args.work_dir.mkdir(parents=True, exist_ok=True)
        (args.work_dir / f"{args.domain}.json").write_text(
            json.dumps({"sequence_rows": sequence_rows, "split_info": split_info}, ensure_ascii=False),
            encoding="utf-8",
        )
        print(json.dumps({"domain": args.domain, "task_count": split_info["task_count"], "work": str(args.work_dir / f"{args.domain}.json")}, indent=2))
        return
    materialize(args.input, args.output, sequence_rows, split_info)
    print(json.dumps({"task_count": split_info["task_count"], "output": str(args.output), "target_counts": TARGET_COUNTS}, indent=2))


if __name__ == "__main__":
    main()
