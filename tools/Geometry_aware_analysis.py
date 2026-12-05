#!/usr/bin/env python3
"""Geometry-aware evaluation of existing PanoUAV-Track zero-shot results.

The script deliberately reuses the frozen benchmark loader, frame policy,
circular IoU, task evaluator, and Success AUC implementation. Geometry groups
are pooled at frame level, while ``Overall`` retains the benchmark's canonical
target-macro aggregation so it can be checked against the saved evaluation.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Callable, Dict, Mapping, Sequence, Tuple


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from pano_track.geometry import circular_center, circular_iou
from pano_track.metrics import (
    _frame_segments,
    _prediction_segments,
    _success_auc,
    _valid_frame,
    aggregate_results,
    evaluate_task,
)
from pano_track.training import final_tasks


DEFAULT_MODELS = (
    "DUTrack",
    "MVLM",
    "ORTrack",
    "OSTrack",
    "SAM2.1",
    "SAM2Long",
    "SAM3.1",
    "SGLATrack",
    "UETrack",
    "UVLTrack",
)

MODEL_PATHS = {
    "DUTrack": ("DUTrack/predictions/DUTrack/test.json", "DUTrack/evaluations/DUTrack/test.json"),
    "MVLM": ("MVLM/predictions/MVLM/test.json", "MVLM/evaluations/MVLM/test.json"),
    "ORTrack": ("ORTrack/predictions/ORTrack/test.json", "ORTrack/evaluations/ORTrack/test.json"),
    "OSTrack": ("OSTrack/predictions/OSTrack/test.json", "OSTrack/evaluations/OSTrack/test.json"),
    "SAM2.1": (
        "SAM2.1/vision/predictions/SAM2.1/test.json",
        "SAM2.1/vision/evaluations/SAM2.1/test.json",
    ),
    "SAM2Long": (
        "SAM2Long/vision/predictions/SAM2Long/test.json",
        "SAM2Long/vision/evaluations/SAM2Long/test.json",
    ),
    # Match the zero-shot summary table, where SAM3.1 uses visual + language prompts.
    "SAM3.1": (
        "SAM3.1/vision_language/predictions/SAM3.1/test.json",
        "SAM3.1/vision_language/evaluations/SAM3.1/test.json",
    ),
    "SGLATrack": (
        "SGLATrack/predictions/SGLATrack/test.json",
        "SGLATrack/evaluations/SGLATrack/test.json",
    ),
    "UETrack": ("UETrack/predictions/UETrack/test.json", "UETrack/evaluations/UETrack/test.json"),
    "UVLTrack": ("UVLTrack/predictions/UVLTrack/test.json", "UVLTrack/evaluations/UVLTrack/test.json"),
}

LATITUDE_GROUPS = ("Equator", "Middle", "Polar")
SEAM_GROUPS = ("Non-Seam", "Seam")
CSV_COLUMNS = (
    "Method",
    "Overall",
    "Equator",
    "Middle",
    "Polar",
    "Delta_lat",
    "Non-Seam",
    "Seam",
    "Delta_seam",
)

LATEX_METHODS = {
    "DUTrack": r"DUTrack~\citep{li2025dutrack}",
    "MVLM": "MVLM",
    "ORTrack": r"ORTrack~\citep{wu2025ort}",
    "OSTrack": r"OSTrack~\citep{ye2022joint}",
    "SAM2.1": r"SAM 2.1$^{\dagger}$~\citep{ravi2025sam2}",
    "SAM2Long": r"SAM2Long~\citep{ding2025sam2long}",
    "SAM3.1": r"SAM 3.1$^{\dagger}$~\citep{carion2026sam3}",
    "SGLATrack": r"SGLATrack~\citep{xue2025sglatrack}",
    "UETrack": r"UETrack~\citep{kang2026uetrack}",
    "UVLTrack": r"UVLTrack~\citep{ma2024uvltrack}",
}


@dataclass(frozen=True)
class TaskGeometry:
    regions: Mapping[int, str]
    seam_frames: frozenset[int]
    crossing_events: Tuple[int, ...]


def latitude_group(center_y: float, height: int) -> str:
    latitude_degrees = 90.0 - 180.0 * center_y / height
    absolute_latitude = abs(latitude_degrees)
    if absolute_latitude < 30.0:
        return "Equator"
    if absolute_latitude < 60.0:
        return "Middle"
    return "Polar"


def build_geometry_index(tasks: Sequence[Any]) -> Tuple[Dict[str, TaskGeometry], Dict[str, int]]:
    index: Dict[str, TaskGeometry] = {}
    latitude_counts = {name: 0 for name in LATITUDE_GROUPS}
    seam_count = 0
    non_seam_count = 0
    event_count = 0
    crossing_sequences = set()

    for task in tasks:
        centers: Dict[int, Tuple[float, float]] = {}
        for frame in task.ground_truth:
            if _valid_frame(frame):
                centers[frame.frame_id] = circular_center(_frame_segments(frame), task.width)

        events = []
        for frame_id in range(2, len(task.frames) + 1):
            previous = centers.get(frame_id - 1)
            current = centers.get(frame_id)
            if previous is not None and current is not None and abs(current[0] - previous[0]) > task.width / 2.0:
                events.append(frame_id)

        seam_frames = set()
        for crossing_frame in events:
            seam_frames.update(
                range(max(1, crossing_frame - 15), min(len(task.frames), crossing_frame + 15) + 1)
            )

        regions: Dict[int, str] = {}
        for frame_id in range(task.init_frame + 1, len(task.frames) + 1):
            frame = task.ground_truth[frame_id - 1]
            if not _valid_frame(frame):
                continue
            group = latitude_group(centers[frame_id][1], task.height)
            regions[frame_id] = group
            latitude_counts[group] += 1
            if frame_id in seam_frames:
                seam_count += 1
            else:
                non_seam_count += 1

        event_count += len(events)
        if events:
            crossing_sequences.add((task.domain, task.sequence_name))
        index[task.task_id] = TaskGeometry(regions, frozenset(seam_frames), tuple(events))

    total_valid = sum(latitude_counts.values())
    if total_valid != seam_count + non_seam_count:
        raise AssertionError("Latitude and seam partitions do not cover the same valid tracking frames")
    statistics = {
        "total_valid_tracking_frames": total_valid,
        "equator_frames": latitude_counts["Equator"],
        "middle_frames": latitude_counts["Middle"],
        "polar_frames": latitude_counts["Polar"],
        "seam_frames": seam_count,
        "non_seam_frames": non_seam_count,
        "seam_crossing_events": event_count,
        "sequences_with_seam_crossing": len(crossing_sequences),
    }
    return index, statistics


def prediction_getter(task: Any, predictions: Any) -> Callable[[int], Any]:
    if isinstance(predictions, Mapping):
        return lambda frame_id: predictions.get(frame_id, predictions.get(str(frame_id)))
    if isinstance(predictions, (str, bytes)) or not isinstance(predictions, Sequence):
        raise ValueError(f"{task.task_id}: predictions must be a sequence or frame mapping")
    values = tuple(predictions)
    if len(values) == len(task.frames):
        return lambda frame_id: values[frame_id - 1] if frame_id - 1 < len(values) else None
    expected_from_init = len(task.frames) - task.init_frame + 1
    if len(values) == expected_from_init:
        return lambda frame_id: values[frame_id - task.init_frame] if frame_id >= task.init_frame else None
    raise ValueError(
        f"{task.task_id}: predictions has {len(values)} items; expected "
        f"{len(task.frames)} or {expected_from_init}"
    )


def require_auc(values: Sequence[float], label: str) -> float:
    auc = _success_auc(values)
    if auc is None:
        raise ValueError(f"No valid frames for {label}")
    return auc


def evaluate_model(
    model: str,
    document: Mapping[str, Any],
    reference: Mapping[str, Any],
    tasks: Sequence[Any],
    geometry: Mapping[str, TaskGeometry],
    tolerance: float,
) -> Tuple[Dict[str, float | str], Dict[str, Any]]:
    predictions = document.get("predictions", document)
    if not isinstance(predictions, Mapping):
        raise ValueError(f"{model}: prediction document does not contain a prediction mapping")
    expected_ids = {task.task_id for task in tasks}
    actual_ids = set(predictions)
    missing = sorted(expected_ids - actual_ids)
    extra = sorted(actual_ids - expected_ids)
    if missing or extra:
        raise ValueError(
            f"{model}: task mismatch, missing={len(missing)} {missing[:3]}, "
            f"extra={len(extra)} {extra[:3]}"
        )

    mode = str(document.get("mode") or reference.get("metadata", {}).get("mode") or "vision")
    benchmark_rows = [evaluate_task(task, predictions[task.task_id], mode=mode) for task in tasks]
    recomputed = aggregate_results(benchmark_rows)
    overall = recomputed.get("AUC(%)")
    reference_auc = reference.get("metrics", {}).get("AUC(%)")
    if overall is None or reference_auc is None:
        raise ValueError(f"{model}: missing Overall AUC in recomputed or reference evaluation")
    difference = abs(float(overall) - float(reference_auc))
    if difference > tolerance:
        raise ValueError(
            f"{model}: recomputed Overall AUC {overall:.12f} differs from saved "
            f"AUC {reference_auc:.12f} by {difference:.12f} percentage points"
        )

    latitude_ious: Dict[str, list[float]] = {name: [] for name in LATITUDE_GROUPS}
    seam_ious: Dict[str, list[float]] = {name: [] for name in SEAM_GROUPS}
    all_ious: list[float] = []
    for task in tasks:
        task_geometry = geometry[task.task_id]
        get_prediction = prediction_getter(task, predictions[task.task_id])
        for frame_id, region in task_geometry.regions.items():
            frame = task.ground_truth[frame_id - 1]
            prediction = get_prediction(frame_id)
            pred_segments = _prediction_segments(prediction, task.width) if prediction is not None else ()
            iou = (
                circular_iou(pred_segments, _frame_segments(frame), task.width, task.height)
                if pred_segments
                else 0.0
            )
            latitude_ious[region].append(iou)
            seam_group = "Seam" if frame_id in task_geometry.seam_frames else "Non-Seam"
            seam_ious[seam_group].append(iou)
            all_ious.append(iou)

    equator = require_auc(latitude_ious["Equator"], f"{model}/Equator")
    middle = require_auc(latitude_ious["Middle"], f"{model}/Middle")
    polar = require_auc(latitude_ious["Polar"], f"{model}/Polar")
    non_seam = require_auc(seam_ious["Non-Seam"], f"{model}/Non-Seam")
    seam = require_auc(seam_ious["Seam"], f"{model}/Seam")
    pooled_overall = require_auc(all_ious, f"{model}/all pooled frames")

    row: Dict[str, float | str] = {
        "Method": model,
        "Overall": round(float(overall), 2),
        "Equator": round(equator, 2),
        "Middle": round(middle, 2),
        "Polar": round(polar, 2),
        "Delta_lat": round(equator - polar, 2),
        "Non-Seam": round(non_seam, 2),
        "Seam": round(seam, 2),
        "Delta_seam": round(non_seam - seam, 2),
    }
    diagnostic = {
        "mode": mode,
        "saved_overall_auc": float(reference_auc),
        "recomputed_overall_auc": float(overall),
        "absolute_difference_percentage_points": difference,
        "frame_pooled_overall_auc": pooled_overall,
        "task_count": len(tasks),
        "valid_tracking_frame_count": len(all_ious),
        "group_frame_counts": {
            **{name: len(latitude_ious[name]) for name in LATITUDE_GROUPS},
            **{name: len(seam_ious[name]) for name in SEAM_GROUPS},
        },
    }
    return row, diagnostic


def latex_table(rows: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        "",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.05}",
        r"\setlength{\arrayrulewidth}{0.4pt}",
        "",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{l|c|cccc|ccc}",
        "",
        r"% Top rule: 0.6pt",
        r"\noalign{\global\setlength{\arrayrulewidth}{0.6pt}}",
        r"\hline",
        r"\noalign{\global\setlength{\arrayrulewidth}{0.4pt}}",
        "",
        r"\rowcolor{gray!10}",
        r"& Overall &",
        r"\multicolumn{4}{c|}{Latitude Distortion} &",
        r"\multicolumn{3}{c}{Seam Discontinuity} " + "\\\\",
        "",
        r"\rowcolor{gray!10}",
        r"Method &",
        r"&",
        r"Equator &",
        r"Middle &",
        r"Polar &",
        r"$\Delta_{\mathrm{lat}}$ &",
        r"Non-Seam &",
        r"Seam &",
        r"$\Delta_{\mathrm{seam}}$ " + "\\\\",
        "",
        r"\hline",
        "",
    ]
    for row in rows:
        method = str(row["Method"])
        lines.extend([
            LATEX_METHODS.get(method, method),
            f"& {row['Overall']:.2f}",
            f"& {row['Equator']:.2f} & {row['Middle']:.2f} & {row['Polar']:.2f} & {row['Delta_lat']:.2f}",
            f"& {row['Non-Seam']:.2f} & {row['Seam']:.2f} & {row['Delta_seam']:.2f} " + "\\\\",
            "",
        ])
    lines.extend([
        r"% Bottom rule: 0.6pt",
        r"\noalign{\global\setlength{\arrayrulewidth}{0.6pt}}",
        r"\hline",
        r"\noalign{\global\setlength{\arrayrulewidth}{0.4pt}}",
        "",
        r"\end{tabular}%",
        r"}",
        "",
        r"\vspace{-0.8em}",
        "",
        r"\caption{",
        r"Geometry-aware analysis on PanoUAV-Track.",
        r"$\Delta_{\mathrm{lat}}$ and $\Delta_{\mathrm{seam}}$",
        r"denote latitude- and seam-induced degradation gaps.",
        r"}",
        "",
        r"\label{tab:rq2_geometry}",
        "",
        r"\vspace{-3mm}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


def print_results(rows: Sequence[Mapping[str, Any]], statistics: Mapping[str, int], skipped: Mapping[str, str]) -> None:
    print("Frame statistics:")
    for key, value in statistics.items():
        print(f"  {key}: {value}")
    if skipped:
        print("Skipped models:")
        for model, reason in skipped.items():
            print(f"  {model}: {reason}")
    print()
    print("| Method | Overall | Equator | Middle | Polar | Delta_lat | Non-Seam | Seam | Delta_seam |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        print(
            f"| {row['Method']} | {row['Overall']:.2f} | {row['Equator']:.2f} | "
            f"{row['Middle']:.2f} | {row['Polar']:.2f} | {row['Delta_lat']:.2f} | "
            f"{row['Non-Seam']:.2f} | {row['Seam']:.2f} | {row['Delta_seam']:.2f} |"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/final_V2")
    parser.add_argument("--results-root", type=Path, default=ROOT / "results/zero-shot")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--table-path", type=Path)
    parser.add_argument("--models", nargs="*", choices=tuple(MODEL_PATHS), default=list(DEFAULT_MODELS))
    parser.add_argument("--overall-tolerance", type=float, default=1e-6)
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    results_root = args.results_root.resolve()
    output_dir = (args.output_dir or results_root / "geometry_analysis").resolve()
    table_path = (args.table_path or results_root / "Geometry_aware.tex").resolve()
    if args.overall_tolerance < 0:
        parser.error("--overall-tolerance must be non-negative")

    tasks = final_tasks(data_root, "test", check_files=True, strict_frame_count=True)
    geometry, statistics = build_geometry_index(tasks)
    rows = []
    diagnostics = {}
    skipped = {}

    for model in args.models:
        prediction_relative, evaluation_relative = MODEL_PATHS[model]
        prediction_path = results_root / prediction_relative
        evaluation_path = results_root / evaluation_relative
        absent = [str(path) for path in (prediction_path, evaluation_path) if not path.is_file()]
        if absent:
            skipped[model] = "missing formal result file(s): " + ", ".join(absent)
            continue
        document = json.loads(prediction_path.read_text(encoding="utf-8"))
        reference = json.loads(evaluation_path.read_text(encoding="utf-8"))
        row, diagnostic = evaluate_model(
            model,
            document,
            reference,
            tasks,
            geometry,
            args.overall_tolerance,
        )
        diagnostic["prediction_file"] = str(prediction_path)
        diagnostic["reference_evaluation_file"] = str(evaluation_path)
        rows.append(row)
        diagnostics[model] = diagnostic
        print(
            f"[OK] {model}: Overall={row['Overall']:.2f}, "
            f"reference_diff={diagnostic['absolute_difference_percentage_points']:.12g} pp",
            flush=True,
        )

    if not rows:
        raise SystemExit("No complete zero-shot model results were found")

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "geometry_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: value if key == "Method" else f"{float(value):.2f}"
                for key, value in row.items()
            })

    payload = {
        "data_root": str(data_root),
        "results_root": str(results_root),
        "split": "test",
        "geometry_policy": {
            "tracking_frames": "valid visible GT frames strictly after each task's initialization frame",
            "latitude_source": "GT circular bbox center only",
            "latitude_regions_degrees": {
                "Equator": "abs(phi) < 30",
                "Middle": "30 <= abs(phi) < 60",
                "Polar": "abs(phi) >= 60",
            },
            "seam_event": "consecutive valid GT centers with abs(cx[t] - cx[t-1]) > W/2",
            "seam_window": "[tc - 15, tc + 15], clipped per target trajectory, overlapping windows unioned",
            "geometry_auc_aggregation": "all selected frames pooled before Success AUC",
            "overall_auc_aggregation": "canonical benchmark target-macro aggregation",
        },
        "reused_implementations": {
            "gt_loader": "pano_track.training.final_tasks",
            "task_evaluator": "pano_track.metrics.evaluate_task",
            "valid_frame_and_bbox_conversion": (
                "pano_track.metrics._valid_frame/_frame_segments/_prediction_segments"
            ),
            "success_auc": "pano_track.metrics._success_auc",
            "circular_iou": "pano_track.geometry.circular_iou",
            "circular_gt_center": "pano_track.geometry.circular_center",
        },
        "frame_statistics": statistics,
        "requested_models": list(args.models),
        "evaluated_models": [row["Method"] for row in rows],
        "skipped_models": skipped,
        "overall_consistency": diagnostics,
        "results": rows,
    }
    (output_dir / "geometry_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    tex = latex_table(rows)
    (output_dir / "geometry_results.tex").write_text(tex, encoding="utf-8")
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(tex, encoding="utf-8")

    print_results(rows, statistics, skipped)
    print(f"\nWrote {csv_path}")
    print(f"Wrote {output_dir / 'geometry_results.json'}")
    print(f"Wrote {output_dir / 'geometry_results.tex'}")
    print(f"Wrote {table_path}")


if __name__ == "__main__":
    main()
