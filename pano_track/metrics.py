"""Unified seam-aware PanoUAV-Track metrics.

The evaluator accepts either a canonical circular ``xywh`` prediction or an
explicit ``segments`` union.  No metric assumes that only the GT can cross the
ERP seam.
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .benchmark import FrameGroundTruth, TrackingTask
from .geometry import circular_center, circular_iou, split_circular_bbox


DEFAULT_IOU_THRESHOLDS = np.linspace(0.0, 1.0, 21)
DEFAULT_NORM_THRESHOLDS = np.linspace(0.0, 0.5, 51)
DEFAULT_ANGULAR_THRESHOLD_DEGREES = 3.0


def _integrate(values: np.ndarray, thresholds: np.ndarray) -> float:
    integrate = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(integrate(values, thresholds))


@dataclass(frozen=True)
class MetricResult:
    gsr05: Optional[float]
    auc: Optional[float]
    pnorm: Optional[float]
    pang: Optional[float]
    fps: Optional[float]
    evaluated_frames: int
    tracking_frames: int

    def as_dict(self) -> Dict[str, Union[float, int, None]]:
        return {
            "GSR0.5": self.gsr05,
            "AUC(%)": self.auc,
            "PNorm(%)": self.pnorm,
            "PAng(%)": self.pang,
            "FPS": self.fps,
            "evaluated_frames": self.evaluated_frames,
            "tracking_frames": self.tracking_frames,
        }


def _numeric_box(value: Any) -> Optional[Tuple[float, float, float, float]]:
    if value is None:
        return None
    if isinstance(value, Mapping):
        value = value.get("bbox", value.get("target_bbox"))
    elif hasattr(value, "bbox"):
        value = value.bbox
    if value is None:
        return None
    values = tuple(float(item) for item in value)
    if len(values) != 4:
        raise ValueError(f"Prediction bbox must be xywh, got {value!r}")
    return values


def _prediction_segments(value: Any, width: int) -> Tuple[Tuple[float, float, float, float], ...]:
    if isinstance(value, Mapping) and value.get("segments") is not None:
        segments = value["segments"]
        return tuple(tuple(float(item) for item in segment) for segment in segments)
    if hasattr(value, "segments") and value.segments is not None:
        return tuple(tuple(float(item) for item in segment) for segment in value.segments)
    bbox = _numeric_box(value)
    if bbox is None:
        return tuple()
    return split_circular_bbox(bbox, width)


def _frame_segments(frame: FrameGroundTruth) -> Tuple[Tuple[float, float, float, float], ...]:
    return tuple(segment.xywh for segment in frame.segments if segment.visible)


def _valid_frame(frame: FrameGroundTruth) -> bool:
    return bool(_frame_segments(frame))


def _prediction_center(value: Any, width: int) -> Optional[Tuple[float, float]]:
    segments = _prediction_segments(value, width)
    return circular_center(segments, width) if segments else None


def _gt_center(frame: FrameGroundTruth, width: int) -> Optional[Tuple[float, float]]:
    segments = _frame_segments(frame)
    return circular_center(segments, width) if segments else None


def _unit_vector(cx: float, cy: float, width: int, height: int) -> np.ndarray:
    longitude = 2.0 * math.pi * ((cx % width) / width) - math.pi
    latitude = math.pi / 2.0 - math.pi * (cy / height)
    return np.asarray(
        [math.cos(latitude) * math.cos(longitude),
         math.cos(latitude) * math.sin(longitude),
         math.sin(latitude)],
        dtype=float,
    )


def angular_error_degrees(gt_center: Tuple[float, float], pred_center: Tuple[float, float], width: int, height: int) -> float:
    """Great-circle ERP-center error in degrees, stable at 0 and 180 degrees."""

    gt = _unit_vector(*gt_center, width, height)
    pred = _unit_vector(*pred_center, width, height)
    dot = float(np.clip(np.dot(gt, pred), -1.0, 1.0))
    cross = float(np.linalg.norm(np.cross(gt, pred)))
    return float(math.degrees(math.atan2(cross, dot)))


def normalized_center_error(frame: FrameGroundTruth, prediction: Any, width: int, height: int) -> Optional[float]:
    gt_segments = _frame_segments(frame)
    pred_segments = _prediction_segments(prediction, width)
    if not gt_segments or not pred_segments:
        return None
    gt_box = frame.circular_bbox(width, height)
    gt_center = circular_center(gt_segments, width)
    pred_center = circular_center(pred_segments, width)
    dx = abs(pred_center[0] - gt_center[0]) % width
    dx = min(dx, width - dx)
    dy = pred_center[1] - gt_center[1]
    return float(math.sqrt((dx / max(gt_box[2], 1e-9)) ** 2 + (dy / max(gt_box[3], 1e-9)) ** 2))


def _success_auc(ious: Sequence[float], thresholds: np.ndarray = DEFAULT_IOU_THRESHOLDS) -> Optional[float]:
    if len(ious) == 0:
        return None
    overlaps = np.asarray(ious)
    values = np.asarray([
        np.mean(overlaps > threshold) if threshold <= 0 else np.mean(overlaps >= threshold)
        for threshold in thresholds
    ], dtype=float)
    return float(_integrate(values, thresholds) * 100.0)


def _precision_auc(errors: Sequence[float], thresholds: np.ndarray = DEFAULT_NORM_THRESHOLDS) -> Optional[float]:
    if len(errors) == 0:
        return None
    values = np.asarray([np.mean(np.asarray(errors) <= threshold) for threshold in thresholds], dtype=float)
    return float(_integrate(values, thresholds) / max(thresholds[-1], 1e-12) * 100.0)


def evaluate_task(
    task: TrackingTask,
    predictions: Union[Sequence[Any], Mapping[int, Any]],
    elapsed_seconds: Optional[float] = None,
    angular_threshold_degrees: float = DEFAULT_ANGULAR_THRESHOLD_DEGREES,
    mode: str = "language",
) -> MetricResult:
    """Evaluate one target trajectory.

    ``predictions`` is aligned either to all frames (index ``frame_id - 1``)
    or to frames from ``task.init_frame`` (index ``frame_id - init_frame``).
    The initialization frame contributes only to GSR0.5; all tracking metrics
    exclude it, matching the frozen PanoUAV protocol.
    """

    if isinstance(predictions, Mapping):
        get_prediction = lambda frame_id: predictions.get(frame_id, predictions.get(str(frame_id)))
    else:
        values = tuple(predictions)
        if len(values) == len(task.frames):
            get_prediction = lambda frame_id: values[frame_id - 1] if frame_id - 1 < len(values) else None
        elif len(values) == len(task.frames) - task.init_frame + 1:
            get_prediction = lambda frame_id: values[frame_id - task.init_frame] if frame_id >= task.init_frame else None
        else:
            raise ValueError(
                f"{task.task_id}: predictions has {len(values)} items; expected {len(task.frames)} "
                f"or {len(task.frames) - task.init_frame + 1}"
            )

    init_frame = task.ground_truth[task.init_frame - 1]
    init_prediction = get_prediction(task.init_frame)
    init_iou = None
    if _valid_frame(init_frame):
        init_segments = _prediction_segments(init_prediction, task.width) if init_prediction is not None else ()
        init_iou = (
            circular_iou(init_segments, _frame_segments(init_frame), task.width, task.height)
            if init_segments
            else 0.0
        )

    ious = []
    norm_errors = []
    angular_errors = []
    evaluated_frames = 0
    for frame_id in range(task.init_frame + 1, len(task.frames) + 1):
        frame = task.ground_truth[frame_id - 1]
        if not _valid_frame(frame):
            continue
        evaluated_frames += 1
        prediction = get_prediction(frame_id)
        pred_segments = _prediction_segments(prediction, task.width) if prediction is not None else ()
        if not pred_segments:
            ious.append(0.0)
            norm_errors.append(float("inf"))
            angular_errors.append(float("inf"))
            continue
        gt_segments = _frame_segments(frame)
        ious.append(circular_iou(pred_segments, gt_segments, task.width, task.height))
        norm = normalized_center_error(frame, prediction, task.width, task.height)
        gt_center = _gt_center(frame, task.width)
        pred_center = _prediction_center(prediction, task.width)
        if norm is not None:
            norm_errors.append(norm)
        if gt_center is not None and pred_center is not None:
            angular_errors.append(angular_error_degrees(gt_center, pred_center, task.width, task.height))

    pang = None
    if angular_errors:
        pang = float(np.mean(np.asarray(angular_errors) <= angular_threshold_degrees) * 100.0)
    fps = None
    if elapsed_seconds is not None and elapsed_seconds > 0:
        fps = float((evaluated_frames + (1 if init_iou is not None else 0)) / elapsed_seconds)
    return MetricResult(
        # GSR is a first-frame grounding metric. Known-box vision/V-L
        # initialization is reported as N/A rather than as a trivial 100.
        gsr05=None if mode != "language" or init_iou is None else float(init_iou >= 0.5),
        auc=_success_auc(ious),
        pnorm=_precision_auc(norm_errors),
        pang=pang,
        fps=fps,
        evaluated_frames=evaluated_frames + (1 if init_iou is not None else 0),
        tracking_frames=evaluated_frames,
    )


def aggregate_results(results: Iterable[MetricResult], elapsed_seconds: Optional[float] = None) -> Dict[str, Union[float, int, None]]:
    """Macro-average target-level metrics; FPS uses total measured frames/time."""

    rows = tuple(results)
    if not rows:
        return MetricResult(None, None, None, None, None, 0, 0).as_dict()

    def mean(name: str):
        values = [getattr(row, name) for row in rows if getattr(row, name) is not None]
        return None if not values else float(np.mean(values))

    tracked = sum(row.tracking_frames for row in rows)
    measured_frames = sum(row.evaluated_frames for row in rows)
    fps = None
    if elapsed_seconds is not None and elapsed_seconds > 0:
        fps = float(measured_frames / elapsed_seconds)
    return MetricResult(
        gsr05=mean("gsr05"),
        auc=mean("auc"),
        pnorm=mean("pnorm"),
        pang=mean("pang"),
        fps=fps if fps is not None else mean("fps"),
        evaluated_frames=sum(row.evaluated_frames for row in rows),
        tracking_frames=tracked,
    ).as_dict()


def evaluate_tasks(
    tasks: Iterable[TrackingTask],
    predictor: Callable[[TrackingTask], Union[Tuple[Sequence[Any], Optional[float]], Sequence[Any]]],
    mode: str = "language",
) -> Tuple[Dict[str, Union[float, int, None]], Dict[str, Dict[str, Union[float, int, None]]]]:
    """Run a predictor and return aggregate plus per-target metrics."""

    task_rows = {}
    metric_rows = []
    total_elapsed = 0.0
    measured_time = False
    for task in tasks:
        output = predictor(task)
        if isinstance(output, tuple) and len(output) == 2 and isinstance(output[1], (float, int, type(None))):
            predictions, elapsed = output
        else:
            predictions, elapsed = output, None
        row = evaluate_task(task, predictions, elapsed, mode=mode)
        task_rows[task.task_id] = row.as_dict()
        metric_rows.append(row)
        if elapsed is not None:
            total_elapsed += float(elapsed)
            measured_time = True
    return aggregate_results(metric_rows, total_elapsed if measured_time else None), task_rows


def write_evaluation(path: Path, aggregate: Mapping[str, Any], per_task: Mapping[str, Any], metadata: Optional[Mapping[str, Any]] = None) -> None:
    payload = {"metrics": dict(aggregate), "per_task": dict(per_task), "metadata": dict(metadata or {})}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
